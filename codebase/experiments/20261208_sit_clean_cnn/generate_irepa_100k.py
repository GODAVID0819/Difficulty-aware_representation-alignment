"""Generate the official two-rank iREPA sample sequence with batch-boundary resume."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from models.sit import SiT_models
from samplers import euler_maruyama_sampler
from train import load_vae


@torch.no_grad()
def generate(snapshot: Path, directory: Path, *, model_factory=None) -> None:
    """Input: An immutable 100k EMA checkpoint and its two-GPU FID output directory.
    Output: First 50,000 interleaved NHWC uint8 images in 64-image ADM shards.
    Function: Sample as iREPA generate.py with global seed 0, saving both GPU RNG states after each batch.
    """
    def load_models(device):
        if model_factory is None:
            model = SiT_models["SiT-XL/2"](input_size=32, use_cfg=True, z_dims=[768],
                                           encoder_depth=8, fused_attn=True, qk_norm=False)
        else:
            model = model_factory()
        model = model.to(device).eval()
        checkpoint = torch.load(snapshot, map_location="cpu", mmap=True, weights_only=True)
        if checkpoint["step"] != 100000:
            raise ValueError(f"Expected step 100000 in {snapshot}, got {checkpoint['step']}")
        model.load_state_dict(checkpoint["ema"])
        model.eval_mode = True
        return model, *load_vae(Path(os.environ["REPRO_WORK"]), device)

    generate_with_loader(directory, load_models)


@torch.no_grad()
def generate_with_loader(directory: Path, load_models) -> None:
    """Sample paired 100k checkpoints with the same RNG streams and resumable shards."""
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("The paired 100k evaluations require two GPUs")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(rank)
    model, vae, scale, bias = load_models(device)
    directory.mkdir(exist_ok=True, parents=True)
    progress = directory / "irepa-sampling.pt"
    first = 0
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        first = saved["next_index"]
        torch.cuda.set_rng_state(saved["rng"][rank], device)
    dist.barrier()
    for start in range(first, 50000, 512):
        noise = torch.randn(256, 4, 32, 32, device=device)
        labels = torch.randint(0, 1000, (256,), device=device)
        latents = euler_maruyama_sampler(model, noise, labels, num_steps=250, cfg_scale=1.0, path_type="linear")
        decoded = vae.decode(latents.float() / scale + bias).sample
        if not torch.isfinite(decoded).all():
            raise ValueError(f"Nonfinite decoded images at index {start} on rank {rank}")
        images = (255.0 * ((decoded + 1) / 2)).clamp(0, 255).permute(0, 2, 3, 1).to("cpu", torch.uint8).contiguous()
        del decoded, latents
        gathered = [torch.empty_like(images) for _ in range(2)] if rank == 0 else None
        dist.gather(images, gathered, dst=0)
        rng_state = torch.cuda.get_rng_state(device)
        rng_states = [torch.empty_like(rng_state) for _ in range(2)] if rank == 0 else None
        dist.gather(rng_state, rng_states, dst=0)
        if rank == 0:
            # Official PNG index = global batch start + 2 * local index + rank.
            batch = torch.stack(gathered, dim=1).flatten(0, 1).numpy()[:50000-start]
            for offset in range(0, len(batch), 64):
                shard = directory / f"rgb-{start+offset:05}.npy"
                temporary = shard.with_suffix(".partial.npy")
                np.save(temporary, batch[offset:offset+64])
                temporary.replace(shard)
            end = start + len(batch)
            temporary = progress.with_suffix(".partial")
            torch.save({"next_index": end, "rng": rng_states}, temporary)
            temporary.replace(progress)
            print(f"Saved {end}/50000 images", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    generate(args.snapshot, args.directory)
