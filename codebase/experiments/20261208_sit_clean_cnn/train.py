"""Paired from-scratch REPA runs on class-conditional ImageNet-256."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from clean_target import CleanTarget, SpatialZScoreTarget, target_metrics
from diffusion_alignment.models import SiT_models
from latents import crop
from models.autoencoder import VAE_F8D4
from projection_loss import CosineProjectionLoss

MILESTONES = (25000, 50000, 100000)
VALIDATION_BATCH = 8
BATCH = 256


def shuffled_indices(size: int, step: int, rank: int, world: int) -> Iterator[int]:
    """Input: Training set size, completed updates, rank and DDP world size.
    Output: Rank-local indices in deterministic shuffled epoch order.
    Function: Resume at exactly the next global batch, dropping incomplete epoch tails.
    """
    per_epoch = size // BATCH
    epoch, offset = divmod(step, per_epoch)
    while True:
        order = torch.randperm(size, generator=torch.Generator().manual_seed(epoch))
        yield from order[offset * BATCH + rank:per_epoch * BATCH:world].tolist()
        epoch += 1
        offset = 0


def load_vae(work: Path, device: torch.device) -> tuple[nn.Module, Tensor, Tensor]:
    """Input: Official reproduction asset directory and compute device.
    Output: Frozen SD-VAE and [1,4,1,1] latent scale and bias.
    Function: Load the matched codec and published channel statistics.
    """
    vae = VAE_F8D4().eval().requires_grad_(False)
    vae.load_state_dict(torch.load(work / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu", weights_only=True))
    stats = torch.load(work / "assets/sdvae-ft-mse-f8d4-latents-stats.pt", map_location=device, weights_only=True)
    return vae.to(device), stats["latents_scale"].view(1, 4, 1, 1), stats["latents_bias"].view(1, 4, 1, 1)


def atomic_json(path: Path, values: dict) -> None:
    """Input: Destination and JSON-compatible metrics or completion record.
    Output: Replaced JSON file.
    Function: Publish only a completely serialized record.
    """
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2, allow_nan=False))
    temp.replace(path)


@torch.inference_mode()
def validation_loss(model: nn.Module, work: Path, scale: Tensor, bias: Tensor) -> float:
    """Input: Online SiT, class-ordered validation moments, VAE stats on GPU.
    Output: Average velocity MSE on 64 fixed validation crops.
    Function: Evaluate the same posterior draws, noise and uniform times for each arm.
    """
    moments = torch.load(work / "data/val-moments.pt", map_location="cpu", weights_only=True)
    if moments.shape != (1000, 8, 32, 32):
        raise ValueError(f"Expected [1000,8,32,32] VAE moments, got {moments.shape}")
    rng = torch.Generator().manual_seed(777)
    ids = torch.randperm(1000, generator=rng)[:64]
    mean, std = moments[ids].chunk(2, 1)
    clean = ((mean + std * torch.randn(mean.shape, generator=rng)).to(scale.device) - bias) * scale
    noise = torch.randn(mean.shape, generator=rng).to(scale.device)
    times = torch.rand(64, 1, 1, 1, generator=rng).to(scale.device)
    errors = []
    model.eval()
    for z, eps, t, y in zip(clean.split(VALIDATION_BATCH), noise.split(VALIDATION_BATCH), times.split(VALIDATION_BATCH), ids.split(VALIDATION_BATCH)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model((1-t)*z + t*eps, t.flatten(), y.to(scale.device))[0]
        errors.append((pred.float() - (eps-z)).square().mean())
    model.train()
    return float(torch.stack(errors).mean())


def plot_loss(directory: Path, history: list[dict]) -> None:
    """Input: Run directory and sampled online training/validation velocity losses.
    Output: loss.png and loss.json.
    Function: Plot both losses against optimizer updates.
    """
    import matplotlib.pyplot as plt
    atomic_json(directory / "loss.json", {"history": history})
    fig, ax = plt.subplots()
    for name in ("training", "validation"):
        rows = [row for row in history if name in row]
        ax.plot([r["step"] for r in rows], [r[name] for r in rows], label=name)
    ax.set(xlabel="Optimizer updates", ylabel="Velocity MSE")
    ax.legend()
    fig.savefig(directory / "loss.png")
    plt.close(fig)


def train(arm: str, directory: Path, end: int) -> None:
    """Input: Teacher mode, run directory and next scheduled evaluation step.
    Output: Resumable model/optimizer checkpoint, milestone weights and diagnostics.
    Function: Average one backward pass per rank over a global batch of 256 and update once.
    """
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if BATCH % world:
        raise ValueError(f"Global batch {BATCH} must be divisible by {world} GPUs")
    local_batch = BATCH // world
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    work = Path(os.environ["REPRO_WORK"])
    student = SiT_models["SiT-XL/2"](input_size=32, use_cfg=True, z_dims=[768], encoder_depth=8,
                                      projection_layer_type="mlp", fused_attn=True, qk_norm=False).to(device)
    ema = deepcopy(student).eval().requires_grad_(False)
    target_type = SpatialZScoreTarget if arm == "frozen-zscore" else CleanTarget
    teacher = target_type().to(device).requires_grad_(arm == "trainable")
    if rank == 0:
        fingerprints = {name: hashlib.sha256(param.detach().cpu().numpy().tobytes()).hexdigest()
                        for name, param in teacher.named_parameters()}
        init_file = directory / "cnn-initialization.json"
        if init_file.exists() and json.loads(init_file.read_text()) != fingerprints:
            raise ValueError(f"Initial CNN weights differ from {init_file}")
        atomic_json(init_file, fingerprints)
    # Recompute block activations on 48 GB GPUs to fit the entire rank-local batch.
    if torch.cuda.get_device_properties(device).total_memory < 64 * 1024**3:
        for i, block in enumerate(student.blocks):
            student.blocks[i] = checkpoint_wrapper(block)
    student_ddp = DDP(torch.compile(student), device_ids=[rank], gradient_as_bucket_view=True)
    target_ddp = DDP(teacher, device_ids=[rank]) if arm == "trainable" else teacher
    params = [p for module in (student, teacher) for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0, fused=True)
    vae, scale, bias = load_vae(work, device)
    cosine_loss = CosineProjectionLoss()
    latest = directory / "latest.pt"
    step, history = 0, []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
        if state["arm"] != arm:
            raise ValueError(f"Checkpoint {latest} contains {state['arm']}, expected {arm}")
        student.load_state_dict(state["student"])
        ema.load_state_dict(state["ema"])
        teacher.load_state_dict(state["teacher"])
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        if rank == 0:
            print(f"Resume step {step}: checkpoint used {state['world']} GPUs, now using {world}", flush=True)
        del state
    diagnostics = directory / f"target-{step:06}.json"
    if step == 0 and rank == 0 and not diagnostics.exists():
        atomic_json(diagnostics, target_metrics(teacher, work / "data/imagenet/val"))
    dist.barrier()
    if step < end:
        dataset = ImageFolder("/imagenet/train", transform=crop)
        if (len(dataset), len(dataset.classes)) != (1281167, 1000):
            raise ValueError(f"Expected full ImageNet train, got {len(dataset)} images, {len(dataset.classes)} classes")
        loader = iter(DataLoader(dataset, batch_size=local_batch, sampler=shuffled_indices(len(dataset), step, rank, world),
                                 num_workers=12, pin_memory=True, generator=torch.Generator().manual_seed(0)))
    first_update = step + 1
    for step in range(first_update, end + 1):
        torch.manual_seed(1000000 + step * world + rank)
        optimizer.zero_grad(set_to_none=True)
        images, labels = next(loader)
        if step == first_update and len(images) != local_batch:
            raise ValueError(f"Expected {local_batch} images on rank {rank}, received {len(images)}")
        images, labels = images.to(device, non_blocking=True), labels.to(device)
        with torch.no_grad():
            clean = (vae.encode(images.float() / 127.5 - 1).sample() - bias) * scale
            t = torch.rand(len(images), 1, 1, 1, device=device)
            noise = torch.randn_like(clean)
            latent = (1-t) * clean + t * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            target = target_ddp(images)
            velocity, projected, _ = student_ddp(latent, t.flatten(), labels)
        mse = (velocity.float() - (noise-clean)).square().mean()
        alignment = cosine_loss(target.float(), projected[0].float())
        (mse + .5 * alignment).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
        if arm == "trainable":
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1., error_if_nonfinite=True)
        if step == first_update:
            if (teacher.mlp[-1].weight.grad is not None) != (arm == "trainable"):
                raise RuntimeError(f"Unexpected target gradient state for {arm}")
            if rank == 0:
                print(f"Verified at step {step}: {world} GPUs x {local_batch} images = {BATCH}, one backward", flush=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(student.parameters()), .0001)
        if step == 1 or step % 100 == 0:
            total = mse.detach().clone()
            dist.all_reduce(total)
            if rank == 0:
                history.append(dict(step=step, training=float(total / world)))
                print(history[-1], flush=True)
        if step == 1 or step % 500 == 0 or step == end:
            if rank == 0:
                history[-1]["validation"] = validation_loss(student, work, scale, bias)
                torch.save(dict(step=step, arm=arm, world=world, global_batch=BATCH, local_batch=local_batch,
                                num_workers=12, history=history, student=student.state_dict(),
                                ema=ema.state_dict(), teacher=teacher.state_dict(), optimizer=optimizer.state_dict()),
                           directory / "latest.partial")
                (directory / "latest.partial").replace(latest)
                plot_loss(directory, history)
            dist.barrier()
    if rank == 0:
        if step != end:
            raise ValueError(f"Expected milestone {end}, checkpoint is at {step}")
        atomic_json(directory / f"target-{end:06}.json", target_metrics(teacher, work / "data/imagenet/val"))
        snapshot = directory / f"ema-{end:06}.pt"
        torch.save(dict(ema=ema.state_dict(), teacher=teacher.state_dict(), step=end), snapshot.with_suffix(".partial"))
        snapshot.with_suffix(".partial").replace(snapshot)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("frozen", "trainable", "frozen-zscore"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("end", type=int, choices=MILESTONES)
    args = parser.parse_args()
    train(args.arm, args.directory, args.end)
