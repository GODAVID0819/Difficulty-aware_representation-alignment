"""From-scratch SiT training with direct clean-latent patch regression."""
import argparse
from copy import deepcopy
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from latents import crop
from torch.nn import functional as F
from train import BATCH, MILESTONES, load_vae, plot_loss, shuffled_indices, validation_loss
from latent_target import patchify
from sra2_model import build_model


def train(directory: Path, end: int) -> None:
    """Input: Run directory and next scheduled evaluation step.
    Output: Resumable model/optimizer checkpoint, milestone weights and diagnostics.
    Function: Average one backward pass per rank over a global batch of 256 and update once.
    """
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 2:
        raise ValueError(f"Expected 2 training GPUs, got {world}")
    local_batch = BATCH // world
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    work = Path(os.environ["REPRO_WORK"])
    student = build_model().to(device)
    ema = deepcopy(student).eval().requires_grad_(False)
    # Recompute block activations on 48 GB GPUs to fit the entire rank-local batch.
    if torch.cuda.get_device_properties(device).total_memory < 64 * 1024**3:
        for i, block in enumerate(student.blocks):
            student.blocks[i] = checkpoint_wrapper(block)
    student_ddp = DDP(torch.compile(student), device_ids=[rank], gradient_as_bucket_view=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=0, fused=True)
    vae, scale, bias = load_vae(work, device)
    latest = directory / "latest.pt"
    step, history = 0, []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
        if state["arm"] != "sra2":
            raise ValueError(f"Checkpoint {latest} contains {state['arm']}, expected sra2")
        student.load_state_dict(state["student"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        if rank == 0:
            print(f"Resume step {step}: checkpoint used {state['world']} GPUs, now using {world}", flush=True)
        del state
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
            target = patchify(clean)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity, projected, _ = student_ddp(latent, t.flatten(), labels)
        mse = (velocity.float() - (noise-clean)).square().mean()
        alignment = F.smooth_l1_loss(projected[0].float(), target.float(), beta=0.05, reduction="mean")
        (mse + alignment).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
        if step == first_update and rank == 0:
            print(f"Step {step}: {world} GPUs x {local_batch}, target {tuple(target.shape)}, beta=0.05", flush=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(student.parameters()), .0001)
        if step == 1 or step % 100 == 0:
            total = torch.stack([mse.detach(), alignment.detach()])
            dist.all_reduce(total)
            if rank == 0:
                history.append(dict(step=step, training=float(total[0] / world), alignment=float(total[1] / world)))
                print(history[-1], flush=True)
        if step == 1 or step % 500 == 0 or step == end:
            if rank == 0:
                history[-1]["validation"] = validation_loss(student, work, scale, bias)
                torch.save(dict(step=step, arm="sra2", world=world, global_batch=BATCH, local_batch=local_batch,
                                num_workers=12, history=history, student=student.state_dict(),
                                ema=ema.state_dict(), optimizer=optimizer.state_dict()),
                           directory / "latest.partial")
                (directory / "latest.partial").replace(latest)
                plot_loss(directory, history)
            dist.barrier()
    if rank == 0:
        if step != end:
            raise ValueError(f"Expected milestone {end}, checkpoint is at {step}")
        snapshot = directory / f"ema-{end:06}.pt"
        torch.save(dict(ema=ema.state_dict(), step=end), snapshot.with_suffix(".partial"))
        snapshot.with_suffix(".partial").replace(snapshot)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("end", type=int, choices=MILESTONES)
    args = parser.parse_args()
    train(args.directory, args.end)
