"""Train a class-conditional PFT-B/2 on ImageNet class folders."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ImageNetFolderDataset
from .flow import denoising_losses, interpolate, sample_patch_times
from .models import PF_models, REPAPatchForcingDiT
from .repa import DinoV2Teacher, repa_loss
from .training import BatchSize, optimizer_update
from .vae import FrozenDiffusersVAE


def build_model(alignment):
    if alignment == "uniform":
        return REPAPatchForcingDiT(depth=12, hidden_size=768, num_heads=12, patch_size=2,
                                   encoder_depth=4, projector_dim=2048, z_dim=768)
    if alignment == "none":
        return PF_models["PF-B/2"]()
    raise ValueError(f"Unknown alignment {alignment}")


def sample_indices(length, start, stop, seed):
    """Replay the same epoch permutations given an absolute image offset."""
    while start < stop:
        epoch, offset = divmod(start, length)
        order = torch.randperm(length, generator=torch.Generator().manual_seed(seed + epoch))
        count = min(stop - start, length - offset)
        yield from order[offset:offset + count].tolist()
        start += count


def autocast_context(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def run(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another trainer is using {args.run_dir}") from exc
        _train(args)


def _train(args):
    sizes = BatchSize(args.global_batch_size, args.microbatch_size)
    if min(args.steps, args.checkpoint_every) < 1 or args.workers < 0:
        raise ValueError("steps and checkpoint interval must be positive, workers nonnegative")
    device = torch.device(args.device)
    config = dict(model="PFT-B/2", alignment=args.alignment, seed=args.seed,
                  global_batch_size=sizes.global_batch_size, microbatch_size=sizes.microbatch_size,
                  accumulation_steps=sizes.accumulation_steps, lr=args.lr, ema_rate=0,
                  lr_warmup_steps=1000, uncertainty_weight=0.01, repa_weight=0.5,
                  train_dir=str(args.train_dir.resolve()), vae=args.vae,
                  teacher=args.teacher, teacher_repo=args.teacher_repo, teacher_weights=args.teacher_weights)
    path = args.run_dir / "last.pt"
    if args.resume and not path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume at {path}")
    if path.exists() and not args.resume:
        raise FileExistsError(f"Existing checkpoint {path}. Pass --resume to continue it.")
    if bool(args.teacher_repo) != bool(args.teacher_weights):
        raise ValueError("Use --teacher-repo and --teacher-weights together")

    torch.manual_seed(args.seed)
    model = build_model(args.alignment).to(device).train()
    vae = FrozenDiffusersVAE(args.vae).to(device).eval()
    teacher = None
    if args.alignment == "uniform":
        teacher = DinoV2Teacher(args.teacher, args.teacher_repo, args.teacher_weights).to(device).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(step / config["lr_warmup_steps"], 1.0))
    step = 0
    if args.resume:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != config:
            raise ValueError("Training configuration differs from saved checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        del state
    print(json.dumps(config), flush=True)
    # Augment on device using the step's RNG, so loader prefetch cannot change a resumed run.
    dataset = ImageNetFolderDataset(args.train_dir, train=False)
    order = sample_indices(len(dataset), step*sizes.global_batch_size, args.steps*sizes.global_batch_size,
                           args.seed)
    batches = iter(DataLoader(dataset, sampler=order, batch_size=sizes.microbatch_size,
                              num_workers=args.workers, pin_memory=device.type == "cuda",
                              generator=torch.Generator().manual_seed(args.seed)))

    def loss_fn(batch):
        image = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        flip = torch.rand(len(image), 1, 1, 1, device=device) < 0.5
        image = torch.where(flip, image.flip((-1,)), image)
        with autocast_context(device):
            clean = vae.encode(image)
            noise = torch.randn_like(clean)
            times = sample_patch_times(len(image), model.x_embedder.num_patches, device)
            xt, target = interpolate(clean, noise, times, model.patch_size)
            if teacher is None:
                velocity, logvar = model(xt, times, labels, return_uncertainty=True)
                alignment_loss = 0.0
            else:
                velocity, logvar, features = model(xt, times, labels, return_uncertainty=True, return_z=True)
                alignment_loss = repa_loss(features, teacher(image))
            mse, nll = denoising_losses(velocity, target, logvar)
            return mse + config["uncertainty_weight"] * nll + config["repa_weight"] * alignment_loss

    while step < args.steps:
        torch.manual_seed(args.seed + step)
        loss = optimizer_update(model, opt, batches, sizes, loss_fn)
        scheduler.step()
        step += 1
        if step % 50 == 0 or step == args.steps:
            print(f"step={step} images={step*sizes.global_batch_size} loss={loss.item():.6f}", flush=True)
        if step % args.checkpoint_every == 0 or step == args.steps:
            tmp = path.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                            step=step, config=config), tmp)
            os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--vae", required=True, help="Diffusers SD VAE directory or model name")
    parser.add_argument("--alignment", choices=("none", "uniform"), required=True)
    parser.add_argument("--teacher", default="facebook/dinov2-base")
    parser.add_argument("--teacher-repo", help="Local DINOv2 torch.hub source")
    parser.add_argument("--teacher-weights", help="Local ViT-B/14 state dict")
    parser.add_argument("--global-batch-size", type=int, required=True, help="Images per optimizer update")
    parser.add_argument("--microbatch-size", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer updates, including resumed steps")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
