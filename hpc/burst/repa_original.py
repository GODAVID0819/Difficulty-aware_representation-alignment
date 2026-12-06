"""Single-A100 adapter for the pinned official SiT/REPA implementation.

Imports upstream SiT, SILoss and Euler sampling unchanged. Only data ingestion,
the single-device loop, checkpointing and matched FP32 FID reporting live here.
This is a controlled SiT-B comparison, not the paper's 4M-step XL result.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def verify_upstream(project=PROJECT):
    pin = json.loads((project / "hpc/burst/repa_upstream.json").read_text())
    for name, expected in pin["files"].items():
        path = project / "repa-original" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Original REPA source differs from pin: {name}")
    return pin


def load_upstream(project=PROJECT):
    pin = verify_upstream(project)
    sys.path.insert(0, str(project / "repa-original"))
    from models.sit import SiT_models
    from loss import SILoss
    from samplers import euler_sampler
    return SiT_models, SILoss, euler_sampler, pin


def teacher_pixels(images):
    """Match upstream train.preprocess_raw_image's dinov2 branch exactly."""
    from torchvision.transforms import Normalize
    normalized = Normalize((.485, .456, .406), (.229, .224, .225))((images + 1) / 2)
    return torch.nn.functional.interpolate(normalized, 224, mode="bicubic")


@torch.no_grad()
def update_ema(ema, model, decay=.9999):
    source = dict(model.named_parameters())
    for name, value in ema.named_parameters():
        value.mul_(decay).add_(source[name], alpha=1 - decay)


def save_checkpoint(path, model, ema, optimizer, step, args):
    state = dict(model=model.state_dict(), ema=ema.state_dict(), opt=optimizer.state_dict(),
                 steps=step, args=vars(args), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
                 python_rng=random.getstate(), data_order_restored=False)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore_checkpoint(path, model, ema, optimizer, args):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "encoder_depth", "batch_size", "grad_accum", "seed", "vae",
                "proj_coeff", "samples_per_class", "sample_steps"):
        if saved["args"][key] != getattr(args, key):
            raise ValueError(f"Resume changed controlled setting: {key}")
    model.load_state_dict(saved["model"], strict=True)
    ema.load_state_dict(saved["ema"], strict=True)
    optimizer.load_state_dict(saved["opt"])
    step = int(saved["steps"])
    opt_steps = [int(v["step"].item()) for v in optimizer.state.values() if "step" in v]
    if not opt_steps or min(opt_steps) != step or max(opt_steps) != step or step >= args.steps:
        raise ValueError("Incomplete optimizer state or invalid target step")
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    np.random.set_state(saved["numpy_rng"])
    random.setstate(saved["python_rng"])
    return step


@torch.no_grad()
def evaluate(model, vae, loader, sampler, output, step, prefix, args, writer):
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchvision.utils import save_image
    metric = FrechetInceptionDistance(feature=2048, normalize=False).cuda().float()
    model.eval()
    count, fake_grid, real_grid = 0, [], []
    started = time.monotonic()
    # Current/EMA use identical noise, labels and images; training RNG is isolated.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        for batch_index, (images, labels) in enumerate(loader):
            images, labels = images.cuda(), labels.cuda()
            # Same CPU Gaussian noise as PFT validation (single rank).
            noise = torch.randn(len(labels), 4, 32, 32,
                                generator=torch.Generator().manual_seed(batch_index)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latent = sampler(model, noise, labels, num_steps=args.sample_steps,
                                 cfg_scale=1.0, path_type="linear", heun=False).float()
                generated = vae.decode(latent / .18215).sample
            generated = generated.float().clamp(-1, 1)
            if not torch.isfinite(generated).all():
                raise RuntimeError("Non-finite generated images")
            with torch.autocast("cuda", enabled=False):
                metric.update((images.float() * 127.5 + 127.5).clamp(0, 255).to(torch.uint8), real=True)
                metric.update((generated * 127.5 + 127.5).clamp(0, 255).to(torch.uint8), real=False)
            take = min(len(images), max(0, args.save_samples - count))
            if take:
                fake_grid.append(generated[:take].cpu())
                real_grid.append(images[:take].cpu())
            count += len(images)
        with torch.autocast("cuda", enabled=False):
            fid = metric.compute()
    if fid.dtype != torch.float32 or not torch.isfinite(fid) or count != 1000 * args.samples_per_class:
        raise RuntimeError("Incomplete FP32 FID evaluation")
    images_dir = output / "images"
    images_dir.mkdir(exist_ok=True)
    for name, tensors in (("fake", fake_grid), ("real", real_grid)):
        save_image(torch.cat(tensors), images_dir / f"{prefix}-{step:06d}-{name}.png",
                   nrow=8, normalize=True, value_range=(-1, 1))
    result = dict(step=step, fid=float(fid), n_metric_samples=count, fid_fp32=1,
                  elapsed_seconds=time.monotonic() - started,
                  sample_grid=f"images/{prefix}-{step:06d}-fake.png")
    for key in ("fid", "n_metric_samples", "fid_fp32"):
        writer.add_scalar(f"{prefix}/val/{key}", result[key], step)
    writer.flush()
    del metric
    return result


def run(args):
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from diffusers import AutoencoderKL
    from benchmark_data import make_datasets
    from run_comparison import snapshot_source, package_results
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run within a Burst GPU allocation")
    if args.batch_size * args.grad_accum != 64 or min(args.steps, args.validation_every,
            args.checkpoint_every, args.val_batch_size, args.save_samples, args.samples_per_class,
            args.batch_size, args.grad_accum, args.sample_steps, args.encoder_depth) < 1:
        raise ValueError("Positive budgets and effective batch size64 required")
    if args.workers < 0 or args.proj_coeff < 0:
        raise ValueError("Workers and projection coefficient must be nonnegative")
    if args.steps % args.validation_every or args.steps % args.checkpoint_every:
        raise ValueError("Final update must coincide with validation and checkpoint intervals")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="running", method="original-repa-sit", settings={**vars(args),
                  "output": str(output), "resume": str(args.resume) if args.resume else None,
                  "effective_batch_size": args.batch_size * args.grad_accum,
                  "fid_precision": "float32", "generator_precision": "bf16-mixed",
                  "cfg_scale": 1., "path_type": "linear", "weighting": "uniform",
                  "prediction": "v", "ema_rate": .9999},
                  job_id=os.environ["SLURM_JOB_ID"], evaluations=[])
    write_json(output / "suite.json", status)
    started = time.monotonic()
    try:
        models, loss_class, sampler, pin = load_upstream()
        status["upstream_commit"] = pin["commit"]
        status["source"] = snapshot_source(PROJECT, output)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        train, val, manifest = make_datasets(os.environ["IMAGENET_TRAIN_DIR"],
                os.environ["IMAGENET_VAL_DIR"], args.samples_per_class, args.seed)
        write_json(output / "validation_subset.json", manifest)
        write_json(output / "training_manifest.json", train.benchmark_training_manifest)
        status["training_sha256"] = train.benchmark_training_manifest["inventory_sha256"]
        status["validation_sha256"] = manifest["sha256"]
        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                num_workers=args.workers, drop_last=False, pin_memory=True,
                persistent_workers=args.workers > 0,
                generator=torch.Generator().manual_seed(args.seed))
        val_loader = DataLoader(val, batch_size=args.val_batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=True,
                generator=torch.Generator().manual_seed(args.seed))
        if len(train_loader) == 0:
            raise ValueError("Training loader is empty")
        # Official encoder loader and model. No Patch Forcing components.
        from utils import load_encoders
        encoders, _, _ = load_encoders("dinov2-vit-b", torch.device("cuda"), 256)
        teacher = encoders[0].eval().requires_grad_(False)
        vae = AutoencoderKL.from_pretrained(args.vae).cuda().eval().requires_grad_(False)
        model = models[args.model](input_size=32, num_classes=1000, use_cfg=True,
                z_dims=[teacher.embed_dim], encoder_depth=args.encoder_depth,
                fused_attn=True, qk_norm=False).cuda()
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .999),
                                     weight_decay=0, eps=1e-8)
        objective = loss_class(prediction="v", path_type="linear", weighting="uniform")
        status["parameter_count"] = sum(p.numel() for p in model.parameters())
        step = restore_checkpoint(args.resume, model, ema, optimizer, args) if args.resume else 0
        status["source_step"] = step
        status["data_order_restored"] = False if args.resume else None
        checkpoint_dir = output / "checkpoints"
        checkpoint_dir.mkdir()
        batches = iter(train_loader)
        with SummaryWriter(str(output / "tensorboard")) as writer:
            while step < args.steps:
                model.train(); optimizer.zero_grad(set_to_none=True)
                denoise_total, projection_total = 0., 0.
                for _ in range(args.grad_accum):
                    try:
                        images, labels = next(batches)
                    except StopIteration:
                        batches = iter(train_loader); images, labels = next(batches)
                    images, labels = images.cuda(), labels.cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        with torch.no_grad():
                            latents = vae.encode(images).latent_dist.sample().float() * .18215
                            targets = teacher.forward_features(teacher_pixels(images))["x_norm_patchtokens"]
                        denoise, projection = objective(model, latents, dict(y=labels), zs=[targets])
                        loss = denoise.mean() + args.proj_coeff * projection.mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                    (loss / args.grad_accum).backward()
                    denoise_total += float(denoise.mean().detach()) / args.grad_accum
                    projection_total += float(projection.detach()) / args.grad_accum
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step(); update_ema(ema, model); step += 1
                for name, value in (("denoising_loss", denoise_total), ("repa_loss", projection_total),
                                    ("grad_norm", float(norm))):
                    writer.add_scalar("train/" + name, value, step)
                if step % 100 == 0 or step == 1:
                    print(f"REPA step={step} loss={denoise_total:.6f} projection={projection_total:.6f}", flush=True)
                    status["optimizer_updates"] = step
                    write_json(output / "suite.json", status)
                if step % args.checkpoint_every == 0:
                    path = checkpoint_dir / f"step{step:06d}.pt"
                    save_checkpoint(path, model, ema, optimizer, step, args)
                    status["checkpoint"] = str(path.relative_to(output))
                if step % args.validation_every == 0:
                    status["evaluations"].append(dict(ema=evaluate(
                        ema, vae, val_loader, sampler, output, step, "ema", args, writer)))
                    if step == args.steps:
                        status["evaluations"][-1]["current"] = evaluate(
                            model, vae, val_loader, sampler, output, step, "current", args, writer)
                    write_json(output / "suite.json", status)
        final = status["evaluations"][-1]
        if any(final[key]["step"] != args.steps for key in ("ema", "current")):
            raise RuntimeError("Missing final current/EMA evaluation")
        status.update(status="passed", exit_code=0, optimizer_updates=step)
    except Exception as error:
        status.update(status="failed", exit_code=1, error=repr(error))
        raise
    finally:
        status["elapsed_seconds"] = time.monotonic() - started
        write_json(output / "suite.json", status)
        write_report(output, status)
        # Avoid embedding or copying multi-GB weights into the report archive.
        package_results(output)
    return 0


def write_report(output, status):
    import base64
    import html
    parts = ['<!doctype html><meta charset="utf-8"><title>Original REPA</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto}img{max-width:100%}td,th{padding:8px;border:1px solid #ccc}</style>',
             '<h1>Original REPA / SiT-B: Burst report</h1>',
             '<p>Official SiT, SILoss and Euler sampler. Single-device raw-image adapter; '
             'shared VAE/input transform, batch64 and BF16. This is not a reproduction of the paper\'s XL headline score.</p>',
             '<pre>' + html.escape(json.dumps(status, indent=2)) + '</pre>',
             '<table><tr><th>Update</th><th>EMA FID</th><th>Current FID</th></tr>']
    for row in status['evaluations']:
        parts.append(f"<tr><td>{row['ema']['step']}</td><td>{row['ema']['fid']:.4f}</td><td>{row.get('current', {}).get('fid', '')}</td></tr>")
    parts.append('</table>')
    if status['evaluations']:
        for weights, result in status['evaluations'][-1].items():
            path = output / result['sample_grid']
            if path.is_file():
                parts.append('<h2>' + weights + '</h2><img src="data:image/png;base64,' +
                             base64.b64encode(path.read_bytes()).decode() + '">')
    (output / 'report.html').write_text('\n'.join(parts))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="SiT-B/2", choices=["SiT-B/2", "SiT-L/2", "SiT-XL/2"])
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--proj-coeff", type=float, default=.5)
    parser.add_argument("--validation-every", type=int, default=10000)
    parser.add_argument("--checkpoint-every", type=int, default=10000)
    parser.add_argument("--save-samples", type=int, default=64)
    parser.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
