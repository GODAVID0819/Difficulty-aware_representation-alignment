"""ImageNet PFT-B/2, shared 20k uniform REPA warmup and four matched-budget forks."""
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import warnings

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
import yaml

from diffusion_alignment.flow import denoising_losses, interpolate, sample_patch_times
from diffusion_alignment.models import REPAPatchForcingDiT
from diffusion_alignment.repa import DinoV2Teacher, repa_loss
from models.autoencoder import VAE_F8D4
from input_data import OUT, TrainingImages

PLAN = yaml.safe_load((OUT/"plan.yaml").read_text())
ASSETS = Path(os.environ["REPRO_WORK"])/"assets"
STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2))
    tmp.replace(path)


def model(compiled):
    return REPAPatchForcingDiT(input_size=32, patch_size=2, in_channels=4, hidden_size=768,
                               depth=12, num_heads=12, encoder_depth=8, projector_dim=2048,
                               z_dim=768, num_classes=1000, compile=compiled)


def vae_inputs(device):
    cfg = PLAN["vae"]
    vae = VAE_F8D4().eval().requires_grad_(False)
    vae.load_state_dict(torch.load(ASSETS/cfg["checkpoint"], weights_only=True, map_location="cpu"))
    path = ASSETS/cfg["normalization_stats"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["normalization_stats_sha256"]:
        raise ValueError("Latent normalization stats mismatch")
    stats = torch.load(path, weights_only=True, map_location=device)
    return vae.to(device), stats["latents_bias"].reshape(1,4,1,1), stats["latents_scale"].reshape(1,4,1,1)


@torch.no_grad()
def weights(policy, logvar, t):
    if policy in ("warmup", "uniform"):
        return None
    score = F.avg_pool2d(logvar.float(), 2).flatten(1)
    if policy == "random":
        score = torch.rand_like(score)
    order = t.argsort(dim=1, stable=True)
    groups = score.gather(1, order).reshape(len(t), 16, 16)
    ranks = groups.argsort(dim=-1, stable=True).argsort(dim=-1)
    selected = ranks < 8 if policy == "easy" else ranks >= 8
    return torch.empty_like(score).scatter_(1, order, 2.0 * selected.flatten(1).float())


def restore(stage, directory, net, ema, opt, lr, world, rank):
    paths = sorted(directory.glob("step-*.pt"), reverse=True)
    if not paths and stage != "warmup":
        paths = [OUT/"warmup/step-020000.pt"]
    for path in paths:
        try:
            state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            step = state["step"]
            if path.name != f"step-{step:06}.pt" or state["stage"] != path.parent.name:
                raise ValueError("Checkpoint metadata mismatch")
            if state["world"] != world:
                raise ValueError("GPU count changed across resume")
            net.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            opt.load_state_dict(state["optimizer"])
            lr.load_state_dict(state["scheduler"])
            cpu, gpu = state["rng"][rank]
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu)
            if state["data_offset"] != step*256 or lr.last_epoch != step:
                raise ValueError("Inconsistent checkpoint position")
            return step
        except (RuntimeError, ValueError, EOFError, OSError) as err:
            warnings.warn(f"Could not restore {path}: {err}")
    if paths:
        raise RuntimeError(f"No valid checkpoint for {stage}")
    return 0


def save(step, stage, directory, net, ema, opt, lr, world, rank):
    rng = [None]*world
    dist.all_gather_object(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()))
    if rank == 0:
        path = directory/f"step-{step:06}.pt"
        tmp = path.with_suffix(".partial")
        torch.save(dict(step=step, stage=stage, world=world, data_offset=step*256, model=net.state_dict(),
                        ema=ema.state_dict(), optimizer=opt.state_dict(), scheduler=lr.state_dict(), rng=rng), tmp)
        tmp.replace(path)
        for old in sorted(directory.glob("step-*.pt"))[:-2]:
            if int(old.stem.split("-")[-1]) % 10000:
                old.unlink()
    dist.barrier()


def run(stage):
    if stage not in ("warmup","uniform","hard","easy","random"):
        raise ValueError(stage)
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda",rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(2025)
    directory = OUT/stage
    directory.mkdir(exist_ok=True)
    net = model(True).to(device).train()
    ema = model(False).to(device).eval().requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    trainable = [p for p in net.parameters() if p.requires_grad]
    ema_params = [q for p,q in zip(net.parameters(), ema.parameters()) if p.requires_grad]
    ddp = DDP(net, device_ids=[rank], gradient_as_bucket_view=True)
    vae, bias, scale = vae_inputs(device)
    teacher = DinoV2Teacher(hub_repo=str(ASSETS.parent/"torch/hub/facebookresearch_dinov2_main"),
                            checkpoint=str(ASSETS/"dinov2_vitb14_pretrain.pth")).to(device).eval()
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0)
    lr = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.,s/1000))
    torch.manual_seed(2025+rank)
    step = restore(stage, directory, net, ema, opt, lr, world, rank)
    target = 20000 if stage=="warmup" else 100000
    cap = torch.cuda.get_device_properties(rank).total_memory/2**30
    micro = int(os.environ.get("PFT_MICRO", 64 if cap>=70 else 16))
    if (directory/"microbatch.txt").exists():
        micro = min(micro, int((directory/"microbatch.txt").read_text()))
    if micro < 1 or 256 % (micro*world):
        raise ValueError((micro,world))
    accum = 256//(micro*world)
    data = TrainingImages()
    loader = DataLoader(data, batch_size=micro, sampler=data.sampler(step, rank, world, 2025),
                        num_workers=4, prefetch_factor=2, pin_memory=True,
                        generator=torch.Generator().manual_seed(2025+rank))
    batches = iter(loader)
    recipe = dict(stage=stage, resumed_step=step, target=target, gpu=torch.cuda.get_device_name(rank),
                  global_batch=256, gpu_count=world, microbatch=micro, accumulation_steps=accum,
                  block=net.encoder_depth, ema=0.9999, training_images=len(data), vae=PLAN["vae"])
    if rank==0:
        print(json.dumps(recipe),flush=True)
        write_json(directory/"launch.json", recipe)
    deadline = int(os.environ.get("SLURM_JOB_END_TIME",0))
    from assess import evaluate_checkpoint, final_metrics
    while True:
        if step and step%10000==0 and not (directory/f"val-{step:06}.json").exists():
            with torch.random.fork_rng(devices=[rank]):
                evaluate_checkpoint(step, directory, ema, vae, bias, scale, rank, world)
        if step == target:
            if stage!="warmup":
                final_metrics(directory, ema, vae, bias, scale, rank, world, deadline)
            if rank==0:
                write_json(directory/"done.json", dict(step=step,checkpoint=f"step-{step:06}.pt"))
            break
        opt.zero_grad(set_to_none=True)
        totals = torch.zeros(3,device=device)
        for i in range(accum):
            image, y = next(batches)
            image, y = image.to(device,non_blocking=True), y.to(device,non_blocking=True)
            with ddp.no_sync() if i+1<accum else nullcontext():
                with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
                    z = (vae.encode(image).sample().float()-bias)*scale
                    targets = teacher(image)
                noise = torch.randn_like(z)
                t = sample_patch_times(len(y),256,device)
                xt, u = interpolate(z,noise,t,2)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    v, logvar, features = ddp(xt,t,y,return_uncertainty=True,return_z=True)
                mse,nll = denoising_losses(v,u,logvar)
                alignment = repa_loss(features,targets,weights(stage,logvar,t))
                ((mse+.01*nll+.5*alignment)/accum).backward()
                totals += torch.stack((mse,nll,alignment)).detach()/accum
        norm = torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, trainable, 1.-.9999)
        step += 1
        dist.all_reduce(totals)
        if rank==0:
            values = (totals/world).tolist()
            print(f"step={step} images={step*256} mse={values[0]:.6f} nll={values[1]:.6f} repa={values[2]:.6f} grad_norm={norm.item():.4f}",flush=True)
        stopping = torch.tensor(int(STOP or (deadline and time.time()>=deadline-240)),device=device)
        dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
        if step%1000==0 or stopping.item():
            save(step,stage,directory,net,ema,opt,lr,world,rank)
        if stopping.item():
            break
    dist.destroy_process_group()


if __name__ == "__main__":
    signal.signal(signal.SIGUSR1,stop)
    signal.signal(signal.SIGTERM,stop)
    run(sys.argv[1])
