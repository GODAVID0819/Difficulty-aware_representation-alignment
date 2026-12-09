"""EMA validation and paired, restartable ADM FID-50k."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader

from diffusion_alignment.data import ImageNetFolderDataset
from diffusion_alignment.flow import interpolate
from metrics.spatial_metrics import metric_lds
from patch_flow.integrators import DualLoopSampler, EulerPF

ROOT = Path(__file__).resolve().parent
ARMS = ("uniform","hard","easy","random")
TIMES = (.25,.5,.75)
METRICS = ("velocity_mse","difficulty_pearson","block4_lds","block8_lds")


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def compare(step):
    with (ROOT/"comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = {arm: ROOT/arm/f"paired-{step:06}.npz" for arm in ARMS}
        if not all(p.exists() for p in paths.values()):
            return
        arms = {}
        for arm,path in paths.items():
            with np.load(path) as f:
                ids, values = f["ids"], f["values"]
            if arms:
                np.testing.assert_array_equal(ids, ref_ids)
            ref_ids = ids
            arms[arm] = values
        rng = np.random.default_rng(6222)
        draws = rng.integers(0,len(ref_ids),size=(2000,len(ref_ids)))
        contrasts = {}
        for a,b in [("hard","uniform"),("easy","uniform"),("random","uniform"),("hard","easy")]:
            delta = arms[a]-arms[b]
            boots = np.stack([delta[chunk].mean(1) for chunk in np.array_split(draws,40)]).reshape(-1,3,4)
            contrasts[f"{a}_minus_{b}"] = dict(mean=delta.mean(0).tolist(),
                image_bootstrap_95pct=np.quantile(boots,[.025,.975],axis=0).tolist())
        atomic_json(ROOT/f"comparison-{step:06}.json",dict(times=TIMES,metrics=METRICS,contrasts=contrasts))


@torch.inference_mode()
def evaluate_checkpoint(step, directory, ema, vae, bias, scale, rank, world):
    val = ImageNetFolderDataset("/imagenet/val",train=False)
    assert len(val)==50000 and np.array_equal(np.asarray(val.images.targets),np.repeat(np.arange(1000),50))
    rng = np.random.default_rng(6221)
    ids = rng.permutation(len(val))[:5120]
    dev = bias.device
    def loader(indices):
        return DataLoader(val, sampler=indices.tolist(), batch_size=32, num_workers=1)
    def encode(batch):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return (vae.encode(batch["image"].to(dev)).sample().float()-bias)*scale
    torch.cuda.manual_seed(1234+rank)
    sums = torch.zeros(8,device=dev)
    for batch in loader(ids[rank::world]):
        z = encode(batch)
        noise, y = torch.randn_like(z), batch["label"].to(dev)
        for j in range(8):
            t = z.new_full((len(z),256),(j+.5)/8)
            xt,u = interpolate(z,noise,t,2)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                v = ema(xt,t,y)
            sums[j] += len(z)*F.mse_loss(v.float(),u)
    dist.all_reduce(sums)
    metrics = dict(step=step,weights="ema",images=5120,mse_by_time=(sums/5120).tolist(),
                   times=[(j+.5)/8 for j in range(8)])
    if step in (20000,30000,50000,100000):
        ids = 50*np.arange(1000)+np.random.default_rng(6221).integers(0,50,1000)
        values = []
        block = {}
        hooks = [ema.blocks[i-1].register_forward_hook(lambda m,a,out,k=i: block.__setitem__(k,out)) for i in (4,8)]
        torch.cuda.manual_seed(93001+rank)
        try:
            for batch in loader(ids[rank::world]):
                z = encode(batch)
                noise, y = torch.randn_like(z), batch["label"].to(dev)
                results = []
                for level in TIMES:
                    t = z.new_full((len(z),256),level)
                    xt,u = interpolate(z,noise,t,2)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        v,logvar = ema(xt,t,y,return_uncertainty=True)
                    error = F.avg_pool2d((v.float()-u).square().mean(1),2).flatten(1)
                    score = F.avg_pool2d(logvar.float(),2).flatten(1)
                    corr = F.cosine_similarity(error-error.mean(1,keepdim=True),score-score.mean(1,keepdim=True))
                    results.append(torch.stack((error.mean(1),corr,metric_lds(block[4].float(),16,16),
                                                 metric_lds(block[8].float(),16,16)),dim=-1))
                values.append(torch.stack(results,dim=1).cpu().numpy())
        finally:
            for hook in hooks:
                hook.remove()
        parts = [None]*world
        dist.all_gather_object(parts,(ids[rank::world],np.concatenate(values)))
        if rank==0:
            indices, rows = map(np.concatenate,zip(*parts))
            order = indices.argsort()
            rows = rows[order]
            if not np.isfinite(rows).all():
                raise ValueError("Nonfinite diagnostic")
            path = directory/f"paired-{step:06}.npz"
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp,ids=indices[order],values=rows)
            tmp.replace(path)
            metrics["paired"] = dict(images=1000,times=TIMES,metrics=METRICS,means=rows.mean(0).tolist())
            compare(step)
    if rank==0:
        atomic_json(directory/f"val-{step:06}.json",metrics)
    dist.barrier()


@torch.inference_mode()
def final_metrics(directory, ema, vae, bias, scale, rank, world, deadline):
    for name,sampler,steps in [("euler",EulerPF(),100),("dual",DualLoopSampler(p=.4,n_inner=4),25)]:
        out = directory/"samples"/name
        out.mkdir(parents=True,exist_ok=True)
        score = out/"fid.json"
        if score.exists():
            continue
        times = torch.linspace(0,1,steps+1,device=bias.device)
        for group in range(0,50000,64*world):
            stop = torch.tensor(int(bool(deadline) and time.time()>deadline-240), device=bias.device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                dist.destroy_process_group()
                raise SystemExit(0)
            start = group+rank*64
            if start>=50000:
                continue
            n = min(64,50000-start)
            path = out/f"rgb-{start:05}.npy"
            if path.exists() and np.load(path,mmap_mode="r").shape==(n,256,256,3):
                continue
            gen = torch.Generator(device=bias.device).manual_seed(start//64)
            z = torch.randn(n,4,32,32,device=bias.device,generator=gen)
            y = torch.randint(1000,(n,),device=bias.device,generator=gen)
            images = []
            for i in range(0,n,8):
                latent = sampler(model=ema,x=z[i:i+8],y=y[i:i+8],timesteps=times,progress=False,cfg_scale=1.)
                rgb = vae.decode(latent/scale+bias).sample
                if not torch.isfinite(rgb).all():
                    raise ValueError("Nonfinite decoded samples")
                images.append((127.5*rgb+128).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy())
            tmp = path.with_suffix(".partial.npy")
            np.save(tmp,np.concatenate(images))
            tmp.replace(path)
        dist.barrier()
        env = dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2")
        command = [str(ROOT/"adm/env/bin/python"), str(ROOT/"adm/score.py"), str(out)]
        subprocess.run([*command,"extract",str(rank),str(world)], cwd=ROOT/"adm",env=env,check=True)
        dist.barrier()
        if rank==0:
            subprocess.run([*command,"score"], cwd=ROOT/"adm",env=env,check=True)
        dist.barrier()
    if rank==0:
        atomic_json(directory/"fid50k.json",{s:json.loads((directory/"samples"/s/"fid.json").read_text())
                                            for s in ("euler","dual")})
        with (ROOT/"comparison.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if all((ROOT/a/"fid50k.json").exists() for a in ARMS):
                atomic_json(ROOT/"summary.json",{a:json.loads((ROOT/a/"fid50k.json").read_text()) for a in ARMS})
