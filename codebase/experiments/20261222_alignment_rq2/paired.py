"""Matched short continuations from the same checkpoint in each latent space."""
from pathlib import Path
from io import BytesIO
import random
import json
import os
import gc
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ledger import DATA, config, book, candidates, directory, receipt, checksum
from probe import run_model
from adapters import VAE, ready, rae_codec, rae_dit, sit_model
from paths import generator_for
from diffusion_alignment.models.sit import build_mlp
from utils import center_crop_arr


def records(c):
    # Keep only the selected lines. Check the signed manifest, including order.
    f = c["train"]
    indices = random.Random(f["seed"]).sample(range(1281167), f["global_batch"]*f["updates"])
    pos = {i:k for k,i in enumerate(indices)}
    selected = [None]*len(indices)
    offset = 0
    for path in sorted(DATA.glob("train-?????.json")):
        spec = json.loads(path.read_bytes())
        raw = path.with_suffix(".images.jsonl").read_bytes()
        if book.sha(raw) != spec["manifest_sha256"]:
            raise ValueError(f"Manifest changed: {path}")
        lines = raw.splitlines()
        assert len(lines)==spec["sample_count"]
        for n,line in enumerate(lines,offset):
            if n in pos:
                item = json.loads(line)
                assert item["path"].startswith("imagenet/train/") and 0<=item["label"]<1000
                selected[pos[n]] = ("/"+item["path"],item["label"],item["sha256"])
        offset += len(lines)
    assert all(selected)
    digest = book.sha(book.encode(selected))
    print("Matched training sample",len(selected),digest,flush=True)
    return selected,digest


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        path,label,digest = self.rows[i]
        raw = Path(path).read_bytes()
        if book.sha(raw)!=digest:
            raise ValueError(f"Image changed: {path}")
        with Image.open(BytesIO(raw)) as im:
            x = center_crop_arr(np.asarray(im.convert("RGB")),256)
        return torch.from_numpy(x.copy()).permute(2,0,1),label


def save(c,m,name,state):
    folder = directory(c,m)
    folder.mkdir(exist_ok=True,parents=True)
    p = folder/name
    tmp = p.with_suffix(".partial")
    state.update(sig=c["sig"],model=m)
    with tmp.open("wb") as fp:
        torch.save(state,fp)
        fp.flush()
        os.fsync(fp.fileno())
    obj = dict(model=m,sig=c["sig"],step=state["step"],bytes=tmp.stat().st_size,
               sha256=checksum(tmp),data=state["data"])
    tmp.replace(p)
    book.atomic(p.with_suffix(".json"),book.encode(obj))
    print("Saved",m,name,obj["step"],flush=True)


def restore(c,m,data):
    for step,slot in candidates(c,m):
        if not receipt(c,m,slot,deep=True):
            print("Invalid resume checkpoint",m,slot,flush=True)
            continue
        state = torch.load(directory(c,m)/slot,map_location="cpu",mmap=True,weights_only=True)
        assert (state["sig"],state["model"],state["step"],state["data"]) == (c["sig"],m,step,data)
        return state


def denoiser(m):
    return (rae_dit() if m.startswith("rae_") else sit_model("vanilla")).eval()


def objective(net, head, tap, z, features, y, u, eps, weight):
    t = u[:,None,None,None]
    noisy = (1-t)*z + t*eps
    tap.clear()
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=z.is_cuda):
        out = net(noisy,u,y)
        velocity = out if torch.is_tensor(out) else out[0]
        h, = tap
        tap.clear()
        # The diagnostic projector in the off arm cannot update the backbone.
        pred = head(h if weight else h.detach())
    target = features.flatten(2).transpose(1,2)
    assert pred.shape==target.shape and velocity.shape==z.shape
    diffusion = F.mse_loss(velocity.float(),eps-z)
    align = 1-F.cosine_similarity(pred.float(),target.float(),dim=-1).mean()
    return diffusion+weight*align, diffusion.detach(),align.detach()


def train(c,m,rows,digest,device):
    f = c["train"]
    space,arm = m.split("_")
    weight = f["align"][arm]
    torch.manual_seed(f["seed"])
    teacher = ready(rae_codec(),device)
    codec = teacher if space=="rae" else ready(VAE(),device)
    # Eval disables implicit label dropout. Masks are drawn by explicit update ID.
    net = denoiser(m).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    assert params and params[0].dtype==torch.float32
    torch.manual_seed(f["seed"])
    head = build_mlp(1152,f["projector_width"],768).to(device)
    opt = torch.optim.AdamW([*params,*head.parameters()],lr=f["lr"],weight_decay=f["wd"],
                            betas=tuple(f["betas"]),eps=f["eps"],fused=True)
    history = []
    start = 0
    state = restore(c,m,digest)
    if state:
        start = state["step"]
        history = state["history"]
        net.load_state_dict(state["net"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        ema = {k:v.to(device) for k,v in state["ema"].items()}
        del state
    else:
        ema = {k:v.detach().clone() for k,v in net.state_dict().items()}
    names = [n for n,p in net.named_parameters() if p.requires_grad]
    moving = [ema[k] for k in names]
    tap = []
    handle = net.blocks[f["block"]-1].register_forward_hook(lambda module,args,out:tap.append(out))
    print("Train",m,"from",start,"lambda",weight,"parameters",sum(p.numel() for p in params),flush=True)
    loader = DataLoader(Images(rows[start*f["global_batch"]:]), batch_size=f["micro_batch"],
                        shuffle=False,num_workers=f["workers"],prefetch_factor=f["prefetch"],
                        pin_memory=True,drop_last=False)
    batches = iter(loader)
    for step in range(start+1,f["updates"]+1):
        tic = time.monotonic()
        opt.zero_grad(set_to_none=True)
        draws = [generator_for(device,f["seed"],step,k) for k in (11,12,13)]
        stats = torch.zeros(4,device=device)
        for _ in range(f["accumulate"]):
            x,y = next(batches)
            x = x.to(device,non_blocking=True).float().div_(255.)
            y = y.to(device,non_blocking=True)
            assert len(x)==f["micro_batch"]
            with torch.no_grad():
                features = teacher.encode(x).float()
                z = features if space=="rae" else codec.encode(x).float()
            t = torch.rand(len(x),device=device,generator=draws[0])
            null = torch.rand(len(x),device=device,generator=draws[1]) < f["drop"]
            y = y.masked_fill(null,c["null_label"])
            eps = torch.randn(z.shape,device=device,generator=draws[2])
            loss,mse,align = objective(net,head,tap,z,features,y,t,eps,weight)
            (loss/f["accumulate"]).backward()
            stats += torch.stack([mse,align,t.mean(),null.float().mean()])/f["accumulate"]
        grad = torch.nn.utils.clip_grad_norm_(params,f["clip"],error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(head.parameters(),f["clip"],error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(moving,params,1.-f["ema"])
        mse,align,t_mean,null_rate = stats.tolist()
        row = dict(model=m,step=step,mse=mse,alignment=align,t_mean=t_mean,null_rate=null_rate,
                   lambda_repa=weight,grad_norm=grad.item(),seconds=time.monotonic()-tic,
                   peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        print(book.encode(row).decode(),flush=True)
        history.append(row)
        if step%f["checkpoint_every"]==0 or step==f["updates"]:
            book.csv_file(directory(c,m)/"history.csv",history)
            if step < f["updates"]:
                slot = (step//f["checkpoint_every"])%2
                save(c,m,f"resume{slot}.pt",dict(step=step,data=digest,history=history,
                        net=net.state_dict(),ema=ema,head=head.state_dict(),opt=opt.state_dict()))
            else:
                save(c,m,"ema.pt",dict(step=step,data=digest,history=history,ema=ema))
    handle.remove()


def evaluate(c,m,device):
    state = torch.load(directory(c,m)/"ema.pt",weights_only=True,map_location="cpu",mmap=True)
    assert state["sig"]==c["sig"] and state["model"]==m and state["step"]==c["train"]["updates"]
    net = denoiser(m)
    net.load_state_dict(state["ema"],strict=True,assign=True)
    codec = ready(rae_codec() if m.startswith("rae_") else VAE(),device)
    run_model(c,m,ready(net,device),codec,device)


def main():
    c = config()
    print(c["sig"],flush=True)
    torch.backends.cuda.matmul.allow_tf32 = c["tf32"]
    torch.backends.cudnn.allow_tf32 = c["tf32"]
    device = torch.device("cuda")
    data = None
    for m in c["models"]:
        if not receipt(c,m,"ema.pt",deep=True):
            if data is None:
                data = records(c)
            torch.cuda.reset_peak_memory_stats()
            train(c,m,*data,device)
            gc.collect()
            torch.cuda.empty_cache()
            assert receipt(c,m,"ema.pt",deep=True)
    for m in c["models"]:
        if not all(book.read(c,j) for j in book.tasks(c,[m])):
            evaluate(c,m,device)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

