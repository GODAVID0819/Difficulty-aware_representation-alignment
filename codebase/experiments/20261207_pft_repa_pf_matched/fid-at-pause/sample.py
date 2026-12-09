"""Score frozen EMA snapshots at the training pause on the primary endpoint."""
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import torch
from patch_flow.integrators import EulerPF
from train import model, vae_inputs

OUT=Path(__file__).resolve().parent

@torch.inference_mode()
def sample(arm):
    entry=json.loads((OUT/"snapshots.json").read_text())[arm]
    state=torch.load(OUT/f"{arm}.pt",weights_only=True,mmap=True,map_location="cpu")
    assert state["step"]==entry["step"] and state["stage"]==arm
    with torch.device("meta"):
        ema=model(False)
    ema.load_state_dict(state["ema"],strict=True,assign=True)
    ema=ema.cuda().eval()
    del state
    vae,bias,scale=vae_inputs(torch.device("cuda"))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    times=torch.linspace(0,1,101,device="cuda")
    sampler=EulerPF()
    out=OUT/arm
    out.mkdir(exist_ok=True)
    print(f"{arm} EMA step {entry['step']}, {torch.cuda.get_device_name()}, 50000 EulerPF 100 NFE",flush=True)
    for start in range(0,50000,64):
        size=min(64,50000-start)
        path=out/f"rgb-{start:05}.npy"
        if path.exists():
            old=np.load(path,mmap_mode="r")
            if old.shape==(size,256,256,3) and old.dtype==np.uint8:
                continue
        gen=torch.Generator(device="cuda").manual_seed(start//64)
        z=torch.randn(size,4,32,32,device="cuda",generator=gen)
        y=torch.randint(1000,(size,),device="cuda",generator=gen)
        images=[]
        for i in range(0,size,8):
            latent=sampler(model=ema,x=z[i:i+8],y=y[i:i+8],timesteps=times,progress=False,cfg_scale=1.)
            rgb=vae.decode(latent/scale+bias).sample
            if not torch.isfinite(rgb).all():
                raise RuntimeError("Nonfinite decoded pixels")
            images.append((127.5*rgb+128).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy())
        tmp=path.with_suffix(".partial.npy")
        np.save(tmp,np.concatenate(images))
        tmp.replace(path)
        if (start//64)%16==0:
            print(f"{time.ctime()} RGB samples {start+size}/50000",flush=True)

if __name__=="__main__":
    sample(sys.argv[1])
