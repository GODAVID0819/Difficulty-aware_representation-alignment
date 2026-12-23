"""Coupled A, M, C denoising. The generation path has no target image input."""
from io import BytesIO
from itertools import groupby
import math

import numpy as np
from PIL import Image
import torch

import driver as job
from paths import generator_for, add_noise


def pack_endpoints(left, right):
    """One row per pair, middle slot is the exact retrieval midpoint."""
    return torch.stack([left, torch.lerp(left,right,.5), right],dim=1)


def continuations(packed, seeds, pair_ids, start, net, steps, final_noise):
    """Batch independent paths. The three slots in a row share all noise draws."""
    batch, slots = packed.shape[:2]
    assert slots == 3 and len(seeds) == len(pair_ids) == batch
    device = packed.device
    dtype = packed.dtype
    def streams(k):
        return [generator_for(device,s,p,k) for s,p in zip(seeds,pair_ids)]
    x = torch.stack([add_noise(z,start,g) for z,g in zip(packed,streams(1))]).double()
    generators = streams(2)
    labels = torch.full((batch*slots,),job.PLAN["conditioning"],device=device,dtype=torch.long)
    times = torch.linspace(start,final_noise,steps,dtype=torch.float64).tolist()+[0.]
    # Vectorized version of paths.reverse_sde, with the original generator per triple.
    for t,next_t in zip(times,times[1:]):
        ts = torch.full((batch*slots,),t,device=device,dtype=dtype)
        v = net(x.flatten(0,1).to(dtype),ts,labels)
        if not torch.is_tensor(v):
            v = v[0]
        assert v.shape == x.flatten(0,1).shape
        x = x + (next_t-t)*((2-t)*v.double().view_as(x)+x)
        if next_t:
            dw = torch.stack([torch.randn((1,*x.shape[2:]),generator=g,device=device,
                                          dtype=x.dtype) for g in generators])
            x = x + math.sqrt(2*t*(t-next_t))*dw
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite latent")
    return x.to(dtype)


def endpoints(space, cases, read):
    """Only A and C are taken from the previously verified retrieval tensors."""
    ids = sorted({c[k] for c in cases for k in ("a","c")})
    table = {i:torch.from_numpy(read(space,i)) for i in ids}
    left,right = [torch.stack([table[c[k]] for c in cases]) for k in ("a","c")]
    return pack_endpoints(left,right)


def strip(trio):
    buf = BytesIO()
    assert trio.shape == (3,256,256,3) and trio.dtype == np.uint8
    Image.fromarray(np.concatenate(trio,axis=1)).save(buf,format="PNG")
    return buf.getvalue()


def generate(pending):
    from adapters import VAE, rae_codec, raev2_codec, ready
    from study import load_denoiser
    from examples import feature
    makers = dict(vae=VAE,rae=rae_codec,raev2=raev2_codec)
    cfg = job.PLAN
    for space,tasks in groupby(pending,key=lambda q:q[0]):
        limit = cfg["per_proc_batch_size"][space]
        z = endpoints(space,job.CASES,feature).cuda()
        print(space,"endpoint tensors",tuple(z.shape),flush=True)
        codec = ready(makers[space](),"cuda")
        for variant,items in groupby(tasks,key=lambda q:q[1]):
            net = None if variant=="direct" else ready(load_denoiser(variant),"cuda")
            for start,group in groupby(items,key=lambda q:q[4]):
                group = list(group)
                size = limit//3
                for i in range(0,len(group),size):
                    part = group[i:i+size]
                    ids = [q[2] for q in part]
                    batch = z[ids]
                    # Use only endpoint IDs in random stream keys, independent of B and sharding.
                    keys = [job.CASES[k]["a"]*len(job.IMAGES)+job.CASES[k]["c"] for k in ids]
                    seeds = [q[3] for q in part]
                    if net is not None:
                        batch = continuations(batch,seeds,keys,start,net,cfg["steps"],cfg["final_noise"])
                    rgb = codec.decode(batch.flatten(0,1))
                    if not torch.isfinite(rgb).all():
                        raise ValueError("Nonfinite decoded image")
                    arrays = rgb.clamp(0,1).permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
                    for k,task in enumerate(part):
                        job.write_shard(task,strip(arrays[3*k:3*k+3]))
                    print(space,variant,"t",start,"saved",len(part),"triples",
                          "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
                    del batch,rgb,arrays
            del net
        del z,codec
        torch.cuda.empty_cache()
