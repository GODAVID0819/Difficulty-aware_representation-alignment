"""Inference only. Reads the user's selected plan, never writes training weights."""
from collections import OrderedDict
from io import BytesIO
from itertools import groupby
import os

import torch
from PIL import Image
from torch.nn import functional as F

import ledger as book
from adapters import ready, resnet, VAE, rae_codec, raev2_codec
from study import load_pair, batched, load_denoiser, group_scores, classify
from paths import add_noise, reverse_sde, generator_for, unit
from geometry import (rms, interpolate, translate_pair, local_edit, square_mask, spill,
                      matched_time, coupled_sde, layer_stats)


def masks(cfg,case,p,device):
    fields={}
    if not case["controls"] or "patch" not in cfg["controls"]:
        return fields
    grid=cfg["mask_grid"]
    side=cfg["mask_side"]
    for name,coords in case["masks"].items():
        if name=="random":
            coords=torch.randint(grid-side+1,(2,),generator=generator_for("cpu",cfg["mask_seed"],p,3)).tolist()
        fields["patch_"+name]=square_mask(grid,*coords,side,device)
    return fields


def build_inputs(cfg,task,source,ends,codec):
    space,m,p,s,t=task
    case=cfg["cases"][p]
    entries=book.layout(cfg,task)
    x,y=ends
    device=x.device
    grid=cfg["grid"]
    raw=interpolate(*source,grid,"linear")
    linear=interpolate(x,y,grid,"linear")
    table={("linear",a):v for a,v in zip(grid,linear)}
    alternatives={}
    fields=masks(cfg,case,p,device)
    if m=="direct":
        baked=batched(codec.encode,raw,cfg["batch_limit"])
        for i,a in enumerate(grid):
            table["pixels",a]=table["encode_blend",a]=baked[i]
            alternatives["pixels",a]=raw[i]
    if case["controls"]:
        for mode in ("radial","slerp"):
            if mode in cfg["controls"]:
                sub=cfg["control_grid"]
                table.update({(mode,a):v for a,v in zip(sub,interpolate(x,y,sub,mode))})
        for field,mask in fields.items():
            f=cfg["patch_fraction"]
            table[field,f]=local_edit(x,y,mask,f)
        if t and "small" in cfg["controls"]:
            f=cfg["fraction"]
            perturb=unit(torch.randn(x.shape,device=device,dtype=x.dtype,
                                     generator=generator_for(device,s,p,0)))*(y-x).norm()*f
            table["a_toward",f]=torch.lerp(x,y,f)
            table["b_toward",1-f]=torch.lerp(y,x,f)
            table["a_random",None]=x+perturb
            table["b_random",None]=y+perturb
    z=torch.stack([table["linear",a] if mode in ("label_a","label_b","snr") else table[mode,a]
                   for mode,a in entries])
    cond={"label_a":case["classes"][0],"label_b":case["classes"][1]}
    labels=torch.tensor([cond.get(k,1000) for k,_ in entries],device=device)
    starts=torch.full((len(z),),t,dtype=torch.float64,device=device)
    if any(k=="snr" for k,a in entries):
        idx=[i for i,(k,a) in enumerate(entries) if k=="snr"]
        target=(cfg["snr_reference_rms"]*(1-t)/t)**2
        starts[idx]=matched_time(rms(z[idx]),target)
    return entries,z,labels,starts,raw,alternatives,fields


def denoise(cfg,task,net,z,labels,starts,entries):
    _,_,p,s,t=task
    if not t:
        return z
    def rng(k):
        return generator_for(z.device,s,p,k)
    out=torch.empty_like(z)
    for adjusted in (False, True):
        indices=[i for i,(mode,a) in enumerate(entries) if (mode=="snr")==adjusted]
        limit=cfg["batch_limit"]
        for start in range(0,len(indices),limit):
            ids=indices[start:start+limit]
            clean=z[ids]
            y=labels[ids]
            def velocity(zt,ts):
                v=net(zt,ts,y)
                return v if torch.is_tensor(v) else v[0]
            if adjusted:
                result=coupled_sde(velocity,clean,starts[ids],cfg["steps"],cfg["final_noise"],rng(1),rng(2))
            else:
                noisy=add_noise(clean,t,rng(1))
                result=reverse_sde(velocity,noisy,t,cfg["steps"],cfg["final_noise"],rng(2))
            out[ids]=result
    return out


def dino(device):
    hub=book.WORK/"torch/hub/facebookresearch_dinov2_main"
    net=torch.hub.load(str(hub),"dinov2_vitb14",source="local",pretrained=False)
    state=torch.load(book.WORK/"assets/dinov2_vitb14_pretrain.pth",map_location="cpu",weights_only=True)
    net.load_state_dict(state,strict=True)
    return ready(net,device)


def probe_layers(cfg,task,model,teacher,z,raw):
    """Use identical fixed noisy inputs in both SiTs and clean pixel blends in DINO."""
    _,_,p,s,t=task
    if not book.need_layers(cfg,task):
        return []
    from torchvision.transforms.functional import normalize
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    clean=normalize(raw,IMAGENET_DEFAULT_MEAN,IMAGENET_DEFAULT_STD)
    clean=F.interpolate(clean,224,mode="bicubic",align_corners=False)
    ref=teacher.forward_features(clean)["x_norm_patchtokens"]
    grid=cfg["grid"]
    x=add_noise(z[:len(grid)],t,generator_for(z.device,s,p,1))
    times=x.new_full((len(x),),t)
    features=model.forward_features(x,times,torch.full_like(times,1000,dtype=torch.long),
                                    encoder_depths=sorted(cfg["layers"]),proj=False)
    rows=[]
    for layer,tokens in zip(sorted(cfg["layers"]),features,strict=True):
        stats=layer_stats(tokens,grid,ref,cfg["far_distance"])
        for a,(curvature,lds,cka,ca,cb) in zip(grid,stats.tolist(),strict=True):
            rows.append(dict(layer=layer,alpha=a,deviation=curvature,lds=lds,
                             dino_cka=cka,cos_a=ca,cos_b=cb))
    return rows


def strip_bytes(pixels):
    arr=pixels.permute(2,0,3,1).reshape(pixels.shape[2],-1,3)
    buf=BytesIO()
    Image.fromarray(arr.mul(255).round().byte().cpu().numpy()).save(buf,format="PNG")
    return buf.getvalue()


def measurements(cfg,task,entries,z,out,labels,starts,rgb,fields,classifier,center):
    space,m,p,s,t=task
    case=cfg["cases"][p]
    ca,cb=case["classes"]
    logits=batched(lambda x: classify(x,classifier),rgb,cfg["batch_limit"])
    broad=group_scores(logits)
    top=logits.argmax(1).tolist()
    probs=logits.softmax(1)
    # Fine class scores for unrelated/non-pet pairs. Never use a dog/cat margin for those.
    fine=logits[:,cb]-logits[:,ca]
    n=len(cfg["grid"])
    endpoint_b=n-1
    refs=[endpoint_b if k.startswith("b_") else 0 for k,_ in entries]
    lookup={key:i for i,key in enumerate(entries)}
    ref_a=[lookup.get((k,0),0) for k,a in entries]
    ref_b=[lookup.get((k,1),endpoint_b) for k,a in entries]
    weight=z.new_tensor([a if a is not None else float(r==endpoint_b) for (_,a),r in zip(entries,refs)])
    base=torch.lerp(rgb[ref_a],rgb[ref_b],weight[:,None,None,None])
    err=rms(rgb-base)
    ids=[lookup["linear",a] if ("linear",a) in lookup else i for i,(k,a) in enumerate(entries)]
    vals=OrderedDict(latent_rms=rms(z),output_rms=rms(out),
                     distance_from_linear=rms(z-z[ids]),rgb_from_linear=rms(rgb-rgb[ids]),
                     input_shift=rms(z-z[refs]),output_shift=rms(out-out[refs]),
                     rgb_shift=rms(rgb-rgb[refs]),rgb_to_a=rms(rgb-rgb[ref_a]),
                     rgb_to_b=rms(rgb-rgb[ref_b]),blend_error=err,
                     dog_minus_cat=broad[:,0],cat_mass=broad[:,1],dog_mass=broad[:,2],
                     fine_margin=fine,prob_a=probs[:,ca],prob_b=probs[:,cb])
    if case.get("shift"):
        vals["center_error"]=rms(rgb-center)
        vals["double_error"]=rms(rgb-(rgb[0]+rgb[endpoint_b])*.5)
    result=[]
    args=list(zip(entries,labels.tolist(),starts.tolist(),torch.stack(list(vals.values()),1).tolist()))
    for i,((kind,a),label,actual,values) in enumerate(args):
        row=dict(path=kind,alpha=a,label=label,time=actual,top1=top[i],prediction=classifier[2][top[i]],
                 **dict(zip(vals,values)))
        row["margin"]=row["dog_minus_cat"] if case["pet_contrast"] else row["fine_margin"]
        row["snr"]=((1-actual)*row["latent_rms"]/actual)**2 if actual else None
        if kind in fields:
            field=fields[kind]
            for key,delta in [("rgb",rgb[i]-rgb[0]),("latent",out[i]-out[0])]:
                inside,outside,ratio=spill(delta,field).tolist()
                row.update({key+"_inside":inside,key+"_outside":outside,key+"_spill":ratio})
            # Bin squared pixel changes by token distance from the exact edited area.
            coords=torch.cartesian_prod(*(torch.arange(u,device=z.device) for u in field.shape))
            ring=torch.cdist(coords.float(),field.nonzero().float(),p=1).amin(1).long()
            ms=F.avg_pool2d((rgb[i]-rgb[0]).square().mean(0,keepdim=True),
                            rgb.size(-1)//field.size(-1)).flatten()
            row["rings"]=[float(ms[ring==d].mean().sqrt()) for d in range(int(ring.max())+1)]
            row["position"]=field.nonzero().amin(0).tolist()
        if a is None or kind.startswith(("a_","b_","patch_")):
            for key in ["distance_from_linear","rgb_from_linear","blend_error"]:
                row[key]=None
        if kind=="pixels":
            # Pixels bypass the codec. They have no latent output.
            for key in ["latent_rms","input_shift","output_rms","output_shift","distance_from_linear"]:
                row[key]=None
        result.append(row)
    return result



@torch.inference_mode()
def run():
    cfg=book.config()
    rank=int(os.environ.get("LOCAL_RANK","0"))
    if int(os.environ.get("WORLD_SIZE","1"))!=cfg["gpus"]:
        raise RuntimeError("Unexpected number of devices")
    torch.cuda.set_device(rank)
    dev=torch.device("cuda",rank)
    torch.backends.cuda.matmul.allow_tf32=cfg["tf32"]
    torch.backends.cudnn.allow_tf32=cfg["tf32"]
    if os.getenv("RUN_SIGNATURE",cfg["signature"])!=cfg["signature"]:
        raise RuntimeError("Plan or code changed since submission")
    work=[task for task in book.tasks(cfg) if task[2]%cfg["gpus"]==rank and book.read(cfg,task) is None]
    print("Rank",rank,torch.cuda.get_device_name(dev),"remaining",len(work),flush=True)
    if not work:
        return
    net,preprocess,categories=resnet()
    classifier=(ready(net,dev),preprocess,categories)
    for (space,name),batch in groupby(work,lambda q:q[:2]):
        codec=ready({"vae":VAE,"rae":rae_codec,"raev2":raev2_codec}[space](),dev)
        model=None if name=="direct" else ready(load_denoiser(name),dev)
        teacher=None
        for p,group in groupby(batch,lambda q:q[2]):
            case=cfg["cases"][p]
            source,hashes=load_pair(case["classes"],dev)
            if hashes!=[cfg["inputs"][str(c)] for c in case["classes"]]:
                raise ValueError("Images changed")
            center=source[0]
            if case.get("shift"):
                source=translate_pair(center,case["shift"])
            ends=batched(codec.encode,source,cfg["batch_limit"])
            for task in group:
                entries,z,labels,starts,raw,alternatives,fields=build_inputs(cfg,task,source,ends,codec)
                if book.need_layers(cfg,task) and teacher is None:
                    teacher=dino(dev)
                layers=probe_layers(cfg,task,model,teacher,z,raw)
                out=denoise(cfg,task,model,z,labels,starts,entries)
                rgb=batched(codec.decode,out,cfg["batch_limit"])
                if not rgb.isfinite().all():
                    raise ValueError("Nonfinite decoded pixels")
                rgb.clamp_(0,1)
                for i,tag in enumerate(entries):
                    if tag in alternatives:
                        rgb[i]=alternatives[tag]
                metrics=measurements(cfg,task,entries,z,out,labels,starts,rgb,fields,classifier,center)
                book.save(cfg,task,strip_bytes(rgb),metrics,layers)
                print("Saved",task,len(metrics),"points",len(layers),"layer records",
                      round(torch.cuda.max_memory_allocated()/2**30,2),"GiB peak",flush=True)
        del model,teacher,codec
        torch.cuda.empty_cache()


if __name__=="__main__":
    run()
