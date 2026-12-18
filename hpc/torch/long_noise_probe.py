"""Paired 256-update ImageNet probe. Run inside the existing Torch environment."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import zipfile

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

from one_step_probe import reset_arm
from probe_study import DEFAULT_ROOT, STAGES, reference, write_csv

ARMS = ("uniform", "hard", "random", "matched_random", "within_noise")
HORIZONS = (1, 8, 32, 64, 128, 256)
SHOW = (32, 128, 256)
TRIALS = 16
DEV_SIZE = 128
REGIONS = ("all", "hard", "middle", "easy", "noise0", "noise1", "noise2", "noise3")
CONTRASTS = (("random","within_noise"), ("matched_random","hard"), ("hard","within_noise"),
             ("uniform","within_noise"), ("random","hard"), ("uniform","hard"))
PRIMARY = ("random", "within_noise")


def noise_bins(t):
    return ((1 - t.float()) * 4).long().clamp(0, 3)


def bin_counts(mask, bins):
    return torch.stack([(mask & (bins == j)).sum(1) for j in range(4)], dim=1)


def within_quota(bins, k):
    counts = bin_counts(torch.ones_like(bins, dtype=torch.bool), bins)
    n = bins.shape[1]
    quotas = counts * k // n
    order = (counts * k % n).argsort(dim=1, descending=True, stable=True)
    extra = order.argsort(dim=1) < (k - quotas.sum(1, keepdim=True))
    return quotas + extra.long()


def pick_by_bin(scores, bins, quotas):
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for j in range(4):
        inside = bins == j
        order = scores.masked_fill(~inside, -torch.inf).argsort(dim=1, descending=True, stable=True)
        mask |= inside & (order.argsort(dim=1) < quotas[:, j:j+1])
    return mask


def select(logvar, patch, t, arm, seed, quota):
    from patch_flow.repa import select_patch_mask
    if arm in ("uniform","hard","random"):
        mask, _ = select_patch_mask(logvar, patch, arm, 0.25, seed)
        return mask
    bins = noise_bins(t)
    scores = F.avg_pool2d(logvar.detach().float(), patch).flatten(1)
    if arm == "matched_random":
        rng = torch.Generator(device=t.device).manual_seed(seed)
        scores = torch.rand(scores.shape, generator=rng, device=t.device)
        targets = quota.to(t.device)
    elif arm == "within_noise":
        targets = within_quota(bins, math.ceil(scores.shape[1]*0.25))
    else:
        raise ValueError(arm)
    return pick_by_bin(scores, bins, targets)


def paths_and_splits(cfg, source):
    from jutils import instantiate_from_config
    train = instantiate_from_config(cfg.data.params.train)
    dev = instantiate_from_config(cfg.data.params.validation)
    excluded = {r["path"] for r in json.loads((source/"validation_subset.json").read_text())["samples"]}
    buckets = [[] for _ in range(1000)]
    for i, (path,label) in enumerate(dev.images.samples):
        if Path(path).relative_to(dev.images.root).as_posix() not in excluded:
            buckets[label].append(i)
    if (len(train),len(dev),len(excluded)) != (1281167,50000,10000) or train.classes != dev.classes or any(len(b)!=40 for b in buckets):
        raise ValueError("ImageNet inventory or held-out split changed")
    rng = random.Random(76231)
    for bucket in buckets:
        rng.shuffle(bucket)
    dev_ids = []
    while len(dev_ids) < TRIALS*DEV_SIZE:
        labels = list(range(1000))
        rng.shuffle(labels)
        dev_ids.extend(buckets[c].pop() for c in labels)
    dev_ids = dev_ids[:TRIALS*DEV_SIZE]
    rng.shuffle(dev_ids)
    train_ids = rng.sample(range(len(train)), TRIALS*64*max(HORIZONS))
    return train, dev, train_ids, dev_ids


def loader(dataset, ids, size, seed):
    return DataLoader(Subset(dataset,ids),batch_size=size,num_workers=4,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def prepare(module, dataset, ids, seed, training, device):
    # Freeze the inputs themselves. Every arm gets identical augmentations, VAE draws,
    # patch timesteps, noise and DINO features, including after a retry.
    result = []
    for index,batch in enumerate(loader(dataset, ids, 16, seed)):
        torch.manual_seed(seed + index)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
            image = batch["image"].to(device)
            latent = module.encode(image)
            xt, target, t = module.flow.get_interpolants(x1=latent)
            y = batch["label"].to(device)
            item = (xt, target, t, y)
            if training:
                item += (module.teacher(image),)
            else:
                _, var = module.model(x=xt.float(),t=t.float(),y=y,return_uncertainty=True)
                scores = F.avg_pool2d(var.float(),module.flow.patch_size[0]).flatten(1)
                ranks = scores.argsort(dim=1,descending=True,stable=True).argsort(dim=1)
                item += (ranks,)
        result.append(tuple(v.cpu() for v in item))
    return result


def train_step(module,opt,batches,arm,seed,quotas,offset,clip,device):
    from patch_flow.repa import repa_loss
    from patch_flow.diagonal_gaussian import DiagonalGaussian
    module.model.train()
    opt.zero_grad(set_to_none=True)
    for i,batch in enumerate(batches):
        xt,target,t,y,teacher = (v.to(device) for v in batch)
        torch.manual_seed(seed+i)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            v, logvar, features = module.model(x=xt,t=t,y=y,return_uncertainty=True,return_z=True)
            mask = select(logvar,module.flow.patch_size[0],t,arm,seed+i,quotas[offset+i] if arm=="matched_random" else None)
            if arm == "hard":
                quotas.append(bin_counts(mask,noise_bins(t)).cpu())
            if arm == "matched_random" and not torch.equal(bin_counts(mask,noise_bins(t)).cpu(),quotas[offset+i]):
                raise RuntimeError("Noise-matched quota differs from the paired Hard arm")
            sigma = DiagonalGaussian(mean=v.detach(),std=(0.5*logvar).exp()).nll(target).mean()
            align = repa_loss(features,teacher,mask,"selected",0.0 if arm=="uniform" else 0.75)
            loss = (v-target).square().mean() + module.uncertainty_weight*sigma + module.repa_weight*align
        (loss/len(batches)).backward()
    torch.nn.utils.clip_grad_norm_(module.model.parameters(),clip,error_if_nonfinite=True)
    opt.step()


@torch.no_grad()
def evaluate(module,probes,device):
    module.model.eval()
    sums = torch.zeros(len(REGIONS),device=device,dtype=torch.float64)
    counts = torch.zeros_like(sums)
    for batch in probes:
        xt,target,t,y,ranks = (v.to(device) for v in batch)
        v,_ = module.model(x=xt.float(),t=t.float(),y=y,return_uncertainty=True)
        err = F.avg_pool2d((v.float()-target.float()).square().mean(1,keepdim=True),
                           module.flow.patch_size[0]).flatten(1)
        k = ranks.shape[1]//4
        bins = noise_bins(t)
        masks = [torch.ones_like(ranks,dtype=torch.bool), ranks<k,
                 (ranks>=k)&(ranks<3*k), ranks>=3*k] + [bins==j for j in range(4)]
        for i,mask in enumerate(masks):
            sums[i] += err.masked_select(mask).sum(dtype=torch.float64)
            counts[i] += mask.sum()
    if (counts==0).any() or not torch.isfinite(sums).all():
        raise ValueError("Incomplete region evaluation")
    return (sums/counts).tolist(),counts.long().tolist()


def fixed_cases(classes):
    labels = random.Random(91173).sample(range(len(classes)),32)
    return [(c, classes[c], 28469+i*2+j) for i,c in enumerate(labels) for j in range(2)]


@torch.no_grad()
def render_samples(module, cases, shape, folder, device, case_start):
    module.model.eval()
    folder.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(cases),8):
        group = cases[start:start+8]
        x = torch.stack([torch.randn(shape,generator=torch.Generator().manual_seed(seed)) for _,_,seed in group]).to(device)
        y = torch.tensor([c for c,_,_ in group],device=device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            latent = module.flow.generate(model=module.model,x=x,y=y,num_steps=50,progress=False)
            decoded = module.decode(latent)
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite decoded samples")
        images = ((decoded.float().clamp(-1,1)+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
        for j,pixels in enumerate(images):
            Image.fromarray(pixels).save(folder/f"{case_start+start+j:02d}.png")


def selection_figure(image, probe, patch, identity, seed, path):
    xt, _, t, _, ranks = probe
    grid = (xt.shape[-2]//patch, xt.shape[-1]//patch)
    bins = noise_bins(t[:1])
    scores = -ranks[:1].float()
    k = scores.shape[1]//4
    hard = ranks[:1] < k
    draws = torch.rand(scores.shape,generator=torch.Generator().manual_seed(seed))
    matched = pick_by_bin(draws,bins,bin_counts(hard,bins))
    within = pick_by_bin(scores,bins,within_quota(bins,k))
    pixels = ((image.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
    original = Image.fromarray(pixels)
    def field(v):
        pixels = (v.reshape(grid).float()*255).round().byte().numpy()
        return Image.fromarray(pixels).resize(original.size,Image.Resampling.NEAREST)
    def overlay(mask):
        tint = Image.new("RGB",original.size,"orange")
        return Image.composite(Image.blend(original,tint,0.5),original,field(mask))
    items = [("Clean",original),("Noise 1-t (white = high)",field(1-t[0])),
             ("Global hard",overlay(hard)),("Noise-matched random",overlay(matched)),
             ("Hard within noise",overlay(within))]
    w,h = original.size
    sheet = Image.new("RGB",(w*len(items),h+44),"white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4,2),str(identity),fill="black")
    for i,(label,pic) in enumerate(items):
        draw.text((i*w+4,22),label,fill="black")
        sheet.paste(pic,(i*w,44))
    path.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(path,quality=94)


def galleries(out,cases):
    public = out/"figures"
    public.mkdir(exist_ok=True)
    for stage in STAGES:
        base = out/"samples"/str(stage)
        for h in SHOW:
            columns = [("before",base/"before")] + [(a,base/f"{a}-{h}") for a in ARMS]
            for start in range(0,len(cases),8):
                group = cases[start:start+8]
                width,cell = 192,216
                panel = Image.new("RGB",(len(columns)*width,30+len(group)*cell),"white")
                draw = ImageDraw.Draw(panel)
                for col,(name,folder) in enumerate(columns):
                    draw.text((col*width+4,8),name,fill="black")
                    for row,(_,synset,seed) in enumerate(group):
                        top = 30+row*cell
                        with Image.open(folder/f"{start+row:02d}.png") as image:
                            panel.paste(image.resize((width,width),Image.Resampling.LANCZOS),(col*width,top))
                        if col==0:
                            draw.text((3,top+width+3),f"{synset}  seed {seed}",fill="black")
                panel.save(public/f"ckpt-{stage}-updates-{h}-cases-{start:02d}.jpg",quality=93)


def run(stage, out, root):
    from jutils import instantiate_from_config
    from omegaconf import OmegaConf
    source, path = reference(root,stage)
    cfg = OmegaConf.load(source/"config.yaml")
    ckpt = torch.load(path,mmap=True,map_location="cpu",weights_only=False)
    if ckpt["global_step"]!=stage or cfg.trainer.params.selection_mode!="uniform" or cfg.data.params.batch_size!=16 or cfg.train_params.accumulate_grad_batches!=4:
        raise ValueError("Unexpected Uniform reference")
    torch.manual_seed(76231)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    module = instantiate_from_config(cfg.trainer).to(device).eval()
    module.load_state_dict(ckpt["state_dict"],strict=True)
    opt = module.configure_optimizers()["optimizer"]
    adam, = ckpt["optimizer_states"]
    calls = ckpt["state_dict"]["selection_calls"]
    weights = {k[6:]:v for k,v in ckpt["state_dict"].items() if k.startswith("model.")}
    train,dev,all_train,all_dev = paths_and_splits(cfg,source)
    cases = fixed_cases(dev.classes)
    write_csv(out/"cases.csv",[dict(case=i,label=c,synset=s,noise_seed=n) for i,(c,s,n) in enumerate(cases)])
    for trial in range(TRIALS):
        dest = out/"trials"/f"{stage}-{trial:02d}.csv"
        if dest.exists():
            continue
        stride = 64*max(HORIZONS)
        train_ids = all_train[trial*stride:(trial+1)*stride]
        dev_ids = all_dev[trial*DEV_SIZE:(trial+1)*DEV_SIZE]
        seed = 130000+trial*10000
        digest = hashlib.sha256(json.dumps([seed,train_ids,dev_ids]).encode()).hexdigest()
        reset_arm(module,opt,weights,adam,calls)
        module.model.eval()
        probes = prepare(module,dev,dev_ids,seed+3000,False,device)
        before,counts = evaluate(module,probes,device)
        shape = probes[0][0].shape[1:]
        gallery = out/"samples"/str(stage)
        # Spread the prespecified 64 cases across all 16 update trajectories.
        per_trial = len(cases)//TRIALS
        case_start = per_trial*trial
        show_cases = cases[case_start:case_start+per_trial]
        render_samples(module,show_cases,shape,gallery/"before",device,case_start)
        example_path = Path(dev.images.samples[dev_ids[0]][0]).relative_to(dev.images.root)
        selection_figure(dev[dev_ids[0]]["image"],probes[0],module.flow.patch_size[0],
                         example_path,seed,out/"figures"/f"selection-{stage}-{trial:02d}.jpg")
        cache = prepare(module,train,train_ids,seed,True,device)
        quotas = []
        rows = []
        for arm in ARMS:
            reset_arm(module,opt,weights,adam,calls)
            for h in range(1,max(HORIZONS)+1):
                offset = 4*(h-1)
                train_step(module,opt,cache[offset:offset+4],arm,seed+5000+offset,
                           quotas,offset,cfg.train_params.clip_grad_norm,device)
                if h not in HORIZONS:
                    continue
                vals,observed = evaluate(module,probes,device)
                if counts!=observed:
                    raise RuntimeError("Reference regions changed")
                for i,region in enumerate(REGIONS):
                    rows.append(dict(stage=stage,trial=trial,pairing=digest,updates=h,arm=arm,
                                     region=region,patches=counts[i],before=before[i],mse=vals[i]))
                if h in SHOW:
                    render_samples(module,show_cases,shape,gallery/f"{arm}-{h}",device,case_start)
            print(f"checkpoint {stage}, trial {trial+1}/{TRIALS}, finished {arm}",flush=True)
        write_csv(dest,rows)
        del cache
    return cases


def summarize(out):
    paired = {}
    for trial in range(TRIALS):
        digest = None
        for stage in STAGES:
            values = {}
            with (out/"trials"/f"{stage}-{trial:02d}.csv").open() as f:
                for row in csv.DictReader(f):
                    key = (int(row["updates"]),row["region"],row["arm"])
                    if digest is None:
                        digest = row["pairing"]
                    if (digest!=row["pairing"] or int(row["stage"])!=stage or int(row["trial"])!=trial
                        or key in values or not math.isfinite(float(row["mse"]))):
                        raise ValueError("Unpaired or invalid data")
                    values[key] = float(row["mse"])
            if len(values)!=len(HORIZONS)*len(REGIONS)*len(ARMS):
                raise ValueError("Incomplete trial")
            paired[stage,trial] = values
    rows = []
    for stage in (*STAGES,"mean"):
        stages = STAGES if stage=="mean" else (stage,)
        for h in HORIZONS:
            for region in REGIONS:
                for a,b in CONTRASTS:
                    ds = [statistics.mean(paired[s,i][h,region,a]-paired[s,i][h,region,b] for s in stages) for i in range(TRIALS)]
                    avg = statistics.mean(ds)
                    margin = 2.13145*statistics.stdev(ds)/math.sqrt(TRIALS)  # t(15), paired trials
                    rows.append(dict(stage=stage,updates=h,region=region,delta=f"{a}_minus_{b}",
                                     n=TRIALS,mean=avg,lo95=avg-margin,hi95=avg+margin))
                    if stage=="mean" and region=="all" and (a,b)==PRIMARY:
                        print(f"{h:3d} updates: random - within_noise = {avg:+.8f} [{avg-margin:+.8f}, {avg+margin:+.8f}]")
    write_csv(out/"summary.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("PFT_REFERENCE_RESULTS",DEFAULT_ROOT))
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    # Refuse concurrent writers when resuming a previous job directory.
    import fcntl
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources = {}
        for stage in STAGES:
            path = reference(root,stage)[1]
            sources[str(stage)] = dict(path=str(path),bytes=path.stat().st_size)
        plan = dict(checkpoints=sources,arms=list(ARMS),horizons=list(HORIZONS),
                    show_updates=list(SHOW),trials=TRIALS,dev_images_per_trial=DEV_SIZE,
                    evaluation_weights="current",generation_steps=50,
                    primary="random_minus_within_noise, mean of stages, all patches, 256 updates",
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        manifest = out/"plan.json"
        if manifest.exists() and json.loads(manifest.read_text())!=plan:
            raise ValueError("The saved study design or reference checkpoint differs")
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(plan,indent=2)+"\n")
        pending.replace(manifest)
        for stage in STAGES:
            cases = run(stage,out,root)
        summarize(out)
        galleries(out,cases)
        archive = out/"review.zip"
        with zipfile.ZipFile(archive.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
            for path in [manifest,out/"summary.csv",out/"cases.csv",*sorted((out/"figures").glob("*.jpg")),
                         *sorted((out/"trials").glob("*.csv"))]:
                z.write(path,path.relative_to(out))
        archive.with_suffix(".tmp").replace(archive)
        print(f"Completed. Review package: {archive.resolve()}",flush=True)


if __name__ == "__main__":
    main()
