"""Score saved RGB strips only after sampling. Reference B stays in this stage."""
import csv
from collections import defaultdict
from io import BytesIO, StringIO
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

import driver as job


def read_strip(q):
    with Image.open(job.path(q)) as img:
        assert img.mode=="RGB" and img.size==(768,256)
        return np.stack(np.split(np.asarray(img),3,axis=1))


def as_tensor(pixels,device):
    return torch.from_numpy(pixels).to(device).permute(0,3,1,2).float()/255


def csv_file(name, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    p = job.RESULTS/name
    job.save(p,stream.getvalue().encode())
    return p


def measure(images, originals, encoded, embed):
    """For each of three generated outputs compare to each of the reference A, B, C."""
    cos = embed(images) @ encoded.T
    errors = (images[:,None]-originals[None,:]).square().mean((2,3,4)).sqrt()
    assert torch.isfinite(cos).all() and torch.isfinite(errors).all()
    results = []
    for i,(similarity,dist) in enumerate(zip(cos.tolist(), errors.tolist())):
        row = dict(slot="AMC"[i])
        for k,s,d in zip("abc",similarity,dist):
            row["cos_"+k] = s
            row["rmse_"+k] = d
        row["b_margin"] = similarity[1]-max(similarity[0],similarity[2])
        results.append(row)
    return results


def plot(idx,seed,src,values):
    import matplotlib
    fonts = Path(matplotlib.get_data_path())/"fonts/ttf"
    title = ImageFont.truetype(str(fonts/"DejaVuSans-Bold.ttf"),21)
    caption = ImageFont.truetype(str(fonts/"DejaVuSans.ttf"),16)
    case = job.CASES[idx]
    canvas = Image.new("RGB",(1104,2022),"white")
    draw = ImageDraw.Draw(canvas)
    ink, teal = "#153447","#00665C"
    draw.text((20,13),f"{case['name']}    /    {idx+1:02d}    /    seed {seed}",fill=ink,font=title)
    for i,k in enumerate("abc"):
        x=20+269*i
        canvas.paste(Image.fromarray(src[i]),(x,54))
        draw.text((x,315),f"{k.upper()}   {case[k]}"+("   target" if k=="b" else ""),fill=teal,font=caption)
    for i,s in enumerate(["Inputs A and C only", "Null class label", "B used for scoring", "", "cos = similarity to B",
                         "gain = vs. direct M", "ResNet-50 features", "RGB RMSE in CSV"]):
        draw.text((833,72+i*26),s,fill=ink,font=caption)
    labels=["Direct midpoint"]+[f"Noise   {t:.2f}" for t in job.PLAN["noise"]]
    for col,label in enumerate(labels):
        draw.text((20+269*col,361),label,font=title,fill=teal)
    names=["VAE / SiT","VAE / SiT + REPA","RAE","RAEv2","RAEv2 + internal guidance"]
    for i,variant in enumerate(job.PLAN["denoisers"]):
        space=job.CODECS[variant]
        y=405+i*323
        draw.text((20,y),names[i],font=title,fill=ink)
        for j,t in enumerate([0.]+job.PLAN["noise"]):
            q=(space,variant,idx,seed,t) if t else (space,"direct",idx,-1,0.)
            x=20+269*j
            canvas.paste(Image.fromarray(read_strip(q)[1]),(x,y+29))
            record=values[q]
            label=f"cos {record['cos_b']:.3f}"
            if t:
                label+=f"    gain {record['gain_b']:+.3f}"
            draw.text((x,y+291),label,font=caption,fill=ink)
    out=BytesIO()
    canvas.save(out,format="PNG")
    path=job.ROOT/"private"/f"case-{idx:02d}-seed-{seed}.png"
    job.save(path,out.getvalue())
    return path


def evaluate(tasks):
    from adapters import resnet,ready
    from examples import photo
    net,preprocess,_ = resnet()
    net.fc = torch.nn.Identity()
    net = ready(net,"cuda")

    def embed(rgb):
        return F.normalize(net(preprocess(rgb)),dim=1)

    photos,refs = {},{}
    for idx,case in enumerate(job.CASES):
        photos[idx] = np.stack([photo(case[k]) for k in "abc"])
        rgb = as_tensor(photos[idx],"cuda")
        refs[idx] = rgb,embed(rgb)

    outputs,rows,values = [],[],{}
    for q in tasks:
        space,model,idx,seed,t = q
        rgb = as_tensor(read_strip(q),"cuda")
        metrics = measure(rgb,*refs[idx],embed)
        for score in metrics:
            row=dict(case=idx,**job.CASES[idx],space=space,model=model,seed=seed,t=t,
                     strip=str(job.path(q).relative_to(job.ROOT)),**score)
            rows.append(row)
        mid = metrics[1]
        base = values[space,"direct",idx,-1,0.] if t else mid
        values[q] = dict(rows[-2],
            gain_b=mid["cos_b"]-base["cos_b"],
            rmse_drop_b=base["rmse_b"]-mid["rmse_b"],
            vs_best_endpoint=mid["cos_b"]-max(metrics[0]["cos_b"],metrics[2]["cos_b"]))
    assert len(rows)==3*len(tasks) and len(values)==len(tasks)
    outputs.append(csv_file("outputs.csv",rows))
    outputs.append(csv_file("midpoints.csv",list(values.values())))
    groups = defaultdict(list)
    for r in values.values():
        groups[r["space"],r["model"],r["t"]].append(r)
    overview = []
    for (space,model,t),items in groups.items():
        record=dict(space=space,model=model,t=t,cases=len({r["case"] for r in items}),
                    observations=len(items))
        for k in ("cos_b","gain_b","b_margin","vs_best_endpoint","rmse_b","rmse_drop_b"):
            record[k]=fmean(r[k] for r in items)
        record["positive_gain_count"]=sum(r["gain_b"]>0 for r in items)
        record["b_closest_count"]=sum(r["b_margin"]>0 for r in items)
        record["beats_both_endpoints_count"]=sum(r["vs_best_endpoint"]>0 for r in items)
        overview.append(record)
    outputs.append(csv_file("summary.csv",overview))
    for idx in photos:
        for seed in job.PLAN["seeds"]:
            outputs.append(plot(idx,seed,photos[idx],values))
    return outputs
