"""Aggregate the verified shards. Keep class groups, fine labels and RGB controls separate."""
import csv
from collections import defaultdict
import io
from statistics import mean
import sys
import ledger as book


def save_csv(fn,rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    book.write(fn,f.getvalue().encode())


def buckets(rows,keys):
    g=defaultdict(list)
    for row in rows:
        g[tuple(row[k] for k in keys)].append(row)
    return g


def averages(rows,keys,fields):
    for key,items in buckets(rows,keys).items():
        out=dict(zip(keys,key))
        out["n"]=len(items)
        for name in fields:
            data=[a[name] for a in items if a.get(name) is not None]
            out[name]=mean(data) if data else None
        yield out


def pet(k):
    return "cat" if 281<=k<=285 else ("dog" if 151<=k<=268 else "other")


def summarize_path(rows,case):
    x=[r["margin"] for r in rows]
    mid=next(r for r in rows if r["alpha"]==.5)
    signed=[b-a for a,b in zip(x,x[1:])]
    diffs=list(map(abs,signed))
    largest=max(diffs)
    unique=largest>0 and diffs.count(largest)==1
    index=diffs.index(largest)
    pairs=[(a["alpha"],b["alpha"]) for a,b in zip(rows,rows[1:])]
    keys=case["classes"]
    pets=case["pet_contrast"]
    correct_a=pet(rows[0]["top1"])=="cat" if pets else rows[0]["top1"]==keys[0]
    correct_b=pet(rows[-1]["top1"])=="dog" if pets else rows[-1]["top1"]==keys[-1]
    match=mid["top1"] in (rows[0]["top1"],rows[-1]["top1"])
    return dict(mid_rgb=mid["blend_error"],mid_norm=mid["latent_rms"],
                mid_snr=mid["snr"],mid_input_delta=mid["distance_from_linear"],
                mid_output_delta=mid["rgb_from_linear"],
                mid_double=mid.get("double_error"),mid_center=mid.get("center_error"),
                mid_pet=int(pet(mid["top1"])!="other") if pets else None,
                mid_fine_match=int(match),mid_true_fine=int(mid["top1"] in keys),
                hit_a=int(correct_a),hit_b=int(correct_b),hits_both=int(correct_a and correct_b),
                gap=x[-1]-x[0],total_variation=sum(diffs),peak_step=largest,
                peak_share=largest/sum(diffs) if sum(diffs) else None,
                peak_signed=signed[index] if unique else None,
                peak_left=pairs[index][0] if unique else None,
                peak_right=pairs[index][1] if unique else None,
                mid_margin=mid["margin"],mid_prob_a=mid["prob_a"],mid_prob_b=mid["prob_b"])


def summarize(cfg,allow_partial=False):
    dest=book.ROOT/("cache/partial" if allow_partial else "results")
    rows,paths,patches,layers=[],[],[],[]
    jobs=list(book.tasks(cfg))
    total=0
    for task in jobs:
        obj=book.read(cfg,task)
        if obj is None:
            if allow_partial:
                continue
            raise RuntimeError(f"Missing or invalid shard {task}")
        total+=1
        space,m,p,s,t=task
        case=cfg["cases"][p]
        meta=dict(model=space+"_direct" if m=="direct" else m,pair=p,group=case["group"],seed=s,t=t)
        for d in obj["rows"]:
            r={**meta,**d}
            rows.append(r)
            if d["path"].startswith("patch_"):
                base=obj["rows"][0]
                patches.append(dict(r,margin_shift=d["margin"]-base["margin"],
                                    gain=d["output_shift"]/d["input_shift"] if d["input_shift"] else None))
        for (path,),group in buckets(obj["rows"],["path"]).items():
            if len(group)>1:
                paths.append(dict(meta,path=path,**summarize_path(group,case)))
        layers.extend(dict(meta,**d) for d in obj["layers"])
    if not rows:
        raise RuntimeError("No verified results")
    meta=["model","group","pair","t","path"]
    keys=[k for k in paths[0] if k not in meta+["seed"]]
    by_pair=list(averages(paths,meta,keys))
    groups=list(averages(by_pair,["model","group","t","path"],keys))
    # Paired changes require both model and seed coverage for the same input.
    path_map={(r["model"],r["pair"],r["t"],r["path"],r["seed"]):r for r in paths}
    deltas=[]
    for r in paths:
        m,p,t,k,s=[r[key] for key in ("model","pair","t","path","seed")]
        controls=[]
        if m=="repa":
            controls.append(("vanilla",k))
        if m=="raev2_ig":
            controls.append(("raev2",k))
        if k!="linear":
            controls.append((m,"linear"))
        for baseline,path in controls:
            base=path_map.get((baseline,p,t,path,s))
            if not base:
                continue
            if k!=path and len(cfg["grid"])!=len(cfg["control_grid"]) and k not in ("pixels","encode_blend"):
                # Avoid comparing transition shares on grids of different resolutions.
                source=[u for u in rows if (u["model"],u["pair"],u["t"],u["path"],u["seed"])==
                        (baseline,p,t,path,s) and u["alpha"] in cfg["control_grid"]]
                base=summarize_path(source,cfg["cases"][p])
            deltas.append(dict(model=m,reference=baseline,group=r["group"],pair=p,seed=s,t=t,
                               path=k,reference_path=path,**{field:r[field]-base[field] if r[field] is not None and
                               base[field] is not None else None for field in keys}))
    delta_pair=list(averages(deltas,["model","reference","group","pair","t","path","reference_path"],keys))
    for name,items in [("points",rows),("paths",paths),("pairs",by_pair),("groups",groups),
                       ("deltas",delta_pair),("patches",patches),("layers",layers)]:
        if items:
            save_csv(dest/(name+".csv"),items)
    info=dict(signature=cfg["signature"],expected=len(jobs),verified=total,points=len(rows),
              paths=len(paths),patches=len(patches),layers=len(layers),complete=total==len(jobs))
    if not allow_partial:
        book.write(dest/"done.json",book.encode(info))
    if "reference" in cfg:
        from comparisons import audit
        note=audit(cfg,total,paths,rows,layers,patches)
        if note:
            book.write(dest/"comparisons.md",note.encode())
    print(info)
    return info


if __name__=="__main__":
    summarize(book.config(),sys.argv[1:]==["--partial"])

