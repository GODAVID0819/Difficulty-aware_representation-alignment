"""Image-paired system differences and RQ2 interaction. Invoke from either run."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import json
import csv
import sys
import book


def effects(rows, models):
    """Use only complete pairs for each metric. Never count seeds as distinct images."""
    terms = ([("rae - vanilla",{"rae":1,"vanilla":-1}),
              ("repa - vanilla (unmatched training)",{"repa":1,"vanilla":-1})]
             if "vanilla" in models else
             [("vae on - off",{"vae_on":1,"vae_off":-1}),
              ("rae on - off",{"rae_on":1,"rae_off":-1}),
              ("rae effect - vae effect",{"rae_on":1,"rae_off":-1,"vae_on":-1,"vae_off":1})])
    levels = ["scene","t","stage","schedule","edit"]
    metrics = ["relative_error","rgb_projection","rgb_rmse","outside_rmse","latent_gain","latent_projection"]
    by_key = defaultdict(lambda:defaultdict(dict))
    for r in rows:
        if r["edit"]=="base":
            continue
        unit = by_key[tuple(r[k] for k in levels)][r["image"]]
        if r["model"] in unit:
            raise ValueError("Duplicate image summary")
        unit[r["model"]] = r
    for key,images in by_key.items():
        for name,weights in terms:
            for metric in metrics:
                paired = []
                for models_by_img in images.values():
                    if all(m in models_by_img and models_by_img[m][metric] not in ("",None)
                           for m in weights):
                        paired.append(sum(w*float(models_by_img[m][metric]) for m,w in weights.items()))
                if paired:
                    n = len(paired)
                    leave_one_out = [(sum(paired)-v)/(n-1) for v in paired] if n>1 else []
                    yield dict(zip(levels,key),contrast=name,metric=metric,images=n,
                               difference=mean(paired),positive=sum(x>0 for x in paired),
                               negative=sum(x<0 for x in paired),
                               loo_min=min(leave_one_out,default=None),loo_max=max(leave_one_out,default=None))


if __name__=="__main__":
    root = Path.cwd()
    c = json.loads((root/"plan.json").read_bytes())
    folder = root/("cache/partial" if "--partial" in sys.argv else "results")
    with (folder/"by_image.csv").open() as f:
        xs = list(effects(csv.DictReader(f), c["models"]))
    if xs:
        book.csv_file(folder/"paired_effects.csv",xs)
        print("Paired comparisons",len(xs),folder/"paired_effects.csv")
    else:
        print("No complete model pairs yet.")

