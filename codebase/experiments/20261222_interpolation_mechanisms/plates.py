"""Local PNG plates. Only verified completed shards are eligible for display."""
import argparse
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import ledger


def plate(cfg,pair,seed,t,output):
    jobs=[job for job in ledger.tasks(cfg)
          if job[2]==pair and job[3]==(seed if t else None) and job[4]==t]
    if not jobs:
        raise ValueError("No such combination")
    records=[ledger.read(cfg,job) for job in jobs]
    if not all(records):
        raise ValueError("Comparison not ready. At least one shard is incomplete.")
    @lru_cache(None)
    def strip(job):
        with Image.open(ledger.path(cfg,job).with_suffix(".png")) as image:
            return image.copy()
    title=["VAE + SiT","VAE + REPA","RAE","RAEv2","RAEv2 + IG"]
    names=dict(zip(ledger.SPACES,title))
    def display(j):
        c,m,*_=jobs[j]
        return names[m] if m!="direct" else {"vae":"VAE","rae":"RAE","raev2":"RAEv2"}[c]
    def sample(j,i):
        return strip(jobs[j]).crop((256*i,0,256*(i+1),256))
    case=cfg["cases"][pair]
    subtitle=f"Pair {pair}   /   {case['group']}   /   ImageNet IDs {case['classes'][0]} to {case['classes'][1]}   /   "
    subtitle+=f"t = {t}, seed {seed}" if t else "direct decoding"
    layout=ledger.layout(cfg,jobs[0])
    assert all(ledger.layout(cfg,j)==layout for j in jobs)
    views={}
    for i,(k,a) in enumerate(layout):
        if k.startswith("patch_"):
            views.setdefault("region",[0]).append(i)
        elif k.startswith(("a_","b_")):
            views.setdefault("small",[0,len(cfg["grid"])-1]).append(i)
        else:
            views.setdefault(k,[]).append(i)
    titles={"linear":"Latent interpolation","pixels":"RGB interpolation of inputs",
            "encode_blend":"Encode and decode the pixel blend","radial":"Linear direction with restored radius",
            "slerp":"Spherical interpolation with restored radius","label_a":"Class condition A",
            "label_b":"Class condition B","snr":"Matched expected signal-to-noise ratio",
            "region":"Local edits on endpoint A", "small":"Endpoint perturbations"}
    output=Path(output)
    output.mkdir(exist_ok=True,parents=True)
    for key,ids in views.items():
        ncols=len(ids)
        nrows=len(jobs) if key!="pixels" else 1
        fig,axes=plt.subplots(nrows,ncols,figsize=(1.68*ncols+2.3,2.08*nrows+1.35),squeeze=False)
        w,h=fig.get_size_inches()
        fig.subplots_adjust(left=1.65/w,right=1-.15/w,top=1-1.12/h,bottom=.4/h,wspace=.04,hspace=.30)
        fig.text(.2/w,1-.32/h,titles[key],fontsize=15,color="#0d3d4f",weight="bold")
        fig.text(.2/w,1-.61/h,subtitle,fontsize=9.5,color="#3f5778")
        for j in range(nrows):
            for col,i in enumerate(ids):
                ax=axes[j,col]
                ax.imshow(sample(j,i))
                ax.axis("off")
                if col==0:
                    ax.text(-.07,.5,display(j) if key!="pixels" else "RGB",ha="right",va="center",
                            transform=ax.transAxes,fontsize=10,weight="bold",color="#006D66")
                k,a=layout[i]
                if j==0:
                    ax.set_title((f"{a:.1%}" if k=="linear" or key not in ("region","small")
                                  else k.removeprefix("patch_")),fontsize=9)
                r=records[j]["rows"][i]
                txt=r["prediction"]
                if key=="snr":
                    txt+=f"\nt = {r['time']:.3f}"
                ax.text(.5,-.05,txt,fontsize=min(8,145/max(len(r["prediction"]),1)),
                        transform=ax.transAxes,ha="center",va="top")
        fig.savefig(output/f"p{pair}-s{seed if t else 'direct'}-t{t}-{key}.png",dpi=130)
        plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("pair",type=int)
    ap.add_argument("seed",type=int)
    ap.add_argument("noise",type=float)
    args=ap.parse_args()
    plate(ledger.config(),args.pair,args.seed,args.noise,ledger.ROOT/"private")

