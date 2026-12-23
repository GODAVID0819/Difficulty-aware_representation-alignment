"""Decompose the first report's largest-step share into location, sign and amplitude.

Audit every reference seed and compare to the already published per-pair means.
This script has no sampling, model or metric configuration.
"""
import csv
import math
import statistics
from io import StringIO

import ledger as book

COLORS={"vanilla":"#345C9F","repa":"#C4492D","rae":"#00756A","raev2":"#805597","raev2_ig":"#95620A"}
NAMES=dict(zip(COLORS,["SiT","SiT REPA","RAE","RAEv2","RAEv2 + IG"]))


def decompose(data):
    r=[a for a in data["rows"] if a["path"]=="linear"]
    scores=[a["dog_minus_cat"] for a in r]
    changes=[b-a for a,b in zip(scores,scores[1:])]
    peak=max(map(abs,changes))
    assert sum(abs(x)==peak for x in changes)==1
    j=next(i for i,x in enumerate(changes) if abs(x)==peak)
    total=sum(map(abs,changes))
    codec,m,p,s,t=data["task"]
    return dict(model=m,pair=p,seed=s,t=t,left=r[j]["alpha"],right=r[j+1]["alpha"],
                step=changes[j],total=total,share=peak/total,endpoint_gap=scores[-1]-scores[0],
                top_before=r[j]["top1"],top_after=r[j+1]["top1"])


def audit():
    import records
    cfg=records.plan()
    result={}
    for job in records.tasks(cfg):
        record=records.read_shard(cfg,job)
        assert record
        space,m,p,s,t=job
        if m!="direct":
            result[m,p,s,t]=decompose(record)
    with (book.PARENT/"results/by_pair.csv").open() as f:
        for r in csv.DictReader(f):
            if r["model"]=="direct":
                continue
            values=[result[r["model"],int(r["pair"]),s,float(r["noise"])] for s in cfg["seeds"]]
            for key,orig in [("share","largest_step_share"),("endpoint_gap","endpoint_margin_gap")]:
                assert math.isclose(statistics.mean(x[key] for x in values),float(r[orig]),abs_tol=1e-9)
    buf=StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(next(iter(result.values()))),lineterminator="\n")
    writer.writeheader()
    writer.writerows(result.values())
    book.write(book.ROOT/"reference/steps.csv",buf.getvalue().encode())
    for t in cfg["noise"]:
        for a,b in [("vanilla","repa"),("raev2","raev2_ig")]:
            pairs=[(x,result[b,p,s,t]) for (m,p,s,tt),x in result.items() if tt==t and m==a]
            print(t,a,b,"share higher",sum(x["share"]<y["share"] for x,y in pairs),
                  "same interval",sum(x["left"]==y["left"] for x,y in pairs),
                  "negative peak after",sum(y["step"]<0 for x,y in pairs),"of",len(pairs))
    return cfg,result


def draw(cfg,result):
    import records
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    ink="#113246"
    path=book.ROOT/"private"
    path.mkdir(exist_ok=True)
    keys=[(p,s) for p in range(len(cfg["pairs"])) for s in cfg["seeds"]]
    fig=plt.figure(figsize=(12.8,8.9))
    fig.text(.045,.938,"Where is the largest change in the cat-to-dog score?",fontsize=21,weight="bold",color=ink)
    fig.text(.045,.895,"One cell per path. Each segment marks the adjacent samples with the largest absolute change. The number gives its signed size.",fontsize=11,color=ink)
    grid=fig.add_gridspec(2,5,left=.108,right=.973,top=.795,bottom=.13,hspace=.45,wspace=.10)
    for k,t in enumerate(cfg["noise"]):
        for i,m in enumerate(cfg["denoisers"]):
            ax=fig.add_subplot(grid[k,i])
            ax.axvline(.5,color="#8297A3",lw=1.2,zorder=-1)
            ax.set_xlim(-.035,1.035)
            ax.set_ylim(len(keys)-.5,-.5)
            for j,(p,s) in enumerate(keys):
                r=result[m,p,s,t]
                u,v=r["left"],r["right"]
                if not p%2:
                    ax.axhspan(j-.5,j+.5,color="#eff4f5",zorder=-2)
                col=COLORS[m] if r["step"]>0 else "#A7194A"
                ax.plot([u,v],[j,j],color=col,linewidth=3.4,solid_capstyle="round")
                ax.plot(v,j,marker=">" if r["step"]>0 else "v",markersize=6,color=col)
                right = v < .74 and v != .375
                ax.text(v+.053 if right else u-.043,j,f"{r['step']:+.1f}",fontsize=9.5,color=col,
                        ha="left" if right else "right",va="center",weight="bold" if r["step"]<0 else "normal",
                        bbox=dict(facecolor="#eff4f5" if not p%2 else "white",edgecolor="none",pad=.2))
            ax.set_yticks(range(len(keys)),[f"P{p}   seed {s}" if not i else "" for p,s in keys])
            ax.set_xticks([0,.5,1],["Cat","50%","Dog"])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,labelsize=9.2,labelcolor=ink)
            ax.set_title(NAMES[m],color=COLORS[m],weight="bold",fontsize=12,pad=9)
            if not i:
                ax.text(-.38,1.07,f"t = {t}",transform=ax.transAxes,fontsize=12,color=ink,weight="bold")
    fig.text(.045,.061,"A negative step means the score moved toward cat as dog weight increased. A large step can occur without a change of class.",fontsize=10.5,color=ink)
    fig.text(.045,.028,"Reference run, 21 Dec 2026   /   4 image pairs, 2 noise seeds   /   9 sampled mixing weights   /   IG = internal guidance",fontsize=9,color="#526D7C")
    out=path/"reference_steps.pdf"
    with PdfPages(out) as pdf:
        pdf.savefig(fig)
        fig.savefig(out.with_suffix(".png"),dpi=110)
        plt.close(fig)
        # Each image pair appears. Include both a low-noise exception and a reversal.
        examples=[(0,0,.25,"vanilla","repa"),(1,1,.55,"vanilla","repa"),
                  (2,0,.25,"raev2","raev2_ig"),(3,0,.25,"vanilla","repa")]
        fig=plt.figure(figsize=(13.5,12.7))
        fig.text(.035,.953,"What does a peak look like?",color=ink,weight="bold",fontsize=21)
        fig.text(.035,.92,"Each row shows one complete trajectory. Boxes mark the largest step. Numbers under images are the dog-minus-cat scores.",color=ink,fontsize=11)
        grid=fig.add_gridspec(8,9,left=.148,right=.978,top=.864,bottom=.073,hspace=.32,wspace=.06)
        for q,(p,s,t,a,b) in enumerate(examples):
            for sub,m in enumerate([a,b]):
                r=result[m,p,s,t]
                job=(records.SPACES[m],m,p,s,t)
                data=records.read_shard(cfg,job)
                with Image.open(records.target(cfg,job).with_suffix(".png")) as strip:
                    for i,row in enumerate(data["rows"][:cfg["points"]]):
                        ax=fig.add_subplot(grid[q*2+sub,i])
                        ax.imshow(strip.crop((i*256,0,(i+1)*256,256)))
                        ax.set_xticks([])
                        ax.set_yticks([])
                        active=row["alpha"] in (r["left"],r["right"])
                        for spine in ax.spines.values():
                            spine.set_visible(active)
                            spine.set_linewidth(2.8)
                            spine.set_edgecolor(COLORS[m])
                        ax.set_xlabel(f"{row['dog_minus_cat']:+.2f}",labelpad=2,color=ink,fontsize=9)
                        if q==sub==0:
                            ax.set_title(f"{row['alpha']*100:g}%",fontsize=10,color=ink)
                        if i==0:
                            ax.text(-.14,.78,f"P{p}  /  seed {s}  /  t {t}",transform=ax.transAxes,ha="right",fontsize=9,color=ink)
                            ax.text(-.14,.49,NAMES[m],transform=ax.transAxes,ha="right",fontsize=11,color=COLORS[m],weight="bold")
                            ax.text(-.14,.2,f"share {r['share']:.1%}",transform=ax.transAxes,ha="right",fontsize=9,color=ink)
        fig.text(.035,.026,"P3 illustrates a limitation of the ratio. The largest step increased, but total variation rose faster and the share fell.",fontsize=11,color=ink)
        pdf.savefig(fig,dpi=160)
        fig.savefig(path/"reference_steps_examples.png",dpi=115)
        plt.close(fig)


if __name__=="__main__":
    draw(*audit())

