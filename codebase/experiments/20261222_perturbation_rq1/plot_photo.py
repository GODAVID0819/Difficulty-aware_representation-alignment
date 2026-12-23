"""Generate a paired figure from verified per-image RQ1 results."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

folder = Path(__file__).resolve().parent / "results"
with (folder / "by_image.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.35), sharey=True)
fig.subplots_adjust(left=.082, bottom=.22, top=.74, right=.976, wspace=.14)
dark = "#1c3044"
fig.text(.043,.915,"Which edits survive denoising?",size=19,weight="bold",color=dark)
fig.text(.043,.85,"8 ImageNet photographs   /   2 paired noise seeds   /   fixed t = 0.55   /   null class   /   250 SDE steps",size=11,color="#425a72")
for ax, (edit,title) in zip(axes, [("move_true","Whole photo shifted right by 16 px"),("color_true","Whole photo tinted 15% green")]):
    ax.set_title(title,loc="left",size=13,pad=10,color=dark,weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e6ebef")
    ax.spines[:].set_visible(False)
    ax.axhline(0,color="#98aaba",lw=1)
    ax.set_xticks([0,1,2],["Direct decode","First prediction","Final sample"])
    ax.tick_params(length=0,pad=6,labelsize=10,colors=dark)
    ax.set_ylim(-.1,1.16)
    ax.set_xlim(-.25,2.28)
    for m,delta,color,label in [("vanilla",-.102,"#155aa6","VAE + SiT"),("rae",.102,"#c34a23","RAE + DiT")]:
        paired = {}
        for r in rows:
            if r["scene"]!="photo" or r["model"]!=m or r["edit"]!=edit:continue
            if r["stage"]!="direct" and (r["schedule"]!="fixed" or r["t"]!="0.55"):continue
            assert r["seeds"]=="2"
            paired.setdefault(r["image"],{})[r["stage"]] = float(r["rgb_projection"])
        assert len(paired)==8
        xs = [i+delta for i in range(3)]
        ys = [[r[k] for k in ["direct","first","final"]] for r in paired.values()]
        for line in ys:
            ax.plot(xs,line,color=color,lw=1,alpha=.16,marker=".",ms=4)
        avg = [mean(col) for col in zip(*ys)]
        ax.plot(xs,avg,color=color,lw=2.6,marker="o",ms=6,label=label)
        for x,y in zip(xs,avg):
            ax.text(x, y+.062, f"{y:.2f}",ha="center",va="center",color=color,weight="bold",size=10,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.84,pad=1))
axes[0].set_ylabel("Projection onto intended RGB change",color=dark,size=11,labelpad=10)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.97),frameon=False,ncol=2,fontsize=11)
fig.text(.043,.065,"Bold lines show means. Thin lines show individual photos. A projection of 1 matches the target component, even if other errors remain.",size=10,color="#425a72")
fig.savefig(folder/"photo_response.png",dpi=145)
