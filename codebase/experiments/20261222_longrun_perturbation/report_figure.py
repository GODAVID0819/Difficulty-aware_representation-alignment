"""Render a print-size ICLR figure from completed RQ1 data. No model inference."""
import math
from statistics import fmean

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from ledger import book, config
from tables import load_summary

C = config()
OUT = C["root"] / "results" / "report"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MODELS = C["models"]
PALETTE = ("#125D9D", "#BC4D19")
MARKS = ("o", "D")
INK = "#172735"
TEXT = "#364B5B"
W,H = 396., 331.
IDX = C["classes"].index(207)
SEED = 0
TIME = .55
SHIFT, RANDOM = "move_true", "move_random_matched"

mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "pdf.fonttype":42,
                     "axes.linewidth":.6, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#7B8A96", "xtick.color":TEXT, "ytick.color":TEXT,
                     "xtick.major.size":0, "ytick.major.size":0, "xtick.major.pad":3,
                     "ytick.major.pad":3, "text.color":INK, "axes.labelcolor":INK})


def readouts(data):
    """Use the experimental image order, not ascending ImageNet class ID."""
    rows=[]
    for condition,stage,schedule,t in [
        ("Direct decode","direct","none",0.),
        ("SNR 9","final","base_snr",.25),
        ("SNR 0.669","final","base_snr",.55),
        ("SNR 0.111","final","base_snr",.75),
        ("Fixed time 0.55","final","fixed",.55)]:
        for idx,category in enumerate(C["classes"]):
            for model in MODELS:
                def record(scene,edit):
                    return data[model,scene,stage,schedule,t,edit,category]
                photo = record("photo",SHIFT)
                random = record("photo",RANDOM)
                disk = record("disk",SHIFT)
                for k in ("edit_rms","input_rms"):
                    assert math.isclose(photo[k], random[k], rel_tol=2e-5)
                rows.append(dict(condition=condition,image=idx+1,imagenet_id=category,model=model,
                    shift=photo["rgb_rmse"],random=random["rgb_rmse"],
                    ratio=random["rgb_rmse"]/photo["rgb_rmse"],
                    outside=disk["outside_rmse"],red_dx=disk["red_dx"],
                    relative_edit=photo["relative_edit"],
                    recolor=record("disk","color_true")["rgb_projection"]))
    assert len(rows)==80
    book.csv_file(OUT/"points.csv",rows)
    return rows


def examples(model,scene):
    job=(model,scene,IDX,SEED,TIME)
    records=book.read(C,job)
    assert records
    with Image.open(book.path(C,job).with_suffix(".png")) as p:
        grid=np.asarray(p).reshape(5,256,11,256,3).transpose(0,2,1,3,4)
    frame=lambda e: grid[4,book.NAMES.index(e)]
    base,move=frame("base"),frame(SHIFT)
    if scene=="photo":
        return base,move,frame(RANDOM)
    y,x=np.ogrid[:256,:256]
    cx,cy=96+16*(IDX%4),96+64*((IDX//4)%2)
    mask=np.logical_or.reduce([(x-a)**2+(y-cy)**2<=C["radius_px"]**2
                              for a in (cx,cx+C["shift_px"])])
    delta=(move.astype(float)-base)/255.
    field=np.sqrt(np.mean(delta**2,axis=-1))
    target=next(r["outside_rmse"] for r in records if r["edit"]==SHIFT
                and r["stage"]=="final" and r["schedule"]=="base_snr")
    assert abs(np.sqrt(np.mean(field[~mask]**2))-target)<1/255
    return base,move,np.ma.masked_where(mask,field)


def txt(fig,x,y,s,size=8,ha="left",bold=False,color=INK):
    return fig.text(x/W,1-y/H,s,ha=ha,va="center",fontsize=size,
                    weight="bold" if bold else "normal",color=color)


def box(fig,x,y,w,h):
    return fig.add_axes([x/W,(H-y-h)/H,w/W,h/H])


def chart(fig,rows,top,metric):
    ax=box(fig,246,top+22,147,107)
    ratio=metric=="ratio"
    a,b=[np.array([r[metric] for r in rows if r["model"]==m]) for m in MODELS]
    assert (np.all(a>1) and np.all(b<1)) if ratio else np.all(a<b)
    ix=np.arange(1,9)
    ax.set_xlim(.45,8.55)
    ax.set_xticks(ix)
    ax.set_ylim(0,1.65 if ratio else .082)
    ax.set_yticks([0,.5,1,1.5] if ratio else [0,.02,.04,.06,.08])
    ax.set_axisbelow(True)
    ax.grid(axis="y",linewidth=.5,color="#DDE4E8")
    ax.axvspan(IDX+.59,IDX+1.41,color="#EEF2F5",zorder=-2)
    ax.vlines(ix,np.minimum(a,b),np.maximum(a,b),colors="#ABBCC8",linewidth=1,zorder=1)
    if ratio:
        ax.axhline(1,ls=(0,(3,2)),lw=.85,color="#3B505F",zorder=2)
    for m,v in enumerate([a,b]):
        ax.scatter(ix,v,s=26,marker=MARKS[m],facecolor=PALETTE[m],edgecolor="white",lw=.55,zorder=3)
    ax.tick_params(labelsize=7.6)
    ax.get_xticklabels()[IDX].set_weight("bold")
    ax.set_xlabel("Source image",labelpad=1.9,fontsize=8)


def figure(rows):
    selected=[r for r in rows if r["condition"]=="SNR 0.669"]
    fig=plt.figure(figsize=(W/72,H/72),dpi=180)
    cmap=plt.get_cmap("magma").copy()
    cmap.set_bad("#CDD3D6")
    for i,(scene,labels,left,right,metric) in enumerate([
        ("photo",["No edit","Shift 16 px","Random"],"(a)  Whole-image shift","(b)  RMSE ratio (random / shift)","ratio"),
        ("disk",["No edit","Shift disk","Difference"],"(c)  Local disk shift","(d)  RMSE outside the disk","outside")]):
        top=1+i*161
        txt(fig,1,top+5,left,9,bold=True)
        txt(fig,223,top+5,right,9,bold=True)
        for j,label in enumerate(labels):
            txt(fig,62+j*61,top+21,label,7.8,"center",color=TEXT)
        for k,model in enumerate(MODELS):
            y=top+29+61*k
            txt(fig,14,y+33,"VAE" if k==0 else "RAE",8.2,"center",True,PALETTE[k])
            fig.add_artist(Line2D([14/W],[1-(y+22)/H],color=PALETTE[k],ls="",
                                  marker=MARKS[k],ms=4.8,transform=fig.transFigure))
            frames=examples(model,scene)
            for j,frame in enumerate(frames):
                ax=box(fig,33+j*61,y,58,58)
                ax.set_axis_off()
                if frame.ndim==2:
                    art=ax.imshow(frame,cmap=cmap,vmin=0,vmax=.15,interpolation="none")
                else:
                    ax.imshow(frame,interpolation="none")
        chart(fig,selected,top,metric)
    fig.add_artist(Line2D([0,1],[1-155/H]*2,color="#D0D9DF",lw=.55,transform=fig.transFigure))
    cb=fig.colorbar(art,cax=box(fig,111,318,95,4.3),orientation="horizontal",ticks=[0,.15],extend="max")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.2,pad=1)
    txt(fig,33,320,"Per-pixel RMSE",7.4,color=TEXT)
    for ext in ["pdf","png"]:
        fig.savefig(FIG/("latent_response."+ext),dpi=320,facecolor="white")
    plt.close(fig)


def recolor():
    from panels import native

    rgb=native(IDX,"disk")
    cols=[[rgb[0],rgb[2]]]
    for model in MODELS:
        job=(model,"disk",IDX,SEED,TIME)
        assert book.read(C,job)
        with Image.open(book.path(C,job).with_suffix(".png")) as im:
            g=np.asarray(im).reshape(5,256,11,256,3).transpose(0,2,1,3,4)
        for i in (0,4):
            cols.append([g[i,0],g[i,book.NAMES.index("color_true")]])
    height=169
    fig=plt.figure(figsize=(W/72,height/72),dpi=180)
    for i,lab in enumerate(["Input","VAE","RAE"]):
        x=[67,177,322][i]
        fig.text(x/W,1-6/height,lab,fontsize=9,weight="bold",ha="center",va="center",
                 color=[INK,*PALETTE][i])
    for j,col in enumerate(cols):
        left=32+j*73
        label="Shared" if j==0 else "Decode only" if j%2 else "Denoised"
        fig.text((left+35)/W,1-18/height,label,fontsize=7.8,ha="center",va="center",color=TEXT)
        for i,frame in enumerate(col):
            y=25+i*73
            if j==0:
                fig.text(14/W,1-(y+35)/height,["Red","Green"][i],
                         ha="center",va="center",fontsize=7.8,weight="bold")
            ax=fig.add_axes([left/W,1-(y+70)/height,70/W,70/height])
            ax.set_axis_off()
            ax.imshow(frame,interpolation="none")
    for ext in ("pdf","png"):
        fig.savefig(FIG/("disk_recolor."+ext),dpi=320,facecolor="white")
    plt.close(fig)


def make_table(rows):
    lines=[]
    for condition in dict.fromkeys(r["condition"] for r in rows):
        pairs=[]
        for m in MODELS:
            group=[r for r in rows if r["condition"]==condition and r["model"]==m]
            assert len(group)==8
            mean=lambda k: fmean(r[k] for r in group)
            pairs.append([f"{mean('shift'):.3f}",f"{mean('random'):.3f}",
                          f"{mean('random')/mean('shift'):.2f}",f"{mean('outside'):.3f}",
                          f"{mean('recolor'):.3f}"])
        fields=[condition]+[x for pair in zip(*pairs) for x in pair]
        lines.append(" & ".join(fields)+r" \\")
    lines.append(r"\bottomrule")
    (OUT/"perturbation_rows.tex").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    readings=readouts(load_summary())
    figure(readings)
    make_table(readings)
    recolor()
