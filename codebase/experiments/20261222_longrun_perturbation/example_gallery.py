"""Large report figures drawn only from the original inputs and verified outputs."""
import math

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from panels import C, book, panels, scenes, source
from report_figure import INK, TEXT, PALETTE, TIME, SHIFT, RANDOM
from visual_figure import DEST, CMAP

OUT = DEST / "gallery"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = list(range(len(C["classes"])))
assert len(ORDER) == 8 and C["models"] == ["sit_release", "rae"]
assert C["seeds"] == [0,1] and C["shift_px"] == 16
TARGET = ((1-TIME)/TIME)**2
LIMIT = .15
DPI = 432


def collect(scene):
    records = []
    for idx in ORDER:
        rgb = torch.from_numpy(source(idx)[0]).permute(2,0,1)
        xs, roi = scenes(C,rgb,scene,idx)
        inputs = xs[:2].permute(0,2,3,1).mul(255).round().byte().numpy()
        if scene=="photo":
            assert torch.equal(xs[0],rgb)
            assert torch.equal(xs[1,:,:,16:], xs[0,:,:,:-16])
        else:
            assert torch.equal(xs[0,:,~roi],xs[1,:,~roi])
        by_seed = {}
        for seed in C["seeds"]:
            models=[]
            for model in C["models"]:
                grid, metrics = panels(model,scene,idx,seed,TIME)
                def metric(edit):
                    return metrics["final","base_snr",edit]
                def frame(edit):
                    return grid[4,book.NAMES.index(edit)].copy()
                assert math.isclose(metric("base")["snr"],TARGET,rel_tol=1e-5)
                assert len({metric(e)["actual_t"] for e in ("base",SHIFT,RANDOM)})==1
                base,shift = frame("base"),frame(SHIFT)
                delta = (shift.astype(np.float64)-base)/255
                field = np.sqrt(np.mean(delta**2,axis=-1))
                assert abs(np.sqrt(np.mean(field**2))-metric(SHIFT)["rgb_rmse"])<1/255
                if scene=="photo":
                    for name in ("input_rms","edit_rms"):
                        assert math.isclose(metric(SHIFT)[name],metric(RANDOM)[name],rel_tol=2e-5)
                    extra = frame(RANDOM)
                    diff = (extra.astype(np.float64)-base)/255
                    assert abs(np.sqrt(np.mean(diff**2))-metric(RANDOM)["rgb_rmse"])<1/255
                else:
                    extra = np.ma.array(field, mask=roi.numpy())
                    assert abs(np.sqrt(np.mean(extra.compressed()**2))-metric(SHIFT)["outside_rmse"])<1/255
                models.append((base,shift,extra))
            by_seed[seed]=models
        records.append((inputs,by_seed))
    print("Verified",scene,len(records),"sources and",len(records)*4,"paired output grids.",flush=True)
    return records


def draw(records,scene,seed):
    photo=scene=="photo"
    pooled=seed is None
    assert not (photo and pooled)
    if pooled:
        groups=[("Disk inputs","Original","16 px right"),
                ("Change outside the disk","VAE","RAE")]
    else:
        groups=[("Photo inputs" if photo else "Disk inputs","Original","16 px right"),
                ("Denoised baseline","VAE","RAE"),
                ("Image shift" if photo else "Disk shift","VAE","RAE"),
                ("Random latent step" if photo else "Outside the disk","VAE","RAE")]
    # Place each image on a square. The native tensors are embedded losslessly in PDF.
    gap, gutter, margin = 1.5, 5., 1.
    side = 47. if not pooled else 68.
    group = 2*side+gap
    width=2*margin+len(groups)*group+(len(groups)-1)*gutter
    head=32.
    bottom=15. if not photo else 1.
    height=head+len(records)*side+(len(records)-1)*gap+bottom
    fig=plt.figure(figsize=(width/72,height/72),dpi=120,facecolor="white")
    def label(x,y,s,fontsize=7.6,col=INK,weight="normal",ha="center"):
        fig.text(x/width,1-y/height,s,fontsize=fontsize,color=col,weight=weight,
                 ha=ha,va="center",fontfamily="DejaVu Sans")
    def axis(x,y,w,h):
        return fig.add_axes([x/width,1-(y+h)/height,w/width,h/height])
    for g,(title,l,r) in enumerate(groups):
        x=margin+g*(group+gutter)
        label(x+group/2,6,title,8.0,weight="bold")
        fig.add_artist(Line2D([x/width,(x+group)/width],[1-14/height]*2,
                          lw=.65,transform=fig.transFigure,color="#C6CED6"))
        for i,lab in enumerate((l,r)):
            label(x+side/2+i*(gap+side),23,lab,7.6,PALETTE[i] if g else TEXT,
                  "bold" if g else "normal")
    for j,(inputs,by_seed) in enumerate(records):
        if pooled:
            # Mean of the two per-seed pixelwise RMS maps, as in results/outside.png.
            extra=[np.ma.mean(np.ma.stack([by_seed[s][m][2] for s in C["seeds"]]),axis=0)
                   for m in (0,1)]
            images=[*inputs,*extra]
        else:
            images=[*inputs,*(by_seed[seed][m][v] for v in range(3) for m in (0,1))]
        for i,frame in enumerate(images):
            x=margin+(i//2)*(group+gutter)+(i%2)*(side+gap)
            ax=axis(x,head+j*(side+gap),side,side)
            ax.set_axis_off()
            if frame.ndim==2:
                ax.imshow(frame,cmap=CMAP,vmin=0,vmax=LIMIT,interpolation="none")
            else:
                ax.imshow(frame,interpolation="none")
    if not photo:
        y=height-6.5
        label(margin,y,"Pixel RMSE" if not pooled else "Pixel RMSE across two seeds",7.1,TEXT,ha="left")
        start=56. if not pooled else 119.
        label(start-5,y,"0",6.8,TEXT)
        bar=axis(start,y-2.2,58.,4.4)
        bar.imshow(np.linspace(0,1,256)[None,:],interpolation="nearest",aspect="auto",cmap=CMAP)
        bar.set_axis_off()
        label(start+61,y,"0.15+",6.8,TEXT,ha="left")
        label(width-margin,y,"Disk mask",7.1,TEXT,ha="right")
        fig.add_artist(Rectangle(((width-margin-46)/width,1-(y+2.6)/height),6/width,5.2/height,
                       transform=fig.transFigure,facecolor=CMAP.get_bad(),edgecolor="none"))
    stem="disk_outside_both_seeds" if pooled else f"{scene}_seed{seed}"
    title="Shift versus norm-matched random perturbation" if photo else "Moving the disk"
    note=f"Original SNR {TARGET:.3f}. " + ("Two-seed mean of paired difference maps." if pooled
                else f"Seed {seed}. Shared noise within each model. 16-pixel rightward shift.")
    for ext in ("pdf","png"):
        meta={"Title":title,("Subject" if ext=="pdf" else "Description"):note}
        fig.savefig(OUT/f"{stem}.{ext}",dpi=DPI,facecolor="white",metadata=meta)
    plt.close(fig)
    print("Saved",stem,flush=True)


if __name__=="__main__":
    data={s:collect(s) for s in ("photo","disk")}
    for seed in C["seeds"]:
        for scene in ("photo","disk"):
            draw(data[scene],scene,seed)
    draw(data["disk"],"disk",None)
