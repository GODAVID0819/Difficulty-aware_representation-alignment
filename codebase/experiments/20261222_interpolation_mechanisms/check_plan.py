"""Check selected image pairs and protocol. Draw a key to the token annotations."""
import math
from io import BytesIO
from collections import Counter
import torch
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

import ledger as book
from probe import load_pair, masks
from geometry import translate_pair


def run():
    cfg=book.config()
    jobs=list(book.tasks(cfg))
    assert len(jobs)==len(set(jobs))==660
    assert {key:cfg[key] for key in ["batch_limit","gpus","tf32","steps","final_noise","fraction","seeds","denoisers"]}=={
        key:cfg["reference"][key] for key in ["batch_limit","gpus","tf32","steps","final_noise","fraction","seeds","denoisers"]}
    assert cfg["noise"]==[.25,.55,.75]
    assert len(cfg["grid"])==9 and cfg["grid"]==cfg["control_grid"]
    assert cfg["layers"]==list(range(1,29))
    assert [r["classes"] for r in cfg["cases"] if r["controls"]]==cfg["reference"]["pairs"]
    assert len(cfg["cases"])==20
    sizes=Counter()
    samples=[]
    for p,c in enumerate(cfg["cases"]):
        source,ids=load_pair(c["classes"],"cpu")
        assert ids==[cfg["inputs"][str(k)] for k in c["classes"]]
        if c.get("shift"):
            source=translate_pair(source[0],c["shift"])
        samples.append(source.permute(0,2,3,1).numpy())
    for job in jobs:
        tags=book.layout(cfg,job)
        assert len(tags)==len(set(tags))
        sizes.update([k for k,a in tags])
    out=book.ROOT/"private"
    out.mkdir(exist_ok=True)
    buf=BytesIO()
    with PdfPages(buf) as pdf:
        fig=plt.figure(figsize=(11,12.5))
        gs=fig.add_gridspec(5,8,left=.035,right=.965,top=.89,bottom=.07,wspace=.06,hspace=.38)
        fig.text(.04,.952,"20 input pairs  /  before inference",fontsize=21,weight="bold",color="#10314B")
        fig.text(.04,.918,"First row: reference cats & dogs. Middle rows: pairs grouped by visual composition. Last row: 64 px translation.",fontsize=11,color="#314E6D")
        for p,c in enumerate(cfg["cases"]):
            for i in range(2):
                ax=fig.add_subplot(gs[p//4,2*(p%4)+i])
                ax.imshow(samples[p][i])
                ax.set_axis_off()
                ax.text(.5,-.12,f"ID {c['classes'][i]}",transform=ax.transAxes,ha="center",fontsize=8)
                if not i:
                    title=f"P{p:02d}    {c['group'].replace('_',' ')}"
                    ax.text(1.03,1.055,title,ha="center",weight="bold",transform=ax.transAxes,fontsize=9,color="#00796C")
        fig.text(.04,.028,"A/B: related categories. C/D: cats and dogs. E/F: distant categories. Repeated images across pairs reduce independence.",fontsize=10,color="#314E6D")
        pdf.savefig(fig,dpi=170)
        fig.savefig(out/"inputs.png",dpi=105)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(10,11))
        fig.subplots_adjust(left=.05,right=.95,top=.88,bottom=.093,wspace=.05,hspace=.12)
        fig.text(.05,.95,"Which patches are edited?",fontsize=21,weight="bold",color="#10314B")
        fig.text(.05,.918,"One 2 × 2 box per intervention on a 16 × 16 grid. Local edits mix 50% of the dog tokens into the cat.",fontsize=11,color="#314E6D")
        colors={"eye":"#FFE24B","nose":"#EB5694","ear":"#FF9D42","fur":"#29D8E2","background":"#50F283","random":"#C8B3FF"}
        for p,ax in enumerate(axes.flat):
            ax.imshow(samples[p][0],extent=(0,16,16,0))
            ax.set_axis_off()
            ax.set_title(f"Pair {p}",weight="bold",loc="left",color="#00796C")
            for key,m in masks(cfg,cfg["cases"][p],p,"cpu").items():
                label=key[6:]
                y,x=m.nonzero().amin(0).tolist()
                side=cfg["mask_side"]
                assert m.sum()==side**2
                ax.add_patch(Rectangle((x,y),side,side,fill=False,edgecolor=colors[label],lw=2))
                ax.text(x+.06,y+.08,label,color="#10283B",weight="bold",fontsize=7.5,va="top",
                        bbox=dict(facecolor=colors[label],pad=.4,edgecolor="none"))
                print(p,label,y,x)
        fig.text(.05,.046,"Missing anatomy is omitted. These are approximate boxes on the cat image, not segmentations or dog-side correspondences.",fontsize=10,color="#314E6D")
        pdf.savefig(fig,dpi=170)
        fig.savefig(out/"regions.png",dpi=95)
        plt.close(fig)
    book.write(out/"inputs.pdf",buf.getvalue())
    print(len(jobs),"shards",sum(sizes.values()),"panel records",sizes)


if __name__=="__main__":
    run()

