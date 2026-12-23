"""An audit of the completed reference. No GPU or new inference.

Verify the chord geometry in two ways using recorded unrounded latent distances.
Plot original direct-decode midpoint samples for all pairs, never just a best seed.
"""
import csv
from io import StringIO
import math
from statistics import mean
import ledger as book


def geometry(rows):
    paths={}
    for r in rows:
        if r["path"]=="linear" and r["model"]=="direct" and int(r["seed"])==0:
            paths.setdefault((int(r["pair"]),r["codec"]),[]).append(r)
    for (p,space),line in sorted(paths.items()):
        a,b=[float(r["latent_in_rms"]) for r in (line[0],line[-1])]
        chord=float(line[-1]["input_shift"])
        mid=next(r for r in line if float(r["alpha"])==.5)
        m=float(mid["latent_in_rms"])
        ca=(a*a+b*b-chord**2)/(2*a*b)
        cb=(4*m*m-a*a-b*b)/(2*a*b)
        assert math.isclose(ca,cb,abs_tol=2e-6)
        assert math.isclose(m*m,((a*a+b*b)/2-chord**2/4),abs_tol=2e-6)
        yield dict(pair=p,codec=space,rms_a=a,rms_b=b,rms_mid=m,
                   relative_mid=2*m/(a+b),cosine=ca,top1_mid=mid["top1"])


def run():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np
    from PIL import Image
    import records
    cfg=records.plan()
    assert records.complete(cfg)
    ref=book.PARENT/"results/paths.csv"
    with ref.open() as f:
        data=list(geometry(csv.DictReader(f)))
    buffer=StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
    out=book.ROOT/"reference"
    book.write(out/"chords.csv",buffer.getvalue().encode())
    view=book.ROOT/"private"
    view.mkdir(exist_ok=True)
    codecs=["vae","rae","raev2"]
    colors=["#345C9F","#00756A","#805597"]
    ink="#113246"
    for space in codecs:
        entries=[r for r in data if r["codec"]==space]
        print(space, "mean cosine",mean(r["cosine"] for r in entries),
              "relative midpoint",mean(r["relative_mid"] for r in entries))
    def strip(c,p):
        job=(c,"direct",p,0,0.)
        obj=records.read_shard(cfg,job)
        assert obj
        with Image.open(records.target(cfg,job).with_suffix(".png")) as im:
            tiles=np.asarray(im).reshape(256,-1,256,3).transpose(1,0,2,3)
        record=next(r for r in data if r["pair"]==p and r["codec"]==c)
        assert record["top1_mid"]==obj["rows"][4]["top1"]
        assert record["rms_mid"]==obj["rows"][4]["latent_in_rms"]
        return tiles
    fig=plt.figure(figsize=(12,9.4),facecolor="white")
    fig.text(.04,.936,"What changes at a 50:50 mix?",fontsize=23,weight="bold",color=ink)
    fig.text(.04,.897,"Four ImageNet pairs   /   direct decoding only   /   no added noise   /   reference run, 21 Dec 2026",fontsize=12,color="#516878")
    grid=fig.add_gridspec(4,6,left=.066,right=.95,top=.817,bottom=.137,
                           width_ratios=[1,1,1,1,1,1.77],wspace=.11,hspace=.29)
    for p in range(4):
        by_codec={c:strip(c,p) for c in codecs}
        for j,title in enumerate(["Cat","Dog","VAE","RAE","RAEv2"]):
            ax=fig.add_subplot(grid[p,j])
            if p==0:
                ax.set_title(title,fontsize=12,color=ink if j<2 else colors[j-2],pad=10,weight="bold")
            if j<2:
                ax.imshow(by_codec["vae"][j*8])
            else:
                c=codecs[j-2]
                r=next(x for x in data if x["pair"]==p and x["codec"]==c)
                ax.imshow(by_codec[c][4])
                ax.text(.5,-.126,r["top1_mid"],ha="center",transform=ax.transAxes,fontsize=9.7,color=ink)
            if not j:
                ax.text(-.17,.5,f"Pair {p}",rotation=90,ha="center",va="center",color=ink,weight="bold",transform=ax.transAxes)
            ax.axis("off")
        ax=fig.add_subplot(grid[p,5])
        ax.set_xlim(-.35,.51)
        ax.set_ylim(-.45,2.45)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([-.2,0,.2,.4])
        ax.tick_params(axis='x',length=0,colors="#586D7E",labelsize=8)
        ax.axvline(0,color="#9DADB6",lw=1,zorder=0)
        if p==0: ax.set_title("Latent cosine (A, B)",fontsize=12,color=ink,pad=10,weight="bold")
        for j,(c,col) in enumerate(zip(codecs,colors)):
            v=next(x["cosine"] for x in data if x["codec"]==c and x["pair"]==p)
            ax.barh(2-j,v,.46,color=col)
            ax.text(v+(.014 if v>=0 else -.014),2-j,f"{v:+.2f}",fontsize=10,color=col,
                    ha="left" if v<0 and v>-.02 else "right" if v<0 else "left",va="center")
    fig.text(.04,.063,"First two columns show VAE reconstructions. Middle columns show the decoded latent midpoint and its ResNet-50 top label.",fontsize=10,color=ink)
    fig.text(.04,.038,"Cosine uses the full normalized latent tensors. It includes layout, color and background, and is not a measure of semantic accuracy.",fontsize=10,color=ink)
    fig.savefig(view/"reference_geometry.pdf")
    fig.savefig(view/"reference_geometry.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    run()

