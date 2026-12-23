"""Make local, offline contact sheets. The three real photos always come from the manifest."""
import csv
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

from examples import OUT, SPACES, SAMPLES, photo, render_path
from retrieve import ROOT, PRIOR, save

FONT = FontProperties(fname=str(PRIOR / "cache/triplet-cjk.ttf"))
INK = "#123148"
TEAL = "#006D64"
GOLD = "#AA501D"
MUTED = "#425F73"
NAMES = dict(vae="VAE",rae="RAE",raev2="RAEv2")


def write_figure(fig, name, pdf=None):
    if pdf is not None:
        pdf.savefig(fig, facecolor="white", dpi=150)
    for extension in ("png","pdf"):
        buf = BytesIO()
        fig.savefig(buf, format=extension, facecolor="white", dpi=150)
        save(ROOT/"private"/f"{name}.{extension}",buf.getvalue())
    plt.close(fig)


def make(title, subtitle, examples, filename, spaces=SPACES, footnote="", pdf=None):
    """Each row is a caption, three indices, and one set of measurements per space."""
    columns = 3+len(spaces)
    w = columns * 2.08 + .72
    h = 1.96 + 2.8*len(examples)
    fig = plt.figure(figsize=(w,h))
    def label(x,y,value,size=10.8,color=INK,center=False):
        fig.text(x/w,1-y/h,value,fontsize=size,color=color,ha="center" if center else "left",
                 fontproperties=FONT,va="baseline")
    label(.38,.38,title,18)
    label(.38,.69,subtitle,10.3,MUTED)
    for j,header in enumerate(["A 原图","B 真实候选","C 原图"]+[NAMES[m]+" 解码中点" for m in spaces]):
        label(.36+2.08*(j+.5),1.09,header,11,TEAL if j==1 else INK,True)
    for i,(caption,abc,scores) in enumerate(examples):
        a,b,c = abc
        y=1.2+i*2.8
        label(.4,y+.16,caption,10.6,TEAL)
        for j in range(columns):
            ax = fig.add_axes([(.4+j*2.08)/w, 1-(y+2.27)/h, 2/w,2/h])
            if j<3:
                idx=abc[j]
                pixels=photo(idx)
                cap=f"{idx}  {SAMPLES[idx]['name']}"
            else:
                m=spaces[j-3]
                with Image.open(render_path(m,a,c)) as im:
                    pixels=im.copy()
                r,rank=scores[m]
                cap=f"r = {r:.3f}     B 排名 {rank}"
            ax.imshow(pixels,interpolation="nearest")
            ax.set_axis_off()
            label(.36+2.08*(j+.5),y+2.48,cap,min(9.6,230/len(cap)),
                  TEAL if j==1 else MUTED,True)
    label(.38,h-.40,footnote,9.9,MUTED)
    label(.38,h-.15,"r = 真实 B 到特征中点的距离 / 两端特征距离。排名在同一对 A、C 的其余 2,998 张照片中计算。",9.2,MUTED)
    write_figure(fig,filename,pdf)


def vae_page():
    from examples import check
    rows=[]
    for title,abc in [
        ("全部 3,000 张中误差最小的组合",(1837,92,2300)),
        ("三张都属于家犬，且 B 是全库最近邻",(163,230,264)),
        ("三张都是挂钩，同一细类内误差最小的组合",(2200,600,2201))]:
        r,_,rank=check(abc,"vae")
        rows.append((title,abc,{"vae":(r,rank)}))
    make("VAE 中点检索  /  几何距离与图像内容",
         "三张真实照片分别编码。最后一列只取 A、C 的特征均值并解码。",rows,
         "vae_examples",["vae"],"在误差最低的 100 对端点中，62 对都选中了同一张蜂虎照片作为 B。")


def from_csv(input_path):
    with input_path.open() as f:
        return {r["group"]: r for r in csv.DictReader(f)}


def by_group(cross, items):
    rows=[]
    for k,title in items:
        r=cross[k]
        abc=tuple(int(r[c]) for c in "abc")
        scores={m:(float(r[m+"_r"]),int(r[m+"_rank"])) for m in SPACES}
        rows.append((title,abc,scores))
    return rows


if __name__=="__main__":
    vae_page()
