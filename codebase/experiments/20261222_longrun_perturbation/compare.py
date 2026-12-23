"""Render the matched-SNR comparison straight from the verified probe matrices."""
import csv
from pathlib import Path
from functools import lru_cache
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from ledger import config, reference, book, ROOT
from utils import center_crop_arr

C = config()
R = reference()
FIG = ROOT/"results"
FIG.mkdir(exist_ok=True)
font = FontProperties(fname=ROOT.parent/"20261222_interpolation_mechanisms/cache/triplet-cjk.ttf")
models = ["vanilla","sit_release","rae"]
names = ["SiT-XL/2 · 100k","SiT-XL/2 · 7M","RAE · DiT-DH-XL"]
colors = ["#526371","#135EA0","#B34720"]
ink,muted = "#152F40","#465F6E"


def text(fig,x,y,s,size=13,ha="left",color=ink,bold=False):
    return fig.text(x,y,s,fontsize=size,fontproperties=font if not s.isascii() else None,
                    weight="bold" if bold else "normal",ha=ha,va="center",color=color)


@lru_cache(maxsize=8)
def source(idx):
    label = C["classes"][idx]
    path=book.source(label)
    assert book.sha(path.read_bytes())==C["images"][str(label)]
    with Image.open(path) as im:
        rgb=center_crop_arr(np.asarray(im.convert("RGB")),256).astype(np.float32)/255
    green=rgb+C["tint"]*(np.array([.05,.95,.05],np.float32)-rgb)
    return rgb,green


@lru_cache(maxsize=12)
def result(model,idx,seed,t):
    c = R if model=="vanilla" else C
    job = model,"photo",idx,seed,t
    rows=book.read(c,job)
    if rows is None:
        raise RuntimeError(f"Unfinished {job}")
    with Image.open(book.path(c,job).with_suffix(".png")) as im:
        panels=np.array(im).reshape(5,256,11,256,3).transpose(0,2,1,3,4)
    return panels,{(r["schedule"],r["edit"]):r for r in rows if r["stage"]=="final"}


def example(idx,seed,t=.55,mode="base_snr",pdf=None):
    rgb=source(idx)
    fig,axs=plt.subplots(2,4,figsize=(12.4,7.5),dpi=100)
    fig.subplots_adjust(left=.092,right=.983,top=.829,bottom=.106,wspace=.043,hspace=.044)
    row=4 if mode=="base_snr" else 3
    title="匹配基准信噪比" if mode=="base_snr" else "固定加噪时间"
    text(fig,.037,.953,f"{title}   /   底图 {idx+1}   /   种子 {seed}",18)
    text(fig,.972,.95,"ImageNet 256    /    SDE 250    /    null class",11,"right",muted)
    data=[]
    for i in range(4):
        if i==0:
            frames=rgb
            sub="两边使用相同的照片"
            label="共同输入"
            color=ink
        else:
            m=models[i-1]
            grid,records=result(m,idx,seed,t)
            base=records[(mode,"base")]
            if mode=="base_snr":
                assert abs(base["snr"]-((1-t)/t)**2)<1e-5
            frames=[grid[row,j].astype(np.float32)/255 for j in [0,6]]
            sub=f"t = {base['actual_t']:.3f}     SNR = {base['snr']:.3f}"
            label=names[i-1]
            color=colors[i-1]
            data.append(dict(model=m,seed=seed,image=C["classes"][idx],schedule=mode,
                             time=base["actual_t"],snr=base["snr"],
                             baseline_distance_to_source=float(np.mean((frames[0]-rgb[0])**2)**.5),
                             tint_distance_to_source=float(np.mean((frames[1]-rgb[0])**2)**.5),
                             tint_projection=records[(mode,"color_true")]["rgb_projection"]))
        for j in (0,1):
            axs[j,i].imshow(frames[j],interpolation="none")
            axs[j,i].set_axis_off()
        x=axs[0,i].get_position().x0+axs[0,i].get_position().width/2
        text(fig,x,.893,label,14,"center",color,True)
        text(fig,x,.853,sub,10.5,"center",muted)
    for j in (0,1):
        axs[j,0].text(-.19,.5,["原图","加绿"][j],ha="center",va="center",fontproperties=font,
                      fontsize=14,color=ink,transform=axs[j,0].transAxes)
    text(fig,.54,.059,"下排输入混入 15% 绿色。每列上下共用加噪与采样随机数。SNR 按原图 latent 的均方根与理论噪声功率计算。",11.5,"center",muted)
    text(fig,.54,.026,"100k 为早期对照，7M 和 RAE 为官方长训权重。两版 SiT 的 latent 缩放均为 0.18215。",11,"center",muted)
    if idx==1:
        fig.savefig(FIG/f"dog_{mode}_seed{seed}.png",dpi=128)
    if pdf:
        pdf.savefig(fig,dpi=144)
    plt.close(fig)
    return data


def dog():
    data=[]
    with PdfPages(FIG/"dog.pdf") as pdf:
        for mode in ("base_snr","fixed"):
            for s in C["seeds"]:
                data.extend(example(1,s,mode=mode,pdf=pdf))
    book.csv_file(FIG/"dog.csv",data)


if __name__=="__main__":
    dog()

