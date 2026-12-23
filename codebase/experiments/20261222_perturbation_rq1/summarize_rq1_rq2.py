"""Static offline figures for RQ1 and the latest verified, paired RQ2 results.

From 20261222_perturbation_rq1, source environment.sh and run
"$PYTHON" summarize_rq1_rq2.py. Use --refresh to verify newly completed
RQ2 shards before rendering. No weights or training state are modified.
"""
import csv
import json
import os
from pathlib import Path
from functools import lru_cache
import subprocess
import sys
from collections import defaultdict

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
import book

A = Path(__file__).resolve().parent
B = A.parent/"20261222_alignment_rq2"
OUT = A/"results"/"visuals"
OUT.mkdir(exist_ok=True, parents=True)
if "--refresh" in sys.argv and not (B/"results/coverage.json").exists():
    subprocess.run([sys.executable,"ledger.py","partial"],cwd=B, check=True)
    subprocess.run([sys.executable,str(A/"contrast.py"),"--partial"],cwd=B, check=True)
full = (B/"results/coverage.json").exists()
q2 = B/("results" if full else "cache/partial")
q1 = A/"results"
cfg = json.loads((A/"plan.json").read_text())
cov1, cov2 = [json.loads((d/"coverage.json").read_text()) for d in [q1,q2]]
assert cov1["verified"]==288 and cov1["complete"]
fontfile = Path(os.getenv("PLOT_CJK", A.parent/"20261222_interpolation_mechanisms/cache/triplet-cjk.ttf"))
if not fontfile.exists():
    import pymupdf
    fontfile = A/"cache/report-cjk.ttf"
    book.atomic(fontfile,pymupdf.Font("cjk").buffer)
zh = FontProperties(fname=fontfile)
mpl.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans",
                     "axes.unicode_minus":False,"image.interpolation":"none"})
ink,muted,grid,bg = "#122D3A","#475F6C","#D4DFE2","#F0F5F6"
blue,orange,teal = "#175C9E","#B8431C","#006E65"
systems = [("vanilla","VAE + SiT",blue),("rae","RAE + DiT",orange)]
W,H = 1200,800
proj = "rgb_projection"
def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def table(p):
    tab = defaultdict(dict)
    for r in csvrows(p/"by_image.csv"):
        assert r["seeds"]=="2"
        key = (r["model"],r["scene"],r["edit"],r["stage"],r["schedule"],float(r["t"]))
        assert r["image"] not in tab[key]
        tab[key][r["image"]]=r
    return tab

data1,data2 = table(q1),table(q2)

def measure(m,e,k=proj,scene="photo",t=.55,stage="final",schedule="fixed",db=data1):
    if stage=="direct":
        schedule,t="none",0.
    return {key:float(row[k]) for key,row in db.get((m,scene,e,stage,schedule,t),{}).items()}

def avg(*args,**kwargs):
    items=measure(*args,**kwargs)
    assert len(items)==8
    return np.mean(list(items.values()))

def xy(x,y):
    return x/W,1-y/H

def strip(x,y,w,h,color):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,facecolor=color,linewidth=0,
                             transform=fig.transFigure,zorder=-1))

def text(x,y,s,size=17,c=ink,ha="left",weight="normal",latin=False):
    chinese=not latin and not s.isascii()
    return fig.text(*xy(x,y),s,ha=ha,va="center",fontproperties=zh if chinese else None,
                    fontsize=size*.72,color=c,weight=weight,linespacing=1.25)

def rule(x,y,w,c=grid):
    strip(x,y,w,1,c)

def axis(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])

def start(n,topic,title,sub):
    global fig
    fig=plt.figure(figsize=(12,8),dpi=100,facecolor="white")
    text(48,31,"LATENT PERTURBATION     /     "+topic,14,teal,weight="bold")
    text(1152,31,f"{n:02d}    /    07",14,muted,"right",weight="bold")
    text(46,83,title,34,ink)
    text(48,129,sub,17,muted)
    rule(48,154,1104)

def finish(name,note):
    rule(48,743,1104)
    text(48,769,note,15,muted)
    fig.canvas.draw()
    r=fig.canvas.get_renderer()
    for label in fig.texts:
        box=label.get_window_extent(r)
        assert box.x0>=0 and box.x1<=1200 and box.y0>=0 and box.y1<=800, (label.get_text(),box)
    fig.savefig(OUT/(name+".png"),dpi=165,facecolor="white")
    pdf.savefig(fig,dpi=180)
    plt.close(fig)

@lru_cache(maxsize=4)
def tiles(m,scene,i,seed,t):
    # Decode the data matrix directly from the original experiment output.
    job=(m,scene,i,seed,t)
    c={"root":A,"sig":cov1["signature"]}
    assert book.read(c,job) is not None
    with Image.open(book.path(c,job).with_suffix(".png")) as im:
        return np.array(im).reshape(5,256,11,256,3).transpose(0,2,1,3,4)

def sample(x,y,size,m,i,col,scene="photo",seed=0,t=.55,row=3):
    ax=axis(x,y,size,size)
    ax.imshow(tiles(m,scene,i,seed,t)[row,col])
    ax.set_axis_off()

def legend(x,y):
    for j,(_,name,c) in enumerate(systems):
        a=x+j*153
        fig.add_artist(Line2D([a/W,(a+24)/W],[1-y/H]*2,color=c,linewidth=2.2,
                               marker="o" if not j else "s",markersize=4.5,markevery=[0],
                               transform=fig.transFigure))
        text(a+34,y,name,16,c,weight="bold")

def bars(x,y,title,values,limit,prec=3):
    text(x,y,title,18)
    for j,(_,_,c) in enumerate(systems):
        v=values[j]
        yy=y+34+j*32
        text(x,yy,["VAE","RAE"][j],15,c,weight="bold")
        strip(x+47,yy-7,198,14,bg)
        strip(x+47,yy-7,v/limit*198,14,c)
        text(x+318,yy,f"{v:.{prec}f}",17,c,"right",weight="bold")

def overview():
    start(1,"RQ1   /   MAIN RESULT","整图平移时 RAE 的方向响应更强，整图偏绿时 VAE 更强",
          "同一张照片分别做三种改动。沿每行从左往右看，所有改动都与本行的未改动输出比较。")
    for j,name in enumerate(["未改动","右移 16 像素","混入 15% 绿色","等长随机扰动"]):
        text(136+183*j,191,name,18,ink,"center")
    for k,(m,name,c) in enumerate(systems):
        y=220+227*k
        for j,col in enumerate([0,1,6,3]):
            sample(48+183*j,y,175,m,1,col)
        text(48,y+197,name,17,c,weight="bold")
        text(771,y+197,["VAE 后验均值","DINOv2-B 特征"][k],15,muted,"right")
    text(832,191,"8 张照片的平均结果",19,teal)
    for j,(title,edit,key,cap) in enumerate([
        ("右移方向投影","move_true",proj,1.),("偏绿方向投影","color_true",proj,1.),
        ("随机扰动产生的像素变化","move_random","rgb_rmse",.2)]):
        bars(832,242+137*j,title,[avg(m,edit,key) for m,_,_ in systems],cap)
    rule(48,658,1104)
    text(48,683,"每张照片上，RAE 的平移投影都更高，偏绿投影和随机扰动引起的像素变化都更小。",19)
    text(48,714,"投影为 1 表示沿目标方向的变化量与目标一致。随机扰动与平移在各自空间内等长，像素变化用 RGB 均方根误差衡量。",15,muted)
    finish("01_overview","示例为第 2 张底图，种子 0。统计先合并每张图的两个种子，再对 8 张图取均值。固定 t = 0.55，空类别，250 步 SDE。")


def linepanel(x,y,w,h,series,labels,offsets,top=1.12,step=.25,prec=2):
    ax=axis(x,y,w,h)
    ax.set_xlim(-.18,len(labels)-.82)
    ax.set_ylim(-.065*top,top)
    for a in ax.spines.values():
        a.set_visible(False)
    ax.set_xticks(range(len(labels)),labels,fontproperties=zh,fontsize=11.3)
    ticks=np.arange(0,top+.00001,step)
    ax.set_yticks(ticks,[f"{v:.2f}" for v in ticks],fontsize=9.6)
    ax.tick_params(length=0,pad=7,colors=muted)
    ax.grid(axis="y",linewidth=.68,color=grid)
    ax.set_axisbelow(True)
    for j,((m,_,c),s) in enumerate(zip(systems,series)):
        xs=np.arange(len(labels))+.022*(2*j-1)
        if s.ndim==2:
            ax.plot(xs,s.T,color=c,lw=.72,alpha=.16)
            s=s.mean(0)
        ax.plot(xs,s,color=c,lw=2.3,marker="os"[j],ms=6)
        for x0,y0,offset in zip(xs,s,offsets[j]):
            ax.annotate(f"{y0:.{prec}f}",(x0,y0),xytext=offset,textcoords="offset points",
                        va="center",ha="center",fontsize=11.5,color=c,weight="bold")

def stages():
    start(2,"RQ1   /   ENCODING AND DENOISING","偏色在直接解码时已减弱，去噪后进一步消失",
          "比较各阶段输出沿目标改动的投影。细线代表单张照片，粗线代表 8 张图的平均值。")
    legend(864,190)
    for j,(edit,title) in enumerate([("move_true","整图右移 16 像素"),("color_true","整图混入 15% 绿色")]):
        x=48+571*j
        text(x,192,title,21)
        lines=[]
        for m,_,c in systems:
            readings=[measure(m,edit,stage=s) for s in ["direct","first","final"]]
            lines.append(np.array([[v[i] for v in readings] for i in sorted(readings[0])]))
        offsets=[[(0,14),(0,-15),(0,-15)],[(0,-16),(0,16),(0,15)]] if not j else [
                 [(0,13),(0,13),(0,13)],[(0,15),(0,16),(0,15)]]
        linepanel(x+50,231,459,231,lines,["直接解码","首次预测","最终生成"],offsets)
    rule(48,515,1104)
    text(48,547,"偏色实验中，latent 和可见颜色给出了不同的读数",21,teal)
    for x,s in zip([48,347,535],["最终输出","latent 方向投影","RGB 方向投影"]):
        text(x,588,s,16,muted,"left" if x==48 else "right")
    for j,(m,name,c) in enumerate(systems):
        y=629+45*j
        text(48,y,name,18,c,weight="bold")
        for x,key in [(347,"latent_projection"),(535,proj)]:
            text(x,y,f"{avg(m,'color_true',key):.3f}",20,c,"right",weight="bold")
    text(619,593,"RAE 去噪后的 latent 仍沿原偏色方向变化，",18)
    text(619,625,"但解码图片几乎看不到绿色。",18)
    text(619,669,"两列的参照方向和分母不同，不能相除来估算信息损失。",16,muted)
    text(619,698,"仅凭照片颜色消失，无法判断 latent 中的信息是否消失。",16,muted)
    finish("02_stages","直接解码不加噪。首次预测指第一次估计的干净图像，最终生成指 250 步后解码的图像。后两者均从 t = 0.55 开始。")

def local():
    start(3,"RQ1   /   LOCAL CONTROL","只移动红球，两种系统的球心位移接近",
          "在灰度照片上画半径 32 像素的红球，目标是向右移动 16 像素。打乱和随机对照使用与移动相同的扰动长度。")
    for j,label in enumerate(["未改动","真实右移","打乱移动位置","等长随机扰动","原地换成绿色"]):
        text(282+192*j,187,label,17,ink,"center")
    for k,(m,name,c) in enumerate(systems):
        y=211+177*k
        text(48,y+78,["VAE","RAE"][k],22,c,weight="bold")
        text(48,y+108,["+ SiT","+ DiT"][k],16,muted)
        for j,col in enumerate([0,1,2,3,6]):
            sample(199+192*j,y,166,m,0,col,scene="disk")
    rule(48,571,1104)
    positions=[48,364,596,854,1120]
    for j,label in enumerate(["8 张底图的平均值","球心右移（像素）","右移方向投影","右移相对误差","换色方向投影"]):
        text(positions[j],600,label,16,muted,"right" if j else "left")
    for k,(m,name,c) in enumerate(systems):
        y=635+k*36
        text(48,y,name,17,c,weight="bold")
        for x,edit,key in zip(positions[1:],["move_true"]*3+["color_true"],["red_dx",proj,"relative_error",proj]):
            value=avg(m,edit,key,scene="disk")
            text(x,y,("%0.2f" if key=="red_dx" else "%0.3f")%value,18,c,"right",weight="bold")
    text(48,714,"球心只看红色重心。相对误差同时计入轮廓和背景的变化，越小越好。VAE 在 8 张图中的 7 张上相对误差更低。",17)
    finish("03_local","示例为第 1 张底图，种子 0。每个模型使用各自的未改动输出作为参照。固定 t = 0.55，空类别，250 步 SDE。")

def robustness():
    start(4,"RQ1   /   NOISE AND CONTROLS","加噪后，RAE 的整图平移投影下降得更慢",
          "同一批照片，横轴是加噪系数 t。左图看输出有没有朝目标移动，右图看随机扰动让图像改变了多少。")
    legend(864,190)
    for j,(edit,key,title) in enumerate([("move_true",proj,"平移方向投影"),("move_random","rgb_rmse","随机响应（RGB RMSE）")]):
        x=48+571*j
        text(x,193,title,20)
        values=[np.array([avg(m,edit,key,t=t) for t in [.25,.55,.75]]) for m,_,_ in systems]
        offsets=[[(0,14),(0,-14),(0,-14)],[(0,-14),(0,14),(0,14)]] if j==0 else [
                 [(0,14),(0,14),(0,14)],[(0,-14),(0,-14),(0,-14)]]
        linepanel(x+50,229,454,220,values,["0.25","0.55","0.75"],offsets,
                  top=1.01 if j==0 else .30,step=.25 if j==0 else .10,prec=3)
    rule(48,503,1104)
    text(48,539,"换一种匹配方式，主要趋势还在吗？",21,teal)
    for j,(title,detail) in enumerate([
        ("匹配基准信噪比后的平移投影","固定时间时，VAE 为 0.462，RAE 为 0.652。"),
        ("再匹配编辑后范数的随机响应","只匹配长度时，VAE 为 0.157，RAE 为 0.047。")]):
        x=48+569*j
        text(x,577,title,18)
        text(x,612,detail,16,muted)
        for z,(m,name,c) in enumerate(systems):
            a=avg(m,"move_true",schedule="base_snr") if j==0 else avg(m,"move_random_matched","rgb_rmse")
            text(x+z*210,652,("VAE" if not z else "RAE")+f"   {a:.3f}",21,c,weight="bold")
    text(48,710,"中等噪声下，RAE 的平移投影更高，但整体相对误差也更高（0.849 对 0.802）。沿目标方向移动更多，仍可能带来其他变化。",16)
    finish("04_noise","下方两项以 t = 0.55 为参照。整图平移的扰动长度平均为原 latent 长度的 1.00 倍（VAE）和 0.73 倍（RAE），不能当作微小扰动。")


def alignment():
    start(5,"RQ2   /   PAIRED REPA","对齐损失下降了，VAE 的输出响应只发生小幅变化",
          "每个空间都从同一权重分成两组，使用相同的 65,536 张训练图。每组续训 256 步，比较有无 REPA 的 EMA 模型。")
    trainpath=B/"checkpoints"/cov2["signature"]
    stamps=[json.loads((trainpath/m/"ema.json").read_text()) for m in ["vae_on","vae_off","rae_on","rae_off"]]
    assert all(s["step"]==256 and s["sig"]==cov2["signature"] for s in stamps)
    assert len(set(s["data"] for s in stamps))==1
    text(48,191,"加入 REPA 后的训练对齐损失",20)
    text(48,223,"横轴为训练步数，每 32 步取平均，越低代表投影头越贴近教师。",15,muted)
    loss=axis(103,264,384,230)
    loss.set_xlim(.6,8.52)
    loss.set_ylim(.45,.85)
    loss.set_xticks([1,2,4,6,8],["32","64","128","192","256"])
    loss.set_yticks([.5,.6,.7,.8])
    loss.tick_params(length=0,pad=6,labelsize=10,colors=muted)
    loss.grid(axis="y",color=grid,linewidth=.7)
    for a in loss.spines.values():a.set_visible(False)
    for j,stem in enumerate(["vae","rae"]):
        c=systems[j][2]
        hist=csvrows(trainpath/(stem+"_on")/"history.csv")
        assert len(hist)==256
        z=np.mean(np.array([float(row["alignment"]) for row in hist]).reshape(-1,32),1)
        loss.plot(range(1,9),z,color=c,linewidth=2,marker="os"[j],markersize=5)
        for x,v in [(1,z[0]),(8,z[-1])]:
            loss.annotate(f"{v:.3f}",(x,v),xytext=((-10 if not j else 5) if x==1 else 0,(15 if j else -18) if x==1 else (-16 if j else 15)),
                          textcoords="offset points",ha="center",va="center",fontsize=11,color=c,weight="bold")
    legend(111,556)
    text(560,191,"VAE 的目标方向投影变化",20)
    text(560,223,"浅色点为每张图两个种子的平均，菱形为 8 张图的均值。",15,muted)
    delta=axis(693,260,337,238)
    delta.set_xlim(-.011,.011)
    delta.set_ylim(-.5,3.5)
    delta.set_xticks([-.01,-.005,0,.005,.01],["−0.010","−0.005","0","+0.005","+0.010"])
    delta.tick_params(length=0,colors=muted,labelsize=10)
    delta.set_yticks([])
    delta.grid(axis="x",color=grid,lw=.7)
    delta.axvline(0,color=muted,lw=1)
    for a in delta.spines.values():a.set_visible(False)
    for j,(scene,e,title) in enumerate([("photo","move_true","整图右移"),("photo","color_true","整图偏绿"),
                                        ("disk","move_true","红球右移"),("disk","color_true","红球换色")]):
        off,on=[measure(m,e,scene=scene,db=data2) for m in ["vae_off","vae_on"]]
        assert set(off)==set(on) and len(on)==8
        diff=np.array([on[i]-off[i] for i in sorted(on)])
        y=3-j
        delta.scatter(diff,y+np.linspace(-.21,.21,len(diff)),color="#83B1D9",s=18,zorder=3)
        delta.scatter([diff.mean()],[y],color=blue,marker="D",s=40,zorder=4)
        text(560,290+j*59.5,title,17)
        text(1148,290+j*59.5,f"{diff.mean():+.4f}",17,blue,"right",weight="bold")
    text(860,554,"加入 REPA 后减去对照组，固定 t = 0.55",16,muted,"center")
    rule(48,590,1104)
    if not cov2["complete"]:
        n=cov2["verified"]-288
        text(48,623,f"RAE + REPA 的扰动评估已核验 {n} / 96 份。其余三组各完成 96 份，跨空间比较仍待补齐。",18,teal)
    else:
        ds=[]
        for e in ["move_true","color_true"]:
            ds.append(avg("rae_on",e,db=data2)-avg("rae_off",e,db=data2))
        text(48,623,f"四组评估均已完成。RAE 加入 REPA 后，整图右移投影变化为 {ds[0]:+.4f}，偏绿投影变化为 {ds[1]:+.4f}。",18,teal)
    text(48,663,"两边都用第 8 层预测干净的 DINOv2-B 特征，对齐权重为 0.5。RAE 的教师也是其输入编码器。",17)
    text(48,698,"投影头本身也在学习。仅靠损失下降，无法判断骨干的表示改变了多少，也无法推断长期训练或 FID 收益。",17)
    finish("05_repa",f"本次汇总使用 1 个训练种子和 2 个推理种子。RQ2 已核验 {cov2['verified']} / {cov2['total']} 份，所有训练组均已完成。对齐损失为 1 减去逐位置余弦相似度。")

def gallery(part):
    start(6+part,"RQ1   /   PHOTO EXAMPLES",f"逐张核对整图实验  ·  第 {1+4*part} 至 {4+4*part} 张",
          "先在同一组的四列之间比较，再看另一个模型。随机扰动与真实平移在各自的 latent 空间里等长。")
    for k,(m,name,c) in enumerate(systems):
        left=65+552*k
        text(left,182,name,18,c,weight="bold")
        for j,col in enumerate([0,1,6,3]):
            x=left+j*132
            text(x+62,213,["未改动","右移 16 像素","偏绿","随机扰动"][j],15,ink,"center")
            for i in range(4):
                if j==0 and k==0:
                    text(43,290+126*i,f"{i+4*part+1:02d}",13,muted,"center",weight="bold")
                sample(x,229+126*i,122,m,4*part+i,col)
    finish(f"0{6+part}_examples_{part+1}","全部为实验原始输出。固定 t = 0.55，种子 0，空类别，250 步 SDE。每行同一张底图，不同系统的未编辑输出也可能不同。")

if __name__=="__main__":
    meta=dict(Title="VAE 和 RAE 如何响应 latent 扰动",Subject="RQ1 与 RQ2 · 配对扰动和 REPA 短训")
    path=OUT/"latent_perturbation_zh.pdf"
    with PdfPages(path.with_suffix(".tmp"),metadata=meta) as pdf:
        overview()
        stages()
        local()
        robustness()
        alignment()
        gallery(0)
        gallery(1)
    path.with_suffix(".tmp").replace(path)
    book.atomic(OUT/"coverage.json",book.encode({"rq1":cov1,"rq2":cov2}))
    print(path,cov2)

