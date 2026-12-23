"""Describe existing, verified panels. No inference and no changes to the run plan."""
import csv
from functools import lru_cache
from io import BytesIO, StringIO
from itertools import product
import re

import numpy as np
from PIL import Image
import pymupdf as pdf
import ledger

cfg=ledger.config()
models=['vae','rae','raev2']
names=['VAE','RAE','RAEv2']
ref=[p for p,x in enumerate(cfg["cases"]) if x["controls"]]
pets=[p for p,x in enumerate(cfg["cases"]) if x["pet_contrast"]]
grid=cfg["grid"]
assert len(pets)==8 and grid==[i/8 for i in range(9)] and cfg["seeds"]==[0,1]
metrics=[]
def log(measure,p,m,value):
    metrics.append(dict(measure=measure,pair=p,model=m,value=value))


@lru_cache(16)
def read(job):
    info=ledger.read(cfg,job)
    if info is None:
        raise ValueError(f"Missing verified strip {job}")
    xy=info["rows"]
    assert all((r["path"],r["alpha"])==("linear",a) for r,a in zip(xy[:9],grid))
    with Image.open(ledger.path(cfg,job).with_suffix('.png')) as f:
        im=np.array(f).reshape(256,-1,256,3).transpose(1,0,2,3)
    return im,xy


def direct(m,p):
    return m,"direct",p,None,0.


def diffusion(m,p,s,t):
    return 'vae',m,p,s,t


def frame(job,k='linear',a=.5):
    im,rows=read(job)
    i=next(i for i,v in enumerate(rows) if (v["path"],v["alpha"])==(k,a))
    return im[i],rows[i]


def series(job):
    im,rows=read(job)
    return im[:9].astype(float)/255,np.array([z["margin"] for z in rows[:9]])


def distance(a,b):
    return np.sqrt(np.square(a-b).mean((1,2,3)))


def stored_metrics():
    results={}
    for m in models:
        same=dark=early=0
        for p in range(len(cfg['cases'])):
            j=direct(m,p)
            ims,scores=series(j)
            rgb=distance(ims[1:],ims[:-1])
            margin=np.abs(np.diff(scores))
            levels=ims.mean((1,2,3))*255
            threshold=min(levels[0],levels[-1])
            mix=frame(j,'encode_blend')[0].mean()
            dark+=int(levels[4]<threshold)
            early+=int(mix<threshold)
            for measure,value in zip(["left_mean","right_mean","mid_mean","encode_blend_mean"],
                                      [levels[0],levels[-1],levels[4],mix]):
                log(measure,p,m,value)
            if p in pets:
                same+=int(np.argmax(rgb)==np.argmax(margin))
                log("max_pixel_change_starts_at",p,m,grid[np.argmax(rgb)])
                log("max_score_change_starts_at",p,m,grid[np.argmax(margin)])
        results[m]=dark,early,same
    print("Darker after latent blend / darker after pixel blend / matching peaks",results,flush=True)
    return results


def paired():
    results=[]
    for t in cfg["noise"]:
        pairs=[]
        for p in ref:
            a,b,c,d=[series(diffusion(m,p,s,t))[0] for m,s in product(["vanilla","repa"],cfg["seeds"])]
            seeds=(distance(a,b)+distance(c,d))/2
            weights=(distance(a,c)+distance(b,d))/2
            log(f"t{t}_mean_change_seed",p,"SiT",seeds.mean())
            log(f"t{t}_mean_change_weights",p,"SiT",weights.mean())
            log(f"t{t}_larger_seed_steps",p,"SiT",int(sum(seeds>weights)))
            pairs.append([seeds,weights])
        arr=np.array(pairs)
        s,w=arr.mean(axis=(0,2))
        results.append((t,s,w,int((arr[:,0]>arr[:,1]).sum())))
    print("noise / mean seed effect / mean weight effect / # larger",results,flush=True)
    return results


doc=pdf.open()
toc=[]
ink=(.07,.18,.25)
dim=(.28,.36,.42)
teal=(0,.44,.39)
rust=(.72,.26,.13)
blue=(.19,.34,.7)
fog=(.94,.96,.97)
pale=(.91,.97,.95)
white=(1,1,1)
rule=(.79,.85,.88)
fonts={k:pdf.Font(k) for k in ("helv","hebo","cjk")}


def text(x,y,s,size=11,c=ink,b=False,center=False,limit=552):
    runs=[]
    for z in re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+",str(s)):
        f=("hebo" if b else "helv") if z.isascii() else "cjk"
        runs.append((z,f,fonts[f].text_length(z,fontsize=1)))
    w=sum(u[2] for u in runs)*size
    if w>limit:
        size*=limit/w
        w=limit
    x-=w/2 if center else 0
    assert x>=0 and x+w<=620 and 10<y<835,(x,y,s)
    for z,f,d in runs:
        page.insert_text((x,y),z,fontname="china-s" if f=="cjk" else f,fontsize=size,color=c,fill=c,
                         render_mode=2 if b and f=="cjk" else 0,border_width=.018)
        x+=d*size


def rect(x,y,w,h,c):
    page.draw_rect((x,y,x+w,y+h),color=None,fill=c)


def start(title,meta,lead,footer):
    global page
    page=doc.new_page(width=620,height=840)
    toc.append([1,title,len(doc)])
    text(34,30,"INTERPOLATION    /    IMAGE NOTES",9,teal,True)
    text(508,30,meta,10,teal,True,True,155)
    rect(34,42,552,1,ink)
    text(34,77,title,21,ink,True)
    for i,s in enumerate(lead):text(34,103+17*i,s,11,dim)
    rect(34,801,552,.7,rule)
    text(34,820,footer,9,dim,limit=480)
    text(557,820,f"{len(doc):02d}   /   04",9,ink,True,True)


def note(title,s1,s2):
    rect(34,719,552,68,pale)
    rect(34,719,3,68,teal)
    text(47,737,title,11,teal,True)
    for i,s in enumerate([s1,s2]):text(47,757+i*16,s,10.2,ink,limit=523)


def tile(x,y,w,job,k="linear",a=.5,cap=None,c=dim):
    im,r=frame(job,k,a)
    pixels=pdf.Pixmap(pdf.csRGB,256,256,im.tobytes(),False)
    page.insert_image((x,y,x+w,y+w),pixmap=pixels)
    if cap is not None:
        if cap=="top":cap=r["prediction"]
        if cap=="light":cap=f"{im.mean():.0f}"
        text(x+w/2,y+w+12,cap,9.2,c,False,True,w+1)
    return r


def table(y,width,rows,dy=23):
    assert sum(width)==552
    for i,r in enumerate(rows):
        top=y+dy*i
        rect(34,top,552,dy,ink if i==0 else (fog if i%2 else white))
        x=34
        for w,s in zip(width,r,strict=True):
            text(x+w/2,top+dy*.5+3.4,s,10,white if not i else ink,not i,True,w-4)
            x+=w
    rect(34,y+len(rows)*dy,552,.7,rule)


footer="直接解码    /    无加噪和去噪    /    20 对输入共用 17 张原图"
start("猫和车各占一半，你先看到了什么？","物体与局部细节",
      ["中间三列都把两张图的特征各取一半。先看图片，再看图下独立分类器给出的第一名。",
       "前两行留意猫的眼睛、车窗和车轮。下面两行看足球上的文字、钟表的指针还在不在。"],footer)
xs=[62+106*i for i in range(5)]
for x,k in zip(xs,["原图 A",*names,"原图 B"]):
    text(x+49,152,k,11,teal,True,True)
for i,p in enumerate([14,15,13,12]):
    y=162+125*i
    text(34,y+53,f"P{p}",9,dim,True)
    for j,a in [(0,0.),(4,1.)]:
        tile(xs[j],y,98,direct("vae",p),"pixels",a)
    for x,m in zip(xs[1:4],models):tile(x,y,98,direct(m,p),cap="top")
text(34,671,"两次猫和车的混合，RAE 都被认成猫，RAEv2 都被认成车。两套结果里都能看到两端留下的细节。",10.7,ink,True)
text(34,692,"P13 的 RAE 图里，表盘和轮辐叠在同一个圆里。P12 的橙色球上能看到足球的图案。",10.5,dim)
note("一张图可以同时支持好几种解释","足球与橙子的中点，三次判断分别是炖锅、南瓜灯和小猪存钱罐。这些名称来自分类器。",
     "它们说明分类器也会受混合线索影响。只看第一名，很容易漏掉另一张输入留下的东西。")


stats=stored_metrics()
start("什么时候开始像狗？什么时候画面变得最多？","两种变化的时间",
      ["同一张猫脸和同一只草地上的狗。每步增加 12.5% 的狗特征。比较同一行相邻的图片。",
       "橙线标出分类器的猫狗分数变化最大的一步，蓝线标出整张图的像素变化最大的一步。"],footer)
xx=[62+59*i for i in range(9)]
for j,a in enumerate(grid):text(xx[j]+26,151,f"{a*100:g}%",9.5,dim,True,True)
def interval(i):
    return f"{100*grid[i]:g}% 到 {100*grid[i+1]:g}%"
for i,(m,name) in enumerate(zip(models,names)):
    y=176+121*i
    job=direct(m,10)
    pics,scores=series(job)
    px=int(distance(pics[:-1],pics[1:]).argmax())
    cat=int(np.abs(np.diff(scores)).argmax())
    assert cat==3
    text(34,y-7,name,11,teal,True)
    for j,a in enumerate(grid):tile(xx[j],y,53,job,"linear",a)
    for k,pos,col,desc in [(0,cat,rust,"猫狗分数"),(1,px,blue,"像素")]:
        yy=y+63+16*k
        text(34,yy+4,desc+"   "+interval(pos),9.5,col,True)
        x=xx[pos]+26.5
        page.draw_line((x,yy),(x+59,yy),color=col,width=2)
        for off in [0,59]:page.draw_circle((x+off,yy),2.8,fill=col,color=None)
text(34,535,"这三行里，判断变化最大的一步相同。像素变化最大的一步，RAE 来得最早，VAE 最晚。",10.8,ink,True)
text(34,564,"扩大到八对猫狗，两种变化落在同一步的次数",13,ink,True)
table(578,[138,138,138,138],[names+["合计"],[f"{stats[m][2]} / 8" for m in models]+[f"{sum(x[2] for x in stats.values())} / 24"]],26)
text(34,656,"全图像素变化用相邻两图的 RGB 均方根差计算，包括亮度、颜色和背景变化。",10.4,dim)
text(34,675,"猫狗分数来自 ResNet-50，先按两组品种数校正，再比较相邻分数差的绝对值。",10.4,dim)
text(34,694,"按九个点的原始测量选最大值。如果两步很接近，换个采样间隔可能改变排序。",10.4,dim)
note("为什么值得同时看图片和分数","分类器可能因为只多了一点鼻子或耳朵的线索就改变判断。整张图的亮度大变时，物体却可能还是原来的。",
     "这里只统计这两种测量是否同步。人会在哪一步改变判断，还没有做过测试。")

start("两张图混合，中间可以比两端都暗","中点的明暗",
      ["下面全是 RAEv2。端点都经过同一套编码和解码。图下是每张图的 RGB 平均值，范围为 0 到 255。",
       "末列先在原图上取像素平均，再编码解码。对比中间列，可以看到调换操作顺序后的差别。"],footer)
xx=[86,211,336,481]
for x,k in zip(xx,["解码 A","先混特征","解码 B","先混像素"]):
    text(x+45,151,k,10.7,teal if x!=211 else rust,True,True)
for i,p in enumerate([11,6,19,7]):
    y=160+112*i
    text(34,y+42,f"P{p}",10,teal,True)
    text(34,y+59,["猫狗","两只猫","平移","两只狗"][i],9.6,dim)
    for j,x in enumerate(xx):
        tile(x,y,90,direct("raev2",p),"encode_blend" if j==3 else "linear",[0,.5,1,.5][j],"light",rust if j==1 else dim)
text(34,621,"20 对中，混合后的图比两个端点都暗的次数",12.3,ink,True)
table(633,[156,132,132,132],[["操作顺序",*names],["先混特征",*[f"{stats[m][0]} / 20" for m in models]],
                           ["先混像素",*[f"{stats[m][1]} / 20" for m in models]]],23)
note("同一只橙子也会发生，另有反方向的例子","P19 只是把一张照片左右各移 32 像素。P7 的两只狗混合后，图却比两端都亮。",
     "混合顺序会影响明暗。仅靠这些图还无法分清编码、特征长度和解码各自起多大作用。")


sensitivity=paired()
start("换随机种子和换模型，哪种变化更显眼？","同一对猫狗的去噪",
      ["下图始终取同一对猫狗的正中点。先看最后一行的左右两组，再看每组内并排的两个模型。",
       "每一行的加噪量固定。随机种子同时控制初始加噪和后续去噪时的随机数。"],
      "VAE + SiT    /    原图对 P1    /    线性插值，空类别，250 步续采样")
xs=[104,220,358,474]
for x,cap in [(216,"种子 0"),(470,"种子 1")]:
    text(x,149,cap,11,teal,True,True)
for i,x in enumerate(xs):
    text(x+55,166,["普通 SiT","SiT + REPA"][i%2],9.6,dim,True,True)
for n,t in enumerate(cfg["noise"]):
    y=176+n*120
    text(34,y+57,f"t = {t:.2f}",11,teal,True)
    for i,x in enumerate(xs):
        tile(x,y,110,diffusion(["vanilla","repa"][i%2],1,i//2,t))
text(34,559,"四对猫狗，每对九个位置",13,ink,True)
text(34,578,"表中记录更换一项后，输出图片的 RGB 均方根差。末列统计换种子产生的差异更大的位置数。",10,dim)
rows=[["加噪量","换种子","换权重","均值之比","换种子变化更大"]]
for t,s,w,n in sensitivity:
    rows.append([f"{t:.2f}",f"{s:.3f}",f"{w:.3f}",f"{s/w:.1f} 倍",f"{n} / 36"])
table(590,[83,100,100,111,158],rows,22)
text(34,698,"每个位置先对两份权重的换种子差异取平均，再与两个种子下的换权重差异均值比较。",10,dim)
note("同一个中点，两种画面","最后一行左边两张都有黑白条纹，右边两张都像裹着蓝色围巾的人。两份权重分别保留了同一组随机数下的共同点。",
     "像素变化大小不能代表画质。多个位置共用同一对输入和随机数，36 个位置也不能当成 36 对独立图像。")

doc.set_toc(toc)
doc.set_metadata({"title":"把图并排看 | 四个插值现象"})
out=ledger.ROOT/"private/observations.pdf"
ledger.write(out,doc.tobytes(garbage=4,deflate=True,use_objstms=True))
for i,pg in enumerate(doc):
    assert "�" not in pg.get_text()
    ledger.write(out.with_name(f"observation-{i+1}.png"),pg.get_pixmap(matrix=pdf.Matrix(2,2)).tobytes())
    ledger.write(ledger.ROOT/f"cache/obs-{i+1}.png",pg.get_pixmap(matrix=pdf.Matrix(1.15,1.15)).tobytes())
buf=StringIO()
writer=csv.DictWriter(buf,fieldnames=metrics[0].keys())
writer.writeheader()
writer.writerows(metrics)
ledger.write(ledger.ROOT/"results/observations.csv",buf.getvalue().encode())
print(out,len(metrics))

