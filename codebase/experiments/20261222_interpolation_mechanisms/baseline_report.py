"""Read-only report for complete VAE controls and the first two paired SiT examples."""
from functools import lru_cache
from statistics import mean
import re
import io

from PIL import Image
import pymupdf as pdf

import ledger
import summarize

cfg=ledger.config()
doc=pdf.open()
nav=[]
ink=(.08,.18,.26)
soft=(.28,.38,.46)
teal=(.00,.43,.38)
rust=(.72,.26,.16)
blue=(.18,.36,.67)
fog=(.94,.96,.97)
pale=(.91,.97,.95)
hair=(.78,.84,.87)
white=(1,1,1)
V="vanilla"
R="repa"
modes=["linear","radial","slerp","snr"]
labels=["线性插值","恢复长度","球面插值","匹配信噪比"]
fonts={name:pdf.Font(name) for name in ["helv","hebo","cjk"]}


def text(x,y,s,size=10,c=ink,b=False,mid=False,limit=530):
    runs=[]
    for part in re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+",s):
        fn=("hebo" if b else "helv") if part.isascii() else "cjk"
        runs.append((part,fn,fonts[fn].text_length(part,fontsize=1)))
    w=sum(t[2] for t in runs)*size
    if w>limit:
        size*=limit/w
        w=limit
    if mid:x-=w*.5
    assert x>=0 and x+w<=600 and y<839,(x,w,s)
    for part,fn,advance in runs:
        page.insert_text((x,y),part,fontname="china-s" if fn=="cjk" else fn,fontsize=size,color=c,fill=c,
                         render_mode=2 if b and fn=="cjk" else 0,border_width=.018)
        x+=advance*size


def rect(x,y,w,h,c):
    page.draw_rect((x,y,x+w,y+h),color=None,fill=c)


def heading(title,tag,s1,s2):
    global page
    page=doc.new_page(width=600,height=848)
    nav.append([1,title,len(doc)])
    text(35,30,"INTERPOLATION     /     VAE + SiT",9,teal,True)
    text(491,30,tag,10,teal,True,True,148)
    rect(35,41,530,1,ink)
    text(35,77,title,21,ink,True)
    text(35,102,s1,10.6,soft)
    text(35,119,s2,10.6,soft)
    rect(35,803,530,.8,hair)
    text(35,823,"2026.12.22    /    阶段报告    /    空类别续采样    /    每条路径九个点    /    250 步",9,soft,limit=445)
    text(539,823,f"{len(doc):02d}   /   03",9,ink,True,True)


def note(title,line1,line2):
    rect(35,724,530,66,pale)
    rect(35,724,2.5,66,teal)
    text(47,741,title,11,teal,True)
    for j,s in enumerate([line1,line2]):
        text(47,760+16*j,s,10,ink,limit=507)


def table(y,ws,rows,dy=23):
    assert sum(ws)==530
    for i,vs in enumerate(rows):
        yy=y+i*dy
        rect(35,yy,530,dy,ink if not i else (fog if i%2 else white))
        x=35
        for w,v in zip(ws,vs,strict=True):
            text(x+w*.5,yy+dy*.5+3.4,str(v),9.5,white if not i else ink,i==0,True,w-6)
            x+=w
    rect(35,y+dy*len(rows),530,.6,hair)


@lru_cache(None)
def data(m,p,s,t):
    job=("vae",m,p,s,t)
    obj=ledger.read(cfg,job)
    if obj is None:raise ValueError(job)
    return {(r['path'],r['alpha']):(i,r) for i,r in enumerate(obj["rows"])}


@lru_cache(5)
def strip(m,p,s,t):
    with Image.open(ledger.path(cfg,("vae",m,p,s,t)).with_suffix(".png")) as img:
        return img.copy()


def tile(x,y,w,m,p,s,t,k,a):
    i,r=data(m,p,s,t)[k,a]
    crop=strip(m,p,s,t).crop((i*256,0,(i+1)*256,256))
    out=io.BytesIO()
    crop.save(out,format="PNG")
    page.insert_image((x,y,x+w,y+w),stream=out.getvalue())
    return r


def path(m,p,s,t,k):
    rows=[data(m,p,s,t)[k,a][1] for a in cfg['grid']]
    assert all(r["label"]==1000 for r in rows)
    return dict(model=m,pair=p,seed=s,t=t,path=k,**summarize.summarize_path(rows,cfg["cases"][p]))


def batch(t,k):
    return [path(V,p,s,t,k) for p in range(4) for s in cfg["seeds"]]


def average(rows,k):
    return mean(r[k] for r in rows)


def count(rows,k):
    return sum(r[k] for r in rows)


heading("不换模型，类别分数也能变得更集中","低噪声  /  0.25",
        "固定普通 SiT、图像和随机数，只改插值向量的长度，或逐点调整加噪起始时间。下图取第一对猫狗、种子 0。",
        "每幅图下方为独立分类器的狗减猫分数。正值偏向狗，负值偏向猫。分数按组内类别数校正。")
for j,a in enumerate(cfg["grid"]):
    text(119+j*52,149,f"{a*100:g}%",9,soft,True,True)
for i,(k,name,c) in enumerate(zip(modes,labels,[blue,teal,teal,rust])):
    y=157+i*79
    text(35,y+27,name,10,c,True)
    for j,a in enumerate(cfg["grid"]):
        x=94+j*52
        r=tile(x,y,50,V,0,0,.25,k,a)
        text(x+25,y+62,f"{r['margin']:+.2f}",9,c if j in [3,4] else soft,j in [3,4],True)
    rect(94+52*3,y+66,102,1.6,c)
text(35,493,"四对猫狗，每对两个种子",13,ink,True)
text(35,512,"最大单步占比 = 最大相邻分数变化的绝对值 / 八步分数变化绝对值之和。最后一列与线性插值逐条配对。",9.6,soft)
rows=[["路径","中点信噪比","最大一步","最大单步占比","两端均正确","占比增加"]]
base=batch(.25,"linear")
for k,name in zip(modes,labels):
    vals=batch(.25,k)
    larger=sum(a["peak_share"]>b["peak_share"] for a,b in zip(vals,base))
    rows.append([name,f"{average(vals,'mid_snr'):.2f}",f"{average(vals,'peak_step'):.2f}",
                 f"{average(vals,'peak_share'):.1%}",f"{count(vals,'hits_both')}/8","—" if k=="linear" else f"{larger}/8"])
table(524,[98,88,75,100,89,80],rows,24)
assert all(r["peak_left"]==.375 and r["peak_signed"]>0 for r in batch(.25,"radial"))
text(35,669,"恢复长度后，八条路径最大的一步都落在 37.5% 到 50% 之间，且方向都偏向狗。",10.6,ink,True)
text(35,688,"中点信噪比是按输入特征均方根与加噪系数计算的期望值。每一行都使用同一份未加 REPA 的权重。",10,soft)
note("对 REPA 机制的意义","仅凭分数转变更集中，无法区分训练对齐和插值几何的影响。恢复长度也会提高信噪比。",
     "独立分类器的响应、端点是否正确和画面中的重影需要分别判断。四对图复用两个种子。")

heading("信噪比匹配后，哪些猫端点能恢复？","中等噪声  /  0.55",
        "每组左图固定加噪系数，右图按输入特征的能量调整起始时间。下图只看猫端点，图下标出实际起始时间。",
        "两列都使用空类别。配对时共享正态随机数，起始时间的差异会改变反向采样的时间步长。")
for x,s in [(90,0),(344,1)]:
    text(x+104,146,f"SEED   {s}",10,teal,True,True)
    for j,cap in enumerate(["固定时间","匹配信噪比"]):
        text(x+49+110*j,164,cap,10,ink,True,True)
for p in range(4):
    y=172+101*p
    text(35,y+40,f"P{p}",11,teal,True)
    for x,s in [(90,0),(344,1)]:
        for j,k in enumerate(["linear","snr"]):
            cx=x+49+110*j
            r=tile(cx-36,y,72,V,p,s,.55,k,0.)
            c=teal if summarize.pet(r["top1"])=="cat" else soft
            text(cx,y+82,r["prediction"],8.8,c,False,True,108)
            text(cx,y+92,f"t = {r['time']:.3f}",8,soft,False,True)
    if p<3:rect(35,y+96,530,.5,hair)
text(35,591,"完整端点统计",12,ink,True)
rows=[["参考噪声","猫端正确","狗端正确","两端均正确","中点为猫或狗"]]
for t in cfg["noise"]:
    b=batch(t,"linear")
    a=batch(t,"snr")
    rows.append([f"{t:.2f}"]+[f"{count(b,k)}/8  →  {count(a,k)}/8" for k in ["hit_a","hit_b","hits_both","mid_pet"]])
table(601,[80,102,102,116,130],rows,22)
text(35,706,"每格从固定时间到匹配信噪比。正确指第一名落在对应的家猫或家犬类别内。",9.7,soft)
note("可恢复性和中点类别也会分开变化","中等噪声下，匹配后有 4 条路径的两端都正确，中点属于猫狗的次数却由 6 次降到 4 次。",
     "匹配的是全局信噪比。实际加噪时间有所降低，不能单独据此判定模型更懂类别。")

heading("同一条路径上，REPA 的差异还在吗？","低噪声  /  P0 与 P1",
        "取目前低噪声下两种子齐备的前两对猫狗。两份 SiT 共用 VAE、输入和随机数，使用各自的 100k EMA。",
        "每组截取全路径中间三个点。左半为原始 SiT，右半为 REPA。图片和分数均来自第一对猫狗的种子 0。")
for x,name,c in [(108,"SiT",blue),(346,"SiT + REPA",teal)]:
    text(x+105,151,name,12,c,True,True)
    for j,a in enumerate([.375,.5,.625]):
        text(x+34+72*j,170,f"{100*a:g}%",9.4,soft,True,True)
for i,k in enumerate(["linear","radial","snr"]):
    y=180+103*i
    text(35,y+34,labels[modes.index(k)],10.5,ink,True)
    for x,m,c in [(108,V,blue),(346,R,teal)]:
        for j,a in enumerate([.375,.5,.625]):
            r=tile(x+j*72,y,68,m,0,0,.25,k,a)
            text(x+34+j*72,y+81,f"{r['margin']:+.2f}",10,c,True,True)
text(35,505,"最大单步占比",13,ink,True)
text(35,524,"按九个点的完整路径计算。两份权重各取四条路径的均值。最后两列按图对列出 REPA 减 SiT 的平均百分点。",10,soft)
rows=[["路径","SiT","SiT + REPA","P0 差值","P1 差值"]]
for k,name in zip(modes,labels):
    x,y=[[path(m,p,s,.25,k)["peak_share"] for p in range(2) for s in cfg["seeds"]] for m in (V,R)]
    assert all(a<b for a,b in zip(x,y))
    rows.append([name,f"{mean(x):.1%}",f"{mean(y):.1%}",*[f"{100*(mean(y[i:i+2])-mean(x[i:i+2])):+.1f}" for i in (0,2)]])
table(537,[110,87,105,114,114],rows,24)
text(35,682,"两对图的四条路径在恢复长度后，REPA 的占比都较高。最小差值只有 0.42 个百分点。",10.2,ink)
text(35,700,"前两页的基线覆盖四对猫狗。此页仅比较前两对，不能把两组均值直接相减。",10,soft)
note("还需要什么证据","后续需逐对检查差异的方向、端点保留和各层特征。两份权重的来源和训练精度也有差别。",
     "RAEv2 的内部引导开关只改变推理。原版 RAE 和 RAEv2 的直接对比还包含编码器及骨干差异。")
doc.set_toc(nav)
doc.set_metadata({"title":"插值实验阶段报告 | 特征长度、信噪比与 REPA"})
ledger.write(ledger.ROOT/"private/vae_interim.pdf",doc.tobytes(garbage=4,deflate=True,use_objstms=True))
for i,p in enumerate(doc):
    assert "�" not in p.get_text()
    p.get_pixmap(matrix=pdf.Matrix(1.15,1.15)).save(ledger.ROOT/f"cache/vae-interim-{i+1}.png")
print("Report verified",len(doc),"pages")
