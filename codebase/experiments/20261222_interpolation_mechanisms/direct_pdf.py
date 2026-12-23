"""Standalone direct-decoding comparisons, using the previous report's layout."""
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from statistics import mean
import re

from PIL import Image
import pymupdf as pdf

import ledger

cfg=ledger.config()
V,B,R,K,G = models = cfg["denoisers"]
names={V:"VAE + SiT", B:"VAE + REPA", R:"RAE", K:"RAEv2", G:"RAEv2 + IG", "vae":"VAE"}
ink="102D40"
dark="203D4F"
muted="496375"
teal="007667"
rust="BA492C"
blue="305EAD"
purple="644CA0"
ochre="9B5B06"
pale="EAF5F2"
tint="F2F5F8"
paper="FFFFFF"
rule="CFDBDE"
palette = {V:blue, B:rust, R:teal, K:purple, G:ochre, "vae":blue}
W,H,X,Y = 600,848,37,563
width=Y-X
N=6
doc=pdf.open()
toc=[]
font_dir=Path(find_spec("matplotlib").origin).parent/"mpl-data"/"fonts"/"ttf"
fonts = {"CN":pdf.Font("cjk"),"Reg":pdf.Font(fontfile=str(font_dir/"DejaVuSans.ttf")),
         "Heavy":pdf.Font(fontfile=str(font_dir/"DejaVuSans-Bold.ttf"))}
@lru_cache(None)
def color(c):
    return tuple(v/255 for v in bytes.fromhex(c))

def rect(x,y,w,h,c):
    page.draw_rect((x,y,x+w,y+h), color=None, fill=color(c),width=0)

def line(x1,y1,x2,y2,c=rule,w=.7):
    page.draw_line((x1,y1),(x2,y2),color=color(c),width=w)

def dot(x,y,r,c):
    page.draw_circle((x,y),r,color=None,fill=color(c),width=0)

def text(x,y,txt,size=10,c=ink,b=False,align="left",limit=None):
    """Position a single baseline, preserving searchable vector text in both scripts."""
    pieces=[]
    for chunk in re.findall(r"[\u2e00-\u9fff\uff00-\uffef\u201c\u201d]+|[^\u2e00-\u9fff\uff00-\uffef\u201c\u201d]+",str(txt)):
        k = "CN" if ord(chunk[0])>=0x2e00 or chunk[0] in "“”" else ("Heavy" if b else "Reg")
        assert all(fonts[k].has_glyph(ord(ch)) for ch in chunk),chunk
        pieces.append((chunk,k,fonts[k].text_length(chunk,fontsize=size)))
    tw=sum(a[2] for a in pieces)
    if limit and tw>limit:
        scale=limit/tw
        if scale<.94: print("reduced",len(doc),round(size*scale,1),txt)
        size*=scale
        pieces=[(a,k,w*scale) for a,k,w in pieces]
        tw=limit
    x-=tw*{"left":0,"mid":.5,"right":1}[align]
    assert 0<=x and x+tw<=W+.1 and 10<y<H-4, (len(doc),x,tw,txt)
    for a,k,w in pieces:
        bold=b and k=="CN" and size>=12
        page.insert_text((x,y),a,fontsize=size,fontname=k,color=color(c),fill=color(c),
                         render_mode=2 if bold else 0,border_width=.022)
        x+=w

def lines(x,y,content,sz=10.6,dy=16,c=dark,limit=width):
    for j,txt in enumerate(content):
        text(x,y+dy*j,txt,sz,c,limit=limit)

def start(section,title,lead,tag):
    global page
    page=doc.new_page(width=W,height=H)
    for k,font in fonts.items():
        page.insert_font(fontname=k,fontbuffer=font.buffer)
    n=len(doc)
    toc.append([1,title,n])
    rect(X,26,17,3,teal)
    text(X+24,32,"DIFFUSION   /   REPRESENTATION ALIGNMENT",8.4,teal,True)
    text(Y,32,section,9.3,teal,True,"right")
    line(X,43,Y,43,ink,.85)
    text(X,81,title,23,ink,True,limit=width)
    lines(X,106,lead,11.2,17)
    line(X,805,Y,805)
    text(X,824,tag,8.4,muted,limit=420)
    text(Y,824,f"{n:02d}   /   {N:02d}",9,ink,True,"right")

def heading(y,title,note=""):
    text(X,y,title,13,ink,True)
    if note: text(Y,y,note,8.8,muted,False,"right")

def note(y,title,body):
    h=35+len(body)*15.2
    rect(X,y,width,h,pale)
    rect(X,y,2.5,h,teal)
    text(X+12,y+18,title,11,teal,True)
    lines(X+12,y+35,body,10.1,15.2,dark,width-23)

def tile(x,y,w,m,t,p,s,i,cap=None,cc=muted):
    im=panel(m,t,p,s,i)
    page.insert_image((x,y,x+w,y+w),pixmap=pdf.Pixmap(pdf.csRGB,im.width,im.height,im.tobytes(),False))
    if cap is not None:
        text(x+w/2,y+w+11,cap,8.6,cc,False,"mid",w+1)

def label(x,y,m,sz=9.3):
    rect(x,y-7.7,3,9,palette[m])
    text(x+8,y,names[m],sz,palette[m],True)

def colheads(xs,w,y,titles):
    for x,st in zip(xs,titles,strict=True):
        text(x+w/2,y,st,9.2,muted,True,"mid",w+2)

def table(y,cols,heads,rows,h=23,sz=9.6):
    assert sum(cols)==width,cols
    rect(X,y,width,h,ink)
    for i,values in enumerate([heads]+rows):
        yy=y+i*h
        if i and i%2: rect(X,yy,width,h,tint)
        x=X
        for j,(w,v) in enumerate(zip(cols,values,strict=True)):
            if not j and i and v in palette:
                label(x+6,yy+h*.5+3.3,v,sz-.3)
            else:
                text(x+(w/2 if j else 7),yy+h*.5+3.3,v,sz-.4 if not i else sz,
                     paper if not i else dark,i==0 or j==0,"mid" if j else "left",w-6)
            x+=w
    line(X,y+h*(1+len(rows)),Y,y+h*(1+len(rows)))



@lru_cache(None)
def data(m,p):
    job=m,"direct",p,None,0.
    info=ledger.read(cfg,job)
    if not info:
        raise ValueError(f"Need direct shard {m} {p}")
    return {(r["path"],r["alpha"]):(i,r) for i,r in enumerate(info["rows"])}


def row(m,p,k="linear",a=.5):
    return data(m,p)[k,a][1]


@lru_cache(6)
def strip(m,p):
    with Image.open(ledger.path(cfg,(m,"direct",p,None,0.)).with_suffix(".png")) as im:
        return im.copy()


def panel(m,t,p,s,key):
    i=data(m,p)[key][0]
    return strip(m,p).crop((256*i,0,256*(i+1),256))


def sample(x,y,w,m,p,k="linear",a=.5,caption=True):
    r=row(m,p,k,a)
    tile(x,y,w,m,0,p,None,(k,a),r["prediction"] if caption else None)


spaces=["vae",R,K]
title=["VAE","RAE","RAEv2"]
tag="2026.12.22    /    20 对输入    /    直接解码，无额外噪声和扩散去噪"
start("01   /   操作顺序","先混图，还是先混特征？",[
    "每组左图先平均像素再编码解码，右图先分别编码再平均特征并解码。前者让编码器看到重影，",
    "后者让解码器接收两个编码结果的中点。图下为 ResNet-50 的第一名。"],tag)
xx=[80,158,245,323,410,488]
for j,name in enumerate(title):
    text(xx[j*2]+76,156,name,12,palette[spaces[j]],True,"mid")
colheads(xx,75,175,["先混图","先混特征"]*3)
for p in range(4):
    y=184+p*100
    text(X,y+40,f"P{p}",10,teal,True)
    for j,m in enumerate(spaces):
        for i,k in enumerate(["encode_blend","linear"]):
            sample(xx[2*j+i],y,75,m,p,k)
heading(601,"只交换顺序，影响有多大？","4 对原始猫狗图的中点平均")
rows=[]
for m in spaces:
    vals=[row(m,p,"encode_blend") for p in range(4)]
    rows.append([m,f"{mean(v['distance_from_linear'] for v in vals):.4f}",
                 f"{mean(v['rgb_from_linear'] for v in vals):.4f}",
                 f"{sum(v['top1']!=row(m,p)['top1'] for p,v in enumerate(vals))} / 4"])
table(617,[103,146,149,128],["表示","编码特征 RMS 差","输出像素 RMS 差","第一名改变"],rows,23)
note(727,"如何读表",[
    "特征差比较两种顺序得到的编码向量，像素差比较两种顺序的解码输出。两者都是均方根差。",
    "编码尺度因模型而异，特征差不适合直接排名。图像存在色偏或重影时，分类器依然能给出具体标签。"])

for which,head,explain in [(0,"同类与跨类别的姿态对照","A、B 分别是相同大类的相似和不同姿态。C 是猫和狗的近似正面构图。"),
                            (1,"当形状相似，类别却相距很远","D 是猫狗错位，E 是不同类别的圆形物体，F 是猫与车辆。")]:
    start("02   /   构图与类别",head,[explain,
        "中间四列是 50% 插值。端点显示原始输入，中点下方为第一名。相同位置的物体也可能大小不同。"],tag)
    xx=[75,157,239,321,403,485]
    colheads(xx,78,158,["输入 A","像素平均",*title,"输入 B"])
    for j in range(6):
        p=4+6*which+j
        y=168+97*j
        text(X,y+33,"P"+str(p),9,ink,True)
        text(X,y+50,cfg["cases"][p]["group"][0],10,teal,True)
        sample(xx[0],y,78,"vae",p,"pixels",0,False)
        sample(xx[1],y,78,"vae",p,"pixels")
        for k,m in enumerate(spaces):
            sample(xx[k+2],y,78,m,p)
        sample(xx[5],y,78,"vae",p,"pixels",1,False)
    lines(X,773,["按构图挑选样例，每组两对，有些图像会重复使用。观察局部结构时也需留意裁剪、背景和颜色的影响。"],10)


start("03   /   同图平移","同一物体平移后，中点在哪里？",[
    "同一张图向左右各平移 32 像素，空白处用每通道均值填充。中央四列展示混合两端的结果。",
    "比较物体是在中间出现一次，还是在两侧都有轮廓。边缘被裁掉的区域也会影响像素距离。"],tag)
xx=[75,157,239,321,403,485]
colheads(xx,78,159,["左移","像素平均",*title,"右移"])
for j in range(4):
    p=16+j
    y=171+102*j
    text(X,y+42,f"P{p}",9,ink,True)
    sample(xx[0],y,78,"vae",p,"pixels",0,False)
    sample(xx[1],y,78,"vae",p,"pixels")
    for k,m in enumerate(spaces):
        sample(xx[k+2],y,78,m,p)
    sample(xx[5],y,78,"vae",p,"pixels",1,False)
heading(598,"图像中点更接近哪个参照？","全图 RGB 均方根差，越小越接近")
rows=[]
for m in spaces:
    samples=[row(m,p) for p in range(16,20)]
    rows.append([m,f"{mean(v['center_error'] for v in samples):.4f}",f"{mean(v['double_error'] for v in samples):.4f}",
                 f"{sum(v['center_error']<v['double_error'] for v in samples)} / 4"])
table(614,[110,139,149,128],["表示","与未平移原图","与重建两端均值","更近原图"],rows,23)
note(728,"两个参照各自说明什么",[
    "原图提供居中单主体的参照。重建两端均值用该模型自己的解码结果计算，包含两个位置的轮廓。",
    "原图未经过重建，两个参照的清晰度不同。像素差只能描述接近程度，不能直接判断物体是否移动。"])

start("04   /   特征长度","恢复特征长度之后，中点怎么变？",[
    "线性插值通常缩短向量。径向校正保留方向并恢复两端范数的均值。球面插值（SLERP）使用",
    "相同的目标长度，沿两个单位方向之间的短弧取点。下方为第一对正脸猫和金毛。"],tag)
xx=[106+93*i for i in range(5)]
colheads(xx,86,163,["猫端","线性中点","径向校正","球面中点","狗端"])
for j,m in enumerate(spaces):
    y=175+115*j
    label(X,y+46,m)
    for x,(k,a) in zip(xx,[("linear",0),("linear",.5),("radial",.5),("slerp",.5),("linear",1)]):
        sample(x,y,86,m,0,k,a)
heading(542,"原始四对猫狗的中点与线性中点相比","RGB 均方根差与分类第一名变化")
rows=[]
for m in spaces:
    vals=[]
    for mode in ("radial","slerp"):
        samples=[row(m,p,mode) for p in range(4)]
        vals+=[f"{mean(v['rgb_from_linear'] for v in samples):.4f}",
               f"{sum(v['top1']!=row(m,p)['top1'] for p,v in enumerate(samples))} / 4"]
    rows.append([m,*vals])
table(561,[94,113,103,113,103],["表示","径向 RGB 差","径向换标签","球面 RGB 差","球面换标签"],rows,26)
lines(X,694,["两端特征向量的长度相近时，径向和球面方法在正中间会给出近乎相同的方向。判断路径形状时，",
              "还要看中点两侧。标签变化可能只涉及品种，也可能跨越猫狗类别。"],10.4)
note(736,"推论边界",["以上比较仅涉及编码器、特征空间和解码器。REPA 的影响需在相同 VAE 上比较两份 SiT 去噪结果。"])
start("05   /   两个干预的比较","换顺序和改长度，哪个更影响画面？",[
    "对同一个线性中点，分别只改一件事。红色代表先平均像素再编码，绿色代表只把中点向量的",
    "长度恢复到两端均值。条形长度表示相对于原线性中点的 RGB 均方根差。"],tag)
heading(156,"四对猫狗的逐对比较","上条为先混像素，下条为恢复长度")
for x,space in zip([98,262,426],spaces):
    text(x+53,187,names[space],11,palette[space],True,"mid")
scores={}
for p in range(4):
    y=200+58*p
    text(X,y+19,f"P{p}",11,ink,True)
    for x,m in zip([98,262,426],spaces):
        for j,k in enumerate(["encode_blend","radial"]):
            v=row(m,p,k)["rgb_from_linear"]
            scores[m,p,k]=v
            rect(x,y+j*17,450*v,10,[rust,teal][j])
            text(x+450*v+4,y+j*17+9,f"{v:.3f}",8.5,ink)
    line(X,y+42,Y,y+42)
heading(448,"回看同一张猫和同一只狗","Pair 1   /   红、绿两列各与左侧的线性中点比较")
for i,m in enumerate(spaces):
    x=38+i*177
    text(x+79,474,names[m],10,palette[m],True,"mid")
    for j,k in enumerate(["linear","encode_blend","radial"]):
        sample(x+j*56,485,54,m,1,k,.5,False)
        text(x+j*56+27,553,["原中点","先混像素","恢复长度"][j],9,[ink,rust,teal][j],True,"mid")
rows=[]
for m in spaces:
    u,v=[[scores[m,p,k] for p in range(4)] for k in ["encode_blend","radial"]]
    rows.append([m,f"{mean(u):.4f}",f"{mean(v):.4f}",f"{sum(b>a for a,b in zip(u,v))} / 4"])
table(578,[108,132,124,162],["表示","换顺序的平均差","改长度的平均差","改长度影响更大的对数"],rows,24)
lines(X,704,["VAE 的四对图像都对改长度更敏感，原版 RAE 的四对都对换顺序更敏感。这个排序在去噪之前就存在。"],10.1)
note(731,"差异的解释范围",[
    "两种操作在特征空间移动的距离不同，颜色和亮度也会影响像素差。此处只能描述这些具体操作的效果，",
    "不能据此判断单位扰动的敏感度，也不能将差异归因于 REPA。"])
doc.set_toc(toc)
doc.set_metadata({"title":"从像素到特征的插值对照 | VAE、RAE、RAEv2"})
doc.subset_fonts()
out=ledger.ROOT/"private/direct_controls.pdf"
assert len(doc)==N
ledger.write(out,doc.tobytes(garbage=4,deflate=True,use_objstms=True))
print(out)

