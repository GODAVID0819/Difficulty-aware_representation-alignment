"""Build the Chinese visual note from the verified, locally saved experiment.

Requires PyMuPDF, Pillow, Matplotlib (fonts), torchvision (label metadata).
Use the experiment's REPRO_WORK for the original eight images. No model is run.
"""
import ast
import csv
from functools import lru_cache
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
import re
from statistics import mean

import pymupdf as pdf
from PIL import Image

from pixel_blend import distance
from records import ROOT, plan, read_shard, signature, target, tasks
from report import aggregate

cfg = plan()
assert (cfg["seeds"], cfg["noise"], cfg["points"], cfg["norm_control"]) == ([0, 1], [.25, .55], 9, False)
assert cfg["pairs"] == [[283,207], [284,225], [281,219], [285,243]]
assert cfg["fraction"] == .05 and cfg["steps"] == 250
assert cfg["signature"].startswith("5e0f2c827b9d"), "Review captions for a different experiment"
work = Path(os.getenv("REPRO_WORK", f"/scratch/{os.environ['USER']}/imagenet-repro-dec05"))
out = ROOT / "private" / "RAE_VAE_REPA_zh.pdf"
out.parent.mkdir(exist_ok=True)
items = [read_shard(cfg, task) for task in tasks(cfg)]
assert len(items) == 104 and all(items)
raw, paired, summary, _ = aggregate(cfg, items)
for name, computed in (("paths",raw), ("by_pair",paired), ("summary",summary)):
    with (ROOT/"results"/f"{name}.csv").open() as f:
        for d, saved in zip(computed, csv.DictReader(f), strict=True):
            assert {k: "" if v is None else str(v) for k,v in d.items()} == saved, name

def key(d):
    return (d["model"] if d["model"] != "direct" else d["codec"], d["noise"])

stats = {key(d):d for d in summary}
pairs = {(*key(d),d["pair"]):d for d in paired}
records = {}
for item in items:
    codec, model, p, s, t = item["task"]
    records[codec if model=="direct" else model,t,p,s] = item

meta = Path(find_spec("torchvision").origin).parent/"models"/"_meta.py"
labels = next(ast.literal_eval(n.value) for n in ast.parse(meta.read_text()).body
              if isinstance(n,ast.Assign) and n.targets[0].id == "_IMAGENET_CATEGORIES")
assert len(labels) == 1000
def group(label):
    return "猫" if label in labels[281:286] else ("狗" if label in labels[151:269] else "其他")

def row(m,t,p,s,i):
    return records[m,t,p,s]["rows"][i]

def top(m,t,p,s,i):
    return row(m,t,p,s,i)["top1"]

def rgb(m,t):
    return mean(distance(row(m,t,p,s,4),row(m,t,p,s,0)["rgb_to_dog"])
                for p in range(4) for s in (range(2) if t else [0]))

def score(m,t,i):
    return mean(row(m,t,p,s,i)["dog_minus_cat"] for p in range(4) for s in range(2))

def changes(m,t):
    return [sum(group(top(m,t,p,0,i))!=group(top(m,t,p,1,i)) for p in range(4)) for i in range(9)]

@lru_cache(None)
def original(p,idx):
    """Apply the same 256px center crop as irepa/ldm/utils.py on the hashed input."""
    data = (work/"data/imagenet/val"/f"{cfg['pairs'][p][idx]:04d}"/"000.JPEG").read_bytes()
    assert signature(data) == records["rae",0,p,0]["input_sha256"][idx]
    image = Image.open(BytesIO(data)).convert("RGB")
    while min(image.size) >= 512:
        image = image.resize(tuple(x//2 for x in image.size), Image.Resampling.BOX)
    scale = 256/min(image.size)
    image = image.resize(tuple(round(x*scale) for x in image.size), Image.Resampling.BICUBIC)
    x,y = ((a-256)//2 for a in image.size)
    return image.crop((x,y,x+256,y+256))

@lru_cache(6)
def strip(m,t,p,s):
    task = records[m,t,p,s]["task"]
    with Image.open(target(cfg,task).with_suffix(".png")) as image:
        assert image.size == (13*256,256) and image.mode=="RGB"
        return image.copy()

def panel(m,t,p,s,i):
    if m=="input":
        return original(p,int(i==8))
    if i=="avg":
        # Same arithmetic control as pixel_blend.py, shown at the saved RGB precision.
        return Image.blend(panel(m,t,p,s,0),panel(m,t,p,s,8),.5)
    return strip(m,t,p,s).crop((256*i,0,256*(i+1),256))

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
N=9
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


# 1. Use each model's own endpoints as the RGB control.
start("总览   /   像素融合", "猫狗插值中的重影与类别切换",
      ["比较 VAE、RAE 和 RAEv2 的生成结果。相同的猫狗混合比例下，VAE 输出更接近两端的",
       "像素平均。RAE 常保留更鲜明的局部结构，但分类器认出动物时，画面仍可能有重影。"],
      "图 1   ·   2026.12.21    /    ImageNet 验证图像    /    4 对输入，每对 2 个种子")
heading(155,"把猫和狗的特征各取一半","Pair 1   /   种子 0   /   t = 0.25")
xs=[133+109*j for j in range(4)]
colheads(xs,103,178,["猫端输出","两端 RGB 平均","实际插值中点","狗端输出"])
for j,m in enumerate((V,R,K)):
    y=187+j*109
    label(X,y+45,m)
    text(X+8,y+62,{V:"SD-VAE",R:"DINOv2-B",K:"DINOv3-L K7"}[m],8.8,muted)
    for x,i in zip(xs,[0,"avg",4,8]):
        tile(x,y,103,m,.25,1,0,i)
lines(X,528,["对照中间两列。VAE 的狗脸上仍能看到叠加的浅色轮廓。RAE 的眼睛、口鼻和耳朵较清晰，",
             "RAEv2 的脸部仍有一层暗影。每一行都用该模型自身的两端输出计算像素平均。"],10.3,15)
heading(574,"实际中点离像素平均有多远","RGB 均方根误差   /   越小越接近像素平均")
rows=[]
for m in (V,B,R,K,G):
    direct="vae" if m in (V,B) else K if m==G else m
    rows.append([m,f"{rgb(direct,0):.4f}",f"{rgb(m,.25):.4f}",f"{rgb(m,.55):.4f}"])
table(585,[143,129,127,127],["系统","直接解码","低噪声   t = 0.25","高噪声   t = 0.55"],rows,19.7)
note(717,"如何读这组实验",[
    "猫狗特征按 9 个比例混合。直接解码时已经有差异。t 表示去噪开始时的噪声系数，越大噪声越多。",
    "误差按 0 到 1 的 RGB 计算，颜色、亮度和轮廓变化都会影响它。数值不能直接解释为重影比例。",
    "VAE + REPA 用 DINO 特征监督 SiT。RAE 直接对 DINO 特征去噪。IG 指 RAEv2 的推理内部引导。"])

# 2. Fine labels and broad groups come from the same saved top-1 predictions.
start("观察 01   /   细粒度类别","中点还能认出原来的犬种吗？",
    ["在低噪声下，RAE 有 6 个中点与某一端的细分类标签一致，VAE + SiT 为 0 个。即使两张",
     "中点图都被认成狗，分类器从中读出的犬种也可能不同。"],"图 2   ·   数据来自 paths.csv    /    细类指 ImageNet 的 1,000 个标签之一")
heading(157,"同一对图像，分别看两个种子","Pair 2   /   t = 0.25   /   图下为分类器第一名")
xs=[134+109*i for i in range(4)]
colheads(xs,102,182,["猫端 · 种子 0","中点 · 种子 0","中点 · 种子 1","狗端 · 种子 0"])
for j,m in enumerate([V,R,K]):
    y=191+124*j
    label(X,y+50,m)
    for x,(s,i) in zip(xs,[(0,0),(0,4),(1,4),(0,8)]):
        match=i==4 and top(m,.25,2,s,i) in [top(m,.25,2,s,a) for a in (0,8)]
        tile(x,y,102,m,.25,2,s,i,top(m,.25,2,s,i),teal if match else dark)
lines(X,572,["狗端在两个种子下都被判为可卡犬。VAE 的两个中点分别被认成玩具贵宾犬和松狮犬，",
             "RAE 和 RAEv2 的中点则都被判为可卡犬。图中绿色字标出和同一路径端点一致的中点。"],10.2,15)
rows=[]
for m in models:
    paths=[[top(m,.25,p,s,i) for i in (0,4,8)] for p in range(4) for s in (0,1)]
    a=sum(group(mid)!="其他" for left,mid,right in paths)
    b=sum(mid in (left,right) for left,mid,right in paths)
    rows.append([m,f"{a} / 8",f"{b} / 8"])
assert [r[2] for r in rows]==["0 / 8","1 / 8","6 / 8","3 / 8","6 / 8"]
table(608,[142,162,222],["全体低噪声路径","中点被识别为猫或狗","中点与任一端的细类完全一致"],rows,20)
note(738,"细类一致能说明什么",[
    "它反映可供分类器利用的特征仍然存在。仅凭同一标签，无法确认个体身份、五官位置或身体是否完整。"])

# 3. Show all inputs to make the apparent role of spatial arrangement inspectable.
start("观察 02   /   空间对应","有的中点像一张脸，有的仍有两张",
    ["把四对输入全部放在一起看。两张脸的位置和朝向相近时，RAE 有时会形成较连贯的面部。",
     "当两张脸分居左右时，即使分类器给出明确犬种，画面仍可能同时保留猫脸和狗脸。"],
    "图 3   ·   原图为实验使用的 256 × 256 中心裁剪    /    其余三列为实际输出")
heading(156,"输入构图与三种模型的中点","种子 0   /   t = 0.25   /   狗特征占比 50%")
xs=[93+95*j for j in range(5)]
colheads(xs,90,180,["原始猫图","原始狗图","VAE + SiT","RAE","RAEv2"])
descriptions=[
    "两张正脸居中，前爪位置相近。RAE 中点的脸较集中，但眼睛附近仍有重叠。",
    "头部都在画面中间。RAE 保留了狗的耳朵和口鼻，背景仍能看到两张图的成分。",
    "两张脸都倾斜。RAE 保留了一只清楚的眼睛和鼻子，毛发颜色明显改变。",
    "猫脸偏左，狗脸偏右。RAE 仍有两个头部轮廓，分类器却给出 pug（巴哥犬）。"]
for p in range(4):
    y=189+120*p
    text(X,y+44,f"Pair {p}",10,teal if p==3 else dark,True)
    for x,(m,i) in zip(xs,[("input",0),("input",8),(V,4),(R,4),(K,4)]):
        tile(x,y,90,m,.25,p,0,i)
    text(X,y+106,descriptions[p],10.1,teal if p==3 else dark,p==3,limit=width)
    if p<3: line(X,y+113,Y,y+113)
heading(693,"为什么 Pair 3 很重要")
lines(X,714,["同一个中点可以同时满足两个判断。分类器找到了足够强的狗脸线索，人眼仍能看出两只动物。",
              "所以，“保留猫或狗的类别”和“把两张图的对应部位融合成一个主体”需要分开检验。"],10.4,16)
note(743,"待验证的解释",[
    "相同位置的局部特征可能更容易融合。四对图像同时改变了姿态、背景和颜色，还无法分离位置的影响。"])


# 4. Compare both unmixed ends. Top-1 counts are separate from the probability mass.
start("观察 03   /   端点保留","还没混入狗的特征，猫就变了",
    ["从 t = 0.55 开始去噪时，VAE + SiT 的 8 个纯猫输入没有一个被判为家猫，8 个纯狗输入",
     "却有 7 个被判为家犬。即使移除插值，仍能观察到这组不对称现象。"],
    "图 4   ·   纯猫对应狗特征占比 0%，纯狗对应 100%    /    高噪声 t = 0.55")
heading(154,"只看两端，不做混合","种子 0   /   图下为分类器第一名的中文名称")
xs=[X+106*j for j in range(5)]
colheads(xs,101,175,["原始输入","VAE + SiT","VAE + REPA","RAE","RAEv2"])
zh={"lion":"狮子","Persian cat":"波斯猫","tabby":"虎斑猫","Norwegian elkhound":"挪威猎鹿犬",
    "Siamese cat":"暹罗猫","golden retriever":"金毛寻回犬","Pomeranian":"博美犬",
    "wallaby":"沙袋鼠","African hunting dog":"非洲野犬","malinois":"马里努阿犬"}
for j,(p,i) in enumerate([(0,0),(0,8),(1,0)]):
    y=183+j*122
    for x,m in zip(xs,["input",V,B,R,K]):
        if m=="input":
            cap=f"Pair {p}  /  "+("猫" if i==0 else "狗")
            cc=ink
        else:
            key_label=top(m,.55,p,0,i)
            cap=zh[key_label]
            cc=teal if group(key_label)==("猫" if i==0 else "狗") else rust
        tile(x,y,101,m,.55,p,0,i,cap,cc)
lines(X,564,["看第一行，VAE + SiT 输出被判为狮子，加入 REPA 的 SiT 输出被判为波斯猫。第三行是一个例外，",
             "两个 SiT 都把暹罗猫判成了挪威猎鹿犬。绿色表示大类与输入一致，红色表示偏离。"],10.2,15)
heading(606,"四对图像合计","前两列为命中数，后两列为分类器分给原类别组的平均概率")
rows=[]
for m in models:
    hits=[sum(group(top(m,.55,p,s,i))==g for p in range(4) for s in (0,1))
          for i,g in [(0,"猫"),(8,"狗")]]
    d=stats[m,.55]
    rows.append([m,*(f"{v} / 8" for v in hits),f"{d['cat_endpoint_mass']:.1%}",f"{d['dog_endpoint_mass']:.1%}"])
table(617,[126,96,96,104,104],["系统","猫端命中","狗端命中","家猫概率","家犬概率"],rows,19)
note(743,"解释限制",[
    "三张猫图是灰度图，四张狗图都是彩色图。输入构图和类别数也有差异，不能推断模型普遍偏向狗。"])

# 5. Count disagreement at every saved interpolation coordinate, including both endpoints.
start("观察 04   /   随机种子","只换随机种子，类别会变吗？",
    ["高噪声下，VAE + SiT 在 36 个位置中有 12 个改变了大类，RAE 只有 1 个。差异主要出现在",
     "靠近猫的一侧。这个计数只区分家猫、家犬、其他，保留同一大类的图也可能长得不同。"],
    "图 5   ·   每档噪声有 4 对图像 × 9 个位置    /    每个位置比较种子 0 与种子 1")
heading(156,"固定 87.5% 猫特征和 12.5% 狗特征","Pair 0   /   t = 0.55")
xs=[106+92*i for i in range(5)]
colheads(xs,88,179,[names[m] for m in models])
for s in (0,1):
    y=188+s*111
    text(X,y+47,f"种子 {s}",10.6,ink,True)
    for x,m in zip(xs,models):
        a=top(m,.55,0,s,1)
        tile(x,y,88,m,.55,0,s,1,zh[a],teal if group(a)=="猫" else rust)
lines(X,426,["VAE + REPA 从波斯猫变成博美犬。RAEv2 从波斯猫变成虎斑猫，细类换了，但两次都属于家猫，",
             "所以下图把前者计为一次改变，后者计为零次。"],10.4,16)
heading(477,"种子改变大类的位置","每格统计 4 对图中有几对发生改变，深色表示更多")
heat=["EEF3F5","CAE7E1","85C9B9","278979","005F53"]
def heatmap(y,t):
    text(X,y,f"t = {t}",9.4,ink,True)
    for i in range(9):
        text(164+40*i,y,f"{i*12.5:g}%",8.5,muted,True,"mid")
    text(534,y,"总数",8.9,ink,True,"mid")
    for j,m in enumerate(models):
        yy=y+7+19*j
        label(X,yy+12,m,8.9)
        z=changes(m,t)
        for i,n in enumerate(z):
            rect(145+40*i,yy,38,17,heat[n])
            text(164+40*i,yy+12,n,9.3,ink if n<3 else paper,n>0,"mid")
        text(534,yy+12,f"{sum(z)} / 36",9.3,ink,True,"mid")
heatmap(499,.25)
heatmap(623,.55)
note(740,"一致也可能意味着两次都偏离了输入",[
    "高噪声下，两个 SiT 在 50% 处都没有换大类。Pair 1 的两个 REPA 中点却都被判为图腾柱。"])


# 6. Average the scores at each position. Concentration is calculated per path first.
start("观察 05   /   SiT 训练对照","低噪声下，REPA 模型的类别切换更集中",
    ["两份 SiT 的中点与像素平均的误差几乎相同。低噪声下，REPA 模型的分类分数在更短的区间内",
     "完成了更多变化。先对两个种子取平均，低噪声时 4 对图像都呈现这个趋势，高噪声时只有 2 对。"],
    "图 6   ·   t = 0.25    /    相同 VAE、图像与噪声    /    SiT-XL/2 的两份 100k EMA 权重")
heading(152,"狗减猫分数随混合比例的变化","8 条路径的均值   /   正值偏狗，负值偏猫")
for x,m in zip((184,279,396),(V,B,R)):
    label(x,174,m,9.3)
def xy(i,v):
    return 69+59*i,188+(3-v)*16.4
for v in (2,0,-2,-4,-6):
    x,y=xy(0,v)
    line(x,y,xy(8,v)[0],y,"93A6B3" if not v else rule,.9 if not v else .55)
    text(x-8,y+3,str(v),8.7,muted,False,"right")
for i in range(9):
    x,y=xy(i,-6)
    text(x,y+15,f"{i*12.5:g}%",8.6,muted,False,"mid")
for m in [R,V,B]:
    pts=[xy(i,score(m,.25,i)) for i in range(9)]
    page.draw_polyline(pts,color=color(palette[m]),width=1.9)
    for x,y in pts:
        dot(x,y,2.6,palette[m])
lines(X,373,["横轴为狗特征占比。37.5% 处，两份 SiT 的平均分数分别是 −2.23 和 −2.99。到 62.5% 处，",
             "分别为 +1.85 和 +2.22。REPA 模型在这两个位置上都更接近对应端点的分数。"],10.1,15)
heading(414,"同一路径上的五个位置","Pair 2   /   种子 0   /   图下为该张图的分数")
xs=[141+i*85 for i in range(5)]
colheads(xs,81,433,["25%","37.5%","50%","62.5%","75%"])
for j,m in enumerate([V,B]):
    yy=440+98*j
    label(X,yy+42,m,9.2)
    for x,i in zip(xs,range(2,7)):
        tile(x,yy,81,m,.25,2,0,i,f"{row(m,.25,2,0,i)['dog_minus_cat']:+.2f}",palette[m])
lines(X,651,["最大单步占比 = 相邻两点间最大的分数变化绝对值 / 全程 8 步的变化绝对值之和。先逐条算再平均。"],9.9)
rows=[]
for m,t in [("vae",0),(V,.25),(B,.25)]:
    d=stats[m,t]
    rows.append([m if t else "VAE 直接解码",f"{d['largest_step_share']:.2%}",f"{d['endpoint_margin_gap']:.3f}",f"{rgb(m,t):.4f}"])
table(662,[140,127,116,143],["处理方式","最大单步占比","两端分数差","中点 RGB 误差"],rows,18.5)
note(745,"直接解码提供了参照",[
    "直接解码的占比已达 60.99%。两份 SiT 去噪后都低于它，REPA 模型保留了更多原有的集中趋势。"])

# 7. Edit the original endpoint in two directions with equal input length.
start("扰动实验   /   局部响应","同样走 5%，方向会改变结果吗？",
    ["从猫端朝狗端移动两端距离的 5%，再与等长的随机移动比较。五个系统的输出都对前一种",
     "移动反应更大。普通 SiT 也有这个现象，方向敏感性本身无法识别 REPA 的贡献。"],
    "图 7   ·   t = 0.55    /    未扰动和两类扰动共用噪声    /    数据来自 paths.csv、summary.csv")
heading(156,"先看同一张猫的三次去噪","Pair 0   /   种子 0   /   右侧数值相对于未扰动输出")
xs=[134,226,318]
colheads(xs,87,181,["未扰动","向狗移动 5%","等长随机移动"])
text(488,181,"RGB 均方根差",9.3,muted,True,"mid")
for j,m in enumerate([V,R,K]):
    y=191+94*j
    label(X,y+43,m)
    for x,i in zip(xs,[0,9,10]):
        tile(x,y,87,m,.55,0,0,i)
    for off,i,tag,c in [(27,9,"向狗",teal),(63,10,"随机",muted)]:
        v=row(m,.55,0,0,i)["rgb_shift"]
        text(427,y+off,tag,9.8,c,True)
        text(553,y+off,f"{v:.4f}",10,c,True,"right")
        rect(427,y+off+6,126,4,tint)
        rect(427,y+off+6,126*v/.020,4,c)
lines(X,493,["小扰动造成的画面差异很细微。看第一行，向狗移动造成的像素变化约为随机移动的两倍，",
             "但未扰动的 VAE 输出就已经失去了清楚的猫脸。需要把原始重建偏差和扰动增量分开。"],10.3,16)
heading(539,"汇总猫往狗、狗往猫两个方向","4 对图像   /   2 个种子   /   两端等权平均")
rows=[]
for m in models:
    d=stats[m,.55]
    rows.append([m,f"{d['toward_rgb']:.4f}",f"{d['random_rgb']:.4f}",
                 f"{d['toward_latent_gain']:.3f}",f"{d['random_latent_gain']:.3f}"])
    assert all(pairs[m,t,p]["toward_"+k]>pairs[m,t,p]["random_"+k]
               for t in (.25,.55) for p in range(4) for k in ("rgb","latent_gain"))
table(552,[118,102,102,102,102],["系统","向对端 RGB 差","随机 RGB 差","向对端特征增益","随机特征增益"],rows,20.5)
lines(X,694,["特征增益 = 去噪后的特征位移 / 加噪前施加的位移。共享噪声会先把位移缩小到 45%。若把实际",
             "送进模型的位移作为分母，普通 SiT 的随机增益为 1.21，RAE 为 0.24，RAEv2 为 0.31。"],10.1,15)
note(729,"方向响应与类别变化需要分开读",[
    "猫狗连线也改变背景、姿态和特征范数。在 t = 0.25 时，向对端和随机移动带来的目标分数变化之差",
    "在普通 SiT 上约为 +0.015，在 REPA 模型上约为 −0.009。位移更大未必意味着更偏向目标类别。"])


# 8. Isolate inference guidance within v2. No training ablation is available for it.
start("观察 06   /   RAEv2 内部引导","类别切换更集中，随机扰动的影响也可能更大",
    ["RAEv2 开启内部引导（IG）后，低噪声下的分类变化更集中，对小随机扰动的响应却增强了。",
     "与普通 SiT 相比，REPA 版 SiT 的分类变化也更集中，随机扰动响应则略有减弱。"],
    "图 8   ·   t = 0.25    /    IG 只在采样时切换    /    两种 RAEv2 共用同一组模型权重")
heading(155,"中点图像和分类器的判断","狗特征占比 50%   /   前两列与后两列各是一对输入")
xs=[143,247,360,464]
colheads(xs,99,178,["Pair 1 · 种子 0","Pair 1 · 种子 1","Pair 3 · 种子 0","Pair 3 · 种子 1"])
zh.update({"tiger cat":"虎猫","pug":"巴哥犬"})
for j,m in enumerate([R,K,G]):
    y=187+120*j
    label(X,y+50,m,9.4)
    for x,(p,s) in zip(xs,[(1,0),(1,1),(3,0),(3,1)]):
        a=top(m,.25,p,s,4)
        tile(x,y,99,m,.25,p,s,4,zh[a],rust if group(a)=="其他" else dark)
lines(X,556,["看 Pair 1 的种子 1。关闭 IG 时，中点被判为沙袋鼠。开启后，两张都被判为马里努阿犬。",
             "Pair 3 中，RAE 偏向狗的标签，RAEv2 偏向猫。即使都保留了猫狗大类，选择的端点也会不同。"],10.15,15)
heading(600,"两组对照的变化方向","每对图像先平均两个种子   /   括号内是该方向的图像对数")
rows=[]
for m in models:
    st=stats[m,.25]
    vals=[f"{st['largest_step_share']:.2%}",f"{st['random_latent_gain']:.3f}"]
    if m in (B,G):
        base=V if m==B else K
        for j,k in enumerate(["largest_step_share","random_latent_gain"]):
            sign=1 if st[k]>stats[base,.25][k] else -1
            count=sum(sign*(pairs[m,.25,p][k]-pairs[base,.25,p][k])>0 for p in range(4))
            vals[j]+=f"  {'↑' if sign==1 else '↓'}  ({count}/4)"
    rows.append([m,{V:"SiT 基线",B:"更换训练权重",R:"跨系统参考",K:"IG 关闭",G:"IG 开启"}[m]]+vals)
table(611,[112,108,153,153],["系统","比较方式","最大单步占比","随机特征增益"],rows,19)
note(731,"为什么不能把这些差异都归给 REPA",[
    "RAEv2 的两种采样方式都使用受过浅层监督的模型。原版 RAE 与 RAEv2 的编码器和训练目标也不同。",
    "图中能分离的是 IG 的推理效应。要检验训练监督的作用，需要同一 RAE 配方下有无监督的配对权重。"])

# 9. Older and current measurements are explicitly separated.
start("综合   /   机制假设","这些结果对理解 REPA 有什么启发？",
    ["这次实验把三件事区分开了。图像接近像素平均的程度、分类器切换类别的速度，以及小扰动",
     "经过模型后还剩多少，可以各自变化。已有的空间相似性实验提供了另一个观察角度。"],
    "图 9   ·   过往实验见 20261207_spatial_lds_without_repa/main/summary.json    /    下方给出本次数据索引")
heading(155,"另一组实验中，差异集中在较早的层","2026.12.07   /   固定输入   /   2,000 个配对样本")
lines(X,176,["LDS 衡量相邻图像块比远处图像块多相似。下图展示同一输入下，DINOv2 监督的 SiT 相对普通 SiT",
             "的 LDS 差值。正值表示 REPA 模型的近邻与远处特征之间有更大的相似度差。"],10.25,15)
prev=json.loads((ROOT.parent/"20261207_spatial_lds_without_repa"/"main"/"summary.json").read_text())
ldata=prev["aligned_minus_without_repa"]["dinov2-vit-b repa"]["fixed_input"]
assert prev["pairs"]==2000
def xx(v):
    return 154+v*2020
for v in (0,.05,.10,.15):
    line(xx(v),219,xx(v),341,muted if v==0 else rule,.8)
    text(xx(v),356,f"{v:.2f}",8.6,muted,False,"mid")
for j,t in enumerate([.9,.5,.1]):
    yy=233+43*j
    text(X,yy+9,f"t = {t}",10,ink,True)
    for z,(block,cc) in enumerate([(8,teal),(28,rust)]):
        v=ldata[f"t={t},block={block}"]["mean"]
        y=yy+14*z
        text(124,y+2.8,f"第 {block} 层",8.6,cc,True,"right")
        rect(min(xx(v),xx(0)),y-4,abs(xx(v)-xx(0)),8,cc)
        text(xx(max(0,v))+6,y+3,f"{v:+.3f}",9.3,cc,True)
lines(X,381,["例如 t = 0.5 时，第 8 层相差 +0.149，第 28 层相差 −0.005。这组实验比较单张图内的局部结构。",
             "它没有测量猫和狗之间的部位匹配，也没有追踪本次插值过程中的内部特征。"],10.3,16)
line(X,415,Y,415)
heading(440,"从现有证据到可以检验的假设")
def item(y,title,body):
    text(X,y,title,10.4,teal,True)
    lines(X+92,y,body,10.3,15.3,dark,width-92)
item(464,"VAE 中的 REPA",[
    "中点像素误差几乎不变，类别分数却更集中地切换。一个可能的解释是，",
    "对齐训练改变了去噪网络在猫狗特征共存时对类别线索的利用方式。"])
item(509,"RAE 中的监督",[
    "原版 RAE 直接解码时，4 个中点都被判为家猫或家犬。浅层监督能否进一步改善",
    "局部结构，仍需配对权重检验。Pair 3 的两张脸说明，类别稳定无法回答这个问题。"])
item(554,"如何区分解释",[
    "对同一对猫狗，只改变两张脸的相对位置。若错位后仍能保留类别，却更常出现",
    "两个轮廓，就有理由把空间对应和类别保留当作两个独立问题来测量。"])
line(X,586,Y,586)
heading(611,"实验条件与复核方法")
lines(X,634,[
    "插值在各自的特征空间进行，狗特征占比从 0% 到 100%，每次增加 12.5 个百分点。t 是前向噪声",
    "系数。加噪后使用空类别条件，按 Euler–Maruyama 方法续采样 250 步。同一表示内共享随机路径。",
    "分类器为独立的 ResNet-50。第一名来自所有类别。狗减猫分数分别对 118 种家犬和 5 种家猫",
    "的分类分数计算 log-mean-exp，再用前者减后者。因此第一名为狗时，校正后分数也可能偏猫。",
    "两份 SiT 的训练精度和权重来源有差异。不同表示的特征尺度也有差异，相同 t 无法保证信噪比相同。",
    "本次只有 4 对独立输入。种子和相邻插值点都依赖同一对图像，所有计数都只描述这批样本。"
    ],10.1,15.6)
note(731,"本次实验的数据位置",[
    "codebase/experiments/20261221_rae_vae_interpolation/",
    "逐点输出见 results/paths.csv，按图像对和全体汇总见 by_pair.csv 与 summary.csv。样图来自 shards/。"])

assert len(doc)==N
doc.set_toc(toc)
doc.set_metadata({"title":"猫狗插值中的重影与类别切换 | VAE、RAE 与 REPA",
                  "subject":"四对图像的插值、加噪续采样与局部扰动实验",
                  "keywords":"VAE, RAE, RAEv2, SiT, REPA, ImageNet, interpolation, LDS"})
if __name__=="__main__":
    doc.subset_fonts()
    tmp=out.with_suffix(".tmp")
    doc.save(tmp,garbage=4,deflate=True,use_objstms=True)
    with pdf.open(tmp,filetype="pdf") as check:
        assert len(check)==N and len(check.get_toc())==N
        for i,page in enumerate(check):
            plain=page.get_text()
            assert toc[i][1] in plain and "\ufffd" not in plain, i
            for block in page.get_text("blocks"):
                assert block[0]>=0 and block[1]>=0 and block[2]<=W and block[3]<=H
    tmp.replace(out)
    print(out, out.stat().st_size, "bytes")

