"""Render a short, image-first explanation from existing P1 shards, with no inference."""
import re
from io import BytesIO
from PIL import Image
import pymupdf as pdf
import ledger

cfg=ledger.config()
doc=pdf.open()
page=doc.new_page(width=640,height=830)
ink=(.07,.18,.25)
dim=(.26,.35,.43)
teal=(0,.42,.38)
gold=(.72,.31,.10)
fonts={k:pdf.Font(k) for k in ("helv","hebo","cjk")}


def label(x,y,txt,size=11,color=ink,mid=False,bold=False):
    chunks=re.findall(r"[\x00-\x7F]+|[^\x00-\x7F]+",txt)
    styles=[("hebo" if bold else "helv") if v.isascii() else "cjk" for v in chunks]
    w=sum(fonts[f].text_length(v,fontsize=size) for v,f in zip(chunks,styles))
    x-=w/2 if mid else 0
    assert 0<x and x+w<640
    for s,k in zip(chunks,styles):
        page.insert_text((x,y),s,fontname="china-s" if k=="cjk" else k,fontsize=size,
                         color=color,fill=color,render_mode=2 if bold and k=="cjk" else 0,border_width=.019)
        x+=fonts[k].text_length(s,fontsize=size)


def row(x,y,w,job,alphas):
    record=ledger.read(cfg,job)
    assert record is not None
    ix={r["alpha"]:i for i,r in enumerate(record["rows"]) if r["path"]=="linear"}
    with Image.open(ledger.path(cfg,job).with_suffix(".png")) as img:
        for j,a in enumerate(alphas):
            i=ix[a]
            buf=BytesIO()
            img.crop((i*256,0,i*256+256,256)).save(buf,format="PNG")
            left=x+j*(w+4)
            page.insert_image((left,y,left+w,y+w),stream=buf.getvalue())


def bar(y):
    page.draw_line((30,y),(610,y),color=(.75,.82,.83),width=.75)


label(30,45,"把一只猫和一只狗各混一半，会看到什么？",21,bold=True)
label(30,70,"从左到右，狗的特征占比逐渐增加。看中间标出的 50%，比较同一列的上下两张图。",11.4,dim)
bar(88)
label(30,116,"1    把图变成特征，混合后直接还原",15,teal,bold=True)
label(30,138,"这里没有加噪，也没有运行扩散模型。",11,dim)
for j,t in enumerate(["只有猫","37.5%","各一半  50%","62.5%","只有狗"]):
    label(157+101*j,165,t,11.3,gold if j==2 else dim,True,True)
for j,space in enumerate(["vae","rae"]):
    y=175+102*j
    label(30,y+52,space.upper(),14,teal,False,True)
    row(108.5,y,97,(space,"direct",1,None,0.),(0.,.375,.5,.625,1.))
page.draw_rect((309,173.5,409,375.5),color=gold,width=1.7)
label(30,398,"看狗的耳朵和鼻子。",11.7,ink,bold=True)
label(30,417,"VAE 的中点还能看到两张脸叠在一起。RAE 的中点更容易看出一张狗脸。",11.2,dim)
bar(436)
label(30,464,"2    固定用 VAE，给混合后的特征加噪，再请两个模型去噪",15,teal,bold=True)
label(30,486,"同一列上下两张使用完全相同的带噪输入。左、右两组只换了随机数。",11,dim)
for s,x in [(0,110),(1,367)]:
    label(x+121,516,["第一组噪声","第二组噪声"][s],11.5,teal,True,True)
    for j,t in enumerate(["37.5%","50%","62.5%"]):
        label(x+39+82*j,536,t,10.5,gold if j==1 else dim,True,True)
    for n,model in enumerate(("vanilla","repa")):
        y=545+n*83
        if not s:
            label(30,y+42,["普通 SiT","SiT + REPA"][n],11,teal,bold=True)
        row(x,y,78,("vae",model,1,s,.25),(.375,.5,.625))
    page.draw_rect((x+80.5,543.5,x+161.5,707.5),color=gold,width=1.7)
label(30,733,"这次只看两个橙色框。",11.7,ink,bold=True)
label(30,753,"换一组噪声，中点也会变。只凭这一对图，很难判断 REPA 是否让重影减少。",11.2,dim)
bar(777)
label(30,800,"P1    /    暹罗猫和马里努阿犬    /    下半图使用空类别、t = 0.25、种子 0 和 1    /    线性插值",9.6,dim)
out=ledger.ROOT/"private"/"one_pair.pdf"
ledger.write(out,doc.tobytes(garbage=4,deflate=True,use_objstms=True))
ledger.write(out.with_suffix(".png"),page.get_pixmap(matrix=pdf.Matrix(2,2)).tobytes("png"))

