"""One local page per reference pair and denoiser. Requires all six paired shards."""
import argparse
from io import BytesIO

from PIL import Image
import pymupdf as pdf

import ledger


def report(cfg,model,pair):
    case=cfg["cases"][pair]
    if not case["controls"] or not case["pet_contrast"]:
        raise ValueError("Need a cat / dog pair with class-label controls")
    space=ledger.SPACES[model]
    labels=case["classes"]
    doc=pdf.open()
    page=doc.new_page(width=600,height=848)
    dark=(.07,.18,.25)
    green=(0,.43,.40)
    dim=(.30,.40,.47)
    rust=(.72,.27,.16)
    paper=(.93,.97,.96)
    line=(.78,.85,.87)
    fonts={"china-s":pdf.Font("cjk"),"helv":pdf.Font("helv"),"hebo":pdf.Font("hebo")}

    def text(x,y,content,size,c=dark,center=False,limit=None,b=False):
        font="china-s" if not content.isascii() else ("hebo" if b else "helv")
        w=fonts[font].text_length(content,fontsize=size)
        if limit and w>limit:
            size*=limit/w
            w=limit
        start=x-w/2 if center else x
        assert start>=0 and start+w<600
        page.insert_text((start,y),content,fontsize=size,color=c,fontname=font)

    def images(job,keys):
        shard=ledger.read(cfg,job)
        if shard is None:
            raise ValueError(f"Missing or invalid {job}")
        path=ledger.path(cfg,job).with_suffix(".png")
        table={(r["path"],r["alpha"]):(i,r) for i,r in enumerate(shard["rows"])}
        with Image.open(path) as src:
            for key in keys:
                i,r=table[key]
                crop=src.crop((256*i,0,256*(i+1),256))
                buf=BytesIO()
                crop.save(buf,format="PNG")
                yield buf.getvalue(),r

    def tile(x,y,w,data):
        page.insert_image((x,y,x+w,y+w),stream=data)

    names={"vanilla":"VAE + SiT","repa":"VAE + SiT REPA","rae":"RAE","raev2":"RAEv2","raev2_ig":"RAEv2 + IG"}
    text(30,30,"INTERPOLATION    /    CLASS CONDITIONING",9,green,b=True)
    text(498,30,f"{names[model]}    /    P{pair}",10,green,True,140,True)
    page.draw_line((30,40),(570,40),color=dark)
    text(30,70,"对同一个插值中点，标签会改变什么？",19)
    text(30,98,"前三列固定中点、加噪程度和随机数，",10.8)
    text(30,115,"只改变采样时传给模型的类别。右侧",10.8)
    text(30,132,"两列均使用空标签，各改一个因素。",10.8)
    text(30,155,"下方英文为独立分类器的首选类别。",10,dim)
    direct=space,"direct",pair,None,0.
    keys=[("pixels",0),("linear",.5),("pixels",1)]
    for i,(image,r) in enumerate(images(direct,keys)):
        x=323+85*i
        tile(x,79,77,image)
        text(x+38.5,169,["猫原图","中点直接解码","狗原图"][i],9,green,True)
    modes=["linear","label_a","label_b","radial","snr"]
    keys=[(k,.5) for k in modes]
    columns=[99,192,285,388,481]
    headers=["空标签","指定猫","指定狗","恢复长度","匹配信噪比"]
    for i,x in enumerate(columns):
        text(x+42,196,headers[i],11,green if i<3 else rust,True)
        text(x+42,208,["ID 1000",f"ID {labels[0]}",f"ID {labels[1]}","ID 1000","ID 1000"][i],8.5,dim,True)
    index=0
    for t in cfg["noise"]:
        for s in cfg["seeds"]:
            y=215+index*94
            index+=1
            job=space,model,pair,s,t
            parts=list(images(job,keys))
            assert [r["label"] for _,r in parts]==[1000,*labels,1000,1000]
            assert all(r["time"]==t and r["distance_from_linear"]==0 for _,r in parts[:3])
            if s==cfg["seeds"][0]:
                page.draw_line((30,y-3),(570,y-3),color=line)
            text(30,y+22,f"t = {t:.2f}",11,dark,b=True)
            text(30,y+39,f"seed {s}",9.6,dim)
            text(30,y+60,f"t* = {parts[-1][1]['time']:.3f}",9,rust)
            for x,(image,r) in zip(columns,parts,strict=True):
                tile(x+4,y+2,76,image)
                text(x+42,y+89,r["prediction"],8.6,dim,True,88)
    page.draw_rect((30,789,570,833),color=None,fill=paper)
    text(39,805,"恢复长度保持特征方向不变。最右列调整起始时间，目标信噪比按单位均方根计算，实际时间见左侧。",9.6,limit=519)
    text(39,823,"每行共享正态随机数。调整起始时间也会改变积分步长。两次采样来自同一对图，不能视作两对图。",9.6,limit=519)
    out=ledger.ROOT/"private"/f"p{pair}-{model}-conditioning.pdf"
    ledger.write(out,doc.tobytes(garbage=4,deflate=True,use_objstms=True))
    ledger.write(out.with_suffix(".png"),page.get_pixmap(matrix=pdf.Matrix(2,2)).tobytes())
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=list(ledger.SPACES))
    parser.add_argument("pair",type=int)
    args=parser.parse_args()
    report(ledger.config(),args.model,args.pair)
