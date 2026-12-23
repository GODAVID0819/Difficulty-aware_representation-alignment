"""Offline, reproducible photo examples and rank plots from the full retrieval."""
import csv
import argparse
from io import BytesIO

import numpy as np
from PIL import Image

from examples import (CACHE, OUT, SAMPLES, SPACES, check, direct_decode, photo,
                      render_path)
from plates import (FONT, GOLD, INK, MUTED, NAMES, TEAL, make, plt,
                    write_figure)
from retrieve import ROOT, csv_bytes, geometry, save
from matplotlib.backends.backend_pdf import PdfPages

PRIVATE = ROOT / "private"
COLORS = (GOLD, TEAL, "#4556A6")
EAGLE = (22,1044,1045)
LLAMA = (1710,355,1711)
ZEBRA = (340,1680,1681)
LEAF = (317,1635,1634)
RUG = (741,2483,2482)
PIER = (718,2437,2436)
CAT = (1566,283,1567)
PUG = (1508,254,1509)
PANDA = (388,1776,1777)
HELMET = (518,2037,2036)
CORAL = (1218,109,1219)
CLOCK = (892,2784,2785)
CAP = (793,2586,2587)
RULE = (769,2539,2538)
TRIPLETS = (EAGLE, LLAMA, ZEBRA, LEAF, RUG, PIER, CAT, PUG, PANDA, HELMET, CORAL, CLOCK, CAP, RULE)


def read_csv(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(int(r[k]) for k in "abc")


def prepare():
    same = {key(r):r for r in read_csv("same_class.csv")}
    cross = read_csv("cross.csv")
    records = [same[abc] for abc in TRIPLETS] + cross
    ds = {m:np.load(CACHE/m/"dist2.npy",mmap_mode="r") for m in SPACES}
    for row in records:
        a,b,c = key(row)
        for space,d in ds.items():
            r,alpha,rank = check((a,b,c),space)
            assert np.allclose((r,alpha),[float(row[space+s]) for s in ("_r","_alpha")])
            assert rank == int(row[space+"_rank"])
            delta = d[a]+d[c]
            delta[[a,c]]=np.inf
            winner = int(delta.argmin())
            row[space+"_winner"] = winner
            row[space+"_winner_name"] = SAMPLES[winner]["name"]
            row[space+"_winner_r"] = float(geometry(d,a,winner,c)[0])
    save(OUT / "examples.csv",csv_bytes(records))
    for space in SPACES:
        direct_decode(space,[(int(r["a"]),int(r["c"])) for r in records])
    return {key(r):r for r in records}, {r["group"]:key(r) for r in cross}


def page(title, intro, w=13.2, h=10.36):
    fig = plt.figure(figsize=(w,h))
    def label(x,y,value,size=11,color=INK,align="left"):
        fig.text(x/w,1-y/h,value,fontsize=size,color=color,ha=align,
                 va="baseline",fontproperties=FONT)
    def at(x,y,width,height):
        return fig.add_axes((x/w,1-(y+height)/h,width/w,height/h))
    def thumbnail(x,y,side,pixels):
        ax = at(x,y,side,side)
        ax.imshow(pixels,interpolation="nearest")
        ax.axis("off")
    label(.40,.42,title,19)
    label(.40,.76,intro,11.3,MUTED)
    return fig,label,at,thumbnail


def focus(row, pdf):
    a,b,c = key(row)
    fig,label,at,image = page("白头海雕  /  一张真实的中间景别照片",
        "三张照片来自不同场景。只用 A 和 C 的特征构造中点 M，再从其余 2,998 张原图中检索。")
    xs = (0.42, 3.30, 6.18)
    side=2.57
    for j,(idx,desc) in enumerate(zip((a,b,c),("A   远景","B   全身","C   头部特写"))):
        image(xs[j],1.00,side,photo(idx))
        label(xs[j]+side/2,3.82,f"{desc}   /   {idx}",11.5,TEAL if j==1 else INK,"center")
    for j,m in enumerate(SPACES):
        nearest = int(row[m+"_winner"])
        image(xs[j],4.02,side,photo(nearest))
        label(xs[j]+side/2,6.84,f"{NAMES[m]} 第一名   /   {nearest}  {SAMPLES[nearest]['name']}",10.9,COLORS[j],"center")
        with Image.open(render_path(m,a,c)) as im:
            image(xs[j],7.04,side,np.asarray(im))
        label(xs[j]+side/2,9.86,NAMES[m]+" 直接解码 M",11,COLORS[j],"center")
    label(9.10,1.34,"如何读这三行",14,TEAL)
    for i,line in enumerate(("第一行是模型看到的三张独立输入。",
        "第二行是各模型离 M 最近的真实图。",
        "第三行是解码 M 的结果，只用 A 和 C。",
        "B 没有参与构造或解码中点。")):
        label(9.10,1.77+.32*i,line,11.2,MUTED)
    label(9.10,3.42,"真实 B 在各空间的位置",14,TEAL)
    for x,title in zip([9.1,10.56,11.50,12.42],["模型","投影 t","误差 r","排名"]):
        label(x,3.90,title,10.8,INK,"left" if x==9.1 else "center")
    for j,m in enumerate(SPACES):
        y = 4.37+.46*j
        label(9.1,y,NAMES[m],11.4,COLORS[j])
        label(10.56,y,f"{float(row[m+'_alpha']):.3f}",11.5,INK,"center")
        label(11.50,y,f"{float(row[m+'_r']):.3f}",11.5,INK,"center")
        label(12.42,y,row[m+"_rank"],11.5,INK,"center")
    label(9.10,5.98,"投影接近一半，中点仍然很远",13.4,TEAL)
    for i,line in enumerate(("沿 A 到 C 的直线，A 在 0，C 在 1。",
        "三种模型给 B 的投影 t 都接近 0.5。",
        "垂直于这条线的偏差仍然很大。",
        "r 是 B 到 M 的距离除以 A 到 C 的距离。",
        "端点的 r 恰为 0.5，理想 B 的 r 为 0。",
        "这里 B 的三个 r 都超过 0.5。")):
        label(9.10,6.43+.32*i,line,11.1,MUTED)
    label(9.10,8.68,"两种 RAE 都找回了 B",13.3,TEAL)
    label(9.10,9.09,"VAE 把水壶排在第一，B 排第 582。",11,MUTED)
    label(9.10,9.43,"即使 B 离几何中点很远，仍然可以",11,MUTED)
    label(9.10,9.77,"是候选库里最接近中点的照片。",11,MUTED)
    write_figure(fig,"eagle",pdf)


def overview(pdf):
    same = read_csv("same_class.csv")
    stats = read_csv("within_class_ranks.csv")
    fig,label,at,image = page("同类照片能排到多靠前？",
        "每类恰有 3 张照片。每次固定两张为端点，记录剩下那一张在全库中的名次。共 1,000 类、3,000 对同类端点。")
    for j,(title,field) in enumerate([("同类 B 的相对中点误差 r","_r"),("同类 B 的检索排名（横轴为对数刻度）","_rank")]):
        x = .4+6.48*j
        label(x,1.37,title,14,TEAL)
        ax=at(x+.48,1.64,5.32,3.20)
        for k,m in enumerate(SPACES):
            values = np.sort([float(r[m+field]) for r in same])
            ax.step(values, np.arange(1,len(values)+1)/len(values), where="post",
                    lw=1.9, color=COLORS[k], label=NAMES[m])
        if not j:
            ax.axvline(.5,lw=1.2,ls="--",color="#93a4ae")
            ax.set_xlim(.38,max(float(r[m+field]) for m in SPACES for r in same)*1.01)
            ax.text(.51,.88,"r = 0.5",color=MUTED,fontsize=9)
        else:
            ax.set_xscale("log")
            ticks=[1,3,10,30,100,300,1000,2998]
            ax.set_xticks(ticks,labels=[str(t) for t in ticks])
            ax.set_xlim(.9,3400)
        ax.set_ylim(0,1.03)
        ax.set_yticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE8E8",lw=.8)
        ax.tick_params(length=0,colors=MUTED,pad=6,labelsize=9.8)
        for s in ax.spines.values(): s.set_visible(False)
        ax.legend(loc="lower right",frameon=False,fontsize=9.5,labelcolor=INK)
    label(.4,5.52,"纵轴表示不超过横轴数值的样本比例。左图中三条曲线的中间段接近，右图中两种 RAE 的同类照片更常出现在前列。",11,MUTED)
    for i,line in enumerate([["空间","同类 B 排第一","比例","命中类别数","排名中位数","r 中位数"]]+[
        [NAMES[s["space"]],f"{int(s['correct_nearest']):,} / 3,000",f"{100*float(s['correct_fraction']):.2f}%",
         s["classes_with_hit"],f"{float(s['median_rank']):,.0f}",f"{float(s['median_r']):.3f}"] for s in stats]):
        for j,val in enumerate(line):
            label([.43,3.18,5.3,7.25,9.6,11.94][j],6.19+.49*i,val,12.5,TEAL if i==0 else
                  COLORS[i-1] if j==0 else INK,"left" if j==0 else "center")
    label(.4,8.28,"距离接近，排名差很多",14,TEAL)
    for i,line in enumerate((
        "这个样本中，同类 B 的相对误差中位数都在 0.86 左右。两种 RAE 的中点附近更容易检索到同类照片，其他类别对它的干扰较小。",
        "检索使用完整特征图。RAE 与 RAEv2 的编码器、维度和归一化均有差异。本实验没有经过扩散去噪，无法据此分离 REPA 的作用。",
        "三张照片在同一类中轮流作 B，三次观察共享图片。此处只报告这批图的描述统计。")):
        label(.4,8.78+.42*i,line,11.2,MUTED)
    write_figure(fig,"ranks",pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", help="Reuse verified examples and decoded midpoints")
    if parser.parse_args().render_only:
        records = read_csv("examples.csv")
        data = {key(r):r for r in records}
        groups = {r["group"]:key(r) for r in records}
    else:
        data,groups = prepare()
    def table(cases):
        rows=[]
        for ref,caption in cases:
            abc = groups[ref] if isinstance(ref,str) else ref
            row = data[abc]
            scores = {m:(float(row[m+"_r"]),int(row[m+"_rank"])) for m in SPACES}
            rows.append((caption,abc,scores))
        return rows

    output = BytesIO()
    with PdfPages(output,metadata={"Title":"ImageNet 中的真实插值候选","Author":"Natural midpoint retrieval"}) as pdf:
        focus(data[EAGLE],pdf)
        overview(pdf)
        make("自然景别变化  /  从远景到特写",
             "前三列为三张原始图的标准模型输入。后三列只解码 A、C 的特征均值。按景别人工挑选了三组，场景和个体并不固定。",
             table([(EAGLE,"白头海雕    远处树枝上的鹰、栖木上的鹰、头部特写"),
                    (LLAMA,"美洲驼    山路上负重的驼、侧面头颈、正面口鼻特写"),
                    (ZEBRA,"斑马    草地上的斑马群、近处的斑马、条纹特写")]),
             "scale",footnote="两种 RAE 在三组里都检索到了 B。以海雕为例，直接解码仍能看到远景的树枝叠在鹰头上，和 B 的全身照差异明显。",pdf=pdf)
        make("模型意见一致的真实候选",
             "前两组是全部 3,000 对同类端点中仅有的两组，三个模型同时把同类 B 排在第一。第三组展示投影也接近一半的例子。",
             table([(LEAF,"叶蝉    三只虫都停在绿叶上，朝向从左上到上方再到右上"),
                    (RUG,"祈祷毯    地毯的位置和朝向相似，中央花纹与边框不同"),
                    (PIER,"码头    投影位置 t 分别为 0.565、0.532、0.538，真实 B 在 VAE 中也排第三")]),
             "consensus",footnote="检索排名衡量数据库内的相对位置。三组的 r 都大于 0.5，所以每个端点离中点都比真实 B 更近。",pdf=pdf)
        make("宠物与熊猫  /  两种 RAE 均检索到同类 B",
             "同一行固定 A、B、C 比较三个模型。每个模型都有全部 2,998 张候选可选。这里人工选取了三组易辨认的动物。",
             table([(CAT,"波斯猫    VAE 检索到一张开关照片，B 排第 190"),
                    (PUG,"巴哥犬    VAE 再次检索到同一张开关照片，B 排第 1,942"),
                    (PANDA,"大熊猫    B 的脸被竹叶部分遮挡，三个模型都把它排在前七")]),
             "pets",footnote="这三行只解释个案。所有同类端点的统计见第 2 页。",pdf=pdf)
        make("外形和纹理  /  两种 RAE 选中了同一张图",
             "在同类 B 上，两种 RAE 同时命中第一名的情况共有 665 次。以下三组展示其中的头盔、珊瑚和挂钟。",
             table([(HELMET,"头盔    RAE 中 B 的投影位置为 0.504，离中点的相对误差为 0.724"),
                    (CORAL,"脑珊瑚    这是所有同类三元组中，RAE 误差最小的一组"),
                    (CLOCK,"挂钟    从左侧小表盘到右侧大表盘，B 的表盘尺寸居中")]),
             "objects",footnote="每行由三张独立图片组成。没有做像素融合、人工平移或额外缩放来构造 B。",pdf=pdf)
        make("允许跨类别时，几何误差最低的三组",
             "每个空间遍历 4,498,500 对无序端点，每对有 2,998 张候选。以下各行在对应模型中取得全局最小 r。",
             table([("vae_first","VAE 最小值    白底圆珠笔与黑底麦克风之间，选出了一张蜂虎照片"),
                    ("rae_first","RAE 最小值    画笔与等足类动物之间，B 更靠近 C 一侧，投影位置为 0.804"),
                    ("raev2_first","RAEv2 最小值    小丑鱼与磁带之间，B 是另一盘磁带，投影位置为 0.771")]),
             "global",footnote="VAE 有 104,648 对端点能找到 r 小于 0.5 的真实第三张图。RAE、RAEv2 均为零。",pdf=pdf)
        make("同类的第三张图能比端点更靠近中点吗？",
             "让每一类的三张图轮流作 B，保留其他类别参与排名。3,000 种同类组合中只有以下三个满足 r 小于 0.5，均出现在 VAE 中。",
             table([("vae_same_class","挂钩    三张图片都有钩状结构，外观和背景差异很大。VAE 中同类照片的误差最低"),
                    (CAP,"浴帽    VAE 中 B 的投影位置为 0.464，排第 72"),
                    (RULE,"尺子    VAE 中 B 的投影位置为 0.552，排第 878")]),
             "nearer",footnote="VAE 把同类 B 排在第一的另外三组是蜂虎、祈祷毯和叶蝉。它们的误差均大于 0.5。",pdf=pdf)
        make("同时考虑三个模型时，哪些组误差较低？",
             "对同一组三张图取三个 r 中的最大值，再找这个值最小的组合。三个空间的维度与特征分布不同，这是一种选例方式。",
             table([("joint","全库    儒艮、蓝色磁带、橙色磁带。VAE 把 B 排在第 1,202"),
                    ("unanimous","三个模型均把 B 排第一    小丑鱼、祈祷毯、祈祷毯"),
                    ("same_class","三张同类    大白鲨组的最大 r 为 0.713，两个 RAE 都把 B 排第一")]),
             "joint",footnote="三个模型共在 5,290 对端点上选出相同的 B，其中 2,676 对选中了同一张花瓶图。跨模型一致也可能集中在少数图片上。",pdf=pdf)
    save(PRIVATE/"natural_midpoints.pdf",output.getvalue())


if __name__=="__main__":
    main()
