"""Illustrate stages, directions and noise with the same paired dog example."""
from functools import lru_cache
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
import torch
from edits import scenes
from compare import C, FIG, book, source, text, ink, colors, muted, font, result

blue, red = colors[1:]


@lru_cache(maxsize=6)
def panels(model,scene,idx,seed,t):
    key = (model,scene,idx,seed,t)
    rows = book.read(C,key)
    if rows is None:
        raise RuntimeError(f"Missing {key}")
    with Image.open(book.path(C,key).with_suffix(".png")) as file:
        grid=np.asarray(file).reshape(5,256,11,256,3).transpose(0,2,1,3,4)
    return grid, {(r["stage"],r["schedule"],r["edit"]):r for r in rows}


def native(idx,scene):
    rgb = torch.from_numpy(source(idx)[0]).permute(2,0,1)
    return scenes(C,rgb,scene,idx)[0].permute(0,2,3,1).numpy()


def im(ax, image):
    ax.imshow(image,interpolation="none")
    ax.set_axis_off()


def label(fig,ax,s,col=ink,offset=.025,sz=12):
    p=ax.get_position()
    text(fig,(p.x0+p.x1)/2,p.y1+offset,s,sz,"center",col)


def row_label(ax,s):
    ax.text(-.20,.5,s,ha="center",va="center",fontproperties=font,
            fontsize=13,color=ink,transform=ax.transAxes)


def save(fig,pdf,key=None,notes=()):
    for i,line in enumerate(reversed(notes)):
        text(fig,.50,.038+.043*i,line,11.5,"center",muted)
    if key:
        fig.savefig(FIG/(key+".png"),dpi=140)
    if pdf is not None:
        pdf.savefig(fig,dpi=135)
    plt.close(fig)


def stages(pdf=None):
    fig,axs=plt.subplots(2,5,figsize=(13.6,7.1),dpi=100)
    fig.subplots_adjust(left=.085,right=.98,top=.79,bottom=.127,wspace=.046,hspace=.048)
    text(fig,.037,.947,"金毛的绿色偏色在哪一步减弱？",20)
    text(fig,.968,.945,"SNR 0.669    /    种子 0    /    空类别",11.5,"right",muted)
    original = source(1)
    for j in [0,1]:
        im(axs[j,0], original[j])
        row_label(axs[j,0],["原图","加绿"][j])
    label(fig,axs[0,0],"同一组输入",ink,.085,14)
    label(fig,axs[0,0],"偏绿投影  1.000",muted,.036)
    for k,(m,title,color) in enumerate([("sit_release","VAE",blue),("rae","RAE",red)]):
        grid, stats=panels(m,"photo",1,0,.55)
        for i,(r,stage,schedule,desc) in enumerate([(0,"direct","none","仅编解码"),(4,"final","base_snr","去噪后")]):
            col=1+k*2+i
            for j,idx in enumerate([0,6]):
                im(axs[j,col], grid[r,idx])
            value=stats[stage,schedule,"color_true"]["rgb_projection"]
            label(fig,axs[0,col],f"{title} · {desc}",color,.085,14)
            label(fig,axs[0,col],f"偏绿投影  {value:.3f}",muted,.036)
    save(fig,pdf,"dog_stages",[
        "看同一列上下两图的差异。投影为 1 表示输出保留了原有的偏绿分量，接近 0 表示该分量几乎消失。",
        "即使这一分量消失，脸型、亮度和背景仍可能变化。仅编解码的两列未加噪，也未经过扩散模型。"])


def directions(scene="photo",pdf=None):
    photo=scene=="photo"
    fig,axs=plt.subplots(3,3 if photo else 4,figsize=(9.2 if photo else 11.5,9.1),dpi=100)
    fig.subplots_adjust(left=.15,right=.955,top=.852,bottom=.108,wspace=.043,hspace=.043)
    title="整图平移与等长随机扰动" if photo else "只移动圆盘或改变它的颜色"
    text(fig,.035,.954,title,17)
    text(fig,.972,.951,"SNR 0.669    /    底图 2    /    种子 0",11.5,"right",muted)
    rgb=native(1,scene)
    titles=["无改动","右移 16 像素","随机方向"]+([] if photo else ["红色变为绿色"])
    for j,title in enumerate(titles):
        label(fig,axs[0,j],title,ink,.037,14)
    for j,k in ([(0,0),(1,1)] if photo else [(0,0),(1,1),(3,2)]):
        im(axs[0,j],rgb[k])
    note=axs[0,2]
    note.set_facecolor("#EDF3F6")
    note.set_xticks([])
    note.set_yticks([])
    note.spines[:].set_visible(False)
    note.text(.5,.5,"在编码后加入随机扰动\n强度与平移匹配\n没有对应的输入照片",ha="center",va="center",
              fontproperties=font,fontsize=12,color=muted,linespacing=1.7)
    for r,m in enumerate(["sit_release","rae"],1):
        grid,_=panels(m,scene,1,0,.55)
        edits=["base","move_true","move_random_matched"]+([] if photo else ["color_true"])
        for j,edit in enumerate(edits):
            im(axs[r,j],grid[4,book.NAMES.index(edit)])
    for i,(s,col) in enumerate([("共同输入",ink),("VAE\nSiT 7M",blue),("RAE\nDiT-DH-XL",red)]):
        box=axs[i,0].get_position()
        text(fig,.084,(box.y0+box.y1)/2,s,12.5,"center",col)
    save(fig,pdf,"dog_shift" if photo else "dog_disk",[
        "在各模型内部，第二、三列的潜变量改动等长，改动后的潜变量也等长。",
        "两种模型的扰动量可能不同。横向对比同一行的输出，观察物体和背景的变化。"])


def outside(pdf=None):
    fig,axs=plt.subplots(3,8,figsize=(14.2,7.85),dpi=100)
    fig.subplots_adjust(left=.104,right=.969,top=.814,bottom=.161,wspace=.046,hspace=.234)
    text(fig,.036,.948,"只把红盘向右移，周围的画面变了多少？",20)
    text(fig,.965,.947,"SNR 0.669    /    8 张底图    /    2 个种子",11.5,"right",muted)
    cmap=plt.get_cmap("magma").copy()
    cmap.set_bad("#CDD2D5")
    for i in range(8):
        rgb=torch.from_numpy(source(i)[0]).permute(2,0,1)
        scene,roi=scenes(C,rgb,"disk",i)
        im(axs[0,i],scene[0].permute(1,2,0).numpy())
        label(fig,axs[0,i],f"底图 {i+1}",muted,.036,11)
        for j,(model,col) in enumerate([("sit_release",blue),("rae",red)],1):
            values,fields=[],[]
            for seed in C["seeds"]:
                grid,metrics=panels(model,"disk",i,seed,.55)
                diff=(grid[4,1].astype(float)-grid[4,0])/255
                fields.append(np.sqrt(np.mean(diff**2,axis=-1)))
                values.append(metrics["final","base_snr","move_true"]["outside_rmse"])
            ax=axs[j,i]
            field=np.ma.masked_array(np.mean(fields,axis=0),mask=roi.numpy())
            artist=ax.imshow(field,cmap=cmap,vmin=0,vmax=.15,interpolation="none")
            ax.set_axis_off()
            p=ax.get_position()
            text(fig,(p.x0+p.x1)/2,p.y0-.023,f"{np.mean(values):.3f}",11.5,"center",col)
    for j,(s,col) in enumerate([("共同输入",ink),("SiT 7M",blue),("RAE",red)]):
        p=axs[j,0].get_position()
        text(fig,.053,(p.y0+p.y1)/2,s,12,"center",col)
    text(fig,.304,.102,"输出差异越大，颜色越亮",11,"right",muted)
    bar=fig.colorbar(artist,cax=fig.add_axes([.32,.094,.414,.019]),orientation="horizontal",
                     ticks=[0,.05,.10,.15],extend="max")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9,length=0,color=muted)
    text(fig,.75,.102,"灰色为剔除的区域",11,"left",muted)
    save(fig,pdf,"outside",[
        "热图显示配对输出逐像素的 RGB 均方根差，灰色覆盖移动前后的圆盘。图下数字是区域外所有像素的 RMSE，先逐种子计算再平均。"])


def noise(pdf=None):
    fig,axs=plt.subplots(3,5,figsize=(13.5,8.85),dpi=100)
    fig.subplots_adjust(left=.10,right=.977,top=.846,bottom=.10,wspace=.04,hspace=.041)
    text(fig,.033,.953,"金毛在三档噪声下的变化",20)
    text(fig,.971,.95,"底图 2    /    种子 0    /    250 步 SDE",11.5,"right",muted)
    for r,t in enumerate(C["noise"]):
        box=axs[r,0].get_position()
        text(fig,.055,(box.y0+box.y1)/2,["低噪声","中噪声","高噪声"][r]+f"\nSNR\n{((1-t)/t)**2:.3f}",12,"center")
        im(axs[r,0],source(1)[0])
        for j,m in enumerate(["sit_release","rae"]):
            grid,_=result(m,1,0,t)
            im(axs[r,1+2*j],grid[4,0])
            im(axs[r,2+2*j],grid[4,6])
    for j,(s,col) in enumerate([("同一张原图",ink),("VAE · 原图去噪",blue),("VAE · 加绿去噪",blue),
                                ("RAE · 原图去噪",red),("RAE · 加绿去噪",red)]):
        label(fig,axs[0,j],s,col,.04,13.5)
    save(fig,pdf,"dog_noise",[
        "从上往下噪声增强。每个模型的两列分别从原图和混入 15% 绿色的图出发，配对使用同一组随机数。",
        "同一行两种模型的原图起始信噪比相等。编码维度不同，实际加入的噪声无法逐元素相同。"])


if __name__ == "__main__":
    stages()
    directions()
    directions("disk")
