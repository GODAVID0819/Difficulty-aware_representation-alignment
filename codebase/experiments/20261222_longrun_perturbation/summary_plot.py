"""Final RQ1 figures, restricted to disk interventions and translation controls."""
from statistics import fmean
from compare import C, FIG, result, text, ink, muted, book, font
from panels import directions, outside, save, im, blue, red
from tables import values, load_summary, pairs, validate_shards
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib import pyplot as plt

MODELS = C["models"]
TRUE, RANDOM = "move_true", "move_random_matched"


def both(data,scene,edit,field,**kw):
    return [values(data,m,edit,field,scene=scene,**kw) for m in MODELS]


def mean_pair(*args,**kw):
    return [fmean(x) for x in both(*args,**kw)]


def contrast(data,**kw):
    real=both(data,"photo",TRUE,"rgb_rmse",**kw)
    random=both(data,"photo",RANDOM,"rgb_rmse",**kw)
    return [(fmean(a),fmean(b),fmean(b)/fmean(a),sum(y<x for x,y in zip(a,b)))
            for a,b in zip(real,random)]


def block(fig,x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=col,edgecolor="none",zorder=-1))


def legend(fig):
    text(fig,.627,.88,"VAE   SiT-XL/2 · 7M",12,"left",blue)
    text(fig,.815,.88,"RAE   DiT-DH-XL",12,"left",red)


def columns(fig,x,title,subtitle,labels,series,limit,digits):
    text(fig,x+.144,.770,title,15.5,"center")
    text(fig,x+.144,.727,subtitle,11,"center",muted)
    ax=fig.add_axes([x,.405,.288,.277])
    ax.set_ylim(0,limit*1.18)
    ax.set_xlim(-.57,1.57)
    ax.spines[:].set_visible(False)
    ax.axhline(0,color="#BCCDD4",lw=1)
    ax.set_xticks(range(2),labels,fontsize=11.5,color=ink,fontproperties=font)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=8)
    for k,(dx,col) in enumerate([(-.217,blue),(.217,red)]):
        for j,row in enumerate(series):
            val=row[k]
            ax.bar(j+dx,val,.36,color=col,zorder=2)
            ax.text(j+dx,val+.022*limit,f"{val:.{digits}f}",fontsize=11,
                    ha="center",color=col,weight="bold",va="bottom")


def overview(data,pdf):
    fig=plt.figure(figsize=(13.55,7.75),dpi=100)
    text(fig,.038,.942,"两套长训模型怎样响应局部移动和整图扰动？",20)
    text(fig,.038,.88,"8 张底图 × 2 个种子   /   250 步 SDE   /   空类别   /   原图 SNR 0.669",12,"left",muted)
    legend(fig)
    direct,after = [mean_pair(data,"disk",TRUE,"red_dx",stage=s) for s in ("direct","final")]
    columns(fig,.022,"移动红盘","红色重心的水平位移，目标 16 像素",
            ["仅编解码","去噪后"],[direct,after],16.5,1)
    out0,out1 = [mean_pair(data,"disk",TRUE,"outside_rmse",stage=s) for s in ("direct","final")]
    columns(fig,.354,"红盘周围的变化","移动区域以外的像素差",
            ["仅编解码","去噪后"],[out0,out1],.055,3)
    rows=[mean_pair(data,"photo",e,"rgb_rmse") for e in (TRUE,RANDOM)]
    columns(fig,.686,"平移与随机扰动","整张照片的像素差，均与未改动输出比较",
            ["真实右移","等长随机方向"],rows,max(max(r) for r in rows),3)
    counts=both(data,"disk",TRUE,"outside_rmse")
    n=sum(r>v for v,r in zip(*counts))
    v,r=contrast(data)
    block(fig,.036,.151,.928,.147,"#EDF4F6")
    text(fig,.056,.255,"局部圆盘",13.5)
    text(fig,.163,.255,f"在 {n}/8 张底图上，RAE 的区域外变化更大。仅做编解码时两套系统就已存在差异。",13)
    text(fig,.056,.193,"整图平移",13.5)
    text(fig,.163,.193,f"以真实右移的输出变化为 1，等长随机方向在 VAE 中为 {v[2]:.2f}，在 RAE 中为 {r[2]:.2f}。",13)
    save(fig,pdf,"overview",[
        "像素差使用 RGB 均方根误差。先对每张图的两个种子求均值，再对图片求均值。倍数是两个总体均值之比。",
        "随机扰动与真实平移在各自模型内等长。跨模型只匹配原图的基准信噪比，无法保证相同的信息量或语义难度。"])


def robustness(data,pdf):
    fig=plt.figure(figsize=(13.5,8.05),dpi=100)
    text(fig,.036,.943,"信噪比改变时，哪一部分结论仍成立？",19)
    text(fig,.036,.88,"各格左侧为 VAE，右侧为 RAE。每格均为 8 张图的均值。",11.8,"left",muted)
    legend(fig)
    centers=[.401,.555,.709,.868]
    for x,label in zip(centers,["低噪声","中噪声","高噪声","固定时间"]):
        text(fig,x,.807,label,13,"center")
    for x,label in zip(centers,["SNR 9","SNR 0.669","SNR 0.111","t = 0.55"]):
        text(fig,x,.769,label,11,"center",muted)
    settings=[
        ("红盘重心位移（像素）","disk",TRUE,"red_dx",1),
        ("红盘移动区域外的像素差","disk",TRUE,"outside_rmse",3),
        ("红盘变绿的颜色投影","disk","color_true","rgb_projection",3),
        ("整图平移的方向投影","photo",TRUE,"rgb_projection",3),
        ("整图平移的相对误差","photo",TRUE,"relative_error",3),
        ("整图平移的像素差","photo",TRUE,"rgb_rmse",3),
        ("等长随机方向的像素差","photo",RANDOM,"rgb_rmse",3),
        ("随机 / 平移  ·  像素差比值","photo","ratio",None,2)]
    for i,(label,scene,edit,metric,prec) in enumerate(settings):
        y=.708-i*.065
        if i%2==0:
            block(fig,.031,y-.031,.938,.062,"#EFF4F6")
        text(fig,.044,y,label,12.2)
        for x,opt in zip(centers,[dict(t=t) for t in C["noise"]]+[dict(schedule="fixed")]):
            vals=([g[2] for g in contrast(data,**opt)] if edit=="ratio" else
                  mean_pair(data,scene,edit,metric,**opt))
            text(fig,x-.034,y,f"{vals[0]:.{prec}f}",12.5,"center",blue)
            text(fig,x+.034,y,f"{vals[1]:.{prec}f}",12.5,"center",red)
    save(fig,pdf,"paired",[
        "投影为 1 表示配对输出之差保留了输入改动在该方向的完整分量。投影没有计算其他方向上的额外变化。",
        "相对误差等于输出差与目标改动之差的长度除以目标改动长度，越小越接近目标。像素差均为 RGB 均方根误差。",
        "最后一列固定相同加噪时间，两边原图的实际信噪比可能不同。其他三列按每张图的潜变量均方根匹配基准信噪比。"])


def readout(data,pdf):
    fig=plt.figure(figsize=(13.5,7.8),dpi=100)
    text(fig,.035,.943,"把平移换成随机方向，输出变化有多大？",19)
    text(fig,.035,.88,"等长随机扰动的像素差 ÷ 真实平移的像素差",12,"left",muted)
    legend(fig)
    ax=fig.add_axes([.081,.42,.87,.359])
    ax.set_xlim(.5,8.5)
    ax.spines[:].set_visible(False)
    ax.axhline(1,color="#7A8C9C",lw=1.2,ls="--")
    ax.set_xticks(range(1,9),[f"{i}" for i in range(1,9)],fontsize=12)
    ax.tick_params(colors=muted,length=0,pad=8)
    pointsets=[]
    for k,(model,color) in enumerate(zip(MODELS,[blue,red])):
        points=[]
        for i,label in enumerate(C["classes"]):
            def metric(e):
                return data[model,"photo","final","base_snr",.55,e,label]["rgb_rmse"]
            points.append(metric(RANDOM)/metric(TRUE))
        pointsets.append(points)
        ax.scatter(range(1,9),points,s=85,marker=["o","D"][k],color=color,zorder=2)
        for j,val in enumerate(points):
            ax.annotate(f"{val:.2f}",(j+1,val),textcoords="offset points",xytext=(0,10 if k==0 else -18),
                        color=color,ha="center",fontsize=11)
    for i,(a,b) in enumerate(zip(*pointsets)):
        ax.plot([i+1]*2,[a,b],color="#D1DCE2",zorder=0)
    ax.set_ylim(0,max(1.25,max(map(max,pointsets)))+.28)
    text(fig,.51,.333,"底图编号   /   中档基准 SNR 0.669",11.5,"center",muted)
    direct=[v[2] for v in contrast(data,stage="direct")]
    v,r=contrast(data)
    block(fig,.036,.16,.928,.135,"#EDF4F6")
    text(fig,.055,.257,f"低于虚线表示随机方向引起的变化比真实平移小。VAE 有 {v[3]}/8 张图低于 1，RAE 有 {r[3]}/8 张。",12.7)
    text(fig,.055,.199,f"按总体均值计算，仅编解码时的比值分别是 {direct[0]:.2f} 和 {direct[1]:.2f}，完成去噪后为 {v[2]:.2f} 和 {r[2]:.2f}。",12.7)
    rel=mean_pair(data,"photo",TRUE,"relative_edit")
    save(fig,pdf,"by_image",[
        f"每张图先平均两次采样的像素差，再取比值。平移引起的潜变量改动长度平均为原长度的 {rel[0]:.2f} 倍（VAE）和 {rel[1]:.2f} 倍（RAE）。",
        "这组扰动幅度较大。像素差衡量整张图的变化幅度，无法直接判定类别是否改变或语义是否更好。"])


def direction_page(pdf,seed):
    fig,axs=plt.subplots(6,8,figsize=(14.0,11.1),dpi=100)
    fig.subplots_adjust(left=.113,right=.974,top=.873,bottom=.092,wspace=.042,hspace=.046)
    text(fig,.036,.949,"把平移换成等长的随机扰动",19)
    text(fig,.967,.949,f"SNR 0.669    /    种子 {seed}",11.5,"right",muted)
    for i in range(len(C["classes"])):
        for k,model in enumerate(MODELS):
            frames,_=result(model,i,seed,.55)
            for j,edit in enumerate(["base","move_true","move_random_matched"]):
                im(axs[3*k+j,i],frames[4,book.NAMES.index(edit)])
        p=axs[0,i].get_position()
        text(fig,(p.x0+p.x1)/2,.905,f"底图 {i+1}",12,"center",muted)
    for j,kind in enumerate(["无改动","右移","随机"]):
        for k,(m,color) in enumerate([("SiT 7M",blue),("RAE",red)]):
            box=axs[3*k+j,0].get_position()
            text(fig,.058,(box.y0+box.y1)/2,f"{m}\n{kind}",12,"center",color)
    save(fig,pdf,f"directions_seed{seed}",[
        "真实平移在编码前将整张照片右移 16 像素。随机扰动在编码后加入，在各模型内部匹配平移的改动长度和改后长度。",
        "同一列看同一张照片。对比三行一组的输出，先看真实右移的效果，再看换成随机方向后物体和背景有何变化。"])


def main():
    validate_shards()
    data=load_summary()
    book.csv_file(FIG/"paired.csv",pairs(data))
    with PdfPages(FIG/"longrun.pdf",metadata={"Title":"移动圆盘、整图平移与等长随机扰动"}) as pdf:
        overview(data,pdf)
        directions("disk",pdf)
        outside(pdf)
        directions("photo",pdf)
        readout(data,pdf)
        robustness(data,pdf)
        for seed in C["seeds"]:
            direction_page(pdf,seed)
    print("Reports complete.")


if __name__=="__main__":
    main()
