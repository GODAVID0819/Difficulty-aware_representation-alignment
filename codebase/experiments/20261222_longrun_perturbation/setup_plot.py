"""One-page visual protocol. The example comes from the matched-SNR shards."""
from matplotlib import pyplot as plt
from panels import panels, native, im, blue, red
from compare import C, FIG, book, ink, muted


def note(fig,x,y,s,size=12,color=ink,align="left",bold=False):
    fig.text(x,y,s,fontsize=size,color=color,ha=align,va="center",
             weight="bold" if bold else "normal",linespacing=1.4)


def setup():
    fig=plt.figure(figsize=(14.6,10.7),dpi=100)
    note(fig,.038,.949,"What changes when we perturb an image or its latent?",21,ink,bold=True)
    note(fig,.038,.898,"8 photos   /   2 seeds   /   250 SDE steps   /   null class",12,muted)
    note(fig,.961,.898,"Golden retriever   /   seed 0   /   baseline SNR 0.669",11,muted,"right")
    w,h=.127,.127*14.6/10.7
    for col,(scene,head,left) in enumerate([
        ("disk","1    Edit one disk before encoding",.14),
        ("photo","2    Shift the photo or perturb its latent",.57),
    ]):
        note(fig,left,.83,head,14.7,ink,bold=True)
        labels=["Original","Disk +16 px","Recolor disk"] if col==0 else ["Original","Photo +16 px","Random latent"]
        for j,s in enumerate(labels):
            x = left+j*(w+.005)
            note(fig,x+w/2,.779,s,11.7,muted,"center")
        inputs=native(1,scene)
        for r in range(3):
            if r>0:
                grid,_=panels(C["models"][r-1],scene,1,0,.55)
            y=.754-h-(h+.007)*r
            if col==0:
                label,color=[("Shared\ninputs",ink),("VAE\nSiT-XL/2\n7M",blue),("RAE\nDiT-DH-XL",red)][r]
                note(fig,.076,y+h/2,label,12.3,color,"center",True)
            for j in range(3):
                x=left+j*(w+.005)
                ax=fig.add_axes([x,y,w,h])
                if r>0:
                    edit=["base","move_true","move_random_matched" if col else "color_true"][j]
                    im(ax,grid[4,book.NAMES.index(edit)])
                elif col==1 and j==2:
                    ax.set_facecolor("#EBF2F5")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.spines[:].set_visible(False)
                    ax.text(.5,.5,"After encoding,\nadd a random vector.\nMatch the shift's\nlatent edit length and\nfinal latent norm.",ha="center",va="center",
                            fontsize=11,linespacing=1.4,color=muted)
                else:
                    im(ax,inputs[j])
    note(fig,.038,.163,"Disk test",12,ink,bold=True)
    note(fig,.14,.163,"Track the red center and measure changes outside both disk positions. The grayscale background stays fixed.",12)
    note(fig,.038,.116,"Photo test",12,ink,bold=True)
    note(fig,.14,.116,"Within each model, compare both outputs to its original output. Measure the RGB change and how well it follows the shift.",12)
    note(fig,.038,.066,"Controls",12,ink,bold=True)
    note(fig,.14,.056,"All branches within each model share the initial noise and every sampling noise draw. Across models, match baseline SNR.\nThe perturbation lengths are matched within each model. The VAE and RAE latent spaces have different dimensions.",11.7,muted)
    fig.savefig(FIG/"setup.png",dpi=140)
    fig.savefig(FIG/"setup.pdf",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    setup()
