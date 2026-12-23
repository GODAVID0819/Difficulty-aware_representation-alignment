"""Image-only comparisons from the paired, matched-SNR denoising outputs."""
from report_figure import FIG, IDX, MODELS, PALETTE, INK, TEXT, examples
from panels import native
from matplotlib import pyplot as plt
import matplotlib as mpl

DEST = FIG / "visuals"
DEST.mkdir(exist_ok=True)
GROUPS = {
    "photo": ("Equal-length latent perturbations", "Original photo",
              ("Denoised\nbaseline", "Image shift\n16 px right", "Random\nlatent step")),
    "disk": ("Moving only the red disk", "Disk input",
             ("Denoised\nbaseline", "Disk shift\n16 px right", "Change\noutside disk")),
}
CMAP = mpl.colormaps["magma"].copy()
CMAP.set_bad("#CDD3D6")


def panel(scenes, name):
    side, gap, prefix, space = 60, 2, 28, 12
    source_side = 76
    group_width = source_side+prefix+side*3+gap*2
    width = len(scenes)*(group_width+space)-space+2
    top = 37
    height = top+side*2+gap+1
    fig = plt.figure(figsize=(width/72, height/72))
    def label(x, y, s, size, color, weight="normal"):
        fig.text(x/width, 1-y/height, s, fontsize=size, color=color,
                 weight=weight, ha="center", va="center")
    for j,scene in enumerate(scenes):
        edge = 1+j*(group_width+space)
        start = edge+source_side+prefix
        title, input_label, headers = GROUPS[scene]
        label(edge+group_width/2,6,title,9.6,INK,"bold")
        input_y=top+(2*side+gap-source_side)/2
        label(edge+source_side/2,input_y-9,input_label,8,TEXT,"bold")
        ax=fig.add_axes([edge/width,1-(input_y+source_side)/height,
                         source_side/width,source_side/height])
        ax.set_axis_off()
        ax.imshow(native(IDX,scene)[0],interpolation="none")
        for i,head in enumerate(headers):
            label(start+i*(side+gap)+side/2,24,head,7.5,TEXT)
        for k,model in enumerate(MODELS):
            y=top+k*(side+gap)
            label(start-prefix/2,y+side/2,("VAE","RAE")[k],8.5,PALETTE[k],"bold")
            for i,frame in enumerate(examples(model,scene)):
                x=start+i*(side+gap)
                ax=fig.add_axes([x/width,1-(y+side)/height,side/width,side/height])
                ax.set_axis_off()
                if frame.ndim==2:
                    ax.imshow(frame,cmap=CMAP,vmin=0,vmax=.15,interpolation="none")
                else:
                    ax.imshow(frame,interpolation="none")
    for ext in ("png","pdf"):
        fig.savefig(DEST/(name+"."+ext),dpi=360,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    panel(["photo","disk"],"latent_response_with_input")
    panel(["photo"],"photo_shift")
    panel(["disk"],"disk_shift")
