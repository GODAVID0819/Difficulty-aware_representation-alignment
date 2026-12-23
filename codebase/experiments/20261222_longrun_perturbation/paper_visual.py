"""Report-sized visual comparisons from the verified experiment records."""
import math
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from report_figure import C, INK, TEXT, PALETTE, IDX, TIME, SEED, MODELS, examples
from visual_figure import GROUPS, CMAP, DEST
from panels import native, panels, book

COLOR="color_true"
ORDER=range(len(C["classes"]))
GALLERY=DEST/"gallery"
GALLERY.mkdir(exist_ok=True)


class Sheet:
    """Layout in PDF points with the origin at the upper left."""
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.fig=plt.figure(figsize=(w/72,h/72),dpi=150,facecolor="white")

    def text(self,x,y,s,sz=7.5,col=TEXT,bold=False):
        self.fig.text(x/self.w,1-y/self.h,s,fontsize=sz,color=col,weight="bold" if bold else "normal",
                      ha="center",va="center",linespacing=1.06)

    def line(self,left,right,y):
        self.fig.add_artist(Line2D([left/self.w,right/self.w],[1-y/self.h]*2,
                                  color="#C0CCD4",transform=self.fig.transFigure,lw=.62))

    def image(self,x,y,d,img):
        ax=self.fig.add_axes([x/self.w,1-(y+d)/self.h,d/self.w,d/self.h])
        ax.set_axis_off()
        if img.ndim==2:
            ax.imshow(img,cmap=CMAP,vmin=0,vmax=.15,interpolation="none")
        else:
            ax.imshow(img,interpolation="none")

    def save(self,path,title,seed):
        info=(f"Seed {seed}. Baseline SNR {((1-TIME)/TIME)**2:.3f}. "
              "Denoised baseline uses the original input, encoding, noise, 250 SDE steps and decoding. "
              "Decode only uses encoding and decoding without diffusion.")
        for ext in ("png","pdf"):
            self.fig.savefig(path.with_suffix("."+ext),dpi=432,
                       metadata={"Title":title,("Subject" if ext=="pdf" else "Description"):info})
        plt.close(self.fig)
        print("Rendered",path.name,flush=True)


def color_case(idx,seed):
    # The disk's center, radius and background are identical across the two inputs.
    rgb=native(idx,"disk")[[0,2]]
    mask=np.any(rgb[0]!=rgb[1],axis=2)
    assert mask.sum()==3209
    assert np.allclose(rgb[0][mask],[.95,.05,.05])
    assert np.allclose(rgb[1][mask],[.05,.95,.05])
    inputs=np.rint(rgb*255).astype(np.uint8)
    out=[]
    for model in MODELS:
        grid,stats=panels(model,"disk",idx,seed,TIME)
        pre=stats["final","base_snr","base"]
        post=stats["final","base_snr",COLOR]
        assert pre["actual_t"]==post["actual_t"]
        assert math.isclose(pre["snr"],((1-TIME)/TIME)**2,rel_tol=1e-5)
        cols=[book.NAMES.index(e) for e in ("base",COLOR)]
        direct=grid[0,cols]
        final=grid[4,cols]
        diff=(final[1].astype(float)-final[0])/255.
        assert abs(np.sqrt(np.mean(diff**2))-post["rgb_rmse"])<1/255
        out.append((direct,final))
    return inputs,out


def shift_figure():
    s=Sheet(396,123)
    for j,scene in enumerate(["photo","disk"]):
        x=1+j*201
        heading,in_label,headers=GROUPS[scene]
        if scene=="photo":
            in_label="Input photo"
        else:
            headers=(*headers[:2],"Background\nchange")
        s.text(x+96.5,6.2,heading,8.7,INK,True)
        s.line(x,x+193,14)
        inputs=native(IDX,scene)
        s.text(x+22,44,in_label,6.6,TEXT,True)
        s.image(x,51,44,inputs[0])
        for i,name in enumerate(headers):
            s.text(x+87+i*42.5,26,name,6.9,INK)
        for k,model in enumerate(MODELS):
            y=37+k*42.5
            s.text(x+55,y+20.5,["VAE","RAE"][k],7.5,PALETTE[k],True)
            for i,im in enumerate(examples(model,scene)):
                s.image(x+66.5+i*42.5,y,41,im)
    s.save(DEST/"paper_perturbations","Image shift, random latent step and disk shift",SEED)


def disk_color_figure():
    s=Sheet(396,172)
    inputs,out=color_case(IDX,SEED)
    s.text(198,7,"Changing the disk color in place",9.2,INK,True)
    xs=[35,110,181,256,327]
    for x1,x2,name,col in [(35,103,"Input",INK),(110,249,"VAE",PALETTE[0]),(256,395,"RAE",PALETTE[1])]:
        s.text((x1+x2)/2,22,name,8.3,col,True)
        s.line(x1,x2,28.5)
    for i,name in enumerate(["Shared","Decode only","Denoised","Decode only","Denoised"]):
        s.text(xs[i]+34,36.5,name,7.6)
    for r,lab in enumerate(["Red","Green"]):
        y=44+64*r
        s.text(16,y+31,lab,8,INK,True)
        for i,im in enumerate([inputs[r],out[0][0][r],out[0][1][r],out[1][0][r],out[1][1][r]]):
            s.image(xs[i]+3,y,62,im)
    s.save(DEST/"paper_disk_color","Changing the disk color in place",SEED)


def color_gallery(seed):
    s=Sheet(396,548)
    headers=["Disk inputs","VAE after denoising","RAE after denoising"]
    for g,name in enumerate(headers):
        x=1+133*g
        s.text(x+64,6,name,8.4,([INK,*PALETTE])[g],True)
        s.line(x,x+128,14)
        for i,l in enumerate(["Red disk","Green disk"]):
            s.text(x+31.5+65*i,22.5,l,7.6)
    for j,idx in enumerate(ORDER):
        inputs,out=color_case(idx,seed)
        for group,images in enumerate([inputs,out[0][1],out[1][1]]):
            for i,im in enumerate(images):
                s.image(1+133*group+65*i,30+64.5*j,63,im)
    s.save(GALLERY/f"disk_color_seed{seed}","Red and green disks at the same position",seed)


if __name__=="__main__":
    shift_figure()
    disk_color_figure()
    for seed in C["seeds"]:
        color_gallery(seed)
