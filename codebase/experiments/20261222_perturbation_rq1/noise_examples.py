"""Inspect the original, untinted RQ1 dog at all saved noise levels."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
import numpy as np
import book

c=book.config()
assert c["sig"]==json.loads((book.ROOT/"results/coverage.json").read_text())["signature"]
font=FontProperties(fname=book.ROOT.parent/'20261222_interpolation_mechanisms/cache/triplet-cjk.ttf')
idx=c['classes'].index(207)
fig,axs=plt.subplots(3,5,figsize=(13,8.1))
fig.subplots_adjust(left=.125,right=.988,top=.895,bottom=.078,hspace=.045,wspace=.05)
for k,(model,s,name,color) in enumerate([('vanilla',0,'VAE + SiT','#155797'),('vanilla',1,'VAE + SiT','#155797'),('rae',0,'RAE + DiT','#b5461a')]):
    panels=[]
    for t in c['noise']:
        j=(model,'photo',idx,s,t)
        rows=book.read(c,j)
        assert rows
        with Image.open(book.path(c,j).with_suffix('.png')) as im:
            grid=np.array(im)[:,:256,:].copy().reshape(5,256,256,3)
        if t==.25:
            panels.append(grid[0])
        panels.append(grid[3])
        if t==.55:
            matched=grid[4]
            print(model,s,[(r['schedule'],r['actual_t'],r['snr']) for r in rows if r['edit']=='base' and r['stage']=='final'])
    panels.append(matched)
    for a,p in zip(axs[k],panels):
        a.imshow(p,interpolation='none')
        a.set_axis_off()
    axs[k,0].text(-.36,.54,name,color=color,ha='center',va='center',weight='bold',fontsize=12,transform=axs[k,0].transAxes)
    axs[k,0].text(-.36,.39,'种子 '+str(s),fontproperties=font,color='#405565',ha='center',va='center',fontsize=12,transform=axs[k,0].transAxes)
for a,v in zip(axs[0],['直接编解码','t = 0.25','t = 0.55','t = 0.75','匹配信噪比']):
    a.set_title(v,fontproperties=font,color='#173440',fontsize=15,pad=11)
fig.text(.55,.033,'同一张金毛原图，未加绿。末列统一起始信噪比为 0.669，VAE 用 t = 0.514，RAE 用 t = 0.587。',fontproperties=font,ha='center',color='#405565',fontsize=12)
fig.savefig(book.ROOT/'results/visuals/dog_noise.png',dpi=115)
