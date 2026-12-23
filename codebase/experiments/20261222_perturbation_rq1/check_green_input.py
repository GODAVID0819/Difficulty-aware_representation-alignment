"""Compare both models against the same reference RGB image in the completed RQ1 run."""
import json
import numpy as np
from PIL import Image
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
import book
from edits import scenes
from utils import center_crop_arr

def dist(a,b):
    return float(np.sqrt(np.mean((a-b)**2,dtype=np.float64)))

c=book.config()
assert c['sig']==json.loads((book.ROOT/'results/coverage.json').read_text())['signature']
dest=book.ROOT/'results/visuals'
font=FontProperties(fname=book.ROOT.parent/'20261222_interpolation_mechanisms/cache/triplet-cjk.ttf')
res=[]
outputs={}
for i,label in enumerate(c['classes']):
    with Image.open(book.source(label)) as im:
        src=center_crop_arr(np.asarray(im.convert('RGB')),256)
    rgb,_=scenes(c,torch.from_numpy(src.copy()).permute(2,0,1).float()/255,'photo',i)
    x,_,xt=rgb.permute(0,2,3,1).numpy()
    for seed in c['seeds']:
        rows=[[x],[xt]]
        for model in ['vanilla','rae']:
            job=(model,'photo',i,seed,0.55)
            recorded=book.read(c,job)
            assert recorded
            with Image.open(book.path(c,job).with_suffix('.png')) as frame:
                panels=np.array(frame).reshape(5,256,11,256,3).transpose(0,2,1,3,4)
            for stage,row in [('direct',0),('final',3)]:
                a,b=panels[row,[0,book.NAMES.index('color_true')]].astype('float32')/255.
                rows[0].append(a)
                rows[1].append(b)
                logged=next(r for r in recorded if r['edit']=='color_true' and r['stage']==stage and r['schedule'] in ['fixed','none'])
                assert abs(dist(a,b)-logged['rgb_rmse'])<0.0005
                res.append(dict(image=label,seed=seed,stage=stage,model=model,source_sha256=c['images'][str(label)],
                    tint_to_source=dist(xt,x),edited_output_to_source=dist(b,x),
                    edited_output_to_tint=dist(b,xt),baseline_output_to_source=dist(a,x),
                    edited_output_to_baseline=dist(b,a),projection=logged['rgb_projection']))
        if seed==0:
            outputs[label]=rows
book.csv_file(dest/'green_distances.csv',res)
for model in ['vanilla','rae']:
    for stage in ('direct','final'):
        rows=[r for r in res if r['stage']==stage and r['model']==model]
        assert len(rows)==16
        print(model,stage, {k:round(float(np.mean([r[k] for r in rows])),5) for k in list(rows[0])[5:]})
        print('closer to raw source than green input was',sum(r['edited_output_to_source']<r['tint_to_source'] for r in rows))
        print('closer to raw source than to green image',sum(r['edited_output_to_source']<r['edited_output_to_tint'] for r in rows))

filename=dest/'same_input_green.pdf'
with PdfPages(filename.with_suffix('.tmp')) as pdf:
    for label in [207]+[i for i in c['classes'] if i!=207]:
        shown=outputs[label]
        fig,ax=plt.subplots(2,5,figsize=(13.7,6.28),dpi=100)
        fig.subplots_adjust(left=.079,right=.991,top=.882,bottom=.099,wspace=.047,hspace=.046)
        for j in range(5):
            for k in range(2):
                ax[k,j].imshow(shown[k][j],interpolation='none')
                ax[k,j].axis('off')
            ax[0,j].set_title(['共同输入','VAE 直接编解码','VAE 去噪后','RAE 直接编解码','RAE 去噪后'][j],
                              fontproperties=font,fontsize=15,pad=15,color=['#173440','#165991','#165991','#A73F1A','#A73F1A'][j])
        for k in range(2):
            ax[k,0].text(-.21,.5,['原图','加绿后'][k],ha='center',va='center',fontproperties=font,
                         fontsize=15,color=['#173440','#006951'][k],transform=ax[k,0].transAxes)
        fig.text(.53,.042,f'底图 {c["classes"].index(label)+1}   /   绿色混合比例 15%   /   t = 0.55   /   空类别，250 步 SDE   /   种子 0，同一模型上下两行共用噪声',
                 fontproperties=font,fontsize=11,ha='center',color='#476273')
        if label==207:
            fig.savefig(dest/'green_input_vs_output.png',dpi=135)
        pdf.savefig(fig)
        plt.close(fig)
filename.with_suffix('.tmp').replace(filename)
