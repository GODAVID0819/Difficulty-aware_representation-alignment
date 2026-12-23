"""Three readouts of the same paired response under shared SDE innovations."""
import gc
import io
import sys
import time
import torch
from PIL import Image
import book
from adapters import VAE, rae_codec, rae_dit, ready, sit_model
from edits import scenes, make_edits
from paths import generator_for
from study import load_pair
sys.path.append(str(book.ROOT.parent/"20261222_interpolation_mechanisms"))
from geometry import coupled_sde, rms


def measure(rgb, roi, clean, z, images, stage, schedule, start):
    def dot(a,b):
        return (a*b).flatten(1).sum(1)
    target = (torch.arange(len(clean),device=z.device) >= 6).long()+1
    dx = images - images[0]
    dz = z - z[0]
    ref = rgb[target] - rgb[0]
    true = clean[1+(target-1)*5] - clean[0]
    size = rms(clean-clean[0])
    radius = rms(clean)
    metrics = dict(rgb_projection=dot(dx,ref)/dot(ref,ref),
                   latent_projection=dot(dz,true)/dot(true,true),
                   rgb_rmse=rms(dx), relative_error=rms(dx-ref)/rms(ref),
                   latent_gain=rms(dz)/size.clamp_min(1e-12), edit_rms=size,
                   input_rms=radius, relative_edit=size/radius[0])
    if roi is not None:
        outside = dx[:,:,~roi]
        metrics["outside_rmse"] = rms(outside)
        strength = (images[:,0]-images[:,1:].amax(1)).clamp_min(0)
        mass = strength.sum((1,2))
        center = (strength.sum(1)*torch.arange(256,device=z.device)).sum(1)/mass.clamp_min(1e-8)
        metrics["red_dx"] = center-center[0]
        metrics["red_mass"] = mass
    if start:
        metrics["snr"] = (radius * ((1-start)/start))**2
    vals = torch.stack(list(metrics.values()),dim=1).tolist()
    rows = []
    for i,edit in enumerate(book.NAMES):
        row = dict(stage=stage,schedule=schedule,edit=edit,actual_t=start,
                   outside_rmse=None,red_dx=None,red_mass=None,snr=None)
        row.update(zip(metrics,vals[i]))
        if not i:
            for key in ("rgb_projection","latent_projection","relative_error","latent_gain"):
                row[key] = None
        if row["red_mass"] is not None and min(row["red_mass"],rows[0]["red_mass"] if i else row["red_mass"])<1.:
            row["red_dx"] = None
        rows.append(row)
    return rows


@torch.no_grad()
def probe(c, net, codec, rgb, roi, idx, s, t):
    dev = rgb.device
    clean = make_edits(codec.encode(rgb).float(),idx,s,roi)
    # Baseline SNR at unit latent RMS. Never change t within a contrast.
    radius = clean[0].square().mean().sqrt().item()
    adjusted = radius/(radius+(1-t)/t)
    starts = [t,adjusted]
    first = []
    def velocity(x, u):
        label = torch.full_like(u,c["null_label"],dtype=torch.long)
        out = net(x,u,label)
        v = out if torch.is_tensor(out) else out[0]
        if not first:
            first.append(x-u[:,None,None,None]*v)
        return v
    n = len(clean)
    final = coupled_sde(velocity,clean.repeat(2,1,1,1),
                        torch.tensor(starts,device=dev,dtype=torch.float64).repeat_interleave(n),
                        c["steps"],c["final_noise"],generator_for(dev,s,idx,1),generator_for(dev,s,idx,2))
    rows,grid = [],[]
    for stage,states in zip(book.STAGES,([clean],first[0].split(n),final.split(n))):
        for i,z in enumerate(states):
            images = codec.decode(z).float().clamp(0,1)
            direct = stage=="direct"
            schedule = "none" if direct else ("fixed","base_snr")[i]
            rows.extend(measure(rgb,roi,clean,z,images,stage,schedule,0. if direct else starts[i]))
            grid.append(images)
    panel = torch.stack(grid).permute(0,3,1,4,2).reshape(-1,256*n,3)
    buf = io.BytesIO()
    Image.fromarray(panel.mul(255).round().byte().cpu().numpy()).save(buf,format="PNG",compress_level=2)
    return rows,buf.getvalue()


@torch.no_grad()
def run_model(c,m,net,codec,device):
    for j in book.tasks(c,[m]):
        if book.read(c,j) is not None:
            continue
        _,scene,idx,s,t = j
        tic = time.monotonic()
        key = c["classes"][idx]
        photo,digest = load_pair([key],device)
        assert digest==[c["images"][str(key)]]
        rgb,roi = scenes(c,photo[0],scene,idx)
        rows,png = probe(c,net,codec,rgb,roi,idx,s,t)
        book.store(c,j,rows,png)
        assert book.read(c,j) is not None
        print("saved",j,round(time.monotonic()-tic,2),"seconds",flush=True)


if __name__=="__main__":
    c = book.config()
    torch.backends.cuda.matmul.allow_tf32 = c["tf32"]
    torch.backends.cudnn.allow_tf32 = c["tf32"]
    device = torch.device("cuda")
    print(c["sig"],flush=True)
    for m in c["models"]:
        if all(book.read(c,j) for j in book.tasks(c,[m])):
            continue
        codec = ready(rae_codec() if m=="rae" else VAE(),device)
        model = ready(rae_dit() if m=="rae" else sit_model(m),device)
        run_model(c,m,model,codec,device)
        del codec,model
        gc.collect()
        torch.cuda.empty_cache()

