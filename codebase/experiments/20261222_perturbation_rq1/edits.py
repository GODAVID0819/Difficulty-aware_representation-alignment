"""Construct paired RGB interventions and energy-controlled latent directions."""
import torch
import torch.nn.functional as F
from paths import generator_for


def scenes(c, img, scene, idx):
    step = c["shift_px"]
    green = img.new_tensor([0.05, 0.95, 0.05])[:,None,None]
    if scene == "photo":
        moved = img.mean((1,2), keepdim=True).expand_as(img).clone()
        moved[:,:,step:] = img[:,:,:-step]
        return torch.stack([img, moved, img.lerp(green, c["tint"])]), None
    assert scene == "disk"
    gray = img.mean(0, keepdim=True).expand_as(img) * 0.6 + 0.2
    y,x = torch.meshgrid(*(torch.arange(256, device=img.device) for _ in range(2)), indexing="ij")
    cx,cy = 96 + 16*(idx%4), 96 + 64*((idx//4)%2)
    a,b = [((x-k)**2 + (y-cy)**2 <= c["radius_px"]**2) for k in (cx,cx+step)]
    red = img.new_tensor([0.95, 0.05, 0.05])[:,None,None]
    rgb = torch.stack([torch.where(a,red,gray), torch.where(b,red,gray), torch.where(a,green,gray)])
    return rgb, a|b


def match(x, d, candidate):
    """Match dot product with base and norm, without copying the true tangent."""
    u = x / x.norm().clamp_min(1e-12)
    parallel = u * (u*d).sum()
    tangent = candidate - u * (u*candidate).sum()
    return parallel + tangent * ((d - parallel).norm() / tangent.norm().clamp_min(1e-12))


def make_edits(z, idx, s, roi):
    # A SiT patch spans 2x2 VAE sites or 1x1 RAE sites.
    scale = z.shape[-1] // 16
    tokens = F.pixel_unshuffle(z, scale).flatten(2)
    x = tokens[0]
    d = tokens[1:] - x
    inside = (torch.ones(256,device=z.device,dtype=torch.bool) if roi is None else
              F.max_pool2d(roi.float()[None],16,16).flatten().bool())
    shuffle = generator_for(z.device,s,idx,30)
    rand = generator_for(z.device,s,idx,31)
    controls = torch.zeros((2,4,*x.shape), device=z.device, dtype=z.dtype)
    for mask in (inside, ~inside):
        ids = mask.nonzero().flatten()
        if not len(ids):
            continue
        perm = ids[torch.randperm(len(ids), generator=shuffle, device=z.device)]
        for k in range(2):
            ref = d[k][:,ids]
            p = d[k][:,perm]
            r = torch.randn(ref.shape, generator=rand, device=z.device, dtype=z.dtype)
            r = r * (ref.norm() / r.norm().clamp_min(1e-12))
            controls[k][:,:,ids] = torch.stack([p,r,match(x[:,ids],ref,p),match(x[:,ids],ref,r)])
    all_d = torch.cat([d[:,None],controls],dim=1).flatten(0,1)
    out = torch.cat([x[None], x+all_d]).reshape(11,-1,16,16)
    return F.pixel_shuffle(out,scale)

