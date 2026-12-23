"""Path and response operators. Parameters come from the selected run, not this module."""
import torch
import torch.nn.functional as F


def rms(x):
    return x.float().square().flatten(1).mean(1).sqrt()


def coefficients(alphas, x):
    a = torch.as_tensor(alphas, device=x.device, dtype=x.dtype)
    return a.reshape((-1,) + (1,)*x.ndim)


def interpolate(x, y, alphas, mode):
    """SLERP uses unit directions and the same linear radius as norm control."""
    if x.shape != y.shape:
        raise ValueError("Unmatched shapes")
    a = coefficients(alphas, x)
    lin = torch.lerp(x, y, a)
    if mode == "linear":
        return lin
    rx, ry = x.norm(), y.norm()
    if rx == 0 or ry == 0:
        raise ValueError("Zero endpoint")
    radius = torch.lerp(rx, ry, a)
    if mode == "radial":
        direction = lin
    elif mode == "slerp":
        u, v = x/rx, y/ry
        cos = (u*v).sum().clamp(-1, 1)
        if cos <= -1 + torch.finfo(x.dtype).eps:
            raise ValueError("No unique arc for antipodes")
        if cos >= 1 - torch.finfo(x.dtype).eps:
            direction = torch.lerp(u, v, a)
        else:
            angle = cos.acos()
            direction = ((1-a)*angle).sin()*u + (a*angle).sin()*v
    else:
        raise ValueError(mode)
    norm = direction.flatten(1).norm(dim=1).view_as(a)
    if (norm == 0).any():
        raise ValueError("Degenerate interpolation direction")
    return torch.where(a == 0, x, torch.where(a == 1, y, direction*(radius/norm)))


def translate_pair(image, separation):
    """Pad both sides with the same per-channel mean and translate without wrapping."""
    if separation % 2 or not 0 < separation < image.size(-1):
        raise ValueError("Expected a positive even displacement smaller than the canvas")
    pad = separation//2
    background = image.mean(dim=(-2,-1), keepdim=True)
    canvas = F.pad(image-background, (pad,pad,0,0)) + background
    return torch.stack([canvas[...,separation:], canvas[...,:-separation]])


def square_mask(size, top, left, side, device):
    if min(top, left) < 0 or side <= 0 or max(top, left) + side > size:
        raise ValueError("Mask outside image")
    m = torch.zeros((size,size), dtype=torch.bool, device=device)
    m[top:top+side, left:left+side] = True
    return m


def expand_mask(mask, h, w):
    if h % mask.shape[0] or w % mask.shape[1]:
        raise ValueError("Incompatible token grids")
    return mask.repeat_interleave(h//mask.shape[0],0).repeat_interleave(w//mask.shape[1],1)


def local_edit(x, y, mask, amount):
    return torch.where(expand_mask(mask,*x.shape[-2:]), torch.lerp(x,y,amount), x)


def spill(delta, mask):
    """Report per-element change and energy fractions separately to account for region area."""
    m = expand_mask(mask, *delta.shape[-2:])
    sq = delta.float().square().mean(0)
    inside, outside = sq[m], sq[~m]
    if not min(inside.numel(), outside.numel()):
        raise ValueError("Need both mask and complement")
    return torch.stack([inside.mean().sqrt(), outside.mean().sqrt(),
                        outside.sum()/sq.sum().clamp_min(torch.finfo(sq.dtype).tiny)])


def matched_time(latent_rms, target_snr):
    """Solve ((1-t)*rms/t)^2=target_snr in expectation over unit Gaussian noise."""
    r = torch.as_tensor(latent_rms).double()
    ratio = torch.as_tensor(target_snr, device=r.device, dtype=r.dtype)
    if (r <= 0).any() or (ratio <= 0).any():
        raise ValueError("SNR and amplitude must be positive")
    return r / (r + ratio.sqrt())


def coupled_sde(velocity, z, starts, steps, last, forward_rng, reverse_rng):
    """Allow a different t for each sample. Use the same standard normals by step index.

    For unequal starts the physical step durations differ. This couples random draws,
    not paths in absolute time. As in the original experiment the last step is drift only.
    """
    starts = torch.as_tensor(starts, dtype=torch.float64, device=z.device).expand(len(z))
    if steps < 2 or not 0 < last or ((starts <= last) | (starts >= 1)).any():
        raise ValueError("Invalid times")
    t0 = starts.to(z.dtype)[:,None,None,None]
    shape = (1,*z.shape[1:])
    noise = torch.randn(shape, dtype=z.dtype, device=z.device, generator=forward_rng)
    x = ((1-t0)*z + t0*noise).double()
    grid = torch.linspace(0, 1, steps, device=z.device, dtype=torch.float64)
    times = torch.lerp(starts[None], starts.new_full((1,len(z)),last), grid[:,None])
    times = torch.cat((times,torch.zeros_like(times[:1])),0)
    for i in range(steps):
        t = times[i,:,None,None,None]
        dt = times[i+1,:,None,None,None]-t
        v = velocity(x.to(z.dtype), times[i].to(z.dtype)).double()
        x = x + dt*((2-t)*v + x)
        if i+1 < steps:
            dw = torch.randn(shape, dtype=x.dtype, device=x.device, generator=reverse_rng)
            x = x + (-2*t*dt).sqrt()*dw
    if not x.isfinite().all():
        raise ValueError("Invalid trajectory")
    return x.to(z.dtype)


def layer_stats(tokens, alphas, reference, far):
    """Whole-path scores from a single forward call, independent of projector dimensions.

    DINO correspondence is centered kernel alignment (CKA) over spatial tokens,
    not a cosine between an untrained projector output and the DINO embeddings.
    """
    x = tokens.float()
    a = coefficients(alphas, x[0])
    dev = (x-torch.lerp(x[0],x[-1],a)).flatten(1).norm(dim=1)
    denom = (x[-1]-x[0]).norm()
    if denom <= 0:
        raise ValueError("Coincident endpoints")
    def gram(u):
        return torch.bmm(u,u.transpose(1,2))
    def centered(u):
        u = u.float()
        return gram(u-u.mean(dim=1,keepdim=True)).flatten(1)
    grid = int(x.size(1)**.5)
    if grid**2 != x.size(1) or x.shape[:2] != reference.shape[:2]:
        raise ValueError("Expected matching spatial grids")
    i = torch.arange(x.size(1),device=x.device)
    d = (i[:,None]//grid-i[None,:]//grid).abs() + (i[:,None]%grid-i[None,:]%grid).abs()
    cos = gram(F.normalize(x,dim=-1))
    lds = cos[:,d==1].mean(1) - cos[:,d>=far].mean(1)
    flat = F.normalize(x.flatten(1),dim=1)
    return torch.stack([dev/denom,lds,F.cosine_similarity(centered(x),centered(reference)),
                        flat@flat[0],flat@flat[-1]],dim=1)

