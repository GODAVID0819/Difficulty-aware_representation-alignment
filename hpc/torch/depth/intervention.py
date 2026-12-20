"""Seven PFT-B arms in one allocation. Every arm gets the same realized inputs."""
from copy import deepcopy
import os
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from readout import patches

DEPTHS = {'vanilla': None, **{f'{teacher}_{layer}': layer
                             for teacher in ('dino', 'mlp') for layer in (4, 8, 12)}}
ARMS = tuple(DEPTHS)
WEIGHTS = {name: .5 if depth else 0. for name,depth in DEPTHS.items()}


def make_model(prototype, name, device):
    model = deepcopy(prototype)
    if DEPTHS[name] is not None:
        model.encoder_depth = DEPTHS[name]
    return model.to(device).train()


@torch.no_grad()
def targets(teacher, mlp, images, z):
    dino = teacher(images).float()
    with torch.autocast(z.device.type, enabled=False):
        latent = mlp(patches(z))
    bank = {'vanilla': None, 'dino': dino, 'mlp': latent}
    return {arm: bank[arm.split('_')[0]] for arm in ARMS}


class FixedOrder(Dataset):
    def __init__(self, dataset, seed, start, end):
        self.dataset = dataset
        self.seed = seed
        self.indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[start:end]
        if len(self.indices) != end-start:
            raise ValueError("Schedule exceeds one ImageNet epoch")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        # The repository's random horizontal augmentation draws from worker CPU torch.
        torch.random.default_generator.manual_seed(self.seed + 5000000 + i)
        return self.dataset[i]


def gradients(mse, align, trace, depth):
    # Also measure at block 4 for a common point of comparison across depths.
    layers = sorted({4, depth})
    tensors = [trace[layer] for layer in layers]
    grad_mse = torch.autograd.grad(mse, tensors, retain_graph=True)
    grad_aux = torch.autograd.grad(align, tensors, retain_graph=True)
    result = {}
    for layer, a, b in zip(layers, grad_mse, grad_aux):
        a, b = a.float().flatten(), b.float().flatten()
        na, nb = a.norm(), b.norm()
        fields = dict(mse_grad=float(na), align_grad=float(nb),
                      cosine=float(a.dot(b)/(na*nb)) if na > 0 and nb > 0 else None)
        if layer == depth:
            result.update(fields)
        if layer == 4:
            result.update({'b4_'+k:v for k,v in fields.items()})
    return result


def backward(model, inputs, target, diagnose, weight):
    from patch_flow.diagonal_gaussian import DiagonalGaussian
    from patch_flow.repa import repa_loss
    xt, ut, t, labels = inputs
    trace, hooks = {}, []
    if diagnose and target is not None:
        for layer in sorted({4, model.encoder_depth}):
            def capture(m, args, output, key=layer):
                trace[key] = output
            hooks.append(model.blocks[layer-1].register_forward_hook(capture))
    try:
        with torch.autocast(xt.device.type, dtype=torch.bfloat16, enabled=xt.is_cuda):
            result = model(x=xt, t=t, y=labels, return_uncertainty=True, return_z=target is not None)
            velocity, logvar = result[:2]
            mse = (velocity-ut).square().mean()
            sigma = DiagonalGaussian(mean=velocity.detach(), std=(.5*logvar).exp()).nll(ut).mean()
            align = repa_loss(result[2], target) if target is not None else mse.new_zeros(())
            loss = mse + .01*sigma + weight*align
        grad = gradients(mse, weight*align, trace, model.encoder_depth) if trace else {}
        (loss/4).backward()
        return torch.stack([mse.detach(), sigma.detach(), align.detach()]).float(), grad
    finally:
        for hook in hooks:
            hook.remove()


def save(path, step, arms, mlp, history):
    payload = {key: [item.state_dict() for item in values] for key, values in arms.items()}
    tmp = path.with_suffix('.tmp')
    torch.save(dict(step=step, depths=DEPTHS, arms=payload, target=mlp.state_dict(), history=history), tmp)
    os.replace(tmp, path)


def train(cfg, dataset, vae, out, seed, steps, device, write_csv):
    from jutils import instantiate_from_config
    from patch_flow.trainer import update_ema
    from patch_flow.repa import DinoV2Teacher
    torch.manual_seed(seed)
    prototype = instantiate_from_config(cfg.model)
    flow = instantiate_from_config(cfg.trainer.params.flow)
    teacher = DinoV2Teacher().eval().requires_grad_(False).to(device)
    torch.manual_seed(seed + 2000000)
    mlp = nn.Sequential(nn.Linear(16, 1024, bias=False), nn.GELU(),
                        nn.Linear(1024, 768, bias=False)).eval().requires_grad_(False).to(device)
    arms = {}
    for name in ARMS:
        model = make_model(prototype, name, device)
        ema = deepcopy(model).requires_grad_(False).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.)
        arms[name] = (model, ema, opt)
    path = out / 'training.pt'
    start, history = 0, []
    if path.exists():
        ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        start, history = ck['step'], ck['history']
        mlp.load_state_dict(ck['target'])
        if not 0 <= start <= steps or tuple(ck['arms']) != ARMS or ck['depths'] != DEPTHS:
            raise ValueError("Invalid checkpoint")
        for name, values in arms.items():
            for item, state in zip(values, ck['arms'][name], strict=True):
                item.load_state_dict(state)
        del ck
        print('Restored all seven arms at update', start)
    if start < steps:
        schedule = FixedOrder(dataset, seed, start*64, steps*64)
        loader = iter(DataLoader(schedule, batch_size=16, num_workers=4, pin_memory=True,
                                 generator=torch.Generator().manual_seed(seed)))
        tic = time.monotonic()
        for step in range(start+1, steps+1):
            lr = 1e-4 * min(1., (step-1)/1000.)
            log = step in (1, 2, 10) or step % 100 == 0 or step == steps
            totals = torch.zeros((len(ARMS), 3), device=device)
            diagnostics = {}
            for model, _, opt in arms.values():
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]['lr'] = lr
            for micro in range(4):
                key = 4*(step-1)+micro
                batch = next(loader)
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                torch.manual_seed(seed + 100000 + key)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                    z = vae.encode(images)
                    xt, ut, times = flow.get_interpolants(x1=z)
                    target = targets(teacher, mlp, images, z)
                for j, (name, (model, _, _)) in enumerate(arms.items()):
                    torch.manual_seed(seed + 600000 + key)
                    values, diag = backward(model, (xt, ut, times, labels), target[name], log and micro == 0, WEIGHTS[name])
                    totals[j] += values/4
                    if micro == 0:
                        diagnostics[name] = diag
            for model, ema, opt in arms.values():
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                update_ema(ema, model, decay=.9999)
            if log:
                for name, (mse, sigma, align) in zip(ARMS, totals.tolist()):
                    row = dict(step=step, arm=name, layer=DEPTHS[name], weight=WEIGHTS[name], lr=lr, mse=mse, sigma=sigma, neg_cos=align,
                               mse_grad=None, align_grad=None, cosine=None,
                               b4_mse_grad=None, b4_align_grad=None, b4_cosine=None)
                    row.update(diagnostics[name])
                    history.append(row)
                print(f'update {step}/{steps}  elapsed {time.monotonic()-tic:.1f}s  MSE', totals[:,0].tolist())
                write_csv(out/'training.csv', history)
            if step % 500 == 0 or step == steps or step == 10:
                save(path, step, arms, mlp, history)
    write_csv(out/'training.csv', history)
    return {name: values[1] for name, values in arms.items()}, flow


@torch.no_grad()
def evaluate_fid(model, vae, flow, dataset, indices, num_steps, preview, device):
    from patch_flow.metrics import ImageMetricTracker
    from torchvision.utils import save_image
    from torch.utils.data import Subset
    metric = ImageMetricTracker().eval().to(device)
    loader = DataLoader(Subset(dataset, indices), batch_size=32, num_workers=4,
                        generator=torch.Generator().manual_seed(2025))
    for i, batch in enumerate(loader):
        x = batch['image'].to(device)
        y = batch['label'].to(device)
        noise = torch.randn(len(x),4,32,32,generator=torch.Generator().manual_seed(i)).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
            fake = vae.decode(flow.generate(model=model, x=noise, y=y, num_steps=num_steps, progress=False))
        if not torch.isfinite(fake).all():
            raise ValueError("Nonfinite generated samples")
        metric(x, fake)
        if not i:
            save_image(((fake.float()+1)/2).clamp(0,1), preview, nrow=8)
    values = metric.aggregate()
    if values['n_metric_samples'] != len(indices):
        raise ValueError('Incomplete FID cohort')
    return float(values[f'fid-{len(indices)}'])
