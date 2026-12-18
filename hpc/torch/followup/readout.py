"""Linear clean-patch probes. No pooling across train/test images or noise levels."""
import contextlib
import math
import random
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

TIMES = (.25, .50, .75)  # PFT uses clean coefficient t, not noise coefficient t
LAYERS = (4, 8, 12)


def patches(z):
    if z.shape[1:] != (4, 32, 32):
        raise ValueError(f"Unexpected latent {z.shape}")
    return F.unfold(z.float(), 2, stride=2).transpose(1, 2)


def split_indices(labels, excluded, smoke):
    # Two balanced holdouts within ImageNet val. No overlap with FID or model training.
    buckets = [[] for _ in range(1000)]
    for i, label in enumerate(labels):
        if i not in excluded:
            buckets[label].append(i)
    if len(excluded) != 10000 or any(len(b) != 40 for b in buckets):
        raise ValueError("Expected 10 FID and 40 other images per class")
    rng = random.Random(16122026)
    for b in buckets:
        rng.shuffle(b)
    fit = [i for b in buckets for i in b[:4]]
    test = [i for b in buckets for i in b[4:6]]
    rng.shuffle(fit)
    rng.shuffle(test)
    return (fit[:32], test[:16]) if smoke else (fit, test)


class Ridge:
    """Fit a standardized ridge readout from streaming sufficient statistics."""
    def __init__(self):
        self.gram = None
        self.n = 0

    def add(self, x, y):
        # Accumulate FP32 products into FP64 sums. Final centering and solve in FP64.
        xy = torch.cat((x, y), -1).flatten(0, 1).float()
        if self.gram is None:
            self.d = x.size(-1)
            self.gram = xy.new_zeros((xy.size(1), xy.size(1)), dtype=torch.float64)
            self.total = torch.zeros_like(self.gram[0])
        self.gram.add_(xy.T @ xy)
        self.total.add_(xy.sum(0, dtype=torch.float64))
        self.n += len(xy)

    def fit(self, penalty=1e-3):
        d = self.d
        avg = self.total / self.n
        cov = self.gram / self.n - avg.outer(avg)
        std = cov.diagonal()[:d].clamp_min(1e-10).sqrt()
        xx = cov[:d, :d] / std[:, None] / std[None, :]
        xx.diagonal().add_(penalty)
        w = torch.linalg.solve(xx, cov[:d, d:] / std[:, None]) / std[:, None]
        self.w = w.float()
        self.b = (avg[d:] - avg[:d] @ w).float()
        if not torch.isfinite(self.w).all():
            raise ValueError("Nonfinite readout")
        self.gram = None

    def __call__(self, x):
        return x.float() @ self.w + self.b


@contextlib.contextmanager
def capture(model):
    states = {}
    handles = []
    try:
        for layer in LAYERS:
            def hook(_mod, _args, output, key=layer):
                states[key] = output
            handles.append(model.blocks[layer-1].register_forward_hook(hook))
        yield states
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def cache_inputs(vae, dataset, ids, device, seed):
    loader = DataLoader(Subset(dataset, ids), batch_size=16, num_workers=4,
                        generator=torch.Generator().manual_seed(seed))
    result = []
    for j, batch in enumerate(loader):
        torch.manual_seed(seed + j)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            z = vae.encode(batch['image'].to(device)).float()
        eps = torch.randn_like(z)
        result.append((z, eps, batch['label'].to(device)))
    return result


def scores(pred, clean):
    mse = (pred - clean).square().mean((1, 2))
    cosine = F.cosine_similarity(pred, clean, dim=-1).mean(1)
    norm = (pred.norm(dim=-1) - clean.norm(dim=-1)).abs().mean(1)
    return torch.stack([mse, cosine, norm], dim=1)


@torch.no_grad()
def measure(model, name, fit, test, ids):
    model.eval()
    rows = []
    with capture(model) as states:
        for t in TIMES:
            readers = {}
            metrics = {}
            for training, batches in [(True, fit), (False, test)]:
                for z, eps, label in batches:
                    xt = t*z + (1-t)*eps
                    clean, noisy = patches(z), patches(xt)
                    times = z.new_full((len(z), 256), t)
                    states.clear()
                    with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
                        velocity, _ = model(x=xt, t=times, y=label, return_uncertainty=True)
                    features = {'noisy': noisy}
                    for l in LAYERS:
                        h = states[l].float()
                        features[f'h{l}'] = h
                        features[f'noisy+h{l}'] = torch.cat([noisy, h], -1)
                    for key, x in features.items():
                        if training:
                            readers.setdefault(key, Ridge()).add(x, clean)
                        else:
                            metrics.setdefault(key, []).append(scores(readers[key](x), clean))
                    if not training:
                        # v = clean - noise in the local PFT convention.
                        decoded = xt + (1-t)*velocity.float()
                        metrics.setdefault('final_velocity', []).append(scores(patches(decoded), clean))
                if training:
                    for reader in readers.values():
                        reader.fit()
            for key, parts in metrics.items():
                values = torch.cat(parts)
                if len(values) != len(ids) or not torch.isfinite(values).all():
                    raise ValueError("Invalid test metrics")
                for idx, (mse, cosine, norm) in zip(ids, values.tolist()):
                    rows.append(dict(arm=name, clean_t=t, reader=key, image=idx,
                                     mse=mse, cosine=cosine, norm_mae=norm))
    return rows


def summarize(rows, reference):
    from collections import defaultdict
    from statistics import mean, stdev
    cells = defaultdict(dict)
    for r in rows:
        cell = cells[r['arm'], float(r['clean_t']), r['reader']]
        i = int(r['image'])
        if i in cell:
            raise ValueError('Duplicate image')
        cell[i] = tuple(float(r[k]) for k in ('mse', 'cosine', 'norm_mae'))
    result = []
    for (arm, t, key), cell in cells.items():
        ref = cells[reference, t, key]
        base = cells[arm, t, 'noisy']
        if cell.keys() != ref.keys() or cell.keys() != base.keys():
            raise ValueError("Unpaired images")
        delta = [ref[i][0]-cell[i][0] for i in cell]
        margin = 1.96*stdev(delta)/math.sqrt(len(delta))
        mse, cos, norm = map(mean, zip(*cell.values()))
        result.append(dict(arm=arm, clean_t=t, reader=key, images=len(cell), mse=mse,
                           cosine=cos, norm_mae=norm, noisy_minus_reader=mean(x[0] for x in base.values())-mse,
                           reference=reference, ref_minus_arm=mean(delta),
                           lo95=mean(delta)-margin, hi95=mean(delta)+margin))
    return result
