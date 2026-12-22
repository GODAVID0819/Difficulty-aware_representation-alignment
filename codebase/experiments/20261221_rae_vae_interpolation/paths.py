"""Paired paths in a standardized image latent. Time is the linear noise coefficient."""
import math

import torch


def unit(x):
    norm = torch.linalg.vector_norm(x)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Direction has zero or nonfinite norm")
    return x / norm


def latent_path(a, b, alphas, fraction, generator, include_norm_control):
    """Interpolate two endpoints. Add matched Gaussian controls in both directions."""
    if a.shape != b.shape or a.ndim != 3 or not 0 < fraction < 1:
        raise ValueError("Expected two compatible [C,H,W] endpoints and a fraction in (0,1)")
    if len(alphas) < 2 or alphas[0] != 0 or alphas[-1] != 1 or any(
            x >= y for x, y in zip(alphas, alphas[1:])):
        raise ValueError("Interpolation grid must increase from zero to one")
    delta = b - a
    length = torch.linalg.vector_norm(delta)
    if length <= 0:
        raise ValueError("Identical endpoints")
    # One common direction per pair and seed. Keep it fixed across models using that codec.
    direction = unit(torch.randn(a.shape, generator=generator, device=a.device, dtype=a.dtype))
    entries = []
    for alpha in alphas:
        entries.append(("linear", float(alpha), torch.lerp(a, b, float(alpha))))
    if include_norm_control:
        for alpha in alphas:
            radius = (1 - alpha) * a.norm() + alpha * b.norm()
            middle = torch.lerp(a, b, float(alpha))
            entries.append(("radial_control", float(alpha), unit(middle) * radius))
    for name, source, target, alpha in (("cat", a, b, fraction), ("dog", b, a, 1-fraction)):
        entries.append((name+"_toward", alpha, torch.lerp(source, target, fraction)))
        entries.append((name+"_random", None, source + fraction * length * direction))
    return [(name, alpha) for name, alpha, _ in entries], torch.stack([x for _, _, x in entries])


def generator_for(device, seed, pair_index, stream):
    """Key streams by pair and purpose, independently of batch order or resume state."""
    if any(int(i) != i or i < 0 for i in (seed, pair_index, stream)) or pair_index >= 2**24 or stream >= 2**8:
        raise ValueError("Invalid random stream ID")
    # Mix integer inputs so the low bits also depend on the seed for CPU torch.Generator.
    key = seed * 1000000007 + pair_index * 257 + stream
    return torch.Generator(device=device).manual_seed(key)


def add_noise(clean, t, generator):
    if not 0 < t <= 1:
        raise ValueError("Invalid noise level")
    eps = torch.randn((1, *clean.shape[1:]), generator=generator, device=clean.device, dtype=clean.dtype)
    return (1.0 - t) * clean + t * eps


def reverse_sde(velocity, noisy, start, steps, final_noise, generator):
    """Euler–Maruyama with the linear iREPA drift, one shared Brownian path per batch.

    A batch is a family of counterfactuals for ONE image pair and random seed.
    Only the initial latent differs within it. As in iREPA the last step is drift only.
    """
    if not (0 < final_noise < start <= 1 and steps >= 2):
        raise ValueError("Invalid time interval")
    times = torch.linspace(start, final_noise, steps, dtype=torch.float64).tolist() + [0.]
    x = noisy.double()
    for t, next_t in zip(times, times[1:]):
        ts = torch.full((len(x),), t, device=x.device, dtype=noisy.dtype)
        v = velocity(x.to(noisy.dtype), ts).double()
        if v.shape != x.shape:
            raise ValueError("Velocity shape mismatch")
        # s = ((t-1) v - x) / t. With diffusion coefficient 2t, the drift v - t*s is
        # exactly (2-t) v + x. Integrate from the requested noise level down to zero.
        x = x + (next_t - t) * ((2 - t) * v + x)
        if next_t:
            d_w = torch.randn((1, *x.shape[1:]), device=x.device, generator=generator, dtype=x.dtype)
            x = x + math.sqrt(2 * t * (t - next_t)) * d_w
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite sample")
    return x.to(noisy.dtype)
