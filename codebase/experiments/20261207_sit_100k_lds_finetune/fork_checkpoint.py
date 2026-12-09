"""Restore the audited 100K vanilla checkpoint in the projector-free SiT."""
import argparse
from pathlib import Path

import torch


def load_fork(path: Path, model: torch.nn.Module, ema: torch.nn.Module,
              optimizer: torch.optim.Optimizer, scale: torch.Tensor, bias: torch.Tensor) -> int:
    """Input: Vanilla checkpoint, online/EMA SiTs, AdamW and external VAE scale/bias.
    Output: Saved AdamW update count. Mutates both models and optimizer.
    Function: Load corresponding named backbone parameters and their Adam moments.
    """
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state["steps"] != 100000 or state["args"].proj_coeff != 0 or state["args"].model != "SiT-XL/2":
        raise ValueError(f"Expected vanilla SiT-XL/2 at step 100000 in {path}")
    for key, network in (("model", model), ("ema", ema)):
        weights = state[key]
        torch.testing.assert_close(weights["bn.running_mean"], bias.flatten().cpu())
        torch.testing.assert_close(weights["bn.running_var"].rsqrt(), scale.flatten().cpu())
        network.load_state_dict({k: v for k, v in weights.items()
                                 if not k.startswith(("projectors.", "bn."))}, strict=True)

    # Source AdamW was built from model.parameters() in registration order.
    opt = state["opt"]
    group, = opt["param_groups"]
    names = [n for n in state["model"] if not n.startswith("bn.")]
    saved_ids = dict(zip(names, group["params"], strict=True))
    backbone_names = [n for n in names if not n.startswith("projectors.")]
    if backbone_names != [n for n, _ in model.named_parameters()]:
        raise ValueError("Vanilla checkpoint and online SiT parameter order differ")
    ids = [saved_ids[n] for n in backbone_names]
    moments = {i: opt["state"][i] for i in ids if i in opt["state"]}
    counters = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            entry = moments[saved_ids[name]]
            if entry["exp_avg"].shape != param.shape or entry["exp_avg_sq"].shape != param.shape:
                raise ValueError(f"AdamW moment shape differs from {name}: expected {param.shape}")
            counters.add(int(entry["step"]))
    if len(counters) != 1:
        raise ValueError(f"Inconsistent trainable parameter update counts in {path}: {counters}")
    optimizer.load_state_dict({"state": moments, "param_groups": [dict(group, params=ids, fused=True, foreach=False)]})
    return counters.pop()
