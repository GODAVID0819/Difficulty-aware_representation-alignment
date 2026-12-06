"""Restore training state and saved main-process RNG; data order restarts."""

import torch
import random
import numpy as np


def capture_rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng_state(state):
    # train.py can load the checkpoint with map_location=cuda. RNG setters
    # require CPU ByteTensors even when they restore a CUDA generator.
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def restore_training_checkpoint(module, optimizer, scheduler, checkpoint, strict=True):
    step = int(checkpoint["global_step"])
    if step < 1 or len(checkpoint["optimizer_states"]) != 1:
        raise ValueError("Expected a trained, single-optimizer checkpoint")
    schedulers = checkpoint.get("lr_schedulers", [])
    if scheduler is not None and len(schedulers) != 1:
        raise ValueError("Scheduler continuation state is missing")
    module.load_state_dict(checkpoint["state_dict"], strict=strict)
    optimizer.load_state_dict(checkpoint["optimizer_states"][0])
    if scheduler is not None:
        scheduler.load_state_dict(schedulers[0])
    state = module.state_dict()
    audited = [name for name in state if name.startswith("ema_model.") or name == "selection_calls"]
    for name in audited:
        if not torch.equal(state[name], checkpoint["state_dict"][name]):
            raise RuntimeError(f"Checkpoint state did not restore: {name}")
    counters = [int(v["step"].item() if isinstance(v["step"], torch.Tensor) else v["step"])
                for v in optimizer.state.values() if "step" in v]
    if not counters or min(counters) < 1 or max(counters) != step:
        raise ValueError("Adam optimizer counters do not match global_step")
    if checkpoint.get("rng_state") is not None:
        restore_rng_state(checkpoint["rng_state"])
    return {"global_step": step, "optimizer_step_min": min(counters),
            "optimizer_step_max": max(counters), "optimizer_state_count": len(optimizer.state),
            "scheduler_last_epoch": scheduler.last_epoch if scheduler is not None else None,
            "ema_tensors_verified": sum(name.startswith("ema_model.") for name in audited),
            "selection_calls": int(state["selection_calls"].item()) if "selection_calls" in state else None,
            "global_rng_restored": checkpoint.get("rng_state") is not None,
            "rng_and_dataloader_restored": False}
