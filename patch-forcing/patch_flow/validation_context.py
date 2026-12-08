"""Matched current/EMA validation without advancing the training RNG."""

from contextlib import contextmanager
from types import MethodType

import torch


def attach_standalone_logging(module, get_writer):
    """Route both Lightning epoch-end hooks through a standalone evaluator.

    Lightning's default print/log access self.trainer, which is absent here.
    Resolve the writer on every call so current/EMA prefixes remain distinct.
    """
    def log(self, name, value, **kwargs):
        if isinstance(value, torch.Tensor):
            value = value.item()
        get_writer().add_scalar(name, value, self.global_step)

    def echo(self, *args, **kwargs):
        print(*args, **kwargs)

    module.log = MethodType(log, module)
    module.print = MethodType(echo, module)


class PrefixedWriter:
    def __init__(self, writer, prefix):
        self.writer = writer
        self.prefix = prefix

    def add_scalar(self, tag, *args, **kwargs):
        return self.writer.add_scalar(self.prefix + tag, *args, **kwargs)

    def add_image(self, tag, *args, **kwargs):
        return self.writer.add_image(self.prefix + tag, *args, **kwargs)

    def add_images(self, tag, *args, **kwargs):
        return self.writer.add_images(self.prefix + tag, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.writer, name)


@contextmanager
def validation_weights(module, *, current, device, seed=2025):
    """Use identical stochastic VAE latents/interpolants for both weight sets."""
    original_ema = module.ema_model
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if current:
            module.ema_model = None
        try:
            yield
        finally:
            module.ema_model = original_ema
