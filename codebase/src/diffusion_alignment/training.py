"""One optimizer update on a logical batch of equally sized single-device microbatches."""
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class BatchSize:
    global_batch_size: int
    microbatch_size: int

    def __post_init__(self):
        if self.global_batch_size < 1 or self.microbatch_size < 1:
            raise ValueError("Batch sizes must be positive")
        if self.global_batch_size % self.microbatch_size:
            raise ValueError("global_batch_size must be divisible by microbatch_size")

    @property
    def accumulation_steps(self):
        return self.global_batch_size // self.microbatch_size


def optimizer_update(model: nn.Module, optimizer: torch.optim.Optimizer, batches: Iterator,
                     sizes: BatchSize, loss_fn: Callable[[dict], Tensor], max_grad_norm=1.0):
    """loss_fn returns a mean over one microbatch. Clip and step only after the full batch."""
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for _ in range(sizes.accumulation_steps):
        batch = next(batches)
        if len(batch["image"]) != sizes.microbatch_size:
            raise ValueError("Incomplete microbatch in optimizer update")
        loss = loss_fn(batch) / sizes.accumulation_steps
        loss.backward()
        losses.append(loss.detach())
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return torch.stack(losses).sum()
