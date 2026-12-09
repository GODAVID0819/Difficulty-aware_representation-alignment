"""Patch Forcing training with uniform clean-image representation alignment."""

import torch

from jutils import exists, freeze

from patch_flow.diagonal_gaussian import DiagonalGaussian
from patch_flow.repa import patch_weights, repa_loss
from patch_flow.trainer import LatentPatchForcingTrainer, instantiate_if_needed


class REPAPatchForcingTrainer(LatentPatchForcingTrainer):
    weighting = staticmethod(patch_weights)

    def __init__(self, *args, teacher, repa_weight: float = 0.5, patch_policy="uniform", **kwargs):
        super().__init__(*args, **kwargs)
        if repa_weight < 0:
            raise ValueError("repa_weight must be nonnegative")
        self.teacher = instantiate_if_needed(teacher)
        freeze(self.teacher)
        self.teacher.eval()
        self.repa_weight = repa_weight
        self.patch_policy = patch_policy
        if not hasattr(self.model, "projector"):
            raise ValueError("REPA training requires a model with a projector")

    def forward(self, batch):
        images = batch["image"]
        latent = batch.get("latent")
        if not exists(latent):
            latent = self.encode(images)
        label = batch.get("label")

        xt, ut, t = self.flow.get_interpolants(x1=latent)
        vt, logvar_theta, projected = self.model(
            x=xt, t=t, y=label, return_uncertainty=True, return_z=True
        )

        flow_loss = (vt - ut).square().mean()
        sigma_theta = torch.exp(0.5 * logvar_theta)
        sigma_loss = DiagonalGaussian(mean=vt.detach(), std=sigma_theta).nll(ut).mean()
        targets = self.teacher(images)
        weights = self.weighting(logvar_theta, t, self.flow.patch_size, self.patch_policy)
        alignment_loss = repa_loss(projected, targets, weights)

        loss = flow_loss + self.uncertainty_weight * sigma_loss + self.repa_weight * alignment_loss
        loss_dict = {
            "flow_loss": flow_loss,
            "sigma_loss": sigma_loss,
            "repa_loss": alignment_loss,
        }
        return loss, loss_dict
