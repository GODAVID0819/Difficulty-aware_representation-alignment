"""Patch Forcing training with uniform clean-image representation alignment."""

import torch
import torch.nn.functional as F

from jutils import exists, freeze

from patch_flow.diagonal_gaussian import DiagonalGaussian
from patch_flow.repa import repa_loss, select_patch_mask
from patch_flow.trainer import LatentPatchForcingTrainer, instantiate_if_needed


class REPAPatchForcingTrainer(LatentPatchForcingTrainer):
    def __init__(self, *args, teacher, repa_weight: float = 0.5,
                 selection_mode="uniform", selection_fraction=0.25,
                 selection_warmup_steps=1000, selection_seed=2025,
                 repa_normalization="selected", uniform_share=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if repa_weight < 0:
            raise ValueError("repa_weight must be nonnegative")
        self.teacher = instantiate_if_needed(teacher)
        freeze(self.teacher)
        self.teacher.eval()
        self.repa_weight = repa_weight
        if repa_normalization not in {"selected", "all"}:
            raise ValueError("Invalid repa_normalization")
        self.repa_normalization = repa_normalization
        self.uniform_share = uniform_share
        if selection_mode not in {"uniform", "hard", "easy", "random"}:
            raise ValueError("Invalid selection_mode")
        if not 0 < selection_fraction <= 1 or selection_warmup_steps < 0:
            raise ValueError("Invalid selection fraction or warmup")
        self.selection_mode = selection_mode
        self.selection_fraction = selection_fraction
        self.selection_warmup_steps = selection_warmup_steps
        self.selection_seed = selection_seed
        # Persist the independent random-mask sequence in checkpoints.
        self.register_buffer("selection_calls", torch.zeros((), dtype=torch.long))
        self._selection_images = {}
        self._last_selection_image_step = -1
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
        mode = self.selection_mode if self.global_step >= self.selection_warmup_steps else "uniform"
        patch_size = self.flow.patch_size[0]
        mask, scores = select_patch_mask(logvar_theta, patch_size, mode,
                                        self.selection_fraction,
                                        self.selection_seed + int(self.selection_calls.item()))
        self.selection_calls.add_(1)
        alignment_loss = repa_loss(projected, targets, mask, self.repa_normalization, self.uniform_share)

        with torch.no_grad():
            error = F.avg_pool2d((vt.float() - ut.float()).square().mean(1, keepdim=True), patch_size).flatten(1)
            def selected_mean(values, selected):
                return ((values * selected).sum(1) / selected.sum(1).clamp_min(1)).mean()
            diagnostics = {
                "alignment_uniform_share": self.uniform_share,
                "selection_count": mask.sum(1).float().mean(),
                "selection_fraction": mask.float().mean(),
                "selection_active": float(mode != "uniform"),
                "alignment_full_grid_normalization": float(self.repa_normalization == "all"),
                "alignment_effective_weight": self.repa_weight * (
                    mask.float().mean() if self.repa_normalization == "all" else 1.0),
                "selected_difficulty": selected_mean(scores, mask),
                "unselected_difficulty": selected_mean(scores, ~mask),
                "selected_patch_error": selected_mean(error, mask),
                "unselected_patch_error": selected_mean(error, ~mask),
            }
            if self.global_step % 1000 == 0 and self.global_step != self._last_selection_image_step:
                h, w = logvar_theta.shape[-2:]
                self._selection_images = {"selection_mask": mask[0].float().reshape(1, h // patch_size, w // patch_size)}
                for name, values in (("selection_difficulty", scores), ("selection_patch_error", error)):
                    values = values[0]
                    scaled = (values - values.min()) / (values.max() - values.min()).clamp_min(1e-8)
                    self._selection_images[name] = scaled.reshape(1, h // patch_size, w // patch_size)
                self._last_selection_image_step = self.global_step

        loss = flow_loss + self.uncertainty_weight * sigma_loss + self.repa_weight * alignment_loss
        loss_dict = {
            "flow_loss": flow_loss,
            "sigma_loss": sigma_loss,
            "repa_loss": alignment_loss,
            **diagnostics,
        }
        return loss, loss_dict

    def pop_selection_images(self):
        images, self._selection_images = self._selection_images, {}
        return images
