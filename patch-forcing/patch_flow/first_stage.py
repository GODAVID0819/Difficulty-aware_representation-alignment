"""Frozen Stable Diffusion VAE using the same Diffusers weights as sampling."""

import torch
import torch.nn as nn


class FrozenDiffusersVAE(nn.Module):
    def __init__(self, model_name: str = "stabilityai/sd-vae-ft-ema"):
        super().__init__()
        from diffusers.models import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(model_name)
        self.scaling_factor = float(self.vae.config.scaling_factor)
        self.vae.requires_grad_(False)
        self.vae.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(images.float()).latent_dist.sample() * self.scaling_factor

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(latents.float() / self.scaling_factor).sample
