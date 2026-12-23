"""Interface between NYU's final SiT-XL/2 and the original RQ1 probe."""
import torch
from torch import nn
from diffusion_alignment.models import SiT_models
from adapters import VAE, load_weights
from weights import SIT


def vae_codec():
    # The published SiT uses a scalar factor. RQ1's iREPA checkpoints used
    # a channelwise transform. Keep the original deterministic posterior mean.
    codec = VAE()
    codec.bias.zero_()
    codec.scale.fill_(0.18215)
    return codec


class NoiseTimeVelocity(nn.Module):
    """RQ1 t runs clean -> noise. Official SiT s runs noise -> clean."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z, t, y):
        prediction, *_ = self.model(z, 1. - t, y)
        # Exactly as in the published forward: discard the sigma channels
        # AFTER unpatchification, not by slicing the linear layer's rows.
        velocity, _ = prediction.chunk(2, dim=1)
        if velocity.shape != z.shape:
            raise ValueError("Unexpected velocity prediction shape")
        return -velocity


def sit_xl(state=None):
    if state is None:
        state = load_weights(SIT)
    if state["final_layer.linear.weight"].shape != (32,1152):
        raise ValueError("Expected the official 8-channel output head")
    with torch.device("meta"):
        net = SiT_models["SiT-XL/2"](input_size=32, use_cfg=True, eval_mode=True,
                                      qk_norm=False, fused_attn=True)
        net.out_channels = 8
        net.final_layer.linear = nn.Linear(1152, 32)
    net.load_state_dict(state, strict=True, assign=True)
    return NoiseTimeVelocity(net).eval().requires_grad_(False)

