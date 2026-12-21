"""Block-8 regression head for direct supervision by normalized clean VAE patches."""
from torch import nn
from diffusion_alignment.models import SiT_models


def build_model():
    # Build the same reference backbone first so its seed-0 initialization is paired.
    model = SiT_models["SiT-XL/2"](input_size=32, use_cfg=True, z_dims=[768], encoder_depth=8,
                                    projection_layer_type="mlp", fused_attn=True, qk_norm=False)
    widths = (1152, 2240, 2240, 2240, 2240, 16)
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        if index:
            layers.append(nn.SiLU())
        layer = nn.Linear(inputs, outputs)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
    model.projectors[0].projection_layer = nn.Sequential(*layers)
    return model
