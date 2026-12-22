"""Local adapters for the exact published backbones. No sampling options are set here."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import yaml
from torch import nn

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
WORK = Path(os.environ["REPRO_WORK"])
VAE_ASSETS = WORK / "assets"
RAE_SOURCE = ASSETS / "rae"
SPEC = RAE_SOURCE / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
V2_SOURCE = ASSETS / "raev2"
V2_SPEC = V2_SOURCE / "configs/stage2/sampling/imagenet-dinov3l-k7.yaml"


def load_weights(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def ready(module, device):
    return module.eval().requires_grad_(False).to(device)


class VAE(nn.Module):
    """The same f8d4 checkpoint and channel statistics as the two SiT runs."""
    def __init__(self):
        super().__init__()
        from models.autoencoder import VAE_F8D4
        self.model = VAE_F8D4()
        self.model.load_state_dict(torch.load(VAE_ASSETS / "sdvae-ft-mse-f8d4.pt",
                                              weights_only=True, map_location="cpu"), strict=True)
        stats = load_weights(VAE_ASSETS / "sdvae-ft-mse-f8d4-latents-stats.pt")
        self.register_buffer("bias", stats["latents_bias"].reshape(1, -1, 1, 1))
        self.register_buffer("scale", stats["latents_scale"].reshape(1, -1, 1, 1))

    def encode(self, rgb):
        posterior = self.model.encode(rgb * 2 - 1)
        return (posterior.mean - self.bias) * self.scale

    def decode(self, z):
        rgb = self.model.decode(z / self.scale + self.bias).sample
        return (rgb + 1) * 0.5


def rae_codec():
    """Restore the official DINOv2 with registers and the ImageNet decoder with its statistics."""
    from stage1 import RAE
    params = yaml.safe_load(SPEC.read_text())["stage_1"]["params"]
    dino = str(ASSETS / "dino")
    params["encoder_config_path"] = dino
    params["encoder_params"]["dinov2_path"] = dino
    params["normalization_stat_path"] = str(ASSETS / "stats.pt")
    return restore_codec(RAE, RAE_SOURCE, params, ASSETS / "decoder.pt")


def raev2_codec():
    """Use the upstream K7 encoder rather than substituting a single DINOv3 output."""
    # RAE and RAEv2 both call their packages stage1 and stage2.
    from assets.raev2.src.stage1 import RAE
    params = yaml.safe_load(V2_SPEC.read_text())["stage_1"]["params"]
    params["normalization_stat_path"] = str(V2_SOURCE / params["normalization_stat_path"])
    if not (Path(os.environ["DINOV3_REPO_DIR"]) / "hubconf.py").is_file():
        raise FileNotFoundError("Run fetch_assets.py raev2 for the offline DINOv3 source")
    return restore_codec(RAE, V2_SOURCE, params, V2_SOURCE / params["pretrained_decoder_path"])


def restore_codec(factory, root, params, decoder_path):
    params["pretrained_decoder_path"] = None
    # Transformers 5 validates this field before RAE replaces the upstream string placeholder.
    # Infer the decoder patch size from the published pixel projection, as checked below.
    weights = load_weights(decoder_path)
    patch = math.isqrt(weights["decoder_pred.weight"].shape[0] // 3)
    assert 3 * patch**2 == weights["decoder_pred.weight"].shape[0]
    config = json.loads((root / params["decoder_config_path"] / "config.json").read_text())
    config["patch_size"] = patch
    cache = HERE / "cache" / root.name / "decoder_config"
    cache.mkdir(parents=True, exist_ok=True)
    temp = cache / f"config-{os.getpid()}.tmp"
    temp.write_text(json.dumps(config))
    temp.replace(cache / "config.json")
    params["decoder_config_path"] = str(cache)
    params["decoder_patch_size"] = patch
    codec = factory(**params)
    codec.decoder.load_state_dict(weights, strict=True, assign=True)
    return codec


def sit_model(variant):
    from diffusion_alignment.models import SiT_models
    path = {
        "vanilla": HERE.parent / "20261207_spatial_lds_without_repa/assets/sit-xl-2-without-repa.pt",
        "repa": VAE_ASSETS / "sit-xl-2-dinov2-vit-b-repa.pt",
    }[variant]
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = load_weights(path)
    args = checkpoint["args"]
    if not isinstance(args, dict):
        args = vars(args)
    if checkpoint["steps"] != 100000 or args["model"] != "SiT-XL/2":
        raise ValueError("Incompatible SiT checkpoint")
    if args["cfg_prob"] <= 0 or args["path_type"] != "linear" or args["prediction"] != "v":
        raise ValueError("Expected linear velocity prediction with class dropout")
    if (float(args["proj_coeff"]) == 0) != (variant == "vanilla"):
        raise ValueError("Unexpected alignment objective")
    weights = {k: v for k, v in checkpoint["ema"].items() if not k.startswith("projectors.")}
    if "bn.running_mean" in weights:
        stats = load_weights(VAE_ASSETS / "sdvae-ft-mse-f8d4-latents-stats.pt")
        torch.testing.assert_close(weights.pop("bn.running_mean"), stats["latents_bias"].flatten())
        torch.testing.assert_close(weights.pop("bn.running_var").rsqrt(), stats["latents_scale"].flatten())
        weights.pop("bn.num_batches_tracked")
    with torch.device("meta"):
        network = SiT_models[args["model"]](input_size=32, use_cfg=True, eval_mode=True,
            encoder_depth=args["encoder_depth"], fused_attn=True, qk_norm=args["qk_norm"])
    network.load_state_dict(weights, strict=True, assign=True)
    return network


def rae_dit():
    from stage2 import DiTwDDTHead
    spec = yaml.safe_load(SPEC.read_text())
    if spec["transport"]["params"]["prediction"] != "velocity":
        raise ValueError("A velocity checkpoint is required")
    weights = load_weights(ASSETS / "dit.pt")
    print("RAE weight format:", list(weights)[:4], flush=True)
    if "ema" in weights:
        weights = weights["ema"]
    elif "model" in weights:
        raise ValueError("Training snapshot without EMA")
    network = DiTwDDTHead(**spec["stage_2"]["params"])
    network.load_state_dict(weights, strict=True, assign=True)
    return network


class RAEv2Velocity(nn.Module):
    """Adapt both RAEv2 x-prediction heads to the common linear noise convention."""
    def __init__(self, network, t_eps, guidance):
        super().__init__()
        self.network = network
        self.t_eps = t_eps
        self.guidance = guidance

    def forward(self, z, t, label):
        full, base = self.network(z, t, context=label)
        time = t.view(-1, 1, 1, 1)
        clean = full
        if self.guidance is not None:
            ig = self.guidance
            enabled = (time >= ig.t_min) & (time <= ig.t_max)
            clean = torch.where(enabled, base + ig.scale * (full - base), full)
        # Same t_eps convention as RAEv2 Transport.convert_model_pred.
        return (z - clean) / time.clamp_min(self.t_eps)


def raev2_dit(*, internal_guidance):
    from assets.raev2.src.configs import Stage2Config
    from assets.raev2.src.stage2.models.DDT import DiTwDDTHeadIG
    from omegaconf import OmegaConf
    spec = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Stage2Config), OmegaConf.load(V2_SPEC)))
    spec.post_process()
    spec.prepare_model_params()
    if spec.transport.prediction != "x" or spec.conditioning.type != "label":
        raise ValueError("Expected class-conditional RAEv2 with a clean-latent output")
    weights = load_weights(V2_SOURCE / spec.stage_2.ckpt)
    if "ema" not in weights:
        raise ValueError("Missing RAEv2 EMA weights")
    with torch.device("meta"):
        net = DiTwDDTHeadIG(**spec.stage_2.params)
    net.load_state_dict(weights["ema"], strict=True, assign=True)
    print("RAEv2 EMA", weights.get("epoch"), weights.get("step"), "IG", internal_guidance)
    return RAEv2Velocity(net, spec.transport.t_eps, spec.guidance.ig if internal_guidance else None)


def resnet():
    from torchvision.models import resnet50, ResNet50_Weights
    net = resnet50(weights=None)
    net.load_state_dict(load_weights(ASSETS / "resnet50.pth"), strict=True, assign=True)
    source = ResNet50_Weights.IMAGENET1K_V2
    return net, source.transforms(), source.meta["categories"]
