"""Position-preserving cross-image shuffles and position-template subtraction."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import Tensor
from torchvision.datasets import ImageFolder

from diffusion_alignment.models import SiT_models
from latents import crop
from vision_encoder import load_encoders

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent / "20261207_sit_block8_lds"))
from train import MICRO_BATCH, near_far, pair_weights

TEACHERS = {"DINOv2": "dinov2-vit-b", "PE-Core-G": "pe-vit-g", "DINOv3": "dinov3-vit-b16"}
STUDENTS = ("Vanilla SiT", "LDS-supervised SiT", "REPA SiT", "iREPA SiT")


def evaluate_tokens(tokens: Tensor, permutations: Tensor, template_count: int) -> dict:
    """Input: Raw [N,256,D] float tokens, [N/8,8,256] shuffles, template group size.
    Output: Original, shuffled, paired drop, position-template and residual LDS per image.
    Function: Center raw features before cosine normalization and use the same shuffle across models.
    Example: permutations[g,b,i] selects the source image at patch i within group g.
    """
    if tokens.ndim != 3 or tokens.size(1) != 256 or not tokens.is_floating_point():
        raise ValueError(f"Expected floating [N,256,D] tokens, got {tokens.shape} {tokens.dtype}")
    count = len(tokens)
    if template_count <= 0 or count % template_count or template_count % MICRO_BATCH:
        raise ValueError(f"Template size {template_count} must partition {count} in blocks of {MICRO_BATCH}")
    if permutations.shape != (count // MICRO_BATCH, MICRO_BATCH, 256):
        raise ValueError(f"Invalid permutation array shape {permutations.shape} for {count} images")
    weights = pair_weights(tokens.device)
    pos = torch.arange(256, device=tokens.device)
    results = []
    for group in tokens.split(template_count):
        template = group.float().mean(0, keepdim=True)
        template_score = near_far(template, weights)
        for batch in group.split(MICRO_BATCH):
            shuffled = batch[permutations[len(results)], pos]
            raw, mixed, residual = [near_far(x, weights) for x in (batch, shuffled, batch.float()-template)]
            scores = [s[:, 0]-s[:, 1] for s in (raw, mixed, template_score.expand_as(raw), residual)]
            results.append(torch.stack((scores[0], scores[1], scores[0]-scores[1], scores[2], scores[3]), dim=1))
    values = torch.cat(results)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite LDS after feature extraction")
    keys = ("original", "shuffled", "drop", "template", "residual")
    return {"means": dict(zip(keys, values.mean(0).tolist())), "per_image": dict(zip(keys, values.T.tolist()))}


def student_tokens(name: str, ids: Tensor, noise: Tensor, work: Path) -> Tensor:
    """Input: Model row, validation class IDs, [128,4,32,32] noise, asset directory.
    Output: Online block-8 features [128,256,1152] at t=0.5.
    Function: Recreate original fixed-input evaluation; exclude alignment heads in REPA students.
    """
    assets = work / "assets"
    if name in ("Vanilla SiT", "LDS-supervised SiT"):
        weight = "0" if name == "Vanilla SiT" else "0.01"
        run = EXPERIMENT.parent / "20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k"
        ckpt = torch.load(run / weight / "latest.pt", weights_only=True, mmap=True, map_location="cpu")
        if ckpt["step"] != 1000 or ckpt["weight"] != float(weight):
            raise ValueError(f"Expected 101K online checkpoint for {name}")
    else:
        method = "repa" if name == "REPA SiT" else "irepa"
        path = assets / f"sit-xl-2-dinov2-vit-b-{method}.pt"
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if ckpt["steps"] != 100000:
            raise ValueError(f"Expected 100K in {path}, found {ckpt['steps']}")
    model = SiT_models["SiT-XL/2"](input_size=32, encoder_depth=8, use_cfg=True, z_dims=[],
                                   fused_attn=True, qk_norm=False)
    model.load_state_dict({k:v for k,v in ckpt["model"].items() if not k.startswith("projectors.")},
                          strict=True, assign=True)
    del ckpt
    model.cuda().eval()
    stats = torch.load(assets/"sdvae-ft-mse-f8d4-latents-stats.pt", weights_only=True)
    scale, bias = [stats[k].cuda().view(1,4,1,1) for k in ("latents_scale","latents_bias")]
    moments = torch.load(work/"data/val-moments.pt", weights_only=True)
    if moments.shape != (1000, 8, 32, 32):
        raise ValueError(f"Expected class-ordered moments [1000,8,32,32], got {moments.shape}")
    latent = ((moments[ids,:4].cuda()-bias)*scale + noise.cuda()) * 0.5
    features = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for x, labels in zip(latent.split(MICRO_BATCH), ids.cuda().split(MICRO_BATCH)):
            block8, = model.forward_features(x, x.new_full((len(x),), 0.5), labels, encoder_depths=[8], proj=False)
            features.append(block8)
    return torch.cat(features)


def teacher_tokens(name: str, ids: Tensor, work: Path) -> Tensor:
    """Input: Encoder name, 128 class IDs matching SiT inputs, staged assets.
    Output: Encoder's final [128,256,D] patch tokens before any iREPA target normalization.
    Function: Encode corresponding clean ImageNet crops with the native iREPA teacher preprocessing.
    """
    data = ImageFolder(work / "data/imagenet/val", transform=crop)
    if data.targets != list(range(1000)):
        raise ValueError("Expected one validation image per class in ascending class order")
    with ExitStack() as stack:
        if name == "DINOv2":
            load = torch.hub.load
            stack.enter_context(patch.object(torch.hub, "load", side_effect=lambda repo, model:
                load(str(work/"torch/hub/facebookresearch_dinov2_main"), model, source="local")))
        if name == "PE-Core-G":
            from models import pe
            stack.enter_context(patch.object(pe, "fetch_pe_checkpoint", return_value=str(work/"assets/PE-Core-G14-448.pt")))
        encoder, = load_encoders(TEACHERS[name], torch.device("cuda"), 256)
    features = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch_ids in ids.split(MICRO_BATCH):
            images = torch.stack([data[i][0] for i in batch_ids.tolist()]).cuda()
            features.append(encoder.forward_features(encoder.preprocess(images))["x_norm_patchtokens"])
    return torch.cat(features)


@torch.inference_mode()
def run(names: list[str], template_count: int, output: Path) -> None:
    """Input: Requested model names, position-template size, result directory.
    Output: Atomic JSON per model with means, per-image pairs, class IDs and protocol.
    Function: Replay the seed and exact RNG offsets of the t=0.5 validation minibatches.
    """
    work = Path(os.environ["REPRO_WORK"])
    rng = torch.Generator().manual_seed(720000)
    ids = torch.randperm(1000, generator=rng)[:128]
    noise = torch.randn((128,4,32,32), generator=rng)
    # The previous evaluator consumed 16 shuffle matrices at t=0.1 first.
    for _ in ids.split(MICRO_BATCH):
        torch.rand(MICRO_BATCH, 256, generator=rng)
    permutations = torch.stack([torch.rand(MICRO_BATCH,256,generator=rng).argsort(0) for _ in ids.split(MICRO_BATCH)]).cuda()
    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = output / f"{name}.json"
        if path.exists():
            continue
        tokens = teacher_tokens(name, ids, work) if name in TEACHERS else student_tokens(name, ids, noise, work)
        result = evaluate_tokens(tokens, permutations, template_count)
        result.update(model=name, class_ids=ids.tolist(), template_images=template_count, shuffle_images=MICRO_BATCH)
        if name in ("Vanilla SiT", "LDS-supervised SiT"):
            reference = EXPERIMENT.parent / "20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k/summary.json"
            arm = "0" if name == "Vanilla SiT" else "0.01"
            previous = json.loads(reference.read_text())["online_101k"][arm]["validation"]["0.5"]
            for key, old in (("original","lds"), ("shuffled","shuffled_lds")):
                if abs(result["means"][key]-previous[old]) > 0.001:
                    raise ValueError(f"{name} {key} differs from saved value: {result['means'][key]} vs {previous[old]}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(path)
        print(name, result["means"], flush=True)
        del tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=[*TEACHERS,*STUDENTS], required=True)
    parser.add_argument("--template-count", type=int, choices=[8,128], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.models, args.template_count, args.output)
