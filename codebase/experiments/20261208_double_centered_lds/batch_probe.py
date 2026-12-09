"""Check one native 256-image SiT-XL/2 optimizer update from the vanilla 100K checkpoint."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from diffusion_alignment.models import SiT_models
from models.autoencoder import VAE_F8D4

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent / "20261207_sit_100k_lds_finetune"))
from fork_checkpoint import load_fork
sys.path.insert(0, str(EXPERIMENT.parent / "20261207_sit_block8_lds"))
from train import near_far, pair_weights


def double_center(tokens: torch.Tensor) -> torch.Tensor:
    """Input: Floating block activations [images, patches, channels].
    Output: Differentiable float32 activations of the same shape with both means removed.
    Function: Subtract each location's across-image mean, then each image's spatial mean.
    """
    if tokens.ndim != 3 or not tokens.is_floating_point():
        raise ValueError(f"Expected floating [B,N,D] block tokens, got {tokens.shape} {tokens.dtype}")
    raw = tokens.float()
    centered = raw - raw.mean(0, keepdim=True)
    return centered - centered.mean(1, keepdim=True)


def probe(directory: Path) -> None:
    """Input: Directory for the local memory and optimizer-step report.
    Output: JSON with GPU capacity, peak memory and success or the failing stage.
    Function: Run one unaccumulated BF16 forward/backward and AdamW step on 256 ImageNet latents.
    """
    device = torch.device("cuda")
    work = Path(os.environ["REPRO_WORK"])
    checkpoint = EXPERIMENT.parent / "20261207_spatial_lds_without_repa/assets/sit-xl-2-without-repa.pt"
    torch.manual_seed(1100001)
    model = SiT_models["SiT-XL/2"](input_size=32, z_dims=[], use_cfg=True, encoder_depth=8,
                                    qk_norm=False, fused_attn=True).to(device).train()
    ema = deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, fused=True)
    stats = torch.load(work/"assets/sdvae-ft-mse-f8d4-latents-stats.pt", weights_only=True)
    scale, bias = [stats[k].to(device).view(1,4,1,1) for k in ("latents_scale","latents_bias")]
    adam_step = load_fork(checkpoint, model, ema, optimizer, scale, bias)
    # Retain the frozen training VAE as in the existing 100K continuation recipe.
    vae = VAE_F8D4().eval().requires_grad_(False)
    vae.load_state_dict(torch.load(work/"assets/sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    vae.cuda()
    moments = torch.load(work/"data/train-moments.pt", map_location="cpu", weights_only=True)
    ids = torch.randperm(len(moments),generator=torch.Generator().manual_seed(42))[:256]
    mean, std = moments[ids].cuda().chunk(2,dim=1)
    clean = ((mean + std*torch.randn_like(mean)) - bias)*scale
    if clean.shape != (256,4,32,32) or len(moments)!=2000:
        raise ValueError(f"Expected 256 training latents from the 2000-image staged split, got {clean.shape}, {len(moments)}")
    labels = (ids//2).cuda()
    t = torch.rand(256,1,1,1,device=device)
    noise = torch.randn_like(clean)
    weights = pair_weights(device)
    activation = []
    def capture(module: torch.nn.Module, args: tuple, tokens: torch.Tensor) -> None:
        """Input: Block, inputs and raw [256,256,D] output.
        Output: None; retains its live activation for the auxiliary loss.
        Function: Expose block eight from the velocity forward.
        """
        activation.append(tokens)
    hook = model.blocks[7].register_forward_hook(capture)
    stage = "SiT forward"
    report = dict(gpu=torch.cuda.get_device_name(), capacity_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                  batch=256, optimizer_at_start=adam_step, accumulation_steps=1, activation_checkpointing=False)
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            velocity=model((1-t)*clean+t*noise,t.flatten(),labels)[0]
        stage="double-centered LDS"
        scores = near_far(double_center(activation.pop()), weights).mean(0)
        mse = F.mse_loss(velocity.float(), noise-clean)
        lds = scores[0]-scores[1]
        stage="backward"
        (mse-0.01*lds).backward()
        stage="optimizer update and EMA"
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()), 0.0001)
        torch.cuda.synchronize()
        report.update(success=True, mse=mse.item(), lds=lds.item(), grad_norm=norm.item())
    except torch.cuda.OutOfMemoryError as error:
        report.update(success=False, stage=stage, error=str(error))
    finally:
        hook.remove()
    report["peak_allocated_gib"]=torch.cuda.max_memory_allocated()/2**30
    report["peak_reserved_gib"]=torch.cuda.max_memory_reserved()/2**30
    tmp = directory/"result.tmp"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(directory/"done.json")
    print(report,flush=True)


if __name__ == "__main__":
    probe(Path(os.environ["PROBE_OUT"]))
