"""Re-evaluate an existing checkpoint: BF16 generation, FP32 Inception/FID."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "patch-forcing"))

import torch
from lightning import seed_everything
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from jutils import instantiate_from_config
from train import add_global_step_setter, temporary_logger
from patch_flow.validation_context import PrefixedWriter, validation_weights, attach_standalone_logging


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.load(args.run_dir / "config.yaml")
    cfg.model.params.compile = False
    cfg.data.params.num_workers = 4
    seed_everything(2025)
    data = instantiate_from_config(cfg.data)
    data.setup(None)
    original_manifest = json.loads((args.run_dir / "validation_subset.json").read_text())
    if original_manifest != data.validation_manifest:
        raise RuntimeError("Re-evaluation validation cohort differs from original")
    checkpoints = list((args.run_dir / "checkpoints").glob("step*.ckpt"))
    checkpoint_path = sorted(checkpoints)[-1]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    module = instantiate_from_config(cfg.trainer)
    result = module.load_state_dict(checkpoint["state_dict"], strict=False)
    if set(result.missing_keys) - {"selection_calls"} or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint incompatible: {result}")
    del checkpoint
    add_global_step_setter(module)
    module.global_step = int(checkpoint_path.stem.removeprefix("step"))
    module = module.cuda().eval()
    active_writer = None
    attach_standalone_logging(module, lambda: active_writer)
    loader = data.val_dataloader()
    with SummaryWriter(str(args.output / "tensorboard")) as writer:
        for current in (False, True):
            active_writer = PrefixedWriter(writer, "current/") if current else writer
            with validation_weights(module, current=current, device=torch.device("cuda", 0)), temporary_logger(module, active_writer):
                for index, batch in enumerate(loader):
                    batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        module.validation_step(batch, index)
                module.on_validation_epoch_end()
            print(f"FP32_REEVAL_WEIGHTS={'current' if current else 'ema'} completed", flush=True)
    events = EventAccumulator(str(args.output / "tensorboard"), size_guidance={"scalars": 0, "images": 0})
    events.Reload()
    metrics = {tag: events.Scalars(tag)[-1].value for tag in events.Tags()["scalars"]}
    for prefix in ("val/", "current/val/"):
        if metrics.get(prefix + "fid_fp32") != 1 or metrics.get(prefix + "n_metric_samples") != 1000:
            raise RuntimeError("Incomplete FP32 re-evaluation")
    for tag in events.Tags()["images"]:
        (args.output / (tag.replace("/", "_") + ".png")).write_bytes(events.Images(tag)[-1].encoded_image_string)
    payload = {"status": "passed", "checkpoint": str(checkpoint_path), "validation_sha256": original_manifest["sha256"],
               "fid_precision": "float32", "generator_precision": "bfloat16", "metrics": metrics}
    (args.output / "evaluation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("FP32_REEVALUATION_PASSED", flush=True)


if __name__ == "__main__":
    main()
