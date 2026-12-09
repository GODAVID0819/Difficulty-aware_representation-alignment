"""Paired online-weight PFT-B pilot, with a shared from-scratch warmup."""
import json
import os
import pickle
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from jutils import instantiate_from_config
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from diffusion_alignment.data import ImageNetFolderDataset
from metrics.spatial_metrics import metric_lds

ROOT = Path(__file__).resolve().parents[3]
WORK = Path(os.environ["REPRO_WORK"])
OUT = Path(os.environ["PILOT_OUT"])
BATCH = 16
INTERVAL = 250
BRANCH_STEPS = 1000
ARMS = ("uniform", "hard", "easy", "random")
LEVELS = (0.25, 0.5, 0.75)
METRICS = ("velocity_mse", "difficulty_pearson", "block4_lds")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def build(device, config_dir=OUT):
    with initialize_config_dir(config_dir=str(ROOT / "patch-forcing/configs"), version_base=None):
        cfg = compose(config_name="config", overrides=[
            "experiment=imnet-pft-b-repa", "autoencoder=sd_ae_hf",
            f"autoencoder.params.model_name={WORK}/assets/sd-vae-ft-ema",
            "model.target=diffusion_alignment.models.REPAPatchForcingDiT",
            "autoencoder.target=diffusion_alignment.vae.FrozenDiffusersVAE",
            "trainer.target=weighting.WeightedTrainer",
            "trainer.params.teacher.target=diffusion_alignment.repa.DinoV2Teacher",
            "trainer.params.ema_rate=0", "model.params.compile=false",
            f"+trainer.params.teacher.params.hub_repo={WORK}/torch/hub/facebookresearch_dinov2_main",
            f"+trainer.params.teacher.params.checkpoint={WORK}/assets/dinov2_vitb14_pretrain.pth",
        ])
    write_json(config_dir / "trainer.json", OmegaConf.to_container(cfg.trainer, resolve=True))
    torch.manual_seed(2025)
    trainer = instantiate_from_config(cfg.trainer).to(device)
    assert trainer.ema_model is None
    return trainer


def latest(directory, trainer, optimizer, scheduler):
    # All published files are atomic. Try older snapshots if a payload is damaged.
    for path in sorted(directory.glob("step-*.pt"), reverse=True):
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
            step = state["step"]
            if path.name != f"step-{step:06}.pt" or state["stage"] != directory.name:
                raise ValueError("checkpoint metadata mismatch")
            trainer.model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            return step
        except (RuntimeError, EOFError, OSError, KeyError, ValueError, BadZipFile, pickle.UnpicklingError) as exc:
            print(f"Skipping invalid checkpoint {path}: {exc}", flush=True)
    if any(directory.glob("step-*.pt")):
        raise RuntimeError(f"No valid checkpoint remains in {directory}")
    return None


def save(directory, step, trainer, optimizer, scheduler):
    path = directory / f"step-{step:06}.pt"
    tmp = path.with_suffix(".partial")
    torch.save(dict(stage=directory.name, step=step, model=trainer.model.state_dict(),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), tmp)
    tmp.replace(path)
    print("checkpoint", path, flush=True)


def loader(data, indices):
    return DataLoader(Subset(data, indices), batch_size=BATCH, num_workers=4, pin_memory=True,
                      generator=torch.Generator().manual_seed(771))


def train_segment(trainer, data, optimizer, scheduler, stage, start, end):
    trainer.train()
    trainer.patch_policy = "uniform" if stage == "warmup" else stage
    # Same absolute image, flip, posterior, diffusion noise/time and CFG dropout in every arm.
    epoch_steps = len(data) // BATCH
    while start < end:
        epoch, offset = divmod(start, epoch_steps)
        count = min(end-start, epoch_steps-offset)
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(4001 + epoch))
        indices = order[offset*BATCH:(offset+count)*BATCH].tolist()
        for batch in loader(data, indices):
            torch.manual_seed(310000 + start)
            images = batch["image"].cuda(non_blocking=True)
            flip = torch.rand((BATCH, 1, 1, 1), device="cuda") < 0.5
            batch = {"image": torch.where(flip, images.flip((-1,)), images),
                     "label": batch["label"].cuda(non_blocking=True)}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, losses = trainer(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            start += 1
            if start % 50 == 0:
                print(stage, start, {k: round(v.item(), 5) for k, v in losses.items()}, flush=True)


@torch.inference_mode()
def evaluate(trainer, data, indices):
    trainer.eval()
    rows = []
    features = []
    with trainer.model.blocks[3].register_forward_hook(lambda module, args, out: features.append(out)):
        for i, batch in enumerate(loader(data, indices)):
            torch.manual_seed(93001 + i)
            images, labels = batch["image"].cuda(), batch["label"].cuda()
            latent = trainer.encode(images)
            noise = torch.randn_like(latent)
            results = []
            for level in LEVELS:
                t = latent.new_full((len(labels), 256), level)
                xt, ut, t = trainer.flow.get_interpolants(latent, x0=noise, t=t)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    velocity, logvar = trainer.model(xt, t, labels, return_uncertainty=True)
                mse = torch.nn.functional.avg_pool2d((velocity.float()-ut).square().mean(1), 2).flatten(1)
                score = torch.nn.functional.avg_pool2d(logvar.float(), 2).flatten(1)
                corr = torch.nn.functional.cosine_similarity(
                    mse-mse.mean(1, keepdim=True), score-score.mean(1, keepdim=True), dim=1)
                results.append(torch.stack((mse.mean(1), corr, metric_lds(features.pop(), 16, 16)), dim=1))
            rows.append(torch.stack(results, dim=1).cpu())
    values = torch.cat(rows).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite evaluation")
    return values


@torch.inference_mode()
def sample_fid(trainer, data, indices, directory):
    trainer.eval()
    tracker = trainer.metric_tracker
    tracker.reset()
    shards = directory / "samples"
    shards.mkdir(exist_ok=True)
    for i, batch in enumerate(loader(data, indices)):
        labels = batch["label"]
        target = shards / f"{i:04}.npz"
        def read_shard():
            with np.load(target) as s:
                if not np.array_equal(s["labels"], labels.numpy()) or s["rgb"].shape != (len(labels), 3, 256, 256) or s["rgb"].dtype != np.uint8:
                    raise ValueError("sample shard has unexpected labels or pixels")
                return torch.from_numpy(s["rgb"])
        try:
            pixels = read_shard()
        except (OSError, EOFError, KeyError, ValueError, BadZipFile):
            torch.manual_seed(812000 + i)
            noise = torch.randn(len(labels), 4, 32, 32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = trainer.flow.generate(trainer.model, noise, y=labels.cuda(), num_steps=25, progress=False)
                rgb = trainer.decode(generated)
            if not torch.isfinite(rgb).all():
                raise ValueError("Nonfinite generated pixels")
            pixels = ((rgb.float()+1)*127.5).clamp(0,255).byte().cpu()
            tmp = target.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez(stream, labels=labels.numpy(), rgb=pixels.numpy())
            tmp.replace(target)
        real = ((batch["image"].cuda()+1)*127.5).clamp(0,255).byte()
        tracker.fid.update(real, real=True)
        tracker.fid.update(pixels.cuda(), real=False)
    fid = float(tracker.fid.compute())
    tracker.reset()
    return fid


def report(directory, values, indices):
    tmp = directory / "validation.partial"
    with tmp.open("wb") as stream:
        np.savez(stream, indices=indices, levels=LEVELS, metrics=METRICS, values=values)
    tmp.replace(directory / "validation.npz")


def summarize(directory=OUT, fork_step=None):
    base = np.load(directory / "uniform/validation.npz")["values"]
    draws = np.random.default_rng(2026).integers(0, len(base), size=(2000, len(base)))
    result = {}
    for arm in ARMS:
        data = np.load(directory / arm / "validation.npz")["values"]
        diffs = (data-base).mean(1)
        result[arm] = {
            "means_by_t": dict(zip(METRICS, data.mean(0).T.tolist())),
            "difference_vs_uniform_mean_over_t": dict(zip(METRICS, diffs.mean(0).tolist())),
            "paired_image_bootstrap_95pct": dict(zip(METRICS, np.quantile(diffs[draws].mean(1), [.025,.975], axis=0).T.tolist())),
            "fid_1000": json.loads((directory / arm / "result.json").read_text())["fid_1000"],
        }
    hard = np.load(directory / "hard/validation.npz")["values"]
    contrasts = {}
    for other in ("easy", "random"):
        reference = np.load(directory / other / "validation.npz")["values"]
        delta = (hard-reference).mean(1)
        contrasts[f"hard_minus_{other}"] = {
            "mean": dict(zip(METRICS, delta.mean(0).tolist())),
            "paired_image_bootstrap_95pct": dict(zip(METRICS, np.quantile(delta[draws].mean(1), [.025,.975], axis=0).T.tolist())),
        }
    if fork_step is None:
        fork_step = json.loads((directory / "gate.json").read_text())["step"]
    write_json(directory / "summary.json", {
        "levels": LEVELS, "fork_step": fork_step,
        "arms": result, "contrasts": contrasts,
    })


def main():
    trainer = build("cuda")
    train = ImageNetFolderDataset("/imagenet/train", train=False)  # flips are keyed by step
    val = ImageNetFolderDataset("/imagenet/val", train=False)
    assert train.classes == val.classes and (len(train), len(val)) == (1281167, 50000)
    by_class = np.asarray(val.images.targets).reshape(1000, 50)
    assert np.all(by_class == np.arange(1000)[:, None])
    rng = np.random.default_rng(6221)
    picks = rng.integers(0, 50, 1000)
    final_ids = (50*np.arange(1000) + picks).tolist()
    gate_ids = (50*np.arange(1000) + (picks+1)%50)[rng.permutation(1000)[:256]].tolist()
    warm = OUT / "warmup"
    warm.mkdir(exist_ok=True)
    gate_path = OUT / "gate.json"
    for stage in ("warmup", *ARMS):
        directory = OUT / stage
        directory.mkdir(exist_ok=True)
        if stage != "warmup" and (directory / "result.json").exists():
            continue
        opts = trainer.configure_optimizers()
        optimizer, scheduler = opts["optimizer"], opts["lr_scheduler"]
        if stage == "warmup" and gate_path.exists():
            continue
        step = latest(directory, trainer, optimizer, scheduler)
        if stage == "warmup":
            step = step or 0
            while True:
                if step >= 750:
                    record_path = warm / f"gate-{step}.json"
                    if not record_path.exists():
                        corr = evaluate(trainer, val, gate_ids)[:, :, 1].mean(0)
                        write_json(record_path, {"step": step, "pearson": corr.tolist(), "passed": bool(np.min(corr) >= 0.10)})
                    current = json.loads(record_path.read_text())
                    previous = warm / f"gate-{step-INTERVAL}.json"
                    if current["passed"] and previous.exists() and json.loads(previous.read_text())["passed"]:
                        write_json(gate_path, current)
                        break
                    if step >= 2500:
                        write_json(OUT / "summary.json", {"stopped": "difficulty gate unmet", "last_gate": current})
                        return
                train_segment(trainer, train, optimizer, scheduler, stage, step, step+INTERVAL)
                step += INTERVAL
                save(warm, step, trainer, optimizer, scheduler)
        else:
            fork_step = json.loads(gate_path.read_text())["step"]
            if step is None:
                step = latest(warm, trainer, optimizer, scheduler)
                if step is None or step > fork_step:
                    raise RuntimeError("Warmup checkpoint disagrees with validated fork step")
                if step < fork_step:
                    train_segment(trainer, train, optimizer, scheduler, "warmup", step, fork_step)
                    step = fork_step
                    save(warm, step, trainer, optimizer, scheduler)
            while step < fork_step + BRANCH_STEPS:
                train_segment(trainer, train, optimizer, scheduler, stage, step, step+INTERVAL)
                step += INTERVAL
                save(directory, step, trainer, optimizer, scheduler)
            report(directory, evaluate(trainer, val, final_ids), final_ids)
            fid = sample_fid(trainer, val, final_ids, directory)
            write_json(directory / "result.json", {"step": step, "fid_1000": fid})
    summarize()


if __name__ == "__main__":
    main()
