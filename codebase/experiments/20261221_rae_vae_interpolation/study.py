"""Run one independent stream of paired decoder and class-free denoising probes."""
from io import BytesIO
import math
import os
from itertools import groupby
from operator import itemgetter

import numpy as np
from PIL import Image
import torch

from adapters import (WORK, VAE, rae_codec, rae_dit, raev2_codec, raev2_dit,
                      ready, resnet, sit_model)
from paths import add_noise, generator_for, latent_path, reverse_sde
from records import plan, read_shard, save_shard, signature, tasks


def load_pair(pair, device):
    from utils import center_crop_arr
    arrays, hashes = [], []
    for cls in pair:
        path = WORK / "data/imagenet/val" / f"{cls:04d}" / "000.JPEG"
        data = path.read_bytes()
        hashes.append(signature(data))
        with Image.open(BytesIO(data)) as img:
            arrays.append(center_crop_arr(np.asarray(img.convert("RGB")), 256))
    return torch.from_numpy(np.stack(arrays)).to(device).permute(0, 3, 1, 2).float().div(255), hashes


def batched(fn, x, limit):
    return torch.cat([fn(chunk) for chunk in x.split(limit)])


def predict(net, noisy, t):
    # The extra label is the null embedding, learned with class dropout.
    label = torch.full_like(t, 1000, dtype=torch.long)
    out = net(noisy, t, label)
    return out if torch.is_tensor(out) else out[0]


def load_denoiser(variant):
    if variant == "rae":
        return rae_dit()
    if variant in ("raev2", "raev2_ig"):
        return raev2_dit(internal_guidance=variant == "raev2_ig")
    return sit_model(variant)


def paired_continuation(clean, task, cfg, model):
    _, _, idx, seed, t = task
    if not t:
        return clean
    def run(subset):
        z_t = add_noise(subset, t, generator_for(clean.device, seed, idx, 1))
        return reverse_sde(lambda z, ts: predict(model, z, ts), z_t, t,
                           cfg["steps"], cfg["final_noise"], generator_for(clean.device, seed, idx, 2))
    return batched(run, clean, cfg["batch_limit"])


def classify(rgb, classifier):
    net, preprocess, _ = classifier
    return net(preprocess(rgb))


def group_scores(logits):
    # Report unconditioned mass as well as the margin. A dog/cat preference alone
    # can look confident when neither group has meaningful support.
    cats = logits[..., 281:286]
    dogs = logits[..., 151:269]
    log_dog, log_cat = dogs.logsumexp(-1), cats.logsumexp(-1)
    norm = logits.logsumexp(-1)
    margin = (log_dog - math.log(dogs.shape[-1])) - (log_cat - math.log(cats.shape[-1]))
    return torch.stack([margin, (log_cat - norm).exp(), (log_dog - norm).exp()], -1)


def describe_images(rgb, labels, classifier, limit):
    logits = batched(lambda x: classify(x, classifier), rgb, limit)
    scores = group_scores(logits).cpu().tolist()
    top = logits.argmax(-1).tolist()
    return [dict(top1=labels[k], dog_minus_cat=margin, cat_mass=cat, dog_mass=dog)
            for k, (margin, cat, dog) in zip(top, scores)]


def rms(x):
    return x.flatten(1).square().mean(1).sqrt()


def record(cfg, task, tags, initial, result, rgb, source_hashes, originals, classifier):
    idx_dog = cfg["points"] - 1
    refs = [idx_dog if name.startswith("dog_") else 0 for name, _ in tags]
    values = [rms(initial), rms(result), rms(initial - initial[refs]), rms(result - result[refs]),
              rms(rgb - rgb[refs]), rms(rgb - rgb[idx_dog])]
    fields = ("latent_in_rms", "latent_out_rms", "input_shift", "output_shift", "rgb_shift", "rgb_to_dog")
    measurements = torch.stack(values, 1).cpu().tolist()
    scores = describe_images(rgb, classifier[2], classifier, cfg["batch_limit"])
    rows = [dict(path=kind, alpha=alpha, **score, **dict(zip(fields, v)))
            for (kind, alpha), score, v in zip(tags, scores, measurements)]
    strip = rgb.permute(2, 0, 3, 1).reshape(rgb.shape[2], -1, 3)
    buf = BytesIO()
    Image.fromarray(strip.mul(255).round().byte().cpu().numpy()).save(buf, format="PNG")
    save_shard(cfg, task, buf.getvalue(), input_sha256=source_hashes, sources=originals, rows=rows)


@torch.inference_mode()
def run():
    cfg = plan()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if int(os.environ.get("WORLD_SIZE", "1")) != cfg["gpus"]:
        raise ValueError("GPU count does not match the selected plan")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["tf32"]
    work = [task for task in tasks(cfg) if task[2] % cfg["gpus"] == rank and not read_shard(cfg, task)]
    print("Rank", rank, "GPU", torch.cuda.get_device_name(device), "remaining shards", len(work))
    if not work:
        return
    net, transform, categories = resnet()
    classifier = (ready(net, device), transform, categories)
    grid = torch.linspace(0, 1, cfg["points"], dtype=torch.float64).tolist()
    for space, space_tasks in groupby(work, key=itemgetter(0)):
        factory = {"vae": VAE, "rae": rae_codec, "raev2": raev2_codec}[space]
        codec = ready(factory(), device)
        cache = {}
        for variant, variant_tasks in groupby(space_tasks, key=itemgetter(1)):
            denoiser = None
            if variant != "direct":
                denoiser = ready(load_denoiser(variant), device)
            for task in variant_tasks:
                _, _, idx, seed, _ = task
                if idx not in cache:
                    source, hashes = load_pair(cfg["pairs"][idx], device)
                    endpoints = batched(codec.encode, source, cfg["batch_limit"])
                    original = describe_images(source, categories, classifier, cfg["batch_limit"])
                    cache[idx] = (endpoints, hashes, original)
                ends, hashes, original = cache[idx]
                tags, path = latent_path(ends[0], ends[1], grid, cfg["fraction"],
                                         generator_for(device, seed, idx, 0), cfg["norm_control"])
                result = paired_continuation(path, task, cfg, denoiser)
                rgb = batched(codec.decode, result, cfg["batch_limit"])
                if not torch.isfinite(rgb).all():
                    raise ValueError(f"Non-finite output in {task}")
                record(cfg, task, tags, path, result, rgb.clamp(0, 1), hashes, original, classifier)
                print("Saved", task, "peak GPU GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
            del denoiser
        del codec


if __name__ == "__main__":
    run()
