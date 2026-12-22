"""Experiment-local plan validation and atomic per-pair result handling."""
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPACES = {"vanilla": "vae", "repa": "vae", "rae": "rae",
          "raev2": "raev2", "raev2_ig": "raev2"}


def signature(data):
    return hashlib.sha256(data).hexdigest()


def save_bytes(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_name(file.name + f".{os.getpid()}.partial")
    partial.write_bytes(data)
    partial.replace(file)


def save_json(file, item):
    save_bytes(file, (json.dumps(item, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def plan():
    raw = (ROOT / "plan.json").read_bytes()
    cfg = json.loads(raw)
    if not cfg["pairs"] or not cfg["seeds"] or len(cfg["seeds"]) != len(set(cfg["seeds"])):
        raise ValueError("Expected image pairs and distinct seeds")
    for cat, dog in cfg["pairs"]:
        if not (281 <= cat <= 285 and 151 <= dog <= 268):
            raise ValueError("Expected ImageNet pet class IDs")
    if (len(set(map(tuple, cfg["pairs"]))) != len(cfg["pairs"]) or cfg["gpus"] <= 0
            or cfg["batch_limit"] <= 0 or cfg["points"] < 3 or cfg["points"] % 2 == 0
            or not 0 < cfg["fraction"] < 1):
        raise ValueError("Invalid plan")
    if cfg["denoisers"] and (not cfg["noise"] or len(set(cfg["noise"])) != len(cfg["noise"])
                             or any(not 0 < cfg["final_noise"] < t < 1 for t in cfg["noise"])):
        raise ValueError("Invalid noise schedule")
    names = set(cfg["denoisers"])
    if names.difference(SPACES):
        raise ValueError("Unknown denoiser")
    if len(names) != len(cfg["denoisers"]):
        raise ValueError("Duplicate denoiser")
    if "raev2_ig" in names and "raev2" not in names:
        raise ValueError("Internal guidance requires a paired unguided RAEv2 run")
    # Invalidate stale outputs if the actual probe implementation changes.
    files = ["adapters.py", "paths.py", "records.py", "study.py"]
    cfg["signature"] = signature(raw + b"".join((ROOT / f).read_bytes() for f in files))
    return cfg


def tasks(cfg):
    for codec in ("vae", "rae", "raev2"):
        names = [d for d in cfg["denoisers"] if SPACES[d] == codec]
        if codec == "raev2" and not names:
            continue
        for net in ["direct"] + names:
            for pair in range(len(cfg["pairs"])):
                for seed in cfg["seeds"]:
                    for t in ([0.] if net == "direct" else cfg["noise"]):
                        yield (codec, net, pair, seed, t)


def target(cfg, task):
    codec, net, idx, seed, t = task
    return ROOT / "shards" / cfg["signature"] / f"{codec}-{net}-p{idx}-s{seed}-t{t}.json"


def save_shard(cfg, task, png, **fields):
    """Write the image first. A valid JSON record commits its image and all measurements."""
    fn = target(cfg, task)
    item = dict(signature=cfg["signature"], task=task, png_sha256=signature(png), **fields)
    item["record_sha256"] = signature(json.dumps(item, sort_keys=True, allow_nan=False).encode())
    save_bytes(fn.with_suffix(".png"), png)
    save_json(fn, item)


def read_shard(cfg, task):
    fn = target(cfg, task)
    try:
        item = json.loads(fn.read_bytes())
        checksum = item.pop("record_sha256")
        if checksum != signature(json.dumps(item, sort_keys=True, allow_nan=False).encode()):
            return None
        if item["signature"] != cfg["signature"] or tuple(item["task"]) != task:
            return None
        expected = ["linear"] * cfg["points"]
        if cfg["norm_control"]:
            expected.extend(["radial_control"] * cfg["points"])
        expected.extend(["cat_toward", "cat_random", "dog_toward", "dog_random"])
        if [r["path"] for r in item["rows"]] != expected:
            return None
        for a, b in ((-4, -3), (-2, -1)):
            moved, random = (item["rows"][i]["input_shift"] for i in (a, b))
            if not moved > 0 or not math.isclose(moved, random, rel_tol=1e-4):
                return None
        if signature(fn.with_suffix(".png").read_bytes()) != item["png_sha256"]:
            return None
        return item
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None


def complete(cfg):
    return all(read_shard(cfg, task) for task in tasks(cfg))


if __name__ == "__main__":
    import sys
    cfg = plan()
    if sys.argv[1:] == ["gpus"]:
        print(cfg["gpus"])
    elif sys.argv[1:] == ["check"]:
        raise SystemExit(0 if complete(cfg) else 1)
    else:
        raise SystemExit("Use gpus or check")
