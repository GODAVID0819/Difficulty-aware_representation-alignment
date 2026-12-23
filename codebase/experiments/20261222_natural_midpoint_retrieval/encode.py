"""Restartable feature extraction for the two RAE spaces on the VAE image inventory."""
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "20261221_rae_vae_interpolation"
INVENTORY = ROOT / "results/val_train/images.csv"
PLAN = json.loads((ROOT / "plan.json").read_text())
with INVENTORY.open() as stream:
    SAMPLES = list(csv.DictReader(stream))
assert len(SAMPLES)==3000 and [int(r["index"]) for r in SAMPLES] == list(range(len(SAMPLES)))
SOURCES = [INVENTORY, ROOT/"plan.json", ROOT/"retrieve.py", ROOT/"encode.py", ROOT/"environment.sh",
           PREV/"environment.sh", PREV/"adapters.py", PREV/"study.py"]
SIGNATURE = hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES)).hexdigest()
SHARDS = ROOT / "shards" / SIGNATURE
SPACES = ("rae", "raev2")


def batches(space):
    step = PLAN["batch_limit"]
    for i in range(0, len(SAMPLES), step):
        yield SHARDS / space / f"{i:04d}.npy", SAMPLES[i:i+step]


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid(path):
    try:
        return path.with_suffix(".sha256").read_text().strip() == checksum(path)
    except OSError:
        return False


def results(space):
    for split in ("val", "val_train"):
        for key in ("frequency.csv", "highlights.csv", "summary.json"):
            yield ROOT / "results" / split / space / key
        for key in ("winners.npy", "dist2.npy"):
            yield ROOT / "cache" / split / space / key


def complete(space):
    try:
        marker = json.loads((SHARDS / space / "done.json").read_text())
        return (marker["signature"] == SIGNATURE
                and all(marker["outputs"][str(p.relative_to(ROOT))] == checksum(p) for p in results(space))
                and all(valid(p) for p,_ in batches(space)))
    except (KeyError, OSError, ValueError):
        return False


def build(space):
    import numpy as np
    import torch
    from PIL import Image
    from adapters import rae_codec, raev2_codec, ready
    from retrieve import DATA, save
    from utils import center_crop_arr

    todo = [(p, part) for p,part in batches(space) if not valid(p)]
    if not todo:
        return
    net = ready((rae_codec if space == "rae" else raev2_codec)(), "cuda")
    for path, samples in todo:
        rgb = []
        for row in samples:
            raw = (DATA / "imagenet" / row["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(row["file"])
            with Image.open(BytesIO(raw)) as image:
                rgb.append(center_crop_arr(np.asarray(image.convert("RGB")), 256))
        x = torch.from_numpy(np.stack(rgb)).permute(0,3,1,2).cuda().float().div_(255.)
        z = net.encode(x).contiguous()
        assert z.shape == (len(samples), 768 if space=="rae" else 1024, 16, 16)
        assert torch.isfinite(z).all()
        out = BytesIO()
        np.save(out, z.cpu().numpy(), allow_pickle=False)
        blob = out.getvalue()
        save(path, blob)
        save(path.with_suffix(".sha256"), hashlib.sha256(blob).hexdigest().encode())
        print(space, path.stem, "saved", len(samples), flush=True)


def matrix(space):
    """Preserve the original feature precision. Use GPU float64 for the dot products."""
    import numpy as np
    import torch
    z = np.empty((len(SAMPLES), 768 if space=="rae" else 1024, 16, 16), dtype=np.float32)
    for path, part in batches(space):
        offset = int(part[0]["index"])
        if not valid(path):
            raise RuntimeError(f"Broken feature batch {path}")
        z[offset:offset+len(part)] = np.load(path, allow_pickle=False)
    data = torch.from_numpy(z).flatten(1).cuda()
    gram = torch.zeros((len(z),len(z)), device="cuda",dtype=torch.float64)
    for block in data.split(4096, dim=1):
        x = block.double().contiguous()
        gram.addmm_(x,x.T)
    gram = gram.cpu().numpy()/data.shape[1]
    diag = gram.diagonal().copy()
    d = np.maximum(0.,diag[:,None]+diag[None,:]-2*gram)
    assert np.isfinite(d).all() and np.allclose(d, d.T)
    np.fill_diagonal(d, 0.)
    return z,d,np.sqrt(diag)


def process(space):
    from retrieve import run, save
    build(space)
    z,d,rms = matrix(space)
    for split,n in (("val",1000),("val_train",len(SAMPLES))):
        run(z[:n],SAMPLES[:n],space,ROOT/"results"/split,(d[:n,:n],rms[:n]))
    digests = {str(p.relative_to(ROOT)):checksum(p) for p in results(space)}
    save(SHARDS/space/"done.json", json.dumps(dict(signature=SIGNATURE,outputs=digests)).encode())


if __name__ == "__main__":
    if sys.argv[1:] == ["resources"]:
        print(*(PLAN[k] for k in ("gpus","cpus_per_gpu","ram_per_gpu_gb","walltime")), SIGNATURE)
    elif sys.argv[1:] == ["check"]:
        raise SystemExit(0 if all(complete(space) for space in SPACES) else 3)
    elif sys.argv[1:] == ["run"]:
        import torch
        assert SIGNATURE == os.environ["RUN_SIGNATURE"]
        torch.backends.cuda.matmul.allow_tf32 = PLAN["tf32"]
        torch.backends.cudnn.allow_tf32 = PLAN["tf32"]
        with torch.inference_mode():
            for space in SPACES:
                if not complete(space):
                    process(space)
                    assert complete(space)
    else:
        raise SystemExit("Expected resources, check or run")
