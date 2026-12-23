"""Load the existing images and exact features used for a set of retrieval examples."""
import csv
from functools import lru_cache
from io import BytesIO
import hashlib
import numpy as np
from PIL import Image

from retrieve import DATA, ROOT, save, vae_features


SPACES = ("vae", "rae", "raev2")
CACHE = ROOT / "cache" / "val_train"
OUT = ROOT / "results" / "val_train"
with (OUT/"images.csv").open() as f:
    SAMPLES = list(csv.DictReader(f))


@lru_cache(maxsize=120)
def photo(i):
    from utils import center_crop_arr
    row = SAMPLES[i]
    raw = (DATA / "imagenet" / row["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    with Image.open(BytesIO(raw)) as im:
        return center_crop_arr(np.asarray(im.convert("RGB")), 256).copy()


@lru_cache(maxsize=1)
def features_vae():
    return vae_features(["val","train"])


def feature(space, i):
    if space == "vae":
        return features_vae()[i]
    from encode import SHARDS, PLAN, valid
    index, offset = divmod(i, PLAN["batch_limit"])
    path = SHARDS / space / f"{index*PLAN['batch_limit']:04d}.npy"
    if not valid(path):
        raise ValueError(f"Missing or damaged feature shard {path}")
    return np.load(path, mmap_mode="r")[offset].copy()


def check(triplet, space):
    """Reproduce the ratio directly, then recompute B's rank against all 2,998 alternatives."""
    from retrieve import geometry
    a,b,c = triplet
    x,y,z = [feature(space,i).astype(np.float64) for i in triplet]
    mid = (x+z)*.5
    error = np.linalg.norm(y-mid)/np.linalg.norm(x-z)
    d = np.load(CACHE/space/"dist2.npy", mmap_mode="r")
    r, alpha = geometry(d,a,b,c)
    assert np.isclose(r,error,rtol=1e-9,atol=1e-10)
    other = d[a]+d[c]
    other[[a,c]]=np.inf
    return float(error),float(alpha),int(np.sum(other < other[b]))+1


def render_path(space, a, c):
    return ROOT / "private" / "midpoints" / f"{space}-{a}-{c}.png"


def direct_decode(space, pairs, device="cpu"):
    import torch
    from adapters import VAE, rae_codec, raev2_codec, ready
    pending = sorted({(a,c) for a,c in pairs if not render_path(space,a,c).is_file()})
    if not pending:
        return
    model = ready({"vae":VAE,"rae":rae_codec,"raev2":raev2_codec}[space](),device)
    with torch.inference_mode():
        for a,c in pending:
            pair = np.stack([feature(space,i) for i in (a,c)])
            latents = torch.from_numpy(pair).to(device)
            mid = torch.lerp(latents[:1],latents[1:],.5)
            pixels = model.decode(mid)
            assert torch.isfinite(pixels).all()
            rgb = pixels[0].clamp(0,1).permute(1,2,0).mul(255).round().byte().cpu().numpy()
            out = BytesIO()
            Image.fromarray(rgb).save(out,format="PNG")
            save(render_path(space,a,c),out.getvalue())
            print("Decoded",space,a,c,flush=True)
