"""Exact nearest real image to each unordered endpoint midpoint, using saved encoder outputs."""
import argparse
import ast
import csv
import hashlib
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WORK = Path(os.getenv("REPRO_WORK", f"/scratch/{os.environ['USER']}/imagenet-repro-dec05"))
DATA = WORK / "data"
PRIOR = ROOT.parent / "20261222_interpolation_mechanisms"


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    tmp.write_bytes(content)
    tmp.replace(path)


def csv_bytes(rows):
    s = StringIO()
    writer = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode()


def labels():
    meta = Path(find_spec("torchvision").origin).parent / "models/_meta.py"
    return next(ast.literal_eval(n.value) for n in ast.parse(meta.read_text()).body
                if isinstance(n, ast.Assign) and n.targets[0].id == "_IMAGENET_CATEGORIES")


def inventory(splits):
    names = labels()
    rows = []
    for split in splits:
        root = DATA / "imagenet" / split
        files = sorted(root.glob("*/*.JPEG"))
        expected = [root / f"{c:04d}" / f"{k:03d}.JPEG"
                    for c in range(1000) for k in range({"val": 1, "train": 2}[split])]
        if files != expected:
            raise ValueError(f"ImageFolder order or number of files changed in {split}")
        for path in files:
            c = int(path.parent.name)
            rows.append(dict(index=len(rows), split=split, label=c, name=names[c],
                             file=str(path.relative_to(DATA / "imagenet")),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows


def vae_features(splits):
    import torch
    stats = torch.load(WORK / "assets/sdvae-ft-mse-f8d4-latents-stats.pt",
                       map_location="cpu", weights_only=True)
    matrices = []
    for split in splits:
        posterior = torch.load(DATA / f"{split}-moments.pt", weights_only=True, map_location="cpu")
        assert posterior.shape == ({"val": 1000, "train": 2000}[split], 8, 32, 32)
        z = (posterior[:, :4] - stats["latents_bias"]) * stats["latents_scale"]
        matrices.append(z.numpy())
    return np.concatenate(matrices)


def squared_distances(z):
    """Float64 accumulation of squared RMS distances. Scaling cancels in both r and alpha."""
    flat = z.reshape(len(z), -1)
    gram = np.zeros((len(z), len(z)), dtype=np.float64)
    # Process successive blocks of coordinates so full patch feature matrices can be memory mapped.
    for j in range(0, flat.shape[1], 4096):
        block = np.ascontiguousarray(flat[:, j:j+4096], dtype=np.float64)
        gram += block @ block.T
    gram /= flat.shape[1]
    n2 = np.diagonal(gram).copy()
    d = n2[:, None] + n2 - 2*gram
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite feature distance")
    np.maximum(d, 0, out=d)
    np.fill_diagonal(d, 0.)
    return d, np.sqrt(n2)


def geometry(d, a, b, c):
    ac, ab, bc = d[a,c], d[a,b], d[b,c]
    residual2 = (ab + bc)*.5 - ac*.25
    return np.sqrt(np.maximum(residual2, 0.)/ac), .5 + (ab-bc)/(2*ac)


def search(d, ids):
    """For each A<C, argmin_B ||B-M||² equals argmin_B (AB²+BC²)."""
    n = len(ids)
    pairs = n*(n-1)//2
    matches = np.empty(pairs, dtype=[("a","i4"),("b","i4"),("c","i4"),("r","f8"),("alpha","f8")])
    dsub = d[np.ix_(ids,ids)]
    if np.count_nonzero(dsub == 0) != n:
        raise ValueError("Duplicate encodings left after deduplication")
    np.fill_diagonal(dsub, np.inf)
    pos = 0
    for a in range(n-1):
        # The infinite diagonal excludes B=A and B=C.
        b = (dsub[a+1:] + dsub[a]).argmin(axis=1)
        chunk = matches[pos:pos+len(b)]
        chunk["a"], chunk["b"], chunk["c"] = ids[a], ids[b], ids[a+1:]
        chunk["r"], chunk["alpha"] = geometry(d, chunk["a"], chunk["b"], chunk["c"])
        pos += len(b)
    assert pos == pairs
    return matches[np.argsort(matches["r"], kind="stable")]


def verify_vectors(z, entry):
    a,b,c = [z[int(entry[key])].astype(np.float64).ravel() for key in "abc"]
    r = np.linalg.norm(b-.5*(a+c)) / np.linalg.norm(a-c)
    projection = np.dot(b-a,c-a) / np.dot(c-a,c-a)
    if not np.allclose([r, projection], [entry["r"],entry["alpha"]], atol=1.e-10, rtol=1.e-10):
        raise ValueError("Direct vector check failed")


def audit_reference(d, space):
    """Cross-check the 16 unshifted pair distances against the independent interpolation run."""
    cfg = json.loads((PRIOR / "plan.json").read_text())
    differences = []
    with (PRIOR / "results/direct_points.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] != space + "_direct" or row["path"] != "linear" or float(row["alpha"]) != 1.:
                continue
            case = cfg["cases"][int(row["pair"])]
            if not case.get("shift"):
                a,c = case["classes"]
                differences.append(abs(float(row["input_shift"])-math.sqrt(d[a,c])))
    assert len(differences) == 16
    return max(differences)


def describe(row, rank, samples, d):
    a,b,c = [int(row[k]) for k in "abc"]
    out = {"rank":rank, "r":float(row["r"]), "alpha":float(row["alpha"])}
    for k,i in zip("abc", (a,b,c)):
        out[k] = i
        out[k+"_label"] = samples[i]["name"]
    for key,x,y in (("ab",a,b), ("bc",b,c), ("ac",a,c)):
        out[key+"_rms"] = math.sqrt(d[x,y])
    return out


def run(z, samples, space, output, geometry_cache=None):
    assert len(z) == len(samples)
    d, rms = squared_distances(z) if geometry_cache is None else geometry_cache
    _, ids = np.unique([s["sha256"] for s in samples], return_index=True)
    ids = np.sort(ids)
    # Equal cached codes can also result from duplicate files with differing metadata.
    ids = ids[~np.tril(d[np.ix_(ids, ids)] == 0, k=-1).any(1)]
    matches = search(d, ids)
    nearest = np.bincount(matches["b"], minlength=len(d))
    results = output / space
    hub_rows = [dict(index=int(i), name=samples[i]["name"], latent_rms=rms[i], nearest_count=int(nearest[i]))
                for i in np.argsort(-nearest, kind="stable") if nearest[i]]
    chosen = set(range(min(20,len(matches))))
    # Also display candidates from the same domestic cat or dog groups as the reference probe.
    labels_by_id = np.array([s["label"] for s in samples], dtype=np.int64)
    for lo,hi in [(151,268), (281,285), (151,285)]:
        mask = (labels_by_id>=lo)&(labels_by_id<=hi)
        if (lo,hi)==(151,285):
            mask &= (labels_by_id<=268)|(labels_by_id>=281)
        pet_match = mask[matches["a"]] & mask[matches["b"]] & mask[matches["c"]]
        chosen.update(np.flatnonzero(pet_match)[:10])
    # Keep the highest-ranked result for every retrieved middle image.
    chosen.update(np.unique(matches["b"], return_index=True)[1])
    rows = [describe(matches[i],int(i)+1,samples,d) for i in sorted(chosen)]
    verify_vectors(z, matches[0])
    summary = dict(space=space, images=len(samples), unique=len(ids), pairs=len(matches),
                   candidates=len(matches)*(len(ids)-2), feature_dims=int(np.prod(z.shape[1:])),
                   reference_max_rms_delta=audit_reference(d, space),
                   first=rows[0], median_r=float(np.median(matches["r"])),
                   r_below_half=int((matches["r"]<.5).sum()), unique_winners=int(len(hub_rows)),
                   most_frequent=hub_rows[0])
    print(json.dumps(summary, indent=2), flush=True)
    save(results / "highlights.csv", csv_bytes(rows))
    save(results / "frequency.csv", csv_bytes(hub_rows))
    cache = ROOT / "cache" / output.name / space
    for key, array in (("dist2",d),("winners",matches)):
        data = BytesIO()
        np.save(data, array, allow_pickle=False)
        save(cache / f"{key}.npy", data.getvalue())
    save(results / "summary.json", (json.dumps(summary, indent=2)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=("val","train"))
    args = parser.parse_args()
    assert args.splits in (["val"], ["val","train"])
    where = ROOT / "results" / "_".join(args.splits)
    rows = inventory(args.splits)
    save(where / "images.csv", csv_bytes(rows))
    run(vae_features(args.splits), rows, "vae", where)
