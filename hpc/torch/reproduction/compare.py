"""Compare pilot results with common random numbers and paired KID uncertainty."""
import argparse
import json
import math
from pathlib import Path

import torch


def kid_jackknife(real, fake):
    # Delete one matched class from both sets. Keep the diagonal in the cross term.
    real, fake = real.double(), fake.double()
    n = len(real)
    def kernel(x, y):
        return (x @ y.T / x.shape[1] + 1).pow(3)
    def leave_one_within(x):
        k = kernel(x, x)
        k.fill_diagonal_(0)
        return (k.sum() - 2*k.sum(1)) / ((n-1)*(n-2))
    cross = kernel(real, fake)
    leave_cross = (cross.sum()-cross.sum(0)-cross.sum(1)+cross.diag()) / (n-1)**2
    return leave_one_within(real) + leave_one_within(fake) - 2*leave_cross


def compare(root, baseline, method):
    a, b = [torch.load(root / name / "features.pt", map_location="cpu") for name in (baseline, method)]
    assert a["order"] == b["order"]
    torch.testing.assert_close(a["real"], b["real"], atol=0.02, rtol=0.02)
    delta = kid_jackknife(b["real"], b["fake"]) - kid_jackknife(a["real"], a["fake"])
    n = len(delta)
    se = math.sqrt((n-1)/n * (delta-delta.mean()).square().sum().item())
    ma, mb = [json.loads((root / name / "metrics.json").read_text()) for name in (baseline, method)]
    d = mb["kid"] - ma["kid"]
    return {"baseline":ma, "method":mb, "delta_fid":mb["fid_1k"]-ma["fid_1k"], "delta_kid":d,
            "paired_jackknife_95pct_delta_kid":[d-1.96*se, d+1.96*se]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    pairs=[("pft-euler","pft-dual")]
    for encoder in ["dinov2-vit-b","mocov3-vit-b"]:
        pairs.append(tuple(f"sit-xl-2-{encoder}-{m}" for m in ("repa","irepa")))
    print(json.dumps([compare(args.results,a,b) for a,b in pairs],indent=2))
