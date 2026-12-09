import json
from pathlib import Path
import sys

import numpy as np
from evaluator import FIDStatistics

source, reference, output = map(Path, sys.argv[1:4])
step = int(sys.argv[4])
parts = []
for start in range(0, 5000, 64):
    count = min(64, 5000 - start)
    features = np.load(source / f"features-{start:05}.npy")[:count]
    if features.shape != (count, 2048) or not np.isfinite(features).all():
        raise ValueError(f"Invalid pool_3 features at {source}, index {start}")
    parts.append(features)
features = np.concatenate(parts)
with np.load(reference) as moments:
    real = FIDStatistics(moments["mu"], moments["sigma"])
generated = FIDStatistics(features.mean(0, dtype=np.float64), np.cov(features, rowvar=False))
result = dict(checkpoint_step=step, fid5k=float(generated.frechet_distance(real)), samples=5000,
              weights="EMA", sampler="Euler-Maruyama", steps=250, cfg=1,
              reference="VIRTUAL_imagenet256_labeled.npz")
temp = output.with_suffix(".tmp")
temp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
temp.replace(output)
print(result, flush=True)
