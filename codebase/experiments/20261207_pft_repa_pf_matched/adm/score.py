"""Run the original ADM pool_3 graph on resumable 64-image shards."""
import json
from pathlib import Path
import sys

import numpy as np
import tensorflow.compat.v1 as tf
import evaluator

tf.disable_eager_execution()
out = Path(sys.argv[1])
cfg = tf.ConfigProto(intra_op_parallelism_threads=5, inter_op_parallelism_threads=1)
def extract(rank, world):
    with tf.Session(config=cfg) as session:
        rgb = tf.placeholder(tf.float32,shape=[None,None,None,3])
        pool,_ = evaluator._create_feature_graph(rgb)
        for start in range(64*rank,50000,64*world):
            p = out/f"features-{start:05}.npy"
            if not p.exists():
                images = np.load(out/f"rgb-{start:05}.npy")
                vals = session.run(pool,{rgb:images}).reshape(len(images),2048)
                tmp = p.with_suffix(".partial.npy")
                np.save(tmp,vals)
                tmp.replace(p)

if sys.argv[2] == "extract":
    extract(int(sys.argv[3]), int(sys.argv[4]))
    sys.exit(0)
x = np.concatenate([np.load(out/f"features-{start:05}.npy") for start in range(0,50000,64)])
assert x.shape==(50000,2048) and np.isfinite(x).all()
with np.load("reference.npz") as s:
    ref = evaluator.FIDStatistics(s["mu"],s["sigma"])
observed = evaluator.FIDStatistics(x.mean(0),np.cov(x,rowvar=False))
value = observed.frechet_distance(ref)
tmp = out/"fid.tmp"
tmp.write_text(json.dumps(dict(fid50k=float(value),samples=50000,nfe=100,cfg=1,weights="ema",
                               reference="VIRTUAL_imagenet256_labeled.npz"),allow_nan=False))
tmp.replace(out/"fid.json")
