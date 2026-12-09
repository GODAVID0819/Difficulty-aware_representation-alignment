"""Calculate an interim FID from the first N paired outputs. Reuse ADM features for FID-50k."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import tensorflow.compat.v1 as tf

OUT = Path(__file__).resolve().parent
ADM = OUT.parent/"adm"
sys.path.insert(0,str(ADM))
import evaluator

tf.disable_eager_execution()
os.chdir(ADM)
snapshots = json.loads((OUT/"snapshots.json").read_text())
arm_filter = sys.argv[1] if len(sys.argv) > 1 else "preview"
n = 5000
dest = OUT / "comparison-5k.json"
if arm_filter.startswith("fid20k-"):
    arm = arm_filter.removeprefix("fid20k-")
    snapshots = {arm: snapshots[arm]}
    n = 20000
    dest = OUT / arm / "fid-20k.json"
metric = f"fid{n // 1000}k"
with np.load("reference.npz") as s:
    ref = evaluator.FIDStatistics(s["mu"],s["sigma"])
cfg = tf.ConfigProto(intra_op_parallelism_threads=10,inter_op_parallelism_threads=1)
with tf.Session(config=cfg) as sess:
    rgb = tf.placeholder(tf.float32,[None,None,None,3])
    pool,_ = evaluator._create_feature_graph(rgb)
    results = {}
    while len(results)<len(snapshots):
        count = 0
        for arm,meta in snapshots.items():
            if arm in results:
                continue
            out=OUT/arm
            if not out.is_dir():
                continue
            parts = []
            for start in range(0,n,64):
                f=out/f"features-{start:05}.npy"
                if not f.is_file():
                    images=out/f"rgb-{start:05}.npy"
                    if not images.is_file():
                        break
                    arr=np.load(images)
                    feats=sess.run(pool,{rgb:arr}).reshape(len(arr),2048)
                    tmp=f.with_suffix(".preview.npy")
                    np.save(tmp,feats)
                    tmp.replace(f)
                    count+=1
                parts.append(f)
            if len(parts)==len(range(0,n,64)):
                x=np.concatenate([np.load(f) for f in parts])[:n]
                assert x.shape==(n,2048) and np.isfinite(x).all()
                score=evaluator.FIDStatistics(x.mean(0),np.cov(x,rowvar=False)).frechet_distance(ref)
                results[arm]=dict(step=meta["step"],samples=n,weights="ema",sampler="EulerPF",nfe=100,cfg=1, **{metric:float(score)})
                print(arm,results[arm],flush=True)
        if not count and len(results)<len(snapshots):
            time.sleep(15)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(results.items(),key=lambda item:item[1][metric])),indent=2,allow_nan=False))
    tmp.replace(dest)
