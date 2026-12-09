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
        for start in range(64*rank,5000,64*world):
            p = out/f"features-{start:05}.npy"
            if not p.exists():
                images = np.load(out/f"rgb-{start:05}.npy")
                vals = session.run(pool,{rgb:images}).reshape(len(images),2048)
                tmp = p.with_suffix(".partial.npy")
                np.save(tmp,vals)
                tmp.replace(p)

extract(0, 1)
