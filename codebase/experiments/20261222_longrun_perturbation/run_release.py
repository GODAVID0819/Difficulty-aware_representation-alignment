"""Evaluate the published SiT and RAE releases with the same paired probe."""
import gc
import os
import torch

from ledger import config, imported, book
from official_sit import sit_xl, vae_codec
from weights import check_weights
from adapters import ready, rae_dit, rae_codec
from probe import run_model, probe, scenes, load_pair


@torch.no_grad()
def dog_first(c, model, codec, device):
    # Preserve the original image ID, scene, noise streams and sharding.
    idx = c["classes"].index(207)
    for s in c["seeds"]:
        job = ("sit_release","photo",idx,s,0.55)
        if book.read(c,job) is not None:
            continue
        photo,digest = load_pair([207],device)
        assert digest == [c["images"]["207"]]
        rgb,roi = scenes(c,photo[0],"photo",idx)
        rows,png = probe(c,model,codec,rgb,roi,idx,s,job[-1])
        book.store(c,job,rows,png)
        assert book.read(c,job) is not None
        print("Dog preview saved",job,flush=True)


def main():
    c = config()
    assert c["sig"] == os.environ["RUN_SIGNATURE"]
    check_weights()
    torch.backends.cuda.matmul.allow_tf32=c["tf32"]
    torch.backends.cudnn.allow_tf32=c["tf32"]
    device=torch.device("cuda")
    for m in c["models"]:
        if m=="rae" and c["mode"]=="reuse-rae" and not all(book.read(c,j) for j in book.tasks(c,[m])):
            imported(c)
        if all(book.read(c,j) for j in book.tasks(c,[m])):
            continue
        if m=="rae" and c["mode"]!="rerun-both":
            raise RuntimeError("Missing imported RAE shard")
        print("Running",m,c["sig"],flush=True)
        model=ready(sit_xl() if m=="sit_release" else rae_dit(),device)
        codec=ready(vae_codec() if m=="sit_release" else rae_codec(),device)
        if m=="sit_release":
            dog_first(c,model,codec,device)
        run_model(c,m,model,codec,device)
        del model,codec
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()

