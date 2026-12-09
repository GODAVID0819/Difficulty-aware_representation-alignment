"""Stage the public 100K PE students and PE teacher with verified LFS hashes."""
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

assets = Path(os.environ.get("REPRO_WORK", f"/scratch/{os.environ['USER']}/imagenet-repro-dec05")) / "assets"
students = "REPA-E/iREPA-collections"
revision = "f2680c5d6a1cd05d335edb44418ca99d3b0d6b0a"


def stage(repo, rev, entries):
    meta = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}", params={"blobs": "true"}, timeout=60)
    meta.raise_for_status()
    manifest = meta.json()
    files = {item["rfilename"]: item for item in manifest["siblings"]}
    for remote, local in entries:
        info = files[remote]
        path = assets / local
        tmp = path.with_suffix(path.suffix + ".partial")
        expected = info.get("lfs", {}).get("sha256")
        if path.exists():
            assert path.stat().st_size == info["size"]
            if expected:
                with path.open("rb") as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
            continue
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "-C", "-", "-o", str(tmp),
                        f"https://huggingface.co/{repo}/resolve/{manifest['sha']}/{remote}"], check=True)
        assert tmp.stat().st_size == info["size"]
        if expected:
            with tmp.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
        tmp.replace(path)
        print("verified", local, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = []
        for method in ("repa", "irepa"):
            name = f"sit-xl-2-pe-vit-g-{method}"
            base = f"exps_irepa_400k/{name}"
            futures.append(pool.submit(stage, students, revision, [(base + "/args.json", name + ".json"),
                                                                   (base + "/checkpoints/0100000.pt", name + ".pt")]))
        teacher = "PE-Core-G14-448"
        futures.append(pool.submit(stage, "facebook/" + teacher, "main", [(teacher + ".pt", teacher + ".pt")]))
        for future in futures:
            future.result()
