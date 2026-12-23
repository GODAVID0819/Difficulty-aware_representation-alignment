"""Pinned inference artifacts. Refuse mismatched or silently substituted weights."""
import hashlib
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
REF = ROOT.parent / "20261221_rae_vae_interpolation" / "assets"
BASE = Path(os.getenv("REPRO_WORK", f"/scratch/{os.environ['USER']}/imagenet-repro-dec05")) / "assets"
SIT = ASSETS / "SiT-XL-2-256.pt"
SOURCE = ASSETS / "upstream_sit.py"
SIT_REVISION = "9a43ddf08f80ac7f3525208ce72943e98fe98343"
CODE_REVISION = "cbde832a40b153ccc79603412409da9c9b0c568c"
REMOTE = {
    SIT: f"https://huggingface.co/nyu-visionx/SiT-collections/resolve/{SIT_REVISION}/{SIT.name}",
    SOURCE: f"https://raw.githubusercontent.com/willisma/SiT/{CODE_REVISION}/models.py",
}
DIGESTS = {
    SIT: "e645b5cd82d1d645cfd9b7c96041b56b2a0aa61faed90c0869e79be02ab55aca",
    SOURCE: "677cfa2cf5a7db122abd014d6d92d7ac5f39745f571773a6adcc26c7d2f33d89",
    BASE/"sdvae-ft-mse-f8d4.pt": "db2202ed373c6a28e59f4ab1f9d5043774ac1e71a3cecb3f806cba2f5ca95d0a",
    REF/"dit.pt": "fa5e0b0d4b1977a59908a87ec4c3c8a67ba2372f570028924fac24850f9458ed",
    REF/"decoder.pt": "5fedf7c9660476a709e122cef18385c917532914a23f034388e1c1a52bde2be6",
    REF/"stats.pt": "84ede66def5e6e3f25679334dc89cf63b12aacb99cbf0f5ae7ed4ad3187f7e59",
    REF/"dino/model.safetensors": "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362",
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for buf in iter(lambda: fp.read(8 << 20), b''):
            digest.update(buf)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def check_weights(fetch=False):
    for path, expected in DIGESTS.items():
        if fetch and path in REMOTE and not path.exists():
            ASSETS.mkdir(exist_ok=True)
            tmp = path.with_suffix(path.suffix+".partial")
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "3", "--connect-timeout", "20", "--max-time", "1200",
                            "--continue-at", "-", "-o", str(tmp), REMOTE[path]], check=True)
            verify(tmp, expected)
            tmp.replace(path)
        else:
            verify(path, expected)
        print("Verified", path.name, expected, flush=True)


if __name__ == "__main__":
    check_weights(fetch=True)

