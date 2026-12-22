"""Fetch published artifacts to an experiment-local cache with checksum verification."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile

ASSETS = Path(__file__).resolve().parent / "assets"
RAE_COMMIT = "a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041"
RAEV2_COMMIT = "8a0d238f8dc3b261aba98b217f6c79c0182e8e94"
DINOV3_COMMIT = "94a96ac83c2446f15f9bdcfae23cad3c6a9d4988"
RAEV2_URL = ("https://huggingface.co/nyu-visionx/RAEv2-models/resolve/"
             "9770b7b980fa1875c8e6d65f226c615c0ce908a8/")
RAE_URL = ("https://huggingface.co/nyu-visionx/RAE-collections/resolve/"
           "1be4f03273523431f099a934da4cf1940dc6039f/")
DINO_URL = ("https://huggingface.co/facebook/dinov2-with-registers-base/resolve/"
            "a1d738ccfa7ae170945f210395d99dde8adb1805/")


def fetch(name, url, expected):
    path = ASSETS / name
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    if not path.exists():
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "4", "--connect-timeout", "20", "--max-time", "1800",
                        "--continue-at", "-", "--output", str(tmp), url], check=True)
    source = path if path.exists() else tmp
    with source.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    if not digest.startswith(expected):
        raise ValueError(f"{name}: unexpected sha256 {digest}")
    if source == tmp:
        tmp.replace(path)
    print(name, path.stat().st_size, digest, flush=True)
    return path


def upstream(repository, commit, checksum, keep):
    name = repository.split("/")[-1]
    archive = fetch(f"{name.lower()}-source.tar.gz",
                    f"https://codeload.github.com/{repository}/tar.gz/{commit}", checksum)
    with tarfile.open(archive) as tar:
        for entry in tar:
            relative = entry.name.removeprefix(f"{name}-{commit}/")
            if entry.isfile() and relative.startswith(keep):
                entry.name = relative
                tar.extract(entry, ASSETS / name.lower(), filter="data")


def dependencies():
    upstream("bytetriper/RAE", RAE_COMMIT,
             "411793702b7bedb44b1c7eb76827cc87582ceb98d70ac7cda03956b44eab2db8",
             ("src/stage1/", "src/stage2/", "LICENSE", "configs/decoder/ViTXL/",
              "configs/stage2/sampling/ImageNet256/"))


def fetch_raev2():
    upstream("nanovisionx/RAEv2", RAEV2_COMMIT,
             "50e405dd1532945f8673047883e6e76dbba706a16b96222356db207e1e05f2a3",
             ("src/", "configs/decoder/ViTXL/", "configs/stage2/sampling/", "LICENSE"))
    upstream("facebookresearch/dinov3", DINOV3_COMMIT,
             "764946054bb9f69d16c1dabe94453e5d60a24f9c7231441a1a48d6413f668fa3",
             ("hubconf.py", "dinov3/", "LICENSE"))
    for file, digest in [
        ("encoders/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
         "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"),
        ("stage1/imagenet/dinov3l-k7/stats.pt",
         "40e57d9d38a267dc258043c081094d276382c29ebccc1bd8c38f4dd11e81ba77"),
        ("stage1/imagenet/dinov3l-k7/decoder.pt",
         "779871dc7e81d4c31cc5dc80824760c79b40e4a8b90e0d743d1e79c10d515d87"),
        ("stage2/imagenet/dinov3l-k7/checkpoint.pt",
         "723c56d7fa77ace9613909f7e38cb2386b898608218dc9b52649bb373d513c9a"),
    ]:
        fetch("raev2/pretrained_models/" + file, RAEV2_URL + file, digest)


def fetch_decoder():
    for name, prefix in [("config.json", "6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0"),
                         ("preprocessor_config.json", "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"),
                         ("model.safetensors", "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362")]:
        fetch("dino/" + name, DINO_URL + name, prefix)
    fetch("stats.pt", RAE_URL + "stats/dinov2/wReg_base/imagenet1k/stat.pt",
          "84ede66def5e6e3f25679334dc89cf63b12aacb99cbf0f5ae7ed4ad3187f7e59")
    fetch("decoder.pt", RAE_URL + "decoders/dinov2/wReg_base/ViTXL_n08/model.pt",
          "5fedf7c9660476a709e122cef18385c917532914a23f034388e1c1a52bde2be6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", choices=["code", "decoder", "diffusion", "classifier", "raev2"])
    items = parser.parse_args().artifacts
    if "code" in items:
        dependencies()
    if "raev2" in items:
        fetch_raev2()
    if "classifier" in items:
        fetch("resnet50.pth", "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
              "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca")
    if "decoder" in items:
        fetch_decoder()
    if "diffusion" in items:
        fetch("dit.pt", RAE_URL + "DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt",
              "fa5e0b0d4b1977a59908a87ec4c3c8a67ba2372f570028924fac24850f9458ed")
