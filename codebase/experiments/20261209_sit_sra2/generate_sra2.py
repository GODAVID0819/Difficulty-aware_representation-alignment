"""Run the paired 100k EMA sampler with the training checkpoint architecture."""
import argparse
from pathlib import Path

from generate_irepa_100k import generate
from sra2_model import build_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    generate(args.snapshot, args.directory, model_factory=build_model)
