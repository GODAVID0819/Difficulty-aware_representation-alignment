"""Collect the six fixed-input shuffle and residual diagnoses."""
import argparse
import csv
import json
from pathlib import Path


def report(directory: Path) -> None:
    """Input: Six per-model JSON files and their common validation class IDs.
    Output: Summary CSV and completion JSON with paired differences against vanilla.
    Function: Check sample alignment and subtract per-image residual scores before averaging.
    """
    rows = []
    models = ("Vanilla SiT", "DINOv2", "PE-Core-G", "REPA SiT", "iREPA SiT", "LDS-supervised SiT")
    base = json.loads((directory/"Vanilla SiT.json").read_text())
    for model in models:
        result = json.loads((directory/f"{model}.json").read_text())
        if result["class_ids"] != base["class_ids"] or result["template_images"] != 128:
            raise ValueError(f"Mismatched images or template for {model}")
        pairs = zip(result["per_image"]["residual"], base["per_image"]["residual"], strict=True)
        delta = sum(x-y for x,y in pairs)/len(base["class_ids"])
        rows.append(dict(model=model, **result["means"], residual_minus_vanilla=delta))
    with (directory/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory/"done.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
