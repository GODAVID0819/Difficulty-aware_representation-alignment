"""Collect four final reports without ranking incomplete or unmatched runs."""
import argparse
import base64
import csv
import html
import json
import math
from pathlib import Path

from fourway import METHODS


def collect(root, run_id, steps=100000, control_steps=50000):
    rows, hashes, training_hashes = [], set(), set()
    reference = json.loads((Path(__file__).with_name('reference_50000.json')).read_text())
    for index, (method, experiment) in enumerate(METHODS):
        folder = root / f"{run_id}-main-{index}"
        if not (folder / "suite.json").is_file():
            return dict(status="pending", waiting_for=method)
        suite = json.loads((folder / "suite.json").read_text())
        if suite["status"] == "failed":
            return dict(status="failed", method=method, source=str(folder), error=suite.get("error", suite.get("runs")))
        if suite["status"] != "passed":
            return dict(status="pending", waiting_for=method)
        target_step = control_steps if index == 3 else steps
        expected_samples = 1000 if index == 3 else 10000
        if suite["settings"]["steps"] != target_step:
            raise ValueError("Final training budgets differ")
        settings = suite["settings"]
        if settings["effective_batch_size"] != 64:
            raise ValueError("Effective training batches differ")
        if experiment:
            run = suite["runs"][experiment]
            if run["status"] != "passed" or run["exit_code"] != 0 or run.get("resume"):
                raise ValueError("Four-way screen requires successful fresh runs")
            summary = json.loads((folder / run["summary"]).read_text())
            scalars = summary["scalars"]
            n = suite["settings"]["validation_images"]
            for prefix in ["val/", "current/val/"]:
                for tag in [prefix+f"fid-{n}", prefix+"fid_fp32", prefix+"n_metric_samples"]:
                    if scalars[tag]["points"][-1][0] != target_step:
                        raise ValueError("Final FP32 evaluation missing")
                if scalars[prefix+"fid_fp32"]["last"] != 1 or scalars[prefix+"n_metric_samples"]["last"] != n:
                    raise ValueError("Incomplete FP32 validation")
            if method in {"hard", "hard-unscaled"}:
                expected_normalization = int(method == "hard-unscaled")
                expected_weight = .125 if expected_normalization else .5
                if (scalars["train/alignment_full_grid_normalization"]["last"] != expected_normalization or
                    scalars["train/alignment_effective_weight"]["last"] != expected_weight):
                    raise ValueError("Hard control used the wrong objective")
            current, ema = (scalars[p+f"fid-{n}"]["last"] for p in ["current/val/", "val/"])
            images = {key: str(folder / experiment / summary["images"][tag]) for key, tag in
                      [("current", "current/val/fake/samples"), ("ema", "val/fake/samples")]}
            digest = run["validation_sha256"]
            elapsed = run["elapsed_seconds"]
        else:
            if suite["exit_code"] != 0 or suite["optimizer_updates"] != target_step or suite.get("source_step"):
                raise ValueError("Original REPA must be a successful fresh run")
            final = suite["evaluations"][-1]
            n = 1000 * suite["settings"]["samples_per_class"]
            if any(final[key]["step"] != target_step or final[key]["fid_fp32"] != 1 or
                   final[key]["n_metric_samples"] != n for key in ["current", "ema"]):
                raise ValueError("Original REPA final FP32 evaluation missing")
            current, ema = (final[key]["fid"] for key in ["current", "ema"])
            images = {key: str(folder / final[key]["sample_grid"]) for key in ["current", "ema"]}
            digest, elapsed = suite["validation_sha256"], suite["elapsed_seconds"]
        if not all(Path(p).is_file() for p in images.values()):
            raise ValueError("Final sample grids missing")
        if not all(math.isfinite(v) for v in [current, ema, elapsed]):
            raise ValueError("Non-finite final metric or timing")
        if n != expected_samples:
            raise ValueError("Evaluation sample budget differs from the approved protocol")
        training = json.loads((folder / experiment / 'training_manifest.json' if experiment else folder / 'training_manifest.json').read_text())
        if training['samples'] != 1281167:
            raise ValueError("Incomplete ImageNet training split")
        training_hashes.add(training['inventory_sha256'])
        if index < 3:
            hashes.add(digest)
        elif digest != reference['validation_sha256']:
            raise ValueError("Control validation differs from the historical 50k cohort")
        rows.append(dict(method=method, current_fid=current, ema_fid=ema, images=images,
                         steps=target_step, validation_images=n, elapsed_hours=elapsed / 3600))
    if len(hashes) != 1 or len(training_hashes) != 1:
        raise ValueError("Four-way validation manifests differ")
    return dict(status="passed", steps=steps, validation_sha256=hashes.pop(),
                training_sha256=training_hashes.pop(), runs=rows,
                control_50000=dict(run=rows[-1], reference=reference,
                    note="Compare the control only with FID-1000 at50k; never rank it against FID-10000 at100k. Historical RNG/data-order restart differs."))


def write_report(output, result):
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["status"] != "passed":
        return
    with (output / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "steps", "current_fid", "ema_fid", "validation_images", "elapsed_hours"])
        writer.writeheader()
        for row in result["runs"]:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    parts = ['<!doctype html><meta charset="utf-8"><title>Four-way generation results</title>',
             '<style>body{font:16px system-ui;margin:30px}img{max-width:100%}.samples{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}td,th{padding:8px;border:1px solid #ccc}</style>',
             '<h1>Patch Forcing / original REPA / hard / hard-unscaled</h1>',
             '<p>First three:100k updates and identical10000-image evaluation. Fourth:50k updates and historical1000-image evaluation. BF16 generation, FP32 FID. '
             'Original REPA uses official SiT and image-level timesteps; PFT uses patchwise timesteps. '
             'Shared VAE/input transforms and batch64 are controlled adaptations, not an exact paper-scale reproduction. '
             'Single-seed screening does not establish statistical significance. Do not compare FID values across different sample budgets.</p>',
             '<h2>100k updates / FID-10000</h2><table><tr><th>Method</th><th>Current FID</th><th>EMA FID</th><th>Hours</th></tr>']
    for row in result["runs"][:3]:
        parts.append(f"<tr><td>{html.escape(row['method'])}</td><td>{row['current_fid']:.4f}</td><td>{row['ema_fid']:.4f}</td><td>{row['elapsed_hours']:.2f}</td></tr>")
    parts.append('</table>')
    parts.append('<h2>50k updates / FID-1000: control versus historical runs</h2><table><tr><th>Method</th><th>Current FID</th><th>EMA FID</th></tr>')
    control = result['control_50000']
    row = control['run']
    parts.append(f"<tr><td>hard-unscaled (fresh)</td><td>{row['current_fid']:.4f}</td><td>{row['ema_fid']:.4f}</td></tr>")
    for name, old in control['reference']['runs'].items():
        parts.append(f"<tr><td>{html.escape(name)} (historical continuation)</td><td>{old['current_fid1000']:.4f}</td><td>{old['ema_fid1000']:.4f}</td></tr>")
    parts.append('</table><p>' + html.escape(control['note']) + '</p>')
    for weights in ["current", "ema"]:
        parts.append('<h2>' + weights + '</h2><div class="samples">')
        for row in result['runs']:
            encoded = base64.b64encode(Path(row['images'][weights]).read_bytes()).decode()
            parts.append('<div><h3>' + html.escape(row['method']) + f" ({row['steps']} updates, {row['validation_images']} evaluation images)" + '</h3><img src="data:image/png;base64,' + encoded + '"></div>')
        parts.append('</div>')
    (output / 'report.html').write_text('\n'.join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--control-steps", type=int, default=50000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.root, args.run_id, args.steps, args.control_steps)
    write_report(args.output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] == 'passed' else 2 if result['status'] == 'pending' else 1)
