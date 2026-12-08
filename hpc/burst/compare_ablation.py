"""Refresh a five-method comparison as each Slurm array task finishes."""
import argparse
import fcntl
import html
import json
from pathlib import Path

EXPERIMENTS = ("imnet-pft-b", "imnet-pft-b-repa", "imnet-pft-b-repa-hard", "imnet-pft-b-repa-easy", "imnet-pft-b-repa-random")


def compare(root, array_id, task_index=None, exit_code=None):
    output = root / f"screen-{array_id}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if task_index is not None:
            (output / f"task-{task_index}.json").write_text(json.dumps({"exit_code": exit_code}))
        runs = {}
        hashes = set()
        for index, experiment in enumerate(EXPERIMENTS):
            directory = root / f"screen-{array_id}-{index}-20000"
            suite_path = directory / "suite.json"
            task = output / f"task-{index}.json"
            run = {"status": "pending", "directory": str(directory)}
            task_failed = task.is_file() and json.loads(task.read_text())["exit_code"] != 0
            if suite_path.is_file():
                suite = json.loads(suite_path.read_text())
                run["status"] = suite["status"]
                if suite["status"] == "passed":
                    if suite["settings"]["steps"] != 20000:
                        raise RuntimeError("Unequal training budgets")
                    summary = json.loads((directory / experiment / "summary.json").read_text())
                    run["metrics"] = {tag: value["last"] for tag, value in summary["scalars"].items()}
                    hashes.add(suite["runs"][experiment]["validation_sha256"])
            if task_failed:
                run["status"] = "failed"
            runs[experiment] = run
        complete = all(run["status"] == "passed" for run in runs.values())
        status = "passed" if complete and len(hashes) == 1 else ("failed" if complete or any(run["status"] == "failed" for run in runs.values()) else "pending")
        result = {"status": status, "array_id": array_id, "runs": runs, "validation_hashes": sorted(hashes)}
        (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        page = ['<!doctype html><meta charset="utf-8"><title>20k patch alignment comparison</title>',
                '<h1>20,000-update comparison</h1><p>FP32 FID; BF16 generation; seed 2025; 1000 validation images. Single-seed screening, not a final convergence claim.</p>',
                '<table border="1"><tr><th>Method</th><th>Status</th><th>Current FID</th><th>Current loss</th><th>Current Pearson t=.5</th><th>EMA FID</th></tr>']
        for experiment, run in runs.items():
            metrics = run.get("metrics", {})
            values = [experiment, run["status"]] + [metrics.get(tag, "—") for tag in ("current/val/fid-1000", "current/val/loss", "current/val/difficulty_pearson_t50", "val/fid-1000")]
            page.append('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in values) + '</tr>')
        page.append('</table>')
        (output / "report.html").write_text('\n'.join(page))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--array-id", required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--exit-code", type=int)
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.array_id, args.task_index, args.exit_code)))
