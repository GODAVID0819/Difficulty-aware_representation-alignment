"""Compare the four completed 101K online checkpoints against continued vanilla."""
import fcntl
import json
from pathlib import Path


def summarize(parent: Path) -> None:
    """Input: Run directory containing the four fixed-weight subdirectories.
    Output: Writes summary.json once all four 1K continuations and evaluations exist.
    Function: Compare matched FID-1K, KID and per-noise-level diagnostics to lambda zero.
    """
    arms = ("0", "0.01", "0.05", "0.2")
    with (parent / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not all((parent / arm / "done.json").is_file() for arm in arms):
            return
        results = {}
        for arm in arms:
            last = json.loads((parent / arm / "metrics.json").read_text())[-1]
            if last["step"] != 1000:
                raise ValueError(f"Expected 1000 updates for weight {arm}, got {last['step']}")
            score = json.loads((parent / arm / "fid_101k/metrics.json").read_text())
            results[arm] = dict(score, validation=last["validation"],
                                weighted_grad_ratio=last["weighted_grad_ratio"])
        baseline = results["0"]
        for result in results.values():
            result["delta_fid_vs_lambda0"] = result["fid_1k"] - baseline["fid_1k"]
            result["delta_mse_vs_lambda0"] = {t: v["mse"] - baseline["validation"][t]["mse"]
                                             for t, v in result["validation"].items()}
        start = json.loads((parent / "0/fid_100k/metrics.json").read_text())
        tmp = parent / "summary.tmp"
        tmp.write_text(json.dumps({"vanilla_100k": start, "online_101k": results}, indent=2))
        tmp.replace(parent / "summary.json")
