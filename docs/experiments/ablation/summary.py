"""Regenerate summary.csv from the original EMA FID records."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = [(2025, 27264917, 27409400), (1002025, 27264918, 27409401)]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def collect():
    scores = {}
    reference = None
    for seed, source, job in RUNS:
        paired = ROOT.parent / "paired" / str(source)
        branch = ROOT / str(job)
        base, plan = (read(p / "plan.json") for p in (paired, branch))
        assert plan["source_job"] == source and plan["source_step"] == 20000
        assert plan["source_arm"] == "dual_low" and plan["source_hash"] == base["code"]
        ids = read(branch / "indices.json")["fid"]
        assert ids == read(paired / "indices.json")["fid"] and len(set(ids)) == 10000
        signature = (ids, base["code"], plan["code"], plan["coefficients"])
        assert reference is None or reference == signature
        reference = signature
        for config in (base, plan):
            assert config["seed"] == seed and not config["smoke"]
            assert config["weights"] == "EMA" and config["nfe"] == 50
        for step in (20000, 50000, 100000):
            runs = [paired]
            if step == 50000:
                runs.append(branch)
            if step == 100000:
                runs.append(branch / "fixed")
            for folder in runs:
                result = read(folder / f"fid-{step}.json")
                assert result["seed"] == seed and result["step"] == step
                assert result["samples"] == 10000 and not result["smoke"]
                if folder != paired:
                    for arm, value in result["historical"].items():
                        assert scores[step, arm][seed] == value
                for arm, value in result["fid"].items():
                    sub = folder
                    if folder == branch:
                        sub = branch / ("fixed" if arm == "fixed" else "extra")
                    assert read(sub / f"fid-{step}-{arm}.json")["fid"] == value
                    scores.setdefault((step, arm), {})[seed] = value
    return scores


if __name__ == "__main__":
    data = collect()
    with (ROOT / "summary.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step", "arm", "seed_2025", "seed_1002025", "mean_fid", "mean_minus_dual_low"])
        for (step, arm), values in sorted(data.items()):
            a, b = values[2025], values[1002025]
            mean = (a + b) / 2
            delta = mean - sum(data[step, "dual_low"].values()) / 2
            writer.writerow([step, arm, a, b, mean, delta])
