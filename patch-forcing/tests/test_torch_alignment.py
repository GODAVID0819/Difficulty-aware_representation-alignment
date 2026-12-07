import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("compare_alignment", ROOT / "hpc/torch/compare_alignment.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class AlignmentReportTests(unittest.TestCase):
    def test_compares_only_matching_complete_torch_runs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for mode in ("hard", "random", "uniform"):
                exp = "imnet-pft-b-repa" + ("" if mode == "uniform" else "-" + mode)
                out = root / f"alignment-17-train-{exp}"
                data = out / exp
                data.mkdir(parents=True)
                settings = dict(cluster="torch", steps=100000, validation_images=10000,
                                train_seed=2025, validation_seed=2025, selection_warmup=1000,
                                batch_size=16, grad_accum=4, val_batch_size=32, sample_steps=50,
                                validation_every=10000, checkpoint_every=10000, compare_current_ema=True)
                run = dict(status="passed", exit_code=0, validation_sha256="same", summary=f"{exp}/summary.json")
                suite = dict(status="passed", settings=settings, runs={exp: run})
                (out / "suite.json").write_text(json.dumps(suite))
                training = dict(samples=1281167, classes=list(range(1000)), inventory_sha256="same")
                (data / "training_manifest.json").write_text(json.dumps(training))
                values = {"train/selection_count": 256 if mode == "uniform" else 64,
                          "train/alignment_effective_weight": 0.5}
                for prefix in ("val/", "current/val/"):
                    values.update({prefix + "fid-10000": 50, prefix + "n_metric_samples": 10000,
                                   prefix + "fid_fp32": 1})
                metrics = {"scalars": {key: {"points": [[100000, value]]} for key, value in values.items()}}
                (data / "summary.json").write_text(json.dumps(metrics))

            self.assertEqual([r["method"] for r in comparison.collect(root, 17)], ["hard", "random", "uniform"])
            run["validation_sha256"] = "different"
            (out / "suite.json").write_text(json.dumps(suite))
            with self.assertRaisesRegex(ValueError, "cohort differs"):
                comparison.collect(root, 17)
            run["validation_sha256"] = "same"
            (out / "suite.json").write_text(json.dumps(suite))
            metrics["scalars"]["val/fid-10000"]["points"] = [[90000, 45]]
            (data / "summary.json").write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, "invalid final"):
                comparison.collect(root, 17)
