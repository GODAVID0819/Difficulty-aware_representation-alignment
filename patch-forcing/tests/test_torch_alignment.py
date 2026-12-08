import importlib.util
import json
import shutil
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
            new_root = root / "new"
            for mode in ("hard", "random"):
                old_exp = f"imnet-pft-b-repa-{mode}"
                new_exp = old_exp + "-weighted"
                src = root / f"alignment-17-train-{old_exp}"
                dest = new_root / f"alignment-23-train-{new_exp}"
                shutil.copytree(src / old_exp, dest / new_exp)
                updated = json.loads((src / "suite.json").read_text())
                weighted_run = updated["runs"].pop(old_exp)
                weighted_run["summary"] = f"{new_exp}/summary.json"
                updated["runs"][new_exp] = weighted_run
                (dest / "suite.json").write_text(json.dumps(updated))
                metrics_path = dest / weighted_run["summary"]
                weighted_metrics = json.loads(metrics_path.read_text())
                weighted_metrics["scalars"]["train/alignment_uniform_share"] = {"points": [[100000, 0.75]]}
                metrics_path.write_text(json.dumps(weighted_metrics))
            rows = comparison.collect(new_root, 23, uniform_array=17, reference_root=root)
            self.assertEqual([r["method"] for r in rows], ["hard-weighted", "random-weighted", "uniform"])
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
