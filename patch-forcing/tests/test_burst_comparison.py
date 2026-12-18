import hashlib
import io
from contextlib import redirect_stdout
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
# PyTorch2.8 lazily registers compiler/vision operators. Load these before
# patch.dict(sys.modules) restores its snapshot, otherwise their Python modules
# are removed while C++ registrations remain and later imports register twice.
import torch._dynamo
import torchvision
from torch.utils.tensorboard import SummaryWriter


PROJECT = Path(__file__).resolve().parents[2]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selection = load_file("validation_subset", PROJECT / "patch-forcing/patch_flow/validation_subset.py")
validation_context = load_file("validation_context", PROJECT / "patch-forcing/patch_flow/validation_context.py")
export = load_file("burst_export", PROJECT / "hpc/burst/summarize_run.py")
with patch.dict(sys.modules, {"summarize_run": export}):
    comparison = load_file("burst_comparison", PROJECT / "hpc/burst/run_comparison.py")


class BalancedSubsetTests(unittest.TestCase):
    def test_covers_every_class_without_duplicates_and_balances_prefixes(self):
        targets = [label for label in range(1000) for _ in range(3)]
        indices = selection.balanced_validation_indices(targets, 2, 7)
        self.assertEqual(len(indices), len(set(indices)))
        self.assertEqual(len({targets[i] for i in indices[:1000]}), 1000)
        self.assertEqual(len({targets[i] for i in indices[1000:]}), 1000)
        self.assertEqual(indices, selection.balanced_validation_indices(targets, 2, 7))
        self.assertNotEqual(indices, selection.balanced_validation_indices(targets, 2, 8))

    def test_rejects_empty_or_undersized_classes(self):
        for targets, count in (([], 1), ([0, 0, 1], 2), ([0], 0)):
            with self.assertRaises(ValueError):
                selection.balanced_validation_indices(targets, count)

    def test_imagefolder_integration_exports_identical_manifest_and_train_order(self):
        # Replace only the Lightning/Hydra parent; use real images, ImageFolder,
        # transformations and DataLoaders for the integration being tested.
        class Parent:
            def __init__(self, batch_size, val_batch_size, train, validation, num_workers=0):
                self.batch_size, self.val_batch_size, self.num_workers = batch_size, val_batch_size, num_workers
                self.input_datasets = {"train": train, "validation": validation}

            def setup(self, stage=None):
                self.datasets = self.input_datasets.copy()

        package = ModuleType("patch_flow")
        package.__path__ = []
        with patch.dict(sys.modules, {"patch_flow": package,
                                    "patch_flow.dataloader": SimpleNamespace(DataModuleFromConfig=Parent),
                                    "patch_flow.validation_subset": selection}):
            data_module = load_file("overlay_integration", PROJECT / "patch-forcing/patch_flow/imagenet_overlay.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label in ("class-a", "class-b"):
                (root / label).mkdir()
                for i in range(4):
                    Image.new("RGB", (8, 8), (i * 30, 20, 40)).save(root / label / f"{i}.jpg")
            dataset = data_module.ImageNetFolderDataset(str(root), train=False, image_size=8, expected_classes=2)
            first = data_module.ImageNetOverlayDataModule(batch_size=2, val_batch_size=2, train=dataset,
                       validation=dataset, validation_samples_per_class=1)
            first.setup()
            first.expected_training_samples = len(dataset) + 1
            with self.assertRaisesRegex(ValueError, "training images"):
                first.setup()
            first.expected_training_samples = len(dataset)
            first.setup()
            torch.manual_seed(123)
            order_a = torch.cat([batch["label"] for batch in first._train_dataloader()]).tolist()
            second = data_module.ImageNetOverlayDataModule(batch_size=2, val_batch_size=2, train=dataset,
                        validation=dataset, validation_samples_per_class=1)
            second.setup()
            torch.manual_seed(987)
            order_b = torch.cat([batch["label"] for batch in second._train_dataloader()]).tolist()
            self.assertEqual(order_a, order_b)
            self.assertEqual(first.validation_manifest, second.validation_manifest)
            self.assertEqual(sorted(next(iter(first._val_dataloader()))["label"].tolist()), [0, 1])


class ValidationWeightsTests(unittest.TestCase):
    def test_standalone_epoch_end_routes_print_and_dynamic_writer_without_trainer(self):
        class Module:
            global_step = 5000
            def print(self, *args, **kwargs):
                raise RuntimeError("not attached to a Trainer")
            def log(self, *args, **kwargs):
                raise RuntimeError("not attached to a Trainer")
            def on_validation_epoch_end(self):
                self.log("val/loss", torch.tensor(.75), sync_dist=True)
                self.print("Val epoch complete")
        with tempfile.TemporaryDirectory() as directory:
            module = Module()
            with SummaryWriter(directory) as writer:
                active = writer
                validation_context.attach_standalone_logging(module, lambda: active)
                with redirect_stdout(io.StringIO()) as stdout:
                    module.on_validation_epoch_end()
                    active = validation_context.PrefixedWriter(writer, "current/")
                    module.on_validation_epoch_end()
                self.assertEqual(stdout.getvalue().count("Val epoch complete"), 2)
            events = export.EventAccumulator(directory)
            events.Reload()
            for tag in ("val/loss", "current/val/loss"):
                self.assertEqual(events.Scalars(tag)[0].step, 5000)
                self.assertEqual(events.Scalars(tag)[0].value, .75)

    def test_matched_random_inputs_and_restoration_after_error(self):
        module = torch.nn.Module()
        module.ema_model = torch.nn.Linear(2, 2)
        original_ema = module.ema_model
        torch.manual_seed(42)
        before = torch.get_rng_state().clone()
        with validation_context.validation_weights(module, current=False, device=torch.device("cpu")):
            ema_noise = torch.randn(8)
            self.assertIs(module.ema_model, original_ema)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with self.assertRaisesRegex(RuntimeError, "validation failed"):
            with validation_context.validation_weights(module, current=True, device=torch.device("cpu")):
                self.assertIsNone(module.ema_model)
                self.assertTrue(torch.equal(ema_noise, torch.randn(8)))
                raise RuntimeError("validation failed")
        self.assertIs(module.ema_model, original_ema)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_prefix_writer_keeps_current_and_ema_events_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(directory) as writer:
                current = validation_context.PrefixedWriter(writer, "current/")
                writer.add_scalar("val/loss", 2, 100)
                current.add_scalar("val/loss", 1, 100)
                current.add_image("val/fake/samples", np.zeros((3, 8, 8), dtype=np.uint8), 100)
                current.flush()
            events = export.EventAccumulator(directory, size_guidance={"images": 0})
            events.Reload()
            self.assertEqual(events.Scalars("val/loss")[0].value, 2)
            self.assertEqual(events.Scalars("current/val/loss")[0].value, 1)
            self.assertEqual(events.Images("current/val/fake/samples")[0].step, 100)

    def test_validation_image_dispatch_accepts_prefixed_writer(self):
        # Isolate optional Lightning/W&B dependencies, retaining the production
        # logger dispatch and real TensorBoard serialization that failed on GPU.
        class OtherLogger:
            pass

        dependencies = {
            "wandb": SimpleNamespace(),
            "einops": SimpleNamespace(rearrange=lambda image, pattern: image.transpose(2, 0, 1)),
            "jutils": SimpleNamespace(NullObject=type("NullObject", (), {}), ims_to_grid=None),
            "lightning.pytorch.loggers": SimpleNamespace(WandbLogger=OtherLogger, TensorBoardLogger=OtherLogger),
            "patch_flow.validation_context": validation_context,
        }
        with patch.dict(sys.modules, dependencies):
            logger_utils = load_file("patch_flow.log_utils", PROJECT / "patch-forcing/patch_flow/log_utils.py")
        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(directory) as writer:
                current = validation_context.PrefixedWriter(writer, "current/")
                logger_utils.log_image(current, np.zeros((8, 8, 3), dtype=np.uint8),
                                       "val/fake/samples", step=2)
            events = export.EventAccumulator(directory, size_guidance={"images": 0})
            events.Reload()
            self.assertEqual(events.Images("current/val/fake/samples")[0].step, 2)


def make_events(directory, validation_step=100, nonfinite=False, current=False):
    with SummaryWriter(str(directory)) as writer:
        for step in range(1, 101):
            for tag, value in (("step_time", .2), ("flow_loss", 2 / step), ("sigma_loss", 1 / step),
                               ("repa_loss", -.5)):
                writer.add_scalar(f"train/{tag}", value, step, walltime=1000 + step * 3)
        for tag, value in (("train/peak_cuda_allocated_gb", 12), ("train/peak_cuda_reserved_gb", 14),
                           ("val/elapsed_seconds", 30), ("val/difficulty_pearson_t25", .2),
                           ("val/difficulty_pearson_t50", .3), ("val/difficulty_pearson_t75", .4),
                           ("val/n_metric_samples", 1000), ("val/fid-1000", float("nan") if nonfinite else 200)):
            writer.add_scalar(tag, value, validation_step)
        writer.add_scalar("val/fid_fp32", 1, validation_step)
        for tag in ("val/real/samples", "val/fake/samples"):
            writer.add_image(tag, np.full((3, 8, 8), 80, dtype=np.uint8), validation_step)
        if current:
            writer.add_scalar("current/val/fid_fp32", 1, validation_step)
            for tag, value in (("n_metric_samples", 1000), ("loss", 1), ("fid-1000", 180),
                               ("difficulty_pearson_t25", .4), ("difficulty_pearson_t50", .5),
                               ("difficulty_pearson_t75", .6)):
                writer.add_scalar("current/val/" + tag, value, validation_step)
            for tag in ("real", "fake"):
                writer.add_image(f"current/val/{tag}/samples", np.full((3, 8, 8), 90, dtype=np.uint8), validation_step)


class ResultExportTests(unittest.TestCase):
    def test_current_weight_results_are_exported_without_overwriting_ema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_events(root / "events", current=True)
            summary = export.summarize(root / "events", root / "export", 100)
            self.assertEqual(summary["scalars"]["val/fid-1000"]["last"], 200)
            self.assertEqual(summary["scalars"]["current/val/fid-1000"]["last"], 180)
            self.assertEqual(len(summary["images"]), 4)
            self.assertNotEqual(summary["images"]["val/fake/samples"], summary["images"]["current/val/fake/samples"])

    def test_collection_rejects_a_class_biased_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir, destination = root / "events", root / "export"
            log_dir.mkdir()
            destination.mkdir()
            (log_dir / "config.yaml").write_text("{}")
            manifest = {"classes": list(range(1000)), "samples_per_class": 1,
                        "samples": [{"label": 0, "path": f"0/{i}.jpg"} for i in range(1000)]}
            manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            (log_dir / "validation_subset.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, "1000 classes"):
                comparison.collect_run(log_dir, destination, 100, "imnet-pft-b")

    def test_real_tensorboard_export_uses_complete_update_timing_and_valid_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_events(root / "events")
            summary = export.summarize(root / "events", root / "export", 100)
            self.assertAlmostEqual(summary["wall_seconds_per_update"], 3.0)
            self.assertAlmostEqual(summary["scalars"]["train/step_time"]["last"], .2)
            self.assertGreater(summary["scalars"]["train/flow_loss"]["first10_mean"],
                               summary["scalars"]["train/flow_loss"]["last10_mean"])
            for name in summary["images"].values():
                with Image.open(root / "export" / name) as image:
                    self.assertEqual(image.size, (8, 8))
            self.assertTrue((root / "export/metrics.csv").is_file())

    def test_does_not_mark_incomplete_validation_or_nan_results_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_events(root / "incomplete", validation_step=99)
            make_events(root / "nan", nonfinite=True)
            for folder in ("incomplete", "nan"):
                with self.assertRaises(RuntimeError):
                    export.summarize(root / folder, root / "output", 100)

    def test_collection_preserves_checkpoint_and_portable_report_and_bundles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir = root / "events"
            make_events(log_dir)
            (log_dir / "config.yaml").write_text("train_params:\n  max_steps: 100\n")
            manifest = {"seed": 2025, "samples_per_class": 1, "classes": list(range(1000)),
                        "samples": [{"label": label, "path": f"{label}/a.jpg"} for label in range(1000)]}
            manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            (log_dir / "validation_subset.json").write_text(json.dumps(manifest))
            (log_dir / "checkpoints").mkdir()
            (log_dir / "checkpoints/step000100.ckpt").write_bytes(b"test checkpoint payload")
            destination = root / "results/imnet-pft-b-repa"
            destination.mkdir(parents=True)
            collected = comparison.collect_run(log_dir, destination, 100, "imnet-pft-b-repa")
            self.assertEqual((destination.parent / collected["checkpoint"]).read_bytes(), b"test checkpoint payload")
            suite = {"status": "passed", "settings": {"steps": 100},
                     "runs": {"imnet-pft-b-repa": {"status": "passed"}}}
            export.write_report(destination.parent, suite)
            comparison.package_results(destination.parent)
            report = (destination.parent / "report.html").read_text()
            self.assertIn("data:image/png;base64,", report)
            with tarfile.open(destination.parent / "results.tar.gz") as archive:
                self.assertIn("report.html", archive.getnames())
                self.assertFalse(any("checkpoints" in name for name in archive.getnames()))
            with tarfile.open(destination.parent / "checkpoints.tar") as archive:
                self.assertIn("imnet-pft-b-repa/checkpoints/step000100.ckpt", archive.getnames())


if __name__ == "__main__":
    unittest.main()
