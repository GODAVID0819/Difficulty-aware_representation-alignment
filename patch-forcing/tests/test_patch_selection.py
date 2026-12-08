import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repa = load("selection_repa", ROOT / "patch-forcing/patch_flow/repa.py")


class SelectionTests(unittest.TestCase):
    def test_weighted_loss_and_gradients_match_explicit_per_patch_coefficients(self):
        torch.manual_seed(13)
        z = torch.randn(2, 256, 4, requires_grad=True)
        targets = torch.randn_like(z)
        logvar = torch.randn(2, 1, 32, 32)
        for mode in ("hard", "random", "uniform"):
            mask, _ = repa.select_patch_mask(logvar, 2, mode)
            loss = repa.repa_loss(z, targets, mask, uniform_share=0.75)
            base = -torch.nn.functional.cosine_similarity(z, targets, dim=-1)
            weights = torch.ones_like(base) if mode == "uniform" else (0.75 + mask.float())
            expected = (base * weights).mean()
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(torch.autograd.grad(loss, z)[0], torch.autograd.grad(expected, z)[0])

    def setUp(self):
        self.scores = torch.arange(4.).reshape(1, 1, 2, 2).repeat_interleave(2, -1).repeat_interleave(2, -2).requires_grad_()

    def test_rank_direction_count_and_detachment(self):
        for mode, expected in (("hard", 3), ("easy", 0)):
            mask, scores = repa.select_patch_mask(self.scores, 2, mode, .25)
            self.assertEqual(mask.sum().item(), 1)
            self.assertEqual(mask.nonzero()[0, 1].item(), expected)
            self.assertFalse(scores.requires_grad)
        mask, _ = repa.select_patch_mask(self.scores, 2, "uniform")
        self.assertTrue(mask.all())

    def test_random_mask_is_reproducible_and_does_not_change_training_rng(self):
        scores = torch.zeros(3, 1, 32, 32)
        state = torch.get_rng_state().clone()
        a, _ = repa.select_patch_mask(scores, 2, "random", .25, 2025)
        b, _ = repa.select_patch_mask(scores, 2, "random", .25, 2026)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.all(a.sum(1) == 64))
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.equal(a, repa.select_patch_mask(scores, 2, "random", .25, 2025)[0]))

    def test_masked_loss_has_no_gradient_on_unselected_tokens_and_normalizes_budget(self):
        student = torch.tensor([[[.3, .7]] * 4], requires_grad=True)
        teacher = torch.tensor([[[1., 0.]] * 4])
        mask, _ = repa.select_patch_mask(self.scores, 2, "hard", .25)
        loss = repa.repa_loss(student, teacher, mask)
        self.assertAlmostEqual(loss.item(), repa.repa_loss(student, teacher).item())
        loss.backward()
        self.assertEqual(student.grad[~mask].abs().sum().item(), 0)
        self.assertGreater(student.grad[mask].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            repa.repa_loss(student, teacher, torch.zeros_like(mask))

    def test_full_grid_normalization_preserves_each_selected_token_gradient(self):
        # Different feature vectors ensure this checks gradient scaling rather
        # than merely reproducing a constant-loss averaging implementation.
        student = torch.tensor([[[.3, .7], [.8, .2], [.2, -.4], [-.1, .9]]], requires_grad=True)
        teacher = torch.tensor([[[1., 0.], [0., 1.], [.5, .5], [.7, .3]]])
        mask = torch.tensor([[False, True, False, False]])
        full = repa.repa_loss(student, teacher)
        selected = repa.repa_loss(student, teacher, mask)
        unscaled = repa.repa_loss(student, teacher, mask, normalization="all")
        grad_full, = torch.autograd.grad(full, student, retain_graph=True)
        grad_selected, = torch.autograd.grad(selected, student, retain_graph=True)
        grad_unscaled, = torch.autograd.grad(unscaled, student)
        torch.testing.assert_close(grad_unscaled[mask], grad_full[mask])
        torch.testing.assert_close(grad_selected[mask], 4 * grad_unscaled[mask])
        self.assertEqual(grad_unscaled[~mask].abs().sum().item(), 0)
        torch.testing.assert_close(unscaled, .25 * selected)
        all_mask = torch.ones_like(mask)
        torch.testing.assert_close(repa.repa_loss(student, teacher, all_mask, "all"), full)
        with self.assertRaises(ValueError): repa.repa_loss(student, teacher, mask, "invalid")

    def test_trainer_warmup_transition_diagnostics_and_checkpoint_counter(self):
        class Parent(torch.nn.Module):
            def __init__(self, model, flow, **kwargs):
                super().__init__()
                self.model, self.flow, self.global_step, self.uncertainty_weight = model, flow, 0, .01
        class Gaussian:
            def __init__(self, mean, std): self.mean, self.std = mean, std
            def nll(self, target): return ((target - self.mean) / self.std).square()
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projector = torch.nn.Identity()
                self.z = torch.nn.Parameter(torch.tensor([[[.3, .7]] * 4]))
                self.logvar = torch.nn.Parameter(self_scores.clone())
            def forward(self, x, **kwargs): return x, self.logvar, self.z
        class Teacher(torch.nn.Module):
            def forward(self, x): return torch.tensor([[[1., 0.]] * 4])
        self_scores = self.scores.detach()
        deps = {"jutils": SimpleNamespace(exists=lambda x: x is not None, freeze=lambda x: x.requires_grad_(False)),
                "patch_flow.repa": repa, "patch_flow.diagonal_gaussian": SimpleNamespace(DiagonalGaussian=Gaussian),
                "patch_flow.trainer": SimpleNamespace(LatentPatchForcingTrainer=Parent, instantiate_if_needed=lambda x: x)}
        with patch.dict(sys.modules, deps):
            trainer_module = load("selection_trainer", ROOT / "patch-forcing/patch_flow/trainer_repa.py")
        flow = SimpleNamespace(patch_size=(2, 2), get_interpolants=lambda x1: (x1, torch.zeros_like(x1), torch.zeros(1, 4)))
        trainer = trainer_module.REPAPatchForcingTrainer(model=Model(), flow=flow, teacher=Teacher(), selection_mode="hard", selection_warmup_steps=1000)
        batch = {"image": torch.ones(1, 1, 4, 4), "latent": torch.ones(1, 1, 4, 4)}
        _, stats = trainer(batch)
        self.assertEqual(stats["selection_count"].item(), 4)
        trainer.global_step = 1000
        loss, stats = trainer(batch)
        self.assertEqual(stats["selection_count"].item(), 1)
        self.assertGreater(stats["selected_difficulty"], stats["unselected_difficulty"])
        loss.backward()
        self.assertEqual(trainer.model.z.grad[:, :3].abs().sum().item(), 0)
        self.assertEqual(trainer.state_dict()["selection_calls"].item(), 2)
        self.assertIn("selection_mask", trainer.pop_selection_images())


class FP32MetricTests(unittest.TestCase):
    def test_production_metric_disables_outer_bfloat16_autocast(self):
        class Sum(torch.nn.Module):
            def __init__(self): super().__init__(); self.register_buffer("total", torch.tensor(0.))
            @property
            def device(self): return self.total.device
            def update(self, value): self.total += value
            def compute(self): return self.total
        class FID(torch.nn.Module):
            def __init__(self, **kwargs): super().__init__(); self.projection = torch.nn.Linear(3, 3)
            def update(self, image, real):
                self.orig_dtype = self.projection(image.float().mean((2, 3))).dtype
            def compute(self): return torch.tensor(123.4567, dtype=self.orig_dtype)
        deps = {"torchmetrics": SimpleNamespace(CatMetric=Sum, SumMetric=Sum),
                "torchmetrics.image.fid": SimpleNamespace(FrechetInceptionDistance=FID),
                "torchmetrics.multimodal.clip_score": SimpleNamespace(CLIPScore=None),
                "jutils.nn": SimpleNamespace(DINOv2=None, preprocess_for_dinov2=None),
                "jutils.nn.metric_kid": SimpleNamespace(kid_features_to_metric=None)}
        with patch.dict(sys.modules, deps):
            metrics = load("fp32_metrics", ROOT / "patch-forcing/patch_flow/metrics.py")
        tracker = metrics.ImageMetricTracker()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            tracker(torch.zeros(2, 3, 8, 8), torch.ones(2, 3, 8, 8))
            result = tracker.aggregate()
        self.assertEqual(tracker.fid.orig_dtype, torch.float32)
        self.assertAlmostEqual(result["fid-2"].item(), 123.4567, places=4)
        self.assertEqual(result["fid_fp32"], 1)


class ExperimentConfigTests(unittest.TestCase):
    def test_unscaled_config_changes_only_the_alignment_normalization(self):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        with initialize_config_dir(config_dir=str(ROOT / "patch-forcing/configs"), version_base=None):
            hard = compose(config_name="config", overrides=["experiment=imnet-pft-b-repa-hard"])
            control = compose(config_name="config", overrides=["experiment=imnet-pft-b-repa-hard-unscaled"])
        self.assertEqual(control.trainer.params.selection_mode, "hard")
        self.assertEqual(control.trainer.params.repa_weight, .5)
        self.assertEqual(control.trainer.params.repa_normalization, "all")
        control.trainer.params.repa_normalization = "selected"
        self.assertEqual(OmegaConf.to_container(control.trainer), OmegaConf.to_container(hard.trainer))

    def test_hydra_composes_five_distinct_matched_methods(self):
        from hydra import compose, initialize_config_dir
        with initialize_config_dir(config_dir=str(ROOT / "patch-forcing/configs"), version_base=None):
            for mode in ("uniform", "hard", "easy", "random"):
                experiment = "imnet-pft-b-repa" + ("" if mode == "uniform" else "-" + mode)
                cfg = compose(config_name="config", overrides=["experiment=" + experiment])
                self.assertEqual(cfg.trainer.params.selection_mode, mode)
                self.assertEqual(cfg.trainer.params.selection_fraction, .25)
                self.assertEqual(cfg.trainer.params.selection_warmup_steps, 1000)

    def test_array_comparison_waits_for_all_five_and_rejects_failed_tasks(self):
        aggregation = load("ablation_aggregation", ROOT / "hpc/burst/compare_ablation.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(aggregation.compare(root, "123")["status"], "pending")
            for index, experiment in enumerate(aggregation.EXPERIMENTS):
                run = root / f"screen-123-{index}-20000"
                (run / experiment).mkdir(parents=True)
                (run / "suite.json").write_text(json.dumps({"status": "passed", "settings": {"steps": 20000}, "runs": {experiment: {"validation_sha256": "same"}}}))
                (run / experiment / "summary.json").write_text(json.dumps({"scalars": {"current/val/fid-1000": {"last": 200-index}}}))
            self.assertEqual(aggregation.compare(root, "123")["status"], "passed")
            self.assertEqual(aggregation.compare(root, "123", 3, 1)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
