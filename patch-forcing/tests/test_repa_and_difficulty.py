import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def load_module(name):
    path = Path(__file__).resolve().parents[1] / "patch_flow" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


difficulty_error_correlation = load_module("difficulty").difficulty_error_correlation
repa_loss = load_module("repa").repa_loss
patch_weights = load_module("repa").patch_weights
DinoV2Teacher = load_module("repa").DinoV2Teacher
FrozenDiffusersVAE = load_module("first_stage").FrozenDiffusersVAE
SyntheticImageDataset = load_module("synthetic_data").SyntheticImageDataset


class REPALossTests(unittest.TestCase):
    def test_weight_policies_match_budget_within_timestep_groups(self):
        score = torch.arange(32.0).reshape(1, 1, 4, 8).requires_grad_()
        time = torch.arange(32).reshape(1, 32) % 2
        hard, easy, random = (patch_weights(score, time, 1, p) for p in ("hard", "easy", "random"))
        self.assertTrue(torch.equal(hard + easy, torch.full_like(hard, 2)))
        self.assertTrue(torch.equal(hard > 0, score.detach().flatten(1) >= 16))
        for weights in (hard, easy, random):
            self.assertFalse(weights.requires_grad)
            for level in (0, 1):
                self.assertEqual(weights[time == level].mean().item(), 1)
        self.assertIsNone(patch_weights(score, time, 1, "uniform"))
        student = torch.randn(1, 32, 4, requires_grad=True)
        teacher = torch.randn_like(student)
        self.assertTrue(torch.allclose((repa_loss(student, teacher, hard) + repa_loss(student, teacher, easy))/2,
                                       repa_loss(student, teacher)))
        repa_loss(student, teacher, hard).backward()
        self.assertEqual(student.grad[hard == 0].abs().sum().item(), 0)

    def test_cosine_loss_and_gradient(self):
        student = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
        teacher = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        loss = repa_loss(student, teacher)
        self.assertAlmostEqual(loss.item(), -0.5)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertGreater(student.grad.abs().sum().item(), 0)

    def test_rejects_mismatched_patch_grids(self):
        with self.assertRaises(ValueError):
            repa_loss(torch.zeros(1, 256, 768), torch.zeros(1, 196, 768))

    def test_teacher_uses_full_crop_and_stays_frozen(self):
        class FakeEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.config = SimpleNamespace(hidden_size=768)

            def forward(self, pixel_values):
                self.seen = pixel_values
                return SimpleNamespace(last_hidden_state=torch.zeros(pixel_values.shape[0], 257, 768))

        fake_transformers = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=lambda _: FakeEncoder()))
        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            teacher = DinoV2Teacher()
        teacher.train(True)
        tokens = teacher(torch.zeros(2, 3, 256, 256))
        self.assertEqual(tokens.shape, (2, 256, 768))
        self.assertEqual(teacher.encoder.seen.shape, (2, 3, 224, 224))
        self.assertFalse(teacher.encoder.training)
        self.assertFalse(teacher.encoder.weight.requires_grad)


class DifficultyMetricTests(unittest.TestCase):
    def test_perfect_and_inverse_patch_ranking(self):
        target = torch.zeros(1, 1, 4, 4)
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        velocity = values.sqrt().repeat_interleave(2, -2).repeat_interleave(2, -1)[None, None]
        predicted = values.repeat_interleave(2, -2).repeat_interleave(2, -1)[None, None]
        self.assertAlmostEqual(difficulty_error_correlation(velocity, target, predicted, 2).item(), 1.0)
        self.assertAlmostEqual(difficulty_error_correlation(velocity, target, -predicted, 2).item(), -1.0)

    def test_constant_uncertainty_is_finite(self):
        velocity = torch.randn(2, 3, 4, 4)
        target = torch.zeros_like(velocity)
        predicted = torch.zeros(2, 1, 4, 4)
        self.assertEqual(difficulty_error_correlation(velocity, target, predicted, 2).item(), 0.0)


class FirstStageTests(unittest.TestCase):
    def test_hf_vae_applies_latent_scaling_and_stays_frozen(self):
        class FakeVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.config = SimpleNamespace(scaling_factor=0.2)

            def encode(self, images):
                self.encoded_images = images
                latent = torch.ones(images.shape[0], 4, 2, 2)
                return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: latent))

            def decode(self, latents):
                self.decoded_latents = latents
                return SimpleNamespace(sample=torch.zeros(latents.shape[0], 3, 16, 16))

        fake_diffusers = SimpleNamespace(models=SimpleNamespace(AutoencoderKL=SimpleNamespace(
            from_pretrained=lambda _: FakeVAE()
        )))
        with patch.dict(sys.modules, {"diffusers": fake_diffusers, "diffusers.models": fake_diffusers.models}):
            vae = FrozenDiffusersVAE()
        vae.train(True)
        latent = vae.encode(torch.zeros(1, 3, 16, 16))
        self.assertTrue(torch.allclose(latent, torch.full_like(latent, 0.2)))
        decoded = vae.decode(latent)
        self.assertEqual(decoded.shape, (1, 3, 16, 16))
        self.assertTrue(torch.allclose(vae.vae.decoded_latents, torch.ones_like(latent)))
        self.assertFalse(vae.vae.training)
        self.assertFalse(vae.vae.weight.requires_grad)


class SyntheticDataTests(unittest.TestCase):
    def test_deterministic_rgb_and_class_labels(self):
        dataset = SyntheticImageDataset(num_samples=3, image_size=8, num_classes=2, seed=7)
        self.assertEqual(len(dataset), 3)
        first = dataset[0]
        self.assertEqual(first["image"].shape, (3, 8, 8))
        self.assertTrue(torch.equal(first["image"], dataset[0]["image"]))
        self.assertFalse(torch.equal(first["image"], dataset[1]["image"]))
        self.assertGreaterEqual(first["image"].min().item(), -1.0)
        self.assertLessEqual(first["image"].max().item(), 1.0)
        self.assertEqual(dataset[2]["label"], 0)


if __name__ == "__main__":
    unittest.main()
