import argparse
from contextlib import ExitStack, redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_alignment import evaluate, train
from diffusion_alignment.data import ImageNetFolderDataset
from diffusion_alignment.models import REPAPatchForcingDiT


class TestVAE(nn.Module):
    def encode(self, images):
        rgb = F.avg_pool2d(images, 2)
        return torch.cat((rgb, rgb.mean(dim=1, keepdim=True)), dim=1) + 0.01 * torch.randn_like(rgb[:, :1])


class TestTeacher(nn.Module):
    def forward(self, images):
        return F.avg_pool2d(images, 4).flatten(2).transpose(1, 2)


class ResumeTests(unittest.TestCase):
    def test_uniform_repa_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            root = Path(tmp)
            train_dir = root / "images"
            for label, color in (("a", "red"), ("b", "blue"), ("c", "green")):
                folder = train_dir / label
                folder.mkdir(parents=True)
                Image.new("RGB", (8, 8), color=color).save(folder / "one.png")

            dataset = partial(ImageNetFolderDataset, expected_classes=3, image_size=8)
            model = partial(REPAPatchForcingDiT, input_size=4, patch_size=2, hidden_size=32,
                            depth=2, num_heads=4, encoder_depth=1, projector_dim=16, z_dim=3, num_classes=3)
            for module in (train, evaluate):
                ctx.enter_context(patch.object(module, "build_model", side_effect=lambda alignment: model()))
                ctx.enter_context(patch.object(module, "FrozenDiffusersVAE", side_effect=lambda path: TestVAE()))
                ctx.enter_context(patch.object(module, "ImageNetFolderDataset", dataset))
            ctx.enter_context(patch.object(train, "DinoV2Teacher", side_effect=lambda *args: TestTeacher()))
            ctx.enter_context(redirect_stdout(StringIO()))

            args = argparse.Namespace(train_dir=train_dir, run_dir=root / "whole", vae="fixture",
                                      alignment="uniform", teacher="fixture", teacher_repo=None,
                                      teacher_weights=None, global_batch_size=4, microbatch_size=2,
                                      lr=1e-4, seed=42, workers=0, checkpoint_every=1, steps=3,
                                      device="cpu", resume=False)
            train.run(args)
            args.run_dir = root / "split"
            args.steps = 1
            train.run(args)
            args.steps = 3
            args.resume = True
            train.run(args)

            whole = torch.load(root / "whole/last.pt", weights_only=True)
            split = torch.load(root / "split/last.pt", weights_only=True)
            torch.testing.assert_close(whole["model"], split["model"], rtol=0, atol=0)
            torch.testing.assert_close(whole["optimizer"]["state"], split["optimizer"]["state"], rtol=0, atol=0)
            self.assertEqual(whole["optimizer"]["param_groups"], split["optimizer"]["param_groups"])
            self.assertEqual(whole["scheduler"], split["scheduler"])
            self.assertEqual(whole["config"], split["config"])
            self.assertEqual(split["step"], 3)
            metrics = evaluate.evaluate(root / "split/last.pt", train_dir, 2, torch.device("cpu"), seed=21)
            self.assertEqual(metrics["images"], 3)
            self.assertEqual(metrics["step"], 3)
            self.assertEqual(set(metrics["by_time"]), {.25, .5, .75})
            for result in metrics["by_time"].values():
                self.assertGreater(result["velocity_mse"], 0)
                self.assertLessEqual(abs(result["difficulty_pearson"]), 1.0)
