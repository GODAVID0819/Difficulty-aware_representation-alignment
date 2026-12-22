"""Tiny artificial tensors for the complete measurement path, without a learned model."""
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import records
import report
import study
from adapters import RAEv2Velocity
from paths import generator_for, latent_path


class MeasurementTests(unittest.TestCase):
    def test_raev2_head_selection_time_clamp_and_guidance_interval(self):
        class BothHeads(torch.nn.Module):
            def forward(self, x, t, *, context):
                self.labels = context
                return 3 * torch.ones_like(x), torch.ones_like(x)

        heads = BothHeads()
        times = torch.tensor([.02, .1, .5, .9, 1.])
        z = torch.full((len(times), 2, 3, 3), 4.)
        guide = SimpleNamespace(scale=2., t_min=.1, t_max=.9)
        for ig, expected in [(None, [20., 10., 2., 1/.9, 1.]),
                             (guide, [20., -10., -2., -1/.9, 1.])]:
            velocity = study.predict(RAEv2Velocity(heads, .05, ig), z, times)
            torch.testing.assert_close(velocity, torch.tensor(expected)[:, None, None, None].expand_as(z))
            self.assertTrue((heads.labels == 1000).all())

    def test_raev2_routing(self):
        with patch.object(study, "raev2_dit") as make:
            study.load_denoiser("raev2")
            make.assert_called_once_with(internal_guidance=False)
            make.reset_mock()
            study.load_denoiser("raev2_ig")
            make.assert_called_once_with(internal_guidance=True)

    def test_class_count_and_background(self):
        flat = torch.zeros(1, 1000)
        scores = study.group_scores(flat)
        torch.testing.assert_close(scores[0], torch.tensor([0., .005, .118]), atol=1e-6, rtol=0)
        flat[:, 700] = 35
        self.assertLess(study.group_scores(flat)[0, 1:].sum().item(), 1.e-8)

    def test_intervention_and_report(self):
        def dummy_net(x, t, y):
            self.assertTrue((y == 1000).all())
            return x * t[:, None, None, None], None

        def dummy_classifier(x):
            logits = torch.zeros(len(x), 1000)
            logits[:, 151:269] = x.flatten(1).mean(1, keepdim=True)
            return logits

        a = torch.zeros(3, 8, 8)
        b = torch.ones_like(a)
        cfg = dict(points=3, fraction=.08, norm_control=False, seeds=[17],
                   signature="fixture", denoisers=["vanilla"], pairs=[[281, 159]],
                   noise=[.5], steps=7, final_noise=.04, batch_limit=2)
        key = ("vae", "vanilla", 0, 17, .5)
        tags, clean = latent_path(a, b, [0., .5, 1.], cfg["fraction"],
                                  generator_for(a.device, key[3], 0, 0), False)
        sample = study.paired_continuation(clean, key, cfg, dummy_net)
        together = study.paired_continuation(clean, key, dict(cfg, batch_limit=16), dummy_net)
        torch.testing.assert_close(sample, together)
        classifier = (dummy_classifier, lambda x: x, list(map(str, range(1000))))
        with tempfile.TemporaryDirectory() as folder, patch.object(records, "ROOT", Path(folder)):
            study.record(cfg, key, tags, clean, sample, sample.clamp(0, 1), [], [], classifier)
            item = records.read_shard(cfg, key)
            self.assertIsNotNone(item)
            self.assertTrue(report.effects(item, cfg["points"])["toward_latent_gain"] > 0)
            file = records.target(cfg, key).with_suffix(".png")
            with Image.open(BytesIO(file.read_bytes())) as img:
                self.assertEqual(img.size, (len(clean)*8, 8))


if __name__ == "__main__":
    unittest.main()
