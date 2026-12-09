import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from diffusion_alignment.flow import denoising_losses, interpolate, sample_patch_times
from diffusion_alignment.models import REPAPatchForcingDiT, SiT
from diffusion_alignment.repa import repa_loss
from diffusion_alignment.train import sample_indices
from diffusion_alignment.training import BatchSize, optimizer_update


class BackboneTests(unittest.TestCase):
    def test_pft_checkpoint_features_and_gradient(self):
        cfg = dict(input_size=4, patch_size=2, hidden_size=32, depth=2, num_heads=4,
                   num_classes=3, projector_dim=16, z_dim=8, encoder_depth=1)
        model = REPAPatchForcingDiT(**cfg).eval()
        clean = torch.randn(2, 4, 4, 4)
        t = sample_patch_times(2, 4, "cpu")
        self.assertTrue(((t >= 0) & (t <= 1)).all())
        x, target = interpolate(clean, torch.randn_like(clean), t, 2)
        labels = torch.tensor([0, 2])
        v, logvar, z = model(x, t, labels, return_z=True, return_uncertainty=True)
        self.assertEqual(z.shape, (2, 4, 8))
        self.assertEqual(logvar.shape, (2, 1, 4, 4))
        mse, nll = denoising_losses(v, target, logvar)
        (mse + .01*nll + .5*repa_loss(z, torch.randn_like(z))).backward()
        self.assertGreater(model.projector[-1].weight.grad.norm().item(), 0)
        self.assertGreater(model.final_layer.linear.weight.grad.norm().item(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.pt"
            torch.save(model.state_dict(), path)
            second = REPAPatchForcingDiT(**cfg).eval()
            second.load_state_dict(torch.load(path, weights_only=True), strict=True)
            torch.testing.assert_close(second(x, t, labels, return_z=True)[1], z)

    def test_patch_order_and_nll_detaches_velocity(self):
        clean = torch.ones(1, 4, 4, 4)
        t = torch.tensor([[0., .25, .5, 1.]])
        x, target = interpolate(clean, torch.zeros_like(clean), t, 2)
        torch.testing.assert_close(x[0, 0, ::2, ::2], t.view(2, 2))
        velocity = torch.zeros_like(clean, requires_grad=True)
        logvar = torch.ones(1, 1, 4, 4, requires_grad=True)
        _, nll = denoising_losses(velocity, target, logvar)
        nll.backward()
        self.assertIsNone(velocity.grad)
        self.assertGreater(logvar.grad.norm().item(), 0)

    def test_sit_backbone_and_block_features(self):
        model = SiT(input_size=4, hidden_size=32, num_heads=4, depth=2, encoder_depth=1,
                    z_dims=[], num_classes=3).eval()
        x = torch.randn(2, 4, 4, 4)
        t, y = torch.rand(2), torch.tensor([0, 2])
        velocity, projected, _ = model(x, t, y)
        self.assertEqual(velocity.shape, x.shape)
        self.assertEqual(projected, [])
        self.assertEqual(model.forward_features(x, t, y, encoder_depths=[1])[0].shape, (2, 4, 32))

    def test_effective_batch_is_one_optimizer_update(self):
        self.assertEqual(BatchSize(256, 16).accumulation_steps, 16)
        with self.assertRaises(ValueError):
            BatchSize(255, 16)
        x = torch.randn(8, 3)
        full = nn.Linear(3, 1)
        accumulated = nn.Linear(3, 1)
        accumulated.load_state_dict(full.state_dict())
        for model, micro in ((full, 8), (accumulated, 2)):
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            batches = iter({"image": b} for b in x.split(micro))
            optimizer_update(model, opt, batches, BatchSize(8, micro),
                             lambda b: model(b["image"]).square().mean())
            self.assertEqual(opt.state[model.weight]["step"].item(), 1)
        torch.testing.assert_close(full.weight, accumulated.weight)
        torch.testing.assert_close(full.bias, accumulated.bias)
        stream = list(sample_indices(9, 0, 24, seed=100))
        self.assertEqual(list(sample_indices(9, 8, 24, seed=100)), stream[8:])


if __name__ == "__main__":
    unittest.main()
