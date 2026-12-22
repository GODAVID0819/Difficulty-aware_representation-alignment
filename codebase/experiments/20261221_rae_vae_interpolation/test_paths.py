"""No data, pretrained weights, network or GPU needed."""
import unittest
import torch
from paths import add_noise, generator_for, latent_path, reverse_sde


def rng(stream):
    return generator_for("cpu", 31, 7, stream)


class PathTests(unittest.TestCase):
    def test_norms_endpoints_and_matched_perturbations(self):
        a, b = torch.randn((2, 3, 4, 5), generator=rng(1))
        grid = [0., 0.3, 1.]
        tags, path = latent_path(a, b, grid, 0.08, rng(2), True)
        self.assertEqual(len(tags), 10)
        torch.testing.assert_close(path[0], a)
        torch.testing.assert_close(path[2], b)
        torch.testing.assert_close(path[1], a * 0.7 + b * 0.3)
        torch.testing.assert_close(path[4].norm(), a.norm() * 0.7 + b.norm() * 0.3)
        for i, source in ((6, a), (8, b)):
            torch.testing.assert_close((path[i] - source).norm(), (path[i+1] - source).norm())

    def test_pairing_and_resumption(self):
        clean = torch.randn((7, 3, 4, 5), generator=rng(3))
        clean[2] = clean[0]

        def run(batch):
            z = add_noise(batch, 0.42, rng(4))
            return reverse_sde(lambda x, t: 0.3 * x, z, 0.42, 6, 0.02, rng(5))

        result = run(clean)
        self.assertTrue(torch.equal(result[0], result[2]))
        self.assertTrue(torch.equal(result, torch.cat([run(clean[:3]), run(clean[3:])])))

    def test_against_reference_sampler(self):
        # One draw per step. Single-item sampling should match the repo iREPA implementation.
        from samplers import euler_maruyama_sampler
        x = torch.randn((1, 2, 3, 4), generator=rng(6))
        def vel(z, ts):
            return 0.7 * z - ts.view(-1, 1, 1, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            ref = euler_maruyama_sampler(lambda z, ts, y: (vel(z, ts),), x, torch.zeros(1), num_steps=7)
        our = reverse_sde(vel, x, 1., 7, 0.04, torch.Generator().manual_seed(123))
        torch.testing.assert_close(our, ref.float())


if __name__ == "__main__":
    unittest.main()
