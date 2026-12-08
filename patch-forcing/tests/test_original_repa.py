"""Exercise the actual pinned upstream model/loss/sampler, without downloads."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import tarfile
import json
import unittest

import torch

PROJECT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("repa_adapter", PROJECT / "hpc/burst/repa_original.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class OriginalREPATests(unittest.TestCase):
    def test_packaged_source_preserves_independent_upstream_and_pin(self):
        sys.path.insert(0, str(PROJECT / "hpc/burst"))
        from run_comparison import snapshot_source
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshot_source(PROJECT, root)
            extracted = root / "extracted"
            with tarfile.open(root / "source.tar.gz") as archive:
                # Source is produced by snapshot_source from this trusted tree.
                archive.extractall(extracted)
            self.assertEqual(adapter.verify_upstream(extracted)["commit"], adapter.verify_upstream()["commit"])
            self.assertTrue((extracted / "hpc/burst/repa_original.py").is_file())

    def test_four_way_plan_is_fresh_and_includes_original_sit_not_pft_repa(self):
        sys.path.insert(0, str(PROJECT / "hpc/burst"))
        from fourway import plan
        main = plan(PROJECT, "test")
        self.assertEqual([r["optimizer_updates"] for r in main["runs"]], [100000,100000,100000,50000])
        self.assertEqual([r["validation_images"] for r in main["runs"]], [10000,10000,10000,1000])
        self.assertNotIn("--resume-run", str(main))
        self.assertNotIn("imnet-pft-b-repa'", str(main))
        self.assertIsNone(main['runs'][1]['experiment'])
        self.assertIn("run_repa_original.sh", str(main['runs'][1]['command']))
        smoke = plan(PROJECT, "test", stage="smoke")
        self.assertEqual([r["optimizer_updates"] for r in smoke['runs']], [1002, 2, 1002, 1002])

    def test_collection_waits_and_rejects_wrong_hard_normalization_or_manifest(self):
        sys.path.insert(0, str(PROJECT / "hpc/burst"))
        from compare_fourway import collect
        from fourway import METHODS
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(collect(root, 'test')['status'], 'pending')
            for index, (method, exp) in enumerate(METHODS):
                folder = root / f'test-main-{index}';folder.mkdir()
                target = 50000 if index == 3 else 100000
                n = 1000 if index == 3 else 10000
                settings = dict(steps=target, validation_images=n, effective_batch_size=64, samples_per_class=n//1000)
                suite = dict(status='passed', settings=settings)
                path = folder / exp if exp else folder
                path.mkdir(exist_ok=True)
                (path / 'training_manifest.json').write_text(json.dumps(dict(samples=1281167, inventory_sha256='same-training')))
                for name in ['current', 'ema']:
                    Image.new('RGB', (8, 8)).save(path / f'{name}.png')
                if exp:
                    scalars = {}
                    for prefix in ['val/', 'current/val/']:
                        for tag, value in [(f'fid-{n}', 150.), ('fid_fp32', 1), ('n_metric_samples', n)]:
                            scalars[prefix+tag] = dict(last=value, points=[[target,value]])
                    if method.startswith('hard'):
                        scalars['train/alignment_full_grid_normalization'] = dict(last=int(method=='hard-unscaled'))
                        scalars['train/alignment_effective_weight'] = dict(last=.125 if method=='hard-unscaled' else .5)
                    (path / 'summary.json').write_text(json.dumps(dict(scalars=scalars, images={
                        'val/fake/samples':'ema.png', 'current/val/fake/samples':'current.png'})))
                    legacy = json.loads((PROJECT / 'hpc/burst/reference_50000.json').read_text())
                    suite['runs'] = {exp:dict(status='passed', exit_code=0, elapsed_seconds=10,
                        summary=f'{exp}/summary.json', validation_sha256=legacy['validation_sha256'] if index==3 else 'same')}
                else:
                    suite.update(exit_code=0, source_step=0, optimizer_updates=100000,
                        validation_sha256='same', elapsed_seconds=10, evaluations=[{key:dict(
                            step=target, fid=150., fid_fp32=1, n_metric_samples=n,
                            sample_grid=f'{key}.png') for key in ['current','ema']}])
                (folder / 'suite.json').write_text(json.dumps(suite))
            self.assertEqual(collect(root, 'test')['status'], 'passed')
            final = root / 'test-main-3' / METHODS[3][1] / 'summary.json'
            changed = json.loads(final.read_text())
            changed['scalars']['train/alignment_effective_weight']['last'] = .5
            final.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'wrong objective'):collect(root, 'test')
            changed['scalars']['train/alignment_effective_weight']['last'] = .125
            final.write_text(json.dumps(changed))
            source = root / 'test-main-1/suite.json'
            changed = json.loads(source.read_text());changed['validation_sha256'] = 'different'
            source.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'manifests differ'):collect(root, 'test')

    def test_upstream_sit_loss_and_sampler_train_without_patch_forcing(self):
        _, loss_class, sampler, pin = adapter.load_upstream()
        from models.sit import SiT
        self.assertEqual(pin["commit"], "67f714503e3892f993844aab088ffc5791c92613")
        torch.manual_seed(2025)
        model = SiT(input_size=4, patch_size=2, hidden_size=32, decoder_hidden_size=32, depth=2,
                    encoder_depth=1, num_heads=4, z_dims=[8], projector_dim=16,
                    num_classes=1000, use_cfg=True, fused_attn=False, qk_norm=False)
        ema = __import__('copy').deepcopy(model).requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn(2, 4, 4, 4)
        y = torch.tensor([1, 999])
        targets = [torch.randn(2, 4, 8)]
        denoise, projection = loss_class(prediction="v", path_type="linear", weighting="uniform")(
            model, x, dict(y=y), zs=targets)
        loss = denoise.mean() + .5 * projection
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.projectors.parameters()), 0)
        opt.step(); adapter.update_ema(ema, model)
        model.eval()
        samples = sampler(model, torch.randn_like(x), y, num_steps=2, cfg_scale=1.)
        self.assertEqual(samples.shape, x.shape)
        self.assertTrue(torch.isfinite(samples).all())
        self.assertFalse(any("uncertainty" in n or "selection_calls" in n for n, _ in model.named_parameters()))

    def test_teacher_preprocessing_matches_original_operation_order(self):
        from torchvision.transforms import Normalize
        images = torch.randn(2, 3, 256, 256).clamp(-1, 1)
        raw = (images + 1) * 127.5
        expected = Normalize((.485, .456, .406), (.229, .224, .225))(raw / 255.)
        expected = torch.nn.functional.interpolate(expected, 224, mode="bicubic")
        torch.testing.assert_close(adapter.teacher_pixels(images), expected)


if __name__ == "__main__": unittest.main()
