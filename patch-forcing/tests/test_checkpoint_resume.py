import copy
import importlib.util
from pathlib import Path
import unittest
import json
import sys
import tempfile
from types import SimpleNamespace

import torch

spec = importlib.util.spec_from_file_location("checkpoint_resume", Path(__file__).resolve().parents[1] / "patch_flow/checkpoint_resume.py")
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


class ContinuationTests(unittest.TestCase):
    def test_rng_restore_accepts_states_mapped_away_from_cpu(self):
        # A device-state wrapper makes the GPU-load contract testable on CPU
        # without initializing CUDA or stubbing the real CPU RNG setter.
        class DeviceState:
            def __init__(self, value): self.value = value
            def cpu(self): return self.value

        state = resume.capture_rng_state()
        expected = torch.randn(3)
        state['torch'] = DeviceState(state['torch'])
        state['cuda'] = [DeviceState(torch.zeros(8, dtype=torch.uint8))]
        from unittest.mock import patch
        with patch.object(torch.cuda, 'set_rng_state_all') as cuda_setter:
            resume.restore_rng_state(state)
        torch.testing.assert_close(torch.randn(3), expected)
        self.assertEqual(cuda_setter.call_args.args[0][0].device.type, 'cpu')

    def test_saved_rng_restores_torch_numpy_and_python_streams(self):
        import random
        import numpy as np
        state = resume.capture_rng_state()
        expected = (torch.randn(3), np.random.randn(3), random.random())
        torch.randn(20); np.random.randn(20); random.random()
        resume.restore_rng_state(state)
        torch.testing.assert_close(torch.randn(3), expected[0])
        np.testing.assert_array_equal(np.random.randn(3), expected[1])
        self.assertEqual(random.random(), expected[2])

    def test_resume_reuses_exported_config_in_hydra_and_rejects_changed_budget(self):
        from omegaconf import OmegaConf
        from hydra import compose, initialize_config_dir
        project = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(project / "hpc/burst"))
        from run_comparison import prepare_resume
        experiment = "imnet-pft-b-repa-hard"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / experiment; source.mkdir(); (source / "checkpoints").mkdir()
            with initialize_config_dir(config_dir=str(project / "patch-forcing/configs"), version_base=None):
                original_cfg = compose(config_name="config", overrides=[f"experiment={experiment}", "train_params.max_steps=20000"])
            original = root / "original.yaml"
            OmegaConf.save(original_cfg, original)
            (source / "config.yaml").write_text(original.read_text())
            checkpoint = source / "checkpoints/step020000.ckpt"
            torch.save(dict(global_step=20000, optimizer_states=[{}], lr_schedulers=[{}],
                            state_dict={"ema_model.weight": torch.ones(1), "selection_calls": torch.tensor(80000)}), checkpoint)
            settings = dict(steps=20000, batch_size=16, grad_accum=4, val_batch_size=8, workers=4,
                            samples_per_class=1, sample_steps=50, selection_warmup=1000)
            (root / "suite.json").write_text(json.dumps(dict(status="passed", settings=settings, runs={experiment:dict(
                status="passed", exit_code=0, checkpoint=f"{experiment}/checkpoints/step020000.ckpt", validation_sha256="same")})))
            args = SimpleNamespace(**{**settings, "steps":50000}, validation_every=5000, checkpoint_every=5000, compare_current_ema=True)
            destination = root / "output"; destination.mkdir()
            config_dir, audit = prepare_resume(source, destination, experiment, args, "extension-test", "new-job")
            with initialize_config_dir(config_dir=str(config_dir), version_base=None): cfg = compose(config_name="resumed")
            old = OmegaConf.load(original)
            for key in ["trainer", "model", "data"]:
                self.assertEqual(OmegaConf.to_container(cfg[key]), OmegaConf.to_container(old[key]))
            self.assertEqual(cfg.train_params.max_steps, 50000)
            self.assertEqual(Path(cfg.resume_checkpoint), checkpoint.resolve())
            self.assertEqual(audit["additional_updates"], 30000)
            # A completed continuation can itself be continued; do not require
            # every source to have started from random initialization.
            OmegaConf.save(cfg, source / 'config.yaml')
            checkpoint50 = source / 'checkpoints/step050000.ckpt'
            torch.save(dict(global_step=50000, optimizer_states=[{}], lr_schedulers=[{}],
                            state_dict={'ema_model.weight':torch.ones(1), 'selection_calls':torch.tensor(199994)}), checkpoint50)
            suite = json.loads((root/'suite.json').read_text())
            suite['settings']['steps'] = 50000
            suite['runs'][experiment]['checkpoint'] = f'{experiment}/checkpoints/step050000.ckpt'
            (root/'suite.json').write_text(json.dumps(suite))
            args.steps = 100000
            args.cluster = "torch"
            chained = root/'chained';chained.mkdir()
            _, audit = prepare_resume(source, chained, experiment, args, 'chain-test', 'new-job2')
            self.assertEqual(audit['source_step'], 50000)
            self.assertEqual(audit['source_selection_calls'], 199994)
            self.assertTrue(OmegaConf.load(chained/'resume_config/resumed.yaml').name.startswith('nyu-torch/'))
            self.assertEqual(audit['additional_updates'], 50000)
            args.sample_steps = 2
            with self.assertRaises(ValueError): prepare_resume(source, destination, experiment, args, "bad", "new-job")

    def test_adam_scheduler_ema_counter_and_next_update_match_uninterrupted(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Linear(2, 1)
                self.ema_model = copy.deepcopy(self.model).requires_grad_(False)
                self.register_buffer("selection_calls", torch.tensor(0))

        def build():
            m = Model(); o = torch.optim.AdamW(m.model.parameters(), lr=.01)
            return m, o, torch.optim.lr_scheduler.StepLR(o, 2, gamma=.7)

        def update(m, o, s):
            o.zero_grad(); m.model(torch.tensor([[1., 2.]])).square().sum().backward(); o.step(); s.step()
            with torch.no_grad():
                for a, b in zip(m.ema_model.parameters(), m.model.parameters()): a.mul_(.9).add_(b, alpha=.1)
                m.selection_calls.add_(4)

        first, opt, scheduler = build()
        for _ in range(3): update(first, opt, scheduler)
        checkpoint = copy.deepcopy(dict(global_step=3, state_dict=first.state_dict(), optimizer_states=[opt.state_dict()], lr_schedulers=[scheduler.state_dict()]))
        other, opt2, scheduler2 = build()
        audit = resume.restore_training_checkpoint(other, opt2, scheduler2, checkpoint)
        self.assertEqual(audit["selection_calls"], 12)
        self.assertEqual(audit["ema_tensors_verified"], 2)
        self.assertEqual(audit["optimizer_step_max"], 3)
        update(first, opt, scheduler); update(other, opt2, scheduler2)
        for name, value in first.state_dict().items(): self.assertTrue(torch.equal(value, other.state_dict()[name]), name)
        self.assertEqual(scheduler.state_dict(), scheduler2.state_dict())

    def test_rejects_missing_scheduler_or_optimizer_state(self):
        m = torch.nn.Linear(1, 1); o = torch.optim.AdamW(m.parameters()); s = torch.optim.lr_scheduler.StepLR(o, 1)
        for checkpoint in [dict(global_step=5, optimizer_states=[]), dict(global_step=5, optimizer_states=[{}], lr_schedulers=[])]:
            with self.assertRaises(ValueError): resume.restore_training_checkpoint(m, o, s, checkpoint)


if __name__ == "__main__": unittest.main()
