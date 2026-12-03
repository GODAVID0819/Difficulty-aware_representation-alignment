"""Checks throughput recovery from the same TensorBoard events training writes."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


module_path = Path(__file__).resolve().parents[2] / "hpc" / "torch" / "summarize_benchmark.py"
spec = importlib.util.spec_from_file_location("summarize_benchmark", module_path)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class BenchmarkSummaryTests(unittest.TestCase):
    def test_reads_steady_wall_time_and_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            logs_root = Path(temp_dir)
            run_dir = logs_root / "nyu-torch" / "imnet-pft-b" / "train" / "2026-11-30" / "123"
            with SummaryWriter(log_dir=str(run_dir)) as writer:
                for step in range(1, 101):
                    writer.add_scalar("train/step_time", 1.5, global_step=step, walltime=1000 + 2 * step)
                    writer.add_scalar("train/loss", 4.0 / step, global_step=step)
                writer.add_scalar("val/elapsed_seconds", 30.0, global_step=100)
                writer.add_scalar("checkpoint/elapsed_seconds", 20.0, global_step=100)
                writer.add_scalar("train/peak_cuda_reserved_gb", 80.0, global_step=100)

            result = summary.read_run(logs_root, "imnet-pft-b", "123", 100)
            self.assertAlmostEqual(result["wall_seconds_per_step"], 2.0)
            self.assertAlmostEqual(result["median_gpu_step_seconds"], 1.5)
            self.assertAlmostEqual(result["validation_seconds"], 30.0)
            self.assertAlmostEqual(result["checkpoint_seconds"], 20.0)
            self.assertAlmostEqual(result["peak_cuda_reserved_gb"], 80.0)
            self.assertGreater(result["initial_loss"], result["final_loss"])


if __name__ == "__main__":
    unittest.main()
