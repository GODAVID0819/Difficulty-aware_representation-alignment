"""Checks step-based iteration over a finite training loader."""

import importlib.util
import unittest
from pathlib import Path


module_path = Path(__file__).resolve().parents[1] / "patch_flow" / "loader_utils.py"
spec = importlib.util.spec_from_file_location("loader_utils", module_path)
loader_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader_utils)


class RepeatBatchesTests(unittest.TestCase):
    def test_restarts_finite_loader(self):
        batches = iter(loader_utils.repeat_batches(["a", "b"]))
        self.assertEqual([next(batches) for _ in range(5)], ["a", "b", "a", "b", "a"])

    def test_rejects_empty_loader(self):
        batches = iter(loader_utils.repeat_batches([]))
        with self.assertRaisesRegex(RuntimeError, "no batches"):
            next(batches)


if __name__ == "__main__":
    unittest.main()
