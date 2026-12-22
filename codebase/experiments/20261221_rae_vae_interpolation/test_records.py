"""Exercise file recovery and scheduler decisions with temporary files and fake commands."""
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import records
import report


class JobTests(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.root = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        for f in ("records.py", "queue.sh", "report.py", "adapters.py", "paths.py", "study.py", "worker.sbatch"):
            shutil.copy(records.ROOT / f, self.root / f)
        resources.enter_context(patch.object(records, "ROOT", self.root))
        resources.enter_context(patch.object(report, "ROOT", self.root))
        data = dict(points=3, gpus=1, batch_limit=7, fraction=.08, norm_control=False,
                    denoisers=["vanilla", "repa"], pairs=[[281, 160]], seeds=[99],
                    noise=[.42], final_noise=.04)
        (self.root / "plan.json").write_text(json.dumps(data))
        self.cfg = records.plan()

    def populate(self):
        for task in records.tasks(self.cfg):
            content = b"fake test image"
            rows = []
            for i, tag in enumerate(("linear", "linear", "linear", "cat_toward", "cat_random", "dog_toward", "dog_random")):
                rows.append(dict(path=tag, alpha=i/2 if tag == "linear" else None,
                                 dog_minus_cat=i-1, cat_mass=.1, dog_mass=.2,
                                 latent_in_rms=1., output_shift=.3, input_shift=.1, rgb_shift=.4))
            records.save_shard(self.cfg, task, content, rows=rows, input_sha256=["a", "b"], sources=[])

    def test_partial_write_and_corruption(self):
        self.assertFalse(records.complete(self.cfg))
        self.populate()
        self.assertTrue(records.complete(self.cfg))
        report.main()
        self.assertTrue((self.root / "private/gallery.html").exists())
        self.assertEqual(len((self.root / "results/paths.csv").read_text().splitlines()), 29)
        task = next(records.tasks(self.cfg))
        path = records.target(self.cfg, task)
        path.with_suffix(".png").write_bytes(b"torn image")
        self.assertFalse(records.complete(self.cfg))
        self.assertEqual(sum(records.read_shard(self.cfg, t) is None for t in records.tasks(self.cfg)), 1)
        path.write_bytes(b"{")
        self.assertIsNone(records.read_shard(self.cfg, task))

    def test_corrupted_score_and_changed_input_pair(self):
        self.populate()
        items = [records.read_shard(self.cfg, t) for t in records.tasks(self.cfg)]
        items[-1]["input_sha256"][0] = "wrong_image"
        with self.assertRaisesRegex(ValueError, "Different input"):
            report.aggregate(self.cfg, items)
        task = next(records.tasks(self.cfg))
        path = records.target(self.cfg, task)
        data = json.loads(path.read_text())
        data["rows"][0]["dog_minus_cat"] += 1
        records.save_json(path, data)
        self.assertIsNone(records.read_shard(self.cfg, task))

    def test_clean_and_noisy_gain_use_different_denominators(self):
        self.populate()
        items = [records.read_shard(self.cfg, t) for t in records.tasks(self.cfg)]
        _, pairs, _, _ = report.aggregate(self.cfg, items)
        for row in pairs:
            self.assertAlmostEqual(row["random_latent_gain"], 3.)
            self.assertAlmostEqual(row["random_gain_from_noisy"], 3. / (1-row["noise"]))
            self.assertAlmostEqual(row["excess_margin_minus_direct"], 0.)

    def test_paired_raev2_guidance_has_one_decoder_and_separate_contrast(self):
        data = dict(self.cfg, denoisers=["vanilla", "repa", "rae", "raev2", "raev2_ig"],
                    seeds=[99, 101], noise=[.3, .6])
        data.pop("signature")
        records.save_json(self.root / "plan.json", data)
        self.cfg = records.plan()
        jobs = list(records.tasks(self.cfg))
        self.assertEqual(len(jobs), (3 + 5 * 2) * 2)
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(sum(t[:2] == ("raev2", "direct") for t in jobs), 2)
        self.populate()
        for t in jobs:
            if t[1] == "raev2_ig":
                self.assertIn(("raev2", "raev2", *t[2:]), jobs)
                rows = records.read_shard(self.cfg, t)["rows"]
                rows[2]["dog_minus_cat"] += t[-1]
                records.save_shard(self.cfg, t, b"img", rows=rows, input_sha256=["a","b"], sources=[])
        report.main()
        for name in ("raev2_ig_minus_unguided", "repa_minus_vanilla"):
            with (self.root / f"results/{name}.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            for r in rows:
                expected = float(r["noise"]) if "ig" in name else 0.
                self.assertAlmostEqual(float(r["endpoint_margin_gap"]), expected)

    def test_forbid_unpaired_ig_or_duplicate_tasks(self):
        for names in (["raev2_ig"], ["raev2", "raev2"]):
            records.save_json(self.root / "plan.json", dict(self.cfg, denoisers=names))
            with self.assertRaises(ValueError):
                records.plan()

    def test_trajectory_chart_includes_all_linear_paths(self):
        self.populate()
        data = [records.read_shard(self.cfg, t) for t in records.tasks(self.cfg)]
        svg = ET.fromstring(report.trajectory_chart(data))
        lines = svg.findall(".//{*}polyline")
        self.assertEqual(len(lines), len(data))
        self.assertEqual(len(svg.findall(".//{*}circle")), len(data) * self.cfg["points"])
        self.assertEqual(lines[0].attrib["points"], "50.000,238.000 327.500,132.000 605.000,26.000")

    def test_mock_queue(self):
        # Never call Slurm in tests. The mocked tools have exclusive names in a temporary bin.
        commands = {
            "squeue": 'echo "${ACTIVE:-}"',
            "sacct": 'echo "${TERMINAL:-TIMEOUT}"',
            "sshare": 'echo "test_account|test|1"',
            "sbatch": 'echo "$*" >> submit.txt; wc -l < submit.txt',
            "scancel": 'echo "$*" >> cancelled.txt',
        }
        for key, body in commands.items():
            f = self.root / key
            f.write_text("#!/bin/bash\n" + body + "\n")
            f.chmod(0o700)
        script = self.root / "queue.sh"
        script.write_text(script.read_text().replace("/scratch/$USER/miniforge3/bin/python", "python3"))
        def launch(mode, active="", worker=""):
            env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", ACTIVE=active)
            subprocess.run(["bash", "queue.sh", mode, "test_account", "00:01:00", worker],
                           cwd=self.root, check=True, capture_output=True, env=env)
        def count():
            return len((self.root / "submit.txt").read_text().splitlines())
        launch("submit")
        self.assertEqual(count(), 2)
        self.assertIn("--dependency=afterany:1", (self.root / "submit.txt").read_text())
        launch("submit", active="1")
        launch("submit", active="2")
        self.assertEqual(count(), 2)
        launch("monitor", worker="1")
        self.assertEqual(count(), 4)
        launch("monitor", worker="1")
        self.assertEqual(count(), 4)
        self.populate()
        launch("monitor", worker="3")
        self.assertEqual(count(), 4)
        self.assertEqual(len((self.root / "jobs.tsv").read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
