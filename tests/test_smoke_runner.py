"""End-to-end smoke tests for the unified CLI runner on a compact 3-D scene."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from uav_research.runtime import configure_single_thread
configure_single_thread()

import run_experiment as runner


class SmokeRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = runner.build_synthetic_demo_scene()

    def test_internal_variants_complete_cleanly(self):
        for method in ("base-pso", "jo-pso", "lr-pso", "lrjo-pso"):
            with tempfile.TemporaryDirectory() as tmp:
                summary = runner.run_single(
                    method=method,
                    scene=self.scene,
                    seed=7,
                    budget=30,
                    population=8,
                    out_dir=Path(tmp) / method,
                )
                self.assertEqual(summary["fe_used"], 30, msg=method)
                self.assertGreaterEqual(summary["K_final"], 1, msg=method)
                self.assertTrue((Path(tmp) / method / "summary.json").is_file())

    def test_external_baselines_complete_cleanly(self):
        for method in ("nsga2", "sao-mpso"):
            with tempfile.TemporaryDirectory() as tmp:
                summary = runner.run_single(
                    method=method,
                    scene=self.scene,
                    seed=7,
                    budget=70,
                    out_dir=Path(tmp) / method,
                )
                self.assertEqual(summary["fe_used"], 70, msg=method)
                self.assertTrue((Path(tmp) / method / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
