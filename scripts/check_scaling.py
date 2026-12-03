"""Offline regression checks for fitting and constructing a course-API submission."""

import json
import math
import unittest
from pathlib import Path

from cs336_scaling.experiment_grid import plan
from cs336_scaling.isoflops import fit_profiles, predict
from cs336_scaling.scaling_law import analyze, final_config, nonembedding, read_b200
from cs336_scaling.schemas import FinalSubmissionRequest


class ScalingTests(unittest.TestCase):
    def test_isoflops(self):
        data = json.loads(Path("data/isoflops_curves.json").read_text())
        minima, fits = fit_profiles(data)
        for m in minima:
            self.assertEqual(m["loss"], min(row["final_loss"] for row in data if row["compute_budget"] == m["compute"]))
        for compute in (1e23, 1e24):
            self.assertAlmostEqual(6 * predict(fits["parameters"], compute) * predict(fits["tokens"], compute) / compute, 1)

    def test_api_pipeline_with_known_law(self):
        configs = plan()
        self.assertEqual(len({c.unique_id for c in configs}), 18)
        self.assertEqual(sum(c.max_runtime_seconds for c in configs), 36000)
        records = [dict(status=dict(status_type="queued")), dict(status=dict(status_type="failed"))]
        for c in configs:
            a = c.architecture_config
            n = nonembedding((a.hidden_size, a.num_hidden_layers))
            d = c.total_train_tokens
            loss = 2 + 0.3 * (n / 1e8)**-.2 + (d / 1e8)**-.4
            loss += .03 if c.optimizer_config.lr_scheduler.peak_value == .001 else 0
            records.append(dict(training_config=c.model_dump(mode="json"), status=dict(
                status_type="completed", val_losses=[12, loss], used_runtime_seconds=2 + d / (8e4 * (n / 1e8)**-.6))))
        rows = read_b200(records)
        self.assertEqual(len(rows), 18)
        report = analyze(rows, "B200", 48 * 3600, 512 * 64 * 4)
        self.assertEqual(report["selected_lr"], .0003)
        self.assertLess(report["train_rmse"], 1e-5)
        holdout = report["held_out"]
        self.assertAlmostEqual(holdout["actual_loss"], holdout["predicted_loss"], places=4)
        sparse = [row for row in rows if (row["width"], row["tokens"]) not in
                  ((384, 2**24), (640, 2**26), (896, 2**28))]
        self.assertIsNone(analyze(sparse, "B200", 172800, 512 * 64 * 4)["held_out"])
        final = FinalSubmissionRequest.model_validate(final_config(report))
        self.assertEqual(final.training_config.max_runtime_seconds, 172800)
        self.assertGreater(final.training_config.total_optimizer_steps, 0)
        self.assertTrue(math.isfinite(final.predicted_final_loss))


if __name__ == "__main__":
    unittest.main()
