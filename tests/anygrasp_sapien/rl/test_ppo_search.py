import argparse
import json
from pathlib import Path
import tempfile
import unittest

from anygrasp_sapien.scripts.train.search_grasp_generator_rl_ppo import (
    SearchTrial,
    build_trials,
    summarize_metrics,
)


class PPOSearchTest(unittest.TestCase):
    def test_grid_is_deterministic_cartesian_product(self):
        args = argparse.Namespace(
            learning_rates=[1e-5, 2e-5],
            clip_coefs=[0.1, 0.2],
            target_kls=[0.02],
            entropy_coefs=[0.01],
            residual_anchor_coefs=[0.01],
            max_grad_norms=[0.5],
        )
        trials = build_trials(args)
        self.assertEqual(len(trials), 4)
        self.assertEqual(
            trials[0], SearchTrial(1e-5, 0.1, 0.02, 0.01, 0.01, 0.5)
        )
        self.assertNotEqual(trials[0].name, trials[-1].name)

    def test_summary_rejects_duplicate_update_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            rows = [_row(1, 0.01, 0.1), _row(1, 0.02, 0.2)]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            summary = summarize_metrics(
                path,
                target_kl=0.02,
                expected_updates=2,
                configured_update_epochs=4,
            )
        self.assertFalse(summary["complete"])
        self.assertFalse(summary["valid_update_sequence"])

    def test_stable_metrics_rank_higher_than_excessive_kl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stable = root / "stable.jsonl"
            unstable = root / "unstable.jsonl"
            stable.write_text(json.dumps(_row(1, 0.01, 0.1)) + "\n", encoding="utf-8")
            unstable.write_text(json.dumps(_row(1, 0.20, 0.8)) + "\n", encoding="utf-8")
            stable_summary = summarize_metrics(
                stable,
                target_kl=0.02,
                expected_updates=1,
                configured_update_epochs=4,
            )
            unstable_summary = summarize_metrics(
                unstable,
                target_kl=0.02,
                expected_updates=1,
                configured_update_epochs=4,
            )
        self.assertTrue(stable_summary["complete"])
        self.assertGreater(stable_summary["score"], unstable_summary["score"])


def _row(update, kl, clip):
    return {
        "update": update,
        "episodes": 8,
        "mean_reward": 1.0,
        "success_rate": 0.0,
        "reward_terms": {"grasp_after_close_bonus": 1.0},
        "failure_counts": {"initial_collision": 2, "insufficient_lift": 6},
        "metrics": {
            "losses/approx_kl": kl,
            "losses/clip_fraction": clip,
            "charts/update_epochs": 4 if kl <= 0.02 else 1,
            "charts/kl_early_stop": kl > 0.02,
        },
    }


if __name__ == "__main__":
    unittest.main()
