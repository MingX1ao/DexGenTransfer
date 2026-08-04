import unittest
from types import SimpleNamespace

import numpy as np

from anygrasp_sapien.rl.reward import RewardConfig, compute_reward


class RewardTest(unittest.TestCase):
    def test_success_uses_ten_centimeter_lift_shaping(self):
        execution = SimpleNamespace(
            initial_object_height=0.2,
            final_object_height=0.3,
            is_grasping_after_close=True,
            is_grasping_after_lift=True,
            execution_status="completed",
            failure_reason=None,
        )
        reward = compute_reward(
            execution,
            action=np.zeros(8),
            retarget_error=0.0,
        )
        self.assertTrue(reward.success)
        self.assertAlmostEqual(reward.terms["lift_progress"], 2.0)
        self.assertAlmostEqual(reward.total, 14.0)

    def test_lift_progress_is_clipped(self):
        execution = SimpleNamespace(
            initial_object_height=0.0,
            final_object_height=0.2,
            is_grasping_after_close=False,
            is_grasping_after_lift=False,
            execution_status="completed",
            failure_reason=None,
        )
        reward = compute_reward(
            execution,
            action=np.zeros(8),
            retarget_error=0.0,
            config=RewardConfig(lift_height_m=0.10),
        )
        self.assertAlmostEqual(reward.terms["lift_progress"], 2.0)

    def test_initial_collision_is_classified_and_penalized(self):
        execution = SimpleNamespace(
            initial_object_height=0.0,
            final_object_height=0.0,
            is_grasping_after_close=False,
            is_grasping_after_lift=False,
            execution_status="initial_collision",
            failure_reason="object_displaced_during_hand_placement",
        )
        reward = compute_reward(
            execution,
            action=np.zeros(8),
            retarget_error=0.0,
        )
        self.assertEqual(reward.failure, "initial_collision")
        self.assertEqual(reward.terms["initial_collision"], -2.0)
        self.assertEqual(reward.terms["lift_progress"], 0.0)

    def test_placement_termination_is_classified(self):
        execution = SimpleNamespace(
            initial_object_height=0.0,
            final_object_height=0.0,
            is_grasping_after_close=False,
            is_grasping_after_lift=False,
            execution_status="terminated_early",
            failure_reason="environment_terminated_or_truncated_during_placement",
        )
        reward = compute_reward(
            execution,
            action=np.zeros(8),
            retarget_error=0.0,
        )
        self.assertEqual(reward.failure, "terminated_during_placement")

    def test_phase_termination_categories(self):
        for phase, expected in (
            ("close", "terminated_during_close"),
            ("lift", "lost_during_lift"),
        ):
            execution = SimpleNamespace(
                initial_object_height=0.0,
                final_object_height=0.0,
                is_grasping_after_close=False,
                is_grasping_after_lift=False,
                execution_status="terminated_early",
                failure_reason=f"environment_terminated_or_truncated_during_{phase}",
            )
            self.assertEqual(
                compute_reward(execution, action=np.zeros(1), retarget_error=0).failure,
                expected,
            )


if __name__ == "__main__":
    unittest.main()
