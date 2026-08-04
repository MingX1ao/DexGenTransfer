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

    def test_pregrasp_failure_is_classified_and_penalized(self):
        execution = SimpleNamespace(
            initial_object_height=0.0,
            final_object_height=0.0,
            is_grasping_after_close=False,
            is_grasping_after_lift=False,
            execution_status="rejected_pregrasp_pose",
            failure_reason="pregrasp_position_error",
        )
        reward = compute_reward(
            execution,
            action=np.zeros(8),
            retarget_error=0.0,
        )
        self.assertEqual(reward.failure, "pregrasp_pose_failure")
        self.assertEqual(reward.terms["pose_failure"], -2.0)

    def test_grasp_pose_failure_is_classified(self):
        execution = SimpleNamespace(
            initial_object_height=0.0,
            final_object_height=0.0,
            is_grasping_after_close=False,
            is_grasping_after_lift=False,
            execution_status="rejected_grasp_pose",
            failure_reason="grasp_position_not_converged",
        )
        reward = compute_reward(
            execution,
            action=np.zeros(8),
            retarget_error=0.0,
        )
        self.assertEqual(reward.failure, "grasp_pose_failure")

    def test_phase_termination_categories(self):
        for phase, expected in (
            ("approach", "terminated_during_approach"),
            ("close", "terminated_during_close"),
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
