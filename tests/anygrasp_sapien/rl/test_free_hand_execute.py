import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from anygrasp_sapien.control.free_hand_execute import (
    FreeHandExecutionConfig,
    execute_free_hand_grasp,
    _pose_matrix,
    _smoothstep,
    _validate_config,
)


class FreeHandExecuteTest(unittest.TestCase):
    def test_generated_root_pose_is_used_directly(self):
        translation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        orientation = np.array([0.0, 0.0, np.pi / 2], dtype=np.float32)
        transform = _pose_matrix(translation, orientation)
        np.testing.assert_allclose(transform[:3, 3], translation)
        np.testing.assert_allclose(
            transform[:3, :3]
            @ np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            atol=1e-6,
        )

    def test_lift_interpolation_has_fixed_endpoints(self):
        self.assertEqual(float(_smoothstep(0.0)), 0.0)
        self.assertEqual(float(_smoothstep(1.0)), 1.0)

    def test_rejects_invalid_placement_guard(self):
        with self.assertRaises(ValueError):
            _validate_config(
                FreeHandExecutionConfig(max_placement_object_displacement_m=0.0)
            )

    def test_lift_uses_corrected_target_without_contract_phase(self):
        target_hand = np.array([0.3, 0.7], dtype=np.float32)
        phase_names = []
        lift_qpos = []
        agent = SimpleNamespace(
            hand_joint_names=["joint_a", "joint_b"],
            controller=SimpleNamespace(),
        )
        env = SimpleNamespace(unwrapped=SimpleNamespace(agent=agent))

        def run_hand_phase(*_args, **kwargs):
            phase_names.append(kwargs["name"])
            return False

        def run_lift_phase(*_args, **kwargs):
            lift_qpos.append(np.asarray(kwargs["hand_qpos"]).copy())
            return False

        with (
            patch(
                "anygrasp_sapien.control.free_hand_execute._map_and_clamp_hand_joints",
                return_value=target_hand,
            ),
            patch("anygrasp_sapien.control.free_hand_execute._set_hand_state"),
            patch(
                "anygrasp_sapien.control.free_hand_execute._run_hand_phase",
                side_effect=run_hand_phase,
            ),
            patch(
                "anygrasp_sapien.control.free_hand_execute._run_root_lift_phase",
                side_effect=run_lift_phase,
            ),
            patch(
                "anygrasp_sapien.control.free_hand_execute._pose_matrix",
                return_value=np.eye(4, dtype=np.float32),
            ),
            patch(
                "anygrasp_sapien.control.free_hand_execute._object_height",
                return_value=0.0,
            ),
            patch(
                "anygrasp_sapien.control.free_hand_execute._object_position",
                return_value=np.zeros(3, dtype=np.float32),
            ),
            patch(
                "anygrasp_sapien.control.free_hand_execute._current_root_world",
                return_value=np.eye(4, dtype=np.float32),
            ),
            patch(
                "anygrasp_sapien.control.free_hand_execute._is_grasping",
                return_value=True,
            ),
        ):
            result = execute_free_hand_grasp(
                env,
                refined_hand_trans_world=np.zeros(3, dtype=np.float32),
                refined_hand_global_orient_world=np.zeros(3, dtype=np.float32),
                refined_hand_joints=target_hand,
                refined_hand_joint_names=["joint_a", "joint_b"],
                object_center_world=np.zeros(3, dtype=np.float32),
                camera_names=[],
            )

        self.assertEqual(phase_names, ["placement_check", "close_hand", "settle"])
        np.testing.assert_array_equal(lift_qpos, [target_hand])
        self.assertTrue(result.is_grasping_after_lift)
        self.assertFalse(hasattr(FreeHandExecutionConfig(), "contract_steps"))


if __name__ == "__main__":
    unittest.main()
