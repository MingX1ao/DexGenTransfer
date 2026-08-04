import unittest

import numpy as np

from anygrasp_sapien.control.free_hand_execute import (
    FreeHandExecutionConfig,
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


if __name__ == "__main__":
    unittest.main()
