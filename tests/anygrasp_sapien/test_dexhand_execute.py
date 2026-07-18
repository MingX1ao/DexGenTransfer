from __future__ import annotations

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from anygrasp_sapien.control.dexhand_execute import (
    _apply_deadband_and_norm_limit,
    _interpolate_pose,
    _smoothstep,
)


class DexHandPoseTrajectoryTest(unittest.TestCase):
    def test_smoothstep_eases_both_ends(self):
        self.assertEqual(float(_smoothstep(0.0)), 0.0)
        self.assertEqual(float(_smoothstep(1.0)), 1.0)
        self.assertLess(float(_smoothstep(0.1)), 0.1)
        self.assertGreater(float(_smoothstep(0.9)), 0.9)

    def test_pose_interpolation_uses_short_rotation_path(self):
        start = np.eye(4, dtype=np.float32)
        target = np.eye(4, dtype=np.float32)
        target[:3, 3] = [0.2, -0.1, 0.3]
        target[:3, :3] = Rotation.from_euler("z", 170, degrees=True).as_matrix()

        midpoint = _interpolate_pose(start, target, 0.5)

        np.testing.assert_allclose(midpoint[:3, 3], [0.1, -0.05, 0.15], atol=1e-6)
        angle = Rotation.from_matrix(midpoint[:3, :3]).magnitude()
        self.assertAlmostEqual(float(np.rad2deg(angle)), 85.0, places=4)

    def test_vector_limit_preserves_direction(self):
        limited = _apply_deadband_and_norm_limit([3.0, 4.0, 0.0], 0.0, 0.01)
        np.testing.assert_allclose(limited, [0.006, 0.008, 0.0], atol=1e-7)

    def test_deadband_zeros_small_vector(self):
        limited = _apply_deadband_and_norm_limit([1e-4, 0.0, 0.0], 5e-4, 0.01)
        np.testing.assert_array_equal(limited, np.zeros(3, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
