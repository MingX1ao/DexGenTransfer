import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from anygrasp_sapien.rl.action_transform import (
    RobotHandTarget,
    RobotResidualLimits,
    RobotResidualTransform,
)


class RobotResidualTransformTest(unittest.TestCase):
    def setUp(self):
        self.transform = RobotResidualTransform(
            joint_names=("a", "b"),
            joint_limits=np.array([[-1.0, 1.0], [0.0, 2.0]], dtype=np.float32),
            limits=RobotResidualLimits(
                palm_translation_m=0.02,
                palm_rotation_rad=np.pi / 2,
                joint_range_fraction=0.25,
            ),
        )
        self.baseline = RobotHandTarget(
            root_translation=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            root_orientation=np.array([0.0, 0.0, np.pi / 2], dtype=np.float32),
            joints=np.array([0.0, 1.0], dtype=np.float32),
            joint_names=("a", "b"),
        )

    def test_zero_residual_preserves_target(self):
        corrected = self.transform.apply(
            self.baseline, np.zeros(self.transform.action_size, dtype=np.float32)
        )
        np.testing.assert_allclose(corrected.root_translation, self.baseline.root_translation)
        np.testing.assert_allclose(
            Rotation.from_rotvec(corrected.root_orientation).as_matrix(),
            Rotation.from_rotvec(self.baseline.root_orientation).as_matrix(),
            atol=1e-6,
        )
        np.testing.assert_allclose(corrected.joints, self.baseline.joints)

    def test_applies_bounded_pose_and_joint_residual(self):
        corrected = self.transform.apply(
            self.baseline,
            np.array([2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0]),
        )
        np.testing.assert_allclose(
            corrected.root_translation - self.baseline.root_translation,
            [0.02, 0.0, 0.0],
            atol=1e-6,
        )
        relative = Rotation.from_rotvec(corrected.root_orientation) * Rotation.from_rotvec(
            self.baseline.root_orientation
        ).inv()
        np.testing.assert_allclose(relative.as_rotvec(), [0.0, 0.0, np.pi / 2], atol=1e-6)
        np.testing.assert_allclose(corrected.joints, [0.5, 0.5])

    def test_normalizes_joint_positions(self):
        np.testing.assert_allclose(self.transform.normalize_joints([0.0, 1.0]), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
