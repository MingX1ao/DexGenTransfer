import unittest

import numpy as np

from anygrasp_sapien.rl.action_transform import RobotHandTarget, RobotResidualTransform
from anygrasp_sapien.rl.observation import GraspRlObservation, ObservationPacker


class ObservationPackerTest(unittest.TestCase):
    def test_packs_centered_contact_points_and_compact_state(self):
        transform = RobotResidualTransform(
            joint_names=("joint",), joint_limits=np.array([[0.0, 2.0]], dtype=np.float32)
        )
        observation = GraspRlObservation(
            object_query_points=np.array([[0.25, 0.0, 0.0], [0.75, 0.0, 0.0]]),
            contact_error=np.array([0.2, -0.3]),
            robot_target=RobotHandTarget(
                root_translation=np.array([0.75, 0.0, 0.0]),
                root_orientation=np.array([np.pi, 0.0, 0.0]),
                joints=np.array([1.0]),
                joint_names=("joint",),
            ),
            object_bbox_center=np.array([0.25, 0.0, 0.0]),
            object_bbox_extent=np.array([0.1, 0.2, 0.3]),
        )
        packer = ObservationPacker(transform, query_point_count=2)
        packed = packer.pack(observation)
        self.assertEqual(packed.dtype, np.float32)
        self.assertEqual(packed.size, 18)
        np.testing.assert_allclose(
            packed,
            [0, 0, 0, 0.2, 1, 0, 0, -0.3, 1, 0, 0, 1, 0, 0, 0, 0.2, 0.4, 0.6],
        )
        self.assertEqual(packer.contract()["schema_version"], 2)


if __name__ == "__main__":
    unittest.main()
