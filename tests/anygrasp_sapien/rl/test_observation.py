import unittest

import numpy as np

from anygrasp_sapien.rl.action_transform import RobotHandTarget, RobotResidualTransform
from anygrasp_sapien.rl.observation import GraspRlObservation, ObservationPacker


class ObservationPackerTest(unittest.TestCase):
    def test_packs_fields_in_contract_order(self):
        transform = RobotResidualTransform(
            joint_names=("joint",),
            joint_limits=np.array([[0.0, 2.0]], dtype=np.float32),
        )
        observation = GraspRlObservation(
            condition_feature=np.array([1.0, 2.0]),
            prior_mu=np.array([3.0]),
            prior_logvar=np.array([4.0]),
            normalized_mano_grasp=np.array([5.0, 6.0]),
            robot_target=RobotHandTarget(
                root_translation=np.array([0.5, 0.0, -0.5]),
                root_orientation=np.array([np.pi, 0.0, 0.0]),
                joints=np.array([1.0]),
                joint_names=("joint",),
            ),
            object_bbox_center=np.array([0.25, 0.0, 0.0]),
            object_bbox_extent=np.array([0.1, 0.2, 0.3]),
            selected_point_fraction=0.5,
        )
        packed = ObservationPacker(transform).pack(observation)
        self.assertEqual(packed.dtype, np.float32)
        np.testing.assert_allclose(
            packed,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                1.0, 0.0, -1.0,
                1.0, 0.0, 0.0,
                0.0,
                0.5, 0.0, 0.0,
                0.2, 0.4, 0.6,
                0.5,
            ],
        )


if __name__ == "__main__":
    unittest.main()
