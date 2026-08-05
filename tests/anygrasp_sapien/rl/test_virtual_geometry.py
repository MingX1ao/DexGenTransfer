import unittest

import numpy as np
import torch

from anygrasp_sapien.rl.action_transform import RobotHandTarget
from anygrasp_sapien.rl.virtual_geometry import (
    VirtualContactEvaluator,
    VirtualGeometryConfig,
)


class FakeRobotModel:
    _device = torch.device("cpu")

    def collision_surface_points(self, **kwargs):
        del kwargs
        return torch.tensor([[[0.0, 0.0, 0.01], [0.1, 0.0, 0.01]]])


class VirtualGeometryTest(unittest.TestCase):
    def test_contact_difference_uses_aligned_query_points(self):
        evaluator = VirtualContactEvaluator(
            FakeRobotModel(),
            config=VirtualGeometryConfig(
                collision_samples_per_geometry=1,
                normal_neighbors=3,
            ),
        )
        points = np.array(
            [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]],
            dtype=np.float32,
        )
        desired = np.array([1.0, 0.8, 0.2, 0.0], dtype=np.float32)
        target = RobotHandTarget(np.zeros(3), np.zeros(3), np.zeros(1), ("joint",))
        result = evaluator.evaluate(
            target, object_points=points, desired_contact=desired
        )
        np.testing.assert_allclose(
            result.contact_error, desired - result.robot_contact, atol=1e-6
        )
        self.assertEqual(result.contact_error.shape, (4,))


if __name__ == "__main__":
    unittest.main()
