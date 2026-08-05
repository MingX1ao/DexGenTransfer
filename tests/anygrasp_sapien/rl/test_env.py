import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from anygrasp_sapien.rl.action_transform import RobotResidualTransform
from anygrasp_sapien.rl.grasp_generator_env import GraspGeneratorEnv


class FakeSimulationEnv(gym.Env):
    def reset(self, *, seed=None, options=None):
        return {"rgbd": True}, {"seed": seed}

    def render(self):
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def close(self):
        pass


class FakeRuntime:
    def run(self, scene_points):
        del scene_points
        points = np.array(
            [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], dtype=np.float32
        )
        return SimpleNamespace(
            object_points=points,
            contact_points=points,
            contact_scores=np.array([1.0, 0.5, 0.0, 0.25], dtype=np.float32),
            object_center=np.array([0.05, 0.05, 0.05]),
            robot_trans=np.array([0.0, 0.0, 0.2]),
            robot_global_orient=np.zeros(3),
            robot_joints=np.array([0.5]),
            robot_joint_names=["joint"],
            retarget_fit_error={"weighted_landmark_rmse_m": 0.0},
        )


class FakeGeometry:
    def __init__(self, *, baseline_depth=0.0, corrected_depth=0.0):
        self.depths = [baseline_depth, corrected_depth]

    def evaluate(self, target, *, object_points, desired_contact):
        del target, object_points
        depth = self.depths.pop(0) if len(self.depths) > 1 else self.depths[0]
        error = np.asarray(desired_contact, dtype=np.float32) - 0.1
        return SimpleNamespace(
            contact_error=error,
            max_penetration_depth_m=depth,
            diagnostics=lambda: {"max_penetration_depth_m": depth},
        )

    def contract(self):
        return {"schema_version": 1}


def successful_execution():
    return SimpleNamespace(
        initial_object_height=0.0,
        final_object_height=0.1,
        max_object_height=0.1,
        placement_object_displacement_m=0.0,
        is_grasping_after_close=True,
        is_grasping_after_lift=True,
        execution_status="completed",
        failure_reason=None,
    )


class GraspGeneratorEnvTest(unittest.TestCase):
    def _make_env(self, executor, geometry=None):
        transform = RobotResidualTransform(
            joint_names=("joint",), joint_limits=np.array([[0.0, 1.0]])
        )
        return GraspGeneratorEnv(
            simulation_env=FakeSimulationEnv(),
            scene_points_fn=lambda env, observation: np.zeros((8, 3)),
            generator_runtime=FakeRuntime(),
            action_transform=transform,
            virtual_evaluator=geometry or FakeGeometry(),
            executor=executor,
            query_point_count=4,
        )

    def test_runs_one_validated_terminal_macro_action(self):
        calls = []
        env = self._make_env(lambda env, **kwargs: calls.append(kwargs) or successful_execution())
        observation, info = env.reset(seed=7)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(info["seed"], 7)
        _, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        self.assertEqual(len(calls), 1)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])
        self.assertEqual(reward, 14.0)
        self.assertEqual(
            env.contract()["execution"]["mode"],
            "one_step_virtual_contact_correction_then_free_hand_execution",
        )

    def test_corrected_penetration_does_not_block_executor(self):
        calls = []
        env = self._make_env(
            lambda *_args, **_kwargs: calls.append(True) or successful_execution(),
            FakeGeometry(corrected_depth=0.01),
        )
        env.reset(seed=1)
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        self.assertEqual(calls, [True])
        self.assertTrue(info["success"])

    def test_invalid_action_is_terminal_without_executor_call(self):
        calls = []
        env = self._make_env(lambda *_args, **_kwargs: calls.append(True))
        env.reset(seed=1)
        _, _, terminated, truncated, info = env.step(
            np.full(env.action_space.shape, np.nan, dtype=np.float32)
        )
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["failure"], "invalid_action")
        self.assertEqual(calls, [])

    def test_gymnasium_contract(self):
        check_env(self._make_env(lambda *_args, **_kwargs: successful_execution()), skip_render_check=True)


if __name__ == "__main__":
    unittest.main()
