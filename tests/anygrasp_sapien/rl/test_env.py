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


class FakeRuntime:
    def run(self, scene_points):
        return SimpleNamespace(
            object_points=np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]]),
            object_center=np.array([0.05, 0.1, 0.15]),
            condition_feature=np.array([1.0, 2.0]),
            prior_mu=np.array([3.0]),
            prior_logvar=np.array([4.0]),
            normalized_mano_grasp=np.zeros(51),
            robot_trans=np.array([0.0, 0.0, 0.2]),
            robot_global_orient=np.zeros(3),
            robot_joints=np.array([0.5]),
            robot_joint_names=["joint"],
            retarget_fit_error={"landmark": 0.0},
            metadata={
                "segmentation_selected_point_count": 5,
                "segmentation_input_point_count": 10,
            },
        )


class GraspGeneratorEnvTest(unittest.TestCase):
    def test_runs_one_terminal_macro_action(self):
        calls = []

        def executor(env, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                initial_object_height=0.0,
                final_object_height=0.1,
                is_grasping_after_close=True,
                is_grasping_after_lift=True,
                execution_status="completed",
                failure_reason=None,
            )

        transform = RobotResidualTransform(
            joint_names=("joint",),
            joint_limits=np.array([[0.0, 1.0]]),
        )
        env = GraspGeneratorEnv(
            simulation_env=FakeSimulationEnv(),
            scene_points_fn=lambda env, observation: np.zeros((8, 3)),
            generator_runtime=FakeRuntime(),
            action_transform=transform,
            executor=executor,
            condition_feature_size=2,
            prior_size=1,
        )
        observation, info = env.reset(seed=7)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(info["seed"], 7)
        next_observation, reward, terminated, truncated, info = env.step(
            np.zeros(transform.action_size)
        )
        np.testing.assert_array_equal(next_observation, observation)
        self.assertEqual(calls[0]["config"].lift_height_m, 0.10)
        self.assertFalse(hasattr(calls[0]["config"], "contract_steps"))
        execution_contract = env.contract()["execution"]
        self.assertEqual(
            execution_contract["mode"],
            "free_hand_spawn_at_generated_root_direct_target",
        )
        self.assertNotIn("contract_steps", execution_contract)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])
        self.assertEqual(reward, 14.0)

    def _make_env(self, executor):
        transform = RobotResidualTransform(
            joint_names=("joint",), joint_limits=np.array([[0.0, 1.0]])
        )
        return GraspGeneratorEnv(
            simulation_env=FakeSimulationEnv(),
            scene_points_fn=lambda env, observation: np.zeros((8, 3)),
            generator_runtime=FakeRuntime(),
            action_transform=transform,
            executor=executor,
            condition_feature_size=2,
            prior_size=1,
        )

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

    def test_executor_exception_is_structured(self):
        def executor(*_args, **_kwargs):
            raise RuntimeError("controller failed")

        env = self._make_env(executor)
        env.reset(seed=1)
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        self.assertTrue(terminated)
        self.assertEqual(info["failure"], "execution_exception")
        self.assertEqual(info["execution_exception"]["type"], "RuntimeError")

    def test_gymnasium_contract(self):
        def executor(*_args, **_kwargs):
            return SimpleNamespace(
                initial_object_height=0.0,
                final_object_height=0.0,
                is_grasping_after_close=False,
                is_grasping_after_lift=False,
                execution_status="completed",
                failure_reason=None,
            )

        check_env(self._make_env(executor), skip_render_check=True)


if __name__ == "__main__":
    unittest.main()
