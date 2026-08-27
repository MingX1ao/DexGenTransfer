"""Evaluate the frozen Panda gripper PPO on one paired YCB scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as iio
import numpy as np
import torch

import mani_skill.envs  # noqa: F401
import gripper2dex.task  # noqa: F401
from gripper2dex.algo.ppo import ActorCritic
from gripper2dex.scripts.eval_hybrid_sharpa import (
    _configure_top_aligned_object_support,
    _set_paired_ycb_scene,
)
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env-id", default="PickSpecificSingleYCB-v1")
    parser.add_argument("--obj-id", "--ids", dest="obj_id", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--ppo-arm-action-scale", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if not 0.0 < args.ppo_arm_action_scale <= 1.0:
        raise ValueError("--ppo-arm-action-scale must be in (0, 1]")
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"--checkpoint not found: {args.checkpoint}")


def _flatten_ppo_obs(raw_env) -> torch.Tensor:
    state = raw_env.get_obs()
    if isinstance(state, torch.Tensor):
        return state
    agent = state["agent"]
    extra = state["extra"]
    is_grasped = extra["is_grasped"]
    if is_grasped.ndim == 1:
        is_grasped = is_grasped.unsqueeze(-1)
    return torch.cat(
        [
            agent["qpos"],
            agent["qvel"],
            extra["tcp_pose"],
            extra["goal_pos"],
            is_grasped,
            extra["tcp_to_goal_pos"],
            extra["obj_pose"],
            extra["tcp_to_obj_pos"],
            extra["obj_to_goal_pos"],
        ],
        dim=-1,
    )


def _overview_rgb(raw_env) -> np.ndarray:
    frame = raw_env._get_obs_sensor_data()["overview_camera"]["rgb"]
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.ndim == 4:
        frame = frame[0]
    if np.issubdtype(frame.dtype, np.floating):
        frame = frame * 255.0 if float(frame.max(initial=0.0)) <= 1.0 else frame
    return np.clip(frame, 0, 255).astype(np.uint8)


def main() -> None:
    args = _args()
    _validate_args(args)
    support = _configure_top_aligned_object_support(args.obj_id)
    env = gym.make(
        args.env_id,
        obj_id=args.obj_id,
        robot_uids="panda",
        obs_mode="state_dict",
        control_mode="pd_joint_pos",
        render_mode=None,
        sim_backend="physx_cpu",
        max_episode_steps=args.steps,
        visible_goal_site=True,
        online_grasp_planning=True,
        planning_camera_width=640,
        planning_camera_height=480,
    )
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    raw_env = env.unwrapped
    env.reset(seed=args.seed)
    paired_scene = _set_paired_ycb_scene(
        raw_env,
        obj_id=args.obj_id,
        support_height_m=support["applied_support_height_m"],
    )
    video_path = args.output.parent / "rollout_overview_camera.mp4"
    video_writer = iio.get_writer(
        video_path, fps=20, codec="libx264", quality=8, macro_block_size=None
    )
    video_writer.append_data(_overview_rgb(raw_env))

    policy = ActorCritic(
        type(
            "Spaces",
            (),
            {
                "single_observation_space": gym.spaces.Box(
                    -np.inf, np.inf, (45,), dtype=np.float32
                ),
                "single_action_space": gym.spaces.Box(
                    -np.inf, np.inf, (8,), dtype=np.float32
                ),
            },
        )()
    ).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy.load_state_dict(checkpoint, strict=True)

    success_once = False
    terminated = truncated = False
    for step in range(args.steps):
        obs = _flatten_ppo_obs(raw_env)
        if obs.shape != (1, 45):
            raise RuntimeError(f"expected PPO observation shape (1, 45), got {obs.shape}")
        with torch.no_grad():
            policy_action = policy.get_action(obs.cpu(), deterministic=True)[0].numpy()
        action = policy_action.copy()
        qpos = raw_env.agent.robot.get_qpos()[0, :7].detach().cpu().numpy()
        action[:7] = qpos + np.float32(args.ppo_arm_action_scale) * action[:7]
        action = np.clip(action, env.action_space.low, env.action_space.high)
        _, _, terminated_value, truncated_value, _ = env.step(action.astype(np.float32))
        evaluation = raw_env.evaluate()
        success_once = success_once or bool(evaluation["success"][0].item())
        video_writer.append_data(_overview_rgb(raw_env))
        terminated = bool(np.asarray(terminated_value).item())
        truncated = bool(np.asarray(truncated_value).item())
        if terminated or truncated:
            break

    evaluation = raw_env.evaluate()
    result = {
        "method": "ppo_gripper",
        "checkpoint": str(args.checkpoint),
        "env_id": args.env_id,
        "obj_id": int(args.obj_id),
        "seed": int(args.seed),
        "steps": step + 1,
        "step_budget": int(args.steps),
        "ppo_arm_action_scale": float(args.ppo_arm_action_scale),
        "object_support": support,
        "paired_scene": paired_scene,
        "is_grasped": bool(evaluation["is_grasped"][0].item()),
        "task_success": bool(success_once),
        "final_task_success": bool(evaluation["success"][0].item()),
        "object_to_goal_distance_m": float(
            torch.linalg.norm(evaluation["obj_to_goal_pos"], dim=-1)[0].item()
        ),
        "terminated": terminated,
        "truncated": truncated,
        "video": {"overview_camera": str(video_path)},
    }
    video_writer.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    main()
