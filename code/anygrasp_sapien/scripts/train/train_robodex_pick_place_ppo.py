from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[4]


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch RoboDex PPO for Panda gripper YCB pick-and-place."
    )
    parser.add_argument(
        "--robodex-root",
        type=Path,
        default=REPO_ROOT / "data/githubRepo/RoboDex",
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--env-id", default="PickSingleYCBToGoalTable-v1")
    parser.add_argument("--reward-mode", default="normalized_dense")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--sim-backend", default="physx_cpu")
    parser.add_argument("--render-backend", default="sapien_cuda")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--num-eval-envs", type=int, default=1)
    parser.add_argument("--episode-steps", type=int, default=300)
    parser.add_argument("--total-timesteps", type=int, default=50_000_000)
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--capture-video", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, forwarded = parser.parse_known_args()
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    return args, forwarded


def build_command(args: argparse.Namespace, forwarded: list[str]) -> list[str]:
    robodex_root = args.robodex_root.expanduser().resolve()
    command = [
        str(args.python.expanduser()),
        str(robodex_root / "train/train_ppo.py"),
        "--env-id",
        args.env_id,
        "--reward-mode",
        args.reward_mode,
        "--control-mode",
        args.control_mode,
        "--sim-backend",
        args.sim_backend,
        "--render-backend",
        args.render_backend,
        "--num-envs",
        str(1 if args.evaluate else args.num_envs),
        "--num-eval-envs",
        str(args.num_eval_envs),
        "--num-steps",
        str(args.episode_steps),
        "--num-eval-steps",
        str(args.episode_steps),
        "--total-timesteps",
        str(args.total_timesteps),
        "--seed",
        str(args.seed),
        "--cuda" if args.cuda else "--no-cuda",
        "--track" if args.track else "--no-track",
        "--capture-video" if args.capture_video else "--no-capture-video",
    ]
    if args.gpu_id is not None:
        command.extend(("--gpu-id", str(args.gpu_id)))
    if args.exp_name is not None:
        command.extend(("--exp-name", args.exp_name))
    if args.evaluate:
        command.append("--evaluate")
    if args.checkpoint is not None:
        command.extend(("--checkpoint", str(args.checkpoint.expanduser().resolve())))
    command.extend(forwarded)
    return command


def validate_launch(args: argparse.Namespace) -> Path:
    robodex_root = args.robodex_root.expanduser().resolve()
    entrypoint = robodex_root / "train/train_ppo.py"
    if not entrypoint.is_file():
        raise FileNotFoundError(f"RoboDex PPO entry point not found: {entrypoint}")
    patch_module = robodex_root / "utils/maniskill_patches.py"
    if not patch_module.is_file():
        raise FileNotFoundError(
            "This RoboDex checkout cannot start train_ppo.py because it is missing "
            f"{patch_module}. Sync a complete RoboDex checkout before training."
        )
    if args.num_envs <= 0 or args.num_eval_envs <= 0:
        raise ValueError("--num-envs and --num-eval-envs must be positive")
    if args.sim_backend == "physx_cpu" and (
        args.num_envs != 1 or args.num_eval_envs != 1
    ):
        raise ValueError(
            "ManiSkill physx_cpu supports only one environment per process. "
            "Use --num-envs 1 --num-eval-envs 1. The current RoboDex PPO CLI "
            "does not implement AsyncVectorEnv multiprocessing."
        )
    if args.episode_steps <= 0 or args.total_timesteps <= 0:
        raise ValueError("--episode-steps and --total-timesteps must be positive")
    if args.gpu_id is not None and args.gpu_id < 0:
        raise ValueError("--gpu-id must be non-negative")
    if args.evaluate and args.checkpoint is None:
        raise ValueError("--evaluate requires --checkpoint")
    if args.checkpoint is not None and not args.checkpoint.expanduser().is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint.expanduser()}")
    return robodex_root


def main() -> None:
    args, forwarded = parse_args()
    command = build_command(args, forwarded)
    print("[RoboDex PPO] " + shlex.join(command), flush=True)
    if args.dry_run:
        return
    robodex_root = validate_launch(args)
    raise SystemExit(subprocess.run(command, cwd=robodex_root, check=False).returncode)


if __name__ == "__main__":
    main()
