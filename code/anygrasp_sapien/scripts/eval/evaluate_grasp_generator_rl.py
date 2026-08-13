from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.rl.baseline import load_object_list
from anygrasp_sapien.rl.checkpoint import (
    load_checkpoint,
    runtime_compatibility_contract,
)
from anygrasp_sapien.rl.ppo import PPOTrainer
from anygrasp_sapien.rl.policy import ResidualActorCritic, ResidualPolicyConfig
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path
from anygrasp_sapien.scripts.train.train_grasp_generator_rl import (
    build_rl_contract,
    make_episode_env,
    _resolve_policy_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a residual PPO checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument("--object-list", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument("--env-id", default="AnyGraspDexGraspNetPick-v1")
    parser.add_argument("--hand-type", default="sharpa_wave_right")
    parser.add_argument("--obj-id", type=int, default=0)
    parser.add_argument("--dexgraspnet-mesh-root", type=Path, default=Path("data/githubRepo/DexGraspNet/meshdata"))
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--segmentation-point-count", type=int, default=2048)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--source-max-depth-m", type=float, default=1.0)
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument(
        "--sim-backend",
        default="physx_cpu",
        help="PhysX backend. CPU is the stable default on the validated host.",
    )
    parser.add_argument("--render-backend", default="sapien_cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    add_robodex_to_path(args.robodex_root)
    hand_adapter = get_hand_adapter(args.hand_type)
    runtime = GeneratorRuntime(
        config=GeneratorRuntimeConfig(
            generator_checkpoint=args.generator_checkpoint,
            contact_checkpoint=args.contact_checkpoint,
            segmentation_checkpoint=args.segmentation_checkpoint,
            generator_weights=args.generator_weights,
            segmentation_point_count=args.segmentation_point_count,
            mano_root=args.mano_root,
            hand_assets_root=args.hand_assets_root,
            diffusion_steps=args.diffusion_steps,
            retarget_landmark_fit_steps=args.retarget_landmark_fit_steps,
            device=args.device,
            seed=args.seed,
        ),
        hand_adapter=hand_adapter,
    )
    object_codes = (
        load_object_list(args.object_list) if args.object_list is not None else (None,)
    )
    first_env = make_episode_env(args, runtime, object_codes[0])
    try:
        first_observation, _ = first_env.reset(seed=args.seed)
        contract = build_rl_contract(args, first_env, runtime, hand_adapter, object_codes)
    finally:
        first_env.close()
    policy_device = _resolve_policy_device(args.policy_device)
    saved = load_checkpoint(args.checkpoint, map_location=policy_device)
    policy_config = dict(saved.get("metadata", {}).get("policy", {}))
    policy = ResidualActorCritic(
        first_observation.size,
        contract["action_dim"],
        config=ResidualPolicyConfig(
            hidden_sizes=tuple(policy_config["hidden_sizes"]),
            point_hidden_size=int(policy_config.get("point_hidden_size", 16)),
            point_feature_size=int(policy_config.get("point_feature_size", 32)),
            prior_hidden_size=int(policy_config.get("prior_hidden_size", 64)),
            prior_feature_size=int(policy_config.get("prior_feature_size", 32)),
            hand_hidden_size=int(policy_config.get("hand_hidden_size", 64)),
            hand_feature_size=int(policy_config.get("hand_feature_size", 64)),
            initial_log_std=float(policy_config["initial_log_std"]),
            min_log_std=float(policy_config["min_log_std"]),
            max_log_std=float(policy_config["max_log_std"]),
        ),
    ).to(policy_device)
    trainer = PPOTrainer(policy)
    load_checkpoint(
        args.checkpoint,
        policy=policy,
        expected_contract=runtime_compatibility_contract(contract),
        optimizer=None,
        map_location=policy_device,
    )

    rows = []
    for episode in range(args.episodes):
        object_code = object_codes[episode % len(object_codes)]
        env = make_episode_env(args, runtime, object_code)
        try:
            started_at = time.perf_counter()
            observation, _ = env.reset(seed=args.seed + episode)
            actions = []
            done = False
            while not done:
                output = trainer.act(observation, deterministic=True)
                action = output.action.squeeze(0).cpu().numpy()
                observation, reward, terminated, truncated, info = env.step(action)
                actions.append(action.astype(float).tolist())
                done = bool(terminated or truncated)
            execution = info["execution"]
            rows.append(
                {
                    "episode": episode,
                    "object_code": object_code,
                    "seed": args.seed + episode,
                    "reward": float(reward),
                    "success": bool(info["success"]),
                    "failure": info["failure"],
                    "grasping_after_close": bool(execution.is_grasping_after_close),
                    "initial_object_height": float(execution.initial_object_height),
                    "final_object_height": float(execution.final_object_height),
                    "placement_object_displacement_m": float(
                        execution.placement_object_displacement_m
                    ),
                    "prelift_object_displacement_m": float(
                        execution.prelift_object_displacement_m
                    ),
                    "lift_object_drop_m": float(execution.lift_object_drop_m),
                    "max_object_slip_m": float(execution.max_object_slip_m),
                    "max_finger_contact_impulse": float(
                        execution.max_finger_contact_impulse
                    ),
                    "mean_finger_contact_impulse": float(
                        execution.mean_finger_contact_impulse
                    ),
                    "max_palm_contact_impulse": float(
                        execution.max_palm_contact_impulse
                    ),
                    "sustained_contact_fraction": float(
                        execution.sustained_contact_fraction
                    ),
                    "mean_contact_enclosure": float(
                        execution.mean_contact_enclosure
                    ),
                    "max_contact_penetration_depth_m": float(
                        execution.max_contact_penetration_depth_m
                    ),
                    "object_equivalent_radius_m": float(
                        execution.object_equivalent_radius_m
                    ),
                    "elapsed_s": time.perf_counter() - started_at,
                    "retarget_fit_error": {
                        name: float(value)
                        for name, value in env._generated.retarget_fit_error.items()
                    },
                    "actions": actions,
                }
            )
        finally:
            env.close()
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "contract": contract,
        "episode_count": len(rows),
        "success_count": sum(row["success"] for row in rows),
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "grasp_after_close_rate": sum(row["grasping_after_close"] for row in rows)
        / len(rows),
        "mean_elapsed_s": sum(row["elapsed_s"] for row in rows) / len(rows),
        "mean_final_height_delta_m": sum(
            row["final_object_height"] - row["initial_object_height"] for row in rows
        )
        / len(rows),
        "mean_placement_object_displacement_m": sum(
            row["placement_object_displacement_m"] for row in rows
        )
        / len(rows),
        "mean_prelift_object_displacement_m": sum(
            row["prelift_object_displacement_m"] for row in rows
        )
        / len(rows),
        "mean_lift_object_drop_m": sum(
            row["lift_object_drop_m"] for row in rows
        )
        / len(rows),
        "mean_max_object_slip_m": sum(row["max_object_slip_m"] for row in rows)
        / len(rows),
        "mean_max_finger_contact_impulse": sum(
            row["max_finger_contact_impulse"] for row in rows
        )
        / len(rows),
        "failure_counts": _failure_counts(rows),
        "episodes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "episodes"}, indent=2))


def _failure_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if row["failure"] is not None:
            counts[row["failure"]] = counts.get(row["failure"], 0) + 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    main()
