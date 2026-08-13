from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.control.free_hand_execute import FreeHandExecutionConfig
from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.perception.generator_points import (
    build_world_fused_generator_pointcloud,
)
from anygrasp_sapien.perception.rgbd import extract_base_camera_rgbd
from anygrasp_sapien.rl.baseline import load_object_list
from anygrasp_sapien.rl.checkpoint import (
    build_contract,
    file_identity,
    load_checkpoint,
    resume_compatibility_contract,
    save_checkpoint,
)
from anygrasp_sapien.rl.grasp_generator_env import GraspGeneratorEnv
from anygrasp_sapien.rl.distributed import (
    DistributedContext,
    broadcast_int,
    broadcast_module,
    broadcast_object,
    close_distributed,
    gather_objects,
    initialize_distributed,
    shard_episode_indices,
)
from anygrasp_sapien.rl.ppo import (
    PPOConfig,
    PPOTrainer,
    make_rollout_batch,
    seed_everything,
)
from anygrasp_sapien.rl.policy import ResidualActorCritic, ResidualPolicyConfig
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a frozen-backbone residual PPO grasp policy."
    )
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument(
        "--dataset",
        choices=("dexgraspnet", "ycb"),
        default="dexgraspnet",
    )
    parser.add_argument("--env-id", default=None)
    parser.add_argument("--hand-type", default="sharpa_wave_right")
    parser.add_argument("--obj-id", type=int, default=0)
    parser.add_argument("--object-list", type=Path, default=None)
    parser.add_argument(
        "--ycb-obj-ids",
        type=int,
        nargs="+",
        default=None,
        help="YCB numeric object IDs. Defaults to random sampling over all available YCB objects.",
    )
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--dexgraspnet-mesh-root", type=Path, default=Path("data/githubRepo/DexGraspNet/meshdata"))
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--segmentation-point-count", type=int, default=2048)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--source-max-depth-m", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--policy-device", default="auto")
    parser.add_argument(
        "--sim-backend",
        default="physx_cpu",
        help="PhysX backend. CPU is the stable default for this one-env-per-rank path; use physx_cuda after validating the host driver.",
    )
    parser.add_argument("--render-backend", default="sapien_cuda")
    parser.add_argument(
        "--distributed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Infer distributed rollout collection from torchrun by default.",
    )
    parser.add_argument("--dist-backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-updates", type=int, default=1000)
    parser.add_argument("--episodes-per-update", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--update-epochs", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=0.75)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--residual-anchor-coef", type=float, default=0.001)
    parser.add_argument(
        "--hidden-size",
        type=int,
        nargs=2,
        default=(256, 64),
        metavar=("FUSION_HIDDEN", "FUSION_OUTPUT"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/anygrasp_sapien/train_grasp_generator_rl"),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run directory name. Defaults to current time in yyyymmdd_hhmmss format.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _resolve_dataset_args(args)
    if args.dry_run:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.total_updates <= 0 or args.episodes_per_update <= 0:
        raise ValueError("--total-updates and --episodes-per-update must be positive")
    if args.learning_rate < 0.0:
        raise ValueError("--learning-rate must be non-negative")
    if args.target_kl < 0.0:
        raise ValueError("--target-kl must be non-negative")
    if not 0.0 < args.clip_coef < 1.0:
        raise ValueError("--clip-coef must be between 0 and 1")
    if args.update_epochs <= 0 or args.minibatch_size <= 0:
        raise ValueError("--update-epochs and --minibatch-size must be positive")
    if args.max_grad_norm <= 0.0:
        raise ValueError("--max-grad-norm must be positive")
    context = initialize_distributed(args.distributed, backend=args.dist_backend)
    try:
        train(args, context)
    finally:
        close_distributed(context)


def train(args: argparse.Namespace, context: DistributedContext) -> None:
    _configure_rank_devices(args, context)
    seed_everything(args.seed)
    add_robodex_to_path(args.robodex_root)
    run_id = args.run_id
    if run_id is None and context.is_main:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = str(broadcast_object(run_id, context))
    run_dir = args.output_root / run_id
    metrics_path = run_dir / "metrics.jsonl"
    latest_checkpoint_path = run_dir / "latest.pt"
    best_checkpoint_path = run_dir / "best.pt"
    if context.is_main:
        run_dir.mkdir(parents=True, exist_ok=args.resume is not None)
        args_path = run_dir / "args.json"
        if not args_path.exists():
            _write_json(
                args_path,
                {
                    **vars(args),
                    "run_id": run_id,
                    "run_dir": run_dir,
                    "distributed": context.enabled,
                    "rank": context.rank,
                    "world_size": context.world_size,
                },
            )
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
            seed=args.seed + context.rank,
        ),
        hand_adapter=hand_adapter,
    )
    objects = _training_objects(args)
    first_env = make_episode_env(args, runtime, objects[0])
    try:
        first_observation, _ = first_env.reset(seed=args.seed + context.rank)
        contract = build_rl_contract(args, first_env, runtime, hand_adapter, objects)
    finally:
        first_env.close()

    seed_everything(args.seed)
    policy_device = _resolve_policy_device(args.policy_device)
    policy = ResidualActorCritic(
        first_observation.size,
        contract["action_dim"],
        config=ResidualPolicyConfig(
            hidden_sizes=tuple(args.hidden_size),
        ),
    ).to(policy_device)
    trainer = PPOTrainer(
        policy,
        config=PPOConfig(
            learning_rate=args.learning_rate,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            clip_coef=args.clip_coef,
            target_kl=(None if args.target_kl == 0.0 else args.target_kl),
            max_grad_norm=args.max_grad_norm,
            entropy_coef=args.entropy_coef,
            residual_anchor_coef=args.residual_anchor_coef,
        ),
    )
    start_update = 0
    if args.resume is not None and context.is_main:
        payload = load_checkpoint(
            args.resume,
            policy=policy,
            expected_contract=resume_compatibility_contract(contract),
            optimizer=trainer.optimizer,
            map_location=policy_device,
        )
        start_update = int(payload.get("update", 0))
    start_update = broadcast_int(start_update, context)
    broadcast_module(policy, context)
    seed_everything(args.seed + context.rank)

    history = _read_metrics(metrics_path) if context.is_main else []
    best_success_rate, best_update = _best_success(history)
    for update in range(start_update, args.total_updates):
        started_at = time.perf_counter()
        local_rollout = collect_rollout(
            args,
            context,
            update,
            objects,
            runtime,
            trainer,
        )
        gathered = gather_objects(local_rollout, context)
        if context.is_main:
            rollout = merge_rollouts(gathered)
            batch = make_rollout_batch(
                np.asarray(rollout["observations"], dtype=np.float32),
                np.asarray(rollout["actions"], dtype=np.float32),
                np.asarray(rollout["log_probs"], dtype=np.float32),
                np.asarray(rollout["rewards"], dtype=np.float32),
                np.asarray(rollout["dones"], dtype=np.float32),
                np.asarray(rollout["values"], dtype=np.float32),
                gamma=trainer.config.gamma,
                gae_lambda=trainer.config.gae_lambda,
            )
            metrics = trainer.update(batch)
            row = rollout_metrics(
                rollout,
                metrics.as_dict(),
                update=update + 1,
                world_size=context.world_size,
                elapsed_s=time.perf_counter() - started_at,
            )
            history.append(row)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            print(json.dumps(row), flush=True)
            checkpoint_metadata = {
                "ppo": trainer.config.as_dict(),
                "policy": asdict(policy.config),
                "distributed_world_size": context.world_size,
                "success_rate": float(row["success_rate"]),
            }
            save_checkpoint(
                latest_checkpoint_path,
                policy=policy,
                contract=contract,
                optimizer=trainer.optimizer,
                step=(update + 1) * args.episodes_per_update,
                update=update + 1,
                metadata={**checkpoint_metadata, "checkpoint_kind": "latest"},
            )
            if float(row["success_rate"]) > best_success_rate:
                best_success_rate = float(row["success_rate"])
                best_update = update + 1
                save_checkpoint(
                    best_checkpoint_path,
                    policy=policy,
                    contract=contract,
                    optimizer=trainer.optimizer,
                    step=(update + 1) * args.episodes_per_update,
                    update=update + 1,
                    metadata={
                        **checkpoint_metadata,
                        "checkpoint_kind": "best",
                        "selection_metric": "success_rate",
                    },
                )
        broadcast_module(policy, context)
    if context.is_main:
        summary = {
            "run_id": run_id,
            "run_dir": run_dir.as_posix(),
            "latest_checkpoint_path": latest_checkpoint_path.as_posix(),
            "best_checkpoint_path": best_checkpoint_path.as_posix(),
            "best_metric_name": "success_rate",
            "best_metric_value": (
                None if best_success_rate == float("-inf") else best_success_rate
            ),
            "best_update": best_update,
            "start_update": start_update,
            "completed_updates": int(history[-1]["update"]) if history else start_update,
            "history": history,
            "final": history[-1] if history else {},
        }
        _write_json(run_dir / "summary.json", summary)
        print(f"Wrote run: {run_dir}")


def collect_rollout(
    args: argparse.Namespace,
    context: DistributedContext,
    update: int,
    objects: tuple[str | int | None, ...],
    runtime: GeneratorRuntime,
    trainer: PPOTrainer,
) -> dict:
    rollout = {
        "observations": [],
        "actions": [],
        "log_probs": [],
        "values": [],
        "rewards": [],
        "dones": [],
        "episode_returns": [],
        "successes": [],
        "failures": [],
        "reward_terms": [],
        "retarget_errors": [],
        "execution_metrics": [],
        "action_names": None,
        "rank": context.rank,
    }
    for episode in shard_episode_indices(args.episodes_per_update, context):
        global_episode = update * args.episodes_per_update + episode
        object_id = objects[global_episode % len(objects)]
        env = make_episode_env(args, runtime, object_id)
        try:
            if rollout["action_names"] is None:
                rollout["action_names"] = list(env.action_transform.action_names)
            observation, _ = env.reset(seed=args.seed + global_episode)
            done = False
            episode_return = 0.0
            while not done:
                output = trainer.act(observation)
                action = output.action.squeeze(0).cpu().numpy()
                next_observation, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                rollout["observations"].append(observation)
                rollout["actions"].append(action)
                rollout["log_probs"].append(float(output.log_prob.squeeze(0).cpu()))
                rollout["values"].append(float(output.value.squeeze(0).cpu()))
                rollout["rewards"].append(float(reward))
                rollout["dones"].append(done)
                episode_return += float(reward)
                observation = next_observation
            rollout["episode_returns"].append(episode_return)
            rollout["successes"].append(bool(info["success"]))
            rollout["failures"].append(info.get("failure"))
            rollout["reward_terms"].append(info["reward_terms"])
            rollout["retarget_errors"].append(env._generated.retarget_fit_error)
            execution = info["execution"]
            rollout["execution_metrics"].append(
                {
                    "final_lift_m": float(
                        execution.final_object_height
                        - execution.initial_object_height
                    ),
                    "placement_displacement_m": float(
                        execution.placement_object_displacement_m
                    ),
                    "prelift_displacement_m": float(
                        execution.prelift_object_displacement_m
                    ),
                    "lift_drop_m": float(execution.lift_object_drop_m),
                    "max_slip_m": float(execution.max_object_slip_m),
                    "max_finger_impulse": float(
                        execution.max_finger_contact_impulse
                    ),
                    "mean_finger_impulse": float(
                        execution.mean_finger_contact_impulse
                    ),
                    "max_palm_impulse": float(
                        execution.max_palm_contact_impulse
                    ),
                    "max_finger_contacts": float(
                        execution.max_finger_contact_count
                    ),
                    "mean_active_finger_impulse": float(
                        execution.mean_active_finger_contact_impulse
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
                    "object_followed_hand": float(execution.object_followed_hand),
                }
            )
        finally:
            env.close()
    return rollout


def merge_rollouts(parts: list[dict]) -> dict:
    merged = {key: [] for key in (
        "observations",
        "actions",
        "log_probs",
        "values",
        "rewards",
        "dones",
        "episode_returns",
        "successes",
        "failures",
        "reward_terms",
        "retarget_errors",
        "execution_metrics",
    )}
    merged["action_names"] = next(
        (part.get("action_names") for part in parts if part.get("action_names")),
        None,
    )
    merged["episodes_per_rank"] = []
    for part in parts:
        merged["episodes_per_rank"].append(len(part["successes"]))
        for key in merged:
            if key not in {"episodes_per_rank", "action_names"}:
                merged[key].extend(part[key])
    return merged


def rollout_metrics(
    rollout: dict,
    ppo_metrics: dict[str, float],
    *,
    update: int,
    world_size: int,
    elapsed_s: float,
) -> dict:
    actions = np.asarray(rollout["actions"])
    action_names = rollout.get("action_names") or [f"action_{i}" for i in range(actions.shape[1])]
    return {
        "update": update,
        "episodes": len(rollout["successes"]),
        "transitions": len(rollout["rewards"]),
        "world_size": world_size,
        "episodes_per_rank": rollout["episodes_per_rank"],
        "mean_reward": float(np.mean(rollout["episode_returns"])),
        "success_rate": float(np.mean(rollout["successes"])),
        "action_abs_mean": np.mean(np.abs(actions), axis=0).astype(float).tolist(),
        "action_mean": np.mean(actions, axis=0).astype(float).tolist(),
        "action_group_abs_mean": {
            name: float(np.abs(actions[:, index]).mean())
            for index, name in enumerate(action_names)
        },
        "action_group_mean": {
            name: float(actions[:, index].mean())
            for index, name in enumerate(action_names)
        },
        "reward_terms": _mean_dicts(rollout["reward_terms"]),
        "execution": _mean_dicts(rollout["execution_metrics"]),
        "retarget_fit_error": _mean_dicts(rollout["retarget_errors"]),
        "failure_counts": _counts(rollout["failures"]),
        "elapsed_s": elapsed_s,
        "episodes_per_second": len(rollout["successes"]) / elapsed_s,
        "transitions_per_second": len(rollout["rewards"]) / elapsed_s,
        "metrics": ppo_metrics,
    }


def _mean_dicts(rows: list[dict]) -> dict[str, float]:
    names = sorted({name for row in rows for name in row})
    return {
        name: float(np.mean([float(row[name]) for row in rows if name in row]))
        for name in names
    }


def _counts(values: list[str | None]) -> dict[str, int]:
    return {
        value: values.count(value)
        for value in sorted({value for value in values if value is not None})
    }


def make_episode_env(
    args: argparse.Namespace,
    runtime: GeneratorRuntime,
    object_id: str | int | None,
):
    hand_adapter = get_hand_adapter(args.hand_type)
    execution_config = FreeHandExecutionConfig(lift_height_m=0.10)
    rl_refine_steps = 6
    rl_close_steps = 10
    control_steps_per_action = 4
    max_episode_steps = (
        execution_config.generator_steps
        + (rl_refine_steps + rl_close_steps) * control_steps_per_action
        + execution_config.settle_steps
        + execution_config.lift_steps
        + 10
    )
    dataset = getattr(args, "dataset", "dexgraspnet")
    ycb_obj_id = int(object_id) if dataset == "ycb" else int(args.obj_id)
    dexgraspnet_object_code = (
        None if dataset == "ycb" or object_id is None else str(object_id)
    )
    simulation_env = make_grasping_env(
        args.env_id,
        ycb_obj_id,
        robot_uids=hand_adapter.robodex_free_hand_uid,
        dexgraspnet_mesh_root=args.dexgraspnet_mesh_root,
        dexgraspnet_object_code=dexgraspnet_object_code,
        enabled_scene_cameras=("base_camera", "side_camera"),
        enable_agent_cameras=False,
        control_mode="pd_joint_pos",
        max_episode_steps=max_episode_steps,
        sim_backend=getattr(args, "sim_backend", None),
        render_backend=getattr(args, "render_backend", None),
    )

    def scene_points_fn(env, observation):
        frames = {
            name: extract_base_camera_rgbd(observation, name)
            for name in ("base_camera", "side_camera")
        }
        return build_world_fused_generator_pointcloud(
            frames,
            num_points=args.num_points,
            source_min_depth_m=0.0,
            source_max_depth_m=args.source_max_depth_m,
            seed=args.seed,
        ).world_points

    return GraspGeneratorEnv.from_runtime(
        simulation_env=simulation_env,
        scene_points_fn=scene_points_fn,
        generator_runtime=runtime,
        execution_config=execution_config,
        refine_steps=rl_refine_steps,
        close_steps=rl_close_steps,
        control_steps_per_action=control_steps_per_action,
    )


def build_rl_contract(
    args: argparse.Namespace,
    env: GraspGeneratorEnv,
    runtime: GeneratorRuntime,
    hand_adapter,
    objects: tuple[str | int | None, ...],
) -> dict:
    return build_contract(
        observation_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        observation_fields=env.contract()["observation"]["fields"],
        action_transform_version=env.action_transform.schema_version,
        action_group_limits=env.action_transform.contract(),
        joint_names=env.action_transform.joint_names,
        joint_limits=env.action_transform.joint_limits,
        hand_type=args.hand_type,
        robot_uid=hand_adapter.robodex_free_hand_uid,
        normalization={
            "policy": {"type": "fixed_feature_scaling"},
            "position_scale_m": env.observation_packer.position_scale_m,
            "generator": runtime.metadata["generator_normalization"],
            "target": runtime.metadata["target_normalization"],
        },
        reward=asdict(env.reward_config),
        environment={
            "dataset": getattr(args, "dataset", "dexgraspnet"),
            "env_id": args.env_id,
            "control_mode": "pd_joint_pos",
            "execution_mode": "policy_refine_close_then_fixed_settle_lift",
            "camera_names": ["base_camera", "side_camera"],
            "lift_height_m": env.execution_config.lift_height_m,
            "executor": asdict(env.execution_config),
            "observation": env.contract()["observation"],
            "policy_encoder": {
                "type": "three_branch_small_pointnet",
                "point_source": "generator_sa2_centers",
                "point_frame": "generated_robot_palm",
                "point_count": 64,
                "object_feature_dim": 32,
                "prior_feature_dim": 32,
                "hand_feature_dim": 64,
                "pooling": ["max", "mean"],
                "fusion_dims": [128, 256, 64],
            },
            "sim_backend": _canonical_backend(getattr(args, "sim_backend", None)),
            "render_backend": _canonical_backend(
                getattr(args, "render_backend", None)
            ),
        },
        source_generator_checkpoint=args.generator_checkpoint,
        source_segmentation_checkpoint=args.segmentation_checkpoint,
        source_contact_checkpoint=args.contact_checkpoint,
        generator_weights=args.generator_weights,
        object_split={
            "dataset": getattr(args, "dataset", "dexgraspnet"),
            "identity": (
                None if args.object_list is None else file_identity(args.object_list)
            ),
            "objects": list(objects),
        },
    )


def _resolve_dataset_args(args: argparse.Namespace) -> None:
    if args.env_id is None:
        args.env_id = (
            "AnyGraspYCBPick-v1"
            if args.dataset == "ycb"
            else "AnyGraspDexGraspNetPick-v1"
        )
    if args.dataset == "ycb":
        if args.object_list is not None:
            raise ValueError("--object-list is only supported with --dataset dexgraspnet")
        if args.ycb_obj_ids is not None:
            if any(obj_id < 0 for obj_id in args.ycb_obj_ids):
                raise ValueError("--ycb-obj-ids must contain non-negative IDs")
            if len(set(args.ycb_obj_ids)) != len(args.ycb_obj_ids):
                raise ValueError("--ycb-obj-ids contains duplicates")
    elif args.ycb_obj_ids is not None:
        raise ValueError("--ycb-obj-ids requires --dataset ycb")


def _training_objects(args: argparse.Namespace) -> tuple[str | int | None, ...]:
    if args.dataset == "ycb":
        return tuple(args.ycb_obj_ids) if args.ycb_obj_ids is not None else (-1,)
    return (
        load_object_list(args.object_list) if args.object_list is not None else (None,)
    )


def _resolve_policy_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _configure_rank_devices(
    args: argparse.Namespace, context: DistributedContext
) -> None:
    if not context.enabled:
        return
    if args.device == "auto":
        args.device = f"cuda:{context.local_rank}"
    if args.policy_device == "auto":
        args.policy_device = f"cuda:{context.local_rank}"
    args.sim_backend = _local_backend(args.sim_backend, context.local_rank)
    args.render_backend = _local_backend(args.render_backend, context.local_rank)


def _local_backend(backend: str | None, local_rank: int) -> str | None:
    if backend is None or ":" in backend:
        return backend
    if backend in {"physx_cuda", "sapien_cuda", "cuda", "gpu"}:
        return f"{backend}:{local_rank}"
    return backend


def _canonical_backend(backend: str | None) -> str | None:
    return None if backend is None else backend.split(":", maxsplit=1)[0]


def _read_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _best_success(rows: list[dict[str, Any]]) -> tuple[float, int]:
    best_success_rate = float("-inf")
    best_update = 0
    for row in rows:
        success_rate = float(row.get("success_rate", float("-inf")))
        if success_rate > best_success_rate:
            best_success_rate = success_rate
            best_update = int(row.get("update", 0))
    return best_success_rate, best_update


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, default=str, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
