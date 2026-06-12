from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import numpy as np

from contact_adapter.adapter.contact_prior import ContactCVAEPrior
from contact_adapter.adapter.hand_takeover import SimpleGradientHandTakeover
from contact_adapter.backends.vgn_pybullet_backend import VGNPyBulletBackend
from contact_adapter.dataset.dataset_schema import DatasetExportConfig, write_episode_export
from contact_adapter.interfaces.sim_backend import (
    BackendResetConfig,
    CameraConfig,
    GripperAsset,
    ObjectAsset,
    RolloutMetrics,
    RolloutRecordingConfig,
)
from contact_adapter.policies.vgn_policy import contact_adapter_pose_to_vgn_matrix
from contact_adapter.policies.vgn_policy import VGNPolicy

DEFAULT_CAMERA_IDS = ("top", "wrist")
DEFAULT_BACKGROUND_RGB = (70, 105, 130)
DEFAULT_OBJECT_ASSET_ROOT = Path("data/HandsAndObejects/object/sim_assets")
DEFAULT_TSDF_VIEW_COUNT = 6
DEFAULT_TAKEOVER_EXECUTION_STEPS = 24
DEFAULT_TAKEOVER_EXECUTION_DURATION_S = 0.8


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VGN-triggered Shadow Hand takeover rollouts."
    )
    parser.add_argument("--vgn-repo", type=Path, default=Path("data/githubRepo/vgn"))
    parser.add_argument("--model", type=Path, default=Path("data/models/vgn_conv.pth"))
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/contact_adapter/vgn_shadow_hand_rollouts"))
    parser.add_argument("--scene", choices=("pile", "packed"), default="packed")
    parser.add_argument("--object-name", type=str, required=True)
    parser.add_argument("--object-id", type=str, default=None)
    parser.add_argument("--object-count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-id", type=str, default="vgn_shadow_hand_000000")
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--camera-fps-hz", type=float, default=15)
    parser.add_argument("--robot-state-hz", type=float, default=60)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--contact-decode-mode", choices=("prior-mean", "prior-sample"), default="prior-mean")
    parser.add_argument("--contact-prior-num-points", type=int, default=4096)
    parser.add_argument("--contact-prior-crop-radius-m", type=float, default=0.20)
    parser.add_argument("--contact-prior-seed", type=int, default=0)
    parser.add_argument("--takeover-steps", type=int, default=25)
    parser.add_argument("--takeover-learning-rate", type=float, default=3e-2)
    parser.add_argument("--takeover-max-residual-m", type=float, default=0.04)
    parser.add_argument("--takeover-target-count", type=int, default=64)
    parser.add_argument("--takeover-contact-points-per-link", type=int, default=96)
    parser.add_argument("--takeover-contact-loss-weight", type=float, default=1.0)
    parser.add_argument("--takeover-hand-to-target-weight", type=float, default=0.15)
    parser.add_argument("--takeover-closure-opposition-weight", type=float, default=1)
    parser.add_argument("--takeover-closure-spread-weight", type=float, default=1)
    parser.add_argument("--takeover-closure-target-span-scale", type=float, default=1)
    parser.add_argument("--takeover-force-closure-steps", type=int, default=10)
    parser.add_argument("--takeover-force-closure-learning-rate", type=float, default=None)
    parser.add_argument("--takeover-force-closure-weight", type=float, default=1.0)
    parser.add_argument("--takeover-force-closure-balance-weight", type=float, default=0.25)
    parser.add_argument("--takeover-force-closure-mu", type=float, default=0.8)
    parser.add_argument("--takeover-force-closure-cone-edges", type=int, default=8)
    parser.add_argument("--takeover-force-closure-contact-temperature-m", type=float, default=0.02)
    parser.add_argument("--takeover-force-closure-min-eigenvalue", type=float, default=0.02)
    parser.add_argument("--takeover-joint-prior-weight", type=float, default=1e-3)
    parser.add_argument("--takeover-residual-weight", type=float, default=1e-2)
    parser.add_argument(
        "--takeover-execution-steps",
        type=int,
        default=DEFAULT_TAKEOVER_EXECUTION_STEPS,
        help="Number of interpolation steps used to apply the optimized hand pose.",
    )
    parser.add_argument(
        "--takeover-trigger-offset-m",
        type=float,
        default=0.12,
        help=(
            "Trigger hand takeover this far before the VGN grasp target along "
            "the VGN approach axis. This compensates for the Shadow Hand being "
            "longer than the original parallel gripper."
        ),
    )
    parser.add_argument("--trigger-width-threshold-m", type=float, default=1e-4)
    parser.add_argument("--vgn-close-width-m", type=float, default=0.0)
    parser.add_argument("--lift-distance-m", type=float, default=0.10)
    parser.add_argument("--lift-time-s", type=float, default=2.5)
    parser.add_argument("--max-lift-seconds", type=float, default=2.5)
    parser.add_argument(
        "--success-min-lift-m",
        type=float,
        default=0.03,
        help="Minimum object COM height increase after lift for hand success.",
    )
    parser.add_argument(
        "--success-max-object-displacement-m",
        type=float,
        default=0.20,
        help="Maximum allowed object COM displacement after lift.",
    )
    parser.add_argument(
        "--success-max-hand-object-distance-m",
        type=float,
        default=0.16,
        help="Maximum allowed final distance from object COM to hand TCP.",
    )
    parser.add_argument("--export-failures", action="store_true")
    parser.add_argument("--sim-gui", action="store_true")
    parser.add_argument("--collection-id", type=str, default=None)
    parser.add_argument("--episode-index", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    episode_dir = collect_one_rollout(args)
    if episode_dir is None:
        print("Rollout failed; skipped dataset export.")
    else:
        print(f"Wrote rollout episode: {episode_dir}")


def collect_one_rollout(args: argparse.Namespace) -> Path | None:
    vgn_repo = args.vgn_repo.resolve()
    policy = VGNPolicy(resolve_model_path(args.model, vgn_repo))
    contact_prior = ContactCVAEPrior(
        args.contact_checkpoint.resolve(),
        device=args.device,
        decode_mode=args.contact_decode_mode,
        num_points=args.contact_prior_num_points,
        crop_radius_m=args.contact_prior_crop_radius_m,
        seed=args.contact_prior_seed,
    )
    return collect_one_rollout_with_components(
        args,
        policy=policy,
        contact_prior=contact_prior,
    )


def collect_one_rollout_with_components(
    args: argparse.Namespace,
    *,
    policy: VGNPolicy,
    contact_prior: ContactCVAEPrior,
) -> Path | None:
    repo_root = Path.cwd()
    vgn_repo = args.vgn_repo.resolve()
    backend = VGNPyBulletBackend(
        vgn_repo=vgn_repo,
        scene=args.scene,
        object_set="blocks",
        object_count=args.object_count,
        object_id=resolve_object_id(args),
        object_urdf_paths=(resolve_object_urdf(args).resolve(),),
        tsdf_view_count=DEFAULT_TSDF_VIEW_COUNT,
        camera_ids=DEFAULT_CAMERA_IDS,
        background_rgb=DEFAULT_BACKGROUND_RGB,
        use_full_arm=True,
        robot_model="panda_shadow_hand",
        robot_urdf_path=Path("data/HandsAndObejects/robots/panda_shadow_hand.urdf").resolve(),
        sim_gui=args.sim_gui,
    )
    config = _reset_config(args, repo_root=repo_root, vgn_repo=vgn_repo)
    try:
        backend.reset(config)
        backend.render_observation(sample_id=args.sample_id)
        prediction = policy.predict(
            backend.build_policy_observation(),
            num_candidates=args.num_candidates,
        )
        selected = prediction.selected_candidate
        if selected is None:
            return None

        metrics, adapter_outputs = _execute_staged_takeover(
            backend,
            selected,
            contact_prior=contact_prior,
            args=args,
        )
        takeover_summary = dict(metrics.metadata.get("hand_takeover", {}))
        summary = {
            "sample_id": args.sample_id,
            "object_id": resolve_object_id(args),
            "robot_model": "panda_shadow_hand",
            "vgn_candidate": selected.to_action_dict(),
            "contact_prior": metrics.metadata.get("contact_prior", {}),
            "hand_takeover": takeover_summary,
            "note": "This is a staged integration smoke test: VGN trigger -> contact prior -> hand takeover -> VGN lift.",
        }
        dataset_config = DatasetExportConfig(
            output_root=args.output_root.resolve(),
            collection_id=resolve_collection_id(args),
            metadata={
                "robot_model": "panda_shadow_hand",
                "staged_integration": True,
                "success_only": not bool(args.export_failures),
                "export_failures": bool(args.export_failures),
            },
        )
        if not metrics.success and not args.export_failures:
            return None
        episode_index = (
            dataset_config.next_episode_index()
            if args.episode_index is None
            else int(args.episode_index)
        )
        export = write_episode_export(
            backend.build_rollout_result(
                policy_prediction=prediction,
                selected_candidate=selected,
                command_waypoints=(),
                metrics=metrics,
            ),
            config=dataset_config,
            episode_index=episode_index,
        )
        episode_dir = dataset_config.collection_root / export.row.episode_path
        predicted_contact_ply = Path("ply") / "contact_prior_predicted_world.ply"
        _write_contact_prior_ply(
            episode_dir / predicted_contact_ply,
            adapter_outputs["contact_prior_points_world"],
            adapter_outputs["contact_prior_scores"],
        )
        _add_episode_point_cloud(
            episode_dir / "episode.json",
            "contact_prior_predicted_world",
            predicted_contact_ply.as_posix(),
        )
        summary["outputs"] = {
            "contact_prior_predicted_world_ply": predicted_contact_ply.as_posix(),
        }
        (episode_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return episode_dir
    finally:
        backend.close()


def _execute_staged_takeover(
    backend: VGNPyBulletBackend,
    candidate: Any,
    *,
    contact_prior: ContactCVAEPrior,
    args: argparse.Namespace,
) -> tuple[RolloutMetrics, dict[str, np.ndarray]]:
    from vgn.utils.transform import Transform
    from contact_adapter.backends.vgn_pybullet_backend import _set_gripper_width

    sim = backend._require_sim()
    backend.contacts = []
    backend.partial_points_world_by_camera = {}
    backend.partial_colors_by_camera = {}
    backend.camera_samples = []
    backend.image_only_camera_samples = []
    backend.robot_samples = []
    backend.joint_samples = []
    backend._last_camera_time = -np.inf
    backend._last_robot_time = -np.inf

    target = Transform.from_matrix(contact_adapter_pose_to_vgn_matrix(candidate.world_T_gripper))
    pregrasp = target * Transform.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.30])
    trigger_offset = max(0.0, float(args.takeover_trigger_offset_m))
    trigger = target * Transform.from_list([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -trigger_offset])

    backend._commanded_world_T_tcp = _copy_transform(pregrasp)
    sim.gripper.reset(_copy_transform(pregrasp))
    _force_sample(backend, "pregrasp")
    backend._move_tcp(trigger, phase="vgn_approach", abort_on_contact=True)
    _force_sample(backend, "vgn_trigger_preclose")

    _set_gripper_width(sim.gripper, float(args.vgn_close_width_m), kinematics=True)
    _force_sample(backend, "vgn_width_trigger")
    object_pose_before_takeover = _object_pose_summary(backend)

    points_world = _merge_partial_points(backend.partial_points_world_by_camera)
    contact_prior_world_T_gripper = np.asarray(
        candidate.world_T_gripper,
        dtype=np.float32,
    )
    gripper_T_world = np.linalg.inv(contact_prior_world_T_gripper)
    points_gripper = _transform_points(gripper_T_world, points_world)
    prediction_map = contact_prior.predict(points_gripper)
    contact_prior_points_world = _transform_points(
        contact_prior_world_T_gripper,
        prediction_map.points_gripper,
    ).astype(np.float32)
    robot = sim.gripper
    takeover = SimpleGradientHandTakeover(
        joint_names=robot.shadow_joint_names(),
        hand_urdf_path=Path("data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf").resolve(),
        gripper_T_hand_tcp=np.asarray(robot.virtual_tcp_T_hand_tcp.as_matrix(), dtype=np.float32),
        steps=args.takeover_steps,
        learning_rate=args.takeover_learning_rate,
        max_tcp_residual_m=args.takeover_max_residual_m,
        target_count=args.takeover_target_count,
        contact_point_count_per_link=args.takeover_contact_points_per_link,
        contact_loss_weight=args.takeover_contact_loss_weight,
        hand_to_target_weight=args.takeover_hand_to_target_weight,
        closure_opposition_weight=args.takeover_closure_opposition_weight,
        closure_spread_weight=args.takeover_closure_spread_weight,
        closure_target_span_scale=args.takeover_closure_target_span_scale,
        force_closure_steps=args.takeover_force_closure_steps,
        force_closure_learning_rate=args.takeover_force_closure_learning_rate,
        force_closure_weight=args.takeover_force_closure_weight,
        force_closure_balance_weight=args.takeover_force_closure_balance_weight,
        force_closure_mu=args.takeover_force_closure_mu,
        force_closure_cone_edges=args.takeover_force_closure_cone_edges,
        force_closure_contact_temperature_m=args.takeover_force_closure_contact_temperature_m,
        force_closure_min_eigenvalue=args.takeover_force_closure_min_eigenvalue,
        joint_prior_weight=args.takeover_joint_prior_weight,
        residual_weight=args.takeover_residual_weight,
        device=args.device,
    )
    takeover_plan = takeover.plan(
        points_gripper=prediction_map.points_gripper,
        contact_scores=prediction_map.scores,
        topk_indices=prediction_map.topk_indices,
        current_joint_positions=robot.shadow_joint_positions(),
    )

    world_R_gripper = np.asarray(candidate.world_T_gripper, dtype=np.float64)[:3, :3]
    world_residual = world_R_gripper @ np.asarray(
        takeover_plan.tcp_residual_translation,
        dtype=np.float64,
    )
    adjusted = _copy_transform(trigger)
    adjusted.translation = adjusted.translation + world_residual
    execution_steps = max(1, int(args.takeover_execution_steps))
    phase_execution_duration_s = float(
        max(DEFAULT_TAKEOVER_EXECUTION_DURATION_S, args.takeover_steps * sim.world.dt)
    )
    _apply_takeover_plan_staged(
        backend,
        sim.gripper,
        target_tcp=adjusted,
        target_joint_names=takeover_plan.hand_joint_names,
        target_joint_positions=takeover_plan.hand_joint_positions,
        execution_steps=execution_steps,
        step_duration=phase_execution_duration_s / execution_steps,
    )
    _force_sample(backend, "hand_takeover_optimized")
    backend._step_for_duration(max(0.25, args.takeover_steps * sim.world.dt), phase="hand_takeover_hold")

    retreat = _retreat_pose(adjusted, lift_distance_m=float(args.lift_distance_m))
    backend._move_tcp(retreat, phase="vgn_lift", abort_on_contact=False)
    _force_sample(backend, "vgn_lift")

    contact_count = len(backend.contacts)
    max_force = max((contact.force_n or 0.0 for contact in backend.contacts), default=0.0)
    success_eval = _evaluate_hand_success(
        backend,
        object_pose_before_takeover=object_pose_before_takeover,
        min_lift_m=float(args.success_min_lift_m),
        max_object_displacement_m=float(args.success_max_object_displacement_m),
        max_hand_object_distance_m=float(args.success_max_hand_object_distance_m),
    )
    metrics = RolloutMetrics(
        success=bool(success_eval["success"]),
        lift_height_m=max(0.0, float(success_eval.get("object_lift_m", 0.0))),
        object_displacement_m=success_eval.get("object_displacement_m"),
        contact_count=contact_count,
        max_contact_force_n=max_force,
        candidate_rank=candidate.rank,
        failure_reason=success_eval.get("failure_reason"),
        metadata={
            "backend_id": backend.backend_id,
            "robot_model": "panda_shadow_hand",
            "stages": ["vgn_approach", "vgn_width_trigger", "contact_prior", "hand_takeover", "vgn_lift"],
            "takeover_trigger_offset_m": trigger_offset,
            "trigger_world_T_gripper": _vgn_tcp_to_contact_adapter(trigger.as_matrix()).tolist(),
            "contact_prior_frame": "selected_candidate_contact_adapter_frame",
            "contact_prior_world_T_gripper": contact_prior_world_T_gripper.tolist(),
            "contact_prior": prediction_map.metadata,
            "hand_takeover": {
                **takeover_plan.metadata,
                "loss_history": list(takeover_plan.loss_history),
                "tcp_residual_translation": takeover_plan.tcp_residual_translation.tolist(),
                "tcp_residual_world": world_residual.tolist(),
                "tcp_residual_world_frame": "candidate.world_T_gripper rotation",
                "execution_mode": "wrist_then_fingers",
                "wrist_execution_steps": execution_steps,
                "finger_execution_steps": execution_steps,
                "phase_execution_duration_s": phase_execution_duration_s,
                "execution_duration_s": 2.0 * phase_execution_duration_s,
            },
            "success_eval": success_eval,
            "vgn_gripper_action_executed": False,
            "vgn_gripper_width_recorded_as_trigger": True,
        },
    )
    return metrics, {
        "contact_prior_points_world": contact_prior_points_world,
        "contact_prior_scores": prediction_map.scores.astype(np.float32),
    }


def resolve_model_path(model: Path, vgn_repo: Path) -> Path:
    return model if model.is_absolute() else vgn_repo / model


def _force_sample(backend: VGNPyBulletBackend, phase: str) -> None:
    backend._last_robot_time = -np.inf
    backend._last_camera_time = -np.inf
    backend._sample(phase)


def _copy_transform(transform: Any) -> Any:
    return transform.__class__.from_matrix(transform.as_matrix())


def _vgn_tcp_to_contact_adapter(world_T_vgn_tcp: np.ndarray) -> np.ndarray:
    vgn_tcp_T_contact_adapter = np.linalg.inv(
        contact_adapter_pose_to_vgn_matrix(np.eye(4, dtype=np.float64))
    )
    return np.asarray(world_T_vgn_tcp, dtype=np.float64) @ vgn_tcp_T_contact_adapter


def _retreat_pose(target: Any, *, lift_distance_m: float) -> Any:
    from vgn.utils.transform import Rotation, Transform

    return Transform(Rotation.identity(), [0.0, 0.0, float(lift_distance_m)]) * target


def _object_pose_summary(backend: VGNPyBulletBackend) -> dict[str, Any]:
    sim = backend._require_sim()
    summaries = []
    for uid in sorted(getattr(backend, "_object_body_ids", ())):
        body = sim.world.bodies.get(uid)
        if body is None:
            continue
        pose = body.get_pose()
        summaries.append(
            {
                "uid": int(uid),
                "position_world": np.asarray(pose.translation, dtype=np.float64),
            }
        )
    if not summaries:
        return {"object_count": 0, "center_world": None}
    positions = np.stack([item["position_world"] for item in summaries], axis=0)
    return {
        "object_count": int(len(summaries)),
        "center_world": positions.mean(axis=0),
        "objects": summaries,
    }


def _evaluate_hand_success(
    backend: VGNPyBulletBackend,
    *,
    object_pose_before_takeover: dict[str, Any],
    min_lift_m: float,
    max_object_displacement_m: float,
    max_hand_object_distance_m: float,
) -> dict[str, Any]:
    sim = backend._require_sim()
    before_center = object_pose_before_takeover.get("center_world")
    after = _object_pose_summary(backend)
    after_center = after.get("center_world")
    final_contacts = (
        sim.gripper.contact_records("success_eval", float(sim.world.sim_time))
        if hasattr(sim.gripper, "contact_records")
        else []
    )
    final_tcp = np.asarray(sim.gripper.get_tcp_pose().translation, dtype=np.float64)
    result: dict[str, Any] = {
        "success": False,
        "failure_reason": None,
        "final_contact_count": int(len(final_contacts)),
        "min_lift_m": float(min_lift_m),
        "max_object_displacement_m": float(max_object_displacement_m),
        "max_hand_object_distance_m": float(max_hand_object_distance_m),
        "object_count_before": int(object_pose_before_takeover.get("object_count", 0)),
        "object_count_after": int(after.get("object_count", 0)),
    }
    if before_center is None or after_center is None:
        result["failure_reason"] = "missing_object_pose_for_success_eval"
        return result
    before_center = np.asarray(before_center, dtype=np.float64)
    after_center = np.asarray(after_center, dtype=np.float64)
    object_lift_m = float(after_center[2] - before_center[2])
    object_displacement_m = float(np.linalg.norm(after_center - before_center))
    hand_object_distance_m = float(np.linalg.norm(after_center - final_tcp))
    result.update(
        {
            "object_center_before_world": before_center.tolist(),
            "object_center_after_world": after_center.tolist(),
            "final_hand_tcp_world": final_tcp.tolist(),
            "object_lift_m": object_lift_m,
            "object_displacement_m": object_displacement_m,
            "hand_object_distance_m": hand_object_distance_m,
        }
    )
    if len(final_contacts) <= 0:
        result["failure_reason"] = "no_final_hand_object_contact"
    elif object_lift_m < float(min_lift_m):
        result["failure_reason"] = "insufficient_object_lift"
    elif object_displacement_m > float(max_object_displacement_m):
        result["failure_reason"] = "object_displaced_or_flew_away"
    elif hand_object_distance_m > float(max_hand_object_distance_m):
        result["failure_reason"] = "object_not_near_hand_after_lift"
    else:
        result["success"] = True
    return result


def _apply_takeover_plan_staged(
    backend: VGNPyBulletBackend,
    gripper: Any,
    *,
    target_tcp: Any,
    target_joint_names: tuple[str, ...],
    target_joint_positions: np.ndarray,
    execution_steps: int,
    step_duration: float,
) -> None:
    start_tcp = (
        _copy_transform(backend._commanded_world_T_tcp)
        if backend._commanded_world_T_tcp is not None
        else gripper.get_tcp_pose()
    )
    start_joint_positions = np.asarray(gripper.shadow_joint_positions(), dtype=np.float32)
    target_joint_positions = np.asarray(target_joint_positions, dtype=np.float32).reshape(-1)
    if start_joint_positions.shape != target_joint_positions.shape:
        start_joint_positions = np.zeros_like(target_joint_positions)

    # Stage 1: move the wrist/TCP to the optimized residual while keeping the
    # hand shape fixed. This avoids pushing the object with the wrist and
    # closing fingers at the same time.
    for step in range(1, execution_steps + 1):
        alpha = float(step) / float(execution_steps)
        interp_tcp = _interpolate_transform(start_tcp, target_tcp, alpha)
        backend._commanded_world_T_tcp = _copy_transform(interp_tcp)
        gripper.update_tcp_constraint(interp_tcp, kinematics=True)
        gripper.set_shadow_joint_positions(
            target_joint_names,
            start_joint_positions,
            kinematics=True,
        )
        for _ in range(max(1, int(np.ceil(float(step_duration) / float(gripper.world.dt))))):
            gripper.world.step()
            backend._sample("hand_takeover_wrist")

    backend._commanded_world_T_tcp = _copy_transform(target_tcp)

    # Stage 2: keep the wrist fixed and only execute the optimized hand joints.
    # The arm is not re-solved by IK during this phase.
    for step in range(1, execution_steps + 1):
        alpha = float(step) / float(execution_steps)
        interp_joint_positions = (1.0 - alpha) * start_joint_positions + alpha * target_joint_positions
        gripper.set_shadow_joint_positions(
            target_joint_names,
            interp_joint_positions,
            kinematics=True,
        )
        for _ in range(max(1, int(np.ceil(float(step_duration) / float(gripper.world.dt))))):
            gripper.world.step()
            backend._sample("hand_takeover_fingers")


def _interpolate_transform(start: Any, end: Any, alpha: float) -> Any:
    from vgn.utils.transform import Transform

    alpha = float(np.clip(alpha, 0.0, 1.0))
    start_matrix = np.asarray(start.as_matrix(), dtype=np.float64)
    end_matrix = np.asarray(end.as_matrix(), dtype=np.float64)
    start_translation = start_matrix[:3, 3]
    end_translation = end_matrix[:3, 3]
    translation = (1.0 - alpha) * start_translation + alpha * end_translation
    start_quat = np.asarray(start.rotation.as_quat(), dtype=np.float64)
    end_quat = np.asarray(end.rotation.as_quat(), dtype=np.float64)
    rotation = _slerp_quat(start_quat, end_quat, alpha)
    from vgn.utils.transform import Rotation

    return Transform(Rotation.from_quat(rotation), translation)


def _slerp_quat(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        result = q0 + alpha * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = np.sin(theta_0)
    if sin_theta_0 < 1e-8:
        return q0
    theta = theta_0 * alpha
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


def resolve_object_id(args: argparse.Namespace) -> str:
    return args.object_id or str(args.object_name)


def resolve_collection_id(args: argparse.Namespace) -> str:
    return args.collection_id or resolve_object_id(args)


def _reset_config(args: argparse.Namespace, *, repo_root: Path, vgn_repo: Path) -> BackendResetConfig:
    identity = np.eye(4, dtype=np.float32)
    object_urdf = resolve_object_urdf(args)
    return BackendResetConfig(
        object_asset=ObjectAsset(
            object_id=resolve_object_id(args),
            asset_dir=object_urdf.parent.parent,
            urdf_path=object_urdf,
            split="vgn_native",
            metadata={"scene": args.scene, "object_set": "blocks", "object_count": int(args.object_count)},
        ),
        gripper_asset=GripperAsset(
            gripper_id="panda_shadow_hand",
            urdf_path=Path("data/HandsAndObejects/robots/panda_shadow_hand.urdf").resolve(),
            wrist_link_name="panda_shadow_tcp",
            max_width_m=0.08,
            metadata={"vgn_gripper_policy": True, "records_gripper_width_as_trigger": True},
        ),
        camera=CameraConfig(
            camera_id="vgn_fixed_debug_camera",
            world_T_camera=identity,
            intrinsics=np.asarray(((450.0, 0.0, 200.0), (0.0, 450.0, 200.0), (0.0, 0.0, 1.0)), dtype=np.float32),
            image_size=(400, 400),
        ),
        seed=int(args.seed),
        recording=RolloutRecordingConfig(
            camera_fps_hz=float(args.camera_fps_hz),
            robot_state_hz=float(args.robot_state_hz),
        ),
        metadata={
            "repo_root": repo_root.as_posix(),
            "vgn_repo": vgn_repo.as_posix(),
            "robot_model": "panda_shadow_hand",
        },
    )


def resolve_object_urdf(args: argparse.Namespace) -> Path:
    object_urdf = getattr(args, "object_urdf", None)
    if object_urdf is not None:
        return Path(object_urdf).resolve()
    object_name = str(args.object_name).strip()
    if not object_name:
        raise ValueError("--object-name cannot be empty")
    path = DEFAULT_OBJECT_ASSET_ROOT / object_name / "urdf" / "object.urdf"
    if not path.is_file():
        raise FileNotFoundError(f"object asset not found for --object-name {object_name!r}: {path}")
    return path.resolve()


def _merge_partial_points(partial_points_world_by_camera: dict[str, np.ndarray]) -> np.ndarray:
    points = [np.asarray(arr, dtype=np.float32) for arr in partial_points_world_by_camera.values() if arr.size > 0]
    if not points:
        raise RuntimeError("no partial points available from cameras")
    return np.concatenate(points, axis=0)


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    rot = np.asarray(transform, dtype=np.float32)[:3, :3]
    trans = np.asarray(transform, dtype=np.float32)[:3, 3]
    return points @ rot.T + trans[None, :]


def _write_contact_prior_ply(path: Path, points_world: np.ndarray, scores: np.ndarray) -> None:
    points = np.asarray(points_world, dtype=np.float32)
    colors = _heatmap_colors(np.asarray(scores, dtype=np.float32))
    _write_colored_ply(path, points, colors)


def _write_colored_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_world must have shape (N, 3), got {points.shape}")
    if colors.shape != (points.shape[0], 3):
        raise ValueError(f"colors must have shape ({points.shape[0]}, 3), got {colors.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {points.shape[0]}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(points, colors):
            handle.write(
                f"{float(point[0]):.8f} {float(point[1]):.8f} {float(point[2]):.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def _heatmap_colors(scores: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(scores, dtype=np.float32).reshape(-1), 0.0, 1.0)
    return np.stack(
        [
            (255.0 * values).astype(np.uint8),
            (80.0 * (1.0 - np.abs(values - 0.5) * 2.0)).astype(np.uint8),
            (255.0 * (1.0 - values)).astype(np.uint8),
        ],
        axis=1,
    )


def _add_episode_point_cloud(episode_json: Path, key: str, rel_path: str) -> None:
    payload = json.loads(episode_json.read_text(encoding="utf-8"))
    point_clouds = dict(payload.get("point_clouds") or {})
    point_clouds[key] = rel_path
    payload["point_clouds"] = point_clouds
    episode_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
