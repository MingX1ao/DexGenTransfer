from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from anygrasp_sapien.perception.rgbd import extract_base_camera_rgbd, to_numpy


@dataclass(frozen=True)
class DexHandExecutionConfig:
    pregrasp_distance_m: float = 0.12
    lift_height_m: float = 0.20
    preshape_fraction: float = 0.5
    move_steps: int = 50
    preshape_steps: int = 30
    approach_steps: int = 50
    close_steps: int = 40
    settle_steps: int = 20
    contract_fraction: float = 0.1
    contract_steps: int = 20
    lift_steps: int = 50
    palm_offset_from_hand_root_m: float = 0.029
    lift_success_threshold_m: float = 0.025
    pose_position_gain: float = 0.5
    pose_rotation_gain: float = 0.5
    max_position_step_m: float = 0.01
    max_rotation_step_rad: float = np.deg2rad(1.0)
    position_deadband_m: float = 5e-4
    rotation_deadband_rad: float = np.deg2rad(0.5)
    pose_target_hold_fraction: float = 0.2
    require_pose_convergence: bool = False
    max_final_position_error_m: float = 0.01
    max_final_rotation_error_rad: float = np.deg2rad(10.0)
    record_arm_trajectory: bool = False


@dataclass(frozen=True)
class DexHandExecutionResult:
    frames_by_camera: dict[str, list[np.ndarray]]
    phase_records: list[dict[str, Any]]
    pregrasp_arm_qpos: np.ndarray
    grasp_arm_qpos: np.ndarray
    lift_arm_qpos: np.ndarray
    target_hand_qpos: np.ndarray
    initial_object_height: float
    final_object_height: float
    max_object_height: float
    final_palm_world: list[float]
    is_grasping_after_close: bool
    is_grasping_after_lift: bool
    execution_status: str
    failure_reason: str | None
    arm_qpos_trajectory: np.ndarray
    trajectory_phase_ids: np.ndarray


@dataclass(frozen=True)
class DexHandLiftResult:
    success: bool
    ik_success: bool
    terminated_early: bool
    position_error_m: float
    rotation_error_deg: float


def dexhand_joint_limits(env, joint_names: list[str]) -> np.ndarray:
    """Return controlled hand limits in retargeting joint order."""
    agent = env.unwrapped.agent
    hand_controller = _controller_contract(agent, agent.controller).hand
    controller_names = getattr(
        agent, "right_hand_joint_names", agent.hand_joint_names
    )
    normalized_controller_names = [
        name.removeprefix("right_") for name in controller_names
    ]
    indices = {name: index for index, name in enumerate(normalized_controller_names)}
    order = [indices[name.removeprefix("right_")] for name in joint_names]
    low = np.asarray(hand_controller.single_action_space.low, dtype=np.float32)
    high = np.asarray(hand_controller.single_action_space.high, dtype=np.float32)
    return np.stack([low[order], high[order]], axis=1).astype(np.float32)


def execute_ik_lift_dexhand_grasp(
    env,
    *,
    world_t_grasp_palm: np.ndarray,
    hand_joints: np.ndarray,
    hand_joint_names: list[str],
    ik_iterations: int,
    settle_steps: int,
    lift_steps: int,
    lift_height_m: float,
    lift_success_threshold_m: float,
    max_position_error_m: float,
    max_rotation_error_rad: float,
) -> DexHandLiftResult:
    """Teleport to an IK grasp state, settle contacts, and execute only the lift."""
    agent = env.unwrapped.agent
    contract = _controller_contract(agent, agent.controller)
    target_hand, _ = _map_and_clamp_hand_joints(
        hand_joints,
        hand_joint_names,
        getattr(agent, "right_hand_joint_names", agent.hand_joint_names),
        contract.hand,
    )
    target_palm = np.asarray(world_t_grasp_palm, dtype=np.float32).reshape(4, 4)
    arm_qpos = _solve_arm_ik(agent, contract.arm, target_palm, ik_iterations)
    if arm_qpos is None:
        return DexHandLiftResult(False, False, False, np.inf, np.inf)

    full_qpos = agent.robot.get_qpos().clone()
    full_qpos[:, _indices_numpy(contract.arm.active_joint_indices)] = torch.as_tensor(
        arm_qpos, dtype=full_qpos.dtype, device=full_qpos.device
    )
    full_qpos[:, _indices_numpy(contract.hand.active_joint_indices)] = torch.as_tensor(
        target_hand, dtype=full_qpos.dtype, device=full_qpos.device
    )
    agent.robot.set_qpos(full_qpos)
    agent.robot.set_qvel(torch.zeros_like(agent.robot.get_qvel()))
    _sync_after_state_write(env)
    agent.controller.reset()

    achieved = _current_palm_world(agent)
    _, position_error, rotation_error = _pose_servo_delta(agent, achieved, target_palm)
    ik_success = (
        position_error <= float(max_position_error_m)
        and rotation_error <= float(max_rotation_error_rad)
    )
    if not ik_success:
        return DexHandLiftResult(
            False, False, False, position_error, float(np.rad2deg(rotation_error))
        )

    initial_height = _object_height(env)
    heights = [initial_height]
    terminated = _hold_grasp_state(env, contract, target_hand, settle_steps, heights)
    if not terminated:
        lift_target = target_palm.copy()
        lift_target[2, 3] += np.float32(lift_height_m)
        phase_records = []
        terminated = _run_pose_phase(
            env,
            name="lift",
            target_palm_world=lift_target,
            start_hand=target_hand,
            target_hand=target_hand,
            steps=lift_steps,
            pose_config=DexHandExecutionConfig(
                lift_height_m=lift_height_m,
                max_final_position_error_m=max_position_error_m,
                max_final_rotation_error_rad=max_rotation_error_rad,
            ),
            controller_contract=contract,
            camera_names=[],
            frames_by_camera={},
            object_heights=heights,
            phase_records=phase_records,
            arm_trajectory=None,
            trajectory_phase_ids=None,
            phase_id=0,
        )
    success = (
        not terminated
        and _is_grasping(env)
        and heights[-1] - initial_height >= float(lift_success_threshold_m)
    )
    return DexHandLiftResult(
        bool(success), True, bool(terminated), position_error, float(np.rad2deg(rotation_error))
    )


@dataclass(frozen=True)
class _ControllerContract:
    arm_key: str
    hand_key: str
    arm: Any
    hand: Any
    action_mapping: dict[str, tuple[int, int]]
    hold_targets: dict[str, np.ndarray]


def execute_refined_dexhand_grasp(
    env,
    *,
    refined_hand_trans_world: np.ndarray,
    refined_hand_global_orient_world: np.ndarray,
    refined_hand_joints: np.ndarray,
    refined_hand_joint_names: list[str],
    object_center_world: np.ndarray,
    camera_names: list[str],
    config: DexHandExecutionConfig | None = None,
) -> DexHandExecutionResult:
    """Execute a refined pose through RoboDex's native end-effector controller."""
    config = DexHandExecutionConfig() if config is None else config
    _validate_config(config)
    agent = env.unwrapped.agent
    controller = agent.controller
    contract = _controller_contract(agent, controller)
    arm_controller = contract.arm
    hand_controller = contract.hand

    world_t_hand_root = _transform_pose(
        np.eye(4, dtype=np.float32),
        refined_hand_trans_world,
        refined_hand_global_orient_world,
    )
    hand_root_t_palm = np.eye(4, dtype=np.float32)
    hand_root_t_palm[2, 3] = float(config.palm_offset_from_hand_root_m)
    world_t_grasp_palm = (world_t_hand_root @ hand_root_t_palm).astype(np.float32)
    object_center_world = np.asarray(object_center_world, dtype=np.float32).reshape(3)
    approach = _normalize(object_center_world - world_t_grasp_palm[:3, 3])

    world_t_pregrasp_palm = world_t_grasp_palm.copy()
    world_t_pregrasp_palm[:3, 3] -= approach * np.float32(config.pregrasp_distance_m)
    world_t_lift_palm = world_t_grasp_palm.copy()
    world_t_lift_palm[2, 3] += np.float32(config.lift_height_m)

    _, hand_qpos0, _ = _current_joint_positions(
        agent, arm_controller, hand_controller
    )
    target_hand_qpos, clamped_hand_joint_count = _map_and_clamp_hand_joints(
        refined_hand_joints,
        refined_hand_joint_names,
        getattr(agent, "right_hand_joint_names", agent.hand_joint_names),
        hand_controller,
    )
    contracted_hand_qpos = _contract_hand_joints(
        target_hand_qpos, hand_controller, config.contract_fraction
    )
    preshape_hand_qpos = (
        hand_qpos0
        + np.float32(config.preshape_fraction) * (target_hand_qpos - hand_qpos0)
    ).astype(np.float32)

    frames_by_camera = {name: [] for name in camera_names}
    initial_object_height = _object_height(env)
    object_heights = [initial_object_height]
    phase_records: list[dict[str, Any]] = []
    arm_trajectory = (
        [_current_arm_qpos(agent, arm_controller)]
        if config.record_arm_trajectory
        else None
    )
    trajectory_phase_ids = [0] if config.record_arm_trajectory else None
    terminated = False
    execution_status = "completed"
    failure_reason = None

    terminated = _run_pose_phase(
        env,
        name="move_to_pregrasp",
        target_palm_world=world_t_pregrasp_palm,
        start_hand=hand_qpos0,
        target_hand=hand_qpos0,
        steps=config.move_steps,
        pose_config=config,
        controller_contract=contract,
        camera_names=camera_names,
        frames_by_camera=frames_by_camera,
        object_heights=object_heights,
        phase_records=phase_records,
        arm_trajectory=arm_trajectory,
        trajectory_phase_ids=trajectory_phase_ids,
        phase_id=1,
    )
    pregrasp_arm_qpos = _current_arm_qpos(agent, arm_controller)
    if terminated:
        execution_status = "terminated_early"
        failure_reason = "environment_terminated_or_truncated_during_pregrasp"
    elif config.require_pose_convergence and not _last_pose_phase_valid(phase_records):
        terminated = True
        execution_status = "rejected_pregrasp_pose"
        failure_reason = _pose_failure_reason("pregrasp", phase_records[-1])
    if not terminated:
        terminated = _run_phase(
            env,
            name="preshape_hand",
            start_hand=hand_qpos0,
            target_hand=preshape_hand_qpos,
            steps=config.preshape_steps,
            controller_contract=contract,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
            arm_trajectory=arm_trajectory,
            trajectory_phase_ids=trajectory_phase_ids,
            phase_id=2,
        )
    if not terminated:
        terminated = _run_pose_phase(
            env,
            name="approach_grasp",
            target_palm_world=world_t_grasp_palm,
            start_hand=preshape_hand_qpos,
            target_hand=preshape_hand_qpos,
            steps=config.approach_steps,
            pose_config=config,
            controller_contract=contract,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
            arm_trajectory=arm_trajectory,
            trajectory_phase_ids=trajectory_phase_ids,
            phase_id=3,
        )
    grasp_arm_qpos = _current_arm_qpos(agent, arm_controller)
    if (
        not terminated
        and config.require_pose_convergence
        and not _last_pose_phase_valid(phase_records)
    ):
        terminated = True
        execution_status = "rejected_grasp_pose"
        failure_reason = _pose_failure_reason("grasp", phase_records[-1])
    if not terminated:
        terminated = _run_phase(
            env,
            name="close_hand",
            start_hand=preshape_hand_qpos,
            target_hand=target_hand_qpos,
            steps=config.close_steps,
            controller_contract=contract,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
            arm_trajectory=arm_trajectory,
            trajectory_phase_ids=trajectory_phase_ids,
            phase_id=4,
        )
    is_grasping_after_close = not terminated and _is_grasping(env)
    if not terminated:
        terminated = _run_phase(
            env,
            name="settle",
            start_hand=target_hand_qpos,
            target_hand=target_hand_qpos,
            steps=config.settle_steps,
            controller_contract=contract,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
            arm_trajectory=arm_trajectory,
            trajectory_phase_ids=trajectory_phase_ids,
            phase_id=5,
        )
    if not terminated:
        terminated = _run_phase(
            env,
            name="contract_hand",
            start_hand=target_hand_qpos,
            target_hand=contracted_hand_qpos,
            steps=config.contract_steps,
            controller_contract=contract,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
            arm_trajectory=arm_trajectory,
            trajectory_phase_ids=trajectory_phase_ids,
            phase_id=6,
        )
    if not terminated:
        terminated = _run_pose_phase(
            env,
            name="lift",
            target_palm_world=world_t_lift_palm,
            start_hand=contracted_hand_qpos,
            target_hand=contracted_hand_qpos,
            steps=config.lift_steps,
            pose_config=config,
            controller_contract=contract,
            camera_names=camera_names,
            frames_by_camera=frames_by_camera,
            object_heights=object_heights,
            phase_records=phase_records,
            arm_trajectory=arm_trajectory,
            trajectory_phase_ids=trajectory_phase_ids,
            phase_id=7,
        )
        if terminated:
            execution_status = "terminated_early"
            failure_reason = "environment_terminated_or_truncated_during_lift"
        elif config.require_pose_convergence and not _last_pose_phase_valid(phase_records):
            execution_status = "rejected_lift_pose"
            failure_reason = _pose_failure_reason("lift", phase_records[-1])
    if terminated and execution_status == "completed":
        execution_status = "terminated_early"
        phase = phase_records[-1]["name"]
        failure_reason = f"environment_terminated_or_truncated_during_{phase}"
    lift_arm_qpos = _current_arm_qpos(agent, arm_controller)
    phase_records.insert(
        0,
        {
            "name": "planning",
            "approach_direction_world": approach.astype(float).tolist(),
            "target_palm_world": world_t_grasp_palm.astype(float).tolist(),
            "pregrasp_palm_world": world_t_pregrasp_palm.astype(float).tolist(),
            "lift_palm_world": world_t_lift_palm.astype(float).tolist(),
            "clamped_hand_joint_count": clamped_hand_joint_count,
        },
    )
    is_grasping_after_lift = execution_status == "completed" and _is_grasping(env) and (
        object_heights[-1] - initial_object_height
        >= float(config.lift_success_threshold_m)
    )
    return DexHandExecutionResult(
        frames_by_camera=frames_by_camera,
        phase_records=phase_records,
        pregrasp_arm_qpos=pregrasp_arm_qpos,
        grasp_arm_qpos=grasp_arm_qpos,
        lift_arm_qpos=lift_arm_qpos,
        target_hand_qpos=target_hand_qpos,
        initial_object_height=initial_object_height,
        final_object_height=object_heights[-1],
        max_object_height=max(object_heights),
        final_palm_world=to_numpy(
            getattr(agent, "right_palm_link", agent.palm_link).pose.p
        )[0].astype(float).tolist(),
        is_grasping_after_close=is_grasping_after_close,
        is_grasping_after_lift=is_grasping_after_lift,
        execution_status=execution_status,
        failure_reason=failure_reason,
        arm_qpos_trajectory=(
            np.stack(arm_trajectory).astype(np.float32)
            if arm_trajectory is not None
            else np.empty((0, 7), dtype=np.float32)
        ),
        trajectory_phase_ids=(
            np.asarray(trajectory_phase_ids, dtype=np.uint8)
            if trajectory_phase_ids is not None
            else np.empty((0,), dtype=np.uint8)
        ),
    )


def _controller_contract(agent, controller) -> _ControllerContract:
    controllers = getattr(controller, "controllers", {})
    mapping = getattr(controller, "action_mapping", None)
    if not isinstance(mapping, dict) or set(mapping) != set(controllers):
        raise RuntimeError("controller action_mapping does not match its controllers")

    if set(controllers) == {"arm", "hand"}:
        arm_key, hand_key = "arm", "hand"
        passive_keys: tuple[str, ...] = ()
    elif set(controllers) == {"left_arm", "right_arm", "left_hand", "right_hand"}:
        arm_key, hand_key = "right_arm", "right_hand"
        passive_keys = ("left_arm", "left_hand")
    else:
        raise RuntimeError(
            "expected a single-arm or dual-arm dex-hand controller, got "
            f"{sorted(controllers)}"
        )

    full_qpos = to_numpy(agent.robot.get_qpos())[0].astype(np.float32)
    hold_targets = {}
    for key in passive_keys:
        passive = controllers[key]
        if key.endswith("_arm"):
            hold_targets[key] = np.zeros(passive.single_action_space.shape, dtype=np.float32)
        else:
            hold_targets[key] = full_qpos[
                _indices_numpy(passive.active_joint_indices)
            ].copy()
    return _ControllerContract(
        arm_key=arm_key,
        hand_key=hand_key,
        arm=controllers[arm_key],
        hand=controllers[hand_key],
        action_mapping=mapping,
        hold_targets=hold_targets,
    )


def _current_joint_positions(agent, arm_controller, hand_controller):
    full = to_numpy(agent.robot.get_qpos())[0].astype(np.float32)
    arm_indices = _indices_numpy(arm_controller.active_joint_indices)
    hand_indices = _indices_numpy(hand_controller.active_joint_indices)
    return full[arm_indices], full[hand_indices], full


def _current_arm_qpos(agent, arm_controller) -> np.ndarray:
    full = to_numpy(agent.robot.get_qpos())[0].astype(np.float32)
    return full[_indices_numpy(arm_controller.active_joint_indices)].copy()


def _solve_arm_ik(agent, arm_controller, target_world, iterations):
    from mani_skill.utils.structs import Pose

    root_world = to_numpy(agent.robot.pose.to_transformation_matrix())[0].astype(np.float32)
    target_root = _invert_transform(root_world) @ np.asarray(target_world, np.float32)
    qpos = agent.robot.get_qpos().clone()
    target_quat_xyzw = Rotation.from_matrix(target_root[:3, :3]).as_quat()
    target_quat_wxyz = target_quat_xyzw[[3, 0, 1, 2]].astype(np.float32)
    target_pose = Pose.create_from_pq(
        p=torch.as_tensor(target_root[:3, 3], device=qpos.device),
        q=torch.as_tensor(target_quat_wxyz, device=qpos.device),
    )
    solution = None
    for _ in range(max(1, int(iterations))):
        solution = arm_controller.kinematics.compute_ik(
            pose=target_pose,
            q0=qpos,
            is_delta_pose=False,
            solver_config={"type": "levenberg_marquardt", "alpha": 1.0},
        )
        if solution is None:
            return None
        qpos[:, _indices_numpy(arm_controller.active_joint_indices)] = solution
    return to_numpy(solution)[0].astype(np.float32)


def _sync_after_state_write(env):
    scene = env.unwrapped.scene
    if scene.gpu_sim_enabled:
        scene._gpu_apply_all()
        scene.px.gpu_update_articulation_kinematics()
        scene._gpu_fetch_all()


def _hold_grasp_state(env, contract, hand_qpos, steps, object_heights):
    arm_action = np.zeros(contract.arm.single_action_space.shape, dtype=np.float32)
    for _ in range(int(steps)):
        action = _compose_action(contract, arm_action, hand_qpos)
        _, _, terminated, truncated, _ = env.step(action)
        object_heights.append(_object_height(env))
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            return True
    return False


def _map_and_clamp_hand_joints(
    joints, source_names, target_names, hand_controller
) -> tuple[np.ndarray, int]:
    source = np.asarray(joints, dtype=np.float32).reshape(-1)
    if source.shape[0] != len(source_names):
        raise ValueError("refined hand joints and names have different lengths")
    normalized_source_names = [name.removeprefix("right_") for name in source_names]
    normalized_target_names = [name.removeprefix("right_") for name in target_names]
    if len(set(normalized_source_names)) != len(normalized_source_names):
        raise ValueError("refined hand joint names are ambiguous after right-prefix removal")
    values = dict(zip(normalized_source_names, source, strict=True))
    missing = [name for name in normalized_target_names if name not in values]
    target_name_set = set(normalized_target_names)
    extra = [name for name in normalized_source_names if name not in target_name_set]
    if missing or extra:
        raise ValueError(f"hand joint-name mismatch; missing={missing}, extra={extra}")
    ordered = np.asarray([values[name] for name in normalized_target_names], dtype=np.float32)
    low = np.asarray(hand_controller.single_action_space.low, dtype=np.float32)
    high = np.asarray(hand_controller.single_action_space.high, dtype=np.float32)
    clamped = np.clip(ordered, low, high)
    return clamped.astype(np.float32), int(np.count_nonzero(clamped != ordered))


def _contract_hand_joints(target, hand_controller, fraction: float) -> np.ndarray:
    """Move the grasp target a little farther toward the hand's closed limit."""
    low = np.asarray(hand_controller.single_action_space.low, dtype=np.float32)
    high = np.asarray(hand_controller.single_action_space.high, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    return np.clip(target + np.float32(fraction) * (high - target), low, high).astype(
        np.float32
    )


def _run_phase(
    env,
    *,
    name,
    start_hand,
    target_hand,
    steps,
    controller_contract,
    camera_names,
    frames_by_camera,
    object_heights,
    phase_records,
    arm_trajectory,
    trajectory_phase_ids,
    phase_id,
) -> bool:
    terminated_early = False
    completed_steps = 0
    arm = np.zeros(controller_contract.arm.single_action_space.shape, dtype=np.float32)
    for step in range(int(steps)):
        alpha = np.float32((step + 1) / max(int(steps), 1))
        hand = start_hand + alpha * (target_hand - start_hand)
        action = _compose_action(controller_contract, arm, hand)
        obs, _, terminated, truncated, _ = env.step(action)
        for camera_name in camera_names:
            frame = extract_base_camera_rgbd(obs, camera_name)
            frames_by_camera[camera_name].append(
                np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
            )
        object_heights.append(_object_height(env))
        if arm_trajectory is not None:
            arm_trajectory.append(
                _current_arm_qpos(env.unwrapped.agent, controller_contract.arm)
            )
            trajectory_phase_ids.append(int(phase_id))
        completed_steps += 1
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            terminated_early = True
            break
    phase_records.append(
        {"name": name, "requested_steps": int(steps), "completed_steps": completed_steps,
         "terminated_early": terminated_early}
    )
    return terminated_early


def _run_pose_phase(
    env,
    *,
    name,
    target_palm_world,
    start_hand,
    target_hand,
    steps,
    pose_config,
    controller_contract,
    camera_names,
    frames_by_camera,
    object_heights,
    phase_records,
    arm_trajectory,
    trajectory_phase_ids,
    phase_id,
) -> bool:
    terminated_early = False
    completed_steps = 0
    position_error_m = float("inf")
    rotation_error_rad = float("inf")
    phase_start = _current_palm_world(env.unwrapped.agent)
    _, initial_position_error_m, initial_rotation_error_rad = _pose_servo_delta(
        env.unwrapped.agent, phase_start, target_palm_world
    )
    max_commanded_position_step_m = 0.0
    max_commanded_rotation_step_rad = 0.0
    trajectory_steps = max(
        1, int(round(int(steps) * (1.0 - pose_config.pose_target_hold_fraction)))
    )
    for step in range(int(steps)):
        alpha = _smoothstep(min((step + 1) / trajectory_steps, 1.0))
        hand = start_hand + alpha * (target_hand - start_hand)
        waypoint = _interpolate_pose(phase_start, target_palm_world, alpha)
        current = _current_palm_world(env.unwrapped.agent)
        raw_arm, position_error_m, rotation_error_rad = _pose_servo_delta(
            env.unwrapped.agent,
            current,
            waypoint,
            position_gain=pose_config.pose_position_gain,
            rotation_gain=pose_config.pose_rotation_gain,
            max_position_step_m=pose_config.max_position_step_m,
            max_rotation_step_rad=pose_config.max_rotation_step_rad,
            position_deadband_m=pose_config.position_deadband_m,
            rotation_deadband_rad=pose_config.rotation_deadband_rad,
        )
        max_commanded_position_step_m = max(
            max_commanded_position_step_m, float(np.linalg.norm(raw_arm[:3]))
        )
        max_commanded_rotation_step_rad = max(
            max_commanded_rotation_step_rad, float(np.linalg.norm(raw_arm[3:]))
        )
        arm = _encode_normalized_controller_action(controller_contract.arm, raw_arm)
        action = _compose_action(controller_contract, arm, hand)
        obs, _, terminated, truncated, _ = env.step(action)
        for camera_name in camera_names:
            frame = extract_base_camera_rgbd(obs, camera_name)
            frames_by_camera[camera_name].append(
                np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8)
            )
        object_heights.append(_object_height(env))
        if arm_trajectory is not None:
            arm_trajectory.append(
                _current_arm_qpos(env.unwrapped.agent, controller_contract.arm)
            )
            trajectory_phase_ids.append(int(phase_id))
        completed_steps += 1
        if bool(np.asarray(terminated).item()) or bool(np.asarray(truncated).item()):
            terminated_early = True
            break
    current = _current_palm_world(env.unwrapped.agent)
    _, position_error_m, rotation_error_rad = _pose_servo_delta(
        env.unwrapped.agent, current, target_palm_world
    )
    arm_qpos = _current_arm_qpos(env.unwrapped.agent, controller_contract.arm)
    joint_limit_margins = _joint_limit_margins(
        controller_contract.arm, arm_qpos
    )
    pose_valid = (
        position_error_m <= float(pose_config.max_final_position_error_m)
        and rotation_error_rad <= float(pose_config.max_final_rotation_error_rad)
    )
    phase_records.append(
        {
            "name": name,
            "requested_steps": int(steps),
            "completed_steps": completed_steps,
            "terminated_early": terminated_early,
            "initial_position_error_m": initial_position_error_m,
            "initial_rotation_error_deg": float(
                np.rad2deg(initial_rotation_error_rad)
            ),
            "final_position_error_m": position_error_m,
            "final_rotation_error_deg": float(np.rad2deg(rotation_error_rad)),
            "pose_valid": bool(pose_valid),
            "max_allowed_position_error_m": float(
                pose_config.max_final_position_error_m
            ),
            "max_allowed_rotation_error_deg": float(
                np.rad2deg(pose_config.max_final_rotation_error_rad)
            ),
            "achieved_palm_world": current.astype(float).tolist(),
            "arm_qpos": arm_qpos.astype(float).tolist(),
            "joint_limit_margins_rad": joint_limit_margins.astype(float).tolist(),
            "min_joint_limit_margin_rad": float(joint_limit_margins.min()),
            "max_commanded_position_step_m": max_commanded_position_step_m,
            "max_commanded_rotation_step_deg": float(
                np.rad2deg(max_commanded_rotation_step_rad)
            ),
            "trajectory_steps": trajectory_steps,
            "target_hold_steps": int(steps) - trajectory_steps,
        }
    )
    return terminated_early


def _last_pose_phase_valid(phase_records: list[dict[str, Any]]) -> bool:
    return bool(phase_records and phase_records[-1].get("pose_valid", False))


def _pose_failure_reason(phase: str, record: dict[str, Any]) -> str:
    position_failed = record["final_position_error_m"] > record[
        "max_allowed_position_error_m"
    ]
    rotation_failed = record["final_rotation_error_deg"] > record[
        "max_allowed_rotation_error_deg"
    ]
    if position_failed and rotation_failed:
        suffix = "position_and_rotation_not_converged"
    elif position_failed:
        suffix = "position_not_converged"
    else:
        suffix = "rotation_not_converged"
    return f"{phase}_{suffix}"


def _joint_limit_margins(controller, qpos: np.ndarray) -> np.ndarray:
    limits = np.stack(
        [to_numpy(joint.get_limits())[0].astype(np.float32) for joint in controller.joints],
        axis=0,
    )
    qpos = np.asarray(qpos, dtype=np.float32).reshape(-1)
    if limits.shape != (qpos.size, 2):
        raise RuntimeError(
            f"arm joint limits have shape {limits.shape}, expected {(qpos.size, 2)}"
        )
    return np.minimum(qpos - limits[:, 0], limits[:, 1] - qpos).astype(np.float32)


def _pose_servo_delta(
    agent,
    current,
    target,
    *,
    position_gain: float = 1.0,
    rotation_gain: float = 1.0,
    max_position_step_m: float | None = None,
    max_rotation_step_rad: float | None = None,
    position_deadband_m: float = 0.0,
    rotation_deadband_rad: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    current = np.asarray(current, dtype=np.float32).reshape(4, 4)
    target = np.asarray(target, dtype=np.float32).reshape(4, 4)
    root = to_numpy(agent.robot.pose.to_transformation_matrix())[0].astype(np.float32)
    position_error_world = target[:3, 3] - current[:3, 3]
    rotation_error_world = target[:3, :3] @ current[:3, :3].T
    position_error_root = root[:3, :3].T @ position_error_world
    rotation_error_root = root[:3, :3].T @ rotation_error_world @ root[:3, :3]
    rotation_error = Rotation.from_matrix(rotation_error_root)
    position_command = position_error_root * np.float32(position_gain)
    rotation_command = -rotation_error.as_rotvec() * float(rotation_gain)
    position_command = _apply_deadband_and_norm_limit(
        position_command, position_deadband_m, max_position_step_m
    )
    rotation_command = _apply_deadband_and_norm_limit(
        rotation_command, rotation_deadband_rad, max_rotation_step_rad
    )
    raw = np.concatenate([position_command, rotation_command]).astype(np.float32)
    return (
        raw,
        float(np.linalg.norm(position_error_world)),
        float(rotation_error.magnitude()),
    )


def _smoothstep(alpha: float) -> np.float32:
    alpha = np.float32(np.clip(alpha, 0.0, 1.0))
    return np.float32(alpha * alpha * (3.0 - 2.0 * alpha))


def _interpolate_pose(start, target, alpha: float) -> np.ndarray:
    start = np.asarray(start, dtype=np.float32).reshape(4, 4)
    target = np.asarray(target, dtype=np.float32).reshape(4, 4)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    interpolated = np.eye(4, dtype=np.float32)
    interpolated[:3, 3] = start[:3, 3] + np.float32(alpha) * (
        target[:3, 3] - start[:3, 3]
    )
    start_rotation = Rotation.from_matrix(start[:3, :3])
    relative = start_rotation.inv() * Rotation.from_matrix(target[:3, :3])
    interpolated[:3, :3] = (
        start_rotation * Rotation.from_rotvec(alpha * relative.as_rotvec())
    ).as_matrix().astype(np.float32)
    return interpolated


def _apply_deadband_and_norm_limit(vector, deadband, max_norm) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= float(deadband):
        return np.zeros(3, dtype=np.float32)
    if max_norm is not None and norm > float(max_norm):
        vector = vector * np.float32(float(max_norm) / norm)
    return vector.astype(np.float32)


def _encode_normalized_controller_action(controller, raw_action) -> np.ndarray:
    raw_action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
    original_space = getattr(controller, "_original_single_action_space", None)
    if original_space is None:
        return np.clip(
            raw_action,
            np.asarray(controller.single_action_space.low, dtype=np.float32),
            np.asarray(controller.single_action_space.high, dtype=np.float32),
        )
    raw_low = np.asarray(original_space.low, dtype=np.float32)
    raw_high = np.asarray(original_space.high, dtype=np.float32)
    clipped = np.clip(raw_action, raw_low, raw_high)
    action_low = np.asarray(controller.single_action_space.low, dtype=np.float32)
    action_high = np.asarray(controller.single_action_space.high, dtype=np.float32)
    return (
        action_low
        + (clipped - raw_low) * (action_high - action_low) / (raw_high - raw_low)
    ).astype(np.float32)


def _current_palm_world(agent) -> np.ndarray:
    palm = getattr(agent, "right_palm_link", agent.palm_link)
    return to_numpy(palm.pose.to_transformation_matrix())[0].astype(np.float32)


def _compose_action(contract: _ControllerContract, arm, hand):
    mapping = contract.action_mapping
    dimension = max(end for _, end in mapping.values())
    action = np.zeros(dimension, dtype=np.float32)
    for key, target in contract.hold_targets.items():
        start, end = mapping[key]
        if end - start != target.size:
            raise RuntimeError(f"controller action mapping does not match {key} dimensions")
        action[start:end] = target
    arm_start, arm_end = mapping[contract.arm_key]
    hand_start, hand_end = mapping[contract.hand_key]
    if arm_end - arm_start != arm.size or hand_end - hand_start != hand.size:
        raise RuntimeError("controller action mapping does not match arm/hand dimensions")
    action[arm_start:arm_end] = arm
    action[hand_start:hand_end] = hand
    return action


def _transform_pose(parent_t_frame, trans, rotvec):
    frame_t_pose = np.eye(4, dtype=np.float32)
    frame_t_pose[:3, :3] = Rotation.from_rotvec(
        np.asarray(rotvec, dtype=np.float32).reshape(3)
    ).as_matrix().astype(np.float32)
    frame_t_pose[:3, 3] = np.asarray(trans, dtype=np.float32).reshape(3)
    return (np.asarray(parent_t_frame, dtype=np.float32).reshape(4, 4) @ frame_t_pose).astype(
        np.float32
    )


def _transform_point(transform, point):
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    point = np.asarray(point, dtype=np.float32).reshape(3)
    return (transform[:3, :3] @ point + transform[:3, 3]).astype(np.float32)


def _invert_transform(transform):
    transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
    inverse = np.eye(4, dtype=np.float32)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("cannot derive approach direction from coincident object and palm")
    return (vector / norm).astype(np.float32)


def _indices_numpy(indices):
    return to_numpy(indices).astype(np.int64).reshape(-1)


def _object_height(env):
    return float(to_numpy(env.unwrapped.obj.pose.p)[0, 2])


def _is_grasping(env):
    agent = env.unwrapped.agent
    obj = env.unwrapped.obj
    if not hasattr(agent, "right_tip_links"):
        try:
            return bool(to_numpy(agent.is_grasping(obj)).reshape(-1)[0])
        except NotImplementedError:
            pass

    # Match RoboDex's loose-grasp milestone, restricted to the controlled right hand.
    object_position = to_numpy(obj.pose.p)[0].astype(np.float32)
    tip_links = getattr(agent, "right_tip_links", agent.tip_links)
    tip_positions = np.stack(
        [to_numpy(link.pose.p)[0].astype(np.float32) for link in tip_links],
        axis=0,
    )
    distances = np.linalg.norm(tip_positions - object_position[None, :], axis=1)
    return bool(np.count_nonzero(distances < 0.07) >= 2 and distances.mean() < 0.09)


def _validate_config(config):
    if config.pregrasp_distance_m <= 0.0 or config.lift_height_m <= 0.0:
        raise ValueError("pregrasp distance and lift height must be positive")
    if config.lift_success_threshold_m <= 0.0:
        raise ValueError("lift_success_threshold_m must be positive")
    if not 0.0 <= config.preshape_fraction <= 1.0:
        raise ValueError("preshape_fraction must be between 0 and 1")
    if not 0.0 <= config.contract_fraction <= 1.0:
        raise ValueError("contract_fraction must be between 0 and 1")
    if not 0.0 < config.pose_position_gain <= 1.0:
        raise ValueError("pose_position_gain must be in (0, 1]")
    if not 0.0 < config.pose_rotation_gain <= 1.0:
        raise ValueError("pose_rotation_gain must be in (0, 1]")
    if config.max_position_step_m <= 0.0 or config.max_rotation_step_rad <= 0.0:
        raise ValueError("pose command step limits must be positive")
    if config.position_deadband_m < 0.0 or config.rotation_deadband_rad < 0.0:
        raise ValueError("pose command deadbands must be non-negative")
    if not 0.0 <= config.pose_target_hold_fraction < 1.0:
        raise ValueError("pose_target_hold_fraction must be in [0, 1)")
    if config.max_final_position_error_m <= 0.0:
        raise ValueError("max_final_position_error_m must be positive")
    if config.max_final_rotation_error_rad <= 0.0:
        raise ValueError("max_final_rotation_error_rad must be positive")
    for name in ("move_steps", "preshape_steps", "approach_steps", "close_steps", "settle_steps", "contract_steps", "lift_steps"):
        if int(getattr(config, name)) <= 0:
            raise ValueError(f"{name} must be positive")
