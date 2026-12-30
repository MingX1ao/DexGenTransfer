"""Object presentation and support settings shared by grasp execution workflows."""
from __future__ import annotations

import numpy as np

# YCB objects that need a non-default presentation for reliable grasp execution.
# In the z-up world frame, clockwise yaw is negative when viewed from above.
YCB_CLOCKWISE_90_IDS = frozenset(
    {6, 9, 10, 15, 17, 21, 22, 26, 30, 31, 32, 37, 38, 43, 44}
)
YCB_SUSPENDED_SUPPORT_IDS = frozenset(
    {
        7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 26, 30, 31, 32, 33, 35, 37, 38, 40, 42, 43, 44,
        50, 53, 54, 55, 56, 57, 59, 62, 63, 73,
    }
)
YCB_SUPPORT_HALF_SIZE_XY_M = (0.12, 0.12)
YCB_FOUR_FINGER_CONTRACT_03_IDS = frozenset({15, 17, 53, 54, 55, 56, 57})
YCB_VARIANT_COUNTS = {63: 2, 65: 10, 70: 2, 72: 5, 73: 7}


def set_object_planar_pose(
    env,
    *,
    xy: tuple[float, float],
    yaw_deg: float,
) -> None:
    """Fix object x, y, and yaw while preserving RoboDex's tabletop z."""
    from mani_skill.utils.structs.pose import Pose

    base_env = env.unwrapped
    position = base_env.obj.pose.p.clone()
    position[:, 0] = float(xy[0])
    position[:, 1] = float(xy[1])

    yaw = np.deg2rad(yaw_deg)
    orientation = base_env.obj.pose.q.clone()
    orientation[:, 0] = np.cos(yaw / 2.0)
    orientation[:, 1] = 0.0
    orientation[:, 2] = 0.0
    orientation[:, 3] = np.sin(yaw / 2.0)
    base_env.obj.set_pose(Pose.create_from_pq(p=position, q=orientation))


def ycb_object_specialization(obj_id: int | None) -> dict[str, object]:
    """Use the default presentation when no YCB ID applies."""
    return {
        "clockwise_90_about_world_z": obj_id in YCB_CLOCKWISE_90_IDS,
        "yaw_offset_deg": -90.0 if obj_id in YCB_CLOCKWISE_90_IDS else 0.0,
        "use_suspended_support": obj_id in YCB_SUSPENDED_SUPPORT_IDS,
        "support_persists_for_episode": obj_id in YCB_SUSPENDED_SUPPORT_IDS,
        "support_half_size_xy_m": list(YCB_SUPPORT_HALF_SIZE_XY_M),
        "four_finger_contract_03": obj_id in YCB_FOUR_FINGER_CONTRACT_03_IDS,
        "variant_count": YCB_VARIANT_COUNTS.get(obj_id, 1),
        "variant_result_policy": (
            "representative_result_applies_to_all_variants"
            if obj_id in YCB_VARIANT_COUNTS
            else "single_variant"
        ),
    }


def raise_object_for_suspension(env, *, height_m: float) -> None:
    """Move the dynamic object from the tabletop onto its suspended support."""
    from mani_skill.utils.structs.pose import Pose

    if height_m < 0.0:
        raise ValueError("suspension height must be non-negative")
    base_env = env.unwrapped
    position = base_env.obj.pose.p.clone()
    position[:, 2] += float(height_m)
    base_env.obj.set_pose(Pose.create_from_pq(p=position, q=base_env.obj.pose.q.clone()))


def build_object_support(env, center_xy, height_m, half_size_xy, thickness_m=0.01):
    """Build an invisible platform colliding only with the selected object."""
    import sapien

    support_bit = 1 << 30
    builder = env.scene.create_actor_builder()
    builder.set_scene_idxs([0])
    half_z = thickness_m / 2.0
    builder.add_box_collision(half_size=[*half_size_xy, half_z])
    builder.collision_groups = [support_bit, support_bit, 0, 0]
    builder.initial_pose = sapien.Pose(p=[*center_xy, height_m - half_z])
    support = builder.build_kinematic(name="anygrasp_object_support")
    for group in (0, 1):
        env.obj.set_collision_group_bit(group=group, bit_idx=30, bit=1)
    return support
