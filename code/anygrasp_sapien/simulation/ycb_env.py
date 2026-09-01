from __future__ import annotations

import sapien
import torch

from anygrasp_sapien.simulation.free_hand_agent import (
    FREE_ALLEGRO_ROBOT_UID,
    FREE_LEAP_ROBOT_UID,
    FREE_SHARPA_ROBOT_UID,
    FREE_SHADOW_ROBOT_UID,
    FREE_WUJI_HAND2_BETA1_ROBOT_UID,
    FREE_WUJI_ROBOT_UID,
)


FREE_HAND_ROBOT_UIDS = (
    FREE_ALLEGRO_ROBOT_UID,
    FREE_LEAP_ROBOT_UID,
    FREE_SHARPA_ROBOT_UID,
    FREE_SHADOW_ROBOT_UID,
    FREE_WUJI_HAND2_BETA1_ROBOT_UID,
    FREE_WUJI_ROBOT_UID,
)


ENV_ID = "AnyGraspYCBPick-v1"


def register_ycb_env() -> None:
    from mani_skill.utils.registration import register_env

    if getattr(register_ycb_env, "_registered", False):
        return
    ycb_env = _make_ycb_env_class()
    register_env(
        ENV_ID,
        robot_uids="panda_wristcam",
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        obj_id=-1,
        max_episode_steps=100,
        asset_download_ids=["ycb"],
    )(ycb_env)
    register_ycb_env._registered = True


def _make_ycb_env_class():
    import task.grasping as grasping

    class AnyGraspYCBPickEnv(grasping.DexPickSingleYCBEnv):
        SUPPORTED_ROBOTS = [
            *grasping.DexPickSingleYCBEnv.SUPPORTED_ROBOTS,
            *FREE_HAND_ROBOT_UIDS,
        ]

        def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
            # Reuse RoboDex's YCB placement path through its compatible Sharpa
            # branch, then move the hand-only agent out of the camera view.
            robot_uid = self.robot_uids
            self.robot_uids = "panda_sharpa_hand_right"
            try:
                super()._initialize_episode(env_idx, options)
            finally:
                self.robot_uids = robot_uid
            batch_size = len(env_idx)
            init_qpos = torch.as_tensor(
                self.agent.keyframes["rest"].qpos,
                dtype=torch.float32,
                device=self.device,
            ).expand(batch_size, -1).clone()
            self.agent.reset(init_qpos)
            self.agent.robot.set_root_pose(sapien.Pose([-1.5, 0, 0.5]))

        def evaluate(self):
            obj_to_goal_pos = self.goal_site.pose.p - self.obj.pose.p
            is_obj_placed = (
                torch.linalg.norm(obj_to_goal_pos, axis=1) <= self.goal_thresh
            )
            tip_positions = torch.stack(
                [link.pose.p for link in self.agent.tip_links], dim=1
            )
            tip_distances = torch.linalg.norm(
                tip_positions - self.obj.pose.p[:, None, :], dim=-1
            )
            is_grasped = torch.logical_and(
                (tip_distances < 0.07).sum(dim=1) >= 2,
                tip_distances.mean(dim=1) < 0.09,
            )
            return {
                "is_grasped": is_grasped,
                "obj_to_goal_pos": obj_to_goal_pos,
                "is_obj_placed": is_obj_placed,
                "is_robot_static": self.agent.is_static(0.2),
                "success": torch.logical_and(
                    is_obj_placed, self.agent.is_static(0.2)
                ),
            }

    return AnyGraspYCBPickEnv
