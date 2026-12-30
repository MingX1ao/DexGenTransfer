"""Adapt the registered RoboDex YCB tasks to a free hand."""

from __future__ import annotations

import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from sapien_env.simulation.free_hand_agent import (
    FREE_HAND_ROBOT_UIDS,
    evaluate_free_hand,
    reset_free_hand,
)
from sapien_env.simulation.object_setup import build_object_support


def configure_ycb_env(env_class, env_id, center_xy, height_m, half_size_xy):
    env_class._free_hand_support = (center_xy, height_m, half_size_xy)
    if not getattr(env_class, "_free_hand_configured", False):
        _install_free_hand(env_class)
        env_class._free_hand_configured = True

    if env_id == "AnyGraspYCBPick-v1" and not getattr(env_class, "_free_hand_registered", False):

        @register_env(env_id, max_episode_steps=100, asset_download_ids=["ycb"])
        class AnyGraspYCBPickEnv(env_class):
            """Free-hand YCB scene using RoboDex object placement."""

        env_class._free_hand_registered = True


def _install_free_hand(env_class):
    load_scene = env_class._load_scene
    initialize_episode = env_class._initialize_episode
    evaluate = env_class.evaluate

    def _load_scene(self, options):
        load_scene(self, options)
        center, height, half_size = self._free_hand_support
        if height is not None and self.robot_uids in FREE_HAND_ROBOT_UIDS:
            self._object_support = build_object_support(self, center, height, half_size)

    def _initialize_episode(self, env_idx, options):
        uid = self.robot_uids
        if uid not in FREE_HAND_ROBOT_UIDS:
            return initialize_episode(self, env_idx, options)
        # RoboDex's Sharpa branch initializes a hand from its rest keyframe.
        self.robot_uids = "panda_sharpa_hand_right"
        try:
            initialize_episode(self, env_idx, options)
        finally:
            self.robot_uids = uid
        reset_free_hand(self, len(env_idx))
        center, _, _ = self._free_hand_support
        pos = self.obj.pose.p.clone()
        pos[env_idx, :2] += torch.as_tensor(center, dtype=pos.dtype, device=self.device)
        self.obj.set_pose(Pose.create_from_pq(p=pos, q=self.obj.pose.q.clone()))

    def _evaluate(self):
        if self.robot_uids in FREE_HAND_ROBOT_UIDS:
            return evaluate_free_hand(self)
        return evaluate(self)

    env_class.SUPPORTED_ROBOTS = [*env_class.SUPPORTED_ROBOTS, *FREE_HAND_ROBOT_UIDS]
    env_class._load_scene = _load_scene
    env_class._initialize_episode = _initialize_episode
    env_class.evaluate = _evaluate
