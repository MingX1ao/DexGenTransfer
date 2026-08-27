from typing import Any, Union

import numpy as np
import sapien
import torch
from gripper2dex.task.robots.panda_gripper_mobile_base import PandaGripperMobileBase
from gripper2dex.task.robots.panda_impedance import PandaImpedanceDefault
from gripper2dex.task.robots.panda_sharpa_hand_right_angled import (
    PandaSharpaHandRightAngled,
)

from mani_skill import ASSET_DIR
from mani_skill.agents.registration import REGISTERED_AGENTS
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.utils.randomization.pose import random_quaternions
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.io_utils import load_json
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from gripper2dex.task.config.sim_profiles import make_sim_config

WARNED_ONCE = False

# ---- mobile-base ("trolley") variants ----
# These envs put the arm on a wheeled base parked beside a work table, instead of
# bolting it to the table edge. The casters are fixed in the URDF, so the action
# space is unchanged (7 arm joints + gripper) and demos stay layout-compatible.
MOBILE_BASE_GRIPPER_ROBOT_UID = "panda_gripper_mobile_base"
MOBILE_BASE_ROBOT_UIDS = {
    MOBILE_BASE_GRIPPER_ROBOT_UID,
}
SHARPA_ROBOT_UIDS = {"panda_sharpa_hand_right_angled"}
DEX_HAND_ROBOT_UIDS = SHARPA_ROBOT_UIDS
FIXED_BASE_ROOT_POSE = sapien.Pose(p=[-0.615, 0.0, 0.0])
COMPACT_TROLLEY_BASE_POSE = sapien.Pose(p=[-0.76, 0.0, 0.0])
FULL_TROLLEY_BASE_POSE = sapien.Pose(p=[-0.87, 0.0, 0.0])
FULL_TROLLEY_SCALE = 1.0
WORK_TABLE_X_OFFSET = 0.30

# The mobile-base pick task is a deliberately easier variant: one object, a goal
# that never moves, and a spawn box only +/-4 cm wide. Values are load-bearing —
# the teleop demos under
# data_train/env_MobileBaseGripperPickSpecificSingleYCB-v1__obj_012 were recorded
# against exactly these numbers (their env_state carries a constant goal at
# FIXED_GOAL_POSITION), so changing one invalidates that dataset.
EASY_GRASP_YCB_OBJECT_ID = 12  # 012_strawberry
OBJECT_SPAWN_CENTER_XY = (-0.22, -0.11)
OBJECT_SPAWN_XY_HALF_RANGE = 0.04
FIXED_GOAL_POSITION = (-0.22, -0.11, 0.15)

YCB_OBJECT_EXCLUSIONS = {
    "022_windex_bottle",
    "028_skillet_lid",
    "029_plate",
    "059_chain",
}

YCB_MODEL_IDS = tuple(load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").keys())


def ycb_model_id_from_obj_id(obj_id: int) -> str:
    if obj_id < 0:
        raise ValueError("obj_id must be non-negative for direct YCB selection.")
    base_id = f"{int(obj_id):03d}"
    candidates = [key for key in YCB_MODEL_IDS if key == base_id or key.startswith(f"{base_id}_") or key.startswith(f"{base_id}-")]
    if candidates:
        return candidates[0]
    raise ValueError(f"YCB object id {obj_id} does not exist in the asset table.")

@register_env(
    "PickSpecificSingleYCB-v1",
    robot_uids="panda",
    obs_mode="state",
    control_mode="pd_joint_pos",
    render_mode="rgb_array",
    obj_id=0,
    max_episode_steps=100,
    asset_download_ids=["ycb"],
)
@register_env(
    "MobileBaseGripperPickSpecificSingleYCB-v1",
    robot_uids=MOBILE_BASE_GRIPPER_ROBOT_UID,
    obs_mode="state",
    control_mode="pd_joint_pos",
    render_mode="rgb_array",
    obj_id=EASY_GRASP_YCB_OBJECT_ID,
    # 400, not the 100 the other entries use. The teleop demos for this env run
    # 113-367 steps (mean 188) at 20 Hz, so a 100-step limit truncates every
    # episode long before the place-and-settle phase and makes success
    # unreachable — for replay, for PPO, and for policy eval alike.
    max_episode_steps=400,
    asset_download_ids=["ycb"],
)
class DexPickSingleYCBEnv(BaseEnv):
    """
    **Task Description:**
    Pick up a random object sampled from the [YCB dataset](https://www.ycbbenchmarks.com/) and move it to a random goal position

    **Randomizations:**
    - the object's xy position is randomized on top of a table in the region [0.1, 0.1] x [-0.1, -0.1]. It is placed flat on the table
    - the object's z-axis rotation is randomized
    - the object geometry is randomized by randomly sampling any YCB object. (during reconfiguration)

    **Success Conditions:**
    - the object position is within goal_thresh (default 0.025) euclidean distance of the goal position
    - the robot is static (q velocity < 0.2)

    **Goal Specification:**
    - 3D goal position (also visualized in human renders)

    **Additional Notes**
    - On GPU simulation, in order to collect data from every possible object in the YCB database we recommend using at least 128 parallel environments or more, otherwise you will need to reconfigure in order to sample new objects.
    """

    _sample_video_link = "https://github.com/haosulab/ManiSkill/raw/main/figures/environment_demos/PickSingleYCB-v1_rt.mp4"

    SUPPORTED_ROBOTS = [
        "panda",
        MOBILE_BASE_GRIPPER_ROBOT_UID,
        "panda_sharpa_hand_right_angled",
    ]
    agent: Union[
        Panda,
        PandaGripperMobileBase,
        PandaSharpaHandRightAngled,
    ]
    goal_thresh = 0.025
    hand_init_height = 0.3

    # Overridable head/base camera placement.
    # Aligned with the "RoboTwin-style head camera" defined on the qiyan_tasks branch
    # (task/peg_insertion.py): offset behind the robot base along the table width,
    # centered on the arm axis, pitched down at the task. Robot base is at x=-0.615.
    head_camera_eye = [-0.5, -0.15, 0.6]
    head_camera_target = [-0.15, -0.15, 0.10]

    # The aims above frame the fixed-base layout (arm bolted at x=-0.615, objects
    # near x~0). The mobile-base variants park the trolley at x=-0.76 and shift
    # the work table +0.30 in x, so those aims leave the strawberry a few pixels
    # wide at the edge of frame and fully occluded by the arm during the grasp.
    # These were picked by rendering candidate poses against recorded demo
    # states; see eval_videos/ycb012_camera_check/.
    MOBILE_BASE_HEAD_CAMERA_EYE = [-0.62, -0.11, 0.50]
    MOBILE_BASE_HEAD_CAMERA_TARGET = [-0.20, -0.11, 0.10]
    MOBILE_BASE_EXTERNAL_CAMERA_EYE = [-0.45, 0.30, 0.55]
    MOBILE_BASE_EXTERNAL_CAMERA_TARGET = [-0.22, -0.11, 0.10]
    HYBRID_OVERVIEW_CAMERA_EYE = [-0.90, 0.95, 1.30]
    HYBRID_OVERVIEW_CAMERA_TARGET = [-0.10, 0.0, 0.22]
    MOBILE_BASE_HYBRID_OVERVIEW_CAMERA_EYE = [-1.15, 1.00, 1.40]
    MOBILE_BASE_HYBRID_OVERVIEW_CAMERA_TARGET = [-0.30, -0.05, 0.22]

    def __init__(
        self,
        *args,
        robot_uids="panda_wristcam",
        robot_init_qpos_noise=0.02,
        obj_id=-1,
        num_envs=1,
        reconfiguration_freq=None,
        visible_goal_site=False,
        goal_site_visual_radius=None,
        head_camera_eye=None,
        head_camera_target=None,
        online_grasp_planning=False,
        planning_camera_width=640,
        planning_camera_height=480,
        planning_side_camera_eye=(0.30, -0.30, 0.40),
        planning_side_camera_target=(0.0, 0.0, 0.0),
        **kwargs,
    ):
        # Re-aim the third-person cameras for the trolley layout before any
        # explicit override is applied, so a caller passing head_camera_eye
        # still wins. robot_uids is read from the argument because
        # self.robot_uids is not set until super().__init__ below.
        if isinstance(robot_uids, str) and robot_uids in MOBILE_BASE_ROBOT_UIDS:
            self.head_camera_eye = list(self.MOBILE_BASE_HEAD_CAMERA_EYE)
            self.head_camera_target = list(self.MOBILE_BASE_HEAD_CAMERA_TARGET)
            self.external_camera_eye = list(self.MOBILE_BASE_EXTERNAL_CAMERA_EYE)
            self.external_camera_target = list(self.MOBILE_BASE_EXTERNAL_CAMERA_TARGET)
        # Front-camera aim override. The stock aim aims at the table (z=0.10) while
        # the goal floats 0.15-0.30 m above the object, so the marker leaves the top
        # of the frame in about a third of episodes; aiming at z=0.25 recovers most
        # of them. Set before super().__init__ so _default_sensor_configs sees it.
        if head_camera_eye is not None:
            self.head_camera_eye = list(head_camera_eye)
        if head_camera_target is not None:
            self.head_camera_target = list(head_camera_target)
        self.online_grasp_planning = bool(online_grasp_planning)
        self.planning_camera_width = int(planning_camera_width)
        self.planning_camera_height = int(planning_camera_height)
        self.planning_side_camera_eye = list(planning_side_camera_eye)
        self.planning_side_camera_target = list(planning_side_camera_target)
        # Visual size of the goal marker, decoupled from `goal_thresh` (which stays
        # the success tolerance). At the stock radius the marker projects to ~26 px
        # across in a 320x240 front view and the arm occludes most of it, so a
        # vision policy sees it in only ~2/3 of episodes. Enlarging the drawn sphere
        # makes it legible without loosening the task. None keeps radius ==
        # goal_thresh, i.e. main's appearance.
        self.goal_site_visual_radius = goal_site_visual_radius
        # ManiSkill hides `_hidden_objects` before capturing sensor data, so by
        # default the goal sphere is visible only in human renders. A vision policy
        # then has no way to know where to place the object, because the goal is
        # re-randomized every episode and is absent from both the images and the
        # proprioceptive state. Set this to expose the marker to the cameras too.
        self.visible_goal_site = bool(visible_goal_site)
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.model_id = None
        self.all_model_ids = np.array(
            list(load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").keys())
        )
        self.available_model_ids = np.array([k for k in self.all_model_ids if k not in YCB_OBJECT_EXCLUSIONS])
        if obj_id == -1:
            pass
        else:
            model_id = ycb_model_id_from_obj_id(obj_id)
            print(f"Use specific object {model_id}")
            self.available_model_ids = np.array([model_id])
        if reconfiguration_freq is None:
            if num_envs == 1:
                reconfiguration_freq = 1
            else:
                reconfiguration_freq = 0
        super().__init__(
            *args,
            robot_uids=robot_uids,
            reconfiguration_freq=reconfiguration_freq,
            num_envs=num_envs,
            **kwargs,
        )

    @property
    def _is_mobile_base(self) -> bool:
        return isinstance(self.robot_uids, str) and self.robot_uids in MOBILE_BASE_ROBOT_UIDS

    @property
    def _default_sim_config(self):
        # The mobile-base variants are wired to the shared physics profile
        # (400 Hz, solver 24/8, 1 mm contact offset); their demos were recorded
        # under it, and replaying or evaluating under different dynamics would
        # silently invalidate them. The older fixed-base entries keep the
        # hand-written config they were collected and trained under —
        # task/config/sim_profiles.py lists `grasping` as a straggler that must
        # not be rewired without re-validating its existing data.
        if self._is_mobile_base:
            return make_sim_config()
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                max_rigid_contact_count=2**20, max_rigid_patch_count=2**19
            )
        )

    @property
    def _default_sensor_configs(self):
        # The robot base is at x=-0.615 facing +x; objects sit near x~0 on the table.
        # Two complementary third-person views following RoboTwin's convention:
        #   - base_camera     ~ RoboTwin head_camera: high, looking down at the workspace
        #                       where the hand operates (overridable via head_camera_eye/target).
        #   - external_camera ~ RoboTwin observer_camera: high 3/4 (side-back) overview so
        #                       the whole arm + table + object are in frame.
        base_pose = sapien_utils.look_at(eye=self.head_camera_eye, target=self.head_camera_target)
        if self.online_grasp_planning:
            # Match execute_generator_grasp.py exactly: two complementary fixed
            # third-person RGB-D cameras, 640x480 and 40 degree vertical FOV.
            # Keeping both cameras off the wrist ensures the observation is
            # captured before any robot motion and is not invalidated by it.
            side_pose = sapien_utils.look_at(
                eye=self.planning_side_camera_eye,
                target=self.planning_side_camera_target,
            )
            overview_pose = sapien_utils.look_at(
                eye=(
                    self.MOBILE_BASE_HYBRID_OVERVIEW_CAMERA_EYE
                    if self._is_mobile_base
                    else self.HYBRID_OVERVIEW_CAMERA_EYE
                ),
                target=(
                    self.MOBILE_BASE_HYBRID_OVERVIEW_CAMERA_TARGET
                    if self._is_mobile_base
                    else self.HYBRID_OVERVIEW_CAMERA_TARGET
                ),
            )
            return [
                CameraConfig(
                    "base_camera", base_pose,
                    self.planning_camera_width, self.planning_camera_height,
                    np.deg2rad(40), 0.01, 100,
                ),
                CameraConfig(
                    "side_camera", side_pose,
                    self.planning_camera_width, self.planning_camera_height,
                    np.deg2rad(40), 0.01, 100,
                ),
                # Recording only. The hybrid planner explicitly selects the
                # two cameras above, while this wider high view shows the
                # complete arm, dexterous hand and workspace in one frame.
                CameraConfig(
                    "overview_camera", overview_pose,
                    self.planning_camera_width, self.planning_camera_height,
                    np.deg2rad(65), 0.01, 100,
                ),
            ]
        external_pose = sapien_utils.look_at(
            eye=getattr(self, "external_camera_eye", [-0.4, 0.35, 0.7]),
            target=getattr(self, "external_camera_target", [0.0, 0.0, 0.05]),
        )
        return [
            # base_camera matches the qiyan_tasks "RoboTwin-style head camera"
            # (320x240, 58 deg fov ~ RealSense D435).
            CameraConfig("base_camera", base_pose, 320, 240, np.deg2rad(58), 0.01, 100),
            CameraConfig("external_camera", external_pose, 320, 240, np.deg2rad(58), 0.01, 100),
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    @property
    def _robot_base_pose(self):
        """Where the arm's root sits: table edge, or parked trolley for mobile bases."""
        if not self._is_mobile_base:
            return FIXED_BASE_ROOT_POSE
        entry = REGISTERED_AGENTS.get(self.robot_uids)
        scale = (
            getattr(entry.agent_cls, "mobile_base_horizontal_scale", 1.0)
            if entry
            else 1.0
        )
        return (
            COMPACT_TROLLEY_BASE_POSE
            if scale < FULL_TROLLEY_SCALE
            else FULL_TROLLEY_BASE_POSE
        )

    def _load_agent(self, options: dict):
        super()._load_agent(options, self._robot_base_pose)

    def _set_work_table_pose(self):
        """Shift the work table clear of the trolley, matching CabinetPour's layout."""
        if not self._is_mobile_base:
            return
        if self.gpu_sim_enabled and not self.scene._gpu_sim_initialized:
            return
        self.table_scene.table.set_pose(
            sapien.Pose(
                p=[
                    -0.12 + WORK_TABLE_X_OFFSET,
                    0.0,
                    -self.table_scene.table_height,
                ],
                q=[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)],
            )
        )

    def _load_scene(self, options: dict):
        global WARNED_ONCE
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()
        self._set_work_table_pose()

        # randomize the list of all possible models in the YCB dataset
        # then sub-scene i will load model model_ids[i % number_of_ycb_objects]
        model_ids = self._batched_episode_rng.choice(self.available_model_ids, replace=True)
        if (
            self.num_envs > 1
            and self.num_envs < len(self.available_model_ids)
            and self.reconfiguration_freq <= 0
            and not WARNED_ONCE
        ):
            WARNED_ONCE = True
            print(
                """There are less parallel environments than total available models to sample.
                Not all models will be used during interaction even after resets unless you call env.reset(options=dict(reconfigure=True))
                or set reconfiguration_freq to be >= 1."""
            )

        self._objs: list[Actor] = []
        self.obj_heights = []
        for i, model_id in enumerate(model_ids):
            builder = actors.get_actor_builder(
                self.scene,
                id=f"ycb:{model_id}",
            )
            builder.initial_pose = sapien.Pose(p=[0, 0, 0])
            builder.set_scene_idxs([i])
            self._objs.append(builder.build(name=f"{model_id}-{i}"))
            self.remove_from_state_dict_registry(self._objs[-1])
        self.obj = Actor.merge(self._objs, name="ycb_object")
        self.add_to_state_dict_registry(self.obj)

        self.goal_site = actors.build_sphere(
            self.scene,
            radius=(
                self.goal_thresh
                if self.goal_site_visual_radius is None
                else float(self.goal_site_visual_radius)
            ),
            color=[0, 1, 0, 1],
            name="goal_site",
            body_type="kinematic",
            add_collision=False,
            initial_pose=sapien.Pose(),
        )
        if not self.visible_goal_site:
            self._hidden_objects.append(self.goal_site)

    def _after_reconfigure(self, options: dict):
        self.object_zs = []
        for obj in self._objs:
            collision_mesh = obj.get_first_collision_mesh()
            # this value is used to set object pose so the bottom is at z=0
            self.object_zs.append(-collision_mesh.bounding_box.bounds[0, 2])
        self.object_zs = common.to_tensor(self.object_zs, device=self.device)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._set_work_table_pose()
            xyz = torch.zeros((b, 3))
            if self._is_mobile_base:
                # Easy variant: object spawns in a +/-4 cm box centred under a
                # goal that never moves. Both are fixed by the recorded demos.
                spawn_center = torch.tensor(OBJECT_SPAWN_CENTER_XY, dtype=xyz.dtype)
                spawn_noise = torch.rand((b, 2)) * 2.0 - 1.0
                xyz[:, :2] = spawn_center + spawn_noise * OBJECT_SPAWN_XY_HALF_RANGE
            else:
                xyz[:, :2] = torch.rand((b, 2)) * 0.2 - 0.1
            xyz[:, 2] = self.object_zs[env_idx]
            qs = random_quaternions(b, lock_x=True, lock_y=True)
            self.obj.set_pose(Pose.create_from_pq(p=xyz, q=qs))

            if self._is_mobile_base:
                goal_xyz = torch.tensor(FIXED_GOAL_POSITION).expand(b, -1).clone()
            else:
                goal_xyz = torch.zeros((b, 3))
                goal_xyz[:, :2] = torch.rand((b, 2)) * 0.2 - 0.1
                goal_xyz[:, 2] = (torch.rand((b)) + 1.0)/2 * 0.3 + xyz[:, 2]
            self.goal_site.set_pose(Pose.create_from_pq(goal_xyz))

            # Initialize robot arm to a higher position above the table than the default typically used for other table top tasks
            if self.robot_uids in {"panda", MOBILE_BASE_GRIPPER_ROBOT_UID}:
                # fmt: off
                qpos = np.array(
                    [0.0, 0, 0, -np.pi * 2 / 3, 0, np.pi * 2 / 3, np.pi / 4, 0.04, 0.04]
                )
                # fmt: on
                qpos[:-2] += self._episode_rng.normal(
                    0, self.robot_init_qpos_noise, len(qpos) - 2
                )
                self.agent.reset(qpos)
                self.agent.robot.set_root_pose(self._robot_base_pose)
            elif self.robot_uids in DEX_HAND_ROBOT_UIDS:
                arm_qpos = np.array(
                    [0.0, 0, 0, -np.pi * 2 / 3, 0, np.pi * 2 / 3, np.pi / 4]
                )
                arm_qpos += self._episode_rng.normal(
                    0, self.robot_init_qpos_noise, len(arm_qpos)
                )
                qpos = np.concatenate([arm_qpos, np.zeros(len(self.agent.hand_joint_names))])
                # Use the zero-like open pose, clipped for joints whose limits
                # Exclude zero for joints whose limits do not include it.
                # Resetting outside the URDF limits makes PhysX move the hand
                # as soon as the first arm-only policy action is simulated.
                qlimits = self.agent.robot.get_qlimits()[0].cpu().numpy()
                qpos = np.clip(qpos, qlimits[:, 0], qlimits[:, 1])
                self.agent.reset(qpos)
                self.agent.robot.set_root_pose(self._robot_base_pose)
            else:
                raise NotImplementedError(self.robot_uids)

    def evaluate(self):
        obj_to_goal_pos = self.goal_site.pose.p - self.obj.pose.p
        is_obj_placed = torch.linalg.norm(obj_to_goal_pos, axis=1) <= self.goal_thresh
        is_robot_static = self.agent.is_static(0.2)

        if self.robot_uids in DEX_HAND_ROBOT_UIDS:
            tip_positions = torch.stack([link.pose.p for link in self.agent.tip_links], dim=1)
            tip_distances = torch.linalg.norm(tip_positions - self.obj.pose.p[:, None, :], dim=-1)
            is_grasped = torch.logical_and(
                (tip_distances < 0.07).sum(dim=1) >= 2,
                tip_distances.mean(dim=1) < 0.09,
            )
        else:
            is_grasped = self.agent.is_grasping(self.obj)
        return dict(
            is_grasped=is_grasped,
            obj_to_goal_pos=obj_to_goal_pos,
            is_obj_placed=is_obj_placed,
            is_robot_static=is_robot_static,
            success=torch.logical_and(is_obj_placed, is_robot_static),
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            goal_pos=self.goal_site.pose.p,
            is_grasped=info["is_grasped"],
        )
        if "state" in self.obs_mode:
            obs.update(
                tcp_to_goal_pos=self.goal_site.pose.p - self.agent.tcp.pose.p,
                obj_pose=self.obj.pose.raw_pose,
                tcp_to_obj_pos=self.obj.pose.p - self.agent.tcp.pose.p,
                obj_to_goal_pos=self.goal_site.pose.p - self.obj.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp_to_obj_dist = torch.linalg.norm(
            self.obj.pose.p - self.agent.tcp.pose.p, axis=1
        )
        reaching_reward = 1 - torch.tanh(5 * tcp_to_obj_dist)
        reward = reaching_reward.clone()
        reward_terms = {"reaching_reward": reaching_reward}

        if self.robot_uids in DEX_HAND_ROBOT_UIDS:
            opening_reward = torch.zeros_like(reaching_reward)
        else:
            gripper_qpos = self.agent.robot.get_qpos()[:, -2:]
            init_gripper_qpos = torch.tensor(
                [0.04, 0.04], device=gripper_qpos.device
            ).expand(gripper_qpos.shape[0], -1)
            opening_reward = -torch.tanh(3 * tcp_to_obj_dist) * torch.linalg.norm(
                2.5 * (gripper_qpos - init_gripper_qpos), axis=1
            )
        reward += opening_reward
        reward_terms["opening_reward"] = opening_reward

        is_grasped = info["is_grasped"]
        reward += is_grasped
        reward_terms["grasp_reward"] = is_grasped

        obj_to_goal_dist = torch.linalg.norm(
            self.goal_site.pose.p - self.obj.pose.p, axis=1
        )
        place_reward = (1 - torch.tanh(5 * obj_to_goal_dist)) * is_grasped
        reward += place_reward
        reward_terms["place_reward"] = place_reward

        place_bonus = info["is_obj_placed"] * is_grasped
        reward += place_bonus
        reward_terms["place_bonus"] = place_bonus

        static_reward = 1 - torch.tanh(
            5 * torch.linalg.norm(self.agent.robot.get_qvel()[..., :7], axis=1)
        )
        static_reward = static_reward * info["is_obj_placed"] * is_grasped
        reward += static_reward
        reward_terms["static_reward"] = static_reward

        reward_terms["dense_reward_no_success_bonus"] = reward.clone()
        reward[info["success"]] = 10
        info["reward_terms"] = reward_terms
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10
