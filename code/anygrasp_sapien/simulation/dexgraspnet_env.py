from __future__ import annotations

from pathlib import Path

import numpy as np
import sapien
import sapien.physx as physx
import torch

from anygrasp_sapien.simulation.free_hand_agent import (
    FREE_ALLEGRO_ROBOT_UID,
    FREE_LEAP_ROBOT_UID,
    FREE_SHARPA_ROBOT_UID,
    FREE_SHADOW_ROBOT_UID,
    FREE_WUJI_ROBOT_UID,
)


FREE_HAND_ROBOT_UIDS = (
    FREE_ALLEGRO_ROBOT_UID,
    FREE_LEAP_ROBOT_UID,
    FREE_SHARPA_ROBOT_UID,
    FREE_SHADOW_ROBOT_UID,
    FREE_WUJI_ROBOT_UID,
)


ENV_ID = "AnyGraspDexGraspNetPick-v1"


def register_dexgraspnet_env() -> None:
    from mani_skill.utils.registration import register_env

    if getattr(register_dexgraspnet_env, "_registered", False):
        return
    _install_env_class()
    register_env(
        ENV_ID,
        robot_uids="panda_wristcam",
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        obj_id=0,
        max_episode_steps=100,
    )(DexGraspNetPickEnv)
    register_dexgraspnet_env._registered = True


def dexgraspnet_model_ids(mesh_root: str | Path) -> tuple[str, ...]:
    root = Path(mesh_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"DexGraspNet mesh root not found: {root}")
    model_ids = sorted(
        path.name
        for path in root.iterdir()
        if _coacd_dir(path).is_dir() and (_coacd_dir(path) / "decomposed.obj").is_file()
    )
    if not model_ids:
        raise FileNotFoundError(f"No DexGraspNet coacd/decomposed.obj meshes found under {root}")
    return tuple(model_ids)


def dexgraspnet_model_id_from_obj_id(mesh_root: str | Path, obj_id: int) -> str:
    model_ids = dexgraspnet_model_ids(mesh_root)
    if obj_id < 0:
        raise ValueError("obj_id must be non-negative for direct DexGraspNet selection.")
    if obj_id >= len(model_ids):
        raise ValueError(f"DexGraspNet obj_id {obj_id} is out of range [0, {len(model_ids) - 1}].")
    return model_ids[int(obj_id)]


class DexGraspNetPickEnv:
    pass


def _install_env_class() -> None:
    import task.grasping as grasping
    from mani_skill.utils import common
    from mani_skill.utils.building import actors
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs.actor import Actor
    from mani_skill.utils.structs.pose import Pose

    global DexGraspNetPickEnv

    class _DexGraspNetPickEnv(grasping.DexPickSingleYCBEnv):
        """RoboDex pick environment with DexGraspNet mesh objects.

        This class lives outside RoboDex and reuses its robot/camera/reward logic.
        Only object discovery and scene loading are replaced.
        """

        SUPPORTED_ROBOTS = [
            *grasping.DexPickSingleYCBEnv.SUPPORTED_ROBOTS,
            *FREE_HAND_ROBOT_UIDS,
        ]

        def __init__(
            self,
            *args,
            robot_uids="panda_wristcam",
            robot_init_qpos_noise=0.0,
            obj_id=-1,
            object_spawn_center_xy=(0.0, 0.0),
            object_spawn_half_extent_xy=(0.0, 0.0),
            num_envs=1,
            reconfiguration_freq=None,
            dexgraspnet_mesh_root="data/githubRepo/DexGraspNet/meshdata",
            dexgraspnet_mesh_scale=0.1,
            dexgraspnet_object_code=None,
            direct_object_mesh_path=None,
            direct_object_id=None,
            **kwargs,
        ):
            self.direct_object_mesh_path = (
                None
                if direct_object_mesh_path is None
                else Path(direct_object_mesh_path).expanduser().resolve()
            )
            self.direct_object_id = (
                None if direct_object_id is None else str(direct_object_id)
            )
            self.dexgraspnet_mesh_root = Path(dexgraspnet_mesh_root).expanduser().resolve()
            self.dexgraspnet_mesh_scale = float(dexgraspnet_mesh_scale)
            self.robot_init_qpos_noise = robot_init_qpos_noise
            self.object_spawn_center_xy = torch.tensor(
                object_spawn_center_xy, dtype=torch.float32
            ).reshape(2)
            self.object_spawn_half_extent_xy = torch.tensor(
                object_spawn_half_extent_xy, dtype=torch.float32
            ).reshape(2)
            if torch.any(self.object_spawn_half_extent_xy < 0.0):
                raise ValueError("object_spawn_half_extent_xy must be non-negative")
            self.model_id = None
            if self.direct_object_mesh_path is not None:
                if not self.direct_object_mesh_path.is_file():
                    raise FileNotFoundError(
                        f"direct object mesh not found: {self.direct_object_mesh_path}"
                    )
                if not self.direct_object_id:
                    raise ValueError(
                        "direct_object_id is required with direct_object_mesh_path"
                    )
                self.all_model_ids = np.array([self.direct_object_id])
                self.available_model_ids = self.all_model_ids.copy()
            else:
                self.all_model_ids = np.array(
                    dexgraspnet_model_ids(self.dexgraspnet_mesh_root)
                )
                self.available_model_ids = self.all_model_ids.copy()
            if (
                self.direct_object_mesh_path is None
                and dexgraspnet_object_code is not None
            ):
                model_id = str(dexgraspnet_object_code)
                if model_id not in self.all_model_ids:
                    raise ValueError(
                        f"DexGraspNet object code is not available: {model_id}"
                    )
                print(f"Use specific DexGraspNet object {model_id}")
                self.available_model_ids = np.array([model_id])
            elif obj_id != -1:
                model_id = dexgraspnet_model_id_from_obj_id(self.dexgraspnet_mesh_root, obj_id)
                print(f"Use specific DexGraspNet object {model_id}")
                self.available_model_ids = np.array([model_id])
            if reconfiguration_freq is None:
                if num_envs == 1:
                    reconfiguration_freq = 1
                else:
                    reconfiguration_freq = 0
            super(grasping.DexPickSingleYCBEnv, self).__init__(
                *args,
                robot_uids=robot_uids,
                reconfiguration_freq=reconfiguration_freq,
                num_envs=num_envs,
                **kwargs,
            )

        def _load_scene(self, options: dict):
            self.table_scene = TableSceneBuilder(
                env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
            )
            self.table_scene.build()

            model_ids = self._batched_episode_rng.choice(self.available_model_ids, replace=True)
            self._objs: list[Actor] = []
            self.obj_heights = []
            for i, model_id in enumerate(model_ids):
                builder = self.scene.create_actor_builder()
                if self.direct_object_mesh_path is None:
                    model_dir = self.dexgraspnet_mesh_root / str(model_id)
                    _add_dexgraspnet_meshes(
                        builder,
                        model_dir=model_dir,
                        scale=self.dexgraspnet_mesh_scale,
                    )
                else:
                    builder.add_visual_from_file(str(self.direct_object_mesh_path))
                builder.initial_pose = sapien.Pose(p=[0, 0, 0])
                builder.set_scene_idxs([i])
                if self.direct_object_mesh_path is None:
                    actor = builder.build(name=f"{model_id}-{i}")
                else:
                    # GRAB rollouts only render static views, so collision geometry
                    # and dynamic simulation are deliberately unnecessary here.
                    actor = builder.build_kinematic(name=f"{model_id}-{i}")
                self._objs.append(actor)
                self.remove_from_state_dict_registry(self._objs[-1])
            self.obj = Actor.merge(self._objs, name="dexgraspnet_object")
            self.add_to_state_dict_registry(self.obj)

            self.goal_site = actors.build_sphere(
                self.scene,
                radius=self.goal_thresh,
                color=[0, 1, 0, 1],
                name="goal_site",
                body_type="kinematic",
                add_collision=False,
                initial_pose=sapien.Pose(),
            )
            self._hidden_objects.append(self.goal_site)

        def _after_reconfigure(self, options: dict):
            if self.direct_object_mesh_path is not None:
                self.object_zs = [0.0 for _ in self._objs]
                self.object_zs = common.to_tensor(self.object_zs, device=self.device)
                return
            self.object_zs = []
            for obj in self._objs:
                collision_mesh = obj.get_first_collision_mesh()
                self.object_zs.append(-collision_mesh.bounding_box.bounds[0, 2])
            self.object_zs = common.to_tensor(self.object_zs, device=self.device)

        def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
            with torch.device(self.device):
                b = len(env_idx)
                self.table_scene.initialize(env_idx)
                xyz = torch.zeros((b, 3))
                spawn_jitter = (
                    (torch.rand((b, 2)) * 2.0 - 1.0)
                    * self.object_spawn_half_extent_xy.to(self.device)
                )
                xyz[:, :2] = spawn_jitter + self.object_spawn_center_xy.to(
                    self.device
                )
                xyz[:, 2] = self.object_zs[env_idx]
                qs = torch.zeros((b, 4))
                qs[:, 0] = 1.0
                self.obj.set_pose(Pose.create_from_pq(p=xyz, q=qs))

                goal_xyz = xyz.clone()
                goal_xyz[:, 2] += 0.30
                self.goal_site.set_pose(Pose.create_from_pq(goal_xyz))

                if self.robot_uids == "panda" or self.robot_uids == "panda_wristcam":
                    qpos = np.array(
                        [0.0, 0, 0, -np.pi * 2 / 3, 0, np.pi * 2 / 3, np.pi / 4, 0.04, 0.04]
                    )
                    qpos[:-2] += self._episode_rng.normal(
                        0, self.robot_init_qpos_noise, len(qpos) - 2
                    )
                    self.agent.reset(qpos)
                    self.agent.robot.set_root_pose(sapien.Pose([-0.615, 0, 0]))
                elif self.robot_uids in {
                    "panda_shadow_hand_right",
                    "panda_soft_hand_right",
                    "panda_soft_hand_right_reduced",
                    "panda_sharpa_hand_right",
                    "panda_wuji_hand_right",
                    *grasping.DUAL_HAND_ROBOT_UIDS,
                }:
                    if self.robot_uids in grasping.DUAL_HAND_ROBOT_UIDS:
                        init_qpos = self.agent.get_reset_pos(device=self.device)
                    else:
                        init_qpos = torch.tensor(
                            self.agent.keyframes["rest"].qpos, device=self.device
                        )
                    init_qpos = init_qpos.expand(b, -1).clone()
                    self.agent.reset(init_qpos)
                    self.agent.robot.set_root_pose(sapien.Pose([-0.615, 0, 0]))
                elif self.robot_uids in FREE_HAND_ROBOT_UIDS:
                    init_qpos = torch.as_tensor(
                        self.agent.keyframes["rest"].qpos,
                        dtype=torch.float32,
                        device=self.device,
                    ).expand(b, -1).clone()
                    self.agent.reset(init_qpos)
                    # Keep the hand out of both scene cameras until generator inference
                    # finishes. The RL executor places it at the generated root pose.
                    self.agent.robot.set_root_pose(sapien.Pose([-1.5, 0, 0.5]))
                else:
                    raise NotImplementedError(self.robot_uids)

        def evaluate(self):
            if self.robot_uids not in FREE_HAND_ROBOT_UIDS:
                return super().evaluate()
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

    DexGraspNetPickEnv = _DexGraspNetPickEnv


def _add_dexgraspnet_meshes(builder, model_dir: Path, scale: float) -> None:
    coacd_dir = _coacd_dir(model_dir)
    visual_mesh = coacd_dir / "decomposed.obj"
    if not visual_mesh.is_file():
        raise FileNotFoundError(f"DexGraspNet visual mesh not found: {visual_mesh}")
    mesh_scale = (float(scale), float(scale), float(scale))
    object_material = physx.PhysxMaterial(
        static_friction=0.6,
        dynamic_friction=0.6,
        restitution=0.0,
    )
    builder.add_visual_from_file(str(visual_mesh), scale=mesh_scale)
    convex_pieces = sorted(coacd_dir.glob("coacd_convex_piece_*.obj"))
    if convex_pieces:
        for piece in convex_pieces:
            builder.add_convex_collision_from_file(
                str(piece),
                scale=mesh_scale,
                material=object_material,
                density=1000,
            )
    else:
        builder.add_multiple_convex_collisions_from_file(
            str(visual_mesh),
            scale=mesh_scale,
            material=object_material,
            density=1000,
        )


def _coacd_dir(model_dir: Path) -> Path:
    return Path(model_dir) / "coacd"
