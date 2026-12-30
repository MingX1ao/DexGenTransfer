from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch


DEFAULT_HAND_ASSETS = Path(__file__).resolve().parents[2] / "data" / "HandsAndObejects" / "hands"


FREE_SHARPA_ROBOT_UID = "anygrasp_sharpa_hand_free"
FREE_SHADOW_ROBOT_UID = "anygrasp_shadow_hand_free"
FREE_WUJI_HAND2_BETA1_ROBOT_UID = "anygrasp_wuji_hand2_beta1_free"
FREE_ALLEGRO_ROBOT_UID = "anygrasp_allegro_hand_free"
FREE_ALLEGRO_LEFT_ROBOT_UID = "anygrasp_allegro_hand_left_free"
FREE_LEAP_ROBOT_UID = "anygrasp_leap_hand_free"

_WUJI_HAND2_BETA1_FINGER_STEMS = {
    "thumb": "thumb",
    "index": "index_finger",
    "middle": "middle_finger",
    "ring": "ring_finger",
    "pinky": "pinky",
}

_FREE_MOUNT_URDF_TEMPLATE = """
<mount>
  <link name="free_hand_mount_root" />
  <link name="free_hand_mount_tx"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_tx" type="prismatic"><parent link="free_hand_mount_root"/><child link="free_hand_mount_tx"/><axis xyz="1 0 0"/><limit lower="-4" upper="4" effort="1000" velocity="5"/></joint>
  <link name="free_hand_mount_ty"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_ty" type="prismatic"><parent link="free_hand_mount_tx"/><child link="free_hand_mount_ty"/><axis xyz="0 1 0"/><limit lower="-4" upper="4" effort="1000" velocity="5"/></joint>
  <link name="free_hand_mount_tz"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_tz" type="prismatic"><parent link="free_hand_mount_ty"/><child link="free_hand_mount_tz"/><axis xyz="0 0 1"/><limit lower="-4" upper="4" effort="1000" velocity="5"/></joint>
  <link name="free_hand_mount_rx"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_rx" type="revolute"><parent link="free_hand_mount_tz"/><child link="free_hand_mount_rx"/><axis xyz="1 0 0"/><limit lower="-6.283185307" upper="6.283185307" effort="500" velocity="10"/></joint>
  <link name="free_hand_mount_ry"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_ry" type="revolute"><parent link="free_hand_mount_rx"/><child link="free_hand_mount_ry"/><axis xyz="0 1 0"/><limit lower="-6.283185307" upper="6.283185307" effort="500" velocity="10"/></joint>
  <link name="free_hand_mount_rz"><inertial><mass value="0.001"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="free_root_rz" type="revolute"><parent link="free_hand_mount_ry"/><child link="free_hand_mount_rz"/><axis xyz="0 0 1"/><limit lower="-6.283185307" upper="6.283185307" effort="500" velocity="10"/></joint>
  <joint name="free_hand_mount_to_hand" type="fixed"><parent link="free_hand_mount_rz"/><child link="{source_root_link}"/></joint>
</mount>
"""


def _physical_free_hand_urdf(
    source: Path,
    *,
    source_root_link: str,
    output_name: str,
    remove_root_link: str | None = None,
    absolute_mesh_paths: bool = False,
) -> str:
    """Generate a hand-only URDF whose root motion is solver-visible."""
    tree = ET.parse(source)
    robot = tree.getroot()
    removed_root_origin = None
    if remove_root_link is not None:
        root_links = [
            element for element in robot.findall("link") if element.get("name") == remove_root_link
        ]
        if len(root_links) != 1:
            raise ValueError(
                f"expected one {remove_root_link!r} link in {source}, found {len(root_links)}"
            )
        robot.remove(root_links[0])
        root_joints = [
            element
            for element in robot.findall("joint")
            if element.find("parent") is not None
            and element.find("parent").get("link") == remove_root_link
        ]
        if len(root_joints) != 1:
            raise ValueError(
                f"expected one joint from {remove_root_link!r} in {source}, "
                f"found {len(root_joints)}"
            )
        removed_root_origin = root_joints[0].find("origin")
        robot.remove(root_joints[0])
    wrist_index = next(
        index
        for index, element in enumerate(robot)
        if element.tag == "link" and element.get("name") == source_root_link
    )
    mount = ET.fromstring(_FREE_MOUNT_URDF_TEMPLATE.format(source_root_link=source_root_link))
    if removed_root_origin is not None:
        fixed_mount = mount.find("joint[@name='free_hand_mount_to_hand']")
        if fixed_mount is None:
            raise RuntimeError("free-hand mount template is missing its fixed joint")
        fixed_mount.append(ET.fromstring(ET.tostring(removed_root_origin)))
    for offset, element in enumerate(list(mount)):
        robot.insert(wrist_index + offset, element)

    output = source.with_name(output_name)
    if absolute_mesh_paths:
        for mesh in robot.findall(".//mesh"):
            filename = mesh.get("filename")
            if filename and not filename.startswith(("/", "package://")):
                mesh.set("filename", str((source.parent / filename).resolve()))
    payload = b"<?xml version='1.0' encoding='utf-8'?>\n" + ET.tostring(robot, encoding="utf-8")
    if not output.exists() or output.read_bytes() != payload:
        output.write_bytes(payload)
    return str(output.resolve())


_ROOT_JOINTS = [
    "free_root_tx",
    "free_root_ty",
    "free_root_tz",
    "free_root_rx",
    "free_root_ry",
    "free_root_rz",
]


def _rest_keyframe(hand_joints):
    import sapien
    from mani_skill.agents.base_agent import Keyframe

    qpos = np.zeros(len(_ROOT_JOINTS) + len(hand_joints), dtype=np.float32)
    return {"rest": Keyframe(pose=sapien.Pose(), qpos=qpos)}


class _FreeHand:
    """Combine six controlled root joints with the hand's own joint gains."""

    free_root_joint_names = _ROOT_JOINTS
    fix_root_link = True
    free_tip_link_names = ()

    def _hand_gains(self):
        return self.hand_stiffness, self.hand_damping, self.hand_force_limit

    @property
    def _controller_configs(self):
        from mani_skill.agents.controllers import PDJointPosControllerConfig

        stiffness, damping, force_limit = self._hand_gains()
        return {
            "pd_joint_pos": PDJointPosControllerConfig(
                self.free_root_joint_names + self.hand_joint_names,
                lower=None,
                upper=None,
                stiffness=[1.0e4] * 3 + [5.0e3] * 3 + stiffness,
                damping=[200.0] * 3 + [100.0] * 3 + damping,
                force_limit=[1000.0] * 3 + [500.0] * 3 + force_limit,
                normalize_action=False,
            )
        }

    def _after_init(self):
        super()._after_init()
        links = {link.name: link for link in self.robot.get_links()}
        self.hand_root_link = links[self.hand_root_link_name]
        self.control_root_link = links["free_hand_mount_rz"]
        if self.free_tip_link_names:
            self.tip_links = [links[name] for name in self.free_tip_link_names]
            self.tcp = self.hand_root_link

    def is_static(self, threshold: float = 0.2):
        return self.robot.get_qvel().abs().amax(dim=1) <= threshold

    @property
    def _sensor_configs(self):
        return []


def register_free_allegro_agent(hand_assets_root: Path = DEFAULT_HAND_ASSETS, *, left=False) -> str:
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent
    from mani_skill.agents.robots.allegro_hand import allegro

    robot_uid = FREE_ALLEGRO_LEFT_ROBOT_UID if left else FREE_ALLEGRO_ROBOT_UID
    if robot_uid in REGISTERED_AGENTS:
        return robot_uid
    base = allegro.AllegroHandLeft if left else allegro.AllegroHandRight
    stem = "allegro_hand_left_glb" if left else "allegro_hand_right_glb"

    @register_agent()
    class AnyGraspAllegroHandFree(_FreeHand, base):
        uid = robot_uid
        hand_joint_names = [f"joint_{index}.0" for index in range(16)]
        hand_root_link_name = "base_link"
        finger_names = ("thumb", "index", "middle", "pinky")
        finger_contact_link_map = {
            **{f"link_{index}.0": "index" for index in range(4)},
            "link_3.0_tip": "index",
            **{f"link_{index}.0": "middle" for index in range(4, 8)},
            "link_7.0_tip": "middle",
            **{f"link_{index}.0": "pinky" for index in range(8, 12)},
            "link_11.0_tip": "pinky",
            **{f"link_{index}.0": "thumb" for index in range(12, 16)},
            "link_15.0_tip": "thumb",
        }
        urdf_path = _physical_free_hand_urdf(
            hand_assets_root / "allegro_hand" / f"{stem}.urdf",
            source_root_link="base_link",
            output_name=f"{stem}_physical_root.urdf",
            absolute_mesh_paths=True,
        )
        keyframes = _rest_keyframe(hand_joint_names)

        def _hand_gains(self):
            count = len(self.hand_joint_names)
            return (
                [self.joint_stiffness] * count,
                [self.joint_damping] * count,
                [self.joint_force_limit] * count,
            )

        def _after_init(self):
            super()._after_init()
            self.tcp = self.hand_root_link

    return robot_uid


def register_free_allegro_left_agent(hand_assets_root: Path = DEFAULT_HAND_ASSETS) -> str:
    return register_free_allegro_agent(hand_assets_root, left=True)


def register_free_leap_agent(hand_assets_root: Path = DEFAULT_HAND_ASSETS) -> str:
    """Register the standalone LEAP URDF with solver-visible root motion."""
    from mani_skill.agents.base_agent import BaseAgent
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent

    if FREE_LEAP_ROBOT_UID in REGISTERED_AGENTS:
        return FREE_LEAP_ROBOT_UID

    @register_agent()
    class AnyGraspLeapHandFree(_FreeHand, BaseAgent):
        uid = FREE_LEAP_ROBOT_UID
        urdf_config = {
            "_materials": {"tip": dict(static_friction=2.0, dynamic_friction=1.0, restitution=0.0)},
            "link": {
                name: dict(material="tip", patch_radius=0.1, min_patch_radius=0.1)
                for name in ("fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip")
            },
        }
        hand_joint_names = [str(index) for index in range(16)]
        hand_root_link_name = "base"
        finger_names = ("thumb", "index", "middle", "pinky")
        finger_contact_link_map = {
            "pip": "index",
            "dip": "index",
            "fingertip": "index",
            "index_tip_head": "index",
            "pip_2": "middle",
            "dip_2": "middle",
            "fingertip_2": "middle",
            "middle_tip_head": "middle",
            "pip_3": "pinky",
            "dip_3": "pinky",
            "fingertip_3": "pinky",
            "ring_tip_head": "pinky",
            "thumb_pip": "thumb",
            "thumb_dip": "thumb",
            "thumb_fingertip": "thumb",
            "thumb_tip_head": "thumb",
        }
        urdf_path = _physical_free_hand_urdf(
            hand_assets_root / "leap_hand" / "leap_hand_right_glb.urdf",
            source_root_link="base",
            output_name="leap_hand_right_glb_physical_root.urdf",
            absolute_mesh_paths=True,
        )
        keyframes = _rest_keyframe(hand_joint_names)
        hand_stiffness = [400.0] * 16
        hand_damping = [10.0] * 16
        hand_force_limit = [50.0] * 16
        free_tip_link_names = ("thumb_tip_head", "index_tip_head", "middle_tip_head", "ring_tip_head")

    return FREE_LEAP_ROBOT_UID


def register_free_shadow_agent(hand_assets_root: Path = DEFAULT_HAND_ASSETS) -> str:
    """Register the standalone Shadow URDF with solver-visible root joints."""
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent
    from task.robots.panda_shadow_hand_right import PandaShadowHandRight

    if FREE_SHADOW_ROBOT_UID in REGISTERED_AGENTS:
        return FREE_SHADOW_ROBOT_UID

    @register_agent()
    class AnyGraspShadowHandFree(_FreeHand, PandaShadowHandRight):
        uid = FREE_SHADOW_ROBOT_UID
        hand_root_link_name = "forearm"
        finger_contact_link_map = {
            f"{prefix}{suffix}": finger
            for finger, prefix in (
                ("thumb", "th"),
                ("index", "ff"),
                ("middle", "mf"),
                ("ring", "rf"),
                ("pinky", "lf"),
            )
            for suffix in ("proximal", "middle", "distal", "tip")
        }
        _standalone_urdf = hand_assets_root / "shadow_hand" / "shadow_hand_right.urdf"
        urdf_path = _physical_free_hand_urdf(
            _standalone_urdf,
            source_root_link="forearm",
            output_name="shadow_hand_right_physical_root.urdf",
            remove_root_link="world",
        )
        keyframes = _rest_keyframe(PandaShadowHandRight.hand_joint_names)

    return FREE_SHADOW_ROBOT_UID


def register_free_sharpa_agent() -> str:
    """Register the RoboDex Sharpa hand-only URDF as a ManiSkill agent."""
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent
    from task.robots.panda_sharpa_hand_right import PandaSharpaHandRight

    if FREE_SHARPA_ROBOT_UID in REGISTERED_AGENTS:
        return FREE_SHARPA_ROBOT_UID

    @register_agent()
    class AnyGraspSharpaHandFree(_FreeHand, PandaSharpaHandRight):
        uid = FREE_SHARPA_ROBOT_UID
        hand_root_link_name = "right_hand_wrist"
        finger_contact_link_map = {
            name: finger
            for finger in ("thumb", "index", "middle", "ring", "pinky")
            for name in (
                f"right_{finger}_MP",
                f"right_{finger}_DP",
                f"right_{finger}_fingertip",
                f"right_{finger}_elastomer",
            )
        }
        urdf_path = _physical_free_hand_urdf(
            Path(PandaSharpaHandRight.urdf_path).with_name("panda_sharpa_hand_right_handonly.urdf"),
            source_root_link="right_hand_wrist",
            output_name="panda_sharpa_hand_right_handonly_physical_root.urdf",
        )
        keyframes = _rest_keyframe(PandaSharpaHandRight.hand_joint_names)

    return FREE_SHARPA_ROBOT_UID


def register_free_wuji_hand2_beta1_agent(hand_assets_root: Path = DEFAULT_HAND_ASSETS) -> str:
    """Register the standalone right Wuji Hand 2 Beta 1 with a free root."""
    from mani_skill.agents.base_agent import BaseAgent
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent

    if FREE_WUJI_HAND2_BETA1_ROBOT_UID in REGISTERED_AGENTS:
        return FREE_WUJI_HAND2_BETA1_ROBOT_UID

    @register_agent()
    class AnyGraspWujiHand2Beta1Free(_FreeHand, BaseAgent):
        uid = FREE_WUJI_HAND2_BETA1_ROBOT_UID
        hand_joint_names = [
            "r_thumb_cmc_flex",
            "r_thumb_cmc_abd",
            "r_thumb_mcp",
            "r_thumb_ip",
            "r_index_finger_mcp_flex",
            "r_index_finger_mcp_abd",
            "r_index_finger_pip",
            "r_index_finger_dip",
            "r_middle_finger_mcp_flex",
            "r_middle_finger_mcp_abd",
            "r_middle_finger_pip",
            "r_middle_finger_dip",
            "r_ring_finger_mcp_flex",
            "r_ring_finger_mcp_abd",
            "r_ring_finger_pip",
            "r_ring_finger_dip",
            "r_pinky_mcp_flex",
            "r_pinky_mcp_abd",
            "r_pinky_pip",
            "r_pinky_dip",
        ]
        hand_root_link_name = "r_wrist"
        finger_names = ("thumb", "index", "middle", "ring", "pinky")
        finger_contact_link_map = {
            f"r_{stem}_{suffix}": finger
            for finger, stem in _WUJI_HAND2_BETA1_FINGER_STEMS.items()
            for suffix in ("proximal_abd", "middle", "distal")
        }
        free_tip_link_names = [f"r_{stem}_tip" for stem in _WUJI_HAND2_BETA1_FINGER_STEMS.values()]
        urdf_config = {
            "_materials": {
                "fingertip": dict(
                    static_friction=1.2,
                    dynamic_friction=1.2,
                    restitution=0.0,
                )
            },
            "link": {
                name: dict(
                    material="fingertip",
                    patch_radius=0.005,
                    min_patch_radius=0.002,
                )
                for name in (f"r_{stem}_distal" for stem in _WUJI_HAND2_BETA1_FINGER_STEMS.values())
            },
        }
        _source_urdf = (
            hand_assets_root / "Wuji_hand2" / "hand2_beta1" / "body" / "urdf" / "right.urdf"
        )
        urdf_path = _physical_free_hand_urdf(
            _source_urdf,
            source_root_link=hand_root_link_name,
            output_name="right_physical_root.urdf",
        )
        keyframes = _rest_keyframe(hand_joint_names)
        hand_stiffness = [400.0] * len(hand_joint_names)
        hand_damping = [10.0] * len(hand_joint_names)
        hand_force_limit = [0.6, 0.6, 0.3, 0.3] + [2.0, 0.2, 0.3, 0.3] * 4

    return FREE_WUJI_HAND2_BETA1_ROBOT_UID


FREE_HAND_REGISTRATIONS = {
    FREE_ALLEGRO_ROBOT_UID: register_free_allegro_agent,
    FREE_ALLEGRO_LEFT_ROBOT_UID: register_free_allegro_left_agent,
    FREE_LEAP_ROBOT_UID: register_free_leap_agent,
    FREE_SHADOW_ROBOT_UID: register_free_shadow_agent,
    FREE_WUJI_HAND2_BETA1_ROBOT_UID: register_free_wuji_hand2_beta1_agent,
    # Sharpa uses RoboDex's hand-only URDF for simulation.
    FREE_SHARPA_ROBOT_UID: lambda root: register_free_sharpa_agent(),
}
FREE_HAND_ROBOT_UIDS = tuple(FREE_HAND_REGISTRATIONS)


def reset_free_hand(env, batch_size: int) -> None:
    """Keep the hand out of view until the executor places it at the grasp pose."""
    import sapien

    qpos = torch.as_tensor(env.agent.keyframes["rest"].qpos, dtype=torch.float32, device=env.device)
    env.agent.reset(qpos.expand(batch_size, -1).clone())
    env.agent.robot.set_root_pose(sapien.Pose([-1.5, 0, 0.5]))


def evaluate_free_hand(env):
    offset = env.goal_site.pose.p - env.obj.pose.p
    placed = torch.linalg.norm(offset, dim=1) <= env.goal_thresh
    static = env.agent.is_static(0.2)
    tips = torch.stack([link.pose.p for link in env.agent.tip_links], dim=1)
    distances = torch.linalg.norm(tips - env.obj.pose.p[:, None, :], dim=-1)
    return {
        "is_grasped": ((distances < 0.07).sum(dim=1) >= 2) & (distances.mean(dim=1) < 0.09),
        "obj_to_goal_pos": offset,
        "is_obj_placed": placed,
        "is_robot_static": static,
        "success": placed & static,
    }
