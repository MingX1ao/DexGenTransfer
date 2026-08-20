"""Print the physical materials actually attached to a RoboDex hand.

This is intentionally a runtime diagnostic: ``urdf_config`` describes the
loader request, while the collision shape material is the value PhysX will
actually use.  It is useful for free-root hands because their generated
hand-only URDF must still match the inherited link names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from anygrasp_sapien.generator.hand_registry import (
    get_hand_adapter,
    supported_hand_types,
)
from anygrasp_sapien.simulation.robodex_env import add_robodex_to_path, make_grasping_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hand-type",
        choices=supported_hand_types(),
        default="wuji_hand_right",
    )
    parser.add_argument(
        "--robodex-root",
        type=Path,
        default=Path("data/githubRepo/RoboDex"),
    )
    parser.add_argument("--env-id", default="SharpaPickSpecificSingleYCB-v1")
    parser.add_argument("--obj-id", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter = get_hand_adapter(args.hand_type)
    add_robodex_to_path(args.robodex_root)
    env = make_grasping_env(
        args.env_id,
        args.obj_id,
        robot_uids=adapter.robodex_free_hand_uid,
        enabled_scene_cameras=(),
        enable_agent_cameras=False,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode=None,
        render_backend="none",
        max_episode_steps=2,
    )
    try:
        env.reset(seed=0)
        agent = env.unwrapped.agent
        rows = []
        for link in agent.robot.get_links():
            # ManiSkill exposes a batched Link wrapper; collision shapes live on
            # each underlying SAPIEN PhysxArticulationLinkComponent.
            physical_links = getattr(link, "_objs", (link,))
            for scene_instance, physical_link in enumerate(physical_links):
                for shape_index, shape in enumerate(
                    physical_link.get_collision_shapes()
                ):
                    material = shape.get_physical_material()
                    rows.append(
                        {
                            "link": link.name,
                            "scene_instance": scene_instance,
                            "shape": shape_index,
                            "static_friction": float(
                                material.get_static_friction()
                            ),
                            "dynamic_friction": float(
                                material.get_dynamic_friction()
                            ),
                            "restitution": float(material.get_restitution()),
                            "patch_radius": float(shape.get_patch_radius()),
                            "min_patch_radius": float(
                                shape.get_min_patch_radius()
                            ),
                        }
                    )
        report = {
            "hand_type": args.hand_type,
            "robot_uid": adapter.robodex_free_hand_uid,
            "links": rows,
        }
        rendered = json.dumps(report, indent=2, sort_keys=True)
        print(rendered)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
