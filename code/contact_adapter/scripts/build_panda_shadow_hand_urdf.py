from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import xml.etree.ElementTree as ET


DEFAULT_PANDA_URDF = Path("data/githubRepo/vgn/data/urdfs/panda/arm_hand.urdf")
DEFAULT_SHADOW_URDF = Path("data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf")
DEFAULT_OUTPUT_URDF = Path("data/HandsAndObejects/robots/panda_shadow_hand.urdf")

PANDA_GRIPPER_NAMES = {
    "panda_hand_joint",
    "panda_hand",
    "panda_tcp_joint",
    "panda_tcp",
    "panda_finger_joint1",
    "panda_leftfinger",
    "panda_finger_joint2",
    "panda_rightfinger",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a combined Panda arm + Shadow Hand URDF by removing the "
            "Franka gripper from the VGN Panda URDF and mounting the Shadow "
            "Hand subtree on panda_link8."
        )
    )
    parser.add_argument("--panda-urdf", type=Path, default=DEFAULT_PANDA_URDF)
    parser.add_argument("--shadow-urdf", type=Path, default=DEFAULT_SHADOW_URDF)
    parser.add_argument("--output-urdf", type=Path, default=DEFAULT_OUTPUT_URDF)
    parser.add_argument("--parent-link", default="panda_link8")
    parser.add_argument("--shadow-prefix", default="shadow_")
    parser.add_argument(
        "--mount-xyz",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        default=None,
        help=(
            "Fixed joint translation from parent-link to Shadow forearm. "
            "Defaults to the original Shadow world_joint xyz."
        ),
    )
    parser.add_argument(
        "--mount-rpy",
        nargs=3,
        type=float,
        metavar=("R", "P", "Y"),
        default=None,
        help=(
            "Fixed joint rotation from parent-link to Shadow forearm. "
            "Defaults to the original Shadow world_joint rpy plus pi yaw "
            "to flip the palm toward the body."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    build_panda_shadow_hand_urdf(
        panda_urdf=args.panda_urdf,
        shadow_urdf=args.shadow_urdf,
        output_urdf=args.output_urdf,
        parent_link=args.parent_link,
        shadow_prefix=args.shadow_prefix,
        mount_xyz=args.mount_xyz,
        mount_rpy=args.mount_rpy,
    )
    print(f"Wrote {args.output_urdf}")


def build_panda_shadow_hand_urdf(
    *,
    panda_urdf: Path,
    shadow_urdf: Path,
    output_urdf: Path,
    parent_link: str,
    shadow_prefix: str,
    mount_xyz: list[float] | tuple[float, float, float] | None,
    mount_rpy: list[float] | tuple[float, float, float] | None,
) -> None:
    panda_urdf = panda_urdf.resolve()
    shadow_urdf = shadow_urdf.resolve()
    output_urdf = output_urdf.resolve()
    panda_root = ET.parse(panda_urdf).getroot()
    shadow_root = ET.parse(shadow_urdf).getroot()

    panda_root.attrib["name"] = "panda_shadow_hand"
    _remove_named_children(panda_root, PANDA_GRIPPER_NAMES)
    _rewrite_mesh_paths(panda_root, panda_urdf.parent)

    shadow_world_joint = _find_named_child(shadow_root, "joint", "world_joint")
    if shadow_world_joint is None:
        raise RuntimeError(f"{shadow_urdf} is missing joint name='world_joint'")
    shadow_forearm = _joint_child(shadow_world_joint)
    if shadow_forearm is None:
        raise RuntimeError("Shadow world_joint is missing a child link")
    shadow_origin = shadow_world_joint.find("origin")
    default_xyz = _origin_attr(shadow_origin, "xyz", "0 0 0")
    default_rpy = _rpy_plus_yaw(_origin_attr(shadow_origin, "rpy", "0 0 0"), math.pi)

    if mount_xyz is None:
        mount_xyz_text = default_xyz
    else:
        mount_xyz_text = _format_triplet(mount_xyz)
    if mount_rpy is None:
        mount_rpy_text = default_rpy
    else:
        mount_rpy_text = _format_triplet(mount_rpy)

    shadow_name_map = _shadow_name_map(shadow_root, shadow_prefix)
    _rewrite_mesh_paths(shadow_root, shadow_urdf.parent)
    shadow_children = []
    for child in list(shadow_root):
        name = child.attrib.get("name")
        if name in {"world", "world_joint"}:
            continue
        patched = deepcopy(child)
        _prefix_shadow_names(patched, shadow_name_map)
        shadow_children.append(patched)

    mount_joint = ET.Element("joint", {"name": "panda_shadow_mount_joint", "type": "fixed"})
    ET.SubElement(mount_joint, "origin", {"xyz": mount_xyz_text, "rpy": mount_rpy_text})
    ET.SubElement(mount_joint, "parent", {"link": parent_link})
    ET.SubElement(mount_joint, "child", {"link": shadow_name_map[shadow_forearm]})

    tcp_link = ET.Element("link", {"name": "panda_shadow_tcp"})
    tcp_joint = ET.Element("joint", {"name": "panda_shadow_tcp_joint", "type": "fixed"})
    ET.SubElement(tcp_joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(tcp_joint, "parent", {"link": shadow_name_map.get("ee_link", "shadow_ee_link")})
    ET.SubElement(tcp_joint, "child", {"link": "panda_shadow_tcp"})

    panda_root.append(mount_joint)
    for child in shadow_children:
        panda_root.append(child)
    panda_root.append(tcp_link)
    panda_root.append(tcp_joint)

    _indent(panda_root)
    output_urdf.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(panda_root).write(output_urdf, encoding="utf-8", xml_declaration=True)


def _remove_named_children(root: ET.Element, names: set[str]) -> None:
    for child in list(root):
        if child.attrib.get("name") in names:
            root.remove(child)


def _rewrite_mesh_paths(root: ET.Element, base_dir: Path) -> None:
    for mesh in root.findall(".//mesh"):
        filename = mesh.attrib.get("filename")
        if not filename:
            continue
        path = Path(filename)
        if not path.is_absolute():
            mesh.attrib["filename"] = (base_dir / path).resolve().as_posix()


def _find_named_child(root: ET.Element, tag: str, name: str) -> ET.Element | None:
    for child in root.findall(tag):
        if child.attrib.get("name") == name:
            return child
    return None


def _joint_child(joint: ET.Element) -> str | None:
    child = joint.find("child")
    if child is None:
        return None
    return child.attrib.get("link")


def _origin_attr(origin: ET.Element | None, key: str, default: str) -> str:
    if origin is None:
        return default
    return origin.attrib.get(key, default)


def _rpy_plus_yaw(rpy: str, yaw_delta: float) -> str:
    values = [float(value) for value in rpy.split()]
    if len(values) != 3:
        raise ValueError(f"expected rpy triplet, got {rpy!r}")
    values[2] += float(yaw_delta)
    return _format_triplet(values)


def _format_triplet(values: list[float] | tuple[float, float, float]) -> str:
    if len(values) != 3:
        raise ValueError("expected three values")
    return " ".join(f"{float(value):.12g}" for value in values)


def _shadow_name_map(root: ET.Element, prefix: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for tag in ("link", "joint"):
        for child in root.findall(tag):
            name = child.attrib.get("name")
            if name:
                mapping[name] = f"{prefix}{name}"
    return mapping


def _prefix_shadow_names(element: ET.Element, mapping: dict[str, str]) -> None:
    name = element.attrib.get("name")
    if name in mapping:
        element.attrib["name"] = mapping[name]
    if element.tag in {"parent", "child"}:
        link = element.attrib.get("link")
        if link in mapping:
            element.attrib["link"] = mapping[link]
    mimic = element.find("mimic")
    if mimic is not None:
        joint = mimic.attrib.get("joint")
        if joint in mapping:
            mimic.attrib["joint"] = mapping[joint]
    for child in list(element):
        _prefix_shadow_names(child, mapping)


def _indent(element: ET.Element, level: int = 0) -> None:
    indentation = "\n" + level * "  "
    if len(element):
        if not element.text or not element.text.strip():
            element.text = indentation + "  "
        for child in element:
            _indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = indentation
    if level and (not element.tail or not element.tail.strip()):
        element.tail = indentation


if __name__ == "__main__":
    main()
