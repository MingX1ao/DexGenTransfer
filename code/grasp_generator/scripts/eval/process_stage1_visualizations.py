"""Post-process stage-1 PLY exports into textured, finger-coloured mesh views.

The input directories are the exports written by evaluate_static_metrics_datasets.py.
No checkpoints or pose metadata are required: robot mesh vertex ordering is the
ordering used by UrdfVisualMeshExporter, and contact labels are recovered from
the exported semantic_contact point colours.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from anygrasp_sapien.generator.hand_registry import get_hand_adapter
from grasp_generator.datasets.ply import write_colored_mesh_ply
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig, MANO_FINGER_NAMES
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter


FINGER_COLORS = {
    "thumb": np.asarray((235, 80, 70), dtype=np.uint8),
    "index": np.asarray((245, 180, 45), dtype=np.uint8),
    "middle": np.asarray((65, 190, 95), dtype=np.uint8),
    "ring": np.asarray((55, 150, 235), dtype=np.uint8),
    "pinky": np.asarray((170, 80, 210), dtype=np.uint8),
}
GRAY = np.asarray((150, 150, 150), dtype=np.uint8)
SKIN = np.asarray((220, 170, 140), dtype=np.uint8)
HAND_TYPE_ALIASES = {
    "allegro": "allegro_hand_right",
    "leap": "leap_hand_right",
    "shadow": "shadow_hand_right",
    "sharpa": "sharpa_wave_right",
    "wuji": "wuji_hand2_beta1_right",
}

# The existing ``static_metrics_wuji`` exports predate the Hand2 migration.
# They were generated from this hand-only RoboDex URDF, whose concatenated
# visual mesh has 283,464 vertices.  Keep this mapping explicit: its finger
# indices are a URDF contract, not a spatial/nearest-neighbour heuristic.
_LEGACY_WUJI_URDF = Path(
    "data/githubRepo/RoboDex/task/assets/urdf/panda_wuji_hand_right_handonly.urdf"
)
_LEGACY_WUJI_LINK_TO_FINGER = {
    f"right_finger{number}_{segment}": finger
    for number, finger in enumerate(MANO_FINGER_NAMES, start=1)
    for segment in ("link1", "link2", "link3", "link4", "tip_link")
}


def _display_finger(finger: str, hand_type: str) -> str:
    """Map runtime semantic names to anatomical display names."""
    # Allegro/Leap expose their physical ring finger under the historical
    # ``pinky`` runtime key (see hand specs' mano_landmark_name_map).
    if finger == "pinky" and hand_type in {"allegro", "allegro_hand_right", "leap", "leap_hand_right"}:
        return "ring"
    return finger


def _read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    mesh = trimesh.load(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    colors = None
    if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(vertices):
        colors = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.uint8)
    return vertices, faces, colors


def _write_colored_obj(path: Path, vertices: np.ndarray, faces: np.ndarray,
                       colors: np.ndarray) -> None:
    """Write OBJ with per-face MTL materials (portable artificial colouring)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = np.asarray(colors, dtype=np.uint8)
    # OBJ has no standard per-vertex colour; assign each face its dominant RGB.
    face_colors = colors[np.asarray(faces)].mean(axis=1).round().astype(np.uint8)
    palette, material_ids = np.unique(face_colors, axis=0, return_inverse=True)
    mtl_path = path.with_suffix(".mtl")
    with mtl_path.open("w", encoding="ascii") as mtl:
        for index, rgb in enumerate(palette):
            mtl.write(f"newmtl mat_{index}\nKd {rgb[0]/255:.6f} {rgb[1]/255:.6f} {rgb[2]/255:.6f}\nKa 0 0 0\nKs 0 0 0\n\n")
    with path.open("w", encoding="ascii") as obj:
        obj.write(f"mtllib {mtl_path.name}\n")
        for x, y, z in np.asarray(vertices):
            obj.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
        current = None
        for face, material in zip(np.asarray(faces), material_ids):
            if material != current:
                obj.write(f"usemtl mat_{material}\n")
                current = material
            obj.write(f"f {int(face[0])+1} {int(face[1])+1} {int(face[2])+1}\n")


def _contact_points(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = trimesh.load(path, force="pointcloud", process=False)
    points = np.asarray(mesh.vertices, dtype=np.float32)
    colors = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.uint8)
    palette = np.stack(tuple(FINGER_COLORS[finger] for finger in MANO_FINGER_NAMES)).astype(np.int16)
    distances = np.linalg.norm(colors.astype(np.int16)[:, None, :] - palette[None, :, :], axis=2)
    labels = distances.argmin(axis=1).astype(np.int64) + 1
    # The exporter uses neutral gray for non-contact samples; contact colors are
    # score-modulated, so exact palette matching would incorrectly drop them.
    labels[np.linalg.norm(colors.astype(np.int16) - GRAY.astype(np.int16), axis=1) < 8.0] = 0
    return points, labels, colors


def _contact_mesh(object_path: Path, mano_path: Path, mano_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices, faces, _ = _read_mesh(object_path)
    mano_vertices, _, _ = _read_mesh(mano_path)
    mano_model = ManoModel(ManoModelConfig(mano_root=mano_root, device="cpu"))
    finger_indices = mano_model.finger_vertex_indices()
    distances = np.empty((len(vertices), len(MANO_FINGER_NAMES)), dtype=np.float32)
    for channel, finger in enumerate(MANO_FINGER_NAMES):
        distances[:, channel] = cKDTree(mano_vertices[finger_indices[finger]]).query(vertices, workers=1)[0]
    nearest = distances.argmin(axis=1)
    rows = np.arange(len(vertices))
    scores = np.where(distances[rows, nearest] <= 0.03,
                      np.exp(-np.square(distances[rows, nearest] / 0.01)), 0.0)
    colors = np.repeat(GRAY[None, :], len(vertices), axis=0).astype(np.float32)
    for label, finger in enumerate(MANO_FINGER_NAMES):
        # Match _geometric_semantic_contacts with a tighter 5 mm contact band.
        mask = (nearest == label) & (distances[rows, nearest] <= 0.01)
        base = FINGER_COLORS[finger].astype(np.float32)
        colors[mask] = (0.35 + 0.65 * scores[mask, None]) * base + (1.0 - scores[mask, None]) * 70.0
    return vertices, faces, np.clip(colors, 0, 255).astype(np.uint8)


def _robot_colors(hand_type: str, hand_assets_root: Path, robot_vertices: np.ndarray,
                  active_fingers: set[str]) -> np.ndarray:
    spec = get_hand_adapter(HAND_TYPE_ALIASES.get(hand_type, hand_type)).create_spec(hand_assets_root)
    exporter = UrdfVisualMeshExporter(spec.urdf_path)
    vertex_count = len(robot_vertices)
    link_to_finger: dict[str, str]
    if sum(len(v.vertices) for v in exporter.visuals) != vertex_count:
        if hand_type == "wuji":
            legacy_exporter = UrdfVisualMeshExporter(_LEGACY_WUJI_URDF)
            if sum(len(v.vertices) for v in legacy_exporter.visuals) == vertex_count:
                # The PLY is an old-Wuji export.  Its order is exactly the
                # visual order in the hand-only URDF, so ranges remain valid.
                exporter = legacy_exporter
                link_to_finger = dict(_LEGACY_WUJI_LINK_TO_FINGER)
            else:
                raise ValueError(
                    f"wuji robot_hand has {vertex_count} vertices, but neither "
                    f"Hand2 Beta1 ({sum(len(v.vertices) for v in UrdfVisualMeshExporter(spec.urdf_path).visuals)}) "
                    f"nor legacy Wuji ({sum(len(v.vertices) for v in legacy_exporter.visuals)}) matches"
                )
        else:
            raise ValueError(
                f"robot_hand vertex count {vertex_count} does not match URDF "
                f"visuals ({sum(len(v.vertices) for v in exporter.visuals)})"
            )
    else:
        link_to_finger = {
            link: finger
            for finger, links in spec.finger_contact_links.items()
            for link in links
        }

    colors = np.empty((vertex_count, 3), dtype=np.uint8)
    offset = 0
    # Contact-link schemas intentionally list only inner pads. For visualization
    # colour every phalanx/link belonging to the same anatomical finger.
    for visual in exporter.visuals:
        name = visual.link_name.lower()
        for finger in spec.finger_names:
            if finger in name or (finger == "pinky" and "little" in name):
                link_to_finger.setdefault(visual.link_name, finger)
                break
    if hand_type.startswith("sharpa"):
        # This link is the pinky metacarpal attached to the palm.  It was
        # already inserted by the generic finger-name pass above, so removal
        # must happen after that pass rather than merely skipping a later one.
        link_to_finger.pop("right_pinky_MC", None)
    for visual in exporter.visuals:
        count = len(visual.vertices)
        finger = link_to_finger.get(visual.link_name)
        if finger is not None:
            # Every anatomical finger keeps its own semantic colour. Contact
            # participation only controls brightness for quick visual reading.
            display_finger = _display_finger(finger, hand_type)
            color = FINGER_COLORS[display_finger].astype(np.float32)
            if finger not in active_fingers and display_finger not in active_fingers:
                color = 0.55 * color + 0.45 * SKIN.astype(np.float32)
            colors[offset:offset + count] = np.clip(color, 0, 255).astype(np.uint8)
        else:
            if visual.colors is not None and len(visual.colors) == count:
                # Preserve the URDF visual material/texture on palm and mounts.
                colors[offset:offset + count] = visual.colors
            else:
                colors[offset:offset + count] = (185, 185, 185)
        offset += count
    return colors


def process_object(export_dir: Path, hand_type: str, hand_assets_root: Path, mano_root: Path) -> Path:
    output = export_dir / "processed"
    output.mkdir(parents=True, exist_ok=True)
    contact_points, contact_labels, _ = _contact_points(export_dir / "semantic_contact.ply")
    active = {MANO_FINGER_NAMES[i - 1] for i in np.unique(contact_labels) if i > 0}
    robot_vertices, robot_faces, _ = _read_mesh(export_dir / "robot_hand.ply")
    robot_colors = _robot_colors(hand_type, hand_assets_root, robot_vertices, active)
    write_colored_mesh_ply(output / "robot_hand_textured_fingers.ply", robot_vertices, robot_faces, robot_colors)
    _write_colored_obj(output / "robot_hand_textured_fingers.obj", robot_vertices, robot_faces, robot_colors)
    mano_vertices, mano_faces, _ = _read_mesh(export_dir / "mano.ply")
    mano = ManoModel(ManoModelConfig(mano_root=mano_root, device="cpu"))
    mano_colors = np.repeat(SKIN[None, :], len(mano_vertices), axis=0)
    for finger, indices in mano.finger_vertex_indices().items():
        display_finger = _display_finger(finger, hand_type)
        color = FINGER_COLORS[display_finger].astype(np.float32)
        if finger not in active and display_finger not in active:
            color = 0.55 * color + 0.45 * SKIN.astype(np.float32)
        mano_colors[indices] = np.clip(color, 0, 255).astype(np.uint8)
    write_colored_mesh_ply(output / "mano_fingers.ply", mano_vertices, mano_faces, mano_colors)
    _write_colored_obj(output / "mano_fingers.obj", mano_vertices, mano_faces, mano_colors)
    v, f, c = _contact_mesh(export_dir / "object_mesh.ply", export_dir / "mano.ply", mano_root)
    write_colored_mesh_ply(output / "semantic_contact_mesh.ply", v, f, c)
    _write_colored_obj(output / "semantic_contact_mesh.obj", v, f, c)
    (output / "metadata.json").write_text(json.dumps({
        "active_fingers": sorted(active),
        "contact_source": "mano_semantic_contact_export",
        "inactive_finger_style": "contact_colour_blended_with_skin",
    }, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-root", type=Path, default=Path("outputs/stage1"))
    parser.add_argument("--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands"))
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--hand-types", nargs="+", default=None)
    parser.add_argument(
        "--obj", nargs="+", default=["YCB/002_master_chef_can"],
        metavar="DATASET/OBJECT_ID",
        help="Objects to process, e.g. --obj YCB/002_master_chef_can ContactDB/apple",
    )
    args = parser.parse_args()
    roots = args.hand_types or [p.name.removeprefix("static_metrics_") for p in args.stage1_root.glob("static_metrics_*")]
    for hand in roots:
        base = args.stage1_root / f"static_metrics_{hand}" / "exports"
        for object_spec in args.obj:
            try:
                dataset, object_id = object_spec.split("/", 1)
            except ValueError as exc:
                raise ValueError(f"--obj must be DATASET/OBJECT_ID, got {object_spec!r}") from exc
            contact = base / dataset / object_id
            if not contact.is_dir():
                raise FileNotFoundError(f"stage1 export directory not found: {contact}")
            process_object(contact, hand, args.hand_assets_root, args.mano_root)
            print(contact)


if __name__ == "__main__":
    main()
