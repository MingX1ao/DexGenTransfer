from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import zipfile

import cv2
os.environ.setdefault("MPLCONFIGDIR", "/tmp/grasp_generator_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh

from grasp_generator.datasets.ply import write_colored_mesh_ply
from grasp_generator.retargeting.mano_model import create_mano_model_quietly


RIGHT_COLOR = (1.0, 0.45, 0.25)
OBJECT_COLOR = (0.95, 0.78, 0.20)
RIGHT_HAND_CONTACT_IDS = np.asarray([22, *range(41, 56)], dtype=np.int8)
CONTACT_PART_COLORS = {
    22: (220, 35, 35),
    41: (255, 175, 40),
    42: (230, 120, 20),
    43: (180, 75, 10),
    44: (120, 220, 90),
    45: (55, 170, 65),
    46: (20, 115, 45),
    47: (100, 175, 255),
    48: (45, 115, 225),
    49: (25, 65, 170),
    50: (215, 145, 255),
    51: (165, 80, 220),
    52: (105, 40, 165),
    53: (100, 235, 225),
    54: (25, 180, 185),
    55: (10, 120, 135),
}
CONTACT_PART_NAMES = {
    22: "R_Hand",
    41: "R_Index1",
    42: "R_Index2",
    43: "R_Index3",
    44: "R_Middle1",
    45: "R_Middle2",
    46: "R_Middle3",
    47: "R_Pinky1",
    48: "R_Pinky2",
    49: "R_Pinky3",
    50: "R_Ring1",
    51: "R_Ring2",
    52: "R_Ring3",
    53: "R_Thumb1",
    54: "R_Thumb2",
    55: "R_Thumb3",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render MP4 videos for extracted GRAB approach-contact-lift samples."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--grab-root", type=Path, default=Path("data/githubRepo/GRAB"))
    parser.add_argument("--mano-asset-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sample-id",
        action="append",
        default=[],
        help="Render this sample ID; repeat the option to select multiple samples.",
    )
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--max-object-faces", type=int, default=5000)
    parser.add_argument("--elevation-deg", type=float, default=22.0)
    parser.add_argument("--azimuth-deg", type=float, default=-70.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def read_metadata(dataset_root: Path) -> list[dict[str, object]]:
    metadata_path = dataset_root / "metadata.jsonl"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing dataset metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_rows(
    rows: list[dict[str, object]], sample_ids: list[str], num_samples: int, seed: int
) -> list[dict[str, object]]:
    if sample_ids:
        by_id = {str(row["sample_id"]): row for row in rows}
        missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
        if missing:
            raise KeyError(f"unknown sample IDs: {missing}")
        selected = [by_id[sample_id] for sample_id in sample_ids]
        invalid = [
            str(row["sample_id"])
            for row in selected
            if str(row.get("active_hand")) != "right"
        ]
        if invalid:
            raise ValueError(f"samples are not right-hand-only: {invalid}")
        return selected
    if num_samples < 1:
        raise ValueError("num-samples must be positive")
    rows = [row for row in rows if str(row.get("active_hand")) == "right"]
    if not rows:
        raise ValueError("dataset contains no right-hand-only samples")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(rows), size=min(num_samples, len(rows)), replace=False)
    return [rows[int(index)] for index in sorted(selected)]


def load_object_mesh(grab_root: Path, object_mesh: str) -> tuple[np.ndarray, np.ndarray]:
    member = f"contact_meshes/{Path(object_mesh).name}"
    archive_path = grab_root / "data" / "contact_meshes.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(f"missing GRAB object mesh archive: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        try:
            payload = archive.read(member)
        except KeyError as error:
            raise FileNotFoundError(f"missing {member} in {archive_path}") from error
    mesh = trimesh.load(BytesIO(payload), file_type="ply", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh()
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int64)


def create_mano(
    side: str,
    mano_asset_root: Path,
    batch_size: int,
    device: str,
    v_template: np.ndarray | None = None,
):
    template_kwargs = {}
    if v_template is not None:
        template_kwargs["v_template"] = torch.as_tensor(
            v_template, dtype=torch.float32
        )
    model = create_mano_model_quietly(
        model_path=(mano_asset_root / "models").as_posix(),
        is_rhand=side == "right",
        use_pca=False,
        flat_hand_mean=True,
        batch_size=batch_size,
        **template_kwargs,
    )
    return model.to(torch.device(device))


@torch.no_grad()
def reconstruct_hand(sample: np.lib.npyio.NpzFile, side: str, model, device: str) -> np.ndarray:
    prefix = "rhand" if side == "right" else "lhand"
    fullpose = np.asarray(sample[f"{prefix}_fullpose"], dtype=np.float32)
    if fullpose.ndim != 2 or fullpose.shape[1] != 45:
        raise ValueError(f"{prefix}_fullpose must have shape (T, 45), got {fullpose.shape}")
    params = {
        "global_orient": torch.as_tensor(sample[f"{prefix}_global_orient"], device=device),
        "hand_pose": torch.as_tensor(fullpose, device=device),
        "transl": torch.as_tensor(sample[f"{prefix}_transl"], device=device),
    }
    return model(**params).vertices.detach().cpu().numpy().astype(np.float32)


def transform_object(
    vertices: np.ndarray, orientations: np.ndarray, translations: np.ndarray
) -> np.ndarray:
    matrices = Rotation.from_rotvec(orientations).as_matrix().astype(np.float32)
    # GRAB's ObjectModel uses row vectors: vertices @ rotation + translation.
    return np.einsum("nj,tjk->tnk", vertices, matrices) + translations[:, None, :]


def render_indices(num_frames: int, source_fps: float, video_fps: float, keyframes: list[int]) -> np.ndarray:
    if video_fps <= 0 or video_fps > source_fps:
        raise ValueError("video-fps must be positive and no greater than the source FPS")
    step = max(1, int(round(source_fps / video_fps)))
    indices = set(range(0, num_frames, step))
    indices.update(index for index in keyframes if 0 <= index < num_frames)
    indices.add(num_frames - 1)
    return np.asarray(sorted(indices), dtype=np.int64)


def subsample_faces(faces: np.ndarray, maximum: int) -> np.ndarray:
    if maximum < 1:
        raise ValueError("max-object-faces must be positive")
    if len(faces) <= maximum:
        return faces
    return faces[np.linspace(0, len(faces) - 1, maximum, dtype=np.int64)]


def object_contact_colors(contact_part_id: np.ndarray) -> np.ndarray:
    contact_part_id = np.asarray(contact_part_id, dtype=np.int8).reshape(-1)
    colors = np.repeat(
        np.asarray([[235, 195, 55]], dtype=np.uint8), contact_part_id.shape[0], axis=0
    )
    colors[(contact_part_id != 0) & ~np.isin(contact_part_id, RIGHT_HAND_CONTACT_IDS)] = (
        120,
        120,
        120,
    )
    for part_id, color in CONTACT_PART_COLORS.items():
        colors[contact_part_id == part_id] = color
    return colors


def export_contact_scene_plys(
    combined_output_path: Path,
    object_output_path: Path,
    *,
    hand_vertices: np.ndarray,
    hand_faces: np.ndarray,
    object_vertices: np.ndarray,
    object_faces: np.ndarray,
    object_contact_part_id: np.ndarray,
) -> None:
    contact_part_id = np.asarray(object_contact_part_id, dtype=np.int8).reshape(-1)
    if contact_part_id.shape[0] != object_vertices.shape[0]:
        raise ValueError(
            "object contact map does not match the object mesh: "
            f"{contact_part_id.shape[0]} != {object_vertices.shape[0]}"
        )

    object_colors = object_contact_colors(contact_part_id)
    hand_colors = np.repeat(
        np.asarray([[255, 115, 64]], dtype=np.uint8), hand_vertices.shape[0], axis=0
    )

    write_colored_mesh_ply(
        object_output_path, object_vertices, object_faces, object_colors
    )

    vertices = np.concatenate([object_vertices, hand_vertices], axis=0)
    faces = np.concatenate(
        [object_faces, hand_faces + object_vertices.shape[0]], axis=0
    )
    colors = np.concatenate([object_colors, hand_colors], axis=0)
    write_colored_mesh_ply(combined_output_path, vertices, faces, colors)


def write_contact_color_legend(output_path: Path) -> None:
    legend = {
        "0": {"name": "no_contact", "rgb": [235, 195, 55]},
        "other_body_part": {"name": "non_right_hand_contact", "rgb": [120, 120, 120]},
        **{
            str(part_id): {"name": CONTACT_PART_NAMES[part_id], "rgb": list(color)}
            for part_id, color in CONTACT_PART_COLORS.items()
        },
        "mano_mesh": {"name": "right_mano_mesh", "rgb": [255, 115, 64]},
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(legend, handle, indent=2, sort_keys=True)
        handle.write("\n")


def scene_bounds(*vertex_sequences: np.ndarray) -> tuple[np.ndarray, float]:
    points = np.concatenate([vertices.reshape(-1, 3) for vertices in vertex_sequences], axis=0)
    lower = np.quantile(points, 0.005, axis=0)
    upper = np.quantile(points, 0.995, axis=0)
    center = (lower + upper) * 0.5
    radius = max(0.12, float(np.max(upper - lower)) * 0.62)
    return center, radius


def add_mesh(ax, vertices: np.ndarray, faces: np.ndarray, color: tuple[float, float, float], alpha: float):
    collection = Poly3DCollection(
        vertices[faces],
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        rasterized=True,
    )
    ax.add_collection3d(collection)


def frame_phase(
    frame: int, pregrasp_index: int, grasp_index: int, lift_index: int
) -> tuple[str, str]:
    if frame < pregrasp_index:
        return "APPROACH", "#2878c8"
    if frame < grasp_index:
        return "PRE-GRASP", "#8b5fbf"
    if frame < lift_index:
        return "GRASP", "#d87818"
    return "LIFT", "#289650"


def draw_frame(
    *,
    right_vertices: np.ndarray,
    object_vertices: np.ndarray,
    hand_faces: np.ndarray,
    object_faces: np.ndarray,
    center: np.ndarray,
    radius: float,
    row: dict[str, object],
    frame: int,
    num_frames: int,
    pregrasp_index: int,
    grasp_index: int,
    lift_index: int,
    width: int,
    height: int,
    elevation: float,
    azimuth: float,
) -> np.ndarray:
    dpi = 100
    figure = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")
    ax = figure.add_subplot(111, projection="3d")
    add_mesh(ax, object_vertices, object_faces, OBJECT_COLOR, 0.9)
    add_mesh(ax, right_vertices, hand_faces, RIGHT_COLOR, 0.82)

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_axis_off()
    ax.set_position((0.02, 0.02, 0.96, 0.86))

    phase, phase_color = frame_phase(
        frame, pregrasp_index, grasp_index, lift_index
    )
    figure.text(
        0.02,
        0.955,
        f"{row['sample_id']}  |  intent={row['motion_intent']}  |  hand={row['active_hand']}",
        fontsize=13,
        color="#202020",
    )
    figure.text(0.02, 0.91, phase, fontsize=17, weight="bold", color=phase_color)
    figure.text(
        0.98,
        0.92,
        f"frame {frame}/{num_frames - 1}   pre={pregrasp_index}   "
        f"grasp={grasp_index}   lift={lift_index}",
        fontsize=11,
        color="#303030",
        horizontalalignment="right",
    )
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())
    image = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    plt.close(figure)
    return image


def render_sample(
    row: dict[str, object],
    *,
    dataset_root: Path,
    grab_root: Path,
    mano_asset_root: Path,
    output_path: Path,
    contact_ply_path: Path,
    object_contact_ply_path: Path,
    video_fps: float,
    width: int,
    height: int,
    max_object_faces: int,
    elevation: float,
    azimuth: float,
    device: str,
) -> None:
    sample_path = dataset_root / str(row["sample_path"])
    with np.load(sample_path, allow_pickle=False) as sample:
        num_frames = len(sample["rhand_transl"])
        if "right_vtemp_vertices" not in sample:
            raise KeyError(
                f"{sample_path} has no right_vtemp_vertices; rebuild it with the v6 generator"
            )
        right_model = create_mano(
            "right",
            mano_asset_root,
            num_frames,
            device,
            np.asarray(sample["right_vtemp_vertices"], dtype=np.float32),
        )
        right_vertices = reconstruct_hand(sample, "right", right_model, device)
        hand_faces = np.asarray(right_model.faces, dtype=np.int64)
        object_template, object_faces = load_object_mesh(grab_root, str(sample["object_mesh"]))
        object_vertices = transform_object(
            object_template,
            np.asarray(sample["object_global_orient"]),
            np.asarray(sample["object_transl"]),
        )
        pregrasp_index = int(sample["pregrasp_index"])
        grasp_index = int(sample["grasp_index"])
        lift_index = int(sample["lift_index"])
        source_fps = float(sample["fps"])
        if "object_contact_part_id" not in sample:
            raise KeyError(
                f"{sample_path} has no object_contact_part_id; rebuild it with the v4 generator"
            )
        object_contact_part_id = np.asarray(sample["object_contact_part_id"], dtype=np.int8)

    export_contact_scene_plys(
        contact_ply_path,
        object_contact_ply_path,
        hand_vertices=right_vertices[grasp_index],
        hand_faces=hand_faces,
        object_vertices=object_vertices[grasp_index],
        object_faces=object_faces,
        object_contact_part_id=object_contact_part_id,
    )

    object_faces = subsample_faces(object_faces, max_object_faces)
    indices = render_indices(
        num_frames,
        source_fps,
        video_fps,
        [pregrasp_index, grasp_index, lift_index],
    )
    center, radius = scene_bounds(right_vertices[indices], object_vertices[indices])
    writer = cv2.VideoWriter(
        output_path.as_posix(),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {output_path}")
    try:
        for frame in indices:
            image = draw_frame(
                right_vertices=right_vertices[frame],
                object_vertices=object_vertices[frame],
                hand_faces=hand_faces,
                object_faces=object_faces,
                center=center,
                radius=radius,
                row=row,
                frame=int(frame),
                num_frames=num_frames,
                pregrasp_index=pregrasp_index,
                grasp_index=grasp_index,
                lift_index=lift_index,
                width=width,
                height=height,
                elevation=elevation,
                azimuth=azimuth,
            )
            writer.write(image)
    finally:
        writer.release()


def main() -> None:
    args = build_arg_parser().parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    write_contact_color_legend(output_dir / "contact_color_legend.json")

    rows = select_rows(
        read_metadata(dataset_root), args.sample_id, int(args.num_samples), int(args.seed)
    )
    for index, row in enumerate(rows, start=1):
        output_path = output_dir / f"{row['sample_id']}.mp4"
        contact_ply_path = output_dir / f"{row['sample_id']}__contact.ply"
        object_contact_ply_path = output_dir / f"{row['sample_id']}__object_contact.ply"
        print(
            f"[{index}/{len(rows)}] Rendering {row['sample_id']} -> "
            f"{output_path.name}, {contact_ply_path.name}, {object_contact_ply_path.name}"
        )
        render_sample(
            row,
            dataset_root=dataset_root,
            grab_root=args.grab_root.resolve(),
            mano_asset_root=args.mano_asset_root.resolve(),
            output_path=output_path,
            contact_ply_path=contact_ply_path,
            object_contact_ply_path=object_contact_ply_path,
            video_fps=float(args.video_fps),
            width=int(args.width),
            height=int(args.height),
            max_object_faces=int(args.max_object_faces),
            elevation=float(args.elevation_deg),
            azimuth=float(args.azimuth_deg),
            device=str(args.device),
        )


if __name__ == "__main__":
    main()
