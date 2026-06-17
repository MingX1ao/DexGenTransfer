from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from grasp_generator.datasets.ply import write_colored_mesh_ply, write_point_cloud_ply
from grasp_generator.datasets.shadow_hand_mesh import ShadowHandMeshBuilder
from grasp_generator.retargeting.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
)


SHADOW_COLOR = (230, 210, 120)
MANO_FIT_COLOR = (120, 180, 255)
MANO_REFINED_COLOR = (120, 230, 160)
OBJECT_COLOR = (180, 180, 180)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Shadow Hand, MANO fit, and refined MANO PLYs for one partial sample."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument(
        "--mano-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    export_sample(args)


def export_sample(args: argparse.Namespace) -> dict[str, object]:
    _validate_args(args)
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    dataset_metadata = _read_json(dataset_root / "dataset.json")
    if dataset_metadata.get("dataset_format") != "grasp_generator_dexgraspnet_partial_v1":
        raise ValueError(f"expected partial-v1 dataset, got {dataset_metadata.get('dataset_format')}")
    rows = _read_jsonl(dataset_root / "manifest.jsonl")
    if args.sample_index < 0 or args.sample_index >= len(rows):
        raise IndexError(f"--sample-index {args.sample_index} out of range for {len(rows)} samples")
    row = rows[args.sample_index]
    sample_path = dataset_root / str(row["sample_path"])
    with np.load(sample_path, allow_pickle=False) as sample:
        sample_dict = {key: sample[key] for key in sample.files}

    hand_builder = ShadowHandMeshBuilder(args.dexgraspnet_root.resolve())
    shadow_mesh = hand_builder.mesh_from_hand_pose(np.asarray(sample_dict["hand_pose"], dtype=np.float32))
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_root.resolve(),
            mano_side=args.mano_side,
        )
    )

    retargeter = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=args.mano_root.resolve(),
            mano_side=args.mano_side,
            dexgraspnet_root=args.dexgraspnet_root.resolve(),
        )
    )
    result = retargeter.retarget_sample(sample_dict)
    mano_faces = mano_model.faces

    object_points_path = output_dir / "object_partial_points.ply"
    shadow_path = output_dir / "shadow_hand_original.ply"
    mano_fit_path = output_dir / "mano_fit.ply"
    mano_refined_path = output_dir / "mano_refined_static_fc.ply"
    combined_path = output_dir / "combined_shadow_mano.ply"

    write_point_cloud_ply(
        object_points_path,
        np.asarray(sample_dict["partial_points_object"], dtype=np.float32),
        rgb=OBJECT_COLOR,
    )
    _write_mesh(shadow_path, shadow_mesh.vertices, shadow_mesh.faces, SHADOW_COLOR)
    _write_mano_mesh(
        mano_fit_path,
        mano_root=args.mano_root.resolve(),
        mano_side=args.mano_side,
        mano_model=mano_model,
        global_orient=result.mano_global_orient,
        hand_pose=result.mano_hand_pose,
        betas=result.mano_betas,
        transl=result.mano_root_translation,
        color=MANO_FIT_COLOR,
    )
    _write_mano_mesh(
        mano_refined_path,
        mano_root=args.mano_root.resolve(),
        mano_side=args.mano_side,
        mano_model=mano_model,
        global_orient=result.mano_refined_global_orient,
        hand_pose=result.mano_refined_hand_pose,
        betas=result.mano_refined_betas,
        transl=result.mano_refined_root_translation,
        color=MANO_REFINED_COLOR,
    )
    mano_fit_vertices = _mano_vertices(
        mano_root=args.mano_root.resolve(),
        mano_side=args.mano_side,
        mano_model=mano_model,
        global_orient=result.mano_global_orient,
        hand_pose=result.mano_hand_pose,
        betas=result.mano_betas,
        transl=result.mano_root_translation,
    )
    mano_refined_vertices = _mano_vertices(
        mano_root=args.mano_root.resolve(),
        mano_side=args.mano_side,
        mano_model=mano_model,
        global_orient=result.mano_refined_global_orient,
        hand_pose=result.mano_refined_hand_pose,
        betas=result.mano_refined_betas,
        transl=result.mano_refined_root_translation,
    )
    _write_combined_mesh(
        combined_path,
        meshes=(
            (shadow_mesh.vertices, shadow_mesh.faces, SHADOW_COLOR),
            (mano_fit_vertices, mano_faces, MANO_FIT_COLOR),
            (mano_refined_vertices, mano_faces, MANO_REFINED_COLOR),
        ),
    )

    metadata = {
        "dataset_root": dataset_root.as_posix(),
        "sample_index": int(args.sample_index),
        "sample_path": sample_path.as_posix(),
        "object_code": str(row["object_code"]),
        "grasp_index": int(row["grasp_index"]),
        "object_partial_points_ply": object_points_path.as_posix(),
        "shadow_hand_original_ply": shadow_path.as_posix(),
        "mano_fit_ply": mano_fit_path.as_posix(),
        "mano_refined_static_fc_ply": mano_refined_path.as_posix(),
        "combined_ply": combined_path.as_posix(),
        "fit_error": result.fit_error,
        "force_closure_error": result.force_closure_error,
    }
    _write_json(output_dir / "metadata.json", metadata)
    return metadata


def _write_mesh(path: Path, vertices: np.ndarray, faces: np.ndarray, color: tuple[int, int, int]) -> None:
    colors = np.repeat(np.asarray(color, dtype=np.uint8)[None, :], vertices.shape[0], axis=0)
    write_colored_mesh_ply(path, vertices, faces, colors)


def _write_mano_mesh(
    path: Path,
    *,
    mano_root: Path,
    mano_side: str,
    mano_model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    vertices = _mano_vertices(
        mano_root=mano_root,
        mano_side=mano_side,
        mano_model=mano_model,
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=transl,
    )
    faces = mano_model.faces
    _write_mesh(path, vertices, faces, color)


def _mano_vertices(
    *,
    mano_root: Path,
    mano_side: str,
    mano_model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
) -> np.ndarray:
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=transl,
    )
    return output["vertices"][0].astype(np.float32)

def _write_combined_mesh(
    path: Path,
    *,
    meshes: tuple[tuple[np.ndarray, np.ndarray, tuple[int, int, int]], ...],
) -> None:
    vertices_out = []
    faces_out = []
    colors_out = []
    offset = 0
    for vertices, faces, color in meshes:
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        vertices_out.append(vertices)
        faces_out.append(faces + offset)
        colors_out.append(np.repeat(np.asarray(color, dtype=np.uint8)[None, :], vertices.shape[0], axis=0))
        offset += vertices.shape[0]
    write_colored_mesh_ply(
        path,
        np.concatenate(vertices_out, axis=0),
        np.concatenate(faces_out, axis=0),
        np.concatenate(colors_out, axis=0),
    )


def _validate_args(args: argparse.Namespace) -> None:
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"--dataset-root does not exist: {args.dataset_root}")
    if not args.dexgraspnet_root.is_dir():
        raise FileNotFoundError(f"--dexgraspnet-root does not exist: {args.dexgraspnet_root}")
    if not args.mano_root.is_dir():
        raise FileNotFoundError(f"--mano-root does not exist: {args.mano_root}")


def _read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
