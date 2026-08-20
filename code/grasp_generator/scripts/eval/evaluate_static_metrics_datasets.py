"""Generate and statically evaluate one retargeted ours grasp per object mesh.

This is the stage-1, mesh-only evaluation path.  It follows the generator path in
``execute_generator_grasp.py``: generator backbone -> MANO -> selected-hand retargeting ->
geometric semantic-contact refinement -> mesh static metrics.  There is no pose
file input and no simulator/camera contract.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t
import torch
import trimesh
from tqdm import tqdm

from anygrasp_sapien.generator.hand_registry import get_hand_adapter, supported_hand_types
from anygrasp_sapien.generator.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from anygrasp_sapien.refinement.semantic_contact_refiner import (
    SemanticContactRefinementConfig,
    SemanticContactRefiner,
)
from grasp_generator.datasets.dexgraspnet import (
    dexgraspnet_up_alignment,
    load_coacd_mesh,
)
from grasp_generator.evaluation import MeshStaticEvaluationConfig, MeshStaticEvaluator
from grasp_generator.retargeting.mano_model import MANO_FINGER_NAMES
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.retargeting.robot_hand_debug_export import UrdfVisualMeshExporter


DATASETS = ("ContactDB", "YCB", "EGAD", "DexGraspNet")
DEFAULT_ROOTS = {
    "ContactDB": Path("data/HandsAndObejects/object/contactdb"),
    # Resolved from ManiSkill's ASSET_DIR when omitted; this local fallback is
    # retained for machines without the ManiSkill asset cache.
    "YCB": Path("data/HandsAndObejects/object/YCB_objects"),
    "EGAD": Path("data/HandsAndObejects/object/egad_eval_set"),
    "DexGraspNet": Path("data/githubRepo/DexGraspNet/meshdata"),
}
DEFAULT_REFINEMENT = SemanticContactRefinementConfig()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--hand-type",
        choices=supported_hand_types(),
        default="sharpa_wave_right",
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    parser.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    parser.add_argument(
        "--ycb-root",
        type=Path,
        default=None,
        help="ManiSkill YCB models directory; defaults to ASSET_DIR/assets/mani_skill2_ycb/models.",
    )
    parser.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    parser.add_argument(
        "--dexgraspnet-mesh-root",
        type=Path,
        default=DEFAULT_ROOTS["DexGraspNet"],
    )
    parser.add_argument(
        "--dexgraspnet-eval-list",
        type=Path,
        default=None,
        help="Held-out DexGraspNet object list. If omitted, derive val objects from the packed dataset.",
    )
    parser.add_argument(
        "--dexgraspnet-packed-root",
        type=Path,
        default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"),
        help="Packed dataset used to derive the object-level train/val split.",
    )
    parser.add_argument("--egad-scale", type=float, default=1e-3)
    parser.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    parser.add_argument("--mesh-point-count", type=int, default=8192)
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument(
        "--hand-assets-root", type=Path, default=Path("data/HandsAndObejects/hands")
    )
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--semantic-refine-steps", type=int, default=DEFAULT_REFINEMENT.steps)
    parser.add_argument(
        "--semantic-learning-rate", type=float, default=DEFAULT_REFINEMENT.learning_rate
    )
    parser.add_argument("--contact-sigma-m", type=float, default=0.01)
    parser.add_argument("--contact-d-max-m", type=float, default=0.03)
    parser.add_argument("--contact-binary-threshold-m", type=float, default=0.010)
    parser.add_argument(
        "--finger-segments",
        nargs="+",
        default=("proximal", "middle", "distal", "fingertip"),
        choices=("proximal", "middle", "distal", "fingertip"),
    )
    parser.add_argument("--surface-samples-per-geometry", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--objects-per-dataset",
        type=int,
        default=10,
        help="Number of deterministically selected objects per dataset (default: 10).",
    )
    parser.add_argument(
        "--max-objects-per-dataset",
        type=int,
        default=0,
        help="Deprecated alias for --objects-per-dataset; zero keeps the configured count.",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    report = evaluate(build_arg_parser().parse_args())
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    hand_adapter = get_hand_adapter(args.hand_type)
    robot_spec = hand_adapter.create_spec(args.hand_assets_root)
    runtime = GeneratorRuntime(
        config=GeneratorRuntimeConfig(
            generator_checkpoint=args.generator_checkpoint,
            contact_checkpoint=None,
            segmentation_checkpoint=None,
            generator_weights=args.generator_weights,
            posterior_conditioning=args.posterior_conditioning,
            segmentation_point_count=args.mesh_point_count,
            world_z_segmentation_min_m=0.0,
            mano_root=args.mano_root,
            hand_assets_root=args.hand_assets_root,
            diffusion_steps=args.diffusion_steps,
            retarget_landmark_fit_steps=args.retarget_landmark_fit_steps,
            device=args.device,
            seed=args.seed,
        ),
        hand_adapter=hand_adapter,
    )
    refiner = SemanticContactRefiner(
        robot_spec=robot_spec,
        config=SemanticContactRefinementConfig(
            **{
                **asdict(DEFAULT_REFINEMENT),
                "steps": args.semantic_refine_steps,
                "learning_rate": args.semantic_learning_rate,
                "device": args.device,
                "record_history": False,
            }
        ),
    )
    static_evaluator = MeshStaticEvaluator(
        robot_spec=robot_spec,
        config=MeshStaticEvaluationConfig(
            surface_samples_per_geometry=args.surface_samples_per_geometry
        ),
    )
    robot_mesh_exporter = UrdfVisualMeshExporter(robot_spec.urdf_path)
    ycb_root = _resolve_ycb_root(args.ycb_root)
    eval_ids = _dexgraspnet_eval_ids(args)
    roots = {
        "ContactDB": args.contactdb_root,
        "YCB": ycb_root,
        "EGAD": args.egad_root,
        "DexGraspNet": args.dexgraspnet_mesh_root,
    }
    objects = _discover_objects(args, roots, eval_ids)
    records_by_dataset: dict[str, list[dict[str, Any]]] = {
        dataset: [] for dataset in args.datasets
    }
    for dataset in args.datasets:
        selected = objects[dataset]
        export_ids = {object_id for object_id, _ in selected[: args.objects_per_dataset]}
        if args.max_objects_per_dataset:
            selected = selected[: args.max_objects_per_dataset]
        iterator = tqdm(
            selected,
            desc=f"ours+{args.hand_type} {dataset}",
            unit="object",
            disable=args.no_progress,
        )
        for object_id, mesh_path in iterator:
            try:
                record = _evaluate_object(
                    dataset=dataset,
                    object_id=object_id,
                    mesh_path=mesh_path,
                    root=roots[dataset],
                    args=args,
                    runtime=runtime,
                    refiner=refiner,
                    static_evaluator=static_evaluator,
                    robot_mesh_exporter=robot_mesh_exporter,
                    export_dir=(output_dir / "exports" / dataset / object_id)
                    if object_id in export_ids
                    else None,
                )
            except Exception as error:
                if not args.continue_on_error:
                    raise
                record = {
                    "dataset": dataset,
                    "object_id": object_id,
                    "error": f"{type(error).__name__}: {error}",
                }
            records_by_dataset[dataset].append(record)
            _write_json(output_dir / "objects" / dataset / f"{object_id}.json", record)

    summary = {
        dataset: _summarize(records_by_dataset[dataset]) for dataset in args.datasets
    }
    report = {
        "method": "ours",
        "hand": args.hand_type,
        "one_grasp_per_object": True,
        "generator_checkpoint": args.generator_checkpoint.resolve().as_posix(),
        "generator_runtime": runtime.metadata,
        "dexgraspnet_eval_source": args.dexgraspnet_eval_list.resolve().as_posix()
        if args.dexgraspnet_eval_list is not None
        else args.dexgraspnet_packed_root.resolve().as_posix(),
        "object_counts": {name: len(rows) for name, rows in objects.items()},
        "summary": summary,
        "records": records_by_dataset,
        "static_evaluation_config": asdict(static_evaluator.config),
        "semantic_refinement_config": asdict(refiner.config),
    }
    _write_json(output_dir / "report.json", report)
    return report


def _evaluate_object(
    *,
    dataset: str,
    object_id: str,
    mesh_path: Path,
    root: Path,
    args: argparse.Namespace,
    runtime: GeneratorRuntime,
    refiner: SemanticContactRefiner,
    static_evaluator: MeshStaticEvaluator,
    robot_mesh_exporter: UrdfVisualMeshExporter,
    export_dir: Path | None,
) -> dict[str, Any]:
    vertices, faces = _load_dataset_mesh(dataset, object_id, mesh_path, root)
    scale = _dataset_scale(dataset, args)
    vertices = vertices * np.float32(scale)
    vertices = _place_mesh_on_table(vertices)
    object_seed = _stable_seed(args.seed, dataset, object_id)
    points = _sample_mesh(vertices, faces, args.mesh_point_count, object_seed)

    # One deterministic generator call is one grasp proposal for this object.
    np.random.seed(object_seed)
    torch.manual_seed(object_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(object_seed)
    generated = runtime.run(points)
    contacts = _geometric_semantic_contacts(
        object_points=generated.object_points,
        mano_vertices=generated.mano_vertices,
        finger_indices=runtime.mano_model.finger_vertex_indices(
            tuple(args.finger_segments)
        ),
        sigma_m=args.contact_sigma_m,
        d_max_m=args.contact_d_max_m,
        binary_threshold_m=args.contact_binary_threshold_m,
    )
    with torch.enable_grad():
        refined = refiner.refine(
            object_points=generated.object_points,
            contact_scores=contacts["scores"],
            contact_binary=contacts["binary"],
            contact_finger_labels=contacts["labels"],
            sdf_object_points=generated.object_points,
            seed_trans=generated.robot_trans,
            seed_global_orient=generated.robot_global_orient,
            seed_joints=generated.robot_joints,
        )
    metrics = static_evaluator.evaluate(
        object_vertices=vertices,
        object_faces=faces,
        robot_trans=refined.robot_trans,
        robot_global_orient=refined.robot_global_orient,
        robot_joints=refined.robot_joints,
    )
    ply_exports = None
    if export_dir is not None:
        ply_exports = _export_grasp_plys(
            export_dir=export_dir,
            vertices=vertices,
            faces=faces,
            generated=generated,
            refined=refined,
            robot_mesh_exporter=robot_mesh_exporter,
            contacts=contacts,
        )
    result = {
        "dataset": dataset,
        "object_id": object_id,
        "mesh_path": mesh_path.resolve().as_posix(),
        "mesh_scale": scale,
        "seed": object_seed,
        "point_count": int(points.shape[0]),
        "retarget_fit_error": generated.retarget_fit_error,
        "refinement": {
            "active_contact_points": int(np.count_nonzero(contacts["binary"])),
            "metadata": refined.metadata,
        },
        "metrics": metrics,
    }
    if ply_exports is not None:
        result["ply_exports"] = ply_exports
    return result


_CONTACT_COLORS = np.asarray(
    [[150, 150, 150], [235, 80, 70], [245, 180, 45], [65, 190, 95], [55, 150, 235], [170, 80, 210]],
    dtype=np.uint8,
)


def _export_grasp_plys(
    *,
    export_dir: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    generated: Any,
    refined: Any,
    robot_mesh_exporter: UrdfVisualMeshExporter,
    contacts: dict[str, np.ndarray],
) -> dict[str, str]:
    export_dir.mkdir(parents=True, exist_ok=True)
    robot_vertices, robot_faces = robot_mesh_exporter.mesh_for_pose(
        joint_names=generated.robot_joint_names,
        joints=refined.robot_joints,
        trans=refined.robot_trans,
        global_orient=refined.robot_global_orient,
    )
    write_colored_mesh_ply(
        export_dir / "robot_hand.ply", robot_vertices, robot_faces,
        np.tile(np.asarray((90, 170, 235), dtype=np.uint8), (len(robot_vertices), 1)),
    )
    write_colored_mesh_ply(
        export_dir / "mano.ply", generated.mano_vertices, generated.mano_faces,
        np.tile(np.asarray((90, 210, 170), dtype=np.uint8), (len(generated.mano_vertices), 1)),
    )
    write_colored_mesh_ply(
        export_dir / "object_mesh.ply", vertices, faces,
        np.tile(np.asarray((180, 180, 180), dtype=np.uint8), (len(vertices), 1)),
    )
    labels = np.asarray(contacts["labels"], dtype=np.int64)
    scores = np.asarray(contacts["scores"], dtype=np.float32)
    colors = _CONTACT_COLORS[np.clip(labels, 0, len(_CONTACT_COLORS) - 1)].copy()
    active = labels > 0
    colors[active] = (0.35 + 0.65 * np.clip(scores[active, None], 0.0, 1.0)) * colors[active] + (1.0 - np.clip(scores[active, None], 0.0, 1.0)) * 70.0
    write_colored_point_cloud_ply(export_dir / "semantic_contact.ply", generated.object_points, colors.astype(np.uint8))
    return {name: (export_dir / name).as_posix() for name in ("robot_hand.ply", "mano.ply", "object_mesh.ply", "semantic_contact.ply")}


def _discover_objects(
    args: argparse.Namespace,
    roots: dict[str, Path],
    dexgraspnet_eval_ids: set[str],
) -> dict[str, list[tuple[str, Path]]]:
    contactdb = sorted(
        (path.parent.name, path)
        for path in roots["ContactDB"].glob("*/*.stl")
        if path.stem == path.parent.name
    )
    # Use the full visual surface for static distance/penetration metrics.  All
    # ManiSkill YCB model IDs provide a parseable textured.obj; collision.ply is
    # the simplified simulation geometry.
    ycb = sorted(
        (path.parent.name, path)
        for path in roots["YCB"].glob("*/textured.obj")
    )
    if not ycb:
        # Compatibility with the project-local 25-object YCB export.
        ycb = sorted(
            (path.parent.parent.name, path)
            for path in roots["YCB"].glob("*/poisson/nontextured.stl")
        )
    egad = sorted((path.stem, path) for path in roots["EGAD"].glob("*.obj"))
    dexgraspnet = [
        (object_id, roots["DexGraspNet"] / object_id / "coacd" / "decomposed.obj")
        for object_id in sorted(dexgraspnet_eval_ids)
    ]
    result = {
        "ContactDB": contactdb,
        "YCB": ycb,
        "EGAD": egad,
        "DexGraspNet": dexgraspnet,
    }
    for dataset in args.datasets:
        if not result[dataset]:
            raise FileNotFoundError(f"no {dataset} objects found under {roots[dataset]}")
        missing = [path for _, path in result[dataset] if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing {dataset} meshes: {missing}")
    return result


def _load_dataset_mesh(
    dataset: str, object_id: str, mesh_path: Path, root: Path
) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "DexGraspNet":
        vertices, faces = load_coacd_mesh(root, object_id)
        vertices = vertices @ dexgraspnet_up_alignment(object_id).T
        return vertices.astype(np.float32), faces.astype(np.int64)
    loaded = trimesh.load(mesh_path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    vertices = np.asarray(loaded.vertices, dtype=np.float32)
    # ManiSkill YCB meshes use the scale recorded in info_pick_v0.json.
    if dataset == "YCB" and mesh_path.name in {"textured.obj", "collision.ply"}:
        info_path = mesh_path.parents[2] / "info_pick_v0.json"
        if info_path.is_file():
            metadata = json.loads(info_path.read_text(encoding="utf-8"))
            scale = float(metadata[object_id].get("scales", [1.0])[0])
            vertices *= np.float32(scale)
    return (
        vertices,
        np.asarray(loaded.faces, dtype=np.int64),
    )


def _dataset_scale(dataset: str, args: argparse.Namespace) -> float:
    if dataset == "EGAD":
        return float(args.egad_scale)
    if dataset == "DexGraspNet":
        return float(args.dexgraspnet_scale)
    return 1.0


def _place_mesh_on_table(vertices: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float32).copy()
    center_xy = (vertices[:, :2].min(axis=0) + vertices[:, :2].max(axis=0)) * 0.5
    vertices[:, :2] -= center_xy
    vertices[:, 2] -= vertices[:, 2].min()
    # Runtime's model-free object selection is strict z > 0.
    vertices[:, 2] += np.float32(1e-5)
    return vertices


def _sample_mesh(
    vertices: np.ndarray, faces: np.ndarray, count: int, seed: int
) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if not np.isfinite(areas).all() or areas.sum() <= 0.0:
        raise ValueError("mesh has no positive-area faces")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(faces), size=count, p=areas / areas.sum())
    triangles = np.asarray(mesh.triangles, dtype=np.float32)[chosen]
    bary = rng.random((count, 2), dtype=np.float32)
    reflected = bary.sum(axis=1) > 1.0
    bary[reflected] = 1.0 - bary[reflected]
    return (
        triangles[:, 0]
        + bary[:, :1] * (triangles[:, 1] - triangles[:, 0])
        + bary[:, 1:] * (triangles[:, 2] - triangles[:, 0])
    ).astype(np.float32)


def _geometric_semantic_contacts(
    *,
    object_points: np.ndarray,
    mano_vertices: np.ndarray,
    finger_indices: dict[str, np.ndarray],
    sigma_m: float,
    d_max_m: float,
    binary_threshold_m: float,
) -> dict[str, np.ndarray]:
    distances = np.empty(
        (object_points.shape[0], len(MANO_FINGER_NAMES)), dtype=np.float32
    )
    for channel, finger in enumerate(MANO_FINGER_NAMES):
        distances[:, channel] = cKDTree(mano_vertices[finger_indices[finger]]).query(
            object_points, workers=1
        )[0]
    score_channels = np.where(
        distances <= d_max_m, np.exp(-np.square(distances / sigma_m)), 0.0
    ).astype(np.float32)
    nearest = distances.argmin(axis=1)
    rows = np.arange(object_points.shape[0])
    binary = distances[rows, nearest] <= binary_threshold_m
    return {
        "scores": score_channels[rows, nearest].astype(np.float32),
        "binary": binary.astype(np.float32),
        "labels": np.where(binary, nearest + 1, 0).astype(np.int64),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if "error" not in row]
    raw_names = (
        "contact_distance_m",
        "force_closure_epsilon",
        "object_penetration_m",
        "object_max_penetration_m",
        "object_raw_penetration_m",
        "object_raw_max_penetration_m",
        "self_penetration_m",
        "joint_limit_violation",
    )
    penalty_names = (
        "contact_distance",
        "force_closure",
        "object_penetration",
        "self_penetration",
        "joint_limits",
    )
    validity_names = (
        "contact_feasible",
        "force_closure",
        "object_penetration",
        "self_penetration",
        "joint_limits",
    )
    return {
        "n_objects": len(rows),
        "n_valid": len(valid),
        "n_errors": len(rows) - len(valid),
        "static_cost": _mean_ci([row["metrics"]["static_cost"] for row in valid]),
        "static_valid_rate": _mean_ci(
            [float(row["metrics"]["static_valid"]) for row in valid]
        ),
        "raw": {
            name: _mean_ci([row["metrics"]["raw"][name] for row in valid])
            for name in raw_names
        },
        "penalties": {
            name: _mean_ci([row["metrics"]["penalties"][name] for row in valid])
            for name in penalty_names
        },
        "validity_rates": {
            name: _mean_ci(
                [float(row["metrics"]["validity"][name]) for row in valid]
            )
            for name in validity_names
        },
    }


def _mean_ci(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "ci95": [None, None], "n": 0}
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if len(array) < 2:
        return {"mean": mean, "ci95": [None, None], "n": len(array)}
    half = float(
        t.ppf(0.975, len(array) - 1)
        * array.std(ddof=1)
        / np.sqrt(len(array))
    )
    return {"mean": mean, "ci95": [mean - half, mean + half], "n": len(array)}


def _stable_seed(seed: int, dataset: str, object_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{dataset}:{object_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little") % (2**31)


def _read_id_list(path: Path) -> set[str]:
    ids = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not ids:
        raise ValueError(f"empty DexGraspNet eval list: {path}")
    return ids


def _resolve_ycb_root(requested: Path | None) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    try:
        from mani_skill import ASSET_DIR

        root = Path(ASSET_DIR) / "assets/mani_skill2_ycb/models"
        if root.is_dir():
            return root.resolve()
    except Exception:
        pass
    return DEFAULT_ROOTS["YCB"].resolve()


def _dexgraspnet_eval_ids(args: argparse.Namespace) -> set[str]:
    if args.dexgraspnet_eval_list is not None:
        return _read_id_list(args.dexgraspnet_eval_list)
    root = args.dexgraspnet_packed_root.expanduser().resolve()
    metadata_path = root / "metadata.jsonl"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "DexGraspNet eval list was not provided and packed dataset metadata is missing: "
            f"{metadata_path}"
        )
    split_arrays = {
        int(path.parent.parent.name.split("_")[-1]): np.load(path, mmap_mode="r")
        for path in root.glob("shards/shard_*/arrays/split_id.npy")
    }
    if not split_arrays:
        raise FileNotFoundError(f"no split_id arrays under {root / 'shards'}")
    object_splits: dict[str, int] = {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            object_code = str(row["object_code"])
            if object_code not in object_splits:
                shard = int(row["shard_id"])
                local = int(row["shard_local_index"])
                object_splits[object_code] = int(split_arrays[shard][local])
    eval_ids = {code for code, split_id in object_splits.items() if split_id == 1}
    if not eval_ids:
        raise ValueError(f"packed dataset contains no val DexGraspNet objects: {root}")
    return eval_ids


def _validate_args(args: argparse.Namespace) -> None:
    if args.mesh_point_count <= 0 or args.surface_samples_per_geometry <= 0:
        raise ValueError("point/sample counts must be positive")
    if args.objects_per_dataset <= 0:
        raise ValueError("--objects-per-dataset must be positive")
    if args.max_objects_per_dataset < 0:
        raise ValueError("--max-objects-per-dataset must be non-negative")
    if args.semantic_refine_steps < 0:
        raise ValueError("--semantic-refine-steps must be non-negative")
    if min(
        args.egad_scale,
        args.dexgraspnet_scale,
        args.contact_sigma_m,
        args.contact_d_max_m,
        args.contact_binary_threshold_m,
    ) <= 0.0:
        raise ValueError("mesh scales and contact distances must be positive")
    if args.contact_binary_threshold_m > args.contact_d_max_m:
        raise ValueError("contact binary threshold must not exceed d-max")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
