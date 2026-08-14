from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from grasp_generator.datasets.dexgraspnet import load_coacd_mesh
from grasp_generator.datasets.robodex_world_rollout_dataset import (
    RoboDexWorldRolloutDataset,
    is_robodex_world_rollout_dataset,
)
from grasp_generator.evaluation import (
    ManoMeshStaticEvaluator,
    MeshStaticEvaluationConfig,
)
from grasp_generator.retargeting.mano_model import ManoModelConfig


RAW_TO_SCALE = {
    "contact_distance_m": "contact_scale_m",
    "force_closure_epsilon": "force_closure_scale",
    "object_penetration_m": "object_penetration_scale_m",
    "self_penetration_m": "self_penetration_scale_m",
    "joint_limit_violation": "joint_violation_scale",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate mesh static-metric scales on GT MANO training poses."
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument(
        "--dexgraspnet-mesh-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet/meshdata"),
    )
    parser.add_argument(
        "--mano-root", type=Path, default=Path("data/HandsAndObejects/mano")
    )
    parser.add_argument("--evaluation-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-objects", type=int, default=20)
    parser.add_argument("--grasps-per-object", type=int, default=2)
    parser.add_argument("--all-train", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    calibrate(build_arg_parser().parse_args())


def calibrate(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_objects <= 0 or args.grasps_per_object <= 0:
        raise ValueError("num-objects and grasps-per-object must be positive")
    packed_root = args.packed_root.resolve()
    if not is_robodex_world_rollout_dataset(packed_root):
        raise ValueError("MANO calibration requires a RoboDex world dataset")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    config = _evaluation_config(args.evaluation_config)
    dataset = RoboDexWorldRolloutDataset(
        packed_root,
        view="fused",
        split="train",
        include_metadata=True,
        include_debug_fields=True,
    )
    if dataset.source_dataset != "DexGraspNet":
        raise ValueError("this calibration entry point requires DexGraspNet objects")
    mesh_root = args.dexgraspnet_mesh_root.resolve()
    if args.all_train:
        selected = list(range(len(dataset)))
        excluded_objects = []
        _validate_selected_object_meshes(dataset, selected, mesh_root)
    else:
        selected, excluded_objects = _select_by_object(
            dataset,
            mesh_root=mesh_root,
            num_objects=int(args.num_objects),
            grasps_per_object=int(args.grasps_per_object),
            seed=int(args.seed),
        )
    evaluator = ManoMeshStaticEvaluator(
        mano_config=ManoModelConfig(
            mano_root=args.mano_root.resolve(),
            device="cpu",
            flat_hand_mean=False,
        ),
        config=config,
    )
    source_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    records = []
    for sample_index in tqdm(
        selected,
        desc="MANO mesh calibration",
        unit="pose",
        disable=args.no_progress,
    ):
        sample = dataset[sample_index]
        object_code = str(sample["object_code"])
        if object_code not in source_meshes:
            source_meshes[object_code] = load_coacd_mesh(mesh_root, object_code)
        source_vertices, object_faces = source_meshes[object_code]
        world_t_object = _numpy(sample["world_T_object"]).reshape(4, 4)
        scale = float(_numpy(sample["scale"]).reshape(()))
        object_vertices = (
            source_vertices * np.float32(scale) @ world_t_object[:3, :3].T
            + world_t_object[:3, 3]
        ).astype(np.float32)
        metrics = evaluator.evaluate(
            object_vertices=object_vertices,
            object_faces=object_faces,
            mano_global_orient=_numpy(sample["mano_orient_world"]),
            mano_hand_pose=_numpy(sample["hand_pose_raw"]),
            mano_betas=_numpy(sample["mano_betas"]),
            mano_transl=_numpy(sample["mano_root_translation_world"]),
        )
        records.append(
            {
                "sample_index": int(sample_index),
                "object_code": object_code,
                "grasp_index": int(sample["grasp_index"]),
                "raw": metrics["raw"],
                "hard_values": {
                    "contact_required_distance_m": sorted(
                        value["distance_m"]
                        for value in metrics["contact"]["per_finger"].values()
                    )[config.target_contact_count - 1],
                    "object_max_penetration_m": metrics["object_penetration"][
                        "max_depth_m"
                    ],
                    "self_max_penetration_m": metrics["self_penetration"][
                        "max_depth_m"
                    ],
                    "joint_max_violation": metrics["joint_limits"][
                        "max_violation"
                    ],
                },
                "validity": metrics["validity"],
                "static_valid": metrics["static_valid"],
            }
        )

    distributions = {
        name: _distribution([record["raw"][name] for record in records])
        for name in RAW_TO_SCALE
    }
    hard_distributions = {
        name: _distribution([record["hard_values"][name] for record in records])
        for name in records[0]["hard_values"]
    }
    calibrated = asdict(config)
    scale_updates = {}
    for raw_name, scale_name in RAW_TO_SCALE.items():
        positive = np.asarray(
            [record["raw"][raw_name] for record in records], dtype=np.float64
        )
        positive = positive[positive > 0.0]
        if positive.size:
            value = float(np.median(positive))
            calibrated[scale_name] = value
            scale_updates[scale_name] = {
                "status": "calibrated",
                "value": value,
                "positive_samples": int(positive.size),
                "source_raw_metric": raw_name,
            }
        else:
            scale_updates[scale_name] = {
                "status": "not_calibrated",
                "value": calibrated[scale_name],
                "positive_samples": 0,
                "source_raw_metric": raw_name,
            }
    adjustment = None
    if args.all_train:
        calibrated.update(
            {
                "max_object_penetration_m": hard_distributions[
                    "object_max_penetration_m"
                ]["p95"],
                "max_mano_self_collision_violation_m": hard_distributions[
                    "self_max_penetration_m"
                ]["p95"],
                "contact_weight": 0.15,
                "force_closure_weight": 0.40,
                "object_penetration_weight": 0.30,
                "self_penetration_weight": 0.10,
                "joint_limit_weight": 0.05,
            }
        )
        adjusted_validity = _adjusted_validity(records, calibrated)
        adjustment = {
            "hard_threshold_policy": (
                "retain contact schema and joint tolerance; use full-train p95 "
                "for object and MANO self penetration"
            ),
            "weight_policy": (
                "prioritize force closure and object penetration while retaining "
                "nonzero weight for every metric"
            ),
            "hard_validity_rates": adjusted_validity,
        }
    report = {
        "contract": {
            "packed_root": packed_root.as_posix(),
            "split": "train",
            "hand_type": "mano",
            "geometry": "DexGraspNet object mesh + full MANO mesh",
            "seed": int(args.seed),
            "all_train": bool(args.all_train),
            "num_objects": len({record["object_code"] for record in records}),
            "num_samples": len(records),
            "sample_indices": selected,
            "excluded_objects": excluded_objects,
        },
        "raw_distributions": distributions,
        "hard_distributions": hard_distributions,
        "scale_updates": scale_updates,
        "full_train_adjustment": adjustment,
        "static_valid_rate": float(
            np.mean([record["static_valid"] for record in records])
        ),
        "validity_rates": {
            name: float(np.mean([record["validity"][name] for record in records]))
            for name in records[0]["validity"]
        },
        "records": records,
    }
    _write_json(output_dir / "calibration_report.json", report)
    _write_json(output_dir / "calibrated_evaluation_config.json", calibrated)
    return report


def _select_by_object(
    dataset: RoboDexWorldRolloutDataset,
    *,
    mesh_root: Path,
    num_objects: int,
    grasps_per_object: int,
    seed: int,
) -> tuple[list[int], list[dict[str, str]]]:
    by_object: dict[str, list[int]] = {}
    for index in range(len(dataset)):
        object_code = str(dataset[index]["object_code"])
        by_object.setdefault(object_code, []).append(index)
    if num_objects > len(by_object):
        raise ValueError(
            f"requested {num_objects} objects but train split has {len(by_object)}"
        )
    rng = np.random.default_rng(seed)
    object_codes = np.asarray(sorted(by_object), dtype=object)
    candidate_objects = rng.permutation(object_codes)
    chosen_objects = []
    excluded_objects = []
    for object_code in candidate_objects:
        code = str(object_code)
        if _has_closed_mesh_components(mesh_root, code):
            chosen_objects.append(code)
            if len(chosen_objects) == num_objects:
                break
        else:
            excluded_objects.append(
                {
                    "object_code": code,
                    "reason": "decomposed mesh contains a non-watertight component",
                }
            )
    if len(chosen_objects) != num_objects:
        raise ValueError("not enough train objects have closed mesh components")
    selected = []
    for object_code in chosen_objects:
        candidates = np.asarray(by_object[str(object_code)], dtype=np.int64)
        if candidates.size < grasps_per_object:
            raise ValueError(
                f"object {object_code} has only {candidates.size} train grasps"
            )
        selected.extend(
            int(value)
            for value in rng.choice(
                candidates, size=grasps_per_object, replace=False
            )
        )
    return selected, excluded_objects


def _has_closed_mesh_components(mesh_root: Path, object_code: str) -> bool:
    import trimesh

    vertices, faces = load_coacd_mesh(mesh_root, object_code)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.is_watertight:
        return True
    components = mesh.split(only_watertight=False)
    return bool(components) and all(part.is_watertight for part in components)


def _validate_selected_object_meshes(
    dataset: RoboDexWorldRolloutDataset,
    selected: list[int],
    mesh_root: Path,
) -> None:
    object_codes = {str(dataset[index]["object_code"]) for index in selected}
    invalid = sorted(
        code for code in object_codes if not _has_closed_mesh_components(mesh_root, code)
    )
    if invalid:
        raise ValueError(f"train objects have invalid COACD convex pieces: {invalid}")


def _evaluation_config(path: Path) -> MeshStaticEvaluationConfig:
    payload = _read_json(path)
    valid = {field.name for field in fields(MeshStaticEvaluationConfig)}
    unknown = sorted(set(payload).difference(valid))
    if unknown:
        raise ValueError(f"unknown evaluation config fields: {unknown}")
    defaults = asdict(MeshStaticEvaluationConfig())
    return MeshStaticEvaluationConfig(**{**defaults, **payload})


def _distribution(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "p10": float(np.percentile(array, 10)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def _adjusted_validity(
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, float]:
    checks = {
        "contact_feasible": [
            record["hard_values"]["contact_required_distance_m"]
            <= config["contact_threshold_m"]
            for record in records
        ],
        "force_closure": [record["validity"]["force_closure"] for record in records],
        "object_penetration": [
            record["hard_values"]["object_max_penetration_m"]
            <= config["max_object_penetration_m"]
            for record in records
        ],
        "self_penetration": [
            record["hard_values"]["self_max_penetration_m"]
            <= config["max_mano_self_collision_violation_m"]
            for record in records
        ],
        "joint_limits": [
            record["hard_values"]["joint_max_violation"]
            <= config["max_joint_violation"]
            for record in records
        ],
    }
    combined = np.all(np.asarray(list(checks.values()), dtype=bool), axis=0)
    return {
        **{name: float(np.mean(values)) for name, values in checks.items()},
        "static_valid": float(np.mean(combined)),
    }


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
