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
    MeshStaticEvaluationConfig,
    MeshStaticEvaluator,
)
from grasp_generator.retargeting.sharpa import create_sharpa_wave_right_spec


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate GT contact-refinement sweep poses with triangle meshes."
    )
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument(
        "--dexgraspnet-mesh-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet/meshdata"),
    )
    parser.add_argument("--evaluation-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    evaluate_sweep(build_arg_parser().parse_args())


def evaluate_sweep(args: argparse.Namespace) -> dict[str, Any]:
    sweep_dir = args.sweep_dir.resolve()
    packed_root = args.packed_root.resolve()
    if not is_robodex_world_rollout_dataset(packed_root):
        raise ValueError("mesh static evaluation requires a RoboDex world dataset")
    sweep_manifest = _read_json(sweep_dir / "sweep_manifest.json")
    if Path(sweep_manifest["packed_root"]).resolve() != packed_root:
        raise ValueError("--packed-root does not match the sweep manifest")
    if sweep_manifest["hand_type"] != "sharpa":
        raise ValueError("mesh static evaluation currently requires hand_type=sharpa")
    config = _evaluation_config(args.evaluation_config)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else sweep_dir / "mesh_static_evaluation"
    )
    output_existed = output_dir.exists()
    if args.overwrite and args.skip_existing:
        raise ValueError("--overwrite and --skip-existing are mutually exclusive")
    if output_existed and args.overwrite:
        shutil.rmtree(output_dir)
    elif output_existed and not args.skip_existing:
        raise FileExistsError(
            f"output dir exists; pass --overwrite or --skip-existing: {output_dir}"
        )
    contract = {
        "sweep_dir": sweep_dir.as_posix(),
        "packed_root": packed_root.as_posix(),
        "dexgraspnet_mesh_root": args.dexgraspnet_mesh_root.resolve().as_posix(),
        "evaluation_config": asdict(config),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    contract_path = output_dir / "evaluation_manifest.json"
    if output_existed and args.skip_existing:
        if _read_json(contract_path) != contract:
            raise ValueError(f"evaluation contract changed: {contract_path}")
    else:
        _write_json(contract_path, contract)

    split = str(sweep_manifest["split"])
    dataset = RoboDexWorldRolloutDataset(
        packed_root,
        view="fused",
        split=None if split == "all" else split,
        include_metadata=True,
        include_debug_fields=True,
    )
    if dataset.source_dataset != "DexGraspNet":
        raise ValueError("mesh static evaluation requires DexGraspNet objects")
    evaluator = MeshStaticEvaluator(
        robot_spec=create_sharpa_wave_right_spec(),
        config=config,
    )
    source_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    records = _sweep_records(sweep_dir)
    results_by_trial: dict[str, list[dict[str, Any]]] = {}
    iterator = tqdm(
        records,
        desc="mesh static evaluation",
        unit="pose",
        disable=args.no_progress,
    )
    for trial_id, record_path in iterator:
        record = _read_json(record_path)
        destination = (
            output_dir
            / "trials"
            / trial_id
            / "samples"
            / str(record["sample_name"])
            / "metrics.json"
        )
        if args.skip_existing and destination.is_file():
            existing = _read_json(destination)
            if "error" not in existing:
                results_by_trial.setdefault(trial_id, []).append(existing)
                continue
        try:
            result = _evaluate_record(
                trial_id=trial_id,
                record=record,
                dataset=dataset,
                evaluator=evaluator,
                mesh_root=args.dexgraspnet_mesh_root.resolve(),
                source_meshes=source_meshes,
            )
        except Exception as error:
            if not args.continue_on_error:
                raise
            result = {
                "trial_id": trial_id,
                "sample_name": record.get("sample_name"),
                "error": f"{type(error).__name__}: {error}",
            }
        _write_json(destination, result)
        results_by_trial.setdefault(trial_id, []).append(result)

    summaries = [
        _summarize_trial(
            trial_id,
            trial_records,
            _read_json(sweep_dir / "trials" / trial_id / "trial_config.json"),
        )
        for trial_id, trial_records in results_by_trial.items()
    ]
    summaries.sort(
        key=lambda row: (
            row["errors"],
            -row["static_valid_rate"],
            _mean_or_infinity(row["static_cost"]),
        )
    )
    report = {
        "trials": summaries,
        "recommendation": summaries[0] if summaries else None,
    }
    _write_json(output_dir / "summary.json", report)
    return report


def _evaluate_record(
    *,
    trial_id: str,
    record: dict[str, Any],
    dataset: RoboDexWorldRolloutDataset,
    evaluator: MeshStaticEvaluator,
    mesh_root: Path,
    source_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    if "error" in record:
        raise ValueError(f"source refinement failed: {record['error']}")
    if str(record["trial_id"]) != trial_id:
        raise ValueError("sweep record trial_id disagrees with its trial directory")
    sample_index = int(record["sample_index"])
    sample = dataset[sample_index]
    object_code = str(record["object_code"])
    if str(sample["object_code"]) != object_code:
        raise ValueError("sweep record and dataset object_code disagree")
    if int(sample["grasp_index"]) != int(record["grasp_index"]):
        raise ValueError("sweep record and dataset grasp_index disagree")
    if list(record["robot_joint_names"]) != evaluator.hand_model.joint_names:
        raise ValueError("sweep robot joint order does not match the evaluator")
    if object_code not in source_meshes:
        source_meshes[object_code] = load_coacd_mesh(mesh_root, object_code)
    source_vertices, faces = source_meshes[object_code]
    world_t_object = _numpy(sample["world_T_object"]).reshape(4, 4)
    scale = float(_numpy(sample["scale"]).reshape(()))
    scaled_vertices = source_vertices * np.float32(scale)
    world_vertices = (
        scaled_vertices @ world_t_object[:3, :3].T + world_t_object[:3, 3]
    ).astype(np.float32)
    pose = record["final_robot_pose"]
    metrics = evaluator.evaluate(
        object_vertices=world_vertices,
        object_faces=faces,
        robot_trans=np.asarray(pose["trans"], dtype=np.float32),
        robot_global_orient=np.asarray(
            pose["global_orient"], dtype=np.float32
        ),
        robot_joints=np.asarray(pose["joints"], dtype=np.float32),
    )
    return {
        "trial_id": str(record["trial_id"]),
        "mode": str(record["mode"]),
        "sample_index": sample_index,
        "sample_name": str(record["sample_name"]),
        "object_code": object_code,
        "grasp_index": int(record["grasp_index"]),
        "metrics": metrics,
    }


def _evaluation_config(path: Path | None) -> MeshStaticEvaluationConfig:
    if path is None:
        return MeshStaticEvaluationConfig()
    overrides = _read_json(path)
    valid = {field.name for field in fields(MeshStaticEvaluationConfig)}
    unknown = sorted(set(overrides).difference(valid))
    if unknown:
        raise ValueError(f"unknown evaluation config fields: {unknown}")
    return MeshStaticEvaluationConfig(**{**asdict(MeshStaticEvaluationConfig()), **overrides})


def _sweep_records(sweep_dir: Path) -> list[tuple[str, Path]]:
    records = []
    for trial_dir in sorted((sweep_dir / "trials").iterdir()):
        if not trial_dir.is_dir():
            continue
        for path in sorted((trial_dir / "samples").glob("*/metadata.json")):
            records.append((trial_dir.name, path))
    if not records:
        raise FileNotFoundError(f"no sweep sample metadata found under {sweep_dir}")
    return records


def _summarize_trial(
    trial_id: str,
    records: list[dict[str, Any]],
    trial_config: dict[str, Any],
) -> dict[str, Any]:
    valid_records = [record for record in records if "error" not in record]
    costs = [float(record["metrics"]["static_cost"]) for record in valid_records]
    static_valid = [bool(record["metrics"]["static_valid"]) for record in valid_records]
    penalty_names = (
        "contact_distance",
        "force_closure",
        "object_penetration",
        "self_penetration",
        "joint_limits",
    )
    penalties = {
        name: _distribution(
            [record["metrics"]["penalties"][name] for record in valid_records]
        )
        for name in penalty_names
    }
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
    raw = {
        name: _distribution(
            [record["metrics"]["raw"][name] for record in valid_records]
        )
        for name in raw_names
    }
    validity_names = (
        "contact_feasible",
        "force_closure",
        "object_penetration",
        "self_penetration",
        "joint_limits",
    )
    validity_rates = {
        name: float(
            np.mean(
                [record["metrics"]["validity"][name] for record in valid_records]
            )
        )
        if valid_records
        else 0.0
        for name in validity_names
    }
    return {
        "trial_id": trial_id,
        "mode": trial_config["mode"],
        "config": trial_config,
        "samples": len(records),
        "errors": len(records) - len(valid_records),
        "static_valid_rate": float(np.mean(static_valid)) if static_valid else 0.0,
        "static_cost": _distribution(costs),
        "raw": raw,
        "penalties": penalties,
        "validity_rates": validity_rates,
    }


def _distribution(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
    }


def _mean_or_infinity(distribution: dict[str, float | None]) -> float:
    value = distribution["mean"]
    return float(value) if value is not None else float("inf")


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
