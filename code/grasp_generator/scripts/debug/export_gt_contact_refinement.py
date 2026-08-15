from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import itertools
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from anygrasp_sapien.refinement.semantic_contact_refiner import (
    SemanticContactRefinementConfig,
    SemanticContactRefiner,
)
from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_colored_point_cloud_ply,
    write_point_cloud_ply,
)
from grasp_generator.datasets.robodex_world_rollout_dataset import (
    RoboDexWorldRolloutDataset,
    is_robodex_world_rollout_dataset,
)
from grasp_generator.mano_data_generation.force_closure import (
    RobotForceClosureRefineConfig,
    RobotForceClosureRefiner,
)
from grasp_generator.retargeting import (
    RobotHandPrediction,
    create_robot_hand_debug_exporter,
    supported_robot_hand_debug_types,
)
from grasp_generator.retargeting.mano_model import (
    ManoModel,
    ManoModelConfig,
    mano_contract_from_dataset_metadata,
)
from grasp_generator.scripts.debug.sample_selection import (
    dataset_row_indices,
    read_metadata_rows,
    select_object_grasps,
)


MODES = (
    "retarget_only",
    "semantic_contact",
    "force_closure",
    "semantic_then_force_closure",
    "force_closure_then_semantic",
)
GT_MANO_COLOR = (80, 170, 255)
OBJECT_COLOR = (180, 180, 180)
RETARGETED_HAND_COLOR = (230, 90, 45)
REFINED_HAND_COLOR = (170, 70, 230)
FINGER_COLORS = np.asarray(
    (
        OBJECT_COLOR,
        (235, 85, 85),
        (70, 150, 235),
        (70, 185, 105),
        (235, 175, 55),
        (170, 95, 220),
    ),
    dtype=np.uint8,
)


@dataclass(frozen=True)
class SweepTrial:
    trial_id: str
    mode: str
    semantic_config: SemanticContactRefinementConfig
    force_closure_config: RobotForceClosureRefineConfig

    def contract(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "mode": self.mode,
            "semantic": asdict(self.semantic_config),
            "force_closure": asdict(self.force_closure_config),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep semantic-contact and force-closure refinement on GT grasps."
    )
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--sweep-config", type=Path, required=True)
    parser.add_argument(
        "--mano-asset-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--sample-index", type=int, action="append", default=None)
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--grasps-per-object", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--hand-type",
        choices=supported_robot_hand_debug_types(),
        default="sharpa",
    )
    parser.add_argument("--optimization-device", default="cpu")
    parser.add_argument("--retarget-landmark-fit-steps", type=int, default=75)
    parser.add_argument("--max-trials", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    export_gt_contact_refinement(build_arg_parser().parse_args())


def export_gt_contact_refinement(args: argparse.Namespace) -> dict[str, Any]:
    if not is_robodex_world_rollout_dataset(args.packed_root):
        raise ValueError("semantic contact refinement requires a RoboDex world dataset")
    if args.overwrite and args.skip_existing:
        raise ValueError("--overwrite and --skip-existing are mutually exclusive")
    if args.max_trials < 0:
        raise ValueError("--max-trials must be non-negative")
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    sweep = _read_sweep_config(args.sweep_config)
    trials = _build_trials(sweep, device=str(args.optimization_device))
    if args.max_trials:
        trials = trials[: int(args.max_trials)]
    output_dir = args.output_dir.resolve()
    output_existed = output_dir.exists()
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    elif output_dir.exists() and not args.skip_existing and not args.dry_run:
        raise FileExistsError(
            f"output dir exists; pass --overwrite or --skip-existing: {output_dir}"
        )

    manifest = {
        "packed_root": args.packed_root.resolve().as_posix(),
        "sweep_config": args.sweep_config.resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "split": args.split,
        "view": "fused",
        "hand_type": args.hand_type,
        "retarget_landmark_fit_steps": int(args.retarget_landmark_fit_steps),
        "seed": int(args.seed),
        "trials": [trial.contract() for trial in trials],
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "sweep_manifest.json"
    if args.skip_existing and output_existed:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing sweep contract: {manifest_path}")
        if _read_json(manifest_path) != manifest:
            raise ValueError(f"sweep contract changed: {manifest_path}")
    else:
        _write_json(manifest_path, manifest)
    dataset = RoboDexWorldRolloutDataset(
        args.packed_root,
        view="fused",
        split=None if args.split == "all" else args.split,
        include_metadata=True,
        include_debug_fields=True,
        include_contact_fields=True,
    )
    selected = _selected_indices(dataset, args)
    mano_flat_hand_mean = bool(
        mano_contract_from_dataset_metadata(dataset.metadata)["flat_hand_mean"]
    )
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_asset_root.resolve(),
            mano_side=args.mano_side,
            flat_hand_mean=mano_flat_hand_mean,
        )
    )
    hand_exporter = create_robot_hand_debug_exporter(
        hand_type=args.hand_type,
        mano_root=args.mano_asset_root.resolve(),
        mano_side=args.mano_side,
        device=args.optimization_device,
        landmark_fit_steps=int(args.retarget_landmark_fit_steps),
        flat_hand_mean=mano_flat_hand_mean,
    )
    if hand_exporter is None:
        raise RuntimeError("a robot hand type is required")
    semantic_runtimes = {
        config: SemanticContactRefiner(
            robot_spec=hand_exporter.robot_spec,
            config=config,
        )
        for config in {trial.semantic_config for trial in trials}
    }
    force_closure_runtimes = {
        config: RobotForceClosureRefiner(
            robot_spec=hand_exporter.robot_spec,
            config=config,
        )
        for config in {trial.force_closure_config for trial in trials}
    }
    records_by_trial: dict[str, list[dict[str, Any]]] = {
        trial.trial_id: [] for trial in trials
    }
    iterator = tqdm(
        selected,
        desc="GT contact refinement sweep",
        unit="sample",
        disable=args.no_progress,
    )
    for sample_index in iterator:
        prepared = _prepare_sample(
            sample=dataset[sample_index],
            sample_index=sample_index,
            mano_model=mano_model,
            hand_exporter=hand_exporter,
            output_dir=output_dir / "shared",
        )
        for trial in trials:
            sample_dir = (
                output_dir
                / "trials"
                / trial.trial_id
                / "samples"
                / prepared["sample_name"]
            )
            metadata_path = sample_dir / "metadata.json"
            if args.skip_existing and metadata_path.is_file():
                existing = _read_json(metadata_path)
                if "error" not in existing:
                    records_by_trial[trial.trial_id].append(existing)
                    continue
            try:
                record = _run_trial(
                    trial=trial,
                    prepared=prepared,
                    semantic_refiner=semantic_runtimes[trial.semantic_config],
                    force_closure_refiner=force_closure_runtimes[
                        trial.force_closure_config
                    ],
                    hand_exporter=hand_exporter,
                    output_dir=sample_dir,
                )
            except Exception as error:
                if not args.continue_on_error:
                    raise
                record = {
                    "sample_index": int(sample_index),
                    "sample_name": prepared["sample_name"],
                    "trial_id": trial.trial_id,
                    "mode": trial.mode,
                    "error": f"{type(error).__name__}: {error}",
                }
                sample_dir.mkdir(parents=True, exist_ok=True)
                _write_json(metadata_path, record)
            records_by_trial[trial.trial_id].append(record)

    summaries = []
    for trial in trials:
        trial_dir = output_dir / "trials" / trial.trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)
        _write_json(trial_dir / "trial_config.json", trial.contract())
        summary = _summarize_trial(trial, records_by_trial[trial.trial_id])
        _write_json(trial_dir / "summary.json", summary)
        summaries.append(summary)
    summaries.sort(key=_summary_rank)
    report = {"trials": summaries, "recommendation": summaries[0] if summaries else None}
    _write_json(output_dir / "summary.json", report)
    return report


def _read_sweep_config(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    allowed = {"modes", "fixed", "grid", "configs"}
    unknown = sorted(set(payload).difference(allowed))
    if unknown:
        raise ValueError(f"unknown sweep config fields: {unknown}")
    modes = payload.get("modes")
    if not isinstance(modes, list) or not modes:
        raise ValueError("sweep config requires a non-empty modes list")
    invalid_modes = sorted(set(modes).difference(MODES))
    if invalid_modes:
        raise ValueError(f"unsupported refinement modes: {invalid_modes}")
    fixed = payload.get("fixed", {})
    grid = payload.get("grid", {})
    configs = payload.get("configs")
    if not isinstance(fixed, dict) or not isinstance(grid, dict):
        raise ValueError("fixed and grid must be JSON objects")
    if any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("every grid value must be a non-empty list")
    if configs is not None:
        if not isinstance(configs, list) or not configs:
            raise ValueError("configs must be a non-empty list")
        if any(not isinstance(config, dict) for config in configs):
            raise ValueError("every configs entry must be an object")
        if grid:
            raise ValueError("configs and grid are mutually exclusive")
    if configs is None and not grid:
        raise ValueError("sweep config requires grid or configs")
    return {"modes": modes, "fixed": fixed, "grid": grid, "configs": configs}


def _build_trials(sweep: dict[str, Any], *, device: str) -> list[SweepTrial]:
    semantic_defaults = asdict(SemanticContactRefinementConfig(device=device))
    force_defaults = asdict(RobotForceClosureRefineConfig(device=device))
    if sweep.get("configs") is not None:
        combinations = ((config,) for config in sweep["configs"])
        keys = None
    else:
        keys = list(sweep["grid"])
        combinations = (
            dict(zip(keys, values))
            for values in itertools.product(*(sweep["grid"][key] for key in keys))
        )
    trials = []
    for combination in combinations:
        if keys is None:
            grid_overrides = combination[0]
        else:
            grid_overrides = combination
        overrides = {**sweep["fixed"], **grid_overrides}
        semantic = dict(semantic_defaults)
        force_closure = dict(force_defaults)
        _apply_overrides(overrides, semantic, force_closure)
        for mode in sweep["modes"]:
            contract = {
                "mode": mode,
                "semantic": semantic,
                "force_closure": force_closure,
            }
            digest = hashlib.sha1(
                json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()[:12]
            trials.append(
                SweepTrial(
                    trial_id=f"{mode}__{digest}",
                    mode=mode,
                    semantic_config=SemanticContactRefinementConfig(**semantic),
                    force_closure_config=RobotForceClosureRefineConfig(**force_closure),
                )
            )
    trial_ids = [trial.trial_id for trial in trials]
    if len(trial_ids) != len(set(trial_ids)):
        raise ValueError("sweep config produces duplicate trials")
    return trials


def _apply_overrides(
    overrides: dict[str, Any],
    semantic: dict[str, Any],
    force_closure: dict[str, Any],
) -> None:
    valid = {
        **{
            f"semantic.{field.name}": (semantic, field.name)
            for field in fields(SemanticContactRefinementConfig)
        },
        **{
            f"force_closure.{field.name}": (force_closure, field.name)
            for field in fields(RobotForceClosureRefineConfig)
        },
    }
    unknown = sorted(set(overrides).difference(valid))
    if unknown:
        raise ValueError(f"unknown sweep parameters: {unknown}")
    for key, value in overrides.items():
        target, field_name = valid[key]
        target[field_name] = value


def _selected_indices(dataset: Any, args: argparse.Namespace) -> list[int]:
    if args.sample_index:
        selected = [int(index) for index in args.sample_index]
        invalid = [index for index in selected if index < 0 or index >= len(dataset)]
        if invalid:
            raise IndexError(f"sample indices out of range: {invalid}")
        return selected
    return select_object_grasps(
        read_metadata_rows(args.packed_root / "metadata.jsonl"),
        dataset_row_indices(dataset),
        num_objects=int(args.num_objects),
        grasps_per_object=int(args.grasps_per_object),
        seed=int(args.seed),
    )


def _prepare_sample(
    *,
    sample: dict[str, Any],
    sample_index: int,
    mano_model: ManoModel,
    hand_exporter: Any,
    output_dir: Path,
) -> dict[str, Any]:
    contact_points = _sample_numpy(sample, "gt_object_partial_points_world")
    sdf_points = _sample_numpy(sample, "full_points_world")
    contact_scores = _sample_numpy(sample, "contact_target_finger")
    contact_binary = _sample_numpy(sample, "contact_binary_finger")
    contact_labels = _sample_numpy(sample, "contact_finger")
    expected = contact_points.shape[0]
    if any(
        np.asarray(values).reshape(-1).shape[0] != expected
        for values in (contact_scores, contact_binary, contact_labels)
    ):
        raise ValueError("finger contact fields must align with GT object points")

    global_orient = _sample_numpy(sample, "mano_orient_world")
    hand_pose = _sample_numpy(sample, "hand_pose_raw")
    betas = _sample_numpy(sample, "mano_betas")
    wrist_translation = _sample_numpy(sample, "wrist_translation_world")
    zero_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=np.zeros(3, dtype=np.float32),
    )
    mano_translation = (
        wrist_translation - np.asarray(zero_output["joints"][0, 0], dtype=np.float32)
    ).astype(np.float32)
    mano_output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=mano_translation,
    )
    retargeted = hand_exporter.retarget_prediction(
        prediction=RobotHandPrediction(
            global_orient=global_orient,
            hand_pose=hand_pose,
            betas=betas,
            transl=mano_translation,
            color=RETARGETED_HAND_COLOR,
        ),
        gripper_t_object=np.eye(4, dtype=np.float32),
    )
    sample_name = _sample_dir_name(sample_index, sample)
    sample_dir = output_dir / sample_name
    sample_dir.mkdir(parents=True, exist_ok=True)
    gt_mano_path = sample_dir / "gt_mano_world.ply"
    object_path = sample_dir / "object_points_world.ply"
    contact_path = sample_dir / "finger_contacts_world.ply"
    retargeted_path = sample_dir / "retargeted_robot_hand_world.ply"
    write_colored_mesh_ply(
        gt_mano_path,
        mano_output["vertices"][0],
        mano_model.faces,
        _solid_colors(mano_output["vertices"].shape[1], GT_MANO_COLOR),
    )
    write_point_cloud_ply(object_path, sdf_points, rgb=OBJECT_COLOR)
    write_colored_point_cloud_ply(
        contact_path,
        contact_points,
        FINGER_COLORS[np.asarray(contact_labels, dtype=np.int64).reshape(-1)],
    )
    _write_robot_hand_ply(
        hand_exporter,
        retargeted_path,
        retargeted.robot_joint_names,
        retargeted.robot_joints,
        retargeted.robot_trans,
        retargeted.robot_global_orient,
        RETARGETED_HAND_COLOR,
    )
    return {
        "sample": sample,
        "sample_index": int(sample_index),
        "sample_name": sample_name,
        "contact_points": contact_points,
        "sdf_points": sdf_points,
        "contact_scores": contact_scores,
        "contact_binary": contact_binary,
        "contact_labels": contact_labels,
        "retargeted": retargeted,
        "shared_files": {
            "gt_mano": gt_mano_path.as_posix(),
            "object_points": object_path.as_posix(),
            "finger_contacts": contact_path.as_posix(),
            "retargeted_robot_hand": retargeted_path.as_posix(),
        },
    }


def _run_trial(
    *,
    trial: SweepTrial,
    prepared: dict[str, Any],
    semantic_refiner: SemanticContactRefiner,
    force_closure_refiner: RobotForceClosureRefiner,
    hand_exporter: Any,
    output_dir: Path,
) -> dict[str, Any]:
    retargeted = prepared["retargeted"]
    pose = {
        "trans": retargeted.robot_trans,
        "global_orient": retargeted.robot_global_orient,
        "joints": retargeted.robot_joints,
    }
    stage_order = {
        "retarget_only": (),
        "semantic_contact": ("semantic_contact",),
        "force_closure": ("force_closure",),
        "semantic_then_force_closure": ("semantic_contact", "force_closure"),
        "force_closure_then_semantic": ("force_closure", "semantic_contact"),
    }[trial.mode]
    output_dir.mkdir(parents=True, exist_ok=True)
    stages = []
    ply_files = dict(prepared["shared_files"])
    for stage_index, stage in enumerate(stage_order, start=1):
        with torch.enable_grad():
            if stage == "semantic_contact":
                result = semantic_refiner.refine(
                    object_points=prepared["contact_points"],
                    contact_scores=prepared["contact_scores"],
                    contact_binary=prepared["contact_binary"],
                    contact_finger_labels=prepared["contact_labels"],
                    sdf_object_points=prepared["sdf_points"],
                    seed_trans=pose["trans"],
                    seed_global_orient=pose["global_orient"],
                    seed_joints=pose["joints"],
                )
            else:
                result = force_closure_refiner.refine(
                    object_points=prepared["contact_points"],
                    seed_trans=pose["trans"],
                    seed_global_orient=pose["global_orient"],
                    seed_joints=pose["joints"],
                )
        pose = {
            "trans": result.robot_trans,
            "global_orient": result.robot_global_orient,
            "joints": result.robot_joints,
        }
        name = f"stage_{stage_index}_{stage}"
        hand_path = output_dir / f"{name}_robot_hand_world.ply"
        _write_robot_hand_ply(
            hand_exporter,
            hand_path,
            retargeted.robot_joint_names,
            pose["joints"],
            pose["trans"],
            pose["global_orient"],
            REFINED_HAND_COLOR,
        )
        ply_files[name] = hand_path.as_posix()
        stages.append(
            {"name": stage, "history": result.history, "metadata": result.metadata}
        )
    final_metrics = semantic_refiner.evaluate(
        object_points=prepared["contact_points"],
        contact_scores=prepared["contact_scores"],
        contact_binary=prepared["contact_binary"],
        contact_finger_labels=prepared["contact_labels"],
        sdf_object_points=prepared["sdf_points"],
        robot_trans=pose["trans"],
        robot_global_orient=pose["global_orient"],
        robot_joints=pose["joints"],
    )
    final_metrics["force_closure"] = force_closure_refiner.evaluate(
        object_points=prepared["contact_points"],
        robot_trans=pose["trans"],
        robot_global_orient=pose["global_orient"],
        robot_joints=pose["joints"],
    )
    final_metrics["seed_displacement"] = {
        "translation_m": float(
            np.linalg.norm(pose["trans"] - retargeted.robot_trans)
        ),
        "rotvec_rad": float(
            np.linalg.norm(pose["global_orient"] - retargeted.robot_global_orient)
        ),
        "joint_rms_rad": float(
            np.sqrt(np.mean(np.square(pose["joints"] - retargeted.robot_joints)))
        ),
    }
    sample = prepared["sample"]
    record = {
        "sample_index": prepared["sample_index"],
        "sample_name": prepared["sample_name"],
        "dataset_index": int(sample["dataset_index"]),
        "split": str(sample["split"]),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "trial_id": trial.trial_id,
        "mode": trial.mode,
        "ply_files": ply_files,
        "retarget_fit_error": dict(retargeted.fit_error),
        "robot_joint_names": list(retargeted.robot_joint_names),
        "final_robot_pose": {key: value.tolist() for key, value in pose.items()},
        "final_metrics": final_metrics,
        "stages": stages,
    }
    _write_json(output_dir / "metadata.json", record)
    return record


def _summarize_trial(
    trial: SweepTrial, records: list[dict[str, Any]]
) -> dict[str, Any]:
    errors = [record for record in records if "error" in record]
    metrics: dict[str, list[float]] = {}
    admitted = []
    for record in records:
        final_metrics = record.get("final_metrics")
        if final_metrics is not None:
            semantic = final_metrics["semantic"]
            _append_metric(
                metrics, "semantic_mean_distance_m", semantic["mean_distance_m"]
            )
            _append_metric(metrics, "semantic_recall", semantic["recall"])
            _append_metric(
                metrics, "semantic_match_rate", semantic["semantic_match_rate"]
            )
            _append_metric(
                metrics,
                "max_penetration_depth_m",
                final_metrics["penetration"]["max_penetration_depth_m"],
            )
            static = final_metrics["force_closure"]
            _append_metric(metrics, "qfc_margin", static["qfc_margin"])
            admitted.append(bool(static["admitted_static"]))
            for key, value in final_metrics["seed_displacement"].items():
                _append_metric(metrics, key, value)
    return {
        "trial_id": trial.trial_id,
        "mode": trial.mode,
        "config": trial.contract(),
        "samples": len(records),
        "errors": len(errors),
        "metrics": {key: _distribution(values) for key, values in metrics.items()},
        "force_closure_success_rate": (
            float(np.mean(admitted)) if admitted else None
        ),
    }


def _summary_rank(summary: dict[str, Any]) -> tuple[float, ...]:
    metrics = summary["metrics"]
    return (
        float(summary["errors"]),
        metrics.get("max_penetration_depth_m", {}).get("mean", float("inf")),
        metrics.get("semantic_mean_distance_m", {}).get("mean", float("inf")),
        -metrics.get("semantic_recall", {}).get("mean", 0.0),
        -float(summary["force_closure_success_rate"] or 0.0),
        -metrics.get("qfc_margin", {}).get("mean", float("-inf")),
    )


def _append_metric(metrics: dict[str, list[float]], key: str, value: Any) -> None:
    metrics.setdefault(key, []).append(float(value))


def _distribution(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
    }


def _write_robot_hand_ply(
    hand_exporter: Any,
    path: Path,
    joint_names: list[str],
    joints: np.ndarray,
    trans: np.ndarray,
    global_orient: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    vertices, faces = hand_exporter.mesh_exporter.mesh_for_pose(
        joint_names=joint_names,
        joints=joints,
        trans=trans,
        global_orient=global_orient,
    )
    write_colored_mesh_ply(
        path,
        vertices,
        faces,
        _solid_colors(vertices.shape[0], color),
    )


def _sample_numpy(sample: dict[str, Any], key: str) -> np.ndarray:
    value = sample.get(key)
    if value is None:
        raise KeyError(f"sample does not provide required field: {key}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _sample_dir_name(sample_index: int, sample: dict[str, Any]) -> str:
    return (
        f"sample_{sample_index:06d}_{sample['object_code']}_"
        f"grasp_{int(sample['grasp_index']):06d}"
    )


def _solid_colors(count: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.repeat(np.asarray(color, dtype=np.uint8)[None, :], count, axis=0)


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
