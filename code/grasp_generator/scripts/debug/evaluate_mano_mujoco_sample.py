from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from grasp_generator.datasets.ply import (
    write_colored_mesh_ply,
    write_point_cloud_ply,
)
from grasp_generator.datasets.torch_dataset import DexGraspNetGraspDataset
from grasp_generator.retargeting.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.retargeting.mano_model import ManoFitResult, ManoModel, ManoModelConfig
from grasp_generator.simulation.mano_mujoco import (
    ManoMujocoEvalConfig,
    ManoMujocoEvaluator,
)


OBJECT_COLOR = (180, 180, 180)
MANO_RETARGETED_COLOR = (120, 180, 255)
MANO_REFINED_COLOR = (120, 230, 160)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate one retargeted MANO grasp with MuJoCo diagnostics."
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
    parser.add_argument("--proxy-radius-m", type=float, default=0.008)
    parser.add_argument("--contact-threshold-m", type=float, default=0.012)
    parser.add_argument("--penetration-threshold-m", type=float, default=0.003)
    parser.add_argument("--max-displacement-m", type=float, default=0.03)
    parser.add_argument("--sim-steps", type=int, default=120)
    parser.add_argument("--force-closure-steps", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    evaluate_sample(args)


def evaluate_sample(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output dir exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    dataset = DexGraspNetGraspDataset(args.dataset_root)
    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"--sample-index {args.sample_index} out of range for {len(dataset)}")
    sample = dataset[args.sample_index]
    sample_np = _tensor_sample_to_numpy(sample)

    retargeter = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=args.mano_root.resolve(),
            mano_side=args.mano_side,
            dexgraspnet_root=args.dexgraspnet_root.resolve(),
            force_closure_steps=int(args.force_closure_steps),
        )
    )
    retargeted = retargeter.retarget_sample(sample_np)
    mano_model = ManoModel(
        ManoModelConfig(
            mano_root=args.mano_root.resolve(),
            mano_side=args.mano_side,
        )
    )
    evaluator = ManoMujocoEvaluator(
        ManoMujocoEvalConfig(
            dexgraspnet_root=args.dexgraspnet_root.resolve(),
            proxy_radius_m=float(args.proxy_radius_m),
            contact_threshold_m=float(args.contact_threshold_m),
            penetration_threshold_m=float(args.penetration_threshold_m),
            max_displacement_m=float(args.max_displacement_m),
            sim_steps=int(args.sim_steps),
        ),
        mano_model=mano_model,
    )
    mano_retargeted = ManoFitResult(
        global_orient=retargeted.mano_global_orient,
        hand_pose=retargeted.mano_hand_pose,
        betas=retargeted.mano_betas,
        transl=retargeted.mano_root_translation,
        vertices=np.zeros((0, 3), dtype=np.float32),
        joints=np.zeros((0, 3), dtype=np.float32),
        loss=float(retargeted.fit_error["fit_loss"]),
        residual_rms=float(retargeted.fit_error["residual_rms"]),
        metadata=retargeted.fit_error,
    )
    mano_refined = ManoFitResult(
        global_orient=retargeted.mano_refined_global_orient,
        hand_pose=retargeted.mano_refined_hand_pose,
        betas=retargeted.mano_refined_betas,
        transl=retargeted.mano_refined_root_translation,
        vertices=np.zeros((0, 3), dtype=np.float32),
        joints=np.zeros((0, 3), dtype=np.float32),
        loss=float(retargeted.force_closure_error["refined_loss"]),
        residual_rms=float(retargeted.force_closure_error["refined_residual_rms"]),
        metadata=retargeted.force_closure_error,
    )
    retargeted_eval = evaluator.evaluate(
        mano=mano_retargeted,
        object_code=str(sample["object_code"]),
        object_scale=float(sample_np["scale"]),
        partial_points_object=sample_np["partial_points_object"],
    )
    refined_eval = evaluator.evaluate(
        mano=mano_refined,
        object_code=str(sample["object_code"]),
        object_scale=float(sample_np["scale"]),
        partial_points_object=sample_np["partial_points_object"],
    )
    selected_name, selected_mano, selected_eval = _select_refined_candidate(
        retargeted=(mano_retargeted, retargeted_eval),
        force_closure=(mano_refined, refined_eval),
    )

    object_ply = output_dir / "object_point_cloud.ply"
    mano_retargeted_ply = output_dir / "mano_retargeted_mesh.ply"
    mano_refined_ply = output_dir / "mano_refined_mesh.ply"
    metrics_path = output_dir / "metrics.json"

    write_point_cloud_ply(object_ply, refined_eval.object_points, OBJECT_COLOR)
    _write_mano_mesh(
        mano_retargeted_ply,
        mano_model=mano_model,
        global_orient=retargeted.mano_global_orient,
        hand_pose=retargeted.mano_hand_pose,
        betas=retargeted.mano_betas,
        transl=retargeted.mano_root_translation,
        color=MANO_RETARGETED_COLOR,
    )
    _write_mano_mesh(
        mano_refined_ply,
        mano_model=mano_model,
        global_orient=selected_mano.global_orient,
        hand_pose=selected_mano.hand_pose,
        betas=selected_mano.betas,
        transl=selected_mano.transl,
        color=MANO_REFINED_COLOR,
    )
    payload = {
        "dataset_root": args.dataset_root.resolve().as_posix(),
        "sample_index": int(args.sample_index),
        "sample_path": str(sample["sample_path"]),
        "object_code": str(sample["object_code"]),
        "grasp_index": int(sample["grasp_index"]),
        "metrics": _json_safe(selected_eval.metrics),
        "retargeted_metrics": _json_safe(retargeted_eval.metrics),
        "force_closure_candidate_metrics": _json_safe(refined_eval.metrics),
        "refined_metrics": _json_safe(selected_eval.metrics),
        "selected_refined_source": selected_name,
        "rolled_back_to_retargeted": bool(selected_name == "retargeted"),
        "fit_error": _json_safe(retargeted.fit_error),
        "force_closure_error": _json_safe(retargeted.force_closure_error),
        "force_closure_steps": int(args.force_closure_steps),
        "object_point_cloud_ply": object_ply.as_posix(),
        "mano_retargeted_mesh_ply": mano_retargeted_ply.as_posix(),
        "mano_refined_mesh_ply": mano_refined_ply.as_posix(),
    }
    _write_json(metrics_path, payload)
    return payload


def _select_refined_candidate(
    *,
    retargeted: tuple[ManoFitResult, Any],
    force_closure: tuple[ManoFitResult, Any],
) -> tuple[str, ManoFitResult, Any]:
    retargeted_mano, retargeted_eval = retargeted
    force_closure_mano, force_closure_eval = force_closure
    retargeted_metrics = retargeted_eval.metrics
    force_closure_metrics = force_closure_eval.metrics
    if bool(force_closure_metrics["accepted"]) and not bool(retargeted_metrics["accepted"]):
        return "force_closure", force_closure_mano, force_closure_eval
    if bool(force_closure_metrics["accepted"]) and bool(retargeted_metrics["accepted"]):
        if _simulation_score(force_closure_metrics) <= _simulation_score(retargeted_metrics):
            return "force_closure", force_closure_mano, force_closure_eval
    return "retargeted", retargeted_mano, retargeted_eval


def _simulation_score(metrics: dict[str, Any]) -> float:
    penetration = float(metrics["max_penetration_m"])
    displacement = float(metrics["object_displacement_m"])
    contact_count = float(metrics["contact_count"])
    contacts_bonus = min(contact_count, 10.0) * 1e-4
    return 10.0 * penetration + displacement - contacts_bonus


def _write_mano_mesh(
    path: Path,
    *,
    mano_model: ManoModel,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    output = mano_model.forward(
        global_orient=global_orient,
        hand_pose=hand_pose,
        betas=betas,
        transl=transl,
    )
    vertices = output["vertices"][0].astype(np.float32)
    faces = mano_model.faces
    colors = np.repeat(np.asarray(color, dtype=np.uint8)[None, :], vertices.shape[0], axis=0)
    write_colored_mesh_ply(path, vertices, faces, colors)


def _tensor_sample_to_numpy(sample: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in sample.items():
        if hasattr(value, "detach"):
            output[key] = value.detach().cpu().numpy()
        else:
            output[key] = value
    return output


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _validate_args(args: argparse.Namespace) -> None:
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"--dataset-root does not exist: {args.dataset_root}")
    if not args.dexgraspnet_root.is_dir():
        raise FileNotFoundError(f"--dexgraspnet-root does not exist: {args.dexgraspnet_root}")
    if not args.mano_root.is_dir():
        raise FileNotFoundError(f"--mano-root does not exist: {args.mano_root}")
    if args.proxy_radius_m <= 0.0:
        raise ValueError("--proxy-radius-m must be positive")
    if args.contact_threshold_m < 0.0:
        raise ValueError("--contact-threshold-m must be non-negative")
    if args.penetration_threshold_m < 0.0:
        raise ValueError("--penetration-threshold-m must be non-negative")
    if args.max_displacement_m < 0.0:
        raise ValueError("--max-displacement-m must be non-negative")
    if args.sim_steps < 0:
        raise ValueError("--sim-steps must be non-negative")
    if args.force_closure_steps < 0:
        raise ValueError("--force-closure-steps must be non-negative")


if __name__ == "__main__":
    main()
