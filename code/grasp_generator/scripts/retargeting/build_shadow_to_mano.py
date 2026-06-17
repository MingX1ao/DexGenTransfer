from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grasp_generator.datasets.torch_dataset import DexGraspNetGraspDataset
from grasp_generator.retargeting.shadow_to_mano import (
    ShadowHandToManoRetargeter,
    ShadowToManoRetargetConfig,
)
from grasp_generator.datasets.dexgraspnet import write_json


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Shadow Hand -> MANO retargeted dataset.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--mano-root",
        type=Path,
        default=Path("data/HandsAndObejects/mano"),
    )
    parser.add_argument(
        "--dexgraspnet-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet"),
    )
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    build_dataset(args)


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"output root exists; pass --overwrite: {output_root}")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    dataset = DexGraspNetGraspDataset(input_root)
    if args.max_samples is not None:
        sample_count = min(len(dataset), args.max_samples)
    else:
        sample_count = len(dataset)

    retargeter = ShadowHandToManoRetargeter(
        ShadowToManoRetargetConfig(
            mano_root=args.mano_root,
            mano_side=args.mano_side,
            dexgraspnet_root=args.dexgraspnet_root,
        )
    )

    manifest_path = output_root / "manifest.jsonl"
    results: list[dict[str, object]] = []
    iterator = range(sample_count)
    if not args.no_progress:
        iterator = tqdm(iterator, desc="samples", unit="sample")
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for index in iterator:
            sample = dataset[index]
            result = retargeter.retarget_sample(sample)
            sample_rel_path = Path("samples") / sample["object_code"] / f"grasp_{sample['grasp_index']:06d}.npz"
            out_sample_path = output_root / sample_rel_path
            out_sample_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                out_sample_path,
                mano_root_translation=result.mano_root_translation,
                mano_refined_root_translation=result.mano_refined_root_translation,
                mano_root_rotation_6d=result.mano_root_rotation_6d,
                mano_init_joint_vector=result.mano_init_joint_vector,
                mano_global_orient=result.mano_global_orient,
                mano_hand_pose=result.mano_hand_pose,
                mano_pose=result.mano_pose,
                mano_betas=result.mano_betas,
                mano_refined_global_orient=result.mano_refined_global_orient,
                mano_refined_hand_pose=result.mano_refined_hand_pose,
                mano_refined_pose=result.mano_refined_pose,
                mano_refined_betas=result.mano_refined_betas,
                source_sample_path=sample["sample_path"],
                source_object_code=sample["object_code"],
                source_grasp_index=np.asarray(sample["grasp_index"], dtype=np.int64),
                force_closure_error=np.asarray(json.dumps(result.force_closure_error), dtype=object),
                fit_error=np.asarray(json.dumps(result.fit_error), dtype=object),
            )
            row = {
                "sample_path": sample_rel_path.as_posix(),
                "source_sample_path": sample["sample_path"],
                "source_object_code": sample["object_code"],
                "source_grasp_index": int(sample["grasp_index"]),
                "mano_side": args.mano_side,
                "mano_root": args.mano_root.resolve().as_posix(),
                "mano_init_joint_vector_dim": int(result.mano_init_joint_vector.shape[0]),
                "mano_root_translation_dim": int(result.mano_root_translation.shape[0]),
                "mano_refined_root_translation_dim": int(result.mano_refined_root_translation.shape[0]),
                "mano_global_orient_dim": int(result.mano_global_orient.shape[0]),
                "mano_hand_pose_dim": int(result.mano_hand_pose.shape[0]),
                "mano_pose_dim": int(result.mano_pose.shape[0]),
                "mano_betas_dim": int(result.mano_betas.shape[0]),
                "mano_refined_global_orient_dim": int(result.mano_refined_global_orient.shape[0]),
                "mano_refined_hand_pose_dim": int(result.mano_refined_hand_pose.shape[0]),
                "mano_refined_pose_dim": int(result.mano_refined_pose.shape[0]),
                "mano_refined_betas_dim": int(result.mano_refined_betas.shape[0]),
                "force_closure_error": result.force_closure_error,
                "fit_error": result.fit_error,
                "mano_mapping": result.mano_mapping,
            }
            manifest.write(json.dumps(row, sort_keys=True) + "\n")
            results.append(row)

    metadata = {
        "dataset_format": "grasp_generator_shadow_to_mano_v1",
        "input_root": input_root.as_posix(),
        "output_root": output_root.as_posix(),
        "mano_root": args.mano_root.resolve().as_posix(),
        "mano_side": args.mano_side,
        "num_samples": len(results),
        "mano_init_joint_vector_dim": 16,
        "mano_root_translation_dim": 3,
        "mano_refined_root_translation_dim": 3,
        "mano_global_orient_dim": 3,
        "mano_hand_pose_dim": 45,
        "mano_pose_dim": 48,
        "mano_betas_dim": 10,
        "mano_refined_global_orient_dim": 3,
        "mano_refined_hand_pose_dim": 45,
        "mano_refined_pose_dim": 48,
        "mano_refined_betas_dim": 10,
    }
    write_json(output_root / "dataset.json", metadata)
    return metadata


if __name__ == "__main__":
    main()
