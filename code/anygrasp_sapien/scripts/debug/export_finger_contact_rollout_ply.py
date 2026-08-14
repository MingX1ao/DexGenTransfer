"""Smoke-test and visualize incremental finger contact labels in RoboDex rollouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig

FINGER_COLORS = np.asarray(
    [[80, 80, 80], [235, 80, 70], [245, 180, 45], [65, 190, 95], [55, 150, 235], [170, 80, 210]],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--row-index", type=int, default=0)
    p.add_argument("--view", choices=("top", "side", "fused"), default="fused")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = args.rollout_root.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = smoke_test(root)
    shard = root / "shards" / f"shard_{args.shard_id:03d}" / "arrays"
    required = [
        f"object_partial_points_{args.view}_world.npy",
        f"contact_target_finger_{args.view}.npy", f"contact_distance_finger_m_{args.view}.npy",
        f"contact_binary_finger_{args.view}.npy", f"contact_finger_{args.view}.npy",
    ]
    missing = [name for name in required if not (shard / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing incremental contact arrays: {missing}")
    arrays = {name[:-4]: np.load(shard / name, mmap_mode="r") for name in required}
    mano_arrays = {
        name: np.load(shard / f"{name}.npy", mmap_mode="r")
        for name in ("mano_global_orient_world", "mano_hand_pose", "mano_betas", "mano_root_translation_world")
    }
    n = len(arrays[f"object_partial_points_{args.view}_world"])
    if not 0 <= args.row_index < n:
        raise IndexError(f"row-index must be in [0, {n})")
    points = np.asarray(arrays[f"object_partial_points_{args.view}_world"][args.row_index])
    labels = np.asarray(arrays[f"contact_finger_{args.view}"][args.row_index], dtype=np.int64)
    target = np.asarray(arrays[f"contact_target_finger_{args.view}"][args.row_index])
    binary = np.asarray(arrays[f"contact_binary_finger_{args.view}"][args.row_index]) > 0.5
    if points.shape[0] != labels.shape[0] or labels.shape != target.shape or target.shape != binary.shape:
        raise ValueError("finger contact arrays have inconsistent shapes")
    if np.any((labels > 0) & ~binary):
        raise ValueError(
            "contact_finger labels exist outside binary contact; regenerate the "
            "incremental arrays with the current augment script and --overwrite"
        )
    colors = FINGER_COLORS[np.clip(labels, 0, 5)]
    colors = colors.copy()
    write_colored_point_cloud_ply(out / "finger_contact_labels.ply", points, colors)
    heat = np.clip(target, 0.0, 1.0)
    heat_colors = np.stack([255 * heat, 60 + 180 * (1 - heat), 60 + 180 * (1 - heat)], axis=1).astype(np.uint8)
    write_colored_point_cloud_ply(out / "finger_contact_target.ply", points, heat_colors)
    binary_colors = np.where(binary[:, None], np.asarray((255, 40, 40), np.uint8), np.asarray((100, 100, 100), np.uint8))
    write_colored_point_cloud_ply(out / "finger_contact_binary.ply", points, binary_colors)
    mano_model = ManoModel(ManoModelConfig(mano_root=args.mano_root.expanduser().resolve(), device="cpu"))
    mano = mano_model.forward(
        global_orient=np.asarray(mano_arrays["mano_global_orient_world"][args.row_index], np.float32).copy(),
        hand_pose=np.asarray(mano_arrays["mano_hand_pose"][args.row_index], np.float32).copy(),
        betas=np.asarray(mano_arrays["mano_betas"][args.row_index], np.float32).copy(),
        transl=np.asarray(mano_arrays["mano_root_translation_world"][args.row_index], np.float32).copy(),
    )
    mano_vertices = np.asarray(mano["vertices"][0], np.float32)
    write_colored_mesh_ply(out / "mano_hand.ply", mano_vertices, mano_model.faces, np.tile(np.asarray((90, 210, 170), np.uint8), (len(mano_vertices), 1)))
    report.update({"shard_id": args.shard_id, "row_index": args.row_index, "view": args.view, "ply_files": ["finger_contact_labels.ply", "finger_contact_target.ply", "finger_contact_binary.ply", "mano_hand.ply"], "label_counts": {str(i): int(np.count_nonzero(labels == i)) for i in range(6)}, "object_points": int(len(points)), "binary_points": int(np.count_nonzero(binary))})
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


def smoke_test(root: Path) -> dict:
    dataset = json.loads((root / "dataset.json").read_text())
    shards = sorted((root / "shards").glob("shard_*"))
    checked = 0
    for shard in shards:
        a = shard / "arrays"
        prefix = "fused"
        names = [f"object_partial_points_{prefix}_world", f"contact_target_finger_{prefix}", f"contact_distance_finger_m_{prefix}", f"contact_binary_finger_{prefix}", f"contact_finger_{prefix}"]
        arrays = {name: np.load(a / f"{name}.npy", mmap_mode="r") for name in names}
        shape = arrays[names[0]].shape[:2]
        if any(x.shape[:2] != shape for x in arrays.values()):
            raise ValueError(f"shape mismatch in {shard}")
        for name in names[1:4]:
            if not np.isfinite(arrays[name][:]).all():
                raise ValueError(f"non-finite values in {name} at {shard}")
        labels = arrays[names[4]][:]
        if np.any((labels < 0) | (labels > 5)):
            raise ValueError(f"invalid finger labels in {shard}")
        checked += shape[0]
    return {"dataset_format": dataset.get("dataset_format", dataset.get("format")), "shards": len(shards), "rows_checked": checked, "status": "ok"}


if __name__ == "__main__":
    main()
