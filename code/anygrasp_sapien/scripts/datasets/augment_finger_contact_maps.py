"""Add finger-pad contact supervision to an existing RoboDex rollout dataset.

This is intentionally incremental: point clouds, poses, and the original full-hand
contact labels are read from the existing shards; only new ``*.npy`` arrays are
written.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PACKAGE_PARENT = Path(__file__).resolve().parents[3]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

from grasp_generator.retargeting.mano_model import ManoModel, ManoModelConfig

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packed-root", type=Path, required=True)
    p.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    p.add_argument("--contact-sigma-m", type=float, default=0.01)
    p.add_argument("--contact-d-max-m", type=float, default=0.03)
    p.add_argument(
        "--contact-binary-threshold-m",
        type=float,
        default=0.005,
        help="Physical finger-contact cutoff. Independent of the soft-map support radius.",
    )
    p.add_argument(
        "--finger-segments",
        nargs="+",
        default=("proximal", "middle", "distal", "fingertip"),
        choices=("proximal", "middle", "distal", "fingertip"),
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    p.add_argument("--num-shards", type=int, default=None)
    p.add_argument("--shard-id", type=int, default=None)
    p.add_argument("--shard-count", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = args.packed_root.expanduser().resolve()
    manifest = json.loads((root / "dataset.json").read_text())
    if args.shard_id is None:
        _launch_workers(args, root, manifest)
        return
    if args.shard_count is None or not 0 <= args.shard_id < args.shard_count:
        raise ValueError("valid --shard-id and --shard-count are required")
    schema = manifest.get("contact_schema", {})
    sigma = float(args.contact_sigma_m if args.contact_sigma_m is not None else schema.get("sigma_m", 0.01))
    dmax = float(args.contact_d_max_m if args.contact_d_max_m is not None else schema.get("d_max_m", 0.03))
    threshold = float(args.contact_binary_threshold_m)
    if min(sigma, dmax, threshold) <= 0:
        raise ValueError("contact distances must be positive")
    mano = ManoModel(ManoModelConfig(mano_root=args.mano_root.expanduser().resolve(), device="cpu"))
    finger_vertex_indices = _mano_finger_vertex_indices(
        mano._mano.lbs_weights.detach().cpu().numpy(), args.finger_segments
    )
    assigned = [shard for shard in manifest["shards"] if int(shard["shard_id"]) % args.shard_count == args.shard_id]
    for shard in assigned:
        shard_root = root / "shards" / f"shard_{int(shard['shard_id']):03d}"
        arrays_root = shard_root / "arrays"
        points_path = arrays_root / "object_partial_points_fused_world.npy"
        if not points_path.is_file():
            continue
        points = np.load(points_path, mmap_mode="r")
        mano_orient = np.load(arrays_root / "mano_global_orient_world.npy", mmap_mode="r")
        mano_pose = np.load(arrays_root / "mano_hand_pose.npy", mmap_mode="r")
        mano_betas = np.load(arrays_root / "mano_betas.npy", mmap_mode="r")
        mano_trans = np.load(arrays_root / "mano_root_translation_world.npy", mmap_mode="r")
        count, npoints = points.shape[:2]
        out_specs = {
            "contact_target_finger_fused": (np.float32, (count, npoints)),
            "contact_distance_finger_m_fused": (np.float32, (count, npoints)),
            "contact_binary_finger_fused": (np.float32, (count, npoints)),
            "contact_finger_fused": (np.uint8, (count, npoints)),
        }
        outputs = {}
        for name, (dtype, shape) in out_specs.items():
            path = arrays_root / f"{name}.npy"
            if path.exists() and not args.overwrite:
                existing = np.load(path, mmap_mode="r+")
                if existing.shape != shape:
                    raise ValueError(
                        f"{path} has legacy shape {existing.shape}, expected {shape} "
                        "for object-only points; rerun with --overwrite"
                    )
                outputs[name] = existing
            else:
                outputs[name] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        for i in tqdm(range(count), desc=f"finger contacts shard {int(shard['shard_id']):03d}", unit="row"):
            mano_out = mano.forward(
                global_orient=np.asarray(mano_orient[i], np.float32).copy(),
                hand_pose=np.asarray(mano_pose[i], np.float32).copy(),
                betas=np.asarray(mano_betas[i], np.float32).copy(),
                transl=np.asarray(mano_trans[i], np.float32).copy(),
            )
            finger_points = {
                finger: mano_out["vertices"][0, indices]
                for finger, indices in finger_vertex_indices.items()
            }
            distances = _mano_finger_distances(points[i], finger_points)
            nearest_finger = distances.argmin(axis=0)
            nearest = distances[nearest_finger, np.arange(npoints)].astype(np.float32)
            outputs["contact_target_finger_fused"][i] = np.where(
                nearest <= dmax, np.exp(-(nearest / sigma) ** 2), 0
            ).astype(np.float32)
            distance_value = nearest
            outputs["contact_distance_finger_m_fused"][i] = np.nan_to_num(
                distance_value, nan=1.0, posinf=1.0, neginf=1.0
            ).astype(np.float32)
            binary_mask = nearest <= threshold
            outputs["contact_binary_finger_fused"][i] = binary_mask.astype(np.float32)
            # Finger identity is a contact label, not a nearest-finger Voronoi
            # partition over the much wider soft heatmap support.
            outputs["contact_finger_fused"][i] = np.where(binary_mask, nearest_finger + 1, 0).astype(np.uint8)
        for value in outputs.values():
            value.flush()
    manifest.setdefault("contact_schema", {})["finger_only"] = {
        "soft": "contact_target_finger_<view>",
        "distance_m": "contact_distance_finger_m_<view>",
        "binary": "contact_binary_finger_<view>",
        "label": "contact_finger_<view> (binary-contact points only; 0=none, 1=thumb, 2=index, 3=middle, 4=ring, 5=pinky)",
        "surface": "MANO vertices selected by dominant finger-bone skinning weights",
        "input": "object_partial_points_<view>_world",
        "finger_segments": list(args.finger_segments),
        "sigma_m": sigma, "d_max_m": dmax, "binary_threshold_m": threshold,
    }
    if args.shard_id == 0:
        (root / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _launch_workers(args, root, manifest):
    gpu_ids = [int(x.strip()) for x in str(args.gpu_ids).split(",") if x.strip()]
    shard_count = int(args.num_shards or len(gpu_ids))
    if len(gpu_ids) != shard_count:
        raise ValueError("--num-shards must equal the number of --gpu-ids")
    processes = []
    script = str(Path(__file__).resolve())
    for shard_id, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [sys.executable, script, * _forward_args(args), "--shard-id", str(shard_id), "--shard-count", str(shard_count)]
        processes.append(subprocess.Popen(cmd, env=env))
    return_codes = [p.wait() for p in processes]
    failures = [code for code in return_codes if code]
    if failures:
        raise RuntimeError(f"finger-contact workers failed: {failures}")


def _forward_args(args):
    values = []
    for key, value in vars(args).items():
        if key in {"gpu_ids", "num_shards", "shard_id", "shard_count"} or value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            values.append(flag)
        elif isinstance(value, (list, tuple)):
            values.append(flag)
            values.extend(str(item) for item in value)
        else:
            values.extend([flag, str(value)])
    return values


def _mano_finger_vertex_indices(lbs_weights, segments):
    """Build pose-independent MANO finger semantics from skinning weights."""
    weights = np.asarray(lbs_weights, np.float32)
    # MANO joint order: wrist, index, middle, pinky, ring, thumb; three joints
    # per finger.  The requested distal/fingertip region maps to the terminal
    # bone because MANO has no separately skinned fingertip joint.
    bones = {
        "thumb": {"proximal": 13, "middle": 14, "distal": 15, "fingertip": 15},
        "index": {"proximal": 1, "middle": 2, "distal": 3, "fingertip": 3},
        "middle": {"proximal": 4, "middle": 5, "distal": 6, "fingertip": 6},
        "ring": {"proximal": 10, "middle": 11, "distal": 12, "fingertip": 12},
        "pinky": {"proximal": 7, "middle": 8, "distal": 9, "fingertip": 9},
    }
    dominant = weights.argmax(axis=1)
    result = {}
    for finger in FINGERS:
        selected_bones = {bones[finger][segment] for segment in segments}
        indices = np.flatnonzero(np.isin(dominant, list(selected_bones)))
        if not len(indices):
            raise RuntimeError(f"MANO semantic region for {finger} is empty")
        result[finger] = indices
    return result


def _mano_finger_distances(points, finger_points):
    distances = np.full((len(FINGERS), len(points)), np.inf, dtype=np.float32)
    if not len(points):
        return distances
    for fi, finger in enumerate(FINGERS):
        surface = finger_points[finger]
        distances[fi] = cKDTree(surface).query(points, workers=1)[0]
    return distances


if __name__ == "__main__":
    main()
