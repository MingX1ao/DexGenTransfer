from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from contact_math import compute_aligned_distance, compute_contact_heatmap
from datasets.contactmap_dataset import GrabContactMapDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a smoke test for aligned-distance contact heatmap computation."
    )
    parser.add_argument(
        "--grab-root",
        type=Path,
        required=True,
        help="Path to data/contactmap/GRAB/data_extract",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Dataset sample index to inspect.",
    )
    parser.add_argument(
        "--num-hand-points",
        type=int,
        default=32,
        help="Number of synthetic hand points to use in the smoke test.",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.002,
        help="Distance to offset hand points along outward normals.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=5.0,
        help="Alignment sharpness parameter.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.01,
        help="Heatmap temperature parameter.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2048,
        help="Number of object points per aligned-distance chunk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = GrabContactMapDataset(args.grab_root)
    sample = dataset[args.index]

    touched_indices = sample.target_heatmap > 0.0
    if int(touched_indices.sum()) < args.num_hand_points:
        raise RuntimeError(
            "Not enough touched vertices for smoke test: "
            f"requested {args.num_hand_points}, got {int(touched_indices.sum())}"
        )

    obj_points = torch.from_numpy(sample.obj_points).unsqueeze(0)
    obj_normals = torch.from_numpy(sample.obj_normals).unsqueeze(0)

    selected_points = sample.obj_points[touched_indices][: args.num_hand_points]
    selected_normals = sample.obj_normals[touched_indices][: args.num_hand_points]
    synthetic_hand_points = selected_points + args.offset * selected_normals

    hand_points = torch.from_numpy(synthetic_hand_points).unsqueeze(0).requires_grad_(True)

    aligned_distance = compute_aligned_distance(
        obj_points,
        obj_normals,
        hand_points,
        gamma=args.gamma,
        chunk_size=args.chunk_size,
    )
    heatmap = compute_contact_heatmap(
        obj_points,
        obj_normals,
        hand_points,
        gamma=args.gamma,
        tau=args.tau,
        chunk_size=args.chunk_size,
    )

    loss = heatmap.mean()
    loss.backward()

    if hand_points.grad is None:
        raise RuntimeError("Gradient was not computed for synthetic hand points")
    if not torch.isfinite(hand_points.grad).all():
        raise RuntimeError("Gradient contains non-finite values")

    payload = {
        "object_id": sample.object_id,
        "sample_id": sample.sample_id,
        "aligned_distance_shape": list(aligned_distance.shape),
        "aligned_distance_min": float(aligned_distance.min().item()),
        "aligned_distance_max": float(aligned_distance.max().item()),
        "heatmap_shape": list(heatmap.shape),
        "heatmap_min": float(heatmap.min().item()),
        "heatmap_max": float(heatmap.max().item()),
        "heatmap_mean": float(heatmap.mean().item()),
        "gradient_norm": float(hand_points.grad.norm().item()),
        "num_hand_points": args.num_hand_points,
        "chunk_size": args.chunk_size,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
