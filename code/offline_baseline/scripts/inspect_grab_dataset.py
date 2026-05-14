from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from datasets.contactmap_dataset import GrabContactMapDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect GRAB contact-map samples through the canonical dataset interface."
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = GrabContactMapDataset(args.grab_root)
    sample = dataset[args.index]

    payload = {
        "dataset_size": len(dataset),
        "object_id": sample.object_id,
        "sample_id": sample.sample_id,
        "obj_points_shape": list(sample.obj_points.shape),
        "obj_faces_shape": list(sample.obj_faces.shape),
        "obj_normals_shape": list(sample.obj_normals.shape),
        "target_heatmap_shape": list(sample.target_heatmap.shape),
        "target_heatmap_min": float(sample.target_heatmap.min()),
        "target_heatmap_max": float(sample.target_heatmap.max()),
        "target_heatmap_mean": float(sample.target_heatmap.mean()),
        "sequence_path": sample.metadata["sequence_path"],
        "mesh_source": sample.metadata["mesh_source"],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
