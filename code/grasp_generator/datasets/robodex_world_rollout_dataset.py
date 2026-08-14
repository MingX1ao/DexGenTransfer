from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .packed_mano_dataset import GraspDataNormalizer


FORMAT = "grasp_generator_dexgraspnet_robodex_world_views_packed_v1"
GRAB_FORMAT = "grasp_generator_grab_robodex_world_views_packed_v1"
SUPPORTED_FORMATS = frozenset((FORMAT, GRAB_FORMAT))
VIEWS = ("top", "side", "fused")
SPLIT_NAMES = ("train", "val")


class RoboDexWorldRolloutDataset(Dataset[dict[str, Any]]):
    """Read valid world-frame static-view rows through one global dataset index."""

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        view: str | None = None,
        max_samples: int | None = None,
        split: str | None = None,
        include_metadata: bool = False,
        include_debug_fields: bool = False,
        include_contact_fields: bool = False,
        include_semantic_fields: bool = False,
        segmentation_cache_root: str | Path | None = None,
        segmentation_only: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.metadata = _read_json(self.dataset_root / "dataset.json")
        if self.metadata.get("dataset_format") not in SUPPORTED_FORMATS:
            raise ValueError(f"unsupported RoboDex view dataset: {self.dataset_root}")
        self.dataset_format = str(self.metadata["dataset_format"])
        self.source_dataset = str(
            self.metadata.get(
                "source_dataset",
                "GRAB" if self.dataset_format == GRAB_FORMAT else "DexGraspNet",
            )
        )
        self.view = str(view or "fused")
        if self.view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}, got {self.view!r}")
        self.normalizer = GraspDataNormalizer(
            **{key: float(value) for key, value in self.metadata["normalization"].items()}
        )
        self.split = _normalize_split(split)
        self.include_metadata = bool(include_metadata)
        self.include_debug_fields = bool(include_debug_fields)
        self.include_contact_fields = bool(include_contact_fields)
        self.include_semantic_fields = bool(include_semantic_fields)
        self.segmentation_only = bool(segmentation_only)
        self.segmentation_cache_root = (
            Path(segmentation_cache_root) if segmentation_cache_root is not None else None
        )
        self._shard_arrays: dict[int, dict[str, np.ndarray]] = {}
        self._shard_rows: dict[int, list[dict[str, Any]]] = {}
        self._segmentation_cache_arrays: dict[str, np.ndarray] | None = None
        counts = [int(row["num_samples"]) for row in self.metadata["shards"]]
        self._shard_offsets = np.cumsum([0, *counts[:-1]], dtype=np.int64)
        self._indices = self._build_valid_index()
        all_valid = self._build_valid_index(ignore_split=True)
        cache_row_by_source = {source: row for row, source in enumerate(all_valid)}
        self._cache_row_indices = [cache_row_by_source[source] for source in self._indices]
        self._total_valid_rows = len(all_valid)
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive")
            self._indices = self._indices[: int(max_samples)]
            self._cache_row_indices = self._cache_row_indices[: int(max_samples)]
        if not self._indices:
            raise ValueError(f"dataset selection has no valid samples: {self.dataset_root}")
        self._segmentation_cache_metadata = self._validate_segmentation_cache()

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_id, row_index = self._indices[index]
        arrays = self._arrays(shard_id)
        scene_world = _tensor(arrays[f"partial_points_{self.view}_world"][row_index])
        if self.segmentation_only:
            return {
                "dataset_index": index,
                "partial_points": scene_world,
                "partial_points_world": scene_world,
                "point_semantic": torch.as_tensor(
                    np.array(
                        arrays[f"point_semantic_{self.view}"][row_index], copy=True
                    ),
                    dtype=torch.long,
                ),
                "split_id": int(arrays["split_id"][row_index]),
            }
        object_world = _tensor(arrays[f"object_partial_points_{self.view}_world"][row_index])
        full_world = _tensor(arrays["full_points_world"][row_index])
        wrist_world = _tensor(arrays["wrist_translation_world"][row_index])
        orient_world = _tensor(arrays["mano_global_orient_world"][row_index])
        hand_pose = _tensor(arrays["mano_hand_pose"][row_index])
        bbox_center = _tensor(arrays[f"object_partial_bbox_center_{self.view}_world"][row_index])
        cache_arrays = None
        if self.segmentation_cache_root is None:
            partial_world = scene_world
        else:
            cache_arrays = self._load_segmentation_cache_arrays()
            cache_index = self._cache_row_indices[index]
            partial_world = _tensor(cache_arrays["object_points"][cache_index])
            bbox_center = _tensor(cache_arrays["object_center"][cache_index])
        grasp_pose = torch.cat([wrist_world, orient_world])
        sample: dict[str, Any] = {
            "dataset_index": index,
            "shard_id": shard_id,
            "shard_local_index": row_index,
            # Model-facing aliases remain raw world values until batch preprocessing.
            "partial_points": partial_world,
            "full_points": full_world,
            "wrist_translation": wrist_world,
            "mano_orient": orient_world,
            "grasp_pose": grasp_pose,
            "hand_pose": hand_pose,
            "mano_betas": _tensor(arrays["mano_betas"][row_index]),
            "grasp_target": torch.cat([grasp_pose, hand_pose]),
            "hand_target": _tensor(arrays["hand_target"][row_index]),
            "scale": _tensor(arrays["scale"][row_index]),
            "grasp_index": int(arrays["grasp_index"][row_index]),
            "split_id": int(arrays["split_id"][row_index]),
            "split": SPLIT_NAMES[int(arrays["split_id"][row_index])],
            "partial_points_world": partial_world,
            "scene_points_world": scene_world,
            "object_partial_points_world": partial_world if cache_arrays is not None else object_world,
            "gt_object_partial_points_world": object_world,
            "full_points_world": full_world,
            "object_bbox_center_world": bbox_center,
            "wrist_translation_world": wrist_world,
            "mano_orient_world": orient_world,
        }
        if cache_arrays is not None:
            sample["segmentation_object_center"] = bbox_center
        if self.include_contact_fields:
            for key in ("contact_target", "contact_distance_m", "contact_binary"):
                values = arrays[f"{key}_{self.view}"][row_index]
                if cache_arrays is not None:
                    values = values[cache_arrays["source_indices"][cache_index]]
                sample[key] = _tensor(values)
            # Optional incremental finger-pad supervision. Older rollouts do not
            # contain these arrays, so retain backwards compatibility.
            finger_fields = {
                "contact_target_finger": "contact_target_finger",
                "contact_distance_finger_m": "contact_distance_finger_m",
                "contact_binary_finger": "contact_binary_finger",
            }
            for output_key, array_key in finger_fields.items():
                key = f"{array_key}_{self.view}"
                if key in arrays:
                    values = arrays[key][row_index]
                    sample[output_key] = _tensor(values)
            finger_key = f"contact_finger_{self.view}"
            if finger_key in arrays:
                values = arrays[finger_key][row_index]
                sample["contact_finger"] = torch.as_tensor(np.array(values, copy=True), dtype=torch.long)
        if self.include_semantic_fields:
            sample["point_semantic"] = torch.as_tensor(
                np.array(arrays[f"point_semantic_{self.view}"][row_index], copy=True),
                dtype=torch.long,
            )
        if self.include_debug_fields:
            debug_fields = {
                "partial_points_raw": scene_world,
                "full_points_raw": full_world,
                "wrist_translation_raw": wrist_world,
                "mano_orient_raw": orient_world,
                "mano_root_translation_world": _tensor(
                    arrays["mano_root_translation_world"][row_index]
                ),
                "grasp_pose_raw": grasp_pose,
                "hand_pose_raw": hand_pose,
                "world_T_object": _tensor(arrays["world_T_object"][row_index]),
                "world_T_wrist": _tensor(arrays["world_T_wrist"][row_index]),
            }
            camera_key = (
                "world_T_side_camera"
                if self.view in ("side", "fused")
                else "world_T_top_camera"
            )
            if camera_key in arrays:
                debug_fields["view_origin_world"] = _tensor(
                    arrays[camera_key][row_index, :3, 3]
                )
            sample.update(debug_fields)
        if self.include_metadata:
            row = self._metadata_rows(shard_id)[row_index]
            sample["object_code"] = _object_identifier(row)
            sample["source_dataset"] = self.source_dataset
            sample["metadata"] = row
        return sample

    @property
    def row_indices(self) -> np.ndarray:
        return np.asarray(
            [int(self._shard_offsets[shard_id]) + row for shard_id, row in self._indices],
            dtype=np.int64,
        )

    def _build_valid_index(self, *, ignore_split: bool = False) -> list[tuple[int, int]]:
        selected: list[tuple[int, int]] = []
        for shard_id in range(int(self.metadata["num_shards"])):
            arrays = self._arrays(shard_id)
            valid = np.asarray(arrays["static_data_valid"]) == 1
            if self.split is not None and not ignore_split:
                valid &= np.asarray(arrays["split_id"]) == SPLIT_NAMES.index(self.split)
            selected.extend((shard_id, int(i)) for i in np.flatnonzero(valid))
        return selected

    def _arrays(self, shard_id: int) -> dict[str, np.ndarray]:
        if shard_id not in self._shard_arrays:
            root = self.dataset_root / "shards" / f"shard_{shard_id:03d}" / "arrays"
            if self.segmentation_only:
                keys = (
                    f"partial_points_{self.view}_world",
                    f"point_semantic_{self.view}",
                    "split_id",
                    "static_data_valid",
                )
                self._shard_arrays[shard_id] = {
                    key: np.load(root / f"{key}.npy", mmap_mode="r") for key in keys
                }
            else:
                self._shard_arrays[shard_id] = {
                    path.stem: np.load(path, mmap_mode="r") for path in root.glob("*.npy")
                }
        return self._shard_arrays[shard_id]

    def _metadata_rows(self, shard_id: int) -> list[dict[str, Any]]:
        if shard_id not in self._shard_rows:
            path = self.dataset_root / "shards" / f"shard_{shard_id:03d}" / "metadata.jsonl"
            with path.open("r", encoding="utf-8") as handle:
                self._shard_rows[shard_id] = [json.loads(line) for line in handle]
        return self._shard_rows[shard_id]

    def _validate_segmentation_cache(self) -> dict[str, Any] | None:
        if self.segmentation_cache_root is None:
            return None
        metadata = _read_json(self.segmentation_cache_root / "cache.json")
        if metadata.get("cache_format") != "grasp_generator_point_segmentation_cache_v2":
            raise ValueError(f"unsupported world segmentation cache: {self.segmentation_cache_root}")
        if metadata.get("status") != "complete":
            raise ValueError(f"segmentation cache is not complete: {self.segmentation_cache_root}")
        if Path(str(metadata.get("packed_root", ""))).resolve() != self.dataset_root.resolve():
            raise ValueError("segmentation cache was generated for a different dataset")
        if int(metadata.get("num_samples", -1)) != self._total_valid_rows:
            raise ValueError("segmentation cache sample count does not match valid dataset rows")
        contract = metadata.get("coordinate_contract", {})
        if contract.get("physical_frame") != "robodex_world_z_up":
            raise ValueError("segmentation cache is not in the RoboDex world frame")
        if metadata.get("rollout_view") != self.view:
            raise ValueError("segmentation cache rollout view does not match the dataset view")
        if not np.isclose(
            float(metadata.get("point_scale_m", float("nan"))),
            self.normalizer.point_scale_m,
        ):
            raise ValueError("segmentation cache point scale does not match the dataset")
        return metadata

    def _load_segmentation_cache_arrays(self) -> dict[str, np.ndarray]:
        if self._segmentation_cache_arrays is None:
            if self.segmentation_cache_root is None:
                raise RuntimeError("segmentation cache is not configured")
            self._segmentation_cache_arrays = {
                key: np.load(self.segmentation_cache_root / f"{key}.npy", mmap_mode="r")
                for key in ("object_points", "object_center", "source_indices")
            }
            point_count = int(self._segmentation_cache_metadata["point_count"])
            expected = {
                "object_points": (self._total_valid_rows, point_count, 3),
                "object_center": (self._total_valid_rows, 3),
                "source_indices": (self._total_valid_rows, point_count),
            }
            for key, shape in expected.items():
                if self._segmentation_cache_arrays[key].shape != shape:
                    raise ValueError(
                        f"invalid segmentation cache {key} shape: "
                        f"{self._segmentation_cache_arrays[key].shape} != {shape}"
                    )
        return self._segmentation_cache_arrays


def is_robodex_world_rollout_dataset(root: str | Path) -> bool:
    path = Path(root) / "dataset.json"
    if not path.is_file():
        return False
    return _read_json(path).get("dataset_format") in SUPPORTED_FORMATS


def _object_identifier(row: dict[str, Any]) -> str:
    value = row.get("object_code") or row.get("object_name")
    if not value:
        raise KeyError("view metadata row has neither object_code nor object_name")
    return str(value)


def _normalize_split(split: str | None) -> str | None:
    if split in (None, "", "all"):
        return None
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
    return split


def _tensor(value: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.array(value, dtype=np.float32, copy=True))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value
