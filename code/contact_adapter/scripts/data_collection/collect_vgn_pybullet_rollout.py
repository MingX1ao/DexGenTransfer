from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[3]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import numpy as np

from contact_adapter.backends.vgn_pybullet_backend import (
    DEFAULT_CAMERA_INTRINSICS,
    DEFAULT_IMAGE_SIZE,
    VGNPyBulletBackend,
)
from contact_adapter.dataset.dataset_schema import DatasetExportConfig, write_episode_export
from contact_adapter.interfaces.sim_backend import (
    BackendResetConfig,
    CameraConfig,
    GripperAsset,
    ObjectAsset,
    RolloutRecordingConfig,
)
from contact_adapter.policies.vgn_policy import VGNPolicy


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect one VGN/PyBullet rollout into the contact-adapter schema."
    )
    add_rollout_arguments(parser)
    parser.add_argument(
        "--collection-id",
        type=str,
        default=None,
        help="Collection directory name under output-root. Defaults to object_id.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=None,
        help="Episode index to write. Defaults to the next unused episode index.",
    )
    parser.add_argument("--sample-id", type=str, default="vgn_pybullet_000000")
    return parser


def add_rollout_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--vgn-repo", type=Path, default=Path("data/githubRepo/vgn"))
    parser.add_argument("--model", type=Path, default=Path("data/models/vgn_conv.pth"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/contact_adapter/vgn_pybullet_rollouts"),
    )
    parser.add_argument("--scene", choices=("pile", "packed"), default="pile")
    parser.add_argument("--object-set", type=str, default="blocks")
    parser.add_argument(
        "--object-urdf-dir",
        type=Path,
        default=None,
        help="Directory of object URDFs to sample from instead of VGN data/urdfs/<object-set>.",
    )
    parser.add_argument(
        "--object-urdf",
        type=Path,
        default=None,
        help="Single object URDF to sample from.",
    )
    parser.add_argument(
        "--object-id",
        type=str,
        default=None,
        help="Object id for metadata and collection directory. Defaults to the object URDF stem.",
    )
    parser.add_argument("--object-count", type=int, default=1)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Single-rollout seed. In batch mode, seeds are random by default; "
            "pass --seed for reproducible random seed generation or --start-seed "
            "for deterministic sequential seeds."
        ),
    )
    parser.add_argument("--tsdf-view-count", type=int, default=6)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument(
        "--camera-ids",
        type=str,
        default="top,wrist",
        help="Comma-separated cameras to record. Supported: top,wrist.",
    )
    parser.add_argument(
        "--background-rgb",
        type=str,
        default="70,105,130",
        help="RGB background color for rendered images.",
    )
    parser.add_argument("--camera-fps-hz", type=float, default=15)
    parser.add_argument("--robot-state-hz", type=float, default=60)
    parser.set_defaults(use_full_arm=True)
    parser.add_argument(
        "--use-full-arm",
        dest="use_full_arm",
        action="store_true",
        help="Load Panda arm+hand URDF and record full arm/finger joint states. This is the default.",
    )
    parser.add_argument(
        "--hand-only",
        dest="use_full_arm",
        action="store_false",
        help="Debug mode: load only the Panda hand and skip arm joint states.",
    )
    parser.add_argument(
        "--export-failures",
        action="store_true",
        help="Write failed rollouts too for debugging.",
    )
    parser.add_argument("--sim-gui", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    episode_dir = collect_one_rollout(args)
    if episode_dir is None:
        print("Rollout failed; skipped dataset export.")
    else:
        print(f"Wrote rollout episode: {episode_dir}")


def collect_one_rollout(args: argparse.Namespace) -> Path | None:
    vgn_repo = args.vgn_repo.resolve()
    policy = VGNPolicy(resolve_model_path(args.model, vgn_repo))
    return collect_one_rollout_with_policy(args, policy=policy)


def collect_one_rollout_with_policy(
    args: argparse.Namespace,
    *,
    policy: VGNPolicy,
) -> Path | None:
    repo_root = Path.cwd()
    vgn_repo = args.vgn_repo.resolve()
    backend = VGNPyBulletBackend(
        vgn_repo=vgn_repo,
        scene=args.scene,
        object_set=args.object_set,
        object_count=args.object_count,
        object_id=resolve_object_id(args),
        object_urdf_paths=resolve_object_urdfs(args),
        tsdf_view_count=args.tsdf_view_count,
        camera_ids=_parse_camera_ids(args.camera_ids),
        background_rgb=_parse_rgb(args.background_rgb),
        use_full_arm=args.use_full_arm,
        sim_gui=args.sim_gui,
    )
    config = _reset_config(args, repo_root=repo_root, vgn_repo=vgn_repo)
    try:
        backend.reset(config)
        backend.render_observation(sample_id=args.sample_id)
        prediction = policy.predict(
            backend.build_policy_observation(),
            num_candidates=args.num_candidates,
        )
        selected = prediction.selected_candidate
        if selected is None:
            return None
        metrics = backend.execute_gripper_candidate(selected)
        result = backend.build_rollout_result(
            policy_prediction=prediction,
            selected_candidate=selected,
            command_waypoints=(),
            metrics=metrics,
        )
        if not result.metrics.success and not args.export_failures:
            return None
        dataset_config = DatasetExportConfig(
            output_root=args.output_root.resolve(),
            collection_id=resolve_collection_id(args),
            metadata={
                "success_only": not bool(args.export_failures),
                "export_failures": bool(args.export_failures),
            },
        )
        episode_index = (
            dataset_config.next_episode_index()
            if args.episode_index is None
            else int(args.episode_index)
        )
        export = write_episode_export(
            result,
            config=dataset_config,
            episode_index=episode_index,
        )
        return dataset_config.collection_root / export.row.episode_path
    finally:
        backend.close()


def resolve_model_path(model: Path, vgn_repo: Path) -> Path:
    return model if model.is_absolute() else vgn_repo / model


def resolve_object_urdfs(args: argparse.Namespace) -> tuple[Path, ...] | None:
    if args.object_urdf is not None and args.object_urdf_dir is not None:
        raise ValueError("--object-urdf and --object-urdf-dir are mutually exclusive")
    if args.object_urdf is not None:
        urdf = args.object_urdf.resolve()
        if not urdf.is_file() or urdf.suffix != ".urdf":
            raise ValueError(f"--object-urdf must be a .urdf file: {urdf}")
        return (urdf,)
    if args.object_urdf_dir is None:
        return None
    root = args.object_urdf_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"--object-urdf-dir must be a directory: {root}")
    urdfs = tuple(sorted(path.resolve() for path in root.rglob("*.urdf")))
    if not urdfs:
        raise ValueError(f"no .urdf files found under --object-urdf-dir: {root}")
    return urdfs


def resolve_object_id(args: argparse.Namespace) -> str:
    if args.object_id:
        return args.object_id
    if args.object_urdf is not None:
        return object_id_from_urdf(args.object_urdf)
    return f"vgn_{args.object_set}_{args.scene}"


def object_id_from_urdf(urdf_path: Path) -> str:
    urdf = urdf_path.resolve()
    asset_dir = sim_asset_dir_from_urdf(urdf)
    metadata_path = asset_dir / "metadata.json" if asset_dir is not None else None
    if metadata_path is not None and metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            metadata = {}
        object_id = str(metadata.get("object_id") or "").strip()
        if object_id:
            return object_id
    if asset_dir is not None:
        return _strip_leading_object_number(asset_dir.name)
    return _strip_leading_object_number(urdf.stem)


def sim_asset_dir_from_urdf(urdf_path: Path) -> Path | None:
    urdf = urdf_path.resolve()
    if urdf.name == "object.urdf" and urdf.parent.name == "urdf":
        return urdf.parent.parent
    return None


def resolve_collection_id(args: argparse.Namespace) -> str:
    return getattr(args, "collection_id", None) or resolve_object_id(args)


def _reset_config(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    vgn_repo: Path,
) -> BackendResetConfig:
    identity = np.eye(4, dtype=np.float32)
    object_urdfs = resolve_object_urdfs(args)
    object_asset_path = (
        object_urdfs[0]
        if object_urdfs is not None and len(object_urdfs) == 1
        else (
            args.object_urdf_dir.resolve()
            if args.object_urdf_dir is not None
            else vgn_repo / "data" / "urdfs" / args.object_set
        )
    )
    object_asset_dir = (
        sim_asset_dir_from_urdf(object_asset_path)
        if object_asset_path.is_file()
        else object_asset_path
    )
    return BackendResetConfig(
        object_asset=ObjectAsset(
            object_id=resolve_object_id(args),
            asset_dir=(
                object_asset_dir
                if object_asset_dir is not None
                else object_asset_path.parent
            ),
            urdf_path=object_asset_path,
            split="vgn_native",
            metadata={
                "scene": args.scene,
                "object_set": args.object_set,
                "object_count": int(args.object_count),
                "object_urdf": (
                    args.object_urdf.resolve().as_posix()
                    if args.object_urdf is not None
                    else None
                ),
                "object_urdf_dir": (
                    args.object_urdf_dir.resolve().as_posix()
                    if args.object_urdf_dir is not None
                    else None
                ),
            },
        ),
        gripper_asset=GripperAsset(
            gripper_id="vgn_panda_arm_hand" if args.use_full_arm else "vgn_panda_hand",
            urdf_path=(
                vgn_repo / "data" / "urdfs" / "panda" / "arm_hand.urdf"
                if args.use_full_arm
                else vgn_repo / "data" / "urdfs" / "panda" / "hand.urdf"
            ),
            wrist_link_name="panda_tcp" if args.use_full_arm else "tcp",
            max_width_m=0.08,
        ),
        camera=CameraConfig(
            camera_id="vgn_fixed_debug_camera",
            world_T_camera=identity,
            intrinsics=np.asarray(DEFAULT_CAMERA_INTRINSICS, dtype=np.float32),
            image_size=DEFAULT_IMAGE_SIZE,
        ),
        seed=int(args.seed),
        recording=RolloutRecordingConfig(
            camera_fps_hz=float(args.camera_fps_hz),
            robot_state_hz=float(args.robot_state_hz),
        ),
        metadata={
            "repo_root": repo_root.as_posix(),
            "use_full_arm": bool(args.use_full_arm),
        },
    )


def _parse_camera_ids(value: str) -> tuple[str, ...]:
    camera_ids = tuple(item.strip() for item in value.split(",") if item.strip())
    if not camera_ids:
        raise ValueError("--camera-ids must contain at least one camera id")
    supported = {"top", "wrist"}
    unknown = sorted(set(camera_ids) - supported)
    if unknown:
        raise ValueError(f"unsupported camera ids: {unknown}; supported: {sorted(supported)}")
    return camera_ids


def _parse_rgb(value: str) -> tuple[int, int, int]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        raise ValueError("--background-rgb must be formatted as R,G,B")
    rgb = tuple(int(part) for part in parts)
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"--background-rgb channels must be in [0,255], got {rgb}")
    return rgb


def _strip_leading_object_number(name: str) -> str:
    match = re.match(r"^\d+(?:-[a-z])?_(.+)$", name)
    return match.group(1) if match else name


if __name__ == "__main__":
    main()
