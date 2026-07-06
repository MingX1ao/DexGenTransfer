from __future__ import annotations

import os
import sys
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class AnyGraspRunner:
    def __init__(
        self,
        sdk_root: str | Path,
        checkpoint_path: str | Path,
        max_gripper_width: float = 0.1,
        gripper_height: float = 0.03,
        top_down_grasp: bool = False,
        debug: bool = False,
    ):
        self.sdk_root = Path(sdk_root).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self._validate_runtime_files()

        sys.path.insert(0, str(self.sdk_root))
        from gsnet import AnyGrasp

        cfg = Namespace(
            checkpoint_path=str(self.checkpoint_path),
            max_gripper_width=max(0.0, min(0.1, max_gripper_width)),
            gripper_height=gripper_height,
            top_down_grasp=top_down_grasp,
            debug=debug,
        )
        with pushd(self.sdk_root):
            self.anygrasp = AnyGrasp(cfg)
            self.anygrasp.load_net()

    def run(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        workspace_lims: list[float],
        apply_object_mask: bool = True,
        dense_grasp: bool = False,
        collision_detection: bool = True,
    ):
        with pushd(self.sdk_root):
            grasps, cloud = self.anygrasp.get_grasp(
                points,
                colors,
                lims=workspace_lims,
                apply_object_mask=apply_object_mask,
                dense_grasp=dense_grasp,
                collision_detection=collision_detection,
            )
        if grasps is None:
            from graspnetAPI import GraspGroup

            return GraspGroup(), cloud
        if len(grasps) == 0:
            return grasps, cloud
        return grasps.nms().sort_by_score(), cloud

    def _validate_runtime_files(self) -> None:
        required = [
            self.sdk_root / "gsnet.so",
            self.sdk_root / "lib_cxx.so",
            self.sdk_root / "license",
            self.checkpoint_path,
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing AnyGrasp runtime files: " + ", ".join(missing))


@contextmanager
def pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)
