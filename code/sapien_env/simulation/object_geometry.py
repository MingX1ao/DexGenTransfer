"""Resolve execution object geometry and poses for external grasp adapters."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def find_ycb_mesh(ycb_root: Path, obj_id: int) -> Path:
    """Resolve a legacy repository YCB mesh when explicitly requested."""
    root = Path(ycb_root).expanduser().resolve()
    candidates = sorted(root.glob(f"{int(obj_id):03d}_*/poisson/nontextured.stl"))
    if not candidates:
        candidates = sorted(root.glob(f"{int(obj_id):03d}_*/poisson/textured.obj"))
    if not candidates:
        raise FileNotFoundError(f"YCB mesh for obj-id {obj_id} not found under {root}")
    return candidates[0]


def object_world_pose(env) -> tuple[np.ndarray, np.ndarray]:
    """Return RoboDex object's world translation and object-to-world rotation."""
    pose = env.unwrapped.obj.pose
    translation = np.asarray(pose.p.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 3)[0]
    quat_wxyz = np.asarray(pose.q.detach().cpu().numpy(), dtype=np.float32).reshape(-1, 4)[0]
    rotation = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_matrix().astype(np.float32)
    return translation, rotation


def find_maniskill_ycb_mesh(obj_id: int) -> Path:
    """Resolve the exact ManiSkill YCB visual mesh used by RoboDex."""
    from mani_skill import ASSET_DIR
    from task.grasping import ycb_model_id_from_obj_id

    model_id = ycb_model_id_from_obj_id(int(obj_id))
    model_dir = Path(ASSET_DIR) / "assets" / "mani_skill2_ycb" / "models" / model_id
    for candidate in (model_dir / "textured.obj", model_dir / "visual.obj"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"ManiSkill YCB visual mesh for obj-id {obj_id} ({model_id}) not found under {model_dir}"
    )
