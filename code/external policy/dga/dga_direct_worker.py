"""Single-object DGA inference worker (runs in the DGA environment)."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
import sys

import numpy as np
import torch
from einops import rearrange
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def load_ckpt(model, path: Path) -> None:
    saved = torch.load(path, map_location="cpu")
    state = saved.get("model", saved)
    current = model.state_dict()
    for key in current:
        if key in state:
            current[key] = state[key]
        elif "module." + key in state:
            current[key] = state["module." + key]
    model.load_state_dict(current)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.repo = args.repo.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    sys.path.insert(0, str(args.repo))
    from utils.misc import compute_model_dim
    from models.base import create_model
    from utils.rot6d import rot_to_orthod6d, robust_compute_rotation_matrix_from_ortho6d

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    with initialize_config_dir(version_base=None, config_dir=str(args.repo / "configs")):
        cfg = compose(config_name="default", overrides=[
            "task.dataset.name=DexGraspNet",
            "dataset.active=DexGraspNet",
            f"diffuser.steps={args.steps}",
            "task.dataset.normalize_x=true",
            "task.dataset.normalize_x_trans=true",
        ])
    cfg.model.d_x = compute_model_dim(cfg.task)
    model = create_model(cfg, slurm=False, device=device)
    load_ckpt(model, args.checkpoint)
    model.to(device=device).eval()
    pcd = np.asarray(np.load(args.input), dtype=np.float32)
    if pcd.ndim != 2 or pcd.shape[1] != 6:
        raise ValueError(f"input must have shape (N, 6), got {pcd.shape}")
    if len(pcd) < cfg.task.dataset.num_points:
        indices = np.resize(np.arange(len(pcd)), cfg.task.dataset.num_points)
    else:
        indices = np.linspace(0, len(pcd) - 1, cfg.task.dataset.num_points).astype(int)
    pcd = pcd[indices]
    n = pcd.shape[0]
    # Match GraspGenURVisualizer: global hand orientation is represented by
    # rotating the object before inference and mapping the pose back afterward.
    rng = np.random.RandomState(args.seed)
    theta_x, theta_y, theta_z = rng.random_sample(3) * np.pi * 2.0
    rx = np.array([[1, 0, 0], [0, np.cos(theta_x), -np.sin(theta_x)],
                   [0, np.sin(theta_x), np.cos(theta_x)]], dtype=np.float32)
    ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)], [0, 1, 0],
                   [-np.sin(theta_y), 0, np.cos(theta_y)]], dtype=np.float32)
    rz = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                   [np.sin(theta_z), np.cos(theta_z), 0], [0, 0, 1]], dtype=np.float32)
    scene_rotation = torch.from_numpy(rx @ ry @ rz).to(device=device)
    xyz = torch.from_numpy(pcd[:, :3]).to(device=device, dtype=torch.float32) @ scene_rotation.T
    normal = torch.from_numpy(pcd[:, 3:]).to(device=device, dtype=torch.float32) @ scene_rotation.T
    data = {"x": torch.randn(1, 27, device=device), "pos": xyz,
            "normal": normal, "feat": normal, "scene_rot_mat": scene_rotation.unsqueeze(0),
            "scene_id": ["object"], "cam_trans": [None], "text": None, "sentence_cnt": None,
            "offset": torch.tensor([n], device=device, dtype=torch.int32)}
    with torch.no_grad():
        out = model.sample(data, k=1).squeeze(1)[:, -1, :].to(torch.float64)
    lower_t = torch.tensor([-0.13128923, -0.10665303, -0.45753425], device=device)
    upper_t = torch.tensor([0.12772022, 0.22954416, -0.21764427], device=device)
    lower_q = torch.tensor([-0.5235988, -0.7853982, -0.43633232, 0., 0., 0., -0.43633232, 0., 0., 0., -0.43633232, 0., 0., 0., 0., -0.43633232, 0., 0., 0., -1.047, 0., -0.2618, -0.5237, 0.], device=device)
    upper_q = torch.tensor([0.17453292, 0.61086524, 0.43633232, 1.5707964, 1.5707964, 1.5707964, 0.43633232, 1.5707964, 1.5707964, 1.5707964, 0.43633232, 1.5707964, 1.5707964, 1.5707964, 0.6981317, 0.43633232, 1.5707964, 1.5707964, 1.5707964, 1.047, 1.309, 0.2618, 0.5237, 1.], device=device)
    trans = (out[:, :3] + 1) / 2 * (upper_t - lower_t) + lower_t
    joints = (out[:, 3:] + 1) / 2 * (upper_q - lower_q) + lower_q
    inverse_rotation = scene_rotation.to(dtype=torch.float64).T.unsqueeze(0)
    trans = torch.bmm(inverse_rotation, trans.unsqueeze(-1)).squeeze(-1)
    identity = torch.tensor([1., 0., 0., 0., 1., 0.], device=device, dtype=torch.float64).view(1, 6)
    rot6 = rot_to_orthod6d(torch.bmm(
        inverse_rotation, robust_compute_rotation_matrix_from_ortho6d(identity)))
    result = torch.cat((trans, rot6, joints), dim=1).cpu().numpy().astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, result)


if __name__ == "__main__":
    main()
