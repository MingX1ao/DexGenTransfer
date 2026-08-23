"""Run official DexGraspNet2 inference in its native Python environment."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import torch
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--grasp-num", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    repo = a.repo.resolve()
    os.chdir(repo)
    os.sys.path.insert(0, str(repo))
    from src.utils.config import ckpt_to_config
    from src.utils.dataset import get_sparse_tensor
    from src.network.model import get_model
    from src.utils.util import set_seed
    set_seed(a.seed)
    cfg = ckpt_to_config(str(a.checkpoint))
    model = get_model(cfg.model)
    model.config.voxel_size = cfg.data.voxel_size
    ckpt = torch.load(a.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    device = torch.device(
        a.device if torch.cuda.is_available() and a.device.startswith("cuda") else "cpu"
    )
    model.to(device).eval()
    loaded = np.load(a.input)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        points = np.asarray(loaded["points"], dtype=np.float32)
        edge_input = np.asarray(loaded.get("edge", np.zeros(len(points))), dtype=np.int64)
    else:
        points = np.asarray(loaded, dtype=np.float32)
        edge_input = np.zeros(len(points), dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"input must be (N, 3), got {points.shape}")
    n = int(cfg.data.num_points)
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(points), n, replace=len(points) < n)
    points = points[idx]
    edge_input = edge_input[idx]
    pc = torch.from_numpy(points[None])
    seg = torch.ones((1, n), dtype=torch.long)
    data = get_sparse_tensor(pc, cfg.data.voxel_size)
    data["seg"] = seg
    data = {k: v.to(device) for k, v in data.items()}
    edge = torch.from_numpy(edge_input[None]).to(device=device, dtype=torch.long)
    with torch.no_grad():
        rot, trans, joints, score, *_ = model.sample(
            data, int(a.grasp_num), edge=edge, graspness_scale=5,
            allow_fail=True, with_point=True, cate=False,
        )
    scores = score.reshape(-1)
    best = int(scores.argmax())
    np.savez(
        a.output,
        rotation=rot.reshape(-1, 3, 3)[best].cpu().numpy(),
        translation=trans.reshape(-1, 3)[best].cpu().numpy(),
        joints=joints.reshape(-1, 16)[best].cpu().numpy(),
        score=np.asarray(scores[best].cpu()),
    )


if __name__ == "__main__":
    main()
