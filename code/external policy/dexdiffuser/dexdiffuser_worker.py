from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-samples", type=int, default=1)
    args = p.parse_args()
    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    with initialize_config_dir(version_base=None, config_dir=str((args.repo / "configs").resolve())):
        cfg = compose(config_name="sample", overrides=[
            "diffuser=ddpm", "model=unet_grasp_bps", "task=grasp_gen_ur_dexgn_slurm",
        ])
    cfg.diffuser.steps = int(args.steps)
    cfg.sampler_bps_ckpt_pth = str(args.checkpoint)
    cfg.model.scene_model.name = "obj_bps"
    from models import create_ddpm
    from bps_torch.bps import bps_torch
    model = create_ddpm(cfg).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    # Checkpoints are saved as {"model": state_dict, ...}. Match the
    # official loader's `module.` handling, while mapping CUDA checkpoints to
    # the worker device so CPU smoke tests remain possible.
    checkpoint = torch.load(
        args.checkpoint, map_location=model.device, weights_only=False
    )
    saved_state = checkpoint["model"]
    model_state = model.state_dict()
    for key in model_state:
        if key in saved_state:
            model_state[key] = saved_state[key]
        elif "module." + key in saved_state:
            model_state[key] = saved_state["module." + key]
    model.load_state_dict(model_state)
    basis = np.load(args.repo / "models/basis_point_set.npy")
    bps = bps_torch(n_bps_points=4096, n_dims=3, custom_basis=basis)
    points = np.asarray(np.load(args.input)["points"], dtype=np.float32)
    device = model.device
    # DexGraspNet training data uses object-local metric coordinates. In
    # particular, normalize_x_trans is false, so do not apply bbox scaling.
    pcd = torch.as_tensor(points, dtype=torch.float32, device=device).unsqueeze(0)
    obj_bps = bps.encode(pcd, feature_type=["dists"])["dists"]
    data = {"x": torch.randn(args.num_samples, cfg.model.d_x, device=device),
            "obj_bps": obj_bps.repeat(args.num_samples, 1),
            "pos": pcd.repeat(args.num_samples, 1, 1)}
    samples = model.sample(data, k=1).squeeze(1)[:, -1, :].detach().cpu().numpy()
    np.save(args.output, samples)


if __name__ == "__main__":
    main()
