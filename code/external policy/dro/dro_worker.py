"""Run native DRO-Grasp synthesis without training, Isaac Gym, or visualization."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--hand", choices=("allegro", "shadowhand"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--optimization-steps", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    from model.network import create_network
    from utils.hand_model import create_hand_model
    from utils.multilateration import multilateration
    from utils.optimization import create_problem, optimization, process_transform
    from utils.se3_transform import compute_link_pose

    points = np.asarray(np.load(args.input), dtype=np.float32)
    if points.shape != (512, 3) or not np.isfinite(points).all():
        raise ValueError(f"DRO input must be finite with shape (512, 3), got {points.shape}")

    cfg = SimpleNamespace(
        emb_dim=512, latent_dim=64, pretrain=None,
        center_pc=True, block_computing=True,
    )
    network = create_network(cfg, mode="validate").to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    network.load_state_dict(state)
    network.eval()
    hand = create_hand_model(args.hand, device)
    object_pc = torch.as_tensor(points, device=device).unsqueeze(0)
    layer = None
    results = []

    for sample_index in range(args.num_samples):
        sample_seed = args.seed + sample_index
        random.seed(sample_seed)
        torch.manual_seed(sample_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(sample_seed)
        initial_q = hand.get_initial_q().unsqueeze(0)
        robot_pc = hand.get_transformed_links_pc(initial_q)[:, :3].unsqueeze(0)
        with torch.no_grad():
            dro = network(robot_pc, object_pc)["dro"]
            target_pc = multilateration(dro, object_pc)
            transform, _ = compute_link_pose(hand.links_pc, target_pc, is_train=False)
            optim_transform = process_transform(hand.pk_chain, transform)
        if layer is None:
            layer = create_problem(hand.pk_chain, optim_transform.keys())
        result = optimization(
            hand.pk_chain, layer, initial_q, optim_transform,
            n_iter=args.optimization_steps,
        )
        results.append(result.detach().cpu().numpy()[0])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, np.asarray(results, dtype=np.float32))


if __name__ == "__main__":
    main()
