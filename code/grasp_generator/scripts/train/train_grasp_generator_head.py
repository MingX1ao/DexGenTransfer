from __future__ import annotations

import argparse

from grasp_generator.models import GraspGeneratorHeadModel


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the standalone embodiment head."
    )
    parser.add_argument("--latent-dim", type=int, default=384)
    parser.add_argument("--mano-dim", type=int, default=48)
    parser.add_argument("--hand-dim", type=int, default=22)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    _ = GraspGeneratorHeadModel(
        latent_dim=args.latent_dim,
        mano_dim=args.mano_dim,
        hand_dim=args.hand_dim,
    )


if __name__ == "__main__":
    main()
