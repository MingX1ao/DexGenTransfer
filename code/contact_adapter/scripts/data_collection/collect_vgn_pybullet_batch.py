from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_CODE_ROOT = Path(__file__).resolve().parents[3]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from collect_vgn_pybullet_rollout import (
    add_rollout_arguments,
    collect_one_rollout_with_policy,
    resolve_object_id,
    resolve_object_urdfs,
    resolve_model_path,
)
from contact_adapter.policies.vgn_policy import VGNPolicy
from tqdm import tqdm


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect a batch of VGN/PyBullet rollout episodes."
    )
    add_rollout_arguments(parser)
    parser.set_defaults(seed=None)
    parser.add_argument(
        "--num-success",
        type=int,
        required=True,
        help="Number of successful episodes to save per object.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum rollout attempts per object. Defaults to 5 * num-success.",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=None,
        help="Use deterministic sequential seeds starting here. By default seeds are random.",
    )
    parser.add_argument(
        "--sample-id-prefix",
        type=str,
        default="vgn_pybullet",
        help="Prefix for generated sample ids.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.num_success <= 0:
        raise ValueError("--num-success must be positive")
    max_attempts = args.max_attempts
    if max_attempts is None:
        max_attempts = 5 * args.num_success
    if max_attempts <= 0:
        raise ValueError("--max-attempts must be positive")
    if args.object_urdf_dir is not None and args.object_id is not None:
        raise ValueError("--object-id cannot be used with --object-urdf-dir")

    vgn_repo = args.vgn_repo.resolve()
    policy = VGNPolicy(resolve_model_path(args.model, vgn_repo))

    object_urdfs = resolve_object_urdfs(args)
    if object_urdfs is None:
        object_urdfs = (None,)

    total_saved = 0
    rng = random.SystemRandom() if args.seed is None else random.Random(int(args.seed))
    for object_index, object_urdf in enumerate(
        tqdm(object_urdfs, desc="objects", leave=False),
    ):
        object_args = copy.copy(args)
        if object_urdf is not None:
            object_args.object_urdf = object_urdf
            object_args.object_urdf_dir = None
            if object_args.object_id is None:
                object_args.object_id = object_urdf.stem
        object_id = resolve_object_id(object_args)
        object_args.object_id = object_id
        tqdm.write(
            f"Object {object_index + 1}/{len(object_urdfs)}: "
            f"object_id={object_id} collection_id={object_id}"
        )
        saved, attempted = _collect_for_object(
            object_args,
            policy=policy,
            num_success=args.num_success,
            max_attempts=max_attempts,
            rng=rng,
        )
        total_saved += saved
        if saved < args.num_success:
            raise RuntimeError(
                f"{object_id}: saved {saved}/{args.num_success} successful "
                f"episodes after {attempted} attempts"
            )
    tqdm.write(
        f"Done. Saved {total_saved} successful episodes across {len(object_urdfs)} objects."
    )


def _collect_for_object(
    args: argparse.Namespace,
    *,
    policy: VGNPolicy,
    num_success: int,
    max_attempts: int,
    rng: random.Random,
) -> tuple[int, int]:
    saved = 0
    attempted = 0
    used_seeds: set[int] = set()
    progress = tqdm(
        total=max_attempts,
        desc=f"{args.object_id or 'object'} attempts",
        leave=False,
    )
    try:
        while saved < num_success and attempted < max_attempts:
            attempt_seed = _next_seed(args, attempted, rng=rng, used_seeds=used_seeds)
            args.seed = attempt_seed
            args.sample_id = _sample_id(
                args.sample_id_prefix,
                args.object_id,
                attempt_seed,
            )
            episode_dir = collect_one_rollout_with_policy(args, policy=policy)
            attempted += 1
            progress.update(1)
            if episode_dir is None:
                progress.set_postfix(saved=saved, failed=attempted - saved)
                continue
            saved += 1
            progress.set_postfix(saved=saved, failed=attempted - saved)
            tqdm.write(f"saved {saved}/{num_success}: {episode_dir}")
    finally:
        progress.close()
    return saved, attempted


def _next_seed(
    args: argparse.Namespace,
    attempt_index: int,
    *,
    rng: random.Random,
    used_seeds: set[int],
) -> int:
    if args.start_seed is not None:
        return int(args.start_seed) + attempt_index
    while True:
        seed = rng.randrange(1, 2**31 - 1)
        if seed not in used_seeds:
            used_seeds.add(seed)
            return seed


def _sample_id(prefix: str, object_id: str | None, seed: int) -> str:
    if object_id:
        return f"{prefix}_{object_id}_{seed:010d}"
    return f"{prefix}_{seed:010d}"


if __name__ == "__main__":
    main()
