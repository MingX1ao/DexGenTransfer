from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import queue
import random
import sys
import traceback
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_CODE_ROOT = Path(__file__).resolve().parents[3]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from collect_vgn_pybullet_rollout import (
    add_rollout_arguments,
    collect_one_rollout_with_policy,
    object_id_from_urdf,
    resolve_model_path,
    resolve_object_id,
    resolve_object_urdfs,
)
from contact_adapter.dataset.object_eligibility import (
    ObjectEligibilityConfig,
    build_object_eligibility,
)
from contact_adapter.policies.vgn_policy import VGNPolicy
from tqdm import tqdm


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect a batch of VGN/PyBullet rollout episodes."
    )
    add_rollout_arguments(parser)
    parser.set_defaults(seed=None, episode_index=None)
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
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of parallel object workers. Overrides --workers-per-gpu.",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=4,
        help="Workers to launch per GPU when --gpu-ids is set.",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Comma-separated GPU ids assigned round-robin to workers, e.g. 0,1,2,3.",
    )
    parser.add_argument(
        "--object-eligibility-path",
        type=Path,
        default=None,
        help=(
            "Path for object eligibility JSON. Defaults to "
            "<output-root>/object_eligibility.json."
        ),
    )
    parser.add_argument(
        "--min-eligible-success-episodes",
        type=int,
        default=None,
        help=(
            "Minimum successful episodes for an object to be eligible for "
            "current testing/dataset builds. Defaults to ceil(num-success / 2)."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    max_attempts = _validate_args(args)
    object_urdfs = resolve_object_urdfs(args)
    if object_urdfs is None:
        object_urdfs = (None,)
    jobs = _make_object_jobs(args, object_urdfs, max_attempts)
    _validate_unique_object_ids(jobs)

    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    num_workers = _resolve_num_workers(
        args.num_workers,
        args.workers_per_gpu,
        len(jobs),
        gpu_ids,
    )
    tqdm.write(
        f"Batch collection: objects={len(jobs)} workers={num_workers} "
        f"gpu_ids={','.join(gpu_ids) if gpu_ids else 'inherit'} "
        f"workers_per_gpu={args.workers_per_gpu if gpu_ids else 'n/a'}"
    )
    if num_workers <= 1:
        results = _run_sequential(jobs, max_attempts=max_attempts)
    else:
        results = _run_parallel(
            jobs,
            max_attempts=max_attempts,
            num_workers=num_workers,
            gpu_ids=gpu_ids,
        )

    total_saved = sum(int(result["saved"]) for result in results)
    failures = [result for result in results if not result["ok"]]
    eligibility = _write_object_eligibility(args)
    tqdm.write(
        f"Done. Saved {total_saved} successful episodes across {len(jobs)} objects."
    )
    tqdm.write(
        "Object eligibility: "
        f"{eligibility['num_eligible_objects']} eligible, "
        f"{eligibility['num_excluded_objects']} excluded, "
        f"min_success={eligibility['min_success_episodes']}"
    )
    if failures:
        messages = [_failure_message(result, args.num_success) for result in failures]
        raise RuntimeError("; ".join(messages))


def _validate_args(args: argparse.Namespace) -> int:
    if args.num_success <= 0:
        raise ValueError("--num-success must be positive")
    max_attempts = args.max_attempts
    if max_attempts is None:
        max_attempts = 5 * args.num_success
    if max_attempts <= 0:
        raise ValueError("--max-attempts must be positive")
    if args.num_workers is not None and args.num_workers <= 0:
        raise ValueError("--num-workers must be positive")
    if args.workers_per_gpu <= 0:
        raise ValueError("--workers-per-gpu must be positive")
    if args.object_urdf_dir is not None and args.object_id is not None:
        raise ValueError("--object-id cannot be used with --object-urdf-dir")
    if (
        args.min_eligible_success_episodes is not None
        and args.min_eligible_success_episodes <= 0
    ):
        raise ValueError("--min-eligible-success-episodes must be positive")
    return int(max_attempts)


def _make_object_jobs(
    args: argparse.Namespace,
    object_urdfs: tuple[Path | None, ...],
    max_attempts: int,
) -> list[dict[str, Any]]:
    rng = random.SystemRandom() if args.seed is None else random.Random(int(args.seed))
    jobs: list[dict[str, Any]] = []
    for object_index, object_urdf in enumerate(object_urdfs):
        object_args = copy.copy(args)
        if object_urdf is not None:
            object_args.object_urdf = object_urdf
            object_args.object_urdf_dir = None
            if object_args.object_id is None:
                object_args.object_id = object_id_from_urdf(object_urdf)
        object_id = resolve_object_id(object_args)
        object_args.object_id = object_id
        if args.start_seed is not None:
            object_args.start_seed = int(args.start_seed) + object_index * max_attempts
            rng_seed = None
        else:
            object_args.start_seed = None
            rng_seed = rng.randrange(1, 2**31 - 1)
        jobs.append(
            {
                "object_index": object_index,
                "object_id": object_id,
                "args": object_args,
                "rng_seed": rng_seed,
            }
        )
    return jobs


def _validate_unique_object_ids(jobs: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for job in jobs:
        object_id = str(job["object_id"])
        if object_id in seen:
            duplicates.add(object_id)
        seen.add(object_id)
    if duplicates:
        raise ValueError(f"duplicate object ids would write the same collection: {sorted(duplicates)}")


def _run_sequential(
    jobs: list[dict[str, Any]],
    *,
    max_attempts: int,
) -> list[dict[str, Any]]:
    first_args = jobs[0]["args"]
    policy = VGNPolicy(
        resolve_model_path(first_args.model, first_args.vgn_repo.resolve())
    )
    results: list[dict[str, Any]] = []
    for job in tqdm(jobs, desc="objects", leave=False):
        tqdm.write(
            f"Object {job['object_index'] + 1}/{len(jobs)}: "
            f"object_id={job['object_id']} collection_id={job['object_id']}"
        )
        rng = _job_rng(job)
        saved, attempted = _collect_for_object(
            job["args"],
            policy=policy,
            num_success=first_args.num_success,
            max_attempts=max_attempts,
            rng=rng,
            progress_queue=None,
            show_progress=True,
        )
        results.append(_collection_result(job, saved=saved, attempted=attempted))
    return results


def _run_parallel(
    jobs: list[dict[str, Any]],
    *,
    max_attempts: int,
    num_workers: int,
    gpu_ids: tuple[str, ...],
) -> list[dict[str, Any]]:
    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    progress_queue = ctx.Queue()
    for job in jobs:
        task_queue.put(job)
    for _ in range(num_workers):
        task_queue.put(None)

    workers: list[mp.Process] = []
    for worker_index in range(num_workers):
        gpu_id = gpu_ids[worker_index % len(gpu_ids)] if gpu_ids else None
        process = ctx.Process(
            target=_worker_main,
            args=(
                worker_index,
                gpu_id,
                task_queue,
                result_queue,
                progress_queue,
                max_attempts,
            ),
        )
        process.start()
        workers.append(process)

    results: list[dict[str, Any]] = []
    attempts = 0
    successes = 0
    total_successes = sum(int(job["args"].num_success) for job in jobs)
    attempts_bar = tqdm(total=max_attempts * len(jobs), desc="attempts", leave=False)
    successes_bar = tqdm(total=total_successes, desc="successes", leave=False)
    objects_bar = tqdm(total=len(jobs), desc="objects", leave=False)
    try:
        while len(results) < len(jobs):
            try:
                message = progress_queue.get(timeout=0.2)
                if message["type"] == "start":
                    tqdm.write(
                        f"worker {message['worker_index']} "
                        f"gpu={message['gpu_id'] or 'inherit'} "
                        f"object_id={message['object_id']}"
                    )
                elif message["type"] == "attempt":
                    attempts += 1
                    attempts_bar.update(1)
                    if message["saved"]:
                        successes += 1
                        successes_bar.update(1)
                    attempts_bar.set_postfix(
                        saved=successes,
                        failed=attempts - successes,
                    )
            except queue.Empty:
                pass

            while True:
                try:
                    result = result_queue.get_nowait()
                except queue.Empty:
                    break
                results.append(result)
                objects_bar.update(1)
                if result["ok"]:
                    tqdm.write(
                        f"{result['object_id']}: saved "
                        f"{result['saved']}/{result['num_success']} "
                        f"after {result['attempted']} attempts"
                    )
                else:
                    tqdm.write(
                        f"{result['object_id']}: incomplete "
                        f"{result['saved']}/{result['num_success']} "
                        f"after {result['attempted']} attempts"
                    )

            if not any(process.is_alive() for process in workers) and len(results) < len(jobs):
                raise RuntimeError("all workers exited before reporting all object results")
    finally:
        attempts_bar.close()
        successes_bar.close()
        objects_bar.close()
        for process in workers:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join()
    return results


def _worker_main(
    worker_index: int,
    gpu_id: str | None,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    progress_queue: mp.Queue,
    max_attempts: int,
) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    policy: VGNPolicy | None = None
    while True:
        job = task_queue.get()
        if job is None:
            return
        try:
            progress_queue.put(
                {
                    "type": "start",
                    "worker_index": worker_index,
                    "gpu_id": gpu_id,
                    "object_id": job["object_id"],
                }
            )
            if policy is None:
                args = job["args"]
                policy = VGNPolicy(
                    resolve_model_path(args.model, args.vgn_repo.resolve())
                )
            saved, attempted = _collect_for_object(
                job["args"],
                policy=policy,
                num_success=job["args"].num_success,
                max_attempts=max_attempts,
                rng=_job_rng(job),
                progress_queue=progress_queue,
                show_progress=False,
            )
            result_queue.put(_collection_result(job, saved=saved, attempted=attempted))
        except Exception as exc:
            result_queue.put(
                _result(
                    job,
                    saved=0,
                    attempted=0,
                    error=f"worker {worker_index}: {exc}\n{traceback.format_exc()}",
                )
            )


def _collect_for_object(
    args: argparse.Namespace,
    *,
    policy: VGNPolicy,
    num_success: int,
    max_attempts: int,
    rng: random.Random,
    progress_queue: Any | None,
    show_progress: bool,
) -> tuple[int, int]:
    saved = 0
    attempted = 0
    last_error: str | None = None
    used_seeds: set[int] = set()
    progress = tqdm(
        total=max_attempts,
        desc=f"{args.object_id or 'object'} attempts",
        leave=False,
        disable=not show_progress,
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
            try:
                episode_dir = collect_one_rollout_with_policy(args, policy=policy)
            except Exception as exc:
                episode_dir = None
                last_error = (
                    f"seed={attempt_seed} sample_id={args.sample_id}: "
                    f"{exc.__class__.__name__}: {exc}"
                )
            attempted += 1
            was_saved = episode_dir is not None
            if was_saved:
                saved += 1
            progress.update(1)
            progress.set_postfix(saved=saved, failed=attempted - saved)
            if progress_queue is not None:
                progress_queue.put(
                    {
                        "type": "attempt",
                        "object_id": args.object_id,
                        "saved": was_saved,
                    }
                )
            # elif was_saved:
            #     tqdm.write(f"saved {saved}/{num_success}: {episode_dir}")
    finally:
        progress.close()
    args.last_rollout_error = last_error
    return saved, attempted


def _job_rng(job: dict[str, Any]) -> random.Random:
    rng_seed = job["rng_seed"]
    if rng_seed is None:
        return random.Random(0)
    return random.Random(int(rng_seed))


def _result(
    job: dict[str, Any],
    *,
    saved: int,
    attempted: int,
    error: str | None,
) -> dict[str, Any]:
    num_success = int(job["args"].num_success)
    return {
        "object_id": job["object_id"],
        "saved": int(saved),
        "attempted": int(attempted),
        "num_success": num_success,
        "ok": error is None and int(saved) >= num_success,
        "error": error,
    }


def _collection_result(
    job: dict[str, Any],
    *,
    saved: int,
    attempted: int,
) -> dict[str, Any]:
    num_success = int(job["args"].num_success)
    error = (
        getattr(job["args"], "last_rollout_error", None)
        if int(saved) < num_success
        else None
    )
    return _result(job, saved=saved, attempted=attempted, error=error)


def _failure_message(result: dict[str, Any], num_success: int) -> str:
    message = (
        f"{result['object_id']}: saved "
        f"{result['saved']}/{num_success} after {result['attempted']} attempts"
    )
    if result.get("error"):
        message = f"{message}; error: {result['error']}"
    return message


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


def _parse_gpu_ids(value: str | None) -> tuple[str, ...]:
    if value is None or not value.strip():
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _resolve_num_workers(
    requested: int | None,
    workers_per_gpu: int,
    num_jobs: int,
    gpu_ids: tuple[str, ...],
) -> int:
    if requested is not None:
        return min(int(requested), num_jobs)
    if gpu_ids:
        return min(len(gpu_ids) * int(workers_per_gpu), num_jobs)
    return num_jobs


def _sample_id(prefix: str, object_id: str | None, seed: int) -> str:
    if object_id:
        return f"{prefix}_{object_id}_{seed:010d}"
    return f"{prefix}_{seed:010d}"


def _write_object_eligibility(args: argparse.Namespace) -> dict[str, Any]:
    min_success = (
        int(args.min_eligible_success_episodes)
        if args.min_eligible_success_episodes is not None
        else int(math.ceil(float(args.num_success) / 2.0))
    )
    config = ObjectEligibilityConfig(
        raw_root=args.output_root.resolve(),
        output_path=(
            args.object_eligibility_path.resolve()
            if args.object_eligibility_path is not None
            else None
        ),
        min_success_episodes=min_success,
        target_success_episodes=int(args.num_success),
    )
    return build_object_eligibility(config)


if __name__ == "__main__":
    main()
