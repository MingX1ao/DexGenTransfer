from __future__ import annotations

import argparse
import contextlib
import copy
import json
import multiprocessing as mp
import os
import queue
import random
import sys
import traceback
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from collect_vgn_pybullet_batch import (
    _parse_gpu_ids,
    _resolve_num_workers,
    _sample_id,
    _validate_unique_object_ids,
)
from collect_vgn_pybullet_rollout import (
    collect_one_rollout_with_policy as collect_vgn_gripper_rollout,
)
from collect_vgn_pybullet_rollout import object_id_from_urdf, resolve_model_path
from collect_vgn_shadow_hand_rollout import (
    DEFAULT_BACKGROUND_RGB,
    DEFAULT_CAMERA_IDS,
    DEFAULT_TAKEOVER_EXECUTION_STEPS,
    collect_one_rollout_with_components as collect_shadow_hand_rollout,
)
from contact_adapter.adapter.contact_prior import ContactCVAEPrior
from contact_adapter.policies.vgn_policy import VGNPolicy
from tqdm import tqdm


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run paired trials comparing original VGN+gripper against "
            "VGN-triggered Shadow Hand adapter rollouts."
        )
    )
    parser.add_argument("--vgn-repo", type=Path, default=Path("data/githubRepo/vgn"))
    parser.add_argument("--model", type=Path, default=Path("data/models/vgn_conv.pth"))
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/contact_adapter/vgn_vs_shadow_hand_comparison"),
    )
    parser.add_argument("--scene", choices=("pile", "packed"), default="packed")
    parser.add_argument("--object-set", type=str, default="blocks")
    parser.add_argument("--object-urdf", type=Path, default=None)
    parser.add_argument("--object-urdf-dir", type=Path, default=None)
    parser.add_argument("--object-id", type=str, default=None)
    parser.add_argument("--object-count", type=int, default=1)
    parser.add_argument("--num-trials", type=int, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--start-seed", type=int, default=None)
    parser.add_argument("--sample-id-prefix", type=str, default="paired_vgn_shadow")
    parser.add_argument("--tsdf-view-count", type=int, default=6)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--camera-fps-hz", type=float, default=15)
    parser.add_argument("--robot-state-hz", type=float, default=60)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--contact-decode-mode",
        choices=("prior-mean", "prior-sample"),
        default="prior-mean",
    )
    parser.add_argument("--contact-prior-num-points", type=int, default=4096)
    parser.add_argument("--contact-prior-crop-radius-m", type=float, default=0.20)
    parser.add_argument("--contact-prior-seed", type=int, default=0)
    parser.add_argument("--takeover-steps", type=int, default=25)
    parser.add_argument("--takeover-learning-rate", type=float, default=3e-2)
    parser.add_argument("--takeover-max-residual-m", type=float, default=0.04)
    parser.add_argument("--takeover-target-count", type=int, default=64)
    parser.add_argument("--takeover-execution-steps", type=int, default=DEFAULT_TAKEOVER_EXECUTION_STEPS)
    parser.add_argument("--takeover-trigger-offset-m", type=float, default=0.12)
    parser.add_argument("--trigger-width-threshold-m", type=float, default=1e-4)
    parser.add_argument("--vgn-close-width-m", type=float, default=0.0)
    parser.add_argument("--lift-distance-m", type=float, default=0.10)
    parser.add_argument("--lift-time-s", type=float, default=2.5)
    parser.add_argument("--max-lift-seconds", type=float, default=2.5)
    parser.add_argument("--success-min-lift-m", type=float, default=0.03)
    parser.add_argument("--success-max-object-displacement-m", type=float, default=0.20)
    parser.add_argument("--success-max-hand-object-distance-m", type=float, default=0.16)
    parser.add_argument("--export-failures", action="store_true")
    parser.add_argument("--sim-gui", action="store_true")
    parser.add_argument(
        "--show-native-output",
        action="store_true",
        help="Show PyBullet/VGN native stdout/stderr from worker processes.",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--gpu-ids", type=str, default=None)
    parser.add_argument(
        "--comparison-path",
        type=Path,
        default=None,
        help=(
            "Path for comparison JSON. Defaults to "
            "<output-root>/comparison_success_rates.json."
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    _validate_args(args)
    object_urdfs = _resolve_object_urdfs(args)
    jobs = _make_object_jobs(args, object_urdfs)
    _validate_unique_object_ids(jobs)

    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    num_workers = _resolve_num_workers(
        args.num_workers,
        args.workers_per_gpu,
        len(jobs),
        gpu_ids,
    )
    tqdm.write(
        f"Paired comparison: objects={len(jobs)} trials_per_object={args.num_trials} "
        f"workers={num_workers} gpu_ids={','.join(gpu_ids) if gpu_ids else 'inherit'}"
    )
    if num_workers <= 1:
        results = _run_sequential(jobs)
    else:
        results = _run_parallel(jobs, num_workers=num_workers, gpu_ids=gpu_ids)

    summary = _write_comparison_summary(args, results)
    tqdm.write(
        "Comparison success rates: "
        f"vgn={summary['overall']['vgn_gripper_success_rate']:.4f} "
        f"adapter={summary['overall']['shadow_hand_success_rate']:.4f} "
        f"delta={summary['overall']['adapter_minus_vgn_success_rate']:.4f} "
        f"path={summary['output_path']}"
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.num_trials <= 0:
        raise ValueError("--num-trials must be positive")
    if args.num_workers is not None and args.num_workers <= 0:
        raise ValueError("--num-workers must be positive")
    if args.workers_per_gpu <= 0:
        raise ValueError("--workers-per-gpu must be positive")
    if args.object_urdf is not None and args.object_urdf_dir is not None:
        raise ValueError("--object-urdf and --object-urdf-dir are mutually exclusive")
    if args.object_urdf is None and args.object_urdf_dir is None:
        raise ValueError("one of --object-urdf or --object-urdf-dir is required")
    if args.object_urdf_dir is not None and args.object_id is not None:
        raise ValueError("--object-id cannot be used with --object-urdf-dir")


def _resolve_object_urdfs(args: argparse.Namespace) -> tuple[Path, ...]:
    if args.object_urdf is not None:
        urdf = args.object_urdf.resolve()
        if not urdf.is_file() or urdf.suffix != ".urdf":
            raise ValueError(f"--object-urdf must be a .urdf file: {urdf}")
        return (urdf,)
    root = args.object_urdf_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"--object-urdf-dir must be a directory: {root}")
    urdfs = tuple(sorted(path.resolve() for path in root.rglob("*.urdf")))
    if not urdfs:
        raise ValueError(f"no .urdf files found under --object-urdf-dir: {root}")
    return urdfs


def _make_object_jobs(
    args: argparse.Namespace,
    object_urdfs: tuple[Path, ...],
) -> list[dict[str, Any]]:
    rng = random.SystemRandom() if args.seed is None else random.Random(int(args.seed))
    jobs: list[dict[str, Any]] = []
    for object_index, object_urdf in enumerate(object_urdfs):
        object_id = args.object_id or object_id_from_urdf(object_urdf)
        if args.start_seed is not None:
            seeds = [
                int(args.start_seed) + object_index * int(args.num_trials) + trial_index
                for trial_index in range(int(args.num_trials))
            ]
        else:
            used: set[int] = set()
            seeds = []
            while len(seeds) < int(args.num_trials):
                seed = rng.randrange(1, 2**31 - 1)
                if seed in used:
                    continue
                used.add(seed)
                seeds.append(seed)
        jobs.append(
            {
                "object_index": object_index,
                "object_id": object_id,
                "object_urdf": object_urdf,
                "args": args,
                "seeds": seeds,
            }
        )
    return jobs


def _run_sequential(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    components = _load_components(jobs[0]["args"])
    results: list[dict[str, Any]] = []
    for job in tqdm(jobs, desc="objects", leave=False):
        tqdm.write(
            f"Object {job['object_index'] + 1}/{len(jobs)}: "
            f"object_id={job['object_id']}"
        )
        results.append(_run_object_trials(job, components=components, show_progress=True))
    return results


def _run_parallel(
    jobs: list[dict[str, Any]],
    *,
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
            args=(worker_index, gpu_id, task_queue, result_queue, progress_queue),
        )
        process.start()
        workers.append(process)

    results: list[dict[str, Any]] = []
    trials = 0
    total_trials = sum(len(job["seeds"]) for job in jobs)
    trial_bar = tqdm(total=total_trials, desc="paired trials", leave=False)
    object_bar = tqdm(total=len(jobs), desc="objects", leave=False)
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
                elif message["type"] == "trial":
                    trials += 1
                    trial_bar.update(1)
                    trial_bar.set_postfix(done=trials)
            except queue.Empty:
                pass

            while True:
                try:
                    result = result_queue.get_nowait()
                except queue.Empty:
                    break
                results.append(result)
                object_bar.update(1)
                rates = result["rates"]
                tqdm.write(
                    f"{result['object_id']}: "
                    f"vgn={rates['vgn_gripper_success_rate']:.3f} "
                    f"adapter={rates['shadow_hand_success_rate']:.3f} "
                    f"delta={rates['adapter_minus_vgn_success_rate']:.3f}"
                )

            if not any(process.is_alive() for process in workers) and len(results) < len(jobs):
                raise RuntimeError("all workers exited before reporting all object results")
    finally:
        trial_bar.close()
        object_bar.close()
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
) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    _configure_native_output(job_args=None)
    components: dict[str, Any] | None = None
    while True:
        job = task_queue.get()
        if job is None:
            return
        _configure_native_output(job_args=job["args"])
        try:
            progress_queue.put(
                {
                    "type": "start",
                    "worker_index": worker_index,
                    "gpu_id": gpu_id,
                    "object_id": job["object_id"],
                }
            )
            if components is None:
                components = _load_components(job["args"])
            result = _run_object_trials(
                job,
                components=components,
                show_progress=False,
                progress_queue=progress_queue,
            )
            result_queue.put(result)
        except Exception as exc:
            result_queue.put(
                {
                    "object_id": job["object_id"],
                    "trials": [],
                    "rates": _empty_rates(0),
                    "error": f"worker {worker_index}: {exc}\n{traceback.format_exc()}",
                }
            )


def _load_components(args: argparse.Namespace) -> dict[str, Any]:
    with _suppress_native_output(enabled=not bool(args.show_native_output)):
        policy = VGNPolicy(resolve_model_path(args.model, args.vgn_repo.resolve()))
        contact_prior = ContactCVAEPrior(
            args.contact_checkpoint.resolve(),
            device=args.device,
            decode_mode=args.contact_decode_mode,
            num_points=args.contact_prior_num_points,
            crop_radius_m=args.contact_prior_crop_radius_m,
            seed=args.contact_prior_seed,
        )
    return {"policy": policy, "contact_prior": contact_prior}


def _run_object_trials(
    job: dict[str, Any],
    *,
    components: dict[str, Any],
    show_progress: bool,
    progress_queue: Any | None = None,
) -> dict[str, Any]:
    args = job["args"]
    trials: list[dict[str, Any]] = []
    progress = tqdm(
        total=len(job["seeds"]),
        desc=f"{job['object_id']} paired trials",
        leave=False,
        disable=not show_progress,
    )
    try:
        for trial_index, seed in enumerate(job["seeds"]):
            baseline_args = _trial_args(
                args,
                object_id=job["object_id"],
                object_urdf=job["object_urdf"],
                seed=seed,
                trial_index=trial_index,
                method="vgn_gripper",
            )
            adapter_args = _trial_args(
                args,
                object_id=job["object_id"],
                object_urdf=job["object_urdf"],
                seed=seed,
                trial_index=trial_index,
                method="shadow_hand",
            )
            with _suppress_native_output(enabled=not bool(args.show_native_output)):
                vgn_episode = collect_vgn_gripper_rollout(
                    baseline_args,
                    policy=components["policy"],
                )
                adapter_episode = collect_shadow_hand_rollout(
                    adapter_args,
                    policy=components["policy"],
                    contact_prior=components["contact_prior"],
                )
            trial = {
                "trial_index": int(trial_index),
                "seed": int(seed),
                "vgn_gripper_success": _episode_success(vgn_episode),
                "shadow_hand_success": _episode_success(adapter_episode),
                "vgn_gripper_episode": (
                    vgn_episode.as_posix() if vgn_episode is not None else None
                ),
                "shadow_hand_episode": (
                    adapter_episode.as_posix() if adapter_episode is not None else None
                ),
            }
            trials.append(trial)
            progress.update(1)
            progress.set_postfix(
                vgn=sum(1 for item in trials if item["vgn_gripper_success"]),
                hand=sum(1 for item in trials if item["shadow_hand_success"]),
            )
            if progress_queue is not None:
                progress_queue.put(
                    {
                        "type": "trial",
                        "object_id": job["object_id"],
                        "trial_index": trial_index,
                    }
                )
    finally:
        progress.close()
    return {
        "object_id": job["object_id"],
        "object_urdf": job["object_urdf"].as_posix(),
        "trials": trials,
        "rates": _rates_from_trials(trials),
        "error": None,
    }


def _trial_args(
    args: argparse.Namespace,
    *,
    object_id: str,
    object_urdf: Path,
    seed: int,
    trial_index: int,
    method: str,
) -> argparse.Namespace:
    trial_args = copy.copy(args)
    trial_args.object_urdf = object_urdf
    trial_args.object_urdf_dir = None
    trial_args.object_name = object_id
    trial_args.object_id = object_id
    trial_args.collection_id = object_id
    trial_args.episode_index = None
    trial_args.camera_ids = ",".join(DEFAULT_CAMERA_IDS)
    trial_args.background_rgb = ",".join(str(value) for value in DEFAULT_BACKGROUND_RGB)
    trial_args.seed = int(seed)
    trial_args.sample_id = _sample_id(
        f"{args.sample_id_prefix}_{method}",
        object_id,
        int(seed),
    )
    if method == "vgn_gripper":
        trial_args.output_root = args.output_root.resolve() / "vgn_gripper"
        trial_args.robot_model = "panda_arm_hand"
        trial_args.robot_urdf = None
        trial_args.use_full_arm = True
    elif method == "shadow_hand":
        trial_args.output_root = args.output_root.resolve() / "shadow_hand_adapter"
    else:
        raise ValueError(f"unknown method: {method}")
    return trial_args


def _configure_native_output(job_args: argparse.Namespace | None) -> None:
    if job_args is not None and bool(getattr(job_args, "show_native_output", False)):
        return
    os.environ.setdefault("PYBULLET_HIDE_BUILD_TIME", "1")


@contextlib.contextmanager
def _suppress_native_output(*, enabled: bool):
    if not enabled:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        try:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


def _episode_success(episode_dir: Path | None) -> bool:
    if episode_dir is None:
        return False
    episode_json = episode_dir / "episode.json"
    if not episode_json.is_file():
        return True
    try:
        payload = json.loads(episode_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    return bool(payload.get("success", payload.get("next.success", True)))


def _rates_from_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(trials)
    if count == 0:
        return _empty_rates(0)
    vgn_successes = sum(1 for trial in trials if trial["vgn_gripper_success"])
    hand_successes = sum(1 for trial in trials if trial["shadow_hand_success"])
    vgn_rate = float(vgn_successes / count)
    hand_rate = float(hand_successes / count)
    both_success = sum(
        1
        for trial in trials
        if trial["vgn_gripper_success"] and trial["shadow_hand_success"]
    )
    hand_only = sum(
        1
        for trial in trials
        if trial["shadow_hand_success"] and not trial["vgn_gripper_success"]
    )
    vgn_only = sum(
        1
        for trial in trials
        if trial["vgn_gripper_success"] and not trial["shadow_hand_success"]
    )
    both_fail = count - both_success - hand_only - vgn_only
    return {
        "num_trials": int(count),
        "vgn_gripper_successes": int(vgn_successes),
        "shadow_hand_successes": int(hand_successes),
        "vgn_gripper_success_rate": vgn_rate,
        "shadow_hand_success_rate": hand_rate,
        "adapter_minus_vgn_success_rate": float(hand_rate - vgn_rate),
        "both_success": int(both_success),
        "shadow_hand_only_success": int(hand_only),
        "vgn_gripper_only_success": int(vgn_only),
        "both_fail": int(both_fail),
    }


def _empty_rates(num_trials: int) -> dict[str, Any]:
    return {
        "num_trials": int(num_trials),
        "vgn_gripper_successes": 0,
        "shadow_hand_successes": 0,
        "vgn_gripper_success_rate": 0.0,
        "shadow_hand_success_rate": 0.0,
        "adapter_minus_vgn_success_rate": 0.0,
        "both_success": 0,
        "shadow_hand_only_success": 0,
        "vgn_gripper_only_success": 0,
        "both_fail": 0,
    }


def _write_comparison_summary(
    args: argparse.Namespace,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    output_path = (
        args.comparison_path.resolve()
        if args.comparison_path is not None
        else args.output_root.resolve() / "comparison_success_rates.json"
    )
    per_object = sorted(results, key=lambda item: str(item["object_id"]))
    all_trials = [
        trial
        for result in per_object
        for trial in result.get("trials", [])
    ]
    overall = _rates_from_trials(all_trials)
    object_vgn_rates = [
        float(result["rates"]["vgn_gripper_success_rate"])
        for result in per_object
        if result["rates"]["num_trials"] > 0
    ]
    object_hand_rates = [
        float(result["rates"]["shadow_hand_success_rate"])
        for result in per_object
        if result["rates"]["num_trials"] > 0
    ]
    mean_vgn = (
        float(sum(object_vgn_rates) / len(object_vgn_rates))
        if object_vgn_rates
        else 0.0
    )
    mean_hand = (
        float(sum(object_hand_rates) / len(object_hand_rates))
        if object_hand_rates
        else 0.0
    )
    payload = {
        "schema_version": "contact_adapter_vgn_vs_shadow_hand_comparison_v0",
        "output_path": output_path.as_posix(),
        "output_root": args.output_root.resolve().as_posix(),
        "vgn_gripper_output_root": (args.output_root.resolve() / "vgn_gripper").as_posix(),
        "shadow_hand_output_root": (
            args.output_root.resolve() / "shadow_hand_adapter"
        ).as_posix(),
        "num_objects": len(per_object),
        "num_trials_per_object": int(args.num_trials),
        "overall": overall,
        "mean_by_object": {
            "vgn_gripper_success_rate": mean_vgn,
            "shadow_hand_success_rate": mean_hand,
            "adapter_minus_vgn_success_rate": float(mean_hand - mean_vgn),
        },
        "per_object": per_object,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    main()
