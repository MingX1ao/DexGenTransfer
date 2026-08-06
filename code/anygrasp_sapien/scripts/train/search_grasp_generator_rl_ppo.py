from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable


@dataclass(frozen=True)
class SearchTrial:
    learning_rate: float
    clip_coef: float
    target_kl: float
    entropy_coef: float
    residual_anchor_coef: float
    max_grad_norm: float

    @property
    def name(self) -> str:
        return (
            f"lr_{_slug(self.learning_rate)}"
            f"__clip_{_slug(self.clip_coef)}"
            f"__kl_{_slug(self.target_kl)}"
            f"__ent_{_slug(self.entropy_coef)}"
            f"__anchor_{_slug(self.residual_anchor_coef)}"
            f"__grad_{_slug(self.max_grad_norm)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and rank short PPO stability searches for grasp residual RL."
    )
    parser.add_argument("--object-list", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--contact-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robodex-root", default="data/githubRepo/RoboDex")
    parser.add_argument(
        "--dexgraspnet-mesh-root",
        type=Path,
        default=Path("data/githubRepo/DexGraspNet/meshdata"),
    )
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--nproc-per-node", type=int, default=None)
    parser.add_argument("--torchrun", type=Path, default=None)
    parser.add_argument("--sim-backend", default="physx_cpu")
    parser.add_argument("--render-backend", default="sapien_cuda")
    parser.add_argument("--total-updates", type=int, default=5)
    parser.add_argument("--episodes-per-update", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--learning-rates", type=float, nargs="+", default=[1e-5, 2e-5, 5e-5]
    )
    parser.add_argument("--clip-coefs", type=float, nargs="+", default=[0.1, 0.2])
    parser.add_argument("--target-kls", type=float, nargs="+", default=[0.01, 0.02])
    parser.add_argument("--entropy-coefs", type=float, nargs="+", default=[0.01])
    parser.add_argument(
        "--residual-anchor-coefs", type=float, nargs="+", default=[0.01]
    )
    parser.add_argument("--max-grad-norms", type=float, nargs="+", default=[0.5])
    parser.add_argument(
        "--max-trials",
        type=int,
        default=0,
        help="Run only the first N grid entries; zero runs the complete grid.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_args(args)
    trials = build_trials(args)
    if args.max_trials:
        trials = trials[: args.max_trials]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for index, trial in enumerate(trials, start=1):
        trial_dir = args.output_dir / trial.name
        run_dir = trial_dir / "run"
        trial_contract = _trial_contract(args, trial)
        contract_path = trial_dir / "search_trial.json"
        if contract_path.is_file():
            existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing_contract != trial_contract:
                raise ValueError(f"search trial contract changed: {contract_path}")
        existing = summarize_metrics(
            run_dir / "metrics.jsonl",
            target_kl=trial.target_kl,
            expected_updates=args.total_updates,
            configured_update_epochs=args.update_epochs,
        )
        command = build_trial_command(args, trial, trial_dir)
        can_resume = (
            args.skip_existing
            and existing.get("valid_update_sequence", False)
            and 0 < existing.get("completed_updates", 0) < args.total_updates
            and (run_dir / "latest.pt").is_file()
        )
        if can_resume:
            command.extend(("--resume", str(run_dir / "latest.pt")))
        print(f"[trial {index}/{len(trials)}] {trial.name}", flush=True)
        print("[run] " + " ".join(command), flush=True)
        if args.dry_run:
            results.append(
                {"status": "dry_run", "trial": asdict(trial), "command": command}
            )
            continue

        if args.skip_existing and existing.get("complete"):
            result = {"status": "completed", "trial": asdict(trial), **existing}
            results.append(result)
            _write_report(args, trials, results)
            print("[skip] completed metrics already exist", flush=True)
            continue
        if trial_dir.exists() and any(trial_dir.iterdir()) and not can_resume:
            raise ValueError(
                f"trial directory is not empty: {trial_dir}; use --skip-existing "
                "for completed trials or choose a new output directory"
            )

        trial_dir.mkdir(parents=True, exist_ok=True)
        contract_path.write_text(
            json.dumps(trial_contract, indent=2) + "\n", encoding="utf-8"
        )
        started_at = time.perf_counter()
        with (trial_dir / "train.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command,
                cwd=_repo_root(),
                env=_trial_environment(args),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        summary = summarize_metrics(
            run_dir / "metrics.jsonl",
            target_kl=trial.target_kl,
            expected_updates=args.total_updates,
            configured_update_epochs=args.update_epochs,
        )
        status = "completed" if process.returncode == 0 and summary["complete"] else "failed"
        result = {
            "status": status,
            "returncode": process.returncode,
            "elapsed_s": time.perf_counter() - started_at,
            "trial": asdict(trial),
            **summary,
        }
        results.append(result)
        _write_report(args, trials, results)
        print(json.dumps(result, indent=2), flush=True)
        if status == "failed" and not args.continue_on_error:
            raise SystemExit(process.returncode or 1)

    if args.dry_run:
        print(json.dumps(results, indent=2), flush=True)
        return
    report = _write_report(args, trials, results)
    recommendation = report.get("recommendation")
    if recommendation is not None:
        print("[recommended] " + recommendation["name"], flush=True)
        print(json.dumps(recommendation, indent=2), flush=True)


def build_trials(args: argparse.Namespace) -> list[SearchTrial]:
    values: Iterable[tuple[float, ...]] = itertools.product(
        args.learning_rates,
        args.clip_coefs,
        args.target_kls,
        args.entropy_coefs,
        args.residual_anchor_coefs,
        args.max_grad_norms,
    )
    return [SearchTrial(*value) for value in values]


def build_trial_command(
    args: argparse.Namespace, trial: SearchTrial, trial_dir: Path
) -> list[str]:
    train_script = Path(__file__).with_name("train_grasp_generator_rl.py")
    if _process_count(args) == 1:
        command = [sys.executable, str(train_script), "--no-distributed"]
    else:
        command = [
            str(_torchrun_path(args)),
            "--standalone",
            f"--nproc_per_node={_process_count(args)}",
            str(train_script),
            "--distributed",
        ]
    command.extend([
        "--object-list",
        str(args.object_list),
        "--generator-checkpoint",
        str(args.generator_checkpoint),
        "--segmentation-checkpoint",
        str(args.segmentation_checkpoint),
        "--contact-checkpoint",
        str(args.contact_checkpoint),
        "--robodex-root",
        args.robodex_root,
        "--dexgraspnet-mesh-root",
        str(args.dexgraspnet_mesh_root),
        "--sim-backend",
        args.sim_backend,
        "--render-backend",
        args.render_backend,
        "--seed",
        str(args.seed),
        "--total-updates",
        str(args.total_updates),
        "--episodes-per-update",
        str(args.episodes_per_update),
        "--minibatch-size",
        str(args.minibatch_size),
        "--update-epochs",
        str(args.update_epochs),
        "--learning-rate",
        str(trial.learning_rate),
        "--clip-coef",
        str(trial.clip_coef),
        "--target-kl",
        str(trial.target_kl),
        "--entropy-coef",
        str(trial.entropy_coef),
        "--residual-anchor-coef",
        str(trial.residual_anchor_coef),
        "--max-grad-norm",
        str(trial.max_grad_norm),
        "--output-root",
        str(trial_dir),
        "--run-id",
        "run",
    ])
    return command


def summarize_metrics(
    path: Path,
    *,
    target_kl: float,
    expected_updates: int,
    configured_update_epochs: int,
) -> dict[str, Any]:
    rows = _read_metrics(path)
    if not rows:
        return {"complete": False, "completed_updates": 0, "score": None}
    # A search trial owns a fresh directory, so duplicated update IDs indicate a
    # contaminated artifact and must not silently influence model selection.
    update_ids = [int(row["update"]) for row in rows]
    valid_sequence = update_ids == list(range(1, len(rows) + 1))
    episodes = sum(int(row["episodes"]) for row in rows)
    successes = sum(float(row["success_rate"]) * int(row["episodes"]) for row in rows)
    close_count = sum(
        float(row["reward_terms"]["grasp_after_close_bonus"])
        / 2.0
        * int(row["episodes"])
        for row in rows
    )
    collisions = sum(
        int(row.get("failure_counts", {}).get("initial_collision", 0)) for row in rows
    )
    kls = [float(row["metrics"]["losses/approx_kl"]) for row in rows]
    clips = [float(row["metrics"]["losses/clip_fraction"]) for row in rows]
    epochs = [float(row["metrics"]["charts/update_epochs"]) for row in rows]
    early_stops = sum(
        bool(row["metrics"]["charts/kl_early_stop"]) for row in rows
    )
    mean_reward = _weighted_mean(rows, "mean_reward")
    mean_kl = sum(kls) / len(kls)
    kl_excess = sum(max(value / target_kl - 1.0, 0.0) for value in kls) / len(kls)
    mean_clip = sum(clips) / len(clips)
    epoch_fraction = (sum(epochs) / len(epochs)) / configured_update_epochs
    success_rate = successes / episodes
    close_rate = close_count / episodes
    collision_rate = collisions / episodes
    score = (
        2.0 * success_rate
        + 0.5 * close_rate
        - 0.5 * collision_rate
        + 0.05 * mean_reward
        - 1.5 * kl_excess
        - mean_clip
        + 0.25 * epoch_fraction
    )
    return {
        "complete": valid_sequence and len(rows) == expected_updates,
        "valid_update_sequence": valid_sequence,
        "completed_updates": len(rows),
        "episodes": episodes,
        "success_count": successes,
        "success_rate": success_rate,
        "grasp_after_close_rate": close_rate,
        "initial_collision_rate": collision_rate,
        "mean_reward": mean_reward,
        "mean_kl": mean_kl,
        "max_kl": max(kls),
        "mean_clip_fraction": mean_clip,
        "mean_update_epochs": sum(epochs) / len(epochs),
        "kl_early_stop_rate": early_stops / len(rows),
        "score": score,
    }


def _read_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
    return rows


def _write_report(
    args: argparse.Namespace,
    trials: list[SearchTrial],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    completed = [row for row in results if row["status"] == "completed"]
    ranking = sorted(completed, key=lambda row: float(row["score"]), reverse=True)
    report = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "search": {
            "trial_count": len(trials),
            "total_updates": args.total_updates,
            "episodes_per_update": args.episodes_per_update,
            "minibatch_size": args.minibatch_size,
            "update_epochs": args.update_epochs,
            "seed": args.seed,
            "gpu_ids": args.gpu_ids,
            "nproc_per_node": _process_count(args),
            "score_definition": (
                "2*success_rate + 0.5*grasp_after_close_rate "
                "- 0.5*initial_collision_rate + 0.05*mean_reward "
                "- 1.5*mean(max(KL/target_KL-1,0)) - mean_clip_fraction "
                "+ 0.25*mean_update_epoch_fraction"
            ),
        },
        "results": results,
        "ranking": [
            {"rank": index, "name": SearchTrial(**row["trial"]).name, **row}
            for index, row in enumerate(ranking, 1)
        ],
        "recommendation": None,
    }
    if ranking:
        best = ranking[0]
        report["recommendation"] = {
            "name": SearchTrial(**best["trial"]).name,
            "trial": best["trial"],
            "score": best["score"],
            "metrics": {
                key: best[key]
                for key in (
                    "success_rate",
                    "grasp_after_close_rate",
                    "initial_collision_rate",
                    "mean_reward",
                    "mean_kl",
                    "max_kl",
                    "mean_clip_fraction",
                    "mean_update_epochs",
                    "kl_early_stop_rate",
                )
            },
        }
    report_path = args.output_dir / "search_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _weighted_mean(rows: list[dict[str, Any]], key: str) -> float:
    count = sum(int(row["episodes"]) for row in rows)
    return sum(float(row[key]) * int(row["episodes"]) for row in rows) / count


def _trial_contract(args: argparse.Namespace, trial: SearchTrial) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "trial": asdict(trial),
        "object_list": str(args.object_list.resolve()),
        "generator_checkpoint": str(args.generator_checkpoint.resolve()),
        "segmentation_checkpoint": str(args.segmentation_checkpoint.resolve()),
        "contact_checkpoint": str(args.contact_checkpoint.resolve()),
        "robodex_root": str(Path(args.robodex_root).resolve()),
        "dexgraspnet_mesh_root": str(args.dexgraspnet_mesh_root.resolve()),
        "sim_backend": args.sim_backend,
        "render_backend": args.render_backend,
        "total_updates": args.total_updates,
        "episodes_per_update": args.episodes_per_update,
        "minibatch_size": args.minibatch_size,
        "update_epochs": args.update_epochs,
        "seed": args.seed,
        "nproc_per_node": _process_count(args),
    }


def _validate_args(args: argparse.Namespace) -> None:
    if args.total_updates <= 0 or args.episodes_per_update <= 0:
        raise ValueError("updates and episodes per update must be positive")
    if args.minibatch_size <= 0 or args.update_epochs <= 0:
        raise ValueError("minibatch size and update epochs must be positive")
    if args.max_trials < 0:
        raise ValueError("max trials cannot be negative")
    if not _gpu_ids(args):
        raise ValueError("--gpu-ids must contain at least one GPU")
    if args.nproc_per_node is not None and args.nproc_per_node <= 0:
        raise ValueError("--nproc-per-node must be positive")
    if _process_count(args) > len(_gpu_ids(args)):
        raise ValueError("nproc per node cannot exceed the number of GPU IDs")
    for name in ("learning_rates", "clip_coefs", "target_kls", "max_grad_norms"):
        values = getattr(args, name)
        if not values or any(value <= 0.0 for value in values):
            raise ValueError(f"--{name.replace('_', '-')} values must be positive")
    for name in ("entropy_coefs", "residual_anchor_coefs"):
        values = getattr(args, name)
        if not values or any(value < 0.0 for value in values):
            raise ValueError(f"--{name.replace('_', '-')} values cannot be negative")
    if any(not 0.0 < value < 1.0 for value in args.clip_coefs):
        raise ValueError("clip coefficients must be between zero and one")


def _trial_environment(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(_gpu_ids(args))
    env.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")
    code_root = str(_repo_root() / "code")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = code_root if not existing else code_root + os.pathsep + existing
    return env


def _gpu_ids(args: argparse.Namespace) -> list[str]:
    return [value.strip() for value in args.gpu_ids.split(",") if value.strip()]


def _process_count(args: argparse.Namespace) -> int:
    return args.nproc_per_node or len(_gpu_ids(args))


def _torchrun_path(args: argparse.Namespace) -> Path:
    return args.torchrun or Path(sys.executable).with_name("torchrun")


def _slug(value: float) -> str:
    return f"{value:.8g}".replace("-", "m").replace(".", "p").replace("+", "")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


if __name__ == "__main__":
    main()
