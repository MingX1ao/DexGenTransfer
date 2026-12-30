"""Paths shared by PPO training, demonstrations and checkpoints."""

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
STORAGE_ROOT = Path(os.environ.get("ROBODEX_STORAGE_ROOT", REPO_ROOT)).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("ROBODEX_DATA_ROOT", STORAGE_ROOT / "data")).expanduser().resolve()
RUNS_ROOT = Path(os.environ.get("ROBODEX_RUNS_ROOT", STORAGE_ROOT / "runs")).expanduser().resolve()


def runs_path(*parts: str) -> str:
    return str(RUNS_ROOT.joinpath(*parts))


def resolve_path(root: Path, path: str | None) -> str | None:
    return None if path is None else str(root / Path(path).expanduser())
