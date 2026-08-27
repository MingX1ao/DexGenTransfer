"""LeRobot demonstration loading and demo-state resets required by PPO."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from gripper2dex.utils.paths import demo_path


def _sort_paths(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda path: (path.parent.as_posix(), path.name))


def _resolve_input_paths(data_path: str) -> list[Path]:
    resolved_data_path = demo_path(data_path)
    if resolved_data_path is None:
        raise ValueError("Demo path cannot be None.")
    if any(char in resolved_data_path for char in "*?[]"):
        paths = [Path(path).expanduser().resolve() for path in glob.glob(resolved_data_path)]
        if not paths:
            raise FileNotFoundError(f"Demo path glob did not match any files: {resolved_data_path}")
        return list(dict.fromkeys(_sort_paths(paths)))

    path = Path(resolved_data_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Demo path does not exist: {resolved_data_path}")
    return [path.resolve()]


def _is_lerobot_dataset_root(path: Path) -> bool:
    return path.is_dir() and (path / "meta" / "info.json").exists() and (path / "data").exists()


def _find_ancestor_lerobot_root(path: Path) -> Optional[Path]:
    current = path if path.is_dir() else path.parent
    for candidate in (current, *current.parents):
        if _is_lerobot_dataset_root(candidate):
            return candidate.resolve()
    return None


def resolve_lerobot_dataset_roots(data_path: str) -> list[Path]:
    roots: list[Path] = []
    for candidate in _resolve_input_paths(data_path):
        ancestor = _find_ancestor_lerobot_root(candidate)
        if ancestor is not None:
            roots.append(ancestor)
            continue
        if candidate.is_dir():
            for info_path in candidate.rglob("meta/info.json"):
                root = info_path.parent.parent.resolve()
                if _is_lerobot_dataset_root(root):
                    roots.append(root)
    return list(dict.fromkeys(_sort_paths(roots)))


def _import_pyarrow() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "PyArrow is required to read the LeRobot demonstrations."
        ) from exc
    return pq


def _feature_flat_dim(feature: dict[str, Any]) -> int:
    shape = tuple(int(dim) for dim in feature.get("shape", ()))
    return 1 if not shape else int(np.prod(shape, dtype=np.int64))


@dataclass(frozen=True)
class _EnvStateField:
    category: str
    name: str
    tail_shape: tuple[int, ...]


def _group_flat_env_state_names(
    flat_names: Sequence[str],
) -> tuple[tuple[_EnvStateField, tuple[tuple[tuple[int, ...], int], ...]], ...]:
    field_order: list[tuple[str, str]] = []
    grouped: dict[tuple[str, str], list[tuple[tuple[int, ...], int]]] = {}
    for column, raw_name in enumerate(flat_names):
        parts = str(raw_name).split(".")
        if len(parts) < 2:
            raise RuntimeError(f"Malformed environment-state name: {raw_name}")
        field_key = (parts[0], parts[1])
        if field_key not in grouped:
            field_order.append(field_key)
            grouped[field_key] = []
        grouped[field_key].append((tuple(int(part) for part in parts[2:]), column))

    result = []
    for category, name in field_order:
        entries = grouped[(category, name)]
        if len(entries) == 1 and entries[0][0] == ():
            tail_shape: tuple[int, ...] = ()
        else:
            rank = max(len(indices) for indices, _ in entries)
            shape = [0] * rank
            for indices, _ in entries:
                if len(indices) != rank:
                    raise RuntimeError(f"Inconsistent environment-state rank for {category}.{name}")
                for axis, index in enumerate(indices):
                    shape[axis] = max(shape[axis], index + 1)
            tail_shape = tuple(shape)
        result.append((_EnvStateField(category, name, tail_shape), tuple(entries)))
    return tuple(result)


def _env_state_keys(flat_names: Sequence[str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    grouped: dict[str, list[str]] = {}
    for field, _ in _group_flat_env_state_names(flat_names):
        grouped.setdefault(field.category, []).append(field.name)
    return tuple((category, tuple(names)) for category, names in grouped.items())


def _unflatten_env_state_batch(
    flat_values: np.ndarray,
    flat_names: Sequence[str],
) -> dict[str, dict[str, np.ndarray]]:
    values = np.asarray(flat_values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(flat_names):
        raise RuntimeError(
            "Environment-state values do not match metadata names: "
            f"values={values.shape}, names={len(flat_names)}"
        )

    state: dict[str, dict[str, np.ndarray]] = {}
    for field, entries in _group_flat_env_state_names(flat_names):
        state.setdefault(field.category, {})
        if not field.tail_shape:
            state[field.category][field.name] = values[:, entries[0][1]]
            continue
        output = np.zeros((values.shape[0], *field.tail_shape), dtype=np.float32)
        for indices, column in entries:
            output[(slice(None), *indices)] = values[:, column]
        if output.ndim >= 2 and output.shape[1] == 1:
            output = np.squeeze(output, axis=1)
        state[field.category][field.name] = output
    return state


def format_dim_counts(dim_counts: dict[tuple[int, int], int]) -> str:
    if not dim_counts:
        return "none"
    return ", ".join(
        f"obs/action={obs_dim}/{act_dim} ({count} trajectories)"
        for (obs_dim, act_dim), count in sorted(dim_counts.items())
    )


@dataclass
class LoadedDemoDataset:
    data_path: str
    source_paths: list[Path]
    matched_source_paths: list[Path] = field(default_factory=list)
    mismatched_dim_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    matched_bc_trajectories: int = 0
    matched_reset_trajectories: int = 0
    missing_env_states_trajectories: int = 0
    mismatched_reset_state_keys: int = 0
    bc_obs: Optional[torch.Tensor] = None
    bc_actions: Optional[torch.Tensor] = None
    reset_obs: Optional[torch.Tensor] = None
    reset_env_states: Optional[dict[str, dict[str, torch.Tensor]]] = None
    demo_progress: Optional[torch.Tensor] = None

    @property
    def num_bc_samples(self) -> int:
        return 0 if self.bc_obs is None else int(self.bc_obs.shape[0])

    @property
    def num_reset_samples(self) -> int:
        return 0 if self.reset_obs is None else int(self.reset_obs.shape[0])


def load_demo_dataset(
    data_path: str,
    *,
    expected_obs_dim: int,
    expected_act_dim: int,
    load_bc_data: bool = False,
    load_reset_states: bool = False,
) -> LoadedDemoDataset:
    roots = resolve_lerobot_dataset_roots(data_path)
    if not roots:
        raise RuntimeError(f"No LeRobot dataset roots found from path: {data_path}")

    pq = _import_pyarrow()
    dataset = LoadedDemoDataset(data_path=data_path, source_paths=roots)
    bc_observations: list[np.ndarray] = []
    bc_actions: list[np.ndarray] = []
    reset_observations: list[np.ndarray] = []
    reset_progress: list[np.ndarray] = []
    reset_states: dict[str, dict[str, list[np.ndarray]]] = {}
    expected_state_keys: Optional[tuple[tuple[str, tuple[str, ...]], ...]] = None

    for root in roots:
        info = json.loads((root / "meta" / "info.json").read_text())
        features = info.get("features", {})
        observation_feature = features.get("observation.state")
        action_feature = features.get("action")
        if observation_feature is None or action_feature is None:
            raise RuntimeError(f"Dataset {root} is missing observation.state or action.")

        obs_dim = _feature_flat_dim(observation_feature)
        act_dim = _feature_flat_dim(action_feature)
        episode_hint = max(1, int(info.get("total_episodes", 0) or 0))
        if (obs_dim, act_dim) != (expected_obs_dim, expected_act_dim):
            dataset.mismatched_dim_counts[(obs_dim, act_dim)] = episode_hint
            continue

        state_feature = features.get("observation.environment_state")
        state_names = list(state_feature.get("names") or []) if state_feature else []
        parquet_paths = sorted((root / "data").rglob("*.parquet"))
        if not parquet_paths:
            continue

        columns = ["episode_index", "frame_index", "action", "observation.state"]
        if load_reset_states and state_feature is not None:
            columns.append("observation.environment_state")
        table = pq.read_table(parquet_paths, columns=columns).to_pydict()
        raw_episode_indices = np.asarray(table.get("episode_index", []), dtype=np.int64)
        if not raw_episode_indices.size:
            continue
        raw_frame_indices = np.asarray(table.get("frame_index", []), dtype=np.int64)
        if raw_frame_indices.size != raw_episode_indices.size:
            raw_frame_indices = np.arange(raw_episode_indices.size, dtype=np.int64)
        order = np.lexsort((raw_frame_indices, raw_episode_indices))
        episode_indices = raw_episode_indices[order]
        observations = np.asarray([table["observation.state"][i] for i in order], dtype=np.float32)
        actions = np.asarray([table["action"][i] for i in order], dtype=np.float32)

        flat_states = None
        root_state_keys = None
        if load_reset_states:
            if state_feature is None or not state_names:
                dataset.missing_env_states_trajectories += len(np.unique(episode_indices))
            else:
                flat_states = np.asarray(
                    [table["observation.environment_state"][i] for i in order],
                    dtype=np.float32,
                )
                root_state_keys = _env_state_keys(state_names)
                if expected_state_keys is None:
                    expected_state_keys = root_state_keys
                    reset_states = {
                        category: {name: [] for name in names}
                        for category, names in expected_state_keys
                    }
                elif root_state_keys != expected_state_keys:
                    dataset.mismatched_reset_state_keys += len(np.unique(episode_indices))
                    root_state_keys = None

        root_matched = False
        for episode_id in np.unique(episode_indices):
            mask = episode_indices == int(episode_id)
            episode_obs = observations[mask]
            episode_actions = actions[mask]
            if not len(episode_obs) or not len(episode_actions):
                continue
            if load_bc_data:
                bc_observations.append(episode_obs)
                bc_actions.append(episode_actions)
                dataset.matched_bc_trajectories += 1
                root_matched = True
            if load_reset_states and flat_states is not None and root_state_keys is not None:
                episode_state = _unflatten_env_state_batch(flat_states[mask], state_names)
                for category, names in root_state_keys:
                    for name in names:
                        reset_states[category][name].append(episode_state[category][name])
                reset_observations.append(episode_obs)
                reset_progress.append(
                    np.linspace(0.0, 1.0, num=len(episode_obs), endpoint=True, dtype=np.float32)
                )
                dataset.matched_reset_trajectories += 1
                root_matched = True
        if root_matched:
            dataset.matched_source_paths.append(root)

    if load_bc_data:
        if not bc_observations:
            raise RuntimeError(
                f"No BC samples matched dimensions {expected_obs_dim}/{expected_act_dim}."
            )
        dataset.bc_obs = torch.from_numpy(np.concatenate(bc_observations)).float()
        dataset.bc_actions = torch.from_numpy(np.concatenate(bc_actions)).float()

    if load_reset_states:
        if not reset_observations or not reset_states:
            raise RuntimeError(
                f"No reset states matched dimensions {expected_obs_dim}/{expected_act_dim}."
            )
        dataset.reset_obs = torch.from_numpy(np.concatenate(reset_observations)).float()
        dataset.demo_progress = torch.from_numpy(np.concatenate(reset_progress)).float()
        dataset.reset_env_states = {
            category: {
                name: torch.from_numpy(np.concatenate(values)).float()
                for name, values in fields.items()
            }
            for category, fields in reset_states.items()
        }
    return dataset


class DemoStateInitializer:
    def __init__(
        self,
        *,
        reset_env_states: dict[str, dict[str, torch.Tensor]],
        reset_obs: Optional[torch.Tensor] = None,
        demo_progress: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        init_prob: float = 1.0,
        min_prob: float = 0.0,
        decay: bool = True,
        decay_steps: int = 1,
        curriculum_mode: str = "uniform",
        curriculum_start_frac: float = 0.2,
        curriculum_steps: int = 1,
    ):
        self.reset_env_states = reset_env_states
        self.reset_obs = reset_obs
        self.demo_progress = demo_progress
        self.rng = np.random.default_rng(seed)
        self.init_prob = float(init_prob)
        self.min_prob = float(min_prob)
        self.decay = bool(decay)
        self.decay_steps = max(1, int(decay_steps))
        self.curriculum_mode = str(curriculum_mode).strip().lower()
        self.curriculum_start_frac = float(np.clip(curriculum_start_frac, 0.0, 1.0))
        self.curriculum_steps = max(1, int(curriculum_steps))
        self.current_prob = float(np.clip(self.init_prob, 0.0, 1.0))
        self.current_min_progress = 0.0
        self.num_samples = next(
            int(values.shape[0])
            for fields in self.reset_env_states.values()
            for values in fields.values()
        )
        if self.curriculum_mode not in {"uniform", "progress"}:
            raise ValueError(f"Unsupported demo-init curriculum: {self.curriculum_mode}")
        if self.curriculum_mode == "progress":
            if self.demo_progress is None or len(self.demo_progress) != self.num_samples:
                raise ValueError("Progress curriculum requires one progress value per reset state.")
            progress = np.asarray(self.demo_progress.detach().cpu(), dtype=np.float32)
            self.sorted_sample_inds = np.argsort(progress, kind="stable")
            self.sorted_demo_progress = progress[self.sorted_sample_inds]
        else:
            self.sorted_sample_inds = None
            self.sorted_demo_progress = None

    def set_train_progress(self, global_step: int) -> None:
        if self.decay:
            fraction = min(max(global_step / self.decay_steps, 0.0), 1.0)
            self.current_prob = float(np.clip(max(self.min_prob, self.init_prob * (1.0 - fraction)), 0.0, 1.0))
        else:
            self.current_prob = float(np.clip(self.init_prob, 0.0, 1.0))
        if self.curriculum_mode == "progress":
            fraction = min(max(global_step / self.curriculum_steps, 0.0), 1.0)
            visible = self.curriculum_start_frac + fraction * (1.0 - self.curriculum_start_frac)
            self.current_min_progress = float(np.clip(1.0 - visible, 0.0, 1.0))

    def get_current_prob(self) -> float:
        return self.current_prob

    def get_current_curriculum_min_progress(self) -> float:
        return self.current_min_progress

    def _sample_indices(self, count: int) -> np.ndarray:
        if self.curriculum_mode != "progress":
            return self.rng.integers(0, self.num_samples, size=count, dtype=np.int64)
        start = int(np.searchsorted(self.sorted_demo_progress, self.current_min_progress, side="left"))
        eligible = self.sorted_sample_inds[start:]
        if not eligible.size:
            eligible = self.sorted_sample_inds[-1:]
        return eligible[self.rng.integers(0, len(eligible), size=count, dtype=np.int64)]

    def build_reset_options(
        self,
        *,
        device: torch.device,
        num_envs: int,
        options: Optional[dict] = None,
    ) -> dict:
        merged = {} if options is None else dict(options)
        if "reset_to_env_states" in merged:
            return merged
        env_idx = merged.get("env_idx")
        batch_size = num_envs if env_idx is None else int(torch.as_tensor(env_idx).numel())
        if self.current_prob <= 0.0:
            return merged
        mask = (
            np.ones(batch_size, dtype=bool)
            if self.current_prob >= 1.0
            else self.rng.random(batch_size) < self.current_prob
        )
        if not mask.any():
            return merged
        sample_inds = torch.as_tensor(self._sample_indices(int(mask.sum())), dtype=torch.long)
        selected_env_idx = (
            torch.arange(batch_size, dtype=torch.long)
            if env_idx is None
            else torch.as_tensor(env_idx, dtype=torch.long).view(-1)
        )[torch.as_tensor(mask)]
        env_states = {
            category: {
                name: (
                    values.index_select(0, sample_inds).squeeze(1)
                    if values.ndim >= 2 and values.shape[1] == 1
                    else values.index_select(0, sample_inds)
                ).to(device=device, non_blocking=True)
                for name, values in fields.items()
            }
            for category, fields in self.reset_env_states.items()
        }
        payload = {"env_states": env_states}
        if self.reset_obs is not None:
            payload["obs"] = self.reset_obs.index_select(0, sample_inds).to(device=device, non_blocking=True)
        merged["env_idx"] = selected_env_idx.to(device=device)
        merged["reset_to_env_states"] = payload
        return merged


class DemoInitManiSkillVectorEnv(ManiSkillVectorEnv):
    def __init__(self, *args, demo_state_initializer: Optional[DemoStateInitializer] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.demo_state_initializer = demo_state_initializer

    def reset(self, *, seed=None, options=None):
        if self.demo_state_initializer is None:
            return super().reset(seed=seed, options=options)
        base_options = {} if options is None else dict(options)
        demo_options = self.demo_state_initializer.build_reset_options(
            device=self.base_env.device,
            num_envs=self.num_envs,
            options=base_options,
        )
        if "reset_to_env_states" not in demo_options:
            return super().reset(seed=seed, options=base_options)
        base_idx = base_options.get("env_idx")
        demo_idx = demo_options.get("env_idx")
        base_count = self.num_envs if base_idx is None else int(torch.as_tensor(base_idx).numel())
        demo_count = 0 if demo_idx is None else int(torch.as_tensor(demo_idx).numel())
        if demo_count == base_count:
            return super().reset(seed=seed, options=demo_options)
        super().reset(seed=seed, options=base_options)
        return super().reset(seed=None, options=demo_options)
