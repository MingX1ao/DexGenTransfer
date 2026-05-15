# Offline Baseline

This directory contains the current implementation of the offline
differentiable dexterous-grasp baseline described in [plan.md](./plan.md).

The baseline currently targets GRAB object-side contact maps and builds a
single-sample multi-start optimization loop from:

1. GRAB contact-map loading
2. Hand kinematics from URDF
3. Object-side aligned-distance contact prediction
4. Object SDF construction and SDF query
5. Loss computation
6. Geometry-only multi-start initialization
7. Gradient-based optimization with best-candidate selection
8. Contact-quality evaluation and headless visualization export

## Working Assumption

Run commands from the repository root:

```text
/home/junhao_wang/Gripper-Hand-Adapter
```

Paths inside this directory are written relative to the repository root.

Use this Python interpreter:

```text
/home/junhao_wang/miniconda3/envs/GripperHandAdapter/bin/python
```

## Directory Structure

### Core Modules

- [utils/contactmap_dataset.py](./utils/contactmap_dataset.py)
  Loads GRAB samples from `data/contactmap/GRAB/data_extract` into the canonical
  sample interface used by the rest of the baseline.

- [utils/init_sampling.py](./utils/init_sampling.py)
  Samples geometry-only multi-start hand poses, enforces initial object
  clearance, and tiles candidates across named joint seeds.

- [utils/optimization.py](./utils/optimization.py)
  Runs the single-sample multi-start optimization loop and selects the best
  final candidate.

### Supporting Modules

- [utils/contact.py](./utils/contact.py)
  Computes aligned distance, predicted object-side contact heatmaps, contact
  loss weights, contact-quality metrics, and final candidate selection metrics.

- [utils/kinematics.py](./utils/kinematics.py)
  Loads a hand URDF, parses visual meshes into per-link point clouds, reads
  joint limits, and runs differentiable forward kinematics to produce batched
  hand points.

- [utils/losses.py](./utils/losses.py)
  Defines contact loss, penetration loss, joint-limit loss, joint-prior loss,
  pose-prior loss, and the combined weighted total loss.

- [utils/object_sdf.py](./utils/object_sdf.py)
  Builds a regular-grid signed-distance volume from an object mesh and provides
  differentiable SDF queries with `torch.nn.functional.grid_sample`.

- [utils/hand_model_specs.py](./utils/hand_model_specs.py)
  Stores a registry of hand-model specifications, including contact-surface
  metadata, explicit per-link contact-point keep fractions, and named
  joint-seed presets. Keep this separate from kinematics so additional hands can
  be registered without editing URDF/FK code.

- [utils/export.py](./utils/export.py)
  Exports initialization candidates, optimization artifacts, preview scenes, and
  metadata.

- [utils/cli_utils.py](./utils/cli_utils.py)
  Shared CLI helpers for run-directory creation, device resolution, and config
  parsing.

- [utils/validation.py](./utils/validation.py)
  Shared input-validation helpers for torch tensors, numpy arrays, devices,
  scalar arguments, and shape conventions.

### Entrypoint

- [run_single_grab_optimization.py](./run_single_grab_optimization.py)
  Runs single-sample GRAB optimization and exports `raw_data.npz`,
  `scene_points.ply`, and `metadata.json`.
- [benchmark_grab_optimization.py](./benchmark_grab_optimization.py)
  Runs the same optimizer over a configurable set of GRAB samples and writes
  one `metrics.jsonl` row per sample plus aggregate `summary.json`.
- [sample_initial_grab_poses.py](./sample_initial_grab_poses.py)
  Samples geometry-only initial hand poses for one GRAB object and exports
  candidate tensors plus a preview scene.

## Data Assumptions

### GRAB Contact Maps

The current implementation assumes GRAB contact-map exports under:

```text
data/contactmap/GRAB/data_extract/
```

Each sample directory should contain:

```text
contact_heatmap.ply
contact_stats.npz
summary.json
```

### GRAB Object Meshes

The SDF module expects the original GRAB object meshes to be extracted under:

```text
data/contactmap/GRAB/contact_meshes/
```

The `mesh_source` field inside the GRAB export is treated as a path relative to:

```text
data/contactmap/GRAB/
```

### Hand Assets

Hand URDF files and related mesh assets are expected under:

```text
data/HandsAndObejects/hands/
```

The current smoke-tested hand model is:

```text
data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf
```

## Dependencies

The current implementation expects these libraries to be available in the
active environment:

- `numpy`
- `torch`
- `trimesh`
- `rtree`
- `pytorch_kinematics`

If a required library is missing, install that library directly. The code does
not include handwritten fallback implementations for missing dependencies.

## Current Scope

What is implemented:

- GRAB canonical dataset loader
- Aligned-distance contact heatmap computation
- URDF-based hand kinematics
- Mesh-based object SDF construction and query
- Loss computation
- Geometry-only multi-start initialization with multiple joint-shape seeds
- Best-candidate selection using contact-quality metrics, collision terms,
  joint-limit violation, and total loss
- Headless benchmark runner over configurable GRAB sample indices
- Headless export of optimization artifacts
- Device selection with `--device auto|cpu|cuda`

What is not implemented yet:

- DexGraspNet adapter
- Training/evaluation configuration system

## Basic Usage

Run one GRAB sample:

```bash
python code/offline_baseline/run_single_grab_optimization.py \
  --grab-root data/contactmap/GRAB/data_extract
```

Run on GPU explicitly:

```bash
python code/offline_baseline/run_single_grab_optimization.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --device cuda
```

`--device auto` is the default and prefers CUDA when available.

Control the multi-start candidate count explicitly:

```bash
python code/offline_baseline/run_single_grab_optimization.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --num-candidates 64 \
  --init-random-seed 0
```

Control joint-shape seeds and contact weighting explicitly:

```bash
python code/offline_baseline/run_single_grab_optimization.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --init-joint-seeds relaxed-open,half-closed,pinch-like \
  --high-contact-threshold 0.5 \
  --high-contact-weight 4.0 \
  --topk-ratio 0.05 \
  --topk-weight 4.0
```

Run a headless benchmark over explicit GRAB sample indices:

```bash
python code/offline_baseline/benchmark_grab_optimization.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --sample-indices 0,10,60 \
  --benchmark-name smoke
```

Run a consecutive benchmark slice:

```bash
python code/offline_baseline/benchmark_grab_optimization.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --start-index 0 \
  --max-samples 8
```

Sample geometry-only initial poses:

```bash
python code/offline_baseline/sample_initial_grab_poses.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --joint-seeds relaxed-open,half-closed,pinch-like
```

This sampler does not use `target_heatmap`. It samples only global translation
and rotation, and tiles candidates across explicit joint seeds. By default it
places the hand outside selected object-surface anchors, aligns the hand's
local grasp direction toward the anchor, and uses a small fixed set of wrist
roll angles around that object-facing axis. Roll angles are de-duplicated while
preserving order.

## Best Pose Selection

The optimizer keeps all initialization candidates in one batch and updates
their translation, global rotation, and joint state in parallel. After the last
optimization step, the exported pose is the candidate with the lowest
`selection_score`, not necessarily the candidate with the lowest raw
`total_loss`.

The current selection score is:

```text
selection_score =
  1.0  * contact_mse_touched
- 1.0  * high_contact_recall
- 1.0  * topk_overlap
+ 0.25 * penetration_mean
+ 0.25 * self_collision_loss
+ 1.0  * joint_limit_violation
+ 0.25 * total_loss
```

Lower `selection_score` is better. Terms with a plus sign are penalties; terms
with a minus sign are rewards.

Candidate metric meanings:

- `contact_mse`: mean squared error between predicted and target object-side
  contact heatmaps over all sampled object points. Lower is better.
- `contact_mse_touched`: mean squared error restricted to target points with
  nonzero GRAB contact. Lower is better.
- `topk_overlap`: fraction of target top-k contact points that also appear in
  the predicted top-k contact set. Higher is better.
- `high_contact_recall`: fraction of high-contact target points recovered by
  the predicted top-k contact set. Higher is better.
- `heatmap_correlation`: Pearson correlation between predicted and target
  heatmaps. Higher is better.
- `penetration_mean`: mean positive SDF penetration depth over hand collision
  points. Lower is better.
- `penetration_ratio`: fraction of hand collision points with positive SDF
  penetration. Lower is better.
- `self_collision_loss`: pairwise hand self-collision penalty between
  non-exempt collision-point link pairs. Lower is better.
- `joint_limit_violation`: squared violation of URDF joint limits. Lower is
  better.
- `total_loss`: weighted training objective used during gradient-based
  optimization. Lower is better.
- `selection_score`: final scalar used to choose `best_candidate_index`.
  Lower is better.

The selected candidate index, selected joint seed, all per-candidate metrics,
and all per-candidate loss values are written under `multi_start` in
`metadata.json`.

## Export Notes

The runnable optimization script exports:

- `scene_points.ply`
- `raw_data.npz`
- `metadata.json`

- In optimization exports, object points are colored by GRAB ground-truth
  `contact_frequency`.
- In optimization exports, green hand points are contact-capable hand surface
  points and blue hand points are collision-only points.
- This means the object colors in the exported scene are reference supervision,
  not the predicted contact heatmap.
- `raw_data.npz` contains sampled optimization tensors, full object-side
  reference arrays, and sampled prediction error.
- `metadata.json` records run arguments, contact-objective settings,
  multi-start seed labels, per-candidate metrics, history, and the resolved
  execution device.
- The pose prior is centered on each sampled initial pose, so it regularizes
  drift without pulling object-facing initializations back toward the world
  origin.

The benchmark script creates a timestamped benchmark directory under
`--output-root` with:

- `metrics.jsonl`: one row per sample with final losses, final candidate
  metrics, selected seed label, object/sample IDs, paths, and run config.
- `summary.json`: mean, median, min, and max aggregates for contact fit,
  penetration, self-collision, joint-limit, and selection metrics.
- `run_config.json`: dataset, optimization, and output settings for the run.

The initialization-sampling script exports a separate `scene_points.ply` where:

- Object points are colored uniformly in gray.
- Green hand points are contact-capable hand surface points.
- Blue hand points are collision-only hand surface points.
- No target heatmap is used or visualized in this export.

## Hand Spec Notes

Per-hand contact-surface policy now lives in
[utils/hand_model_specs.py](./utils/hand_model_specs.py).

- `contact_point_keep_fractions` controls how aggressively each link keeps the
  cavity-facing subset after palm-side filtering and normal-based ranking.
- The keep-fraction map must enumerate every link in `contact_link_names`
  exactly. Missing or extra entries are treated as hard errors.
- `utils/kinematics.py` consumes these values directly and does not keep
  fallback defaults.
