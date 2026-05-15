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

### Utility Modules

- [utils/contact_math.py](./utils/contact_math.py)
  Computes aligned distance from object points to hand points and converts the
  result into an object-side contact heatmap with `exp(-D / tau)`.

- [utils/kinematics_module.py](./utils/kinematics_module.py)
  Loads a hand URDF, parses visual meshes into per-link point clouds, reads
  joint limits, and runs differentiable forward kinematics to produce batched
  hand points.

- [utils/loss_module.py](./utils/loss_module.py)
  Defines contact loss, penetration loss, joint-limit loss, joint-prior loss,
  pose-prior loss, and the combined weighted total loss.

- [utils/contact_objective.py](./utils/contact_objective.py)
  Builds contact-loss weights that emphasize touched vertices, high-contact
  vertices, and target top-k vertices.

- [utils/contact_metrics.py](./utils/contact_metrics.py)
  Computes per-candidate contact-quality metrics such as touched-MSE, top-k
  overlap, high-contact recall, and heatmap correlation.

- [utils/object_sdf.py](./utils/object_sdf.py)
  Builds a regular-grid signed-distance volume from an object mesh and provides
  differentiable SDF queries with `torch.nn.functional.grid_sample`.

- [utils/optimizer_loop.py](./utils/optimizer_loop.py)
  Connects the current modules into a single-sample multi-start optimization
  loop for GRAB and selects the best final candidate. This is the current
  end-to-end baseline entry for optimization logic.

- [utils/optimizer_metrics.py](./utils/optimizer_metrics.py)
  Combines contact metrics, penetration, self-collision, and joint-limit terms
  into per-candidate evaluation summaries and selection scores.

- [utils/init_sampling.py](./utils/init_sampling.py)
  Samples geometry-only multi-start hand poses and tiles them across multiple
  hand joint seeds.

- [utils/hand_model_specs.py](./utils/hand_model_specs.py)
  Stores a registry of hand-model specifications, including contact-surface
  metadata, explicit per-link contact-point keep fractions, and named
  joint-seed presets. Shadow Hand is the first registered implementation.

- [utils/optimization_export.py](./utils/optimization_export.py)
  Exports optimization artifacts and metadata.

- [utils/init_sampling_export.py](./utils/init_sampling_export.py)
  Exports initialization candidates, preview scenes, and metadata.

- [utils/export_utils.py](./utils/export_utils.py)
  Shared point-cloud and heatmap-color helpers used by headless exporters.

- [utils/cli_utils.py](./utils/cli_utils.py)
  Shared CLI helpers for run-directory creation, device resolution, and config
  parsing.

- [utils/contactmap_dataset.py](./utils/contactmap_dataset.py)
  Loads GRAB samples from `data/contactmap/GRAB/data_extract` and returns the
  canonical sample interface used by the rest of the baseline.

- [utils/validation.py](./utils/validation.py)
  Shared input-validation helpers for torch tensors, numpy arrays, devices,
  scalar arguments, and shape conventions.

### Entrypoint

- [run_single_grab_optimization.py](./run_single_grab_optimization.py)
  Runs single-sample GRAB optimization and exports `raw_data.npz`,
  `scene_points.ply`, and `metadata.json`.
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
- Best-candidate selection using contact-quality metrics in addition to total loss
- Headless export of optimization artifacts
- Device selection with `--device auto|cpu|cuda`

What is not implemented yet:

- Benchmark runner over many GRAB samples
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

Sample geometry-only initial poses:

```bash
python code/offline_baseline/sample_initial_grab_poses.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --joint-seeds relaxed-open,half-closed,pinch-like
```

This sampler does not use `target_heatmap`. It samples only global translation
and rotation, and tiles candidates across explicit joint seeds. By default it
applies a 180-degree flip of the local hand `z` axis before aligning the hand
toward the object.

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
- `utils/kinematics_module.py` consumes these values directly and does not keep
  fallback defaults.
