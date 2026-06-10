# Contact Adapter

Current focus: gripper-policy simulation rollout collection for local,
gripper-conditioned hand-adapter data.

## Layout

- `interfaces/`: shared contracts for gripper policies, simulator backends, and
  rollout records.
- `policies/`: gripper policy adapters, currently VGN.
- `backends/`: simulator backends, currently VGN/PyBullet.
- `dataset/`: raw rollout export schema, derived dataset builder, eligibility,
  and audit utilities.
- `scripts/`: CLI entry points for asset preparation, rollout collection, and
  training dataset management.
- `docs/`: active plan plus environment setup notes and requirement files.

## Usage Examples

Run package imports from the repository root:

```bash
PYTHONPATH=code python -c "from contact_adapter.interfaces.policy import PolicyInterface"
```

Data collection commands live under `scripts/`:

- `collect_vgn_pybullet_rollout.py`: collects one successful VGN/PyBullet
  rollout episode with camera trajectory, gripper TCP trajectory, contact
  events, MP4 videos, split array shards, robot joint states, and PLY point
  clouds. The documented default collection path uses the Panda arm+hand model;
  hand-only rollout is kept as a debug mode. Failed grasps are skipped.
- `collect_vgn_pybullet_batch.py`: repeats the same rollout collection until a
  requested number of successful episodes has been saved for each object. When
  an object URDF directory is provided, each URDF gets its own collection named
  by that URDF's object id. At the end of a batch run, it writes
  `object_eligibility.json` under the output root. By default, an object is
  eligible for current testing and dataset builds when it has at least
  `ceil(--num-success / 2)` successful episodes.

Collect one successful VGN/PyBullet rollout episode with the Panda arm+hand:

```bash
/data/home/wjh/miniforge3/envs/vgn/bin/python \
  code/contact_adapter/scripts/collect_vgn_pybullet_rollout.py \
  --vgn-repo data/githubRepo/vgn \
  --use-full-arm \
  --output-root outputs/contact_adapter \
  --sample-id cli_smoke_000 \
  --scene pile \
  --object-set blocks \
  --object-count 1 \
  --seed 17 \
  --camera-ids top,wrist \
  --background-rgb 70,105,130
```

Collect successful rollout episodes for every object URDF in a folder:

```bash
/data/home/wjh/miniforge3/envs/vgn/bin/python \
  code/contact_adapter/scripts/collect_vgn_pybullet_batch.py \
  --vgn-repo data/githubRepo/vgn \
  --output-root /mnt/ceph3/wjh/outputs/contact_adapter \
  --object-urdf-dir data/HandsAndObejects/object/sim_assets \
  --num-success 100 \
  --max-attempts 500 \
  --workers-per-gpu 4 \
  --gpu-ids 0,1,2,3,4 \
  --scene packed \
  --object-count 1 \
  --camera-ids top,wrist \
  --background-rgb 70,105,130
```

Collection directories are named by `object_id`. For a single `--object-urdf`,
the default `object_id` is read from the standard sim asset `metadata.json`;
otherwise it falls back to the asset directory name, then the URDF filename
stem. For `--object-urdf-dir`, the batch script scans `*.urdf` recursively and
saves each object's episodes under `outputs/contact_adapter/<object_id>/`.
The default asset root is `data/HandsAndObejects/object/sim_assets`, which also
contains the migrated VGN block objects. Random seeds are drawn from the system
random source by default; pass `--start-seed` only when deterministic sequential
seeds are needed. `--num-workers` runs different objects in parallel; each
object is still collected by only one worker so episode numbering remains
simple. `--gpu-ids` assigns GPUs to workers round-robin via `CUDA_VISIBLE_DEVICES`.

Each successful rollout writes a new `episode_XXXXXX/`. Failed grasps are
skipped and do not append `episodes.jsonl`. The default documented
configuration uses the full Panda arm, records a fixed top camera, a wrist
camera that follows the gripper TCP, and an image-only overview camera for
checking the whole arm. Add `--hand-only` only for hand-only debug collection.
The background color is gray so white objects remain visible in headless
exports.

Batch collection also writes:

```text
outputs/contact_adapter/object_eligibility.json
```

This file records each object's successful episode count, `eligible_object_ids`,
and `excluded_object_ids`. Objects below the threshold are treated as unsuitable
for the current gripper policy and are filtered out by the derived dataset
builder by default. Use `--min-eligible-success-episodes` during batch
collection to override the default threshold, or run
`manage_training_dataset.py eligibility` on an existing raw collection to
regenerate the file.

The resulting layout is:

```text
outputs/contact_adapter/<object_id>/
  collection.json
  episodes.jsonl
  episode_000000/
    episode.json
    arrays/
      candidates.npz
      contacts.npz
      cameras.npz
      robot.npz
      metadata.npz
    ply/
      observed_partial_points_world.ply
      gripper_contact_heatmap_world.ply
    preview.png
    images/top.mp4
    images/wrist.mp4
    images/overview.mp4  # full-arm image-only inspection view
```

## Data Contract

The rollout export is an episode-directory dataset. `collection.json` describes
the collection-level schema and `episodes.jsonl` contains one JSON row per saved
successful rollout. Each `episode_XXXXXX/episode.json` stores lightweight
metadata and relative paths to the heavy files.

Episode-level path fields:

- `arrays`: map from shard id to `episode_XXXXXX/arrays/<shard>.npz`.
- `point_clouds`: map for `observed_partial_points_world` and
  `gripper_contact_heatmap_world`.
- `observation.images`: map from camera id, currently `top` and `wrist`, to the
  MP4 video file. These cameras are saved in `arrays/cameras.npz` and may be
  used for training/point-cloud reconstruction.
- `observation.image_only_images`: optional map from image-only camera id to a
  MP4 video file. In full-arm VGN/PyBullet runs, `overview` is a whole-scene
  inspection view. It is not saved in `arrays/cameras.npz`, has no depth/pose or
  partial point cloud arrays, and is not intended for training.
- `preview_path`: single PNG preview path.

`arrays/cameras.npz` stores recorded RGB-D camera trajectories and the
first-frame visible object point clouds:

- `camera_timestamp_s`: `(T,) float32`.
- `camera_<camera_id>_rgb`: `(T, H, W, 3) uint8`.
- `camera_<camera_id>_depth_m`: `(T, H, W) float32`, meters.
- `camera_<camera_id>_world_T_camera`: `(T, 4, 4) float32`.
- `camera_<camera_id>_partial_points_world`: `(N, 3) float32`, first-frame
  visible object points in world coordinates.
- `camera_<camera_id>_partial_colors`: `(N, 3) uint8`.

The partial point clouds are filtered by PyBullet object segmentation. They are
not full-scene depth backprojections and should not include table/background or
gripper geometry. The current supported camera ids are `top` and `wrist`; the
wrist camera follows the commanded gripper TCP.

`arrays/contacts.npz` stores raw gripper-object contact events from the rollout:

- `gripper_object_contact_points_world`: `(M, 3) float32`.
- `contact_timestamp_s`: `(M,) float32`.
- `contact_normal_world`: `(M, 3) float32`.
- `contact_force_n`: `(M,) float32`.
- `contact_phase_id`: `(M,) int32`.
- `contact_phase_name`: `(P,) unicode string array`.

`arrays/candidates.npz` stores Policy_A grasp candidates:

- `candidate_world_T_gripper`: `(K, 4, 4) float32`.
- `candidate_width_m`: `(K,) float32`.
- `candidate_score`: `(K,) float32`.

`arrays/robot.npz` stores the robot trajectory:

- `robot_timestamp_s`: `(R,) float32`.
- `robot_world_T_gripper`: `(R, 4, 4) float32`.
- `robot_gripper_width_m`: `(R,) float32`.
- `robot_phase_id`: `(R,) int32`.
- `robot_joint_positions`: `(R, 9) float32` in full-arm runs.
- `robot_joint_velocities`: `(R, 9) float32` in full-arm runs.
- `robot_joint_name`: `(9,) unicode string array` in full-arm runs:
  `panda_joint1` ... `panda_joint7`, `panda_finger_joint1`,
  `panda_finger_joint2`.

The default documented VGN/PyBullet collection uses the Panda arm+hand URDF, so
the joint arrays above are available. If `--use-full-arm` is omitted for a
hand-only debug run, only the gripper/TCP pose and width trajectory should be
expected.

`arrays/metadata.npz` contains:

- `metadata_json`: scalar unicode JSON with rollout metrics, trajectory
  summaries, object id, policy id, and collection schema metadata.

PLY visualization files are for inspection and are always in world coordinates:

- `ply/observed_partial_points_world.ply`: merged top+wrist visible object point
  cloud. The vertex count equals the sum of the per-camera partial point counts.
- `ply/gripper_contact_heatmap_world.ply`: the same merged partial object point
  cloud, with vertex colors encoding nearest gripper-object contact intensity.

The raw contact points remain in `arrays/contacts.npz`; there is intentionally
no standalone contact-point PLY.

## Derived Training Dataset

Build fixed-size local gripper-frame training samples from completed raw
rollout episodes and audit the result:

```bash
/data/home/wjh/miniforge3/envs/contact_adapter/bin/python \
  code/contact_adapter/scripts/manage_training_dataset.py \
  pipeline \
  --raw-root /mnt/ceph3/wjh/outputs/contact_adapter/vgn_data_collection \
  --output-root /mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact \
  --label-device cuda \
  --num-points 4096 \
  --overwrite
```

The `pipeline` command runs object eligibility, derived sample build, and audit
in one pass. The standalone subcommands `eligibility`, `build`, and `audit` are
available for debugging or partial reruns. If `<raw-root>/object_eligibility.json`
exists, only eligible objects are included by default.

Contact label projection supports `--label-device auto|numpy|cpu|cuda|cuda:<id>`.
The default `auto` uses CUDA when available and otherwise keeps the NumPy CPU
path. Use `--no-compress` when build speed is more important than smaller sample
files.

Key builder parameters:

- `--num-points 4096`: fixed points per sample after cropping. More points keep
  more geometry but cost more memory and label time.
- `--crop-radius-m 0.20`: gripper-frame crop radius in meters. Keeps training
  local to the selected grasp.
- `--heatmap-sigma-m 0.01`: soft contact label width for
  `exp(-d^2 / sigma^2)`.
- `--binary-contact-threshold-m 0.005`: hard contact label threshold in meters.
- `--label-point-chunk-size 8192` and `--label-contact-chunk-size 8192`: bound
  nearest-neighbor distance chunks; lower them if GPU memory is tight.
- `--no-compress`: faster `.npz` writes, larger files.
- `--val-ratio 0.1`, `--test-ratio 0.1`, `--seed 0`: object-held-out split.
- `--max-samples`: smoke-test cap.

```text
derived_local_contact_v0/
  dataset.json
  manifest.jsonl
  audit_summary.json
  samples/<object_id>/<episode_id>.npz
```

Each sample stores `partial_points_world`, `partial_points_gripper`,
`point_features`, `contact_label_heatmap`, `contact_label_binary`,
`gripper_state`, `world_T_gripper`, candidate score/rank, and success.

Main batch tensors are `input_features` `(B, N, 8)`, `points` `(B, N, 3)`,
`gripper_state` `(B, 25)`, `target_heatmap` `(B, N)`, and `target_binary`
`(B, N)`.

## Training Baseline

The first training baseline reuses
`code/dense_contact/utils/models/contact_cvae.py`:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/contact_adapter/bin/python \
  code/contact_adapter/scripts/train_contact_cvae_baseline.py \
  --dataset-root /mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact \
  --output-root outputs/contact_adapter/train_contact_cvae_baseline \
  --target-kind heatmap \
  --device cuda
```

The loss target can be `heatmap` or `binary`; validation AUPRC/top-k metrics use
the binary contact labels.

## Contact Map Evaluation

Evaluate a trained ContactCVAE checkpoint on object-held-out derived samples:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/contact_adapter/bin/python \
  code/contact_adapter/scripts/evaluate_contact_cvae_baseline.py \
  --checkpoint outputs/contact_adapter/train_contact_cvae_baseline/<run_id>/best.pt \
  --dataset-root /mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact \
  --output-root outputs/contact_adapter/eval_contact_cvae_baseline \
  --splits val test \
  --decode-mode prior-mean \
  --batch-size 16 \
  --num-workers 4 \
  --export-visualizations 24 \
  --device cuda
```

`prior-mean` is the label-free generator path intended for policy use.
`posterior` is also available as a reconstruction diagnostic because it uses
the target contact label. The evaluator infers the output run id from the
checkpoint parent directory, so
`train_contact_cvae_baseline/<run_id>/best.pt` writes under
`eval_contact_cvae_baseline/<run_id>/`.

The evaluator writes `summary.json`, `by_split.json`, `by_object.json`,
`prediction_manifest.jsonl`, per-sample prediction `.npz` files, and a small
set of PLY visualizations comparing predicted and target heatmaps in the world
frame. Visualization export is object-balanced: each object contributes at most
one episode, so `--export-visualizations 24` means up to 24 different objects.
Each visualization directory contains `predicted_heatmap_world.ply`,
`target_heatmap_world.ply`, and `metadata.json`.

If running from a restricted sandbox where PyTorch DataLoader workers cannot
open multiprocessing sockets, set `--num-workers 0`. The output contract is the
same; only data loading is single-process.
