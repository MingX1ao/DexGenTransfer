# Grasp Generator

Data-driven Shadow Hand grasp generation utilities.

Current focus: train the MANO backbone on DexGraspNet-derived partial-view
samples, then train the embodiment head separately.

## Environment

Create the dedicated environment:

```bash
conda env create -f code/grasp_generator/env.yml
```

Run commands through that environment:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python ...
```

Update an existing environment after dependency changes:

```bash
conda env update -f code/grasp_generator/env.yml --prune
```

## Train Baseline

The training entry point now supports `torchrun` DDP and bf16 AMP on A100.
It now uses a fast-start dataset path by default, so full runs do not precheck
every sample path during startup.

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
OMP_NUM_THREADS=2 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_grasp_generator \
  --partial-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --full-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --output-root outputs/grasp_generator/train_grasp_generator \
  --batch-size 128 \
  --num-workers 8 \
  --epochs 20 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --amp-dtype bf16 \
  --save-every 1 \
  --seed 0
```

Rank 0 writes checkpoints and logs. Validation runs under the same DDP setup,
with metrics reduced across ranks.

`OMP_NUM_THREADS=2` is a conservative starting point for 8-way DDP. Increase it
only if CPU-side preprocessing becomes the bottleneck.

Add `--validate-sample-paths` only when you want eager per-sample path checks
while debugging dataset integrity.

For a single-process debug run, drop `torchrun` and keep the same arguments.

The backbone training run does not include the embodiment head. That head is
trained later through `code/grasp_generator/scripts/train/train_grasp_generator_head.py`.

MANO support comes from `smplx`. The MANO assets themselves are external files
and should follow this convention:

```text
MANO_ROOT=data/HandsAndObejects/mano
MANO_MODEL_ROOT=$MANO_ROOT/models
MANO_RIGHT_PKL=$MANO_MODEL_ROOT/MANO_RIGHT.pkl
MANO_LEFT_PKL=$MANO_MODEL_ROOT/MANO_LEFT.pkl
```

For the current project, `MANO_RIGHT.pkl` is the minimum required asset. Use
`MANO_LEFT.pkl` only if you need a left-hand canonical branch or mirrored
retargeting.

MuJoCo is included for MANO grasp stability validation. The simulator is not
used to re-validate the original Shadow Hand DexGraspNet data; its role is to
evaluate whether the retargeted MANO grasp is non-penetrating, contact-stable,
and robust under a short physics rollout.

## Training Notes

- `--amp-dtype bf16` is the default recommendation on A100.
- `--amp-dtype none` keeps full precision for debugging.
- The current encoder is still the pure PyTorch PointNet++ implementation, so
  point-cloud encoding remains the main compute bottleneck until a CUDA PointNet2
  backend is added.

## Build DexGraspNet Partial-View Dataset

Recommended full dataset build from the repository root:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_partial \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --num-points 2048 \
  --visibility-probe-points 4096 \
  --wrist-axis x \
  --gripper-origin-offset-m 0.08 \
  --num-workers 16 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --seed 0 \
  --overwrite
```

Do not use `--export-ply` for the full build; it would duplicate millions of
debug point-cloud files and substantially increase runtime and disk usage. Use
PLY export only for small smoke-test or inspection subsets.

If disk space is less important than build speed, add `--no-compress` to write
uncompressed `.npz` samples. This avoids per-sample zip compression overhead and
can be much faster for the full 1.3M-sample build, at the cost of a larger
dataset directory.

Useful smoke-test command:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_partial \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_partial \
  --num-points 2048 \
  --visibility-probe-points 4096 \
  --max-objects 1 \
  --max-grasps-per-object 2 \
  --num-workers 2 \
  --gpu-ids 0,1 \
  --export-ply \
  --overwrite 
```

The older full-surface diagnostic builder is still available:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_full \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_full_v0 \
  --num-points 2048 \
  --overwrite
```

To generate the full object clouds aligned with the accepted MANO dataset:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_mano_full \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --num-points 2048 \
  --no-compress \
  --overwrite
```

## CLI Arguments

- `--dexgraspnet-root`: DexGraspNet repository/data root. Expected to contain
  `dexgraspnet/*.npy` and `meshdata/<object_code>/coacd/decomposed.obj`.
- `--output-root`: output dataset directory.
- `--num-points`: number of sampled visible object surface points per grasp.
- `--visibility-probe-points`: full-surface probe point count used to estimate
  the object center for synthetic view construction.
- `--wrist-axis`: DexGraspNet wrist axis used as the approach-axis hint.
- `--gripper-origin-offset-m`: offset from wrist origin to synthetic gripper
  frame origin along the approach direction.
- `--max-objects`: optional object cap for debugging.
- `--max-grasps-per-object`: optional grasp cap per object for debugging.
- `--seed`: deterministic surface sampling seed.
- `--num-workers`: number of parallel object-build worker processes.
- `--gpu-ids`: optional comma-separated GPU ids assigned round-robin to worker
  processes. The current builder is mostly NumPy/IO-bound, but each worker
  binds `CUDA_VISIBLE_DEVICES` once so future CUDA-backed sampling can use the
  same command.
- `--no-compress`: write uncompressed `.npz` files for faster generation when
  disk space is available.
- `--export-ply`: write ASCII PLY point clouds under `<output-root>/ply/`.
- `--overwrite`: remove and rebuild an existing output directory.
- `--no-progress`: disable tqdm progress bars.

The partial-view builder samples only hidden-surface-removed front surfaces from
the synthetic gripper view. The builder is intentionally strict: missing meshes,
unexpected `qpos` fields, or non-triangle OBJ faces raise errors instead of
falling back.

## Output Layout

```text
<output-root>/
  dataset.json
  manifest.jsonl
  ply/
  samples/
    <object_code>/
      grasp_000000.npz
      grasp_000001.npz
```

Partial-view samples store:

- `partial_points_object`: `(N, 3) float32`, visible sampled object surface
  points in object coordinates after applying the DexGraspNet object scale.
- `partial_points_gripper`: `(N, 3) float32`, the same points in the synthetic
  gripper frame.
- `object_T_gripper`: `(4, 4) float32`.
- `gripper_T_wrist`: `(4, 4) float32`, the common wrist target for training.
- `object_T_wrist`: `(4, 4) float32`.
- `approach_direction_object`: `(3,) float32`.
- `object_center`: `(3,) float32`.
- `wrist_translation`: `(3,) float32`.
- `wrist_rotation_matrix`: `(3, 3) float32`.
- `wrist_rot6d`: `(6,) float32`.
- `hand_type`: scalar string, currently `shadow_hand`.
- `hand_joint_positions`: `(22,) float32`, DexGraspNet Shadow Hand joint order.
- `hand_pose`: `(31,) float32`, concatenated
  `wrist_translation + wrist_rot6d + hand_joint_positions`.
- `scale`: scalar `float32`.
- `grasp_index`: scalar `int64`.

When `--export-ply` is set, partial-view exports also write:

- `ply/<object_code>/grasp_XXXXXX_partial_object.ply`
- `ply/<object_code>/grasp_XXXXXX_partial_gripper.ply`

The full-surface builder writes:

- `ply/<object_code>/grasp_XXXXXX_object_points.ply`

## Load Dataset

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python - <<'PY'
from grasp_generator.datasets.torch_dataset import DexGraspNetGraspDataset

dataset = DexGraspNetGraspDataset("outputs/grasp_generator/dexgraspnet_partial_v1")
sample = dataset[0]
print(len(dataset))
print(sample["hand_pose"].shape)
PY
```

## Debug Visualization

Batch export partial-view samples with point clouds, frame axes, and the full
Shadow Hand mesh:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_partial_sample_ply \
  --dataset-root outputs/grasp_generator/dexgraspnet_partial \
  --output-dir outputs/grasp_generator/grasp_data_debug \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

The script writes one subdirectory per sample:

```text
<output-dir>/
  debug_manifest.json
  sample_000000_<object_code>_grasp_000000/
    object_view_partial_axes_hand.ply
    gripper_view_partial_axes_hand.ply
    metadata.json
```

Each sample directory contains:

- `object_view_partial_axes_hand.ply`: partial points in object frame, full
  Shadow Hand mesh, plus object, gripper, and wrist axes.
- `gripper_view_partial_axes_hand.ply`: partial points in gripper frame, full
  Shadow Hand mesh, plus object, gripper, and wrist axes expressed in gripper
  coordinates.
- `metadata.json`: source sample and export settings.

Axis colors follow the common convention: x red, y green, z blue. Partial
points are gray, and the hand mesh is yellow.

## Shadow Hand To MANO Retargeting

The first offline retargeting stage has a dedicated entry point:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.retargeting.build_shadow_to_mano \
  --input-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_ver \
  --mano-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-side right \
  --device auto \
  --num-workers 24 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --chunk-size 128 \
  --batch-size 64 \
  --landmark-fit-steps 200 \
  --overwrite
```

This exports a MANO target per Shadow Hand sample. The Shadow Hand joint-angle
mapping is used only as an initialization seed; the fitted MANO pose is selected
and optimized with semantic FK landmarks for the palm and each finger. Mesh
overlap is intentionally not used in this stage, because nearest-surface
matching can break explicit finger correspondence. Static force-closure is
evaluated after the landmark fit by selecting contact points and building a
discretized friction-cone wrench metric. It reports `qfc_margin`, contact count,
contact-region count, and an `admitted_static` gate. The retargeted dataset
stores only the landmark-fit MANO pose. Force-closure is kept as a diagnostic
metric, but force-closure-optimized MANO pose fields are intentionally not
written to the dataset.

The retargeting builder runs in sample shards. Each worker loads the dataset and
retargeter once, binds to one fixed `CUDA_VISIBLE_DEVICES` value when `--gpu-ids`
is provided, writes a manifest fragment, and the parent process merges fragments
deterministically at the end. For quick checks, use `--max-samples` with a small
`--chunk-size`. For faster landmark-only exports, lower `--landmark-fit-steps`
after checking fit quality on a representative subset. Use
`--skip-force-closure` when you do not need static force-closure diagnostics.
Use `--batch-size` to fit multiple MANO samples together inside each worker;
this only runs on GPU when the active PyTorch environment reports CUDA
available.

### Retargeted MANO Dataset Contract

Output layout:

```text
<output-root>/
  dataset.json
  manifest.jsonl
  samples/
    <object_code>/
      grasp_000000.npz
      grasp_000001.npz
```

`dataset.json` stores dataset-level metadata:

- `dataset_format`: `grasp_generator_shadow_to_mano_v1`
- `input_root`: source DexGraspNet partial-view dataset root
- `output_root`: retargeted MANO dataset root
- `mano_root`: MANO asset root used for fitting
- `mano_side`: `right` or `left`
- `device`: torch device setting used for MANO fitting
- `num_samples`: number of written samples
- `num_workers`, `gpu_ids`, `chunk_size`, `batch_size`: builder parallelism
  settings
- `landmark_fit_steps`: MANO landmark optimization steps per sample
- `force_closure_steps`: force-closure diagnostic optimization steps
- `skip_force_closure`: whether force-closure diagnostics were skipped
- `mano_init_joint_vector_dim`: `16`
- `mano_root_translation_dim`: `3`
- `mano_global_orient_dim`: `3`
- `mano_hand_pose_dim`: `45`
- `mano_pose_dim`: `48`
- `mano_betas_dim`: `10`

`manifest.jsonl` has one JSON object per sample:

- `sample_path`: relative path to the retargeted `.npz`
- `source_sample_path`: source partial-view `.npz`
- `source_object_code`: DexGraspNet object code
- `source_grasp_index`: source grasp index
- `mano_side`, `mano_root`
- MANO field dimension entries matching `dataset.json`
- `fit_error`: landmark fitting diagnostics
- `force_closure_error`: static force-closure diagnostics
- `mano_mapping`: Shadow Hand joint to MANO joint mapping metadata

Each sample `.npz` stores:

- `mano_root_translation`: `(3,) float32`
- `mano_root_rotation_6d`: `(6,) float32`, source Shadow wrist rotation seed
- `mano_init_joint_vector`: `(16,) float32`, Shadow-to-MANO finger angle seed
- `mano_global_orient`: `(3,) float32`, MANO root axis-angle
- `mano_hand_pose`: `(45,) float32`, MANO 15-joint axis-angle hand pose
- `mano_pose`: `(48,) float32`, `mano_global_orient + mano_hand_pose`
- `mano_betas`: `(10,) float32`
- `source_sample_path`: scalar string
- `source_object_code`: scalar string
- `source_grasp_index`: scalar `int64`
- `fit_error`: scalar JSON string
- `force_closure_error`: scalar JSON string

The retargeted dataset does not duplicate source partial point clouds,
`object_T_gripper`, `gripper_T_wrist`, or Shadow Hand pose fields. Training code
should join this dataset with the source partial-view dataset through
`source_sample_path`.

## MuJoCo MANO Stability Debug

Use the MuJoCo debug evaluator to inspect whether a retargeted MANO grasp is
stable. This evaluates the MANO grasp only; it is not a Shadow Hand label
validator.

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.evaluate_mano_mujoco_sample \
  --dataset-root outputs/grasp_generator/dexgraspnet_partial \
  --output-dir outputs/grasp_generator/mano_mujoco_sample \
  --sample-index 0 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-root data/HandsAndObejects/mano \
  --mano-side right \
  --sim-steps 30 \
  --force-closure-steps 0 \
  --overwrite
```

Visualization outputs:

- `mano_retargeted_mesh.ply`: landmark-only retargeted MANO mesh.
- `object_point_cloud.ply`: object partial point cloud used by the sample.
- `metrics.json`: scalar stability metrics and paths to the exported PLY files.

Important metrics in `metrics.json`:

- `accepted`: final boolean gate for the current thresholds.
- `max_penetration_m`: proxy penetration estimate against the object mesh.
- `contact_count`: number of proxy points close enough to count as contacts.
- `object_displacement_m`: object displacement over the short MuJoCo rollout.
- `max_mujoco_contacts`: maximum MuJoCo contact count observed during rollout.

The debug metrics include `retargeted_metrics` for the landmark-only MANO pose
and `force_closure_error` for the static force-closure diagnostic. They do not
include or export a force-closure-optimized MANO pose.

## MANO Visualization

Use the MANO debug exporter to inspect retargeted MANO samples with their
source partial object points. This reads the MANO dataset, resolves the source
partial-view sample through `source_sample_path`, and writes one folder per
sample.

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_mano_sample_ply \
  --dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_ver \
  --output-dir outputs/grasp_generator/mano_debug_export \
  --mano-root data/HandsAndObejects/mano \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

Optional `--source-dataset-root` can be used when `source_sample_path` is not
absolute or no longer exists locally.

Each sample directory contains:

```text
object_view_partial_mano.ply
gripper_view_partial_mano.ply
metadata.json
```

Each PLY contains the source partial object points plus the retargeted MANO
mesh in the corresponding frame. No coordinate axes are exported.
