# Grasp Generator

Data-driven Shadow Hand grasp generation utilities.

Current focus: build DexGraspNet-derived partial-view samples with synthetic
gripper frames for training a first gripper-conditioned grasp generator.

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
  --input-root outputs/grasp_generator/dexgraspnet_partial_v1 \
  --output-root outputs/grasp_generator/dexgraspnet_shadow_to_mano_v1 \
  --mano-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-side right \
  --overwrite
```

This exports a MANO target per Shadow Hand sample. The Shadow Hand joint-angle
mapping is used only as an initialization seed; the fitted MANO pose is selected
and optimized with semantic FK landmarks for the palm and each finger. Mesh
overlap is intentionally not used in this stage, because nearest-surface
matching can break explicit finger correspondence. Static force-closure is
evaluated after the landmark fit by selecting contact points and building a
discretized friction-cone wrench metric. It reports `qfc_margin`, contact count,
contact-region count, and an `admitted_static` gate, but pose optimization is
disabled by default because the current static objective has no robust
non-penetration term and can push the MANO hand into the object. The `refined`
MANO fields therefore match the landmark-only MANO fields unless force-closure
optimization is explicitly re-enabled in code.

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
  --force-closure-steps 10 \
  --overwrite
```

Visualization outputs:

- `mano_refined_mesh.ply`: MANO mesh after the current refinement stage. With
  `--force-closure-steps 0`, this matches `mano_retargeted_mesh.ply`. With
  positive `--force-closure-steps`, this is the force-closure optimized MANO
  pose evaluated by MuJoCo.
- `mano_retargeted_mesh.ply`: original landmark-only retargeted MANO mesh.
- `object_point_cloud.ply`: object partial point cloud used by the sample.
- `metrics.json`: scalar stability metrics and paths to the exported PLY files.

Important metrics in `metrics.json`:

- `accepted`: final boolean gate for the current thresholds.
- `max_penetration_m`: proxy penetration estimate against the object mesh.
- `contact_count`: number of proxy points close enough to count as contacts.
- `object_displacement_m`: object displacement over the short MuJoCo rollout.
- `max_mujoco_contacts`: maximum MuJoCo contact count observed during rollout.

The debug metrics include both `retargeted_metrics` and `refined_metrics`.
MuJoCo does not automatically prevent force-closure optimization from producing
penetration; it reports penetration and rollout stability so the optimized pose
can be accepted, rejected, or rolled back. `mano_refined_mesh.ply` is the
simulator-gated result: it uses the force-closure candidate only when that
candidate passes the MuJoCo gate and scores no worse than the retargeted pose;
otherwise it is rolled back to `mano_retargeted_mesh.ply`. The raw force-closure
candidate metrics are stored under `force_closure_candidate_metrics`.
