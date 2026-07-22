# AnyGrasp SAPIEN

This folder is for the clean AnyGrasp + SAPIEN simulation path. The current
validated step is the upstream AnyGrasp detection demo.

## Demo Test

Use the existing environment:

```bash
conda activate grasp-generator
```

Run from the AnyGrasp detection SDK directory:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/grasp_detection

export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=12

PYTHONPATH=. /data/home/wjh/miniforge3/envs/grasp-generator/bin/python demo.py \
  --checkpoint_path log/checkpoint_detection.pth
```

Expected success signals:

```text
license passed: True, state: FvrLicenseState.PASSED
grasp score: <float>
```

The latest successful demo run produced grasp candidates and printed:

```text
grasp score: 0.6405776143074036
```

## Runtime Files

The demo uses these files under
`data/githubRepo/anygrasp_sdk/grasp_detection`:

```text
gsnet.so
lib_cxx.so
license/
log/checkpoint_detection.pth
```

The checkpoint path must point to a file, not a directory.

## Local Scripts

Run commands from the repo root:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter

export PYTHONPATH=/data/home/wjh/Gripper-Hand-Adapter/code:/data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/RoboDex
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=12
export CUDA_VISIBLE_DEVICES=0
```

The scripts require SAPIEN/ManiSkill CUDA rendering. In this workspace they must
be run outside the restricted sandbox.

### DexGraspNet RoboDex Rollout Dataset

The rollout builder reads the retained candidates from the DexGraspNet
orientation prefilter and writes independent GPU shards. Every candidate keeps
world-frame static data, including top-camera, randomized right-side-camera,
and balanced fused point clouds. Cameras are rendered only once at the initial
state. For each candidate, the builder solves IK for the dataset Shadow Hand
grasp pose, writes that arm/hand state directly, settles contact, and executes
only the world-`+Z` lift. It saves the binary success label, not arm actions or
joint trajectories.

For each view the dataset stores both the partial scene cloud and an object-only
partial cloud derived from simulator instance segmentation. The GT object-only
bbox arrays (`min`, `max`, `center`, and `extent`) support generator training in
`object` mode. They are not the runtime bbox contract: online runtime first runs
the segmentation model on the scene cloud and computes the bbox center from its
predicted object-only cloud. Likewise, `segmentation_cache` training uses the
predicted points and center written by the segmentation cache, not these GT bbox
arrays.

All point, bbox, transform, and grasp-target arrays use the RoboDex world frame
and meter units without point normalization. Consume a row as static training
data only when `static_data_valid.npy` is 1; this prevents a preprocessing or
rendering exception from exposing its zero-initialized array slots as data.

Run all commands from the repository root after activating the environment:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
conda activate grasp-generator

export PYTHONPATH=/data/home/wjh/Gripper-Hand-Adapter/code
export MPLCONFIGDIR=/tmp/matplotlib-cache
```

First run a real single-GPU small-sample test. This uses the normal rollout
phase lengths while reducing the number of candidates and point-cloud sizes:

```bash
CUDA_VISIBLE_DEVICES=0 \
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --filter-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --output-root /tmp/dexgraspnet_robodex_rollout_smoke \
  --shard-id 0 \
  --shard-count 1 \
  --max-samples 10 \
  --num-points 512 \
  --full-num-points 512 \
  --surface-sample-count 1024 \
  --camera-width 160 \
  --camera-height 120 \
  --overwrite
```

MANO parameters are retargeted online from each raw DexGraspNet Shadow Hand
pose; the rollout builder does not read the legacy packed-v4 MANO cache. Use
`--mano-landmark-fit-steps` to change the online fit length (default: 100).
`--mano-retarget-batch-size` controls how many Shadow poses are fitted together
on each worker GPU (default: 32). The fitted results remain in memory while
SAPIEN renders and executes the batch samples sequentially. Validate the
Shadow/MANO overlay from this smoke build before starting the full job.

Inspect the smoke-test result with:

```bash
cat /tmp/dexgraspnet_robodex_rollout_smoke/shards/shard_000/dataset.json
head -n 10 /tmp/dexgraspnet_robodex_rollout_smoke/shards/shard_000/metadata.jsonl
```

Before starting a long job, verify the eight-worker launch, candidate
partitioning, shard schemas, and final manifest without initializing SAPIEN:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --filter-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --output-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --max-samples 8 \
  --overwrite \
  --no-progress
```

Run the complete 8-GPU build with the default 8192-point partial clouds and
2048-point full clouds:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --filter-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --gpu-ids 0,1,2,3,4,5,6,7
```

The launcher binds one worker to each listed GPU through
`CUDA_VISIBLE_DEVICES`. Candidates are assigned by object index so grasps for
one object stay in one shard and can reuse the loaded environment. Worker logs
are written to:

```text
<output-root>/worker_000.log
...
<output-root>/worker_007.log
```

Monitor a running build with:

```bash
watch -n 2 nvidia-smi
tail -f /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts/worker_000.log
```

Export randomly selected successful rollout samples to world-frame PLY files:

```bash
PYTHONPATH=code python -m anygrasp_sapien.scripts.debug.export_robodex_rollout_ply \
  --rollout-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --output-dir outputs/anygrasp_sapien/rollout_ply_debug \
  --status all \
  --view all \
  --num-objects 16 \
  --grasps-per-object 2 \
  --overwrite
```

Each sample directory contains semantic, soft-contact, binary-contact,
object-only, full-object, Shadow Hand, MANO, and combined-scene PLY files. The
combined scenes show the original Shadow Hand in orange and the retargeted MANO
hand in green for direct world-frame comparison. In semantic PLYs, object
points are blue and the remaining scene is gray. Contact heatmaps range from
cyan/purple at zero to red at one. Use `--status failure` to inspect failed
grasps, `--split train|val` to select a split, or `--skip-mano` when MANO assets
are unavailable. Use `--dexgraspnet-root` if the Shadow Hand assets are not at
`data/githubRepo/DexGraspNet`.

Each completed shard contains fixed-size static arrays and rollout labels:

```text
<output-root>/
├── dataset.json
├── worker_000.log
└── shards/
    └── shard_000/
        ├── dataset.json
        ├── complete.json
        ├── metadata.jsonl
        ├── arrays/
        │   ├── partial_points_top_world.npy
        │   ├── partial_points_side_world.npy
        │   ├── partial_points_fused_world.npy
        │   ├── object_partial_points_top_world.npy
        │   ├── object_partial_points_side_world.npy
        │   ├── object_partial_points_fused_world.npy
        │   ├── object_partial_bbox_center_top_world.npy
        │   ├── object_partial_bbox_center_side_world.npy
        │   ├── object_partial_bbox_center_fused_world.npy
        │   ├── static_data_valid.npy
        │   ├── split_id.npy
        │   ├── full_points_world.npy
        │   ├── contact_target_top.npy
        │   ├── rollout_success.npy
        │   └── ...
```

If an incomplete shard directory already exists, the worker stops rather than
silently replacing it. Pass `--overwrite` only when that shard should be
rebuilt. A shard with `complete.json` is skipped when `--overwrite` is absent.

### GRAB RoboDex View Dataset

The same rollout builder also accepts the static grasp fields exported by
`grab_mano_approach_v6`. In GRAB mode it loads the object and personalized MANO
hand at `grasp_index`, captures the top, randomized side, and fused views, and
writes the same world-frame point-cloud and 51D MANO training targets as the
DexGraspNet dataset. It does not retarget to Shadow Hand, solve IK, settle
contacts, or execute a lift. Consequently, consume GRAB rows using
`static_data_valid.npy`; `rollout_success.npy` is not a meaningful GRAB label.

By default, each sample's grasp-facing direction is measured from the actual
MANO wrist joint at the grasp frame toward the object's bounding-box center.
It is aligned to a deterministic random azimuth in the world-XY first-quadrant
`[10, 80]` degree sector. Wrist motion is used only if the primary horizontal
direction is degenerate. The object and hand receive the same world `+Z`
rotation, so the hand-object relationship and wrist roll/pitch are unchanged
while the dataset retains varied reachable orientations. Use
`--grab-approach-azimuth-center-deg` and
`--grab-approach-azimuth-half-range-deg` to adjust the sector, or pass
`--grab-yaw-deg` to explicitly restore a fixed rotation. The transformed
object is then placed on the table at `z=0`. All saved point clouds, wrist
translations, wrist orientations, MANO parameters, and transforms use this
final `robodex_world_z_up` frame.

The following commands assume the source dataset has already been built at:

```text
outputs/grasp_generator/grab_mano_approach_v6
```

To validate the complete-build configuration without processing the full
dataset, run the normal 8-GPU launcher with only eight source samples. This
uses the same default point counts, camera resolution, sharding, and final
manifest path as the complete build; only the sample count is capped:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --source-dataset grab \
  --grab-dataset-root outputs/grasp_generator/grab_mano_approach_v6 \
  --grab-root data/githubRepo/GRAB \
  --mano-root data/HandsAndObejects/mano \
  --output-root outputs/anygrasp_sapien/grab_robodex_views_smoke \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --max-samples 8 \
  --overwrite \
  --no-progress
```

Run the complete 8-GPU build with the default point counts and camera
resolution:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --source-dataset grab \
  --grab-dataset-root outputs/grasp_generator/grab_mano_approach_v6 \
  --grab-root data/githubRepo/GRAB \
  --mano-root data/HandsAndObejects/mano \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/grab_robodex_world_rollouts \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --num-shards 8
```

The launcher writes the top-level `dataset.json`, merged `metadata.jsonl`,
`shard_offsets.npy`, and one log per GPU. Add `--grab-yaw-deg 0` only when the
original GRAB world orientation is desired instead of adaptive alignment.

Export representative GRAB samples as world-frame PLY files after the complete
build:

```bash
PYTHONPATH=code python -m anygrasp_sapien.scripts.debug.export_robodex_rollout_ply \
  --rollout-root /mnt/ceph3/wjh/outputs/grasp_generator/grab_robodex_world_rollouts \
  --output-dir outputs/anygrasp_sapien/grab_robodex_views_ply_debug \
  --status all \
  --view all \
  --num-objects 16 \
  --grasps-per-object 2 \
  --mano-root data/HandsAndObejects/mano \
  --overwrite
```

For GRAB, the exporter groups samples by `object_name`, skips Shadow Hand, and
uses each subject's embedded personalized MANO `v_template`. Each selected
sample directory contains the semantic scene, soft and binary contact maps,
object-only partial cloud, full object, MANO mesh, camera/wrist axes, and
combined scene for every requested view. GRAB visualization requires
`--status all` because no physical rollout result exists.

### Load One Filtered DexGraspNet Grasp

Load one retained DexGraspNet grasp into RoboDex's dual-Panda + Shadow Hand
scene. The right arm executes the grasp while the left arm stays at reset:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/load_dexgraspnet_grasp.py \
  --filter-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --filter-row 0 \
  --seed 0 \
  --object-spawn-center-xy 0.0 0.0 \
  --object-spawn-half-extent-xy 0.1 0.1 \
  --shadow-to-mano-fit-steps 50 \
  --fps 20 \
  --output-dir outputs/anygrasp_sapien/load_dexgraspnet_grasp/row_00000
```

`--filter-row` indexes the paired `kept_object_indices.npy` and
`kept_grasp_indices.npy` arrays. To bypass the filter index, select a raw grasp
directly:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/load_dexgraspnet_grasp.py \
  --object-code core-bottle-1071fa4cddb2da2fc8724d5673a063a6 \
  --grasp-index 76 \
  --seed 0 \
  --output-dir outputs/anygrasp_sapien/load_dexgraspnet_grasp/bottle_grasp_076
```

The object uses the selected grasp's DexGraspNet scale. The environment defaults
to fixed world XY `(0, 0)`, zero yaw, and zero robot reset noise. The debug
command above explicitly enables XY spawn half extents of `0.1 m`. Object yaw
remains zero. The script reads the resulting simulator `world_T_object` and
transforms the raw Shadow pose into RoboDex world.

The label path performs only the existing Shadow-to-MANO semantic landmark fit;
it does not run MANO-to-Sharpa fitting. Execution maps the original DexGraspNet
Shadow joints into RoboDex's right Shadow Hand and moves the right Panda through
pregrasp, grasp, close, and lift phases. When the fitted MANO pose is rotated
from object to world, its translation is
corrected using the fitted MANO wrist joint as the anchor; `summary.json`
records the correction and a per-landmark Shadow/MANO world-frame audit.

Expected outputs include:

```text
summary.json
world_T_object.npy
world_T_dexgraspnet_wrist.npy
object_world.ply
shadow_hand_world.ply
mano_world.ply
grasp_scene_world.ply
base_camera_points_world.ply
side_camera_points_world.ply
execution_recording_camera.mp4
recording_camera_final_grasp.png
```

The script does not create `base_camera/` or `side_camera/` RGB-D asset
directories. All PLY files describe the initial frame and exclude the simulated
robot: `grasp_scene_world.ply` contains only the gray object, orange raw Shadow
Hand target, and green fitted MANO target; base/side point clouds remove pixels
belonging to robot links using simulator segmentation. `summary.json` contains
the actual object spawn pose, source grasp index and scale, initial and phase arm
qpos, target Shadow qpos, MANO root/wrist world positions, fit RMSE, and
per-landmark errors. The recording-camera MP4 contains the full arm motion and
the PNG stores its final frame.

### Grasp Generator Dex-Hand Planning

Runs learned point segmentation, the MANO grasp generator, and the contact head
from the side-camera RGB-D point cloud directly in the side-camera CV frame. The
base and wrist cameras remain available for observation videos but do not
contribute points to policy inference. It retargets the MANO prior to a robot
hand, then refines the robot-hand seed against the predicted contact map.
This path does not use AnyGrasp, robot-link poses, or the simulated object's
ground-truth pose. By default it exports the planned seed/refined hand poses and
debug PLYs. Pass `--execute` to run explicit Panda IK followed by staged arm and
dex-hand joint-position control.

The Sharpa adapter uses RoboDex's dual-Panda trapezoid-base installation by
default (`panda_dual_sharpa_hand_trapezoid_base`). Planning and execution target
only the right Panda and right Sharpa hand. The left arm and hand receive their
reset joint positions on every control step so their position controllers keep
them stationary. The right wrist observation is named `right_wrist_camera`.
The default `base_camera` is centered behind the trapezoid base at
`[-1.35, 0.0, 1.05]` and looks downward toward the workspace at
`[-0.10, 0.0, 0.15]`; both poses remain configurable with the
`--head-camera-eye` and `--head-camera-target` arguments.
If execution fails during IK or control, the script first exports the same
planning observations and debug artifacts as a run without `--execute`, records
the exception in `summary.json`, and then re-raises it with its original
traceback.

Objects spawn in a 0.2 x 0.2 m region centered by default at world XY
`[0.0, -0.12]`, shifted toward the controlled right arm. This gives default
ranges `x=[-0.10, 0.10]` and `y=[-0.22, -0.02]`. Use
`--object-spawn-center-xy X Y` to adjust the center.

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --seed 0 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260716_163642/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260717_102629/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260716_141341/best.pt \
  --output-dir outputs/anygrasp_sapien/execute_generator_grasp_seed0_obj2 \
  --obj-id 2
```

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py \
  --env-id AnyGraspDexGraspNetPick-v1 \
  --hand-type sharpa_wave_right \
  --seed 0 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260716_163642/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260717_102629/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260716_141341/best.pt \
  --output-dir outputs/anygrasp_sapien/execute_generator_grasp_dexgraspnet_obj0 \
  --obj-id 0
```

To execute generator grasps for multiple objects, use
`batch_execute_generator_grasps.py`. The batch wrapper adds `--execute`
automatically, runs each object in a separate subprocess, and writes each
object's outputs under `--output-root` together with `batch_summary.json`.
Arguments after the standalone `--` are passed through to
`execute_generator_grasp.py`.

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/batch_execute_generator_grasps.py \
  --obj-id-start 1 \
  --obj-id-end 73 \
  --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_generator_grasps \
  --skip-existing \
  --continue-on-error \
  -- \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260716_163642/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260717_102629/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260716_141341/best.pt
```

Use `--obj-ids 2 3 4` instead of `--obj-id-start`/`--obj-id-end` to run an
explicit object list. Add `--dry-run` before the standalone `--` to inspect all
generated commands without starting simulation.

The existing `side_camera` is the sole policy point-cloud source; no additional
simulator camera is created. It is placed at `[-0.45, -0.55, 0.45]` on the
right-rear side of the robot and looks toward `[0.05, 0.05, 0.08]`, giving a
downward right-rear-to-left-front view rather than a pure side view. There is no
near-depth or wrist-radius truncation.
`--source-max-depth-m` retains the far-depth cutoff (default 1.0 m). Predicted
side-camera-frame poses are transformed to the world frame for execution using
the observed camera extrinsic. The segmentation checkpoint runs independently.
The contact checkpoint must record the same
backbone checkpoint and EMA/model weight selection passed through
`--generator-checkpoint` and `--generator-weights`; otherwise runtime exits with
an error. The generator runs that backbone once on the segmented object cloud,
and the contact head reuses its condition feature and prior mean. The contact
checkpoint's `scene`/`object` contract only selects the contact-query points.
Without `--execute`, the command above performs planning and export only.
To execute the refined grasp, append:

```text
--execute \
--pregrasp-distance-m 0.12 \
--lift-height-m 0.20 \
--preshape-fraction 0.5
```

Execution freezes the wrist-camera transform captured for perception, converts
the refined hand-root pose to the RoboDex palm link, solves sequential Panda IK
targets for pregrasp, grasp, and lift, and runs move, preshape, approach, close,
settle, contract, and lift phases. The contract phase moves the hand a small
fraction farther toward its closed joint limits before lifting. Simulator object state is only read for evaluation
metrics before/after execution; it is not used to construct motion targets.
In execution mode the episode horizon is automatically set to the sum of all
phase steps plus 10, avoiding RoboDex's default 100-step Sharpa time limit.
Override it explicitly with `--max-episode-steps` if needed.

Expected outputs:

```text
summary.json
camera_params.json
rgb.png
depth_vis.png
scene_points_world.ply
segmented_object_points_world.ply
scene_contact_scores_world.ply
mano_prior_world.ply
retargeted_hand_world.ply
refined_hand_world.ply
planning_base_camera.mp4
planning_side_camera.mp4
planning_wrist_camera.mp4
execution_base_camera.mp4        # with --execute
execution_side_camera.mp4        # with --execute
execution_wrist_camera.mp4       # with --execute
```

The current hand registry defaults `sharpa_wave_right` to RoboDex robot
`panda_sharpa_hand_right` and policy camera `wrist_camera`. The scene cloud is
constructed only from that camera's RGB-D data and depth limits, then passed to
the learned PointNet++ segmentation model. The segmented object-cloud bbox
center supplies the same `object_partial_bbox` translation used by offline
validation; no simulated object center, table height, or robot-link positions
are used for cropping. The debug script still exports `base_camera`,
`side_camera`, and `wrist_camera` videos, while point-cloud and robot-mesh debug
exports are written in world coordinates. For single dexterous-hand robots, the
script defaults
`--arm-init anygrasp_vertical`, which overrides only the first seven Panda arm
joints to match the vertical AnyGrasp deployment reset posture; pass
`--arm-init robot_rest` to use the robot class rest keyframe unchanged. Add
future hands by
registering a new adapter under `anygrasp_sapien/generator/hand_registry.py`
instead of hard-coding hand-specific behavior in the planning script.

### Grasp Execution Attempt

Runs perception, converts the top AnyGrasp grasp center into world coordinates,
then uses Panda `pd_ee_pose` control with the AnyGrasp-derived TCP orientation
for a simple pre-grasp, descend, close, and lift sequence.

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/execute_grasp.py \
  --obj-id 2 \
  --seed 0 \
  --output-dir outputs/anygrasp_sapien/execute_grasp_seed0_obj2 \
  --max-attempts 1 \
  --steps-per-phase 30 \
  --fps 20
```

To use DexGraspNet meshes without modifying RoboDex source, select the external
environment registered by this package:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/execute_grasp.py \
  --dataset dexgraspnet \
  --obj-id 0 \
  --seed 0 \
  --output-dir outputs/anygrasp_sapien/execute_grasp_dexgraspnet_obj0 \
  --max-attempts 1 \
  --steps-per-phase 30 \
  --fps 20
```

DexGraspNet `obj-id` is the index into the sorted directories under
`data/githubRepo/DexGraspNet/meshdata`. The loader expects each object to have
`coacd/decomposed.obj` for visual geometry and `coacd/coacd_convex_piece_*.obj`
for collision geometry. Use `--dexgraspnet-mesh-root` to point at another
compatible mesh root and `--dexgraspnet-mesh-scale` if the mesh scale needs
adjustment. The default DexGraspNet scale is `0.1`, matching the scale range
used by DexGraspNet's own grasp-generation code.

Expected outputs:

```text
execution.mp4
camera_params.json
depth_vis.png
grasp_overlay_initial.png
grasp_overlay_initial_side.png
grasp_overlay_initial_top.png
rgb.png
rgb_side.png
rgb_top.png
summary.json
```

`summary.json` records:

```text
status
task_success
top_grasp_score
grasp_center_cam
grasp_center_world
initial_object_height
final_object_height
lift_delta
is_grasping_after_close
is_grasping_after_lift
attempt_count
attempts
```

Current execution uses the AnyGrasp center and orientation directly. If
`--max-attempts` is greater than 1 and an attempt fails to grasp after lift, the
default retry behavior is to reset the environment with the same seed, rerun
AnyGrasp, and execute the next candidate in the top-k list. The default sensor
resolution is 640x480 for the wrist policy camera, top/base debug camera, and
side debug camera. `side_camera` is parallel to the table and is only used for
videos and overlay images, not as policy input.

If the Panda TCP needs to execute lower than the AnyGrasp center, use a small
negative world-z offset, for example `--grasp-world-z-offset-m -0.02`. For
calibration along the predicted gripper approach axis instead, use
`--grasp-approach-offset-m`; positive values move along the executed TCP local
z/AnyGrasp approach direction.

Retry behavior can be tuned with:

```text
--candidate-top-k            Candidate pool size; attempt N uses rank N when available.
```

### Batch Grasp Execution

Runs `execute_grasp.py` over multiple RoboDex `obj-id` values. Each object is
executed in a separate subprocess so one failed object does not contaminate the
next environment run.

Explicit object ids:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/batch_execute_grasps.py \
  --obj-ids 2 3 4 \
  --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_grasps \
  --continue-on-error \
  -- --steps-per-phase 30 --fps 20
```

Inclusive object-id range:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/batch_execute_grasps.py \
  --obj-id-start 1 \
  --obj-id-end 10 \
  --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_grasps \
  --skip-existing \
  --continue-on-error \
  -- --steps-per-phase 30 --max-attempts 2 --fps 20
```

Arguments after the standalone `--` are passed through to `execute_grasp.py`.
The batch script writes `batch_summary.json` after each object. Failed or
interrupted objects also get a per-object `summary.json` with the error type,
message, command, and output directory.

Batch `status` distinguishes process success from grasp success:

```text
task_success        Script ran and `is_grasping_after_lift` was true.
task_failed_grasp   Script ran and saved outputs, but the object was not grasped.
failed              The subprocess crashed or returned a non-zero code.
```

Expected output layout:

```text
outputs/anygrasp_sapien/batch_execute_grasps/
├── batch_summary.json
├── obj_002_seed0/
│   ├── execution_base_camera.mp4
│   ├── execution_side_camera.mp4
│   ├── execution_hand_camera.mp4
│   ├── grasp_overlay_initial.png
│   ├── grasp_overlay_initial_side.png
│   ├── grasp_overlay_initial_top.png
│   ├── rgb.png
│   ├── rgb_side.png
│   ├── rgb_top.png
│   └── summary.json
└── obj_003_seed0/
    └── ...
```

Useful batch flags:

```text
--skip-existing       Skip objects whose output summary.json already exists.
--continue-on-error   Keep running later objects if one object fails.
--dry-run             Print per-object execution commands without running them.
```
