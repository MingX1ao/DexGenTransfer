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

### Grasp Generator Dex-Hand Planning

Runs the MANO grasp generator and contact head directly from the wrist-camera
point cloud, retargets the MANO prior to a robot hand, then refines the robot
hand seed against the predicted contact map. This path does not use AnyGrasp.
The first implementation exports the planned seed/refined hand poses and debug
PLYs; execution is intentionally disabled until the dex-hand action layout is
validated per robot.

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --obj-id 2 \
  --seed 0 \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/<run_id>/best.pt \
  --output-dir outputs/anygrasp_sapien/execute_generator_grasp_seed0_obj2
```

Expected outputs:

```text
summary.json
camera_params.json
rgb.png
depth_vis.png
generator_points_world.ply
contact_scores_world.ply
robot_seed_wrist.ply
robot_refined_wrist.ply
planning_base_camera.mp4
planning_side_camera.mp4
planning_wrist_camera.mp4
```

The current hand registry defaults `sharpa_wave_right` to RoboDex robot
`panda_sharpa_hand_right` and policy camera `base_camera`. RoboDex also exposes
the Sharpa `wrist_camera`, but its current mounted pose is side-facing at reset
and may not see the object. The debug script still exports `base_camera`,
`side_camera`, and `wrist_camera` videos so the wrist-camera extrinsic can be
calibrated before using it as the direct visual input. The generator debug
script uses a raised, pulled-back `base_camera` default view so the robot
installation is visible in `planning_base_camera.mp4`.

The policy depth image is currently captured from `base_camera`, then cropped
around the simulated object center with `--object-crop-half-extents-m` and
transformed into the current robot TCP/wrist frame before normalization and
generator inference. This object-only crop is a simulator debugging shortcut for
testing the generator/contact/refinement flow before handling full-scene
segmentation. Nearby robot palm/fingertip points are excluded with
`--robot-point-exclusion-radius-m`, and the point-cloud debug exports are kept
in world coordinates. For single dexterous-hand robots, the script defaults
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
