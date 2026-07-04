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

### Perception Debug Bundle

Runs RoboDex reset, captures `base_camera` RGB-D, runs AnyGrasp, and writes a
camera-view grasp overlay.

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/export_debug_bundle.py \
  --obj-id 2 \
  --seed 0 \
  --output-dir outputs/anygrasp_sapien/debug_bundle_seed0_obj2
```

Expected outputs:

```text
base_camera.mp4
camera_params.json
depth_vis.png
grasp_overlay.png
rgb.png
summary.json
```

No `.npy` files are written by this script.

Camera pose can be overridden without changing RoboDex source:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/export_debug_bundle.py \
  --head-camera-eye 0.38 -0.32 0.52 \
  --head-camera-target -0.08 -0.02 0.13
```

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
  --steps-per-phase 30 \
  --fps 20
```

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
top_grasp_score
grasp_center_cam
grasp_center_world
initial_object_height
final_object_height
lift_delta
is_grasping_after_close
is_grasping_after_lift
```

Current execution uses the AnyGrasp center and orientation directly. The default
sensor resolution is 640x480 for the wrist policy camera, top/base debug
camera, and side debug camera. `side_camera` is parallel to the table and is
only used for videos and overlay images, not as policy input.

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
  -- --steps-per-phase 30 --fps 20
```

Arguments after the standalone `--` are passed through to `execute_grasp.py`.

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
--dry-run             Print the per-object execute_grasp.py commands without running them.
```
