# AnyGrasp + RoboDex Simulation Plan

## Current Goal

Maintain a clean AnyGrasp integration path for the RoboDex ManiSkill/SAPIEN
grasping environment.

The current pipeline is a deterministic single-environment loop:

1. Start a RoboDex grasping environment.
2. Capture RGB-D from the wrist `hand_camera` policy view plus top
   `base_camera` and table-parallel `side_camera` debug views.
3. Convert the policy-camera RGB-D observation into the point cloud convention
   expected by AnyGrasp.
4. Run AnyGrasp inference.
5. Transform the selected grasp from camera CV frame into RoboDex/SAPIEN world
   frame.
6. Convert the grasp orientation into a Panda `panda_hand_tcp` target.
7. Execute pre-grasp, descend, close, and lift with `pd_ee_pose`.
8. Save RGB-D, overlays, videos, summaries, and batch-run records.

## Completed

- Validated the upstream AnyGrasp SDK demo in the `grasp-generator` conda
  environment.
- Added RoboDex environment creation through `code/anygrasp_sapien/simulation`.
- Added RGB-D extraction from ManiSkill `obs_mode="rgbd"` observations.
- Added camera intrinsics/extrinsics extraction from `sensor_param`.
- Added AnyGrasp-compatible point cloud construction from OpenCV camera
  intrinsics.
- Added AnyGrasp runtime wrapper around the SDK under
  `data/githubRepo/anygrasp_sdk/grasp_detection`.
- Added object-centered camera-frame workspace limits using the RoboDex object
  pose.
- Added camera CV to world frame conversion using ManiSkill `extrinsic_cv`.
- Added conversion from AnyGrasp rotation to Panda TCP rotation.
- Added debug exports:
  - `rgb.png`
  - `rgb_side.png`
  - `rgb_top.png`
  - `depth_vis.png`
  - `camera_params.json`
  - `grasp_overlay_initial.png`
  - `grasp_overlay_initial_side.png`
  - `grasp_overlay_initial_top.png`
  - `summary.json`
- Added execution videos for `base_camera`, `side_camera`, and `hand_camera`.
- Raised default camera output resolution to 640x480 for wrist, top, and side
  views.
- Switched execution to always use AnyGrasp orientation; no vertical fallback is
  retained.
- Removed the fixed world-z grasp height offset so the grasp target uses
  AnyGrasp's predicted center directly.
- Added batch execution over multiple `obj-id` values with per-object output
  directories and `batch_summary.json`.
- Documented local script usage in `README.md`.

## Current Entry Points

Single execution:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/execute_grasp.py \
  --obj-id 2 \
  --seed 0 \
  --output-dir outputs/anygrasp_sapien/execute_grasp_seed0_obj2 \
  --steps-per-phase 30 \
  --fps 20
```

Batch execution:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/batch_execute_grasps.py \
  --obj-ids 2 3 4 \
  --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_grasps \
  --continue-on-error \
  -- --steps-per-phase 30 --fps 20
```

Perception/debug bundle:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/export_debug_bundle.py \
  --obj-id 2 \
  --seed 0 \
  --output-dir outputs/anygrasp_sapien/debug_bundle_seed0_obj2
```

Required runtime environment:

```bash
export PYTHONPATH=/data/home/wjh/Gripper-Hand-Adapter/code:/data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/RoboDex
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=12
export CUDA_VISIBLE_DEVICES=0
```

The SAPIEN/ManiSkill rendering scripts must run outside the restricted sandbox.

## Coordinate Contract

- Policy point clouds are built in OpenCV-style camera CV frame:
  - `x = (u - cx) / fx * z`
  - `y = (v - cy) / fy * z`
  - `z = depth_m`
- ManiSkill `extrinsic_cv` is treated as `world -> camera_cv`.
- Camera point to world point:

```text
p_world = R_cv_world.T @ (p_camera_cv - t_cv_world)
```

- AnyGrasp `rotation_matrix` is transformed from camera CV frame to world frame.
- The current Panda TCP mapping assumes:
  - AnyGrasp local x axis is approach.
  - AnyGrasp local y axis is binormal/closing-related.
  - Panda TCP local z axis should align with approach.
  - Panda TCP local y axis should align with the AnyGrasp binormal after
    orthogonalization.
- Panda `pd_ee_pose` uses absolute `panda_hand_tcp` pose in robot root frame.
  RoboDex currently places the Panda root with translation only, so root
  orientation matches world orientation.

## Remaining Work

### 1. Validate TCP and Grasp Frame Alignment

The main unresolved issue is whether AnyGrasp's grasp frame center and axes are
geometrically equivalent to Panda's `panda_hand_tcp` target frame.

Checks to add:

- Record actual TCP pose at pre-grasp, close, and lift.
- Record left/right finger and finger pad poses at close.
- Compare AnyGrasp gripper mesh centerline against Panda finger centerline.
- Verify whether a fixed offset along approach is needed between AnyGrasp
  gripper frame and `panda_hand_tcp`.

### 2. Improve Approach Trajectory

Current motion uses a pre-grasp offset along world `+z`, then descends to the
grasp center. This is simple but not frame-consistent for non-top-down grasps.

Planned improvement:

- Move pre-grasp offset along negative/positive AnyGrasp approach axis after the
  TCP frame convention is validated.
- Keep the final grasp target at the AnyGrasp center unless the TCP calibration
  check proves a geometric offset is required.

### 3. Evaluate Batch Results

Use `batch_execute_grasps.py` to collect a small object-id sweep and inspect:

- AnyGrasp candidate count.
- Top grasp score and width.
- Final TCP position.
- Lift delta and max lift delta.
- `is_grasping_after_close` and `is_grasping_after_lift`.
- Wrist and top-view overlays.

This should identify whether failures are object-specific, pose-specific, or
systematic frame/TCP alignment errors.

### 4. Tune Workspace and Camera Setup

The workspace is currently centered around the known RoboDex object center in
camera frame. This is sufficient for controlled debugging, but may need tuning.

Possible improvements:

- Narrow the workspace around object geometry rather than only object center.
- Filter table/background points more aggressively.
- Compare `hand_camera` and `base_camera` policy inputs.
- Tune head camera eye/target for clearer top-view inspection.

## Risks

- AnyGrasp gripper frame semantics may not match Panda `panda_hand_tcp`.
- AnyGrasp gripper geometry is parallel-jaw; later dexterous hand retargeting
  will require a separate mapping layer.
- Euler conversion for `pd_ee_pose` can be fragile near singular rotations.
- Current motion does not include collision-aware motion planning.
- Camera-frame convention mistakes can still appear as plausible overlays if
  only one camera view is inspected.
- AnyGrasp SDK license and binary loading require the same environment settings
  as the validated demo.
