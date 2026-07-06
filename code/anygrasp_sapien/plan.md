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
- Verified that the grasp pose produced by AnyGrasp and the grasp pose actually
  executed by the robot are equivalent up to negligible numerical error. Current
  failures should not be attributed to a mismatch between the AnyGrasp gripper
  strategy and the executed Panda gripper strategy.
- Added `--max-attempts` retry support to `execute_grasp.py`. After a failed
  lift, the environment is reset with the same seed, AnyGrasp is rerun, and the
  next candidate in the top-k list is executed.

## Current Entry Points

Single execution:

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

### 1. Classify and Handle IK Failures

Some predicted grasps are not reachable by the Panda controller because the
requested TCP pose has no valid IK solution.

Planned work:

- Detect and record IK failures separately from physical grasp failures.
- Try the next-ranked AnyGrasp candidate when the top candidate is unreachable.
- Add reachability-related fields to `summary.json` and `batch_summary.json`.
- Keep the verified AnyGrasp-to-Panda TCP mapping unchanged unless a new
  calibration check shows a real geometric error.

### 2. Reduce Open-Loop Execution Failures

The current execution is open loop. During pre-grasp, descent, or closure, the
gripper can contact the object and move it, but the remaining trajectory is not
updated from the new object pose.

Planned work:

- Record object pose changes during each execution phase.
- Identify failures where contact before closure moves the object away from the
  planned grasp.
- Evaluate the reset-and-next-candidate retry strategy against the single-attempt
  baseline.
- Consider stopping descent or recomputing the target when unexpected object
  motion is detected.

### 3. Improve Coverage Beyond Top-Down AnyGrasp

AnyGrasp currently provides top-down grasp proposals in this pipeline. This is
hard for objects with irregular or unsuitable top geometry, such as the yellow
mustard bottle.

Planned work:

- Track failures caused by object shape/top-surface geometry separately from IK
  and open-loop control failures.
- Inspect top-view and wrist-view overlays for known difficult objects.
- Evaluate whether non-top-down candidates, alternate camera viewpoints, or
  object-specific fallback strategies are needed.

### 4. Tune Workspace and Camera Setup

The workspace is currently centered around the known RoboDex object center in
camera frame. This is sufficient for controlled debugging, but may need tuning.

Possible improvements:

- Narrow the workspace around object geometry rather than only object center.
- Filter table/background points more aggressively.
- Compare `hand_camera` and `base_camera` policy inputs.
- Tune head camera eye/target for clearer top-view inspection.

## Risks

- AnyGrasp gripper geometry is parallel-jaw; later dexterous hand retargeting
  will require a separate mapping layer.
- Euler conversion for `pd_ee_pose` can be fragile near singular rotations.
- Some AnyGrasp candidates are unreachable because the requested Panda TCP pose
  has no valid IK solution.
- Current open-loop motion does not react when the object moves after contact.
- Top-down AnyGrasp proposals can fail on objects whose top geometry is
  irregular or unsuitable for stable grasping.
- Current motion does not include collision-aware motion planning.
- Camera-frame convention mistakes can still appear as plausible overlays if
  only one camera view is inspected.
- AnyGrasp SDK license and binary loading require the same environment settings
  as the validated demo.
