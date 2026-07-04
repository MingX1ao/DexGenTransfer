# AnyGrasp + RoboDex Simulation Plan

## Goal

Build a clean AnyGrasp integration path for the RoboDex ManiSkill/SAPIEN simulation environment.

The first target is not policy training or teleoperation. The first target is a deterministic single-environment pipeline:

1. Start a RoboDex grasping environment.
2. Capture RGB-D from the RoboDex `base_camera`.
3. Convert the camera observation into the point cloud format expected by AnyGrasp.
4. Run AnyGrasp inference.
5. Transform predicted grasps from camera frame into RoboDex/SAPIEN world frame.
6. Save debug artifacts and verify that the predicted grasp is geometrically plausible around the simulated object.

## Scope

In scope:

- RoboDex task environment under `data/githubRepo/RoboDex`.
- AnyGrasp SDK under `data/githubRepo/anygrasp_sdk/grasp_detection`.
- Single env, CPU/GPU-compatible debug scripts.
- RGB-D observation extraction from ManiSkill `obs_mode="rgbd"` or equivalent sensor calls.
- Camera intrinsics/extrinsics extraction.
- Point cloud creation in the same convention used by AnyGrasp demo.
- AnyGrasp output parsing, filtering, and frame conversion.
- Debug exports for inspection.

Out of scope for the first pass:

- LeRobot datasets.
- Teleoperation.
- Offline diffusion / PPO training.
- Full robot motion planning and execution.
- Multi-env vectorized inference.
- Hand-specific grasp retargeting.

## Environment Assumptions

Use:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python
```

Expected core versions:

```text
mani_skill==3.0.0b22
gymnasium==0.29.1
torch==2.6.0
open3d==0.19.0
graspnetAPI==1.2.11
```

Do not force `numpy==1.20.3` or `transforms3d==0.3.1` unless AnyGrasp runtime breaks. The installed AnyGrasp demo is already known to run in the current environment.

RoboDex YCB assets must exist before importing `task.grasping`:

```text
/data/home/wjh/.maniskill/data/assets/mani_skill2_ycb/info_pick_v0.json
```

## Existing Inputs

AnyGrasp demo reference:

```text
data/githubRepo/anygrasp_sdk/grasp_detection/demo.py
```

The demo expects:

- RGB image as `float32`, shape `(H, W, 3)`, range `[0, 1]`.
- Depth image in millimeters, then converted with `scale = 1000.0`.
- Camera intrinsics `fx, fy, cx, cy`.
- Point cloud in camera frame:

```python
points_z = depths / scale
points_x = (xmap - cx) / fx * points_z
points_y = (ymap - cy) / fy * points_z
points = np.stack([points_x, points_y, points_z], axis=-1)
```

RoboDex grasping task reference:

```text
data/githubRepo/RoboDex/task/grasping.py
```

Relevant default camera:

```text
base_camera
width: 320
height: 240
fov: 58 deg
near: 0.01
far: 100
eye: [-0.5, -0.15, 0.6]
target: [-0.15, -0.15, 0.10]
```

## Proposed File Layout

Create small, testable modules under `code/anygrasp_sapien`:

```text
code/anygrasp_sapien/
├── README.md
├── plan.md
├── robodex_env.py          # create/reset RoboDex env and extract unwrapped env handles
├── rgbd.py                 # normalize ManiSkill RGB-D observations and camera params
├── pointcloud.py           # depth/intrinsics to AnyGrasp point cloud
├── anygrasp_runner.py      # import/load AnyGrasp once, run inference
├── transforms.py           # camera/world/grasp pose conversions
├── debug_export.py         # save rgb/depth/points/grasps metadata
└── scripts/
    ├── smoke_rgbd.py       # verify RGB-D extraction from RoboDex
    ├── smoke_anygrasp.py   # run AnyGrasp on one RoboDex frame
    └── inspect_grasp.py    # export visual/debug artifacts for one seed/object
```

Keep RoboDex source changes minimal. Prefer importing RoboDex as an external repo through `PYTHONPATH`.

## Phase 1: Environment Smoke Test

Objective: verify RoboDex can launch the target grasping environment with camera observations.

Steps:

1. Set `PYTHONPATH` to include RoboDex:

   ```bash
   export PYTHONPATH=/data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/RoboDex:${PYTHONPATH}
   ```

2. Import `task.grasping`.
3. Create a single env, likely starting with:

   ```python
   gym.make(
       "PickSpecificSingleYCB-v1",
       num_envs=1,
       obs_mode="rgbd",
       control_mode="pd_joint_pos",
       render_mode="rgb_array",
       obj_id=0,
   )
   ```

4. Reset with fixed seed.
5. Confirm observation contains `sensor_data/base_camera`.
6. Print RGB shape, depth shape, dtype, min/max values.

Acceptance:

- Env reset succeeds.
- `base_camera` RGB and depth are accessible.
- A debug RGB/depth pair can be saved.

## Phase 2: RGB-D Normalization

Objective: robustly convert ManiSkill camera output into NumPy arrays.

Implementation notes:

- Accept torch tensors or NumPy arrays.
- Remove batch dimension for `num_envs=1`.
- Normalize RGB to `float32` in `[0, 1]`.
- Determine depth convention from observed values:
  - If depth is already meters, keep meters.
  - If depth is integer millimeters, convert to meters.
- Mask invalid depth:

```text
depth > near
depth < workspace_far
finite(depth)
```

Acceptance:

- `rgb_float`: `(H, W, 3)`, `float32`, `[0, 1]`.
- `depth_m`: `(H, W)`, `float32`, meters.
- Depth statistics look physically plausible for tabletop scene.

## Phase 3: Camera Intrinsics and Point Cloud

Objective: reproduce AnyGrasp demo point-cloud construction from RoboDex camera parameters.

Implementation notes:

- Prefer reading camera intrinsics from ManiSkill `sensor_param`.
- Fallback: compute intrinsics from camera width/height/FOV.
- For vertical FOV:

```python
fy = height / (2 * tan(fov_y / 2))
fx = fy
cx = (width - 1) / 2
cy = (height - 1) / 2
```

- Build `points_cam` in AnyGrasp camera convention.
- Keep paired `colors` flattened with the same valid-depth mask.

Acceptance:

- Point cloud min/max is consistent with RoboDex camera placement.
- Open3D export can visualize the table/object cloud.

## Phase 4: AnyGrasp Runtime Wrapper

Objective: load AnyGrasp once and run it on RoboDex point clouds.

Implementation notes:

- Add SDK path at runtime:

```text
data/githubRepo/anygrasp_sdk/grasp_detection
```

- Use the same required runtime files as the validated demo:

```text
gsnet.so
lib_cxx.so
license/
log/checkpoint_detection.pth
```

- Match README runtime environment:

```bash
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=12
```

- Mirror demo parameters:

```text
max_gripper_width <= 0.1
gripper_height = 0.03
dense_grasp = False
collision_detection = True
```

Acceptance:

- `AnyGrasp.load_net()` succeeds.
- A single RoboDex frame produces either a non-empty sorted `GraspGroup` or a clear "no grasp" result with saved debug inputs.

## Phase 5: Workspace Filtering

Objective: avoid feeding table/background-dominated point clouds into AnyGrasp.

Initial approach:

- Start with a broad camera-frame workspace based on observed point cloud bounds.
- Then add object-aware filtering from RoboDex state:
  - Use object pose and approximate bounding region in world frame.
  - Transform candidate points to world frame.
  - Keep points near the object and above the table.

Acceptance:

- The filtered cloud still contains the object.
- The table plane does not dominate predicted grasps.
- Repeated seeds produce stable non-empty candidates for easy YCB objects.

## Phase 6: Frame Conversion

Objective: convert AnyGrasp candidate poses into RoboDex/SAPIEN world frame.

Known frames to resolve:

- AnyGrasp point cloud frame: camera frame from depth projection.
- ManiSkill camera frame: verify axis convention from `sensor_param`/camera pose.
- SAPIEN world frame: task/table/object frame.
- Robot TCP frame: future execution target.

Implementation steps:

1. Export camera pose and intrinsics for each run.
2. Create a known synthetic point or use object center to validate camera-to-world transform.
3. Convert each grasp pose:

```text
T_world_grasp = T_world_camera @ T_camera_grasp
```

4. Save both camera-frame and world-frame grasp matrices.
5. Validate visually by drawing grasp axes around the object point cloud.

Acceptance:

- World-frame grasp centers lie near the object.
- Grasp approach directions are physically plausible.
- Transform test passes for a known point projected/unprojected through the camera.

## Phase 7: Debug Artifacts

For every smoke run, save:

```text
outputs/anygrasp_sapien/<run_name>/
├── rgb.png
├── depth.npy
├── depth_vis.png
├── camera_params.json
├── points_cam.npy
├── colors.npy
├── grasps_cam.npy
├── grasps_world.npy
└── summary.json
```

`summary.json` should include:

- env id
- robot uid
- object id/model id
- seed
- camera name
- RGB/depth shape
- point count before/after filtering
- grasp count
- top grasp score

## Phase 8: Minimal CLI

Provide a script like:

```bash
PYTHONPATH=/data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/RoboDex \
LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH} \
OMP_NUM_THREADS=12 \
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/smoke_anygrasp.py \
  --env-id PickSpecificSingleYCB-v1 \
  --obj-id 0 \
  --seed 0 \
  --camera base_camera \
  --checkpoint-path /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/grasp_detection/log/checkpoint_detection.pth \
  --output-dir outputs/anygrasp_sapien/smoke_seed0_obj0
```

Acceptance:

- Command runs from repo root.
- No GUI is required.
- Output directory contains RGB-D, point cloud, and grasp summary artifacts.

## Phase 9: Later Robot Execution

Only after perception is validated:

1. Select top grasp by score and reachability.
2. Convert grasp to Panda TCP target.
3. Add pre-grasp offset along approach axis.
4. Use RoboDex/ManiSkill control mode to move arm to pre-grasp and grasp pose.
5. Close gripper or map grasp width to the target robot hand.
6. Lift and evaluate object motion.

This is intentionally deferred because perception frame correctness must be verified first.

## Immediate Next Steps

1. Confirm YCB assets exist and `task.grasping` imports.
2. Implement `scripts/smoke_rgbd.py`.
3. Run `smoke_rgbd.py` with fixed seed and save RGB-D artifacts.
4. Implement point cloud conversion and Open3D export.
5. Wrap AnyGrasp inference and run `smoke_anygrasp.py`.
6. Validate camera-to-world transform with saved debug data.

## Risks

- ManiSkill RGB-D depth convention may differ from AnyGrasp demo assumptions.
- Camera frame axis convention may require an additional fixed transform.
- `base_camera` resolution/FOV may be too low for robust AnyGrasp; may need 640x480 or adjusted camera pose.
- YCB table/background points may dominate without object-aware filtering.
- AnyGrasp gripper geometry is parallel-jaw; RoboDex target hands may require a later retargeting layer.
- AnyGrasp SDK license and binary loading must be run in the same environment settings as the validated demo.
