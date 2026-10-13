# SAPIEN Grasp Execution

Generate, retarget, refine, and execute dexterous grasps in RoboDex/SAPIEN.

The pipeline fuses RGB-D observations from the base and side cameras, selects
object points, predicts a MANO grasp with the generator, retargets it to the
selected robot hand, and refines the pose using geometric finger contacts from
the generated MANO mesh. Optional execution places the free hand at the refined
pose, closes and contracts the fingers, settles, and lifts the object.

## Package layout

```text
sapien_env/
├── scripts/execute_generator_grasp.py  # Planning and execution entry point
├── generator/                         # Checkpoint loading and MANO inference
├── retargeting/                       # Robot-hand registry and adapters
├── refinement/                        # Semantic contact optimization and geometry
├── simulation/                        # RoboDex scenes and free-hand agents
├── perception/                        # RGB-D extraction and point-cloud fusion
├── control/                           # Finger closure and object lift execution
└── io/                                # Images, metadata, and video export
```

Model definitions and MANO-to-robot retargeting are provided by the sibling
`grasp_generator` package.

## Requirements

Use an environment with compatible RoboDex, ManiSkill, and SAPIEN versions,
plus the dependencies required by `grasp_generator`:

- PyTorch, NumPy, SciPy, Gymnasium, Pillow, ImageIO, and an FFmpeg backend.
- `smplx`, `pytorch_kinematics`, and `trimesh` for MANO and robot-hand geometry.
- A compatible grasp-generator checkpoint. Its `coordinate_contract.physical_frame`
  must be `robodex_world_z_up` and its `pointcloud_view` must be `fused`.
- Licensed MANO assets and the URDF/mesh assets for the selected robot hand.
- RoboDex's `task/grasping.py` and the required YCB or DexGraspNet object assets.
- A working SAPIEN rendering environment.

Run commands from the repository root. Default resource paths are:

| Resource | Default path | Override |
| --- | --- | --- |
| RoboDex | `data/githubRepo/RoboDex` | `--robodex-root` |
| MANO | `data/HandsAndObejects/mano` | `--mano-root` |
| Robot hands | `data/HandsAndObejects/hands` | `--hand-assets-root` |

Checkpoints, licensed models, and simulation assets are supplied separately.

## Run a grasp

Plan and export a grasp for a YCB object:

```bash
python code/sapien_env/scripts/execute_generator_grasp.py \
  --robodex-root data/githubRepo/RoboDex \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint path/to/generator.pt \
  --obj-id 2 --seed 0 \
  --output-dir outputs/sapien_env/ycb_obj2
```

Add `--execute` to run the close, contract, settle, and lift sequence. The
commanded lift height defaults to 0.10 m and can be set with `--lift-height-m`.

Object selection defaults to keeping fused world points more than 2 mm above
the tabletop. Set `--world-z-segmentation-min-m` to change this threshold, or
provide `--segmentation-checkpoint path/to/segmentation.pt` to use learned
segmentation. The segmentation checkpoint must use the same fused world frame.

The supported right hands are `sharpa_wave_right`, `shadow_hand_right`,
`wuji_hand2_beta1_right`, `allegro_hand_right`, and `leap_hand_right`. Use a
compatible RoboDex environment ID for the selected hand.

For DexGraspNet objects, select the registered DexGraspNet environment:

```bash
python code/sapien_env/scripts/execute_generator_grasp.py \
  --env-id AnyGraspDexGraspNetPick-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint path/to/generator.pt \
  --obj-id 2 --seed 0 \
  --output-dir outputs/sapien_env/dexgraspnet_obj2 \
  --execute
```

DexGraspNet meshes default to `data/githubRepo/DexGraspNet/meshdata`.
Object IDs are dataset-specific; the same numeric ID can identify different
objects in YCB and DexGraspNet.

Certain YCB objects use predefined yaw offsets, persistent invisible object
supports, and finger contraction settings. These choices and the effective
object pose are recorded in `summary.json`. Configure the support height with
`--object-suspension-height-m`.

List all parameters:

```bash
python code/sapien_env/scripts/execute_generator_grasp.py --help
```

The module entry point is also available when `code` is on `PYTHONPATH`:

```bash
PYTHONPATH=code python -m sapien_env.scripts.execute_generator_grasp --help
```

## Outputs

All point clouds and meshes use the RoboDex world frame, with z pointing up
and distances measured in meters.

| Output | Contents |
| --- | --- |
| `rgb.png`, `depth_vis.png` | Planning RGB-D view from the side camera |
| `camera_params.json` | Camera intrinsics and extrinsics |
| `scene_points_world.ply` | Fused scene point cloud |
| `<camera>_points_after_depth_filter_world.ply` | Per-camera point clouds after depth filtering |
| `segmented_object_points_world.ply` | Object points used by the generator |
| `semantic_contact_labels_world.ply` | Geometric MANO finger-contact labels |
| `mano_prior_world.ply` | Generated MANO mesh |
| `retargeted_hand_world.ply` | Robot hand before refinement |
| `refined_hand_world.ply` | Robot hand after refinement |
| `summary.json` | Poses, joint values, refinement metrics, and execution result |
| `execution_<camera>.mp4` | Execution video when `--execute` is enabled |

`summary.json` records `planned_from_rgbd_not_executed`, `success`, or
`failed_grasp`. Refinement and execution exceptions save the available outputs
and report `semantic_refinement_error` or `execution_error` before propagating
the exception. Success means the simulator still detects a grasp after lifting.

Use a separate output directory for each object and seed. Reusing a directory
replaces generated files and clears the previous refined mesh and execution
videos before refinement.
