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
├── execute_generator_grasp.py  # Planning and execution entry point
├── simulation/                 # RoboDex scenes, object setup, and free-hand agents
├── perception.py               # RGB-D extraction and point-cloud fusion
├── execution.py                # Finger closure, contact checks, and lift execution
└── export.py                   # Images, metadata, and video export
```

Model definitions, checkpoint contracts, inference, MANO-to-robot retargeting,
and contact refinement are provided by the sibling `grasp_generator` package.

## Requirements

Follow the [environment instructions](../README.md#getting-started) and
[asset guide](../docs/assets.md#sapien-planning-and-execution). Run from
the repository root with a working SAPIEN renderer.

| Input | Default path | Override |
| --- | --- | --- |
| RoboDex | `data/githubRepo/RoboDex` | `--robodex-root` |
| MANO | `data/HandsAndObejects/mano` | `--mano-root` |
| [Bundled robot hands](../data/HandsAndObejects/hands/) | `data/HandsAndObejects/hands` | `--hand-assets-root` |
| DexGraspNet meshes | `data/githubRepo/DexGraspNet/meshdata` | `--dexgraspnet-mesh-root` |

Supply a [generator checkpoint](../checkpoints/README.md#grasp-generator)
trained on fused world-frame observations. The optional segmentation
checkpoint must use the same frame.

## Run a grasp

Plan and export a grasp for a YCB object:

```bash
python -m sapien_env.execute_generator_grasp \
  --robodex-root data/githubRepo/RoboDex \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint checkpoints/grasp_generator/dexgentransfer_group3_ema.pt \
  --obj-id 2 --seed 0 \
  --output-dir outputs/sapien_env/ycb_obj2
```

Add `--execute` to run the close, contract, settle, and lift sequence. The
commanded lift height defaults to 0.10 m and can be set with `--lift-height-m`.

Object selection defaults to keeping fused world points more than 2 mm above
the tabletop. Set `--world-z-segmentation-min-m` to change this threshold, or
provide `--segmentation-checkpoint path/to/segmentation.pt` to use learned
segmentation.

Choose a [supported right hand](../README.md#supported-hands) and a
compatible RoboDex environment ID.

For DexGraspNet objects, select the registered DexGraspNet environment:

```bash
python -m sapien_env.execute_generator_grasp \
  --env-id AnyGraspDexGraspNetPick-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint checkpoints/grasp_generator/dexgentransfer_group3_ema.pt \
  --obj-id 2 --seed 0 \
  --output-dir outputs/sapien_env/dexgraspnet_obj2 \
  --execute
```

The same numeric ID can identify different objects in YCB and DexGraspNet.

Certain YCB objects use predefined yaw offsets, persistent invisible object
supports, and finger contraction settings. These choices and the effective
object pose are recorded in `summary.json`. Configure the support height with
`--object-suspension-height-m`.

List all parameters:

```bash
python -m sapien_env.execute_generator_grasp --help
```

Direct script execution is also available from the repository root:

```bash
python sapien_env/execute_generator_grasp.py --help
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
