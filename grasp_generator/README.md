# Grasp Generator

Generate MANO grasps from object point clouds and retarget them to robot hands.
The release workflow is **generator → retargeting → geometric contact refinement**.
Simulation and execution are provided by [sapien_env](../sapien_env/README.md).

## Package layout

```text
grasp_generator/
  models/           # Grasp generator and optional pretrained segmentation inference
  datasets/         # Packed MANO and RoboDex world-rollout readers
  data_generation/  # MANO fitting and geometry utilities
  training.py       # Generator losses and exponential moving average
  inference/        # Shared checkpoint contracts, point preprocessing, and runtime
  retargeting/      # Hand registry, MANO-to-robot adapters, and grasp export
  refinement/       # Contact geometry, semantic labels, and pose refinement
  scripts/
    datasets/       # DexGraspNet preprocessing and GRAB sequence extraction
    train_grasp_generator.py
```

## Environment and assets

Follow the [environment instructions](../README.md#getting-started) and
[asset guide](../docs/assets.md). Run commands from the repository root.

## Dataset preparation

Build packed MANO pairs from DexGraspNet:

```bash
python -m grasp_generator.scripts.datasets.build_dexgraspnet_dataset \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/dexgraspnet_packed \
  --num-workers 4 --gpu-ids 0 --batch-size 32
```

This offline builder places objects on a table and generates randomized side
camera observations. Model-facing point and grasp arrays use the camera frame;
placement transforms and geometry arrays are also stored for downstream use.
A checkpoint trained on this data has a different coordinate contract from the
fused RoboDex world-frame checkpoint required by `sapien_env`.

Extract approach, contact, and lift segments from GRAB sequences:

```bash
python -m grasp_generator.scripts.datasets.build_grab_dataset \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grab_sequences
```

The GRAB command exports motion segments. These segments require further
conversion into paired or RoboDex world-rollout data before generator training.

`filter_dexgraspnet_grasps_by_workspace` can filter source grasps against the
configured workspace before preprocessing. Each dataset command exposes its
options through `--help`.

## Train the grasp generator

For SAPIEN execution, use an existing RoboDex world-rollout dataset with fused
views, object-only partial points, and a `robodex_world_z_up` coordinate contract:

```bash
python -m grasp_generator.scripts.train_grasp_generator \
  --packed-root path/to/robodex_world_rollouts \
  --partial-points-source object \
  --point-translation-normalization object_partial_bbox \
  --rollout-view fused \
  --output-root outputs/grasp_generator/training \
  --epochs 50 --batch-size 64
```

`--packed-root` is required. Training uses object-only partial clouds by default
and trains only the grasp generator. The dataset reader also supports packed
camera-frame MANO pairs. For those checkpoints, use the model directly
in its training frame. The world-frame runtime below requires fused rollouts.

Optional `segmentation` and `segmentation_cache` input modes accept externally
supplied frozen segmentation weights or an existing prediction cache. They do
not train a segmentation model. Geometric refinement derives finger contacts
from the generated MANO mesh.

For distributed generator training, replace `python` with
`torchrun --standalone --nproc_per_node=NUM_GPUS` before the same `-m` command.
Training writes `args.json`, `metrics.jsonl`, `best.pt` and
`latest.pt` under `--output-root/<run-id>/`. Use `--run-id` to name the run.

## Offline inference

The [example scene](../data/scene_points_world.ply) shows a YCB cracker box
on a table at z = 0. The two cameras contribute 4,096 points each in world
coordinates, in meters. The hand models and scene are included. Supply the
[generator weights](../checkpoints/README.md#grasp-generator) and
[MANO](../docs/assets.md#generator-and-retargeting) to run this example
without a simulator.

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import trimesh

from grasp_generator.inference.runtime import GeneratorRuntime, GeneratorRuntimeConfig
from grasp_generator.retargeting.hand_registry import get_hand_adapter

cloud = trimesh.load("data/scene_points_world.ply", process=False)
config = GeneratorRuntimeConfig(
    generator_checkpoint=Path("checkpoints/grasp_generator/dexgentransfer_group3_ema.pt"),
    segmentation_checkpoint=None,
    device="cpu",
)
runtime = GeneratorRuntime(config=config, hand_adapter=get_hand_adapter("allegro_hand_right"))
result = runtime.run(np.asarray(cloud.vertices, dtype=np.float32))
print(result.wrist_translation)
print(dict(zip(result.robot_joint_names, result.robot_joints)))
PY
```

Replace `allegro_hand_right` with any [supported hand](../README.md#supported-hands)
to reuse the same observation. The runtime uses a 2 mm height threshold and resamples the object to 2,048
points by default. The returned joint angles are in radians. For geometric
contact refinement, see the next section.

## Grasp execution

Use the [SAPIEN entry point](../sapien_env/README.md#run-a-grasp) to generate,
retarget, refine, and optionally execute a grasp from RGB-D observations.
The execution pipeline saves point clouds, meshes, poses, and execution videos.
