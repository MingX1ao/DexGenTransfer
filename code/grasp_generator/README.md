# Grasp Generator

Generate MANO grasps from object point clouds and retarget them to robot hands.
The release workflow is **generator ? retargeting ? geometric contact refinement**.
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

Run commands from the repository root. The examples below use Bash syntax:

```bash
conda env create -f code/grasp_generator/env.yml
conda activate grasp-generator
export PYTHONPATH=code
```

In PowerShell, set `$env:PYTHONPATH = "code"` and run each command on one line,
or replace the Bash line continuation with a PowerShell backtick.

Provide licensed MANO models under:

```text
data/HandsAndObejects/mano/models/MANO_RIGHT.pkl
data/HandsAndObejects/mano/models/MANO_LEFT.pkl
```

Robot-hand URDFs and meshes default to `data/HandsAndObejects/hands`.
Checkpoints, datasets, licensed models, and robot assets are supplied separately.
Use the asset-root options exposed by each command to override these paths.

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
camera-frame MANO pairs; preserve their coordinate frame when using the resulting
checkpoint for offline inference.

Optional `segmentation` and `segmentation_cache` input modes accept externally
supplied frozen segmentation weights or an existing prediction cache. They do
not train a segmentation model. Geometric refinement derives finger contacts
from the generated MANO mesh.

For distributed generator training, replace `python` with
`torchrun --standalone --nproc_per_node=NUM_GPUS` before the same `-m` command.
Training writes checkpoints and metrics to a run directory beneath `--output-root`.

## Grasp inference and execution

Use the [SAPIEN entry point](../sapien_env/README.md#run-a-grasp) to generate,
retarget, refine, and optionally execute a grasp from RGB-D observations.
The execution pipeline saves point clouds, meshes, poses, and execution videos.
