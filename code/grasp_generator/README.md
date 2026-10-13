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
  training/         # Generator losses and exponential moving average
  inference/        # Checkpoint loading and MANO prediction utilities
  retargeting/      # MANO-to-robot adapters and mesh export
  evaluation/       # Static grasp metrics
  scripts/
    datasets/       # DexGraspNet preprocessing and GRAB sequence extraction
    train/          # Grasp-generator training
    export/         # PLY inference and evaluation mesh export
    eval/           # Static evaluation and ablation evaluation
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
python -m grasp_generator.scripts.train.train_grasp_generator \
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

## Predict from a PLY point cloud

Use an object-only point cloud in meters and in the coordinate frame expected
by the checkpoint:

```bash
python -m grasp_generator.scripts.export.export_grasp_from_ply \
  path/to/object.ply \
  --checkpoint path/to/generator.pt \
  --output-dir outputs/grasp_generator/prediction
```

The command exports the input cloud, the predicted MANO mesh, and prediction
metadata. Add `--hand-type sharpa` to retarget and export a Sharpa robot mesh.
This standalone exporter supports Sharpa; the SAPIEN pipeline supports Sharpa,
Shadow, Wuji Hand2, Allegro, and Leap and includes geometric refinement and
optional simulation execution. See the [SAPIEN entry point](../sapien_env/README.md#run-a-grasp).

## Static evaluation

Evaluate generator ? retargeting ? refinement grasps on object meshes:

```bash
python -m grasp_generator.scripts.eval.evaluate_static_metrics_datasets \
  --generator-checkpoint path/to/generator.pt \
  --hand-type sharpa_wave_right \
  --datasets DexGraspNet \
  --dexgraspnet-mesh-root data/githubRepo/DexGraspNet/meshdata \
  --dexgraspnet-packed-root path/to/robodex_world_rollouts \
  --output-dir outputs/grasp_generator/evaluation/static_metrics_sharpa
```

The packed root supplies held-out object IDs; an explicit
`--dexgraspnet-eval-list` can supply them instead. ContactDB, YCB, and EGAD are
also supported through `--datasets` and their corresponding root options.
The evaluator exports meshes, per-object metrics, and summary statistics.
`evaluate_ablation_static_metrics_datasets` provides generator ablation comparisons.
Pass `--group1-checkpoint`, `--group2-checkpoint`, and `--group3-checkpoint` for
the selected groups; ablation 4 uses the group 3 checkpoint with refinement.

Export coloured OBJ/PLY views from an evaluation directory:

```bash
python -m grasp_generator.scripts.export.export_evaluation_meshes \
  --evaluation-root outputs/grasp_generator/evaluation \
  --hand-types sharpa --obj DexGraspNet/OBJECT_ID
```

Replace `OBJECT_ID` with an exported object directory. The input hierarchy is
`static_metrics_<hand>/exports/<dataset>/<object>`; robot meshes must match the
selected hand's current URDF and visual vertex ordering.

Serialized dataset format identifiers and checkpoint architecture fields are
preserved. Use the module paths above for the released command-line tools.
