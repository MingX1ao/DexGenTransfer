# Grasp Generator

DexGraspNet/GRAB dexterous grasp generation with MANO as the intermediate hand
representation. Run all commands from the repository root.

## Environment

```bash
conda env create -f code/grasp_generator/env.yml
# Update an existing environment:
conda env update -f code/grasp_generator/env.yml --prune
```

Required MANO assets:

```text
data/HandsAndObejects/mano/models/MANO_RIGHT.pkl
data/HandsAndObejects/mano/models/MANO_LEFT.pkl
```

## Dataset Generation

### Packed DexGraspNet V7

Smoke test:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 \
  --smoke-test \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grasp_generator_v7_world_scene_smoke \
  --num-workers 2 \
  --gpu-ids 0 \
  --overwrite
```

Full build:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --scene-num-points 8192 \
  --object-num-points 2048 \
  --full-num-points 2048 \
  --num-workers 8 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --batch-size 32 \
  --landmark-fit-steps 100 \
  --skip-force-closure \
  --overwrite
```

Inspect packed samples:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_wrist_scene_packed_v5 \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --output-dir outputs/grasp_generator/world_scene_packed_v7_debug \
  --mano-asset-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --split val \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --overwrite
```

### GRAB Approach Data

Small build:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_grab_mano_approach_dataset \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grab_mano_approach_smoke \
  --max-sequences 20 \
  --overwrite
```

Full build:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_grab_mano_approach_dataset \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grab_mano_approach_v6 \
  --overwrite
```

Render selected sequences by repeating `--sample-id`:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.render_grab_mano_approach_videos \
  --dataset-root outputs/grasp_generator/grab_mano_approach_v6 \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/grab_mano_approach_v6_debug \
  --sample-id s1__airplane_fly_1 \
  --sample-id s1__mug_lift \
  --overwrite
```

## DexGraspNet Workspace Filter

Filter raw grasps using the wrist orientation:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.filter_dexgraspnet_grasps_by_workspace \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --upward-cone-half-angle-deg 80 \
  --overwrite
```

Export samples from the filtered set:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_dexgraspnet_world_grasp \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --filter-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --output-dir outputs/grasp_generator/dexgraspnet_world_grasp_debug \
  --overwrite
```

Use `--filter-index <index>` for one retained row, or use `--object-code` and
`--grasp-index` for one explicit raw grasp.

## Point Segmentation

Train the segmentation model:

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_point_segmentation \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --output-root outputs/grasp_generator/train_point_segmentation \
  --batch-size 128 \
  --num-workers 8 \
  --epochs 50 \
  --learning-rate 1e-4 \
  --amp-dtype bf16 \
  --seed 0
```

Cache object-only point clouds:

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.datasets.cache_point_segmentation_predictions \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --checkpoint outputs/grasp_generator/train_point_segmentation/<run_id>/best.pt \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --threshold 0.5 \
  --point-count 2048 \
  --batch-size 32 \
  --num-workers 8 \
  --amp-dtype bf16
```

Inspect cached points and aligned contact targets:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_segmentation_cache_ply \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --output-dir outputs/grasp_generator/segmentation_cache_v8_debug \
  --split val \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --overwrite
```

Export segmentation predictions:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_point_segmentation_predictions \
  --checkpoint outputs/grasp_generator/train_point_segmentation/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --output-dir outputs/grasp_generator/point_segmentation_v8_debug \
  --split val \
  --num-objects 4 \
  --grasps-per-object 4 \
  --seed 0 \
  --threshold 0.5 \
  --resample-points 2048 \
  --device cuda:0 \
  --overwrite
```

## Training

### MANO Backbone

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_grasp_generator \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --output-root outputs/grasp_generator/train_grasp_generator_packed \
  --batch-size 64 \
  --num-workers 8 \
  --epochs 50 \
  --partial-points-source segmentation_cache \
  --point-translation-normalization object_partial_bbox \
  --seed 0
```

The training defaults are pinned to the non-ablation settings from the formal
group-3 run `20260802_121404`; the command above trains that group. Add
`--ablation-group 1` for the partial-point-cloud-only experiment. Group 1 reuses
the partial-cloud feature for the posterior path and disables both
latent-alignment terms. The normalized group and point source are stored in
checkpoint `args`; model-loading entry points recover them automatically. Group
2 selects the existing partial/full branches without latent alignment via
`--ablation-group 2`.

### Contact Head

The contact head is trained on the object-only partial point cloud and the
incremental MANO finger-contact arrays. Generate those arrays before training:

```bash
PYTHONPATH=code python \
  code/anygrasp_sapien/scripts/datasets/augment_finger_contact_maps.py \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --num-shards 8 \
  --overwrite
```

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_contact_head \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --backbone-checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --output-root outputs/grasp_generator/train_contact_head \
  --epochs 20 \
  --batch-size 64 \
  --num-workers 8 \
  --learning-rate 1e-4 \
  --positive-weight-alpha 10.0 \
  --mse-weight 0.25 \
  --point-translation-normalization object_partial_bbox \
  --amp-dtype bf16 \
  --seed 0
```

The contact head always queries the 2048-point GT object-only cloud and uses
`contact_target_finger`, `contact_binary_finger`, and `contact_finger` as soft,
binary, and finger-semantic supervision. There is no scene-point query option.
When `--segmentation-cache-root` is present, only the frozen backbone reads
cached segmentation points; omit the option to feed the same GT object-only
cloud to both the backbone and contact head. The checkpoint records the
resulting `object` or `segmentation_cache` runtime contract. The output contains
a soft contact score, a binary mask, and `0=none, 1=thumb, ..., 5=pinky`
finger labels.

Audit packed GT contact labels:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.audit_packed_mano_contact \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --output-dir outputs/grasp_generator/contact_target_v7_audit \
  --split val \
  --num-objects 16 \
  --grasps-per-object 16 \
  --seed 0 \
  --export-samples 16 \
  --overwrite
```

## Prediction Exports

### Generated-MANO Geometric Contacts

Use this baseline to generate a finger-semantic contact map directly from the
MANO pose sampled by the diffusion model. It does not load or use a contact-head
checkpoint. For every object point, the script queries the nearest surface
vertex from each of the five MANO finger regions. The closest distance produces
the soft score, the 5 mm cutoff produces the binary mask, and the nearest finger
produces the `0=none, 1=thumb, ..., 5=pinky` label.

Run on a deterministic selection of validation objects and grasps:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_mano_geometric_contacts \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/mano_geometric_contact_debug \
  --split val \
  --num-objects 4 \
  --grasps-per-object 2 \
  --diffusion-steps 100 \
  --mano-betas zero \
  --seed 0 \
  --device cuda:0 \
  --overwrite
```

### Contact-Head Predictions

Export contact-head predictions:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_contact_head_predictions \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --output-dir outputs/grasp_generator/contact_head_finger_debug \
  --split val \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --device cuda:0 \
  --overwrite
```

Export grasp, contact, retargeting, and refinement results:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_grasp_generator_predictions \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/prediction_v8_debug \
  --split val \
  --num-objects 4 \
  --grasps-per-object 1 \
  --diffusion-steps 100 \
  --seed 0 \
  --device cuda:0 \
  --overwrite
```

Omit `--contact-checkpoint` and `--hand-type` for MANO-only prediction export.

Run prior inference directly on a PLY object point cloud (coordinates must be in
meters):

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.export_grasp_generator_predictions_from_ply \
  path/to/object_points.ply \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/ply_prediction \
  --device cuda:0 \
  --overwrite
```

The standalone PLY input has no ground-truth grasp or full point cloud, so this
entry point exports the prior MANO prediction but not the dataset exporter's GT,
posterior, contact-error, or metric files. Pass `--hand-type` to additionally
export a retargeted robot hand.

## GT Contact Refinement Sweep

Use this exporter to compare semantic finger-contact and force-closure
refinement without grasp-generator or contact-head prediction. It requires a
RoboDex world dataset augmented by `augment_finger_contact_maps.py`; the script
uses the fused object cloud, finger-only soft scores, binary contacts, and the
`0=none, 1=thumb, ..., 5=pinky` labels. Missing or inconsistent semantic fields
are errors.

Define the sweep in a JSON file, for example
`outputs/grasp_generator/gt_contact_refinement_sweep.json`:

```json
{
  "modes": [
    "retarget_only",
    "semantic_contact",
    "force_closure",
    "semantic_then_force_closure",
    "force_closure_then_semantic"
  ],
  "fixed": {
    "semantic.record_history": true,
    "semantic.contact_weight": 5.0,
    "semantic.coverage_weight": 0.25,
    "semantic.penetration_weight": 200.0,
    "force_closure.steps": 20,
    "force_closure.num_object_points": 1024,
    "force_closure.surface_samples_per_geometry": 64
  },
  "grid": {
    "semantic.learning_rate": [0.001, 0.005, 0.01],
    "semantic.steps": [20, 50],
    "semantic.top_contact_points_per_finger": [16, 32]
  }
}
```

Run the sweep:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_gt_contact_refinement \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --sweep-config outputs/grasp_generator/gt_contact_refinement_sweep.json \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/gt_contact_refinement_sweep \
  --split val \
  --retarget-landmark-fit-steps 20 \
  --optimization-device cuda:0 \
  --num-objects 4 \
  --grasps-per-object 1 \
  --seed 0 \
  --overwrite
```

Repeat `--sample-index` to scan fixed split-local samples. Use `--dry-run` to
inspect the expanded trial contracts, `--max-trials N` for a short scan, and
`--skip-existing` to resume an identical sweep. `--continue-on-error` records a
failed sample and continues with the remaining trials.

The output layout is:

```text
sweep_manifest.json
summary.json
shared/<sample>/
  gt_mano_world.ply
  object_points_world.ply
  finger_contacts_world.ply
  retargeted_robot_hand_world.ply
trials/<trial_id>/
  trial_config.json
  summary.json
  samples/<sample>/
    stage_<n>_<stage>_robot_hand_world.ply
    metadata.json
```

Every final pose is reevaluated with the same semantic contact, penetration,
and force-closure metrics. Trial summaries report mean, median, and p90 values,
plus force-closure success rate; the root `summary.json` contains the ranked
trials and recommended configuration.

Evaluate the exported final poses against the DexGraspNet object triangle mesh
and the robot URDF collision meshes:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.evaluate_gt_contact_refinement_static \
  --sweep-dir outputs/grasp_generator/gt_contact_refinement_sweep \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --dexgraspnet-mesh-root data/githubRepo/DexGraspNet/meshdata \
  --evaluation-config outputs/grasp_generator/mesh_static_evaluation_config.json \
  --overwrite
```

The evaluator reports contact distance, Ferrari-Canny force-closure epsilon,
object penetration, non-adjacent-link self-penetration, and normalized joint
limit violation. Every component is converted to a `[0, 1]` penalty where
lower is better. Their weighted sum is `static_cost`; `static_valid` separately
requires enough contacts, force closure, and all penetration/joint-limit hard
thresholds. Results are written under `<sweep-dir>/mesh_static_evaluation`.

### End-to-end static evaluation on all object datasets

The stage-1 evaluator generates one grasp for each object directly from its mesh.
It runs the generator backbone, MANO decoding, `ours + Sharpa Wave` retargeting,
geometric semantic-contact refinement, and the triangle-mesh static evaluator in
one process. It does not read pre-exported JSON poses, and it does not run a
simulator. The statistical sample is one object, with exactly one generated grasp
per object.

Run the full evaluation with the generator checkpoint:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.eval.evaluate_static_metrics_datasets \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260813_094216/best.pt \
  --output-dir outputs/grasp_generator/static_metrics_ours_sharpa \
  --device auto \
  --continue-on-error
```

The default object sets are:

- ContactDB: 50 objects from `data/HandsAndObejects/object/contactdb`.
- YCB: 78 ManiSkill mesh model IDs from
  `~/.maniskill/data/assets/mani_skill2_ycb/models`. Each model is loaded from
  `textured.obj`, with the scale in `info_pick_v0.json` applied. Override this
  location with `--ycb-root` if the ManiSkill asset cache is elsewhere.
- EGAD: 49 OBJ meshes from `data/HandsAndObejects/object/egad_eval_set`. The
  default OBJ-to-metre conversion is `--egad-scale 1e-3`.
- DexGraspNet: 536 object codes in the generator packed dataset's object-level
  validation split. The split is derived from
  `/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts`
  using its `metadata.jsonl` and per-shard `split_id.npy` files. The source mesh
  is axis-aligned using the DexGraspNet coordinate contract and scaled by
  `--dexgraspnet-scale 0.1`.

The DexGraspNet validation source can be changed explicitly with
`--dexgraspnet-eval-list path/to/object_codes.txt`; otherwise use
`--dexgraspnet-packed-root path/to/packed_dataset` to derive the object-level
validation split from another packed dataset. The RL list
`configs/grasp_generator_rl/test_objects.txt` is not used by default because it
is a separate eight-object RL baseline list, not the generator validation set.

For a fast smoke test, limit the datasets and object count:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.eval.evaluate_static_metrics_datasets \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260813_094216/best.pt \
  --output-dir /tmp/static_metrics_smoke \
  --datasets EGAD \
  --max-objects-per-dataset 1 \
  --mesh-point-count 2048 \
  --diffusion-steps 100 \
  --retarget-landmark-fit-steps 75 \
  --semantic-refine-steps 1 \
  --device cpu \
  --overwrite
```

Each output directory contains `report.json` and one JSON record per object under
`objects/<dataset>/`. The report includes mean and t-based 95% confidence
intervals for `static_cost`, raw metrics, penalties, validity rates, and the
number of generation/refinement errors. Failed objects are recorded and excluded
from metric means when `--continue-on-error` is enabled.

Calibrate the continuous penalty scales on GT MANO meshes from the training
split:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.calibrate_mano_mesh_static_metrics \
  --packed-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --dexgraspnet-mesh-root data/githubRepo/DexGraspNet/meshdata \
  --mano-root data/HandsAndObejects/mano \
  --evaluation-config outputs/grasp_generator/mesh_static_evaluation_config.json \
  --output-dir outputs/grasp_generator/mano_mesh_static_calibration \
  --num-objects 20 --grasps-per-object 2 --seed 0 --overwrite
```

Use `--all-train` instead of `--num-objects/--grasps-per-object` for the final
calibration. In that mode, object and MANO self-penetration hard thresholds are
set to their full-training p95 values; contact and joint thresholds retain their
schema/representation contracts. The final weight policy is also written into
`calibrated_evaluation_config.json`.

MANO contact, force closure, and object penetration use the full skinned MANO
triangle mesh with finger regions derived from its dominant skinning weights.
MANO self-penetration uses clearance violations between non-adjacent semantic
surface regions; its joint-limit metric measures per-joint axis-angle magnitude
past pi. The calibration updates normalization scales only. It does not tune
metric weights, friction, or the hard `static_valid` thresholds.

## Conventions

- The 51D grasp target contains wrist translation (3), MANO orientation (3),
  and MANO hand pose (45).
- DexGraspNet MANO uses `flat_hand_mean=false`; GRAB uses
  `flat_hand_mean=true`. Legacy checkpoints without this contract default to
  `false`.
- Use `--amp-dtype none` for full-precision diagnostics.
