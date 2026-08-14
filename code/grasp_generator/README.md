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
`contact_target_finger` and `contact_distance_finger_m` as supervision. There
is no scene-point input option. When `--segmentation-cache-root` is present,
only the frozen backbone reads cached segmentation points; omit the option to
feed the same GT object-only cloud to both the backbone and contact head. The
checkpoint records the resulting `object` or `segmentation_cache` runtime
contract. The current single-channel output represents contact with any finger;
`contact_finger` retains the per-finger labels for a future multi-class head.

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

## GT Robot Force Closure

Use this exporter to tune robot-hand refinement without grasp-generator or
contact-head prediction. It retargets GT MANO once, then directly optimizes the
robot wrist and joints against the full object surface using force closure. GT
contact maps are not loaded or used.

Fixed sample:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_gt_contact_refinement \
  --packed-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/gt_contact_refinement_debug \
  --split all \
  --retarget-landmark-fit-steps 50 \
  --force-closure-steps 20 \
  --force-closure-learning-rate 2e-2 \
  --force-closure-num-object-points 1024 \
  --force-closure-surface-samples-per-geometry 64 \
  --force-closure-num-contact-points 32 \
  --force-closure-contact-weight 1.0 \
  --force-closure-qfc-weight 1.0 \
  --force-closure-balance-weight 0.25 \
  --force-closure-coverage-weight 0.25 \
  --force-closure-joint-reg-weight 1e-2 \
  --force-closure-transl-reg-weight 10.0 \
  --force-closure-orient-reg-weight 1.0 \
  --optimization-device cuda:0 \
  --num-objects 4 --grasps-per-object 1 --seed 0 \
  --overwrite
```

Repeat `--sample-index` to compare the same samples across configurations. To
sample by object instead, remove `--sample-index` and use:

```text
--num-objects 4 --grasps-per-object 1 --seed 0
```

Each sample directory contains:

```text
gt_mano_<frame>.ply
object_surface_<frame>.ply
retargeted_robot_hand_<frame>.ply
force_closure_robot_hand_<frame>.ply
metadata.json
```

`metadata.json` stores the initial and optimized robot poses, QFC margin,
wrench balance, contact regions, contact distances, and optimization history.
This temporary force-closure path does not yet include a penetration penalty.

## Conventions

- The 51D grasp target contains wrist translation (3), MANO orientation (3),
  and MANO hand pose (45).
- DexGraspNet MANO uses `flat_hand_mean=false`; GRAB uses
  `flat_hand_mean=true`. Legacy checkpoints without this contract default to
  `false`.
- Use `--amp-dtype none` for full-precision diagnostics.
