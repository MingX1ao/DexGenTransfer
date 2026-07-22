# Grasp Generator

DexGraspNet-based dexterous grasp generation with MANO as the intermediate hand
representation. The current workflow uses only the packed v7 world-scene
dataset:

1. Build gravity-aligned world scenes from DexGraspNet.
2. Train point segmentation and cache object-only partial clouds.
3. Train the MANO grasp backbone.
4. Train the contact-map head.
5. Export predictions and optionally retarget them to a robot hand.

## Environment

Create or update the environment:

```bash
conda env create -f code/grasp_generator/env.yml
# Existing environment:
conda env update -f code/grasp_generator/env.yml --prune
```

Run commands from the repository root:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
```

MANO assets must exist at:

```text
data/HandsAndObejects/mano/models/MANO_RIGHT.pkl
data/HandsAndObejects/mano/models/MANO_LEFT.pkl
```

The examples below use:

```text
PACKED_ROOT=/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7
SEGMENTATION_CACHE=/mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v7
```

## Build Packed V7

Packed v7 places each object-hand pair in a gravity-aligned world with `+z` up
and the table at `z=0`. A randomized external side camera observes the scene
independently of the wrist pose. The packed input contains the visible object
and table scene, object-only partial and full point clouds, semantic labels,
MANO targets, contact labels, transforms, and an object-level train/validation
split.

Run a smoke build first:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 \
  --smoke-test \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grasp_generator_v7_world_scene_smoke \
  --wrist-axis z \
  --grasp-elevation-min-deg -15 \
  --grasp-elevation-max-deg 15 \
  --palm-back-offset-m 0.015 \
  --side-camera-azimuth-center-deg -90 \
  --side-camera-azimuth-jitter-deg 25 \
  --side-camera-elevation-min-deg 25 \
  --side-camera-elevation-max-deg 50 \
  --side-camera-distance-min-m 0.35 \
  --side-camera-distance-max-m 0.55 \
  --side-camera-palm-max-angle-deg 75
```

Full build:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --scene-num-points 8192 \
  --object-num-points 2048 \
  --full-num-points 2048 \
  --visibility-candidate-multiplier 32 \
  --visibility-image-resolution 192 \
  --wrist-axis z \
  --grasp-azimuth-center-deg 0 \
  --grasp-azimuth-jitter-deg 30 \
  --grasp-elevation-min-deg -15 \
  --grasp-elevation-max-deg 15 \
  --object-table-clearance-m 0 \
  --palm-back-offset-m 0.015 \
  --side-camera-azimuth-center-deg -90 \
  --side-camera-azimuth-jitter-deg 25 \
  --side-camera-elevation-min-deg 25 \
  --side-camera-elevation-max-deg 50 \
  --side-camera-distance-min-m 0.35 \
  --side-camera-distance-max-m 0.55 \
  --side-camera-target-jitter-m 0.025 \
  --side-camera-palm-max-angle-deg 75 \
  --roll-jitter-deg 5 \
  --plane-size-min-m 0.25 \
  --plane-size-max-m 0.35 \
  --surface-sample-count 4096 \
  --contact-sigma-m 0.01 \
  --contact-d-max-m 0.03 \
  --contact-binary-threshold-m 0.005 \
  --val-object-ratio 0.05 \
  --split-seed 0 \
  --seed 0 \
  --num-workers 8 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --chunk-size 128 \
  --batch-size 32 \
  --landmark-fit-steps 100 \
  --skip-force-closure \
  --overwrite
```

The output format is
`grasp_generator_paired_mano_world_scene_contact_packed_v7`. Core training
points and targets are camera-frame values. Arrays ending in `_object` use the
placed world frame, and each metadata row records

`world_T_dexgraspnet_object`.

### Build GRAB Approach-Contact-Lift Data

The GRAB trajectory builder reads the per-subject ZIP archives directly and
considers every motion intent. The first stable hand contact defines pre-grasp,
the first stable 1 cm object elevation defines the complete grasp, and the
first stable 5 cm elevation defines lift. Right-hand contact and every
threshold must persist for 20
frames. The extracted trajectory starts up to 3 seconds before pre-grasp and
ends at lift. The first 60 source frames are always excluded because they
contain GRAB's initial body-reset motion.

Run a small build first:

The GRAB release must include its personalized hand meshes. They can remain in
`data/githubRepo/GRAB/data/tools__subject_meshes.zip`; extracted meshes under
the paths recorded by each sequence are also supported.

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_grab_mano_approach_dataset \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grab_mano_approach_smoke \
  --max-sequences 20 \
  --overwrite
```

Build the complete dataset:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_grab_mano_approach_dataset \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grab_mano_approach_v6 \
  --overwrite
```

Only right-hand-only interactions are retained: a sequence is rejected if the
left hand contacts the object at any time in the exported approach-through-lift
segment. The output contains one variable-length NPZ per accepted source sequence,
plus `metadata.jsonl` and `summary.json`. Each NPZ stores the right hand's MANO
parameters, its personalized GRAB `v_template`, object and table trajectories,
`pregrasp_index`, `grasp_index`, and `lift_index`. For the right hand, `fullpose`
is the complete 45D joint axis-angle pose and `hand_pose` preserves GRAB's
original 24D PCA coefficients.
The debug renderer reconstructs MANO directly from `fullpose` with PCA disabled.
Each NPZ also provides rollout-ready static fields at `grasp_index` in the
original GRAB world frame:

```text
wrist_translation_world       (3,)   MANO wrist joint, meters
mano_global_orient_world      (3,)   axis-angle, radians
mano_root_translation_world   (3,)   MANO root translation, meters
mano_wrist_translation_world  (3,)   MANO wrist joint, meters
mano_hand_pose                (45,)  full joint axis-angle pose
mano_betas                    (10,)  zeros; shape is supplied by the personalized v_template
grasp_pose_world               (6,)  wrist translation + global orientation
grasp_target_world            (51,)  grasp pose + 45D hand pose
object_global_orient_world     (3,)  object axis-angle at grasp
object_translation_world       (3,)  object translation at grasp
```

`wrist_translation_world` is computed from MANO joint 0 and is not copied from
the model root translation. This matches the 51D target convention used by the
packed v7 grasp builder and the RoboDex rollout dataset.
`object_contact_part_id` is copied without modification from GRAB's categorical
object contact map at `grasp_index`: 0 means no contact and values 1 through
55 identify the contacting SMPL-X body part. Right-hand IDs retain finger and
phalanx semantics: palm 22, index 41-43, middle 44-46, pinky 47-49, ring
50-52, and thumb 53-55.

Render right-hand debug videos and contact-scene PLY files:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.render_grab_mano_approach_videos \
  --dataset-root outputs/grasp_generator/grab_mano_approach_smoke \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/grab_mano_approach_v6_debug \
  --num-samples 8 \
  --overwrite
```

Select exact samples by repeating `--sample-id`:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.render_grab_mano_approach_videos \
  --dataset-root outputs/grasp_generator/grab_mano_approach_smoke \
  --output-dir outputs/grasp_generator/grab_mano_approach_v6_debug \
  --sample-id s1__airplane_fly_1 \
  --sample-id s1__mug_lift \
  --overwrite
```

The debug exporter writes `<sample_id>.mp4`, a combined hand-object
`<sample_id>__contact.ply`, an unobstructed object-only
`<sample_id>__object_contact.ply`, and `contact_color_legend.json`. Contact
vertices are colored by GRAB's palm, finger, and phalanx IDs; non-contact
object vertices are yellow and the MANO hand is orange.

Inspect the packed scene:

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

## Point Segmentation

Train PointNet++ to separate object points (`1`) from table/background points
(`2`) in the v7 scene:

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_point_segmentation \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --output-root outputs/grasp_generator/train_point_segmentation \
  --batch-size 128 \
  --num-workers 8 \
  --prefetch-factor 8 \
  --epochs 20 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --positive-weight 6.0 \
  --amp-dtype bf16 \
  --save-every 10 \
  --seed 0
```

Cache fixed-size object-only partial clouds for backbone training:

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

## Cheap DexGraspNet Workspace Filter

Filter raw free-hand poses before MANO fitting or scene generation using only
the wrist orientation. This does not run IK, load meshes, or start a simulator.
The default filter keeps wrist directions facing world/object `+X`, rejects
palms within 30 degrees of `+Z`, and rejects palms inside a 90-degree-wide cone
around `-Y` (45-degree cone half-angle). The palm direction follows the Shadow
Hand convention and is wrist-local `-Y`:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.filter_dexgraspnet_grasps_by_workspace \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_workspace_filter \
  --upward-cone-half-angle-deg 80 \
  --negative-y-cone-half-angle-deg 80 \
  --overwrite
```

Omitting the two cone arguments uses the same defaults. The command above is a
full-dataset run; use `--max-objects` or `--max-grasps-per-object` only for
smoke tests.

`filter.json` reports independent and sequential pass rates for tuning the
orientation thresholds, including `palm_negative_y_angle_deg` quantiles. For
kept row `i`, use
`object_codes[kept_object_indices[i]]` and `kept_grasp_indices[i]` to identify
the raw DexGraspNet grasp. The filter assumes the raw DexGraspNet frame is the
intended world frame; apply any independent object placement transform before
filtering if a later dataset uses a different world frame.

Randomly sample retained objects and grasps, then export full object and Shadow
Hand meshes in that same world frame:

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

Omit `--filter-root` to sample from all raw grasps. For a single sample, use
`--filter-root <root> --filter-index <index>` or an explicit
`--object-code <code> --grasp-index <index>`. Each sample directory contains
separate `object_world.ply` and `shadow_hand_world.ply` meshes, a combined
`grasp_scene_world.ply`, wrist axes, and `metadata.json`; the output root also
contains `debug_manifest.json`.

Visualize cached partial points and their aligned contact targets as PLY files:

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

Each sample directory contains the original scene cloud, cached object-only
cloud, a combined comparison, and aligned contact target, binary, and distance
heatmaps. The cache must contain `source_indices.npy`.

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

## Train MANO Backbone

The runtime-like contract uses the cached object-only partial cloud and
translation-only centering. The partial and full clouds share the bounding-box
center of the visible object partial cloud; scale is unchanged.

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_grasp_generator \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v8 \
  --output-root outputs/grasp_generator/train_grasp_generator_packed \
  --batch-size 128 \
  --num-workers 8 \
  --epochs 50 \
  --partial-points-source segmentation_cache \
  --point-translation-normalization object_partial_bbox \
  --seed 0
```

The checkpoint records the input and centering contract. Runtime inference must
subtract the segmentation-derived center before inference and add it back to
the predicted wrist translation.

## Train Contact Head

The contact head uses a frozen trained MANO backbone and predicts a soft
contact heatmap on the same cached partial object points consumed by the
backbone. The cache must be generated with the current cache script so that
`source_indices.npy` is available to align the per-point contact targets.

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
  --prefetch-factor 8 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --positive-weight-alpha 10.0 \
  --mse-weight 0.25 \
  --partial-points-source segmentation_cache \
  --point-translation-normalization object_partial_bbox \
  --amp-dtype bf16 \
  --seed 0
```

Audit v7 contact labels:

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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --output-dir outputs/grasp_generator/contact_head_v7_debug \
  --split val \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --device cuda:0 \
  --overwrite
```

Export complete grasp and contact predictions:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_grasp_generator_predictions \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/prediction_v8_debug \
  --split val \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --diffusion-steps 100 \
  --device cuda:0 \
  --overwrite
```

`--contact-checkpoint` is optional. When it is omitted, the exporter writes
only the object partial cloud and the ground-truth, prior, and posterior MANO
meshes. Contact heatmaps and contact-based robot-hand refinement are skipped.

Grasp-generator checkpoints also store the MANO pose contract. GRAB uses a
45D full joint axis-angle pose with `use_pca=false` and
`flat_hand_mean=true`; DexGraspNet keeps `flat_hand_mean=false`. Prediction
export and runtime retargeting require this contract and use the same setting.
Checkpoints created before this contract was added are intentionally rejected.

All debug exporters select distinct objects and then distinct grasps per object
within the requested split. Selection is without replacement and reproducible
with `--seed`. Objects without enough grasps are excluded.

Add `--hand-type sharpa` to the complete prediction export to also retarget and
contact-refine the prior MANO prediction. Sharpa Wave assets are expected under
`data/HandsAndObejects/hands/right_sharpa_wave/`.

## Notes

- The current target is 51D: `grasp_pose(6) + hand_pose(45)`, where
  `grasp_pose` contains wrist translation and MANO orientation.
- The MANO 45D joint order is `index, middle, pinky, ring, thumb`, with three
  local axis-angle joints per finger.
- Use CUDA for training and prediction exports; the point-cloud encoder is a
  pure PyTorch PointNet++ implementation.
- Use `--amp-dtype none` for full-precision diagnostics.
