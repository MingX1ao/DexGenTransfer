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

### Build GRAB Post-training Data

GRAB can be converted to the same packed v7 contract without unpacking its
per-subject zip archives. The converter selects temporally separated frames
with right-hand object contact, consumes GRAB's MANO pose directly, converts
the ContactDB meshes from millimeters to meters, and keeps GRAB's original
world frame without recentering or gravity-alignment. Each object mesh is
transformed by its frame-specific GRAB rigid pose, while MANO uses GRAB's
world-frame `global_orient` and `transl` directly. The synthetic table is an
XY plane with normal `+Z` at the transformed object's minimum world `z`.

Run an object-balanced smoke build first. `--smoke-objects` controls the number
of distinct objects and `--smoke-grasps-per-object` controls the number of
grasps retained for each object. Smoke mode uses reduced point counts and
checks camera inverses, scene/camera point transforms, MANO wrist alignment,
the unchanged GRAB MANO translation, and the XY support-plane contract:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_grab_mano_world_scene_packed_v7 \
  --smoke-test \
  --smoke-objects 4 \
  --smoke-grasps-per-object 2 \
  --grab-root data/githubRepo/GRAB \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grab_mano_world_v7_smoke
```

Visualize the smoke output before starting a full build:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_wrist_scene_packed_v5 \
  --packed-root outputs/grasp_generator/grab_mano_world_v7_smoke \
  --output-dir outputs/grasp_generator/grab_mano_world_v7_smoke_debug \
  --mano-asset-root data/HandsAndObejects/mano \
  --split all \
  --num-objects 4 \
  --grasps-per-object 2 \
  --overwrite
```

After confirming the smoke visualization, run the full build:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_grab_mano_world_scene_packed_v7 \
  --grab-root data/githubRepo/GRAB \
  --output-root outputs/grasp_generator/grab_mano_world_scene_packed_v7 \
  --mano-asset-root data/HandsAndObejects/mano \
  --frames-per-sequence 4 \
  --min-right-contact-vertices 8 \
  --scene-num-points 8192 \
  --object-num-points 2048 \
  --full-num-points 2048 \
  --overwrite
```

The default split holds out GRAB subjects rather than objects, preserving
object coverage while preventing near-identical motion frames from leaking
between train and validation. `hand_target` is a zero compatibility field;
the grasp generator trains on the native 51D MANO `grasp_target`. Existing
GRAB packed output created before this native-world-frame change must be
rebuilt; the generator does not update packed arrays in place.

Frame extraction detects stable grasp intervals instead of ranking isolated
frames by contact count. A frame is stable when right-hand contact persists in
a centered temporal window and the hand-to-object relative translation and
rotation speeds remain below their thresholds. Nearby stable runs are merged,
their boundaries are trimmed, and one minimum-motion representative is chosen
per interval. Defaults at GRAB's 120 FPS are:

```text
--stable-window-frames 24
--min-stable-region-frames 24
--stable-boundary-trim-frames 6
--stable-region-merge-gap-frames 12
--min-contact-window-ratio 0.8
--max-relative-translation-speed-m-s 0.10
--max-relative-rotation-speed-rad-s 1.5
--frames-per-sequence 4
```

Each `metadata.jsonl` row records the selected stable interval, its duration,
contact-window ratio, and relative translation/rotation speeds. These fields
are intended for tuning the thresholds when a selected frame looks wrong.

Inspect GRAB samples (the exporter detects GRAB and includes MANO but not the
legacy DexGraspNet Shadow Hand):

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_wrist_scene_packed_v5 \
  --packed-root outputs/grasp_generator/grab_mano_world_scene_packed_v7 \
  --output-dir outputs/grasp_generator/grab_mano_world_scene_packed_v7_debug \
  --mano-asset-root data/HandsAndObejects/mano \
  --split val \
  --num-objects 16 \
  --grasps-per-object 2 \
  --seed 0 \
  --overwrite
```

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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --output-root outputs/grasp_generator/train_point_segmentation \
  --batch-size 128 \
  --num-workers 8 \
  --prefetch-factor 8 \
  --epochs 50 \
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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --checkpoint outputs/grasp_generator/train_point_segmentation/<run_id>/best.pt \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v7 \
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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v7 \
  --output-dir outputs/grasp_generator/segmentation_cache_v7_debug \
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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --output-dir outputs/grasp_generator/point_segmentation_v7_debug \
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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v7 \
  --output-root outputs/grasp_generator/train_grasp_generator_packed \
  --batch-size 128 \
  --num-workers 8 \
  --epochs 200 \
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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --backbone-checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v7 \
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
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/prediction_v7_debug \
  --split val \
  --num-objects 4 \
  --grasps-per-object 4 \
  --seed 0 \
  --diffusion-steps 100 \
  --device cuda:0 \
  --overwrite
```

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
