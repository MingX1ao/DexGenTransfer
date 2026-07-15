# Grasp Generator

Data-driven MANO-centered dexterous grasp generator for DexGraspNet-derived
partial-view samples. The current mainline is:

1. Build packed arrays directly from raw DexGraspNet grasps and meshes.
2. Train/use the MANO backbone from the packed arrays.
3. Export MANO predictions for visual validation.
4. Retarget generated MANO grasps to robot hands through embodiment-specific
   libraries such as the Sharpa Wave retargeter.

## Environment

```bash
conda env create -f code/grasp_generator/env.yml
```

Run commands from the repository root:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python ...
```

Update an existing environment:

```bash
conda env update -f code/grasp_generator/env.yml --prune
```

MANO assets are expected under:

```text
data/HandsAndObejects/mano/models/MANO_RIGHT.pkl
data/HandsAndObejects/mano/models/MANO_LEFT.pkl
```

## Build Packed V4

`packed_v4` reads raw DexGraspNet grasp files and meshes, samples a
wrist-camera/gripper frame with a per-sample offset distribution, retargets
Shadow Hand poses to MANO, computes contact labels, and writes all training
plus debug visualization arrays into one memmap dataset. This is the stable
training format for the original gripper-frame model path.

Before the full build, run the built-in smoke test. It writes a tiny v4 dataset
and validates that the packed loader can read training, debug, and contact
arrays:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_packed_v4 \
  --smoke-test \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grasp_generator_v4_smoke
```

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_packed_v4 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_packed_v4 \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --num-points 2048 \
  --full-num-points 2048 \
  --visibility-probe-points 4096 \
  --wrist-axis x \
  --camera-offset-min-m 0.06 \
  --camera-offset-max-m 0.12 \
  --view-jitter-deg 7.5 \
  --surface-sample-count 4096 \
  --contact-sigma-m 0.01 \
  --contact-d-max-m 0.03 \
  --contact-binary-threshold-m 0.005 \
  --val-object-ratio 0.05 \
  --split-seed 0 \
  --seed 0 \
  --num-workers 8 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --chunk-size 256 \
  --batch-size 32 \
  --landmark-fit-steps 100 \
  --skip-force-closure \
  --overwrite
```

The generated dataset format is
`grasp_generator_paired_mano_contact_packed_v4`. Training inputs and targets
remain in the sampled gripper frame. Debug arrays include object-frame partial
and full clouds, `object_T_gripper`, `gripper_T_wrist`, view sampling
parameters, MANO object-frame parameters, and contact labels.

## Build Packed V6 Wrist Scene

`packed_v6` is the wrist-camera-frame scene format used to reduce the data
contract gap with RoboDex runtime wrist-camera input. It samples a virtual
wrist camera from the Shadow Hand wrist/back side, offsets that contact-pose
camera away from the object to mimic a pre-contact wrist-camera view, adds a
randomized table-like plane tangent to the object back side, samples the visible
object plus plane scene with area-uniform probability, and stores scene inputs
and MANO targets in a virtual OpenCV-style wrist camera frame (`+x` right, `+y`
down, `+z` forward). The confirmed Shadow wrist approach axis for the current
wrist-camera setup is `--wrist-axis z`. V6 can either retarget MANO from raw
DexGraspNet or reuse object-frame MANO arrays from a packed v4 cache with
`--mano-cache-packed-root`; wrist-camera scene sampling, dense object partial
sampling, full object sampling, and contact labels are still regenerated.
The cache path skips the slow Shadow-to-MANO fitting, but full builds can still
be dominated by visible-scene sampling and point-to-MANO contact distance
computation.
`point_semantic.npy` is saved for segmentation/debug supervision; the raw scene
input remains the unsegmented `partial_points` cloud. The builder stores raw
camera-frame coordinates. Runtime-like training applies translation
normalization in the dataloader by subtracting the bbox center of the
object-only partial cloud; no scale normalization is applied.

Run a smoke build first:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_wrist_scene_packed_v5 \
  --smoke-test \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-root outputs/grasp_generator/grasp_generator_v6_wrist_scene_smoke \
  --scene-num-points 2048 \
  --object-num-points 2048 \
  --full-num-points 2048 \
  --wrist-axis z \
  --wrist-camera-p -0.045 0.0 0.105 \
  --mano-cache-packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_packed_v4 \
  --camera-offset-min-m 0.08 \
  --camera-offset-max-m 0.10 \
  --camera-position-jitter-m 0.005 \
  --view-jitter-deg 5.0 \
  --roll-jitter-deg 15.0 \
  --plane-size-min-m 0.12 \
  --plane-size-max-m 0.18
```

Full build example:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_wrist_scene_packed_v5 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --scene-num-points 8192 \
  --object-num-points 2048 \
  --full-num-points 2048 \
  --visibility-candidate-multiplier 32 \
  --visibility-image-resolution 192 \
  --wrist-axis z \
  --wrist-camera-p -0.045 0.0 0.105 \
  --mano-cache-packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_packed_v4 \
  --camera-offset-min-m 0.25 \
  --camera-offset-max-m 0.30 \
  --camera-position-jitter-m 0.005 \
  --view-jitter-deg 5.0 \
  --roll-jitter-deg 5.0 \
  --plane-offset-m 0.0 \
  --surface-sample-count 4096 \
  --contact-sigma-m 0.01 \
  --contact-d-max-m 0.03 \
  --contact-binary-threshold-m 0.005 \
  --val-object-ratio 0.05 \
  --split-seed 0 \
  --seed 0 \
  --num-workers 8 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --chunk-size 256 \
  --batch-size 32 \
  --landmark-fit-steps 100 \
  --skip-force-closure \
  --overwrite
```

The generated dataset format is
`grasp_generator_paired_mano_wrist_scene_contact_packed_v6`. The core training
arrays are still `partial_points`, `full_points`, `grasp_target`,
`contact_target`, `contact_distance_m`, and `contact_binary`, but their point
frame is `virtual_wrist_camera_opencv`: `+x` right, `+y` down, `+z` forward,
matching the runtime RGB-D back-projection convention. Debug arrays include
`scene_points_object`, `object_partial_points_camera`, `full_points_object`,
`camera_T_object`, `object_T_camera`, `wrist_T_camera`,
`object_partial_center_camera`, `full_object_center_camera`, plane metadata,
MANO object-frame parameters, and `point_semantic`. `camera_offset_m` is a
pre-contact standoff: positive values move the contact wrist-camera pose away
from the object along the wrist-to-object approach axis.

Datasets built before the OpenCV camera-frame change used an older virtual
camera convention and should be rebuilt before training new runtime-like
checkpoints.

`--scene-num-points` controls the area-uniform visible clutter scene. Keep this
sampling mode aligned with runtime. `--object-num-points` controls the dense
visible object-only partial cloud used by the oracle ablation and the MANO
retargeting input; it is sampled directly from the visible object surface rather
than by filtering and repeating object points from the clutter scene.

The recommended runtime-like training contract is translation-only object
centering:

```text
center = bbox_center(object_partial_points_camera)
partial_points_train = partial_points_camera - center
object_partial_points_train = object_partial_points_camera - center
full_points_train = full_points_camera - center
wrist_translation_train = wrist_translation_camera - center
```

Use the same center for partial and full clouds. The full cloud is intentionally
not re-centered by its own bbox; it remains in the coordinate frame defined by
the visible object-only partial cloud, which is the only center available at
runtime after segmentation.

Export collected v5/v6 samples as wrist-camera-frame PLY files:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_wrist_scene_packed_v5 \
  --packed-root outputs/grasp_generator/grasp_generator_v6_wrist_scene_smoke \
  --output-dir outputs/grasp_generator/wrist_scene_packed_v6_debug \
  --mano-asset-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --split all \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

Each sample directory contains `scene_points_camera_semantic.ply`,
`object_points_camera.ply`, `table_points_camera.ply`,
`contact_target_camera.ply`, `contact_object_only_camera.ply`,
`full_object_camera.ply`, `object_partial_points_camera.ply`,
`mano_gt_camera.ply`, `shadow_hand_camera.ply`, camera/object axis PLYs,
`plane_normal_camera.ply`, and `metadata.json`. The top-level
`debug_manifest.json` records export settings and per-sample object/table
ratios, contact statistics, and camera/plane metadata. Add
`--skip-hand-meshes` when only scene point clouds are needed.

## Build Packed V7 World Scene

`packed_v7` keeps the v6 packed arrays, MANO retargeting, contact labels,
normalization, split logic, and training contract unchanged, but places every
sample in a gravity-aligned world (`+z` up and table at `z=0`). The complete
DexGraspNet object-hand pair is rigidly transformed so the wrist-to-object
approach direction is approximately horizontal and the Shadow palm direction
(local `-y`) faces approximately downward. A randomized external side camera
observes the resulting world scene; it is independent of the wrist pose,
samples camera azimuth, elevation, distance, target jitter, and roll, and keeps
its forward direction at an acute angle to the palm direction.

Run a smoke build first. Reusing a packed v4 MANO cache is recommended because
it skips Shadow-to-MANO fitting without changing scene or contact generation:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 \
  --smoke-test \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-cache-packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_packed_v4 \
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

Full build example:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_world_scene_packed_v7 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_world_scene_packed_v7 \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --mano-cache-packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_packed_v4 \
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

The generated format is
`grasp_generator_paired_mano_world_scene_contact_packed_v7`. Core arrays remain
camera-frame values with the same shapes as v6, so the existing packed loader
and training command can use v7 directly. For backward-compatible debug tools,
v7 arrays whose names end in `_object` contain values in the placed world
frame. Each metadata row records `world_T_dexgraspnet_object` explicitly.

Export smoke samples, including the world scene, camera frustum, MANO mesh, and
Shadow Hand mesh, with the existing exporter:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_wrist_scene_packed_v5 \
  --packed-root outputs/grasp_generator/grasp_generator_v7_world_scene_smoke \
  --output-dir outputs/grasp_generator/world_scene_packed_v7_debug \
  --mano-asset-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --split all \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

## Train MANO Backbone

Preferred full training command:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_grasp_generator \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --segmentation-cache-root /mnt/ceph3/wjh/outputs/grasp_generator/segmentation_cache_v6 \
  --output-root outputs/grasp_generator/train_grasp_generator_packed \
  --batch-size 128 \
  --num-workers 8 \
  --epochs 200 \
  --partial-points-source segmentation_cache \
  --point-translation-normalization object_partial_bbox \
  --seed 0
```

Use `--amp-dtype none` for full-precision debugging. Rank 0 writes checkpoints,
metrics, and summaries.

For scene-input ablations, train the MANO backbone with raw clutter scene points
instead of oracle object-only points:

```bash
--partial-points-source scene
```

When `--point-translation-normalization object_partial_bbox` is enabled, both
scene and object inputs are translated by the bbox center of
`object_partial_points_camera`. The checkpoint records this contract so runtime
can subtract the segmentation-derived object center before inference and add it
back to the predicted wrist translation.

For the posterior-leakage ablation, remove GT grasp conditioning from the
posterior encoder while keeping the rest of the training path unchanged:

```bash
--posterior-conditioning full_feature_only
```

`grasp_generator.scripts.train.train_grasp_generator` supports packed v4 and
packed v5/v6. The runtime-like v6 path should use object-only partial points and
translation normalization.

## Point Segmentation

Packed v5/v6 stores clutter scene partial points plus per-point semantics in
`point_semantic.npy` (`1` object, `2` table/background). Train the PointNet++
segmentation baseline before using predicted object-only partial points for the
MANO backbone:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_point_segmentation \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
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

`--positive-weight` upweights object points for BCE because object points are a
minority in clutter scenes. Rank 0 writes `metrics.jsonl`, `latest.pt`,
`best.pt`, and periodic checkpoints. The selection metric is `val_iou`.

Export segmentation predictions and the fixed-size repeated/FPS object partial
cloud used by the downstream backbone:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_point_segmentation_predictions \
  --checkpoint outputs/grasp_generator/train_point_segmentation/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --output-dir outputs/grasp_generator/point_segmentation_debug \
  --split val \
  --start-index 0 \
  --max-samples 16 \
  --threshold 0.5 \
  --resample-points 2048 \
  --device cuda:0 \
  --overwrite
```

Each sample directory contains `scene_gt_object_mask.ply`,
`scene_pred_object_mask.ply`, `scene_object_probability.ply`,
`oracle_object_partial.ply`, `pred_object_partial_resampled.ply`, and
`metadata.json`. The resampler selects predicted object points, repeats when
fewer than `--resample-points` are available, and uses FPS when there are more.

## Contact Map Head

The contact-map branch starts from a trained MANO backbone checkpoint and keeps
the backbone frozen. The contact head conditions on the partial-cloud backbone
feature and prior latent mean (`prior_mu`), then predicts a soft contact heatmap
on the input partial object points.

Contact arrays are built directly into packed v4 and packed v5/v6:

- `contact_target.npy`: soft label
  `exp(-(distance_m**2 / sigma_m**2))`, zeroed beyond `d_max_m`.
- `contact_distance_m.npy`: nearest raw gripper-frame distance from each
  partial point to GT MANO full-mesh surface samples.
- `contact_binary.npy`: metric label using `--binary-threshold-m`; not the
  primary training target.
- `split_id.npy`: object-level train/val split. Each `object_code` appears in
  only one split.

Audit the generated contact labels and optionally export colored PLYs:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.audit_packed_mano_contact \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --output-dir outputs/grasp_generator/contact_target_audit \
  --split val \
  --start-index 0 \
  --max-samples 256 \
  --export-samples 16 \
  --overwrite
```

Train the contact head from the current MANO backbone initialization. The
preferred full run uses `torchrun`; the script infers distributed mode from
`WORLD_SIZE`, wraps only the contact head in DDP, and keeps the MANO backbone
frozen on each rank. By default `--point-translation-normalization auto`
inherits the backbone checkpoint contract, so object-centered v6 backbones and
contact heads use the same translated point frame:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_contact_head \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --backbone-checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --output-root outputs/grasp_generator/train_contact_head \
  --epochs 20 \
  --batch-size 64 \
  --num-workers 8 \
  --prefetch-factor 8 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --positive-weight-alpha 10.0 \
  --mse-weight 0.25 \
  --amp-dtype bf16 \
  --seed 0
```

Use `--amp-dtype none` for full-precision debugging. Use `--device cpu` only
for small smoke tests; full contact-head training should use CUDA because it
still runs the frozen PointNet++ backbone on every batch. For a single-GPU
debug run, use the same module with plain Python and `--device cuda:0`.
Rank 0 writes checkpoints, metrics, and summaries.

Export contact-head predictions for visual debugging. The script loads the
contact checkpoint, resolves the frozen MANO backbone checkpoint recorded in
that checkpoint, runs inference from partial points to contact scores, and
writes GT, prediction, and absolute-error heatmaps:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_contact_head_predictions \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --output-dir outputs/grasp_generator/contact_head_prediction_debug \
  --split val \
  --start-index 0 \
  --max-samples 16 \
  --device cuda:0 \
  --overwrite
```

Each sample directory contains gripper-frame and object-frame partial/full point
clouds, `contact_gt_*.ply`, `contact_pred_*.ply`,
`contact_abs_error_*.ply`, and `metadata.json`. The top-level
`debug_manifest.json` records checkpoint paths, export settings, and per-sample
metrics. Pass `--backbone-checkpoint` only when the contact checkpoint does not
record the intended MANO backbone.

## Visual Checks

Export grasp and contact predictions for validation. Each sample directory contains the
object-frame PLYs `contact_abs_error_object`, `contact_gt_object`,
`contact_pred_object`, `mano_gt_object`, `mano_posterior_object`,
`mano_prior_object`, and `object_partial_points_object`. Passing `--hand-type`
also exports `<hand>_prior_object` and `refined_<hand>_prior_object`.

Use checkpoints trained with the current 51D target schema
`grasp_pose(6) + hand_pose(45)`, where `grasp_pose` is
`wrist_translation(3) + mano_orient(3)` in gripper frame. Older 57D
`wrist_se3 + mano_pose` checkpoints are not compatible with this export script.

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_grasp_generator_predictions \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/<run_id>/best.pt \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_wrist_scene_packed_v6 \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/prediction_debug_export \
  --start-index 0 \
  --max-samples 16 \
  --diffusion-steps 100 \
  --device cuda:0 \
  --overwrite
```

To also retarget and contact-refine the prior MANO prediction, add a registered hand:

```bash
--hand-type sharpa
```

## Robot Hand Retargeting

The current embodiment path is library-based rather than an end-to-end robot
joint generator. MANO predictions are first retargeted to a robot hand as a
coarse pose, then later refined by contact-map optimization or another residual
method.

The 45D MANO `hand_pose` vector uses 15 local axis-angle joint blocks in the
SMPL-X MANO order below. This order is a fixed contract for all future
MANO-to-hand mappings:

```text
block  dims   semantic joint
0      00-02  index MCP
1      03-05  index PIP
2      06-08  index DIP
3      09-11  middle MCP
4      12-14  middle PIP
5      15-17  middle DIP
6      18-20  pinky MCP
7      21-23  pinky PIP
8      24-26  pinky DIP
9      27-29  ring MCP
10     30-32  ring PIP
11     33-35  ring DIP
12     36-38  thumb CMC
13     39-41  thumb MCP
14     42-44  thumb IP
```

In short: `index, middle, pinky, ring, thumb`. Do not assume ring and pinky are
adjacent in anatomical order inside the MANO vector.

Sharpa Wave right hand assets are organized under:

```text
data/HandsAndObejects/hands/right_sharpa_wave/
```

Basic library usage:

```python
from grasp_generator.retargeting import (
    ManoToRobotRetargetConfig,
    ManoToRobotRetargeter,
    create_sharpa_wave_right_spec,
)

retargeter = ManoToRobotRetargeter(
    robot_spec=create_sharpa_wave_right_spec(),
    config=ManoToRobotRetargetConfig(device="cuda:0", landmark_fit_steps=300),
)
```

## Notes

- The backbone predicts gripper-frame MANO wrist-joint translation and MANO
  pose. Robot hand heads are post-MANO embodiment adapters.
- Current point-cloud encoder is pure PyTorch PointNet++, so CUDA is strongly
  recommended for prediction export and training.
