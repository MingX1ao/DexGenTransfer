# Grasp Generator

Data-driven MANO-centered dexterous grasp generator for DexGraspNet-derived
partial-view samples. Current workflow:

1. Build partial-view DexGraspNet samples.
2. Retarget Shadow Hand labels to MANO.
3. Build full object clouds aligned with the MANO dataset.
4. Pack paired training arrays.
5. Train the MANO backbone.
6. Export prediction PLYs for visual validation.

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

## Build Datasets

Build partial-view DexGraspNet samples:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_partial \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --num-points 2048 \
  --visibility-probe-points 4096 \
  --wrist-axis x \
  --gripper-origin-offset-m 0.08 \
  --num-workers 16 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --seed 0 \
  --overwrite
```

Retarget Shadow Hand samples to MANO:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.retargeting.build_shadow_to_mano \
  --input-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --mano-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-side right \
  --device auto \
  --num-workers 24 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --chunk-size 128 \
  --batch-size 64 \
  --landmark-fit-steps 200 \
  --overwrite
```

Build full object point clouds aligned with the MANO dataset:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_mano_full \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --num-points 2048 \
  --no-compress \
  --overwrite
```

Pack paired training arrays. This avoids random reads of three small `.npz`
files per sample during training.

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_paired_mano_packed \
  --partial-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --full-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed_v3 \
  --num-workers 16 \
  --chunk-size 4096 \
  --overwrite
```

Use `--num-workers 8` if Ceph is saturated; try `24` only if IO remains healthy.
`--chunk-size` controls how many consecutive samples each packing job handles.

Convert an existing packed v1 dataset to packed v3 without rereading point
cloud arrays. This reuses unchanged `.npy` arrays and recomputes the MANO
wrist-joint translation, gripper-frame MANO orient, and concatenated targets:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.convert_packed_mano_v1_to_v2 \
  --input-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed_v3 \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --batch-size 4096 \
  --copy-mode hardlink \
  --overwrite
```

## Train

Preferred full training command:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_grasp_generator \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed_v3 \
  --output-root outputs/grasp_generator/train_grasp_generator_packed \
  --batch-size 128 \
  --num-workers 8 \
  --prefetch-factor 8 \
  --epochs 20 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --kl-weight 1.0 \
  --latent-alignment-weight 5.0 \
  --latent-logvar-alignment-weight 0.1 \
  --prior-denoise-weight 0.5 \
  --val-prior-sample-steps 100 \
  --val-prior-sample-batches 4 \
  --amp-dtype bf16 \
  --save-every 5 \
  --seed 0
```

Legacy non-packed training path:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
OMP_NUM_THREADS=4 PYTHONPATH=code torchrun --standalone --nproc_per_node=8 \
  -m grasp_generator.scripts.train.train_grasp_generator \
  --partial-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --full-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --output-root outputs/grasp_generator/train_grasp_generator \
  --batch-size 128 \
  --num-workers 8 \
  --epochs 20 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --kl-weight 1.0 \
  --latent-alignment-weight 1.0 \
  --amp-dtype bf16 \
  --save-every 1 \
  --seed 0
```

Use `--amp-dtype none` for full-precision debugging. Rank 0 writes checkpoints,
metrics, and summaries.

For the posterior-leakage ablation, remove GT grasp conditioning from the
posterior encoder while keeping the rest of the training path unchanged:

```bash
--posterior-conditioning full_feature_only
```

## Visual Checks

Export model predictions for validation. Each sample directory contains:

- `object_partial_points_gripper.ply`
- `object_full_points_gripper.ply`
- `mano_gt_gripper.ply`
- `mano_prior_gripper.ply`
- `mano_posterior_gripper.ply`
- object-frame companion PLYs
- `metadata.json`

Use checkpoints trained with the current 51D target schema
`grasp_pose(6) + hand_pose(45)`, where `grasp_pose` is
`wrist_translation(3) + mano_orient(3)` in gripper frame. Older 57D
`wrist_se3 + mano_pose` checkpoints are not compatible with this export script.

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_grasp_generator_predictions \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --partial-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --full-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/prediction_debug_export \
  --start-index 0 \
  --max-samples 16 \
  --diffusion-steps 100 \
  --device cuda:0 \
  --overwrite
```

Quick check:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_grasp_generator_predictions \
  --checkpoint outputs/grasp_generator/train_grasp_generator_packed/<run_id>/best.pt \
  --partial-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --full-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --mano-asset-root data/HandsAndObejects/mano \
  --output-dir outputs/grasp_generator/prediction_debug_quick \
  --start-index 0 \
  --max-samples 2 \
  --diffusion-steps 10 \
  --device cuda:0 \
  --overwrite
```

Export partial-view source samples:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_partial_sample_ply \
  --dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-dir outputs/grasp_generator/grasp_data_debug \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

Export retargeted MANO samples:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_mano_sample_ply \
  --dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --source-dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-dir outputs/grasp_generator/mano_debug_export \
  --mano-root data/HandsAndObejects/mano \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

## Notes

- The backbone predicts gripper-frame MANO wrist-joint translation and MANO
  pose. Shadow Hand embodiment-head training is separate.
- Current point-cloud encoder is pure PyTorch PointNet++, so CUDA is strongly
  recommended for prediction export and training.
- Do not use `--export-ply` for full dataset builds unless running a small
  smoke test; it creates many debug files.
