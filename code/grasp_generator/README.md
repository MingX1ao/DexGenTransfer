# Grasp Generator

Data-driven MANO-centered dexterous grasp generator for DexGraspNet-derived
partial-view samples. The current mainline is:

1. Train/use the MANO backbone from packed MANO supervision arrays.
2. Export MANO predictions for visual validation.
3. Retarget generated MANO grasps to robot hands through embodiment-specific
   libraries such as the Sharpa Wave retargeter.

Historical scripts used to build the MANO supervision dataset are now grouped
under [mano_data_generation](./mano_data_generation/README.md). They are kept
for reproducibility, but they are not the active embodiment-head path.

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

## Train MANO Backbone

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

Use `--amp-dtype none` for full-precision debugging. Rank 0 writes checkpoints,
metrics, and summaries.

For the posterior-leakage ablation, remove GT grasp conditioning from the
posterior encoder while keeping the rest of the training path unchanged:

```bash
--posterior-conditioning full_feature_only
```

Legacy non-packed training is still supported by
`grasp_generator.scripts.train.train_grasp_generator`, but packed arrays are the
preferred path.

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

## Robot Hand Retargeting

The current embodiment path is library-based rather than an end-to-end robot
joint generator. MANO predictions are first retargeted to a robot hand as a
coarse pose, then later refined by contact-map optimization or another residual
method.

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
