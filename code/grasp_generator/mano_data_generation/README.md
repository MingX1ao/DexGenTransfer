# MANO Data Generation

This directory contains the historical Shadow Hand -> MANO supervision pipeline
used to build the packed training arrays for the MANO backbone. It is kept for
reproducibility and dataset repair, but it is no longer the active robot-hand
head path.

Run commands from the repository root:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python ...
```

## Build Partial Samples

```bash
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

## Retarget Shadow Hand To MANO

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_shadow_to_mano \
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

Legacy wrapper still exists at
`grasp_generator.scripts.retargeting.build_shadow_to_mano`.

## Build Full Clouds Aligned With MANO Rows

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_dexgraspnet_mano_full \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_full \
  --num-points 2048 \
  --no-compress \
  --overwrite
```

## Pack Training Arrays

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.build_paired_mano_packed \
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

## Convert Packed v1 To v3

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.convert_packed_mano_v1_to_v2 \
  --input-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano_paired_packed_v3 \
  --mano-asset-root data/HandsAndObejects/mano \
  --mano-side right \
  --batch-size 4096 \
  --copy-mode hardlink \
  --overwrite
```

The converter name is historical; it writes packed v3 arrays.

## Debug Exports

Export retargeted MANO samples:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.export_mano_sample_ply \
  --dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_mano \
  --source-dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-dir outputs/grasp_generator/mano_debug_export \
  --mano-root data/HandsAndObejects/mano \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

Export one Shadow/MANO retargeting comparison:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.mano_data_generation.export_shadow_mano_retarget_ply \
  --dataset-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-dir outputs/grasp_generator/shadow_mano_retarget_debug \
  --mano-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --sample-index 0 \
  --overwrite
```
