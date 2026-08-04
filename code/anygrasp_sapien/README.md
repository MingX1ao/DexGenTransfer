# AnyGrasp SAPIEN

Scripts for AnyGrasp, DexGraspNet/GRAB dataset generation, and RoboDex grasp
execution. Run all commands from the repository root.

## Setup

```bash
conda activate grasp-generator
export PYTHONPATH=/data/home/wjh/Gripper-Hand-Adapter/code:/data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/RoboDex
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=12
```

The SAPIEN/ManiSkill scripts require CUDA rendering.

## AnyGrasp Demo

```bash
cd data/githubRepo/anygrasp_sdk/grasp_detection
PYTHONPATH=. python demo.py --checkpoint_path log/checkpoint_detection.pth
```

`--checkpoint_path` must point to a checkpoint file.

## Build RoboDex Rollout Datasets

Full DexGraspNet multi-GPU build:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --gpu-ids 0,1,2,3,4,5,6,7
```

By default, each DexGraspNet object is placed so the Shadow Hand local `z`
approach axis lies in a RoboDex-world solid cone centered at azimuth `45`
degrees and elevation `0` degrees, with a `15` degree half-angle. Configure it
with `--wrist-axis`, `--approach-azimuth-center-deg`,
`--approach-cone-elevation-deg`, and `--approach-cone-half-angle-deg`.

Small multi-object smoke build:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --output-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --num-objects 4 \
  --grasps-per-object 4 \
  --seed 0 \
  --overwrite
```

GRAB multi-GPU build:

```bash
python code/anygrasp_sapien/scripts/datasets/build_dexgraspnet_robodex_rollouts.py \
  --source-dataset grab \
  --grab-dataset-root outputs/grasp_generator/grab_mano_approach_v6 \
  --grab-root data/githubRepo/GRAB \
  --mano-root data/HandsAndObejects/mano \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/grab_robodex_world_rollouts \
  --gpu-ids 0,1,2,3,4,5,6,7 --num-shards 8
```

Export rollout samples as PLY files for inspection:

```bash
python -m anygrasp_sapien.scripts.debug.export_robodex_rollout_ply \
  --rollout-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --output-dir outputs/anygrasp_sapien/rollout_ply_debug \
  --view all --num-objects 8 --grasps-per-object 2 --overwrite
```

Only consume rows where `static_data_valid.npy == 1`. Pass `--overwrite` to
rebuild an existing incomplete shard.

## Grasp Generator Planning and Execution

By default, the script only plans a grasp and exports debug artifacts. Add
`--execute` to execute the grasp.

```bash
python code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --obj-id 2 --seed 0 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260716_163642/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260717_102629/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260716_141341/best.pt \
  --output-dir outputs/anygrasp_sapien/execute_generator_grasp_seed0_obj2
```

dexgraspnet's objects:

```bash
python code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py \
  --env-id AnyGraspDexGraspNetPick-v1 \
  --hand-type sharpa_wave_right \
  --obj-id 2 --seed 0 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --output-dir outputs/anygrasp_sapien/execute_generator_grasp_seed0_obj2_dexgraspnet \
  --execute
```

The RL environment has a separate entry point. With no `--action`, it executes
the zero robot-space residual and uses the required 0.10 m lift:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/debug_grasp_generator_rl_env.py \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --obj-id 2 --seed 0 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --output outputs/anygrasp_sapien/rl_zero_residual_obj2_seed0.json
```

Batch execution:

```bash
python code/anygrasp_sapien/scripts/debug/batch_execute_generator_grasps.py \
  --obj-id-start 1 --obj-id-end 73 --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_generator_grasps \
  --skip-existing --continue-on-error -- \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260716_163642/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260717_102629/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260716_141341/best.pt
```

Arguments after `--` are forwarded to `execute_generator_grasp.py`. Use
`--obj-ids 2 3 4` instead of a range, or add `--dry-run` before `--` to inspect
the generated commands.

## Frozen RL Baseline

The RL baseline uses explicit DexGraspNet object codes. The lists are fixed in
`configs/grasp_generator_rl/{train,val,test}_objects.txt`; validation and test
objects are disjoint from training and from each other. Run the zero-residual
baseline with the same generator and segmentation checkpoints used by RL:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/eval/evaluate_zero_residual_baseline.py \
  --object-list configs/grasp_generator_rl/test_objects.txt \
  --seeds 0 1 2 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --output-dir outputs/anygrasp_sapien/rl_baseline/test
```

Each attempt is an independent `AnyGraspDexGraspNetPick-v1` process with a zero
robot-space residual and the canonical 0.10 m commanded lift. The evaluator
incrementally writes `baseline_report.json` and can resume with
`--skip-existing --continue-on-error`. It records physical failure taxonomy
separately from subprocess failures. No contact checkpoint or contact refiner is
used by this command. Use `--dry-run` to inspect commands without starting
SAPIEN.

## AnyGrasp Execution

Single-object execution:

```bash
python code/anygrasp_sapien/scripts/debug/execute_grasp.py \
  --obj-id 2 --seed 0 \
  --output-dir outputs/anygrasp_sapien/execute_grasp_seed0_obj2 \
  --max-attempts 1 --steps-per-phase 30 --fps 20
```

Add `--dataset dexgraspnet` to use DexGraspNet objects. The default mesh root is
`data/githubRepo/DexGraspNet/meshdata`; override it with
`--dexgraspnet-mesh-root`.

Batch execution:

```bash
python code/anygrasp_sapien/scripts/debug/batch_execute_grasps.py \
  --obj-ids 2 3 4 --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_grasps \
  --skip-existing --continue-on-error -- \
  --steps-per-phase 30 --max-attempts 2 --fps 20
```

The batch runner updates `batch_summary.json` after each object. Arguments after
`--` are forwarded to `execute_grasp.py`.
