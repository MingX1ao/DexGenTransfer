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

## RoboDex RL Pick-and-Place

`train_robodex_pick_place_ppo.py` is a thin launcher around RoboDex's existing
`train/train_ppo.py`; it does not maintain a second PPO implementation. Its
defaults train the stock Panda two-finger gripper in
`PickSingleYCBToGoalTable-v1`, where the policy must pick up a YCB object and
place it on the randomized goal table. State observations, joint-position
control, and normalized dense reward are used by default. The validated local
configuration uses CPU PhysX and CPU PPO because GPU PhysX terminates inside
SAPIEN on this host. CUDA rendering remains enabled.

Select the rendering GPU and NVIDIA Vulkan driver once in the current shell:

```bash
export CUDA_VISIBLE_DEVICES=0
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
```

Inspect the exact forwarded RoboDex command without starting simulation:

```bash
python code/anygrasp_sapien/scripts/train/train_robodex_pick_place_ppo.py \
  --dry-run
```

Start a short smoke run first:

```bash
python code/anygrasp_sapien/scripts/train/train_robodex_pick_place_ppo.py \
  --num-envs 1 --num-eval-envs 1 \
  --episode-steps 20 --total-timesteps 20 \
  --exp-name panda_ycb_pick_place_smoke \
  -- --num-minibatches 1 --update-epochs 1
```

Then launch the default 50-million-step run:

```bash
python code/anygrasp_sapien/scripts/train/train_robodex_pick_place_ppo.py \
  --num-envs 1 --num-eval-envs 1 \
  --exp-name panda_ycb_pick_place_ppo
```

ManiSkill does not support batched environments with `physx_cpu` in one
process, so both environment counts must remain one. Values greater than one
require Gymnasium `AsyncVectorEnv` multiprocessing, which RoboDex's current PPO
entry point does not implement. The wrapper rejects unsupported counts before
launching SAPIEN.

The selected environment currently defaults to YCB object ID 55. RoboDex's
PPO CLI only forwards `--obj-id` to environment names containing `Specific`,
so changing the target-table task's object through this wrapper is not
supported by the current upstream CLI. To train RoboDex's random 3D-goal task
on a selected YCB object instead, override the environment and forward the
object ID directly to RoboDex:

```bash
python code/anygrasp_sapien/scripts/train/train_robodex_pick_place_ppo.py \
  --env-id PickSpecificSingleYCB-v1 \
  --episode-steps 100 \
  -- --obj-id 3
```

Arguments after `--` are appended unchanged to the RoboDex PPO command. The
wrapper disables SwanLab tracking and video capture by default; add `--track`
or `--capture-video` to enable them. Checkpoints and logs are written by
RoboDex under `data/githubRepo/RoboDex/runs/`.

The wrapper passes `--sim-backend physx_cpu --no-cuda` by default. Do not add
`--cuda` on the current PPO implementation: CPU PhysX returns CPU observations,
and the trainer does not yet transfer them to a CUDA policy. ManiSkill's YCB
assets must also be installed or available for its normal asset downloader.

### Saved policy and evaluation

With `--exp-name panda_ycb_pick_place_ppo`, RoboDex writes TensorBoard logs and
policy checkpoints to:

```text
data/githubRepo/RoboDex/runs/panda_ycb_pick_place_ppo/
├── ckpt_1.pt
├── ckpt_<evaluation-iteration>.pt
└── final_ckpt.pt
```

`final_ckpt.pt` is written after the last PPO update. The checkpoint contains
the Actor-Critic state dictionary; it does not contain the environment config,
so evaluation must use the same environment ID, control mode, observation mode,
and compatible episode horizon used during training.

Run the final policy deterministically in the same environment and save an MP4:

```bash
python code/anygrasp_sapien/scripts/train/train_robodex_pick_place_ppo.py \
  --evaluate \
  --checkpoint data/githubRepo/RoboDex/runs/panda_ycb_pick_place_ppo/final_ckpt.pt \
  --num-eval-envs 1 \
  --capture-video \
  --exp-name panda_ycb_pick_place_ppo_test
```

Evaluation uses the deterministic actor mean rather than sampling exploration
noise. It prints success and return metrics, and writes the video under the
checkpoint directory:

```text
data/githubRepo/RoboDex/runs/panda_ycb_pick_place_ppo/test_videos/0.mp4
```

If training overrides `--env-id`, `--control-mode`, `--episode-steps`, or the
robot, repeat the same overrides in the evaluation command. Use
`--num-eval-envs 1`; CPU PhysX cannot produce a tiled multi-environment video
in the current trainer. The wrapper automatically sets RoboDex's auxiliary
training-environment count to one in evaluation mode.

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

### Incremental finger-pad contact labels

Augment an existing RoboDex rollout without recapturing its point clouds,
poses, or full-hand contact labels:

```bash
PYTHONPATH=code python \
  code/anygrasp_sapien/scripts/datasets/augment_finger_contact_maps.py \
  --packed-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts \
  --gpu-ids 0,1,2,3,4,5,6,7 --num-shards 8
```

This writes finger-pad contact arrays into each shard and records labels as
`0=none, 1=thumb, 2=index, 3=middle, 4=ring, 5=pinky`. Contact distance
parameters default to `dataset.json`; override them with the corresponding
`--contact-*` options, or use `--overwrite` to regenerate existing arrays.
Finger identity is assigned only within `--contact-binary-threshold-m` (5 mm by
default); the wider `--contact-d-max-m` support is used only for the soft target.
Each worker processes a disjoint subset of shards and displays a tqdm row
progress bar. For a single worker, pass `--shard-id 0 --shard-count 1`.

Smoke-test all shards and export one sample as PLY files:

```bash
PYTHONPATH=code python \
  code/anygrasp_sapien/scripts/debug/export_finger_contact_rollout_ply.py \
  --rollout-root outputs/anygrasp_sapien/dexgraspnet_robodex_rollout \
  --output-dir outputs/anygrasp_sapien/finger_contact_ply_debug \
  --shard-id 0 --row-index 0 --view fused
```

The exporter writes `finger_contact_labels.ply`, `finger_contact_target.ply`,
`finger_contact_binary.ply`, and `smoke_report.json`.

## Grasp Generator Planning and Execution

By default, the script only plans a grasp and exports debug artifacts. Add
`--execute` to execute the grasp. The generated MANO mesh defines a five-channel
geometric semantic-contact map (thumb through pinky), which refines the
retargeted hand before execution. Execution uses the free-hand robot: it closes
at the refined root pose, contracts toward the joint upper limits, settles, and
lifts.

```bash
python code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --obj-id 2 --seed 0 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --output-dir outputs/anygrasp_sapien/execute_generator_grasp_seed0_obj2  --execute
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

The RL debug exporter loads a trained residual PPO checkpoint and executes its
deterministic actor output. A matching frozen contact-head checkpoint is
required: the environment computes the object-centered desired-minus-robot
contact map, applies the learned unbounded residual, and evaluates the corrected
candidate before moving the simulated hand. Execution uses the free-hand
Sharpa model, without an arm or IK: the root is spawned at the corrected pose,
the fingers close dynamically, and the root then performs the required 0.10 m
lift:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/debug/debug_grasp_generator_rl_env.py \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260805_121258/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --checkpoint outputs/anygrasp_sapien/train_grasp_generator_rl/<run_id>/best.pt \
  --output-dir outputs/anygrasp_sapien/rl/debug_obj2_seed0 \
  --obj-id 2 --seed 0
```

The output directory contains the planning RGB-D view, fused and per-camera
point clouds, segmented/contact-score point clouds, MANO prior, baseline
retargeted hand, RL-corrected hand, `summary.json`, and planning/execution MP4
files. `--action` remains available only as an explicit residual override for
debugging.

Batch execution:

```bash
python code/anygrasp_sapien/scripts/debug/batch_execute_generator_grasps.py \
  --obj-id-start 2 --obj-id-end 73 --seed 0 \
  --output-root outputs/anygrasp_sapien/batch_execute_generator_grasps \
  --skip-existing --continue-on-error -- \
  --env-id SharpaPickSpecificSingleYCB-v1 \
  --hand-type sharpa_wave_right \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt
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
robot-space residual and the canonical 0.10 m commanded lift. It uses
`anygrasp_sharpa_hand_free` with no arm or IK: the root is placed at the generated
pose and only the fingers are dynamically closed. The evaluator
incrementally writes `baseline_report.json` and can resume with
`--skip-existing --continue-on-error`. It records physical failure taxonomy
separately from subprocess failures. No contact checkpoint or contact refiner is
used by this command. Use `--dry-run` to inspect commands without starting
SAPIEN.

## Frozen Residual PPO

The first trainable policy is a small robot-space residual actor-critic. The
GeneratorRuntime, segmentation model, contact head, MANO prediction, and
retargeting remain frozen. Its observation is contact-centric: for each object
query point it contains centered XYZ and `C_desired - C_robot`, fused with
relative palm pose, normalized robot joints, and object extent. With the default
2048 query points and 22 Sharpa joints this is an 8223D flat Gymnasium vector;
the policy encodes the point set with shared per-point MLP layers and max
pooling before fusing the compact hand state.

Each environment step follows `T0/q0 -> virtual contact/penetration check ->
unbounded residual -> T1/q1 -> diagnostic recomputation -> physical execution`.
The virtual geometry reward scores aligned contact on the inner fingertip,
distal, middle, and proximal surfaces, rewards surface coverage, and penalizes
contact on all remaining hand surfaces. Penetration contributes a bounded
penalty but does not block the action. The corrected hand is then placed and
executes one open-loop close, settle, and lift sequence. DexGraspNet remains the
default training dataset. A short run can be started with:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/train/train_grasp_generator_rl.py \
  --object-list configs/grasp_generator_rl/train_objects.txt \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260805_121258/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --total-updates 20 --episodes-per-update 8 \
  --output-root outputs/anygrasp_sapien/train_grasp_generator_rl
```

To train on all available RoboDex YCB objects, switch the dataset and omit an
object list:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/train/train_grasp_generator_rl.py \
  --dataset ycb \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260805_121258/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --total-updates 20 --episodes-per-update 8 \
  --output-root outputs/anygrasp_sapien/train_grasp_generator_rl_ycb
```

YCB training uses `obj_id=-1` by default, which randomly samples all available
YCB objects after RoboDex exclusions. Pass, for example,
`--ycb-obj-ids 2 3 4 5` to cycle through a fixed subset. `--object-list` is for
DexGraspNet object codes and cannot be combined with `--dataset ycb`.

Each invocation creates `<output-root>/YYYYMMDD_HHMMSS/` by default. Pass
`--run-id NAME` to choose the final directory name explicitly. A run directory
contains `args.json`, `metrics.jsonl`, `latest.pt`, `best.pt`, and
`summary.json`. `latest.pt` is written after every PPO update; `best.pt` is
replaced only when the update's grasp success rate strictly improves.

Checkpoints store the source hashes and full action/observation/environment
contract, including the selected dataset and object set. For DexGraspNet runs,
evaluate deterministic actor means with
`scripts/eval/evaluate_grasp_generator_rl.py`; loading a checkpoint with a
different hand, joint order, normalization, or feature dimension is rejected.
The evaluation object list may differ from the training split, so held-out
validation and test lists do not invalidate the checkpoint. Evaluation defaults
to the stable `physx_cpu` backend on this host:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/eval/evaluate_grasp_generator_rl.py \
  --checkpoint outputs/anygrasp_sapien/train_grasp_generator_rl/20260806_120000/latest.pt \
  --object-list configs/grasp_generator_rl/val_objects.txt \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260805_121258/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --episodes 32 \
  --output outputs/anygrasp_sapien/train_grasp_generator_rl/20260806_120000/val.json
```

PPO defaults to `--learning-rate 1e-4 --target-kl 0.02`. After each update
epoch, the trainer recomputes KL over the complete rollout batch and skips the
remaining epochs when the threshold is exceeded. Set `--target-kl 0` only to
disable this guard. Metrics include `charts/update_epochs` and
`charts/kl_early_stop`.

Run the short, resumable PPO stability search before a long training job. By
default it evaluates 12 combinations of learning rate, clipping coefficient,
and target KL. Every trial uses an independent directory, five updates, a global
batch of 64, and all eight GPUs. `search_report.json` ranks completed trials by
physical outcomes while strongly penalizing excessive KL and clipping:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  code/anygrasp_sapien/scripts/train/search_grasp_generator_rl_ppo.py \
  --object-list configs/grasp_generator_rl/train_objects.txt \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260805_121258/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --output-dir outputs/anygrasp_sapien/rl/ppo_search_seed0 \
  --skip-existing --continue-on-error
```

Use `--dry-run` to inspect the full grid without launching SAPIEN. The grid can
be changed with `--learning-rates`, `--clip-coefs`, `--target-kls`,
`--entropy-coefs`, `--residual-anchor-coefs`, and `--max-grad-norms`.

For eight-GPU rollout collection, launch one process per GPU with `torchrun`:

```bash
VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONPATH=code \
  /data/home/wjh/miniforge3/envs/grasp-generator/bin/torchrun \
  --standalone --nproc_per_node=8 \
  code/anygrasp_sapien/scripts/train/train_grasp_generator_rl.py \
  --distributed \
  --object-list configs/grasp_generator_rl/train_objects.txt \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --contact-checkpoint outputs/grasp_generator/train_contact_head/20260805_121258/best.pt \
  --segmentation-checkpoint outputs/grasp_generator/train_point_segmentation/20260723_214142/best.pt \
  --total-updates 100 --episodes-per-update 64 \
  --output-root outputs/anygrasp_sapien/train_grasp_generator_rl
```

`episodes-per-update` remains the global PPO batch size, so 64 means eight
episodes per GPU with eight processes. Each rank owns its SAPIEN environment,
GeneratorRuntime, and local CUDA backends. Rank 0 merges rollouts, performs the
PPO update, writes metrics/checkpoints, and broadcasts the updated policy and
observation normalizer before the next rollout.

The default simulation backend is `physx_cpu` because this host's PhysX GPU
initialization is not stable in SAPIEN 3. GPU rendering, segmentation, grasp
generation, and policy inference still run on the rank-local A100. If a host has
validated GPU PhysX, pass `--sim-backend physx_cuda` explicitly.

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
