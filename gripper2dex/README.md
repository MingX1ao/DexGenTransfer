# gripper2dex PPO reproduction

This directory is a minimal standalone port of two gripper pick-and-place PPO
experts. At runtime, it neither imports code from nor writes files to
`data/githubRepo/RoboDex` or `data/githubRepo/RoboDex-yimin-algo-check`.

## Porting Scope

| Component | Source | Notes |
|---|---|---|
| Panda `pd_joint_pos`, impedance controller, mobile-base robot, URDF/mesh | `data/githubRepo/RoboDex` | Uses implementations and assets from the validated simulation repository |
| Fixed-base YCB pick scene | `data/githubRepo/RoboDex` | Preserves the repository's scene, observations, rewards, camera, and physics configuration |
| Strawberry mobile-base scene additions | `data/githubRepo/RoboDex-yimin-algo-check` | Adds only the base pose, table offset, fixed target, spawn range, and 400 Hz configuration required by this expert |
| PPO, BC, demo-init, delta action | `data/githubRepo/RoboDex-yimin-algo-check` | Preserves expert training semantics |
| Path resolution | Algorithm repository implementation | By default, resolves storage paths against the repository root and demonstration paths against `data/`, independently of the working directory at launch |

Other tasks, dexterous hands, offline RL, Diffusion/GR00T training entry points,
and data collection scripts are outside the porting scope. `task` registers only:

- `PickSpecificSingleYCB-v1`
- `MobileBaseGripperPickSpecificSingleYCB-v1`

## Code Structure

```text
gripper2dex/
  ppo.py          # PPO policy network, optimization, and checkpoints
  config.py       # Training arguments
  train_ppo.py    # PPO training with BC and demo-init
  train_ppo.sh    # Training shortcuts for the box and strawberry tasks
  task/           # YCB scenes, simulation configuration, and robot controllers
  utils/          # Demonstration data, logging, paths, and ManiSkill integration
```

## Training

Run from the repository root in Bash:

```bash
GPU_ID=0 bash gripper2dex/train_ppo.sh train-box
GPU_ID=0 bash gripper2dex/train_ppo.sh train-strawberry
```

Create the shared environment with `conda env create -f environment.yml` and
activate it with `conda activate grasp-generator`. The training entry point is
`python -m gripper2dex.train_ppo`, run from the repository root. The shortcut
script uses `python` from the active environment and also works when launched
from another directory.

Supply robot URDFs and meshes under `gripper2dex/task/assets/` and the ManiSkill
assets required by the tasks. Robot assets are not included in this checkout.
Default shortcut paths and overrides are:

| Resource | Default | Override |
| --- | --- | --- |
| Python interpreter | `python` from the active environment | `PYTHON_BIN` |
| ManiSkill assets | `data/ms_asset` | `MS_ASSET_DIR` |
| Box demonstrations | `data/demos/env_PickSpecificSingleYCB-v1__obj_003` | `BOX_DEMOS` |
| Strawberry demonstrations | `data/demos/env_MobileBaseGripperPickSpecificSingleYCB-v1__obj_012` | `STRAWBERRY_DEMOS` |
| Hugging Face cache | `.cache/huggingface` | `HF_HOME` |

All paths above are resolved against the repository root by the shortcut script.

The default CPU PhysX configuration is `SIM_BACKEND=physx_cpu`, `TRAIN_ENVS=1`,
`TRAIN_EVAL_ENVS=1`, and `POLICY_CUDA=0`. `GPU_ID` selects the CUDA device.
Periodic validation during training is used to monitor convergence. Logs and
checkpoints are written to `runs/<exp_name>`; use
`ROBODEX_RUNS_ROOT` to set the output root directory.

Once GPU PhysX is confirmed to be available, use the original training scale:

```bash
GPU_ID=0 SIM_BACKEND=physx_cuda POLICY_CUDA=1 \
  TRAIN_ENVS=512 TRAIN_EVAL_ENVS=64 EVAL_FREQ=25 \
  bash gripper2dex/train_ppo.sh train-box
```

## Training Conventions

- `--action-delta-dims 7` specifies that the first 7 dimensions are Panda joint deltas.
- `num_steps` and `num_eval_steps` are both 300.
- Strawberry demonstrations use 400 Hz simulation and 20 Hz control.
- Training batch sizes and throughput with a single CPU PhysX environment differ from GPU training with 512 environments.
- PPO checkpoints use `state_dict`, with network dimensions `obs_dim=45` and `act_dim=8`.

Existing PPO weights are in [checkpoints/gripper2dex](../checkpoints/README.md).
Relative checkpoint arguments now resolve against the repository root. To reuse
the former package-local storage layout, set `ROBODEX_STORAGE_ROOT` to the
absolute path of `gripper2dex/`; `ROBODEX_DATA_ROOT` and `ROBODEX_RUNS_ROOT`
can also override demonstration and run directories independently.
