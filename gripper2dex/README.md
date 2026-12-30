# Panda gripper experts

Train two PPO policies with behavior cloning and resets from demonstration
states. The training code registers two ManiSkill tasks and runs independently
of the external RoboDex checkout used by [SAPIEN planning](../sapien_env/README.md).

| Shortcut | Task | Object |
| --- | --- | --- |
| `train-box` | `PickSpecificSingleYCB-v1` | Cracker box, YCB 003 |
| `train-strawberry` | `MobileBaseGripperPickSpecificSingleYCB-v1` | Strawberry, YCB 012 |

## Prepare demonstrations and assets

Use the [shared environment](../README.md#getting-started) and
[asset layout](../docs/assets.md#ppo-experts). The robot descriptions and
Panda meshes are included. For `train-strawberry`, also install the
[PartNet-Mobility trolley](../docs/assets.md#ppo-experts). Run the following
commands from the repository root in Bash. The shortcuts use these defaults.

| Environment variable | Default |
| --- | --- |
| `PYTHON_BIN` | `python` from the active environment |
| `MS_ASSET_DIR` | `data/ms_asset` |
| `BOX_DEMOS` | `data/demos/env_PickSpecificSingleYCB-v1__obj_003` |
| `STRAWBERRY_DEMOS` | `data/demos/env_MobileBaseGripperPickSpecificSingleYCB-v1__obj_012` |
| `HF_HOME` | `.cache/huggingface` |

A demonstration root contains `meta/info.json` and Parquet files under
`data/`. The loader reads `episode_index`, `frame_index`, `observation.state`
and `action`. Demonstration resets also require `observation.environment_state`
and its flattened field names in the metadata. The strawberry task uses
400 Hz simulation and 20 Hz control to match its recordings.

## Training

```bash
bash gripper2dex/train_ppo.sh train-box
bash gripper2dex/train_ppo.sh train-strawberry
```

Each shortcut starts a separate training job. The defaults use CPU PhysX,
one training environment and one evaluation environment. Both policies use
300 steps per rollout and seven joint deltas followed by a gripper action.

For GPU training, select a visible device and the GPU PhysX backend.

```bash
GPU_ID=0 SIM_BACKEND=physx_cuda POLICY_CUDA=1 \
  TRAIN_ENVS=512 TRAIN_EVAL_ENVS=64 EVAL_FREQ=25 \
  bash gripper2dex/train_ppo.sh train-box
```

The scripts respect an existing `CUDA_VISIBLE_DEVICES` and use the first
visible device. TensorBoard logs and checkpoints go to `runs/<exp_name>/`.
SwanLab logging is opt-in via `--track` on the Python entry point.

```bash
python -m gripper2dex.train_ppo --help
```

The Python CLI resolves relative checkpoint paths under `ROBODEX_STORAGE_ROOT`
(default repository root) and demonstration paths under `ROBODEX_DATA_ROOT`
(default `data/` under the storage root). Use `ROBODEX_RUNS_ROOT` to change
the output directory. For the Bash shortcuts, use absolute paths when
overriding the demonstration or asset directories.

See [bundled checkpoints](../checkpoints/README.md) for pretrained policies
and [third-party notices](../THIRD_PARTY_NOTICES.md) for the source of the
training code and controllers.
