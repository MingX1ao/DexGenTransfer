# Checkpoints

## Gripper experts included in Git

| Weights | Environment | YCB object |
| --- | --- | --- |
| [ckpt_676.pt](gripper2dex/ckpt_676.pt) | `PickSpecificSingleYCB-v1` | 003, cracker box |
| [ckpt_701.pt](gripper2dex/ckpt_701.pt) | `MobileBaseGripperPickSpecificSingleYCB-v1` | 012, strawberry |

The mapping follows the original experiment launchers. Both files contain
an actor-critic `state_dict` with 45 observation dimensions and 8 action
dimensions. Use `pd_joint_pos` and `--action-delta-dims 7`. The first seven
outputs are offsets from the measured arm joint positions.

For example, to initialize training from the cracker-box policy, run the
following after [setting up ManiSkill and YCB](../docs/assets.md#ppo-experts).

```bash
MS_ASSET_DIR="$PWD/data/ms_asset" python -m gripper2dex.train_ppo \
  --env-id PickSpecificSingleYCB-v1 --obj-id 3 \
  --checkpoint checkpoints/gripper2dex/ckpt_676.pt \
  --control-mode pd_joint_pos --action-delta-dims 7 --reward-mode sparse \
  --num-envs 1 --num-eval-envs 1 --no-cuda --no-track --no-capture-video
```

This starts a new optimization run. The files contain policy weights only.
New checkpoints are written under `runs/`.

## Grasp generator

Download the [pretrained generator](../README.md#pretrained-generator) from
[GitHub Releases](https://github.com/MingX1ao/DexGenTransfer/releases).
The standalone EMA file and the full Group 3 checkpoint come from epoch 45.
The [offline example](../grasp_generator/README.md#offline-inference) and
[SAPIEN commands](../sapien_env/README.md#run-a-grasp) use
`checkpoints/generator/dexgentransfer_group3_ema.pt`.

To use the full checkpoint, set `--generator-checkpoint checkpoints/generator/group3/best.pt`.
The runtime selects EMA by default. To use the original model parameters,
add `--generator-weights model` in SAPIEN or set `generator_weights="model"`
in `GeneratorRuntimeConfig`. The full checkpoint stores Linux paths. On
Windows, use the standalone EMA file.

The `group3/` run also contains `args.json` (training configuration),
`metrics.jsonl` (per-epoch metrics) and `summary.json` (run summary).
These files are optional for inference.

The [runtime loader](../grasp_generator/inference/checkpoint.py) expects
`model_state_dict`, the training normalization and input settings, and the
MANO pose convention. For world-frame inference the checkpoint must include
`coordinate_contract.physical_frame = robodex_world_z_up` and
`pointcloud_view = fused`. By default the loader applies
`ema_state_dict.shadow` when present. A standalone EMA export stores the
merged weights directly in `model_state_dict`.

Segmentation weights are optional. Without them, the runtime selects points
above the tabletop. Only open files from trusted sources.

### Export EMA weights

For a checkpoint produced by this trainer, replace `RUN_ID` with the training
directory name. This keeps the model, normalization and pose conventions and
omits optimizer state, evaluation metrics and training paths.

```bash
python - outputs/grasp_generator/training/RUN_ID/best.pt <<'PY'
from pathlib import Path
import sys
import torch

from grasp_generator.models import (
    grasp_generator_ablation_group,
    posterior_points_source_from_checkpoint,
)

run = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
keys = (
    "normalization", "target_normalization", "dataset_format", "mano_contract",
    "coordinate_contract", "pointcloud_view", "epoch", "model_class",
)
export = {key: run[key] for key in keys}
for key in ("posterior_conditioning", "partial_points_source", "point_translation_normalization"):
    export[key] = run["args"][key]
export["ablation_group"] = grasp_generator_ablation_group(run)
export["posterior_points_source"] = posterior_points_source_from_checkpoint(run)
export["model_state_dict"] = dict(run["model_state_dict"])
export["model_state_dict"].update(run["ema_state_dict"]["shadow"])
torch.save(export, Path(sys.argv[1]).with_name("generator_ema.pt"))
PY
```

Pass the resulting `generator_ema.pt` to `--generator-checkpoint` when the
model was trained on fused world-frame data.
