# Checkpoints

Existing PPO checkpoint files are kept separately from the Python packages:

```text
checkpoints/
  gripper2dex/
    ckpt_676.pt
    ckpt_701.pt
```

These files were moved from the PPO package without changing their contents.
The PPO format uses `state_dict`, with observation dimension 45 and action
dimension 8. The filenames alone do not establish the task or training settings;
use the original experiment metadata to select a compatible environment.

Pass checkpoint paths explicitly, for example with
`--checkpoint checkpoints/gripper2dex/ckpt_676.pt`. Relative PPO checkpoint paths
resolve against the repository root by default; `ROBODEX_STORAGE_ROOT` overrides
that base. Newly trained PPO checkpoints are written under `runs/`.

Generator and segmentation weights must be supplied separately. Future large
pretrained weights should be distributed as release assets or through Git LFS.
