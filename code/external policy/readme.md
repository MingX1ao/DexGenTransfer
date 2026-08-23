# External Policy Adapters

Run all commands from the repository root. Because the directory name contains
a space, quote adapter script paths.

The adapters sample each evaluation mesh at runtime and run single-object DGA
inference directly from the checkpoint. They do not require DGA dataset-container
files (`grasp.json`, `.pt`, or `object_pcds_nors.pkl`). The DGA worker uses its own
`dga` Python; the adapters themselves must run in the local RoboDex/grasp-generator environment:

```text
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python
```

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
```

## DexGrasp-Anything

The default checkpoint is `data/githubRepo/DexGrasp-Anything/ckpt/model.pth`.

### Stage 1: static metrics

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dga/evaluate_dga_static_metrics.py" \
  --output-dir outputs/external_policy/dga/static
```

Evaluate one dataset with an object limit:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dga/evaluate_dga_static_metrics.py" \
  --output-dir outputs/external_policy/dga/static_ycb \
  --datasets YCB \
  --objects-per-dataset 25 \
  --continue-on-error
```

### Stage 2: single-object execution

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dga/execute_dga_grasp.py" \
  --object-name 002_master_chef_can \
  --obj-id 2 \
  --output-dir outputs/external_policy/dga/execute_obj2 \
  --execute
```

Omit `--execute` to write the planned pose without running the physics episode.

### Stage 2: batch execution

Object names and IDs are positional pairs:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dga/batch_execute_dga_grasps.py" \
  --obj-ids 2 3 4 \
  --object-names 002_master_chef_can 003_cracker_box 004_sugar_box \
  --output-root outputs/external_policy/dga/batch \
  --execute \
  --continue-on-error
```

## DexDiffuser

Default runtime paths:

```text
/data/home/wjh/miniforge3/envs/dexdiff/bin/python
data/githubRepo/DexDiffuser
data/githubRepo/DexDiffuser/ckpts/sampler/model_200.pth
```

Override them with `--dexdiffuser-python`, `--dexdiffuser-repo`, or
`--dexdiffuser-checkpoint` when necessary.

### Stage 1: static metrics

Evaluate every discovered object. The first 10 objects of each dataset also
receive visualization exports:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexdiffuser/evaluate_dexdiffuser_static_metrics.py" \
  --output-dir outputs/external_policy/dexdiffuser/static
```

Evaluate a limited subset during a debug run:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexdiffuser/evaluate_dexdiffuser_static_metrics.py" \
  --datasets YCB \
  --objects-per-dataset 5 \
  --output-dir outputs/external_policy/dexdiffuser/static_ycb \
  --continue-on-error
```

Useful options:

```text
--dexdiffuser-steps N       Diffusion steps; default 100.
--mesh-point-count N        Input mesh point count; default 2048.
--dexdiffuser-object-scale S
                            Canonical policy scale; default 0.10.
--dexgraspnet-eval-list PATH
                            Explicit held-out DexGraspNet object list.
--dexgraspnet-packed-root PATH
                            Packed rollout root used to derive the validation split.
--surface-samples-per-geometry N
                            Static evaluator surface samples; default 256.
--seed N                    Deterministic policy seed; default 0.
--continue-on-error         Continue after per-object failures.
```

The report is written to `report.json`; per-object records are written to
`objects/<dataset>/<object_id>.json`.

Static evaluation uses the local mesh roots by default, including
`data/HandsAndObejects/object/YCB_objects` for YCB. It is a free-space mesh
evaluation with no tabletop geometry or tabletop occlusion. The policy input
still follows DexDiffuser's canonical normalization and object-scale convention.

### Stage 2: single-object execution

Run inference and save the planned pose without executing the episode:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexdiffuser/execute_dexdiffuser_grasp.py" \
  --obj-id 2 \
  --output-dir outputs/external_policy/dexdiffuser/execute_obj2
```

Add `--execute` to run the close, settle, contract, and lift sequence:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexdiffuser/execute_dexdiffuser_grasp.py" \
  --obj-id 2 \
  --output-dir outputs/external_policy/dexdiffuser/execute_obj2 \
  --execute
```

Common execution options:

```text
--env-id NAME                RoboDex environment ID.
--robodex-root PATH          RoboDex repository root.
--dexdiffuser-object-scale S Canonical policy scale; default 0.10.
--object-spawn-center-xy X Y Object spawn position.
--object-yaw-deg DEG         Object planar yaw.
--close-steps N              Close phase length; default 40.
--settle-steps N             Settle phase length; default 20.
--contract-steps N           Contract phase length; default 20.
--lift-steps N               Lift phase length; default 50.
```

The Stage 2 summary is written to `summary.json`. `task_success` is `null` when
`--execute` is omitted; otherwise it records the lift result.

Stage 2 uses the YCB asset loaded by RoboDex/ManiSkill so that the rendered
object, camera point cloud, and execution mesh are identical. The optional
`--ycb-root` override is only for legacy/local mesh testing and is not needed
for the normal execution command.
