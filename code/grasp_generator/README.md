# Grasp Generator

Data-driven Shadow Hand grasp generation utilities.

Current focus: build a compact DexGraspNet-derived dataset for training a first
hand pose generator.

## Environment

Use the DexGraspNet environment for the current scripts:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python ...
```

## Build DexGraspNet Derived Dataset

From the repository root:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python \
  -m grasp_generator.build_dexgraspnet_dataset \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_v0 \
  --num-points 2048 \
  --overwrite
```

Useful smoke-test command:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python \
  -m grasp_generator.build_dexgraspnet_dataset \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root /tmp/grasp_generator_dexgraspnet_smoke \
  --num-points 128 \
  --max-objects 1 \
  --max-grasps-per-object 2 \
  --overwrite \
  --no-progress
```

## CLI Arguments

- `--dexgraspnet-root`: DexGraspNet repository/data root. Expected to contain
  `dexgraspnet/*.npy` and `meshdata/<object_code>/coacd/decomposed.obj`.
- `--output-root`: output dataset directory.
- `--num-points`: number of sampled scaled object surface points per grasp.
- `--max-objects`: optional object cap for debugging.
- `--max-grasps-per-object`: optional grasp cap per object for debugging.
- `--seed`: deterministic surface sampling seed.
- `--overwrite`: remove and rebuild an existing output directory.
- `--no-progress`: disable tqdm progress bars.

The builder is intentionally strict: missing meshes, unexpected `qpos` fields,
or non-triangle OBJ faces raise errors instead of falling back.

## Output Layout

```text
<output-root>/
  dataset.json
  manifest.jsonl
  samples/
    <object_code>/
      grasp_000000.npz
      grasp_000001.npz
```

Each sample stores:

- `object_points`: `(N, 3) float32`, sampled object surface points after
  applying the DexGraspNet object scale.
- `wrist_translation`: `(3,) float32`.
- `wrist_rotation_matrix`: `(3, 3) float32`.
- `wrist_rot6d`: `(6,) float32`.
- `hand_joint_positions`: `(22,) float32`, DexGraspNet Shadow Hand joint order.
- `hand_pose`: `(31,) float32`, concatenated
  `wrist_translation + wrist_rot6d + hand_joint_positions`.
- `scale`: scalar `float32`.
- `grasp_index`: scalar `int64`.

## Load Dataset

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python - <<'PY'
from grasp_generator.dataset import DexGraspNetGraspDataset

dataset = DexGraspNetGraspDataset("outputs/grasp_generator/dexgraspnet_v0")
sample = dataset[0]
print(len(dataset))
print(sample["object_points"].shape)
print(sample["hand_pose"].shape)
PY
```
