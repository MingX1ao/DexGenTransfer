# External Policy Adapters

Run commands from the repository root with `code` on `PYTHONPATH`. Quote script
paths because `external policy` contains a space.

Each method keeps an adapter, an inference worker, and a single-object execution
entry point. Workers run in the method's Python environment and communicate with
the local RoboDex/grasp-generator environment through NumPy files.

| Method | Execution entry | Worker interpreter option |
| --- | --- | --- |
| DexGrasp-Anything | `dga/execute_dga_grasp.py` | `--dga-python` |
| DexDiffuser | `dexdiffuser/execute_dexdiffuser_grasp.py` | `--dexdiffuser-python` |
| DexGraspNet 2.0 | `dexgraspnet2/execute_dexgraspnet2_grasp.py` | `--dgn2-python` |
| DRO-Grasp | `dro/execute_dro_grasp.py` | `--dro-python` |
| GOAG | `goag/execute_goag_grasp.py` | Existing interpreter |

Omit `--execute` to save the planned grasp. Add it to run finger closure,
contraction, settling, and object lift. Each entry exposes its paths, checkpoint,
device, camera, and execution settings through `--help`.

## DexGrasp-Anything

The default checkpoint is `data/githubRepo/DexGrasp-Anything/ckpt/model.pth`.
The adapter samples the object mesh at runtime; no DGA dataset-container files
are required.

```bash
PYTHONPATH=code python "code/external policy/dga/execute_dga_grasp.py" \
  --object-name 002_master_chef_can --obj-id 2 \
  --output-dir outputs/external_policy/dga/execute_obj2 --execute
```

## DexDiffuser

Defaults use `data/githubRepo/DexDiffuser` and its
`ckpts/sampler/model_200.pth` checkpoint. Override the repository, interpreter,
or checkpoint with the corresponding `--dexdiffuser-*` options.

```bash
PYTHONPATH=code python "code/external policy/dexdiffuser/execute_dexdiffuser_grasp.py" \
  --obj-id 2 --output-dir outputs/external_policy/dexdiffuser/execute_obj2 --execute
```

## DexGraspNet 2.0 (LEAP Hand)

The model uses 40,000 camera-frame points, 5 mm voxels, and a native LEAP pose
with 16 finger joints. The adapter converts the checkpoint's `hand_base_link`
root through RoboDex's fixed `base -> palm_lower` transform. Supply the official
assets under the policy repository's `data/` directory.

```bash
PYTHONPATH=code python "code/external policy/dexgraspnet2/execute_dexgraspnet2_grasp.py" \
  --obj-id 2 --output-dir outputs/external_policy/dexgraspnet2/execute_obj2 --execute
```

The entry saves `summary.json`, camera RGB-D, `policy_input_camera.ply`, robot
and object meshes, and execution videos. The default YCB assets come from
RoboDex/ManiSkill; `--ycb-root` provides an optional override.

## DRO-Grasp (Shadow Hand and Allegro Hand)

Inference dependencies are listed in `dro/requirements-inference.txt`.
Execution uses the official `model_3robots_partial.pth` checkpoint and a fused
base/side RGB-D cloud reduced to 512 object-local points. The worker performs
D(R,O) prediction, multilateration, per-link SE(3) fitting, and joint optimization.

The official Allegro model uses a left hand (`allegro_hand_left`); Shadow uses
the released right hand.

```bash
PYTHONPATH=code python "code/external policy/dro/execute_dro_grasp.py" \
  --hand allegro --obj-id 2 \
  --output-dir outputs/external_policy/dro/allegro_obj2 --execute
```

## GOAG (Shadow Hand and Allegro Hand)

Supply the checkpoints under `data/githubRepo/GOAG/logs` and learned workspaces
under `data/githubRepo/GOAG_DATA`, or override these paths. Inference uses 2048
partial object points and local PCA normals. Final joint optimization uses the
project's hand URDFs; the adapter records geometry adaptation in the summary.

Root candidates below `observed_bottom + 5 mm` are rejected. Each root pose has
20 latent contact proposals by default (`--max-contact-tries 20`). The worker
provides a small Lightning compatibility shim for inference.

```bash
PYTHONPATH=code python "code/external policy/goag/execute_goag_grasp.py" \
  --hand shadowhand --obj-id 2 --goag-data-root data/githubRepo/GOAG_DATA \
  --output-dir outputs/external_policy/goag/execute_shadow_obj2 --execute
```

Single-object execution writes `summary.json`; `task_success` is `null` for
planning and a boolean after execution. GOAG also exports the local and world
partial point clouds consumed by inference.
