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

## DRO-Grasp (Shadow Hand and Allegro Hand)

DRO-Grasp inference runs in the existing environment:

```text
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python
```

Only two additional inference packages are required; training, W&B, Isaac Gym,
and visualization dependencies are not used:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/pip install \
  -r "code/external policy/dro/requirements-inference.txt"
```

Stage 1 uses the hand-specific checkpoints `ckpt/model/model_shadowhand.pth`
and `ckpt/model/model_allegro.pth` with exactly 512 complete object-surface
points in metric, object-local coordinates. For meshes from the common
datasets, the adapter subtracts the bounding-box center before inference and
transforms the predicted pose back through that center afterward. Stage 2 uses
the official multi-hand partial checkpoint and 512 points from simulated RGB-D,
so its metric size follows the actor geometry after dataset scaling. The worker follows the official
inference path: D(R,O) prediction, multilateration, per-link SE(3) fitting, and
64-step constrained joint optimization. It does not import validation or Isaac
Gym code.

The released Allegro model and URDF are for an **Allegro left hand**. Results are
therefore reported and simulated as `allegro_hand_left`; they are not silently
relabelled as right-hand results. Shadow uses the released right hand.

Stage 1 static metrics for both hands:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dro/evaluate_dro_static_metrics.py" \
  --output-dir outputs/external_policy/dro/static
```

Short Stage 1 check:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dro/evaluate_dro_static_metrics.py" \
  --hand shadowhand --datasets YCB --objects-per-dataset 1 \
  --output-dir outputs/external_policy/dro/static_smoke
```

Stage 2 uses the official `model_3robots_partial.pth` checkpoint and a fused
base/side RGB-D partial cloud reduced to 512 object-local points. The complete
mesh is not sampled for policy input. Single-object planning (add `--execute`
for grasp and lift):

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dro/execute_dro_grasp.py" \
  --hand allegro --obj-id 2 \
  --output-dir outputs/external_policy/dro/allegro_obj2
```

Stage 2 over the four evaluation datasets is run once per native hand:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dro/evaluate_dro_grasp_datasets.py" \
  --hand shadowhand --output-dir outputs/external_policy/dro/stage2_shadow \
  --datasets ContactDB YCB EGAD DexGraspNet

PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dro/evaluate_dro_grasp_datasets.py" \
  --hand allegro --output-dir outputs/external_policy/dro/stage2_allegro \
  --datasets ContactDB YCB EGAD DexGraspNet
```

Use `--max-objects-per-dataset 1 --dry-run` to check dataset discovery. Both
stages accept `--num-proposals`; Stage 1 chooses the lowest common static cost,
while Stage 2 executes the first deterministic proposal so that success remains
one attempt per object.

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

Run Stage 2 over the same ContactDB, YCB, EGAD, and held-out DexGraspNet object
sets as the local policy evaluator:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexdiffuser/evaluate_dexdiffuser_grasp_datasets.py" \
  --output-dir outputs/external_policy/dexdiffuser/stage2 \
  --datasets ContactDB YCB EGAD DexGraspNet \
  --continue-on-error
```

Use `--max-objects-per-dataset 1 --dry-run` to verify dataset discovery without
starting inference or simulation. `--skip-existing` resumes from per-object
`summary.json` files. Extra single-sample execution options can be appended
after `--`, for example `-- --lift-steps 60`. The aggregate success rates and
process-error counts are updated incrementally in `report.json`.

## DexGraspNet 2.0 (LEAP Hand)

The official README expects the downloaded Hugging Face bundle under the
policy repository's `data/` directory (`scenes/`, `meshdata/`, graspness and
grasp pose data). The checked-in checkpoint is
`data/githubRepo/DexGraspNet2/ckpt/ckpt/ckpt_50000.pth`; its configuration uses
the `leap_hand` model, 40,000 scene points, 5 mm voxels, and returns a native
pose `(rotation[3,3], translation[3], joints[16])`. The adapter samples a local
mesh to the same point-cloud contract and runs the official model in the
dedicated environment:

```text
/data/home/wjh/miniforge3/envs/dgn2/bin/python
```

Stage 1 (static metrics, with a short debug subset):

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexgraspnet2/evaluate_dexgraspnet2_static_metrics.py" \
  --output-dir outputs/external_policy/dexgraspnet2/static \
  --datasets YCB --objects-per-dataset 5 --continue-on-error
```

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexgraspnet2/evaluate_dexgraspnet2_static_metrics.py" \
  --output-dir outputs/external_policy/dexgraspnet2/static_all \
  --datasets ContactDB YCB EGAD DexGraspNet \
  --objects-per-dataset 0 \
  --continue-on-error
```

Stage 2 (plan one LEAP grasp; add `--execute` for close/settle/lift):

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/dexgraspnet2/execute_dexgraspnet2_grasp.py" \
  --obj-id 2 --output-dir outputs/external_policy/dexgraspnet2/execute_obj2
```

Stage 2 uses the same fused base/side partial observation as Stage 1 and
writes `summary.json`, `policy_input_camera.ply`, `robot_hand.ply`,
`object_mesh.ply`, RGB-D camera folders, and execution videos when
`--execute` is enabled.

The adapter intentionally reports native LEAP results first. Retargeting to
another hand is outside this policy's checkpoint contract and should be
reported separately.

## GOAG (Shadow Hand and Allegro Hand)

GOAG synthesis runs directly with the existing interpreter:

```text
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python
```

The minimal inference dependencies are recorded in
`code/external policy/goag/requirements-inference.txt`. `lightning`, Isaac Gym,
training/data-generation packages, and visualization packages are not needed.
The worker supplies a small `LightningModule -> torch.nn.Module` compatibility
shim because the released network classes inherit Lightning but inference only
uses ordinary PyTorch module behavior.

The checkpoints are already under `data/githubRepo/GOAG/logs`. The official
`GOAG_DATA` archive is also required because inference depends on each hand's
learned 8192-point workspace and Shadow handprint data. Robot geometry comes
from this project's `data/HandsAndObejects/hands`, and official object assets
are not used. Extract the required archive content to `data/githubRepo/GOAG_DATA`
(or pass `--goag-data-root PATH`). A missing or incomplete
archive is reported before model inference with the exact missing paths.

GOAG's official input contract is a metric object surface with normals. Stage 1
uses 2048 complete-mesh `(x, y, z, nx, ny, nz)` samples. For the common Stage 2
comparison, GOAG uses the same partial observation setting as DexDiffuser:
base/side RGB-D views are fused at 8192 points, points at world `z <= 2 mm` are
removed, and the remaining visible cloud is resized to 2048 points. Normals are
estimated from 30-neighbour local PCA on that partial cloud; the complete mesh
is not consulted for Stage 2 policy input.

Stage 2 oversamples GOAG root-pose candidates and rejects palms below
`observed_bottom + 5 mm`. Override this with
`--min-palm-height-above-bottom METERS` only for an explicit accessibility
ablation. The exact local/world partial clouds are saved as
`policy_input_partial_points_{local,world}.{npy,ply}`.

For each selected root pose, GOAG is limited to 20 latent contact proposals by
default (`--max-contact-tries 20`). Exhausting that fixed budget is counted as
a failed grasp, not a process error. Stage 2 dataset evaluation records both
policy failures and genuine process errors in `report.json` and always proceeds
to the next object; `--continue-on-error` remains accepted only for compatibility.

The released networks and 8192-point workspaces are retained, while final joint
optimization uses the project's right-hand URDFs. Shadow's local URDF adds a
forearm and two wrist joints around GOAG's palm-root 22-DOF model; the worker
uses a temporary palm-root view of the same local mesh and exports neutral
WRJ2/WRJ1 values with the exact fixed root transform. Reports record this as
`hand_geometry_adaptation`; it is not an unreported native-hand result.

Stage 1, both released hands and all four datasets:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/goag/evaluate_goag_static_metrics.py" \
  --hand all --goag-data-root data/githubRepo/GOAG_DATA \
  --output-dir outputs/external_policy/goag/static
```

Short diagnostic evaluation:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/goag/evaluate_goag_static_metrics.py" \
  --hand allegro --datasets YCB --objects-per-dataset 1 \
  --max-iterations 5 --goag-data-root data/githubRepo/GOAG_DATA \
  --output-dir outputs/external_policy/goag/smoke
```

Stage 2 planning and execution:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/goag/execute_goag_grasp.py" \
  --hand shadowhand --obj-id 2 --goag-data-root data/githubRepo/GOAG_DATA \
  --output-dir outputs/external_policy/goag/execute_shadow_obj2

PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/goag/execute_goag_grasp.py" \
  --hand allegro --obj-id 2 --goag-data-root data/githubRepo/GOAG_DATA \
  --output-dir outputs/external_policy/goag/execute_allegro_obj2 --execute
```

Stage 1 writes one report per hand under `<output-dir>/<hand>/report.json`.
Stage 2 writes `summary.json`; `task_success` is `null` for planning and a
boolean after `--execute`. Results use the explicitly reported local-hand
geometry adaptation described above.

Run Stage 2 over the four Section 6.2 datasets for one hand:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  "code/external policy/goag/evaluate_goag_grasp_datasets.py" \
  --hand allegro --datasets ContactDB YCB EGAD DexGraspNet \
  --output-dir outputs/external_policy/goag/stage2_allegro
```

Use `--max-objects-per-dataset 1 --dry-run` for discovery only and
`--skip-existing` to resume. Arguments after `--` are forwarded to every
single-object execution, for example `-- --max-iterations 50 --lift-steps 60`.

### Additional DexGraspNet 2.0 conventions

The official checkpoint pose is rooted at its simplified-URDF
`hand_base_link`. The adapter converts that pose through RoboDex's fixed
`base -> palm_lower` transform before static export or Stage 2 execution.

DexGraspNet2 is trained on 40,000-point, single-view depth clouds in camera
coordinates, with object segmentation and an image-derived edge mask. Stage 1
therefore defaults to a partial visible-surface observation using the RoboDex
head-camera preset (`eye=[-0.5,-0.15,0.6]`, `target=[-0.15,-0.15,0.10]`). Use
`--observation complete` only as an explicit ablation; it is not the official
input contract. Base and side RoboDex camera views are fused in the base-camera
frame before inference. The side view uses RoboDex's preset
`eye=[0.30,-0.30,0.40]`, `target=[0,0,0]`. The first ten static exports also save
`policy_input_camera.ply` so the exact fused observation can be inspected.

Stage 2 uses the YCB asset loaded by RoboDex/ManiSkill so that the rendered
object, camera point cloud, and execution mesh are identical. The optional
`--ycb-root` override is only for legacy/local mesh testing and is not needed
for the normal execution command.
