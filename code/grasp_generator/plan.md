# Grasp Generator Development Plan

Status date: 2026-06-17.

## Goal

Build a data-driven grasp generator centered on the gripper policy frame and a
hand-agnostic latent grasp representation.

The generator should replace the current attempt to discover a full dexterous
grasp through contact-map-only gradient optimization. Force-closure or contact
refinement can still be used later, but only as a local refinement after the
model has produced a plausible wrist pose, contact intent, and embodiment
specific hand output.

The core model should not be tightly coupled to Shadow Hand joint dimensions.
Shadow Hand joints are one replaceable embodiment head, not the shared grasp
representation.

## Intended Input

- Local partial object point cloud in the selected gripper candidate frame.
- Gripper SE(3) context: selected candidate frame, approach axis, closing axis,
  width, score, rank, and policy metadata.
- Optional predicted gripper-contact map from the existing contact prior.

## Intended Output

Shared outputs:

- Wrist or palm SE(3) target/residual relative to the selected gripper frame.
- Object-side contact map or contact intent.
- Optional confidence or critic score for candidate selection.

Embodiment-specific outputs:

- Shadow Hand joint preshape for the current DexGraspNet supervision path.
- Later Allegro, MANO, LEAP, or other hand-specific heads without changing the
  shared encoder/latent/decoder.

## Model Structure

Target architecture:

```text
partial points + gripper SE(3) context
  -> encoder
  -> hand-agnostic grasp latent
  -> decoder
  -> heads
```

Expected heads:

- `WristHead`: predicts gripper-frame wrist/palm SE(3) target or residual.
- `ContactHead`: predicts object-side contact intent.
- `CriticHead`: predicts confidence or success proxy.
- `ShadowJointHead`: predicts Shadow Hand joint preshape.
- Later hand-specific joint/pose heads can be added independently.

## Module Boundary

This folder owns model definitions, target encoding, training losses, inference
wrappers, and grasp-generator-specific metrics.

The existing `code/contact_adapter` package should continue to own rollout
collection, derived VGN datasets, simulator integration, and runtime execution.
The generator can be called from `contact_adapter` once its inference interface
is stable.

Recommended package layout:

```text
grasp_generator/
  models/
    encoder.py
    decoder.py
    heads.py
  targets/
    common.py        # gripper-frame wrist/contact/critic targets
    shadow_hand.py   # Shadow Hand joint target encoding
  datasets/
    dexgraspnet.py
    torch_dataset.py
    view_sampling.py
    shadow_hand_mesh.py
    ply.py
  scripts/
    datasets/
      build_dexgraspnet_partial.py
      build_dexgraspnet_full.py
    debug/
      export_partial_sample_ply.py
  losses.py
  inference.py
```

## Near-Term Tasks

Completed:

1. Added strict DexGraspNet full-surface builder as a diagnostic path.
2. Added strict DexGraspNet partial-view builder as the current main data path.
   It creates synthetic gripper frames from DexGraspNet wrist poses and exports
   `partial_points_object`, `partial_points_gripper`, `object_T_gripper`,
   `gripper_T_wrist`, and `object_T_wrist`.
3. Added optional PLY export for both full and partial dataset builders.
4. Added batch debug export for partial datasets. It writes partial point
   clouds, object/gripper/wrist axes, and full Shadow Hand mesh in both object
   and gripper frames.
5. Implemented full Shadow Hand debug mesh export without depending on
   DexGraspNet `HandModel`, because the current environment lacks `pytorch3d`.
   The debug mesh is generated from the MJCF visual geometry and
   `pytorch_kinematics` FK.
6. Completed partial-view data quality audit for the current DexGraspNet
   builder. The visible point sampling now performs hidden-surface removal
   after front-facing candidate sampling, avoiding occluded internal surfaces
   such as bottle-cap underside points seen from below.
7. Added parallel object-level data generation to the partial-view builder.
   Workers write per-object manifest fragments and merge them deterministically,
   with optional fixed GPU assignment through `--gpu-ids`.

Next:

1. Generate the full DexGraspNet partial-view dataset with the audited
   hidden-surface sampling path and 8-worker parallel builder.
2. Run a final debug export on a representative subset of the full output and
   spot-check object/gripper/wrist frame alignment before training.
3. Decide the canonical synthetic gripper frame convention for DexGraspNet:
   wrist axis choice, gripper origin offset, and axis sign rules.
4. Define the common target schema around gripper-frame wrist/palm SE(3),
   contact intent, confidence, and embodiment metadata.
5. Keep Shadow Hand joint positions in a separate target namespace with explicit
   joint names and hand type.
6. Implement a first deterministic baseline:

   ```text
   partial points + gripper SE(3) context
     -> shared latent
     -> wrist/contact/critic heads
     -> ShadowJointHead
   ```

7. Add evaluation metrics for gripper-frame wrist error, contact consistency,
   collision/proximity proxies, confidence calibration, and hand-head-specific
   joint error.
8. Integrate the trained generator into the Shadow Hand staged rollout path and
   run force-closure refinement only after executing the generated pregrasp.

## Open Questions

- Which dataset provides the cleanest initial human-like Shadow Hand or
  retargetable hand-pose supervision?
- Should the first model predict a single deterministic grasp or multiple
  candidates with a critic?
- Should contact-map prediction remain a shared auxiliary head, or should it be
  consumed only from the existing ContactCVAE prior?
- What wrist frame convention should be canonical between dataset training and
  `contact_adapter` runtime execution?
- How should the synthetic gripper frame be defined for DexGraspNet grasps so it
  transfers cleanly to VGN/AnyGrasp candidate frames?
- Which parts of the latent should be shared across hands, and which should stay
  inside embodiment-specific heads?

## Current Implementation

The first implemented path is a strict DexGraspNet derived dataset builder:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_partial \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_partial_v1 \
  --num-points 2048 \
  --num-workers 8 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --overwrite
```

Each partial-view sample contains visible scaled object surface points in object
and synthetic gripper frames, `object_T_gripper`, `gripper_T_wrist`,
`object_T_wrist`, approach direction, Shadow Hand joint positions, and the
concatenated 31D Shadow Hand pose target.

The current partial-view sampler keeps only hidden-surface-removed front
surfaces from the synthetic gripper view. The builder can run in parallel over
objects with `--num-workers`; `--gpu-ids` binds each worker process to a fixed
`CUDA_VISIBLE_DEVICES` value.

The full-surface builder remains available as a diagnostic path under
`grasp_generator.scripts.datasets.build_dexgraspnet_full`. The partial-view
builder is the current main path.

For frame sanity checks, run:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python \
  -m grasp_generator.scripts.debug.export_partial_sample_ply \
  --dataset-root outputs/grasp_generator/dexgraspnet_partial_v1 \
  --output-dir outputs/grasp_generator/grasp_data_debug \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

Each debug sample contains object-frame and gripper-frame PLY files with partial
points, coordinate axes, and the full Shadow Hand mesh.
