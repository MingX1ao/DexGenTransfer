# Grasp Generator Development Plan

Status date: 2026-06-15.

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
  losses.py
  inference.py
```

## Near-Term Tasks

1. Define the common target schema around gripper-frame wrist/palm SE(3),
   contact intent, confidence, and embodiment metadata.
2. Keep Shadow Hand joint positions in a separate target namespace with explicit
   joint names and hand type.
3. Convert DexGraspNet samples from full-mesh input to synthetic partial-view
   samples by choosing an approach/view direction and rendering or sampling only
   the visible object surface.
4. Define a synthetic virtual gripper frame for DexGraspNet samples so the
   training target is `gripper_T_wrist` instead of only `object_T_wrist`.
5. Implement a first deterministic baseline:

   ```text
   partial points + gripper SE(3) context
     -> shared latent
     -> wrist/contact/critic heads
     -> ShadowJointHead
   ```

6. Add evaluation metrics for gripper-frame wrist error, contact consistency,
   collision/proximity proxies, confidence calibration, and hand-head-specific
   joint error.
7. Integrate the trained generator into the Shadow Hand staged rollout path and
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
  --overwrite
```

Each partial-view sample contains visible scaled object surface points in object
and synthetic gripper frames, `object_T_gripper`, `gripper_T_wrist`,
`object_T_wrist`, approach direction, Shadow Hand joint positions, and the
concatenated 31D Shadow Hand pose target.

The full-surface builder remains available as a diagnostic path under
`grasp_generator.scripts.datasets.build_dexgraspnet_full`. The partial-view
builder is the current main path.
