# Grasp Generator Development Plan

Status date: 2026-06-15.

## Goal

Build a data-driven hand grasp generator that predicts a human-like Shadow Hand
pregrasp from the gripper-policy context.

The generator should replace the current attempt to discover a full dexterous
grasp through contact-map-only gradient optimization. Force-closure or contact
refinement can still be used later, but only as a local refinement after the
model has produced a plausible hand pose.

## Intended Input

- Local partial object point cloud in the selected gripper candidate frame.
- Gripper policy state: pose, width, approach axis, closing axis, score, and
  rank/context features.
- Optional predicted gripper-contact map from the existing contact prior.

## Intended Output

- Shadow Hand wrist pose or wrist residual relative to the virtual gripper
  frame.
- Shadow Hand joint preshape.
- Optional object-side contact map.
- Optional confidence or critic score for candidate selection.

## Module Boundary

This folder owns model definitions, target encoding, training losses, inference
wrappers, and grasp-generator-specific metrics.

The existing `code/contact_adapter` package should continue to own rollout
collection, derived VGN datasets, simulator integration, and runtime execution.
The generator can be called from `contact_adapter` once its inference interface
is stable.

## Near-Term Tasks

1. Define the training target schema for wrist pose/residual, Shadow Hand joint
   preshape, contact labels, and success or critic labels.
2. Decide the supervision source: existing human/hand-object datasets first,
   with VGN adapter rollout data used only as auxiliary context if useful.
3. Add a dataset loader that produces local points, gripper context, and hand
   grasp targets with consistent frame conventions.
4. Implement a first deterministic baseline:

   ```text
   points + gripper_state (+ contact_prior)
     -> wrist residual + joint preshape + contact map + confidence
   ```

5. Add evaluation metrics for wrist error, joint error, contact consistency,
   collision/proximity proxies, and candidate confidence calibration.
6. Integrate the trained generator into the Shadow Hand staged rollout path and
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

## Current Implementation

The first implemented path is a strict DexGraspNet derived dataset builder:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/dexgraspnet/bin/python \
  -m grasp_generator.build_dexgraspnet_dataset \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_v0 \
  --num-points 2048 \
  --overwrite
```

Each sample contains sampled scaled object surface points, Shadow Hand wrist
translation, wrist rotation matrix, 6D wrist rotation, 22 joint positions, and
the concatenated 31D hand pose target.
