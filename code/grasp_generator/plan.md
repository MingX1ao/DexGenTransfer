# Grasp Generator Development Plan

Status date: 2026-07-03.

## Goal

Build a data-driven dexterous grasp generator centered on the selected gripper
candidate frame, with MANO as the shared canonical hand representation.

The generator should provide a plausible coarse dexterous grasp from local
partial object geometry. Hand-specific control should be layered after this
canonical MANO stage, either as a learned embodiment residual or as local
optimization driven by contact intent. The core generator should not be coupled
to Shadow Hand, Sharpa Wave, or any other single robot hand.

## Current Mainline

The current pipeline is:

```text
partial object point cloud in selected gripper frame
  -> MANO-centered grasp generator
  -> MANO wrist translation + MANO pose
  -> MANO-to-robot retargeting
  -> downstream rollout or local refinement
```

The active supervised backbone predicts a 51D target:

```text
grasp_pose(6) + hand_pose(45)
```

where `grasp_pose = wrist_translation(3) + mano_orient(3)` in the gripper
frame. The 45D MANO `hand_pose` uses the fixed SMPL-X MANO joint block order
documented in `README.md`: `index, middle, pinky, ring, thumb`.

The Sharpa Wave retargeting path now runs through semantic landmark fitting.
Zero-step retargeting is useful only as a seed-mapping diagnostic; normal
visualization and downstream use should keep landmark fitting enabled.

## Module Boundary

`code/grasp_generator` owns:

- MANO-centered model definitions and training losses.
- Packed MANO dataset loading and target normalization.
- MANO prediction export and debug visualization.
- MANO-to-robot retargeting libraries and hand-specific retargeting specs.
- Future embodiment heads or generator-conditioned refinement modules that are
  directly tied to the MANO backbone.

`code/contact_adapter` should continue to own simulator integration, policy
execution, rollout collection, success evaluation, and runtime task plumbing.
The generator should be called from `contact_adapter` after its inference API
is stable.

`code/offline_baseline` remains the reference implementation for
gradient-based grasp refinement. Any contact-map refinement path in this module
should reuse its validated ideas and interfaces where practical, but avoid
copying unrelated baseline assumptions into the generator.

## Completed Work

1. Built the DexGraspNet partial-view data path. Samples store hidden-surface
   removed object points in object and gripper frames, gripper/wrist transforms,
   Shadow Hand joints, and metadata for paired MANO supervision.
2. Built the historical Shadow Hand to MANO supervision pipeline. Final MANO
   targets are produced by semantic palm/finger/tip landmark fitting; static
   force-closure remains diagnostic only.
3. Packed the paired partial/full/MANO supervision into the current v3 memmap
   dataset used by the backbone trainer.
4. Implemented the first MANO-centered backbone: shared PointNet++ full/partial
   cloud encoder, CVAE prior/posterior encoders, and diffusion-style decoder
   for gripper-frame MANO wrist translation and pose.
5. Implemented multi-GPU training support with `torchrun`, DDP, bf16 AMP, EMA
   validation/checkpointing, synchronized validation metrics, and packed
   dataset loading.
6. Ran full packed training sweeps. The latest complete local run is
   `outputs/grasp_generator/train_grasp_generator_packed/20260701_151722`,
   with best epoch 99 by `val_prior_selection_score`.
7. Added prediction debug export for object points, GT MANO, prior MANO,
   posterior MANO, and optional robot-hand retargeting.
8. Validated the MANO 45D hand-pose order empirically and documented it in
   `README.md` as a fixed contract for all hand mappings.
9. Brought up MANO prior retargeting to the Sharpa Wave right hand. The first
   failure mode was caused by inspecting zero-step seed retargeting; semantic
   landmark fitting aligns thumb/index/middle/ring/pinky landmarks correctly.

## Current Implementation Notes

The model is still a MANO backbone, not a complete robot-hand controller. The
prior sample gives a coarse grasp in MANO space. Retargeting converts that
coarse pose into a robot hand pose, but it does not yet guarantee task success,
stable contacts, or physically refined closure.

The Sharpa path currently uses:

- deterministic MANO hand-pose to Sharpa joint seed mapping;
- a hand-specific global orientation seed for gripper-frame visualization;
- semantic landmark fitting over the Sharpa URDF landmarks;
- PLY export for visual inspection.

The retargeted Sharpa pose should be treated as an initialization for downstream
control or refinement, not as a final optimized grasp.

## Next Decision

There are two plausible next-stage paths. They answer different questions and
can share the same MANO prior.

### Option 1: MLP Residual Head + RL Rollout

Train or initialize a hand-specific head that predicts a residual over the
library-retargeted robot pose, then evaluate and improve it in simulator
rollouts.

Proposed flow:

```text
partial points
  -> MANO prior latent and MANO pose
  -> deterministic MANO-to-Sharpa retargeting
  -> MLP residual head
  -> Sharpa wrist/joint command
  -> RL rollout and downstream task reward
```

Main work:

1. Define the Sharpa command target precisely: wrist residual frame, joint
   residual convention, joint limits, and whether residuals are absolute,
   additive, or normalized.
2. Add a small embodiment residual model that consumes MANO pose, prior latent,
   partial-cloud condition feature, and retargeted Sharpa seed.
3. Build an inference wrapper that returns both the deterministic seed and the
   residual-adjusted robot command.
4. Integrate the wrapper into `contact_adapter` staged rollout code.
5. Use simulator success signals to decide whether the residual head should be
   supervised from data first, optimized by RL, or trained with a hybrid loss.

Advantages:

- Directly targets downstream success.
- Keeps runtime fast after training.
- Provides a clean embodiment-specific module without changing the MANO
  backbone.

Risks:

- Requires a stable simulator rollout loop and reward definition.
- May overfit to one hand or one task if the residual head is trained only from
  sparse rollout success.
- The residual target is underconstrained unless contact/task metrics are
  designed carefully.

### Option 2: Contact Map + Gradient-Based Refinement

Use the MANO prior latent and partial point cloud to generate contact intent,
then refine the retargeted robot pose with optimization similar to
`code/offline_baseline`.

Proposed flow:

```text
partial points
  -> MANO prior latent and MANO pose
  -> contact-map generator conditioned on prior latent
  -> deterministic MANO-to-Sharpa retargeting
  -> gradient-based wrist/joint refinement
  -> refined Sharpa command
```

Main work:

1. Define the contact-map target in the selected gripper frame: point-wise
   contact probability, contact region labels, or weighted target points.
2. Condition the contact generator on the MANO prior latent and partial-cloud
   features so contact intent is consistent with the generated hand pose.
3. Port the useful refinement terms from `offline_baseline`: object SDF or
   point-distance contact attraction, penetration avoidance, joint-limit
   penalties, pose regularization to the retargeted seed, and optional
   force-closure diagnostics.
4. Implement Sharpa-specific differentiable hand landmarks or mesh/contact
   proxies that are cheap enough for iterative optimization.
5. Export before/after debug PLYs and per-term metrics so optimization failures
   are inspectable.

Advantages:

- More interpretable than sparse RL: contact targets, penetration, and pose
  regularization can be inspected directly.
- Can improve fine alignment without retraining the MANO backbone.
- Naturally uses the existing dense-contact and offline-baseline work.

Risks:

- Runtime is slower and sensitive to loss weights.
- Contact-map errors can pull the hand away from a plausible MANO prior.
- Requires reliable object geometry or SDF access in the same frame as the
  selected gripper candidate.

## Recommended Near-Term Sequence

1. Keep the MANO backbone frozen and treat its prior output as the canonical
   coarse initializer.
2. Add a small diagnostic script that compares MANO landmarks and Sharpa
   landmarks before and after retarget fitting, reporting per-finger errors.
   This should prevent future hand-mapping regressions.
3. Decide the immediate downstream objective:
   - choose Option 1 if the priority is closed-loop task success in simulation;
   - choose Option 2 if the priority is interpretable contact-consistent grasp
     refinement before RL.
4. If choosing Option 1, define the Sharpa residual target and rollout API
   first, then add the MLP residual head.
5. If choosing Option 2, define the contact target and optimization variables
   first, then build a minimal single-sample optimizer before adding a learned
   contact generator.

## Open Questions

- Should the first downstream objective optimize for stable lift, local contact
  quality, or exact imitation of MANO/retargeted pose?
- Which frame should own robot wrist residuals during rollout: gripper frame,
  object frame, or robot hand TCP frame?
- Should Sharpa residuals modify only finger joints first, or both wrist and
  finger joints?
- For contact refinement, should contact targets live on object points, hand
  links, MANO landmarks, or robot-hand surface samples?
- How much latency is acceptable at runtime if contact-map optimization is used
  inside `contact_adapter`?
- What should be shared across future hands: MANO prior latent only, contact
  intent, residual-head architecture, or optimization losses?
