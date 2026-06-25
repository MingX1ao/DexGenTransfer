# Grasp Generator Development Plan

Status date: 2026-06-23.

## Goal

Build a data-driven grasp generator centered on the gripper policy frame and a
shared MANO-centered latent grasp representation for dexterous hands.

The generator should replace the current attempt to discover a full dexterous
grasp through contact-map-only gradient optimization. Force-closure or contact
refinement can still be used later, but only as a local refinement after the
model has produced a plausible wrist pose, contact intent, and embodiment
specific hand output.

The core model should not be tightly coupled to Shadow Hand joint dimensions.
MANO is the shared canonical representation for dexterous hand output; Shadow
Hand and later hand types are embodiment heads on top of that representation.
The embodiment heads should support one-shot calibration-style adaptation to
unseen hand types with different finger counts and joint counts.

## Intended Input

- Local partial object point cloud in the selected gripper candidate frame.
- The first training baseline should use only the partial point cloud because
  it is already expressed in the selected gripper frame and carries the local
  geometry/view context.
- Optional future gripper or policy metadata: selected candidate frame,
  approach axis, closing axis, width, score, rank, and policy metadata.
- Optional predicted gripper-contact map from the existing contact prior.

## Intended Output

Shared outputs:

- Wrist or palm SE(3) target/residual relative to the selected gripper frame.
- MANO parameters as the canonical dexterous hand representation.
- Optional confidence or critic score for candidate selection.

Embodiment-specific outputs:

- Shadow Hand joint preshape for the current DexGraspNet supervision path.
- Later Allegro, LEAP, or other hand-specific heads without changing the shared
  encoder/latent/decoder.

## Model Structure

Target architecture:

```text
partial points in the selected gripper frame
  -> encoder
  -> hand-agnostic grasp latent
  -> decoder
  -> heads
```

Current structural direction:

- Use an independently implemented PointNet++ MSG encoder for the partial point
  cloud to extract stable local geometry features.
- Do not use an explicit gripper-context branch in the first baseline. The
  partial cloud is already represented in the selected gripper frame, so adding
  a separate context vector is deferred until there is evidence it improves the
  model.
- Keep the shared latent compact and semantic, with the explicit goal of
  compressing high-dimensional hand/object contact structure into a lower-
  dimensional grasp representation.
- Use a CVAE-style training structure with a shared PointNet++ encoder for
  full and partial object point clouds. During training, the posterior encoder
  uses full object geometry plus the grasp target to infer `q(z | full_obj,
  grasp)`. The posterior fuses full-cloud features and grasp targets with
  FiLM-style conditioning. The decoder uses `z` and the partial-cloud condition
  to predict the grasp target.
- Let the main decoder use a diffusion-style generative form so it can model
  multi-modal grasp distributions. The diffusion target couples gripper-frame
  wrist SE(3) and MANO parameters rather than predicting them from unrelated
  heads. The denoising decoder should follow a Diffusion Policy-like 1D CNN
  U-Net design, with `condition_feature + z` injected as global conditioning.
- Use a hand-specific embodiment head for each target hand type. Each head has
  two internal stages: fixed lookup/kinematic MANO-to-hand retargeting for the
  base hand target, then learned residual prediction for correction and
  calibration.
- Condition the residual prediction stage on the shared latent, MANO parameters,
  and base hand target. Different hand types should use separate head
  parameters rather than a shared hand-conditioned head.
- Keep the backbone frozen during later refinement, and use simulation rollout
  only to train the lightweight residual prediction head or head parameters.
  This makes rollout necessary for the residual stage without destabilizing the
  main representation.

Expected heads:

- `PosteriorEncoder`: predicts the CVAE posterior from shared full-cloud
  features and the paired grasp target.
- `GraspDiffusionDecoder`: predicts gripper-frame wrist/palm SE(3) and MANO
  parameters from sampled latent code and partial-cloud condition features.
- `CriticHead`: predicts confidence or success proxy.
- `HandEmbodimentHead`: hand-specific output head. It first maps MANO parameters
  to a target hand with fixed kinematic or lookup correspondence, then predicts
  an embodiment-specific residual from latent, MANO parameters, and the base
  hand target.
- Zero-shot calibration remains a later option for unseen hand types, while
  rollout/RL refinement is treated as a one-shot adaptation path for a target
  hand-specific residual head.
- Later hand-specific joint/pose heads can be added independently.

## Module Boundary

This folder owns model definitions, target encoding, training losses, inference
wrappers, and grasp-generator-specific metrics.

The existing `code/contact_adapter` package should continue to own rollout
collection, derived VGN datasets, simulator integration, and runtime execution.
The generator can be called from `contact_adapter` once its inference interface
is stable.

Concrete usage examples and CLI commands belong in `README.md`; this plan
should track design intent, implementation state, and near-term work.

## Near-Term Tasks

Completed:

1. Built and audited the DexGraspNet partial-view data path. The current
   dataset stores hidden-surface-removed partial points in object and gripper
   frames, gripper/wrist transforms, Shadow Hand joints, and debug PLY exports.
   Parallel generation and deterministic manifest merging are implemented.
2. Built the Shadow Hand -> MANO retargeting path. The final MANO targets are
   fitted with semantic palm/finger/tip landmarks; mesh-overlap and
   force-closure-refined pose fields are intentionally excluded from the dataset
   contract. Static force-closure remains a diagnostic only.
3. Completed the MANO retargeted dataset generation sweep and representative
   visual audit. The accepted MANO dataset is the first canonical supervision
   source for the MANO-centered generator.
4. Added MANO debug and validation utilities, including batch PLY exports and a
   MuJoCo diagnostic evaluator. MuJoCo remains a debug tool rather than the gate
   for the first supervised dataset.
5. Added the first modular model skeleton: shared PointNet++ encoder for full
   and partial clouds, CVAE posterior encoder, diffusion-style joint grasp
   decoder for wrist SE(3) + MANO parameters, critic head, and hand-specific
   embodiment head with retargeting plus residual prediction.
6. Added the first supervised training support: paired partial-view/MANO
   dataset loader, grouped CVAE/DDPM training losses, and a train script with
   timestep-conditioned diffusion training and EMA validation/checkpointing.

Next:

1. Run a small real-data smoke training job and verify dataloader throughput,
   loss scale, checkpoint writing, and train/validation split behavior.
2. Tighten the first training target schema if needed after smoke training,
   especially wrist-frame convention, full/partial point-cloud pairing, MANO
   pose representation, and whether betas should be fixed, predicted, or
   ignored.
3. Add validation/debug exports for predicted wrist, MANO mesh, and final hand
   target so early training failures can be inspected visually.
4. Add stronger validation/debug exports for predicted wrist, MANO mesh, and
   final hand target once the first real-data smoke run is complete.

## Open Questions

- Which dataset provides the cleanest initial MANO-style supervision for the
  shared canonical representation?
- Should the first model predict a single deterministic grasp or multiple
  candidates with a critic?
- How much of the MANO-to-hand mapping should be fixed kinematically versus
  learned as a residual, especially for unseen hand types?
- What minimal calibration input is sufficient to adapt an embodiment head to
  a new hand type with different finger count and joint count?
- What wrist frame convention should be canonical between dataset training and
  `contact_adapter` runtime execution?
- Which parts of the latent should be shared across hands, and which should stay
  inside embodiment-specific heads?

## Current Implementation

The current data path starts from the strict DexGraspNet partial-view builder.
Each sample stores hidden-surface-removed object points in the selected gripper
frame, object/gripper/wrist transforms, Shadow Hand joints, and metadata needed
for paired MANO supervision. The full-surface builder remains a diagnostic path.

The first offline retargeting stage converts Shadow Hand supervision into MANO
targets. Shadow Hand joint angles are used only as an initialization seed; final
MANO targets are produced by semantic palm/finger/tip landmark fitting. Static
force-closure is retained as diagnostics, while force-closure-refined pose
fields are intentionally omitted from the dataset contract.

The model package now contains the first MANO-centered CVAE generator skeleton:
shared PointNet++ full/partial-cloud encoder, posterior encoder, diffusion-
style joint decoder for wrist SE(3) plus MANO parameters, critic head, and a
hand-specific embodiment head that combines fixed retargeting with learned
residual prediction.

The training package now contains the first supervised baseline support: paired
partial-view/MANO dataset loading, grouped CVAE/DDPM losses, and a training
script with timestep-conditioned diffusion training plus EMA model tracking.

Debug utilities cover partial-view PLY export, MANO sample export, and MuJoCo
diagnostic evaluation. These tools are for audit and failure inspection; they
are not the gate for the first supervised model dataset.
