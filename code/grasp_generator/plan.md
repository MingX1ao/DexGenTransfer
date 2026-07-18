# Grasp Generator Development Plan

Status date: 2026-07-17.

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

## Highest-Priority Next Step: RoboDex Simulation Rollout Dataset

The next mainline milestone is a new simulation-collected dataset that closes
the coordinate-frame and arm-reachability gap between DexGraspNet training and
RoboDex runtime. This work takes priority over adding an embodiment residual
head or further contact refinement.

### Fixed Decisions

1. Treat the RoboDex simulation world as the canonical frame for both training
   targets and runtime inference. Camera frames are observation frames only.
2. Start from raw DexGraspNet object meshes and grasps after the cheap geometric
   workspace/orientation filter. Do not use a GT grasp to define the camera or
   canonicalize the scene.
3. Load each retained object and grasp into a RoboDex environment based on
   `code/anygrasp_sapien/scripts/debug/execute_generator_grasp.py`.
4. Transform the DexGraspNet wrist/hand pose into the fixed RoboDex world and
   solve the Panda arm IK targets needed for execution.
5. Record observations from both `base_camera` and `side_camera`.
6. Store three point-cloud variants for controlled ablation:
   `base`, `side`, and `fused(base, side)`.
7. Store all point clouds and grasp targets in the RoboDex world frame. MANO
   local `hand_pose` remains a local articulation representation and is not
   rotated with the world frame.

### Rollout Flow

```text
raw DexGraspNet object + grasp
  -> cheap world-frame wrist/orientation/workspace filter
  -> place object independently in fixed RoboDex world
  -> transform grasp wrist and hand pose into RoboDex world
  -> solve Panda pregrasp, grasp, and lift IK targets
  -> reject rollout if required IK targets are invalid
  -> execute staged pregrasp -> approach -> close -> lift trajectory
  -> capture synchronized base_camera and side_camera RGB-D
  -> reconstruct base, side, and fused point clouds
  -> transform all clouds to RoboDex world coordinates
  -> save trajectory, observations, grasp target, and outcome metadata
```

The rollout generator must place the object and cameras independently of the
selected grasp. A grasp may be selected or rejected after object placement,
but it must not rotate the object or camera into a grasp-conditioned canonical
view. This avoids the target-conditioned scene bias in the current packed v7
dataset.

### IK and Trajectory Contract

The first dataset version should use the same Panda+Sharpa kinematic chain and
joint conventions as runtime. At minimum, solve and record:

- `pregrasp`: wrist backed away from the object along the approach direction;
- `grasp`: final DexGraspNet-derived wrist target;
- `lift`: grasp wrist translated upward in the RoboDex world;
- the seed and solved seven-joint Panda qpos for every phase;
- position and rotation residuals, joint-limit margins, solver iterations, and
  a structured failure reason for every rejected IK target.

Finger self-collision and MANO plausibility are separate from Panda arm IK.
They should be recorded or filtered independently and must not be reported as
arm IK failures.

The initial rollout version does not require a general motion planner. A
continuous staged joint interpolation is sufficient if all three IK targets
are valid and the resulting rollout is recorded. Later versions can add path
collision checks or planning without changing the observation schema.

### Observation and Point-Cloud Contract

For each synchronized observation, record raw RGB-D and calibration for:

- `base_camera`;
- `side_camera`.

Derive and store these world-frame point sets using the same depth limits,
valid-pixel rules, and sampling policy:

- `points_base_world`: base camera only;
- `points_side_world`: side camera only;
- `points_fused_world`: base and side clouds transformed to world, concatenated,
  deduplicated/downsampled, and sampled to the configured fixed point count.

Also retain each camera's intrinsics, OpenCV extrinsics, `world_T_camera`, valid
point counts before sampling, selected source indices, and source-camera labels
for fused points. These fields are required to distinguish view coverage from
model effects during ablation.

The primary model contract should use world-frame points and world-frame wrist
translation/global orientation. If object-center translation normalization is
retained, the world-frame object center or robot-relative center must be stored
as an explicit conditioning input; it must not silently remove absolute
workspace location.

### Proposed Per-Rollout Outputs

The first implementation should save one manifest row plus array/video assets
containing at least:

- object code, raw grasp index, object scale, and `world_T_object`;
- Shadow/DexGraspNet wrist pose and MANO target in the RoboDex world frame;
- hand joint values and semantic joint order;
- pregrasp, grasp, and lift target transforms and Panda qpos;
- structured IK diagnostics and rollout rejection/success status;
- synchronized base/side RGB, depth, intrinsics, and extrinsics;
- base, side, and fused world-frame point clouds;
- object segmentation/contact targets aligned separately to each cloud variant;
- phase records, object height trace, close/lift grasp status, and optional
  rollout videos for debugging.

Large arrays should use packed/memmap or chunked storage. JSONL should contain
indices, paths, transforms, counts, status, and diagnostics rather than dense
point data.

### Required Ablations

Train and evaluate the same generator configuration with only the point-cloud
source changed:

1. base camera only;
2. side camera only;
3. fused base + side cameras.

All three variants must share rollout rows, targets, train/validation object
splits, normalization, point counts, and random seeds. This is a paired
ablation; generating separate scene populations for each view would confound
camera coverage with grasp difficulty.

### Rollout Bring-Up Sequence

1. Implement a single-object, single-grasp debug rollout with detailed IK
   diagnostics and world-frame PLY exports.
2. Verify numerically and visually that raw DexGraspNet object, Shadow hand,
   Panda end effector, MANO target, and both camera clouds agree in one world
   frame.
3. Record synchronized base/side RGB-D and reproduce the fused cloud offline.
4. Run a small filtered smoke set and report acceptance rates by geometric
   filtering, pregrasp IK, grasp IK, lift IK, execution termination, and lift
   success.
5. Freeze the rollout schema only after the smoke set passes frame and index
   audits.
6. Scale collection with parallel simulator workers and packed output shards.
7. Build the paired base/side/fused training datasets and run the three-view
   ablation.

### Non-Goals for the First Rollout Version

- exhaustive motion planning for every grasp;
- full arm/hand/environment collision certification;
- online RL training during collection;
- using simulator ground-truth object pose to alter the learned inference
  input beyond labels, audits, and world-frame transforms;
- reintroducing a grasp-conditioned camera or object canonicalization.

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

1. Implement and audit the RoboDex simulation rollout dataset described above.
2. Collect a smoke dataset with paired base, side, and fused world-frame point
   clouds and structured IK rejection diagnostics.
3. Scale rollout collection only after frame, joint-order, and point-index
   audits pass.
4. Retrain the MANO generator on the rollout-aligned world-frame contract and
   run the paired three-view ablation.
5. Keep the current MANO backbone and v7 results as baselines, not as the final
   runtime data contract.
6. Revisit Option 1 versus Option 2 after the rollout-trained generator is
   evaluated. Residual/RL and contact refinement should operate on a model
   whose observation and reachability distribution already matches runtime.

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
