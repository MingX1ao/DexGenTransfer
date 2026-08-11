# Grasp Generator RL Post-Training Plan

## 1. Goal

Improve the physical grasp-and-lift success of the pretrained grasp generator
with bounded robot-space residual control in RoboDex/ManiSkill.

The supervised generator predicts a normalized 51D MANO grasp from a partial
scene point cloud. That grasp is retargeted to the configured robot hand. RL
does not initially modify the MANO prediction or learn low-level arm control;
it corrects the retargeted robot palm pose and hand joint targets using the
physical simulator outcome.

The implemented baseline is:

```text
RoboDex RGB-D
  -> fused world-frame point cloud
  -> frozen segmentation and grasp generator
  -> normalized 51D MANO grasp
  -> MANO-to-robot retargeting
  -> bounded robot palm/joint residual
  -> free-hand close, settle, and 0.10 m root lift
  -> terminal grasp/lift reward
```

The next observation experiment adds an object-centered contact-error
representation before physical execution:

```text
generator and contact head
  -> desired object contact map
retargeted robot candidate and object geometry
  -> robot/object contact map without moving the simulated hand
desired map - robot map
  -> contact-error observation fused with robot state
  -> residual correction
  -> penetration validation
  -> physical execution only after the candidate is valid
```

The first contact experiment remains a one-decision ablation. Iterative
geometric correction and partial-close physical feedback are later stages.

## 2. Scope and Constraints

### In Scope

- `AnyGraspDexGraspNetPick-v1` with the hand-only
  `anygrasp_sharpa_hand_free` Sharpa asset.
- Fused base-camera and side-camera point clouds.
- Frozen segmentation, grasp generator, and contact-map head for the first RL
  experiments.
- Residual corrections to robot palm translation, palm rotation, and hand
  joint targets after MANO-to-robot retargeting.
- A contact-error observation defined on the same object query points as the
  contact-head output.
- Pre-execution inner/outer contact and penetration diagnostics. Penetration
  contributes a bounded reward penalty but does not reject the single residual
  physical attempt.
- One-step residual PPO first, followed by iterative geometric correction and
  approximate physical closed-loop control only after the ablations justify it.
- Reproducible object splits, seeds, checkpoints, metrics, and evaluation.

### Out of Scope for the Current Baseline

- The existing optimization-based `ContactRefiner`; the contact head supplies
  an observation target rather than a fixed post-processing optimizer.
- Mechanical-arm IK, reachability, approach planning, or low-level arm control.
- Joint training of segmentation and generation.
- Real-robot deployment and sim-to-real adaptation.
- Pick-and-place optimization beyond stable grasp and lift.
- Backbone or diffusion fine-tuning before residual control improves held-out
  physical success.

The contact-map experiment deliberately starts with one scalar difference map.
It does not initially add per-link maps, contact normals, impulses, or other
contact channels. Palm pose and joint state remain available separately because
a scalar object contact map does not uniquely determine the robot configuration.

## 3. Fixed Contracts

### 3.1 Generator and Retargeting

`GraspGeneratorModel` predicts:

- wrist translation: 3 values;
- MANO global axis-angle orientation: 3 values;
- MANO hand pose: 45 values.

The generator checkpoint owns the target normalization. The runtime performs
segmentation, deterministic generation with `sample_latent=False`, target
denormalization, MANO mesh generation, and MANO-to-robot retargeting. The
segmentation and complete generator remain frozen during residual-only PPO.

A contact checkpoint must be trained from the exact generator checkpoint and
weights selection used by RL. Its point source, point normalization, feature
dimensions, and checkpoint hashes are part of the RL contract.

### 3.2 Robot Residual Action

For a robot hand with `J` controlled joints, the action is a bounded `(6 + J)`
vector in `Box(-1, 1)`:

```text
3 palm translation residuals
3 palm axis-angle rotation residuals
J robot joint-position residuals
```

- Translation and joints are additive.
- Palm rotation is composed in SO(3), not added as Euler angles.
- Joint residuals are scaled by joint ranges and clamped to robot limits.
- Joint names and ordering come from retargeting and are checkpointed.
- Zero residual must reproduce the retargeted robot target within numerical
  tolerance.

The initial physical limits remain approximately 2-3 cm translation per axis,
10-15 degrees rotation, and conservative hand-specific joint corrections.

### 3.3 Free-Hand Execution

The canonical executor uses no arm or IK:

1. place the hand root at the corrected generated pose with preshaped fingers;
2. validate placement displacement;
3. dynamically close to the corrected target;
4. settle;
5. move the kinematic root upward by 0.10 m while holding that target.

There is no fixed post-close contraction. A lift succeeds only when the object
is still grasped after the complete lift and its final height increased by at
least 0.025 m. The commanded hand motion and object success threshold are
separate configuration fields.

`physx_cpu` is the stable simulator backend on the current host. Rendering,
segmentation, generation, and policy inference remain on rank-local GPUs.

## 4. Observation Designs

### 4.1 Current Baseline Observation

The implemented actor observation is a flat 726D float vector:

```text
condition feature                         384
prior mean                               128
prior log variance                       128
normalized MANO grasp                     51
robot root translation                     3
robot root axis-angle orientation           3
normalized Sharpa joints                  22
object bounding-box center                 3
object bounding-box extent                 3
segmentation selected-point fraction       1
                                           ---
                                           726
```

Robot/object positions are divided by 0.5 m, root orientation is divided by
pi, and robot joints are mapped to `[-1, 1]`. PPO applies a checkpointed running
mean/variance normalization and clips normalized values to `[-10, 10]`.

The actor does not receive object identity, ground-truth object pose, simulator
contacts, reward, or failure labels.

### 4.2 Contact-Error Observation

The contact head predicts a desired scalar heatmap on object query points:

```text
C_desired[i] = predicted desired contact score at object point i
```

Given the retargeted robot palm pose `T` and joint state `q`, forward kinematics
and hand geometry produce a robot/object map on the same ordered query points:

```text
C_robot(T, q)[i] = contact score induced by the current robot candidate
```

This computation is virtual: the simulated hand and object do not move. The
first contact feature is only their difference:

```text
C_error(T, q) = C_desired - C_robot(T, q)
```

`C_desired` and `C_robot` must use the same query points, coordinate contract,
score range, and distance-to-contact convention. Point order must never be
treated as a stable semantic ordering by an MLP.

The proposed encoder consumes object-centered point coordinates paired with the
scalar error:

```text
PointEncoder([point_xyz - object_center, C_error])
  -> fixed-size contact-error embedding
```

It is fused with a hand-state encoder containing at least:

- robot palm pose relative to the object;
- normalized robot joint positions;
- object bounding-box extent;
- any compact state needed to map the embedding to robot-space residuals.

The first implementation should not assume that contact error replaces all hand
state. The scalar map is deliberately simple and is many-to-one with respect to
robot posture.

### 4.3 Observation Ablations

Use identical object/seed sequences and PPO settings for:

1. **A: Current baseline** - the existing 726D observation.
2. **B: Augmented** - current observation plus the contact-error embedding.
3. **C: Contact-centric** - contact-error embedding plus compact robot/object
   state, without generator latent features or normalized MANO output.

The primary question is whether contact error improves physical success and
sample efficiency. Only after B improves A should C be used to test whether the
contact representation can replace the high-dimensional generator features.

## 5. Pre-Execution Geometric Correction

### 5.1 Virtual State Zero

After generation and retargeting, `(T0, q0)` defines a virtual robot candidate.
Before moving the simulated hand:

1. compute `C_desired` from the frozen contact head;
2. compute `C_robot(T0, q0)` from robot hand and object geometry;
3. compute `C_error(T0, q0)`;
4. compute geometric penetration diagnostics;
5. build the policy observation.

The contact observation remains only the scalar map difference. Penetration is
a separate validity condition rather than an expanded contact representation.

### 5.2 Penetration Handling

Execution proceeds for every finite, contract-valid residual candidate. The
virtual penetration estimate is retained as a diagnostic and evaluation metric
and contributes a bounded reward penalty. It does not gate the physical attempt
in this baseline.

For the first one-step experiment:

```text
(T0, q0)
  -> virtual contact-error observation
  -> one residual action
  -> corrected candidate (T1, q1)
  -> recompute penetration and contact error
  -> execute the canonical physical attempt
```

Initial and corrected penetration depth/count diagnostics and the exact geometry
source are checkpointed. They do not define execution thresholds; every finite,
contract-valid candidate remains an attributable physical attempt.

### 5.3 Iterative Geometric Correction

After the single-action ablations, allow a small fixed maximum number `K` of
virtual correction steps:

```text
s_k = contact error and robot state at (T_k, q_k)
a_k = bounded residual
(T_{k+1}, q_{k+1}) = apply(a_k)
recompute contact error and penetration
stop when valid or when K is exhausted
```

No simulator state advances during this loop. The final physical grasp-and-lift
outcome remains the principal reward. Step count and residual magnitude should
be penalized so the policy does not make unnecessary oscillating corrections.

This stage is a learned geometric refiner supervised by downstream physical
success; it is distinct from reintroducing the fixed optimization-based
`ContactRefiner`.

## 6. Later Approximate Closed-Loop Control

Only after contact-error ablations and virtual correction improve the held-out
success rate should execution expose another policy decision:

```text
validated virtual candidate
  -> move to preshape
  -> partial finger close
  -> observe current robot/object contact map
  -> recompute contact error against C_desired
  -> one bounded palm/joint correction
  -> complete close, settle, and lift
```

At this stage the observed robot contact map is computed from the current
physical hand/object state, but it uses the same scalar map and query-point
contract as the pre-execution representation. This creates approximate
closed-loop control without immediately introducing a low-level controller.

The environment horizon, reward attribution, termination taxonomy, checkpoint
schema, and PPO rollout logic must be versioned when this second decision is
introduced. Physical object displacement before the second action must be part
of the observation and diagnostics.

## 7. Reward and Failures

The implemented terminal reward is decomposed as:

```text
successful lift           0 or +2.00
valid inner contact       0..+0.25
inner surface coverage    0..+0.35
thumb-opponent closure    0..+0.20
undesired contact         -0.40..0
penetration               -0.30..0
```

Inner contact requires distance and hand/object normal agreement on the
semantic fingertip, distal, middle, and proximal patches. Undesired contact
includes the remaining finger surfaces and every other collision link. A
failed attempt can receive at most `0.80`; a successful attempt receives at
least `1.30` even when both bounded penalties saturate.

Success rate, not shaped return, is the primary metric. The failure taxonomy
must distinguish at least:

- `success`;
- pre-policy invalid generator/retarget candidate;
- corrected candidate still penetrating;
- `initial_collision`;
- placement, close, or lift termination;
- `lost_after_close`;
- `lost_during_lift`;
- `insufficient_lift`;
- retarget failure, invalid action, and execution exception.

Expected physical failures return structured outcomes. Contract violations fail
fast in development and are counted explicitly in long-running jobs.

## 8. Current Status (2026-08-05)

### Completed Foundation

- Hand-specific 28D Sharpa residual transformation, zero-residual equivalence,
  observation packing, reward decomposition, and one-step Gymnasium contract.
- Hand-only execution with direct generated-root placement, dynamic close,
  settle, and root lift; arm IK and fixed post-close contraction are absent.
- Frozen residual actor-critic, tanh-squashed Gaussian policy, PPO, observation
  normalization, strict checkpoint contracts, deterministic evaluation, and
  resumable torchrun rollout collection.
- Fixed 32/8/8 train/validation/test object lists, resumable baseline reporting,
  debug rendering, and structured physical/process failures.
- Real single-, two-, and eight-process SAPIEN/PPO smoke coverage, including
  checkpoint resume. CPU PhysX is the stable backend on this host.
- Focused CPU tests, compile checks, and dry-run coverage for training,
  evaluation, and PPO hyperparameter search.
- Contact-centric RL observation packing now uses object-centered query points
  paired with scalar desired-minus-robot contact error, plus relative palm pose,
  normalized robot joints, and object extent. A shared point encoder with max
  pooling is fused with the compact hand state.
- The control path evaluates virtual state zero, applies one bounded residual
  without penetration-based rejection, then performs the canonical open-loop
  physical close, settle, and lift.

Historical full-arm artifacts are provenance only and are incompatible with the
free-hand execution contract.

### Latest Measured Results

The free-hand zero-residual test baseline contains 8 objects and seeds 0, 1, 2:

```text
attempts                         24
lift successes                    0
grasping after close              9  (37.5%)
initial collision                 6
insufficient lift                 9
lost after close                  9
process failures                  0
```

The short single-process PPO experiment used 10 updates and 80 episodes for its
current checkpoint. It produced one sampled rollout success, but every update
stopped after one PPO epoch because KL exceeded the 0.02 target; clip fraction
was also high. This validates the training path, not policy improvement.

A resumable PPO grid-search driver now evaluates short global-batch-64 trials
and ranks learning rate, clip coefficient, and target-KL configurations. A
stable configuration and deterministic held-out evaluation are still required.

### Remaining Gaps

- Train and validation zero-residual baselines are incomplete.
- No deterministic trained-policy result yet demonstrates improvement over zero
  or random residuals.
- The matching new contact-head checkpoint is not yet available.
- Semantic inner/outer contact shaping and virtual penetration penalties are
  implemented, but have not yet been calibrated on zero-residual SAPIEN
  rollouts or run as reward ablations.
- Generator inference and physical execution are not fully batched/vectorized.
- Backbone and diffusion fine-tuning have not started.

## 9. Development Phases

### Phase 0: Stabilize the Existing PPO Baseline

1. Complete free-hand zero-residual train/validation/test baselines.
2. Run global-batch-64 PPO stability searches.
3. Require controlled KL, clip fraction, update epochs, and action magnitudes.
4. Evaluate deterministic policy means against zero and random residuals.

Do not attribute improvement to RL from sampled training rollouts alone.

### Phase 1: Contact-Error Observation Ablation

1. Train a contact head matched to the current generator checkpoint and runtime
   point contract.
2. Expose aligned object query points and `C_desired` from runtime inference.
3. Compute virtual `C_robot(T, q)` and `C_error` without moving the simulator.
4. Add the point encoder and hand-state fusion with versioned observation fields.
5. Add pre-execution penetration diagnostics without gating execution.
6. Run observation variants A, B, and C with fixed PPO settings and seeds.

Proceed only if the contact variants improve deterministic validation success or
show a clear sample-efficiency gain without increasing invalid placements.

### Phase 2: Iterative Virtual Correction

1. Generalize the one-step environment to at most `K` geometry-only actions.
2. Recompute contact error and penetration after every residual.
3. Stop when the candidate is valid or the correction budget is exhausted.
4. Execute exactly one canonical physical attempt from the committed candidate.
5. Compare one-step and iterative policies at equal simulator-attempt budgets.

### Phase 3: Approximate Physical Closed Loop

1. Split execution at partial close.
2. Recompute the observed robot/object contact map from physical state.
3. Allow one additional bounded correction before final close and lift.
4. Attribute pre- and post-contact actions separately in logs and checkpoints.

### Phase 4: Batched Execution and Throughput

- Batch segmentation and generator/contact inference.
- Implement a masked ManiSkill phase state machine so failures are isolated by
  environment index.
- Batch virtual contact and penetration computation where possible.
- Profile inference, retargeting, virtual correction, and physical simulation
  separately.
- Report throughput and memory use for 1, 8, 32, and the largest feasible batch.

### Phase 5: Optional Backbone or Diffusion Fine-Tuning

Only after residual control improves held-out success:

1. unfreeze point/prior encoders with a smaller learning rate and source-policy
   anchors;
2. compare frozen and partially tuned policies across multiple training seeds;
3. consider DPPO on the final denoising steps only if residual correction leaves
   a measured performance gap.

Supervised checkpoints remain immutable. Fine-tuned state is stored only in RL
checkpoints.

## 10. Evaluation Protocol

Use the fixed files:

```text
configs/grasp_generator_rl/train_objects.txt
configs/grasp_generator_rl/val_objects.txt
configs/grasp_generator_rl/test_objects.txt
```

No validation or test object may be sampled during training. Reports include
object-list hashes, generator/segmentation/contact checkpoint hashes, seeds, git
commit, observation version, geometry/penetration configuration, and executor
contract.

Primary metric:

- grasp retained after the canonical lift with object height increase at least
  0.025 m.

Secondary metrics:

- grasp-after-close rate;
- final and maximum object-height delta;
- initial and post-correction penetration diagnostics;
- physical initial-placement collision rate and displacement;
- contact-error statistics before and after residual correction;
- residual magnitude by palm translation, rotation, and joints;
- failure distribution, retarget error, throughput, KL, clip fraction, entropy,
  and completed PPO epochs.

Every learned policy is compared with zero residual and random residual on the
same object/seed sequence. The main claim requires held-out improvement across
at least three policy training seeds; training return is insufficient.

## 11. Checkpoint Contract

Each checkpoint records:

- schema and observation version;
- source generator, segmentation, and optional contact checkpoint identities;
- actor, critic, optimizer, normalizer, and any fine-tuned states;
- action limits, joint names/order/limits, and residual transform version;
- point-query, contact-map, contact-difference, and point-encoder contracts;
- penetration geometry source and diagnostic definition;
- reward, hand, robot UID, controller, and executor settings;
- object split, step/update count, distributed world size, RNG states, and git
  commit.

Loading rejects incompatible model identities, feature dimensions, point
contracts, hand types, joint ordering, action transforms, or execution phases.

## 12. Testing and Stop Conditions

CPU/model tests cover action transforms, contact-map alignment and subtraction,
point permutation behavior, observation packing, penetration classification,
reward/failure taxonomy, policy distributions, PPO updates, and checkpoint
compatibility.

GPU integration tests cover deterministic reset, virtual state-zero computation,
one corrected physical execution, repeated resets, multi-process rollout/resume,
and representative video export.

Stop conditions:

- Do not train if zero residual differs from direct retargeted execution.
- Do not use approximate penetration diagnostics as an execution gate until
  their false-positive rate has been validated against physical outcomes.
- Do not start long PPO runs while KL/clip metrics remain uncontrolled.
- Do not add iterative or physical closed-loop actions unless the simpler
  contact-error ablation improves the baseline.
- Do not unfreeze the backbone unless residual-only control beats both zero and
  random residuals on validation objects.
- Do not claim final improvement without repeated held-out success gains.

## 13. Immediate Next Steps

1. Finish training the contact head matched to the current generator checkpoint.
2. Stabilize the current PPO baseline with global batch 64 and select parameters
   from deterministic short trials.
3. Complete train and validation zero-residual baselines.
4. Validate virtual `C_robot`, scalar `C_error`, and penetration diagnostics
   against the matching contact-head checkpoint in SAPIEN.
5. Run the A/B/C observation ablations with one pre-execution residual (the
   contact-centric C implementation is now the RL default; A/B comparison
   entry points remain to be added if the full ablation is retained).
6. Decide from held-out results whether iterative geometric correction is
   justified.
7. Add partial-close physical feedback only after the virtual loop is validated.
