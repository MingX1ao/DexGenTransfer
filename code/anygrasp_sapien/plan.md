# Grasp Generator RL Post-Training Plan

## 1. Goal

Add a RoboDex/ManiSkill reinforcement-learning environment for post-training the
grasp generator produced by
`code/grasp_generator/scripts/train/train_grasp_generator.py`.

The supervised backbone already generates a MANO grasp from a partial scene point
cloud. The generated grasp is first retargeted to the configured robot hand, but
physical grasp-and-lift success is currently insufficient. The RL system will use
the actual simulator outcome to learn a bounded correction to that retargeted
robot-hand grasp.

The target pipeline is:

```text
RoboDex RGB-D observations
  -> fused world-frame point cloud
  -> frozen point segmentation
  -> pretrained grasp generator
  -> normalized 51D MANO grasp
  -> MANO-to-robot retargeting
  -> baseline robot palm pose and hand joint targets
  -> learned bounded robot-space residual
  -> corrected robot palm pose and hand joint targets
  -> spawn hand root at corrected generated pose
  -> dynamic finger close and kinematic-root lift
  -> grasp/lift reward
```

The first implementation should establish a stable residual-RL baseline. Direct
diffusion-policy fine-tuning is a later stage and should only be attempted after
the environment, rewards, and baseline evaluation are validated.

## 2. Scope

### In Scope

- RoboDex/ManiSkill simulation with the hand-only dexterous-hand assets already
  supported by the generator runtime, initially `sharpa_wave_right` /
  `anygrasp_sharpa_hand_free`.
- DexGraspNet objects through `AnyGraspDexGraspNetPick-v1` as the initial object
  domain.
- The existing fused base-camera and side-camera point-cloud contract.
- The existing segmentation checkpoint and generator checkpoint contracts.
- A one-decision, macro-action Gymnasium environment: one policy action proposes
  one corrected grasp and the environment executes the complete attempt.
- Residual corrections to the retargeted robot palm pose and hand joint targets.
- Rewards based on simulator state, initial-placement validity, grasp retention,
  and lift.
- Reproducible training, evaluation, checkpoints, metrics, and videos.
- GPU-parallel ManiSkill environments after the single-environment contract is
  proven correct.

### Out of Scope

- Contact-head inference, learned contact maps, or contact-based refinement.
- Reintroducing `ContactRefiner` into the RL path.
- Mechanical-arm IK, reachability, collision, or low-level arm control in the RL
  training environment. These remain part of a separate final-system evaluation.
- Replacing the existing point segmentation model.
- Joint training of segmentation and grasp generation.
- Real-robot deployment or sim-to-real adaptation.
- Pick-and-place goal optimization; the first task ends after a stable lift.
- Multi-arm or dual-hand training before the single right-hand pipeline works.

Physical collision and contact in SAPIEN remain part of the simulator. "No
contact-based method" means that the policy and reward do not consume a learned
contact map or contact-refinement output.

## 3. Existing Components and Constraints

### 3.1 Grasp Representation

`GraspGeneratorModel` predicts a normalized 51D MANO target:

- wrist translation: 3 values;
- MANO global orientation: 3D axis-angle;
- MANO hand pose: 45 values, or 15 axis-angle joint rotations.

The checkpoint also owns the target normalization contract. RL code must load
and preserve that contract instead of introducing independent scales.

### 3.2 Runtime Inference

`code/anygrasp_sapien/generator/runtime.py` currently performs:

1. scene-point validation and normalization;
2. frozen segmentation and object-point resampling;
3. generator input selection and translation normalization;
4. deterministic prior sampling with `sample_latent=False`;
5. target denormalization;
6. MANO mesh generation;
7. MANO-to-robot retargeting.

The public runtime returns NumPy arrays and is decorated with `torch.no_grad()`.
`GraspGeneratorModel.sample()` is also decorated with `torch.no_grad()`. This is
appropriate for debugging inference but cannot be used unchanged for end-to-end
RL optimization.

### 3.3 Execution

`code/anygrasp_sapien/control/free_hand_execute.py` implements the RL macro action
using the hand-only Sharpa URDF. The hand is kept outside the camera workspace
during observation capture, then its root is placed directly at the corrected
generator pose before the first contact simulation step. Execution has these
phases:

1. initialize fingers at the preshape target and validate placement;
2. dynamically close fingers to the generated target;
3. settle contacts;
4. contract fingers;
5. smoothly move the kinematic hand root upward by 0.10 m.

It reports placement displacement, phase completion, initial/final/max object
height, and grasp status after close and lift. A placement that displaces the
object by more than the configured threshold is rejected as `initial_collision`.

For this RL task, the executor's lift phase must use `lift_height_m=0.10`. This
is the commanded palm displacement, not the smaller object-height threshold used
to classify whether a completed lift retained the object.

The full-arm executor in `dexhand_execute.py` remains available for separate
robot-system evaluation but is not called by RL training or RL evaluation.

### 3.4 RoboDex RL Code

RoboDex includes PPO and DPPO trainers. Existing PPO assumes a conventional
multi-step policy over flattened `state` observations and low-level controller
actions. It cannot be connected directly to the current generator runtime.

Useful components that may be reused selectively are:

- PPO loss, GAE, logging, evaluation, and checkpoint conventions;
- ManiSkill GPU vector-environment setup;
- DPPO treatment of the last denoising steps;
- behavior-cloning/KL anchors used to prevent pretrained-policy collapse.

The new environment and policy contract must remain explicit instead of forcing
the generator into the existing low-level action assumptions.

### 3.5 Runtime Environment

There is currently no conda environment named `robodex` on the machine. The
validated project instructions use the `grasp-generator` environment with both
the repository `code` directory and RoboDex root on `PYTHONPATH`. Initial work
should continue with that environment unless dependency conflicts require a
separate environment later.

## 4. RL Problem Definition

### 4.1 Episode Semantics

One episode represents one grasp attempt:

1. Reset the simulator and randomize the object pose.
2. Capture the configured RGB-D views.
3. Build the fused world-frame point cloud.
4. Run segmentation and the pretrained generator once.
5. Retarget the MANO output to a baseline robot palm pose and hand joint target.
6. Return the policy observation.
7. Accept one residual action.
8. Apply and validate the residual on the retargeted robot-hand grasp.
9. Place the hand root at the corrected pose, dynamically close the fingers, and
   command a smooth 0.10 m hand-root lift.
10. Return a terminal reward and structured diagnostics.

The environment therefore has a horizon of one macro step, although that step
contains multiple internal SAPIEN simulation steps. This directly assigns the
physical outcome to the generated grasp and avoids learning a second low-level
motion policy at the same time.

### 4.2 Observation

The initial observation should be a flat float tensor containing:

- generator point-condition feature, currently 384D;
- prior mean and log variance, currently 128D each;
- baseline normalized 51D MANO grasp;
- retargeted robot palm pose and normalized robot hand joint targets;
- normalized object bounding-box center and extent;
- optional compact segmentation diagnostics such as selected-point fraction.

Do not initially expose ground-truth object pose, object identity, simulator
contacts, or goal position to the actor. They may be logged or used by the critic
only in a later asymmetric actor-critic experiment.

Observation construction must be batched and deterministic for a fixed reset
seed and checkpoint. Every field, order, dtype, normalization, and dimension must
be recorded in the RL checkpoint.

### 4.3 Action

Retargeting runs before the policy action is applied. For a robot hand with `J`
controlled hand joints, the action is a bounded `(6 + J)`-dimensional residual:
3D robot palm translation, 3D robot palm rotation, and `J` robot joint-position
corrections. The Gymnasium action space is
`Box(-1, 1, shape=(6 + J,), dtype=float32)` and is therefore part of the
hand-specific environment contract.

Each component group has a configurable physical limit:

- robot palm translation residual, initially no more than 2-3 cm per axis;
- robot palm rotation residual, initially no more than 10-15 degrees;
- per-joint robot hand residual, scaled by joint range and initially capped at a
  conservative hand-specific value.

Translation and robot joint residuals are additive. Palm rotation residuals must
be composed in SO(3): convert the baseline and residual axis-angle values to
rotation matrices, compose them, then convert back to axis-angle. Corrected hand
joints must be clamped to the configured robot's limits. Joint names and ordering
must come from the retargeting output and be recorded in the environment and
checkpoint contracts.

The corrected robot palm pose and joint targets are validated for finiteness and
joint limits. Placement validity is checked from object displacement during the
first simulator steps. Arm reachability is deliberately absent from this
hand-only training task. RL must not modify the MANO prediction before
retargeting in this baseline.

Zero residual must reproduce the current generator-to-retargeting direct path
within numerical tolerance. This is a required regression test.

### 4.4 Policy

The first actor is a small residual head initialized to produce a zero mean and a
small standard deviation. It consumes the RL observation and defines a bounded
Gaussian action distribution, using `tanh` squashing with the corresponding
log-probability correction.

Training stages:

1. Freeze segmentation and the complete generator; train only residual actor and
   value head.
2. If stable improvement is observed, allow the point encoder/prior encoder to
   update with a much smaller learning rate while keeping the diffusion decoder
   frozen.
3. Only after that, evaluate DPPO-style fine-tuning of the final diffusion
   denoising steps.

The actor must retain an anchor to the retargeted baseline grasp. Candidate
anchors are residual L2, KL to the initial residual distribution, and a maximum
per-group action bound. At least residual L2 and hard action bounds are required
initially.

### 4.5 Reward

The initial reward should be terminal, physically grounded, and decomposed into
logged terms:

```text
success_lift_bonus       +10.0  grasp retained after required lift
grasp_after_close_bonus   +2.0  object held after hand closure
lift_progress             0..2  clipped continuous height increase
initial_collision         -2.0  spawning the preshaped hand displaces the object
early_termination         -1.0  simulator terminates before completion
residual_penalty          -lambda * grouped residual norm
retarget_penalty          -mu * clipped retarget fit error
```

The lift phase must command the robot palm upward by 0.10 m. The canonical object
success threshold remains distinct from that commanded motion: the object is
still grasped at the end of the full lift phase and its final height has increased
by at least 0.025 m. Both values must be explicit configuration fields rather
than literals distributed through the environment.

The continuous lift term should be computed from simulator object height and
clipped at the requested 0.10 m lift height. It must not reward merely
approaching or hovering near the object. Success rate, rather than average shaped
return, is the primary evaluation metric.

### 4.6 Termination and Failure Taxonomy

Every macro step terminates the episode. `info` must distinguish:

- `success`;
- `initial_collision`;
- `terminated_during_placement`;
- `terminated_during_close`;
- `lost_after_close`;
- `lost_during_lift`;
- `insufficient_lift`;
- `retarget_failure`;
- `invalid_action`;
- unexpected execution exceptions.

Expected physical failures should not raise Python exceptions. Unexpected
contract violations should fail fast in development and be counted explicitly
in long-running training.

## 5. Proposed Code Layout

Keep project-specific RL code under `code/anygrasp_sapien` instead of editing the
vendored RoboDex checkout wherever possible.

```text
code/anygrasp_sapien/
  control/
    free_hand_execute.py           # spawn, dynamic close, and root-lift executor
  simulation/
    free_hand_agent.py             # hand-only Sharpa ManiSkill agent
  generator/
    runtime.py                    # existing debug runtime
    torch_runtime.py              # batched torch inference contract
  rl/
    __init__.py
    action_transform.py           # bounded robot-space residual and SO(3) composition
    observation.py                # stable feature packing contract
    reward.py                     # reward terms and failure classification
    grasp_generator_env.py        # Gymnasium macro-action environment
    vector_executor.py            # batched phased RoboDex execution
    policy.py                     # residual actor and value network
    ppo.py                        # algorithm glue or RoboDex PPO adaptation
    checkpoint.py                 # checkpoint schema and compatibility checks
  scripts/
    train/
      train_grasp_generator_rl.py
    eval/
      evaluate_grasp_generator_rl.py
    debug/
      debug_grasp_generator_rl_env.py
```

Tests should live under a new focused test directory, for example:

```text
tests/anygrasp_sapien/rl/
  test_action_transform.py
  test_observation_contract.py
  test_reward.py
  test_checkpoint.py
  test_zero_residual.py
```

Exact names may follow repository conventions discovered during implementation,
but ownership boundaries should remain the same.

## 6. Implementation Phases

### Current Status (2026-08-04)

Completed:

- Added hand-specific robot-space residual transformation after MANO-to-robot
  retargeting. The action contains robot palm translation, palm rotation, and
  robot hand joint residuals; zero action preserves the retargeted target.
- Added versioned flat observation packing for generator features, prior
  statistics, normalized MANO output, retargeted robot target, object bounds,
  and segmentation diagnostics.
- Added terminal reward decomposition and failure classification with a 0.10 m
  commanded lift and a separate 0.025 m object-height success threshold.
- Added a one-step Gymnasium macro-action environment that reuses
  `execute_free_hand_grasp` to spawn the hand root at the generated pose, then
  dynamically close, settle, contract, and lift without an arm or IK.
- Added a separate RL debug entry point at
  `code/anygrasp_sapien/scripts/debug/debug_grasp_generator_rl_env.py`. It runs
  one object/seed with a zero or manually supplied robot-space residual and does
  not update policy or generator parameters.
- Extended `GeneratorRuntimeOutput` with condition features, prior mean/log
  variance, and the normalized 51D MANO prediction required by the RL
  observation.
- Added CPU tests for action transformation, zero-residual equivalence, SO(3)
  composition, joint scaling and limits, observation packing, reward terms,
  failure classification, and the terminal environment contract. All 27 tests
  pass with `/data/home/wjh/miniforge3/envs/grasp-generator/bin/python`.
- Completed one real SAPIEN smoke test with the earlier DexGraspNet default: the
  environment produced a 726D observation, a 28D Sharpa action, executed the
  0.10 m lift phase, and returned structured reward/failure diagnostics.
- Completed an end-to-end smoke test with the independent RL debug script using
  the default `SharpaPickSpecificSingleYCB-v1` environment.
- Completed Gymnasium checker coverage for the one-step macro environment.
- Invalid action shape, bounds, and finiteness now produce a terminal
  `invalid_action` outcome without entering the executor. Unexpected executor
  exceptions produce a structured `execution_exception` outcome.
- Expanded early-termination classification to preserve placement, close, and
  lift phase failures.
- Added optional per-camera MP4 export to the independent RL debug script using
  the executor's existing recorded frames.
- Expanded the focused CPU suite to 27 passing tests.
- Added explicit DexGraspNet train/validation/test object lists under
  `configs/grasp_generator_rl/` and a resumable zero-residual baseline evaluator
  at `code/anygrasp_sapien/scripts/eval/evaluate_zero_residual_baseline.py`.
  The evaluator records checkpoint/object-list hashes, git commit, environment
  settings, per-object/per-seed summaries, and process/physical failure counts.
- Added a frozen-backbone residual actor-critic with zero-mean initialization,
  tanh-squashed Gaussian actions, residual anchoring, one-step/generalized PPO
  updates, running observation normalization, and deterministic action means.
- Added versioned RL checkpoint save/load with source checkpoint hashes, action
  and observation contracts, reward/environment settings, optimizer state, and
  RNG state. Incompatible contract fields are rejected on load.
- Added `scripts/train/train_grasp_generator_rl.py` and
  `scripts/eval/evaluate_grasp_generator_rl.py`; both use the existing fused
  RGB-D point-cloud path and the no-contact frozen runtime. Training reuses the
  free-hand macro executor and writes JSONL metrics plus resumable checkpoints.
- Added torchrun-based multi-GPU rollout collection. Each rank binds the
  generator and SAPIEN renderer to its local GPU and owns an independent PhysX
  instance; global episode indices are sharded without overlap, rank 0 performs
  PPO updates, and policy plus normalizer state are broadcast before the next
  rollout.

Latest verification (2026-08-04):

- Command: `PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python -m unittest discover -s tests/anygrasp_sapien/rl -v`.
- Result: 27 tests passed, including free-hand root-pose helpers, policy
  sampling/log-probability, one-step
  GAE, PPO parameter updates and zero-learning-rate stability, checkpoint round
  trips, held-out runtime compatibility, KL early stopping,
  incompatible-contract rejection, distributed episode partitioning, uneven-rank
  rollout merging, and local-GPU backend assignment.
- `compileall` and `git diff --check` also pass.
- Training and evaluation entry points parse successfully; a training dry run
  prints the complete configuration without loading SAPIEN or checkpoints.
- GPU PhysX initialization in SAPIEN 3 produces `SIGBUS` on this host even in a
  single process. CPU PhysX with a rank-local SAPIEN CUDA renderer is stable, so
  `physx_cpu` is the training default while segmentation, generation, rendering,
  and policy inference remain on each rank's A100.
- Completed a real two-GPU PPO smoke: both ranks collected one episode, rank 0
  merged and updated the two-episode batch, and `latest.pt` recorded update 1,
  step 2, and distributed world size 2. Artifacts:
  `outputs/anygrasp_sapien/rl/smoke_2gpu/`.
- Completed a real eight-GPU PPO smoke: all eight ranks collected one episode,
  rank 0 updated the eight-episode batch and wrote metrics plus `latest.pt`.
  The rollout took 16.80 s at 0.476 episodes/s. The global batch was 8 episodes,
  with `episodes_per_rank=[1,1,1,1,1,1,1,1]`.
- Resumed that eight-GPU checkpoint for update 2. Policy, optimizer, and
  normalizer state loaded on rank 0, policy and normalizer were broadcast to all
  ranks, and the next eight-episode update completed in 15.44 s at 0.518
  episodes/s. The resulting checkpoint records update 2, step 16, and world
  size 8. Artifacts: `outputs/anygrasp_sapien/rl/smoke_8gpu/latest.pt` and
  `outputs/anygrasp_sapien/rl/smoke_8gpu/metrics.jsonl`.
- The earlier full-arm eight-GPU smoke updates had 0/8 lift successes and all attempts were
  classified as `lost_after_close`. These runs validate distributed execution,
  checkpointing, and resume behavior only; they are too short to assess policy
  learning.
- The earlier full-arm real-SAPIEN zero-residual smoke test selected a validation DexGraspNet object
  by stable object code, produced a 726D observation and 28D action, completed
  the 0.10 m lift sequence, and returned `lost_after_close` with structured
  retarget and timing diagnostics.
- Completed the earlier full-arm test split zero-residual baseline on 8 objects with seed 0:
  8/8 processes completed, success rate 0/8, grasp-after-close rate 3/8,
  failures `insufficient_lift=3` and `lost_after_close=5`, and mean runtime
  12.67 s/attempt. Report:
  `outputs/anygrasp_sapien/rl_baseline/test_seed0/baseline_report.json`.

Free-hand migration completed on 2026-08-04:

- Registered the 22-DoF Sharpa hand-only URDF as
  `anygrasp_sharpa_hand_free` with direct joint-position control.
- Removed arm IK, pregrasp motion, approach motion, pose convergence, and arm
  trajectories from every RL training/evaluation entry point and checkpoint
  contract.
- Added generator-pose root placement, dynamic finger closure, placement
  displacement rejection, and smooth kinematic-root lift.
- Verified a real ManiSkill environment create/reset/step and a complete
  placement/close/settle/contract/lift macro action. The focused CPU suite now
  contains 27 passing tests.
- Existing full-arm RL checkpoints and baseline reports are historical and are
  intentionally incompatible with the new robot UID and execution contract.

Partially completed:

- Phase 0 has fixed 32/8/8 object lists. The prior full-arm test split seed-0
  report is historical; all free-hand train/validation/test baselines remain to
  be collected before a multi-seed RL comparison.
- Phase 1 runtime exposure is sufficient for the single-environment baseline,
  but a batched torch-native runtime and explicit gradient-mode refactor are not
  implemented.
- Phase 2 supports zero and manually specified actions with structured `info`,
  deterministic reset seeds, rendering passthrough, Gymnasium checker coverage,
  optional episode video export, invalid-action outcomes, and unexpected
  execution-exception conversion. Real-SAPIEN regression coverage for each
  failure category remains to be completed.
- Phase 4 now has the residual policy, PPO update, checkpoint contract, and
  train/eval entry points with CPU coverage plus real two/eight-GPU rollout and
  eight-GPU resume validation. Held-out evaluation now ignores training-only
  object-split and source-commit provenance while retaining strict runtime
  compatibility checks. PPO now uses a conservative `1e-4` default learning
  rate, recomputes full-batch KL after every update epoch, and stops remaining
  epochs above the default `0.02` target. A longer training run and comparison
  against random residuals remain to be measured.

Next development steps:

1. Establish new free-hand zero-residual baselines on train/validation/test.
2. Run an eight-GPU stability check with global batch 64 for 3-5 updates and
   confirm PPO KL, clip fraction, update epochs, and action magnitudes remain
   controlled.
3. If stable, run the documented eight-GPU configuration for 100 updates.
4. Evaluate saved policies on the fixed validation/test object lists and seeds,
   comparing deterministic policy means against zero and random residuals.
5. Inspect success rate, grasp-after-close rate, failure distribution, action
   group magnitudes, PPO KL, and throughput before tuning reward or PPO settings.
6. Complete all configured free-hand baseline seeds so the RL comparison is
   multi-seed rather than seed-0 only.

Not started:

- Batched/vectorized execution and throughput profiling from Phase 3.
- Backbone or diffusion fine-tuning from Phases 5 and 6.

### Phase 0: Freeze the Baseline

Before adding RL behavior:

- Select a fixed baseline generator checkpoint and segmentation checkpoint.
- Select the initial hand, controller configuration, camera configuration, and
  DexGraspNet object subset.
- Fix the commanded lift height at 0.10 m for both baseline and RL evaluation.
- Run direct generator execution with no contact checkpoint.
- Record per-object/per-seed success, height change, grasp-after-close, initial
  placement collisions, retarget error, and runtime.
- Store the exact execution parameters with the report.

Deliverable: a reproducible baseline command and machine-readable report against
which all RL checkpoints are compared.

Acceptance criteria:

- repeated evaluation with the same seeds gives identical object placement and
  generator output;
- failure categories cover all attempted episodes;
- contact checkpoint and contact refiner are absent from the command and report.

The existing test split seed-0 report belongs to the prior full-arm executor and
is retained only as provenance. A new free-hand zero-residual report is required
before PPO comparisons.

### Phase 1: Refactor Generator Inference

- Separate point preprocessing, segmentation, generator inference, target
  decoding, MANO conversion, and retargeting into explicit interfaces.
- Add a batched torch result carrying condition feature, prior statistics, and
  normalized 51D prediction.
- Keep the existing `GeneratorRuntime.run()` behavior compatible for debug
  scripts.
- Make inference mode explicit rather than relying on nested global
  `torch.no_grad()` decorators.
- Freeze segmentation unconditionally in the RL path.
- Add checkpoint-contract validation for feature dimensions and normalization.

Deliverable: a torch-native generator inference interface usable by both the RL
environment and existing debug runtime.

Acceptance criteria:

- current execution summaries remain equivalent for fixed inputs;
- batched and single-sample predictions agree within tolerance;
- zero residual preserves the exact retargeted robot target from direct inference.

### Phase 2: Implement the Single-Environment Contract

- Implement the hand-specific robot action transformation and validation
  independently of simulation.
- Implement observation packing with a versioned field schema.
- Implement reward calculation as a pure function over execution results.
- Implement the macro-action Gymnasium environment around one RoboDex env.
- Reuse the existing executor initially.
- Add structured `info`, deterministic seeds, render support, and episode videos.
- Provide a debug script that accepts a zero or manually specified residual.

Deliverable: a standards-compliant environment that can run random, zero, and
scripted policies for one object.

Acceptance criteria:

- Gymnasium environment checks pass where compatible with the macro step;
- observation and action spaces match returned arrays exactly;
- zero-action success and failure match the frozen direct-execution baseline;
- invalid actions and execution failures produce defined outcomes.

### Phase 3: Build the Batched Executor

- Replace the single-environment NumPy execution loop with a torch-based phase
  state machine over ManiSkill GPU environments.
- Track active environment masks so failures do not stop healthy environments.
- Batch finger targets, root trajectories, placement displacement, object
  heights, and termination state.
- Avoid rendering policy-irrelevant cameras during training.
- Profile segmentation, diffusion, retargeting, and simulation separately.
- Determine whether retargeting can be batched; if not, parallelize or cache only
  components whose inputs are invariant without changing behavior.

Deliverable: vectorized reset and macro-step execution with the same result
schema as the single environment.

Acceptance criteria:

- batched and single-environment outcomes agree for identical initial states and
  actions within simulator tolerance;
- partial failures are isolated by environment index;
- measured throughput is reported for 1, 8, 32, and the largest feasible number
  of environments;
- GPU memory use remains bounded across repeated resets.

### Phase 4: Train the Residual PPO Baseline

- Adapt PPO to the one-step macro-action environment.
- Use a squashed Gaussian actor, value critic, advantage normalization, entropy
  control, gradient clipping, and configurable PPO clipping.
- Initialize the actor near zero robot-space residual.
- Train the residual and value heads with the generator frozen.
- Log reward terms, action magnitudes by group, entropy, KL, clip fraction,
  success rate, failure taxonomy, and throughput.
- Save optimizer, scheduler, normalizer contract, environment contract, source
  generator identity, and RNG states.
- Support resume and evaluation-only modes.

For a one-step terminal environment, returns do not require long-horizon GAE.
Keep the implementation general enough for a later small number of macro steps,
but do not add artificial temporal complexity to the initial trainer.

Deliverable: a trainable residual policy and reloadable checkpoint.

Acceptance criteria:

- a short smoke run completes, updates actor parameters, and reloads exactly;
- zero learning rate leaves actor parameters unchanged;
- evaluation uses deterministic actor means;
- training can beat a random residual policy without degrading to saturated
  action bounds.

### Phase 5: Partial Backbone Fine-Tuning

After residual-only learning improves success:

- unfreeze the point encoder and/or prior encoder separately;
- use parameter groups with a lower backbone learning rate;
- retain residual and KL anchors to the original checkpoint;
- monitor feature drift, action drift, and held-out-object performance;
- compare frozen, encoder-tuned, and encoder-plus-prior variants.

Do not overwrite the supervised checkpoint. RL checkpoints must reference the
source checkpoint and store fine-tuned state separately.

Acceptance criteria:

- improvement is reproducible over multiple training seeds;
- held-out success does not collapse relative to residual-only training;
- checkpoint export can reconstruct a standalone inference policy.

### Phase 6: Optional Diffusion/DPPO Fine-Tuning

Only proceed if the residual approach establishes that simulator rewards provide
a useful learning signal and decoder adaptation is still needed.

- Refactor diffusion sampling so selected final denoising steps retain gradients.
- Use the RoboDex DPPO implementation as a reference, not as an unchecked drop-in.
- Fine-tune only the last `K` denoising steps initially.
- Anchor to the supervised denoising policy with KL or behavior-cloning loss.
- Compare memory and throughput against residual-only PPO.
- Keep a deterministic export path compatible with generator execution tools.

Acceptance criteria:

- gradient flow through the configured denoising steps is verified;
- memory usage fits the target GPU configuration;
- DPPO materially exceeds the residual baseline on held-out success, not only
  shaped return.

### Phase 7: Evaluation and Documentation

- Evaluate direct generator, zero-residual environment, random residual, trained
  residual policy, and any partially fine-tuned variants.
- Use disjoint training and held-out object lists.
- Run multiple object-pose seeds per object and multiple policy-training seeds.
- Report bootstrap confidence intervals for success rate.
- Save representative success and failure videos without enabling video during
  normal training.
- Document setup, commands, checkpoint fields, expected output layout, and known
  limitations in `code/anygrasp_sapien/README.md`.

Deliverable: a reproducible comparison report and documented commands.

## 7. Evaluation Protocol

The primary metric is grasp-and-lift success rate. Secondary metrics are:

- success after close;
- final and maximum object-height delta;
- initial-placement validity rate and displacement;
- retarget failure and fit error;
- robot palm translation, palm rotation, and hand-joint residual magnitudes;
- per-object success rate;
- mean simulator time and wall-clock time per attempt;
- attempts per second during training;
- regression relative to the direct-generator baseline.

The initial split should be explicit files rather than implicit ID ranges:

```text
configs/grasp_generator_rl/train_objects.txt
configs/grasp_generator_rl/val_objects.txt
configs/grasp_generator_rl/test_objects.txt
```

No object from validation or test may be sampled by the training environment.
All reports must include object-list hashes, checkpoint hashes or stable paths,
seeds, git commit, and environment configuration.

The main success claim should require improvement on held-out objects across at
least three policy seeds. Training return alone is not sufficient.

## 8. Checkpoint Contract

Each RL checkpoint should contain at least:

- schema version;
- source generator checkpoint path and content hash;
- source segmentation checkpoint path and content hash;
- generator weights selection (`ema` or `model`);
- actor, critic, and any fine-tuned generator state dictionaries;
- optimizer and scheduler states;
- observation field specification;
- action group limits and transform version;
- generator target normalization and robot joint scaling configuration;
- retargeted robot joint names, ordering, and limits;
- reward configuration;
- hand adapter, robot UID, controller, and executor configuration;
- object split identity;
- training step, update count, and RNG states;
- source git commit.

Loading must reject incompatible feature dimensions, hand types, joint ordering,
normalization, or action-transform versions unless an explicit migration is
implemented.

## 9. Testing Strategy

### CPU Unit Tests

- translation residual scaling and clipping;
- SO(3) residual composition and round-trip conversion;
- hand-specific robot joint action sizing, scaling, ordering, and limit clamping;
- observation packing order, dtype, and dimension;
- reward terms for every failure category;
- checkpoint round-trip and incompatible-contract rejection;
- deterministic policy mean and squashed-Gaussian log probability.

### Model Tests

- single versus batched generator inference;
- no gradient through segmentation;
- expected gradient paths for each freeze mode;
- zero-residual equality with direct output;
- finite MANO vertices and retargeted joint values.

### GPU Integration Tests

- reset and zero-action step for one environment;
- random bounded action without crashes or NaNs;
- repeated reset with fixed seed;
- vectorized reset and partial failure handling;
- short PPO training and checkpoint resume;
- evaluation video generation from a saved checkpoint.

GPU tests should be marked separately so CPU-only validation remains fast.

## 10. Performance Plan

The likely bottlenecks are point segmentation, diffusion sampling, iterative
MANO-to-robot retargeting, and hundreds of internal simulation steps.

Optimization order:

1. disable training-time video and unused cameras;
2. batch segmentation and generator inference;
3. batch the simulation phase controller;
4. profile and reduce redundant CPU/NumPy transfers;
5. batch or parallelize retargeting;
6. evaluate fewer diffusion steps only after checking baseline quality;
7. use mixed precision for neural inference where numerically safe.

Do not reduce execution phases or change controller gains solely for throughput
without re-running the direct baseline. Training and final evaluation executor
contracts must either match or be reported as different tasks.

## 11. Risks and Mitigations

### Sparse or Noisy Reward

The initial generator may have too little success for PPO to learn.

Mitigation: retain continuous lift progress and physically meaningful failure
signals, initialize around zero residual, use broad object/pose sampling only
after learning starts, and consider curriculum limits without changing the final
evaluation distribution.

### Reward Exploitation

The policy may learn to move or launch the object without retaining a grasp.

Mitigation: require grasp retention after lift for success, cap lift shaping, log
maximum versus final height, and inspect videos from high-return failures.

### Robot-System Transfer Gap

The free-hand policy can produce a physically stable hand grasp that is outside
the arm workspace or lacks a collision-free approach path.

Mitigation: retain hard residual bounds and evaluate all reported policies with a
separate full-arm reachability and execution pipeline. Do not report free-hand
success as full robot-system success.

### Retargeting Bottleneck or Discontinuity

Iterative retargeting is expensive, but it runs before the residual policy and
does not need to be differentiated for the robot-space PPO baseline. It remains
a discontinuous bridge if later stages fine-tune the MANO generator itself.

Mitigation: cache each episode's baseline robot target, optimize retargeting
batching, log fit errors, and avoid claiming end-to-end differentiability.

### Catastrophic Forgetting

Backbone fine-tuning may improve training objects while destroying the learned
grasp prior.

Mitigation: staged unfreezing, small backbone learning rate, source-policy
anchors, held-out evaluation, and immutable supervised checkpoints.

### Train/Evaluation Mismatch

Shortened phase lengths or different cameras can inflate training metrics.

Mitigation: version the complete environment contract and always evaluate with
the canonical full executor in addition to any accelerated training executor.

### GPU Memory and Renderer Stability

Segmentation, diffusion, policy optimization, and parallel SAPIEN rendering
share GPU memory.

Mitigation: measure each component, expose device/env-count controls, avoid
training-time video, and add repeated-reset soak tests.

## 12. Milestones and Stop Conditions

### M1: Reproducible Direct Baseline

Stop if direct execution cannot be reproduced for fixed seeds or failure causes
cannot be classified reliably.

### M2: Correct Single RL Environment

Stop if zero residual does not match direct execution. Do not tune rewards to
hide a geometry, normalization, retargeting, or controller mismatch.

### M3: Vectorized Throughput

Stop before long training if macro-step throughput makes the target experiment
impractical. Profile and fix the execution pipeline first.

### M4: Residual Policy Improvement

Require improvement over both direct generation and random residuals on the
validation split before unfreezing the backbone.

### M5: Backbone or DPPO Improvement

Require held-out success improvement that exceeds the residual-only baseline and
is consistent across policy seeds. Otherwise retain the simpler residual model.

## 13. Initial Implementation Order

The concrete first development sequence is:

1. add a direct-generator baseline evaluator without contact refinement;
2. add pure action-transform, observation, and reward modules with CPU tests;
3. expose batched torch generator outputs while preserving debug runtime behavior;
4. implement and smoke-test the single-environment macro-action contract;
5. verify zero-residual equivalence;
6. implement the vectorized phase executor and benchmark throughput;
7. implement residual PPO training, checkpointing, and evaluation;
8. train the frozen-backbone baseline;
9. evaluate partial backbone unfreezing;
10. decide from measured results whether DPPO is justified.

No contact checkpoint or contact-refinement dependency should be added at any
stage of this implementation.
