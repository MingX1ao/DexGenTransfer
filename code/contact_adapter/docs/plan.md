# Contact Adapter Plan

Status date: 2026-06-11.

## Current Direction

Use the gripper-policy rollout data to support two tracks:

1. Keep the gradient-based offline optimization path in
   `code/offline_baseline` as the current explicit baseline.
2. Build a later data-driven adapter that converts a gripper policy context
   into a hand policy action when triggered.

The runtime input for the adapter should be a partial local point cloud plus
gripper policy state, not a complete object point cloud.

Target pipeline:

```text
partial object cloud + gripper state
  -> local gripper-contact / hand-contact representation
  -> hand wrist residual + hand joints / short action
  -> critic or confidence head for selection
```

For the data-driven adapter track, inference-time gradient optimization should
not be required. Gradient-based optimization remains part of the project as the
offline baseline in `code/offline_baseline`.

## Completed

VGN/PyBullet full-arm rollout collection is now working: it saves per-object
episode collections with top+wrist partial object clouds, RGB-D videos, Panda
arm/finger joint states, raw gripper-object contacts, and contact heatmap PLYs,
with optional parallel collection over object URDFs and GPUs.

Collection audit and visual sanity-check tooling are implemented.

Object eligibility filtering is implemented. Batch collection now writes
`object_eligibility.json`; for the current `/mnt/ceph3/wjh/outputs/contact_adapter`
collection, the target is 100 successful episodes per object, the current
eligibility threshold is 50, and the filter keeps 61 objects while excluding 12
hard-to-grasp objects.

The detailed data contract is maintained in `code/contact_adapter/README.md`.

## Current Constraints

- Main collections are success-only; failed/no-candidate attempts are skipped.
- Raw rollout point clouds are saved in world coordinates. The derived builder
  converts them to train-time local gripper-frame samples and filters objects
  through `object_eligibility.json` when present.
- Current `Policy_A` is VGN. AnyGrasp remains the intended stronger policy once
  licensing and environment setup are ready.
- Parallel collection is currently one worker per object to avoid concurrent
  writes into the same `episode_XXXXXX` namespace. Per-object sharding is a
  later throughput improvement if needed.

## Near-Term Work

### 1. Derived Training Dataset Builder

Status: v1 implemented in `dataset/derived_dataset.py` with unified CLI
`scripts/manage_training_dataset.py pipeline`. It has been
smoke-tested on current raw rollout data using
`/data/home/wjh/miniforge3/envs/contact_adapter/bin/python`.

Goal: convert raw rollout episodes into model-ready local examples.

Per raw episode, produce:

- `partial_points_world`: merged top+wrist object-only points.
- `partial_points_gripper`: cropped points transformed by
  `inverse(world_T_gripper)`.
- `point_features`: optional RGB, camera/source id, normalized distance to
  gripper, and visibility/crop metadata.
- `gripper_state`: selected grasp pose, width, approach direction, closing
  direction, candidate score/rank, and phase/context metadata.
- `contact_label`: per-point binary or heatmap label projected from raw contact
  points.
- `success`: rollout success, currently always true for main collection.
- `source_episode`: relative path back to the raw episode.

Implemented choices:

- Fixed-size point sampling; current default `N=4096`.
- Nearest-contact heatmap labels on visible points:
  `label = exp(-d^2 / sigma^2)`, plus binary threshold labels.
- Optional torch/CUDA nearest-neighbor label projection via
  `--label-device auto|numpy|cpu|cuda|cuda:<id>`. The current sandbox does not
  expose CUDA to PyTorch, so local smoke tests used NumPy fallback.
- TQDM progress with written/skipped counts.
- Optional uncompressed `.npz` output through `--no-compress` for faster
  iteration.
- Derived dataset is separate from raw rollout directories:
  `dataset.json`, `manifest.jsonl`, `audit_summary.json`, and
  `samples/<object_id>/<episode_id>.npz`.
- Train/val/test split is assigned by object id.
- If `<raw-root>/object_eligibility.json` exists, ineligible objects are skipped
  by default.

Done:

- A derived dataset can be built from current VGN/PyBullet collections.
- Sample arrays have stable shapes and dtypes for an initial PyTorch dataset.
- Manifest rows map each derived sample back to its raw collection and episode.
- Current raw collection has a generated
  `/mnt/ceph3/wjh/outputs/contact_adapter/vgn_data_collection/object_eligibility.json`.
- Smoke build verified on real raw data with fixed-size samples and eligibility
  filtering.
- Full current derived dataset exists at
  `/mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact`: 6041
  samples, 61 objects, 4096 points per sample, 0 bad samples in audit.
- PyTorch training loader is implemented in `dataset/training_dataset.py`.
  Smoke test verified batch shapes: `input_features (B, 4096, 8)`,
  `gripper_state (B, 25)`, and labels `(B, 4096)`.

Remaining:

- Add a small sample viewer/debug export if label quality needs inspection.

### 2. First Gripper-Policy Contact Predictor

Status: first baseline training entry point implemented.

Goal: learn where the original gripper policy will contact the visible object
surface from local partial geometry and gripper state.

Initial model:

```text
dense_contact ContactCVAEPointNet baseline
  input: partial_points_gripper
  train target: contact heatmap or binary contact label
  eval target: binary contact label for AUPRC/top-k diagnostics
```

Training:

- Train on successful VGN rollouts first.
- Use object-held-out validation split.
- Compare heatmap losses with several projection thresholds/sigmas.
- Track contact AUPRC/top-k, distance from predicted top-k points to contact
  points, and calibration if confidence is added.

Done:

- Added `scripts/train_contact_cvae_baseline.py`, reusing
  `code/dense_contact/utils/models/contact_cvae.py` and the dense_contact CVAE
  loss/diagnostics.
- Training runs use timestamp-style `run_id` directories and keep stdout brief;
  full metrics are written to `metrics.jsonl` and `summary.json`.
- Smoke test completed on the derived dataset with a tiny model and two
  train/validation samples. Checkpoints, `metrics.jsonl`, and `summary.json`
  are written.
- Short CUDA profiling showed that the bottleneck is model forward/backward
  compute on 4096-point ContactCVAE batches, not dataset loading. CUDA dataset
  caching did not materially help and is not part of the current training path.
- A longer run exists under
  `outputs/contact_adapter/train_contact_cvae_baseline/20260610_144023`; the
  best checkpoint is epoch 329 with validation top-k recall around 0.775 and
  validation AUPRC around 0.771 in the training-time metrics.

Baselines:

- Nearest-to-finger geometric heuristic.
- Uniform or distance-to-gripper heuristic.
- Candidate-score-only confidence baseline.

Acceptance:

- The learned contact heatmap beats simple geometry baselines on held-out
  objects.
- Failures or weak labels are visible in diagnostics, not hidden by aggregate
  metrics.

### 3. Contact Map Quality Evaluation

Status: completed for the current transition checkpoint.

Goal: verify that the learned contact-map generator is useful before wiring it
into the dexterous-hand policy.

Done:

- Added `scripts/evaluate_contact_cvae_baseline.py` for checkpoint evaluation
  on derived local-contact samples.
- The evaluator supports `prior-mean`, `prior-sample`, and `posterior` decode
  modes. `prior-mean` is the label-free generator path intended for policy use;
  `posterior` is only a reconstruction diagnostic because it uses the target
  contact label.
- Evaluation output run ids are inferred from the checkpoint parent directory.
  For example, `train_contact_cvae_baseline/<run_id>/best.pt` writes under
  `eval_contact_cvae_baseline/<run_id>/`.
- The evaluator writes `summary.json`, `by_split.json`, `by_object.json`,
  `prediction_manifest.jsonl`, per-sample prediction `.npz` files, and PLY
  visualizations.
- Visualization export is object-balanced: each object contributes at most one
  episode. Each visualization directory currently contains world-frame
  `predicted_heatmap_world.ply`, `target_heatmap_world.ply`, and
  `metadata.json`.
- Smoke tests passed with
  `/data/home/wjh/miniforge3/envs/contact_adapter/bin/python`, including
  automatic checkpoint-run-id output and object-balanced visualization export.

### 4. Learned Model Policy Integration

Status: staged simulation integration explored; direction change needed.

Goal: integrate the learned contact model into the simulation policy and use a
dexterous hand to execute the adapted grasp.

Current staged simulation path:

- Load the learned gripper-contact model as the contact prior for the adapter.
- Load the combined Panda arm + Shadow Hand URDF from
  `data/HandsAndObejects/robots/panda_shadow_hand.urdf`.
- Use VGN as a virtual gripper policy. The selected VGN candidate defines the
  policy task frame; no physical gripper needs to exist.
- Trigger hand takeover before the VGN grasp target by a configurable approach
  offset so the longer Shadow Hand does not sweep the object before adaptation.
- Keep the contact prior input convention identical to training: the first-frame
  top+wrist partial object cloud is transformed into the selected VGN
  candidate's contact-adapter gripper frame, not the early-trigger frame.
- Run a gradient-based hand takeover optimizer for a fixed debug step count,
  set the arm/hand state, then hand control back to the VGN lift phase.

Implemented:

- Added `scripts/collect_vgn_shadow_hand_rollout.py` as a separate staged
  backend script so the original VGN gripper collection path remains simple.
- Added runtime `adapter/contact_prior.py` for the trained ContactCVAE prior.
- Added runtime `adapter/hand_takeover.py` as the gradient takeover scaffold.
  The tested versions include direct hand-joint optimization, staged wrist then
  finger execution, and force-closure-style wrench proxy refinement.
- Adapter rollout exports retain the previous episode structure and additionally
  write `ply/contact_prior_predicted_world.ply`, a world-frame visualization of
  the learned contact prior scores on the contact-prior input cloud.
- The Shadow Hand mount has been rotated 180 degrees relative to the first
  combined asset attempt; the current mount yaw is the original Shadow
  `world_joint` yaw plus pi.

Current finding:

- The offline-optimization-style takeover path is difficult to optimize into
  human-like grasps from the learned contact map alone. Even with differentiable
  hand-joint optimization, staged wrist/finger execution, and a force-closure
  proxy, the optimizer tends to produce local geometric fixes rather than a
  natural pregrasp that surrounds the object.
- A contact heatmap by itself is under-constrained for dexterous grasp
  synthesis. It does not sufficiently specify wrist pose, approach side, finger
  assignment, preshape, or the hand-object spatial relationship needed for a
  human-like grasp.

Revised plan:

1. Train a human-like grasp generator before relying on force-closure
   refinement.
2. The generator should jointly predict:
   - object/contact representation, including the useful contact map;
   - hand wrist pose or wrist residual;
   - Shadow Hand joint preshape;
   - optional grasp confidence or critic score.
3. At runtime, move the hand to the generated pregrasp/preshape first. This
   generated state should already place the hand on a plausible side of the
   object with a human-like enclosing configuration.
4. Only after the hand reaches that generated state, run force-closure
   optimization as a local refinement step. The refinement should improve
   stability and contact consistency, not discover the whole grasp from
   scratch.
5. Keep the current contact-prior and staged simulation code as diagnostic
   infrastructure, but do not treat offline-style hand optimization from contact
   heatmaps as the main adapter solution.

### 6. AnyGrasp Integration

Status: blocked.

Goal: replace or augment VGN as `Policy_A` with a stronger gripper policy.

Blocked on:

- AnyGrasp license/registration.
- Verified AnyGrasp import and checkpoint inference in the intended environment.

Tasks after unblock:

- Implement `AnyGraspPolicy` behind the same `PolicyInterface`.
- Normalize poses, widths, scores, ranks, and frame conventions.
- Run the same raw rollout collector and derived dataset builder.
- Compare AnyGrasp vs VGN contact labels and rollout success on the same object
  split.

## Later Work

- Deterministic local hand adapter model: local points + gripper state to
  human-like hand wrist residual and joint preshape.
- Generative hand adapter: produce multiple human-like hand candidates plus
  critic, contact map, and force-closure refinement target.
- Cross-embodiment conditioning: keep embodiment-specific geometry out of the
  central schema until the first single-hand adapter is stable.
- Per-object shard parallelism if one-worker-per-object collection becomes the
  throughput bottleneck.

## Immediate Priority Order

1. Define the training target for a human-like grasp generator: wrist pose,
   Shadow Hand joint preshape, contact map, and success/critic labels.
2. Build or select supervision for human-like grasps, using existing
   human/hand-object datasets where possible and simulated adapter rollouts only
   as auxiliary data.
3. Train a generator that predicts contact map and grasp parameters jointly
   from partial local object geometry plus gripper-policy context.
4. Use force-closure optimization only as a local refinement after executing the
   generated pregrasp/preshape.
5. Add negative-data collection only after the generated-grasp pipeline is
   defined.
6. Integrate AnyGrasp after licensing and environment setup are unblocked.
