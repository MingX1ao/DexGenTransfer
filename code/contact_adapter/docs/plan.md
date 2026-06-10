# Contact Adapter Plan

Status date: 2026-06-10.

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

Remaining:

- Run the baseline on the full derived dataset and inspect held-out object
  metrics.
- Test the learned contact-map generator quality before policy integration:
  inspect generated heatmaps, top-k contact localization, object-held-out
  AUPRC/recall, and failure cases.
- Decide whether the next speed/quality change should be fewer points, smaller
  model dimensions, or a different point encoder.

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

Status: next after full baseline training.

Goal: verify that the learned contact-map generator is useful before wiring it
into the dexterous-hand policy.

Evaluation tasks:

- Run checkpoint inference on train/val/test derived samples.
- Export visualizations of predicted heatmap vs label heatmap on local partial
  point clouds.
- Report object-held-out AUPRC, top-k recall, positive/unlabeled score gap, and
  distance from predicted top-k points to labeled contact points.
- Compare against simple geometry baselines if aggregate metrics are weak or
  visually ambiguous.
- Identify failure modes by object id and rollout episode before changing the
  policy integration path.

### 4. Learned Model Policy Integration

Status: planned after the first ContactCVAE checkpoint is available.

Goal: integrate the learned contact model into the simulation policy and use a
dexterous hand to execute the adapted grasp.

Planned simulation path:

- Load the learned gripper-contact model as the contact prior for the adapter.
- Reuse the hand pose optimization method in `code/offline_baseline` for the
  dexterous hand.
- Select the initial hand/object state from the collected gripper-policy
  rollout at the first timestep where the gripper opening width starts to
  change. This is treated as the transition from approach to closing/contact and
  becomes the initial pose for hand optimization.
- Run the optimized hand pose/action in simulation and compare against the
  original gripper-policy rollout.

Open details:

- Define the exact width-change detector threshold and whether to use the
  commanded gripper width or recorded robot width.
- Decide how the learned gripper-contact heatmap is converted into the
  hand-contact objective used by `offline_baseline`.

### 5. Negative Data And Critic Data

Status: deferred until the positive derived dataset and first contact predictor
are stable.

Goal: decide when to start keeping failed/no-contact attempts.

Do not mix this into the current main success-only dataset yet. Add it only
after the positive-data pipeline and contact predictor are stable.

Needed changes:

- Save failed/no-candidate attempts into a separate negative collection.
- Preserve failure reason: no candidate, pregrasp collision, no contact, fully
  closed empty, slip after lift, or export/runtime failure.
- Use negative data for contact-confidence and success-critic training, not for
  the first positive-only heatmap baseline.

Acceptance:

- Negative data can be enabled without changing the success-only collection
  contract.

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
  hand wrist residual and joints.
- Generative hand adapter: produce multiple hand candidates plus critic.
- Cross-embodiment conditioning: keep embodiment-specific geometry out of the
  central schema until the first single-hand adapter is stable.
- Per-object shard parallelism if one-worker-per-object collection becomes the
  throughput bottleneck.

## Immediate Priority Order

1. Train the ContactCVAE baseline on
   `/mnt/ceph3/wjh/outputs/contact_adapter/vgn_derived_local_contact`.
2. Test the learned contact-map generator quality with metrics and heatmap
   visualizations on object-held-out samples.
3. Audit model diagnostics against `audit_summary.json` and object-held-out
   splits.
4. Integrate the learned model into a simulation policy that uses the
   `code/offline_baseline` dexterous-hand pose optimization.
5. Use the gripper-width-change timestep from collected rollouts as the initial
   state for hand optimization.
6. Add simple geometry baselines for comparison if the learned heatmap is weak.
7. Add negative-data collection only after the positive pipeline is verified.
8. Integrate AnyGrasp after licensing and environment setup are unblocked.
