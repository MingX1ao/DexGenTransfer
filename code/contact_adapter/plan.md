# Contact Adapter Plan

Status date: 2026-06-05.

## Current Direction

Build a data-driven adapter that converts a gripper policy context into a hand
policy action when triggered. The runtime input should be a partial local point
cloud plus gripper policy state, not a complete object point cloud.

Target pipeline:

```text
partial object cloud + gripper state
  -> local gripper-contact / hand-contact representation
  -> hand wrist residual + hand joints / short action
  -> critic or confidence head for selection
```

No inference-time gradient optimization should be required.

## Completed

VGN/PyBullet full-arm rollout collection is now working: it saves per-object
episode collections with top+wrist partial object clouds, RGB-D videos, Panda
arm/finger joint states, raw gripper-object contacts, and contact heatmap PLYs,
with optional parallel collection over object URDFs and GPUs.

Collection audit and visual sanity-check tooling are implemented.

The detailed data contract is maintained in `code/contact_adapter/README.md`.

## Current Constraints

- Main collections are success-only; failed/no-candidate attempts are skipped.
- Raw point clouds are saved in world coordinates; train-time local gripper
  crops still need to be built as a derived dataset.
- Current `Policy_A` is VGN. AnyGrasp remains the intended stronger policy once
  licensing and environment setup are ready.
- Parallel collection is currently one worker per object to avoid concurrent
  writes into the same `episode_XXXXXX` namespace. Per-object sharding is a
  later throughput improvement if needed.

## Near-Term Work

### 1. Derived Training Dataset Builder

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

Implementation choices:

- Start with fixed-size point sampling, e.g. `N=2048` or `4096`.
- Start with nearest-contact heatmap labels on visible points:
  `label = exp(-d^2 / sigma^2)` with a binary threshold variant saved too.
- Keep the derived dataset separate from raw rollout directories.
- Add train/val/test split by object id, not by episode only.

Acceptance:

- A derived dataset can be built from current VGN/PyBullet collections.
- Shape and dtype are stable enough for a PyTorch dataset.
- A viewer can map a derived sample back to its raw episode for debugging.

### 2. First Gripper-Policy Contact Predictor

Goal: learn where the original gripper policy will contact the visible object
surface from local partial geometry and gripper state.

Initial model:

```text
PointNet/PointNet++ style encoder
  input: partial_points_gripper + point_features + gripper_state
  output: per-point gripper contact heatmap
  optional output: contact/success confidence
```

Training:

- Train on successful VGN rollouts first.
- Use object-held-out validation split.
- Compare heatmap losses with several projection thresholds/sigmas.
- Track contact AUPRC/top-k, distance from predicted top-k points to contact
  points, and calibration if confidence is added.

Baselines:

- Nearest-to-finger geometric heuristic.
- Uniform or distance-to-gripper heuristic.
- Candidate-score-only confidence baseline.

Acceptance:

- The learned contact heatmap beats simple geometry baselines on held-out
  objects.
- Failures or weak labels are visible in diagnostics, not hidden by aggregate
  metrics.

### 3. Negative Data And Critic Data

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

### 4. AnyGrasp Integration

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

- Deterministic local hand adapter baseline: local points + gripper state to
  hand wrist residual and joints.
- Generative hand adapter: produce multiple hand candidates plus critic.
- Cross-embodiment conditioning: keep embodiment-specific geometry out of the
  central schema until the first single-hand adapter is stable.
- Per-object shard parallelism if one-worker-per-object collection becomes the
  throughput bottleneck.

## Immediate Priority Order

1. Finish the current VGN/PyBullet collection run.
2. Build derived gripper-frame local dataset.
3. Train the first gripper-policy contact predictor.
4. Add negative-data collection only after the positive pipeline is verified.
5. Integrate AnyGrasp after licensing and environment setup are unblocked.
