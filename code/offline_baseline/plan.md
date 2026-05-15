# Offline Baseline Plan

Status date: 2026-05-15.

This document tracks current progress and next work for `code/offline_baseline`. Keep detailed implementation notes in code comments or README sections; keep this file focused on status, TODOs, and decisions.

## Goal

Build an offline differentiable dexterous-grasp baseline from object-side contact maps.

Current scope:

- Dataset source: GRAB contact-map exports.
- Input: object geometry, object normals, and object-side target heatmap.
- Output: optimized hand translation, global rotation, and joint state.
- Hand feasibility scope: hand-only optimization. Robot arm reachability, motion planning, and deployable physical feasibility are out of scope for the current baseline.

Canonical optimization flow:

1. Load one canonical GRAB sample.
2. Sample multi-start hand initialization from object geometry.
3. Run differentiable hand forward kinematics.
4. Predict object-side contact heatmap from hand contact points.
5. Optimize contact, penetration, self-collision, joint-limit, joint-prior, and pose-prior losses.
6. Select the best candidate using contact-quality metrics, collision terms,
   joint-limit violation, and total loss.
7. Export parameters, metrics, history, and a combined scene point cloud.

## Current Status

The single-sample GRAB baseline is runnable and has moved past the minimum pipeline stage. The current focus is improving evaluation, stability, and experiment management.

Implemented:

- GRAB canonical dataset loader.
- Aligned-distance contact heatmap computation with chunking.
- URDF-based differentiable hand kinematics.
- Registered hand-model spec interface with Shadow Hand as the first spec.
- Contact-vs-collision hand point split for the current Shadow Hand model.
- Mesh-based object SDF construction and differentiable SDF query.
- Contact, penetration, self-collision, joint-limit, joint-prior, and pose-prior losses.
- Geometry-only multi-start initialization.
- Pose prior is anchored to each sampled initial hand pose instead of the world origin.
- Multiple joint-shape seeds: `relaxed-open`, `half-closed`, `pinch-like`.
- Default initialization roll angles are de-duplicated while preserving order.
- Self-collision point subsampling uses uniform linspace coverage across the
  collision point array.
- Contact objective weighting for touched, high-contact, and target top-k vertices.
- Candidate metrics: `contact_mse`, `contact_mse_touched`, `topk_overlap`, `high_contact_recall`, `heatmap_correlation`, `penetration_mean`, `penetration_ratio`, `self_collision_loss`, `joint_limit_violation`, `total_loss`, and `selection_score`.
- Candidate selection by contact-quality score plus collision terms,
  joint-limit violation, and total loss.
- CLI overrides for loss weights, contact weighting, candidate count, device, SDF resolution, and initialization settings.
- Headless exports: `raw_data.npz`, `scene_points.ply`, `metadata.json`.
- Headless benchmark runner with `metrics.jsonl`, `run_config.json`, and
  aggregate `summary.json` output.
- Consolidated helper modules for contact prediction/evaluation, export, CLI, and hand-model specs.
- Hand-specific contact-point keep fractions are centralized in `utils/hand_model_specs.py` with no fallback defaults in kinematics.
- Contact-point selection now rejects points on the non-cavity side of each link before normal-based ranking, to avoid hand-back contact points leaking into distal contact surfaces.

Partially implemented:

- Multi-start search is implemented, but hand pose quality still depends strongly on initialization radius, orientation diversity, contact temperature, and the target heatmap distribution.
- Evaluation metrics and a small benchmark runner exist, but benchmark coverage
  and result interpretation still need ablation runs.
- The hand-model spec registry is generic, but only Shadow Hand is registered.
- SDF is built per run and is not cached.

Not implemented:

- DexGraspNet adapter.
- Cached SDF volumes.
- Config file system for repeatable experiments.
- Optimization-curve plots and richer result directory layout.
- Additional hand-model specs beyond Shadow Hand.

## Known Bugs / Review Findings

- Fixed P0: Best-candidate selection now includes `total_loss` and
  `joint_limit_violation` in `selection_score`.
- Fixed P0: `--loss-weights` now rejects negative and boolean values.
- Fixed P1: Pose prior now uses the sampled initial `trans` and `rot6d` as
  per-candidate priors.
- Fixed P1: Default initialization roll angles are de-duplicated. The default
  `(-20, 0, 20)` now expands to `[-20, 20, 0]`.
- Fixed P1: Self-collision point subsampling now uses linspace indices so the
  selected points are spread across the hand point array.

## Active TODO

### P0: Make Single-Sample Results Easier To Trust

- Done: Fixed the known P0 review findings before trusting aggregate benchmark metrics.
- Done: Added a small benchmark runner for a configurable list of GRAB samples.
- Done: Write one `metrics.jsonl` row per sample with final losses, candidate metrics, selected seed label, object ID, sample ID, and run config.
- Done: Add aggregate summary output for mean / median contact fit, penetration, and self-collision metrics.
- Done: Keep the runner headless; do not add interactive visualization yet.

### P1: Stabilize Multi-Start Search

- Done: Anchor pose prior to sampled initial poses.
- Done: De-duplicate default initialization roll angles.
- Done: Spread self-collision point subsampling uniformly across the point array.
- Run ablations for `num_candidates`, initialization radius, radial jitter, and orientation flip.
- Compare the current joint seeds and decide whether `pinch-like` and `half-closed` need object-size-dependent scaling.
- Add optional deterministic candidate ordering metadata so repeated runs can explain which seed and SE(3) sample won.
- Evaluate whether candidate selection weights should be CLI-configurable.

### P1: Improve Contact Objective Diagnostics

- Log top-k overlap and high-contact recall into every optimization history step, not only final metadata.
- Add explicit target heatmap distribution stats to metadata: min, max, mean, positive ratio, high-contact ratio, and top-k threshold.
- Compare touched-weight-only loss against high-contact/top-k weighting on the same sample set.

### P2: Reduce Repeated Runtime Cost

- Add SDF caching keyed by object mesh path, SDF resolution, and padding.
- Keep cache invalidation explicit. Do not silently reuse incompatible SDF volumes.
- Record cache metadata in `metadata.json`.

## Later Roadmap

- Add a standalone visualization script for target/predicted/error heatmaps when it becomes useful for analysis. The optimization entrypoint should stay lightweight and should not emit extra heatmap `.ply` files by default.
- Register contact-surface specs and joint seeds for additional supported hands.
- Add a config system once benchmark runs need repeatable named experiments.
- Add DexGraspNet only after the GRAB benchmark gives a clear reason to compare or expand datasets.
- Consider joint-limit reparameterization with sigmoid/tanh if optimizer states repeatedly push joints outside valid ranges.
- Consider object normalization/remapping if cross-object experiments show unstable scale behavior.

## Data Contract

Canonical sample interface:

- `object_id`: string.
- `sample_id`: string.
- `obj_points`: `(N, 3)` float32 object vertices or sampled surface points.
- `obj_faces`: `(F, 3)` int64 mesh triangle indices, when available.
- `obj_normals`: `(N, 3)` float32 outward object normals.
- `target_heatmap`: `(N,)` float32 values in `[0, 1]`.
- `metadata`: source dataset fields.

GRAB is the source of truth for the current baseline.

Required GRAB export layout:

```text
data/contactmap/GRAB/data_extract/
  <object>/
    <subject_sequence>/
      contact_heatmap.ply
      contact_stats.npz
      summary.json
```

Required object mesh root:

```text
data/contactmap/GRAB/contact_meshes/
```

Hand asset root:

```text
data/HandsAndObejects/hands/
```

Current smoke-tested hand:

```text
data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf
```

## Design Constraints

- Keep the optimization path differentiable in PyTorch.
- Do not add fallback implementations for missing dependencies.
- Treat schema, tensor shape, coordinate convention, and config mismatch as hard errors.
- Use GRAB heatmap semantics as canonical: larger value means stronger contact.
- Never compare target heatmaps directly against raw distances.
- Use `contact_points` for contact prediction and `collision_points` for penetration/self-collision.
- Use repository-root-relative paths.
- Do not hardcode absolute project paths in implementation.

## Known Risks

- GRAB contact heatmaps are human-object contact frequencies, not direct dexterous hand supervision.
- Heatmap MSE can improve without producing a natural grasping posture.
- Broad heatmaps can reward matching average contact distribution instead of placing finger pads on meaningful contact regions.
- Shadow Hand contact-surface selection may be too narrow for some broad human contact maps; proximal finger and thumb links may need ablations.
- Multi-start over SE(3) plus three joint seeds may still be insufficient for difficult objects.
- Coarse SDF grids are useful for discouraging severe penetration but should not be interpreted as precise collision quality.
- Aligned distance depends on object normal direction, `gamma`, and heatmap temperature `tau`.
 
