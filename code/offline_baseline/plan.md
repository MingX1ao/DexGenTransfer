# Project Plan: Offline Differentiable Dexterous Grasp Baseline from Contact Maps

## Status Snapshot

Status as of 2026-05-15, based on the current implementation under
`code/offline_baseline`.

- Completed:
  GRAB canonical loader, aligned-distance contact heatmap, URDF-based hand
  kinematics, object SDF build/query, loss computation, single-sample
  multi-start optimization loop, hand self-collision loss, CLI loss-weight
  overrides, multi-seed Shadow Hand initialization, contact-quality-based
  candidate selection, predicted/target/error heatmap export, modularized
  script/export utilities, reusable hand-model specification registry, and
  headless artifact export.
- Partially completed:
  Single-sample multi-start optimization is implemented, but the current
  contact objective can still reduce heatmap loss without guaranteeing a
  natural grasping posture. Broader benchmark infrastructure, optimization-curve
  visualization, and richer run-directory management are still incomplete.
- Not completed:
  DexGraspNet adapter, benchmark runner, cached SDF volumes, config system, and
  broader evaluation/logging infrastructure.

## 0. Code Development Principles

Keep the implementation simple and explicit.

- Do not add fallback code paths unless the project explicitly requires them.
- Use defensive programming only when it protects a real boundary or clarifies a
  contract violation.
- Treat dataset schema, tensor shape, coordinate convention, and config mismatch
  issues as hard errors. Raise clear exceptions instead of silently repairing,
  guessing, or substituting behavior.
- During development, use this Python interpreter:
  `/home/junhao_wang/miniconda3/envs/GripperHandAdapter/bin/python`.
- If a required library is missing, do not replace it with a handwritten
  compatibility implementation. Report the missing dependency and ask the user
  to install the target library.
- Do not add `__init__.py` unless necessary.
- Assume commands are run from the repository root:
  `/home/junhao_wang/Gripper-Hand-Adapter/`.
- Use repository-root-relative paths for code, configs, assets, and datasets.
  Do not hardcode absolute project paths in implementation unless a tool
  interface explicitly requires one.

## 1. Current Goal

This baseline skips the World Model stage for now. The input is an existing
object-side contact map dataset, and the output is an optimized dexterous hand
pose and joint configuration whose induced contact map matches the target.

Status:
- Core single-sample pipeline goal is completed.
- Remaining gap is to turn the current minimal baseline into a stronger
  experiment framework with multi-start search and batch evaluation.

The first milestone is to run the full offline optimization pipeline:

1. Load object geometry and target contact heatmap.
2. Initialize a dexterous hand pose and joint state.
3. Run differentiable forward kinematics to get hand surface/contact points.
4. Compute an object-side contact map from hand points using aligned distance.
5. Optimize hand parameters with contact, penetration, and regularization losses.
6. Save quantitative metrics and visualizations.

For this baseline, we do not require robot-arm reachability, motion planning, or
real physical-scene feasibility. It is acceptable if a grasp would be blocked by
the arm or environment, as long as the hand-only optimization pipeline is valid.

## 2. Dataset Policy

GRAB is the canonical dataset for this baseline because its contact maps are
higher quality and are already stored as object-vertex contact frequencies.

If GRAB and DexGraspNet formats conflict, use the GRAB convention as the source
of truth. Other datasets must be adapted into the same object-side interface
before entering the optimizer.

### 2.1 Canonical Sample Interface

Every dataset adapter should return:

- `object_id`: string identifier.
- `sample_id`: string identifier.
- `obj_points`: `(N, 3)` float32 object vertices or sampled surface points.
- `obj_faces`: `(F, 3)` int64 mesh triangle indices, when available.
- `obj_normals`: `(N, 3)` float32 outward object normals.
- `target_heatmap`: `(N,)` float32 values in `[0, 1]`.
- `metadata`: dictionary with source dataset fields.

The optimization code should only depend on this canonical interface, not on
dataset-specific file names.

### 2.2 GRAB Adapter

Input root:

```text
data/contactmap/GRAB/data_extract/
  <object>/
    <subject_sequence>/
      contact_heatmap.ply
      contact_stats.npz
      summary.json
```

Canonical mapping:

- Load object geometry from `contact_heatmap.ply`.
- Use mesh vertices as `obj_points`.
- Compute `obj_normals` from mesh faces with `trimesh` if normals are not stored.
- Load `target_heatmap` from `contact_stats.npz["contact_frequency"]`.
- Keep `contact_count`, `dominant_contact_id`, `touched_vertex_mask`,
  `label_counts_per_vertex`, `sequence_path`, and `mesh_source` in `metadata`.

Important GRAB fields:

- `contact_frequency`: `(n_object_vertices,)`, target heatmap in `[0, 1]`.
- `contact_count`: `(n_object_vertices,)`, number of contact frames.
- `dominant_contact_id`: `(n_object_vertices,)`, most frequent GRAB contact ID.
- `touched_vertex_mask`: `(n_object_vertices,)`, whether a vertex was ever touched.
- `label_counts_per_vertex`: `(n_object_vertices, 56)`, per-label frame counts.

Large GRAB meshes can contain tens of thousands of vertices, so training should
support point subsampling. The default policy should keep all positive-contact
vertices when possible, then sample enough non-contact vertices to control
memory. Evaluation can run on a larger or full vertex set.

### 2.3 DexGraspNet Adapter

DexGraspNet is optional for this baseline and should not define the shared
interface. Its current files store raw hand-to-object distance data:

```text
data/contactmap/DexGraspNet/contact_distance_npz/
  <category>/
    <object_code>/
      grasps.jsonl
      grasp_000000.npz
      ...
```

Each `.npz` contains fields such as:

- `hand_contact_points`: `(N, 3)`.
- `closest_points_on_object`: `(N, 3)`.
- `contact_distances`: `(N,)`.
- `closest_face_indices`: `(N,)`.
- `vertex_distance_min`: `(num_vertices,)`.
- `scale`, `grasp_index`, `object_code`, `category`, `instance_id`.

To use DexGraspNet later, first convert it into the canonical GRAB-like format:

- Load the scaled object mesh from the DexGraspNet mesh root.
- Convert distances to an object-side target with inverted semantics, for
  example `target = exp(-distance / tau)` or
  `target = sigmoid((threshold - distance) / tau)`.
- Return `target_heatmap` on object vertices or a sampled object surface.

Until that adapter is implemented, the first working baseline should target GRAB.

### 2.4 Heatmap and Distance Semantics

This project must keep contact heatmaps and distance maps semantically separate:

- GRAB `contact_frequency` is a heatmap: larger value means more frequent contact.
- Raw geometric distance is a distance map: smaller value means closer contact.
- The optimizer must never compare `target_heatmap` directly against raw distance.
- Any distance map must first be converted to a heatmap with inverse semantics.

Canonical conversion:

```text
pred_distance = aligned_distance(obj_points, obj_normals, hand_points)
pred_heatmap = exp(-pred_distance / tau)
```

Alternative thresholded conversion:

```text
pred_heatmap = sigmoid((contact_threshold - pred_distance) / tau)
```

All contact losses and contact metrics should use heatmap-vs-heatmap comparison:

```text
loss_contact = loss(pred_heatmap, target_heatmap)
```

Distance values may still be logged for debugging, but they should be named
explicitly as distances and should not be min-max normalized into a heatmap
unless the normalization also inverts the direction.

## 3. Optimization Variables

The optimizer should solve for hand-only parameters:

- `trans`: `(B, 3)` global hand translation.
- `rot6d`: `(B, 6)` continuous global hand rotation.
- `joints`: `(B, J)` dexterous hand joint angles.

Optional later variables:

- per-finger contact weights;
- global object normalization scale;
- multi-start candidate index selection.

Joint limits should be enforced either by clamping after each optimizer step or
by a sigmoid/tanh reparameterization. The sigmoid/tanh form is preferred once the
basic pipeline runs because it avoids optimizer states repeatedly pushing outside
valid ranges.

## 4. Core Modules

### 4.1 Dataset Module (`datasets/contactmap_dataset.py`)

Status:
- Completed: GRAB sample discovery, required-file validation, canonical sample
  interface, mesh loading, vertex-normal computation, and metadata extraction.
- Not completed: deterministic subsampling inside the dataset module and object
  normalization/remapping support.

Responsibilities:

- Enumerate GRAB sequence folders.
- Load `contact_heatmap.ply`, `contact_stats.npz`, and `summary.json`.
- Return the canonical sample interface.
- Support deterministic point subsampling.
- Normalize object coordinates if needed, while preserving enough metadata to
  map optimized results back to the original coordinate frame.

### 4.2 Kinematics Module (`kinematics_module.py`)

Status:
- Completed: URDF loading, joint-limit parsing, differentiable forward
  kinematics, and batched dense hand-point output.
- Partially completed: split outputs for contact-vs-collision point sets are
  implemented for the current Shadow Hand baseline.
- Not completed: contact-surface specifications for additional hand models,
  explicit sparse contact candidate points, and optional `hand_link_ids` debug
  output.

Design decision:
- The hand representation must separate contact geometry from collision
  geometry.
- `collision_points` may include a broad hand surface used for penetration
  penalties.
- `contact_points` must exclude non-contacting structures such as forearm,
  wrist, and other back-side geometry that should not supervise object-side
  contact matching.
- The split between `contact_points` and `collision_points` must not be hardcoded
  as a single global heuristic for all hands. Each hand model should provide its
  own contact-surface specification.
- A hand-specific contact-surface specification should define:
  which links participate in contact matching, which side of those links is
  considered contact-capable, and which links remain collision-only.
- The current Shadow Hand implementation is only the first registered contact
  specification. Additional supported hands must add their own explicit
  contact-vs-collision definitions before they are used in optimization
  experiments.

Responsibilities:

- Load hand assets from `data/HandsAndObejects/hands`.
- Convert `trans`, `rot6d`, and `joints` into world-space hand points.
- Use differentiable forward kinematics for the selected hand model.
- Return both dense collision points and contact-filtered points, and optionally
  sparse contact candidate points if the hand asset provides them.

Asset-path convention:

- Treat `data/HandsAndObejects/hands` as the root directory for hand URDF and
  related hand assets.
- Resolve specific URDF paths relative to the repository root.

Expected input:

- `trans`: `(B, 3)`.
- `rot6d`: `(B, 6)`.
- `joints`: `(B, J)`.

Expected output:

- `collision_points`: `(B, M, 3)`.
- `contact_points`: `(B, K, 3)`.
- optional `hand_link_ids`: `(M,)` for debugging and visualization.

### 4.3 Contact Math Module (`contact_math.py`)

Status:
- Completed: aligned-distance computation, chunked object-point processing, and
  `exp(-D / tau)` heatmap conversion.

Design decision:
- Object-side contact prediction must use `contact_points`, not the full hand
  point cloud.
- The previous behavior of querying against all visual-mesh points is not a
  valid long-term design, because it incorrectly allows wrist, forearm, hand
  back, and other non-contact surfaces to dominate the nearest-point query.
- Penetration penalties may continue to use `collision_points`, which can be
  denser and more inclusive than the contact set.

Responsibilities:

- Compute a differentiable object-side contact heatmap from object points,
  object normals, and hand contact points.
- Implement the aligned distance used by GenDexGrasp-style contact matching.

For each object point `v_o` and hand point `v_h`:

```text
dir_oh = normalize(v_o - v_h)
dist = ||v_o - v_h||_2
alignment = exp(gamma * (1 - dot(dir_oh, n_o)))
aligned_dist(v_o, v_h) = alignment * dist
D(v_o, H) = min_h aligned_dist(v_o, v_h)
C(v_o, H) = exp(-D(v_o, H) / tau)
```

Notes:

- Use `torch.cdist` or chunked pairwise distance for memory control.
- Add `eps = 1e-8` before normalization and divisions.
- Prefer an explicit `exp(-D / tau)` heatmap for the first implementation
  because its scale is easy to tune against GRAB `contact_frequency`.
- Do not apply contact loss to `D` directly. `D` has the opposite direction of
  GRAB heatmaps: smaller `D` means stronger contact.

### 4.4 Loss Module (`loss_module.py`)

Status:
- Completed: contact loss, penetration loss, joint-limit loss, joint-prior
  loss, pose-prior loss, weighted total loss, and stronger heatmap weighting
  for touched / high-contact / target-top-k vertices.

The first baseline should include:

- `contact_loss`: weighted MSE or BCE between current and target heatmaps.
- `penetration_loss`: SDF penalty for hand points inside the object.
- `self_collision_loss`: penalty for non-exempt hand-link point pairs that are
  closer than a configured margin.
- `joint_limit_loss`: soft penalty near or outside joint limits.
- `joint_prior_loss`: weak regularizer toward a neutral hand pose.
- `pose_prior_loss`: weak regularizer on global translation and orientation.

Recommended first objective:

```text
L = w_contact * L_contact
  + w_pen * L_penetration
  + w_self_collision * L_self_collision
  + w_joint_limit * L_joint_limit
  + w_joint_prior * L_joint_prior
  + w_pose_prior * L_pose_prior
```

For GRAB, contact supervision is sparse over the mesh. The contact loss should
handle class imbalance by upweighting touched vertices or by sampling a balanced
mix of touched and untouched vertices.

Observed issue from `outputs/offlineBaseline` logs:
- For `s2_apple_eat_1`, sampled GRAB `contact_frequency` values are nonzero on
  all sampled object points, with a broad target distribution rather than a
  sparse high-contact region.
- Plain heatmap MSE can drop substantially while the optimized hand still does
  not visually match a plausible grasp. The optimizer can satisfy the loss by
  matching a broad object-side heatmap field instead of forcing finger pads to
  align with specific contact regions.
- Completed: current contact-loss weighting now emphasizes touched vertices,
  high-contact vertices, and target top-k vertices.
- Completed: candidate selection now considers high-contact recall and top-k
  overlap in addition to weighted total loss.

### 4.5 SDF / Collision Module (`object_sdf.py`)

Status:
- Completed: mesh-path resolution, regular-grid SDF construction, and
  differentiable SDF query with `grid_sample`.
- Not completed: SDF caching by object ID / normalization setting.

Responsibilities:

- Precompute or lazily build an object SDF grid from the object mesh.
- Query SDF values at `hand_points` with differentiable PyTorch operations.
- Cache SDF volumes by object ID and normalization setting.

First implementation can use coarse SDF grids. Precise collision quality is less
important than having a stable penalty that discourages obvious penetration.

### 4.6 Optimizer Loop (`optimizer_loop.py`)

Status:
- Partially completed: single-sample loading, point subsampling, multi-start
  hand initialization, gradient-based optimization, contact-quality-based
  candidate selection, and final artifact export are implemented.
- Not completed: broader experiment/result management and reusable support for
  additional hand-model contact specifications.

Responsibilities:

- Build batches from canonical dataset samples.
- Initialize multiple hand candidates per object/contact map.
- Run gradient-based optimization.
- Select the best candidate by total loss or validation metrics.
- Save metrics, optimized parameters, and visualizations.

Near-term implementation tasks:
- Completed: integrate the geometry-only initialization sampler into
  `optimizer_loop.py` so optimization starts from multiple sampled
  `(trans, rot6d, joints)` candidates instead of the previous fixed single start
  pose.
- Completed: add hand self-collision loss over non-exempt link point pairs.
- Completed: expose loss weights through a CLI array override.
- Completed: use a relaxed-open Shadow Hand seed pose instead of fully straight
  or joint-limit midpoint initialization.
- Completed: refactor the loop so contact supervision uses `contact_points`
  while penetration supervision uses `collision_points`.
- Completed: implement the first hand-specific contact-surface specification
  for the current Shadow Hand URDF.
- Completed: implement a geometry-only initialization sampler that samples
  global hand translation and rotation without using target contact heatmaps.
- Completed: add multiple joint-shape seeds, including relaxed-open,
  half-closed, and pinch-like seeds, so multi-start covers hand shape as well
  as SE(3).
- Completed: select the best candidate using contact-quality metrics such as
  top-k overlap and high-contact recall in addition to weighted total loss.
- Next: add contact-surface specifications for other supported hand models so
  the contact/collision split becomes a reusable hand-model capability rather
  than a Shadow-Hand-only special case.
- Next: evaluate whether the geometry-only sampler needs additional constraints
  on radius, orientation diversity, or candidate count for stable multi-start
  optimization.

Default initialization:

- Sample initial hand poses from geometry only, without access to target
  contact heatmaps or any high-contact supervision.
- Use an object-centered sampling radius defined from object scale, palm
  length, and clearance, so the hand starts outside immediate contact.
- Tile sampled SE(3) candidates across explicit joint-shape seeds. The current
  implementation uses relaxed-open, half-closed, and pinch-like Shadow Hand
  seeds.

The baseline should support multi-start optimization because single-start
gradient descent is likely to get stuck.

## 5. Evaluation and Logging

Status:
- Partially completed: final loss terms, optimization history, `raw_data.npz`,
  `scene_points.ply`, `metadata.json`, and per-candidate contact metrics are
  implemented.
- Not completed: optimization-curve plots and the richer run-directory layout
  described here.

Metrics:

- `contact_mse`: MSE over all evaluated object points.
- `contact_mse_touched`: MSE over vertices with target heatmap greater than 0.
- `topk_overlap`: overlap between top-k predicted and target contact vertices.
- `high_contact_recall`: fraction of high-target-contact vertices that are also
  predicted as high contact.
- `heatmap_correlation`: correlation between predicted and target heatmaps,
  used only as a diagnostic because it does not guarantee grasp plausibility.
- `penetration_mean`: mean penetration depth over hand points.
- `penetration_ratio`: fraction of hand points inside the object.
- `self_collision_loss`: final hand self-collision penalty.
- `joint_limit_violation`: amount outside valid joint limits, if any.
- `final_total_loss`: final weighted objective.

Recent log diagnosis:
- `apple` runs show contact loss decreasing from roughly `0.468` to the
  `0.09-0.13` range, so gradients are reaching the optimizer.
- Many candidates in the same multi-start batch remain near the initial
  `0.468` contact loss, which means only a minority of initial SE(3) candidates
  enter a useful basin.
- Completed: top-k/high-contact metrics are now exported to metadata and used
  for candidate selection experiments.

Visualizations:

- Target GRAB heatmap on object mesh.
- Predicted heatmap on object mesh.
- Error heatmap on object mesh.
- Optimized hand points or hand mesh overlaid with object mesh.
- Optimization curves for each loss term.

Artifacts should be saved under a run directory such as:

```text
outputs/offlineBaseline/<timestamp>/
  config.yaml
  metrics.jsonl
  checkpoints/
  visualizations/
  tensorboard/
```

## 6. Engineering Constraints

1. Keep the optimization loop differentiable in PyTorch.
2. Avoid `pybullet`, `scipy`, or non-differentiable geometry calls inside the
   gradient path.
3. Support batch dimension `B` in core math modules.
4. Use chunking for object-hand pairwise distances when `N * M` is too large.
5. Add numerical stability constants before normalization and division.
6. Separate dataset-specific loading from model/loss code.
7. Treat GRAB format as canonical whenever dataset conventions disagree.

## 7. Implementation Milestones

### Milestone 1: GRAB Data Loader and Visualization

Status: Partially completed.

- Implement a GRAB adapter returning the canonical sample interface.
- Completed.
- Verify that `contact_frequency` aligns with vertices loaded from
  `contact_heatmap.ply`.
- Completed through strict shape checks in the loader.
- Add a script to export target heatmap visualizations for a few samples.
- Not completed. There is still no separate standalone visualization script
  over multiple samples.

### Milestone 2: Contact Math Smoke Test

Status: Completed at module level, but no dedicated smoke-test script exists.

- Implement aligned distance contact prediction from arbitrary hand points.
- Completed.
- Test on synthetic hand points near a GRAB object mesh.
- Not completed as a dedicated scripted test.
- Verify output shape, range, gradients, and memory behavior.
- Partially completed in implementation structure and validation, but not as a
  formal standalone test artifact.

### Milestone 3: Hand FK Integration

Status: Completed for the baseline scope.

- Load the chosen dexterous hand model.
- Completed.
- Produce differentiable hand points from `trans`, `rot6d`, and `joints`.
- Completed.
- Add joint limit handling.
- Completed via parsed joint limits and loss-based regularization.

### Milestone 4: Single-Sample Optimization

Status: Partially completed.

- Optimize one GRAB sequence with multi-start initialization.
- Completed for the current single-sample scope: multi-start initialization,
  multi-joint-seed coverage, and contact-quality-based candidate selection are
  implemented.
- Log contact loss, penetration loss, and predicted heatmap.
- Completed for the current single-sample scope: contact and penetration losses
  are logged, and predicted heatmap tensors are exported.
- Save the best hand parameters and visual overlays.
- Completed for the current single-sample scope: final parameters, combined
  scene point cloud, and contact-quality metrics are exported.

### Milestone 5: Small Benchmark

Status: Not completed.

- Run the baseline on a small set of GRAB objects and sequences.
- Report contact fit, penetration, and stability metrics.
- Use results to decide whether DexGraspNet conversion is useful next.

## 8. Known Risks

- GRAB contact heatmaps are object-side human contact frequencies, not direct
  dexterous hand supervision. The baseline may match contact regions without
  producing a physically natural hand pose.
- Broad GRAB heatmaps can make ordinary heatmap MSE a weak proxy for grasp
  quality. The optimizer may match the average heatmap distribution without
  placing finger pads into a plausible grasp configuration.
- A contact surface that is too narrow can make the hand unable to explain broad
  human contact maps. For Shadow Hand experiments, finger proximal links and
  thumb proximal/middle links should be included or ablated explicitly rather
  than removed silently.
- Multi-start over SE(3) alone is not enough when hand shape matters. The
  initializer needs multiple joint-shape seeds, not just multiple global poses.
- Large GRAB meshes can make pairwise distances expensive; balanced subsampling
  and chunking are required.
- SDF quality may be coarse in the first version; early evaluation should focus
  on detecting severe penetration.
- Aligned distance depends on normal direction and heatmap temperature; both
  need quick ablations.
- Ignoring robot-arm feasibility is acceptable for the first baseline, but the
  resulting grasps should not be interpreted as deployable robot grasps yet.
