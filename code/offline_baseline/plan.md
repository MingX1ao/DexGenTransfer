# Project Plan: Offline Differentiable Dexterous Grasp Baseline from Contact Maps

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

Responsibilities:

- Enumerate GRAB sequence folders.
- Load `contact_heatmap.ply`, `contact_stats.npz`, and `summary.json`.
- Return the canonical sample interface.
- Support deterministic point subsampling.
- Normalize object coordinates if needed, while preserving enough metadata to
  map optimized results back to the original coordinate frame.

### 4.2 Kinematics Module (`kinematics_module.py`)

Responsibilities:

- Load hand assets from `data/HandsAndObejects/hands`.
- Convert `trans`, `rot6d`, and `joints` into world-space hand points.
- Use differentiable forward kinematics for the selected hand model.
- Return both dense hand surface points and sparse contact candidate points if
  the hand asset provides them.

Asset-path convention:

- Treat `data/HandsAndObejects/hands` as the root directory for hand URDF and
  related hand assets.
- Resolve specific URDF paths relative to the repository root.

Expected input:

- `trans`: `(B, 3)`.
- `rot6d`: `(B, 6)`.
- `joints`: `(B, J)`.

Expected output:

- `hand_points`: `(B, M, 3)`.
- optional `hand_link_ids`: `(M,)` for debugging and visualization.

### 4.3 Contact Math Module (`contact_math.py`)

Responsibilities:

- Compute a differentiable object-side contact heatmap from object points,
  object normals, and hand points.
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

The first baseline should include:

- `contact_loss`: weighted MSE or BCE between current and target heatmaps.
- `penetration_loss`: SDF penalty for hand points inside the object.
- `joint_limit_loss`: soft penalty near or outside joint limits.
- `joint_prior_loss`: weak regularizer toward a neutral hand pose.
- `pose_prior_loss`: weak regularizer on global translation and orientation.

Recommended first objective:

```text
L = w_contact * L_contact
  + w_pen * L_penetration
  + w_joint_limit * L_joint_limit
  + w_joint_prior * L_joint_prior
  + w_pose_prior * L_pose_prior
```

For GRAB, contact supervision is sparse over the mesh. The contact loss should
handle class imbalance by upweighting touched vertices or by sampling a balanced
mix of touched and untouched vertices.

### 4.5 SDF / Collision Module (`object_sdf.py`)

Responsibilities:

- Precompute or lazily build an object SDF grid from the object mesh.
- Query SDF values at `hand_points` with differentiable PyTorch operations.
- Cache SDF volumes by object ID and normalization setting.

First implementation can use coarse SDF grids. Precise collision quality is less
important than having a stable penalty that discourages obvious penetration.

### 4.6 Optimizer Loop (`optimizer_loop.py`)

Responsibilities:

- Build batches from canonical dataset samples.
- Initialize multiple hand candidates per object/contact map.
- Run gradient-based optimization.
- Select the best candidate by total loss or validation metrics.
- Save metrics, optimized parameters, and visualizations.

Default initialization:

- Place the hand around the object bounding sphere or bounding box.
- Sample several global rotations around high-contact regions.
- Initialize joints near a neutral or half-closed hand pose.

The baseline should support multi-start optimization because single-start
gradient descent is likely to get stuck.

## 5. Evaluation and Logging

Metrics:

- `contact_mse`: MSE over all evaluated object points.
- `contact_mse_touched`: MSE over vertices with target heatmap greater than 0.
- `topk_overlap`: overlap between top-k predicted and target contact vertices.
- `penetration_mean`: mean penetration depth over hand points.
- `penetration_ratio`: fraction of hand points inside the object.
- `joint_limit_violation`: amount outside valid joint limits, if any.
- `final_total_loss`: final weighted objective.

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

- Implement a GRAB adapter returning the canonical sample interface.
- Verify that `contact_frequency` aligns with vertices loaded from
  `contact_heatmap.ply`.
- Add a script to export target heatmap visualizations for a few samples.

### Milestone 2: Contact Math Smoke Test

- Implement aligned distance contact prediction from arbitrary hand points.
- Test on synthetic hand points near a GRAB object mesh.
- Verify output shape, range, gradients, and memory behavior.

### Milestone 3: Hand FK Integration

- Load the chosen dexterous hand model.
- Produce differentiable hand points from `trans`, `rot6d`, and `joints`.
- Add joint limit handling.

### Milestone 4: Single-Sample Optimization

- Optimize one GRAB sequence with multi-start initialization.
- Log contact loss, penetration loss, and predicted heatmap.
- Save the best hand parameters and visual overlays.

### Milestone 5: Small Benchmark

- Run the baseline on a small set of GRAB objects and sequences.
- Report contact fit, penetration, and stability metrics.
- Use results to decide whether DexGraspNet conversion is useful next.

## 8. Known Risks

- GRAB contact heatmaps are object-side human contact frequencies, not direct
  dexterous hand supervision. The baseline may match contact regions without
  producing a physically natural hand pose.
- Large GRAB meshes can make pairwise distances expensive; balanced subsampling
  and chunking are required.
- SDF quality may be coarse in the first version; early evaluation should focus
  on detecting severe penetration.
- Aligned distance depends on normal direction and heatmap temperature; both
  need quick ablations.
- Ignoring robot-arm feasibility is acceptable for the first baseline, but the
  resulting grasps should not be interpreted as deployable robot grasps yet.
