# Dense Contact Plan

Status date: 2026-05-20.

This directory tracks the next research direction after
`code/offline_baseline`: learning a transferable representation of sparse
object-surface contact from the current GRAB contact-map dataset and the
DexGraspNet raw-distance dump.

## Motivation

The current offline baseline optimizes a hand pose against an object-side
contact heatmap. The bottleneck is the supervision itself:

- Contact maps live on high-dimensional object meshes.
- Observed contacts occupy limited surface regions and are sparse.
- The optimizer is pulled toward those sparse regions even when other local
  surface regions may be equally contactable.
- GRAB heatmaps are human-object contact frequencies, not direct robot-hand
  reachability labels.
- DexGraspNet raw distances are geometric supervision, but they are sparse at
  the hand-candidate level and need aggregation before they become a dense
  surface prior.

The working hypothesis for this directory is:

```text
contact is not coupled to object identity alone;
contact is coupled to local object surface geometry, task context, and hand feasibility.
```

The goal is to turn high-dimensional object-contact pairs into a lower
dimensional surface-contact representation that preserves where contact tends
to occur, how confident that signal is, and which local regions are preferred
relative to other regions on the same object.

## Target Output

Given an object mesh or dense object surface samples, produce a dense contact
prior:

```text
surface point / local patch -> contact affinity, confidence, optional contact mode
```

The output should be usable by the existing optimization baseline as a target
or prior heatmap:

```text
learned contact prior + hand feasibility losses -> optimized hand pose
```

The first useful artifact should be a dense per-surface-point representation
that can rank, smooth, and weight contact regions, not a full generative hand
pose model.

## Data Sources

### GRAB

Semantic supervision source:

```text
data/contactmap/GRAB/
```

README takeaways:

- This folder exports object-side contact heatmaps from contact labels already
  stored in GRAB sequence `.npz` files.
- Inputs can be extracted GRAB folders or `grab__*.zip` files under
  `--grab-path`.
- The mesh geometry comes from `contact_meshes.zip`; the contact labels alone
  are not enough to write a colored `.ply`.
- Each sequence export is grouped as
  `<out-path>/<object>/<subject_sequence>/`.
- The exported `contact_stats.npz` stores `contact_count`,
  `contact_frequency`, `dominant_contact_id`, `touched_vertex_mask`, and
  `label_counts_per_vertex`.
- The source `.npz` already contains `contact.object` and `contact.body`
  labels; `contact.object > 0` is the observed object-side contact signal.

GRAB provides object meshes, normals, `contact_frequency`, motion intent, and
contact-part metadata. It is useful as a human-contact prior and as a
cross-domain reference.

### DexGraspNet

Primary geometry supervision source:

```text
data/contactmap/DexGraspNet/contact_distance_npz/
```

Local working copy and full archive:

```text
data/contactmap/DexGraspNet/
/mnt/ceph2/wjh/dataset/dexGraspNet/contact_distance_npz/
```

The local dump currently contains `26775` `grasp_*.npz` files across `5355`
object instances. The per-object grasp count is uneven, and many instances only
have a small handful of grasps in this dump, so treat it as a partial slice of
the full DexGraspNet corpus, not the full 1.32M release.

README takeaways:

- The active generator saves raw geometric distances, not thresholded contact
  maps.
- Each grasp `npz` stores hand contact points, closest object surface points,
  raw distances, closest face indices, and a per-vertex minimum-distance field
  used only for visualization.
- `ply` files are optional inspection artifacts; the `.npz` files are the
  authoritative outputs.
- No threshold is applied in the generation step, so any contact label must be
  defined later.

Each `grasp_*.npz` stores:

- `hand_contact_points`: hand candidate points in world coordinates.
- `closest_points_on_object`: closest object-surface points for those hand
  candidates.
- `contact_distances`: raw Euclidean hand-to-surface distances.
- `closest_face_indices`: nearest object triangle for each hand candidate.
- `vertex_distance_min`: sparse per-vertex visualization field.
- `scale`, `grasp_index`, `object_code`, `category`, `source`, `instance_id`.

Important script notes:

- The `.npz` arrays are the authoritative outputs.
- The `.ply` files are only a visualization copy.
- The PLY is a sparse nearest-vertex projection of the raw distances, so
  patchiness and many `nan` / `inf` entries are expected.
- The current generation script is consistent with the repo README; the PLY
  looking strange does not by itself indicate a bug.

## Data Assumptions

Each source should be interpreted with its own supervision semantics:

- GRAB: `contact_frequency > 0` is positive evidence of observed contact, but
  `contact_frequency == 0` is not a reliable negative label.
- DexGraspNet: `contact_distances` are geometric distances. A contact label must
  be defined later by thresholding, soft weighting, or aggregation across
  grasps.

## More Dataset

Download DexYCB, OakInk and OakInKv2. Make an GRAB-like conatct dataset of both of them. Waiting to be downloaded.

## Stage 1: Local Surface Contact Representation

First build a simple supervised model on surface patches and dense surface
queries:

```text
local surface patch -> contact affinity and confidence
```

Candidate input features:

- Query point position in an object-normalized coordinate frame.
- Query normal.
- Local neighborhood points expressed in a tangent or query-centered frame.
- Local PCA/curvature features.
- Object scale and optional global object embedding.
- Optional motion intent embedding for GRAB.
- Optional object-category embedding for DexGraspNet.

Candidate model:

- PointNet-style local patch encoder plus MLP decoder.
- Keep the first version small and deterministic.
- Avoid object-level heatmap diffusion at this stage.
- Prefer representations that can score relative preference between regions,
  not only absolute binary contact.

Training targets:

- Positive contact regions from `contact_frequency > 0` on GRAB.
- Soft contact affinity or distance-to-contact signal on DexGraspNet.
- Relative preference between touched and untouched regions on the same object.
- Optional top-k ranking loss inside each sample.
- Optional surface smoothness regularization over mesh edges or kNN graph.
- Optional multi-grasp aggregation loss for object-level affordance fields.

Loss design:

- Treat positives as reliable.
- Treat zero-contact vertices as unlabeled or weak negatives.
- Use balanced positive/unlabeled sampling.
- Prefer losses that encourage separation and ranking of contactable regions
  over plain MSE on all vertices.
- For DexGraspNet, prefer soft distance-to-contact weighting over a hard binary
  label when possible.

Evaluation splits:

- Same-object, different-sequence split.
- Leave-subject-out split.
- Leave-object-out split.
- Optional leave-intent-out split if intent conditioning is used.

Metrics:

- AUPRC for touched-region separation.
- Top-k recall against observed contacts.
- Top-k overlap with target heatmaps.
- Heatmap correlation.
- Geodesic or surface-neighborhood IoU for high-contact regions.

Baseline comparisons:

- Raw GRAB heatmap smoothing over mesh geodesic/kNN neighborhoods.
- Simple MLP over hand-designed geometry features.
- Object/category average heatmap where meaningful.
- DexGraspNet thresholded distance field with direct surface aggregation.

Decision criterion:

- If leave-object-out performance is meaningful, local geometry carries useful
  and transferable contact structure.
- If same-object works but leave-object-out fails, the representation is likely
  encoding object-specific memorization rather than reusable contact structure.

## Stage 2: Latent Contact Field

After Stage 1 establishes a usable representation, learn a lower dimensional
generative contact representation.

Target factorization:

```text
z_surface = local or global surface geometry latent
z_contact = contact mode / task / demonstration latent
decoder(surface point, z_surface, z_contact) -> dense contact field
```

Candidate models:

- Conditional VAE over contact fields.
- Latent diffusion over `z_contact`, not over raw mesh vertices.
- Occupancy-field style decoder queried at arbitrary surface points.

Preferred direction:

- Encode object geometry and optional motion intent.
- Generate one or more plausible dense contact fields.
- Decode continuously on sampled surface points, independent of mesh vertex
  count.

Outputs:

- Mean contact prior.
- Multiple sampled contact modes.
- Uncertainty or variance field.

Why latent generation instead of raw heatmap generation:

- Raw heatmaps have variable vertex counts and topology.
- Direct diffusion on object vertices risks memorizing object identity.
- A latent contact field can be queried densely and transferred across meshes.

## Stage 3: Integration With Offline Optimization

Use the learned dense contact prior inside `code/offline_baseline`.

Possible integration modes:

1. Replace the sparse GRAB target heatmap with the learned dense contact prior.
2. Fuse observed sparse heatmap and learned dense prior:

   ```text
   target = alpha * observed_heatmap + (1 - alpha) * learned_prior
   ```

3. Use the learned prior as a soft attraction term while keeping hand
   feasibility losses unchanged.
4. Weight optimization by confidence so uncertain generated regions do not
   become strong false negatives.

Evaluation:

- Compare optimized pose quality against the original sparse target heatmap.
- Measure contact metrics, penetration, self-collision, and joint-limit
  violation.
- Add qualitative surface visualizations for target, prediction, generated
  prior, and error.

## Risks

- GRAB contact maps describe human contact, not dexterous robot contact.
- Zero-contact labels are not true negatives.
- Motion intent can dominate geometry if not controlled.
- Object identity leakage can make same-object metrics look good while
  cross-object transfer fails.
- Dense priors may encourage broad, weak contact unless top-k or confidence
  structure is preserved.
- Local geometry alone may be insufficient for handles, tools, and task-driven
  affordances.

## First Implementation Milestone

Build a standalone Stage 1 prototype in this directory:

1. Load GRAB contact-map samples through the existing canonical dataset format.
2. Build a sample-level query dataset for surface points.
3. Construct local patches on GPU from object vertices and normals.
4. Train a small local patch contact representation model on GRAB contact
   regions.
5. Evaluate same-object and leave-object-out top-k contact recovery.
6. Export dense predicted heatmaps for a few samples for visual inspection.
7. Add DexGraspNet distance supervision only after the GRAB training loop is
   stable and useful.

Do not modify `code/offline_baseline` until the dense prior is demonstrably
useful on held-out samples.
