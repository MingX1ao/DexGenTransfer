# Dense Contact Plan

Status date: 2026-06-03.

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

## Region-Supervised Dense Affordance Field

The next modeling target is not a hard point-level contact classifier and not
only a region classifier. The target is a dense object-surface affordance field
whose supervision is organized around observed high-contact regions:

```text
given object geometry O and latent contact mode z:
  f(surface point p, local geometry, O, z) -> point-level contact affordance
```

High-contact regions are used to define positive evidence, latent modes, and
training losses. The final artifact must still be a per-surface-point dense
contact affordance map that can be consumed by downstream hand optimization.

This distinction matters because the available heatmaps are sparse observations
of contact, not dense labels of contactability:

- `contact_frequency > 0` is positive evidence that a region was contacted.
- `contact_frequency == 0` means unobserved or weakly supervised, not
  physically ungraspable.
- A single dense-contact region may be only one part of a grasp; true
  graspability often depends on multiple opposing or complementary regions.
- Human-contact data and robot-grasp data carry different embodiment and task
  biases, so the representation should avoid treating either dataset as
  complete ground truth.

Preferred two-level training and prediction structure:

```text
region-level supervision:
  observed high-contact components define positive contact evidence and modes

point-level prediction:
  every queried surface point receives affordance, confidence, and optional mode
```

The first useful version can extract high-contact regions from sparse heatmaps
and learn how those regions relate to the full object shape. The decoder should
then predict a dense affordance field over arbitrary surface queries. In short:

```text
learn from regions, predict points
```

### High-Contact Region Extraction

Construct observed region samples from each object contact heatmap:

- Select top-k or thresholded high-contact vertices from `contact_frequency`.
- Group them into local surface regions with mesh adjacency or kNN connected
  components.
- For each region, collect a fixed-size region point cloud with positions,
  normals, relative coordinates, and optional heatmap weights.
- Keep region metadata such as object id, sample id, region size, heatmap mass,
  centroid, normal statistics, and component connectivity.
- Treat extracted regions as observed positive regions, not as exhaustive
  annotations of all graspable regions.

The extraction should produce region samples suitable for PointNet++ style
encoding while preserving the point-level heatmap target for dense-field
decoding:

```text
global object point cloud -> global shape feature c
high-contact region point cloud -> observed region feature r
surface query points -> dense affordance targets / ranking candidates
```

### CVAE Direction

A conditional VAE is a plausible next model for dense contact affordance because
the same object can support multiple contact regions or grasp modes. The
intended factorization is:

```text
condition encoder:
  PointNet++(whole object point cloud) -> c_global

region encoder:
  PointNet++(each high-contact region point cloud) -> {r_region_j}
  SetEncoder({r_region_j}) -> r_region_set

posterior:
  q(z | r_region_set, c_global)

conditional prior:
  p(z | c_global)

decoder:
  PointNet++ query-local geometry encoder:
    neighborhood(query, object surface) -> q_local

  f(query point, query normal, q_local, c_global, z) -> point affordance, confidence
```

The latent variable `z` should represent a contact region or contact mode under
the given object shape, not object identity alone. The decoder should remain
queryable on arbitrary surface points so that generated regions can be exported
as dense object-side affordance priors.

The immediate model direction should follow the PointNet++ principle rather
than the current global-only PointNet baseline:

```text
query-centered local neighborhoods + relative coordinates -> local geometry
local geometry + region-set contact evidence -> dense affordance
```

The first implementation does not need to be a full PointNet++ segmentation
network. A pragmatic first step is a query-local PointNet++ style module:

- For each query point, gather a fixed-size kNN or radius neighborhood from the
  sampled object surface.
- Express neighbor coordinates relative to the query point.
- Encode `[relative_xyz, neighbor_normal]` with a shared local PointNet and
  max-pool over the neighborhood.
- Feed the resulting `q_local` feature into the affordance decoder together
  with the global object feature and contact latent.

This keeps the model queryable on arbitrary surface points while adding the
local surface geometry that the current decoder lacks. Later extensions can
replace this with full set abstraction / feature propagation layers if needed.

Training should avoid a decoder that only reconstructs a sparse binary mask.
Better supervision options:

- Region reconstruction: generated high-affinity points should match observed
  high-contact regions using Chamfer, soft nearest-neighbor matching, or an
  EMD-style set loss.
- Positive-unlabeled ranking: observed high-contact regions should score higher
  than sampled unobserved regions from the same object by a margin.
- Top-k region recovery: the generated field's top-k surface points should
  overlap or lie near observed high-contact components.
- Point-level affordance calibration: points inside observed high-contact
  regions should receive high scores, while unlabeled points are weak or
  relative constraints rather than hard negatives.
- Smoothness: neighboring mesh or kNN vertices should not receive incoherent
  scores unless the geometry changes sharply.
- Weak negatives: regions far from every observed contact can be down-weighted
  weak negatives, but zero-contact vertices should not be treated as hard
  negatives.
- KL regularization with annealing or free-bits to reduce posterior collapse.

Plain binary cross-entropy over all vertices is a poor default for this stage
because it over-penalizes unobserved but plausible regions and can encourage the
model to reproduce dataset bias instead of learning transferable graspability.

Evaluation should include:

- Same-object and leave-object-out generated-region recovery.
- Coverage of held-out observed high-contact regions by samples from `p(z | O)`.
- Diversity across sampled `z` values on the same object.
- Region-level top-k recall and neighborhood IoU.
- Dense affordance quality on held-out surface points, especially top-k
  recovery of observed contact regions.
- Whether generated priors improve or at least do not degrade the downstream
  hand optimization baseline once integration is attempted.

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
- Conditional VAE over extracted high-contact regions.
- Latent diffusion over `z_contact`, not over raw mesh vertices.
- Occupancy-field style decoder queried at arbitrary surface points.

Preferred direction:

- Encode object geometry and optional motion intent as the condition.
- Encode extracted dense-contact regions as observed contact modes.
- Generate one or more plausible region-conditioned dense contact fields.
- Decode continuously on sampled surface points, independent of mesh vertex
  count.

Outputs:

- Mean contact prior.
- Multiple sampled contact modes.
- Point-level contact affordance and confidence.
- Region-level aggregation for evaluating generated modes.
- Uncertainty or variance field.

Why latent generation instead of raw heatmap generation:

- Raw heatmaps have variable vertex counts and topology.
- Direct diffusion on object vertices risks memorizing object identity.
- A latent contact field can be queried densely and transferred across meshes.
- A latent region model can represent multiple plausible contact modes instead
  of collapsing them into one averaged heatmap, while still decoding to dense
  point-level affordance.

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

Current next research milestone:

1. Done: Extract high-contact region components from GRAB heatmaps.
2. Encode whole-object point clouds and high-contact region point clouds with a
   PointNet++ style backbone.
3. Train a CVAE-style region-conditioned dense affordance model conditioned on
   the whole object.
4. Use region matching, positive-unlabeled ranking, top-k recovery, smoothness,
   and KL losses instead of plain all-vertex BCE.
5. Evaluate generated region coverage, dense point-level affordance quality,
   diversity, and leave-object-out transfer before integrating with
   `code/offline_baseline`.

## Near-Term Work

Current implemented state:

- GRAB contact-map samples and DexGraspNet contact-distance samples load through
  the canonical surface-contact dataset interface and the same
  `train_region_cvae.py` entry point.
- High-contact GRAB vertices can be selected by top-k ratio or absolute
  threshold, grouped into mesh-connected components, sampled as fixed-size
  region point clouds, cached on disk, and exported as qualitative PLY files.
- `GrabContactRegionSetDataset` builds one training example per contact map
  with whole-object points, all retained observed region point clouds, a region
  mask, sampled surface queries, heatmap targets, and explicit batch collation.
- Whole-object and high-contact region point clouds are encoded with a compact
  PointNet++ MSG set-abstraction baseline: farthest-point sampled centers,
  multi-scale radius neighborhoods, relative xyz, per-scale shared local MLPs,
  feature concatenation, and local/global max pooling.
- Query decoding reuses the object MSG hierarchy through feature propagation,
  so dense scores are conditioned on multi-scale local surface geometry without
  recomputing query-local neighborhoods.
- The point-wise affordance decoder is split out as a separate module from the
  CVAE wrapper; the CVAE now composes the object/region encoders, feature
  propagation, posterior/prior heads, and decoder.
- The current CVAE prototype is trainable end to end:

  ```text
  q(z | r_region_set, c_global)
  p(z | c_global)
  f(query_xyz, query_normal, propagated_query_feature, c_global, z)
    -> point affordance logit
  ```

- The training entry point `train_region_cvae.py` saves `metrics.jsonl`,
  `latest.pt`, `best.pt`, and `summary.json`; validation tracks sampled
  affordance loss, KL, optional ranking loss, AUPRC, top-k recall, prediction
  score statistics, positive-vs-unlabeled score gap, and posterior-vs-prior
  decoding difference.
- Region-set extraction now shows build progress and uses a parameter-keyed
  disk cache so repeated training runs do not recompute mesh-connected
  components.
- DexGraspNet training uses a persistent index cache and lazy per-batch region
  construction from sparse closest surface points, avoiding a full eager load of
  the 1M-scale archive.
- Utility code is organized under `utils/datasets/`, `utils/models/`,
  `utils/analysis/`, `utils/common/`, and `utils/training/`.

Known prototype limits:

- The PointNet++ baseline is intentionally compact and pure PyTorch; it uses
  MSG radius grouping and interpolation-based feature propagation, but not a
  full multi-stage segmentation head yet.
- The current objective is still the main unresolved component. Weighted BCE +
  KL + optional mean-score ranking has not yet produced convincing dense
  region recovery on held-out objects.
- Validation is sampled and cheap; it does not yet evaluate dense generated
  region coverage, latent diversity, or downstream hand-optimization impact.
- DexGraspNet sparse closest-point supervision is now available for large-scale
  training, but it is still using the current placeholder soft distance target.

Next development target:

```text
PointNet++ MSG baseline + revised supervision objective -> useful dense affordance fields
```

Next implementation / experiment tasks:

1. Review recent contact-affordance, contact-map generation, and grasp-prior
   papers before making the next loss change.
2. Adjust the loss / supervision objective based on that literature review.
   - Keep this step deliberately open until the short literature pass is done.
3. Replace region-set mean pooling with a stronger set encoder if the loss
   revision still leaves the region condition underused.
   - Include region metadata such as centroid, radius, heatmap mass, and peak.
   - Prefer a small attention or DeepSets block before considering heavier
     transformer-style encoders.
4. Re-run controlled CPU/GPU training sweeps on small but repeatable splits.
   - Record whether loss, KL, AUPRC, top-k recall, score std, and
     positive-vs-unlabeled gap are finite, non-degenerate, and stable across
     seeds.
   - Compare `random-sample` and `leave-object-out` splits before drawing
     conclusions about transfer.
5. Inspect collapse and calibration failure modes.
   - Watch for near-zero KL, constant logits, all-positive predictions, or
     unchanged top-k recall.
   - Tune KL weight, positive weighting, query sampling ratio, and ranking
     weight before adding model capacity.
6. Add diagnostics only when they answer a concrete failure mode.
   - Done: extended `metrics.jsonl` with prediction mean/std,
     positive-vs-unlabeled score gap, and posterior-vs-prior decoding
     difference.
   - Done: added dense full-surface affordance export through
     `infer_region_cvae.py`.
   - Useful next diagnostics are per-sample top-k recall and batch export over
     held-out validation samples.

### ContactCVAE Collapse Diagnostic Ladder

Context as of 2026-06-03:

- The Contact2Grasp-style ContactCVAE and the region CVAE both showed nearly
  constant outputs in short full training runs.
- The min-max output normalization experiment did not fix collapse and was
  reverted.
- Single-sample ContactCVAE overfit tests show that the dataset path, target
  construction, decoder, and gradients are functional. The remaining question
  is whether the full-run collapse is mostly undertraining, supervision
  imbalance, latent/KL pressure, or a model/object-conditioning issue.

Diagnostic experiments should be run in order, changing one axis at a time.

#### A. Single-Sample Overfit Sanity Check

Status: done.

Purpose:

- Prove the model can memorize one contact map before changing full-data
  training.
- Remove confounders from data size, split difficulty, and latent sampling
  noise.

Settings:

- `--sample-indices 0`
- `--target-mode binary-topk`
- `--target-topk-ratio 0.05`
- `--kl-weight 0`
- `--train-latent-mode mean`
- Compare `--positive-point-ratio 0.5` and `0.0`.

Observed:

- Balanced sampling (`positive_point_ratio=0.5`) overfits quickly by AUPRC,
  loss, score std, and positive-vs-unlabeled score gap.
- Uniform sampling (`positive_point_ratio=0.0`) also overfits, but more slowly
  because only about 5% of sampled points are positive.
- Top-k recall is capped by the sampled positive count. With
  `positive_point_ratio=0.5`, recall@5% is capped around `0.095`, so AUPRC,
  loss, score std, and positive-vs-unlabeled gap are more useful diagnostics.

Conclusion:

- Collapse is not caused by a broken ContactCVAE forward path, loss wiring, or
  target indexing.

#### B. 300-Epoch Unchanged Full ContactCVAE Baseline

Status: next.

Purpose:

- Test the simplest hypothesis: 20 epochs may be too short for the current
  ContactCVAE baseline.

Settings:

- Keep the same configuration as the latest short full ContactCVAE baseline.
- Change only the training length to `--epochs 300`.
- Keep the same split mode, target mode, point sampling, KL weight, latent
  sampling mode, optimizer, and model dimensions.

Primary comparisons:

- Compare metrics at epochs `20`, `50`, `100`, `200`, and `300`.
- Compare against the existing short runs under
  `outputs/dense_contact/train_contact_cvae`.
- Track `val_auprc`, `val_topk_recall`, posterior/prior score std,
  positive-vs-unlabeled score gap, and posterior-vs-prior score difference.

Success criterion:

- Outputs stop being constant after epoch 20 and score std / positive gap grow
  steadily while validation AUPRC or top-k recall improves.

Failure criterion:

- Outputs remain near-constant through 300 epochs, or improve only on training
  while validation still has no usable top-k separation.

#### C. Full Training With Binary Top-k Targets

Status: queued after B.

Purpose:

- Isolate whether raw soft `contact_frequency` targets are too weak or too
  averaged for stable full-data ContactCVAE training.

Settings:

- Use the full train/validation split, not `--sample-indices`.
- Use `--target-mode binary-topk --target-topk-ratio 0.05`.
- Start with paper-style uniform point sampling:
  `--positive-point-ratio 0.0`.
- Keep stochastic latent training and the default KL weight unless B proves
  that these alone are the main failure.
- Train for 300 epochs.

Readout:

- If binary targets train while soft-frequency targets collapse, the immediate
  issue is supervision scale / target ambiguity rather than model capacity.
- If both collapse, move to latent/KL and sampling diagnostics.

#### D. Latent Sampling and KL Pressure Sweep

Status: queued after B/C.

Purpose:

- Determine whether stochastic posterior sampling, KL regularization, or
  posterior-prior matching pressure is pushing the model toward an average
  contact map.

Controlled variants:

- `--train-latent-mode mean --kl-weight 0`
- `--train-latent-mode sample --kl-weight 0`
- `--train-latent-mode sample --kl-weight 1e-4`
- `--train-latent-mode sample --kl-weight 1e-3`

Preferred target for this sweep:

- Use the best-performing target from B/C.

Readout:

- If mean-latent full training works but sample-latent fails, the
  reparameterization noise is too strong for the current decoder/object
  conditioning.
- If KL > 0 collapses but KL = 0 works, add KL annealing, free bits, or delay
  prior matching until reconstruction is stable.
- If posterior decoding works but prior decoding remains constant, the problem
  is prior learning rather than dense reconstruction.

#### E. Sampling and Positive-Unlabeled Loss Balance

Status: queued after C/D.

Purpose:

- Check whether the optimizer receives too little positive signal under
  uniform point sampling, especially for binary top-k targets.

Controlled variants:

- `--positive-point-ratio 0.0`
- `--positive-point-ratio 0.25`
- `--positive-point-ratio 0.5`
- Optional positive BCE weighting after sampling effects are understood.

Important metric note:

- Positive oversampling changes the positive count in sampled validation
  batches and can cap or distort `topk_recall`. Use AUPRC, score std,
  positive-vs-unlabeled score gap, and full-surface exports when comparing
  oversampled runs.
- If oversampling is used for training, prefer evaluating on uniform or
  full-surface samples to avoid judging the model on the sampler distribution.

Decision rule:

- If oversampling fixes optimization but uniform evaluation remains useful,
  keep balanced training sampling and add a separate uniform/full-surface
  validation path.
- If oversampling only improves sampled metrics but not full-surface recovery,
  treat it as a diagnostic tool rather than the final objective.

#### F. Model/Conditioning Check

Status: only after B-E.

Purpose:

- Escalate to architecture changes only if longer training, target choice,
  latent/KL settings, and sampling balance do not explain collapse.

Candidate checks:

- Increase decoder/local/global feature dimensions.
- Add stronger local geometry features or PointNet++ feature propagation to the
  ContactCVAE baseline.
- Compare posterior reconstruction against prior generation separately.
- Export full-surface heatmaps from selected validation samples and inspect
  whether errors are object-global averages, misplaced local regions, or overly
  broad contact blobs.

Note: the current encoder is now a PointNet++ MSG baseline with feature
propagation to arbitrary query points, but not a full multi-stage segmentation
architecture.

Do not modify `code/offline_baseline` until the dense prior is demonstrably
useful on held-out samples.
