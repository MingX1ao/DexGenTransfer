# Dense Contact

This directory contains the Stage 1 prototype for learning region-supervised
dense object-surface contact affordance priors.

The current implementation focuses on GRAB contact-map supervision and trains a
region-conditioned CVAE:

```text
whole object + all high-contact regions from one contact map + surface queries
  -> dense affordance logits
```

The model does not generate hand poses and does not run hand optimization. Its output is intended to become a dense per-surface-point contact prior for later integration.

## Current Structure

- `train_region_cvae.py`: region-conditioned dense affordance CVAE training entry point.
- `infer_region_cvae.py`: dense full-surface affordance export from a trained checkpoint.
- `export_grab_contact_regions.py`: qualitative PLY export for checking extracted high-contact regions.
- `utils/datasets/`: GRAB/DexGraspNet loaders and dataset wrappers.
- `utils/models/`: PointNet-style encoders and CVAE skeletons.
- `utils/analysis/`: dense evaluation and high-contact region extraction.
- `utils/common/`: metrics, sampling helpers, and validation utilities.

## Data Paths

- GRAB exports: `data/contactmap/GRAB/data_extract`
- DexGraspNet raw distances: `data/contactmap/DexGraspNet/contact_distance_npz`

Only GRAB is currently used by the training scripts. DexGraspNet loaders are
kept for later distance-supervision training.

## Training

Run commands from the repository root.

Current region-conditioned CVAE entry point:

```bash
python code/dense_contact/train_region_cvae.py \
  --device cuda \
  --epochs 20 \
  --batch-size 8 \
  --region-cache-dir outputs/dense_contact/cache/grab_region_sets \
  --object-point-count 2048 \
  --max-regions-per-sample 8 \
  --region-point-count 256 \
  --query-point-count 2048 \
  --positive-query-ratio 0.5 \
  --far-query-ratio 0.25 \
  --local-neighbor-count 32 \
  --topk-ratio 0.05 \
  --min-region-vertices 8
```

Important parameters:

- `--topk-ratio`: fraction of object vertices selected from positive
  `contact_frequency > 0` vertices when extracting high-contact regions.
- `--min-region-vertices`: minimum mesh-connected high-contact component size.
- `--region-cache-dir`: disk cache for extracted high-contact region sets.
  Cache keys include the sample path and extraction parameters, so changing
  `--topk-ratio`, `--threshold`, or `--min-region-vertices` creates separate
  cache entries.
- `--object-point-count`: sampled whole-object points per contact-map example.
- `--max-regions-per-sample`: maximum high-contact components kept from one
  contact map after sorting by heatmap mass.
- `--region-point-count`: sampled points per high-contact region.
- `--query-point-count`: sampled surface points decoded into dense affordance
  logits.
- `--positive-query-ratio`: fraction of query samples drawn from extracted
  high-contact regions.
- `--far-query-ratio`: fraction of query samples drawn from zero-contact points
  far from extracted high-contact regions; these are weak negatives, not hard
  impossibility labels.
- `--local-neighbor-count`: number of sampled object points used by the
  query-local PointNet++ style geometry encoder.
- `--kl-weight`: KL weight between posterior and object-conditioned prior.
- `--positive-weight`: BCE weight applied to positive query points.
- `--ranking-weight`: optional positive-unlabeled ranking loss weight.

## Inference / Validation Export

Export dense affordance scores for every vertex of one GRAB sample:

```bash
python code/dense_contact/infer_region_cvae.py \
  --checkpoint outputs/dense_contact/train_region_cvae/<run>/best.pt \
  --sample-index 0 \
  --device cuda \
  --decode-mode posterior \
  --output-dir outputs/dense_contact/infer_region_cvae
```

The export folder contains:

- `affordance_heatmap.ply`: full object point cloud colored by predicted affordance.
- `affordance.npz`: points, normals, faces, predicted affordance, target heatmap,
  and region vertex indices.
- `metadata.json`: sample ids, model/config details, region metadata, and dense
  validation metrics.

## Region Export

Use this only to inspect whether the current high-contact region rule is
reasonable for a GRAB sample.

```bash
python code/dense_contact/export_grab_contact_regions.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --sample-index 0 \
  --topk-ratio 0.05 \
  --min-region-vertices 8 \
  --max-regions 8 \
  --output-dir outputs/dense_contact/region_exports
```

The export folder contains `regions_combined.ply`, `heatmap_reference.ply`,
one `region_XX.ply` per selected region, and `metadata.json`.

Important parameters:

- `--sample-index`: GRAB sample index to export.
- `--topk-ratio`: fraction of positive `contact_frequency > 0` vertices
  selected by descending contact frequency.
- `--threshold`: optional absolute contact-frequency cutoff; when set it
  replaces top-k selection while still excluding zero-contact vertices.
- `--min-region-vertices`: minimum mesh-connected high-contact component size.
- `--max-regions`: optional cap after sorting regions by heatmap mass.
- `--output-dir`: root directory for the sample export folder.

## Model

`RegionConditionedAffordanceCVAE` uses:

1. A placeholder PointNet-style encoder for whole-object points.
2. A placeholder PointNet-style encoder applied to each high-contact region,
   followed by masked pooling over the region set from the same contact map.
3. A posterior `q(z | r_region_set, c_global)`.
4. An object-conditioned prior `p(z | c_global)`.
5. A query-local PointNet++ style encoder that gathers nearest sampled object
   points around each query and encodes relative coordinates plus normals.
6. A query decoder for dense point-level affordance logits.

The first training loss uses positive-unlabeled roles:

```text
strong BCE on high-contact region positives
+ weak BCE on far zero-contact points
+ very weak BCE on other unlabeled points
+ KL(q || p)
+ optional positive-unlabeled ranking hook
```

Validation also records prediction score mean/std, positive-vs-unlabeled score
gap, and deterministic posterior-vs-prior decoding difference to catch collapse
and calibration failures early.

`contact_frequency > 0` is treated as positive evidence of observed contact. Zero-frequency vertices are weak/unlabeled negatives, not guaranteed true negatives.

## Outputs

Each run writes:

- `metrics.jsonl`: per-epoch train/validation metrics.
- `latest.pt`: checkpoint from the latest completed epoch.
- `best.pt`: checkpoint with the best validation top-k recall.
- `summary.json`: final run summary and paths.

The default output root is:

```text
outputs/dense_contact/train_region_cvae
```

## Performance Notes

- Model inputs use per-object bbox center/scale normalization; exported PLY/NPZ
  files keep original object coordinates and record normalization parameters.
- Region extraction happens when `GrabContactRegionSetDataset` builds one
  region-set example per contact map. The dataset shows a build progress bar
  and caches extracted region vertex indices under `--region-cache-dir`.
- Use `--max-train-samples` and `--max-val-samples` for small debugging runs.
- The current encoder is a placeholder and is expected to be replaced by a
  standard PointNet++ backend later.
