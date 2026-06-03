# Dense Contact

This directory contains the Stage 1 prototype for learning region-supervised
dense object-surface contact affordance priors.

The current implementation supports GRAB contact-map supervision and
DexGraspNet contact-distance supervision through the same region-conditioned
CVAE training entry point:

```text
whole object + all high-contact regions from one contact map + surface queries
  -> dense affordance logits
```

The model does not generate hand poses and does not run hand optimization. Its output is intended to become a dense per-surface-point contact prior for later integration.

This directory also contains a Contact2Grasp-style ContactCVAE baseline:

```text
object point cloud O + contact map C -> q(z | O, C)
object point cloud O + z ~ N(0, I) -> generated contact map C'
```

This baseline intentionally skips high-contact region sets, feature
propagation, and a learned object-conditioned prior. It is meant as a simpler
paper-style baseline before making the region-conditioned objective more
complex.

## Current Structure

- `train_region_cvae.py`: region-conditioned dense affordance CVAE training entry point.
- `train_contact_cvae.py`: Contact2Grasp-style full contact-map CVAE training entry point.
- `infer_region_cvae.py`: dense full-surface affordance export from a trained checkpoint.
- `infer_contact_cvae.py`: dense full-surface contact-map export from a ContactCVAE checkpoint.
- `export_grab_contact_regions.py`: qualitative PLY export for checking extracted high-contact regions.
- `utils/datasets/`: GRAB/DexGraspNet loaders and dataset wrappers.
- `utils/models/`: PointNet++ style encoders and CVAE skeletons.
- `utils/analysis/`: dense evaluation and high-contact region extraction.
- `utils/common/`: metrics, sampling helpers, and validation utilities.

## Data Paths

- GRAB exports: `data/contactmap/GRAB/data_extract`
- DexGraspNet raw distances, local slice:
  `data/contactmap/DexGraspNet/contact_distance_npz`
- DexGraspNet raw distances, full archive:
  `/mnt/ceph2/wjh/dataset/dexGraspNet/contact_distance_npz`

`--grab-root` accepts either a GRAB export root or a DexGraspNet
`contact_distance_npz` root. DexGraspNet samples are loaded lazily per batch;
the first run builds an index cache under
`outputs/dense_contact/cache/dex_indices`.

## Training

Run commands from the repository root.

Current region-conditioned CVAE entry point:

```bash
python code/dense_contact/train_region_cvae.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --epochs 20 \
  --batch-size 8 \
  --region-cache-dir outputs/dense_contact/cache/grab_region_sets \
  --object-point-count 2048 \
  --max-regions-per-sample 8 \
  --region-point-count 256 \
  --query-point-count 2048 \
  --topk-ratio 0.05 \
  --min-region-vertices 8 \
  --device cuda 
```

RegionCVAE single-sample overfit diagnostic:

```bash
/data/home/wjh/miniforge3/envs/GripperHandAdapter/bin/python code/dense_contact/train_region_cvae.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --output-root outputs/dense_contact/overfit_region_cvae_A \
  --region-cache-dir outputs/dense_contact/cache/grab_region_sets \
  --sample-indices 0 \
  --epochs 300 \
  --batch-size 1 \
  --num-workers 0 \
  --object-point-count 2048 \
  --region-point-count 256 \
  --query-point-count 2048 \
  --positive-query-ratio 0.5 \
  --max-regions-per-sample 8 \
  --topk-ratio 0.05 \
  --kl-weight 0 \
  --train-latent-mode mean \
  --learning-rate 1e-3 \
  --device cuda
```

This uses the same region-set sample and sampled points for train and
validation, disables KL, and removes latent sampling noise so the region model
must be able to memorize one dense query target before testing full-data
generalization.

Contact2Grasp-style ContactCVAE baseline:

```bash
python code/dense_contact/train_contact_cvae.py \
  --contact-root data/contactmap/GRAB/data_extract \
  --output-root outputs/dense_contact/train_contact_cvae \
  --epochs 20 \
  --batch-size 32 \
  --point-count 2048 \
  --positive-point-ratio 0.0 \
  --split-mode leave-object-out \
  --device cuda
```

For long ContactCVAE runs on a machine with enough GPU memory, preload the
sampled train/validation tensors once and keep them on the training GPU:

```bash
/data/home/wjh/miniforge3/envs/GripperHandAdapter/bin/python code/dense_contact/train_contact_cvae.py \
  --contact-root data/contactmap/GRAB/data_extract \
  --output-root outputs/dense_contact/train_contact_cvae \
  --epochs 300 \
  --batch-size 256 \
  --num-workers 12 \
  --point-count 2048 \
  --positive-point-ratio 0.5 \
  --cache-dataset-device cuda \
  --split-mode leave-object-out \
  --device cuda:0
```

The cache is built from the currently configured sampled points and target mode.
It avoids repeated PLY/NPZ parsing and per-epoch CPU sampling. With
`--cache-dataset-device cuda`, DataLoader workers are disabled internally
because CUDA tensors should stay in the main training process.

The same argument is also available as `--grab-root` for compatibility with
existing scripts.

Single-sample overfit diagnostic A:

```bash
/data/home/wjh/miniforge3/envs/GripperHandAdapter/bin/python code/dense_contact/train_contact_cvae.py \
  --contact-root data/contactmap/GRAB/data_extract \
  --output-root outputs/dense_contact/overfit_contact_cvae_A \
  --sample-indices 0 \
  --epochs 300 \
  --batch-size 1 \
  --num-workers 0 \
  --point-count 2048 \
  --positive-point-ratio 0.5 \
  --kl-weight 0 \
  --train-latent-mode mean \
  --bce-weight 0.5 \
  --dice-weight 0.5 \
  --learning-rate 1e-3 \
  --device cuda
```

This uses the same dataset index and sampled points for train and validation,
keeps the default soft-frequency contact target, and disables KL so the
posterior path must be able to memorize one contact map before testing harder
settings. `--train-latent-mode mean` removes reparameterization noise for this
overfit diagnostic; omit it to keep stochastic ContactCVAE training.

Full DexGraspNet training example for a server run:

```bash
/data/home/wjh/miniforge3/envs/GripperHandAdapter/bin/python code/dense_contact/train_region_cvae.py \
  --grab-root /mnt/ceph2/wjh/dataset/dexGraspNet/contact_distance_npz \
  --output-root outputs/dense_contact/train_region_cvae_dex \
  --region-cache-dir outputs/dense_contact/cache/dex_region_sets \
  --epochs 20 \
  --batch-size 8 \
  --num-workers 16 \
  --object-point-count 2048 \
  --max-regions-per-sample 8 \
  --region-point-count 256 \
  --query-point-count 2048 \
  --topk-ratio 0.05 \
  --min-region-vertices 8 \
  --split-mode leave-object-out \
  --device cuda:0
  > outputs/dense_contact/train_region_cvae_dex.log 2>&1 &
```

For DexGraspNet, region extraction is performed lazily from sparse closest
surface points and kNN grouping instead of writing one region-cache file per
grasp. The index cache startup cost is expected on the first run.

Important parameters:

- `--topk-ratio`: fraction of object vertices selected from positive
  `contact_frequency > 0` vertices when extracting high-contact regions.
- `--min-region-vertices`: minimum mesh-connected high-contact component size.
- `--region-cache-dir`: disk cache for extracted high-contact region sets.
  GRAB uses this for mesh-connected region files. DexGraspNet keeps lazy
  per-batch samples and uses only the dataset index cache.
- `--object-point-count`: sampled whole-object points per contact-map example.
- `--max-regions-per-sample`: maximum high-contact components kept from one
  contact map after sorting by heatmap mass.
- `--region-point-count`: sampled points per high-contact region.
- `--query-point-count`: sampled surface points decoded into dense affordance
  logits.
- `--sample-indices`: comma-separated dataset indices used for both train and
  validation for overfit diagnostics.
- `--local-feature-dim`: feature dimension after interpolating PointNet++ MSG
  set-abstraction features to query points.
- `--kl-weight`: KL weight between posterior and object-conditioned prior.
- `--train-latent-mode`: `sample` keeps stochastic posterior sampling during
  training; `mean` uses the posterior mean and is useful for single-sample
  overfit diagnostics.
- `--positive-weight`: BCE weight applied to positive query points.
- `--ranking-weight`: optional positive-unlabeled ranking loss weight.

Important ContactCVAE parameters:

- `--point-count`: sampled object points per contact-map example.
- `--positive-point-ratio`: optional ablation knob for oversampling points with
  `target_heatmap > 0`; the default is `0.0`, matching uniform paper-style
  point sampling.
- `--target-mode`: contact supervision target for ContactCVAE. `soft-frequency`
  keeps the raw contact frequency, and `binary-positive` turns any positive
  frequency into `1`.
- `--sample-indices`: comma-separated dataset indices used for both train and
  validation for overfit diagnostics.
- `--cache-dataset-device`: preloads sampled ContactCVAE tensors before
  training. Use `cuda` when the sampled split fits in GPU memory; use `cpu`
  for RAM caching without repeated disk parsing.
- `--local-feature-dim`: PointNet per-point feature dimension, default `64`.
- `--global-feature-dim`: PointNet global object feature dimension, default
  `1024`.
- `--latent-dim`: Gaussian contact latent dimension, default `64`.
- `--bce-weight`, `--dice-weight`, `--kl-weight`: default to the
  Contact2Grasp-style `0.5`, `0.5`, and `1e-3`.
- `--train-latent-mode`: `sample` keeps stochastic posterior sampling during
  training; `mean` uses the posterior mean and is useful for single-sample
  overfit diagnostics.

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

Export a dense ContactCVAE contact map:

```bash
python code/dense_contact/infer_contact_cvae.py \
  --checkpoint outputs/dense_contact/train_contact_cvae/<run>/best.pt \
  --contact-root data/contactmap/GRAB/data_extract \
  --decode-mode prior-mean \
  --device cuda \
  --output-dir outputs/dense_contact/infer_contact_cvae \
  --sample-index 0 
```

`--decode-mode posterior` reconstructs from the observed target contact map for
diagnostics. `--decode-mode prior-mean` and `--decode-mode prior-sample` test
object-conditioned generation without observing the target contact map.

The export folder contains:

- `affordance_heatmap.ply`: full object point cloud colored by predicted affordance.
- `affordance.npz`: points, normals, faces, predicted affordance, target heatmap,
  and region vertex indices.
- `metadata.json`: sample ids, model/config details, region metadata, and dense
  validation metrics.

The ContactCVAE export folder contains `contact_cvae_heatmap.ply`,
`contact_cvae_affordance.npz`, and `metadata.json`.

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

1. A PointNet++ MSG set-abstraction encoder for whole-object points.
2. The same PointNet++ MSG set-abstraction encoder applied to each high-contact
   region, followed by masked pooling over the region set from the same contact
   map.
3. A posterior `q(z | r_region_set, c_global)`.
4. An object-conditioned prior `p(z | c_global)`.
5. Feature propagation that interpolates the object's MSG set-abstraction
   features to each query point.
6. `AffordanceQueryDecoder`, a separate point-wise MLP decoder for dense
   point-level affordance logits.

The first training loss is intentionally minimal:

```text
weighted BCE on sampled query targets + KL(q || p) + optional ranking hook
```

`ContactCVAEPointNet` follows the Contact2Grasp-style structure:

1. A PointNet condition encoder maps object points to per-point local features
   and one global object feature.
2. A separate PointNet posterior encoder maps concatenated object points and
   contact-map values to `q(z | O, C)`.
3. The latent dimension defaults to `64`.
4. A shared point-wise MLP decodes
   `local_feature_i + global_feature + z -> contact logit_i`.
5. Training uses `0.5 * BCE + 0.5 * Dice + 1e-3 * KL(q || N(0, I))`.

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

The ContactCVAE default output root is:

```text
outputs/dense_contact/train_contact_cvae
```

## Performance Notes

- Model inputs use per-object bbox center/scale normalization; exported PLY/NPZ
  files keep original object coordinates and record normalization parameters.
- Region extraction happens when `GrabContactRegionSetDataset` builds one
  region-set example per contact map. The dataset shows a build progress bar
  and caches extracted region vertex indices under `--region-cache-dir`.
- Use `--max-train-samples` and `--max-val-samples` for small debugging runs.
- The object and region encoders use compact PointNet++ MSG blocks with
  farthest-point sampling, radius grouping, per-scale local MLPs, feature
  concatenation, and max pooling. Query features reuse object encoder outputs
  through feature propagation rather than recomputing query-local neighborhoods.
