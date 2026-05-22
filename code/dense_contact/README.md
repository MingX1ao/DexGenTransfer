# Dense Contact

This directory contains the Stage 1 prototype for learning local dense object-surface contact priors.

The current implementation focuses on GRAB contact-map supervision and trains a small local patch scorer:

```text
local object surface patch -> contact score
```

The model does not generate hand poses and does not run hand optimization. Its output is intended to become a dense per-surface-point contact prior for later integration.

## Current Structure

- `train_patch_contact.py`: GRAB local patch training entry point.
- `extract_grab_contact_regions.py`: high-contact region extraction inspection entry point.
- `export_grab_contact_regions.py`: high-contact region qualitative PLY export entry point.
- `utils/datasets.py`: canonical loaders for GRAB and DexGraspNet files.
- `utils/patch_dataset.py`: sample-level GRAB query dataset.
- `utils/region_extraction.py`: mesh-connected high-contact region extraction.
- `utils/region_dataset.py`: GRAB region-supervised dense-affordance dataset.
- `utils/pointnet_encoders.py`: lightweight PointNet-style object and region encoders.
- `utils/models.py`: PointNet-style local patch contact regressor.
- `utils/evaluation.py`: dense surface prediction helpers.
- `utils/metrics.py`: AUPRC, top-k recall, and correlation metrics.
- `utils/patch_sampling.py`: surface query and local patch helpers.
- `utils/validation.py`: lightweight validation helpers.

## Data Paths

- GRAB exports: `data/contactmap/GRAB/data_extract`
- DexGraspNet raw distances: `data/contactmap/DexGraspNet/contact_distance_npz`

Only GRAB is currently used by `train_patch_contact.py`. DexGraspNet loaders are kept for later distance-supervision training.

## Region Extraction Inspection

Run commands from the repository root.

```bash
python code/dense_contact/extract_grab_contact_regions.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --max-samples 32 \
  --topk-ratio 0.05 \
  --min-region-vertices 8 \
  --output-json outputs/dense_contact/region_inspection/summary.json
```

This script validates the region-supervised dense-affordance data abstraction.
It does not train a model.

Important parameters:

- `--grab-root`: GRAB contact-map export root.
- `--topk-ratio`: fraction of object vertices considered high-contact. Only
  vertices with `contact_frequency > 0` are eligible.
- `--threshold`: optional absolute `contact_frequency` threshold. When set, it
  replaces top-k selection.
- `--min-region-vertices`: connected components smaller than this are counted
  as dropped tiny regions.
- `--max-samples`: optional number of GRAB samples to inspect.
- `--start-index`: first GRAB sample index for inspection slices.
- `--output-json`: optional path for the full JSON summary.

The script reports sample count, extracted region count, dropped tiny
components, vertices per region, heatmap mass per region, per-object region
counts, and per-sample region details. 

The script does not materialize a training dataset; training datasets call
utils.region_extraction online through GrabContactRegionDataset.

## Region Visualization Export

Run commands from the repository root.

```bash
python code/dense_contact/export_grab_contact_regions.py \
  --grab-root data/contactmap/GRAB/data_extract \
  --sample-index 0 \
  --topk-ratio 0.05 \
  --min-region-vertices 8 \
  --max-regions 8 \
  --output-dir outputs/dense_contact/region_exports
```

This script exports PLY files for qualitative inspection of the region
extraction rule. It uses the same extraction logic as
`GrabContactRegionDataset`, but it does not materialize a training dataset.

Important parameters:

- `--sample-index`: GRAB sample index to visualize.
- `--topk-ratio`: fraction of all object vertices selected from the positive
  `contact_frequency > 0` set by descending contact frequency.
- `--threshold`: optional absolute `contact_frequency` threshold. When set, it
  replaces top-k selection and still excludes zero-contact vertices.
- `--min-region-vertices`: connected components smaller than this are omitted.
- `--max-regions`: optional cap after sorting regions by heatmap mass.
- `--output-dir`: root directory for the sample export folder.

Each export folder contains:

- `regions_combined.ply`: gray object points plus colored high-contact
  connected components.
- `heatmap_reference.ply`: all object points colored by raw GRAB
  `contact_frequency`.
- `region_XX.ply`: one PLY per extracted region.
- `metadata.json`: extraction parameters, region counts, colors, and region
  statistics.

## Training

Run commands from the repository root.

```bash
python code/dense_contact/train_patch_contact.py \
  --device cuda \
  --epochs 50 \
  --queries-per-sample 4096 \
  --val-queries-per-sample 1024 \
  --max-val-samples 32 \
  --patch-size 32 \
  --num-workers 8
```

Per epoch semantics:

- One training step corresponds to one GRAB sample.
- Each training step samples `--queries-per-sample` surface query vertices from that sample.
- Each query builds a local patch of `--patch-size` nearest surface vertices on GPU.
- One validation step corresponds to one held-out GRAB sample.
- Each validation step samples `--val-queries-per-sample` query vertices.
- Each epoch validates at most `--max-val-samples` held-out samples.

The local patch feature is:

```text
relative_xyz + normal_xyz
```

so the model input shape per training step is:

```text
(queries_per_sample, patch_size, 6)
```

## Model

`LocalPatchContactRegressor` uses a PointNet-style encoder:

1. Apply an MLP to each patch point.
2. Max-pool over patch points.
3. Decode one scalar contact logit for the query surface point.

The training target is GRAB `contact_frequency` at the sampled query vertex. The loss is:

```text
binary_cross_entropy_with_logits(logit, contact_frequency)
```

`contact_frequency > 0` is treated as positive evidence of observed contact. Zero-frequency vertices are weak/unlabeled negatives, not guaranteed true negatives.

## Outputs

Each run writes:

- `metrics.jsonl`: per-epoch train/validation metrics.
- `model.pt`: final checkpoint.
- `summary.json`: final run summary and paths.

The default output root is:

```text
outputs/dense_contact/train_patch_contact
```

## Performance Notes

- Local patch construction is GPU-only in the training script.
- GRAB object geometry is cached on GPU by `object_id` after first use.
- Mixed precision is intentionally not used.
- `--use-compile` enables `torch.compile` if available.
- Increasing `--queries-per-sample` increases GPU work per training sample.
