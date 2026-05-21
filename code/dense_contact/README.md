# Dense Contact

This directory contains the Stage 1 prototype for learning local dense object-surface contact priors.

The current implementation focuses on GRAB contact-map supervision and trains a small local patch scorer:

```text
local object surface patch -> contact score
```

The model does not generate hand poses and does not run hand optimization. Its output is intended to become a dense per-surface-point contact prior for later integration.

## Current Structure

- `train_patch_contact.py`: GRAB local patch training entry point.
- `utils/datasets.py`: canonical loaders for GRAB and DexGraspNet files.
- `utils/patch_dataset.py`: sample-level GRAB query dataset.
- `utils/models.py`: PointNet-style local patch contact regressor.
- `utils/evaluation.py`: dense surface prediction helpers.
- `utils/metrics.py`: AUPRC, top-k recall, and correlation metrics.
- `utils/patch_sampling.py`: surface query and local patch helpers.
- `utils/validation.py`: lightweight validation helpers.

## Data Paths

- GRAB exports: `data/contactmap/GRAB/data_extract`
- DexGraspNet raw distances: `data/contactmap/DexGraspNet/contact_distance_npz`

Only GRAB is currently used by `train_patch_contact.py`. DexGraspNet loaders are kept for later distance-supervision training.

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

