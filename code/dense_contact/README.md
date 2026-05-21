# Dense Contact

This directory holds the Stage 0/1 prototype for learning dense object-surface contact priors.

## Goal

The immediate goal is to build a simple, modular pipeline for:

- auditing GRAB and DexGraspNet contact supervision
- sampling surface queries and local patches
- exporting dense contact predictions for inspection
- auditing dataset statistics
- training a small local patch contact scorer on GRAB

The first useful artifact is a dense per-surface-point score field, not a hand pose generator.

## Current Structure

- `audit_datasets.py`: command-line entry point for dataset audits
- `train_patch_contact.py`: GRAB local patch training entry point
- `utils/datasets.py`: canonical loaders for GRAB and DexGraspNet
- `utils/audit.py`: summary statistics for both sources
- `utils/patch_dataset.py`: patch-level GRAB training dataset
- `utils/evaluation.py`: dense validation and scoring helpers
- `utils/metrics.py`: simple AUPRC, top-k recall, and correlation metrics
- `utils/patch_sampling.py`: surface query and local patch sampling helpers
- `utils/models.py`: minimal local patch contact regressor
- `utils/validation.py`: lightweight array/tensor validation helpers

## Environment

Use the project environment:

```bash
/data/home/wjh/miniforge3/envs/GripperHandAdapter/bin/python
```

Run commands from the repository root unless noted otherwise.

## Data Paths

- GRAB exports: `data/contactmap/GRAB/data_extract`
- DexGraspNet raw distances: `data/contactmap/DexGraspNet/contact_distance_npz`

## Usage

Run a quick audit on a small subset:

```bash
python code/dense_contact/audit_datasets.py \
  --grab-limit 1 \
  --dex-limit 1
```

Audit all available samples:

```bash
python code/dense_contact/audit_datasets.py \
  --all
```

Write the audit summary to a custom path:

```bash
python code/dense_contact/audit_datasets.py \
  --grab-limit 32 \
  --dex-limit 32 \
  --output-path outputs/dense_contact/audit_summary.json
```

The audit command prints a JSON summary and writes the same payload to `--output-path`.

Expected fields:

- dataset-level sample counts
- per-sample geometry/contact statistics
- aggregated summary statistics

Train a local patch contact regressor on GRAB:

```bash
python code/dense_contact/train_patch_contact.py \
  --device cuda \
  --epochs 5 \
  --batch-size 1024 \
  --queries-per-sample 256 \
  --patch-size 32 \
  --use-compile
```

For a lighter run:

```bash
python code/dense_contact/train_patch_contact.py \
  --device cuda \
  --epochs 1 \
  --max-train-samples 16 \
  --max-val-samples 1 \
  --val-point-limit 4096
```

Training outputs:

- `metrics.jsonl` for per-epoch metrics
- `model.pt` for the final checkpoint
- `summary.json` for the final run summary

Useful throughput knobs:

- `--batch-size` increases GPU occupancy
- `--queries-per-sample` increases per-item work
- `--patch-size` changes local context size
- `--num-workers` increases input pipeline parallelism
- `--use-compile` enables `torch.compile` when available
- `--val-point-limit` keeps validation from dominating epoch time

## Notes

- GRAB `contact_frequency > 0` is treated as positive evidence, not a strict negative/positive boundary.
- DexGraspNet `contact_distances` are raw geometric distances; contact labels are defined later by thresholding or soft weighting.
- The current implementation is intentionally small and deterministic so it can serve as a base for later training and evaluation scripts.
