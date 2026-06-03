# Dense Contact Summary

Status date: 2026-06-03.

Current status: archived research branch.

The active project direction has moved to `code/contact_adapter`, where the
main problem is:

```text
gripper-conditioned partial local point cloud
  -> interpretable local contact representation
  -> data-driven hand adapter action
```

This directory is no longer the main route for generating executable hand
grasps. It remains useful as historical evidence, reusable dataset/model code,
and possible pretraining material for local contact prediction.

## Why This Branch Was Paused

The original dense-contact direction assumed complete object geometry and tried
to learn a global contact prior:

```text
full object point cloud -> dense object contact heatmap
```

That formulation is not aligned with the adapter runtime setting:

- The gripper policy already provides the intended SE(3) grasp context.
- The camera only observes partial point clouds.
- The adapter should solve a local, gripper-conditioned hand-action problem,
  not a global "where can this object be grasped" problem.
- Full-object contact generation tends to reproduce dataset contact modes
  rather than produce new executable hand grasps.

## Main Conclusions

### ContactCVAE Is Not Broken

Single-sample overfit experiments showed that the dataset path, target indexing,
decoder, gradients, and loss wiring are functional. The model can memorize one
contact map when confounders are removed.

The earlier constant-output behavior was mostly caused by optimization and
supervision issues, not by a fundamentally broken forward path.

### Output Min-Max Normalization Did Not Help

The output min-max normalization experiment did not solve collapse and was
reverted.

### Hard Top-k Contact Targets Were Discarded

A hard top-k target made posterior sampled validation look sharper, but did not
improve full-surface raw-contact recovery or prior generation. The binary
top-k target path was removed from the ContactCVAE dataset and training CLI.

### CUDA Dataset Cache Is Safe

Keeping sampled ContactCVAE tensors on GPU substantially reduces the data
loading bottleneck and does not itself change the learning behavior.

The apparent regression after adding cache came from changing batch size and
therefore reducing optimizer updates per epoch.

### Batch Size Must Be Compared By Optimizer Steps

Important runs:

- `outputs/dense_contact/train_contact_cvae/20260603_120100`
  - `batch_size=8`, no CUDA cache, `leave-object-out`.
  - Best epoch `203`, about `30247` optimizer steps.
  - Best sampled validation: AUPRC `0.8413`, top-k recall `0.0720`,
    posterior score std `0.1302`, positive-vs-unlabeled gap `0.0886`.
- `outputs/dense_contact/train_contact_cvae/20260603_150938`
  - `batch_size=256`, CUDA cache, `random-sample`, `positive_point_ratio=0.5`.
  - 600 epochs is only about `3000` optimizer steps.
  - Latest sampled validation: AUPRC `0.8190`, top-k recall `0.0728`,
    posterior score std `0.1056`, gap `0.0755`.
- `outputs/dense_contact/train_contact_cvae/20260603_153023`
  - `batch_size=8`, CUDA cache, `random-sample`.
  - Best sampled validation: AUPRC `0.8947`, top-k recall `0.0766`,
    posterior score std `0.1589`, gap `0.1267`.
- `outputs/dense_contact/train_contact_cvae/20260603_153642`
  - `batch_size=256`, CUDA cache, `random-sample`, larger learning rate.
  - Best sampled validation: AUPRC `0.8660`, top-k recall `0.0753`,
    posterior score std `0.1500`, gap `0.1156`.

Conclusion:

- Large batch training with the original `1e-4` learning rate was
  under-updated.
- CUDA caching is useful and can be kept.
- Epoch counts are misleading when batch sizes differ.

### Positive Oversampling Is A Diagnostic, Not A Final Input Distribution

`positive_point_ratio=0.5` improves sampled optimization by increasing the
contact signal, but it also changes the point distribution seen by the model.

This is acceptable for diagnostics and possibly for training query points, but
it should not be confused with the runtime observation distribution. A future
local adapter should keep condition points aligned with partial camera
observations and use contact balancing only where it is explicitly part of the
training objective.

## Reusable Assets

This branch can still provide:

- GRAB contact-map loaders.
- DexGraspNet sparse contact-distance loading code.
- ContactCVAE / RegionCVAE model prototypes.
- Contact-map metrics and visualization utilities.
- Lessons about posterior-vs-prior evaluation.
- Pretraining data or auxiliary contact targets for `code/contact_adapter`.

## What Not To Continue Here

- Do not keep tuning full-object dense contact generation as the main project
  objective.
- Do not judge progress only by sampled contact AUPRC.
- Do not assume complete object point clouds at runtime.
- Do not treat inference-time gradient optimization as the final adapter policy.

## Current Decision

The dense-contact branch is paused as a mainline. The next stage is
`code/contact_adapter`, where contact becomes a local, interpretable auxiliary
representation for a data-driven gripper-to-hand adapter.

`code/offline_baseline` may now be used as an offline teacher, rollout data
generator, or evaluator for the new stage.
