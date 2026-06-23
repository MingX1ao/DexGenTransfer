# Grasp Generator Development Plan

Status date: 2026-06-23.

## Goal

Build a data-driven grasp generator centered on the gripper policy frame and a
shared MANO-centered latent grasp representation for dexterous hands.

The generator should replace the current attempt to discover a full dexterous
grasp through contact-map-only gradient optimization. Force-closure or contact
refinement can still be used later, but only as a local refinement after the
model has produced a plausible wrist pose, contact intent, and embodiment
specific hand output.

The core model should not be tightly coupled to Shadow Hand joint dimensions.
MANO is the shared canonical representation for dexterous hand output; Shadow
Hand and later hand types are embodiment heads on top of that representation.
The embodiment heads should support one-shot calibration-style adaptation to
unseen hand types with different finger counts and joint counts.

## Intended Input

- Local partial object point cloud in the selected gripper candidate frame.
- Gripper SE(3) context: selected candidate frame, approach axis, closing axis,
  width, score, rank, and policy metadata.
- Optional predicted gripper-contact map from the existing contact prior.

## Intended Output

Shared outputs:

- Wrist or palm SE(3) target/residual relative to the selected gripper frame.
- MANO parameters as the canonical dexterous hand representation.
- Optional confidence or critic score for candidate selection.

Embodiment-specific outputs:

- Shadow Hand joint preshape for the current DexGraspNet supervision path.
- Later Allegro, LEAP, or other hand-specific heads without changing the shared
  encoder/latent/decoder.

## Model Structure

Target architecture:

```text
partial points + gripper SE(3) context
  -> encoder
  -> hand-agnostic grasp latent
  -> decoder
  -> heads
```

Expected heads:

- `WristHead`: predicts gripper-frame wrist/palm SE(3) target or residual.
- `CriticHead`: predicts confidence or success proxy.
- `ManoHead`: predicts canonical MANO pose/shape parameters.
- `EmbodimentHead`: maps MANO parameters to a target hand via explicit
  kinematic correspondence and residual correction.
- `CalibrationHead`: produces one-shot adaptation variables for unseen hand
  types from a small calibration set.
- Later hand-specific joint/pose heads can be added independently.

## Module Boundary

This folder owns model definitions, target encoding, training losses, inference
wrappers, and grasp-generator-specific metrics.

The existing `code/contact_adapter` package should continue to own rollout
collection, derived VGN datasets, simulator integration, and runtime execution.
The generator can be called from `contact_adapter` once its inference interface
is stable.

Recommended package layout:

```text
grasp_generator/
  models/
    encoder.py
    decoder.py
    heads.py
  targets/
    common.py        # gripper-frame wrist/contact/critic targets
    shadow_hand.py   # Shadow Hand joint target encoding
  datasets/
    dexgraspnet.py
    torch_dataset.py
    view_sampling.py
    shadow_hand_mesh.py
    ply.py
  scripts/
    datasets/
      build_dexgraspnet_partial.py
      build_dexgraspnet_full.py
    debug/
      export_partial_sample_ply.py
  losses.py
  inference.py
```

## Near-Term Tasks

Completed:

1. Added strict DexGraspNet full-surface builder as a diagnostic path.
2. Added strict DexGraspNet partial-view builder as the current main data path.
   It creates synthetic gripper frames from DexGraspNet wrist poses and exports
   `partial_points_object`, `partial_points_gripper`, `object_T_gripper`,
   `gripper_T_wrist`, and `object_T_wrist`.
3. Added optional PLY export for both full and partial dataset builders.
4. Added batch debug export for partial datasets. It writes partial point
   clouds, object/gripper/wrist axes, and full Shadow Hand mesh in both object
   and gripper frames.
5. Implemented full Shadow Hand debug mesh export without depending on
   DexGraspNet `HandModel`, because the current environment lacks `pytorch3d`.
   The debug mesh is generated from the MJCF visual geometry and
   `pytorch_kinematics` FK.
6. Completed partial-view data quality audit for the current DexGraspNet
   builder. The visible point sampling now performs hidden-surface removal
   after front-facing candidate sampling, avoiding occluded internal surfaces
   such as bottle-cap underside points seen from below.
7. Added parallel object-level data generation to the partial-view builder.
   Workers write per-object manifest fragments and merge them deterministically,
   with optional fixed GPU assignment through `--gpu-ids`.
8. Generated the audited DexGraspNet partial-view dataset with the parallel
   builder. Data collection is complete for the current grasp-generator input
   path.
9. Added the Shadow Hand -> MANO retargeting path. Shadow Hand joint angles are
   used only as an initialization seed; the final MANO target is fitted with
   semantic palm/finger/tip FK landmarks. Mesh overlap supervision is disabled.
10. Configured the `grasp-generator` environment for MuJoCo MANO stability
    validation. Local smoke check passed with MuJoCo 3.9.0 and rtree 1.4.1.
11. Added the first MuJoCo MANO debug evaluator. It builds a MANO landmark/tip
    proxy, evaluates object proximity and a short MuJoCo rollout, and exports
    JSON metrics plus PLY files for the landmark-only retargeted MANO mesh and
    object point cloud.
12. Kept static force-closure as a diagnostic after the landmark-only MANO fit.
    The retargeted dataset stores force-closure metrics, but it does not store
    force-closure-optimized MANO pose fields.
13. Removed force-closure-refined MANO pose fields from the retargeted dataset
    contract. Later rollout/refinement will happen in the MANO-to-hands stage.
14. Added GPU-parallel Shadow Hand -> MANO retargeting dataset generation. The
    builder now shards samples across worker processes, binds workers to fixed
    GPU ids when requested, writes per-shard manifest fragments, and merges the
    final manifest deterministically.

Next:

1. Run the GPU-parallel retargeting builder over the full audited DexGraspNet
   partial-view dataset to produce the first large Shadow Hand -> MANO dataset.
2. Inspect the first MuJoCo debug outputs on several object categories and tune
   MANO proxy radii/contact thresholds so visual PLY diagnostics match the
   intended contact interpretation.
3. Replace or augment the current proxy-point model with capsule geoms per
   MANO finger segment so MuJoCo contact impulses are less sparse than point
   spheres.
4. Add a batch evaluator CLI for representative subset scoring, with stable
   manifest output and failure reasons.
5. Decide acceptance thresholds for non-penetration, contact distribution,
   object displacement/slip, and rollout stability.
6. Once the evaluator is stable, run it over a representative subset of the
   retargeted MANO dataset and decide whether to filter, score, or generate
   corrected candidates.
7. After simulation labels are reliable, define the canonical MANO
   parameterization for the shared decoder output and the exact MANO pose/shape
   fields to supervise.
8. Design explicit embodiment heads that map MANO parameters to Shadow Hand
   and later hand-specific parameters with residual correction, including a
   one-shot calibration path for unseen hand types.
9. Decide the canonical synthetic gripper frame convention for DexGraspNet:
   wrist axis choice, gripper origin offset, and axis sign rules.
10. Define the common target schema around gripper-frame wrist/palm SE(3),
    MANO parameters, confidence, and embodiment metadata.
11. Implement a first deterministic baseline:

   ```text
   partial points + gripper SE(3) context
     -> shared latent
     -> wrist/critic heads
     -> ManoHead
     -> EmbodimentHead + CalibrationHead
   ```

12. Add evaluation metrics for gripper-frame wrist error, MANO parameter error,
    embodiment-head joint error, unseen-hand adaptation error, simulation
    stability labels, and confidence calibration.
13. Integrate the trained generator into the Shadow Hand staged rollout path and
    run any pose optimization only inside a simulator-backed accept/reject loop.

## Open Questions

- Which dataset provides the cleanest initial MANO-style supervision for the
  shared canonical representation?
- Should the first model predict a single deterministic grasp or multiple
  candidates with a critic?
- How much of the MANO-to-hand mapping should be fixed kinematically versus
  learned as a residual, especially for unseen hand types?
- What minimal calibration input is sufficient to adapt an embodiment head to
  a new hand type with different finger count and joint count?
- What wrist frame convention should be canonical between dataset training and
  `contact_adapter` runtime execution?
- Which parts of the latent should be shared across hands, and which should stay
  inside embodiment-specific heads?

## Current Implementation

The first implemented path is a strict DexGraspNet derived dataset builder:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.datasets.build_dexgraspnet_partial \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --output-root outputs/grasp_generator/dexgraspnet_partial_v1 \
  --num-points 2048 \
  --num-workers 8 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --overwrite
```

Each partial-view sample contains visible scaled object surface points in object
and synthetic gripper frames, `object_T_gripper`, `gripper_T_wrist`,
`object_T_wrist`, approach direction, Shadow Hand joint positions, and the
concatenated 31D Shadow Hand pose target. This dataset is now complete and can
serve as the supervision source for the next MANO-centered modeling stage.

The current partial-view sampler keeps only hidden-surface-removed front
surfaces from the synthetic gripper view. The builder can run in parallel over
objects with `--num-workers`; `--gpu-ids` binds each worker process to a fixed
`CUDA_VISIBLE_DEVICES` value.

The full-surface builder remains available as a diagnostic path under
`grasp_generator.scripts.datasets.build_dexgraspnet_full`. The partial-view
builder is the current main path.

For frame sanity checks, run:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.export_partial_sample_ply \
  --dataset-root outputs/grasp_generator/dexgraspnet_partial_v1 \
  --output-dir outputs/grasp_generator/grasp_data_debug \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --start-index 0 \
  --max-samples 16 \
  --overwrite
```

Each debug sample contains object-frame and gripper-frame PLY files with partial
points, coordinate axes, and the full Shadow Hand mesh.

The first offline retargeting stage now exists as a separate CLI:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.retargeting.build_shadow_to_mano \
  --input-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_partial_v1_hsr \
  --output-root /mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_shadow_to_mano_v1 \
  --mano-root data/HandsAndObejects/mano \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-side right \
  --num-workers 16 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --chunk-size 128 \
  --overwrite
```

This uses Shadow Hand joint angles only as an initial MANO seed. The actual
retargeting path selects the MANO global orientation with semantic FK landmark
error, then fits palm/finger landmarks from the Shadow Hand FK chain to MANO
joints. Mesh overlap is intentionally excluded from this stage so it cannot
break explicit finger correspondence. Static force-closure is evaluated after
the landmark-only MANO fit and stored as diagnostics only. The dataset writer
stores the mapped MANO root pose, the 16D initial finger vector, the 45D MANO
hand pose, the 3D global orient, the 48D full pose container, shape betas, source
metadata, fit diagnostics, force-closure diagnostics, and retargeting metadata.
It does not store force-closure-refined MANO pose fields. The builder can shard
samples across worker processes and bind those workers to fixed GPU ids with
`--gpu-ids`, so it is ready for the full DexGraspNet-scale conversion.

The next simulation stage should use MuJoCo to validate retargeted MANO grasps.
The simulator's purpose is MANO grasp stability checking, not validation of the
original Shadow Hand DexGraspNet labels. The first MuJoCo evaluator should report
non-penetration, contact distribution, object slip/displacement, and short
rollout stability for the MANO hand initialized from the landmark-only fit.

The local `grasp-generator` environment has the required first-stage simulator
dependencies installed:

```text
mujoco 3.9.0
rtree 1.4.1
trimesh 4.12.2
torch 2.5.1
```

The next code artifact should be a small evaluator module and debug CLI, for
example:

```text
grasp_generator/simulation/mano_mujoco.py
grasp_generator/scripts/debug/evaluate_mano_mujoco_sample.py
```

The first CLI takes a retargeted MANO sample plus the source partial sample and
object mesh, runs a short MuJoCo stability check, and writes JSON metrics plus
three visualization PLY files.

Current debug command:

```bash
PYTHONPATH=code /data/home/wjh/miniforge3/envs/grasp-generator/bin/python \
  -m grasp_generator.scripts.debug.evaluate_mano_mujoco_sample \
  --dataset-root outputs/grasp_generator/dexgraspnet_partial \
  --output-dir outputs/grasp_generator/debug_mano_mujoco_sample \
  --sample-index 0 \
  --dexgraspnet-root data/githubRepo/DexGraspNet \
  --mano-root data/HandsAndObejects/mano \
  --sim-steps 30 \
  --force-closure-steps 0 \
  --overwrite
```

It writes:

```text
metrics.json
mano_retargeted_mesh.ply
object_point_cloud.ply
```
