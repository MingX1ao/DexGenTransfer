# Contact-Map Dataset Format And Build Plan

Status date: 2026-06-03.

This document records the current dataset formats and the proposed conversion
plan for building GRAB-like object-side contact-map exports from the additional
datasets under `/mnt/ceph3/wjh/dataset`.

## Target GRAB-Like Export Contract

The existing GRAB contact-map export is the canonical format used by
`code/offline_baseline` and `code/dense_contact`.

Current root:

```text
data/contactmap/GRAB/
  data_extract/
    <object_id>/
      <sample_id>/
        contact_heatmap.ply
        contact_stats.npz
        summary.json
  contact_meshes/
    <object_id>.ply
```

Each `contact_stats.npz` stores:

- `contact_count`: `(N,) int32`, number of frames or demonstrations in which
  each object vertex was contacted.
- `contact_frequency`: `(N,) float32`, normalized contact frequency in `[0, 1]`.
- `dominant_contact_id`: `(N,) int8`, most frequent hand/body contact part id
  per vertex. Use `0` when unknown or untouched.
- `touched_vertex_mask`: `(N,) bool`, `contact_count > 0`.
- `label_counts_per_vertex`: `(N, C) int32`, per-contact-part counts. GRAB uses
  SMPL-X body part ids; new datasets can define dataset-local contact ids.
- `contact_id_to_part`: object array mapping ids to names.
- `sequence_path`: scalar string pointing to the source sample.
- `mesh_source`: scalar string pointing to the canonical object mesh relative
  to the dataset root.

Each `summary.json` should include at least:

- `sequence_path`
- `obj_name`
- `n_frames`
- `n_vertices`
- `frames_with_contact`
- `vertices_with_contact`
- `max_contact_frequency`
- `mean_contact_frequency_all_vertices`
- `mean_contact_frequency_touched_vertices`
- `top_contact_parts`
- `contact_id_counts`
- `dominant_contact_id_counts`
- `mesh_source`

`contact_heatmap.ply` is the canonical object mesh or point cloud with vertex
colors derived from `contact_frequency`. The `.npz` remains authoritative.

## Contact Projection Rule

For datasets that provide hand mesh vertices or fingertip points but not a
precomputed object-side contact map, build contact by nearest-surface
projection:

1. Load object mesh in the sample coordinate frame.
2. Load hand vertices or selected contact candidate points in the same frame.
3. Query nearest object surface point and distance for each hand candidate.
4. Mark candidates with distance below a dataset-specific threshold as contact.
5. Accumulate counts on the nearest object vertex, nearest face barycentric
   vertices, or a sampled canonical surface point cloud.
6. Normalize `contact_frequency = contact_count / valid_frame_count`.

Recommended first thresholds:

- Human/MANO hand datasets: 5 mm and 10 mm ablation.
- Robot/ShadowHand grasp datasets: 2 mm, 5 mm, and 10 mm ablation.

Use hand part labels when available. Otherwise use a compact local map:

```text
0 unknown / untouched
1 thumb_tip
2 index_tip
3 middle_tip
4 ring_tip
5 pinky_tip
6 palm
7 other_hand_surface
```

## GRAB

Source:

```text
data/contactmap/GRAB/data_extract
data/contactmap/GRAB/contact_meshes
```

Format:

- One export per object and sequence.
- Object mesh vertices define the target heatmap vertex set.
- Contact labels come from GRAB sequence `contact.object` and
  `contact.body`.
- `contact.object > 0` is positive object-side contact evidence.

Use in this project:

- `code/offline_baseline` consumes this format directly.
- `code/dense_contact` treats `contact_frequency > 0` as positive evidence and
  zeros as weak/unlabeled negatives.

## DexYCB

Dataset root provided:

```text
/mnt/ceph3/wjh/dataset/dexYCB
```

Associated repo:

```text
data/githubRepo/dex-ycb-toolkit
```

Observed local state:

- The current dataset root contains subject tar archives such as
  `dexycb_20200709-subject-01.tar` and `20200928-subject-07.tar.gz`.
- There is also an extracted subject directory:

```text
/mnt/ceph3/wjh/dataset/dexYCB/20200709-subject-01/
  <sequence>/
    <camera_serial>/
      color_XXXXXX.jpg
```

- The extracted subject directory currently appears to contain only multi-view
  RGB camera images. A direct scan did not find `labels_*.npz`, `pose.npz`,
  `meta.yml`, object meshes, `models/`, or `calibration/`.
- The toolkit expects an extracted root with:

```text
<DEX_YCB_DIR>/
  20200709-subject-01/
  20200813-subject-02/
  ...
  calibration/
  models/
```

Toolkit sample format after extraction:

- Per sequence: `<subject>/<sequence>/meta.yml`.
- Per sequence pose file: `<subject>/<sequence>/pose.npz`.
- Per camera frame label file: `<subject>/<sequence>/<camera>/labels_XXXXXX.npz`.
- Object models: `models/<ycb_object_name>/textured_simple.obj`.

Important toolkit label fields:

- `seg`: `(H, W) uint8`, object ids `1..21`, hand id `255`.
- `pose_y`: `(num_obj, 3, 4) float32`, object pose per frame.
- `pose_m`: `(1, 51) float32`, MANO pose and translation.
- `joint_3d`: `(1, 21, 3) float32`, hand joints in camera coordinates.
- `joint_2d`: `(1, 21, 2) float32`.

Current usability:

- The currently observed DexYCB files are not enough to build a GRAB-like 3D
  object-side contact map.
- RGB-only views can support image-based pretraining or visual inspection, but
  they do not provide object pose, hand pose, depth, segmentation, or object
  meshes needed for contact projection.

Build plan if the missing DexYCB annotations/models are recovered:

1. Extract or locate the full DexYCB release under a staging root.
2. Verify `calibration/`, `models/`, per-sequence `meta.yml`, and `pose.npz`
   exist. If only `color_*.jpg` files are present, skip contact-map export for
   DexYCB.
3. For each sequence, identify the grasped object with `meta.yml`
   `ycb_grasp_ind` and `ycb_ids`.
4. Load the corresponding YCB mesh from `models/<object>/textured_simple.obj`.
5. Use MANO pose from `pose.npz` or per-frame `labels_*.npz` to reconstruct
   hand vertices. If MANO assets are unavailable, use `joint_3d` fingertips as
   a weaker first pass.
6. Transform object mesh and hand vertices into a shared sequence or camera
   coordinate frame.
7. Accumulate object-side contact over frames by nearest hand-surface distance.
8. Write:

```text
data/contactmap/DexYCB/data_extract/
  <ycb_object_name>/
    <subject>_<sequence>/
      contact_heatmap.ply
      contact_stats.npz
      summary.json
```

Recommended metadata:

- `subject_id`
- `sequence_id`
- `ycb_ids`
- `ycb_grasp_ind`
- `mano_side`
- `valid_frame_count`
- `contact_threshold_m`
- `source_dataset`: `DexYCB`

Main blocker:

- The available local DexYCB subset is RGB-only. It is not usable for
  object-side contact-map construction until pose/label/model files are
  provided.

## OBMan

Dataset root provided:

```text
/mnt/ceph3/wjh/dataset/obmandata/obman
```

Associated repo:

```text
data/githubRepo/obman
```

Observed local layout:

```text
obman/
  train/
    rgb/
    rgb_hand/
    rgb_obj/
    depth/
    depth_hand/
    depth_obj/
    segm/
    meta/
  test/
    ...
```

Sample metadata file:

```text
train/meta/00000001.pkl
```

Observed `meta` keys:

- `verts_3d`: `(778, 3) float32`, MANO hand vertices.
- `coords_3d`: `(21, 3) float32`, hand joints.
- `coords_2d`: `(21, 2) float32`.
- `side`: `left` or `right`.
- `hand_pose`, `pca_pose`, `shape`, `trans`.
- `class_id`: ShapeNet synset id.
- `sample_id`: ShapeNet model id.
- `obj_path`: original ShapeNet object mesh path.
- `affine_transform`: `(4, 4) float32`, object transform.
- `obj_scale`.
- `grasp_quality`, `grasp_epsilon`, `grasp_volume`.
- depth ranges and visibility metadata.

Associated loader behavior:

- Object mesh is loaded from ShapeNet
  `ShapeNetCore.v2/<class_id>/<sample_id>/models/model_normalized.obj` or
  `.pkl`.
- Object vertices are transformed by `affine_transform`.
- The loader applies a camera extrinsic flip matrix:

```text
[[1, 0, 0],
 [0,-1, 0],
 [0, 0,-1]]
```

Build plan:

1. Locate or configure the ShapeNetCore.v2 root. OBMan metadata alone is not
   enough to reconstruct object meshes.
2. For each `meta/*.pkl`, load:
   `verts_3d`, `side`, `class_id`, `sample_id`, `affine_transform`,
   `grasp_quality`, and `obj_path`.
3. Load the ShapeNet mesh and apply the same transform as the OBMan loader.
4. Treat each OBMan sample as a single-frame grasp/contact observation.
5. Compute nearest distances from MANO vertices, or a selected MANO fingertip
   subset, to the object surface.
6. Accumulate one GRAB-like export per object instance, with each rendered
   sample as either:
   - a separate sample directory, or
   - an aggregated object-instance contact map over all matching
     `(class_id, sample_id)` examples.

Recommended first layout:

```text
data/contactmap/OBMan/data_extract/
  <class_id>_<sample_id>/
    <split>_<frame_id>/
      contact_heatmap.ply
      contact_stats.npz
      summary.json
```

Recommended aggregation layout after validation:

```text
data/contactmap/OBMan/data_extract_aggregated/
  <class_id>_<sample_id>/
    all_obman_grasps/
      contact_heatmap.ply
      contact_stats.npz
      summary.json
```

Recommended metadata:

- `split`
- `frame_id`
- `class_id`
- `sample_id`
- `hand_side`
- `grasp_quality`
- `grasp_epsilon`
- `grasp_volume`
- `obj_visibility_ratio`
- `contact_threshold_m`
- `source_dataset`: `OBMan`

Main risk:

- OBMan uses synthetic ShapeNet objects. Its object coordinate conventions must
  be reproduced exactly, or contact projection will be wrong.
- If ShapeNetCore.v2 object meshes are unavailable, OBMan cannot produce
  GRAB-like object-side contact maps even though hand vertices and object
  transforms are present in `meta/*.pkl`.

## YCB Affordance Grasps / AffordDex

Dataset root provided:

```text
/mnt/ceph3/wjh/dataset/YCB_Affordance_grasps/YCB_Affordance_grasps
```

Associated repo:

```text
data/githubRepo/AffordDex-main
```

Additional local repo that matches this dataset format:

```text
data/githubRepo/GanHand
```

Observed local layout:

- Files are indexed by YCB Video frame/global sample id:

```text
mano_representation_<idx>.npy
mano_translation_<idx>.npy
mano_taxonomy_<idx>.npy
```

- There are about `133936` files for each of the three prefixes.
- Each file is an object array with one entry per object visible in the
  corresponding YCB Video frame.
- Each object entry is a list of available grasp candidates.
- `mano_representation` candidates are 48-dimensional MANO-like vectors.
- `mano_translation` candidates are 3D translations.
- `mano_taxonomy` candidates are integer grasp taxonomy ids.
- The directory does not currently show YCB RGB/depth frames, `*-meta.mat`
  object pose files, object meshes, `imgnames.npy`, `objects_in_YCB.npy`,
  `offsets.npy`, or a standalone metadata table mapping frame ids to YCB
  object names.

Related local YCB resources:

- The repository has YCB-style object meshes under
  `data/githubRepo/DexGraspNet/meshdata/ddg-ycb_*`.
- Existing DexGraspNet contact-distance outputs also include YCB objects under
  `data/contactmap/DexGraspNet/contact_distance_npz/ycb_*`.
- These resources can provide object geometry for known YCB object names, but
  they do not by themselves identify which frame/object entry in
  `mano_representation_<idx>.npy` belongs to which posed object.

GanHand loader interpretation:

- `data/githubRepo/GanHand/data/ycb_affordances.py` expects a larger YCB Video
  data root with:

```text
data/imgnames.npy
data/models/0*/google_16k/textured.obj
data/objects_in_YCB.npy
data/offsets.npy
<frame>-meta.mat
data/YCB_Affordance_grasps/
  mano_representation_<idx>.npy
  mano_translation_<idx>.npy
  mano_taxonomy_<idx>.npy
```

- For each training frame, the loader reads `*-meta.mat` to get
  `cls_indexes` and `poses`, then uses `idx` to load the matching MANO
  grasp candidates from `YCB_Affordance_grasps`.
- Therefore the provided `YCB_Affordance_grasps` folder is an auxiliary grasp
  annotation set for YCB Video, not the complete YCB object dataset.

Associated AffordDex code expects different grasp-data formats:

- `assets/datasetv4.1_posedata.npy`, loaded as a nested dictionary:

```text
object_code -> scale -> {
  target_qpos,
  target_hand_pos,
  target_hand_rot,
  object_euler_xy,
  object_init_z
}
```

- Vision task variant expects `assets/datasetv4.1/<object_code>/...`.
- Object assets are expected under AffordDex `assets`, with object codes such
  as `sem/Car-...`, and URDFs like:

```text
<object_code>/coacd/coacd_<scale>.urdf
```

Interpretation:

- The provided `YCB_Affordance_grasps` directory contains candidate MANO grasps
  and taxonomy labels for YCB Video frame/object entries.
- It is not a complete GRAB-like object-contact dataset by itself.
- It may become contact-map supervision if the corresponding YCB Video root is
  available, because YCB Video `*-meta.mat` supplies the object ids and poses
  needed to place object meshes and MANO grasps in a shared frame.

Build plan:

1. Locate the paired YCB Video data root expected by GanHand:
   `imgnames.npy`, `models/`, `objects_in_YCB.npy`, `offsets.npy`, and
   per-frame `*-meta.mat`.
2. For each frame index `<idx>`, read:
   - `mano_representation_<idx>.npy`
   - `mano_translation_<idx>.npy`
   - `mano_taxonomy_<idx>.npy`
   - corresponding YCB Video `*-meta.mat`
3. Use `meta['cls_indexes']` to map each object entry `ind` to a YCB object
   id, and `meta['poses'][:, :, ind]` to place that object mesh in camera
   coordinates.
4. Load YCB meshes from the YCB Video `data/models/0*/google_16k/textured.obj`
   root. If the original root is missing, evaluate whether
   `data/githubRepo/DexGraspNet/meshdata/ddg-ycb_*` can be substituted after
   confirming mesh scale, origin, and object-id mapping.
5. Reconstruct MANO hand vertices from each representation/translation
   candidate, using the same MANO convention as GanHand.
6. Project candidate hand contacts to the posed object mesh. Use taxonomy ids
   as `dominant_contact_id` / `label_counts_per_vertex` labels when useful.
7. If these ids instead correspond to AffordDex/UniDexGrasp object codes,
   locate `datasetv4.1_posedata.npy`, object assets, and object-code metadata;
   do not mix the two interpretations without an explicit mapping.
8. Only after object meshes and transforms are available, reconstruct MANO hand
   vertices and project contacts to object surfaces with the common projection
   rule.
9. Write exports under:

```text
data/contactmap/YCB_Affordance_Grasps/data_extract/
  <object_id>/
    <mano_representation_id>/
      contact_heatmap.ply
      contact_stats.npz
      summary.json
```

Recommended metadata:

- `representation_id`
- `object_id`
- `frame_index`
- `object_entry_index`
- `taxonomy_id`
- `source_dataset`: `YCB_Affordance_Grasps`
- `source_repo`: `GanHand`
- `mano_representation_shape`
- `hand_pose_frame_count`
- `contact_threshold_m`
- `object_metadata_source`

Main blocker:

- Current observed files do not include the paired YCB Video metadata or object
  meshes. Existing YCB meshes can help only after frame/object id and pose
  mapping are recovered. Without that mapping, a GRAB-like object-side contact
  map cannot be built reliably.

## Common Implementation Steps

1. Add one converter script per dataset under `code/dense_contact` or a new
   `code/contactmap_export` directory:
   - `export_dexycb_contact_maps.py`
   - `export_obman_contact_maps.py`
   - `export_ycb_affordance_contact_maps.py`
2. Reuse a shared writer for:
   - `contact_stats.npz`
   - `summary.json`
   - colored `contact_heatmap.ply`
3. Reuse a shared nearest-surface contact projector:
   - input object mesh vertices/faces
   - input hand contact candidate points and optional part ids
   - output count arrays on canonical object vertices
4. Record all thresholds, coordinate transforms, and source paths in
   `summary.json`.
5. Build small debug exports first:
   - 3 DexYCB sequences
   - 10 OBMan samples across distinct ShapeNet instances
   - 3 YCB affordance files once object metadata is resolved
6. Validate visually with PLY overlays before producing large-scale exports.
7. Only after visual validation, add dataset loaders to
   `code/dense_contact/utils/datasets/datasets.py`.

## Proposed Output Roots

```text
data/contactmap/DexYCB/data_extract
data/contactmap/OBMan/data_extract
data/contactmap/YCB_Affordance_Grasps/data_extract
```

Keep raw archives and large extracted source data outside git. The generated
contact-map exports should follow the same `.gitignore` treatment as existing
`data/` and `outputs/`.
