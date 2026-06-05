# Contact Adapter

Current focus: gripper-policy simulation rollout collection for local,
gripper-conditioned hand-adapter data.

## Layout

- `plan.md`: active project plan and progress checklist.
- `interfaces/policy.py`: normalized gripper Policy_A input/output contract.
- `interfaces/sim_backend.py`: simulator backend contract and rollout records.
- `backends/vgn_pybullet_backend.py`: VGN/PyBullet simulator backend for the
  first rollout collection loop.
- `policies/vgn_policy.py`: VGN-to-`PolicyInterface` adapter.
- `dataset/dataset_schema.py`: LeRobot-style episode-directory export schema.
- `scripts/sim/`: simulation asset and backend utilities.
- `scripts/data_collection/`: rollout collection and dataset export utilities.
- `env/`: environment setup notes and dependency files, including AnyGrasp and
  VGN setup.

## Usage Examples

Run package imports from the repository root:

```bash
PYTHONPATH=code python -c "from contact_adapter.interfaces.policy import PolicyInterface"
```

Run a minimal VGN baseline smoke test:

```bash
PYTHONPATH=code MPLCONFIGDIR=/tmp/mplconfig-vgn \
/data/home/wjh/miniforge3/envs/vgn/bin/python \
  code/contact_adapter/scripts/data_collection/run_vgn_baseline.py \
  --vgn-repo data/githubRepo/vgn \
  --output-root outputs/contact_adapter/vgn_baseline_smoke \
  --description smoke \
  --scene pile \
  --object-set blocks \
  --num-objects 1 \
  --num-rounds 1 \
  --seed 7
```

Data collection commands live under `scripts/data_collection/`:

- `run_vgn_baseline.py`: runs VGN's native clutter-removal simulator and writes
  a contact-adapter JSONL manifest beside VGN's own `rounds.csv`, `grasps.csv`,
  and `scenes/*.npz` logs.
- `collect_vgn_pybullet_rollout.py`: collects one successful VGN/PyBullet
  rollout episode with camera trajectory, gripper TCP trajectory, contact
  events, PNG preview frames, split array shards, and PLY point clouds. Failed
  grasps are skipped.

Collect one successful VGN/PyBullet rollout episode:

```bash
/data/home/wjh/miniforge3/envs/vgn/bin/python \
  code/contact_adapter/scripts/data_collection/collect_vgn_pybullet_rollout.py \
  --vgn-repo data/githubRepo/vgn \
  --output-root outputs/contact_adapter \
  --collection-id vgn_pybullet_smoke \
  --sample-id cli_smoke_000 \
  --scene pile \
  --object-set blocks \
  --object-count 1 \
  --seed 17 \
  --camera-ids top,wrist \
  --background-rgb 70,105,130
```

This command writes a new `episode_XXXXXX/` only if the grasp succeeds. Failed
grasps are skipped and do not append `episodes.jsonl`. By default the rollout
records a fixed top camera and a wrist camera that follows the gripper TCP. The
background color is gray so white objects remain visible in headless exports.

The resulting layout is:

```text
outputs/contact_adapter/vgn_pybullet_smoke/
  collection.json
  episodes.jsonl
  episode_000000/
    episode.json
    arrays/
      candidates.npz
      contacts.npz
      cameras.npz
      robot.npz
      metadata.npz
    ply/
      observed_partial_points_world.ply
      gripper_contact_heatmap_world.ply
    preview.png
    images/top.mp4
    images/wrist.mp4
    images/overview.mp4  # full-arm image-only inspection view
```

## Data Contract

The rollout export is an episode-directory dataset. `collection.json` describes
the collection-level schema and `episodes.jsonl` contains one JSON row per saved
successful rollout. Each `episode_XXXXXX/episode.json` stores lightweight
metadata and relative paths to the heavy files.

Episode-level path fields:

- `arrays`: map from shard id to `episode_XXXXXX/arrays/<shard>.npz`.
- `point_clouds`: map for `observed_partial_points_world` and
  `gripper_contact_heatmap_world`.
- `observation.images`: map from camera id, currently `top` and `wrist`, to the
  MP4 video file. These cameras are saved in `arrays/cameras.npz` and may be
  used for training/point-cloud reconstruction.
- `observation.image_only_images`: optional map from image-only camera id to a
  MP4 video file. In full-arm VGN/PyBullet runs, `overview` is a whole-scene
  inspection view. It is not saved in `arrays/cameras.npz`, has no depth/pose or
  partial point cloud arrays, and is not intended for training.
- `preview_path`: single PNG preview path.

`arrays/cameras.npz` stores recorded RGB-D camera trajectories and the
first-frame visible object point clouds:

- `camera_timestamp_s`: `(T,) float32`.
- `camera_<camera_id>_rgb`: `(T, H, W, 3) uint8`.
- `camera_<camera_id>_depth_m`: `(T, H, W) float32`, meters.
- `camera_<camera_id>_world_T_camera`: `(T, 4, 4) float32`.
- `camera_<camera_id>_partial_points_world`: `(N, 3) float32`, first-frame
  visible object points in world coordinates.
- `camera_<camera_id>_partial_colors`: `(N, 3) uint8`.

The partial point clouds are filtered by PyBullet object segmentation. They are
not full-scene depth backprojections and should not include table/background or
gripper geometry. The current supported camera ids are `top` and `wrist`; the
wrist camera follows the commanded gripper TCP.

`arrays/contacts.npz` stores raw gripper-object contact events from the rollout:

- `gripper_object_contact_points_world`: `(M, 3) float32`.
- `contact_timestamp_s`: `(M,) float32`.
- `contact_normal_world`: `(M, 3) float32`.
- `contact_force_n`: `(M,) float32`.
- `contact_phase_id`: `(M,) int32`.
- `contact_phase_name`: `(P,) unicode string array`.

`arrays/candidates.npz` stores Policy_A grasp candidates:

- `candidate_world_T_gripper`: `(K, 4, 4) float32`.
- `candidate_width_m`: `(K,) float32`.
- `candidate_score`: `(K,) float32`.

`arrays/robot.npz` stores the available gripper trajectory:

- `robot_timestamp_s`: `(R,) float32`.
- `robot_world_T_gripper`: `(R, 4, 4) float32`.
- `robot_gripper_width_m`: `(R,) float32`.
- `robot_phase_id`: `(R,) int32`.

The VGN/PyBullet backend loads only the Panda hand, not a full Panda arm, so arm
joint actions are not available in this backend. Treat `robot_world_T_gripper`
as the executed gripper/TCP pose trajectory.

`arrays/metadata.npz` contains:

- `metadata_json`: scalar unicode JSON with rollout metrics, trajectory
  summaries, object id, policy id, and collection schema metadata.

PLY visualization files are for inspection and are always in world coordinates:

- `ply/observed_partial_points_world.ply`: merged top+wrist visible object point
  cloud. The vertex count equals the sum of the per-camera partial point counts.
- `ply/gripper_contact_heatmap_world.ply`: the same merged partial object point
  cloud, with vertex colors encoding nearest gripper-object contact intensity.

The raw contact points remain in `arrays/contacts.npz`; there is intentionally
no standalone contact-point PLY.
