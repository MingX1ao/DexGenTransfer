# Contact Adapter

Current focus: gripper-policy simulation rollout collection for local,
gripper-conditioned hand-adapter data.

## Layout

- `plan.md`: active project plan and progress checklist.
- `interfaces/policy.py`: normalized gripper Policy_A input/output contract.
- `interfaces/sim_backend.py`: simulator backend contract and contact
  projection utilities.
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
  --background-rgb 160,160,160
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
    arrays.npz
    preview.png
    images/top/frame_000000.png
    images/wrist/frame_000000.png
```

Useful `arrays.npz` keys include `camera_top_rgb`, `camera_wrist_rgb`,
`camera_top_depth_m`, `camera_wrist_depth_m`, `camera_top_world_T_camera`, and
`camera_wrist_world_T_camera`.
