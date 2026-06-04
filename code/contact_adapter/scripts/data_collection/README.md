# Data Collection Scripts

This folder is reserved for rollout collection commands that connect a
`PolicyInterface`, a `SimBackendInterface`, and the dataset export schema.

Planned commands:

- collect Policy_A gripper rollouts;
- export LeRobot-compatible rows and sidecars;
- validate collected shards and aggregate per-object metrics.

Implemented commands:

- `run_vgn_baseline.py`: runs VGN's native clutter-removal simulator and writes
  a contact-adapter JSONL manifest beside VGN's own `rounds.csv`, `grasps.csv`,
  and `scenes/*.npz` logs.
- `collect_vgn_pybullet_rollout.py`: collects one VGN/PyBullet rollout with
  camera trajectory, robot trajectory, contact events, and rollout sidecar
  arrays.
