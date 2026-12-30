# Contributing to DexGenTransfer

For a bug report, share the commit, command, expected result and observed
output. Include the Python and PyTorch versions, device and seed. For a
simulation issue, also include the hand, object ID, dataset, checkpoint
coordinate frame and SAPIEN and ManiSkill versions. Remove local paths,
credentials and unpublished data from logs.

## Making a change

1. Create a branch and set up the [project environment](README.md#getting-started).
2. Keep the change focused on one workflow. Update its guide if commands,
   input formats or output files change.
3. Run the static checks below and the affected command on a small example.
   Describe what you ran, what changed and which assets or hardware were required.
4. Open a pull request with a short summary. Preserve upstream attribution
   and document any new third-party dependency or asset.

```bash
python -m pip install ruff
ruff check --select E9,F grasp_generator gripper2dex sapien_env
python -m compileall -q grasp_generator gripper2dex sapien_env
bash -n gripper2dex/train_ppo.sh
git diff --check
```

Keep datasets, model weights, generated media and training logs out of pull
requests. For robot assets, include only referenced geometry, preserve
upstream licenses and document the source in [third-party notices](THIRD_PARTY_NOTICES.md).
Check mesh paths and filename case on Linux. For a new hand, document its
[asset layout](docs/assets.md), joint order, landmark mapping, orientation
convention, contact surfaces and simulation UID.

For sensitive issues, contact a maintainer privately before posting logs or
a reproduction publicly.
