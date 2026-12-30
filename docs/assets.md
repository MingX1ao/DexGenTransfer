# Data and assets

Start with the resources needed for your workflow. Paths below are relative
to the repository root. Keep the spelling `HandsAndObejects` if you use the
defaults. This matches the original asset directory.

## Generator and retargeting

Download [MANO](https://mano.is.tue.mpg.de/) from its provider and follow
the model license. The right-hand pipeline reads
`data/HandsAndObejects/mano/models/MANO_RIGHT.pkl`. Left-hand preprocessing
also requires `MANO_LEFT.pkl`. Use `--mano-asset-root` for dataset builders
or `--mano-root` for simulation, pointing to the directory containing `models/`.

Place the target hand's URDF and referenced meshes under
`data/HandsAndObejects/hands/` or set `--hand-assets-root`. Preserve mesh
paths and joint and link names. The [hand registry](../grasp_generator/retargeting/hand_registry.py)
selects these files.

| Hand | URDF relative to the hand asset root |
| --- | --- |
| Allegro | `allegro_hand/allegro_hand_right_glb.urdf` |
| LEAP | `leap_hand/leap_hand_right_glb.urdf` |
| Shadow | `shadow_hand/shadow_hand_right.urdf` |
| Sharpa Wave | `right_sharpa_wave/right_sharpa_wave_with_wrist.urdf` |
| Wuji Hand 2 | `Wuji_hand2/hand2_beta1/body/urdf/right.urdf` |

The robot models use project-specific frames and link names. Check the
mapping in the corresponding [adapter](../grasp_generator/retargeting/)
before substituting a vendor model.

## Training data

- For [DexGraspNet](https://github.com/PKU-EPIC/DexGraspNet), set
  `--dexgraspnet-root` to a checkout with `dexgraspnet/` grasp arrays,
  `meshdata/` meshes, `grasp_generation/mjcf/shadow_hand_wrist_free.xml`
  and `thirdparty/pytorch_kinematics/`. The default is `data/githubRepo/DexGraspNet`.
- For [GRAB](https://grab.is.tue.mpg.de/), keep `data/grab/grab__s*.zip`
  and the subject hand templates under `--grab-root` (default
  `data/githubRepo/GRAB`). The extractor exports sequences for further processing.
- For fused world-frame training, supply a packed RoboDex rollout directory.
  The [reader](../grasp_generator/datasets/robodex_world_rollout_dataset.py)
  uses `dataset.json` and `shards/shard_000/arrays/*.npy` with subsequent
  shards numbered consecutively. Only rows with `static_data_valid == 1` are
  selected. The release includes the reader and trainer. It does not include
  a tool to collect these rollouts from the offline preprocessing outputs.

## SAPIEN planning and execution

Use a compatible RoboDex checkout at `data/githubRepo/RoboDex` or set
`--robodex-root`. It must provide `task/grasping.py` with
`DexPickSingleYCBEnv`, the selected task and the required robot modules.
Sharpa simulation also reads
`task/assets/urdf/panda_sharpa_hand_right_handonly.urdf` from RoboDex.
The simulator writes a derived `*_physical_root.urdf` beside the source URDF.

For YCB objects, point `MS_ASSET_DIR` to your ManiSkill asset directory.
The standard layout contains `assets/mani_skill2_ycb/info_pick_v0.json`
and `assets/mani_skill2_ycb/models/`. For DexGraspNet objects, point
`--dexgraspnet-mesh-root` to `meshdata/`.

## PPO experts

The [training shortcuts](../gripper2dex/README.md) use local ManiSkill assets
and LeRobot demonstrations. The mobile-base task needs
`gripper2dex/task/assets/urdf/panda_gripper_mobile_base.urdf` and its
referenced meshes. Preserve the relative structure of RoboDex's
`task/assets/` when supplying those files.

## Local files

Keep external data in `data/` and generated runs in `outputs/` or `runs/`.
Load only trusted checkpoints, MANO models and source data. Some readers
deserialize Python objects. Review the [third-party notices](../THIRD_PARTY_NOTICES.md)
before redistributing any files.
