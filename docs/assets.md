# Data and assets

The repository includes the robot descriptions, hand meshes and a sample
observation. The additional downloads depend on your workflow. Paths below
are relative to the repository root. Keep the spelling `HandsAndObejects` to
match the original asset layout.

## Generator and retargeting

Download [MANO](https://mano.is.tue.mpg.de/) from its provider and follow
the model license. The right-hand pipeline reads
`data/HandsAndObejects/mano/models/MANO_RIGHT.pkl`. Left-hand preprocessing
also requires `MANO_LEFT.pkl`. Use `--mano-asset-root` for dataset builders
or `--mano-root` for simulation, pointing to the directory containing `models/`.

The [offline example](../grasp_generator/README.md#offline-inference) reads
[scene_points_world.ply](../data/scene_points_world.ply), a simulated
observation of YCB 003 (cracker box). It contains 8,192 points in meters in
the `robodex_world_z_up` frame. It needs a [trained generator](../checkpoints/README.md#grasp-generator)
and the MANO right-hand model. It does not need a separate object mesh.

The [hand registry](../grasp_generator/retargeting/hand_registry.py) uses the
following files in [the hand asset root](../data/HandsAndObejects/hands/).

| Hand | URDF relative to the hand asset root |
| --- | --- |
| Allegro | [`allegro_hand/allegro_hand_right_glb.urdf`](../data/HandsAndObejects/hands/allegro_hand/allegro_hand_right_glb.urdf) |
| LEAP | [`leap_hand/leap_hand_right_glb.urdf`](../data/HandsAndObejects/hands/leap_hand/leap_hand_right_glb.urdf) |
| Shadow | [`shadow_hand/shadow_hand_right.urdf`](../data/HandsAndObejects/hands/shadow_hand/shadow_hand_right.urdf) |
| Sharpa Wave | [`right_sharpa_wave/right_sharpa_wave_with_wrist.urdf`](../data/HandsAndObejects/hands/right_sharpa_wave/right_sharpa_wave_with_wrist.urdf) |
| Wuji Hand 2 | [`Wuji_hand2/hand2_beta1/body/urdf/right.urdf`](../data/HandsAndObejects/hands/Wuji_hand2/hand2_beta1/body/urdf/right.urdf) |

The [left Allegro model](../data/HandsAndObejects/hands/allegro_hand/allegro_hand_left_glb.urdf)
is available for geometry and simulation. The generator targets right hands.
To use another asset root, set `--hand-assets-root` and preserve mesh paths,
link names and frames used by the [adapters](../grasp_generator/retargeting/).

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
All five hands use the same source URDF for retargeting and free-hand
simulation. The simulator writes an ignored `*_physical_root.urdf` beside it.

For YCB objects, point `MS_ASSET_DIR` to your ManiSkill asset directory.
The standard layout contains `assets/mani_skill2_ycb/info_pick_v0.json`
and `assets/mani_skill2_ycb/models/`. For DexGraspNet objects, point
`--dexgraspnet-mesh-root` to `meshdata/`.

## PPO experts

Both [training shortcuts](../gripper2dex/README.md) use local ManiSkill YCB
assets and LeRobot demonstrations. The [robot descriptions](../gripper2dex/task/assets/urdf/)
include the mobile-base Panda and the straight and angled Sharpa assemblies.
The Sharpa assemblies share meshes with the free hand.

Only `train-strawberry` needs the PartNet-Mobility trolley (model 22870).
Obtain it through [SAPIEN](https://huggingface.co/datasets/sapien-sim/PartNetMobility)
under the provider's access terms. Copy its `textured_objs/` and `images/`
directories into the ignored `gripper2dex/task/assets/mobile_base_meshes/`
directory. For example, after extracting 22870, run the following from the
repository root.

```bash
TROLLEY=/absolute/path/to/22870
mkdir -p gripper2dex/task/assets/mobile_base_meshes
cp -R "$TROLLEY/textured_objs" "$TROLLEY/images" gripper2dex/task/assets/mobile_base_meshes/
```

## Local files

Keep external data in `data/` and generated runs in `outputs/` or `runs/`.
Load only trusted checkpoints, MANO models and source data. Some readers
deserialize Python objects. Review the [third-party notices](../THIRD_PARTY_NOTICES.md)
before redistributing any files.
