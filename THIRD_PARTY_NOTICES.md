# Third-party notices

The [MIT License](LICENSE) applies to original DexGenTransfer contributions.
Upstream components retain their licenses.

## Adapted source

- [ManiSkill](https://github.com/haosulab/ManiSkill) provides the
  [PPO baseline](https://github.com/haosulab/ManiSkill/blob/main/examples/baselines/ppo/ppo.py)
  and the single-object YCB task on which the gripper training code is based.
  DexGenTransfer adapts the training loop, policy and environment for the two
  expert tasks. See the [upstream license](https://github.com/haosulab/ManiSkill/blob/main/LICENSE).
- RoboDex provides the fixed-base pick scene, mobile-base robot and controllers
  in [gripper2dex](gripper2dex/). Its source distribution includes the Apache
  License 2.0. The original port credits the `RoboDex-yimin-algo-check` checkout
  for the strawberry scene settings, PPO extensions, behavior cloning, resets
  from demonstrations and delta actions. The port uses project-relative paths,
  selective robot registration and two training tasks.

A copy of the [Apache License 2.0](LICENSES/Apache-2.0.txt) accompanies these
components. Preserve upstream notices when redistributing them.

## Models, datasets and media

- Obtain [MANO](https://mano.is.tue.mpg.de/), [GRAB](https://grab.is.tue.mpg.de/),
  [DexGraspNet](https://github.com/PKU-EPIC/DexGraspNet) and
  [YCB](https://www.ycbbenchmarks.com/) through their providers.
- Robot descriptions, meshes, demonstrations and externally supplied weights
  are subject to their respective terms. The project license grants no
  additional rights to these materials.
- The [overview figure](docs/teaser.jpg) comes from the DexGenTransfer
  manuscript. The [checkpoint guide](checkpoints/README.md) identifies the
  two bundled PPO policies separately from the source code.
