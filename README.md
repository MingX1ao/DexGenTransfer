# DexGenTransfer

**Cross-Embodiment Dexterous Grasp Generation with Training-Free Interaction Adaptation**

DexGenTransfer generates a grasp from a partial object point cloud. A conditional
variational autoencoder with a diffusion decoder predicts a MANO hand pose.
The same generator serves five robot hands. Each hand fits the MANO landmarks
and refines finger contacts using its own geometry, without further training.

<p align="center">
  <a href="https://github.com/MingX1ao/DexGenTransfer/releases/tag/video-v1.0">
    <img src="docs/teaser.jpg" width="720" alt="DexGenTransfer supplementary video. A partial RGB-D observation becomes a MANO grasp, then finger contacts guide the grasp onto five robot hands.">
  </a>
  <br>
  <a href="https://arxiv.org/abs/2612.49752"><strong>Paper (arXiv)</strong></a>
  &middot; <a href="https://github.com/MingX1ao/DexGenTransfer/releases/tag/video-v1.0"><strong>Supplementary video and chapters</strong></a>
  &middot; <a href="https://github.com/MingX1ao/DexGenTransfer/releases/download/video-v1.0/DexGenTransfer.mp4">Download MP4</a>
  (2:04, 1080p, 42.9 MiB)
</p>

The video shows simulated lifts, policy transfer from a Panda gripper to
Sharpa Wave, and real-world grasping trials with a Wuji Hand on a Franka arm.

## What you can run

| Goal | Start here | Inputs you supply |
| --- | --- | --- |
| Prepare data and train a generator | [Grasp generator](grasp_generator/README.md) | DexGraspNet or GRAB source data for preprocessing, packed samples for training |
| Generate a robot grasp from the included point cloud | [Offline inference](grasp_generator/README.md#offline-inference) | [Generator weights](#pretrained-generator) and MANO |
| Plan a grasp and simulate a lift | [SAPIEN execution](sapien_env/README.md#run-a-grasp) | [Generator weights](#pretrained-generator), MANO, RoboDex and object assets |
| Train the two Panda gripper experts | [PPO training](gripper2dex/README.md) | ManiSkill assets, LeRobot demonstrations and the trolley model for the strawberry task |

The checkout includes the [hand models](docs/assets.md#generator-and-retargeting),
a [sample point cloud](data/scene_points_world.ply), [Panda robot assets](gripper2dex/task/assets/)
and [two gripper policies](checkpoints/README.md). The full gripper-to-hand
policy transfer experiment and real-robot deployment scripts are outside this release.

## Getting started

Use Python 3.10 and Conda. The full environment targets Linux with an NVIDIA
GPU for SAPIEN rendering and GPU simulation. Run the commands from the
repository root in Bash.

```bash
git clone https://github.com/MingX1ao/DexGenTransfer.git
cd DexGenTransfer
conda env create -f environment.yml
conda activate DexGenTransfer
```

### Pretrained generator

Download the Group 3 generator from [GitHub Releases](https://github.com/MingX1ao/DexGenTransfer/releases)
([weight-v1.0](https://github.com/MingX1ao/DexGenTransfer/releases/tag/weight-v1.0)).
For inference with any of the five hands, choose the standalone exponential
moving average (EMA) weights.

| Download | Local path | Contents |
| --- | --- | --- |
| EMA weights | `checkpoints/generator/dexgentransfer_group3_ema.pt` | Inference weights and normalization settings |
| Full Group 3 checkpoint | `checkpoints/generator/group3/best.pt` | Model weights, EMA weights and optimizer state |

Both files use EMA weights by default. See the [checkpoint guide](checkpoints/README.md#grasp-generator)
to select the original model weights or inspect the training run.

### Try the generator on CPU

For this example alone, a Python 3.10 environment with PyTorch is enough.
You can skip the full Conda environment and run `python -m pip install torch==2.6.0`
if you only want to inspect the model output. The example uses random weights
and a synthetic point cloud. It does not predict a usable grasp.

```bash
python - <<'PY'
import torch
from grasp_generator.models import DDPMSchedule, GraspGeneratorModel

torch.manual_seed(0)
model = GraspGeneratorModel().eval()
cloud = torch.rand(1, 2048, 3) - 0.5
schedule = DDPMSchedule.create(num_steps=2, device=cloud.device)
grasp = model.sample(cloud, diffusion_schedule=schedule)
print(grasp.grasp_target.shape)  # torch.Size([1, 51])
PY
```

The 51 values encode wrist translation (3), global orientation (3) and
finger joint rotations (45). For a trained grasp, choose a workflow above
and follow the [asset guide](docs/assets.md).

**Check the coordinate frame before simulation.** SAPIEN expects fused
`robodex_world_z_up` observations. The offline DexGraspNet builder produces
camera-frame samples. Its checkpoints cannot be used directly for SAPIEN lifts.

## Supported hands

| Right hand | `--hand-type` | Actuated joints |
| --- | --- | ---: |
| Allegro Hand | `allegro_hand_right` | 16 |
| LEAP Hand | `leap_hand_right` | 16 |
| Shadow Hand | `shadow_hand_right` | 24 |
| Sharpa Wave | `sharpa_wave_right` | 22 |
| Wuji Hand 2 Beta 1 | `wuji_hand2_beta1_right` | 20 |

## Citation

If you use DexGenTransfer in your research, please cite our
[arXiv preprint](https://arxiv.org/abs/2612.49752).

```bibtex
@misc{wang2026dexgentransfercrossembodimentdexterousgrasp,
  title         = {{DexGenTransfer}: Cross-Embodiment Dexterous Grasp Generation
                   with Training-Free Interaction Adaptation},
  author        = {Junhao Wang and Jianshu Hu and Shuguang Li and Xiao Li and Yutong Ban},
  year          = {2026},
  eprint        = {2612.49752},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.49752}
}
```

## Contributing and licensing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and reporting guidelines.
Original project code is available under the [MIT License](LICENSE).
[Third-party notices](THIRD_PARTY_NOTICES.md) cover adapted software and
separately licensed assets.
