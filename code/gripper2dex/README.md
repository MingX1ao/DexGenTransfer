# gripper2dex PPO reproduction

该目录是两个夹爪 pick-and-place PPO expert 的最小独立迁移。运行时不会从
`data/githubRepo/RoboDex` 或 `data/githubRepo/RoboDex-yimin-algo-check` 导入代码，也不会向它们写文件。

## 迁移边界

| 组件 | 采用来源 | 说明 |
|---|---|---|
| Panda `pd_joint_pos`、阻抗控制器、移动底座机器人、URDF/mesh | `data/githubRepo/RoboDex` | 使用已验证仿真仓库的实现和资产 |
| 固定底座 YCB pick 场景 | `data/githubRepo/RoboDex` | 保持该仓库的场景、观测、奖励、相机和物理配置 |
| 草莓移动底座场景增量 | `data/githubRepo/RoboDex-yimin-algo-check` | 只加入该 expert 必需的底座位姿、桌子偏移、固定目标、spawn 范围和 400 Hz 配置 |
| PPO、BC、demo-init、delta action | `data/githubRepo/RoboDex-yimin-algo-check` | 保持 expert 训练和评估语义 |
| 路径解析 | 算法仓库实现 | 默认把 `runs/` 和相对数据路径固定到本目录，不依赖启动 cwd |

未迁移其他任务、灵巧手、离线 RL、Diffusion/GR00T 训练入口和数据采集脚本。`task` 仅注册：

- `PickSpecificSingleYCB-v1`
- `MobileBaseGripperPickSpecificSingleYCB-v1`

## 运行环境

固定使用：

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python
```

默认资产和 demo 路径已经写入 `scripts/ppo.sh`，可通过同名环境变量覆盖。当前
`grasp-generator` 环境已验证的稳定组合是单环境 `physx_cpu`；`GPU_ID` 只选择录像的
CUDA renderer，例如：

```bash
GPU_ID=7 code/gripper2dex/scripts/ppo.sh eval-box
GPU_ID=7 code/gripper2dex/scripts/ppo.sh eval-strawberry
```

这两个命令会在仿真中加载 checkpoint、以确定性 actor 部署 300 步，并分别输出：

- `runs/eval_box/videos/*.mp4` 和 `eval_metrics.json`
- `runs/eval_strawberry/videos/*.mp4` 和 `eval_metrics.json`

默认加载随迁移目录提供的 expert checkpoint。验证新训练出的 checkpoint 时，用 `CKPT`
覆盖即可：

```bash
GPU_ID=7 CKPT=/path/to/ckpt_1000.pt code/gripper2dex/scripts/ppo.sh eval-box
```

默认 `EVAL_ENVS=1`，用于生成易读的单视角视频。CPU PhysX 不支持同一进程内的并行
环境，因此在当前默认 backend 下只能覆盖输出目录：

```bash
GPU_ID=7 EVAL_OUTPUT_DIR=/tmp/box_eval \
  code/gripper2dex/scripts/ppo.sh eval-box
```

如需同时保存 ManiSkill HDF5 trajectory，可直接调用 Python 入口并添加
`--save-eval-trajectory`。

训练命令：

```bash
GPU_ID=7 code/gripper2dex/scripts/ppo.sh train-box
GPU_ID=7 code/gripper2dex/scripts/ppo.sh train-strawberry
```

长训练建议由调用方自行使用 `setsid/nohup` 和日志重定向。输出默认位于
`code/gripper2dex/runs/<exp_name>`；可用 `ROBODEX_RUNS_ROOT` 改写。

当前机器的 GPU PhysX 会在 SAPIEN 环境构造时以 `Bus error` 终止，这也是
`code/anygrasp_sapien` 的已验证 PPO 启动器默认使用 `physx_cpu` 的原因。脚本因此默认：

- `SIM_BACKEND=physx_cpu`
- `TRAIN_ENVS=1`、`TRAIN_EVAL_ENVS=1`、`EVAL_ENVS=1`
- `POLICY_CUDA=0`
- 训练时 `render_backend=none`，仅录像评估初始化 renderer

这条路径可用于部署、录像和功能验证，但单环境 PPO 的 batch 语义及吞吐量不同于原
expert 的 512 环境训练。换到已经确认 GPU PhysX 可用的运行环境后，可恢复原规模：

```bash
GPU_ID=7 SIM_BACKEND=physx_cuda POLICY_CUDA=1 \
  TRAIN_ENVS=512 TRAIN_EVAL_ENVS=64 EVAL_FREQ=25 \
  code/gripper2dex/scripts/ppo.sh train-box
```

## 复现约束

- `--action-delta-dims 7` 不能省略，否则 checkpoint 会被当作绝对关节目标。
- `num_steps` 和 `num_eval_steps` 必须同时为 300。
- 草莓 demo 使用 400 Hz 仿真、20 Hz 控制，不可降低 `sim_freq`。
- 只有在 GPU PhysX 可用时，才可配合 `SIM_BACKEND=physx_cuda POLICY_CUDA=1`
  使用 `EVAL_ENVS=512`（盒子）或 `EVAL_ENVS=256`（草莓）复现原报告 episode 数；
  多环境视频会被 ManiSkill 平铺显示。
- 两个 checkpoint 都是裸 `state_dict`，网络维度为 `obs_dim=45`、`act_dim=8`。

ManiSkill 的 GPU reset/step 与完整 expert 成功率评估需要使用兼容当前 SAPIEN/PhysX
版本的 GPU 运行环境；仅能访问 GPU 并不足以保证 GPU PhysX 初始化成功。
