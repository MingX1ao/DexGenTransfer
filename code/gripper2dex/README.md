# gripper2dex PPO reproduction

该目录是两个夹爪 pick-and-place PPO expert 的最小独立迁移。运行时不会从
`data/githubRepo/RoboDex` 或 `data/githubRepo/RoboDex-yimin-algo-check` 导入代码，也不会向它们写文件。

## 迁移边界

| 组件 | 采用来源 | 说明 |
|---|---|---|
| Panda `pd_joint_pos`、阻抗控制器、移动底座机器人、URDF/mesh | `data/githubRepo/RoboDex` | 使用已验证仿真仓库的实现和资产 |
| 固定底座 YCB pick 场景 | `data/githubRepo/RoboDex` | 保持该仓库的场景、观测、奖励、相机和物理配置 |
| 草莓移动底座场景增量 | `data/githubRepo/RoboDex-yimin-algo-check` | 只加入该 expert 必需的底座位姿、桌子偏移、固定目标、spawn 范围和 400 Hz 配置 |
| PPO、BC、demo-init、delta action | `data/githubRepo/RoboDex-yimin-algo-check` | 保持 expert 训练语义 |
| 路径解析 | 算法仓库实现 | 默认把 `runs/` 和相对数据路径固定到本目录，不依赖启动 cwd |

未迁移其他任务、灵巧手、离线 RL、Diffusion/GR00T 训练入口和数据采集脚本。`task` 仅注册：

- `PickSpecificSingleYCB-v1`
- `MobileBaseGripperPickSpecificSingleYCB-v1`

## 代码结构

```text
gripper2dex/
  ppo.py          # PPO 策略网络、优化及 checkpoint
  config.py       # 训练参数
  train_ppo.py    # PPO 与 BC、demo-init 训练
  train_ppo.sh    # 盒子与草莓任务的训练快捷入口
  task/           # YCB 场景、仿真配置与机器人控制器
  utils/          # 示教数据、日志、路径和 ManiSkill 适配
```

## 训练

从仓库根目录运行，Bash：

```bash
GPU_ID=7 code/gripper2dex/train_ppo.sh train-box
GPU_ID=7 code/gripper2dex/train_ppo.sh train-strawberry
```

训练入口为 `python -m gripper2dex.train_ppo`，需要将 `code` 加入 `PYTHONPATH`。
快捷脚本的默认解释器和资产、demo 路径可通过同名环境变量覆盖。

CPU PhysX 默认配置为 `SIM_BACKEND=physx_cpu`、`TRAIN_ENVS=1`、
`TRAIN_EVAL_ENVS=1`、`POLICY_CUDA=0`。`GPU_ID` 指定 CUDA 设备。
训练中的定期验证用于观察收敛，日志和 checkpoint 写入
`code/gripper2dex/runs/<exp_name>`，可通过 `ROBODEX_RUNS_ROOT` 设置输出根目录。

确认 GPU PhysX 可用后，可使用原训练规模：

```bash
GPU_ID=7 SIM_BACKEND=physx_cuda POLICY_CUDA=1 \
  TRAIN_ENVS=512 TRAIN_EVAL_ENVS=64 EVAL_FREQ=25 \
  code/gripper2dex/train_ppo.sh train-box
```

## 训练约定

- `--action-delta-dims 7` 指定前 7 维为 Panda 关节增量。
- `num_steps` 和 `num_eval_steps` 同为 300。
- 草莓 demo 使用 400 Hz 仿真、20 Hz 控制。
- 单环境 CPU PhysX 的训练 batch 和吞吐量不同于 512 环境 GPU 训练。
- PPO checkpoint 为 `state_dict`，网络维度为 `obs_dim=45`、`act_dim=8`。
