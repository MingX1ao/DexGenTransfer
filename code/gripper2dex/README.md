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

## Sharpa hybrid deployment

`eval-hybrid-sharpa-*` 会在每局 reset 后、机械臂开始运动前，通过固定的
`base_camera + side_camera` 采集当前场景 RGB-D。两路相机均为 640×480、40° FOV；
深度分别过滤到 `(0, 1.0 m)` 后投影到世界坐标，各采样 4096 点并融合成 8192 点；
默认按照 `world z > 0.002 m` 去除桌面，再重采样为 2048 个物体点。generator 真正输入的
是这 2048 个分割后物体点，而不是包含桌面背景的 8192 点。generator 和 semantic-contact refiner 随后在线计算
本局 Sharpa 手掌位姿和 20 个关节目标，因此不再复用离线 summary 中的固定姿态。
另外会用 640×480、65° FOV 的高位 `overview_camera` 记录整个机械臂、手和工作区；
它只生成 `rollout_overview_camera.mp4`，不会进入 generator 或 PPO 的策略输入。

在线规划完成后，原 PPO 的 `45 -> 8` 网络和 checkpoint 保持不变：前 7 维仍是
Panda 关节增量，第 8 维低于闭合阈值时转入 Sharpa 的 IK 抓取。执行顺序为
`PPO -> pregrasp IK -> grasp IK -> close -> settle -> contract -> PPO`。在 pregrasp 和
grasp IK 阶段手指始终保持 reset 时的张开姿态，手掌到达最终抓取位后才开始弯向
在线生成的关节目标；
contract 后保持 22 个 Sharpa 关节目标，只将机械臂控制权交还给 PPO。
在首次 handoff 触发前，脚本会将 Sharpa 的 22 个关节锁定在 reset 姿态；这是显式的
状态机约束，避免低扭矩手指因机械臂运动或物体接触被反驱，看起来像是受到了夹爪
策略控制。触发所在的仿真步仍保持锁定，从下一步 `IK_PREGRASP` 起才允许 Sharpa
控制器改变手指。`result.json` 的 `pre_handoff_hand_lock` 会记录锁定前的最大物理漂移
和锁定后的最大误差，便于回归检查。
hybrid 入口现在使用几何距离触发接管：计算虚拟 Panda TCP 到在线分割物体 AABB
的最短距离，默认小于等于 `0.12 m` 且连续满足 3 步时切换到 Sharpa。夹爪第 8 维
仍会记录在日志中，但不再参与触发条件。可通过 `HYBRID_HANDOFF_DISTANCE_M` 调整
距离阈值。
`--steps` 只计 PPO 步数，Sharpa 的 IK/闭合/contract 步数会自动加入 episode budget，
因此接管不会挤占原策略的 300 步部署时长。

```bash
code/gripper2dex/scripts/ppo.sh eval-hybrid-sharpa-box
code/gripper2dex/scripts/ppo.sh eval-hybrid-sharpa-strawberry
```

`eval-hybrid-sharpa-box` 默认使用 YCB 003。可通过 `IDS` 选择本次场景中的
单个 YCB 物体，例如：

```bash
IDS=5 code/gripper2dex/scripts/ppo.sh eval-hybrid-sharpa-box
```

也可直接调用 Python 入口并传入等价的 `--ids 5`（原有 `--obj-id 5` 仍兼容）。
夹爪 PPO checkpoint 是在 YCB 003 上训练的，因此其他 ID 属于零样本泛化测试。

Hybrid 部署默认将 PPO 的 7 维机械臂关节增量缩放为 `0.5`，并提供 600 个
PPO 步，使 PPO 控制阶段约以原先一半的速度运动。可分别覆盖缩放和步数：

```bash
HYBRID_PPO_ARM_ACTION_SCALE=0.25 HYBRID_STEPS=1200 \
  code/gripper2dex/scripts/ppo.sh eval-hybrid-sharpa-box
```

该缩放只影响 PPO 控制阶段，不影响 Sharpa 的 IK、预成形、闭合和 contract 阶段。
Hybrid box 会按 YCB 元数据中的包围盒高度，为比 YCB 003 矮的物体自动添加只与
物体碰撞的隐形支撑平面，使物体顶部与桌面上的 YCB 003 对齐。目标点仍使用环境
原始的随机规则：世界 `x/y` 在 `[-0.1, 0.1]`，`z` 比物体中心高
`0.15--0.30 m`。物体被支撑面抬高时，目标点会同步抬高以保留这一相对范围。
物体朝向沿用 generator 执行基准的 YCB 特化规则：ID 6、15、17、21、22、26、
30、31、32、37、38、43、44 使用世界 z 轴 `-90°`，其余使用 `0°`。

可对同一批物体和 seed 成对比较原始 Panda 二指夹爪 PPO 与 Sharpa hybrid：

```bash
python -m gripper2dex.scripts.batch_eval_ycb_ppo_vs_sharpa \
  --obj-id-start 0 --obj-id-end 21 --seeds 7 8 9 \
  --checkpoint code/gripper2dex/checkpoints/ckpt_676.pt \
  --generator-checkpoint outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt \
  --output-root code/gripper2dex/runs/ycb_ppo_vs_sharpa \
  --continue-on-error
```

批量脚本对每个 `(obj_id, seed)` 分别启动纯 PPO 与 hybrid，使用相同的物体
`x/y`、ID 特化 yaw、顶部对齐支撑、目标点、PPO 步数和动作缩放，并校验两份
结果中的 setting。`batch_summary.json` 汇总两种方法的成功率、绝对提升，以及
`hybrid-only` / `PPO-only` 的成对结果。可用 `--skip-existing` 断点续跑；额外的
hybrid 参数放在命令末尾的 `--` 之后。

默认 generator 为 `20260802_121404/best.pt`，分割使用上述 world-z 阈值；如需改用
学习式分割，可通过 `SEGMENTATION_CKPT=/path/to/best.pt` 启用。contract 强度默认
`0.3`，也可用 `--contract-fraction` 显式覆盖。Sharpa 使用带 90 度 L 型接口的
`panda_sharpa_hand_right_angled` 资产；虚拟 TCP 默认下移 `0.04 m`，使实际手在
pregrasp 和 grasp IK 中整体抬高 `0.04 m`。可通过
`HYBRID_TCP_CENTER_LOWER_M=0.03` 调整，设为 `0` 可关闭补偿。
结果目录除 `result.json` 外还会写出：

- `rollout_base_camera.mp4`、`rollout_side_camera.mp4`、`rollout_overview_camera.mp4`：从初始观察到 episode 结束的全程视频；
- `generator_input_object_points_world.ply`：实际输入 generator 的 2048 个分割后物体点；
- `scene_points_world.ply`：分割前、仅用于感知诊断的 8192 点融合场景点云；
- `mano_prior_world.ply`：generator 推理出的 MANO mesh；
- `refined_hand_world.ply`：semantic refinement 后的 Sharpa hand mesh。

上述三个 PLY 均使用 RoboDex world z-up 坐标系。目录还保留分相机深度过滤点云、
物体分割点云、semantic-contact 标签和初始 retarget Sharpa mesh，便于排查感知与抓取规划。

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
