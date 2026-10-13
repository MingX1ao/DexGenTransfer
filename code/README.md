# 代码结构

| 目录 | 职责 |
| --- | --- |
| `grasp_generator/` | 模型、数据读取与预处理、训练、推理、手型重定向和接触优化 |
| `sapien_env/` | RGB-D 感知、仿真场景和自由手执行 |
| `gripper2dex/` | 夹爪 PPO 训练及机械臂控制 |
| `external policy/` | 外部抓取方法的适配器、独立进程和单物体执行入口 |

`grasp_generator` 不依赖 `sapien_env` 或 `gripper2dex`。仿真和外部方法
复用它提供的推理、重定向与接触优化接口。命令行脚本负责解析参数和组织流程，
共用逻辑放在所属模块中。

单文件功能直接放在所属包内；模型、数据集、推理、接触优化、重定向及仿真场景
保留目录，以便按职责查找代码。

## 共用接口

- `grasp_generator.inference.checkpoint`：checkpoint 权重、归一化和坐标约定。
- `grasp_generator.inference.runtime`：世界坐标下的推理及重定向流程。
- `grasp_generator.refinement.semantic_contacts`：几何语义接触标签。
- `grasp_generator.retargeting.hand_registry`：手型注册和适配器。
- `grasp_generator.retargeting.grasp_export`：生成结果及优化结果的网格导出。
- `sapien_env.execution`：自由手闭合、收缩及抬升流程。
- `sapien_env.simulation.object_setup`：物体位姿及支撑设置。

## 命令入口

运行模块命令时，将 `code` 加入 `PYTHONPATH`。PowerShell：

```powershell
$env:PYTHONPATH = "code"
python -m grasp_generator.scripts.train_grasp_generator --help
python -m sapien_env.execute_generator_grasp --help
python -m gripper2dex.train_ppo --help
```

数据集构建入口在 `grasp_generator.scripts.datasets`，PPO 训练快捷入口为
`gripper2dex/train_ppo.sh`。训练中的验证用于观察收敛和保存 checkpoint。
具体参数见各包 README。
