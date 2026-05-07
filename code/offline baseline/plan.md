# Project Plan: Differentiable Dexterous Grasp Synthesis Baseline

## 1. 项目概述 (Project Overview)
本项目旨在搭建一个基于梯度的可微抓取合成验证框架（Baseline）。
核心流程：输入物体点云与目标接触图（由平行夹爪策略生成），通过可微正向运动学（Differentiable FK）生成灵巧手表面，计算手与物体的距离场与接触热力图，并计算包含目标接触损失与防穿模损失的总 Loss，最终利用梯度下降在 Batched 级别优化灵巧手的 6 DoF 位姿与关节角。

## 2. 技术栈与依赖 (Tech Stack & Dependencies)
*   **深度学习框架**: `PyTorch` (用于张量计算、梯度回传与优化器)
*   **3D 几何与距离查询**: `PyTorch3D` (用于高效计算 Batched Point Cloud / Mesh 之间的 Chamfer Distance 或最近邻欧氏距离)
*   **可微运动学**: `pytorch_kinematics` (基于 URDF 的可微正向运动学库)
*   **其他辅助**: `trimesh` (用于模型加载与预处理), `numpy`

## 3. 核心模块设计 (Core Module Architecture)

请在编码时遵循模块化设计，将各部分解耦，具体分为以下几个类/文件：

### 3.1 运动学模块 (`kinematics_module.py`)
*   **功能**: 加载灵巧手 URDF（初期验证可默认使用开源的 Allegro Hand 或 Shadow Hand），接收 Batched 手部参数，输出手部各个连杆的 3D 变换矩阵及表面点云/Mesh。
*   **输入**:
    *   `global_poses`: Tensor, shape `(B, 6)` 或 `(B, 7)` (平移向量 + 欧拉角/四元数)。
    *   `joint_angles`: Tensor, shape `(B, J)` (J 为关节自由度)。
*   **输出**: 
    *   `hand_surface_points`: Tensor, shape `(B, N, 3)` (变换到世界坐标系下的手部表面点云)。

### 3.2 距离查询与接触图模块 (`contact_math.py`)
*   **功能**: 计算手与物体之间的几何关系，生成当前接触图。**此处必须使用“以物体为中心”的计算逻辑。**
*   **核心函数 1**: `compute_directed_distance(obj_points, hand_points)`
    *   **计算逻辑**: 必须是 Object-Centric 的有向距离。对于物体点云中的每一个点 $x$，计算其到手部表面点云中最近点 $y$ 的欧氏距离：$D(x) = \min_{y \in P_{hand}} \|x - y\|_2$。
    *   **输出**: 返回形状为 `(B, N_obj)` 的距离张量（其中 `N_obj` 为物体点云的数量）。这代表了物体表面每个点到手部的最小距离。可以利用 `PyTorch3D` 的 `knn_points` 或 `chamfer_distance` 的单向返回值来实现。
*   **核心函数 2**: `generate_contact_heatmap(distance_tensor)`
    *   根据上述生成的 `(B, N_obj)` 距离张量生成热力图。初期可使用指数衰减函数 $H = \exp(-\alpha \cdot D)$，使得距离越近的点热力值越接近 1。

### 3.3 损失函数计算模块 (`loss_module.py`)
*   **功能**: 计算可微 Loss 以指导梯度下降。
*   **Target Contact Loss** ($\mathcal{L}_{contact}$): 
    *   利用 3.2 步骤生成的“以物体表面点为基准的当前接触图”与“基于夹爪生成的目标接触图（同样定义在物体点云上）”进行对比计算，使用 MSE 或 KL 散度。
*   **Penetration Loss** ($\mathcal{L}_{pen}$): 带有容差（Tolerance）的防穿模损失。
    *   **注意穿模逻辑的反转**: 这里的距离计算需要是 Hand-Centric（即手上侵入物体的点）。计算手部进入物体内部的深度 $d$，如果 $d > \tau$（$\tau$ 为容差），则对超出部分进行平方惩罚，以允许软体手抓取时的适度形变或挤压。
*   **总 Loss**: $\mathcal{L} = \mathcal{L}_{contact} + \lambda \mathcal{L}_{pen}$

### 3.4 优化器模块 (`optimizer_loop.py`)
*   **功能**: 管理参数的初始化、Batched 前向传播与反向传播。
*   **初始化策略**: 
    *   `global_poses`: 在距离物体大于手部长度的合理空间内（如半球面）进行 Batched 随机采样（大小为 B）。
    *   `joint_angles`: 初始设定为固定姿态（即 `requires_grad=True`，但初始值统一为某个合理的微张状态）。
*   **优化过程**:
    *   将 `global_poses` 和 `joint_angles` 传入 `torch.optim.Adam`。
    *   循环迭代 `N` 步，每步执行：前向运动学 -> 距离查询 -> 计算接触图 -> 计算 Loss -> `loss.backward()` -> `optimizer.step()`。
*   **结果筛选**: 迭代结束后，比较 Batch 中 B 个样本的最终 Loss，选择 `argmin(Loss)` 作为最终验证输出。

## 4. 开发步骤建议 (Development Steps for CLI)
1.  **Step 1: 骨架搭建**: 创建上述四个 `.py` 文件，定义好类的输入输出接口（仅写函数签名和 Docstring）。
2.  **Step 2: 运动学打通**: 引入 `pytorch_kinematics`，加载一个测试 URDF，确保能输入随机参数并输出正确的 Batched 点云形状。
3.  **Step 3: 数学与 Loss 占位**: 实现 `contact_math.py` 中的欧氏距离计算和热力图生成，实现 `loss_module.py` 的基础版（暂时用简单的欧氏距离代替精确的穿模深度）。
4.  **Step 4: 优化循环**: 编写主训练脚本，将上述模块串联，使用伪造的（Dummy）物体点云和目标接触图，测试梯度是否能够正常回传并改变手部参数。