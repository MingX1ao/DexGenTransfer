# Project Plan: Differentiable Dexterous Grasp Synthesis via Aligned Distance

## 1. Project Overview
This project implements a gradient-based optimization baseline for dexterous grasping. It maps contact priors from a simple gripper (World Model) to a multi-fingered dexterous hand by optimizing hand parameters (pose and joint angles) to match a target contact heatmap while avoiding inter-penetration.

## 2. Technical Stack
- **Framework**: PyTorch (>= 2.11, for Autograd and Tensor ops)
- **Kinematics**: `pytorch_kinematics` (Differentiable Forward Kinematics)
- **Geometry**: `kornia` (for Continuous 6D Rotation representation), `trimesh` (SDF generation)
- **Visualization**: `Open3D`, `TensorBoard`

## 3. Module Specifications

### 3.1 Kinematics Module (`kinematics_module.py`)
- **Responsibility**: Map hand parameters to world-space surface points.
- **Input**: 
    - `trans`: (B, 3) Translation.
    - `rot6d`: (B, 6) Continuous rotation representation.
    - `joints`: (B, J) Joint angles.
- **Processing**: 
    1. Convert `rot6d` to rotation matrices using `kornia.geometry.conversions.rotation_6d_to_rotation_matrix`.
    2. Use `pytorch_kinematics.build_chain_from_urdf` to compute FK.
    3. Transform hand mesh vertices/sampled points to world coordinates.
- **Output**: `hand_points` (B, M, 3).

### 3.2 Contact & Distance Module (`contact_math.py`)
- **Responsibility**: Implement the GenDexGrasp Aligned Distance logic.
- **Core Function**: `compute_aligned_contact_map(obj_points, obj_normals, hand_points)`
    - **Mathematics**:
        1. For each $v_o \in \mathcal{O}$ and $v_h \in \mathcal{H}$, calculate:
           $dir_{oh} = \text{normalize}(v_o - v_h)$
           $dist_{l2} = \sqrt{\|v_o - v_h\|_2 + \epsilon}$
           $\text{alignment} = \exp[\gamma (1 - \langle dir_{oh}, n_o \rangle)]$
        2. $\mathcal{D}(v_o, \mathcal{H}) = \min_{v_h} (\text{alignment} \cdot dist_{l2})$
        3. $\mathcal{C}(v_o, \mathcal{H}) = 1 - 2(\text{sigmoid}(\mathcal{D}) - 0.5)$
    - **Implementation**: Use `torch.cdist` for $\|v_o - v_h\|_2$ and broadcasted dot products for $\langle \cdot, \cdot \rangle$.
- **Output**: `current_heatmap` (B, N).

### 3.3 Loss Module (`loss_module.py`)
- **Responsibility**: Define the optimization objective.
- **Losses**:
    - **Contact Loss**: `MSE(current_heatmap, target_heatmap)`.
    - **Penetration Loss**: 
        - Load pre-computed SDF volume of the object.
        - Use `torch.nn.functional.grid_sample` to query SDF values at `hand_points`.
        - Penalty: $\mathcal{L}_{pen} = \sum \text{relu}(-SDF)^2$.
- **Total Loss**: $\mathcal{L} = \mathcal{L}_{contact} + \lambda \mathcal{L}_{pen}$.

### 3.4 Optimization Loop (`optimizer_loop.py`)
- **Responsibility**: Orchestrate the iterative refinement.
- **Initialization**: 
    - Sample `trans` in a hemisphere above the object.
    - Initialize `joints` at a neutral rest pose.
- **Loop**:
    1. Forward Kinematics -> Hand Points.
    2. Aligned Distance -> Contact Map.
    3. Compute Loss -> Backprop.
    4. `optimizer.step()`.
    5. Log scalars and intermediate heatmaps to TensorBoard.

## 4. Engineering Constraints for Code Agent
1. **Differentiability**: All functions must use pure PyTorch ops. No `pybullet` or `scipy` in the loop.
2. **Batch Support**: All modules must handle the first dimension `B` correctly without internal loops.
3. **Numerical Stability**: Add $\epsilon=1e-8$ before square roots or normalization to avoid NaNs.
4. **Parameter Clipping**: Ensure `joint_angles` remain within URDF limits using `torch.clamp` or a sigmoid-scaling reparameterization.