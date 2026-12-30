# Adapted from RoboDex for DexGenTransfer. See THIRD_PARTY_NOTICES.md.
"""Runtime compatibility patches required by the verified RoboDex checkout."""

from __future__ import annotations


_PATCHED = False


def patch_maniskill_gpu_ik() -> None:
    """Fix ManiSkill 3.0.1 GPU IK regularizer sizing without editing site-packages."""
    global _PATCHED
    if _PATCHED:
        return

    import torch
    from mani_skill.agents.controllers.utils import kinematics as _kin
    from mani_skill.utils.geometry import rotation_conversions
    from mani_skill.utils.structs.pose import Pose

    kinematics_cls = _kin.Kinematics
    original = kinematics_cls.compute_ik

    def compute_ik(
        self,
        pose,
        q0,
        is_delta_pose: bool = False,
        current_pose=None,
        solver_config=None,
    ):
        if solver_config is None:
            solver_config = dict(
                type="levenberg_marquardt", solver_iterations=1, alpha=1.0
            )
        if not self.use_gpu_ik:
            return original(
                self, pose, q0, is_delta_pose, current_pose, solver_config
            )

        assert isinstance(pose, Pose) or pose.shape[1] == 6
        batch_size = pose.shape[0]
        q0 = q0[:, self.active_ancestor_joint_idxs]
        if not is_delta_pose:
            if current_pose is None:
                current_pose_mat = self.pk_chain.forward_kinematics(q0).get_matrix()
                current_pose = Pose.create_from_pq(
                    current_pose_mat[:, :3, 3],
                    rotation_conversions.matrix_to_quaternion(
                        current_pose_mat[:, :3, :3]
                    ),
                )
            if isinstance(pose, torch.Tensor):
                target_pos, target_rot = pose[:, 0:3], pose[:, 3:6]
                target_quat = rotation_conversions.matrix_to_quaternion(
                    rotation_conversions.euler_angles_to_matrix(target_rot, "XYZ")
                )
                pose = Pose.create_from_pq(target_pos, target_quat)
            translation = pose.p - current_pose.p
            quaternion = rotation_conversions.quaternion_multiply(
                pose.q, rotation_conversions.quaternion_invert(current_pose.q)
            )
            pose = Pose.create_from_pq(translation, quaternion)
        if isinstance(pose, Pose):
            delta_pose = torch.zeros(
                (batch_size, 6), device=self.device, dtype=torch.float32
            )
            delta_pose[:, 0:3] = pose.p
            delta_pose[:, 3:6] = rotation_conversions.matrix_to_euler_angles(
                rotation_conversions.quaternion_to_matrix(pose.q), "XYZ"
            )
        else:
            delta_pose = pose

        jacobian = self.pk_chain.jacobian(q0)[:, :, self.qmask]
        if solver_config["type"] == "levenberg_marquardt":
            lambd = 0.0001
            jacobian_t = jacobian.transpose(1, 2)
            controlled_dofs = int(self.qmask.sum().item())
            lhs = torch.bmm(jacobian_t, jacobian) + lambd * torch.eye(
                controlled_dofs, device=self.device
            )
            rhs = torch.bmm(jacobian_t, delta_pose.unsqueeze(-1))
            delta_joint_pos = torch.linalg.solve(lhs, rhs)
        elif solver_config["type"] == "pseudo_inverse":
            delta_joint_pos = torch.linalg.pinv(jacobian) @ delta_pose.unsqueeze(-1)
        else:
            raise ValueError(f"Unknown IK solver type: {solver_config['type']}")

        return (
            q0[:, self.qmask]
            + solver_config["alpha"] * delta_joint_pos.squeeze(-1)
        )

    kinematics_cls.compute_ik = compute_ik
    _PATCHED = True
