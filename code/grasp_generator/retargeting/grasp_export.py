"""Export generated and refined world-frame grasps independently of CLI entry points."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from grasp_generator.datasets.ply import write_point_cloud_ply, write_colored_point_cloud_ply, write_colored_mesh_ply
from grasp_generator.retargeting.robot_hand_export import UrdfVisualMeshExporter, solid_colors as _solid_colors

FINGER_COLORS = np.asarray(
    (
        (180, 180, 180),
        (235, 85, 85),
        (70, 150, 235),
        (70, 185, 105),
        (235, 175, 55),
        (170, 95, 220),
    ),
    dtype=np.uint8,
)


def export_generator_outputs(
    *,
    output_dir: Path,
    pointcloud,
    robot_spec,
    generated,
    semantic_contacts: dict[str, np.ndarray],
) -> None:
    write_point_cloud_ply(
        output_dir / "scene_points_world.ply",
        pointcloud.world_points,
        (180, 180, 180),
    )
    for camera_name, camera_points in pointcloud.filtered_points_by_source.items():
        write_point_cloud_ply(
            output_dir / f"{camera_name}_points_after_depth_filter_world.ply",
            camera_points,
            (180, 180, 180),
        )
    write_point_cloud_ply(
        output_dir / "segmented_object_points_world.ply",
        generated.object_points,
        (80, 170, 255),
    )
    write_colored_point_cloud_ply(
        output_dir / "semantic_contact_labels_world.ply",
        generated.object_points,
        FINGER_COLORS[semantic_contacts["labels"]],
    )
    mano_vertices = generated.mano_vertices
    write_colored_mesh_ply(
        output_dir / "mano_prior_world.ply",
        mano_vertices,
        generated.mano_faces,
        _solid_colors(mano_vertices.shape[0], (120, 220, 120)),
    )
    mesh_exporter = UrdfVisualMeshExporter(robot_spec.urdf_path)
    seed_vertices, seed_faces = mesh_exporter.mesh_for_pose(
        joint_names=generated.robot_joint_names,
        joints=generated.robot_joints,
        trans=generated.robot_trans,
        global_orient=generated.robot_global_orient,
    )
    write_colored_mesh_ply(
        output_dir / "retargeted_hand_world.ply",
        seed_vertices,
        seed_faces,
        _solid_colors(seed_vertices.shape[0], (255, 130, 80)),
    )


def export_refined_outputs(
    *,
    output_dir: Path,
    robot_spec,
    generated,
    refined,
) -> None:
    mesh_exporter = UrdfVisualMeshExporter(robot_spec.urdf_path)
    refined_vertices, refined_faces = mesh_exporter.mesh_for_pose(
        joint_names=generated.robot_joint_names,
        joints=refined.robot_joints,
        trans=refined.robot_trans,
        global_orient=refined.robot_global_orient,
    )
    write_colored_mesh_ply(
        output_dir / "refined_hand_world.ply",
        refined_vertices,
        refined_faces,
        _solid_colors(refined_vertices.shape[0], (80, 170, 255)),
    )
