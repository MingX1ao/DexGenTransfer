from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from anygrasp_sapien.perception.rgbd import RgbdFrame


def draw_grasp_overlay(
    frame: RgbdFrame,
    grasps,
    output_path: str | Path,
    max_grasps: int = 10,
) -> None:
    image = Image.fromarray(np.clip(frame.rgb * 255.0, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    grippers = grasps[:max_grasps].to_open3d_geometry_list()

    for gripper in grippers:
        points, lines = _geometry_lines(gripper)
        pixels = _project_points(frame.intrinsic_cv, points)
        for start, end in lines:
            p0 = pixels[start]
            p1 = pixels[end]
            if points[start, 2] > 0 and points[end, 2] > 0 and (_in_image(p0, image.size) or _in_image(p1, image.size)):
                draw.line([tuple(p0), tuple(p1)], fill=(0, 220, 255), width=2)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


def _project_points(intrinsic: np.ndarray, points_cam: np.ndarray) -> np.ndarray:
    z = np.maximum(points_cam[:, 2], 1e-6)
    u = intrinsic[0, 0] * points_cam[:, 0] / z + intrinsic[0, 2]
    v = intrinsic[1, 1] * points_cam[:, 1] / z + intrinsic[1, 2]
    return np.stack([u, v], axis=1).round().astype(int)


def _in_image(pixel: np.ndarray, size: tuple[int, int]) -> bool:
    width, height = size
    return 0 <= pixel[0] < width and 0 <= pixel[1] < height


def _geometry_lines(geometry) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(geometry, o3d.geometry.LineSet):
        return (
            np.asarray(geometry.points, dtype=np.float64),
            np.asarray(geometry.lines, dtype=np.int64),
        )
    if isinstance(geometry, o3d.geometry.TriangleMesh):
        triangles = np.asarray(geometry.triangles, dtype=np.int64)
        edges = set()
        for a, b, c in triangles:
            edges.add(tuple(sorted((int(a), int(b)))))
            edges.add(tuple(sorted((int(b), int(c)))))
            edges.add(tuple(sorted((int(c), int(a)))))
        return np.asarray(geometry.vertices, dtype=np.float64), np.asarray(sorted(edges), dtype=np.int64)
    raise TypeError(f"Unsupported gripper geometry type: {type(geometry)!r}")


def render_anygrasp_scene(
    points_cam: np.ndarray,
    colors: np.ndarray,
    grasps,
    output_path: str | Path,
    max_grasps: int = 10,
    width: int = 1280,
    height: int = 720,
) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cloud_vis = o3d.geometry.PointCloud()
    cloud_vis.points = o3d.utility.Vector3dVector(points_cam.astype(np.float64))
    cloud_vis.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    grippers = grasps[:max_grasps].to_open3d_geometry_list()

    # Same display convention as the upstream AnyGrasp demo.
    trans_mat = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    cloud_vis.transform(trans_mat)
    for gripper in grippers:
        gripper.transform(trans_mat)

    scene = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene.scene.set_background([1.0, 1.0, 1.0, 1.0])

    point_material = o3d.visualization.rendering.MaterialRecord()
    point_material.shader = "defaultUnlit"
    point_material.point_size = 4.0
    scene.scene.add_geometry("cloud", cloud_vis, point_material)

    mesh_material = _mesh_material()
    for index, gripper in enumerate(grippers):
        if hasattr(gripper, "compute_vertex_normals"):
            gripper.compute_vertex_normals()
        scene.scene.add_geometry(f"grasp_{index}", gripper, mesh_material)

    bounds = _combined_bounds([cloud_vis, *grippers])
    center = bounds.get_center()
    extent = bounds.get_extent()
    radius = float(max(extent.max(), 1e-3) * 1.4)
    eye = center + np.array([radius, -radius, radius], dtype=np.float64)
    up = [0.0, 0.0, 1.0]
    scene.setup_camera(
        60.0,
        center.astype(np.float32),
        eye.astype(np.float32),
        np.asarray(up, dtype=np.float32),
    )

    image = scene.render_to_image()
    o3d.io.write_image(str(out), image)


def _mesh_material() -> o3d.visualization.rendering.MaterialRecord:
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLit"
    material.base_color = [0.1, 0.45, 0.95, 1.0]
    return material


def _combined_bounds(geometries) -> o3d.geometry.AxisAlignedBoundingBox:
    points = []
    for geometry in geometries:
        bbox = geometry.get_axis_aligned_bounding_box()
        points.append(bbox.get_min_bound())
        points.append(bbox.get_max_bound())
    all_points = np.asarray(points, dtype=np.float64)
    return o3d.geometry.AxisAlignedBoundingBox(
        all_points.min(axis=0),
        all_points.max(axis=0),
    )
