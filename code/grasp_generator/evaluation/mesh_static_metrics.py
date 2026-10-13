from __future__ import annotations

from dataclasses import asdict, dataclass
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError
import torch

from sapien_env.refinement.contact_surface_regions import (
    build_finger_surface_regions,
    pose_finger_surface_regions,
)

from grasp_generator.retargeting.robot_hand_model import (
    FINGER_NAMES,
    RobotHandModel,
    RobotHandSpec,
)
from grasp_generator.retargeting.mano_model import (
    MANO_FINGER_NAMES,
    ManoModel,
    ManoModelConfig,
)


_INNER_SURFACE_HANDS = frozenset(
    {
        "right_sharpa_wave",
        "right_wuji_hand",
        "right_wuji_hand2_beta1",
        "right_shadow_hand",
        "right_allegro_hand",
        "right_leap_hand",
    }
)


@dataclass(frozen=True)
class MeshStaticEvaluationConfig:
    surface_samples_per_geometry: int = 256
    self_penetration_query_points_per_link: int = 32
    target_contact_count: int = 3
    contact_threshold_m: float = 5e-3
    friction_mu: float = 0.8
    friction_cone_edges: int = 16
    qfc_contacts_per_finger: int = 5
    qfc_contact_separation_m: float = 1.5e-3
    finger_inner_surface_samples_per_geometry: int = 64
    finger_inner_max_angle_deg: float = 60.0
    contact_scale_m: float = 4.3894784896351307e-5
    force_closure_scale: float = 4.663025646153972e-2
    object_penetration_scale_m: float = 5.327566579324082e-3
    self_penetration_scale_m: float = 3.12281741918478e-4
    joint_violation_scale: float = 1e-2
    max_object_penetration_m: float = 1.1778528511004463e-2
    object_penetration_tolerance_m: float = 8e-3
    max_self_penetration_m: float = 5e-3
    max_joint_violation: float = 1e-6
    mano_self_collision_clearance_m: float = 1e-3
    max_mano_self_collision_violation_m: float = 5.53313770087901e-4
    mano_max_joint_rotvec_rad: float = float(np.pi)
    contact_weight: float = 0.15
    force_closure_weight: float = 0.40
    object_penetration_weight: float = 0.30
    self_penetration_weight: float = 0.10
    joint_limit_weight: float = 0.05


class MeshStaticEvaluator:
    """Evaluate a robot pose against object and hand collision triangle meshes."""

    def __init__(
        self,
        *,
        robot_spec: RobotHandSpec,
        config: MeshStaticEvaluationConfig,
    ) -> None:
        self.config = config
        _validate_config(config)
        self.hand_model = RobotHandModel(robot_spec)
        self.finger_names = robot_spec.finger_names
        if int(config.target_contact_count) > len(self.finger_names):
            raise ValueError(
                "target_contact_count cannot exceed the active robot finger count "
                f"({len(self.finger_names)})"
            )
        self._adjacent_links = _adjacent_links(robot_spec)
        self._finger_surface_regions = (
            build_finger_surface_regions(
                self.hand_model,
                samples_per_geometry=int(
                    config.finger_inner_surface_samples_per_geometry
                ),
                inner_max_angle_deg=float(config.finger_inner_max_angle_deg),
            )
            if robot_spec.name in _INNER_SURFACE_HANDS
            else None
        )

    def evaluate(
        self,
        *,
        object_vertices: np.ndarray,
        object_faces: np.ndarray,
        robot_trans: np.ndarray,
        robot_global_orient: np.ndarray,
        robot_joints: np.ndarray,
    ) -> dict[str, Any]:
        object_mesh = _triangle_mesh(object_vertices, object_faces, process=False)
        characteristic_length = float(np.linalg.norm(object_mesh.extents))
        if characteristic_length <= 0.0:
            raise ValueError("object mesh must have positive extent")
        posed = self.hand_model.collision_meshes(
            trans=robot_trans,
            global_orient=robot_global_orient,
            joints=robot_joints,
        )
        hand_geometries = [
            (link, _triangle_mesh(vertices, faces))
            for link, vertices, faces in posed
        ]
        samples = [
            np.concatenate(
                (
                    np.asarray(mesh.vertices, dtype=np.float64),
                    _sample_surface(
                        mesh,
                        count=int(self.config.surface_samples_per_geometry),
                        seed=index,
                    ),
                ),
                axis=0,
            )
            for index, (_, mesh) in enumerate(hand_geometries)
        ]

        contact = self._contact_metrics(
            object_mesh,
            hand_geometries,
            samples,
            robot_trans=robot_trans,
            robot_global_orient=robot_global_orient,
            robot_joints=robot_joints,
            characteristic_length=characteristic_length,
        )
        object_penetration = _object_penetration_metrics(
            object_mesh,
            samples,
            tolerance_m=float(self.config.object_penetration_tolerance_m),
        )
        self_penetration = self._self_penetration_metrics(
            hand_geometries, samples
        )
        joint_limits = _joint_limit_metrics(
            robot_joints,
            self.hand_model.joint_limits.lower.cpu().numpy(),
            self.hand_model.joint_limits.upper.cpu().numpy(),
        )
        return _assemble_result(
            config=self.config,
            contact=contact,
            object_penetration=object_penetration,
            self_penetration=self_penetration,
            joint_limits=joint_limits,
            characteristic_length=characteristic_length,
            hand_geometry="URDF collision triangle meshes",
            self_penetration_method="non-adjacent collision-mesh signed distance",
        )

    def _contact_metrics(
        self,
        object_mesh: Any,
        hand_geometries: list[tuple[str, Any]],
        samples: list[np.ndarray],
        *,
        robot_trans: np.ndarray,
        robot_global_orient: np.ndarray,
        robot_joints: np.ndarray,
        characteristic_length: float,
    ) -> dict[str, Any]:
        if self._finger_surface_regions is None:
            by_link: dict[str, list[np.ndarray]] = {}
            for (link, _), points in zip(hand_geometries, samples, strict=True):
                by_link.setdefault(link, []).append(points)
            finger_groups = {
                finger: {
                    "finger": np.concatenate(
                        [
                            points
                            for link in self.hand_model.spec.finger_contact_links[
                                finger
                            ]
                            for points in by_link[link]
                        ],
                        axis=0,
                    )
                }
                for finger in self.finger_names
            }
            surface_source = "robot_spec_finger_contact_links"
        else:
            dtype = self.hand_model.joint_limits.lower.dtype
            device = self.hand_model.joint_limits.lower.device
            with torch.no_grad():
                posed_regions = pose_finger_surface_regions(
                    self.hand_model,
                    self._finger_surface_regions,
                    trans=torch.as_tensor(
                        robot_trans, dtype=dtype, device=device
                    ).reshape(1, 3),
                    global_orient=torch.as_tensor(
                        robot_global_orient, dtype=dtype, device=device
                    ).reshape(1, 3),
                    joints=torch.as_tensor(
                        robot_joints, dtype=dtype, device=device
                    ).reshape(1, self.hand_model.num_joints),
                )
            finger_groups = {finger: {} for finger in self.finger_names}
            for patch, points, _, inner_mask in posed_regions:
                finger_groups[patch.finger][patch.segment] = (
                    points[inner_mask].cpu().numpy().astype(np.float64)
                )
            surface_source = "calibrated_inner_finger_regions"
        return _contact_metrics_from_finger_point_groups(
            object_mesh,
            finger_groups,
            characteristic_length=characteristic_length,
            config=self.config,
            surface_source=surface_source,
            finger_names=self.finger_names,
        )

    def _self_penetration_metrics(
        self,
        hand_geometries: list[tuple[str, Any]],
        samples: list[np.ndarray],
    ) -> dict[str, Any]:
        import trimesh

        meshes_by_link: dict[str, list[Any]] = {}
        samples_by_link: dict[str, list[np.ndarray]] = {}
        for (link, mesh), points in zip(hand_geometries, samples, strict=True):
            meshes_by_link.setdefault(link, []).append(mesh)
            samples_by_link.setdefault(link, []).append(points)
        links = sorted(meshes_by_link)
        link_meshes = {
            link: trimesh.util.concatenate(meshes_by_link[link]) for link in links
        }
        link_bounds = {
            link: np.asarray(mesh.bounds, dtype=np.float64)
            for link, mesh in link_meshes.items()
        }
        link_samples = {
            link: np.concatenate(samples_by_link[link], axis=0) for link in links
        }
        depths = []
        colliding_pairs = []
        evaluated_pairs = 0
        for index, link_a in enumerate(links):
            for link_b in links[index + 1 :]:
                if frozenset((link_a, link_b)) in self._adjacent_links:
                    continue
                evaluated_pairs += 1
                bounds_a = link_bounds[link_a]
                bounds_b = link_bounds[link_b]
                if np.any(bounds_a[1] < bounds_b[0]) or np.any(
                    bounds_b[1] < bounds_a[0]
                ):
                    continue
                pair_depths = np.concatenate(
                    (
                        _inside_depths(
                            link_meshes[link_b],
                            link_samples[link_a],
                            max_query_points=int(
                                self.config.self_penetration_query_points_per_link
                            ),
                        ),
                        _inside_depths(
                            link_meshes[link_a],
                            link_samples[link_b],
                            max_query_points=int(
                                self.config.self_penetration_query_points_per_link
                            ),
                        ),
                    )
                )
                if np.any(pair_depths > 0.0):
                    colliding_pairs.append((link_a, link_b))
                    depths.append(pair_depths[pair_depths > 0.0])
        positive = np.concatenate(depths) if depths else np.zeros(0)
        summary = _penetration_summary(positive)
        return {
            **summary,
            "combined_depth_m": 0.7 * summary["max_depth_m"]
            + 0.3 * summary["p95_depth_m"],
            "colliding_link_pair_count": len(colliding_pairs),
            "evaluated_link_pair_count": evaluated_pairs,
            "colliding_link_pairs": [list(pair) for pair in colliding_pairs],
        }


class ManoMeshStaticEvaluator:
    """Evaluate MANO poses using the full skinned hand triangle mesh."""

    def __init__(
        self,
        *,
        mano_config: ManoModelConfig,
        config: MeshStaticEvaluationConfig,
    ) -> None:
        self.config = config
        _validate_config(config)
        if MANO_FINGER_NAMES != FINGER_NAMES:
            raise RuntimeError("MANO and robot finger orders disagree")
        self.mano_model = ManoModel(mano_config)
        self._finger_indices = self.mano_model.finger_vertex_indices()
        self._distal_indices = self.mano_model.finger_vertex_indices(
            ("middle", "distal")
        )
        self._vertex_labels = _mano_vertex_labels(self.mano_model)

    def evaluate(
        self,
        *,
        object_vertices: np.ndarray,
        object_faces: np.ndarray,
        mano_global_orient: np.ndarray,
        mano_hand_pose: np.ndarray,
        mano_betas: np.ndarray,
        mano_transl: np.ndarray,
    ) -> dict[str, Any]:
        output = self.mano_model.forward(
            global_orient=mano_global_orient,
            hand_pose=mano_hand_pose,
            betas=mano_betas,
            transl=mano_transl,
        )
        return self.evaluate_vertices(
            object_vertices=object_vertices,
            object_faces=object_faces,
            hand_vertices=output["vertices"][0],
            hand_faces=self.mano_model.faces,
            mano_hand_pose=mano_hand_pose,
        )

    def evaluate_vertices(
        self,
        *,
        object_vertices: np.ndarray,
        object_faces: np.ndarray,
        hand_vertices: np.ndarray,
        hand_faces: np.ndarray,
        mano_hand_pose: np.ndarray,
    ) -> dict[str, Any]:
        object_mesh = _triangle_mesh(object_vertices, object_faces, process=False)
        hand_mesh = _triangle_mesh(
            hand_vertices,
            hand_faces,
            process=False,
            require_watertight=False,
        )
        characteristic_length = float(np.linalg.norm(object_mesh.extents))
        if characteristic_length <= 0.0:
            raise ValueError("object mesh must have positive extent")
        vertices = np.asarray(hand_mesh.vertices, dtype=np.float64)
        if vertices.shape[0] != self._vertex_labels.shape[0]:
            raise ValueError("MANO vertices do not match the evaluator topology")
        face_labels = _face_majority_labels(hand_mesh.faces, self._vertex_labels)
        centroids = np.asarray(hand_mesh.triangles_center, dtype=np.float64)
        finger_points = {
            finger: np.concatenate(
                (
                    vertices[self._finger_indices[finger]],
                    centroids[face_labels == index],
                ),
                axis=0,
            )
            for index, finger in enumerate(FINGER_NAMES, start=1)
        }
        contact = _contact_metrics_from_finger_points(
            object_mesh,
            finger_points,
            characteristic_length=characteristic_length,
            config=self.config,
        )
        hand_samples = np.concatenate(
            (
                vertices,
                _sample_surface(
                    hand_mesh,
                    count=int(self.config.surface_samples_per_geometry),
                    seed=0,
                ),
            ),
            axis=0,
        )
        object_penetration = _object_penetration_metrics(
            object_mesh,
            [hand_samples],
            tolerance_m=float(self.config.object_penetration_tolerance_m),
        )
        self_penetration = _mano_self_penetration_metrics(
            vertices=vertices,
            centroids=centroids,
            face_labels=face_labels,
            finger_indices=self._finger_indices,
            distal_indices=self._distal_indices,
            vertex_labels=self._vertex_labels,
            clearance_m=self.config.mano_self_collision_clearance_m,
        )
        joint_limits = _mano_joint_limit_metrics(
            mano_hand_pose,
            max_joint_rotvec_rad=self.config.mano_max_joint_rotvec_rad,
        )
        return _assemble_result(
            config=self.config,
            contact=contact,
            object_penetration=object_penetration,
            self_penetration=self_penetration,
            joint_limits=joint_limits,
            characteristic_length=characteristic_length,
            hand_geometry="full skinned MANO triangle mesh",
            self_penetration_method=(
                "non-adjacent semantic-region surface-clearance violation"
            ),
            max_self_penetration_m=(
                self.config.max_mano_self_collision_violation_m
            ),
        )


def _contact_metrics_from_finger_points(
    object_mesh: Any,
    finger_points: dict[str, np.ndarray],
    *,
    characteristic_length: float,
    config: MeshStaticEvaluationConfig,
) -> dict[str, Any]:
    return _contact_metrics_from_finger_point_groups(
        object_mesh,
        {finger: {"finger": points} for finger, points in finger_points.items()},
        characteristic_length=characteristic_length,
        config=config,
        surface_source="full_finger_surface",
    )


def _contact_metrics_from_finger_point_groups(
    object_mesh: Any,
    finger_point_groups: dict[str, dict[str, np.ndarray]],
    *,
    characteristic_length: float,
    config: MeshStaticEvaluationConfig,
    surface_source: str,
    finger_names: tuple[str, ...] = FINGER_NAMES,
) -> dict[str, Any]:
    if set(finger_point_groups) != set(finger_names):
        raise ValueError(
            "finger_point_groups must define thumb, index, middle, ring, pinky"
        )
    per_finger = {}
    contacts = []
    active_finger_count = 0
    for finger in finger_names:
        groups = finger_point_groups[finger]
        if not groups:
            raise ValueError(f"finger surface groups for {finger} must not be empty")
        group_names = []
        points_by_group = []
        for group_name, values in groups.items():
            points = np.asarray(values, dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
                raise ValueError(
                    f"finger surface for {finger}.{group_name} must have shape (N, 3)"
                )
            points_by_group.append(
                _deterministic_subsample(points, maximum=64)
            )
            group_names.append(group_name)
        points = np.concatenate(points_by_group, axis=0)
        group_labels = np.concatenate(
            [
                np.full(points.shape[0], index, dtype=np.int64)
                for index, points in enumerate(points_by_group)
            ]
        )
        closest, distance, triangle = _closest_points(object_mesh, points)
        index = int(np.argmin(distance))
        value = float(distance[index])
        point = closest[index]
        outward_normal = object_mesh.face_normals[int(triangle[index])]
        active = value <= config.contact_threshold_m
        patch_indices = _contact_patch_indices(
            closest,
            distance,
            threshold_m=config.contact_threshold_m,
            separation_m=config.qfc_contact_separation_m,
            maximum=config.qfc_contacts_per_finger,
            group_labels=group_labels,
        )
        per_segment = {}
        for group_index, group_name in enumerate(group_names):
            group_mask = group_labels == group_index
            group_distance = distance[group_mask]
            per_segment[group_name] = {
                "distance_m": float(group_distance.min()),
                "active": bool(group_distance.min() <= config.contact_threshold_m),
                "surface_sample_count": int(group_mask.sum()),
                "qfc_contact_count": int(
                    sum(group_labels[selected] == group_index for selected in patch_indices)
                ),
            }
        per_finger[finger] = {
            "distance_m": value,
            "active": bool(active),
            "object_point": point.tolist(),
            "object_outward_normal": outward_normal.tolist(),
            "qfc_contact_count": len(patch_indices),
            "qfc_segments": sorted(
                {group_names[int(group_labels[selected])] for selected in patch_indices}
            ),
            "per_segment": per_segment,
        }
        if active:
            active_finger_count += 1
            contacts.extend(
                (
                    closest[patch_index],
                    -object_mesh.face_normals[int(triangle[patch_index])],
                )
                for patch_index in patch_indices
            )
    closest_fingers = sorted(
        values["distance_m"] for values in per_finger.values()
    )[: config.target_contact_count]
    contact_distance = float(np.mean(closest_fingers))
    epsilon, force_closure = _ferrari_canny_epsilon(
        contacts,
        center=np.asarray(object_mesh.bounding_box.centroid, dtype=np.float64),
        characteristic_length=characteristic_length,
        mu=float(config.friction_mu),
        cone_edges=int(config.friction_cone_edges),
    )
    return {
        "contact_distance_m": contact_distance,
        "active_contact_count": active_finger_count,
        "qfc_contact_count": len(contacts),
        "target_contact_count": int(config.target_contact_count),
        "contact_feasible": active_finger_count >= config.target_contact_count,
        "force_closure_epsilon": epsilon,
        "force_closure": force_closure,
        "surface_source": surface_source,
        "selection_policy": "segment_stratified_distance_then_spatial_separation",
        "per_finger": per_finger,
    }


def _contact_patch_indices(
    closest: np.ndarray,
    distance: np.ndarray,
    *,
    threshold_m: float,
    separation_m: float,
    maximum: int,
    group_labels: np.ndarray | None = None,
) -> list[int]:
    candidates = np.flatnonzero(distance <= threshold_m)
    candidates = candidates[np.argsort(distance[candidates], kind="stable")]
    selected: list[int] = []

    def select(index: int) -> None:
        if all(
            np.linalg.norm(closest[index] - closest[other]) >= separation_m
            for other in selected
        ):
            selected.append(int(index))

    if group_labels is not None:
        labels = np.asarray(group_labels, dtype=np.int64).reshape(-1)
        if labels.shape[0] != distance.shape[0]:
            raise ValueError("group_labels must align with contact distances")
        for label in dict.fromkeys(labels[candidates].tolist()):
            group_candidates = candidates[labels[candidates] == label]
            if group_candidates.size:
                select(int(group_candidates[0]))
                if len(selected) == maximum:
                    return selected
    for index in candidates:
        if int(index) in selected:
            continue
        select(int(index))
        if len(selected) == maximum:
            break
    return selected


def _assemble_result(
    *,
    config: MeshStaticEvaluationConfig,
    contact: dict[str, Any],
    object_penetration: dict[str, Any],
    self_penetration: dict[str, Any],
    joint_limits: dict[str, Any],
    characteristic_length: float,
    hand_geometry: str,
    self_penetration_method: str,
    max_self_penetration_m: float | None = None,
) -> dict[str, Any]:
    raw = {
        "contact_distance_m": contact["contact_distance_m"],
        "force_closure_epsilon": contact["force_closure_epsilon"],
        "object_penetration_m": object_penetration["combined_depth_m"],
        "object_max_penetration_m": object_penetration["max_depth_m"],
        "object_raw_penetration_m": object_penetration["raw_combined_depth_m"],
        "object_raw_max_penetration_m": object_penetration["raw_max_depth_m"],
        "self_penetration_m": self_penetration["combined_depth_m"],
        "joint_limit_violation": joint_limits["combined_violation"],
    }
    penalties = {
        "contact_distance": _lower_penalty(
            raw["contact_distance_m"], config.contact_scale_m
        ),
        "force_closure": _force_closure_penalty(
            raw["force_closure_epsilon"],
            scale=config.force_closure_scale,
            force_closure=bool(contact["force_closure"]),
        ),
        "object_penetration": _lower_penalty(
            raw["object_penetration_m"], config.object_penetration_scale_m
        ),
        "self_penetration": _lower_penalty(
            raw["self_penetration_m"], config.self_penetration_scale_m
        ),
        "joint_limits": _lower_penalty(
            raw["joint_limit_violation"], config.joint_violation_scale
        ),
    }
    weights = {
        "contact_distance": config.contact_weight,
        "force_closure": config.force_closure_weight,
        "object_penetration": config.object_penetration_weight,
        "self_penetration": config.self_penetration_weight,
        "joint_limits": config.joint_limit_weight,
    }
    validity = {
        "contact_feasible": bool(contact["contact_feasible"]),
        "force_closure": bool(contact["force_closure"]),
        "object_penetration": bool(
            object_penetration["max_depth_m"] <= config.max_object_penetration_m
        ),
        "self_penetration": bool(
            self_penetration["max_depth_m"]
            <= (
                config.max_self_penetration_m
                if max_self_penetration_m is None
                else max_self_penetration_m
            )
        ),
        "joint_limits": bool(
            joint_limits["max_violation"] <= config.max_joint_violation
        ),
    }
    return {
        "static_cost": float(
            sum(weights[name] * penalties[name] for name in weights)
        ),
        "static_valid": all(validity.values()),
        "validity": validity,
        "raw": raw,
        "penalties": penalties,
        "weights": weights,
        "contact": contact,
        "object_penetration": object_penetration,
        "self_penetration": self_penetration,
        "joint_limits": joint_limits,
        "object_characteristic_length_m": characteristic_length,
        "config": asdict(config),
        "geometry": {
            "object": "triangle_mesh",
            "hand": hand_geometry,
            "distance": "triangle-mesh proximity and signed distance",
            "self_penetration": self_penetration_method,
        },
    }


def _object_penetration_metrics(
    object_mesh: Any,
    hand_samples: list[np.ndarray],
    *,
    tolerance_m: float,
) -> dict[str, float]:
    if tolerance_m < 0.0:
        raise ValueError("object penetration tolerance must be non-negative")
    depths = _inside_depths(
        object_mesh,
        np.concatenate(hand_samples, axis=0),
        max_query_points=1024,
    )
    raw_positive = depths[depths > 0.0]
    effective_depths = np.maximum(depths - float(tolerance_m), 0.0)
    effective_positive = effective_depths[effective_depths > 0.0]
    raw_summary = _penetration_summary(raw_positive)
    summary = _penetration_summary(effective_positive)
    return {
        **summary,
        "penetrating_surface_fraction": float(
            np.count_nonzero(effective_depths) / depths.size
        ),
        "combined_depth_m": 0.7 * summary["max_depth_m"]
        + 0.3 * summary["p95_depth_m"],
        "tolerance_m": float(tolerance_m),
        "raw_max_depth_m": raw_summary["max_depth_m"],
        "raw_p95_depth_m": raw_summary["p95_depth_m"],
        "raw_combined_depth_m": 0.7 * raw_summary["max_depth_m"]
        + 0.3 * raw_summary["p95_depth_m"],
        "raw_penetrating_surface_fraction": float(
            np.count_nonzero(depths > 0.0) / depths.size
        ),
        "tolerated_surface_fraction": float(
            np.count_nonzero((depths > 0.0) & (depths <= tolerance_m))
            / depths.size
        ),
    }


def _mano_vertex_labels(mano_model: ManoModel) -> np.ndarray:
    labels = np.zeros(mano_model.skinning_weights.shape[0], dtype=np.int64)
    for index, finger in enumerate(FINGER_NAMES, start=1):
        labels[mano_model.finger_vertex_indices()[finger]] = index
    return labels


def _face_majority_labels(faces: np.ndarray, vertex_labels: np.ndarray) -> np.ndarray:
    labels = vertex_labels[np.asarray(faces, dtype=np.int64)]
    votes = np.stack(
        [np.count_nonzero(labels == index, axis=1) for index in range(6)], axis=1
    )
    return votes.argmax(axis=1)


def _mano_self_penetration_metrics(
    *,
    vertices: np.ndarray,
    centroids: np.ndarray,
    face_labels: np.ndarray,
    finger_indices: dict[str, np.ndarray],
    distal_indices: dict[str, np.ndarray],
    vertex_labels: np.ndarray,
    clearance_m: float,
) -> dict[str, Any]:
    from scipy.spatial import cKDTree

    regions = {
        finger: np.concatenate(
            (
                vertices[finger_indices[finger]],
                centroids[face_labels == index],
            ),
            axis=0,
        )
        for index, finger in enumerate(FINGER_NAMES, start=1)
    }
    palm = np.concatenate(
        (vertices[vertex_labels == 0], centroids[face_labels == 0]), axis=0
    )
    pairs = [
        (finger_a, finger_b, regions[finger_a], regions[finger_b])
        for index, finger_a in enumerate(FINGER_NAMES)
        for finger_b in FINGER_NAMES[index + 1 :]
    ]
    pairs.extend(
        (finger, "palm", vertices[distal_indices[finger]], palm)
        for finger in FINGER_NAMES
    )
    violations = []
    colliding_pairs = []
    pair_distances = {}
    for name_a, name_b, points_a, points_b in pairs:
        distance = float(cKDTree(points_b).query(points_a, workers=1)[0].min())
        violation = max(clearance_m - distance, 0.0)
        pair_name = f"{name_a}:{name_b}"
        pair_distances[pair_name] = distance
        if violation > 0.0:
            colliding_pairs.append([name_a, name_b])
            violations.append(violation)
    positive = np.asarray(violations, dtype=np.float64)
    summary = _penetration_summary(positive)
    return {
        **summary,
        "combined_depth_m": 0.7 * summary["max_depth_m"]
        + 0.3 * summary["p95_depth_m"],
        "clearance_m": float(clearance_m),
        "colliding_region_pair_count": len(colliding_pairs),
        "evaluated_region_pair_count": len(pairs),
        "colliding_region_pairs": colliding_pairs,
        "minimum_pair_distances_m": pair_distances,
    }


def _joint_limit_metrics(
    joints: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    joints = np.asarray(joints, dtype=np.float64).reshape(-1)
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    if joints.shape != lower.shape or joints.shape != upper.shape:
        raise ValueError("robot joints and joint limits must have the same shape")
    ranges = upper - lower
    if np.any(ranges <= 0.0):
        raise ValueError("joint ranges must be positive")
    violation = (
        np.maximum(lower - joints, 0.0) + np.maximum(joints - upper, 0.0)
    ) / ranges
    maximum = float(violation.max())
    mean = float(violation.mean())
    return {
        "max_violation": maximum,
        "mean_violation": mean,
        "violating_joint_count": int(np.count_nonzero(violation > 0.0)),
        "combined_violation": 0.7 * maximum + 0.3 * mean,
    }


def _mano_joint_limit_metrics(
    hand_pose: np.ndarray,
    *,
    max_joint_rotvec_rad: float,
) -> dict[str, float]:
    rotvecs = np.asarray(hand_pose, dtype=np.float64).reshape(15, 3)
    magnitudes = np.linalg.norm(rotvecs, axis=1)
    violation = np.maximum(magnitudes - max_joint_rotvec_rad, 0.0)
    violation /= max_joint_rotvec_rad
    maximum = float(violation.max())
    mean = float(violation.mean())
    return {
        "max_violation": maximum,
        "mean_violation": mean,
        "violating_joint_count": int(np.count_nonzero(violation > 0.0)),
        "combined_violation": 0.7 * maximum + 0.3 * mean,
        "max_joint_rotvec_rad": float(max_joint_rotvec_rad),
    }


def _ferrari_canny_epsilon(
    contacts: list[tuple[np.ndarray, np.ndarray]],
    *,
    center: np.ndarray,
    characteristic_length: float,
    mu: float,
    cone_edges: int,
) -> tuple[float, bool]:
    if len(contacts) < 2:
        return 0.0, False
    wrenches = []
    angles = np.linspace(0.0, 2.0 * np.pi, cone_edges, endpoint=False)
    for point, inward_normal in contacts:
        normal = _unit(inward_normal)
        tangent_a, tangent_b = _tangent_basis(normal)
        for angle in angles:
            force = _unit(
                normal
                + mu
                * (np.cos(angle) * tangent_a + np.sin(angle) * tangent_b)
            )
            torque = np.cross(point - center, force) / characteristic_length
            wrenches.append(np.concatenate((force, torque)))
    wrench_array = np.asarray(wrenches, dtype=np.float64)
    if np.linalg.matrix_rank(wrench_array - wrench_array[:1]) < 6:
        return 0.0, False
    try:
        hull = ConvexHull(wrench_array)
    except QhullError:
        return 0.0, False
    offsets = hull.equations[:, -1]
    inside = bool(np.all(offsets < -1e-10))
    if not inside:
        return 0.0, False
    normal_norms = np.linalg.norm(hull.equations[:, :-1], axis=1)
    epsilon = float(np.min(-offsets / normal_norms))
    return epsilon, epsilon > 0.0


def _closest_points(mesh: Any, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import trimesh

    closest, distance, triangle = trimesh.proximity.closest_point(mesh, points)
    if not (
        np.all(np.isfinite(closest))
        and np.all(np.isfinite(distance))
        and np.all(triangle >= 0)
    ):
        raise RuntimeError("triangle-mesh proximity query returned invalid values")
    return closest, distance, triangle


def _inside_depths(
    mesh: Any,
    points: np.ndarray,
    *,
    max_query_points: int | None = 128,
) -> np.ndarray:
    import trimesh

    points = np.asarray(points, dtype=np.float64)
    # Signed-distance queries scale poorly for the dense URDF collision meshes.
    # Self-penetration passes a small cap; object penetration uses a larger
    # deterministic cap to retain local penetration coverage at lower cost.
    if max_query_points is not None:
        points = _deterministic_subsample(points, maximum=max_query_points)
    components = mesh.metadata.get("watertight_components", (mesh,))
    signed = np.max(
        np.stack(
            [trimesh.proximity.signed_distance(part, points) for part in components]
        ),
        axis=0,
    )
    if not np.all(np.isfinite(signed)):
        raise RuntimeError("triangle-mesh signed distance returned invalid values")
    return np.maximum(np.asarray(signed, dtype=np.float64), 0.0)


def _deterministic_subsample(points: np.ndarray, *, maximum: int) -> np.ndarray:
    if maximum <= 0:
        raise ValueError("maximum must be positive")
    if points.shape[0] <= maximum:
        return points
    indices = np.linspace(0, points.shape[0] - 1, num=maximum, dtype=np.int64)
    return points[indices]


def _triangle_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    process: bool = True,
    require_watertight: bool = True,
) -> Any:
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=process)
    if mesh.faces.shape[0] == 0:
        raise ValueError("static evaluation requires a non-empty mesh")
    if require_watertight and not mesh.is_watertight:
        components = tuple(mesh.split(only_watertight=False))
        if components and all(part.is_watertight for part in components):
            for part in components:
                part.fix_normals(multibody=True)
            mesh.metadata["watertight_components"] = components
        else:
            # Some robot collision meshes are intentionally open shells. Keep
            # the original mesh for contact/surface metrics, but use a closed
            # convex hull only for signed-distance queries.  Construct the
            # proxy directly from scipy's complete QHull facets: trimesh's
            # convex_hull wrapper can occasionally drop one facet after a
            # float32 world-pose transform, making the result pose-dependent
            # and non-watertight.
            try:
                hull = ConvexHull(
                    np.asarray(mesh.vertices, dtype=np.float64),
                    qhull_options="QbB",
                )
                proxy = trimesh.Trimesh(
                    vertices=np.asarray(mesh.vertices, dtype=np.float64),
                    faces=np.asarray(hull.simplices, dtype=np.int64),
                    process=True,
                )
            except QhullError as error:
                raise ValueError(
                    "static signed-distance evaluation could not construct "
                    "a convex-hull proxy"
                ) from error
            proxy.fix_normals(multibody=True)
            if proxy.faces.shape[0] == 0 or not proxy.is_watertight:
                raise ValueError(
                    "static signed-distance evaluation requires watertight "
                    "components or a valid convex-hull proxy"
                )
            mesh.metadata["watertight_components"] = (proxy,)
            mesh.metadata["signed_distance_proxy"] = "scipy_qhull"
    mesh.fix_normals(multibody=True)
    return mesh


def _sample_surface(mesh: Any, *, count: int, seed: int) -> np.ndarray:
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if not np.all(np.isfinite(areas)) or float(areas.sum()) <= 0.0:
        raise ValueError("mesh surface area must be positive")
    rng = np.random.default_rng(seed)
    selected = triangles[
        rng.choice(triangles.shape[0], size=count, p=areas / areas.sum())
    ]
    uv = rng.random((count, 2))
    flip = uv.sum(axis=1) > 1.0
    uv[flip] = 1.0 - uv[flip]
    return (
        selected[:, 0]
        + uv[:, :1] * (selected[:, 1] - selected[:, 0])
        + uv[:, 1:] * (selected[:, 2] - selected[:, 0])
    )


def _penetration_summary(positive_depths: np.ndarray) -> dict[str, float]:
    if positive_depths.size == 0:
        return {"max_depth_m": 0.0, "p95_depth_m": 0.0}
    return {
        "max_depth_m": float(positive_depths.max()),
        "p95_depth_m": float(np.percentile(positive_depths, 95)),
    }


def _adjacent_links(robot_spec: RobotHandSpec) -> set[frozenset[str]]:
    root = ET.parse(robot_spec.urdf_path).getroot()
    return {
        frozenset(
            (
                str(joint.find("parent").attrib["link"]),
                str(joint.find("child").attrib["link"]),
            )
        )
        for joint in root.findall("joint")
    }


def _lower_penalty(value: float, scale: float) -> float:
    return float(value / (value + scale))


def _force_closure_penalty(
    epsilon: float,
    *,
    scale: float,
    force_closure: bool,
) -> float:
    return float(scale / (epsilon + scale)) if force_closure else 1.0


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return np.asarray(vector, dtype=np.float64) / norm


def _tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.asarray((0.0, 0.0, 1.0))
    if abs(float(normal[2])) >= 0.9:
        reference = np.asarray((0.0, 1.0, 0.0))
    tangent_a = _unit(np.cross(reference, normal))
    return tangent_a, _unit(np.cross(normal, tangent_a))


def _validate_config(config: MeshStaticEvaluationConfig) -> None:
    if config.surface_samples_per_geometry <= 0:
        raise ValueError("surface_samples_per_geometry must be positive")
    if config.self_penetration_query_points_per_link <= 0:
        raise ValueError(
            "self_penetration_query_points_per_link must be positive"
        )
    if config.finger_inner_surface_samples_per_geometry <= 0:
        raise ValueError(
            "finger_inner_surface_samples_per_geometry must be positive"
        )
    if not 0.0 < config.finger_inner_max_angle_deg < 90.0:
        raise ValueError("finger_inner_max_angle_deg must be in (0, 90)")
    if not 2 <= config.target_contact_count <= len(FINGER_NAMES):
        raise ValueError("target_contact_count must be in [2, 5]")
    positive = (
        config.contact_threshold_m,
        config.friction_mu,
        config.contact_scale_m,
        config.force_closure_scale,
        config.object_penetration_scale_m,
        config.self_penetration_scale_m,
        config.joint_violation_scale,
        config.mano_self_collision_clearance_m,
        config.mano_max_joint_rotvec_rad,
    )
    if any(value <= 0.0 for value in positive):
        raise ValueError(
            "metric scales, contact threshold, and friction must be positive"
        )
    thresholds = (
        config.max_object_penetration_m,
        config.object_penetration_tolerance_m,
        config.max_self_penetration_m,
        config.max_joint_violation,
        config.max_mano_self_collision_violation_m,
    )
    if any(value < 0.0 for value in thresholds):
        raise ValueError("static validity thresholds must be non-negative")
    if config.friction_cone_edges < 4:
        raise ValueError("friction_cone_edges must be at least 4")
    if config.qfc_contacts_per_finger <= 0:
        raise ValueError("qfc_contacts_per_finger must be positive")
    if config.qfc_contact_separation_m <= 0.0:
        raise ValueError("qfc_contact_separation_m must be positive")
    weights = (
        config.contact_weight,
        config.force_closure_weight,
        config.object_penetration_weight,
        config.self_penetration_weight,
        config.joint_limit_weight,
    )
    if any(weight < 0.0 for weight in weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError("static metric weights must be non-negative and sum to one")
