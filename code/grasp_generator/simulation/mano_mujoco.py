from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from grasp_generator.datasets.dexgraspnet import load_obj_mesh, mesh_path_for_object
from grasp_generator.retargeting.mano_landmarks import MANO_LANDMARK_NAMES, select_mano_landmarks
from grasp_generator.retargeting.mano_model import ManoFitResult, ManoModel


@dataclass(frozen=True)
class ManoMujocoEvalConfig:
    dexgraspnet_root: Path
    proxy_radius_m: float = 0.008
    contact_threshold_m: float = 0.012
    penetration_threshold_m: float = 0.003
    min_contact_points: int = 3
    max_displacement_m: float = 0.03
    sim_steps: int = 120
    timestep_s: float = 1.0 / 240.0
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)


@dataclass(frozen=True)
class ManoMujocoEvalResult:
    metrics: dict[str, Any]
    object_points: np.ndarray
    mano_proxy_points: np.ndarray
    contact_points: np.ndarray


class ManoMujocoEvaluator:
    """Evaluate retargeted MANO grasps with lightweight MuJoCo diagnostics.

    This evaluator validates the MANO grasp. It does not validate the source
    Shadow Hand labels. The first version uses MANO landmark/tip proxy spheres
    plus the DexGraspNet object mesh to report penetration/contact metrics and a
    short MuJoCo object displacement rollout.
    """

    def __init__(self, config: ManoMujocoEvalConfig, mano_model: ManoModel) -> None:
        self.config = config
        self.mano_model = mano_model

    def evaluate(
        self,
        *,
        mano: ManoFitResult,
        object_code: str,
        object_scale: float,
        partial_points_object: np.ndarray | None = None,
    ) -> ManoMujocoEvalResult:
        mesh_path = mesh_path_for_object(
            self.config.dexgraspnet_root / "meshdata",
            object_code,
        )
        vertices, faces = load_obj_mesh(mesh_path)
        object_mesh = trimesh.Trimesh(
            vertices=np.asarray(vertices, dtype=np.float64) * float(object_scale),
            faces=np.asarray(faces, dtype=np.int64),
            process=False,
        )
        object_points = (
            np.asarray(partial_points_object, dtype=np.float32).reshape(-1, 3)
            if partial_points_object is not None
            else _sample_mesh_points(object_mesh, count=2048)
        )
        proxy = self._mano_proxy_points(mano)
        proximity = _proxy_object_proximity(
            proxy_points=proxy,
            object_mesh=object_mesh,
            contact_threshold_m=float(self.config.contact_threshold_m),
            proxy_radius_m=float(self.config.proxy_radius_m),
        )
        rollout_metrics = self._run_mujoco_rollout(
            object_mesh_path=mesh_path,
            object_scale=float(object_scale),
            proxy_points=proxy,
        )
        accepted = (
            proximity["contact_count"] >= int(self.config.min_contact_points)
            and proximity["max_penetration_m"] <= float(self.config.penetration_threshold_m)
            and rollout_metrics["object_displacement_m"] <= float(self.config.max_displacement_m)
        )
        metrics: dict[str, Any] = {
            "backend": "mujoco",
            "purpose": "retargeted_mano_grasp_stability",
            "object_code": object_code,
            "object_scale": float(object_scale),
            "proxy_radius_m": float(self.config.proxy_radius_m),
            "contact_threshold_m": float(self.config.contact_threshold_m),
            "penetration_threshold_m": float(self.config.penetration_threshold_m),
            "min_contact_points": int(self.config.min_contact_points),
            "accepted": bool(accepted),
            **{
                key: value
                for key, value in proximity.items()
                if key != "contact_points"
            },
            **rollout_metrics,
        }
        return ManoMujocoEvalResult(
            metrics=metrics,
            object_points=object_points.astype(np.float32),
            mano_proxy_points=proxy.astype(np.float32),
            contact_points=proximity["contact_points"].astype(np.float32),
        )

    def _mano_proxy_points(self, mano: ManoFitResult) -> np.ndarray:
        output = self.mano_model.forward(
            global_orient=mano.global_orient,
            hand_pose=mano.hand_pose,
            betas=mano.betas,
            transl=mano.transl,
        )
        landmarks = select_mano_landmarks(output["joints"][0], output["vertices"][0])
        landmark_map = {
            name: np.asarray(point, dtype=np.float32)
            for name, point in zip(MANO_LANDMARK_NAMES, landmarks)
        }
        proxy_points = [landmark_map["palm"]]
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            proxy_points.extend(
                _interpolate_chain(
                    [
                        landmark_map[f"{finger}_middle"],
                        landmark_map[f"{finger}_distal"],
                        landmark_map[f"{finger}_tip"],
                    ],
                    samples_per_segment=4,
                )
            )
        return np.asarray(proxy_points, dtype=np.float32)

    def _run_mujoco_rollout(
        self,
        *,
        object_mesh_path: Path,
        object_scale: float,
        proxy_points: np.ndarray,
    ) -> dict[str, Any]:
        import mujoco

        xml = _mujoco_xml(
            object_mesh_path=object_mesh_path,
            object_scale=object_scale,
            proxy_points=proxy_points,
            proxy_radius_m=float(self.config.proxy_radius_m),
            timestep_s=float(self.config.timestep_s),
            gravity=self.config.gravity,
        )
        with tempfile.TemporaryDirectory(prefix="mano_mujoco_") as tmpdir:
            xml_path = Path(tmpdir) / "scene.xml"
            xml_path.write_text(xml, encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(xml_path.as_posix())
        data = mujoco.MjData(model)
        object_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object"))
        initial_pos = np.asarray(data.xpos[object_body_id], dtype=np.float64).copy()
        max_contacts = 0
        contact_steps = 0
        for _ in range(int(self.config.sim_steps)):
            mujoco.mj_step(model, data)
            max_contacts = max(max_contacts, int(data.ncon))
            if int(data.ncon) > 0:
                contact_steps += 1
        final_pos = np.asarray(data.xpos[object_body_id], dtype=np.float64).copy()
        displacement = float(np.linalg.norm(final_pos - initial_pos))
        return {
            "sim_steps": int(self.config.sim_steps),
            "object_displacement_m": displacement,
            "max_mujoco_contacts": int(max_contacts),
            "contact_step_count": int(contact_steps),
        }


def _proxy_object_proximity(
    *,
    proxy_points: np.ndarray,
    object_mesh: trimesh.Trimesh,
    contact_threshold_m: float,
    proxy_radius_m: float,
) -> dict[str, Any]:
    closest_points, distances, _ = trimesh.proximity.closest_point(
        object_mesh,
        np.asarray(proxy_points, dtype=np.float64),
    )
    signed = _safe_signed_distance(object_mesh, proxy_points)
    effective_distances = np.asarray(distances, dtype=np.float64) - float(proxy_radius_m)
    contact_mask = effective_distances <= float(contact_threshold_m)
    penetration_depths = np.maximum(signed + float(proxy_radius_m), 0.0)
    contact_points = np.asarray(closest_points, dtype=np.float32)[contact_mask]
    return {
        "contact_count": int(np.count_nonzero(contact_mask)),
        "mean_contact_distance_m": float(np.mean(effective_distances[contact_mask]))
        if np.any(contact_mask)
        else float("inf"),
        "min_distance_m": float(np.min(effective_distances)),
        "max_penetration_m": float(np.max(penetration_depths)),
        "mean_penetration_m": float(np.mean(penetration_depths)),
        "contact_points": contact_points,
    }


def _safe_signed_distance(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    try:
        return np.asarray(trimesh.proximity.signed_distance(mesh, points), dtype=np.float64)
    except Exception:
        _, distances, _ = trimesh.proximity.closest_point(mesh, points)
        return -np.asarray(distances, dtype=np.float64)


def _sample_mesh_points(mesh: trimesh.Trimesh, *, count: int) -> np.ndarray:
    points, _ = trimesh.sample.sample_surface(mesh, count)
    return np.asarray(points, dtype=np.float32)


def _interpolate_chain(points: list[np.ndarray], *, samples_per_segment: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for start, end in zip(points[:-1], points[1:]):
        for index in range(samples_per_segment):
            alpha = index / float(samples_per_segment)
            out.append((1.0 - alpha) * start + alpha * end)
    out.append(points[-1])
    return out


def _mujoco_xml(
    *,
    object_mesh_path: Path,
    object_scale: float,
    proxy_points: np.ndarray,
    proxy_radius_m: float,
    timestep_s: float,
    gravity: tuple[float, float, float],
) -> str:
    mujoco = ET.Element("mujoco", model="mano_grasp_eval")
    ET.SubElement(
        mujoco,
        "option",
        timestep=f"{float(timestep_s):.8f}",
        gravity=" ".join(str(float(v)) for v in gravity),
    )
    asset = ET.SubElement(mujoco, "asset")
    ET.SubElement(
        asset,
        "mesh",
        name="object_mesh",
        file=Path(object_mesh_path).resolve().as_posix(),
        scale=f"{float(object_scale):.8f} {float(object_scale):.8f} {float(object_scale):.8f}",
    )
    worldbody = ET.SubElement(mujoco, "worldbody")
    object_body = ET.SubElement(worldbody, "body", name="object", pos="0 0 0")
    ET.SubElement(object_body, "freejoint", name="object_freejoint")
    ET.SubElement(
        object_body,
        "geom",
        name="object_geom",
        type="mesh",
        mesh="object_mesh",
        rgba="0.7 0.7 0.7 1",
        friction="1.5 0.1 0.01",
    )
    hand_body = ET.SubElement(worldbody, "body", name="mano_proxy", pos="0 0 0")
    for index, point in enumerate(np.asarray(proxy_points, dtype=np.float64)):
        ET.SubElement(
            hand_body,
            "geom",
            name=f"mano_proxy_{index:03d}",
            type="sphere",
            size=f"{float(proxy_radius_m):.8f}",
            pos=f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f}",
            rgba="0.2 0.5 1.0 0.55",
            friction="2.0 0.1 0.01",
        )
    return ET.tostring(mujoco, encoding="unicode")
