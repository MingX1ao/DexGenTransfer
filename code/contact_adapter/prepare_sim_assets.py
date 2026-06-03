from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from tqdm import tqdm


EXCLUDED_OBJECT_DIRS = {"contact_meshes", "sim_assets"}


@dataclass(frozen=True)
class SourceAsset:
    object_id: str
    source_type: str
    canonical_mesh: Path
    collision_mesh: Path | None = None
    visual_obj: Path | None = None
    visual_mtl: Path | None = None
    visual_texture: Path | None = None
    legacy_xml: Path | None = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare simulation-ready object asset folders from YCB-style "
            "object directories and flat contact_meshes/*.ply files."
        )
    )
    parser.add_argument(
        "--object-root",
        type=Path,
        default=Path("data/HandsAndObejects/object"),
        help="Root containing object folders and contact_meshes/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output sim_assets directory. Defaults to <object-root>/sim_assets.",
    )
    parser.add_argument(
        "--contact-mesh-dir",
        type=Path,
        default=None,
        help="Flat canonical .ply mesh directory. Defaults to <object-root>/contact_meshes.",
    )
    parser.add_argument(
        "--reconstruction",
        choices=("poisson", "tsdf"),
        default="poisson",
        help="Preferred source subdirectory for YCB-style objects.",
    )
    parser.add_argument("--mass-kg", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--static-friction", type=float, default=None)
    parser.add_argument("--dynamic-friction", type=float, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing generated files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned assets without writing files.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    prepare_sim_assets(args)


def prepare_sim_assets(args: argparse.Namespace) -> list[dict[str, Any]]:
    object_root = args.object_root
    output_dir = args.output_dir or object_root / "sim_assets"
    contact_mesh_dir = args.contact_mesh_dir or object_root / "contact_meshes"
    if not object_root.exists():
        raise FileNotFoundError(f"object_root does not exist: {object_root}")

    sources = collect_sources(
        object_root=object_root,
        contact_mesh_dir=contact_mesh_dir,
        reconstruction=args.reconstruction,
    )
    if args.dry_run:
        for source in sources:
            print(f"{source.object_id}: {source.source_type} <- {source.canonical_mesh}")
        print(f"Would prepare {len(sources)} assets under {output_dir}")
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for source in tqdm(sources, desc="prepare sim assets"):
        manifest.append(
            prepare_one_asset(
                source,
                output_dir=output_dir,
                object_root=object_root,
                mass_kg=args.mass_kg,
                scale=args.scale,
                static_friction=args.static_friction,
                dynamic_friction=args.dynamic_friction,
                overwrite=args.overwrite,
            )
        )
    manifest_path = output_dir / "manifest.jsonl"
    write_manifest(manifest_path, manifest, overwrite=True)
    print(f"Prepared {len(manifest)} assets under {output_dir}")
    print(f"Wrote manifest: {manifest_path}")
    return manifest


def collect_sources(
    *,
    object_root: Path,
    contact_mesh_dir: Path,
    reconstruction: str,
) -> list[SourceAsset]:
    sources_by_id: dict[str, SourceAsset] = {}

    for object_dir in sorted(path for path in object_root.iterdir() if path.is_dir()):
        if object_dir.name in EXCLUDED_OBJECT_DIRS:
            continue
        source_dir = object_dir / reconstruction
        canonical = source_dir / "nontextured.ply"
        if not canonical.exists():
            continue
        source = SourceAsset(
            object_id=object_dir.name,
            source_type=f"ycb_style_{reconstruction}",
            canonical_mesh=canonical,
            collision_mesh=_optional_path(source_dir / "nontextured.stl"),
            visual_obj=_optional_path(source_dir / "textured.obj"),
            visual_mtl=_optional_path(source_dir / "textured.mtl"),
            visual_texture=_optional_path(source_dir / "textured.png"),
            legacy_xml=_optional_path(source_dir / "nontextured.xml"),
        )
        sources_by_id[source.object_id] = source

    if contact_mesh_dir.exists():
        for ply_path in sorted(contact_mesh_dir.glob("*.ply")):
            object_id = ply_path.stem
            if object_id in sources_by_id:
                continue
            sources_by_id[object_id] = SourceAsset(
                object_id=object_id,
                source_type="flat_contact_mesh",
                canonical_mesh=ply_path,
            )

    return [sources_by_id[key] for key in sorted(sources_by_id)]


def prepare_one_asset(
    source: SourceAsset,
    *,
    output_dir: Path,
    object_root: Path,
    mass_kg: float,
    scale: float,
    static_friction: float | None,
    dynamic_friction: float | None,
    overwrite: bool,
) -> dict[str, Any]:
    asset_dir = output_dir / source.object_id
    mesh_dir = asset_dir / "meshes"
    urdf_dir = asset_dir / "urdf"
    legacy_dir = asset_dir / "legacy"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    urdf_dir.mkdir(parents=True, exist_ok=True)

    canonical_out = mesh_dir / "canonical.ply"
    collision_out = mesh_dir / "collision.stl"
    visual_out = mesh_dir / "visual.obj"
    visual_mtl_out = mesh_dir / "visual.mtl"
    visual_texture_out = mesh_dir / "visual.png"
    urdf_out = urdf_dir / "object.urdf"
    metadata_out = asset_dir / "metadata.json"

    copy_file(source.canonical_mesh, canonical_out, overwrite=overwrite)
    if source.collision_mesh is not None:
        copy_file(source.collision_mesh, collision_out, overwrite=overwrite)
    else:
        export_mesh(canonical_out, collision_out, overwrite=overwrite)

    has_textured_visual = (
        source.visual_obj is not None
        and source.visual_mtl is not None
        and source.visual_texture is not None
    )
    if has_textured_visual:
        copy_visual_obj_bundle(
            visual_obj=source.visual_obj,
            visual_mtl=source.visual_mtl,
            visual_texture=source.visual_texture,
            obj_out=visual_out,
            mtl_out=visual_mtl_out,
            texture_out=visual_texture_out,
            overwrite=overwrite,
        )
    else:
        export_mesh(canonical_out, visual_out, overwrite=overwrite)

    legacy_xml_rel = None
    if source.legacy_xml is not None:
        legacy_dir.mkdir(parents=True, exist_ok=True)
        legacy_xml_out = legacy_dir / "openrave_kinbody.xml"
        copy_file(source.legacy_xml, legacy_xml_out, overwrite=overwrite)
        legacy_xml_rel = relative_posix(legacy_xml_out, asset_dir)

    mesh_stats = load_mesh_stats(canonical_out, scale=scale, mass_kg=mass_kg)
    write_urdf(
        urdf_out,
        object_id=source.object_id,
        visual_mesh="../meshes/visual.obj",
        collision_mesh="../meshes/collision.stl",
        scale=scale,
        mass_kg=mass_kg,
        inertial_origin=mesh_stats["bbox_center"],
        inertia=mesh_stats["box_inertia"],
        overwrite=overwrite,
    )

    metadata = {
        "object_id": source.object_id,
        "source_type": source.source_type,
        "asset_dir": relative_posix(asset_dir, object_root),
        "canonical_mesh": relative_posix(canonical_out, asset_dir),
        "visual_mesh": relative_posix(visual_out, asset_dir),
        "visual_material": relative_posix(visual_mtl_out, asset_dir)
        if visual_mtl_out.exists()
        else None,
        "visual_texture": relative_posix(visual_texture_out, asset_dir)
        if visual_texture_out.exists()
        else None,
        "collision_mesh": relative_posix(collision_out, asset_dir),
        "urdf": relative_posix(urdf_out, asset_dir),
        "legacy_openrave_xml": legacy_xml_rel,
        "scale": scale,
        "mass_kg": mass_kg,
        "friction": {
            "static": static_friction,
            "dynamic": dynamic_friction,
        },
        "mesh_stats": mesh_stats,
        "source_paths": {
            "canonical_mesh": relative_posix(source.canonical_mesh, object_root),
            "collision_mesh": relative_posix(source.collision_mesh, object_root)
            if source.collision_mesh is not None
            else None,
            "visual_obj": relative_posix(source.visual_obj, object_root)
            if source.visual_obj is not None
            else None,
            "visual_mtl": relative_posix(source.visual_mtl, object_root)
            if source.visual_mtl is not None
            else None,
            "visual_texture": relative_posix(source.visual_texture, object_root)
            if source.visual_texture is not None
            else None,
        },
        "split": None,
        "notes": (
            "Collision mesh is an initial simulation asset. Simplify or convex-decompose "
            "if the selected simulator needs more stable contact."
        ),
    }
    write_json(metadata_out, metadata, overwrite=overwrite)
    return {
        "object_id": source.object_id,
        "metadata": relative_posix(metadata_out, output_dir),
        "urdf": relative_posix(urdf_out, output_dir),
        "source_type": source.source_type,
    }


def copy_visual_obj_bundle(
    *,
    visual_obj: Path,
    visual_mtl: Path | None,
    visual_texture: Path | None,
    obj_out: Path,
    mtl_out: Path,
    texture_out: Path,
    overwrite: bool,
) -> None:
    if should_write(obj_out, overwrite):
        text = visual_obj.read_text(encoding="utf-8", errors="ignore")
        lines = [
            "mtllib visual.mtl" if line.startswith("mtllib ") else line
            for line in text.splitlines()
        ]
        obj_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if visual_mtl is not None:
        if should_write(mtl_out, overwrite):
            text = visual_mtl.read_text(encoding="utf-8", errors="ignore")
            lines = [
                "map_Kd visual.png" if line.startswith("map_Kd ") else line
                for line in text.splitlines()
            ]
            mtl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if visual_texture is not None:
        copy_file(visual_texture, texture_out, overwrite=overwrite)


def copy_file(src: Path, dst: Path, *, overwrite: bool) -> None:
    if not should_write(dst, overwrite):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def export_mesh(src: Path, dst: Path, *, overwrite: bool) -> None:
    if not should_write(dst, overwrite):
        return
    mesh = trimesh.load_mesh(src, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Expected Trimesh for {src}, got {type(mesh)}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError(f"Cannot export empty mesh: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(dst)


def load_mesh_stats(path: Path, *, scale: float, mass_kg: float) -> dict[str, Any]:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Expected Trimesh for {path}, got {type(mesh)}")
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * float(scale)
    if vertices.size == 0:
        raise RuntimeError(f"Cannot compute mesh stats for empty mesh: {path}")
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    bbox_center = (bbox_min + bbox_max) * 0.5
    extents = np.maximum(bbox_max - bbox_min, 1e-8)
    x, y, z = extents.tolist()
    mass = float(mass_kg)
    inertia = {
        "ixx": max(mass * (y * y + z * z) / 12.0, 1e-8),
        "iyy": max(mass * (x * x + z * z) / 12.0, 1e-8),
        "izz": max(mass * (x * x + y * y) / 12.0, 1e-8),
        "ixy": 0.0,
        "ixz": 0.0,
        "iyz": 0.0,
    }
    return {
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_center": bbox_center.tolist(),
        "bbox_extents": extents.tolist(),
        "box_inertia": inertia,
    }


def write_urdf(
    path: Path,
    *,
    object_id: str,
    visual_mesh: str,
    collision_mesh: str,
    scale: float,
    mass_kg: float,
    inertial_origin: list[float],
    inertia: dict[str, float],
    overwrite: bool,
) -> None:
    if not should_write(path, overwrite):
        return
    sx = sy = sz = float(scale)
    ox, oy, oz = inertial_origin
    text = f"""<?xml version="1.0"?>
<robot name="{object_id}">
  <link name="object">
    <visual>
      <geometry>
        <mesh filename="{visual_mesh}" scale="{sx:.9g} {sy:.9g} {sz:.9g}"/>
      </geometry>
    </visual>
    <collision>
      <geometry>
        <mesh filename="{collision_mesh}" scale="{sx:.9g} {sy:.9g} {sz:.9g}"/>
      </geometry>
    </collision>
    <inertial>
      <origin xyz="{ox:.9g} {oy:.9g} {oz:.9g}" rpy="0 0 0"/>
      <mass value="{mass_kg:.9g}"/>
      <inertia
        ixx="{inertia['ixx']:.9g}" ixy="{inertia['ixy']:.9g}" ixz="{inertia['ixz']:.9g}"
        iyy="{inertia['iyy']:.9g}" iyz="{inertia['iyz']:.9g}" izz="{inertia['izz']:.9g}"/>
    </inertial>
  </link>
</robot>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if not should_write(path, overwrite):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_manifest(path: Path, rows: list[dict[str, Any]], *, overwrite: bool) -> None:
    if not should_write(path, overwrite):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def should_write(path: Path, overwrite: bool) -> bool:
    return overwrite or not path.exists()


def relative_posix(path: Path | None, start: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(start.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _optional_path(path: Path) -> Path | None:
    return path if path.exists() else None


if __name__ == "__main__":
    main()
