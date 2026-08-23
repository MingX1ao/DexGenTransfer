"""Build DGA-compatible evaluation datasets from this project's four mesh sets.

The generated directories contain the official ``object_pcds_nors.pkl`` format
(10240 surface points with face normals), object splits, manifests, and URDFs.
The point-cloud sampler is imported from DGA's Process_your_dataset script.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[3]
EVAL_SCRIPT = ROOT / "code/grasp_generator/scripts/eval/evaluate_static_metrics_datasets.py"
DGA_PCD_SCRIPT = ROOT / "data/githubRepo/DexGrasp-Anything/Process_your_dataset/make_obj_pcds.py"


def _load_official_sampler():
    spec = importlib.util.spec_from_file_location("dga_make_obj_pcds", DGA_PCD_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {DGA_PCD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    # The official file has an example block at module scope; provide its
    # expected paths only through the function we need and avoid executing it.
    source = DGA_PCD_SCRIPT.read_text(encoding="utf-8")
    source = source.split("# Usage example", 1)[0]
    exec(compile(source, str(DGA_PCD_SCRIPT), "exec"), module.__dict__)
    return module.sample_mesh_with_normals


def _mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"invalid mesh: {path}")
    return loaded


def _write_urdf(path: Path) -> None:
    path.write_text(
        '<?xml version="1.0"?>\n<robot name="object"><link name="object">'
        f'<visual><origin xyz="0 0 0"/><geometry><mesh filename="{path.with_suffix(".obj").name}" scale="1 1 1"/></geometry></visual>'
        f'<collision><origin xyz="0 0 0"/><geometry><mesh filename="{path.with_suffix(".obj").name}" scale="1 1 1"/></geometry></collision>'
        "</link></robot>\n",
        encoding="utf-8",
    )


def _ids_from_packed(root: Path) -> set[str]:
    metadata = root / "metadata.jsonl"
    arrays = {
        int(p.parent.parent.name.split("_")[-1]): np.load(p, mmap_mode="r")
        for p in root.glob("shards/shard_*/arrays/split_id.npy")
    }
    if not metadata.is_file() or not arrays:
        raise FileNotFoundError(f"packed DexGraspNet split is unavailable under {root}")
    out: set[str] = set()
    with metadata.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            shard, local = int(row["shard_id"]), int(row["shard_local_index"])
            if int(arrays[shard][local]) == 1:
                out.add(str(row["object_code"]))
    return out


def _discover(args: argparse.Namespace) -> dict[str, list[tuple[str, Path, float]]]:
    ycb = args.ycb_root
    if ycb is None:
        from mani_skill import ASSET_DIR
        ycb = Path(ASSET_DIR) / "assets/mani_skill2_ycb/models"
    contact = sorted((p.parent.name, p, 1.0) for p in args.contactdb_root.glob("*/*.stl") if p.stem == p.parent.name)
    ycb_items = []
    for p in ycb.glob("*/textured.obj"):
        # Match evaluate_static_metrics_datasets.py: ManiSkill's visual mesh
        # carries an additional per-object scale in info_pick_v0.json.
        scale = 1.0
        info_path = p.parents[2] / "info_pick_v0.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            scale = float(info.get(p.parent.name, {}).get("scales", [1.0])[0])
        ycb_items.append((p.parent.name, p, scale))
    ycb_items.sort()
    # EGAD evaluation OBJs are millimetres; DGA operates in metres.
    egad = sorted((p.stem, p, float(args.egad_scale)) for p in args.egad_root.glob("*.obj"))
    eval_ids = set(args.dexgraspnet_ids or _ids_from_packed(args.dexgraspnet_packed_root))
    dgn = sorted((x, args.dexgraspnet_root / x / "coacd" / "decomposed.obj", float(args.dexgraspnet_scale)) for x in eval_ids)
    return {"ContactDB": contact, "YCB": ycb_items, "EGAD": egad, "DexGraspNet": dgn}


def build(args: argparse.Namespace) -> None:
    sampler = _load_official_sampler()
    objects = _discover(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, entries in objects.items():
        out = args.output_dir / dataset
        if out.exists() and args.overwrite:
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        points = {}
        manifest = {}
        for object_id, source, scale in entries:
            mesh = _mesh(source)
            if dataset == "DexGraspNet" and object_id.startswith("core-"):
                mesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float32))
            mesh.apply_scale(scale)
            points[object_id] = sampler(mesh, count=args.point_count)
            target = out / "meshes" / object_id
            target.mkdir(parents=True, exist_ok=True)
            mesh.export(target / f"{object_id}.obj")
            _write_urdf(target / f"{object_id}.urdf")
            manifest[object_id] = {"source": str(source.resolve()), "scale": scale, "point_count": args.point_count}
        with (out / "object_pcds_nors.pkl").open("wb") as handle:
            pickle.dump(points, handle, protocol=pickle.HIGHEST_PROTOCOL)
        split = {"_train_split": [], "_test_split": sorted(points), "_all_split": sorted(points)}
        (out / "grasp.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
        (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{dataset}: {len(points)} objects -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("data/DGA_eval_datasets"))
    p.add_argument("--contactdb-root", type=Path, default=Path("data/HandsAndObejects/object/contactdb"))
    p.add_argument("--ycb-root", type=Path, default=None)
    p.add_argument("--egad-root", type=Path, default=Path("data/HandsAndObejects/object/egad_eval_set"))
    p.add_argument("--dexgraspnet-root", type=Path, default=Path("data/githubRepo/DexGraspNet/meshdata"))
    p.add_argument("--dexgraspnet-packed-root", type=Path, default=Path("/mnt/ceph3/wjh/outputs/grasp_generator/dexgraspnet_robodex_world_rollouts"))
    p.add_argument("--dexgraspnet-ids", nargs="*", default=None)
    p.add_argument("--egad-scale", type=float, default=1e-3,
                   help="Convert EGAD source OBJ millimetres to metres.")
    p.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    p.add_argument("--point-count", type=int, default=10240)
    p.add_argument("--overwrite", action="store_true")
    build(p.parse_args())


if __name__ == "__main__":
    main()
