"""Evaluate generator ablations using MANO meshes.

The four variants use these settings: groups 1--3 use their
corresponding generator checkpoints without refinement, while group 4 reuses
group 3 and adds contact optimization.  No robot hand, URDF, retargeter, or
robot-hand metric is constructed by this entry point.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from scipy.spatial import cKDTree

from sapien_env.generator.runtime import (
    _bbox_center,
    _data_normalizer_from_checkpoint,
    _denormalize_prediction,
    _load_checkpoint,
    _load_model_weights,
    _mano_translation_for_wrist,
    _partial_points_source,
    _point_translation_normalization,
    _prepare_backbone_points,
    _require_world_contract,
    _resolve_device,
    _resolve_posterior_conditioning,
    _segment_points_above_world_z,
    _target_normalizer_from_checkpoint,
    _validate_points,
)
from sapien_env.refinement.contact_refiner import (
    _estimate_outward_normals,
    _penetration_loss,
    _penetration_metrics,
    _point_cloud_sdf,
)
from grasp_generator.evaluation import ManoMeshStaticEvaluator, MeshStaticEvaluationConfig
from grasp_generator.models import (
    DDPMSchedule,
    GraspGeneratorModel,
    grasp_generator_ablation_group,
    posterior_points_source_from_checkpoint,
)
from grasp_generator.datasets.ply import write_colored_mesh_ply, write_colored_point_cloud_ply
from grasp_generator.retargeting.mano_model import (
    MANO_FINGER_NAMES,
    ManoModel,
    ManoModelConfig,
    flat_hand_mean_from_contract,
)
from grasp_generator.scripts.eval.evaluate_static_metrics_datasets import (
    DATASETS,
    DEFAULT_ROOTS,
    _dataset_scale,
    _dexgraspnet_eval_ids,
    _discover_objects,
    _load_dataset_mesh,
    _mean_ci,
    _place_mesh_on_table,
    _resolve_ycb_root,
    _sample_mesh,
    _stable_seed,
    _summarize,
    _write_json,
)


@dataclass(frozen=True)
class ManoRefinementConfig:
    steps: int = 40
    learning_rate: float = 1e-2
    top_contact_points_per_finger: int = 56
    contact_weight: float = 5.0
    seed_pose_weight: float = 0.2
    wrist_weight: float = 2.0
    penetration_weight: float = 10.0
    penetration_margin_m: float = 4e-3
    sdf_normal_neighbors: int = 16
    max_wrist_translation_m: float = 0.04
    max_wrist_rotvec_rad: float = 0.35
    max_pose_delta_rad: float = 0.35
    record_history: bool = False


@dataclass(frozen=True)
class ManoGeneration:
    object_points: np.ndarray
    wrist_translation: np.ndarray
    mano_orient: np.ndarray
    mano_hand_pose: np.ndarray
    mano_translation: np.ndarray
    mano_vertices: np.ndarray
    mano_faces: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ManoRefinementResult:
    mano_global_orient: np.ndarray
    mano_hand_pose: np.ndarray
    mano_transl: np.ndarray
    mano_vertices: np.ndarray
    history: list[dict[str, float]]
    metadata: dict[str, Any]


class ManoGeneratorRuntime:
    """Generator inference without constructing any robot-hand components."""

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        weights: str,
        posterior_conditioning: str,
        mano_root: Path,
        mano_side: str,
        diffusion_steps: int,
        mesh_point_count: int,
        world_z_min_m: float,
        device: str,
        seed: int,
        expected_group: int,
    ) -> None:
        self.checkpoint_path = checkpoint_path.resolve()
        self.device = _resolve_device(device)
        self.mesh_point_count = int(mesh_point_count)
        self.world_z_min_m = float(world_z_min_m)
        torch.manual_seed(int(seed))
        checkpoint = _load_checkpoint(self.checkpoint_path, self.device)
        _require_world_contract(checkpoint, "generator")
        actual_group = grasp_generator_ablation_group(checkpoint)
        if actual_group != expected_group:
            raise ValueError(
                f"ablation {expected_group} checkpoint reports group {actual_group}: "
                f"{self.checkpoint_path}"
            )
        self.normalizer = _data_normalizer_from_checkpoint(checkpoint)
        self.target_normalizer = _target_normalizer_from_checkpoint(checkpoint)
        self.points_source = _partial_points_source(checkpoint)
        self.translation = _point_translation_normalization(checkpoint)
        resolved_conditioning = _resolve_posterior_conditioning(
            checkpoint, requested=posterior_conditioning
        )
        posterior_source = posterior_points_source_from_checkpoint(checkpoint)
        self.generator = GraspGeneratorModel(
            posterior_conditioning=resolved_conditioning,
            posterior_points_source=posterior_source,
        ).to(self.device)
        _load_model_weights(self.generator, checkpoint, weights=weights)
        self.generator.eval()
        self.schedule = DDPMSchedule.create(
            num_steps=int(diffusion_steps), device=self.device
        )
        flat_hand_mean = flat_hand_mean_from_contract(checkpoint)
        self.mano_model = ManoModel(
            ManoModelConfig(
                mano_root=mano_root.resolve(),
                mano_side=mano_side,
                device=str(self.device),
                flat_hand_mean=flat_hand_mean,
            )
        )
        self.metadata = {
            "checkpoint": self.checkpoint_path.as_posix(),
            "weights": weights,
            "ablation_group": actual_group,
            "posterior_points_source": posterior_source,
            "posterior_conditioning": resolved_conditioning,
            "partial_points_source": self.points_source,
            "point_translation_normalization": self.translation,
            "target_normalization": self.target_normalizer.config(),
            "mano_flat_hand_mean": flat_hand_mean,
            "diffusion_steps": int(diffusion_steps),
            "sample_latent": False,
            "device": str(self.device),
            "hand_representation": "MANO",
            "robot_retargeting": False,
        }

    @torch.no_grad()
    def run(self, scene_points_world: np.ndarray) -> ManoGeneration:
        scene = _validate_points(scene_points_world, "scene_points_world")
        object_points, _ = _segment_points_above_world_z(
            scene,
            point_count=self.mesh_point_count,
            min_world_z_m=self.world_z_min_m,
            device=self.device,
        )
        object_center = _bbox_center(object_points)
        prepared = _prepare_backbone_points(
            scene_points=scene,
            object_points=object_points,
            normalizer=self.normalizer,
            source=self.points_source,
            translation=self.translation,
            object_center=object_center,
        )
        prediction = self.generator.sample(
            torch.as_tensor(prepared, dtype=torch.float32, device=self.device).unsqueeze(0),
            diffusion_schedule=self.schedule,
            sample_latent=False,
        )
        wrist, orient, hand_pose = _denormalize_prediction(
            prediction, target_normalizer=self.target_normalizer
        )
        if self.translation == "object_partial_bbox":
            wrist = wrist + object_center
        betas = np.zeros(10, dtype=np.float32)
        transl = _mano_translation_for_wrist(
            mano_model=self.mano_model,
            wrist_translation=wrist,
            global_orient=orient,
            hand_pose=hand_pose,
        )
        output = self.mano_model.forward(
            global_orient=orient,
            hand_pose=hand_pose,
            betas=betas,
            transl=transl,
        )
        return ManoGeneration(
            object_points=object_points,
            wrist_translation=wrist.astype(np.float32),
            mano_orient=orient.astype(np.float32),
            mano_hand_pose=hand_pose.astype(np.float32),
            mano_translation=transl.astype(np.float32),
            mano_vertices=output["vertices"][0],
            mano_faces=self.mano_model.faces,
            metadata={"object_point_count": int(object_points.shape[0])},
        )


class ManoContactRefiner:
    """Optimize MANO pose against seed-derived semantic contact targets."""

    def __init__(self, *, mano_model: ManoModel, config: ManoRefinementConfig) -> None:
        self.mano_model = mano_model
        self.config = config
        self.device = mano_model._device
        self.finger_indices = mano_model.finger_vertex_indices()

    def refine(self, *, generated: ManoGeneration) -> ManoRefinementResult:
        config = self.config
        points = torch.as_tensor(
            generated.object_points, dtype=torch.float32, device=self.device
        )
        normals = _estimate_outward_normals(
            points, neighbors=int(config.sdf_normal_neighbors)
        )
        targets = self._contact_targets(generated.object_points, generated.mano_vertices)
        orient0 = torch.as_tensor(
            generated.mano_orient, dtype=torch.float32, device=self.device
        ).reshape(1, 3)
        pose0 = torch.as_tensor(
            generated.mano_hand_pose, dtype=torch.float32, device=self.device
        ).reshape(1, 45)
        transl0 = torch.as_tensor(
            generated.mano_translation, dtype=torch.float32, device=self.device
        ).reshape(1, 3)
        betas = torch.zeros((1, 10), dtype=torch.float32, device=self.device)
        orient_delta = torch.nn.Parameter(torch.zeros_like(orient0))
        pose_delta = torch.nn.Parameter(torch.zeros_like(pose0))
        transl_delta = torch.nn.Parameter(torch.zeros_like(transl0))
        optimizer = torch.optim.Adam(
            [orient_delta, pose_delta, transl_delta], lr=float(config.learning_rate)
        )
        history: list[dict[str, float]] = []
        initial_penetration: dict[str, float] | None = None
        for step in range(int(config.steps)):
            optimizer.zero_grad(set_to_none=True)
            orient, pose, transl = self._bounded_pose(
                orient0, pose0, transl0, orient_delta, pose_delta, transl_delta
            )
            vertices = self.mano_model._mano(
                global_orient=orient, hand_pose=pose, betas=betas, transl=transl
            ).vertices[0]
            contact_losses = []
            for finger, target in targets.items():
                indices = torch.as_tensor(
                    self.finger_indices[finger], dtype=torch.long, device=self.device
                )
                hand_points = vertices[indices]
                target_points = torch.as_tensor(
                    target, dtype=torch.float32, device=self.device
                )
                contact_losses.append(torch.cdist(target_points, hand_points).min(dim=1).values.mean())
            contact_loss = torch.stack(contact_losses).mean()
            signed_distances = _point_cloud_sdf(vertices, points, normals)
            penetration_loss = _penetration_loss(
                signed_distances, margin_m=float(config.penetration_margin_m)
            )
            if initial_penetration is None:
                initial_penetration = _penetration_metrics(signed_distances)
            pose_seed_loss = pose_delta.square().mean()
            wrist_loss = transl_delta.square().mean() + orient_delta.square().mean()
            total = (
                float(config.contact_weight) * contact_loss
                + float(config.seed_pose_weight) * pose_seed_loss
                + float(config.wrist_weight) * wrist_loss
                + float(config.penetration_weight) * penetration_loss
            )
            total.backward()
            optimizer.step()
            if config.record_history and (
                step == 0 or step == config.steps - 1 or (step + 1) % 25 == 0
            ):
                history.append(
                    {
                        "step": float(step + 1),
                        "total": float(total.detach().cpu()),
                        "contact": float(contact_loss.detach().cpu()),
                        "pose_seed": float(pose_seed_loss.detach().cpu()),
                        "wrist": float(wrist_loss.detach().cpu()),
                        "penetration": float(penetration_loss.detach().cpu()),
                    }
                )
        with torch.no_grad():
            orient, pose, transl = self._bounded_pose(
                orient0, pose0, transl0, orient_delta, pose_delta, transl_delta
            )
            vertices = self.mano_model._mano(
                global_orient=orient, hand_pose=pose, betas=betas, transl=transl
            ).vertices[0]
            final_penetration = _penetration_metrics(
                _point_cloud_sdf(vertices, points, normals)
            )
        return ManoRefinementResult(
            mano_global_orient=orient[0].cpu().numpy().astype(np.float32),
            mano_hand_pose=pose[0].cpu().numpy().astype(np.float32),
            mano_transl=transl[0].cpu().numpy().astype(np.float32),
            mano_vertices=vertices.cpu().numpy().astype(np.float32),
            history=history,
            metadata={
                "method": "MANO semantic contact optimization",
                "active_fingers": list(targets),
                "selected_points_per_finger": {
                    finger: int(value.shape[0]) for finger, value in targets.items()
                },
                "initial_penetration": initial_penetration,
                "final_penetration": final_penetration,
                "config": asdict(config),
            },
        )

    def _contact_targets(
        self, object_points: np.ndarray, hand_vertices: np.ndarray
    ) -> dict[str, np.ndarray]:
        points = torch.as_tensor(object_points, dtype=torch.float32, device=self.device)
        vertices = torch.as_tensor(hand_vertices, dtype=torch.float32, device=self.device)
        targets = {}
        count = min(int(self.config.top_contact_points_per_finger), len(object_points))
        for finger in MANO_FINGER_NAMES:
            indices = torch.as_tensor(
                self.finger_indices[finger], dtype=torch.long, device=self.device
            )
            distances = torch.cdist(points, vertices[indices]).min(dim=1).values
            selected = torch.topk(distances, k=count, largest=False).indices
            targets[finger] = points[selected].cpu().numpy().astype(np.float32)
        return targets

    def _bounded_pose(
        self,
        orient0: torch.Tensor,
        pose0: torch.Tensor,
        transl0: torch.Tensor,
        orient_delta: torch.Tensor,
        pose_delta: torch.Tensor,
        transl_delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            orient0
            + float(self.config.max_wrist_rotvec_rad) * torch.tanh(orient_delta),
            pose0 + float(self.config.max_pose_delta_rad) * torch.tanh(pose_delta),
            transl0
            + float(self.config.max_wrist_translation_m) * torch.tanh(transl_delta),
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ablations", type=int, nargs="+", choices=(1, 2, 3, 4), default=(1, 2, 3, 4))
    parser.add_argument("--group1-checkpoint", type=Path, default=None)
    parser.add_argument("--group2-checkpoint", type=Path, default=None)
    parser.add_argument("--group3-checkpoint", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--contactdb-root", type=Path, default=DEFAULT_ROOTS["ContactDB"])
    parser.add_argument("--ycb-root", type=Path, default=None)
    parser.add_argument("--egad-root", type=Path, default=DEFAULT_ROOTS["EGAD"])
    parser.add_argument("--dexgraspnet-mesh-root", type=Path, default=DEFAULT_ROOTS["DexGraspNet"])
    parser.add_argument("--dexgraspnet-eval-list", type=Path, default=None)
    parser.add_argument(
        "--dexgraspnet-packed-root",
        type=Path,
        default=Path("outputs/grasp_generator/dexgraspnet_world_rollouts"),
    )
    parser.add_argument("--egad-scale", type=float, default=1e-3)
    parser.add_argument("--dexgraspnet-scale", type=float, default=0.1)
    parser.add_argument("--mesh-point-count", type=int, default=8192)
    parser.add_argument("--generator-weights", choices=("ema", "model"), default="ema")
    parser.add_argument(
        "--posterior-conditioning",
        choices=("auto", "target_film", "full_feature_only"),
        default="auto",
    )
    parser.add_argument("--mano-root", type=Path, default=Path("data/HandsAndObejects/mano"))
    parser.add_argument("--mano-side", choices=("right", "left"), default="right")
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--world-z-segmentation-min-m", type=float, default=0.0)
    parser.add_argument("--surface-samples-per-geometry", type=int, default=256)
    parser.add_argument("--refinement-steps", type=int, default=40)
    parser.add_argument("--refinement-learning-rate", type=float, default=1e-2)
    parser.add_argument("--refinement-top-contact-points-per-finger", type=int, default=56)
    parser.add_argument("--refinement-contact-weight", type=float, default=5.0)
    parser.add_argument("--refinement-seed-pose-weight", type=float, default=0.2)
    parser.add_argument("--refinement-wrist-weight", type=float, default=2.0)
    parser.add_argument("--refinement-penetration-weight", type=float, default=10.0)
    parser.add_argument("--refinement-penetration-margin-m", type=float, default=4e-3)
    parser.add_argument("--refinement-sdf-normal-neighbors", type=int, default=16)
    parser.add_argument("--refinement-max-wrist-translation-m", type=float, default=0.04)
    parser.add_argument("--refinement-max-wrist-rotvec-rad", type=float, default=0.35)
    parser.add_argument("--refinement-max-pose-delta-rad", type=float, default=0.35)
    parser.add_argument("--record-refinement-history", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--objects-per-dataset",
        type=int,
        default=10,
        help="Number of objects per dataset to export as PLY visualizations (default: 10).",
    )
    parser.add_argument(
        "--max-objects-per-dataset",
        type=int,
        default=0,
        help="Optional evaluation limit; zero evaluates all discovered objects (default: 0).",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> None:
    report = evaluate(build_arg_parser().parse_args())
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    groups = sorted(set(int(value) for value in args.ablations))
    checkpoint_paths = {
        1: args.group1_checkpoint,
        2: args.group2_checkpoint,
        3: args.group3_checkpoint,
    }
    required_network_groups = sorted({3 if group == 4 else group for group in groups})
    runtimes = {
        group: ManoGeneratorRuntime(
            checkpoint_path=checkpoint_paths[group],
            weights=args.generator_weights,
            posterior_conditioning=args.posterior_conditioning,
            mano_root=args.mano_root,
            mano_side=args.mano_side,
            diffusion_steps=args.diffusion_steps,
            mesh_point_count=args.mesh_point_count,
            world_z_min_m=args.world_z_segmentation_min_m,
            device=args.device,
            seed=args.seed,
            expected_group=group,
        )
        for group in required_network_groups
    }
    evaluation_config = MeshStaticEvaluationConfig(
        surface_samples_per_geometry=args.surface_samples_per_geometry
    )
    evaluators = {
        group: ManoMeshStaticEvaluator(
            mano_config=runtime.mano_model.config, config=evaluation_config
        )
        for group, runtime in runtimes.items()
    }
    refinement_config = _refinement_config(args)
    refiner = (
        ManoContactRefiner(mano_model=runtimes[3].mano_model, config=refinement_config)
        if 4 in groups
        else None
    )
    ycb_root = _resolve_ycb_root(args.ycb_root)
    roots = {
        "ContactDB": args.contactdb_root,
        "YCB": ycb_root,
        "EGAD": args.egad_root,
        "DexGraspNet": args.dexgraspnet_mesh_root,
    }
    objects = _discover_objects(args, roots, _dexgraspnet_eval_ids(args))
    records: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(group): {dataset: [] for dataset in args.datasets} for group in groups
    }
    for dataset in args.datasets:
        selected = objects[dataset]
        # Evaluate the complete discovered dataset by default.  The separate
        # objects-per-dataset count controls visualization exports only.
        if args.max_objects_per_dataset:
            selected = selected[: args.max_objects_per_dataset]
        export_ids = {
            object_id for object_id, _ in selected[: args.objects_per_dataset]
        }
        iterator = tqdm(
            selected,
            desc=f"MANO ablations {dataset}",
            unit="object",
            disable=args.no_progress,
        )
        for object_id, mesh_path in iterator:
            vertices, faces = _load_dataset_mesh(
                dataset, object_id, mesh_path, roots[dataset]
            )
            scale = _dataset_scale(dataset, args)
            vertices = _place_mesh_on_table(vertices * np.float32(scale))
            object_seed = _stable_seed(args.seed, dataset, object_id)
            points = _sample_mesh(vertices, faces, args.mesh_point_count, object_seed)
            generated_by_group: dict[int, ManoGeneration] = {}
            for group in required_network_groups:
                try:
                    _seed_all(object_seed)
                    generated_by_group[group] = runtimes[group].run(points)
                except Exception as error:
                    if not args.continue_on_error:
                        raise
                    for ablation in groups:
                        if (3 if ablation == 4 else ablation) == group:
                            record = _error_record(dataset, object_id, error)
                            records[str(ablation)][dataset].append(record)
                            _write_json(
                                output_dir / f"ablation_{ablation}" / "objects" / dataset / f"{object_id}.json",
                                record,
                            )
            for ablation in groups:
                network_group = 3 if ablation == 4 else ablation
                if network_group not in generated_by_group:
                    continue
                try:
                    result = _evaluate_generated(
                        ablation=ablation,
                        dataset=dataset,
                        object_id=object_id,
                        mesh_path=mesh_path,
                        scale=scale,
                        seed=object_seed,
                        vertices=vertices,
                        faces=faces,
                        generated=generated_by_group[network_group],
                        evaluator=evaluators[network_group],
                        refiner=refiner if ablation == 4 else None,
                        export_dir=(
                            output_dir
                            / f"ablation_{ablation}"
                            / "exports"
                            / dataset
                            / object_id
                        )
                        if object_id in export_ids
                        else None,
                    )
                except Exception as error:
                    if not args.continue_on_error:
                        raise
                    result = _error_record(dataset, object_id, error)
                records[str(ablation)][dataset].append(result)
                _write_json(
                    output_dir / f"ablation_{ablation}" / "objects" / dataset / f"{object_id}.json",
                    result,
                )
    summary = {
        str(group): {
            dataset: _summarize(records[str(group)][dataset])
            for dataset in args.datasets
        }
        for group in groups
    }
    report = {
        "experiment": "evaluation plan section 6.4",
        "hand_representation": "MANO only",
        "robot_hands_used": False,
        "one_grasp_per_object": True,
        "visualization_objects_per_dataset": int(args.objects_per_dataset),
        "evaluation_object_limit_per_dataset": int(args.max_objects_per_dataset),
        "ablations": {
            str(group): {
                "partial_point_cloud_branch": True,
                "complete_point_cloud_branch": group >= 2,
                "latent_alignment_loss": group >= 3,
                "contact_optimization_refinement": group == 4,
                "checkpoint_group": 3 if group == 4 else group,
                "runtime": runtimes[3 if group == 4 else group].metadata,
            }
            for group in groups
        },
        "object_counts": {name: len(rows) for name, rows in objects.items()},
        "evaluation_config": asdict(evaluation_config),
        "refinement_config": asdict(refinement_config),
        "summary": summary,
        "records": records,
    }
    _write_json(output_dir / "report.json", report)
    return report


def _evaluate_generated(
    *,
    ablation: int,
    dataset: str,
    object_id: str,
    mesh_path: Path,
    scale: float,
    seed: int,
    vertices: np.ndarray,
    faces: np.ndarray,
    generated: ManoGeneration,
    evaluator: ManoMeshStaticEvaluator,
    refiner: ManoContactRefiner | None,
    export_dir: Path | None,
) -> dict[str, Any]:
    refined = refiner.refine(generated=generated) if refiner is not None else None
    hand_vertices = generated.mano_vertices if refined is None else refined.mano_vertices
    hand_pose = generated.mano_hand_pose if refined is None else refined.mano_hand_pose
    metrics = evaluator.evaluate_vertices(
        object_vertices=vertices,
        object_faces=faces,
        hand_vertices=hand_vertices,
        hand_faces=generated.mano_faces,
        mano_hand_pose=hand_pose,
    )
    ply_exports = None
    if export_dir is not None:
        ply_exports = _export_mano_plys(
            export_dir=export_dir,
            object_vertices=vertices,
            object_faces=faces,
            mano_vertices=hand_vertices,
            mano_faces=generated.mano_faces,
            object_points=generated.object_points,
            mano_finger_indices=evaluator._finger_indices,
        )
    return {
        "ablation": ablation,
        "dataset": dataset,
        "object_id": object_id,
        "mesh_path": mesh_path.resolve().as_posix(),
        "mesh_scale": scale,
        "seed": seed,
        "hand_representation": "MANO",
        "refinement": None if refined is None else refined.metadata,
        "metrics": metrics,
        "ply_exports": ply_exports,
    }


def _export_mano_plys(
    *,
    export_dir: Path,
    object_vertices: np.ndarray,
    object_faces: np.ndarray,
    mano_vertices: np.ndarray,
    mano_faces: np.ndarray,
    object_points: np.ndarray,
    mano_finger_indices: dict[str, np.ndarray],
) -> dict[str, str]:
    """Export the same basic inspection assets as the robot-hand evaluator."""
    export_dir.mkdir(parents=True, exist_ok=True)
    object_path = export_dir / "object_mesh.ply"
    mano_path = export_dir / "mano.ply"
    contact_path = export_dir / "semantic_contact.ply"
    write_colored_mesh_ply(
        object_path,
        object_vertices,
        object_faces,
        np.tile(np.asarray((180, 180, 180), dtype=np.uint8), (len(object_vertices), 1)),
    )
    write_colored_mesh_ply(
        mano_path,
        mano_vertices,
        mano_faces,
        np.tile(np.asarray((90, 210, 170), dtype=np.uint8), (len(mano_vertices), 1)),
    )
    distances = np.empty((len(object_points), len(MANO_FINGER_NAMES)), dtype=np.float32)
    for channel, finger in enumerate(MANO_FINGER_NAMES):
        distances[:, channel] = cKDTree(mano_vertices[mano_finger_indices[finger]]).query(
            object_points, workers=1
        )[0]
    nearest = distances.argmin(axis=1)
    nearest_distance = distances[np.arange(len(object_points)), nearest]
    labels = np.where(nearest_distance <= 0.01, nearest + 1, 0)
    colors = np.asarray(
        ((150, 150, 150), (235, 80, 70), (245, 180, 45), (65, 190, 95), (55, 150, 235), (170, 80, 210)),
        dtype=np.uint8,
    )[labels]
    write_colored_point_cloud_ply(contact_path, object_points, colors)
    return {
        "object_mesh": object_path.as_posix(),
        "mano": mano_path.as_posix(),
        "semantic_contact": contact_path.as_posix(),
    }


def _refinement_config(args: argparse.Namespace) -> ManoRefinementConfig:
    return ManoRefinementConfig(
        steps=args.refinement_steps,
        learning_rate=args.refinement_learning_rate,
        top_contact_points_per_finger=args.refinement_top_contact_points_per_finger,
        contact_weight=args.refinement_contact_weight,
        seed_pose_weight=args.refinement_seed_pose_weight,
        wrist_weight=args.refinement_wrist_weight,
        penetration_weight=args.refinement_penetration_weight,
        penetration_margin_m=args.refinement_penetration_margin_m,
        sdf_normal_neighbors=args.refinement_sdf_normal_neighbors,
        max_wrist_translation_m=args.refinement_max_wrist_translation_m,
        max_wrist_rotvec_rad=args.refinement_max_wrist_rotvec_rad,
        max_pose_delta_rad=args.refinement_max_pose_delta_rad,
        record_history=args.record_refinement_history,
    )


def _validate_args(args: argparse.Namespace) -> None:
    required_groups = {3 if group == 4 else group for group in args.ablations}
    for group in sorted(required_groups):
        checkpoint = getattr(args, f"group{group}_checkpoint")
        if checkpoint is None:
            raise ValueError(f"--group{group}-checkpoint is required by the selected ablations")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"--group{group}-checkpoint does not exist: {checkpoint}")
    positive = (
        args.mesh_point_count,
        args.diffusion_steps,
        args.surface_samples_per_geometry,
        args.objects_per_dataset,
        args.refinement_top_contact_points_per_finger,
        args.refinement_sdf_normal_neighbors,
    )
    if min(positive) <= 0:
        raise ValueError("point, step, sample, object, and neighbor counts must be positive")
    if args.max_objects_per_dataset < 0 or args.refinement_steps < 0:
        raise ValueError("maximum object count and refinement steps must be non-negative")
    if args.world_z_segmentation_min_m < 0:
        raise ValueError("world-z segmentation threshold must be non-negative")
    if args.refinement_sdf_normal_neighbors < 3:
        raise ValueError("refinement SDF normal neighbors must be at least 3")
    nonnegative = (
        args.refinement_learning_rate,
        args.refinement_contact_weight,
        args.refinement_seed_pose_weight,
        args.refinement_wrist_weight,
        args.refinement_penetration_weight,
        args.refinement_penetration_margin_m,
        args.refinement_max_wrist_translation_m,
        args.refinement_max_wrist_rotvec_rad,
        args.refinement_max_pose_delta_rad,
    )
    if min(nonnegative) < 0:
        raise ValueError("refinement weights, bounds, and margins must be non-negative")


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _error_record(dataset: str, object_id: str, error: Exception) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "object_id": object_id,
        "error": f"{type(error).__name__}: {error}",
    }


if __name__ == "__main__":
    main()
