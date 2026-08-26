"""Minimal GOAG synthesis worker; excludes training, Isaac Gym and visualization."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import xml.etree.ElementTree as ET

import numpy as np
import torch
import yaml


class NoForceClosureProposal(RuntimeError):
    """The policy exhausted its fixed contact-sampling budget."""


def _install_lightning_inference_shim() -> None:
    """GOAG model classes only need LightningModule's nn.Module behavior."""
    try:
        import lightning  # noqa: F401
    except ModuleNotFoundError:
        module = types.ModuleType("lightning")
        module.LightningModule = torch.nn.Module
        sys.modules["lightning"] = module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--hand-assets-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hand", choices=("allegro", "shadowhand"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--radius", type=float, default=0.01)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--max-contact-tries", type=int, default=20)
    parser.add_argument("--min-palm-height-above-bottom", type=float, default=0.005)
    args = parser.parse_args()
    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo))
    os.environ["PYTHON_HOME_PATH"] = str(args.repo.parent) + os.sep
    os.environ["PYTHON_DATA_PATH"] = str(args.data_root.parent) + os.sep
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    _install_lightning_inference_shim()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from utils.RT_sampling import sample_gripper_poses
    import utils.get_models as get_models_module
    from utils_model.HandModel import HandModel
    temporary_urdfs = []

    def get_local_handmodel(robot, batch_size=1, device=device, hand_scale=1.0,
                            num_points=2048):
        relative = ("allegro_hand/allegro_hand_right.urdf" if robot == "allegro"
                    else "shadow_hand/shadow_hand_right.urdf")
        urdf = args.hand_assets_root / relative
        source = urdf.read_text()
        write_temporary = False
        if robot == "shadowhand":
            tree = ET.parse(urdf)
            root = tree.getroot()
            for element in list(root):
                if (element.tag == "link" and element.get("name") in {"forearm", "wrist"}) or (
                    element.tag == "joint" and element.get("name") in {"world_joint", "WRJ2", "WRJ1"}
                ):
                    root.remove(element)
            joint = ET.Element("joint", {"name": "goag_world_to_palm", "type": "fixed"})
            ET.SubElement(joint, "parent", {"link": "world"})
            ET.SubElement(joint, "child", {"link": "palm"})
            ET.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            root.insert(1, joint)
            source = ET.tostring(root, encoding="unicode")
            write_temporary = True
        if source.startswith("<?xml") and "encoding=" in source.splitlines()[0]:
            write_temporary = True
            first, rest = source.split("\n", 1)
            source = first.replace(' encoding="utf-8"', "") + "\n" + rest
        if write_temporary:
            temporary = tempfile.NamedTemporaryFile(
                mode="w", suffix=".urdf", prefix=".goag_", dir=urdf.parent,
                delete=True)
            temporary.write(source); temporary.flush()
            temporary_urdfs.append(temporary)
            urdf = Path(temporary.name)
        return HandModel(robot, str(urdf), str(urdf.parent), batch_size=batch_size,
                         device=device, hand_scale=hand_scale, num_points=num_points)

    get_models_module.get_handmodel = get_local_handmodel
    from utils.rot6d import q_rot6d_to_q_euler
    from utils.tools import (check_force_closure, compute_label_barycenters,
                             compute_object_pose_6d, move_pcd_6d)
    from utils_data.custom_bps import bps_torch
    from utils_model.CVAE import CVAE
    from utils_model.GripperOpt import GripperOpt
    from utils_model.PointNetLabels import PointNetLabels

    hand = args.hand
    cvae_dir = args.repo / f"logs/{hand}_cvae_0801"
    pointnet_dir = args.repo / f"logs/{hand}_pointnet_0801"
    with (cvae_dir / "config.yaml").open() as handle:
        cvae_cfg = yaml.safe_load(handle)["cvae"]
    with (pointnet_dir / "config.yaml").open() as handle:
        pointnet_cfg = yaml.safe_load(handle)["pointnet"]
    cvae_cfg.update(batch_size=args.num_samples, robot_name=hand, device=str(device))
    pointnet_cfg.update(batch_size=args.num_samples, robot_name=hand, device=str(device))
    cvae = CVAE(cvae_cfg).to(device).eval()
    cvae.load_state_dict(torch.load(cvae_dir / "ckpts_dir" /
        f"{hand}_cvae_0801_state_dict.pth", map_location=device, weights_only=False))
    pointnet = PointNetLabels(pointnet_cfg).to(device).eval()
    pointnet.load_state_dict(torch.load(pointnet_dir / "ckpts_dir" /
        f"{hand}_pointnet_0801_state_dict.pth", map_location=device, weights_only=False))
    with (args.repo / "configs/optimization.yaml").open() as handle:
        optimization_cfg = yaml.safe_load(handle)
    optimization_cfg.update(device=str(device), max_iterations=args.max_iterations)
    optimizer = GripperOpt(optimization_cfg)
    workspace = torch.load(args.data_root / f"workspaces/{hand}_workspace.pt",
                           map_location=device, weights_only=False)[:, :3].float()
    bps = bps_torch(custom_basis=workspace.unsqueeze(0), n_dims=3)

    source = torch.from_numpy(np.load(args.input)).float().to(device)
    points, normals = source[:, :3], source[:, 3:]
    # Oversample before applying the tabletop accessibility constraint. This
    # also avoids the official RT_sampling num_samples=1 squeeze bug.
    sample_count = max(32, args.num_samples * 8)
    poses = sample_gripper_poses(hand, points, r=args.radius,
                                 num_samples=sample_count).to(device)
    minimum_palm_z = points[:, 2].min() + args.min_palm_height_above_bottom
    poses = poses[poses[:, 2] >= minimum_palm_z]
    if len(poses) < args.num_samples:
        raise RuntimeError(
            "GOAG pose sampling produced too few tabletop-accessible palms: "
            f"{len(poses)} < {args.num_samples}; minimum local z={float(minimum_palm_z):.6f}"
        )
    poses = poses[:args.num_samples]
    accepted = []
    accepted_points, accepted_normals, accepted_contacts, accepted_labels = [], [], [], []
    for pose in poses:
        pose = pose.unsqueeze(0)
        object_pose = compute_object_pose_6d(pose[:, :3], pose[:, 3:9])
        moved_points, moved_normals = move_pcd_6d(
            xyz=object_pose[:, :3], rot=object_pose[:, 3:],
            pcd=points.unsqueeze(0), normals=normals.unsqueeze(0))
        encoded = bps.encode(torch.cat((moved_points, -moved_normals), dim=-1))["dists"].to(device)
        found = None
        for _ in range(args.max_contact_tries):
            with torch.no_grad():
                latent = torch.randn((1, cvae.latent_size), device=device)
                scores = cvae.inference(encoded, latent)
                indices = torch.topk(scores, 100, dim=-1, sorted=False).indices
                contacts = workspace[indices[0]].unsqueeze(0)
                nearest = torch.cdist(contacts, moved_points).argmin(dim=2)
                contact_normals = -moved_normals[0, nearest[0]].unsqueeze(0)
                labels = pointnet(torch.cat((contacts, contact_normals), dim=-1)).argmax(-1)
                barycenters, _ = compute_label_barycenters(contacts, labels)
                valid = check_force_closure(barycenters, moved_points, moved_normals,
                                            mu=0.5, epsilon=1e-3, verbose=False)
            if bool(valid[0]):
                found = (contacts, contact_normals, labels)
                break
        if found is None:
            raise NoForceClosureProposal(
                "GOAG found no force-closure contact proposal after "
                f"{args.max_contact_tries} tries")
        contacts, contact_normals, labels = found
        accepted.append(pose)
        accepted_points.append(moved_points); accepted_normals.append(moved_normals)
        accepted_contacts.append(torch.cat((contacts, contact_normals), dim=-1))
        accepted_labels.append(labels)
    optimizer.reset(hand, "external_object", torch.cat(accepted_points),
                    torch.cat(accepted_normals), torch.cat(accepted_contacts),
                    torch.cat(accepted_labels))
    trajectory, _ = optimizer.run(verbose=False)
    joints = trajectory[:, -1, :]
    native = torch.cat((q_rot6d_to_q_euler(torch.cat(accepted)), joints), dim=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, native.detach().cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    try:
        main()
    except NoForceClosureProposal as exc:
        print(f"GOAG_POLICY_FAILURE: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(20) from None
