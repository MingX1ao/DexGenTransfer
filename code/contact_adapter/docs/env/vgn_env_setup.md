# VGN Environment Setup

Use a separate environment for VGN. Do not install VGN into
`contact_adapter_sim`, because AnyGrasp needs a custom MinkowskiEngine/CUDA
stack while VGN was tested with an older Python/PyBullet setup.

Recommended environment name:

```bash
vgn
```

## Local Repo

Expected VGN path:

```text
data/githubRepo/vgn
```

The current local folder contains VGN source files, but it is not an independent
git checkout: `git -C data/githubRepo/vgn` resolves to the parent
`Gripper-Hand-Adapter` repository. This is not fatal for running the code, but
for reproducibility it is cleaner to keep VGN as an actual clone:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
mv data/githubRepo/vgn data/githubRepo/vgn_local_copy
git clone https://github.com/ethz-asl/vgn.git data/githubRepo/vgn
```

Only do this if you do not need the current local copy.

## Create Environment

```bash
conda create -n vgn python=3.8 -y
conda activate vgn
```

Install OpenMPI from conda so `mpi4py` does not depend on system packages:

```bash
conda install -c conda-forge openmpi mpi4py -y
```

Install PyTorch explicitly. CUDA 12.1 wheels are compatible with the current
NVIDIA driver and avoid forcing the VGN environment onto the AnyGrasp CUDA
extension stack:

```bash
pip install --upgrade --force-reinstall \
  torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

Install VGN's Python dependencies:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
pip install -r code/contact_adapter/docs/env/requirements/vgn.txt
```

Install VGN in editable mode:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/vgn
pip install -e .
```

## VGN Data Folder

VGN needs its own `data/` folder inside the VGN repo. This folder is separate
from this project's top-level `data/` folder.

Required VGN contents include:

```text
data/githubRepo/vgn/data/models/vgn_conv.pth
data/githubRepo/vgn/data/urdfs/
```

The VGN README links a Google Drive archive for this folder. Download it and
unzip it into:

```text
data/githubRepo/vgn/data/
```

Without this folder, `scripts/sim_grasp.py` cannot run because the pretrained
model and PyBullet URDF assets are missing.

## Smoke Tests

Check imports:

```bash
python - <<'PY'
import torch
import pybullet
import open3d
import vgn

print("torch", torch.__version__, "cuda available", torch.cuda.is_available())
print("vgn import ok")
PY
```

Check the simulated grasping CLI:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/vgn
python scripts/sim_grasp.py -h
```

If this fails with `ModuleNotFoundError: No module named 'sensor_msgs'`, patch
VGN so ROS visualization is imported only when `--rviz` is used. The current
upstream code imports `vgn.vis` at module import time, which makes headless
simulation depend on ROS even though RViz is optional.

Minimal local patch:

```text
src/vgn/detection.py:
  remove top-level `from vgn import vis`
  inside `VGN.__init__`, import `vis` only when `rviz=True`

src/vgn/experiments/clutter_removal.py:
  replace top-level `from vgn import io, vis` with `from vgn import io`
  inside `run`, import `vis` only when `rviz=True`
```

Run a small headless simulation after the VGN data folder is present:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/vgn
python scripts/sim_grasp.py \
  --model data/models/vgn_conv.pth \
  --scene pile \
  --object-set blocks \
  --num-objects 1 \
  --num-rounds 1
```

Do not pass `--rviz`; ROS is not needed for the simulated baseline.

Verified local smoke test:

```bash
MPLCONFIGDIR=/tmp/mplconfig-vgn \
python scripts/sim_grasp.py \
  --model data/models/vgn_conv.pth \
  --scene pile \
  --object-set blocks \
  --num-objects 1 \
  --num-rounds 1 \
  --logdir /tmp/vgn_smoke \
  --description smoke
```

## Contact Adapter Integration

Once VGN runs, wrap it behind:

```python
from contact_adapter.interfaces.policy import PolicyInterface
```

Expected mapping:

- VGN `Grasp.pose` -> `GraspCandidate.world_T_gripper`
- VGN `Grasp.width` -> `GraspCandidate.width_m`
- VGN score -> `GraspCandidate.score`
- sorted candidate index -> `GraspCandidate.rank`
