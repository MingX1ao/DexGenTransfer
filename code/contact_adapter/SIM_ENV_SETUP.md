# Simulation Environment Setup

This project should use a separate simulation environment instead of installing
AnyGrasp and simulator dependencies into the lightweight `contact_adapter`
environment.

Recommended environment name:

```bash
contact_adapter_sim
```

## Why Split The Environment

Keep `/data/home/wjh/miniforge3/envs/contact_adapter` for dataset conversion,
training, evaluation, and LeRobot-compatible data handling.

Use `contact_adapter_sim` for:

- AnyGrasp SDK;
- MinkowskiEngine;
- CUDA-compiled `pointnet2`;
- SAPIEN/ManiSkill or another simulator backend;
- rollout and contact collection jobs.

Reasons:

- AnyGrasp requires a modified MinkowskiEngine v0.5.4 and a CUDA extension build.
- The AnyGrasp SDK ships version-specific binary modules such as
  `gsnet.cpython-310-x86_64-linux-gnu.so`.
- Simulator packages add rendering, physics, and native-library dependencies.
- The core learning/data environment should remain reproducible even if the
  simulator stack needs rebuilding.

## Local State Checked

AnyGrasp SDK root:

```text
data/githubRepo/anygrasp_sdk
```

The local SDK includes Python 3.10 binary modules:

```text
data/githubRepo/anygrasp_sdk/grasp_detection/gsnet_versions/gsnet.cpython-310-x86_64-linux-gnu.so
data/githubRepo/anygrasp_sdk/license_registration/lib_cxx_versions/lib_cxx.cpython-310-x86_64-linux-gnu.so
```

The current `contact_adapter` environment is Python 3.10 and has PyTorch
`2.6.0+cu124`, but it does not currently have:

- `MinkowskiEngine`
- `graspnetAPI`
- `sapien`
- `mani_skill`

The AnyGrasp checkpoint and real license were not found under
`data/githubRepo/anygrasp_sdk/grasp_detection/` during the initial scan. They
are required before running the SDK detector.

## Proposed Install Steps

Create the environment:

```bash
conda create -n contact_adapter_sim python=3.10 -y
conda activate contact_adapter_sim
```

Install PyTorch separately so the CUDA build is explicit:

```bash
pip install --upgrade --force-reinstall \
  torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
```

Install core, AnyGrasp runtime, and simulator Python packages:

```bash
pip install -r code/contact_adapter/requirements-sim.txt
```

Install the modified MinkowskiEngine required by AnyGrasp:

```bash
mkdir -p dependencies
cd dependencies
conda install openblas-devel -c anaconda -y
export CUDA_HOME=/usr/local/cuda-12.4
git clone https://github.com:chenxi-wang/MinkowskiEngine.git
cd MinkowskiEngine
git checkout cuda-12-1
python setup.py install \
  --blas_include_dirs=${CONDA_PREFIX}/include \
  --blas_library_dirs=${CONDA_PREFIX}/lib \
  --blas=openblas
```

Install AnyGrasp `pointnet2`:

```bash
cd data/githubRepo/anygrasp_sdk/pointnet2
python setup.py install
```

Prepare AnyGrasp Python 3.10 binary modules:

```bash
cd data/githubRepo/anygrasp_sdk/grasp_detection
ln -sf gsnet_versions/gsnet.cpython-310-x86_64-linux-gnu.so gsnet.so
ln -sf ../license_registration/lib_cxx_versions/lib_cxx.cpython-310-x86_64-linux-gnu.so lib_cxx.so
```

Required AnyGrasp runtime files:

```text
data/githubRepo/anygrasp_sdk/grasp_detection/license/
data/githubRepo/anygrasp_sdk/grasp_detection/log/<checkpoint>
```

The license must be the real machine license from AnyGrasp registration, not
the sample license files.

## Smoke Tests

Check imports:

```bash
PYTHONPATH=code:data/githubRepo/anygrasp_sdk/grasp_detection \
python - <<'PY'
import torch
import MinkowskiEngine
import open3d
from gsnet import AnyGrasp
from graspnetAPI import GraspGroup
import sapien
import mani_skill

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
print("AnyGrasp import ok")
PY
```

Run the AnyGrasp example after license and checkpoint are present:

```bash
cd data/githubRepo/anygrasp_sdk/grasp_detection
PYTHONPATH=. python demo.py --checkpoint_path log/<checkpoint>
```

Run contact-adapter imports from the repository root:

```bash
PYTHONPATH=code \
python - <<'PY'
from contact_adapter.policy_interface import PolicyInterface, GraspCandidate
print("contact_adapter import ok")
PY
```

## Notes

- If `torch.cuda.is_available()` is false while `nvidia-smi` sees GPUs, verify
  execution outside restricted sandboxes and check device visibility.
- If MinkowskiEngine fails to compile, record the exact PyTorch, CUDA, GCC, and
  `CUDA_HOME` versions before changing package versions.
- Do not make rollout/export code import AnyGrasp directly. It should import an
  `AnyGraspPolicy` adapter that implements `PolicyInterface`.
