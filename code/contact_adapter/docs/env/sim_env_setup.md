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
SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True \
pip install -r code/contact_adapter/docs/env/requirements/sim.txt
```

`graspnetAPI` currently depends on the deprecated PyPI package name `sklearn`.
The environment variable allows that compatibility package to install. Do not
replace this with only `scikit-learn` in `docs/env/requirements/sim.txt`; pip will still
try to resolve the transitive `sklearn` dependency from `graspnetAPI`.

Install the modified MinkowskiEngine required by AnyGrasp:

```bash
mkdir -p dependencies
cd dependencies
conda install openblas-devel -c anaconda -y
pip install ninja
export CUDA_HOME=/usr/local/cuda-12.4
export TORCH_CUDA_ARCH_LIST="8.0"
git clone https://github.com/chenxi-wang/MinkowskiEngine.git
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
from contact_adapter.interfaces.policy import PolicyInterface, GraspCandidate
print("contact_adapter import ok")
PY
```

## Notes

- If `torch.cuda.is_available()` is false while `nvidia-smi` sees GPUs, verify
  execution outside restricted sandboxes and check device visibility.
- If MinkowskiEngine fails to compile, record the exact PyTorch, CUDA, GCC, and
  `CUDA_HOME` versions before changing package versions.
- If MinkowskiEngine fails in `/usr/include/c++/11/bits/shared_ptr_base.h` with
  an ambiguous `std::__to_address` overload, use a GCC/G++ 10 toolchain from
  conda and rebuild from a clean `build/` directory:

```bash
conda install -c conda-forge gcc_linux-64=10 gxx_linux-64=10 ninja -y
cd /data/home/wjh/Gripper-Hand-Adapter/dependencies/MinkowskiEngine
rm -rf build
export CUDA_HOME=/usr/local/cuda-12.4
export TORCH_CUDA_ARCH_LIST="8.0"
export CC=${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc
export CXX=${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=${CXX}
python setup.py install \
  --blas_include_dirs=${CONDA_PREFIX}/include \
  --blas_library_dirs=${CONDA_PREFIX}/lib \
  --blas=openblas
```

If the same `std::__to_address` error still appears from the conda GCC 10
header path, patch the conda environment header and rebuild:

```bash
HEADER=${CONDA_PREFIX}/x86_64-conda-linux-gnu/include/c++/10.4.0/bits/shared_ptr_base.h
cp ${HEADER} ${HEADER}.bak
sed -i 's/auto __raw = __to_address(__r.get());/auto __raw = std::__to_address(__r.get());/g' ${HEADER}
grep -n 'auto __raw = .*__to_address' ${HEADER}

cd /data/home/wjh/Gripper-Hand-Adapter/dependencies/MinkowskiEngine
rm -rf build
export CUDA_HOME=/usr/local/cuda-12.4
export TORCH_CUDA_ARCH_LIST="8.0"
export CC=${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc
export CXX=${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=${CXX}
python setup.py install \
  --blas_include_dirs=${CONDA_PREFIX}/include \
  --blas_library_dirs=${CONDA_PREFIX}/lib \
  --blas=openblas
```

- Do not make rollout/export code import AnyGrasp directly. It should import an
  `AnyGraspPolicy` adapter that implements `PolicyInterface`.
