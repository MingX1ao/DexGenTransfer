# AnyGrasp SAPIEN Environment

This folder is for a clean AnyGrasp + SAPIEN simulation path. It intentionally
does not depend on `code/contact_adapter`.

## Candidate Environment

Use the existing environment as the base:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python
```

Current checks:

- Python: `3.10.20`
- PyTorch: `2.6.0`, CUDA build `12.4`
- GPU access: works outside the managed sandbox; `torch.cuda.is_available()` is
  `True` and reports 8 GPUs.
- SAPIEN: `3.0.3`
- ManiSkill: `3.0.0b22`
- AnyGrasp Python ABI: compatible with SDK `cpython-310` binaries.

Missing AnyGrasp runtime packages:

- `open3d`
- `graspnetAPI`
- `MinkowskiEngine`
- installed `pointnet2`

Known issue:

- `data/githubRepo/anygrasp_sdk/grasp_detection/lib_cxx.so` depends on
  `libcrypto.so.1.1`.
- The `grasp-generator` environment currently has OpenSSL 3, so importing
  `gsnet` fails unless OpenSSL 1.1 runtime libraries are available in
  `LD_LIBRARY_PATH`.
- OpenSSL 1.1 is already present in the local conda package cache at:

```text
/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib
```

## Paths

Repository root:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter
```

AnyGrasp SDK:

```text
data/githubRepo/anygrasp_sdk
```

License and checkpoints already present:

```text
data/githubRepo/anygrasp_sdk/license_and_weight/license_JunhaoWang
data/githubRepo/anygrasp_sdk/license_and_weight/checkpoint_detection
data/githubRepo/anygrasp_sdk/license_and_weight/checkpoint_tracking
```

SDK binary modules for Python 3.10:

```text
data/githubRepo/anygrasp_sdk/grasp_detection/gsnet_versions/gsnet.cpython-310-x86_64-linux-gnu.so
data/githubRepo/anygrasp_sdk/license_registration/lib_cxx_versions/lib_cxx.cpython-310-x86_64-linux-gnu.so
```

## Prepare Runtime Files

The detection SDK expects these files inside `grasp_detection`:

```text
gsnet.so
lib_cxx.so
license/
log/<checkpoint>
```

Create/update symlinks:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/grasp_detection

ln -sf gsnet_versions/gsnet.cpython-310-x86_64-linux-gnu.so gsnet.so
ln -sf ../license_registration/lib_cxx_versions/lib_cxx.cpython-310-x86_64-linux-gnu.so lib_cxx.so
ln -sfn ../license_and_weight/license_JunhaoWang license
mkdir -p log
ln -sfn ../license_and_weight/checkpoint_detection log/checkpoint_detection
```

## Install Missing Python Packages

Activate the environment:

```bash
conda activate grasp-generator
cd /data/home/wjh/Gripper-Hand-Adapter
```

Install AnyGrasp Python runtime dependencies:

```bash
SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True \
pip install open3d graspnetAPI
```

`graspnetAPI` may still depend on the deprecated PyPI package name `sklearn`;
the environment variable allows that compatibility package to install.

## Install MinkowskiEngine

AnyGrasp requires the modified MinkowskiEngine from `chenxi-wang`.

The repo already has:

```text
dependencies/MinkowskiEngine
```

If that checkout is usable, build it in the `grasp-generator` environment:

```bash
conda activate grasp-generator
cd /data/home/wjh/Gripper-Hand-Adapter/dependencies/MinkowskiEngine

export CUDA_HOME=/data/home/wjh/miniforge3/envs/grasp-generator
export TORCH_CUDA_ARCH_LIST="8.0"
export CC=${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc
export CXX=${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX=${CXX}

python setup.py install \
  --blas_include_dirs=${CONDA_PREFIX}/include \
  --blas_library_dirs=${CONDA_PREFIX}/lib \
  --blas=openblas
```

If the build cannot find OpenBLAS headers/libraries, install them first:

```bash
conda install openblas-devel -c anaconda -y
```

If the build fails in C++ headers around `std::__to_address`, use a GCC/G++ 10
toolchain in a fresh clone or rebuild directory. Record the full compiler error
before changing versions.

## Install AnyGrasp pointnet2

The SDK has a previously built Python 3.10 extension under
`pointnet2/build/lib.linux-x86_64-cpython-310`, but it is not installed in the
`grasp-generator` environment.

Install it:

```bash
conda activate grasp-generator
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/pointnet2
python setup.py install
```

## OpenSSL 1.1 Runtime

For smoke tests, prepend the OpenSSL 1.1 package-cache library path:

```bash
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
```

A cleaner long-term option is to install an OpenSSL 1.1 runtime package into a
dedicated AnyGrasp environment. Do not downgrade OpenSSL in `grasp-generator`
until SAPIEN/ManiSkill and existing grasp-generator code have been tested
against that change.

## Smoke Tests

Run from the repository root.

Check base simulation stack:

```bash
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python - <<'PY'
import torch
import sapien
import mani_skill

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
print("gpu count", torch.cuda.device_count())
print("sapien", sapien.__version__)
print("mani_skill", mani_skill.__version__)
PY
```

Check AnyGrasp imports after installing dependencies and preparing runtime
files:

```bash
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
PYTHONPATH=data/githubRepo/anygrasp_sdk/grasp_detection \
/data/home/wjh/miniforge3/envs/grasp-generator/bin/python - <<'PY'
import open3d
import MinkowskiEngine
from graspnetAPI import GraspGroup
from gsnet import AnyGrasp

print("AnyGrasp imports ok")
PY
```

Check the license only:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/license_registration
./license_checker -c ../license_and_weight/license_JunhaoWang/licenseCfg.json
```

Run the AnyGrasp detection demo:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/grasp_detection
export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
PYTHONPATH=. /data/home/wjh/miniforge3/envs/grasp-generator/bin/python demo.py \
  --checkpoint_path log/checkpoint_detection
```

## Decision

`grasp-generator` is suitable as a development base for AnyGrasp + SAPIEN if the
missing AnyGrasp dependencies are installed and the OpenSSL 1.1 runtime issue is
handled. It is already better aligned with SAPIEN development than the old
`contact_adapter` environment because it has SAPIEN, ManiSkill, PyTorch CUDA,
and Python 3.10 in place.

