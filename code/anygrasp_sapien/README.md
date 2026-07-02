# AnyGrasp SAPIEN

This folder is for the clean AnyGrasp + SAPIEN simulation path. The current
validated step is the upstream AnyGrasp detection demo.

## Demo Test

Use the existing environment:

```bash
conda activate grasp-generator
```

Run from the AnyGrasp detection SDK directory:

```bash
cd /data/home/wjh/Gripper-Hand-Adapter/data/githubRepo/anygrasp_sdk/grasp_detection

export LD_LIBRARY_PATH=/data/home/wjh/miniforge3/pkgs/openssl-1.1.1w-h7f8727e_0/lib:${LD_LIBRARY_PATH}
export OMP_NUM_THREADS=12

PYTHONPATH=. /data/home/wjh/miniforge3/envs/grasp-generator/bin/python demo.py \
  --checkpoint_path log/checkpoint_detection.pth
```

Expected success signals:

```text
license passed: True, state: FvrLicenseState.PASSED
grasp score: <float>
```

The latest successful demo run produced grasp candidates and printed:

```text
grasp score: 0.6405776143074036
```

## Runtime Files

The demo uses these files under
`data/githubRepo/anygrasp_sdk/grasp_detection`:

```text
gsnet.so
lib_cxx.so
license/
log/checkpoint_detection.pth
```

The checkpoint path must point to a file, not a directory.