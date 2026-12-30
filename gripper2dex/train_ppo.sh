#!/usr/bin/env bash
# Adapted from RoboDex for DexGenTransfer. See THIRD_PARTY_NOTICES.md.
set -euo pipefail

MODE=${1:-}
PYTHON_BIN=${PYTHON_BIN:-python}
GPU_ID=${GPU_ID:-0}
SIM_BACKEND=${SIM_BACKEND:-physx_cpu}
RENDER_BACKEND=${RENDER_BACKEND:-sapien_cuda}

if [[ "${SIM_BACKEND}" == "physx_cpu" || "${SIM_BACKEND}" == "cpu" ]]; then
  DEFAULT_TRAIN_ENVS=1
  DEFAULT_BOX_TRAIN_EVAL_ENVS=1
  DEFAULT_STRAWBERRY_TRAIN_EVAL_ENVS=1
  POLICY_CUDA=${POLICY_CUDA:-0}
else
  DEFAULT_TRAIN_ENVS=512
  DEFAULT_BOX_TRAIN_EVAL_ENVS=64
  DEFAULT_STRAWBERRY_TRAIN_EVAL_ENVS=40
  POLICY_CUDA=${POLICY_CUDA:-1}
fi
TRAIN_ENVS=${TRAIN_ENVS:-${DEFAULT_TRAIN_ENVS}}
BOX_TRAIN_EVAL_ENVS=${TRAIN_EVAL_ENVS:-${DEFAULT_BOX_TRAIN_EVAL_ENVS}}
STRAWBERRY_TRAIN_EVAL_ENVS=${TRAIN_EVAL_ENVS:-${DEFAULT_STRAWBERRY_TRAIN_EVAL_ENVS}}
EVAL_FREQ=${EVAL_FREQ:-$((25 * 512 / TRAIN_ENVS))}

if [[ "${POLICY_CUDA}" == "1" ]]; then
  policy_device_args=(--cuda)
else
  policy_device_args=(--no-cuda)
fi

PACKAGE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${PACKAGE_ROOT}/.." && pwd)
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${GPU_ID}}
# The selected device is indexed as 0 within this process.
export MS_ASSET_DIR=${MS_ASSET_DIR:-${REPO_ROOT}/data/ms_asset}
export HF_HOME=${HF_HOME:-${REPO_ROOT}/.cache/huggingface}
export MPLCONFIGDIR=${MPLCONFIGDIR:-${REPO_ROOT}/.cache/matplotlib}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
if [[ -z "${VK_ICD_FILENAMES:-}" && -r /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
fi

BOX_DEMOS=${BOX_DEMOS:-${REPO_ROOT}/data/demos/env_PickSpecificSingleYCB-v1__obj_003}
STRAWBERRY_DEMOS=${STRAWBERRY_DEMOS:-${REPO_ROOT}/data/demos/env_MobileBaseGripperPickSpecificSingleYCB-v1__obj_012}
common=(
  --control-mode pd_joint_pos
  --reward-mode sparse
  --no-partial-reset
  --action-delta-dims 7
  --actor-logstd-init -2.5
  --num-steps 300
  --num-eval-steps 300
  --no-track
  --gpu-id 0
  --sim-backend "${SIM_BACKEND}"
  --render-backend "${RENDER_BACKEND}"
  "${policy_device_args[@]}"
)

case "${MODE}" in
  train-box)
    exec "${PYTHON_BIN}" -u -m gripper2dex.train_ppo \
      --env-id PickSpecificSingleYCB-v1 --obj-id 3 \
      --use-bc-loss --bc-data-path "${BOX_DEMOS}" \
      --use-demo-init-states --demo-init-data-path "${BOX_DEMOS}" \
      --demo-init-curriculum-start-frac 0.05 \
      --demo-init-curriculum-steps 0.6 --demo-init-decay-steps 0.5 \
      --demo-init-min-prob 0.1 --total-timesteps 150000000 \
      --num-envs "${TRAIN_ENVS}" --num-eval-envs "${BOX_TRAIN_EVAL_ENVS}" \
      --eval-freq "${EVAL_FREQ}" --seed 2 \
      --no-capture-video --exp-name ppo_sparse_delta_rc_s2 "${common[@]}"
    ;;
  train-strawberry)
    exec "${PYTHON_BIN}" -u -m gripper2dex.train_ppo \
      --env-id MobileBaseGripperPickSpecificSingleYCB-v1 --obj-id 12 \
      --use-bc-loss --bc-data-path "${STRAWBERRY_DEMOS}" --bc-coef 1.0 \
      --use-demo-init-states --demo-init-data-path "${STRAWBERRY_DEMOS}" \
      --demo-init-curriculum-start-frac 0.05 \
      --demo-init-curriculum-steps 0.5 --demo-init-decay-steps 0.5 \
      --demo-init-min-prob 0.1 --total-timesteps 150000000 \
      --num-envs "${TRAIN_ENVS}" --num-eval-envs "${STRAWBERRY_TRAIN_EVAL_ENVS}" \
      --eval-freq "${EVAL_FREQ}" --gamma 0.98 --seed 1 \
      --no-capture-video --exp-name ppo_ycb012_bc_s1 "${common[@]}"
    ;;
  *)
    echo "usage: $0 {train-box|train-strawberry}" >&2
    exit 2
    ;;
esac
