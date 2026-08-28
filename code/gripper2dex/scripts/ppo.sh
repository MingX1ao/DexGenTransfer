#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-}
PYTHON_BIN=${PYTHON_BIN:-/data/home/wjh/miniforge3/envs/grasp-generator/bin/python}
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

PACKAGE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CODE_ROOT=$(cd "${PACKAGE_ROOT}/.." && pwd)
export PYTHONPATH="${CODE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${GPU_ID}}
export MS_ASSET_DIR=${MS_ASSET_DIR:-/mnt/ceph2/wym/ms_asset}
export HF_HOME=${HF_HOME:-/mnt/ceph2/wym/hf_cache}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/gripper2dex-mpl}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
if [[ -z "${VK_ICD_FILENAMES:-}" && -r /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
fi

BOX_DEMOS=${BOX_DEMOS:-/mnt/ceph2/wym/datasets/env_PickSpecificSingleYCB-v1__obj_003}
STRAWBERRY_DEMOS=${STRAWBERRY_DEMOS:-/mnt/ceph2/wym/datasets/env_MobileBaseGripperPickSpecificSingleYCB-v1__obj_012}
segmentation_args=()
if [[ -n "${SEGMENTATION_CKPT:-}" ]]; then
  segmentation_args=(--segmentation-checkpoint "${SEGMENTATION_CKPT}")
fi

common=(
  --control-mode pd_joint_pos
  --reward-mode sparse
  --no-partial-reset
  --action-delta-dims 7
  --actor-logstd-init -2.5
  --num-steps 300
  --num-eval-steps 300
  --no-track
  --gpu-id "${GPU_ID}"
  --sim-backend "${SIM_BACKEND}"
  --render-backend "${RENDER_BACKEND}"
  "${policy_device_args[@]}"
)

case "${MODE}" in
  train-box)
    exec "${PYTHON_BIN}" -u -m gripper2dex.train.train_ppo \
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
    exec "${PYTHON_BIN}" -u -m gripper2dex.train.train_ppo \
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
  eval-box)
    exec "${PYTHON_BIN}" -u -m gripper2dex.train.train_ppo --evaluate \
      --checkpoint "${CKPT:-${PACKAGE_ROOT}/checkpoints/ckpt_676.pt}" \
      --env-id PickSpecificSingleYCB-v1 --obj-id 3 \
      --capture-video --eval-output-dir "${EVAL_OUTPUT_DIR:-${PACKAGE_ROOT}/runs/eval_box/videos}" \
      --num-eval-envs "${EVAL_ENVS:-1}" --seed 7 \
      --exp-name reeval_box "${common[@]}"
    ;;
  eval-strawberry)
    exec "${PYTHON_BIN}" -u -m gripper2dex.train.train_ppo --evaluate \
      --checkpoint "${CKPT:-${PACKAGE_ROOT}/checkpoints/ckpt_701.pt}" \
      --env-id MobileBaseGripperPickSpecificSingleYCB-v1 --obj-id 12 \
      --capture-video --eval-output-dir "${EVAL_OUTPUT_DIR:-${PACKAGE_ROOT}/runs/eval_strawberry/videos}" \
      --num-eval-envs "${EVAL_ENVS:-1}" --seed 7 \
      --exp-name reeval_strawberry "${common[@]}"
    ;;
  eval-hybrid-sharpa-box)
    exec "${PYTHON_BIN}" -u -m gripper2dex.scripts.eval_hybrid_sharpa \
      --checkpoint "${CKPT:-${PACKAGE_ROOT}/checkpoints/ckpt_676.pt}" \
      --env-id PickSpecificSingleYCB-v1 --ids "${IDS:-3}" \
      --robot-uids panda_sharpa_hand_right_angled \
      --handoff-distance-m "${HYBRID_HANDOFF_DISTANCE_M:-0.12}" \
      --tcp-center-lower-m "${HYBRID_TCP_CENTER_LOWER_M:-0.00}" \
      --ppo-arm-action-scale "${HYBRID_PPO_ARM_ACTION_SCALE:-0.5}" \
      --generator-checkpoint "${GENERATOR_CKPT:-${CODE_ROOT}/../outputs/grasp_generator/train_grasp_generator_packed/20260802_121404/best.pt}" \
      "${segmentation_args[@]}" \
      --steps "${HYBRID_STEPS:-600}" --seed "${HYBRID_SEED:-10}" \
      --output "${HYBRID_OUTPUT:-${PACKAGE_ROOT}/runs/eval_hybrid_sharpa_box/result.json}"
    ;;
  *)
    echo "usage: $0 {train-box|train-strawberry|eval-box|eval-strawberry|eval-hybrid-sharpa-box}" >&2
    exit 2
    ;;
esac
