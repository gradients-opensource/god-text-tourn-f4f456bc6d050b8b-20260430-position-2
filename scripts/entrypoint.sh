#!/bin/bash
set -euo pipefail

# ── Infra diagnostics (capture validator's environment BEFORE any override) ──
# Pure observability: lets us see what /dev/shm size + NCCL env vars the validator
# provides. Data informs next-iteration decision on whether NCCL_SHM_DISABLE=1
# default is justified, or validator already gives us enough /dev/shm for NCCL.
echo "[infra-audit] timestamp: $(date -Iseconds 2>/dev/null || date)"
echo "[infra-audit] /dev/shm df: $(df -h /dev/shm 2>/dev/null | tail -1 || echo 'unavailable')"
echo "[infra-audit] /dev/shm size_kb: $(df -k /dev/shm 2>/dev/null | tail -1 | awk '{print $2}' || echo 'unavailable')"
echo "[infra-audit] /dev/shm used: $(du -sh /dev/shm 2>/dev/null || echo 'unavailable')"
echo "[infra-audit] NCCL_SHM_DISABLE (validator-set): ${NCCL_SHM_DISABLE:-unset}"
echo "[infra-audit] NCCL_P2P_DISABLE (validator-set): ${NCCL_P2P_DISABLE:-unset}"
echo "[infra-audit] NCCL_DEBUG (validator-set): ${NCCL_DEBUG:-unset}"
echo "[infra-audit] NCCL_IB_DISABLE (validator-set): ${NCCL_IB_DISABLE:-unset}"
echo "[infra-audit] CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "[infra-audit] nvidia-smi -L:"; nvidia-smi -L 2>/dev/null | sed 's/^/[infra-audit]   /' || echo "[infra-audit]   nvidia-smi not available"
echo "[infra-audit] nvidia-smi topo -m:"; nvidia-smi topo -m 2>/dev/null | head -15 | sed 's/^/[infra-audit]   /' || echo "[infra-audit]   topo unavailable"
echo "[infra-audit] -- end --"

# ── NCCL: SHM enabled, tuned to fit validator's 64MB /dev/shm ────────────────
# Production validator gives /dev/shm = 64MB (verified across multiple
# tournament logs). Default NCCL allocates ~8 channels × ~9.2MB segments
# (BUFFSIZE=4MB ×2 send/recv + headers) = ~73MB → OOM crash.
#
# Strategy: enable SHM (faster than P2P-over-PHB on 2-GPU when properly
# tuned) but cap channels and shrink buffer so total SHM ≤ 64MB.
#   NCCL_BUFFSIZE=1048576     # 1MB (default 4MB) → segment ~2.3MB
#   NCCL_MAX_NCHANNELS=2       # cap channels (default ~8 for PHB) → ≤4 segments
#   NCCL_MIN_NCHANNELS=1
# Total SHM budget: 4 × 2.3MB ≈ 9MB, leaves >55MB headroom in /dev/shm.
#
# Override: set NCCL_SHM_DISABLE=1 in env to fall back to P2P-only if any
# regression appears.
# Two-mode NCCL setup based on GPU count:
#
# ≤ 2 GPU: SHM enabled with tuned buffers (BUFFSIZE=1MB, MAX_NCHANNELS=2)
#   → fits validator's 64MB /dev/shm, gives ~2× speedup vs SHM-disabled
#   → memory: nccl_let_it_flow.md verifies 4.05s → 2.05s/step on 2-GPU DPO
#
# ≥ 4 GPU: NO explicit NCCL tuning — let NCCL auto-pick transport
#   → NCCL detects /dev/shm size and PHB topology, picks P2P-PHB
#     for inter-GPU comms (fast, no /dev/shm dependency)
#   → matches commit 5d631ec strategy that worked stable on 4-GPU before
#     our explicit SHM tuning was added (50459f5).
#   → forcing NCCL_SHM_DISABLE=1 here would be wrong: per user feedback
#     "NCCL SHM disable, bottleneck parah speed nya" → SHM-disabled is
#     significantly slower. Auto-pick lets NCCL use P2P (the right path
#     on PHB topology where /dev/shm isn't needed for inter-GPU).
GPU_VISIBLE=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU ")
# NCCL BUFFSIZE scales INVERSELY with GPU count to keep total /dev/shm
# usage bounded under 64MB (Docker default). Empirical baseline:
# 2-GPU at BUFFSIZE=1MB consumes 39MB live (verified on .54). NCCL
# allocations scale linearly with rank count → BUFFSIZE × N must stay
# constant to fit. Thus: BUFFSIZE = 2MB / N_gpu (rounded to power of 2).
#
# Why KEEP SHM enabled (vs main branch's NCCL_SHM_DISABLE=1):
# - 2-GPU verified 2× speedup with SHM tuned (memory: nccl_let_it_flow.md)
# - SHM_DISABLE=1 + P2P=0 forces NET fallback (~10× slower) — user tested,
#   confirmed bottleneck.
# - Tightening BUFFSIZE keeps SHM benefit while fitting in 64MB.
#
# Performance cost of smaller BUFFSIZE: tiny for LoRA (grad sync ≪ step time).
# For LoRA Llama-7B on PCIe Gen5: 64KB chunks add ~25ms per step vs 1MB
# chunks. Step time 25s → 0.1% overhead — invisible.
if [ -n "${GPU_VISIBLE}" ] && [ "${GPU_VISIBLE}" -ge 8 ]; then
  echo "[NCCL Tuning] ${GPU_VISIBLE} GPUs — BUFFSIZE=128KB (tight, ${GPU_VISIBLE}-rank fits in 64MB shm)"
  export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-131072}"
elif [ -n "${GPU_VISIBLE}" ] && [ "${GPU_VISIBLE}" -ge 4 ]; then
  echo "[NCCL Tuning] ${GPU_VISIBLE} GPUs — BUFFSIZE=256KB (4-rank fits in 64MB shm)"
  export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-262144}"
else
  # 1-2 GPU: BUFFSIZE=1MB (verified 2× speedup)
  export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-1048576}"
fi
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}"
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-2}"
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"

DEFAULTS_FILE="/workspace/scripts/llm_decider_defaults.env"

if [ -f "${DEFAULTS_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${DEFAULTS_FILE}"
fi

cleanup() {
  if [ -n "${LLM_SERVER_PID:-}" ]; then
    kill "${LLM_SERVER_PID}" 2>/dev/null || true
  fi
}

trap cleanup EXIT

redis-server --daemonize yes
sleep 2  # Give Redis a moment to start up

TASK_TYPE=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--task-type" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then
    TASK_TYPE="${ARGS[$((i + 1))]}"
    break
  fi
done

TASK_TYPE_ENABLED=0
if [ -n "${TASK_TYPE}" ] && [ -n "${TRAINING_LLM_DECIDER_TASK_TYPES:-}" ]; then
  IFS=',' read -ra ALLOWED_TASK_TYPES <<< "${TRAINING_LLM_DECIDER_TASK_TYPES}"
  for allowed in "${ALLOWED_TASK_TYPES[@]}"; do
    if [ "${TASK_TYPE}" = "${allowed// /}" ]; then
      TASK_TYPE_ENABLED=1
      break
    fi
  done
fi

if [ "${TRAINING_LLM_DECIDER_ENABLED:-0}" = "1" ] && [ "${TRAINING_LLM_SERVER_EMBEDDED:-0}" = "1" ] && [ "${TASK_TYPE_ENABLED}" = "1" ]; then
  LLM_SERVER_HOST="${TRAINING_LLM_SERVER_HOST:-127.0.0.1}"
  LLM_SERVER_PORT="${TRAINING_LLM_SERVER_PORT:-8000}"
  LLM_SERVER_MODEL="${TRAINING_LLM_SERVER_MODEL:-${TRAINING_LLM_DECIDER_MODEL:-}}"
  LLM_SERVER_GPU_MEMORY_UTILIZATION="${TRAINING_LLM_SERVER_GPU_MEMORY_UTILIZATION:-0.15}"
  LLM_SERVER_MAX_MODEL_LEN="${TRAINING_LLM_SERVER_MAX_MODEL_LEN:-2048}"
  LLM_SERVER_STARTUP_ATTEMPTS="${TRAINING_LLM_SERVER_STARTUP_ATTEMPTS:-90}"
  LLM_SERVER_STARTUP_SLEEP_SECONDS="${TRAINING_LLM_SERVER_STARTUP_SLEEP_SECONDS:-2}"
  LLM_SERVER_USE_V1="${TRAINING_LLM_SERVER_USE_V1:-0}"

  if [ -z "${LLM_SERVER_MODEL}" ]; then
    echo "Embedded LLM server requested but no model was provided."
    echo "Set TRAINING_LLM_SERVER_MODEL or TRAINING_LLM_DECIDER_MODEL."
    exit 1
  fi

  export TRAINING_LLM_DECIDER_MODEL="${TRAINING_LLM_DECIDER_MODEL:-${LLM_SERVER_MODEL}}"
  export TRAINING_LLM_DECIDER_BASE_URL="http://${LLM_SERVER_HOST}:${LLM_SERVER_PORT}/v1"

  VLLM_CMD=(
    python -m vllm.entrypoints.openai.api_server
    --host "${LLM_SERVER_HOST}"
    --port "${LLM_SERVER_PORT}"
    --model "${LLM_SERVER_MODEL}"
    --gpu-memory-utilization "${LLM_SERVER_GPU_MEMORY_UTILIZATION}"
    --max-model-len "${LLM_SERVER_MAX_MODEL_LEN}"
    --dtype "${TRAINING_LLM_SERVER_DTYPE:-auto}"
  )

  if [ -n "${TRAINING_LLM_SERVER_TENSOR_PARALLEL_SIZE:-}" ]; then
    VLLM_CMD+=(--tensor-parallel-size "${TRAINING_LLM_SERVER_TENSOR_PARALLEL_SIZE}")
  fi

  if [ -n "${TRAINING_LLM_SERVER_QUANTIZATION:-}" ]; then
    VLLM_CMD+=(--quantization "${TRAINING_LLM_SERVER_QUANTIZATION}")
  fi

  if [ "${TRAINING_LLM_SERVER_TRUST_REMOTE_CODE:-0}" = "1" ]; then
    VLLM_CMD+=(--trust-remote-code)
  fi

  echo "*****Starting embedded LLM server"
  echo "Model: ${LLM_SERVER_MODEL}"
  echo "Base URL: ${TRAINING_LLM_DECIDER_BASE_URL}"
  echo "vLLM V1 enabled: ${LLM_SERVER_USE_V1}"

  if [ -n "${TRAINING_LLM_SERVER_CUDA_VISIBLE_DEVICES:-}" ]; then
    VLLM_USE_V1="${LLM_SERVER_USE_V1}" CUDA_VISIBLE_DEVICES="${TRAINING_LLM_SERVER_CUDA_VISIBLE_DEVICES}" "${VLLM_CMD[@]}" &
  else
    VLLM_USE_V1="${LLM_SERVER_USE_V1}" "${VLLM_CMD[@]}" &
  fi
  LLM_SERVER_PID=$!

  for attempt in $(seq 1 "${LLM_SERVER_STARTUP_ATTEMPTS}"); do
    if wget -qO- "${TRAINING_LLM_DECIDER_BASE_URL}/models" >/dev/null 2>&1; then
      echo "*****Embedded LLM server is ready"
      break
    fi

    if ! kill -0 "${LLM_SERVER_PID}" 2>/dev/null; then
      echo "Embedded LLM server exited unexpectedly before becoming ready."
      exit 1
    fi

    sleep "${LLM_SERVER_STARTUP_SLEEP_SECONDS}"

    if [ "${attempt}" = "${LLM_SERVER_STARTUP_ATTEMPTS}" ]; then
      echo "Timed out waiting for embedded LLM server at ${TRAINING_LLM_DECIDER_BASE_URL}"
      exit 1
    fi
  done
elif [ "${TRAINING_LLM_DECIDER_ENABLED:-0}" = "1" ] && [ "${TASK_TYPE_ENABLED}" = "0" ]; then
  echo "Skipping embedded LLM server for task type: ${TASK_TYPE:-unknown}"
fi

echo "*****Running text trainer"
if [ -n "${TRAINER_CUDA_VISIBLE_DEVICES:-}" ]; then
  CUDA_VISIBLE_DEVICES="${TRAINER_CUDA_VISIBLE_DEVICES}" python -m text_trainer "$@"
else
  python -m text_trainer "$@"
fi
