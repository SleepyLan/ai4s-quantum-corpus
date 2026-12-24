#!/bin/bash
# ==============================================================================
# Paracloud 1-GPU RTX 4090 Visual PDF OCR Job (Master Spec v4.0 — L1-B & L1-C)
# Strict HPC Safety & Paracloud Best Practices:
#   - Job name prefixed `yhj_l1c_ocr*` (NEVER touch `yhj_gd_*` or other users!)
#   - Zero writes to `~` — all caches/envs/work strictly under `~/run/yhj/`
#   - Offline compute node (`HF_HUB_OFFLINE=1`, local MinerU2.5-2509-1.2B weights)
#   - Graceful pre-timeout checkpointing via `--signal=B:USR1@240` + `--resume auto`
#   - Streaming disk budget `< 20 GB`: `--delete-raw-after-verify` deletes raw PDFs
#   - Single-allocation chaining: runs L1-B -> packages L1-B -> sweeps all staged
#     L1-C batches (l1c_b1, l1c_b2, ...) -> packages L1-C, zero idle GPU burn!
# ==============================================================================

#SBATCH -p gpu_4090
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH -J yhj_l1c_ocr
#SBATCH -t 10:00:00
#SBATCH --signal=B:USR1@240
#SBATCH -o /HOME/scw6eep/run/yhj/ai4s_corpus_v4/ocr_work/logs/%x_%j.out
#SBATCH -e /HOME/scw6eep/run/yhj/ai4s_corpus_v4/ocr_work/logs/%x_%j.err

set -euo pipefail

CHILD_PID=""
SIGNAL_CAUGHT=0
handle_usr1() {
  SIGNAL_CAUGHT=1
  echo "[$(date '+%F %T')] Caught SIGUSR1 (pre-timeout); forwarding to PID ${CHILD_PID}..."
  if [ -n "${CHILD_PID}" ]; then
    kill -USR1 "${CHILD_PID}" 2>/dev/null || true
  fi
}
trap handle_usr1 USR1

run_with_signal() {
  "$@" &
  CHILD_PID=$!
  while ! wait "${CHILD_PID}"; do
    local rc=$?
    if [ "${SIGNAL_CAUGHT}" -eq 1 ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
      continue
    fi
    CHILD_PID=""
    return "${rc}"
  done
  CHILD_PID=""
}

echo "=========================================="
echo "Job ID      : ${SLURM_JOB_ID:-local}"
echo "Node        : $(hostname)"
echo "Partition   : ${SLURM_JOB_PARTITION:-unknown}"
echo "Start Time  : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# Offline mode & cache redirection to ~/run/yhj (NEVER write to ~)
export HF_HOME="${HOME}/run/yhj/.cache/huggingface"
export TORCH_HOME="${HOME}/run/yhj/.cache/torch"
export TRITON_CACHE_DIR="${HOME}/run/yhj/.cache/triton"
export CUDA_CACHE_PATH="${HOME}/run/yhj/.cache/nv/ComputeCache"
export TMPDIR="${HOME}/run/yhj/tmp"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHON="${HOME}/run/yhj/envs/pdf_ocr/bin/python"
WORK_ROOT="${HOME}/run/yhj/ai4s_corpus_v4"
OCR_WORK="${WORK_ROOT}/ocr_work"
MODEL_DIR="${OCR_WORK}/models/MinerU2.5-2509-1.2B"
SCRIPT="${OCR_WORK}/scripts/l1c_gpu_ocr.py"

BATCH_SIZE="${BATCH_SIZE:-24}"
PAGES_PER_CHUNK="${PAGES_PER_CHUNK:-16}"
DPI_SCALE="${DPI_SCALE:-1.8}"
RUN_MODE="${RUN_MODE:-chained}"   # chained | l1b_only | l1c_only

mkdir -p "${OCR_WORK}/logs" "${OCR_WORK}/checkpoints/l1b" "${OCR_WORK}/checkpoints/l1c" "${WORK_ROOT}/L1_literature" "${WORK_ROOT}/audit_logs"

nvidia-smi

get_decontam_arg() {
  local v4="${WORK_ROOT}/decontam/decontam_v4_5level.json"
  local v3="${HOME}/run/yhj/ai4s_corpus_v3/decontam_index_v3_final.json"
  if [ -f "${v4}" ]; then
    echo "--decontam-index ${v4}"
  elif [ -f "${v3}" ]; then
    echo "--decontam-index ${v3}"
  else
    echo ""
  fi
}

# ==============================================================================
# PHASE 1: Priority-1 L1-B Pure-PDF Masterpieces
# ==============================================================================
if [ "${RUN_MODE}" != "l1c_only" ] && [ -f "${OCR_WORK}/pdf_batch/l1b/l1b_manifest.jsonl" ] && [ ! -f "${OCR_WORK}/checkpoints/l1b/.l1b_ocr_done" ]; then
  echo "[$(date '+%F %T')] === PHASE 1: L1-B Pure-PDF Masterpieces ==="
  run_with_signal "${PYTHON}" "${SCRIPT}" ocr-batch \
    --manifest "${OCR_WORK}/pdf_batch/l1b/l1b_manifest.jsonl" \
    --pdf-dir "${OCR_WORK}/pdf_batch/l1b" \
    --model-dir "${MODEL_DIR}" \
    --ckpt-dir "${OCR_WORK}/checkpoints/l1b" \
    --pages-per-chunk "${PAGES_PER_CHUNK}" \
    --batch-size "${BATCH_SIZE}" \
    --dpi-scale "${DPI_SCALE}" \
    --max-pages-per-pdf 1400 \
    --resume auto \
    --delete-raw-after-verify
  if [ "${SIGNAL_CAUGHT}" -eq 1 ]; then
    echo "[$(date '+%F %T')] Graceful checkpoint saved during L1-B; resubmit to resume."
    exit 0
  fi
  touch "${OCR_WORK}/checkpoints/l1b/.l1b_ocr_done"

  DECONTAM_ARG="$(get_decontam_arg)"
  echo "[$(date '+%F %T')] Packaging L1-B -> l1b_pdf_lectures_{t1,t2}.jsonl.zst"
  "${PYTHON}" "${SCRIPT}" package \
    --dataset-name "l1b_pdf_lectures" \
    --ckpt-dir "${OCR_WORK}/checkpoints/l1b" \
    --out-dir "${WORK_ROOT}/L1_literature" \
    --audit-json "${WORK_ROOT}/audit_logs/l1b_pdf_lectures_audit.json" \
    ${DECONTAM_ARG}
fi

if [ "${RUN_MODE}" = "l1b_only" ]; then
  echo "[$(date '+%F %T')] RUN_MODE=l1b_only complete."
  exit 0
fi

# ==============================================================================
# PHASE 2: Priority-2 L1-C Streaming OA PhD Thesis Batches (l1c_b1, l1c_b2, ...)
# Re-scans after each batch finishes so newly rsynced batches run on the SAME GPU!
# Exits cleanly immediately when no pending batches remain (zero idle burn!).
# ==============================================================================
L1C_RAN_ANY=0
while true; do
  FOUND_BATCH=""
  for mfile in $(ls -1 "${OCR_WORK}"/pdf_batch/l1c_b*/batch_manifest.jsonl 2>/dev/null | sort); do
    bdir="$(dirname "${mfile}")"
    # Require .ready marker so we never read a half-rsynced batch!
    if [ -f "${bdir}/.ready" ] && [ ! -f "${bdir}/.ocr_done" ]; then
      FOUND_BATCH="${bdir}"
      break
    fi
  done

  if [ -z "${FOUND_BATCH}" ]; then
    echo "[$(date '+%F %T')] No more .ready L1-C batches found; finishing cleanly."
    break
  fi

  bname="$(basename "${FOUND_BATCH}")"
  echo "[$(date '+%F %T')] === PHASE 2: L1-C Batch ${bname} ==="
  L1C_RAN_ANY=1
  run_with_signal "${PYTHON}" "${SCRIPT}" ocr-batch \
    --manifest "${FOUND_BATCH}/batch_manifest.jsonl" \
    --pdf-dir "${FOUND_BATCH}" \
    --model-dir "${MODEL_DIR}" \
    --ckpt-dir "${OCR_WORK}/checkpoints/l1c" \
    --pages-per-chunk "${PAGES_PER_CHUNK}" \
    --batch-size "${BATCH_SIZE}" \
    --dpi-scale "${DPI_SCALE}" \
    --max-pages-per-pdf 450 \
    --resume auto \
    --delete-raw-after-verify

  if [ "${SIGNAL_CAUGHT}" -eq 1 ]; then
    echo "[$(date '+%F %T')] Graceful checkpoint saved during ${bname}; resubmit to resume."
    exit 0
  fi

  # Remove any leftover non-verified raw PDFs from completed batch to keep disk < 20GB
  rm -f "${FOUND_BATCH}"/*.pdf
  touch "${FOUND_BATCH}/.ocr_done"

  # Incremental packaging after every completed batch so partial progress is always inspectable!
  DECONTAM_ARG="$(get_decontam_arg)"
  echo "[$(date '+%F %T')] Incremental packaging L1-C after ${bname} ..."
  "${PYTHON}" "${SCRIPT}" package \
    --dataset-name "l1c_oa_theses" \
    --ckpt-dir "${OCR_WORK}/checkpoints/l1c" \
    --out-dir "${WORK_ROOT}/L1_literature" \
    --audit-json "${WORK_ROOT}/audit_logs/l1c_oa_theses_audit.json" \
    ${DECONTAM_ARG}
done

if [ "${L1C_RAN_ANY}" -eq 0 ] && [ -n "$(ls -A "${OCR_WORK}/checkpoints/l1c"/*.json 2>/dev/null || true)" ]; then
  DECONTAM_ARG="$(get_decontam_arg)"
  "${PYTHON}" "${SCRIPT}" package \
    --dataset-name "l1c_oa_theses" \
    --ckpt-dir "${OCR_WORK}/checkpoints/l1c" \
    --out-dir "${WORK_ROOT}/L1_literature" \
    --audit-json "${WORK_ROOT}/audit_logs/l1c_oa_theses_audit.json" \
    ${DECONTAM_ARG}
fi

echo "End Time    : $(date '+%Y-%m-%d %H:%M:%S')"
