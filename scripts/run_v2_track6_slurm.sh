#!/usr/bin/env bash
#SBATCH -J yhj_ai4s_t6
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@120
#SBATCH -o /data/run01/sczc457/yhj/ai4s_corpus_v2/logs/track6_%j.out
#SBATCH -e /data/run01/sczc457/yhj/ai4s_corpus_v2/logs/track6_%j.err
#
# Isolated P1 Track 6 (Grounded Local Qwen3-8B /no_think WRAP + EntiGraph Prose Ablation)
# Target cluster: para-4090-N16R4-sczc457 (0 bytes written to ~).
#
# Pre-submission once:
#   mkdir -p ~/run/yhj/ai4s_corpus_v2/logs
# Submit:
#   sbatch scripts/run_v2_track6_slurm.sh

set -euo pipefail

# 1. Source Paracloud ~/run/yhj storage redirect env (0 bytes written to ~)
if [[ -f "${HOME}/run/yhj/ai4s_corpus/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/run/yhj/ai4s_corpus/env.sh"
fi

# 2. Enforce strict offline HF, CUDA memory safety, and zero bytecode / ~ cache writes
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-${HOME}/run/yhj/.cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HOME}/run/yhj/.cache}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-${HOME}/run/yhj/ai4s_corpus/.config}"
export TMPDIR="${TMPDIR:-${HOME}/run/yhj/tmp}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export PATH="${HOME}/run/yhj/envs/ai4s-data/bin:${PATH}"

mkdir -p "${TMPDIR}" "${HF_HOME}" "${XDG_CONFIG_HOME}"

PIPELINE_DIR="${PIPELINE_DIR:-${HOME}/run/yhj/ai4s_corpus/code}"
V2_BASE="${V2_BASE:-${HOME}/run/yhj/ai4s_corpus_v2/base}"
OUT_DIR="${OUT_DIR:-${HOME}/run/yhj/ai4s_corpus_v2/synthetic_ablation/track6_llm_prose}"
MODEL_PATH="${MODEL_PATH:-${HOME}/run/yhj/models/Qwen3-8B}"
QCO_PYTHON="${QCO_PYTHON:-${HOME}/run/yhj/envs/qco/bin/python}"
QCO_EVAL_HASHES="${QCO_EVAL_HASHES:-${HOME}/run/yhj/qco_scaling/benchmarks/v1/eval_hashes.json}"
MAX_RECORDS="${MAX_RECORDS:-1500}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SEED="${SEED:-20261215}"

mkdir -p "${OUT_DIR}"

echo "[track6] host=$(hostname) job_id=${SLURM_JOB_ID:-local} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[track6] GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'unknown')"
HOME_BEFORE=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[track6] HOME used bytes before: ${HOME_BEFORE}"

EVAL_HASHES_ARGS=()
if [[ -f "${QCO_EVAL_HASHES}" ]]; then
    EVAL_HASHES_ARGS=(--qco-eval-hashes "${QCO_EVAL_HASHES}")
fi

cd "${PIPELINE_DIR}"
"${QCO_PYTHON}" -m pipeline.aug_track6_llm_prose \
    --v2-base "${V2_BASE}" \
    --out-dir "${OUT_DIR}" \
    --model-path "${MODEL_PATH}" \
    --max-records "${MAX_RECORDS}" \
    --batch-size "${BATCH_SIZE}" \
    --seed "${SEED}" \
    "${EVAL_HASHES_ARGS[@]}" \
    --resume

HOME_AFTER=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[track6] HOME used bytes after:  ${HOME_AFTER} (delta=$((HOME_AFTER - HOME_BEFORE)) B)"
echo "[track6] done=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
