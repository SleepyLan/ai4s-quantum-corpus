#!/usr/bin/env bash
#SBATCH -J yhj_v2_schb
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH -o /data/run01/sczc457/yhj/ai4s_corpus_v2/logs/v2_scheme_b_finalize_%j.out
#SBATCH -e /data/run01/sczc457/yhj/ai4s_corpus_v2/logs/v2_scheme_b_finalize_%j.err
#
# Finalize Scheme-B General Replay Pool + Refresh V2.1 Stage Manifests + Verify All SHA256s.
# Target cluster: para-4090-N16R4-sczc457 (0 bytes written to ~).

set -euo pipefail

if [[ -f "${HOME}/run/yhj/ai4s_corpus/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/run/yhj/ai4s_corpus/env.sh"
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-${HOME}/run/yhj/.cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${HOME}/run/yhj/.cache}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-${HOME}/run/yhj/ai4s_corpus/.config}"
export TMPDIR="${TMPDIR:-${HOME}/run/yhj/tmp}"
export PATH="${HOME}/run/yhj/envs/ai4s-data/bin:${PATH}"

mkdir -p "${TMPDIR}" "${HF_HOME}" "${XDG_CONFIG_HOME}"

PIPELINE_DIR="${HOME}/run/yhj/ai4s_corpus/code"
V2_ROOT="${HOME}/run/yhj/ai4s_corpus_v2"
DATA_PYTHON="${HOME}/run/yhj/envs/ai4s-data/bin/python"
QCO_PYTHON="${HOME}/run/yhj/envs/qco/bin/python"
TOKENIZER_JSON="${HOME}/run/yhj/models/Qwen3-1.7B/tokenizer.json"

echo "[finalize] host=$(hostname) job_id=${SLURM_JOB_ID:-local} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
HOME_BEFORE=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[finalize] HOME used bytes before: ${HOME_BEFORE}"

cd "${PIPELINE_DIR}"

echo "[finalize] 1/4 Running remote unit tests..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m unittest tests/test_v2_packager_and_exporter.py -v

echo "[finalize] 2/4 Computing exact Qwen3 token counts on materialized Scheme-B replay pool..."
TOKENIZERS_PARALLELISM=true "${QCO_PYTHON}" -m pipeline.build_replay_pool \
    --v2-root "${V2_ROOT}" \
    --tokenizer "${TOKENIZER_JSON}" \
    --tokenize-existing

echo "[finalize] 3/4 Refreshing V2.1 Scheme-B stage manifests + checksums..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_packager \
    --v2-root "${V2_ROOT}" \
    --include-tier2

echo "[finalize] 4/4 Verifying ALL SHA256 checksum manifests (corpus + exports + replay)..."
(cd "${V2_ROOT}" && sha256sum -c manifests/checksums.sha256)
(cd "${V2_ROOT}/exports" && sha256sum -c checksums.sha256)
(cd "${V2_ROOT}/replay" && sha256sum -c checksums.sha256)

HOME_AFTER=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[finalize] HOME used bytes after:  ${HOME_AFTER} (delta=$((HOME_AFTER - HOME_BEFORE)) B)"
echo "[finalize] ALL CHECKS PASSED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
