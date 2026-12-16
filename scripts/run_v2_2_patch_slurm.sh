#!/usr/bin/env bash
#SBATCH -J yhj_v2_2_patch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH -o /data/run01/sczc457/yhj/ai4s_corpus_v2/logs/v2_2_patch_%j.out
#SBATCH -e /data/run01/sczc457/yhj/ai4s_corpus_v2/logs/v2_2_patch_%j.err
#
# AI4S Corpus v2.2 Deep Cleaning, Track 5 Upgrade,
# Exact Qwen3 Recalibration, Unified Packaging & Post-Train Export.
# Target cluster: para-4090-N16R4-sczc457 (0 bytes written to ~).
# NOTE: Never set #SBATCH --mem=... (rejected by N16R4 lua hook).

set -euo pipefail

# 1. Source Paracloud ~/run/yhj storage redirect env (0 bytes written to ~)
if [[ -f "${HOME}/run/yhj/ai4s_corpus/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/run/yhj/ai4s_corpus/env.sh"
fi

# 2. Enforce strict offline HF, zero bytecode, and zero ~ writes
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HOME}/run/yhj/.cache/huggingface"
export XDG_CACHE_HOME="${HOME}/run/yhj/.cache"
export XDG_CONFIG_HOME="${HOME}/run/yhj/ai4s_corpus/.config"
export MPLCONFIGDIR="${HOME}/run/yhj/ai4s_corpus/.config/matplotlib"
export QISKIT_SETTINGS="${HOME}/run/yhj/ai4s_corpus/.config/qiskit/settings.conf"
export TMPDIR="${HOME}/run/yhj/tmp"
export PATH="${HOME}/run/yhj/envs/ai4s-data/bin:${PATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1

PIPELINE_DIR="${HOME}/run/yhj/ai4s_corpus/code"
V1_ROOT="${HOME}/run/yhj/ai4s_corpus"
V1_FINAL="${V1_ROOT}/final"
V2_ROOT="${HOME}/run/yhj/ai4s_corpus_v2"
DATA_PYTHON="${HOME}/run/yhj/envs/ai4s-data/bin/python"
QCO_PYTHON="${HOME}/run/yhj/envs/qco/bin/python"
QCO_EVAL_HASHES="${HOME}/run/yhj/qco_scaling/benchmarks/v1/eval_hashes.json"
TOKENIZER_JSON="${HOME}/run/yhj/models/Qwen3-1.7B/tokenizer.json"
STATS_SCRIPT="${V2_ROOT}/scripts/compute_v2_exact_qwen3_stats.py"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p \
    "${TMPDIR}" \
    "${HF_HOME}" \
    "${XDG_CACHE_HOME}" \
    "${XDG_CONFIG_HOME}" \
    "${MPLCONFIGDIR}" \
    "$(dirname "${QISKIT_SETTINGS}")" \
    "${V2_ROOT}/logs" \
    "${V2_ROOT}/synthetic/track5_knowledge"

START_TS=$(date +%s)
HOME_BEFORE=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[v2.2] host=$(hostname) job_id=${SLURM_JOB_ID:-local} workers=${WORKERS} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[v2.2] HOME used bytes before: ${HOME_BEFORE}"

# Snapshot immutable Track 1..4 + Track 6 hashes before run so we prove 0 modifications
IMMUTABLE_SNAPSHOT="${TMPDIR}/v2_2_immutable_${SLURM_JOB_ID:-$$}.sha256"
(
    cd "${V2_ROOT}"
    sha256sum \
        synthetic/track1/track1_rosetta_qasm3_cz.jsonl.zst \
        synthetic/track2/track2_algebra_axioms_contrastive.jsonl.zst \
        synthetic/track3/track3_causal_rewrites_compact_cot.jsonl.zst \
        synthetic/track4/track4_windowed_slicing_perturb.jsonl.zst \
        synthetic_ablation/track6_llm_prose/track6_llm_prose_ablation.jsonl.zst
) > "${IMMUTABLE_SNAPSHOT}"
trap 'rm -f "${IMMUTABLE_SNAPSHOT}"' EXIT

cd "${PIPELINE_DIR}"

echo "[v2.2] 1/6 Running remote unit test suite (ai4s-data)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m unittest discover -s tests -p "test_*.py" -v

echo "[v2.2] 2/6 Re-running pipeline.v2_refiner from immutable V1 (${V1_FINAL}) -> ${V2_ROOT}..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_refiner \
    --v1-root "${V1_FINAL}" \
    --v2-root "${V2_ROOT}" \
    --qco-eval-hashes "${QCO_EVAL_HASHES}"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V2_ROOT}/manifests/v2_refinement_report.json" <<'PY'
import json, sys
from pathlib import Path
rep = json.loads(Path(sys.argv[1]).read_text())
gs = rep["global_summary"]
delta = gs["conservation_delta"]
passed = gs.get("conservation_passed", delta == 0)
print(
    f"[v2.2] v2_refiner summary: v1_in={gs['v1_in']} v2_base_kept={gs['v2_base_kept']} "
    f"v2_long_context={gs['v2_long_context']} v2_eval_stress={gs['v2_eval_stress']} "
    f"v2_quarantined={gs['v2_quarantined']} conservation_delta={delta} passed={passed}"
)
if delta != 0 or not passed:
    sys.exit(f"FATAL: v2_refiner conservation check failed: delta={delta}, passed={passed}")
PY

echo "[v2.2] 3/6 Pre-warming JuiceFS page cache & re-running pipeline.aug_track5_knowledge (--include-tier2)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -c "import numpy, scipy, networkx, qiskit, pennylane; print('[v2.2] ai4s-data prewarm ok:', qiskit.__version__, pennylane.__version__)"
TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" -c "import numpy, pyzx, mqt.qcec, tokenizers; print('[v2.2] qco prewarm ok: pyzx', pyzx.__version__, 'tokenizers', tokenizers.__version__)"

TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" -m pipeline.aug_track5_knowledge \
    --v2-base "${V2_ROOT}/base" \
    --out-dir "${V2_ROOT}/synthetic/track5_knowledge" \
    --qco-eval-hashes "${QCO_EVAL_HASHES}" \
    --python-bin "${DATA_PYTHON}" \
    --include-tier2 \
    --seed 20261215 \
    --scale full \
    --workers "${WORKERS}" \
    --timeout 15

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V2_ROOT}/synthetic/track5_knowledge/track5_stats.json" <<'PY'
import json, sys
from pathlib import Path
st = json.loads(Path(sys.argv[1]).read_text())
ast_audit = st.get("python_fence_ast_audit", {})
print("[v2.2] track5 live_execution_enabled =", st.get("live_execution_enabled"), "caps =", st.get("sandbox_capabilities"))
print("[v2.2] track5 python_fence_ast_audit =", json.dumps(ast_audit, ensure_ascii=False))
print("[v2.2] track5 totals =", json.dumps(st.get("totals", {}), ensure_ascii=False))
print("[v2.2] track5 by_subtrack =", json.dumps(st.get("by_subtrack", {}), ensure_ascii=False))
if not st.get("live_execution_enabled"):
    sys.exit("FATAL: Track 5 live_execution_enabled is False!")
if ast_audit.get("ast_failures_emitted", 0) != 0:
    sys.exit(f"FATAL: Track 5 ast_failures_emitted={ast_audit.get('ast_failures_emitted')}")
PY

echo "[v2.2] 4/6 Recomputing exact Qwen3 tokenization stats across all V2 shards..."
TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" "${STATS_SCRIPT}" \
    --v2-root "${V2_ROOT}" \
    --tokenizer "${TOKENIZER_JSON}" \
    --out "${V2_ROOT}/manifests/v2_exact_qwen3_stats.json"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V2_ROOT}/manifests/v2_exact_qwen3_stats.json" <<'PY'
import json, sys
from pathlib import Path
st = json.loads(Path(sys.argv[1]).read_text())
cc = st["conservation_check"]
print("[v2.2] exact_qwen3 conservation_check =", json.dumps(cc))
if not cc.get("passed"):
    sys.exit("FATAL: v2_exact_qwen3_stats conservation_check failed!")
PY

echo "[v2.2] 5/6 Re-running pipeline.v2_packager (unified Tier-1 + Tier-2 default) & pipeline.v2_export_posttrain..."
rm -f \
    "${V2_ROOT}/manifests/stage_manifests/vendor_trillion_tier1_pure.json" \
    "${V2_ROOT}/manifests/stage_manifests/vendor_trillion_midtrain_decay.json"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_packager \
    --v2-root "${V2_ROOT}"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V2_ROOT}/manifests/v2_package_summary.json" <<'PY'
import json, sys
from pathlib import Path
pkg = json.loads(Path(sys.argv[1]).read_text())
ep = pkg["cumulative_cpt_epoch_audit"]
print(
    f"[v2.2] packager max_cumulative_effective_epochs={ep['max_cumulative_effective_epochs']} "
    f"passed={ep['muennighoff_4x_guardrail_passed']}"
)
if not ep.get("muennighoff_4x_guardrail_passed") or ep["max_cumulative_effective_epochs"] > 4.0:
    sys.exit(f"FATAL: Muennighoff <=4.0x epoch guardrail failed: {ep}")
PY

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_export_posttrain \
    --v2-root "${V2_ROOT}" \
    --eval-hashes "${QCO_EVAL_HASHES}"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - \
    "${V2_ROOT}/exports/stage4_sft/stage4_sft_export_report.json" \
    "${V2_ROOT}/exports/stage5_rlvr/stage5_rlvr_export_report.json" <<'PY'
import json, sys
from pathlib import Path
s4 = json.loads(Path(sys.argv[1]).read_text())["totals"]
s5 = json.loads(Path(sys.argv[2]).read_text())["totals"]
print("[v2.2] stage4_sft totals =", json.dumps(s4))
print("[v2.2] stage5_rlvr totals =", json.dumps(s5))
if s4.get("skipped_malformed_records", 0) != 0:
    sys.exit(f"FATAL: Stage 4 SFT skipped_malformed_records={s4.get('skipped_malformed_records')}")
if s5.get("excluded_unparseable_or_over_64q", 0) != 0:
    sys.exit(f"FATAL: Stage 5 RLVR excluded_unparseable_or_over_64q={s5.get('excluded_unparseable_or_over_64q')}")
PY

echo "[v2.2] 6/6 Verifying ALL checksums (V2 manifests, exports, replay, Track 1..4/6 immutability, V1 immutability) & HOME delta..."
(cd "${V2_ROOT}" && sha256sum -c manifests/checksums.sha256)
(cd "${V2_ROOT}/exports" && sha256sum -c checksums.sha256)
(cd "${V2_ROOT}/replay" && sha256sum -c checksums.sha256)
(cd "${V2_ROOT}" && sha256sum -c "${IMMUTABLE_SNAPSHOT}")
(cd "${V1_ROOT}" && sha256sum -c --quiet manifests/checksums.sha256)
echo "[v2.2] V1 immutable checksums verified ($(wc -l < "${V1_ROOT}/manifests/checksums.sha256") files OK)"

HOME_AFTER=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
HOME_DELTA=$((HOME_AFTER - HOME_BEFORE))
END_TS=$(date +%s)
echo "[v2.2] HOME used bytes after:  ${HOME_AFTER} (delta=${HOME_DELTA} B)"
echo "[v2.2] elapsed=$((END_TS - START_TS))s done=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [[ "${HOME_DELTA}" -ne 0 ]]; then
    echo "[v2.2] FATAL: HOME disk usage changed by ${HOME_DELTA} bytes (must be 0 B)!" >&2
    exit 1
fi

echo "[v2.2] ALL V2.2 REFRESH STEPS & INTEGRITY CHECKS PASSED!"
