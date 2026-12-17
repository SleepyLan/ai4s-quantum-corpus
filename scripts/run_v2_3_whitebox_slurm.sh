#!/usr/bin/env bash
#SBATCH -J yhj_v2_3_whitebox
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH -o /data/run01/sczc457/yhj/ai4s_corpus_v2_3/logs/v2_3_whitebox_%j.out
#SBATCH -e /data/run01/sczc457/yhj/ai4s_corpus_v2_3/logs/v2_3_whitebox_%j.err
#
# AI4S Quantum Corpus v2.3 White-Box Stage-4 Upgrade:
#   - Regenerates Track 2 (22.5K), Track 3 (12K), Track 4 (12K) with 100% concrete gate-level
#     white-box CoT + verified `<state>` snapshots, `norm_lev <= 0.55`, and ZERO black-box ZX jumps.
#   - Stages cleanly in ~/run/yhj/ai4s_corpus_v2_3 (hardlinking untouched base/track1/track5/replay
#     from ~/run/yhj/ai4s_corpus_v2 so running v2.2 training/eval jobs are never disturbed).
#   - Recomputes exact Qwen3-1.7B tokenization stats, runs v2_packager (Muennighoff <= 4.0x) and
#     v2_export_posttrain (unified clean QCO+SDK SFT + separated irreducible certificates + recovered
#     Track-4 window_standalone), cross-audits with qco-scaling-lab's `qco/v2_adapter.py`, and builds
#     verified Release v2.3 tarballs with `HOME_DELTA == 0 B`.
# NOTE: Never set #SBATCH --mem=... (rejected by N16R4 lua hook).

set -euo pipefail

if [[ -f "${HOME}/run/yhj/ai4s_corpus/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/run/yhj/ai4s_corpus/env.sh"
fi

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

CODE_DIR="${HOME}/run/yhj/ai4s_corpus_v2_3_code"
V22_ROOT="${HOME}/run/yhj/ai4s_corpus_v2"
V23_ROOT="${HOME}/run/yhj/ai4s_corpus_v2_3"
QCO_SRC_DIR="${HOME}/run/yhj/qco_scaling/src"
DATA_PYTHON="${HOME}/run/yhj/envs/ai4s-data/bin/python"
QCO_PYTHON="${HOME}/run/yhj/envs/qco/bin/python"
QCO_EVAL_HASHES="${HOME}/run/yhj/qco_scaling/benchmarks/v1/eval_hashes.json"
TOKENIZER_JSON="${HOME}/run/yhj/models/Qwen3-1.7B/tokenizer.json"
STATS_SCRIPT="${V22_ROOT}/scripts/compute_v2_exact_qwen3_stats.py"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p \
    "${TMPDIR}" \
    "${HF_HOME}" \
    "${XDG_CACHE_HOME}" \
    "${XDG_CONFIG_HOME}" \
    "${MPLCONFIGDIR}" \
    "$(dirname "${QISKIT_SETTINGS}")" \
    "${V23_ROOT}/logs" \
    "${V23_ROOT}/manifests" \
    "${V23_ROOT}/synthetic/track2" \
    "${V23_ROOT}/synthetic/track3" \
    "${V23_ROOT}/synthetic/track4" \
    "${V23_ROOT}/release_v2.3"

START_TS=$(date +%s)
HOME_BEFORE=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[v2.3] host=$(hostname) job_id=${SLURM_JOB_ID:-local} workers=${WORKERS} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[v2.3] HOME used bytes before: ${HOME_BEFORE}"

# Stage untouched immutable directories via fast hardlinks (0 extra disk, 0 mutation of v2.2!)
echo "[v2.3] 0/7 Staging immutable v2.2 directories into ${V23_ROOT} via hardlinks..."
for rel in base quarantine_v2 replay synthetic_ablation scripts; do
    if [[ ! -d "${V23_ROOT}/${rel}" ]]; then
        cp -al "${V22_ROOT}/${rel}" "${V23_ROOT}/${rel}"
    fi
done
for srel in synthetic/track1 synthetic/track5_knowledge; do
    if [[ ! -d "${V23_ROOT}/${srel}" ]]; then
        cp -al "${V22_ROOT}/${srel}" "${V23_ROOT}/${srel}"
    fi
done
cp -f "${V22_ROOT}/manifests/v2_refinement_report.json" "${V23_ROOT}/manifests/v2_refinement_report.json"

IMMUTABLE_SNAPSHOT="${TMPDIR}/v2_3_immutable_${SLURM_JOB_ID:-$$}.sha256"
(
    cd "${V23_ROOT}"
    sha256sum \
        synthetic/track1/track1_rosetta_qasm3_cz.jsonl.zst \
        synthetic/track5_knowledge/track5_crossmodal_migration_zh.jsonl.zst \
        synthetic_ablation/track6_llm_prose/track6_llm_prose_ablation.jsonl.zst
) > "${IMMUTABLE_SNAPSHOT}"
trap 'rm -f "${IMMUTABLE_SNAPSHOT}"' EXIT

cd "${CODE_DIR}"

echo "[v2.3] 1/7 Running remote unit test suite (ai4s-data)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py"

echo "[v2.3] 2/7 Regenerating Track 2 (22,500), Track 3 (12,000), Track 4 (12,000) with v2.3 white-box CoT..."
TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" -c "import numpy, pyzx, mqt.qcec, tokenizers; print('[v2.3] qco prewarm ok:', pyzx.__version__, tokenizers.__version__)"

for trk in 2 3 4; do
    DONE_FLAG="${V23_ROOT}/synthetic/track${trk}/.v2_3_done"
    if [[ -f "${DONE_FLAG}" ]]; then
        echo "[v2.3]   Track ${trk} already completed (${DONE_FLAG}), skipping."
        continue
    fi
    echo "[v2.3]   Running Track ${trk} (workers=${WORKERS}, seed=20261215)..."
    TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" -m pipeline.aug_tracks_1_4 \
        --v2-base "${V23_ROOT}/base" \
        --out-dir "${V23_ROOT}/synthetic/track${trk}" \
        --qco-eval-hashes "${QCO_EVAL_HASHES}" \
        --tracks "${trk}" \
        --workers "${WORKERS}" \
        --seed 20261215 \
        --scale full
    cp -f "${V23_ROOT}/synthetic/track${trk}/tracks_1_4_stats.json" "${V23_ROOT}/synthetic/track${trk}/track${trk}_stats.json"
    touch "${DONE_FLAG}"
done

echo "[v2.3] 3/7 Recomputing exact Qwen3-1.7B tokenization stats across all shards..."
TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" "${STATS_SCRIPT}" \
    --v2-root "${V23_ROOT}" \
    --tokenizer "${TOKENIZER_JSON}" \
    --out "${V23_ROOT}/manifests/v2_exact_qwen3_stats.json"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V23_ROOT}/manifests/v2_exact_qwen3_stats.json" <<'PY'
import json, sys
from pathlib import Path
st = json.loads(Path(sys.argv[1]).read_text())
cc = st["conservation_check"]
print("[v2.3] exact_qwen3 conservation_check =", json.dumps(cc))
if not cc.get("passed"):
    sys.exit("FATAL: v2_exact_qwen3_stats conservation_check failed!")
PY

echo "[v2.3] 4/7 Running pipeline.v2_packager (Muennighoff <= 4.0x) & pipeline.v2_export_posttrain..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_packager --v2-root "${V23_ROOT}"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V23_ROOT}/manifests/v2_package_summary.json" <<'PY'
import json, sys
from pathlib import Path
pkg = json.loads(Path(sys.argv[1]).read_text())
audit = pkg["cumulative_cpt_epoch_audit"]
print(
    f"[v2.3] v2_packager audit: passed={audit['muennighoff_4x_guardrail_passed']} "
    f"max_epochs={audit['max_cumulative_effective_epochs']} "
    f"real_pct={audit['cumulative_real_domain_pct']} syn_pct={audit['cumulative_verified_syn_domain_pct']} "
    f"over_4x={audit['shards_over_4x_epochs']}"
)
if not audit["muennighoff_4x_guardrail_passed"] or audit["max_cumulative_effective_epochs"] > 4.0:
    sys.exit(f"FATAL: Muennighoff <=4.0x guardrail failed: {audit}")
PY

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_export_posttrain \
    --v2-root "${V23_ROOT}" \
    --eval-hashes "${QCO_EVAL_HASHES}"

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - \
    "${V23_ROOT}/exports/stage4_sft/stage4_sft_export_report.json" \
    "${V23_ROOT}/exports/stage5_rlvr/stage5_rlvr_export_report.json" <<'PY'
import json, sys
from pathlib import Path
s4 = json.loads(Path(sys.argv[1]).read_text())
s5 = json.loads(Path(sys.argv[2]).read_text())
t4 = s4["totals"]
t5 = s5["totals"]
print("[v2.3] stage4_sft totals =", json.dumps(t4, ensure_ascii=False))
print("[v2.3] stage4_sft by_track_qco =", json.dumps(s4["by_track_qco_dsl_cot"], ensure_ascii=False))
print("[v2.3] stage4_sft by_track_sdk =", json.dumps(s4["by_track_sdk_non_qco"], ensure_ascii=False))
print("[v2.3] stage5_rlvr totals =", json.dumps(t5, ensure_ascii=False))
assert t4["leaks_blocked"] == 0, f"Stage 4 leaks: {t4}"
assert t4["blocked_blackbox_zx"] == 0, f"Stage 4 blackbox ZX generated upstream: {t4}"
assert t4["blocked_metadata_only_steps"] == 0, f"Stage 4 metadata-only generated upstream: {t4}"
assert t4["qco_dsl_cot_irreducible_certificates"] == 0, f"Irreducible leaked into default QCO SFT: {t4}"
assert t4["window_standalone_exported"] > 0, f"Track 4 window_standalone still missing: {t4}"
assert t4["qco_dsl_cot_records"] >= 15000, f"Too few white-box QCO SFT records: {t4}"
assert t4["sdk_non_qco_records"] >= 6000, f"Too few SDK non-QCO records: {t4}"
assert t4["qco_with_state_tags"] >= 10000, f"Too few QCO records with <state> tags: {t4}"
assert t5["excluded_invalid_python_code_prompts"] == 0, f"Invalid Python AST in V-Code RLVR: {t5}"
PY

echo "[v2.3] 5/7 Cross-repo audit using qco-scaling-lab/qco/v2_adapter.py..."
if [[ -d "${QCO_SRC_DIR}/qco" ]]; then
    PYTHONPATH="${QCO_SRC_DIR}" TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" - \
        "${V23_ROOT}/exports/stage4_sft/stage4_sft_unified_clean.jsonl.zst" \
        "${V23_ROOT}/exports/stage4_sft/stage4_sft_qco_dsl_cot.jsonl" \
        "${QCO_EVAL_HASHES}" <<'PY'
import json, sys
from qco.v2_adapter import load_stage4_clean_sft

unified_path, qco_path, eval_hashes = sys.argv[1], sys.argv[2], sys.argv[3]
for label, fp in (("stage4_sft_unified_clean", unified_path), ("stage4_sft_qco_dsl_cot", qco_path)):
    recs, stats = load_stage4_clean_sft(fp, replay_ratio=0.0, mode="cot", eval_hashes_path=eval_hashes)
    print(f"[v2.3] qco.v2_adapter audit ({label}):", json.dumps(stats, ensure_ascii=False))
    for k in (
        "dropped_blackbox_zx",
        "dropped_metadata_only_steps",
        "dropped_exact_copy_qco",
        "dropped_high_norm_lev",
        "dropped_unstructured_qco_dup",
        "rebuilt_openqasm3_mismatches",
        "leaks_blocked",
        "dropped_malformed",
    ):
        assert stats[k] == 0, f"CROSS-REPO AUDIT FAILED on {label}: {k}={stats[k]}"
    assert stats["n_qco_reducible_kept"] >= 15000
    assert stats["n_qco_with_state_tags"] >= 10000
print("[v2.3] CROSS-REPO AUDIT PASSED: 0 poisons dropped on BOTH unified_clean & qco_dsl_cot!")
PY
fi

echo "[v2.3] 6/7 Verifying all SHA256 checksums and building Release v2.3 archives..."
(cd "${V23_ROOT}" && sha256sum -c "${IMMUTABLE_SNAPSHOT}")
(cd "${V23_ROOT}" && sha256sum -c manifests/checksums.sha256 > /dev/null)
(cd "${V23_ROOT}/exports" && sha256sum -c checksums.sha256 > /dev/null)
(cd "${V23_ROOT}/replay" && sha256sum -c checksums.sha256 > /dev/null)

REL_DIR="${V23_ROOT}/release_v2.3"
(
    cd "${V23_ROOT}"
    tar -cf "${REL_DIR}/ai4s_corpus_v2.3_core_domain.tar" \
        base \
        synthetic/track1/track1_rosetta_qasm3_cz.jsonl.zst \
        synthetic/track1/tracks_1_4_stats.json \
        synthetic/track2/track2_algebra_axioms_contrastive.jsonl.zst \
        synthetic/track2/track2_stats.json \
        synthetic/track3/track3_causal_rewrites_compact_cot.jsonl.zst \
        synthetic/track3/track3_stats.json \
        synthetic/track4/track4_windowed_slicing_perturb.jsonl.zst \
        synthetic/track4/track4_stats.json \
        synthetic/track5_knowledge/track5_crossmodal_migration_zh.jsonl.zst \
        synthetic/track5_knowledge/track5_stats.json \
        synthetic_ablation/track6_llm_prose/track6_llm_prose_ablation.jsonl.zst \
        synthetic_ablation/track6_llm_prose/track6_stats.json \
        manifests
    tar -cf - exports | zstd -q -6 -T0 -f -o "${REL_DIR}/ai4s_corpus_v2.3_exports.tar.zst"
)
ln -f "${V22_ROOT}/release_v2.2/ai4s_corpus_v2.2_replay_scheme_b.tar" "${REL_DIR}/ai4s_corpus_v2.3_replay_scheme_b.tar"
(
    cd "${REL_DIR}"
    sha256sum \
        ai4s_corpus_v2.3_core_domain.tar \
        ai4s_corpus_v2.3_exports.tar.zst \
        ai4s_corpus_v2.3_replay_scheme_b.tar > RELEASE_SHA256SUMS.txt
    cat RELEASE_SHA256SUMS.txt
    ls -lh
)

echo "[v2.3] 7/7 Checking HOME zero-write invariant..."
HOME_AFTER=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
HOME_DELTA=$((HOME_AFTER - HOME_BEFORE))
END_TS=$(date +%s)
echo "[v2.3] HOME_BEFORE=${HOME_BEFORE} HOME_AFTER=${HOME_AFTER} HOME_DELTA=${HOME_DELTA} bytes elapsed=$((END_TS - START_TS))s"
if [[ "${HOME_DELTA}" -ne 0 ]]; then
    echo "FATAL: HOME_DELTA=${HOME_DELTA} != 0!" >&2
    exit 1
fi
echo "[v2.3] ALL CHECKS PASSED!"
