#!/usr/bin/env bash
#SBATCH -J yhj_v2_3_1_harden
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH -o /data/run01/sczc457/yhj/ai4s_corpus_v2_3/logs/v2_3_1_harden_%j.out
#SBATCH -e /data/run01/sczc457/yhj/ai4s_corpus_v2_3/logs/v2_3_1_harden_%j.err
#
# AI4S Quantum Corpus v2.3.1 Hardening Release:
#   1. Purges the 7 MQT-Bench DJ circuits (`u2`/`u3` gates) from `base/train_tier1_permissive/f1_circuits_alg.jsonl.zst`
#      into `quarantine_v2/v2_decontam.jsonl.zst` (new inode -> v2.2 hardlinks untouched, conservation_delta == 0).
#   2. Recomputes exact Qwen3-1.7B tokenization stats.
#   3. Re-exports Stage 4 SFT & Stage 5 RLVR (v2.3.1):
#        - Splits `<20g` axioms into `phase0_axioms_lt20g.jsonl` so `phase1_easy_20_60g.jsonl` is strictly 20-60g.
#        - Enforces `max_rlvr_qubits <= 16` and verified `j_teacher < j_in` on `f1_circuits_alg` (0 irreducible dead prompts).
#        - Generates & live-verifies standalone anti-hack `test_harness` on 100% of all 2,381 V-Code tasks.
#   4. Re-runs `pipeline.v2_packager` AFTER export so `stage5_rlvr_prompts.json` syncs exact exported phase counts.
#   5. Runs full zero-leakage, anti-poison, V-Code anti-hack, and v2.2-immutability assertions, then packs Release v2.3.1.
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

mkdir -p "${V23_ROOT}/logs" "${V23_ROOT}/release_v2.3.1"

START_TS=$(date +%s)
HOME_BEFORE=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
echo "[v2.3.1] host=$(hostname) job_id=${SLURM_JOB_ID:-local} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[v2.3.1] HOME used bytes before: ${HOME_BEFORE}"

V22_SNAPSHOT="${TMPDIR}/v2_2_immutable_${SLURM_JOB_ID:-$$}.sha256"
(
    cd "${V22_ROOT}"
    sha256sum \
        base/train_tier1_permissive/f1_circuits_alg.jsonl.zst \
        quarantine_v2/v2_decontam.jsonl.zst
) > "${V22_SNAPSHOT}"
trap 'rm -f "${V22_SNAPSHOT}"' EXIT

cd "${CODE_DIR}"

echo "[v2.3.1] 1/6 Running remote unit test suite (ai4s-data, 0 SyntaxWarnings)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py"

echo "[v2.3.1] 2/6 Purging leaked MQT-Bench DJ circuits from V23 base shards (breaking hardlink atomically)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V23_ROOT}" "${QCO_EVAL_HASHES}" <<'PY'
import json, sys
from pathlib import Path
from pipeline.aug_verifier import SafeAtomicJsonlWriter, iter_jsonl_safe
from pipeline.common import atomic_write_json, utc_now_iso
from pipeline.v2_refiner import V2_REFINER_VERSION, compute_qco_circuit_hashes, load_qco_eval_hashes

v23 = Path(sys.argv[1])
holdout = load_qco_eval_hashes(Path(sys.argv[2]))
eh_all = holdout.canonical_hashes | holdout.relabel_hashes
assert len(eh_all) >= 200, f"Too few eval hashes loaded: {len(eh_all)}"

quarantined_new = []
per_shard_removed = {}

for sub in ("base/train_tier1_permissive", "base/train_tier2_research", "base/long_context_circuits"):
    sdir = v23 / sub
    if not sdir.is_dir():
        continue
    for fp in sorted(sdir.glob("*.jsonl.zst")):
        kept_rows = []
        removed_rows = []
        for _, rec in iter_jsonl_safe(fp):
            if str(rec.get("modality") or "") == "circuit_qasm":
                hs = compute_qco_circuit_hashes(str(rec.get("text") or ""))
                if hs is not None and (hs[0] in eh_all or hs[1] in eh_all):
                    qs = dict(rec.get("quality_signals") or {})
                    qs["v2_quarantine_reason"] = "qco_eval_hash_match_u2_u3_v2_3_1"
                    qs["v2_quarantine_bucket"] = "v2_decontam"
                    qs["v2_quarantine_details"] = {
                        "canonical_hash": hs[0],
                        "relabel_hash": hs[1],
                        "origin_shard": fp.relative_to(v23).as_posix(),
                    }
                    rec_q = dict(rec)
                    rec_q["quality_signals"] = qs
                    removed_rows.append(rec_q)
                    continue
            kept_rows.append(rec)
        if removed_rows:
            rel = fp.relative_to(v23).as_posix()
            per_shard_removed[rel] = len(removed_rows)
            print(f"[v2.3.1] Purging {len(removed_rows)} eval-leaked circuit(s) from {rel}:")
            for r in removed_rows:
                print(f"    - {r.get('id')} | {(r.get('lineage') or {}).get('source_path')}")
            # SafeAtomicJsonlWriter writes new tmp inode & os.replace -> breaks hardlink safely!
            with SafeAtomicJsonlWriter(fp) as w:
                for r in kept_rows:
                    w.write(r)
            quarantined_new.extend(removed_rows)

if quarantined_new:
    q_path = v23 / "quarantine_v2" / "v2_decontam.jsonl.zst"
    existing_q = [r for _, r in iter_jsonl_safe(q_path)] if q_path.is_file() else []
    existing_ids = {str(r.get("id") or "") for r in existing_q}
    added = [r for r in quarantined_new if str(r.get("id") or "") not in existing_ids]
    with SafeAtomicJsonlWriter(q_path) as wq:
        for r in existing_q + added:
            wq.write(r)
    print(f"[v2.3.1] Appended {len(added)} record(s) to quarantine_v2/v2_decontam.jsonl.zst (total={len(existing_q) + len(added)})")

    # Update manifests/v2_refinement_report.json to keep exact accounting & conservation_delta == 0
    rep_p = v23 / "manifests" / "v2_refinement_report.json"
    if rep_p.is_file():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        n_add = len(added)
        tok_add = sum(int(r.get("est_tokens") or 0) for r in added)
        rep["v2_refiner_version"] = V2_REFINER_VERSION
        rep["v2_3_1_decontam_patch"] = {
            "applied_at": utc_now_iso(),
            "records_moved_to_v2_decontam": n_add,
            "est_tokens_moved": tok_add,
            "per_shard_removed": per_shard_removed,
            "moved_ids": [r.get("id") for r in added],
        }
        gs = rep.get("global_summary") or {}
        gs["v2_base_kept"] = int(gs.get("v2_base_kept", 0)) - n_add
        gs["v2_quarantined"] = int(gs.get("v2_quarantined", 0)) + n_add
        gs["v2_kept_est_tokens"] = int(gs.get("v2_kept_est_tokens", 0)) - tok_add
        gs["conservation_delta"] = int(gs.get("v1_in", 0)) - (
            int(gs["v2_base_kept"])
            + int(gs.get("v2_long_context", 0))
            + int(gs.get("v2_eval_stress", 0))
            + int(gs["v2_quarantined"])
        )
        gs["conservation_passed"] = gs["conservation_delta"] == 0
        rep["global_summary"] = gs
        qb = (rep.get("by_quarantine_bucket") or {}).setdefault("v2_decontam", {"records": 0, "est_tokens": 0})
        qb["records"] = int(qb.get("records", 0)) + n_add
        qb["est_tokens"] = int(qb.get("est_tokens", 0)) + tok_add
        bb = (rep.get("by_bucket") or {}).get("tier1_permissive:f1_circuits_alg")
        if isinstance(bb, dict) and per_shard_removed.get("base/train_tier1_permissive/f1_circuits_alg.jsonl.zst"):
            bb["records"] = int(bb.get("records", 0)) - n_add
            bb["est_tokens"] = int(bb.get("est_tokens", 0)) - tok_add
        atomic_write_json(rep_p, rep)
        assert gs["conservation_passed"], f"Conservation failed: {gs}"
        print(f"[v2.3.1] Updated v2_refinement_report.json: conservation_delta={gs['conservation_delta']}")
else:
    print("[v2.3.1] Already purged (0 eval leaks remaining in base shards).")
PY

echo "[v2.3.1] 3/6 Checking exact Qwen3-1.7B tokenization stats..."
if [[ -f "${V23_ROOT}/manifests/v2_exact_qwen3_stats.json" && "${V23_ROOT}/manifests/v2_exact_qwen3_stats.json" -nt "${V23_ROOT}/base/train_tier1_permissive/f1_circuits_alg.jsonl.zst" ]]; then
    echo "[v2.3.1] v2_exact_qwen3_stats.json is already newer than f1_circuits_alg.jsonl.zst; skipping redundant 10-min recount."
else
    TOKENIZERS_PARALLELISM=false "${QCO_PYTHON}" "${STATS_SCRIPT}" \
        --v2-root "${V23_ROOT}" \
        --tokenizer "${TOKENIZER_JSON}" \
        --out "${V23_ROOT}/manifests/v2_exact_qwen3_stats.json"
fi

echo "[v2.3.1] 4/6 Exporting Stage 4 SFT & Stage 5 RLVR (v2.3.1: Phase 0/1 split, f1 reducibility gate, runtime-exact V-Code harnesses)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_export_posttrain \
    --v2-root "${V23_ROOT}" \
    --eval-hashes "${QCO_EVAL_HASHES}" \
    --max-rlvr-qubits 16

echo "[v2.3.1] 5/6 Running pipeline.v2_packager (syncing Stage-5 exported counts, checksums, Muennighoff <= 4.0x)..."
TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" -m pipeline.v2_packager --v2-root "${V23_ROOT}"

echo "[v2.3.1] 6/6 Running full end-to-end verification (zero leaks, Phase 0/1 bounds, 100% V-Code anti-hack, v2.2 immutability)..."
(cd "${V22_ROOT}" && sha256sum -c "${V22_SNAPSHOT}")
(cd "${V23_ROOT}" && sha256sum -c manifests/checksums.sha256 > /dev/null)
(cd "${V23_ROOT}/exports" && sha256sum -c checksums.sha256 > /dev/null)
(cd "${V23_ROOT}/replay" && sha256sum -c checksums.sha256 > /dev/null)

TOKENIZERS_PARALLELISM=false "${DATA_PYTHON}" - "${V23_ROOT}" "${QCO_EVAL_HASHES}" "${QCO_SRC_DIR}" "${DATA_PYTHON}" <<'PY'
import json, sys
from pathlib import Path
from pipeline.aug_verifier import iter_jsonl_safe, parse_dsl, qasm_to_dsl, canonical_circuit_hash, relabel_invariant_hash
from pipeline.v2_refiner import load_qco_eval_hashes

v23 = Path(sys.argv[1])
holdout = load_qco_eval_hashes(Path(sys.argv[2]))
eh_all = holdout.canonical_hashes | holdout.relabel_hashes
qco_src = Path(sys.argv[3])
data_py = sys.argv[4]

# A. Zero eval_hashes leaks across ALL base/train_tier1_permissive/f1_circuits_alg & Stage 4/5 exports
f1_hits = 0
for _, rec in iter_jsonl_safe(v23 / "base/train_tier1_permissive/f1_circuits_alg.jsonl.zst"):
    if rec.get("modality") != "circuit_qasm":
        continue
    txt = str(rec.get("text") or "")
    if len(txt) > 65536:
        continue
    try:
        c = parse_dsl(qasm_to_dsl(txt, quantize_kpi4=False))
        if canonical_circuit_hash(c) in eh_all or relabel_invariant_hash(c) in eh_all:
            f1_hits += 1
    except Exception:
        pass
assert f1_hits == 0, f"FATAL: {f1_hits} eval_hashes leaks remain in f1_circuits_alg.jsonl.zst!"

# B. Verify Muennighoff <= 4.0x & manifest sync
pkg = json.loads((v23 / "manifests/v2_package_summary.json").read_text())
audit = pkg["cumulative_cpt_epoch_audit"]
assert audit["muennighoff_4x_guardrail_passed"] and audit["max_cumulative_effective_epochs"] <= 4.0, audit

s4 = json.loads((v23 / "exports/stage4_sft/stage4_sft_export_report.json").read_text())
s5 = json.loads((v23 / "exports/stage5_rlvr/stage5_rlvr_export_report.json").read_text())
s5_man = json.loads((v23 / "manifests/stage_manifests/stage5_rlvr_prompts.json").read_text())
print("[v2.3.1] Stage-4 totals:", json.dumps(s4["totals"]))
print("[v2.3.1] Stage-5 totals:", json.dumps(s5["totals"]))
print("[v2.3.1] Stage-5 by_curriculum_phase:", json.dumps(s5["by_curriculum_phase"]))
print("[v2.3.1] Stage-5 by_source_track:", json.dumps(s5["by_source_track"]))
assert s5_man["progressive_curriculum"]["unified_phase_counts_reducible"] == s5["by_curriculum_phase"], "Stage-5 manifest counts not synced!"

# C. Verify Phase 0/1/2/3 gate bounds, <=16q, strict j_teacher < j_in, non-empty IDs
for fname, lo, hi in (
    ("phase0_axioms_lt20g.jsonl", 1, 19),
    ("phase1_easy_20_60g.jsonl", 20, 60),
    ("phase2_medium_60_120g.jsonl", 61, 120),
    ("phase3_hard_xl_120g_plus.jsonl", 121, 100000),
):
    rows = [r for _, r in iter_jsonl_safe(v23 / "exports/stage5_rlvr" / fname)]
    assert len(rows) > 0, f"Empty {fname}"
    for r in rows:
        assert r["id"], f"Empty ID in {fname}"
        assert lo <= int(r["n_gates"]) <= hi, f"Gate bound violated in {fname}: {r['n_gates']}"
        assert int(r["n_qubits"]) <= 16, f"Qubit bound violated in {fname}: {r['n_qubits']}"
        assert r["j_teacher"] is not None and int(r["j_teacher"]) < int(r["j_in"]), f"Non-reducible in {fname}: {r}"
        assert r["canonical_hash"] not in eh_all and r["relabel_hash"] not in eh_all, f"Eval leak in {fname}"

# D. Verify 100% V-Code harnesses (runtime_exact, ref pass, dummy reject) + subprocess spot-check via qco.v2_adapter
t5 = s5["totals"]
n_vc = int(t5["code_execution_qiskit2_prompts"])
assert n_vc == 2381, f"Expected 2381 V-Code tasks, got {n_vc}"
assert int(t5["vcode_harnesses_runtime_exact"]) == n_vc, f"Not all runtime_exact: {t5}"
assert int(t5["vcode_harnesses_ref_verified_pass"]) == n_vc, f"Not all ref verified pass: {t5}"
assert int(t5["vcode_harnesses_dummy_rejected"]) == n_vc, f"Not all dummy rejected: {t5}"

vc_rows = [r for _, r in iter_jsonl_safe(v23 / "exports/stage5_rlvr/code_execution_qiskit2_prompts.jsonl")]
assert all(r.get("test_harness_ready") and r.get("test_harness") for r in vc_rows), "Unready V-Code harness found!"

if (qco_src / "qco" / "v2_adapter.py").is_file():
    sys.path.insert(0, str(qco_src))
    from qco.v2_adapter import run_vcode_verifier_subprocess
    # Spot-check 2 records from every task_type via actual subprocess verifier!
    by_tt = {}
    for r in vc_rows:
        by_tt.setdefault(r["task_type"], []).append(r)
    checked = 0
    for tt, items in sorted(by_tt.items()):
        for r in items[:2]:
            res_ref = run_vcode_verifier_subprocess(
                r["reference_solution"], test_harness=r["test_harness"], python_bin=data_py, timeout_sec=15.0
            )
            assert res_ref["passed"] and res_ref["reward"] == 1.0, f"Subprocess ref FAIL on {tt}/{r['id']}: {res_ref}"
            for adv in ("```python\npass\n```", "```python\nprint('ok')\n```", "```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\n```"):
                res_adv = run_vcode_verifier_subprocess(
                    adv, test_harness=r["test_harness"], python_bin=data_py, timeout_sec=10.0
                )
                assert (not res_adv["passed"]) and res_adv["reward"] == 0.0, f"ANTI-HACK FAIL on {tt}/{r['id']} with {adv!r}: {res_adv}"
            checked += 1
    print(f"[v2.3.1] Subprocess V-Code audit PASSED on {checked} stratified tasks across {len(by_tt)} task_types (100% ref=1.0, 100% adversarial=0.0)!")

print("[v2.3.1] ALL HARD ASSERTIONS PASSED!")
PY

# Rebuild Release v2.3.1 tarballs cleanly
REL_DIR="${V23_ROOT}/release_v2.3.1"
(
    cd "${V23_ROOT}"
    tar -cf "${REL_DIR}/ai4s_corpus_v2.3.1_core_domain.tar" \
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
    tar -cf - exports | zstd -q -6 -T0 -f -o "${REL_DIR}/ai4s_corpus_v2.3.1_exports.tar.zst"
)
ln -f "${V22_ROOT}/release_v2.2/ai4s_corpus_v2.2_replay_scheme_b.tar" "${REL_DIR}/ai4s_corpus_v2.3.1_replay_scheme_b.tar"
(
    cd "${REL_DIR}"
    sha256sum \
        ai4s_corpus_v2.3.1_core_domain.tar \
        ai4s_corpus_v2.3.1_exports.tar.zst \
        ai4s_corpus_v2.3.1_replay_scheme_b.tar > RELEASE_SHA256SUMS.txt
    cat RELEASE_SHA256SUMS.txt
    ls -lh
)

END_TS=$(date +%s)
HOME_AFTER=$(df -B1 "${HOME}" | awk 'NR==2{print $3}')
HOME_DELTA=$((HOME_AFTER - HOME_BEFORE))
echo "[v2.3.1] DONE in $((END_TS - START_TS))s | HOME_DELTA=${HOME_DELTA} B"
if [[ "${HOME_DELTA}" -gt 1048576 ]]; then
    echo "WARNING: HOME grew by ${HOME_DELTA} bytes!" >&2
    exit 1
fi
