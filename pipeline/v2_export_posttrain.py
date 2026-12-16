"""V2.2 Pure-Research Post-Training Exporter: Ready-to-Train Stage 4 SFT & Stage 5 RLVR Datasets.

Streams verified V2 shards under `<v2-root>` and exports clean, zero-leakage, directly
loadable datasets for BOTH `qco-scaling-lab` (`train/sft.py`, `train/rlvr.py`) and standard
Qwen3 / TRL / LLaMA-Factory post-training pipelines:

1. Stage 4 SFT (`<v2-root>/exports/stage4_sft/`):
   - `stage4_sft_all_messages.jsonl.zst`:
       ALL `split_role == "train_sft"` records across Tracks 1–5 (incl. Track 5E/5F/5G
       pure-research unified Tier-1 + Tier-2 records by default, plus any curated Tier-2
       `train_sft` shards when `include_tier2=True`; excludes `train_pretrain` records and
       Track 6 LLM ablation), normalized into canonical `messages`, `prompt`, `completion`,
       `difficulty_phase`, and `is_irreducible_certificate` metadata.
   - `stage4_sft_qco_dsl_cot.jsonl`:
       Uncompressed JSONL directly loadable by `qco-scaling-lab/train/sft.py --mode cot`
       (verified compact Clifford+T/CZ DSL `input_dsl` + `target_dsl` + `<think>...</think>`
       `cot_completion`, preserving ~8% irreducible fixed-point certificates).
   - `stage4_sft_export_report.json`

2. Stage 5 RLVR (`<v2-root>/exports/stage5_rlvr/`):
   - `phase1_easy_20_60g.jsonl`       (`1 <= n_gates <= 60`, `max_response_tokens = 1024`)
   - `phase2_medium_60_120g.jsonl`    (`61 <= n_gates <= 120`, `max_response_tokens = 2048`)
   - `phase3_hard_xl_120g_plus.jsonl` (`n_gates >= 121`, `max_response_tokens = 4096`)
   - `rlvr_circuits_all_reducible.jsonl` (deduplicated union of all 3 phases)
   - `code_execution_qiskit2_prompts.jsonl` (Track 5 `V-Code` Qiskit 2.6.3 / PennyLane 0.45.1 sandbox RLVR, AST-verified)
   - `stage5_rlvr_export_report.json`

Hard Safety Invariants:
- NEVER touches `eval_isolated`, `eval_isolated_stress`, `quarantine_v2`, or Track 6 `synthetic_ablation`.
- Pure-research unified default (`include_tier2=True`, toggleable via `--tier1-only`) cleanly
  preserves Tier-2-sourced Track 5E/5F/5G SFT & V-Code records (`CC-BY-SA-4.0`, `arXiv-nonexclusive`).
- Excludes ALL irreducible fixed-point certificates (`is_irreducible_certificate == True` or
  `j_teacher >= j_in`) from Stage 5 RLVR circuit pools (matching `r_copy = 0.0` Fixed MaxRL).
- Validates every exported QCO DSL circuit with `parse_dsl` (`1 <= n_qubits <= 64`,
  `ALLOWED_GATES`) and verifies ZERO overlap against locked `eval_hashes.json` (canonical +
  relabel hashes), 47 Feynman OOD stems, and `qwalk` (`H01`).

CLI:
    python3 -m pipeline.v2_export_posttrain --v2-root <path> [--eval-hashes <json>] [--tier1-only]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .aug_verifier import (
    DSLConversionError,
    DSLParseError,
    QasmParseError,
    SafeAtomicJsonlWriter,
    canonical_circuit_hash,
    compute_dsl_metrics,
    iter_jsonl_safe,
    parse_dsl,
    qasm_to_dsl,
    relabel_invariant_hash,
)
from .common import (
    SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_text,
    classify_license_tier,
    find_record_files,
    sha256_file,
    utc_now_iso,
)
from .v2_packager import normalize_rlvr_phase
from .v2_refiner import FEYNMAN_OOD_EVAL_STEMS

EXPORTER_VERSION = "2.2.0"
MAX_QUBITS_QCO_DSL = 64

_RE_THINK_BLOCK = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_RE_EXACT_INST_RESP = re.compile(r"^#{2,3}\s*Instruction\s*\n+(.*?)\n+#{2,3}\s*Response\s*\n+(.*)", re.DOTALL)
_RE_INSTRUCTION_SPLIT = re.compile(
    r"^#{2,3}\s*(?:Instruction|Question|Prompt|Problem|Optimization Prompt|Task[^\n]*|Critique[^\n]*|Subcircuit Window Optimization[^\n]*|Compositional Window[^\n]*|Structural Perturbation[^\n]*)\s*\n+(.*?)\n+#{2,3}\s*(?:Response|Verified[^\n]*|Answer|Solution|Derivation|Analysis)\s*\n+(.*)",
    re.DOTALL,
)
_RE_PYTHON_FENCE = re.compile(
    r"```[ \t]*(?:python3?|py)(?:[ \t]+[^\n]*)?\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_RE_QWALK = re.compile(r"(?<![a-z0-9])qwalk(?![a-z0-9])", re.IGNORECASE)
_RE_PROPRIETARY_LIC = re.compile(r"(?:proprietary|all[_ -]rights[_ -]reserved)", re.IGNORECASE)

# Track 5 non-Qiskit-sandbox card/task types (Bloqade/Kirin source analysis, neutral-atom schedules,
# circuit structural equivalence reasoning, QCSE Q&A, arXiv derivations, bilingual cards).
# These belong in Stage 4 SFT (`stage4_sft_all_messages.jsonl.zst`), NOT Qiskit 2.6.3 sandbox RLVR.
_NON_QISKIT_CODE_EXEC_CARD_TYPES: frozenset[str] = frozenset(
    {
        "na_compiler_code_task",
        "na_code_to_spec",
        "na_shuttling_profile",
        "na_canonical_qa",
        "na_verified_cz_decomposition_schedule",
        "circuit_structural_equiv_reasoning",
        "qcse_scientific_qa",
        "arxiv_paper_derivation",
        "bilingual_concept_qa",
        "bilingual_concept_card",
        "bilingual_algebra_refutation",
        "bilingual_sdk_bridge",
        "domestic_sdk_bilingual_card",
    }
)


def _is_license_allowed(lic: str, *, include_tier2: bool) -> bool:
    """Gate record license by policy mode: unified Tier-1+Tier-2 (default) vs strict Tier-1 only."""
    if _RE_PROPRIETARY_LIC.search(lic or ""):
        return False
    tier = classify_license_tier(lic)
    if include_tier2:
        return tier in ("tier1_permissive", "tier2_research")
    return tier == "tier1_permissive"


def _check_python_fences_ast(markdown_text: str) -> Tuple[int, int]:
    """Return `(total_python_blocks, invalid_ast_blocks)` for fenced Python blocks in `markdown_text`."""
    blocks = _RE_PYTHON_FENCE.findall(markdown_text or "")
    invalid = 0
    for code in blocks:
        try:
            ast.parse(code)
        except SyntaxError:
            invalid += 1
    return len(blocks), invalid


_STRUCTURED_QASM_KEYS: Tuple[str, ...] = (
    "qasm_in",
    "qasm_out",
    "qasm3_in",
    "qasm3_out",
    "na_cz_qasm3",
    "openqasm3",
    "qasm2",
    "qasm3",
    "qasm",
)


def _has_leaked_structured_qasm(st: Dict[str, Any], eval_hashes: Set[str]) -> bool:
    """Defense-in-depth check: block any structured QASM field matching locked eval_hashes."""
    if not eval_hashes:
        return False
    for key in _STRUCTURED_QASM_KEYS:
        qasm_cand = st.get(key)
        if isinstance(qasm_cand, str) and 0 < len(qasm_cand) <= 32768:
            try:
                dsl_chk = qasm_to_dsl(qasm_cand, quantize_kpi4=False)
                parsed_chk = _try_parse_valid_qco_dsl(dsl_chk)
                if parsed_chk is not None and (
                    parsed_chk[2] in eval_hashes or parsed_chk[3] in eval_hashes
                ):
                    return True
            except (DSLConversionError, DSLParseError, QasmParseError, ValueError):
                continue
    return False


def _is_qiskit_sandbox_code_task(
    st: Dict[str, Any],
    ver: Dict[str, Any],
    asst_txt: str,
) -> Tuple[bool, bool]:
    """Return `(is_eligible_sandbox_code_task, failed_python_ast)` for Stage 5 V-Code RLVR export.

    Restricts `code_execution_qiskit2_prompts.jsonl` to genuine Qiskit 2.6.3 / PennyLane 0.45.1
    sandbox-executable tasks (`verification.oracle_tier == "V-Code"` when present), excluding
    Bloqade/Kirin compiler analysis (`na_compiler_code_task`), QCSE Q&A (`qcse_scientific_qa`),
    arXiv derivations, and any reference solution lacking AST-valid Python code blocks.
    """
    card_type = str(st.get("card_type") or "").strip().lower()
    task_type = str(st.get("task_type") or "").strip().lower()
    if card_type in _NON_QISKIT_CODE_EXEC_CARD_TYPES or task_type in _NON_QISKIT_CODE_EXEC_CARD_TYPES:
        return False, False

    oracle_tier = str(ver.get("oracle_tier") or "").strip()
    if oracle_tier and oracle_tier != "V-Code":
        return False, False

    n_py, n_bad = _check_python_fences_ast(asst_txt)
    if n_py == 0:
        return False, False
    if n_bad > 0:
        return False, True
    return True, False


def _load_eval_hash_set(eval_hashes_path: Optional[Path]) -> Tuple[Set[str], int, int]:
    """Load canonical + relabel hash sets from locked `eval_hashes.json`."""
    if eval_hashes_path is None or not eval_hashes_path.is_file():
        return set(), 0, 0
    data = json.loads(eval_hashes_path.read_text(encoding="utf-8"))
    canon: Set[str] = set()
    relabel: Set[str] = set()
    if isinstance(data, dict):
        for k in ("canonical_hashes", "canon_hashes", "hashes", "eval_hashes"):
            if isinstance(data.get(k), list):
                canon.update(str(x) for x in data[k])
        for k in ("relabel_hashes", "relabel_invariant_hashes"):
            if isinstance(data.get(k), list):
                relabel.update(str(x) for x in data[k])
        if not canon and not relabel:
            for v in data.values():
                if isinstance(v, list):
                    canon.update(str(x) for x in v)
    elif isinstance(data, list):
        canon.update(str(x) for x in data)
    return canon | relabel, len(canon), len(relabel)


def _extract_verification_dict(rec: Dict[str, Any]) -> Dict[str, Any]:
    qs = rec.get("quality_signals") if isinstance(rec.get("quality_signals"), dict) else {}
    if isinstance(qs.get("verification"), dict):
        return qs["verification"]
    if isinstance(rec.get("verification"), dict):
        return rec["verification"]
    return {}


def _is_irreducible_record(rec: Dict[str, Any], ver: Dict[str, Any], st: Dict[str, Any]) -> bool:
    if ver.get("is_irreducible_certificate") is True:
        return True
    if st.get("is_irreducible_certificate") is True:
        return True
    if str(st.get("record_kind") or "").lower() == "irreducible":
        return True
    if str(ver.get("winning_compiler") or "").lower() == "fixed_point":
        return True
    return False


def _has_forbidden_holdout_name(rec: Dict[str, Any]) -> bool:
    lin = rec.get("lineage") if isinstance(rec.get("lineage"), dict) else {}
    sp = str(lin.get("source_path") or "")
    rid = str(rec.get("record_id") or "")
    sid = str(rec.get("source_id") or "")
    combined = f"{sp} {rid} {sid}".lower()
    if _RE_QWALK.search(combined):
        return True
    stem = Path(sp).stem.lower()
    if stem in FEYNMAN_OOD_EVAL_STEMS:
        return True
    for fey in FEYNMAN_OOD_EVAL_STEMS:
        if fey and f"/{fey}." in combined:
            return True
    return False


def _extract_messages(rec: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Extract `(user_prompt, assistant_completion)` cleanly from structured.messages or markdown text."""
    st = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
    msgs = st.get("messages") if isinstance(st.get("messages"), list) else rec.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        user_txt = ""
        asst_txt = ""
        for m in msgs:
            if not isinstance(m, dict):
                continue
            r = str(m.get("role") or "").lower()
            c = str(m.get("content") or "").strip()
            if r == "user" and not user_txt:
                user_txt = c
            elif r == "assistant" and not asst_txt:
                asst_txt = c
        if user_txt and asst_txt:
            return user_txt, asst_txt

    # Explicit prompt/response fields inside structured
    p = st.get("prompt") or st.get("instruction") or st.get("question")
    a = st.get("response") or st.get("answer") or st.get("completion")
    if isinstance(p, str) and isinstance(a, str) and p.strip() and a.strip():
        return p.strip(), a.strip()

    # Fallback: parse canonical V2 markdown headings (`### Instruction ... ### Response ...`)
    text = str(rec.get("text") or "").strip()
    m = _RE_EXACT_INST_RESP.match(text) or _RE_INSTRUCTION_SPLIT.match(text)
    if m:
        u_txt = m.group(1).strip()
        a_txt = m.group(2).strip()
        if u_txt and a_txt:
            return u_txt, a_txt
    return None


def _try_parse_valid_qco_dsl(raw_dsl: Optional[str]) -> Optional[Tuple[str, Dict[str, int], str, str]]:
    """Validate compact QCO Clifford+T/CZ DSL (`1 <= n_qubits <= 64`, `ALLOWED_GATES`)."""
    if not isinstance(raw_dsl, str) or not raw_dsl.strip():
        return None
    try:
        circ = parse_dsl(raw_dsl.strip())
    except (DSLParseError, ValueError):
        return None
    if circ.n_qubits < 1 or circ.n_qubits > MAX_QUBITS_QCO_DSL or len(circ.gates) == 0:
        return None
    norm_dsl = circ.to_dsl(qubit_prefix=True)
    metrics = compute_dsl_metrics(circ)
    c_hash = canonical_circuit_hash(circ)
    r_hash = relabel_invariant_hash(circ)
    return norm_dsl, metrics, c_hash, r_hash


def _extract_dsl_pair_for_qco_sft(
    track_name: str,
    rec: Dict[str, Any],
    st: Dict[str, Any],
    asst_text: str,
) -> Optional[Tuple[str, str, str]]:
    """Extract `(input_dsl, target_dsl, cot_trace)` ONLY for genuine QCO DSL optimization records."""
    if track_name == "track3_causal_cot":
        in_raw = st.get("dsl_in")
        out_raw = st.get("dsl_out")
    elif track_name == "track4_windowed_perturb":
        rk = str(st.get("record_kind") or "")
        if rk == "window_slice":
            in_raw = st.get("window_before")
            out_raw = st.get("window_after")
        elif rk == "window_patch":
            in_raw = st.get("circuit_in")
            out_raw = st.get("patched_circuit")
        else:
            in_raw = st.get("circuit_in")
            out_raw = st.get("circuit_out")
    elif track_name == "track2_algebra" and st.get("subkind") == "2A_axiom":
        in_raw = st.get("dsl_in")
        out_raw = st.get("dsl_out")
    else:
        return None

    in_parsed = _try_parse_valid_qco_dsl(in_raw)
    out_parsed = _try_parse_valid_qco_dsl(out_raw)
    if in_parsed is None or out_parsed is None:
        return None

    m_think = _RE_THINK_BLOCK.search(asst_text)
    if m_think:
        trace = m_think.group(1).strip()
    else:
        # Concise algebraic rule explanation before `<circuit>` for Track 2A
        pre = asst_text.split("<circuit>", 1)[0].strip()
        trace = pre if pre else "Apply exact unitary-preserving Clifford+T/CZ algebraic simplification."
    return in_parsed[0], out_parsed[0], trace


def _discover_track_shards(v2_root: Path, *, include_tier2: bool = True) -> Dict[str, List[Path]]:
    """Locate V2 base `f1_circuits_alg`, optional curated Tier-2 SFT shards, and synthetic Track 1–5 shards (NEVER eval/quarantine/T6)."""
    found: Dict[str, List[Path]] = {
        "f1_circuits_alg": [],
        "base_tier2_sft": [],
        "track1_rosetta": [],
        "track2_algebra": [],
        "track3_causal_cot": [],
        "track4_windowed_perturb": [],
        "track5_crossmodal_zh": [],
    }
    alg_p = v2_root / "base" / "train_tier1_permissive" / "f1_circuits_alg.jsonl.zst"
    if alg_p.is_file():
        found["f1_circuits_alg"].append(alg_p)
    else:
        base_t1 = v2_root / "base" / "train_tier1_permissive"
        if base_t1.is_dir():
            for fp in find_record_files(base_t1):
                if "f1_circuits_alg" in fp.name.lower():
                    found["f1_circuits_alg"].append(fp)

    if include_tier2:
        base_t2 = v2_root / "base" / "train_tier2_research"
        if base_t2.is_dir():
            for fp in find_record_files(base_t2):
                # Curated Tier-2 shards scanned for explicit `split_role == "train_sft"` only
                found["base_tier2_sft"].append(fp)

    syn_dir = v2_root / "synthetic"
    if syn_dir.is_dir():
        for fp in find_record_files(syn_dir):
            low = fp.relative_to(v2_root).as_posix().lower()
            if re.search(r"track[_-]?1\b|rosetta", low):
                found["track1_rosetta"].append(fp)
            elif re.search(r"track[_-]?2\b|algebra|axiom", low):
                found["track2_algebra"].append(fp)
            elif re.search(r"track[_-]?3\b|causal|rewrite|cot", low):
                found["track3_causal_cot"].append(fp)
            elif re.search(r"track[_-]?4\b|window|slic|perturb", low):
                found["track4_windowed_perturb"].append(fp)
            elif re.search(r"track[_-]?5\b|crossmodal|migration|knowledge", low):
                found["track5_crossmodal_zh"].append(fp)
    return found


def export_v2_posttrain(
    v2_root: Path,
    *,
    eval_hashes_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    include_tier2: bool = True,
) -> Dict[str, Any]:
    """Export ready-to-train Stage 4 SFT & Stage 5 RLVR datasets with zero-leakage verification."""
    v2_root = Path(v2_root)
    if not v2_root.is_dir():
        raise FileNotFoundError(f"V2 root directory does not exist: {v2_root}")

    exports_root = Path(output_dir) if output_dir is not None else (v2_root / "exports")
    sft_dir = exports_root / "stage4_sft"
    rlvr_dir = exports_root / "stage5_rlvr"
    sft_dir.mkdir(parents=True, exist_ok=True)
    rlvr_dir.mkdir(parents=True, exist_ok=True)

    eval_hashes, n_canon_hashes, n_relabel_hashes = _load_eval_hash_set(eval_hashes_path)
    shards = _discover_track_shards(v2_root, include_tier2=include_tier2)

    # ------------------------------------------------------------------
    # 1. Stage 4 SFT Export (`split_role == "train_sft"` ONLY across Tracks 1–5 + optional Tier-2 SFT)
    # ------------------------------------------------------------------
    sft_all_path = sft_dir / "stage4_sft_all_messages.jsonl.zst"
    sft_qco_path = sft_dir / "stage4_sft_qco_dsl_cot.jsonl"

    sft_by_track: Counter[str] = Counter()
    sft_qco_by_track: Counter[str] = Counter()
    sft_by_phase: Counter[str] = Counter()
    sft_qco_by_phase: Counter[str] = Counter()
    sft_by_license_tier: Counter[str] = Counter()
    sft_track5_by_subtrack: Counter[str] = Counter()
    sft_irred_all = 0
    sft_irred_qco = 0
    sft_skipped_non_sft = 0
    sft_skipped_license = 0
    sft_skipped_malformed = 0
    sft_leaks_blocked = 0
    sft_cjk_records = 0

    sft_track_order: Tuple[str, ...] = (
        "track1_rosetta",
        "track2_algebra",
        "track3_causal_cot",
        "track4_windowed_perturb",
        "track5_crossmodal_zh",
    ) + (("base_tier2_sft",) if include_tier2 else ())

    with (
        SafeAtomicJsonlWriter(sft_all_path) as w_sft_all,
        SafeAtomicJsonlWriter(sft_qco_path) as w_sft_qco,
    ):
        for track_name in sft_track_order:
            for fp in shards[track_name]:
                for _, rec in iter_jsonl_safe(fp):
                    if str(rec.get("split_role") or "") != "train_sft":
                        sft_skipped_non_sft += 1
                        continue
                    lic = str(rec.get("license") or "UNKNOWN")
                    if not _is_license_allowed(lic, include_tier2=include_tier2):
                        sft_skipped_license += 1
                        continue
                    if _has_forbidden_holdout_name(rec):
                        sft_leaks_blocked += 1
                        continue

                    pair = _extract_messages(rec)
                    if pair is None:
                        sft_skipped_malformed += 1
                        continue
                    user_txt, asst_txt = pair
                    st = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
                    ver = _extract_verification_dict(rec)
                    is_irred = _is_irreducible_record(rec, ver, st)

                    # Extra defense-in-depth eval-hash firewall for QASM-bearing Track 5 records
                    if track_name == "track5_crossmodal_zh" and _has_leaked_structured_qasm(st, eval_hashes):
                        sft_leaks_blocked += 1
                        continue

                    mb = ver.get("metrics_before") if isinstance(ver.get("metrics_before"), dict) else {}
                    n_gates_in = mb.get("n_total") if isinstance(mb.get("n_total"), int) else None
                    phase = normalize_rlvr_phase(st.get("difficulty_bucket"), n_gates=n_gates_in) or "general_quantum_sft"

                    # Check QCO DSL compatibility & eval-hash zero-leakage
                    qco_tuple = _extract_dsl_pair_for_qco_sft(track_name, rec, st, asst_txt)
                    qco_meta: Dict[str, Any] = {}
                    if qco_tuple is not None:
                        in_dsl, out_dsl, trace_txt = qco_tuple
                        parsed_in = _try_parse_valid_qco_dsl(in_dsl)
                        parsed_out = _try_parse_valid_qco_dsl(out_dsl)
                        if parsed_in is not None and parsed_out is not None:
                            norm_in, m_in, c_hash, r_hash = parsed_in
                            norm_out, m_out, _, _ = parsed_out
                            if eval_hashes and (c_hash in eval_hashes or r_hash in eval_hashes):
                                sft_leaks_blocked += 1
                                continue
                            qco_phase = normalize_rlvr_phase(st.get("difficulty_bucket"), n_gates=m_in["n_total"]) or "phase1_easy_20_60g"
                            cot_comp = f"<think>\n{trace_txt}\n</think>\n<circuit>\n{norm_out}\n</circuit>"
                            qco_row = {
                                "id": rec.get("record_id"),
                                "source_track": track_name,
                                "source_id": rec.get("source_id"),
                                "license": lic,
                                "input_dsl": norm_in,
                                "target_dsl": norm_out,
                                "cot_trace": trace_txt,
                                "cot_completion": cot_comp,
                                "prompt": user_txt,
                                "completion": cot_comp,
                                "j_in": int(m_in["J"]),
                                "j_teacher": int(m_out["J"]),
                                "n_qubits": int(m_in["n_qubits"]),
                                "n_gates": int(m_in["n_total"]),
                                "is_irreducible_certificate": is_irred,
                                "difficulty_phase": qco_phase,
                                "canonical_hash": c_hash,
                                "relabel_hash": r_hash,
                            }
                            w_sft_qco.write(qco_row)
                            sft_qco_by_track[track_name] += 1
                            sft_qco_by_phase[qco_phase] += 1
                            if is_irred:
                                sft_irred_qco += 1
                            qco_meta = {"canonical_hash": c_hash, "relabel_hash": r_hash}

                    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", user_txt + asst_txt))
                    if has_cjk:
                        sft_cjk_records += 1

                    lic_tier = classify_license_tier(lic)
                    msg_row = {
                        "id": rec.get("record_id"),
                        "source_track": track_name,
                        "source_id": rec.get("source_id"),
                        "license": lic,
                        "license_tier": lic_tier,
                        "language": rec.get("language"),
                        "subdomain": rec.get("subdomain"),
                        "difficulty_phase": phase,
                        "is_irreducible_certificate": is_irred,
                        "messages": [
                            {"role": "user", "content": user_txt},
                            {"role": "assistant", "content": asst_txt},
                        ],
                        "prompt": user_txt,
                        "completion": asst_txt,
                        "verification": ver,
                        **qco_meta,
                    }
                    if track_name == "track5_crossmodal_zh":
                        sub_tag = str(
                            ver.get("subtrack")
                            or st.get("subtrack")
                            or st.get("card_type")
                            or st.get("task_type")
                            or "unknown"
                        )
                        sft_track5_by_subtrack[sub_tag] += 1
                    w_sft_all.write(msg_row)
                    sft_by_track[track_name] += 1
                    sft_by_phase[phase] += 1
                    sft_by_license_tier[lic_tier] += 1
                    if is_irred:
                        sft_irred_all += 1

    # ------------------------------------------------------------------
    # 2. Stage 5 RLVR Export (Deduplicated Reducible 3-Phase Circuits + Qiskit 2.6.3 V-Code)
    # ------------------------------------------------------------------
    # Track deduplicated reducible circuits by canonical_hash -> best prompt record (lowest j_teacher)
    circuit_pool: Dict[str, Dict[str, Any]] = {}
    seen_relabel_keys: Dict[Tuple[str, int], str] = {}
    rlvr_excluded_irred = 0
    rlvr_excluded_non_improving = 0
    rlvr_excluded_unparseable = 0
    rlvr_excluded_leaks = 0
    rlvr_excluded_invalid_python = 0
    rlvr_dedup_collapsed = 0

    def _register_rlvr_circuit(
        *,
        raw_dsl: str,
        source_track: str,
        source_id: str,
        record_id: str,
        license_name: str,
        j_teacher: Optional[int],
        raw_difficulty: Optional[str],
        require_strict_j_teacher: bool = False,
    ) -> None:
        nonlocal rlvr_excluded_non_improving, rlvr_excluded_unparseable, rlvr_excluded_leaks, rlvr_dedup_collapsed
        parsed = _try_parse_valid_qco_dsl(raw_dsl)
        if parsed is None:
            rlvr_excluded_unparseable += 1
            return
        norm_dsl, m_in, c_hash, r_hash = parsed
        if eval_hashes and (c_hash in eval_hashes or r_hash in eval_hashes):
            rlvr_excluded_leaks += 1
            return

        j_in = int(m_in["J"])
        if require_strict_j_teacher and j_teacher is None:
            rlvr_excluded_non_improving += 1
            return
        if j_teacher is not None and j_teacher >= j_in:
            rlvr_excluded_non_improving += 1
            return

        phase = normalize_rlvr_phase(raw_difficulty, n_gates=m_in["n_total"]) or "phase1_easy_20_60g"
        cand = {
            "id": record_id,
            "source_track": source_track,
            "source_id": source_id,
            "license": license_name,
            "category": f"{source_track}_{phase}",
            "input_dsl": norm_dsl,
            "j_in": j_in,
            "j_teacher": j_teacher,
            "n_qubits": int(m_in["n_qubits"]),
            "n_gates": int(m_in["n_total"]),
            "n_2q": int(m_in["n_2q"]),
            "n_t": int(m_in["n_t"]),
            "difficulty_phase": phase,
            "canonical_hash": c_hash,
            "relabel_hash": r_hash,
        }

        # Dedup by exact canonical hash OR relabel-invariant hash at same gate count
        existing_key = c_hash if c_hash in circuit_pool else seen_relabel_keys.get((r_hash, m_in["n_total"]))
        if existing_key is not None and existing_key in circuit_pool:
            rlvr_dedup_collapsed += 1
            prev = circuit_pool[existing_key]
            prev_jt = prev.get("j_teacher")
            if j_teacher is not None and (prev_jt is None or j_teacher < prev_jt):
                circuit_pool[existing_key] = cand
            return

        circuit_pool[c_hash] = cand
        seen_relabel_keys[(r_hash, m_in["n_total"])] = c_hash

    # 2A. Scan Tracks 4, 3, 2 (priority order so best teacher bounds win on dedup)
    for track_name in ("track4_windowed_perturb", "track3_causal_cot", "track2_algebra"):
        for fp in shards[track_name]:
            for _, rec in iter_jsonl_safe(fp):
                lic = str(rec.get("license") or "UNKNOWN")
                if not _is_license_allowed(lic, include_tier2=include_tier2):
                    continue
                if _has_forbidden_holdout_name(rec):
                    rlvr_excluded_leaks += 1
                    continue
                st = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
                if _has_leaked_structured_qasm(st, eval_hashes):
                    rlvr_excluded_leaks += 1
                    continue
                ver = _extract_verification_dict(rec)
                if _is_irreducible_record(rec, ver, st):
                    rlvr_excluded_irred += 1
                    continue

                ma = ver.get("metrics_after") if isinstance(ver.get("metrics_after"), dict) else {}
                j_after = int(ma["J"]) if isinstance(ma.get("J"), int) else None

                raw_in: Optional[str] = None
                raw_out: Optional[str] = None
                if track_name == "track4_windowed_perturb":
                    rk = str(st.get("record_kind") or "")
                    if rk == "window_slice":
                        raw_in = st.get("window_before")
                        raw_out = st.get("window_after")
                    elif rk == "window_patch":
                        raw_in = st.get("circuit_in")
                        raw_out = st.get("patched_circuit")
                    else:
                        raw_in = st.get("circuit_in")
                        raw_out = st.get("circuit_out")
                elif track_name == "track3_causal_cot":
                    raw_in = st.get("dsl_in")
                    raw_out = st.get("dsl_out")
                elif track_name == "track2_algebra":
                    if st.get("subkind") == "2A_axiom":
                        raw_in = st.get("dsl_in")
                        raw_out = st.get("dsl_out")
                    else:
                        continue

                if not raw_in:
                    continue
                if j_after is None and isinstance(raw_out, str) and raw_out.strip():
                    parsed_out = _try_parse_valid_qco_dsl(raw_out)
                    if parsed_out is not None:
                        j_after = int(parsed_out[1]["J"])
                _register_rlvr_circuit(
                    raw_dsl=raw_in,
                    source_track=track_name,
                    source_id=str(rec.get("source_id") or track_name),
                    record_id=str(rec.get("record_id") or ""),
                    license_name=lic,
                    j_teacher=j_after,
                    raw_difficulty=st.get("difficulty_bucket"),
                    require_strict_j_teacher=True,
                )

    # 2B. Scan Tier-1 `f1_circuits_alg` for lossless Clifford+T/CZ algorithmic circuits
    for fp in shards["f1_circuits_alg"]:
        for _, rec in iter_jsonl_safe(fp):
            if str(rec.get("modality") or "") != "circuit_qasm":
                continue
            lic = str(rec.get("license") or "UNKNOWN")
            if not _is_license_allowed(lic, include_tier2=include_tier2):
                continue
            if _has_forbidden_holdout_name(rec):
                rlvr_excluded_leaks += 1
                continue
            text = str(rec.get("text") or "")
            if len(text) > 65536:
                continue
            try:
                dsl_str = qasm_to_dsl(text, quantize_kpi4=False)
                circ = parse_dsl(dsl_str)
            except (DSLConversionError, DSLParseError, QasmParseError, ValueError):
                continue
            if circ.n_qubits < 2 or circ.n_qubits > MAX_QUBITS_QCO_DSL or len(circ.gates) < 4:
                continue
            _register_rlvr_circuit(
                raw_dsl=dsl_str,
                source_track="f1_circuits_alg",
                source_id=str(rec.get("source_id") or "f1_circuits_alg"),
                record_id=str(rec.get("record_id") or ""),
                license_name=lic,
                j_teacher=None,  # Unbounded teacher: verifier scores strict ΔJ > 0 online
                raw_difficulty=None,
                require_strict_j_teacher=False,
            )

    # Sort deterministically by `(n_gates, n_qubits, canonical_hash)` and split into 3 curriculum phases
    sorted_circuits = sorted(
        circuit_pool.values(),
        key=lambda r: (int(r["n_gates"]), int(r["n_qubits"]), str(r["canonical_hash"])),
    )

    p1_path = rlvr_dir / "phase1_easy_20_60g.jsonl"
    p2_path = rlvr_dir / "phase2_medium_60_120g.jsonl"
    p3_path = rlvr_dir / "phase3_hard_xl_120g_plus.jsonl"
    all_rlvr_path = rlvr_dir / "rlvr_circuits_all_reducible.jsonl"
    code_rlvr_path = rlvr_dir / "code_execution_qiskit2_prompts.jsonl"

    rlvr_by_phase: Counter[str] = Counter()
    rlvr_by_track: Counter[str] = Counter()

    with (
        SafeAtomicJsonlWriter(p1_path) as w_p1,
        SafeAtomicJsonlWriter(p2_path) as w_p2,
        SafeAtomicJsonlWriter(p3_path) as w_p3,
        SafeAtomicJsonlWriter(all_rlvr_path) as w_all,
    ):
        for row in sorted_circuits:
            ph = row["difficulty_phase"]
            w_all.write(row)
            rlvr_by_phase[ph] += 1
            rlvr_by_track[row["source_track"]] += 1
            if ph == "phase1_easy_20_60g":
                w_p1.write(row)
            elif ph == "phase2_medium_60_120g":
                w_p2.write(row)
            else:
                w_p3.write(row)

    # 2C. Extract Track 5 executable Qiskit 2.6.3 / PennyLane 0.45.1 V-Code sandbox RLVR prompts
    code_rlvr_count = 0
    with SafeAtomicJsonlWriter(code_rlvr_path) as w_code:
        for fp in shards["track5_crossmodal_zh"]:
            for _, rec in iter_jsonl_safe(fp):
                if str(rec.get("split_role") or "") != "train_sft":
                    continue
                lic = str(rec.get("license") or "UNKNOWN")
                if not _is_license_allowed(lic, include_tier2=include_tier2):
                    continue
                if _has_forbidden_holdout_name(rec):
                    rlvr_excluded_leaks += 1
                    continue
                pair = _extract_messages(rec)
                if pair is None:
                    continue
                user_txt, asst_txt = pair
                st = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
                if _has_leaked_structured_qasm(st, eval_hashes):
                    rlvr_excluded_leaks += 1
                    continue
                ver = _extract_verification_dict(rec)
                is_code_ok, bad_ast = _is_qiskit_sandbox_code_task(st, ver, asst_txt)
                if bad_ast:
                    rlvr_excluded_invalid_python += 1
                if not is_code_ok:
                    continue
                w_code.write(
                    {
                        "id": rec.get("record_id"),
                        "source_track": "track5_crossmodal_zh",
                        "source_id": rec.get("source_id"),
                        "license": lic,
                        "license_tier": classify_license_tier(lic),
                        "subtrack": ver.get("subtrack") or st.get("subtrack"),
                        "language": rec.get("language"),
                        "task_type": st.get("task_type") or st.get("card_type") or "quantum_code_execution",
                        "prompt": user_txt,
                        "reference_solution": asst_txt,
                        "verifier_tier": "V-Code_qiskit_2.6.3_sandbox",
                        "verification": ver,
                    }
                )
                code_rlvr_count += 1

    # ------------------------------------------------------------------
    # 3. Reports & Export Checksums
    # ------------------------------------------------------------------
    exported_files = [
        sft_all_path,
        sft_qco_path,
        p1_path,
        p2_path,
        p3_path,
        all_rlvr_path,
        code_rlvr_path,
    ]
    checksums = {p.relative_to(exports_root).as_posix(): sha256_file(p) for p in exported_files}
    atomic_write_text(
        exports_root / "checksums.sha256",
        "\n".join(f"{digest}  {relp}" for relp, digest in sorted(checksums.items())) + "\n",
    )

    sft_total = sum(sft_by_track.values())
    sft_qco_total = sum(sft_qco_by_track.values())
    policy_mode = "pure_research_unified" if include_tier2 else "tier1_permissive_only"
    sft_report: Dict[str, Any] = {
        "report_type": "ai4s_v2_stage4_sft_export",
        "exporter_version": EXPORTER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "policy_mode": policy_mode,
        "include_tier2": include_tier2,
        "eval_hashes_loaded": {"canonical": n_canon_hashes, "relabel": n_relabel_hashes},
        "totals": {
            "all_messages_records": sft_total,
            "qco_dsl_cot_records": sft_qco_total,
            "all_messages_irreducible_certificates": sft_irred_all,
            "qco_dsl_cot_irreducible_certificates": sft_irred_qco,
            "qco_dsl_cot_irreducible_pct": round((sft_irred_qco / sft_qco_total * 100.0) if sft_qco_total else 0.0, 2),
            "cjk_records": sft_cjk_records,
            "skipped_train_pretrain_records": sft_skipped_non_sft,
            "skipped_license_tier_records": sft_skipped_license,
            "skipped_malformed_records": sft_skipped_malformed,
            "leaks_blocked": sft_leaks_blocked,
        },
        "by_license_tier": dict(sorted(sft_by_license_tier.items())),
        "by_track_all_messages": dict(sorted(sft_by_track.items())),
        "by_track_qco_dsl_cot": dict(sorted(sft_qco_by_track.items())),
        "by_track5_subtrack": dict(sorted(sft_track5_by_subtrack.items())),
        "by_phase_all_messages": dict(sorted(sft_by_phase.items())),
        "by_phase_qco_dsl_cot": dict(sorted(sft_qco_by_phase.items())),
        "files": {
            "stage4_sft_all_messages": {
                "path": sft_all_path.relative_to(v2_root).as_posix() if sft_all_path.is_relative_to(v2_root) else str(sft_all_path),
                "bytes": sft_all_path.stat().st_size,
                "sha256": checksums[sft_all_path.relative_to(exports_root).as_posix()],
            },
            "stage4_sft_qco_dsl_cot": {
                "path": sft_qco_path.relative_to(v2_root).as_posix() if sft_qco_path.is_relative_to(v2_root) else str(sft_qco_path),
                "bytes": sft_qco_path.stat().st_size,
                "sha256": checksums[sft_qco_path.relative_to(exports_root).as_posix()],
            },
        },
    }
    atomic_write_json(sft_dir / "stage4_sft_export_report.json", sft_report)

    rlvr_report: Dict[str, Any] = {
        "report_type": "ai4s_v2_stage5_rlvr_export",
        "exporter_version": EXPORTER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "policy_mode": policy_mode,
        "include_tier2": include_tier2,
        "eval_hashes_loaded": {"canonical": n_canon_hashes, "relabel": n_relabel_hashes},
        "totals": {
            "reducible_circuit_prompts_total": len(sorted_circuits),
            "code_execution_qiskit2_prompts": code_rlvr_count,
            "excluded_irreducible_fixed_points": rlvr_excluded_irred,
            "excluded_non_improving_teacher": rlvr_excluded_non_improving,
            "excluded_unparseable_or_over_64q": rlvr_excluded_unparseable,
            "excluded_invalid_python_code_prompts": rlvr_excluded_invalid_python,
            "excluded_leaks": rlvr_excluded_leaks,
            "dedup_collapsed": rlvr_dedup_collapsed,
        },
        "by_curriculum_phase": dict(sorted(rlvr_by_phase.items())),
        "by_source_track": dict(sorted(rlvr_by_track.items())),
        "files": {
            p.stem: {
                "path": p.relative_to(v2_root).as_posix() if p.is_relative_to(v2_root) else str(p),
                "bytes": p.stat().st_size,
                "sha256": checksums[p.relative_to(exports_root).as_posix()],
            }
            for p in (p1_path, p2_path, p3_path, all_rlvr_path, code_rlvr_path)
        },
    }
    atomic_write_json(rlvr_dir / "stage5_rlvr_export_report.json", rlvr_report)

    return {"stage4_sft": sft_report, "stage5_rlvr": rlvr_report}


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export ready-to-train Stage 4 SFT & Stage 5 RLVR datasets from V2 corpus."
    )
    p.add_argument("--v2-root", type=Path, required=True, help="Root directory of V2 corpus.")
    p.add_argument(
        "--eval-hashes",
        type=Path,
        default=None,
        help="Optional path to locked V1 `eval_hashes.json` for runtime zero-leakage verification.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (default: `<v2-root>/exports`).",
    )
    tier_group = p.add_mutually_exclusive_group()
    tier_group.add_argument(
        "--tier1-only",
        action="store_true",
        help="Restrict exported SFT/RLVR records to Tier-1 permissive licenses only (default: Pure-Research Unified Tier-1+2).",
    )
    tier_group.add_argument(
        "--include-tier2",
        action="store_true",
        help="Explicitly enable unified Tier-1+Tier-2 pure-research mode (now enabled by default unless --tier1-only is set).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    res = export_v2_posttrain(
        args.v2_root,
        eval_hashes_path=args.eval_hashes,
        output_dir=args.output_dir,
        include_tier2=not args.tier1_only,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
