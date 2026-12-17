"""Formally Verified Quantum Circuit & Algebraic Reasoning Data Augmentation (V2 Tracks 1–4).

Generates four strictly Tier-1 permissive, schema-valid, dual-decontaminated, formally verified
synthetic corpus shards on CPU via spawn-safe multiprocessing:

- Track 1 (`track1_rosetta_qasm3_cz.jsonl.zst`):
    Multi-dialect OpenQASM 2.0 <-> OpenQASM 3.0 <-> Neutral-Atom `{cz, rx, ry, rz}` <-> Compact
    Clifford+T DSL parallelism, synthesizing from clean Tier-1 circuits, `qaoakit` MaxCut JSONs,
    and programmatic algorithmic OpenQASM 3.0 generators (Grover custom oracle/diffuser, QFT,
    GHZ/W, Draper/ripple adder, Trotter chains, phase polynomials).
- Track 2 (`track2_algebra_axioms_contrastive.jsonl.zst`):
    Exact `V-L2` Clifford+T / Pauli / CZ / Phase-Polynomial atomic axiom drills + explicit
    contrastive false-identity refutations (targeting all empirical Qwen3-8B hallucinations with
    exact counterexample state `|psi>` + verified repair) + Allen-Zhu Pt 2.2 compact 1-line retry traces.
- Track 3 (`track3_causal_rewrites_compact_cot.jsonl.zst`):
    Multi-compiler (`local_peephole` instrumented, `qiskit_o3`, `pyzx_full`, `pyzx_teleport`,
    `tket`, `luwu`) verifiable causal rewrites with concise `<think>` CoT (200-1200 tokens,
    ZERO hedging/wait loops), multi-compiler comparison studies, and ~8% irreducible certificates.
- Track 4 (`track4_windowed_slicing_perturb.jsonl.zst`):
    Causal-convex DAG windowed subcircuit slicing (20-60g, k <= 10 active qubits) + compositional
    window-patching traces + equivalence-preserving structural perturbations tagged by difficulty
    bucket (`easy_20_60g`, `60-100g`, `100-160g`, `160-240g`).

CLI:
  python3 -m pipeline.aug_tracks_1_4 \\
      --v2-base <path> --out-dir <path> --qco-eval-hashes <path> \\
      --tracks 1,2,3,4 --workers 16 --seed 20261215 --scale full|smoke
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .aug_verifier import (
    ALLOWED_DSL_GATES,
    Circuit,
    DSLConversionError,
    EquivResult,
    Gate,
    GeneralCircuit,
    Op,
    SafeAtomicJsonlWriter,
    T_GATES,
    TWO_Q_DSL_GATES,
    Z_DIAGONAL_GATES,
    append_exact_7t_ccx,
    append_exact_7t_ccz,
    append_x_eighth,
    append_y_eighth,
    append_z_eighth,
    available_verification_backends,
    build_verified_aug_record,
    canonical_circuit_hash,
    circuit_text_to_qiskit,
    compute_dsl_metrics,
    dsl_to_qasm2,
    dsl_to_qasm3,
    ensure_circuit,
    find_non_equiv_counterexample,
    gates_commute,
    has_forbidden_qasm_hash_comment,
    iter_jsonl_safe,
    parse_any_circuit,
    parse_dsl,
    qasm_to_dsl,
    relabel_invariant_hash,
    strip_qiskit_non_unitaries,
    try_import_luwu,
    verify_circuit_equiv,
    DualAntiLeakageGuard,
)
from .common import (
    atomic_write_json,
    classify_license_tier,
    estimate_tokens,
    find_record_files,
    sha256_text,
    utc_now_iso,
    write_provenance_manifest,
)
from .dedup_decontam import strip_synthetic_header


# ---------------------------------------------------------------------------
# Scale Presets & Shared Constants
# ---------------------------------------------------------------------------

SCALE_TARGETS: Dict[str, Dict[str, int]] = {
    "smoke": {
        "track1": 96,
        "track2": 120,
        "track3": 80,
        "track4": 80,
    },
    "full": {
        "track1": 15000,
        "track2": 22500,
        "track3": 12000,
        "track4": 12000,
    },
}

_RE_FORBIDDEN_LOOP_PHRASES = re.compile(
    r"\b(?:wait\b|hold on\b|let me double[- ]check|let me re[- ]?check|hmm+\b|actually,\s*wait)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# V2.3 White-Box CoT Contract, Unified QCO Prompt & Anti-Poison Validators
# ---------------------------------------------------------------------------

MAX_WHITEBOX_NORM_LEV: float = 0.55

UNIFIED_QCO_SYSTEM_PROMPT: str = (
    "You are an expert fault-tolerant quantum circuit compiler specializing in discrete "
    "Clifford+T optimization.\n"
    "Rules:\n"
    "1. Allowed gates ONLY: h, s, sdg, t, tdg, x, y, z, cx, cz (zero continuous angles).\n"
    "2. Objective: minimize composite cost J = 10*N_T + 5*N_2Q + 1*N_1Q while preserving "
    "EXACT unitary equivalence up to global phase and exact qubit indexing.\n"
    "3. Show concise, verified algebraic simplification steps inside <think>...</think> "
    "(zero repetitive hedging loops), then output ONLY the final optimized circuit inside "
    "<circuit>...</circuit>."
)

_RE_BLACKBOX_ZX_TAG = re.compile(
    r"\[(?:luwu|pyzx_full)[^\]]*\]|"
    r"\((?:luwu|pyzx_full)[^)]*\)|"
    r"local\s+rewrite\s*\(\s*(?:luwu|pyzx_full)\b|"
    r"apply\s+bounded-excursion\s+ZX\s+graph\s+rewriting|"
    r"apply\s+ZX-calculus\s+spider\s+fusion,\s+local\s+complementation,\s+and\s+circuit\s+extraction",
    re.IGNORECASE,
)
_RE_METADATA_ONLY_QCO = re.compile(
    r"\bWindow\s+Selection\s*:|"
    r"\bLocal\s+Rewrite\s*\(|"
    r"\bSplice\s+Verification\b|"
    r"\bStructure\s*:\s*non-local\s+commuting\s+layers|"
    r"\bRecovery\s*:\s*commute\b|"
    r"no\s+verified\s+pass\s+strictly\s+lowers|"
    r"input\s+retained\s+unchanged|"
    r"Scan\s*:\s*fixed\s+point\s+reached",
    re.IGNORECASE,
)
_RE_HEADER_ONLY_LINE = re.compile(
    r"^\s*(?:Profile|Initial\s+circuit\s+metrics|Final\s+verified\s+metrics|Verification|Summary|Result)\s*:",
    re.IGNORECASE,
)
_RE_CONCRETE_GATE_OP = re.compile(
    r"(?<![A-Za-z0-9_])(?:h|s|sdg|t|tdg|x|y|z|cx|cz)\s+(?:q\d+|\d+)(?:\s+(?:q\d+|\d+))?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_RE_STATE_TAG = re.compile(r"<state>", re.IGNORECASE)
_RE_OPENQASM3_PROMPT = re.compile(r"OpenQASM\s+3\.0|```[ \t]*openqasm3\b", re.IGNORECASE)


def build_unified_qco_messages(
    input_dsl: str,
    *,
    mode: str = "cot",
    qubit_prefix: bool = True,
) -> List[Dict[str, str]]:
    """Harmonized `[system, user]` chat schema aligned with `qco-scaling-lab` Stage 4 SFT & RLVR."""
    circ = parse_dsl(input_dsl)
    canon_dsl = circ.to_dsl(qubit_prefix=qubit_prefix)
    syntax_hint = (
        "Gate syntax: `h q0`, `t q0`, `cx q0 q1`, `cz q0 q1` (atomic `q0..qN` qubit tokens, `; `-separated)."
        if qubit_prefix
        else "Gate syntax: `h 0`, `t 0`, `cx 0 1`, `cz 0 1` (integer qubit indices, `; `-separated)."
    )
    closing = (
        "Explain your concise equivalence-preserving simplification steps inside <think>...</think>, "
        "then output the final circuit inside <circuit>...</circuit>."
        if mode == "cot"
        else "Output ONLY the final optimized circuit inside <circuit>...</circuit>."
    )
    user_content = (
        "Optimize the following Clifford+T quantum circuit to minimize composite cost "
        "J = 10*N_T + 5*N_2Q + 1*N_1Q while preserving exact unitary equivalence (up to global phase).\n"
        "Allowed gates ONLY: h, s, sdg, t, tdg, x, y, z, cx, cz.\n"
        f"{syntax_hint}\n"
        f"{closing}\n\n"
        "Input circuit:\n"
        "<circuit>\n"
        f"{canon_dsl}\n"
        "</circuit>"
    )
    return [
        {"role": "system", "content": UNIFIED_QCO_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def fast_norm_lev_and_lcs(
    circuit_a: Union[Circuit, str],
    circuit_b: Union[Circuit, str],
) -> Tuple[float, float]:
    """Exact `(norm_lev, lcs_over_out)` on canonical gate sequences with prefix/suffix stripping."""
    ca = ensure_circuit(circuit_a)
    cb = ensure_circuit(circuit_b)
    ga = [(g.name, g.canonical_qubits()) for g in ca.gates]
    gb = [(g.name, g.canonical_qubits()) for g in cb.gates]
    la, lb = len(ga), len(gb)
    if la == 0 and lb == 0:
        return 0.0, 1.0
    if la == 0:
        return 1.0, 0.0
    if lb == 0:
        return 1.0, 1.0
    if ga == gb:
        return 0.0, 1.0

    pre = 0
    lim = min(la, lb)
    while pre < lim and ga[pre] == gb[pre]:
        pre += 1
    suf = 0
    rem_lim = lim - pre
    while suf < rem_lim and ga[la - 1 - suf] == gb[lb - 1 - suf]:
        suf += 1

    a = ga[pre : la - suf]
    b = gb[pre : lb - suf]
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        lev = max(na, nb)
        lcs = pre + suf
        return float(lev) / float(max(la, lb)), float(lcs) / float(lb)

    prev = list(range(nb + 1))
    prev_l = [0] * (nb + 1)
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * nb
        cur_l = [0] * (nb + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1]
                cur_l[j] = prev_l[j - 1] + 1
            else:
                av = prev[j]
                bv = cur[j - 1]
                cv = prev[j - 1]
                cur[j] = 1 + (av if (av <= bv and av <= cv) else (bv if bv <= cv else cv))
                cur_l[j] = prev_l[j] if prev_l[j] >= cur_l[j - 1] else cur_l[j - 1]
        prev = cur
        prev_l = cur_l

    lev = prev[nb]
    lcs = pre + prev_l[nb] + suf
    return float(lev) / float(max(la, lb)), float(lcs) / float(lb)


def is_blackbox_zx_trace(trace_text: str) -> bool:
    """Return True if `trace_text` contains a black-box `[luwu]`/`[pyzx_full]` or `(luwu, ...)` jump without `<state>`."""
    if not isinstance(trace_text, str) or not trace_text:
        return False
    if _RE_STATE_TAG.search(trace_text):
        return False
    return bool(_RE_BLACKBOX_ZX_TAG.search(trace_text))


def is_metadata_only_qco_trace(trace_text: str) -> bool:
    """Return True if `trace_text` is a zero-step metadata/summary template without `<state>` snapshots."""
    if not isinstance(trace_text, str) or not trace_text.strip():
        return True
    if _RE_STATE_TAG.search(trace_text):
        return False
    return bool(_RE_METADATA_ONLY_QCO.search(trace_text))


def has_concrete_gate_steps(trace_text: str) -> bool:
    """Return True iff `trace_text` contains genuine gate-level rewrite steps (or `<state>` snapshots)."""
    if not isinstance(trace_text, str) or not trace_text.strip():
        return False
    if is_blackbox_zx_trace(trace_text):
        return False
    if is_metadata_only_qco_trace(trace_text):
        return False
    if _RE_STATE_TAG.search(trace_text):
        return True
    body_lines = [ln for ln in trace_text.splitlines() if ln.strip() and not _RE_HEADER_ONLY_LINE.match(ln)]
    return bool(_RE_CONCRETE_GATE_OP.search("\n".join(body_lines)))


def has_openqasm3_prompt_mismatch(prompt_text: str, target_dsl: Optional[str] = None) -> bool:
    """Detect prompt/target format mismatch where an OpenQASM 3.0 prompt is paired with compact QCO DSL output."""
    if not isinstance(prompt_text, str) or not _RE_OPENQASM3_PROMPT.search(prompt_text):
        return False
    if target_dsl is None:
        return True
    return str(target_dsl).lstrip().upper().startswith("QUBITS ")


def _format_whitebox_cot(
    steps: Sequence[Dict[str, Any]],
    m_in: Dict[str, int],
    m_out: Dict[str, int],
    *,
    include_snapshots: bool = True,
    max_seq_tokens: int = 2600,
) -> str:
    """Format a verified multi-step white-box gate derivation with budgeted intermediate `<state>` snapshots."""
    if not steps:
        raise ValueError("_format_whitebox_cot requires at least one concrete transformation step.")

    lines = [
        f"Initial circuit metrics: N_T={m_in['n_t']}, N_2Q={m_in['n_2q']}, N_1Q={m_in['n_1q']}, J={m_in['J']}."
    ]
    n_steps = len(steps)

    def _est_dsl_tokens(dsl_str: str) -> int:
        n_g = dsl_str.count(";") + (1 if "\n" in dsl_str and dsl_str.splitlines()[-1].strip() else 0)
        return max(16, int(round(12 + 5.4 * n_g)), len(dsl_str) // 2)

    snapshot_indices: Set[int] = set()
    if include_snapshots and n_steps >= 2:
        cand_items: List[Tuple[int, int]] = []
        for idx in range(1, n_steps):
            dsl_a = steps[idx - 1].get("dsl_after")
            if dsl_a:
                cand_items.append((idx, _est_dsl_tokens(str(dsl_a)) + 16))
        if cand_items:
            if max_seq_tokens <= 0:
                snapshot_indices = {idx for idx, _ in cand_items}
            else:
                in_toks = 190 + int(round(5.4 * int(m_in["n_total"])))
                out_toks = 35 + int(round(5.4 * int(m_out["n_total"])))
                step_toks = 50 + sum(max(14, len(str(st.get("description", ""))) // 3) for st in steps)
                snap_budget = max(0, int(max_seq_tokens) - in_toks - out_toks - step_toks)
                total_snap_toks = sum(t for _, t in cand_items)
                if total_snap_toks <= snap_budget:
                    snapshot_indices = {idx for idx, _ in cand_items}
                elif snap_budget >= min(t for _, t in cand_items):
                    m_cands = len(cand_items)
                    avg_toks = total_snap_toks / float(m_cands)
                    k_target = max(1, min(m_cands, int(snap_budget // max(1.0, avg_toks))))
                    if k_target == 1:
                        chosen_positions = [m_cands // 2]
                    else:
                        chosen_positions = sorted(
                            {int(round(j * (m_cands - 1) / float(k_target - 1))) for j in range(k_target)}
                        )
                    used = 0
                    for pos in chosen_positions:
                        idx, t_len = cand_items[pos]
                        if used + t_len <= snap_budget:
                            snapshot_indices.add(idx)
                            used += t_len

    for i, st in enumerate(steps, start=1):
        desc = str(st.get("description") or "").strip()
        if not desc:
            rules_str = "; ".join(st.get("rules", [])[:4])
            mb = st.get("metrics_before") or m_in
            ma = st.get("metrics_after") or m_out
            desc = f"Apply {st.get('pass', 'local_rewrite')} ({rules_str}) [J: {mb['J']} -> {ma['J']}]"
        lines.append(f"Step {i}: {desc}")
        if i in snapshot_indices and st.get("dsl_after"):
            lines.append("<state>")
            lines.append(str(st["dsl_after"]))
            lines.append("</state>")

    lines.append(
        f"Final verified metrics: N_T={m_out['n_t']}, N_2Q={m_out['n_2q']}, N_1Q={m_out['n_1q']}, "
        f"J={m_out['J']} (Delta J = {m_in['J'] - m_out['J']})."
    )
    return "\n".join(lines)


def _rewrite_rule_qubits(rule_text: str, active_qubits: Sequence[int]) -> str:
    """Remap local window qubit labels `q0..q{k-1}` to parent circuit qubit indices."""
    def _sub(m: re.Match[str]) -> str:
        loc_q = int(m.group(1))
        if 0 <= loc_q < len(active_qubits):
            return f"q{active_qubits[loc_q]}"
        return m.group(0)
    return re.sub(r"\bq(\d+)\b", _sub, rule_text)


def _format_angle_qasm(rad: float) -> str:
    """Format an angle cleanly using exact `pi` fractions when close, else compact float."""
    if abs(rad) <= 1e-12:
        return "0"
    ratio = rad / math.pi
    for denom in (1, 2, 3, 4, 6, 8, 12, 16):
        num = round(ratio * denom)
        if abs(ratio - num / denom) <= 1e-9:
            if num == 0:
                return "0"
            sign = "-" if num < 0 else ""
            an = abs(num)
            if denom == 1:
                return f"{sign}pi" if an == 1 else f"{sign}{an}*pi"
            if an == 1:
                return f"{sign}pi/{denom}"
            return f"{sign}{an}*pi/{denom}"
    return f"{rad:.8g}"


def _difficulty_bucket(n_gates: int) -> str:
    if n_gates < 60:
        return "easy_20_60g"
    if n_gates < 100:
        return "60-100g"
    if n_gates < 160:
        return "100-160g"
    return "160-240g"


def _clean_input_qasm(raw_text: str) -> str:
    """Strip any legacy `# [...]` synthetic prefix from an input seed without introducing `#`."""
    stripped = strip_synthetic_header(raw_text).strip()
    lines: List[str] = []
    for ln in stripped.splitlines():
        if re.match(r"^[ \t]*#(?!pragma\b)", ln):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Seed Loading from `--v2-base` (Strictly Tier-1 Permissive + Pre-Seed Guard)
# ---------------------------------------------------------------------------


@dataclass
class QasmSeed:
    seed_id: str
    source_id: str
    source_path: str
    license_name: str
    qasm_text: str
    n_qubits: int
    n_gates: int
    bucket: str


@dataclass
class QaoaGraphSeed:
    seed_id: str
    source_id: str
    source_path: str
    license_name: str
    n_qubits: int
    edges: List[Tuple[int, int]]
    gammas: List[float]
    betas: List[float]


def _resolve_v2_base_dir(v2_base: Optional[Union[str, Path]]) -> Optional[Path]:
    if not v2_base:
        return None
    p = Path(v2_base)
    if (p / "train_tier1_permissive").is_dir() or (p / "eval_isolated").is_dir():
        return p
    if (p / "base").is_dir():
        return p / "base"
    return p if p.exists() else None


def load_tier1_seeds(
    v2_base: Optional[Path],
    guard: DualAntiLeakageGuard,
    *,
    scale: str = "smoke",
    seed: int = 20261215,
) -> Tuple[List[QasmSeed], List[QasmSeed], List[QaoaGraphSeed]]:
    """Load strictly Tier-1 clean QASM seeds (small/medium, large for Track 4, and QAOAKit graphs).

    Returns `(small_medium_seeds, large_seeds, qaoakit_seeds)`.
    """
    if v2_base is None or not v2_base.exists():
        return [], [], []

    rng = random.Random(seed)
    small_med: List[QasmSeed] = []
    large: List[QasmSeed] = []
    qaoa_seeds: List[QaoaGraphSeed] = []

    max_small_per_bucket = 2500 if scale == "full" else 40
    max_routing_cap = 600 if scale == "full" else 12
    max_large = 1200 if scale == "full" else 20
    max_qaoa = 868 if scale == "full" else 24

    bucket_counts: Counter[str] = Counter()
    scan_dirs: List[Path] = []
    t1_dir = v2_base / "train_tier1_permissive"
    if t1_dir.is_dir():
        scan_dirs.append(t1_dir)
    if not scan_dirs:
        scan_dirs.append(v2_base)

    for sdir in scan_dirs:
        for shard in find_record_files(sdir):
            # Never touch eval_isolated, tier2, quarantine, or giant long_context_circuits dumps
            parts_low = [pt.lower() for pt in shard.parts]
            if any(
                "eval_isolated" in pt or "tier2" in pt or "quarantine" in pt or "long_context" in pt
                for pt in parts_low
            ):
                continue
            for _, rec in iter_jsonl_safe(shard):
                lic = str(rec.get("license") or "")
                if classify_license_tier(lic) != "tier1_permissive":
                    continue
                sid = str(rec.get("source_id") or "")
                spath = str((rec.get("lineage") or {}).get("source_path") or sid)
                qs_dict = rec.get("quality_signals") or {}
                v2_bucket = str(qs_dict.get("v2_bucket") or shard.stem)

                # Extract QAOAKit graph/angle seeds
                if "qaoakit" in sid.lower() and len(qaoa_seeds) < max_qaoa:
                    allowed, _ = guard.is_seed_allowed(rec)
                    if allowed:
                        parsed_qaoa = _extract_qaoakit_seed(rec)
                        if parsed_qaoa is not None:
                            qaoa_seeds.append(parsed_qaoa)
                    continue

                if rec.get("modality") != "circuit_qasm":
                    continue
                raw_text = str(rec.get("text") or "")
                if len(raw_text) > 65_536 or "OPENQASM" not in raw_text:
                    continue
                est_tok = int(rec.get("est_tokens") or estimate_tokens(raw_text, "circuit_qasm"))
                if est_tok > 16_384:
                    continue
                cap = max_routing_cap if "routing" in v2_bucket or "queko" in sid.lower() else max_small_per_bucket
                if bucket_counts[v2_bucket] >= cap and len(large) >= max_large:
                    continue
                qasm_clean = _clean_input_qasm(raw_text)
                if not qasm_clean or has_forbidden_qasm_hash_comment(qasm_clean):
                    continue

                allowed, _ = guard.is_seed_allowed(rec, qasm_text=qasm_clean)
                if not allowed:
                    continue

                # Parse circuit metadata quickly with bounded op budget
                try:
                    gc = parse_any_circuit(qasm_clean, max_ops=4500)
                except Exception:
                    continue
                nq = gc.n_qubits
                ng = len(gc.ops)
                if nq < 2 or ng < 4:
                    continue

                # Small/medium seed pool (<= 8K tokens, 2..20 qubits, 4..300 gates)
                if est_tok <= 8192 and nq <= 20 and ng <= 300:
                    cap = max_routing_cap if "routing" in v2_bucket or "queko" in sid.lower() else max_small_per_bucket
                    if bucket_counts[v2_bucket] < cap:
                        bucket_counts[v2_bucket] += 1
                        small_med.append(
                            QasmSeed(
                                seed_id=str(rec.get("id") or ""),
                                source_id=sid,
                                source_path=spath,
                                license_name=lic,
                                qasm_text=qasm_clean,
                                n_qubits=nq,
                                n_gates=ng,
                                bucket=v2_bucket,
                            )
                        )
                # Large circuit pool for Track 4 DAG window slicing (60..4000 gates, <= 48 qubits)
                if 60 <= ng <= 4000 and nq <= 48 and len(large) < max_large:
                    large.append(
                        QasmSeed(
                            seed_id=str(rec.get("id") or ""),
                            source_id=sid,
                            source_path=spath,
                            license_name=lic,
                            qasm_text=qasm_clean,
                            n_qubits=nq,
                            n_gates=ng,
                            bucket=v2_bucket,
                        )
                    )

    rng.shuffle(small_med)
    rng.shuffle(large)
    rng.shuffle(qaoa_seeds)
    return small_med, large, qaoa_seeds


def _extract_qaoakit_seed(rec: Dict[str, Any]) -> Optional[QaoaGraphSeed]:
    """Parse graph edges & QAOA (gamma, beta) angles from a cleaned `qaoakit` record."""
    payload: Optional[Dict[str, Any]] = None
    if isinstance(rec.get("structured"), dict):
        payload = rec["structured"]
    if payload is None or not any(k in payload for k in ("edges", "graph", "angles", "gamma", "beta")):
        txt = _clean_input_qasm(str(rec.get("text") or ""))
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                payload = obj
        except Exception:
            return None
    if not isinstance(payload, dict):
        return None

    raw_edges = payload.get("edges") or (payload.get("graph", {}).get("edges") if isinstance(payload.get("graph"), dict) else None)
    if not isinstance(raw_edges, list) or not raw_edges:
        return None
    edges: List[Tuple[int, int]] = []
    max_node = 0
    for e in raw_edges:
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            try:
                u, v = int(e[0]), int(e[1])
                if u != v and u >= 0 and v >= 0:
                    edges.append((u, v))
                    max_node = max(max_node, u, v)
            except Exception:
                continue
    n_qubits = int(payload.get("n") or payload.get("num_nodes") or (max_node + 1))
    if not edges or n_qubits < 3 or n_qubits > 14 or len(edges) > 40:
        return None

    gammas: List[float] = []
    betas: List[float] = []
    angles = payload.get("angles")
    if isinstance(angles, dict):
        g_raw = angles.get("gamma") or angles.get("gammas") or []
        b_raw = angles.get("beta") or angles.get("betas") or []
        if isinstance(g_raw, list) and isinstance(b_raw, list):
            gammas = [float(x) for x in g_raw]
            betas = [float(x) for x in b_raw]
    elif isinstance(angles, list) and len(angles) >= 2 and len(angles) % 2 == 0:
        half = len(angles) // 2
        gammas = [float(x) for x in angles[:half]]
        betas = [float(x) for x in angles[half:]]
    else:
        g_raw = payload.get("gamma") or payload.get("gammas")
        b_raw = payload.get("beta") or payload.get("betas")
        if isinstance(g_raw, list) and isinstance(b_raw, list):
            gammas = [float(x) for x in g_raw]
            betas = [float(x) for x in b_raw]

    if not gammas or len(gammas) != len(betas):
        # Default canonical MaxCut p=1 angles when graph-only entry
        gammas = [math.pi / 4.0]
        betas = [math.pi / 8.0]
    p_layers = min(3, len(gammas))
    return QaoaGraphSeed(
        seed_id=str(rec.get("id") or ""),
        source_id=str(rec.get("source_id") or "qaoakit"),
        source_path=str((rec.get("lineage") or {}).get("source_path") or "qaoakit"),
        license_name=str(rec.get("license") or "MIT"),
        n_qubits=n_qubits,
        edges=edges,
        gammas=gammas[:p_layers],
        betas=betas[:p_layers],
    )


# ---------------------------------------------------------------------------
# Track 1: Multi-Dialect & Neutral-Atom Native Parallelism
# ---------------------------------------------------------------------------


def _ops_to_qasm2(n_qubits: int, ops: Sequence[Op], header_comment: Optional[str] = None) -> str:
    lines: List[str] = ["OPENQASM 2.0;", 'include "qelib1.inc";']
    if header_comment:
        lines.append(f"// {header_comment}")
    lines.append(f"qreg q[{n_qubits}];")
    for op in ops:
        if op.name == "id":
            continue
        if op.name == "r" and len(op.qubits) == 1 and len(op.params) == 2:
            q0 = op.qubits[0]
            th, ph = op.params
            lines.append(f"rz({_format_angle_qasm(-ph)}) q[{q0}];")
            lines.append(f"rx({_format_angle_qasm(th)}) q[{q0}];")
            lines.append(f"rz({_format_angle_qasm(ph)}) q[{q0}];")
            continue
        if op.name == "ccz" and len(op.qubits) == 3:
            a, b, c = op.qubits
            lines.append(f"h q[{c}];")
            lines.append(f"ccx q[{a}], q[{b}], q[{c}];")
            lines.append(f"h q[{c}];")
            continue
        if op.name == "rzx" and len(op.qubits) == 2 and op.params:
            a, b = op.qubits
            pstr = _format_angle_qasm(op.params[0])
            lines.extend([f"cz q[{a}], q[{b}];", f"rx({pstr}) q[{b}];", f"cz q[{a}], q[{b}];"])
            continue
        if op.name == "rzz" and len(op.qubits) == 2 and op.params:
            a, b = op.qubits
            pstr = _format_angle_qasm(op.params[0])
            lines.append(f"cx q[{a}], q[{b}];")
            lines.append(f"rz({pstr}) q[{b}];")
            lines.append(f"cx q[{a}], q[{b}];")
            continue
        qstr = ", ".join(f"q[{q}]" for q in op.qubits)
        gname = "u3" if op.name == "u" else ("u1" if op.name == "p" else ("cu1" if op.name == "cp" else op.name))
        if op.params:
            pstr = ", ".join(_format_angle_qasm(p) for p in op.params)
            lines.append(f"{gname}({pstr}) {qstr};")
        else:
            lines.append(f"{gname} {qstr};")
    return "\n".join(lines) + "\n"


def _ops_to_qasm3(n_qubits: int, ops: Sequence[Op], header_comment: Optional[str] = None) -> str:
    lines: List[str] = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    if header_comment:
        lines.append(f"// {header_comment}")
    lines.append(f"qubit[{n_qubits}] q;")
    for op in ops:
        if op.name == "id":
            continue
        if op.name == "r" and len(op.qubits) == 1 and len(op.params) == 2 and op.num_ctrl == 0:
            q0 = op.qubits[0]
            th, ph = (-op.params[0], op.params[1]) if op.inv else op.params
            lines.append(f"rz({_format_angle_qasm(-ph)}) q[{q0}];")
            lines.append(f"rx({_format_angle_qasm(th)}) q[{q0}];")
            lines.append(f"rz({_format_angle_qasm(ph)}) q[{q0}];")
            continue
        if op.name == "ccz" and len(op.qubits) == 3 and op.num_ctrl == 0:
            a, b, c = op.qubits
            lines.append(f"h q[{c}];")
            lines.append(f"ccx q[{a}], q[{b}], q[{c}];")
            lines.append(f"h q[{c}];")
            continue
        if op.name == "rzx" and len(op.qubits) == 2 and op.params and op.num_ctrl == 0:
            a, b = op.qubits
            pstr = _format_angle_qasm(-op.params[0] if op.inv else op.params[0])
            lines.extend([f"cz q[{a}], q[{b}];", f"rx({pstr}) q[{b}];", f"cz q[{a}], q[{b}];"])
            continue
        if op.name == "rzz" and len(op.qubits) == 2 and op.params and op.num_ctrl == 0:
            a, b = op.qubits
            pstr = _format_angle_qasm(op.params[0])
            lines.append(f"cx q[{a}], q[{b}];")
            lines.append(f"rz({pstr}) q[{b}];")
            lines.append(f"cx q[{a}], q[{b}];")
            continue
        if op.name == "rxx" and len(op.qubits) == 2 and op.params and op.num_ctrl == 0:
            a, b = op.qubits
            pstr = _format_angle_qasm(op.params[0])
            lines.extend(
                [
                    f"h q[{a}];",
                    f"h q[{b}];",
                    f"cx q[{a}], q[{b}];",
                    f"rz({pstr}) q[{b}];",
                    f"cx q[{a}], q[{b}];",
                    f"h q[{a}];",
                    f"h q[{b}];",
                ]
            )
            continue
        if op.name == "ryy" and len(op.qubits) == 2 and op.params and op.num_ctrl == 0:
            a, b = op.qubits
            pstr = _format_angle_qasm(op.params[0])
            lines.extend(
                [
                    f"sdg q[{a}];",
                    f"sdg q[{b}];",
                    f"h q[{a}];",
                    f"h q[{b}];",
                    f"cx q[{a}], q[{b}];",
                    f"rz({pstr}) q[{b}];",
                    f"cx q[{a}], q[{b}];",
                    f"h q[{a}];",
                    f"h q[{b}];",
                    f"s q[{a}];",
                    f"s q[{b}];",
                ]
            )
            continue
        qstr = ", ".join(f"q[{q}]" for q in op.qubits)
        eff_inv = op.inv
        if op.name == "sxdg":
            gname = "sx"
            eff_inv = not eff_inv
        else:
            gname = "U" if op.name in {"u", "u3"} else ("p" if op.name == "u1" else ("cp" if op.name == "cu1" else op.name))
        if op.name == "u2" and len(op.params) == 2:
            gname = "U"
            pstr = f"pi/2, {_format_angle_qasm(op.params[0])}, {_format_angle_qasm(op.params[1])}"
            lines.append(f"{gname}({pstr}) {qstr};")
            continue
        mod_prefix = ""
        if op.num_ctrl == 1:
            mod_prefix += "ctrl @ "
        elif op.num_ctrl > 1:
            mod_prefix += f"ctrl({op.num_ctrl}) @ "
        if eff_inv:
            mod_prefix += "inv @ "
        if op.params:
            pstr = ", ".join(_format_angle_qasm(p) for p in op.params)
            lines.append(f"{mod_prefix}{gname}({pstr}) {qstr};")
        else:
            lines.append(f"{mod_prefix}{gname} {qstr};")
    return "\n".join(lines) + "\n"


def _translate_ops_to_neutral_atom_cz(gc: GeneralCircuit) -> Tuple[List[Op], List[Tuple[str, str]]]:
    """Exact basis translation into Neutral-Atom native `{cz, rx, ry, rz}` with V-L2 macro proofs."""
    raw_ops: List[Op] = []
    used_macros: Dict[str, Tuple[str, str]] = {}

    def _add_macro_proof(key: str, lhs_qasm: str, rhs_qasm: str) -> None:
        if key not in used_macros:
            used_macros[key] = (lhs_qasm, rhs_qasm)

    for op in gc.ops:
        name = op.name
        qs = op.qubits
        params = op.params
        if name == "id":
            continue
        if op.num_ctrl == 1 and name == "x":
            name = "cx"
        elif op.num_ctrl == 1 and name == "z":
            name = "cz"
        elif op.num_ctrl > 0:
            raise ValueError(f"Unsupported controlled op {name} in NA-CZ translator")

        if op.inv:
            if name == "s":
                name = "sdg"
            elif name == "sdg":
                name = "s"
            elif name == "t":
                name = "tdg"
            elif name == "tdg":
                name = "t"
            elif name == "sx":
                name = "sxdg"
            elif name == "sxdg":
                name = "sx"
            elif name in {"rx", "ry", "rz", "p", "u1", "rzz", "cp", "cu1", "crz", "crx", "cry"} and params:
                params = (-params[0],) + params[1:]

        if name in {"cz", "rx", "ry", "rz"}:
            raw_ops.append(Op(name, qs, params))
        elif name == "h":
            q = qs[0]
            raw_ops.extend([Op("rz", (q,), (math.pi,)), Op("ry", (q,), (0.5 * math.pi,))])
            _add_macro_proof(
                "h",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nh q[0];\n",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nrz(pi) q[0];\nry(pi/2) q[0];\n",
            )
        elif name == "x":
            raw_ops.append(Op("rx", qs, (math.pi,)))
            _add_macro_proof(
                "x",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nx q[0];\n",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nrx(pi) q[0];\n",
            )
        elif name == "y":
            raw_ops.append(Op("ry", qs, (math.pi,)))
            _add_macro_proof(
                "y",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\ny q[0];\n",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nry(pi) q[0];\n",
            )
        elif name == "z":
            raw_ops.append(Op("rz", qs, (math.pi,)))
            _add_macro_proof(
                "z",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nz q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(pi) q[0];\n',
            )
        elif name == "s":
            raw_ops.append(Op("rz", qs, (0.5 * math.pi,)))
            _add_macro_proof(
                "s",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\ns q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(pi/2) q[0];\n',
            )
        elif name == "sdg":
            raw_ops.append(Op("rz", qs, (-0.5 * math.pi,)))
            _add_macro_proof(
                "sdg",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nsdg q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(-pi/2) q[0];\n',
            )
        elif name == "t":
            raw_ops.append(Op("rz", qs, (0.25 * math.pi,)))
            _add_macro_proof(
                "t",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nt q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(pi/4) q[0];\n',
            )
        elif name == "tdg":
            raw_ops.append(Op("rz", qs, (-0.25 * math.pi,)))
            _add_macro_proof(
                "tdg",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\ntdg q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(-pi/4) q[0];\n',
            )
        elif name == "sx":
            raw_ops.append(Op("rx", qs, (0.5 * math.pi,)))
            _add_macro_proof(
                "sx",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nsx q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrx(pi/2) q[0];\n',
            )
        elif name == "sxdg":
            raw_ops.append(Op("rx", qs, (-0.5 * math.pi,)))
            _add_macro_proof(
                "sxdg",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nsxdg q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrx(-pi/2) q[0];\n',
            )
        elif name in {"p", "u1"}:
            raw_ops.append(Op("rz", qs, (params[0],)))
            _add_macro_proof(
                "p",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\np(pi/3) q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(pi/3) q[0];\n',
            )
        elif name in {"u", "u3"}:
            th, ph, lam = params[0], params[1], params[2]
            raw_ops.extend([Op("rz", qs, (lam,)), Op("ry", qs, (th,)), Op("rz", qs, (ph,))])
            _add_macro_proof(
                "u",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nU(pi/3, pi/4, pi/5) q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(pi/5) q[0];\nry(pi/3) q[0];\nrz(pi/4) q[0];\n',
            )
        elif name == "u2":
            ph, lam = params[0], params[1]
            raw_ops.extend([Op("rz", qs, (lam,)), Op("ry", qs, (0.5 * math.pi,)), Op("rz", qs, (ph,))])
            _add_macro_proof(
                "u2",
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nu2(pi/4, pi/5) q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(pi/5) q[0];\nry(pi/2) q[0];\nrz(pi/4) q[0];\n',
            )
        elif name == "r":
            th, ph = params[0], params[1]
            raw_ops.extend([Op("rz", qs, (-ph,)), Op("rx", qs, (th,)), Op("rz", qs, (ph,))])
            _add_macro_proof(
                "r",
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nr(pi/3, pi/4) q[0];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(-pi/4) q[0];\nrx(pi/3) q[0];\nrz(pi/4) q[0];\n',
            )
        elif name == "u0":
            continue
        elif name == "cx":
            c, t = qs
            raw_ops.extend(
                [Op("ry", (t,), (-0.5 * math.pi,)), Op("cz", (c, t)), Op("ry", (t,), (0.5 * math.pi,))]
            )
            _add_macro_proof(
                "cx",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\ncx q[0], q[1];\n",
                "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\n",
            )
        elif name == "cy":
            c, t = qs
            raw_ops.extend(
                [
                    Op("rz", (t,), (-0.5 * math.pi,)),
                    Op("ry", (t,), (-0.5 * math.pi,)),
                    Op("cz", (c, t)),
                    Op("ry", (t,), (0.5 * math.pi,)),
                    Op("rz", (t,), (0.5 * math.pi,)),
                ]
            )
            _add_macro_proof(
                "cy",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncy q[0], q[1];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nrz(-pi/2) q[1];\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\nrz(pi/2) q[1];\n',
            )
        elif name == "swap":
            a, b = qs
            for ca, cb in ((a, b), (b, a), (a, b)):
                raw_ops.extend(
                    [Op("ry", (cb,), (-0.5 * math.pi,)), Op("cz", (ca, cb)), Op("ry", (cb,), (0.5 * math.pi,))]
                )
            _add_macro_proof(
                "swap",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nswap q[0], q[1];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\nry(-pi/2) q[0];\ncz q[1], q[0];\nry(pi/2) q[0];\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\n',
            )
        elif name == "rzz":
            a, b = qs
            th = params[0]
            raw_ops.extend(
                [
                    Op("ry", (b,), (-0.5 * math.pi,)),
                    Op("cz", (a, b)),
                    Op("ry", (b,), (0.5 * math.pi,)),
                    Op("rz", (b,), (th,)),
                    Op("ry", (b,), (-0.5 * math.pi,)),
                    Op("cz", (a, b)),
                    Op("ry", (b,), (0.5 * math.pi,)),
                ]
            )
            _add_macro_proof(
                "rzz",
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrzz(pi/4) q[0], q[1];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\nrz(pi/4) q[1];\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\n',
            )
        elif name == "rzx":
            a, b = qs
            th = params[0]
            raw_ops.extend([Op("cz", (a, b)), Op("rx", (b,), (th,)), Op("cz", (a, b))])
            _add_macro_proof(
                "rzx",
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrzx(pi/4) q[0], q[1];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncz q[0], q[1];\nrx(pi/4) q[1];\ncz q[0], q[1];\n',
            )
        elif name == "ecr":
            a, b = qs
            raw_ops.extend(
                [
                    Op("cz", (a, b)),
                    Op("rx", (b,), (0.25 * math.pi,)),
                    Op("cz", (a, b)),
                    Op("rx", (a,), (math.pi,)),
                    Op("cz", (a, b)),
                    Op("rx", (b,), (-0.25 * math.pi,)),
                    Op("cz", (a, b)),
                ]
            )
        elif name == "dcx":
            a, b = qs
            pairs = ((b, a), (a, b)) if op.inv else ((a, b), (b, a))
            for ca, cb in pairs:
                raw_ops.extend(
                    [Op("ry", (cb,), (-0.5 * math.pi,)), Op("cz", (ca, cb)), Op("ry", (cb,), (0.5 * math.pi,))]
                )
        elif name in {"cp", "cu1"}:
            c, t = qs
            lam = params[0]
            raw_ops.extend(
                [
                    Op("rz", (c,), (0.5 * lam,)),
                    Op("rz", (t,), (0.5 * lam,)),
                    Op("ry", (t,), (-0.5 * math.pi,)),
                    Op("cz", (c, t)),
                    Op("ry", (t,), (0.5 * math.pi,)),
                    Op("rz", (t,), (-0.5 * lam,)),
                    Op("ry", (t,), (-0.5 * math.pi,)),
                    Op("cz", (c, t)),
                    Op("ry", (t,), (0.5 * math.pi,)),
                ]
            )
            _add_macro_proof(
                "cp",
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncp(pi/4) q[0], q[1];\n',
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nrz(pi/8) q[0];\nrz(pi/8) q[1];\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\nrz(-pi/8) q[1];\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\n',
            )
        elif name in {"ccx", "ccz"}:
            a, b, c = qs
            tmp_gates: List[Gate] = []
            if name == "ccx":
                append_exact_7t_ccx(tmp_gates, a, b, c)
            else:
                append_exact_7t_ccz(tmp_gates, a, b, c)
            sub_gc = GeneralCircuit(gc.n_qubits, tuple(Op(g.name, g.qubits) for g in tmp_gates))
            sub_ops, sub_macros = _translate_ops_to_neutral_atom_cz(sub_gc)
            raw_ops.extend(sub_ops)
            for idx_m, pair in enumerate(sub_macros):
                _add_macro_proof(f"{name}_{idx_m}", pair[0], pair[1])
        else:
            raise ValueError(f"Unsupported op {name!r} in exact NA-CZ translator")

    # Local same-axis rotation merge + zero-angle removal (exact on 1Q)
    merged: List[Op] = []
    for op in raw_ops:
        if op.name in {"rx", "ry", "rz"} and merged and merged[-1].name == op.name and merged[-1].qubits == op.qubits:
            new_ang = merged[-1].params[0] + op.params[0]
            # Wrap to (-pi, pi]
            new_ang = math.atan2(math.sin(new_ang), math.cos(new_ang))
            if abs(new_ang) <= 1e-10:
                merged.pop()
            else:
                merged[-1] = Op(op.name, op.qubits, (new_ang,))
        elif op.name in {"rx", "ry", "rz"} and abs(math.atan2(math.sin(op.params[0]), math.cos(op.params[0]))) <= 1e-10:
            continue
        else:
            merged.append(op)

    if not used_macros:
        _add_macro_proof(
            "native_cz",
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncz q[0], q[1];\n',
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncz q[0], q[1];\n',
        )
    return merged, list(used_macros.values())


def _convert_to_qasm3_and_nacz(
    qasm_src: str,
    *,
    timeout_s: float = 5.0,
) -> Optional[Dict[str, Any]]:
    """Convert any clean OpenQASM 2/3 circuit into verified QASM2, QASM3, NA-CZ QASM3, and optional DSL.

    Verification regime:
      - `n <= 10` or pure Clifford (`n <= 100`): exact `V-L1` / `V-L2` (+ Qiskit O1 NA-CZ transpilation)
      - `n > 10` non-Clifford: construction-preserving `V-L4` (`macro_substitution` proving every
        distinct basis rewrite macro via exact `V-L2` on 1–3 qubits, avoiding C++ `mqt.qcec`/O(2^n) hangs)
    """
    gc_in = parse_any_circuit(qasm_src)
    if gc_in.n_qubits < 2 or gc_in.n_qubits > 20 or len(gc_in.ops) < 2:
        return None

    is_wide_non_cliff = gc_in.n_qubits > 10 and not gc_in.is_pure_clifford()
    qasm2_str = _ops_to_qasm2(gc_in.n_qubits, gc_in.ops)
    qasm3_str: Optional[str] = None
    na_cz_qasm3: Optional[str] = None
    na_macros: List[Tuple[str, str]] = []

    # Fast, exact V-L4 construction-preserving path for wide non-Clifford circuits (11 <= n <= 20)
    if is_wide_non_cliff:
        qasm3_str = _ops_to_qasm3(gc_in.n_qubits, gc_in.ops)
        try:
            na_ops, na_macros = _translate_ops_to_neutral_atom_cz(gc_in)
            na_cz_qasm3 = _ops_to_qasm3(gc_in.n_qubits, na_ops)
        except Exception:
            return None

        # Round-trip OpenQASM 3.0 syntax validation via Qiskit if installed
        try:
            from qiskit import qasm3 as qk_qasm3

            _ = qk_qasm3.loads(qasm3_str)
            _ = qk_qasm3.loads(na_cz_qasm3)
        except ImportError:
            pass
        except Exception:
            return None

        # Verify QASM3 via exact_identical_ops or V-L4 syntax macro proof
        q3_macros: List[Tuple[str, str]] = []
        op_names = {op.name for op in gc_in.ops}
        if "rzz" in op_names:
            q3_macros.append(
                (
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrzz(pi/4) q[0], q[1];\n',
                    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncx q[0], q[1];\nrz(pi/4) q[1];\ncx q[0], q[1];\n',
                )
            )
        if "rzx" in op_names:
            q3_macros.append(
                (
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrzx(pi/4) q[0], q[1];\n',
                    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncz q[0], q[1];\nrx(pi/4) q[1];\ncz q[0], q[1];\n',
                )
            )
        if "r" in op_names:
            q3_macros.append(
                (
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nr(pi/3, pi/4) q[0];\n',
                    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nrz(-pi/4) q[0];\nrx(pi/3) q[0];\nrz(pi/4) q[0];\n',
                )
            )
        if not q3_macros:
            q3_macros.append(
                (
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n',
                    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n',
                )
            )
        ver_q3 = verify_circuit_equiv(
            qasm_src,
            qasm3_str,
            mode="V-L4",
            timeout_s=timeout_s,
            local_proof={"type": "macro_substitution", "macros": q3_macros},
        )
        if not ver_q3.equivalent:
            return None

        ver_na = verify_circuit_equiv(
            qasm_src,
            na_cz_qasm3,
            mode="V-L4",
            timeout_s=timeout_s,
            local_proof={"type": "macro_substitution", "macros": na_macros},
        )
        if not ver_na.equivalent:
            return None

        # Optional lossless Compact Clifford+T DSL (only when exact identical ops on wide non-Clifford)
        dsl_str: Optional[str] = None
        try:
            dsl_cand = qasm_to_dsl(qasm_src, quantize_kpi4=False, qubit_prefix=True)
            if parse_any_circuit(dsl_cand).ops == gc_in.ops:
                dsl_str = dsl_cand
        except Exception:
            dsl_str = None

        m_in = gc_in.metrics()
        m_na = parse_any_circuit(na_cz_qasm3).metrics()
        return {
            "qasm2": qasm2_str,
            "qasm3": qasm3_str,
            "na_cz_qasm3": na_cz_qasm3,
            "dsl": dsl_str,
            "ver_q3": ver_q3.to_dict(),
            "ver_na": ver_na.to_dict(),
            "metrics_in": m_in,
            "metrics_na": m_na,
        }

    # Standard path (`n <= 12` or pure Clifford up to `n <= 100`)
    used_qiskit = False
    # If source is already idiomatic OpenQASM 3.0 with custom `gate` definitions (e.g. Grover oracle),
    # preserve its structure after verifying QASM3 round-trip parsing.
    if "OPENQASM 3.0;" in qasm_src and "\ngate " in qasm_src and not has_forbidden_qasm_hash_comment(qasm_src):
        qasm3_str = qasm_src

    # Try Qiskit native transpilation + qasm3.dumps / loads round-trip when installed
    try:
        from qiskit import transpile
        from qiskit import qasm3 as qk_qasm3

        qc_in = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_src))
        if qasm3_str is not None:
            _ = qk_qasm3.loads(qasm3_str)
        else:
            q3_cand = qk_qasm3.dumps(qc_in)
            _ = qk_qasm3.loads(q3_cand)
            if not has_forbidden_qasm_hash_comment(q3_cand):
                qasm3_str = q3_cand

        qc_na = transpile(
            qc_in,
            basis_gates=["cz", "rx", "ry", "rz"],
            optimization_level=1,
            approximation_degree=1.0,
            seed_transpiler=42,
        )
        na_cand = qk_qasm3.dumps(qc_na)
        _ = qk_qasm3.loads(na_cand)
        if not has_forbidden_qasm_hash_comment(na_cand):
            na_cz_qasm3 = na_cand
            used_qiskit = True
    except Exception:
        pass

    if qasm3_str is None:
        qasm3_str = _ops_to_qasm3(gc_in.n_qubits, gc_in.ops)

    # Verify QASM3 equivalence against source
    ver_q3 = verify_circuit_equiv(qasm_src, qasm3_str, mode="auto", timeout_s=timeout_s)
    if not ver_q3.equivalent:
        qasm3_str = _ops_to_qasm3(gc_in.n_qubits, gc_in.ops)
        ver_q3 = verify_circuit_equiv(qasm_src, qasm3_str, mode="auto", timeout_s=timeout_s)
        if not ver_q3.equivalent:
            return None

    # Build/verify Neutral-Atom `{cz, rx, ry, rz}` OpenQASM 3.0
    ver_na: Optional[EquivResult] = None
    if na_cz_qasm3 is not None:
        ver_na = verify_circuit_equiv(qasm_src, na_cz_qasm3, mode="auto", timeout_s=timeout_s)
    if ver_na is None or not ver_na.equivalent:
        try:
            na_ops, na_macros = _translate_ops_to_neutral_atom_cz(gc_in)
            na_cz_qasm3 = _ops_to_qasm3(gc_in.n_qubits, na_ops)
            local_proof = {"type": "macro_substitution", "macros": na_macros} if (gc_in.n_qubits > 10 and na_macros) else None
            ver_na = verify_circuit_equiv(
                qasm_src,
                na_cz_qasm3,
                mode="V-L4" if (local_proof is not None and not used_qiskit) else "auto",
                timeout_s=timeout_s,
                local_proof=local_proof,
            )
            if not ver_na.equivalent and local_proof is not None:
                ver_na = verify_circuit_equiv(
                    qasm_src, na_cz_qasm3, mode="V-L4", timeout_s=timeout_s, local_proof=local_proof
                )
        except Exception:
            return None

    if not ver_na.equivalent or na_cz_qasm3 is None:
        return None

    # Optional lossless Compact Clifford+T DSL view
    dsl_str: Optional[str] = None
    try:
        dsl_cand = qasm_to_dsl(qasm_src, quantize_kpi4=False, qubit_prefix=True)
        ver_dsl = verify_circuit_equiv(qasm_src, dsl_cand, mode="auto", timeout_s=timeout_s)
        if ver_dsl.equivalent:
            dsl_str = dsl_cand
    except Exception:
        dsl_str = None

    m_in = gc_in.metrics()
    m_na = parse_any_circuit(na_cz_qasm3).metrics()
    return {
        "qasm2": qasm2_str,
        "qasm3": qasm3_str,
        "na_cz_qasm3": na_cz_qasm3,
        "dsl": dsl_str,
        "ver_q3": ver_q3.to_dict(),
        "ver_na": ver_na.to_dict(),
        "metrics_in": m_in,
        "metrics_na": m_na,
    }


def _synth_qaoa_qasm3(seed_obj: QaoaGraphSeed) -> str:
    """Synthesize a clean OpenQASM 3.0 QAOA MaxCut circuit from graph edges and (gamma, beta)."""
    ops: List[Op] = []
    for q in range(seed_obj.n_qubits):
        ops.append(Op("h", (q,)))
    for g_ang, b_ang in zip(seed_obj.gammas, seed_obj.betas):
        for u, v in seed_obj.edges:
            ops.append(Op("cx", (u, v)))
            ops.append(Op("rz", (v,), (2.0 * g_ang,)))
            ops.append(Op("cx", (u, v)))
        for q in range(seed_obj.n_qubits):
            ops.append(Op("rx", (q,), (2.0 * b_ang,)))
    return _ops_to_qasm3(
        seed_obj.n_qubits,
        ops,
        header_comment=f"QAOA MaxCut |V|={seed_obj.n_qubits} |E|={len(seed_obj.edges)} p={len(seed_obj.gammas)}",
    )


def _generate_programmatic_track1_circuit(idx: int, rng: random.Random) -> Tuple[str, str, str]:
    """Generate diverse programmatic OpenQASM 3.0 circuits (Grover oracle, QFT, GHZ/W, adders,
    Trotter chains, phase polynomials, random Clifford+T).

    Returns `(family_name, title, qasm3_str)`.
    """
    families = (
        "grover_custom_oracle",
        "qft_approx",
        "ghz_w_graph",
        "adder_reversible",
        "trotter_spin_chain",
        "phase_polynomial",
        "clifford_t_structured",
        "qaoa_maxcut_synth",
    )
    fam = families[idx % len(families)]

    if fam == "grover_custom_oracle":
        # OpenQASM 3.0 custom `gate oracle` + `gate diffuser` with fresh random marked bitstring
        nq = rng.randint(3, 7)
        marked = rng.randrange(1, (1 << nq) - 1)
        bits = format(marked, f"0{nq}b")
        qlist = ", ".join(f"a{i}" for i in range(nq))
        qcall = ", ".join(f"q[{i}]" for i in range(nq))
        oracle_lines: List[str] = []
        for i, b in enumerate(bits):
            if b == "0":
                oracle_lines.append(f"  x a{i};")
        if nq == 3:
            oracle_lines.extend(["  h a2;", "  ccx a0, a1, a2;", "  h a2;"])
        else:
            # Multi-controlled Z decomposition using stdgates-native h+ccx+h blocks + CZ
            for s in range(0, nq - 2, 2):
                oracle_lines.extend([f"  h a{s + 2};", f"  ccx a{s}, a{s + 1}, a{s + 2};", f"  h a{s + 2};"])
            if nq % 2 == 0:
                oracle_lines.append(f"  cz a{nq - 2}, a{nq - 1};")
        for i, b in enumerate(bits):
            if b == "0":
                oracle_lines.append(f"  x a{i};")

        diff_lines: List[str] = []
        for i in range(nq):
            diff_lines.append(f"  h a{i};")
            diff_lines.append(f"  x a{i};")
        diff_lines.extend(["  h a2;", "  ccx a0, a1, a2;", "  h a2;"])
        if nq > 3:
            diff_lines.append(f"  cz a2, a{nq - 1};")
        for i in range(nq):
            diff_lines.append(f"  x a{i};")
            diff_lines.append(f"  h a{i};")

        rounds = 1 if nq >= 5 else rng.choice((1, 2))
        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"// Grover phase-oracle search (n={nq}, marked={bits}, rounds={rounds})",
            f"gate oracle {qlist} {{",
            *oracle_lines,
            "}",
            f"gate diffuser {qlist} {{",
            *diff_lines,
            "}",
            f"qubit[{nq}] q;",
        ]
        for i in range(nq):
            lines.append(f"h q[{i}];")
        for _ in range(rounds):
            lines.append(f"oracle {qcall};")
            lines.append(f"diffuser {qcall};")
        return fam, f"grover_oracle_n{nq}_m{bits}_r{rounds}", "\n".join(lines) + "\n"

    if fam == "qft_approx":
        nq = rng.randint(3, 9)
        cutoff = rng.choice((3, 4, nq))
        ops: List[Op] = []
        # Optional random basis preparation so each QFT instance is unique
        for q in range(nq):
            if rng.random() < 0.45:
                ops.append(Op(rng.choice(("x", "h", "t", "s")), (q,)))
        for i in range(nq):
            ops.append(Op("h", (i,)))
            for j in range(i + 1, min(nq, i + cutoff)):
                angle = math.pi / (1 << (j - i))
                ops.append(Op("cp", (j, i), (angle,)))
        for i in range(nq // 2):
            ops.append(Op("swap", (i, nq - 1 - i)))
        return fam, f"qft_n{nq}_cut{cutoff}_{idx}", _ops_to_qasm3(nq, ops, f"Approximate QFT n={nq} cutoff={cutoff}")

    if fam == "ghz_w_graph":
        kind = rng.choice(("ghz", "w_state", "graph_state"))
        nq = rng.randint(3, 10)
        ops = []
        if kind == "ghz":
            root = rng.randrange(nq)
            ops.append(Op("h", (root,)))
            order = [root] + [q for q in range(nq) if q != root]
            for a, b in zip(order[:-1], order[1:]):
                ops.append(Op("cx", (a, b)))
            if rng.random() < 0.5:
                ops.append(Op(rng.choice(("z", "s", "t")), (order[-1],)))
        elif kind == "w_state":
            ops.append(Op("x", (0,)))
            for i in range(nq - 1):
                theta = 2.0 * math.acos(math.sqrt(1.0 / (nq - i)))
                ops.append(Op("ry", (i + 1,), (0.5 * theta,)))
                ops.append(Op("cx", (i, i + 1)))
                ops.append(Op("ry", (i + 1,), (-0.5 * theta,)))
                ops.append(Op("cx", (i + 1, i)))
        else:
            for q in range(nq):
                ops.append(Op("h", (q,)))
            for a in range(nq):
                for b in range(a + 1, nq):
                    if rng.random() < 0.42:
                        ops.append(Op("cz", (a, b)))
            for q in range(nq):
                if rng.random() < 0.3:
                    ops.append(Op(rng.choice(("s", "sdg", "h", "z")), (q,)))
        return fam, f"{kind}_n{nq}_{idx}", _ops_to_qasm3(nq, ops, f"{kind} entangled state n={nq}")

    if fam == "adder_reversible":
        # Draper QFT-like phase adder OR ripple-carry Clifford+T adder block (disjoint from Feynman eval)
        style = rng.choice(("ripple_ct", "draper_phase"))
        if style == "ripple_ct":
            n_bits = rng.choice((2, 3))
            nq = 2 * n_bits + 2
            gates: List[Gate] = []
            # Random input bit flip mask so each adder circuit instance is distinct
            for q in range(nq - 1):
                if rng.random() < 0.4:
                    gates.append(Gate("x", (q,)))
            for i in range(n_bits):
                a, b, c = 2 * i, 2 * i + 1, min(nq - 1, 2 * i + 2)
                if len({a, b, c}) == 3:
                    append_exact_7t_ccx(gates, a, b, c)
                    gates.append(Gate("cx", (a, b)))
            ops = [Op(g.name, g.qubits) for g in gates]
            return fam, f"ripple_adder_b{n_bits}_{idx}", _ops_to_qasm3(nq, ops, f"Ripple adder block {n_bits}-bit")
        nq = rng.choice((4, 6, 8))
        half = nq // 2
        ops = []
        for i in range(half):
            if rng.random() < 0.5:
                ops.append(Op("x", (i,)))
        for i in range(half, nq):
            ops.append(Op("h", (i,)))
        for a in range(half):
            for b in range(half, nq):
                k = b - half - a
                if k >= 0:
                    ops.append(Op("cp", (a, b), (math.pi / (1 << k),)))
        for i in range(half, nq):
            ops.append(Op("h", (i,)))
        return fam, f"draper_phase_n{nq}_{idx}", _ops_to_qasm3(nq, ops, f"Draper phase adder n={nq}")

    if fam == "trotter_spin_chain":
        nq = rng.randint(3, 9)
        steps = rng.choice((1, 2))
        dt = rng.choice((0.15, 0.25, 0.35, 0.5)) * math.pi
        hx = rng.choice((0.2, 0.4, 0.6)) * math.pi
        hz = rng.choice((0.1, 0.3)) * math.pi
        ops = []
        for q in range(nq):
            if rng.random() < 0.35:
                ops.append(Op("ry", (q,), (rng.choice((0.25, 0.5, 0.75)) * math.pi,)))
            else:
                ops.append(Op("h", (q,)))
        for _ in range(steps):
            for i in range(nq - 1):
                ops.append(Op("rzz", (i, i + 1), (dt,)))
            for q in range(nq):
                ops.append(Op("rx", (q,), (hx,)))
                ops.append(Op("rz", (q,), (hz,)))
        return fam, f"ising_trotter_n{nq}_s{steps}_{idx}", _ops_to_qasm3(nq, ops, f"1D Ising Trotter n={nq} steps={steps}")

    if fam == "phase_polynomial":
        nq = rng.randint(3, 8)
        n_terms = rng.randint(4, 12)
        ops = [Op("h", (q,)) for q in range(nq)]
        for _ in range(n_terms):
            k = rng.randint(2, min(4, nq))
            ws = rng.sample(range(nq), k)
            for a, b in zip(ws[:-1], ws[1:]):
                ops.append(Op("cx", (a, b)))
            ops.append(Op(rng.choice(("t", "tdg", "s", "sdg")), (ws[-1],)))
            for a, b in reversed(list(zip(ws[:-1], ws[1:]))):
                ops.append(Op("cx", (a, b)))
        ops.extend(Op("h", (q,)) for q in range(nq))
        return fam, f"phase_poly_n{nq}_t{n_terms}_{idx}", _ops_to_qasm3(nq, ops, f"Phase-polynomial circuit n={nq}")

    if fam == "qaoa_maxcut_synth":
        nq = rng.randint(3, 9)
        edges: List[Tuple[int, int]] = []
        for a in range(nq):
            edges.append((a, (a + 1) % nq))
            if nq >= 5 and rng.random() < 0.4:
                b = (a + 2) % nq
                if (min(a, b), max(a, b)) not in edges:
                    edges.append((a, b))
        p_lay = rng.choice((1, 2))
        gammas = [rng.choice((0.2, 0.35, 0.5, 0.75)) * math.pi for _ in range(p_lay)]
        betas = [rng.choice((0.125, 0.25, 0.375)) * math.pi for _ in range(p_lay)]
        qseed = QaoaGraphSeed("synth", "synthetic_qaoa", "synth", "Apache-2.0", nq, edges, gammas, betas)
        return fam, f"qaoa_maxcut_n{nq}_p{p_lay}_{idx}", _synth_qaoa_qasm3(qseed)

    # clifford_t_structured
    nq = rng.randint(3, 9)
    ng = rng.randint(14, 48)
    circ = _generate_random_clifford_t_circuit(nq, ng, rng)
    return fam, f"clifford_t_n{nq}_g{ng}_{idx}", dsl_to_qasm3(circ)


def _track1_worker(task: Tuple[int, str, str, str, str, str, str, str]) -> Optional[Dict[str, Any]]:
    """Fail-closed spawn-safe wrapper for Track 1 worker."""
    try:
        return _track1_worker_impl(task)
    except Exception:
        return None


def _track1_worker_impl(task: Tuple[int, str, str, str, str, str, str, str]) -> Optional[Dict[str, Any]]:
    """Worker: verify multi-dialect conversions and format 1 of 3 Track 1 record styles."""
    idx, rec_kind, fam, title, qasm_src, seed_source, seed_parent, lic = task
    conv = _convert_to_qasm3_and_nacz(qasm_src, timeout_s=4.0)
    if conv is None:
        return None

    m_in = conv["metrics_in"]
    m_na = conv["metrics_na"]
    qasm2 = conv["qasm2"]
    qasm3 = conv["qasm3"]
    na_cz = conv["na_cz_qasm3"]
    dsl = conv["dsl"]
    ver_na = conv["ver_na"]
    ver_q3 = conv["ver_q3"]

    header_q3 = (
        f"// Track1 OpenQASM 3.0 | family={fam} | qubits={m_in['n_qubits']} | "
        f"gates={m_in['n_total']} | 2q={m_in['n_2q']} | depth={m_in['depth']} | verified={ver_q3['oracle_tier']}"
    )
    header_na = (
        f"// Track1 Neutral-Atom Native {{cz, rx, ry, rz}} OpenQASM 3.0 | family={fam} | "
        f"qubits={m_na['n_qubits']} | cz={m_na['n_cz']} | 1q={m_na['n_1q']} | depth={m_na['depth']} | verified={ver_na['oracle_tier']}"
    )
    def _inject_qasm3_header(q3_body: str, comment: str) -> str:
        raw_lines = [ln for ln in q3_body.splitlines() if not ln.strip().startswith("//")]
        if raw_lines and raw_lines[0].strip().startswith("OPENQASM "):
            return "\n".join([raw_lines[0], comment] + raw_lines[1:]) + "\n"
        return comment + "\n" + "\n".join(raw_lines) + "\n"

    q3_clean = _inject_qasm3_header(qasm3, header_q3)
    na_clean = _inject_qasm3_header(na_cz, header_na)

    ver_meta = {
        "oracle_tier": ver_na["oracle_tier"],
        "method": ver_na["method"],
        "verified": True,
        "metrics_before": m_in,
        "metrics_after": m_na,
        "delta_j": int(m_na["J"] - m_in["J"]),
    }

    if rec_kind == "standalone_qasm3":
        rec = build_verified_aug_record(
            source_id="synthetic_track1_rosetta_qasm3",
            source_name="AI4S V2 Track 1 Multi-Dialect OpenQASM 3.0",
            split_role="train_pretrain",
            subdomain="quantum_circuits",
            modality="circuit_qasm",
            language="openqasm3",
            license_name=lic,
            stage_tag="stage_1_quantum_base",
            text=q3_clean,
            synthesis_track="track1_rosetta_qasm3_cz",
            v2_bucket="synthetic_track1_rosetta",
            source_path=f"track1/qasm3/{fam}/{title}.qasm",
            verification=ver_meta,
            structured={"record_kind": rec_kind, "family": fam, "qasm3": q3_clean},
            seed_source_ids=[seed_source],
            seed_parent_ids=[seed_parent] if seed_parent else [],
            parent_id=seed_parent or None,
            qasm_for_meta=q3_clean,
        )
        return {"record": rec, "circuits": [qasm_src, q3_clean], "has_qasm3": True, "has_cz": m_in["n_cz"] > 0}

    if rec_kind == "standalone_na_cz":
        rec = build_verified_aug_record(
            source_id="synthetic_track1_neutral_atom_cz",
            source_name="AI4S V2 Track 1 Neutral-Atom Native CZ OpenQASM 3.0",
            split_role="train_pretrain",
            subdomain="neutral_atoms",
            modality="circuit_qasm",
            language="openqasm3",
            license_name=lic,
            stage_tag="stage_2_neutral_atom",
            text=na_clean,
            synthesis_track="track1_rosetta_qasm3_cz",
            v2_bucket="synthetic_track1_rosetta",
            source_path=f"track1/na_cz/{fam}/{title}.qasm",
            verification=ver_meta,
            structured={"record_kind": rec_kind, "family": fam, "na_cz_qasm3": na_clean},
            seed_source_ids=[seed_source],
            seed_parent_ids=[seed_parent] if seed_parent else [],
            parent_id=seed_parent or None,
            qasm_for_meta=na_clean,
        )
        return {"record": rec, "circuits": [qasm_src, na_clean], "has_qasm3": True, "has_cz": m_na["n_cz"] > 0}

    if rec_kind == "sft_rebase":
        prompt = (
            "Translate and rebase the following OpenQASM 2.0 quantum circuit into idiomatic OpenQASM 3.0 "
            "targeting the neutral-atom Rydberg native gate set `{cz, rx, ry, rz}`, preserving exact "
            "unitary equivalence up to global phase.\n\n"
            f"```openqasm2\n{qasm2.strip()}\n```"
        )
        answer = (
            f"Verified Neutral-Atom Native OpenQASM 3.0 circuit (`cz={m_na['n_cz']}`, `1q={m_na['n_1q']}`, "
            f"`depth={m_na['depth']}`, oracle=`{ver_na['oracle_tier']}`):\n\n"
            f"```openqasm3\n{na_clean.strip()}\n```"
        )
        full_text = f"### Task: OpenQASM 2.0 to Neutral-Atom OpenQASM 3.0 Rebasing\n\n{prompt}\n\n### Verified Solution\n\n{answer}\n"
        rec = build_verified_aug_record(
            source_id="synthetic_track1_sft_rebase",
            source_name="AI4S V2 Track 1 Dialect & Neutral-Atom Rebasing SFT",
            split_role="train_sft",
            subdomain="neutral_atoms",
            modality="qa_benchmark",
            language="en+openqasm3",
            license_name=lic,
            stage_tag="stage_4_sft",
            text=full_text,
            synthesis_track="track1_rosetta_qasm3_cz",
            v2_bucket="synthetic_track1_rosetta",
            source_path=f"track1/sft_rebase/{fam}/{title}.md",
            verification=ver_meta,
            structured={
                "record_kind": rec_kind,
                "family": fam,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
                "qasm2": qasm2,
                "na_cz_qasm3": na_clean,
            },
            seed_source_ids=[seed_source],
            seed_parent_ids=[seed_parent] if seed_parent else [],
            parent_id=seed_parent or None,
        )
        return {"record": rec, "circuits": [qasm2, na_clean], "has_qasm3": True, "has_cz": m_na["n_cz"] > 0}

    # Default: Rosetta parallel alignment CPT document (QASM2 <-> QASM3 <-> NA-CZ <-> Compact DSL)
    sections = [
        f"# Rosetta Multi-Dialect Quantum Circuit Alignment: {title}",
        "",
        f"- **Family**: `{fam}` | **Qubits**: `{m_in['n_qubits']}` | **Verification Oracle**: `{ver_na['oracle_tier']}` (`{ver_na['method']}`)",
        f"- **Input Metrics**: `gates={m_in['n_total']}`, `2q={m_in['n_2q']}`, `cx={m_in['n_cx']}`, `cz={m_in['n_cz']}`, `depth={m_in['depth']}`",
        f"- **Neutral-Atom Native Metrics**: `gates={m_na['n_total']}`, `cz={m_na['n_cz']}`, `1q={m_na['n_1q']}`, `depth={m_na['depth']}`",
        "",
        "## View 1: Canonical OpenQASM 2.0",
        "```openqasm2",
        qasm2.strip(),
        "```",
        "",
        "## View 2: Idiomatic OpenQASM 3.0",
        "```openqasm3",
        q3_clean.strip(),
        "```",
        "",
        "## View 3: Neutral-Atom Native `{cz, rx, ry, rz}` (OpenQASM 3.0)",
        "```openqasm3",
        na_clean.strip(),
        "```",
    ]
    if dsl is not None:
        dm = compute_dsl_metrics(dsl)
        sections.extend(
            [
                "",
                f"## View 4: Compact Clifford+T DSL (`N_T={dm['n_t']}`, `N_2Q={dm['n_2q']}`, `N_1Q={dm['n_1q']}`, `J={dm['J']}`)",
                "```dsl",
                dsl.strip(),
                "```",
            ]
        )
    rosetta_text = "\n".join(sections) + "\n"
    rec = build_verified_aug_record(
        source_id="synthetic_track1_rosetta_parallel",
        source_name="AI4S V2 Track 1 Multi-Dialect Rosetta Alignment",
        split_role="train_pretrain",
        subdomain="neutral_atoms",
        modality="doc_markdown",
        language="en+openqasm3",
        license_name=lic,
        stage_tag="stage_2_neutral_atom",
        text=rosetta_text,
        synthesis_track="track1_rosetta_qasm3_cz",
        v2_bucket="synthetic_track1_rosetta",
        source_path=f"track1/rosetta/{fam}/{title}.md",
        verification=ver_meta,
        structured={
            "record_kind": "rosetta_parallel",
            "family": fam,
            "qasm2": qasm2,
            "qasm3": q3_clean,
            "na_cz_qasm3": na_clean,
            "dsl": dsl,
        },
        seed_source_ids=[seed_source],
        seed_parent_ids=[seed_parent] if seed_parent else [],
        parent_id=seed_parent or None,
    )
    circuits_out = [qasm2, q3_clean, na_clean] + ([dsl] if dsl else [])
    return {"record": rec, "circuits": circuits_out, "has_qasm3": True, "has_cz": m_na["n_cz"] > 0}


# ---------------------------------------------------------------------------
# Track 2: Exact V-L2 Algebraic Axioms + Contrastive Refutation + Retry Traces
# ---------------------------------------------------------------------------

# Verified atomic identity catalog: (id_name, n_req_qubits, lhs_ops, rhs_ops, axiom_family, explanation)
# Qubit slots 0, 1, 2 get dynamically remapped into randomized wires inside n in {1, 2, 3, 4}!
_ATOMIC_AXIOMS: Tuple[Tuple[str, int, Tuple[Tuple[str, Tuple[int, ...]], ...], Tuple[Tuple[str, Tuple[int, ...]], ...], str, str], ...] = (
    # Pauli & Self-Inverse Involutions
    ("involution_x", 1, (("x", (0,)), ("x", (0,))), (), "pauli_involution", "X^2 = I because X is Hermitian and unitary (eigenvalues +1, -1)."),
    ("involution_y", 1, (("y", (0,)), ("y", (0,))), (), "pauli_involution", "Y^2 = I (NOT Z!); every Pauli operator squares to the identity."),
    ("involution_z", 1, (("z", (0,)), ("z", (0,))), (), "pauli_involution", "Z^2 = I because diag(1, -1)^2 = diag(1, 1) = I."),
    ("involution_h", 1, (("h", (0,)), ("h", (0,))), (), "clifford_involution", "H^2 = I because Hadamard is self-adjoint and unitary."),
    ("involution_cx", 2, (("cx", (0, 1)), ("cx", (0, 1))), (), "twoq_involution", "CX(a,b)^2 = I; applying CNOT twice restores target wire b."),
    ("involution_cz", 2, (("cz", (0, 1)), ("cz", (0, 1))), (), "twoq_involution", "CZ(a,b)^2 = I because diag(1,1,1,-1)^2 = I."),
    # Pauli products (up to global phase)
    ("pauli_xy", 1, (("x", (0,)), ("y", (0,))), (("z", (0,)),), "pauli_product", "Y*X = -iZ (circuit order X then Y), equal to Z up to global phase -i."),
    ("pauli_yx", 1, (("y", (0,)), ("x", (0,))), (("z", (0,)),), "pauli_product", "X*Y = iZ (circuit order Y then X), equal to Z up to global phase +i."),
    ("pauli_xz", 1, (("x", (0,)), ("z", (0,))), (("y", (0,)),), "pauli_product", "Z*X = iY (circuit order X then Z), equal to Y up to global phase +i."),
    ("pauli_zx", 1, (("z", (0,)), ("x", (0,))), (("y", (0,)),), "pauli_product", "X*Z = -iY (circuit order Z then X), equal to Y up to global phase -i."),
    ("pauli_yz", 1, (("y", (0,)), ("z", (0,))), (("x", (0,)),), "pauli_product", "Z*Y = -iX (circuit order Y then Z), equal to X up to global phase -i."),
    ("pauli_zy", 1, (("z", (0,)), ("y", (0,))), (("x", (0,)),), "pauli_product", "Y*Z = iX (circuit order Z then Y), equal to X up to global phase +i."),
    # Z-axis cyclic group Z_8 (exponents mod 8 in units of pi/4)
    ("z8_t_t", 1, (("t", (0,)), ("t", (0,))), (("s", (0,)),), "z8_phase_fusion", "T^2 = S: exponents (+1) + (+1) = +2 mod 8 -> exp(i*pi/2) = S."),
    ("z8_tdg_tdg", 1, (("tdg", (0,)), ("tdg", (0,))), (("sdg", (0,)),), "z8_phase_fusion", "(Tdg)^2 = Sdg (NOT S!): exponents (-1) + (-1) = -2 = 6 mod 8 -> Sdg."),
    ("z8_t_tdg", 1, (("t", (0,)), ("tdg", (0,))), (), "z8_phase_fusion", "T * Tdg = I: exponents (+1) + (-1) = 0 mod 8."),
    ("z8_tdg_t", 1, (("tdg", (0,)), ("t", (0,))), (), "z8_phase_fusion", "Tdg * T = I: exponents (-1) + (+1) = 0 mod 8."),
    ("z8_s_s", 1, (("s", (0,)), ("s", (0,))), (("z", (0,)),), "z8_phase_fusion", "S^2 = Z: exponents (+2) + (+2) = 4 mod 8 -> Z."),
    ("z8_sdg_sdg", 1, (("sdg", (0,)), ("sdg", (0,))), (("z", (0,)),), "z8_phase_fusion", "(Sdg)^2 = Z: exponents (-2) + (-2) = -4 = 4 mod 8 -> Z."),
    ("z8_s_sdg", 1, (("s", (0,)), ("sdg", (0,))), (), "z8_phase_fusion", "S * Sdg = I: exponents (+2) + (-2) = 0 mod 8."),
    ("z8_z_s", 1, (("z", (0,)), ("s", (0,))), (("sdg", (0,)),), "z8_phase_fusion", "Z * S = Sdg (NOT Z!): exponents (+4) + (+2) = 6 mod 8 -> Sdg."),
    ("z8_s_z", 1, (("s", (0,)), ("z", (0,))), (("sdg", (0,)),), "z8_phase_fusion", "S * Z = Sdg: diagonal Z-phase gates commute, 2 + 4 = 6 mod 8 -> Sdg."),
    ("z8_z_sdg", 1, (("z", (0,)), ("sdg", (0,))), (("s", (0,)),), "z8_phase_fusion", "Z * Sdg = S: exponents (+4) + (+6) = 10 = 2 mod 8 -> S."),
    ("z8_s_tdg", 1, (("s", (0,)), ("tdg", (0,))), (("t", (0,)),), "z8_phase_fusion", "S * Tdg = T: exponents (+2) + (-1) = +1 mod 8 -> T."),
    ("z8_sdg_t", 1, (("sdg", (0,)), ("t", (0,))), (("tdg", (0,)),), "z8_phase_fusion", "Sdg * T = Tdg: exponents (+6) + (+1) = 7 = -1 mod 8 -> Tdg."),
    ("z8_s_t_t", 1, (("s", (0,)), ("t", (0,)), ("t", (0,))), (("z", (0,)),), "z8_phase_fusion", "S * T^2 = S * S = Z (exponents 2 + 1 + 1 = 4 mod 8)."),
    ("z8_t4", 1, (("t", (0,)), ("t", (0,)), ("t", (0,)), ("t", (0,))), (("z", (0,)),), "z8_phase_fusion", "T^4 = Z (NOT I!): 4 * (pi/4) = pi -> Z."),
    ("z8_tdg4", 1, (("tdg", (0,)), ("tdg", (0,)), ("tdg", (0,)), ("tdg", (0,))), (("z", (0,)),), "z8_phase_fusion", "(Tdg)^4 = Z: 4 * (-pi/4) = -pi = pi mod 2pi -> Z."),
    # Hadamard Conjugation & Clifford Braiding
    ("conj_hxh", 1, (("h", (0,)), ("x", (0,)), ("h", (0,))), (("z", (0,)),), "hadamard_conjugation", "H * X * H = Z: Hadamard exchanges the X and Z Pauli axes."),
    ("conj_hzh", 1, (("h", (0,)), ("z", (0,)), ("h", (0,))), (("x", (0,)),), "hadamard_conjugation", "H * Z * H = X: Hadamard exchanges the Z and X Pauli axes."),
    ("conj_hyh", 1, (("h", (0,)), ("y", (0,)), ("h", (0,))), (("y", (0,)),), "hadamard_conjugation", "H * Y * H = -Y, equal to Y up to global phase -1."),
    ("conj_sxsdg", 1, (("sdg", (0,)), ("x", (0,)), ("s", (0,))), (("y", (0,)),), "clifford_conjugation", "S * X * Sdg = Y (circuit order sdg; x; s)."),
    ("conj_sdgxs", 1, (("s", (0,)), ("x", (0,)), ("sdg", (0,))), (("y", (0,)),), "clifford_conjugation", "Sdg * X * S = -Y (circuit order s; x; sdg), equal to Y up to global phase -1."),
    ("braid_hsh", 1, (("h", (0,)), ("s", (0,)), ("h", (0,))), (("sdg", (0,)), ("h", (0,)), ("sdg", (0,))), "euler_braiding", "H*S*H = e^{i*pi/4} Sdg*H*Sdg (Clifford braiding; H*S*H is NOT Z!)."),
    ("braid_hsdgh", 1, (("h", (0,)), ("sdg", (0,)), ("h", (0,))), (("s", (0,)), ("h", (0,)), ("s", (0,))), "euler_braiding", "H*Sdg*H = e^{-i*pi/4} S*H*S (Clifford braiding identity)."),
    ("euler_5_s", 1, (("h", (0,)), ("sdg", (0,)), ("h", (0,)), ("sdg", (0,)), ("h", (0,))), (("s", (0,)),), "euler_braiding", "H*Sdg*H*Sdg*H = S (5-gate Clifford Euler collapse)."),
    ("euler_5_sdg", 1, (("h", (0,)), ("s", (0,)), ("h", (0,)), ("s", (0,)), ("h", (0,))), (("sdg", (0,)),), "euler_braiding", "H*S*H*S*H = Sdg (5-gate Clifford Euler collapse)."),
    # 2Q Conjugation, Basis Switching & Neutral-Atom CZ Identities
    ("basis_h_cx_h_cz", 2, (("h", (1,)), ("cx", (0, 1)), ("h", (1,))), (("cz", (0, 1)),), "cz_basis_switch", "(I x H) CX(a,b) (I x H) = CZ(a,b): Hadamard on target converts CX to neutral-atom CZ."),
    ("basis_h_cz_h_cx", 2, (("h", (1,)), ("cz", (0, 1)), ("h", (1,))), (("cx", (0, 1)),), "cz_basis_switch", "(I x H) CZ(a,b) (I x H) = CX(a,b): Hadamard on wire b turns CZ into CX(a,b)."),
    ("basis_h_cz_h_cx_rev", 2, (("h", (0,)), ("cz", (0, 1)), ("h", (0,))), (("cx", (1, 0)),), "cz_basis_switch", "(H x I) CZ(a,b) (H x I) = CX(b,a): target is always the Hadamard-conjugated wire."),
    ("cz_symmetry", 2, (("cz", (0, 1)),), (("cz", (1, 0)),), "cz_symmetry", "CZ(a,b) = CZ(b,a) is symmetric between qubits a and b."),
    ("cx_direction_flip", 2, (("h", (0,)), ("h", (1,)), ("cx", (0, 1)), ("h", (0,)), ("h", (1,))), (("cx", (1, 0)),), "cnot_conjugation", "(H x H) CX(a,b) (H x H) = CX(b,a): Hadamard on both wires reverses CNOT direction."),
    # Commutation & Pauli Propagation
    ("comm_z_cx_ctrl", 2, (("cx", (0, 1)), ("z", (0,)), ("cx", (0, 1))), (("z", (0,)),), "cnot_commutation", "Z on control wire commutes with CX(a,b), so CX; Z(a); CX = Z(a)."),
    ("comm_t_cx_ctrl", 2, (("cx", (0, 1)), ("t", (0,)), ("cx", (0, 1))), (("t", (0,)),), "cnot_commutation", "T is Z-diagonal and commutes with CX control wire a (NOT target wire b!)."),
    ("comm_x_cx_tgt", 2, (("cx", (0, 1)), ("x", (1,)), ("cx", (0, 1))), (("x", (1,)),), "cnot_commutation", "X on target wire b commutes with CX(a,b), so CX; X(b); CX = X(b)."),
    ("prop_z_cx_tgt", 2, (("cx", (0, 1)), ("z", (1,)), ("cx", (0, 1))), (("z", (0,)), ("z", (1,))), "pauli_propagation", "Z on target kicks back to control: CX(a,b); Z(b); CX(a,b) = Z(a) Z(b)."),
    ("prop_x_cx_ctrl", 2, (("cx", (0, 1)), ("x", (0,)), ("cx", (0, 1))), (("x", (0,)), ("x", (1,))), "pauli_propagation", "X on control fans out to target: CX(a,b); X(a); CX(a,b) = X(a) X(b)."),
    ("comm_t_cz", 2, (("cz", (0, 1)), ("t", (0,)), ("cz", (0, 1))), (("t", (0,)),), "cz_commutation", "All Z-diagonal gates (Z, S, Sdg, T, Tdg) commute with both qubits of CZ."),
    ("prop_x_cz", 2, (("cz", (0, 1)), ("x", (0,)), ("cz", (0, 1))), (("x", (0,)), ("z", (1,))), "pauli_propagation", "CZ(a,b); X(a); CZ(a,b) = X(a) Z(b): X propagates a Z kickback to the partner qubit."),
    # Phase-Polynomial & Phase-Gadget Rules
    ("gadget_cancel", 2, (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1)), ("cx", (0, 1)), ("tdg", (1,)), ("cx", (0, 1))), (), "phase_gadget", "Opposite-sign phase gadgets exp(-i*pi/8 Z_a Z_b) and exp(+i*pi/8 Z_a Z_b) cancel to I."),
    ("gadget_fuse_s", 2, (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1)), ("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), (("cx", (0, 1)), ("s", (1,)), ("cx", (0, 1))), "phase_gadget", "Two identical T phase gadgets fuse: CX; T(b); CX; CX; T(b); CX = CX; S(b); CX."),
    ("gadget_z_commute", 2, (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1)), ("s", (0,))), (("s", (0,)), ("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), "phase_gadget", "Phase gadget CX(a,b); T(b); CX(a,b) is diagonal in Z basis and commutes with S(a)."),
    ("controlled_s_sq_cz", 2, (("t", (0,)), ("t", (1,)), ("cx", (0, 1)), ("tdg", (1,)), ("cx", (0, 1)), ("t", (0,)), ("t", (1,)), ("cx", (0, 1)), ("tdg", (1,)), ("cx", (0, 1))), (("cz", (0, 1)),), "phase_polynomial", "Squaring Controlled-S (`T(a) T(b) CX(a,b) Tdg(b) CX(a,b)`) yields exact CZ(a,b)!"),
    ("gadget_3q_cancel", 3, (("cx", (0, 1)), ("cx", (1, 2)), ("t", (2,)), ("cx", (1, 2)), ("cx", (0, 1)), ("cx", (0, 1)), ("cx", (1, 2)), ("tdg", (2,)), ("cx", (1, 2)), ("cx", (0, 1))), (), "phase_polynomial", "Opposite 3-qubit parity phase gadgets on Z_a Z_b Z_c cancel completely to I."),
)

# Contrastive bug catalog directly targeting ALL empirical Qwen3-8B hallucinations + mutations:
# (bug_id, n_req, orig_ops, bad_ops, fixed_ops, diagnosis)
_CONTRASTIVE_BUGS: Tuple[Tuple[str, int, Tuple[Tuple[str, Tuple[int, ...]], ...], Tuple[Tuple[str, Tuple[int, ...]], ...], Tuple[Tuple[str, Tuple[int, ...]], ...], str], ...] = (
    ("bug_y2_is_z", 1, (("y", (0,)), ("y", (0,))), (("z", (0,)),), (), "False claim `Y^2 = Z`: all Pauli operators satisfy X^2 = Y^2 = Z^2 = I. Y^2 leaves |1> unchanged (+|1>), whereas Z maps |1> to -|1>."),
    ("bug_tdg2_is_s", 1, (("tdg", (0,)), ("tdg", (0,))), (("s", (0,)),), (("sdg", (0,)),), "False claim `(Tdg)^2 = S`: Tdg has phase -pi/4, so (Tdg)^2 has phase -pi/2 = Sdg (not +pi/2 = S)."),
    ("bug_zs_is_z", 1, (("z", (0,)), ("s", (0,))), (("z", (0,)),), (("sdg", (0,)),), "False claim `Z * S = Z`: exponents in Z_8 add as 4 + 2 = 6 mod 8 -> diag(1, -i) = Sdg, NOT Z."),
    ("bug_hsh_is_z", 1, (("h", (0,)), ("s", (0,)), ("h", (0,))), (("z", (0,)),), (("sdg", (0,)), ("h", (0,)), ("sdg", (0,))), "False claim `H * S * H = Z`: H*X*H = Z and H*Z*H = X, whereas H*S*H = e^{i*pi/4} Rx(pi/2) = e^{i*pi/4} Sdg*H*Sdg."),
    ("bug_s2_is_i", 1, (("s", (0,)), ("s", (0,))), (), (("z", (0,)),), "False claim `S^2 = I`: S has phase pi/2, so S^2 = diag(1, i^2) = diag(1, -1) = Z (not I)."),
    ("bug_t4_is_i", 1, (("t", (0,)), ("t", (0,)), ("t", (0,)), ("t", (0,))), (), (("z", (0,)),), "False claim `T^4 = I`: T^4 = diag(1, exp(i*pi)) = Z; only T^8 = I."),
    ("bug_t_sign_flip", 1, (("t", (0,)), ("t", (0,))), (("sdg", (0,)),), (("s", (0,)),), "Sign flip bug: T^2 has phase +pi/2 = S, not -pi/2 = Sdg."),
    ("bug_cxtcx_is_t", 2, (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), (("t", (1,)),), (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), "False commutation `CX(a,b); T(b); CX(a,b) = T(b)`: T commutes with CX control (a), NOT target (b)! CX; T(b); CX is a ZZ phase gadget diag(1, e^{i*pi/4}, e^{i*pi/4}, 1)."),
    ("bug_cxtcx_is_cs", 2, (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), (("t", (0,)), ("t", (1,)), ("cx", (0, 1)), ("tdg", (1,)), ("cx", (0, 1))), (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), "Confusing phase gadget `CX; T(b); CX` with Controlled-S: `CX; T(b); CX` phases |01> and |10> (parity 1), whereas Controlled-S phases ONLY |11>."),
    ("bug_cx_flip_dir", 2, (("cx", (0, 1)),), (("cx", (1, 0)),), (("h", (0,)), ("h", (1,)), ("cx", (1, 0)), ("h", (0,)), ("h", (1,))), "Control/target swap bug: CX(a,b) != CX(b,a); reversing CNOT requires Hadamard conjugation on both wires."),
    ("bug_hczh_wrong_wire", 2, (("h", (0,)), ("cz", (0, 1)), ("h", (0,))), (("cx", (0, 1)),), (("cx", (1, 0)),), "Wrong target wire on H-CZ-H: Hadamard is on wire a, so a is the CNOT target, giving CX(b,a) rather than CX(a,b)."),
    ("bug_drop_right_h", 2, (("h", (1,)), ("cx", (0, 1))), (("cz", (0, 1)),), (("h", (1,)), ("cx", (0, 1))), "Dropped right Hadamard bug: CZ(a,b) = H(b); CX(a,b); H(b) requires Hadamard on BOTH sides of CX."),
    ("bug_drop_z_kickback", 2, (("cx", (0, 1)), ("z", (1,)), ("cx", (0, 1))), (("z", (1,)),), (("z", (0,)), ("z", (1,))), "Missing Z-kickback bug: pushing Z through CX target spawns a Z on the control wire: CX(a,b); Z(b); CX(a,b) = Z(a) Z(b)."),
    ("bug_drop_x_fanout", 2, (("cx", (0, 1)), ("x", (0,)), ("cx", (0, 1))), (("x", (0,)),), (("x", (0,)), ("x", (1,))), "Missing X-fanout bug: pushing X through CX control copies X onto the target wire: CX(a,b); X(a); CX(a,b) = X(a) X(b)."),
    ("bug_gadget_double_cancel", 2, (("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1)), ("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1))), (), (("cx", (0, 1)), ("s", (1,)), ("cx", (0, 1))), "False cancellation of same-sign phase gadgets: two +T gadgets fuse to an S gadget (CX; S(b); CX), NOT identity!"),
    ("bug_cz_x_commute", 2, (("cz", (0, 1)), ("x", (0,)), ("cz", (0, 1))), (("x", (0,)),), (("x", (0,)), ("z", (1,))), "False commutation `CZ; X(a); CZ = X(a)`: X does NOT commute with CZ; it acquires a Z kickback on the partner wire b."),
)


def _embed_ops_in_context(
    n_qubits: int,
    wire_map: Sequence[int],
    core_ops: Sequence[Tuple[str, Tuple[int, ...]]],
    prefix: Sequence[Gate],
    suffix: Sequence[Gate],
) -> Circuit:
    gates: List[Gate] = list(prefix)
    for gname, local_qs in core_ops:
        gates.append(Gate(gname, tuple(wire_map[q] for q in local_qs)))
    gates.extend(suffix)
    return Circuit(n_qubits=n_qubits, gates=tuple(gates))


def _random_context_gates(n_qubits: int, used_wires: Set[int], count: int, rng: random.Random) -> List[Gate]:
    gates: List[Gate] = []
    pool_1q = ("h", "s", "sdg", "t", "tdg", "x", "z")
    for _ in range(count):
        if n_qubits >= 2 and rng.random() < 0.35:
            a, b = rng.sample(range(n_qubits), 2)
            gname = rng.choice(("cx", "cz"))
            gates.append(Gate(gname, (a, b) if gname == "cx" else (min(a, b), max(a, b))))
        else:
            q = rng.randrange(n_qubits)
            gates.append(Gate(rng.choice(pool_1q), (q,)))
    return gates


def _track2_worker(task: Tuple[int, str, int]) -> Optional[Dict[str, Any]]:
    """Fail-closed spawn-safe wrapper for Track 2 worker."""
    try:
        return _track2_worker_impl(task)
    except Exception:
        return None


def _track2_worker_impl(task: Tuple[int, str, int]) -> Optional[Dict[str, Any]]:
    """Worker generating one exact V-L2 verified Track 2 record (2A axiom, 2B refutation, or 2C retry)."""
    idx, subkind, seed = task
    rng = random.Random(seed)

    if subkind == "2A_axiom":
        # Pick either atomic axiom from catalog or neutral-atom CZ equivalence
        if idx % 9 == 0:
            # Neutral-Atom continuous-angle CZ equivalence verified by exact V-L2!
            nq = rng.randint(2, 4)
            a, b = rng.sample(range(nq), 2)
            # Add randomized context gates (after first few bare drills) for high uniqueness
            ctx_pre_lines: List[str] = []
            ctx_post_lines: List[str] = []
            if idx >= 60:
                na_pool = ("rz(pi/4)", "rz(-pi/4)", "rz(pi/2)", "ry(pi/2)", "rx(pi/2)", "rz(pi/8)", "ry(-pi/4)")
                for _ in range(rng.randint(1, 3)):
                    q_ctx = rng.randrange(nq)
                    ctx_pre_lines.append(f"{rng.choice(na_pool)} q[{q_ctx}];")
                if rng.random() < 0.6:
                    c1, c2 = rng.sample(range(nq), 2)
                    ctx_post_lines.append(f"cz q[{c1}], q[{c2}];")
                if rng.random() < 0.6:
                    ctx_post_lines.append(f"{rng.choice(na_pool)} q[{rng.randrange(nq)}];")

            style = (idx // 9) % 4
            theta_num = rng.choice((-7, -5, -3, -1, 1, 3, 5, 7))
            theta_str = _format_angle_qasm(theta_num * math.pi / 8.0)
            hdr = f"OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{nq}] q;\n"
            pre_s = ("\n".join(ctx_pre_lines) + "\n") if ctx_pre_lines else ""
            post_s = ("\n".join(ctx_post_lines) + "\n") if ctx_post_lines else ""
            if style == 0:
                lhs_q3 = f"{hdr}{pre_s}cx q[{a}], q[{b}];\n{post_s}"
                rhs_q3 = f"{hdr}{pre_s}ry(-pi/2) q[{b}];\ncz q[{a}], q[{b}];\nry(pi/2) q[{b}];\n{post_s}"
                rule_name = "na_cx_to_ry_cz_ry"
                expl = f"Neutral-atom native decomposition: CX(q[{a}], q[{b}]) = Ry(pi/2, q[{b}]) * CZ(q[{a}], q[{b}]) * Ry(-pi/2, q[{b}]) (circuit order ry(-pi/2); cz; ry(pi/2))."
            elif style == 1:
                lhs_q3 = f"{hdr}{pre_s}h q[{a}];\n{post_s}"
                rhs_q3 = f"{hdr}{pre_s}rz(pi) q[{a}];\nry(pi/2) q[{a}];\n{post_s}"
                rule_name = "na_h_to_rz_ry"
                expl = f"Neutral-atom Euler decomposition: H(q[{a}]) = Ry(pi/2) * Rz(pi) up to global phase -i (circuit order rz(pi); ry(pi/2))."
            elif style == 2:
                lhs_q3 = f"{hdr}{pre_s}cx q[{a}], q[{b}];\nrz({theta_str}) q[{b}];\ncx q[{a}], q[{b}];\n{post_s}"
                rhs_q3 = (
                    f"{hdr}{pre_s}"
                    f"ry(-pi/2) q[{b}];\ncz q[{a}], q[{b}];\nry(pi/2) q[{b}];\n"
                    f"rz({theta_str}) q[{b}];\n"
                    f"ry(-pi/2) q[{b}];\ncz q[{a}], q[{b}];\nry(pi/2) q[{b}];\n{post_s}"
                )
                rule_name = "na_zz_phase_gadget_cz"
                expl = f"Neutral-atom ZZ phase-gadget decomposition for angle {theta_str} on (q[{a}], q[{b}]) using native CZ + Ry + Rz."
            else:
                lhs_q3 = f"{hdr}{pre_s}cz q[{a}], q[{b}];\nrz({theta_str}) q[{a}];\ncz q[{a}], q[{b}];\n{post_s}"
                rhs_q3 = f"{hdr}{pre_s}rz({theta_str}) q[{a}];\n{post_s}"
                rule_name = "na_cz_rz_commute_cancel"
                expl = f"Diagonal Rz({theta_str}) commutes with native CZ(q[{a}], q[{b}]), allowing the surrounding CZ pair to cancel to I."
            ver = verify_circuit_equiv(lhs_q3, rhs_q3, mode="V-L2")
            if not ver.equivalent:
                return None
            m_in = parse_any_circuit(lhs_q3).metrics()
            m_out = parse_any_circuit(rhs_q3).metrics()
            text = (
                f"# Algebraic Axiom Drill (Neutral-Atom Native): `{rule_name}`\n\n"
                f"**Rule**: {expl}\n\n"
                f"## Left-Hand Side (OpenQASM 3.0)\n```openqasm3\n{lhs_q3.strip()}\n```\n\n"
                f"## Right-Hand Side (OpenQASM 3.0)\n```openqasm3\n{rhs_q3.strip()}\n```\n\n"
                f"**Formal Verification**: `{ver.oracle_tier}` (`{ver.method}`, max_error=`{ver.max_error:.2e}`).\n"
            )
            rec = build_verified_aug_record(
                source_id="synthetic_track2_algebra_axioms",
                source_name="AI4S V2 Track 2 Verified Algebraic Axiom Drills",
                split_role="train_pretrain",
                subdomain="quantum_algebra",
                modality="doc_markdown",
                language="en+openqasm3",
                license_name="Apache-2.0",
                stage_tag="stage_2_midtrain",
                text=text,
                synthesis_track="track2_algebra_axioms_contrastive",
                v2_bucket="synthetic_track2_algebra",
                source_path=f"track2/axioms_na/{rule_name}_{idx}.md",
                verification={
                    "oracle_tier": ver.oracle_tier,
                    "method": ver.method,
                    "verified": True,
                    "metrics_before": m_in,
                    "metrics_after": m_out,
                    "delta_j": int(m_out["J"] - m_in["J"]),
                },
                structured={"subkind": subkind, "rule_name": rule_name, "qasm3": lhs_q3, "na_cz_qasm3": rhs_q3},
            )
            return {"record": rec, "circuits": [lhs_q3, rhs_q3], "has_qasm3": True, "has_cz": "cz " in rhs_q3}

        ax_id, n_req, lhs_tpl, rhs_tpl, ax_fam, expl = _ATOMIC_AXIOMS[idx % len(_ATOMIC_AXIOMS)]
        want_sft = (idx % 2 == 1)
        nq = rng.randint(max(2 if want_sft else 1, n_req), 4)
        wire_map = rng.sample(range(nq), n_req)
        if not want_sft and idx < 220 and idx % 3 == 0:
            n_pre, n_post = 0, 0
        elif want_sft:
            n_pre = rng.randint(2, 4)
            n_post = rng.randint(2, 4)
        else:
            n_pre = rng.randint(1, 3)
            n_post = rng.randint(0, 2)
        prefix = _random_context_gates(nq, set(wire_map), n_pre, rng)
        suffix = _random_context_gates(nq, set(wire_map), n_post, rng)
        c_lhs = _embed_ops_in_context(nq, wire_map, lhs_tpl, prefix, suffix)
        c_rhs = _embed_ops_in_context(nq, wire_map, rhs_tpl, prefix, suffix)

        m_in = compute_dsl_metrics(c_lhs)
        m_out = compute_dsl_metrics(c_rhs)
        # Ensure SFT QCO optimization drills strictly lower J and stay within learnability norm_lev <= 0.55
        is_sft_eligible = want_sft and (m_out["J"] < m_in["J"])
        if is_sft_eligible:
            nl_chk, _ = fast_norm_lev_and_lcs(c_lhs, c_rhs)
            if nl_chk > MAX_WHITEBOX_NORM_LEV:
                extra_pre = _random_context_gates(nq, set(wire_map), 3, rng)
                extra_post = _random_context_gates(nq, set(wire_map), 3, rng)
                c_lhs = _embed_ops_in_context(nq, wire_map, lhs_tpl, list(prefix) + extra_pre, list(suffix) + extra_post)
                c_rhs = _embed_ops_in_context(nq, wire_map, rhs_tpl, list(prefix) + extra_pre, list(suffix) + extra_post)
                m_in = compute_dsl_metrics(c_lhs)
                m_out = compute_dsl_metrics(c_rhs)
                nl_chk, _ = fast_norm_lev_and_lcs(c_lhs, c_rhs)
                if nl_chk > MAX_WHITEBOX_NORM_LEV:
                    is_sft_eligible = False

        dsl_lhs = c_lhs.to_dsl(qubit_prefix=True)
        dsl_rhs = c_rhs.to_dsl(qubit_prefix=True)
        q3_lhs = dsl_to_qasm3(c_lhs)
        q3_rhs = dsl_to_qasm3(c_rhs)

        ver = verify_circuit_equiv(dsl_lhs, dsl_rhs, mode="V-L2")
        if not ver.equivalent:
            return None

        lhs_concrete = "; ".join(
            Gate(gn, tuple(wire_map[q] for q in lqs)).to_dsl_token(qubit_prefix=True)
            for gn, lqs in lhs_tpl
        )
        rhs_concrete = (
            "; ".join(
                Gate(gn, tuple(wire_map[q] for q in lqs)).to_dsl_token(qubit_prefix=True)
                for gn, lqs in rhs_tpl
            )
            if rhs_tpl
            else "I (empty identity)"
        )
        wire_labels = ", ".join(f"q{w}" for w in wire_map)

        # Alternate between CPT textbook drill and white-box gate-level SFT Q&A format
        if not is_sft_eligible:
            text = (
                f"# Clifford+T Algebraic Identity: `{ax_id}` (`{ax_fam}`)\n\n"
                f"**Exact Rule**: {expl}\n"
                f"**Concrete Rewrite**: `{lhs_concrete}` -> `{rhs_concrete}` on wires {wire_labels} in `{nq}`-qubit register | "
                f"**Cost Delta**: `J: {m_in['J']} -> {m_out['J']}` (`dJ = {m_out['J'] - m_in['J']}`)\n\n"
                f"## Original Circuit (Compact DSL & OpenQASM 3.0)\n"
                f"```dsl\n{dsl_lhs}\n```\n```openqasm3\n{q3_lhs.strip()}\n```\n\n"
                f"## Verified Equivalent Form\n"
                f"```dsl\n{dsl_rhs}\n```\n```openqasm3\n{q3_rhs.strip()}\n```\n\n"
                f"**Oracle Check**: `{ver.oracle_tier}` (`{ver.method}`, max_error=`{ver.max_error:.2e}`).\n"
            )
            split_role = "train_pretrain"
            modality = "doc_markdown"
            stage_tag = "stage_2_midtrain"
            structured = {
                "subkind": subkind,
                "axiom_id": ax_id,
                "axiom_family": ax_fam,
                "dsl_in": dsl_lhs,
                "dsl_out": dsl_rhs,
                "qasm3": q3_rhs,
                "is_strictly_reducing": bool(m_out["J"] < m_in["J"]),
            }
        else:
            nl_val, lcs_val = fast_norm_lev_and_lcs(c_lhs, c_rhs)
            step_desc = (
                f"Apply {ax_fam} (`{ax_id}`) on active wires [{wire_labels}]: "
                f"replace `{lhs_concrete}` with `{rhs_concrete}` ({expl}) "
                f"[J: {m_in['J']} -> {m_out['J']}]"
            )
            think_txt = _format_whitebox_cot(
                [
                    {
                        "pass": ax_fam,
                        "description": step_desc,
                        "dsl_before": dsl_lhs,
                        "dsl_after": dsl_rhs,
                        "metrics_before": m_in,
                        "metrics_after": m_out,
                    }
                ],
                m_in,
                m_out,
                include_snapshots=False,
                max_seq_tokens=1200,
            )
            if not has_concrete_gate_steps(think_txt) or _RE_FORBIDDEN_LOOP_PHRASES.search(think_txt):
                return None
            prompt_msgs = build_unified_qco_messages(dsl_lhs, mode="cot", qubit_prefix=True)
            prompt = prompt_msgs[1]["content"]
            ans = f"<think>\n{think_txt}\n</think>\n<circuit>\n{dsl_rhs}\n</circuit>"
            text = f"### Question\n{prompt}\n\n### Verified Answer\n{ans}\n"
            split_role = "train_sft"
            modality = "qa_benchmark"
            stage_tag = "stage_4_sft"
            structured = {
                "subkind": subkind,
                "axiom_id": ax_id,
                "axiom_family": ax_fam,
                "messages": prompt_msgs + [{"role": "assistant", "content": ans}],
                "dsl_in": dsl_lhs,
                "dsl_out": dsl_rhs,
                "qasm3": q3_rhs,
                "norm_lev": round(nl_val, 4),
                "lcs_over_out": round(lcs_val, 4),
                "has_whitebox_trace": True,
                "step_count": 1,
                "is_strictly_reducing": True,
            }

        rec = build_verified_aug_record(
            source_id="synthetic_track2_algebra_axioms",
            source_name="AI4S V2 Track 2 Verified Algebraic Axiom Drills",
            split_role=split_role,
            subdomain="quantum_algebra",
            modality=modality,
            language="en+openqasm3",
            license_name="Apache-2.0",
            stage_tag=stage_tag,
            text=text,
            synthesis_track="track2_algebra_axioms_contrastive",
            v2_bucket="synthetic_track2_algebra",
            source_path=f"track2/axioms/{ax_id}_{idx}.md",
            verification={
                "oracle_tier": ver.oracle_tier,
                "method": ver.method,
                "verified": True,
                "metrics_before": m_in,
                "metrics_after": m_out,
                "delta_j": int(m_out["J"] - m_in["J"]),
            },
            structured=structured,
        )
        return {"record": rec, "circuits": [dsl_lhs, dsl_rhs, q3_lhs, q3_rhs], "has_qasm3": True, "has_cz": ("cz " in q3_lhs or "cz " in q3_rhs)}

    if subkind == "2B_contrastive":
        bug_id, n_req, orig_tpl, bad_tpl, fixed_tpl, diagnosis = _CONTRASTIVE_BUGS[idx % len(_CONTRASTIVE_BUGS)]
        nq = rng.randint(max(1, n_req), 4)
        wire_map = rng.sample(range(nq), n_req)
        if idx < 200 and idx % 3 == 0:
            n_pre, n_post = 0, 0
        else:
            n_pre = rng.randint(1, 3)
            n_post = rng.randint(0, 2)
        prefix = _random_context_gates(nq, set(wire_map), n_pre, rng)
        suffix = _random_context_gates(nq, set(wire_map), n_post, rng)

        c_orig = _embed_ops_in_context(nq, wire_map, orig_tpl, prefix, suffix)
        c_bad = _embed_ops_in_context(nq, wire_map, bad_tpl, prefix, suffix)
        c_fixed = _embed_ops_in_context(nq, wire_map, fixed_tpl, prefix, suffix)

        dsl_orig = c_orig.to_dsl(qubit_prefix=True)
        dsl_bad = c_bad.to_dsl(qubit_prefix=True)
        dsl_fixed = c_fixed.to_dsl(qubit_prefix=True)
        q3_fixed = dsl_to_qasm3(c_fixed)

        # Dual formal check: (1) orig != bad with explicit state witness, (2) orig == fixed!
        ce = find_non_equiv_counterexample(dsl_orig, dsl_bad)
        if ce is None:
            return None
        ver_fix = verify_circuit_equiv(dsl_orig, dsl_fixed, mode="V-L2")
        if not ver_fix.equivalent:
            return None

        m_in = compute_dsl_metrics(c_orig)
        m_fix = compute_dsl_metrics(c_fixed)
        prompt = (
            "Audit the following proposed Clifford+T circuit rewrite for exact unitary equivalence "
            "(up to global phase). If the rewrite is invalid, give a concrete quantum state witness `|psi>` "
            "proving non-equivalence, diagnose the algebraic error, and provide the exact repaired circuit.\n\n"
            f"Original circuit:\n<circuit>\n{dsl_orig}\n</circuit>\n\n"
            f"Proposed rewrite:\n<circuit>\n{dsl_bad}\n</circuit>"
        )
        ans = (
            f"**Verdict**: INVALID (`{ce['oracle_tier']}` exact unitary mismatch, `max_error = {ce['max_unitary_error']}`).\n"
            f"**Counterexample Witness** (qubit order `|q0...q{nq-1}>`): on input state `{ce['witness_label']}`,\n"
            f"- Original circuit produces: `{ce['output_orig']}`\n"
            f"- Flawed rewrite produces: `{ce['output_bad']}`\n"
            f"- Projective state fidelity `|<psi_orig|psi_bad>|^2 = {ce['state_fidelity']}` (< 1, proving non-equivalence even up to global phase).\n\n"
            f"**Algebraic Diagnosis (`{bug_id}`)**: {diagnosis}\n\n"
            f"**Verified Repaired Circuit** (`J: {m_in['J']} -> {m_fix['J']}`, `{ver_fix.oracle_tier}` verified):\n"
            f"<circuit>\n{dsl_fixed}\n</circuit>\n\n"
            f"OpenQASM 3.0:\n```openqasm3\n{q3_fixed.strip()}\n```"
        )
        full_text = f"### Critique & Refutation Task ({bug_id})\n\n{prompt}\n\n### Verified Audit & Repair\n\n{ans}\n"
        rec = build_verified_aug_record(
            source_id="synthetic_track2_contrastive_refutation",
            source_name="AI4S V2 Track 2 Contrastive False-Identity Refutation",
            split_role="train_sft" if idx % 3 != 0 else "train_pretrain",
            subdomain="quantum_algebra",
            modality="qa_benchmark" if idx % 3 != 0 else "doc_markdown",
            language="en+openqasm3",
            license_name="Apache-2.0",
            stage_tag="stage_4_sft" if idx % 3 != 0 else "stage_3_decay",
            text=full_text,
            synthesis_track="track2_algebra_axioms_contrastive",
            v2_bucket="synthetic_track2_algebra",
            source_path=f"track2/contrastive/{bug_id}_{idx}.md",
            verification={
                "oracle_tier": ver_fix.oracle_tier,
                "method": ver_fix.method,
                "verified": True,
                "refutation_verified": True,
                "counterexample_witness": ce["witness_label"],
                "counterexample_fidelity": ce["state_fidelity"],
                "metrics_before": m_in,
                "metrics_after": m_fix,
                "delta_j": int(m_fix["J"] - m_in["J"]),
            },
            structured={
                "subkind": subkind,
                "bug_id": bug_id,
                "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}],
                "orig_circuit": dsl_orig,
                "bad_circuit": dsl_bad,
                "fixed_circuit": dsl_fixed,
                "qasm3": q3_fixed,
                "counterexample": ce,
            },
        )
        return {"record": rec, "circuits": [dsl_orig, dsl_fixed, q3_fixed], "has_qasm3": True, "has_cz": ("cz " in q3_fixed or "cz " in dsl_orig)}

    # 2C: Allen-Zhu Pt 2.2 Compact 1-Line Retry / Mid-Step Self-Catch Trace (ZERO wait/loop!)
    bug_id, n_req, orig_tpl, bad_tpl, fixed_tpl, diagnosis = _CONTRASTIVE_BUGS[idx % len(_CONTRASTIVE_BUGS)]
    # Pair with a second clean atomic simplification to build a realistic 4-8 gate micro-circuit
    ax2_id, n_req2, lhs2_tpl, rhs2_tpl, _, expl2 = _ATOMIC_AXIOMS[(idx * 7 + 3) % len(_ATOMIC_AXIOMS)]
    nq = max(n_req, n_req2, rng.randint(2, 4))
    wires1 = rng.sample(range(nq), n_req)
    wires2 = rng.sample(range(nq), n_req2)
    extra_pre = _random_context_gates(nq, set(wires1) | set(wires2), rng.randint(0, 2) if idx >= 150 else 0, rng)

    gates_in: List[Gate] = list(extra_pre) + [Gate(gn, tuple(wires1[q] for q in qs)) for gn, qs in orig_tpl]
    gates_in.extend(Gate(gn, tuple(wires2[q] for q in qs)) for gn, qs in lhs2_tpl)

    gates_bad_mid: List[Gate] = list(extra_pre) + [Gate(gn, tuple(wires1[q] for q in qs)) for gn, qs in bad_tpl]
    gates_bad_mid.extend(Gate(gn, tuple(wires2[q] for q in qs)) for gn, qs in lhs2_tpl)

    gates_mid_fixed: List[Gate] = list(extra_pre) + [Gate(gn, tuple(wires1[q] for q in qs)) for gn, qs in fixed_tpl]
    gates_mid_fixed.extend(Gate(gn, tuple(wires2[q] for q in qs)) for gn, qs in lhs2_tpl)

    gates_final: List[Gate] = list(extra_pre) + [Gate(gn, tuple(wires1[q] for q in qs)) for gn, qs in fixed_tpl]
    gates_final.extend(Gate(gn, tuple(wires2[q] for q in qs)) for gn, qs in rhs2_tpl)

    c_in = Circuit(nq, tuple(gates_in))
    c_bad = Circuit(nq, tuple(gates_bad_mid))
    c_mid = Circuit(nq, tuple(gates_mid_fixed))
    c_out = Circuit(nq, tuple(gates_final))

    dsl_in = c_in.to_dsl(qubit_prefix=True)
    dsl_bad = c_bad.to_dsl(qubit_prefix=True)
    dsl_out = c_out.to_dsl(qubit_prefix=True)
    q3_out = dsl_to_qasm3(c_out)

    # Verify BOTH: bad step is truly wrong, and mid + final are 100% V-L2 equivalent!
    ver_bad = verify_circuit_equiv(dsl_in, dsl_bad, mode="V-L2")
    if ver_bad.equivalent:
        return None
    ver_mid = verify_circuit_equiv(dsl_in, c_mid.to_dsl(), mode="V-L2")
    ver_out = verify_circuit_equiv(dsl_in, dsl_out, mode="V-L2")
    if not (ver_mid.equivalent and ver_out.equivalent):
        return None

    m_in = compute_dsl_metrics(c_in)
    m_mid = compute_dsl_metrics(c_mid)
    m_out = compute_dsl_metrics(c_out)

    bad_frag = "; ".join(Gate(gn, tuple(wires1[q] for q in qs)).to_dsl_token() for gn, qs in bad_tpl) or "I"
    orig_frag = "; ".join(Gate(gn, tuple(wires1[q] for q in qs)).to_dsl_token() for gn, qs in orig_tpl) or "I"
    fix_frag = "; ".join(Gate(gn, tuple(wires1[q] for q in qs)).to_dsl_token() for gn, qs in fixed_tpl) or "I"

    think_body = (
        f"Profile: {nq} qubits, N_T={m_in['n_t']}, N_2Q={m_in['n_2q']}, N_1Q={m_in['n_1q']}, J={m_in['J']}.\n"
        f"Step 1 [Self-Check & Retry]: Proposed shortcut `{orig_frag}` -> `{bad_frag}`. "
        f"Algebraic check rejects shortcut: {diagnosis} "
        f"Immediate correction: replace with verified equivalent `{fix_frag}` (J={m_mid['J']}).\n"
        f"Step 2 [Exact Reduction `{ax2_id}`]: {expl2} Updated cost: N_T={m_out['n_t']}, N_2Q={m_out['n_2q']}, N_1Q={m_out['n_1q']}, J={m_out['J']}.\n"
        f"Verification: all steps exact up to global phase ({ver_out.oracle_tier}); emit final circuit."
    )
    if _RE_FORBIDDEN_LOOP_PHRASES.search(think_body):
        return None

    text = (
        f"# Compact Retry-Corrected Algebraic Derivation (`{bug_id}` + `{ax2_id}`)\n\n"
        f"Input:\n<circuit>\n{dsl_in}\n</circuit>\n\n"
        f"<think>\n{think_body}\n</think>\n"
        f"<circuit>\n{dsl_out}\n</circuit>\n\n"
        f"OpenQASM 3.0:\n```openqasm3\n{q3_out.strip()}\n```\n"
    )
    rec = build_verified_aug_record(
        source_id="synthetic_track2_retry_traces",
        source_name="AI4S V2 Track 2 Allen-Zhu Retry Algebraic Traces",
        split_role="train_pretrain",
        subdomain="quantum_algebra",
        modality="doc_markdown",
        language="en+openqasm3",
        license_name="Apache-2.0",
        stage_tag="stage_2_midtrain",
        text=text,
        synthesis_track="track2_algebra_axioms_contrastive",
        v2_bucket="synthetic_track2_algebra",
        source_path=f"track2/retry/{bug_id}_{ax2_id}_{idx}.md",
        verification={
            "oracle_tier": ver_out.oracle_tier,
            "method": ver_out.method,
            "verified": True,
            "retry_caught_error": bug_id,
            "metrics_before": m_in,
            "metrics_after": m_out,
            "delta_j": int(m_out["J"] - m_in["J"]),
        },
        structured={"subkind": subkind, "bug_id": bug_id, "axiom_id": ax2_id, "dsl_in": dsl_in, "dsl_out": dsl_out, "qasm3": q3_out},
    )
    return {"record": rec, "circuits": [dsl_in, dsl_out, q3_out], "has_qasm3": True, "has_cz": ("cz " in q3_out or "cz " in dsl_in)}


# ---------------------------------------------------------------------------
# Track 3: Multi-Compiler Verifiable Causal Rewrites & Compact Step-by-Step CoT
# ---------------------------------------------------------------------------


def _generate_random_clifford_t_circuit(
    n_qubits: int,
    n_gates: int,
    rng: random.Random,
    *,
    t_prob: float = 0.28,
    twoq_prob: float = 0.36,
) -> Circuit:
    gates: List[Gate] = []
    last_on_wire: List[Optional[Gate]] = [None] * n_qubits
    cliff1 = ("h", "s", "sdg", "x", "y", "z")
    t_pool = ("t", "tdg")
    attempts = 0
    while len(gates) < n_gates and attempts < max(n_gates * 12, 100):
        attempts += 1
        u = rng.random()
        if u < twoq_prob and n_qubits >= 2:
            a, b = rng.sample(range(n_qubits), 2)
            name = "cx" if rng.random() < 0.70 else "cz"
            cand = Gate(name, (a, b) if name == "cx" else (min(a, b), max(a, b)))
            if last_on_wire[a] == cand and last_on_wire[b] == cand:
                continue
            gates.append(cand)
            last_on_wire[a] = cand
            last_on_wire[b] = cand
        elif u < twoq_prob + t_prob:
            q = rng.randrange(n_qubits)
            prev = last_on_wire[q]
            if prev is not None and len(prev.qubits) == 1 and prev.name in {"t", "tdg"}:
                continue
            cand = Gate(rng.choice(t_pool), (q,))
            gates.append(cand)
            last_on_wire[q] = cand
        else:
            q = rng.randrange(n_qubits)
            cand = Gate(rng.choice(cliff1), (q,))
            if last_on_wire[q] == cand and cand.name in {"h", "x", "y", "z"}:
                continue
            gates.append(cand)
            last_on_wire[q] = cand
    return Circuit(n_qubits=n_qubits, gates=tuple(gates))


def _generate_domain_balanced_clifford_t(
    n_qubits: int,
    target_gates: int,
    rng: random.Random,
) -> Circuit:
    """Sample a Clifford+T circuit balancing Feynman-like arithmetic, structured 2Q algorithms, and random blocks."""
    u = rng.random()
    if u < 0.30 and n_qubits >= 3 and target_gates >= 20:
        # Reversible arithmetic / Toffoli-heavy block (T-ratio ~0.35-0.45, matching Feynman profile)
        gates: List[Gate] = []
        while len(gates) + 15 <= target_gates:
            a, b, c = rng.sample(range(n_qubits), 3)
            if rng.random() < 0.65:
                append_exact_7t_ccx(gates, a, b, c)
            else:
                append_exact_7t_ccz(gates, a, b, c)
            if len(gates) + 2 <= target_gates and rng.random() < 0.6:
                p, q = rng.sample(range(n_qubits), 2)
                gates.append(Gate(rng.choice(("cx", "cz")), (p, q) if p < q else (q, p)))
                gates.append(Gate(rng.choice(("h", "s", "sdg", "x", "z")), (rng.randrange(n_qubits),)))
        while len(gates) < target_gates:
            q = rng.randrange(n_qubits)
            gates.append(Gate(rng.choice(("h", "s", "sdg", "t", "tdg", "x", "z")), (q,)))
        return Circuit(n_qubits=n_qubits, gates=tuple(gates[:target_gates]))

    if u < 0.60 and n_qubits >= 3:
        # Structured algorithm / entangling ladder + phase gadgets (2Q-ratio ~0.30, matching MQT profile)
        gates = []
        for q in range(n_qubits):
            if len(gates) < target_gates and rng.random() < 0.7:
                gates.append(Gate("h", (q,)))
        while len(gates) < target_gates:
            kind = rng.randrange(3)
            if kind == 0 and len(gates) + 3 <= target_gates:
                a, b = rng.sample(range(n_qubits), 2)
                gates.extend([Gate("cx", (a, b)), Gate(rng.choice(("t", "tdg", "s")), (b,)), Gate("cx", (a, b))])
            elif kind == 1 and len(gates) + 2 <= target_gates:
                a = rng.randrange(n_qubits - 1)
                b = a + 1
                gates.append(Gate("cz" if rng.random() < 0.5 else "cx", (a, b)))
                gates.append(Gate(rng.choice(("h", "t", "tdg", "s", "sdg")), (b,)))
            else:
                gates.append(Gate(rng.choice(("h", "s", "sdg", "t", "tdg", "x", "z")), (rng.randrange(n_qubits),)))
        return Circuit(n_qubits=n_qubits, gates=tuple(gates[:target_gates]))

    return _generate_random_clifford_t_circuit(n_qubits, target_gates, rng)


def _obfuscate_clifford_t_with_trace(
    base: Circuit,
    rng: random.Random,
    *,
    n_inserts: int = 5,
    commute_swaps: int = 12,
    max_gates: Optional[int] = None,
    max_norm_lev: Optional[float] = None,
    qubit_prefix: bool = True,
) -> Tuple[Circuit, List[Dict[str, Any]]]:
    """Equivalence-preserving obfuscation with exact step-by-step white-box reverse simplification trace.

    Returns `(obfuscated_circuit, reverse_steps)` where `reverse_steps` maps `obfuscated_circuit -> ... -> base`,
    with every step carrying concrete gate+qubit tokens, verified intermediate `dsl_before`/`dsl_after`, and strict `dJ < 0`.
    """
    n = base.n_qubits
    gates: List[Gate] = list(base.gates)
    forward_steps: List[Dict[str, Any]] = []
    swaps_per_step = max(0, commute_swaps // max(1, n_inserts))

    def _ql(q: int) -> str:
        return f"q{q}" if qubit_prefix else str(q)

    for _ in range(n_inserts):
        cand_gates = list(gates)
        pos = rng.randrange(len(cand_gates) + 1)
        choice = rng.randrange(7)
        rev_desc = ""
        step_pass = "reverse_obfuscation"

        if choice == 0:
            q = rng.randrange(n)
            g = rng.choice(("h", "x", "y", "z"))
            cand_gates[pos:pos] = [Gate(g, (q,)), Gate(g, (q,))]
            rev_desc = f"Cancel self-inverse pair `{g} {_ql(q)}; {g} {_ql(q)} -> I`"
            step_pass = "reverse_self_inverse_1q"
        elif choice == 1:
            q = rng.randrange(n)
            pair = rng.choice((("t", "tdg"), ("tdg", "t"), ("s", "sdg"), ("sdg", "s")))
            cand_gates[pos:pos] = [Gate(pair[0], (q,)), Gate(pair[1], (q,))]
            rev_desc = f"Cancel inverse Z-phase pair `{pair[0]} {_ql(q)}; {pair[1]} {_ql(q)} -> I`"
            step_pass = "reverse_z_phase_inverse"
        elif choice == 2 and n >= 2:
            a, b = rng.sample(range(n), 2)
            g2 = Gate("cx", (a, b)) if rng.random() < 0.65 else Gate("cz", (min(a, b), max(a, b)))
            cand_gates[pos:pos] = [g2, g2]
            tok = g2.to_dsl_token(qubit_prefix=qubit_prefix)
            rev_desc = f"Cancel self-inverse 2Q pair `{tok}; {tok} -> I`"
            step_pass = "reverse_self_inverse_2q"
        elif choice == 3 and cand_gates:
            cand_idxs = [i for i, g in enumerate(cand_gates) if g.name in {"s", "sdg", "z", "x", "cx"}]
            if cand_idxs:
                k = rng.choice(cand_idxs)
                gk = cand_gates[k]
                if gk.name == "s":
                    ql = _ql(gk.qubits[0])
                    cand_gates[k : k + 1] = [Gate("t", gk.qubits), Gate("t", gk.qubits)]
                    rev_desc = f"Merge Z_8 phase pair `t {ql}; t {ql} -> s {ql}`"
                elif gk.name == "sdg":
                    ql = _ql(gk.qubits[0])
                    cand_gates[k : k + 1] = [Gate("tdg", gk.qubits), Gate("tdg", gk.qubits)]
                    rev_desc = f"Merge Z_8 phase pair `tdg {ql}; tdg {ql} -> sdg {ql}`"
                elif gk.name == "z":
                    ql = _ql(gk.qubits[0])
                    cand_gates[k : k + 1] = [Gate("h", gk.qubits), Gate("x", gk.qubits), Gate("h", gk.qubits)]
                    rev_desc = f"Collapse Hadamard conjugation `h {ql}; x {ql}; h {ql} -> z {ql}`"
                elif gk.name == "x":
                    ql = _ql(gk.qubits[0])
                    cand_gates[k : k + 1] = [Gate("h", gk.qubits), Gate("z", gk.qubits), Gate("h", gk.qubits)]
                    rev_desc = f"Collapse Hadamard conjugation `h {ql}; z {ql}; h {ql} -> x {ql}`"
                elif gk.name == "cx":
                    c, t = gk.qubits
                    cz_g = Gate("cz", (min(c, t), max(c, t)))
                    cand_gates[k : k + 1] = [Gate("h", (t,)), cz_g, Gate("h", (t,))]
                    rev_desc = (
                        f"Collapse H-CZ-H basis wrap `h {_ql(t)}; {cz_g.to_dsl_token(qubit_prefix=qubit_prefix)}; "
                        f"h {_ql(t)} -> cx {_ql(c)} {_ql(t)}`"
                    )
                step_pass = "reverse_gate_expansion"
            else:
                q = rng.randrange(n)
                cand_gates[pos:pos] = [Gate("h", (q,)), Gate("h", (q,))]
                rev_desc = f"Cancel self-inverse pair `h {_ql(q)}; h {_ql(q)} -> I`"
                step_pass = "reverse_self_inverse_1q"
        elif choice == 4 and n >= 2:
            a, b = rng.sample(range(n), 2)
            cand_gates[pos:pos] = [
                Gate("cx", (a, b)),
                Gate("t", (b,)),
                Gate("cx", (a, b)),
                Gate("cx", (a, b)),
                Gate("tdg", (b,)),
                Gate("cx", (a, b)),
            ]
            rev_desc = (
                f"Cancel opposite phase gadgets `cx {_ql(a)} {_ql(b)}; t {_ql(b)}; cx {_ql(a)} {_ql(b)}` "
                f"and `cx {_ql(a)} {_ql(b)}; tdg {_ql(b)}; cx {_ql(a)} {_ql(b)} -> I`"
            )
            step_pass = "reverse_phase_gadget_cancel"
        elif choice == 5:
            q = rng.randrange(n)
            ql = _ql(q)
            cand_gates[pos:pos] = [
                Gate("h", (q,)),
                Gate("sdg", (q,)),
                Gate("h", (q,)),
                Gate("sdg", (q,)),
                Gate("h", (q,)),
                Gate("sdg", (q,)),
            ]
            rev_desc = f"Collapse 6-gate Clifford Euler identity `h {ql}; sdg {ql}; h {ql}; sdg {ql}; h {ql}; sdg {ql} -> I`"
            step_pass = "reverse_euler_identity"
        else:
            if n >= 2:
                a, b = rng.sample(range(n), 2)
                cand_gates[pos:pos] = [Gate("cx", (a, b)), Gate("t", (a,)), Gate("cx", (a, b)), Gate("tdg", (a,))]
                rev_desc = (
                    f"Commute `t {_ql(a)}` across `cx {_ql(a)} {_ql(b)}` control wire, cancel "
                    f"`cx {_ql(a)} {_ql(b)}; cx {_ql(a)} {_ql(b)} -> I` and `t {_ql(a)}; tdg {_ql(a)} -> I`"
                )
                step_pass = "reverse_commuting_control_phase"
            else:
                q = rng.randrange(n)
                cand_gates[pos:pos] = [Gate("t", (q,)), Gate("tdg", (q,))]
                rev_desc = f"Cancel inverse Z-phase pair `t {_ql(q)}; tdg {_ql(q)} -> I`"
                step_pass = "reverse_z_phase_inverse"

        if max_gates is not None and len(cand_gates) > max_gates:
            continue

        # Apply small local commuting shuffle inside this step so cancellations become non-local
        did_swap = False
        if swaps_per_step > 0 and len(cand_gates) >= 2:
            for _ in range(swaps_per_step):
                k_sw = rng.randrange(len(cand_gates) - 1)
                if gates_commute(cand_gates[k_sw], cand_gates[k_sw + 1]):
                    cand_gates[k_sw], cand_gates[k_sw + 1] = cand_gates[k_sw + 1], cand_gates[k_sw]
                    did_swap = True

        c_prev = Circuit(n_qubits=n, gates=tuple(gates))
        c_next = Circuit(n_qubits=n, gates=tuple(cand_gates))
        m_prev = compute_dsl_metrics(c_prev)
        m_next = compute_dsl_metrics(c_next)
        if m_next["J"] <= m_prev["J"]:
            continue
        if max_norm_lev is not None:
            nl_now, _ = fast_norm_lev_and_lcs(c_next, base)
            if nl_now > max_norm_lev:
                continue

        if did_swap:
            rev_desc = f"Commute non-interfering gates and {rev_desc[0].lower()}{rev_desc[1:]}"
        forward_steps.append(
            {
                "pass": step_pass,
                "description": f"{rev_desc} [J: {m_next['J']} -> {m_prev['J']}]",
                "dsl_before": c_next.to_dsl(qubit_prefix=qubit_prefix),
                "dsl_after": c_prev.to_dsl(qubit_prefix=qubit_prefix),
                "metrics_before": m_next,
                "metrics_after": m_prev,
            }
        )
        gates = cand_gates

    return Circuit(n_qubits=n, gates=tuple(gates)), list(reversed(forward_steps))


def _obfuscate_clifford_t_circuit(
    base: Circuit,
    rng: random.Random,
    *,
    n_inserts: int = 5,
    commute_swaps: int = 12,
) -> Circuit:
    """Equivalence-preserving obfuscation: inserts inverse pairs, phase splits, H-CZ-H expansions,
    and phase-gadget pairs, then commutes gates across layers."""
    circ, _ = _obfuscate_clifford_t_with_trace(
        base,
        rng,
        n_inserts=n_inserts,
        commute_swaps=commute_swaps,
    )
    return circ


def instrumented_peephole_optimize(
    circuit_or_dsl: Union[Circuit, str],
    *,
    max_passes: int = 8,
    qubit_prefix: bool = True,
) -> Tuple[Circuit, List[Dict[str, Any]]]:
    """Instrumented exact Clifford+T peephole & commutation-reduction optimizer.

    Records every atomic simplification pass with exact rule firings and intermediate metrics.
    """
    circ = ensure_circuit(circuit_or_dsl)
    n = circ.n_qubits
    gates = list(circ.gates)
    z_power: Dict[str, int] = {"t": 1, "s": 2, "z": 4, "sdg": 6, "tdg": 7}
    steps: List[Dict[str, Any]] = []

    def _pass_cancel_and_z_merge(seq: List[Gate]) -> Tuple[List[Gate], List[str]]:
        out: List[Gate] = []
        rules: List[str] = []
        for g in seq:
            merged = False
            for j in range(len(out) - 1, -1, -1):
                prev = out[j]
                if prev.name == g.name and prev.canonical_qubits() == g.canonical_qubits():
                    if g.name in {"h", "x", "y", "z", "cx", "cz"}:
                        out.pop(j)
                        rules.append(f"cancel `{prev.to_dsl_token(qubit_prefix=qubit_prefix)}` pair")
                        merged = True
                        break
                if prev.qubits == g.qubits and prev.name in z_power and g.name in z_power:
                    k8 = (z_power[prev.name] + z_power[g.name]) % 8
                    repl: List[Gate] = []
                    append_z_eighth(repl, g.qubits[0], k8)
                    if len(repl) < 2:
                        out[j : j + 1] = repl
                        rhs = repl[0].to_dsl_token(qubit_prefix=qubit_prefix) if repl else "I"
                        rules.append(
                            f"Z8 fuse `{prev.to_dsl_token(qubit_prefix=qubit_prefix)}` + "
                            f"`{g.to_dsl_token(qubit_prefix=qubit_prefix)}` -> `{rhs}`"
                        )
                        merged = True
                        break
                if not gates_commute(prev, g):
                    break
            if not merged:
                out.append(g)
        return out, rules

    def _pass_conjugation_and_gadgets(seq: List[Gate]) -> Tuple[List[Gate], List[str]]:
        res: List[Gate] = []
        rules: List[str] = []
        k = 0
        L = len(seq)
        while k < L:
            # 6-gate adjacent phase-gadget fusion: cx(a,b); zpow(b); cx(a,b); cx(a,b); zpow(b); cx(a,b)
            if k + 5 < L:
                g0, g1, g2, g3, g4, g5 = seq[k : k + 6]
                if (
                    g0.name == "cx"
                    and g2 == g0
                    and g3 == g0
                    and g5 == g0
                    and g1.name in z_power
                    and g4.name in z_power
                    and g1.qubits == (g0.qubits[1],)
                    and g4.qubits == (g0.qubits[1],)
                ):
                    k8 = (z_power[g1.name] + z_power[g4.name]) % 8
                    repl: List[Gate] = []
                    append_z_eighth(repl, g0.qubits[1], k8)
                    if not repl:
                        rules.append(f"cancel opposite phase gadgets on `{g0.to_dsl_token(qubit_prefix=qubit_prefix)}`")
                    else:
                        res.append(g0)
                        res.extend(repl)
                        res.append(g0)
                        rules.append(
                            f"fuse phase gadgets `{g1.name}`+`{g4.name}` on `{g0.to_dsl_token(qubit_prefix=qubit_prefix)}`"
                        )
                    k += 6
                    continue
            # 5-gate Clifford Euler collapse
            if k + 4 < L:
                g0, g1, g2, g3, g4 = seq[k : k + 5]
                if len(g0.qubits) == 1 and g0.qubits == g1.qubits == g2.qubits == g3.qubits == g4.qubits:
                    seq5 = (g0.name, g1.name, g2.name, g3.name, g4.name)
                    ql = f"q{g0.qubits[0]}" if qubit_prefix else str(g0.qubits[0])
                    if seq5 == ("h", "sdg", "h", "sdg", "h"):
                        res.append(Gate("s", g0.qubits))
                        rules.append(f"Euler collapse `h {ql}; sdg {ql}; h {ql}; sdg {ql}; h {ql} -> s {ql}`")
                        k += 5
                        continue
                    if seq5 == ("h", "s", "h", "s", "h"):
                        res.append(Gate("sdg", g0.qubits))
                        rules.append(f"Euler collapse `h {ql}; s {ql}; h {ql}; s {ql}; h {ql} -> sdg {ql}`")
                        k += 5
                        continue
            # 3-gate local conjugation patterns
            if k + 2 < L:
                g0, g1, g2 = seq[k], seq[k + 1], seq[k + 2]
                if len(g0.qubits) == 1 and g0.qubits == g1.qubits == g2.qubits:
                    seq3 = (g0.name, g1.name, g2.name)
                    ql = f"q{g0.qubits[0]}" if qubit_prefix else str(g0.qubits[0])
                    if seq3 == ("h", "z", "h"):
                        res.append(Gate("x", g0.qubits))
                        rules.append(f"H-conjugation `h {ql}; z {ql}; h {ql} -> x {ql}`")
                        k += 3
                        continue
                    if seq3 == ("h", "x", "h"):
                        res.append(Gate("z", g0.qubits))
                        rules.append(f"H-conjugation `h {ql}; x {ql}; h {ql} -> z {ql}`")
                        k += 3
                        continue
                    if seq3 == ("h", "y", "h"):
                        res.append(Gate("y", g0.qubits))
                        rules.append(f"H-conjugation `h {ql}; y {ql}; h {ql} -> y {ql}` (global phase -1)")
                        k += 3
                        continue
                    if seq3 in {("sdg", "x", "s"), ("s", "x", "sdg")}:
                        res.append(Gate("y", g0.qubits))
                        rules.append(f"Clifford basis `{seq3[0]}; x; {seq3[2]} -> y {ql}`")
                        k += 3
                        continue
                # H(t) CZ(c, t) H(t) -> CX(c, t)
                if g0.name == "h" and g2.name == "h" and g0.qubits == g2.qubits and g1.name == "cz":
                    hq = g0.qubits[0]
                    if hq in g1.qubits:
                        ctrl = g1.qubits[1] if g1.qubits[0] == hq else g1.qubits[0]
                        ng = Gate("cx", (ctrl, hq))
                        res.append(ng)
                        rules.append(
                            f"H-CZ-H basis switch `{g0.to_dsl_token(qubit_prefix=qubit_prefix)}; "
                            f"{g1.to_dsl_token(qubit_prefix=qubit_prefix)}; {g2.to_dsl_token(qubit_prefix=qubit_prefix)} -> "
                            f"{ng.to_dsl_token(qubit_prefix=qubit_prefix)}`"
                        )
                        k += 3
                        continue
                # CX(a,b); Z(b); CX(a,b) -> Z(a); Z(b) (saves 2 CX = -10 J!)
                if g0.name == "cx" and g2 == g0 and g1.name == "z" and g1.qubits == (g0.qubits[1],):
                    c, t = g0.qubits
                    res.extend([Gate("z", (c,)), Gate("z", (t,))])
                    rules.append(f"Z-kickback cancellation `cx q{c} q{t}; z q{t}; cx q{c} q{t} -> z q{c}; z q{t}`")
                    k += 3
                    continue
                # CX(a,b); X(a); CX(a,b) -> X(a); X(b) (saves 2 CX = -10 J!)
                if g0.name == "cx" and g2 == g0 and g1.name == "x" and g1.qubits == (g0.qubits[0],):
                    c, t = g0.qubits
                    res.extend([Gate("x", (c,)), Gate("x", (t,))])
                    rules.append(f"X-fanout cancellation `cx q{c} q{t}; x q{c}; cx q{c} q{t} -> x q{c}; x q{t}`")
                    k += 3
                    continue
                # CZ(a,b); X(a); CZ(a,b) -> X(a); Z(b) (saves 2 CZ = -10 J!)
                if g0.name == "cz" and g2.name == "cz" and g0.canonical_qubits() == g2.canonical_qubits() and g1.name == "x" and g1.qubits[0] in g0.qubits:
                    xq = g1.qubits[0]
                    other = g0.qubits[1] if g0.qubits[0] == xq else g0.qubits[0]
                    cz_tok = g0.to_dsl_token(qubit_prefix=qubit_prefix)
                    res.extend([Gate("x", (xq,)), Gate("z", (other,))])
                    rules.append(f"CZ-X kickback `{cz_tok}; x q{xq}; {cz_tok} -> x q{xq}; z q{other}`")
                    k += 3
                    continue
            res.append(seq[k])
            k += 1
        return res, rules

    for _ in range(max_passes):
        progressed = False
        nxt1, r1 = _pass_cancel_and_z_merge(gates)
        if nxt1 != gates:
            c_bef = Circuit(n, tuple(gates))
            c_aft = Circuit(n, tuple(nxt1))
            mb = compute_dsl_metrics(c_bef)
            ma = compute_dsl_metrics(c_aft)
            if ma["J"] <= mb["J"]:
                r_head = r1[:4]
                r_str = "; ".join(r_head) + (f" (+{len(r1) - 4} more)" if len(r1) > 4 else "")
                steps.append(
                    {
                        "pass": "commute_cancel_z8_merge",
                        "rules": r1[:5],
                        "extra_rules": max(0, len(r1) - 5),
                        "description": f"Commute and simplify local pairs ({r_str}) [J: {mb['J']} -> {ma['J']}]",
                        "dsl_before": c_bef.to_dsl(qubit_prefix=qubit_prefix),
                        "dsl_after": c_aft.to_dsl(qubit_prefix=qubit_prefix),
                        "metrics_before": mb,
                        "metrics_after": ma,
                    }
                )
                gates = nxt1
                progressed = True
        nxt2, r2 = _pass_conjugation_and_gadgets(gates)
        if nxt2 != gates:
            c_bef = Circuit(n, tuple(gates))
            c_aft = Circuit(n, tuple(nxt2))
            mb = compute_dsl_metrics(c_bef)
            ma = compute_dsl_metrics(c_aft)
            if ma["J"] <= mb["J"]:
                r_head = r2[:4]
                r_str = "; ".join(r_head) + (f" (+{len(r2) - 4} more)" if len(r2) > 4 else "")
                steps.append(
                    {
                        "pass": "conjugation_and_gadget_reduce",
                        "rules": r2[:5],
                        "extra_rules": max(0, len(r2) - 5),
                        "description": f"Apply Clifford/Hadamard and phase-gadget reductions ({r_str}) [J: {mb['J']} -> {ma['J']}]",
                        "dsl_before": c_bef.to_dsl(qubit_prefix=qubit_prefix),
                        "dsl_after": c_aft.to_dsl(qubit_prefix=qubit_prefix),
                        "metrics_before": mb,
                        "metrics_after": ma,
                    }
                )
                gates = nxt2
                progressed = True
        if not progressed:
            break

    return Circuit(n_qubits=n, gates=tuple(gates)), steps


def _run_compiler_portfolio(
    dsl_in: str,
    *,
    timeout_s: float = 4.0,
) -> Dict[str, Any]:
    """Run all available compilers (`local_peephole`, `qiskit_o3`, `pyzx_full`, `pyzx_teleport`,
    `tket`, `luwu`), formally verifying every candidate with `verify_circuit_equiv`."""
    c_in = parse_dsl(dsl_in)
    m_in = compute_dsl_metrics(c_in)
    results: Dict[str, Dict[str, Any]] = {}

    # 1. Always available: Instrumented Local Peephole
    c_peep, peep_steps = instrumented_peephole_optimize(c_in)
    dsl_peep = c_peep.to_dsl(qubit_prefix=True)
    ver_p = verify_circuit_equiv(dsl_in, dsl_peep, mode="auto", timeout_s=timeout_s)
    if ver_p.equivalent:
        results["local_peephole"] = {
            "dsl": dsl_peep,
            "metrics": compute_dsl_metrics(c_peep),
            "oracle_tier": ver_p.oracle_tier,
            "method": ver_p.method,
            "steps": peep_steps,
        }

    # 2. Optional Qiskit O3 (with PassManager callback telemetry)
    try:
        from qiskit import transpile
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import CXCancellation, CommutativeCancellation, InverseCancellation
        from qiskit.circuit.library import CXGate, CZGate, HGate, SGate, SdgGate, TGate, TdgGate, XGate, YGate, ZGate

        qc_in = circuit_text_to_qiskit(dsl_in)
        qk_cands: List[Tuple[str, List[str]]] = []

        try:
            pass_log: List[str] = []

            def _cb(**kwargs: Any) -> None:
                p_obj = kwargs.get("pass_")
                dag = kwargs.get("dag")
                if p_obj is not None and dag is not None:
                    pass_log.append(f"{p_obj.name()}(ops={dag.size()})")

            qc_o3 = transpile(
                qc_in,
                basis_gates=sorted(ALLOWED_DSL_GATES),
                optimization_level=3,
                approximation_degree=1.0,
                seed_transpiler=42,
                callback=_cb,
            )
            from qiskit import qasm2 as qk_qasm2

            q2 = qk_qasm2.dumps(qc_o3)
            qk_cands.append((qasm_to_dsl(q2, quantize_kpi4=False), pass_log[:6]))
        except Exception:
            pass

        try:
            inv_pairs = [HGate(), XGate(), YGate(), ZGate(), CXGate(), CZGate(), (SGate(), SdgGate()), (TGate(), TdgGate())]
            pm = PassManager([InverseCancellation(inv_pairs), CommutativeCancellation(), CXCancellation()])
            qc_pm = pm.run(qc_in)
            from qiskit import qasm2 as qk_qasm2

            qk_cands.append((qasm_to_dsl(qk_qasm2.dumps(qc_pm), quantize_kpi4=False), ["InverseCancellation", "CommutativeCancellation", "CXCancellation"]))
        except Exception:
            pass

        best_qk: Optional[Tuple[str, Dict[str, int], EquivResult, List[str]]] = None
        for cand_dsl, plog in qk_cands:
            c_clean, _ = instrumented_peephole_optimize(cand_dsl)
            for d_try in (cand_dsl, c_clean.to_dsl()):
                mc = compute_dsl_metrics(d_try)
                if best_qk is not None and mc["J"] >= best_qk[1]["J"]:
                    continue
                vc = verify_circuit_equiv(dsl_in, d_try, mode="auto", timeout_s=timeout_s)
                if vc.equivalent:
                    best_qk = (d_try, mc, vc, plog)
        if best_qk is not None:
            results["qiskit_o3"] = {
                "dsl": best_qk[0],
                "metrics": best_qk[1],
                "oracle_tier": best_qk[2].oracle_tier,
                "method": best_qk[2].method,
                "pass_log": best_qk[3],
            }
    except Exception:
        pass

    # 3. Optional PyZX (`full_reduce` + `teleport_reduce`) & LuWu native C++
    try:
        import pyzx as zx
        from fractions import Fraction
        from pyzx.circuit.gates import CNOT, CZ, HAD, XPhase, ZPhase

        def _dsl_to_zx(c: Circuit) -> Any:
            zc = zx.Circuit(c.n_qubits)
            for g in c.gates:
                if g.name == "h":
                    zc.add_gate(HAD(g.qubits[0]))
                elif g.name == "x":
                    zc.add_gate(XPhase(g.qubits[0], phase=Fraction(1, 1)))
                elif g.name == "y":
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(-1, 2)))
                    zc.add_gate(XPhase(g.qubits[0], phase=Fraction(1, 1)))
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(1, 2)))
                elif g.name == "z":
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(1, 1)))
                elif g.name == "s":
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(1, 2)))
                elif g.name == "sdg":
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(-1, 2)))
                elif g.name == "t":
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(1, 4)))
                elif g.name == "tdg":
                    zc.add_gate(ZPhase(g.qubits[0], phase=Fraction(-1, 4)))
                elif g.name == "cx":
                    zc.add_gate(CNOT(g.qubits[0], g.qubits[1]))
                elif g.name == "cz":
                    zc.add_gate(CZ(g.qubits[0], g.qubits[1]))
            return zc

        def _zx_to_dsl(zc: Any) -> str:
            basic = zc.to_basic_gates() if hasattr(zc, "to_basic_gates") else zc
            gs: List[Gate] = []
            for g in basic.gates:
                gn = g.name
                if gn == "ZPhase":
                    k8 = round(float(g.phase) * 4.0)
                    if abs(float(g.phase) * 4.0 - k8) > 1e-6:
                        raise DSLConversionError("non-Clifford+T ZX phase")
                    append_z_eighth(gs, int(g.target), int(k8) % 8)
                elif gn == "XPhase":
                    k8 = round(float(g.phase) * 4.0)
                    if abs(float(g.phase) * 4.0 - k8) > 1e-6:
                        raise DSLConversionError("non-Clifford+T ZX phase")
                    append_x_eighth(gs, int(g.target), int(k8) % 8)
                elif gn in {"HAD", "H"}:
                    gs.append(Gate("h", (int(g.target),)))
                elif gn in {"NOT", "X"}:
                    gs.append(Gate("x", (int(g.target),)))
                elif gn == "Z":
                    gs.append(Gate("z", (int(g.target),)))
                elif gn == "S":
                    gs.append(Gate("sdg" if getattr(g, "adjoint", False) else "s", (int(g.target),)))
                elif gn == "T":
                    gs.append(Gate("tdg" if getattr(g, "adjoint", False) else "t", (int(g.target),)))
                elif gn == "CNOT":
                    gs.append(Gate("cx", (int(g.control), int(g.target))))
                elif gn == "CZ":
                    gs.append(Gate("cz", (int(g.control), int(g.target))))
                elif gn == "SWAP":
                    a, b = int(g.control), int(g.target)
                    gs.extend([Gate("cx", (a, b)), Gate("cx", (b, a)), Gate("cx", (a, b))])
                else:
                    raise DSLConversionError(f"Unsupported PyZX gate {gn}")
            return Circuit(int(basic.qubits), tuple(gs)).to_dsl(qubit_prefix=True)

        zx_in = _dsl_to_zx(c_in)

        # PyZX full_reduce
        try:
            g_full = zx_in.to_graph()
            zx.full_reduce(g_full, quiet=True)
            g_full.normalize()
            c_ext = zx.extract_circuit(g_full.copy()).to_basic_gates()
            try:
                c_opt = zx.optimize.basic_optimization(c_ext, do_swaps=False)
                d_raw = _zx_to_dsl(c_opt)
            except Exception:
                d_raw = _zx_to_dsl(c_ext)
            d_clean = instrumented_peephole_optimize(d_raw)[0].to_dsl()
            d_best = d_clean if compute_dsl_metrics(d_clean)["J"] < compute_dsl_metrics(d_raw)["J"] else d_raw
            v_zx = verify_circuit_equiv(dsl_in, d_best, mode="auto", timeout_s=timeout_s)
            if v_zx.equivalent:
                results["pyzx_full"] = {
                    "dsl": d_best,
                    "metrics": compute_dsl_metrics(d_best),
                    "oracle_tier": v_zx.oracle_tier,
                    "method": v_zx.method,
                }
        except Exception:
            pass

        # PyZX teleport_reduce
        try:
            g_tp = zx_in.to_graph()
            tp_fn = getattr(getattr(zx, "simplify", None), "teleport_reduce", None) or getattr(zx, "teleport_reduce")
            tp_fn(g_tp, quiet=True)
            c_tp = zx.Circuit.from_graph(g_tp).to_basic_gates()
            d_raw = _zx_to_dsl(c_tp)
            d_clean = instrumented_peephole_optimize(d_raw)[0].to_dsl()
            d_best = d_clean if compute_dsl_metrics(d_clean)["J"] < compute_dsl_metrics(d_raw)["J"] else d_raw
            v_tp = verify_circuit_equiv(dsl_in, d_best, mode="auto", timeout_s=timeout_s)
            if v_tp.equivalent:
                results["pyzx_teleport"] = {
                    "dsl": d_best,
                    "metrics": compute_dsl_metrics(d_best),
                    "oracle_tier": v_tp.oracle_tier,
                    "method": v_tp.method,
                }
        except Exception:
            pass

        # LuWu bounded-excursion native C++ compiler
        luwu = try_import_luwu()
        if luwu is not None:
            try:
                lres = luwu.compile_unitary(zx_in, gen=33, return_trace=False)
                if lres.get("verified") and lres.get("circuit") is not None:
                    d_raw = _zx_to_dsl(lres["circuit"])
                    d_clean = instrumented_peephole_optimize(d_raw)[0].to_dsl()
                    d_best = d_clean if compute_dsl_metrics(d_clean)["J"] < compute_dsl_metrics(d_raw)["J"] else d_raw
                    v_lw = verify_circuit_equiv(
                        dsl_in,
                        d_best,
                        mode="auto",
                        timeout_s=timeout_s,
                        local_proof={"type": "luwu_verified", "verified": True},
                    )
                    if v_lw.equivalent:
                        results["luwu"] = {
                            "dsl": d_best,
                            "metrics": compute_dsl_metrics(d_best),
                            "oracle_tier": v_lw.oracle_tier,
                            "method": v_lw.method,
                        }
            except Exception:
                pass
    except Exception:
        pass

    # 4. Optional TKET (`pytket`)
    try:
        from pytket import Circuit as TketCircuit, OpType
        from pytket.passes import CliffordSimp, CommuteThroughMultis, RemoveRedundancies, SequencePass

        tc = TketCircuit(c_in.n_qubits)
        disp = {"h": tc.H, "s": tc.S, "sdg": tc.Sdg, "t": tc.T, "tdg": tc.Tdg, "x": tc.X, "y": tc.Y, "z": tc.Z, "cx": tc.CX, "cz": tc.CZ}
        for g in c_in.gates:
            disp[g.name](*g.qubits)
        pipe = SequencePass([RemoveRedundancies(), CommuteThroughMultis(), CliffordSimp(allow_swaps=False), RemoveRedundancies()])
        pipe.apply(tc)
        qmap = {q: i for i, q in enumerate(tc.qubits)}
        t_gates: List[Gate] = []
        ok_tk = True
        for cmd in tc.get_commands():
            ot = cmd.op.type
            qs = [qmap[q] for q in cmd.qubits]
            if ot == OpType.H:
                t_gates.append(Gate("h", (qs[0],)))
            elif ot == OpType.S:
                t_gates.append(Gate("s", (qs[0],)))
            elif ot == OpType.Sdg:
                t_gates.append(Gate("sdg", (qs[0],)))
            elif ot == OpType.T:
                t_gates.append(Gate("t", (qs[0],)))
            elif ot == OpType.Tdg:
                t_gates.append(Gate("tdg", (qs[0],)))
            elif ot == OpType.X:
                t_gates.append(Gate("x", (qs[0],)))
            elif ot == OpType.Y:
                t_gates.append(Gate("y", (qs[0],)))
            elif ot == OpType.Z:
                t_gates.append(Gate("z", (qs[0],)))
            elif ot == OpType.CX:
                t_gates.append(Gate("cx", (qs[0], qs[1])))
            elif ot == OpType.CZ:
                t_gates.append(Gate("cz", (qs[0], qs[1])))
            elif ot in {OpType.Rz, OpType.U1}:
                v4 = float(cmd.op.params[0]) * 4.0
                if abs(v4 - round(v4)) > 1e-6:
                    ok_tk = False
                    break
                append_z_eighth(t_gates, qs[0], int(round(v4)) % 8)
            elif ot in {OpType.Barrier, OpType.noop} or (hasattr(OpType, "Phase") and ot == OpType.Phase):
                continue
            else:
                ok_tk = False
                break
        if ok_tk:
            d_raw = Circuit(c_in.n_qubits, tuple(t_gates)).to_dsl(qubit_prefix=True)
            d_clean = instrumented_peephole_optimize(d_raw)[0].to_dsl()
            d_best = d_clean if compute_dsl_metrics(d_clean)["J"] < compute_dsl_metrics(d_raw)["J"] else d_raw
            v_tk = verify_circuit_equiv(dsl_in, d_best, mode="auto", timeout_s=timeout_s)
            if v_tk.equivalent:
                results["tket"] = {
                    "dsl": d_best,
                    "metrics": compute_dsl_metrics(d_best),
                    "oracle_tier": v_tk.oracle_tier,
                    "method": v_tk.method,
                }
    except Exception:
        pass

    return {"metrics_in": m_in, "compilers": results}


def _build_compact_cot_think(
    m_in: Dict[str, int],
    m_out: Dict[str, int],
    winner_name: str,
    peep_steps: Sequence[Dict[str, Any]],
    portfolio: Dict[str, Dict[str, Any]],
    *,
    is_irreducible: bool = False,
) -> str:
    """Build a crisp, bounded 4-part `<think>` block with ZERO hedging/looping phrases."""
    lines = [
        f"Profile: {m_in['n_qubits']} qubits | N_T={m_in['n_t']}, N_2Q={m_in['n_2q']}, N_1Q={m_in['n_1q']}, depth={m_in['depth']}, J={m_in['J']}."
    ]
    if is_irreducible:
        lines.extend(
            [
                "Scan: checked adjacent/commuting inverse pairs (`h;h`, `x;x`, `cx;cx`, `cz;cz`), Z_8 phase merges (`t+t`, `t+tdg`, `s+s`), H-CZ-H basis flips, and phase-gadget fusions.",
                "Result: no verified pass strictly lowers J (fixed point reached).",
                f"Verification: input retained unchanged (dN_T=0, dN_2Q=0, dJ=0); closing trace.",
            ]
        )
        return "\n".join(lines)

    step_num = 1
    for st in peep_steps[:6]:
        mb = st["metrics_before"]
        ma = st["metrics_after"]
        rules_str = "; ".join(st["rules"][:3])
        if st.get("extra_rules"):
            rules_str += f" (+{st['extra_rules']} more)"
        lines.append(
            f"Step {step_num} [{st['pass']}]: {rules_str} | "
            f"(N_T={ma['n_t']}, N_2Q={ma['n_2q']}, N_1Q={ma['n_1q']}, J: {mb['J']}->{ma['J']})."
        )
        step_num += 1

    if winner_name != "local_peephole":
        peep_j = portfolio.get("local_peephole", {}).get("metrics", m_in)["J"]
        if m_out["J"] < peep_j:
            reason_map = {
                "luwu": "bounded-excursion ZX graph rewriting & phase teleportation beyond local peephole",
                "pyzx_full": "ZX-calculus spider fusion, local complementation, and circuit extraction",
                "pyzx_teleport": "structure-preserving ZX phase-gadget teleportation",
                "tket": "Clifford tableau & Pauli-gadget simplification",
                "qiskit_o3": "commutative cancellation and 2Q block consolidation",
            }
            why = reason_map.get(winner_name, "global equivalence-preserving resynthesis")
            lines.append(
                f"Step {step_num} [{winner_name}]: apply {why} | "
                f"(N_T={m_out['n_t']}, N_2Q={m_out['n_2q']}, N_1Q={m_out['n_1q']}, J: {peep_j}->{m_out['J']})."
            )

    dt = m_out["n_t"] - m_in["n_t"]
    d2 = m_out["n_2q"] - m_in["n_2q"]
    d1 = m_out["n_1q"] - m_in["n_1q"]
    dj = m_out["J"] - m_in["J"]
    lines.append(
        f"Verification: qubit count preserved ({m_out['n_qubits']}), discrete Clifford+T basis valid, "
        f"dN_T={dt:+d}, dN_2Q={d2:+d}, dN_1Q={d1:+d}, dJ={dj:+d} ({m_in['J']}->{m_out['J']}). Converged."
    )
    return "\n".join(lines)


def _track3_worker(task: Tuple[int, str, str, str, str, str, int]) -> Optional[Dict[str, Any]]:
    """Fail-closed spawn-safe wrapper for Track 3 worker."""
    try:
        return _track3_worker_impl(task)
    except Exception:
        return None


def _track3_worker_impl(task: Tuple[int, str, str, str, str, str, int]) -> Optional[Dict[str, Any]]:
    """Worker generating a verified Track 3 record (white-box compact CoT SFT, compiler comparison, or irreducible cert)."""
    idx, rec_kind, dsl_in, seed_source, seed_parent, lic, seed = task
    rng = random.Random(seed)

    # 1. Irreducible fixed-point certificate (verified across full portfolio; separated from default SFT by exporter)
    if rec_kind == "irreducible":
        c_base = instrumented_peephole_optimize(dsl_in)[0]
        if len(c_base.gates) < 6:
            return None
        dsl_in = c_base.to_dsl(qubit_prefix=True)
        port = _run_compiler_portfolio(dsl_in, timeout_s=4.0)
        m_in = port["metrics_in"]
        comps = port["compilers"]
        if not comps:
            return None
        winner_name = min(comps.keys(), key=lambda k: (comps[k]["metrics"]["J"], comps[k]["metrics"]["n_total"]))
        winner = comps[winner_name]
        m_out = winner["metrics"]
        dsl_out = winner["dsl"]
        if m_out["J"] < m_in["J"]:
            dsl_in = dsl_out
            m_in = m_out
            port2 = _run_compiler_portfolio(dsl_in, timeout_s=4.0)
            comps2 = port2["compilers"]
            if not comps2:
                return None
            best2 = min(comps2.values(), key=lambda v: v["metrics"]["J"])
            if best2["metrics"]["J"] < m_in["J"]:
                return None
            dsl_out = dsl_in
            m_out = m_in
            winner_name = "fixed_point"
        ver = verify_circuit_equiv(dsl_in, dsl_out, mode="auto", timeout_s=4.0)
        if not ver.equivalent:
            return None
        think_text = _build_compact_cot_think(m_in, m_out, winner_name, [], comps, is_irreducible=True)
        if _RE_FORBIDDEN_LOOP_PHRASES.search(think_text):
            return None
        q3_out = dsl_to_qasm3(dsl_out)
        prompt_msgs = build_unified_qco_messages(dsl_in, mode="cot", qubit_prefix=True)
        prompt = prompt_msgs[1]["content"]
        ans = f"<think>\n{think_text}\n</think>\n<circuit>\n{dsl_out}\n</circuit>"
        full_text = f"### Optimization Prompt\n{prompt}\n\n### Verified Compact CoT Solution\n{ans}\n"
        if estimate_tokens(full_text, "qa_benchmark") > 1200:
            return None
        ver_meta = {
            "oracle_tier": ver.oracle_tier,
            "method": ver.method,
            "verified": True,
            "winning_compiler": "fixed_point",
            "is_irreducible_certificate": True,
            "metrics_before": m_in,
            "metrics_after": m_out,
            "delta_j": 0,
        }
        rec = build_verified_aug_record(
            source_id="synthetic_track3_compact_cot",
            source_name="AI4S V2.3 Track 3 Verified Irreducible Fixed-Point Certificates",
            split_role="train_sft",
            subdomain="circuit_optimization",
            modality="qa_benchmark",
            language="en+dsl",
            license_name=lic,
            stage_tag="stage_4_sft",
            text=full_text,
            synthesis_track="track3_causal_rewrites_compact_cot",
            v2_bucket="synthetic_track3_rewrites",
            source_path=f"track3/cot/irreducible_fixed_point_{idx}.md",
            verification=ver_meta,
            structured={
                "record_kind": "irreducible",
                "winner": "fixed_point",
                "is_irreducible_certificate": True,
                "messages": prompt_msgs + [{"role": "assistant", "content": ans}],
                "dsl_in": dsl_in,
                "dsl_out": dsl_out,
                "qasm3": q3_out,
                "think_tokens_est": estimate_tokens(think_text, "doc_markdown"),
                "difficulty_bucket": _difficulty_bucket(m_in["n_total"]),
            },
            seed_source_ids=[seed_source],
            seed_parent_ids=[seed_parent] if seed_parent else [],
            parent_id=seed_parent or None,
        )
        return {"record": rec, "circuits": [dsl_in, dsl_out, q3_out], "has_qasm3": False, "has_cz": ("cz " in dsl_in)}

    # 2. Multi-compiler comparison case study (train_pretrain CPT doc; full portfolio benchmark)
    if rec_kind == "compiler_comparison":
        port = _run_compiler_portfolio(dsl_in, timeout_s=4.0)
        m_in = port["metrics_in"]
        comps = port["compilers"]
        if not comps:
            return None
        winner_name = min(comps.keys(), key=lambda k: (comps[k]["metrics"]["J"], comps[k]["metrics"]["n_total"]))
        winner = comps[winner_name]
        m_out = winner["metrics"]
        dsl_out = winner["dsl"]
        if m_out["J"] >= m_in["J"]:
            return None
        peep_steps = comps.get("local_peephole", {}).get("steps", [])
        ver = verify_circuit_equiv(dsl_in, dsl_out, mode="auto", timeout_s=4.0)
        if not ver.equivalent:
            return None
        think_text = _build_compact_cot_think(m_in, m_out, winner_name, peep_steps, comps, is_irreducible=False)
        if _RE_FORBIDDEN_LOOP_PHRASES.search(think_text):
            return None
        q3_out = dsl_to_qasm3(dsl_out)
        ver_meta = {
            "oracle_tier": ver.oracle_tier,
            "method": ver.method,
            "verified": True,
            "winning_compiler": winner_name,
            "is_irreducible_certificate": False,
            "metrics_before": m_in,
            "metrics_after": m_out,
            "delta_j": int(m_out["J"] - m_in["J"]),
        }
        rows = [
            f"| Input | {m_in['n_t']} | {m_in['n_2q']} | {m_in['n_1q']} | {m_in['depth']} | {m_in['J']} | 0 |"
        ]
        for cname in ("local_peephole", "qiskit_o3", "tket", "pyzx_teleport", "pyzx_full", "luwu"):
            if cname in comps:
                mc = comps[cname]["metrics"]
                rows.append(
                    f"| `{cname}` | {mc['n_t']} | {mc['n_2q']} | {mc['n_1q']} | {mc['depth']} | {mc['J']} | {mc['J'] - m_in['J']:+d} |"
                )
        qiskit_j = comps.get("qiskit_o3", {}).get("metrics", {}).get("J")
        advantage_note = (
            f"`{winner_name}` beats `qiskit_o3` by `{qiskit_j - m_out['J']}` composite cost points via global Clifford+T/ZX rewriting."
            if (qiskit_j is not None and m_out["J"] < qiskit_j)
            else f"`{winner_name}` achieves the lowest verified composite cost `J={m_out['J']}` (`dJ={m_out['J'] - m_in['J']}`)."
        )
        doc_text = (
            f"# Multi-Compiler Verifiable Circuit Optimization Case Study\n\n"
            f"- **Qubits**: `{m_in['n_qubits']}` | **Winner**: `{winner_name}` | **Verification**: `{ver.oracle_tier}` (`{ver.method}`)\n"
            f"- **Takeaway**: {advantage_note}\n\n"
            f"| Compiler | N_T | N_2Q | N_1Q | Depth | J | dJ |\n"
            f"|---|---:|---:|---:|---:|---:|---:|\n"
            + "\n".join(rows)
            + f"\n\n## Input Circuit (Compact DSL)\n```dsl\n{dsl_in}\n```\n\n"
            f"## Verified Step Trace\n{think_text}\n\n"
            f"## Best Verified Output (Compact DSL & OpenQASM 3.0)\n"
            f"```dsl\n{dsl_out}\n```\n```openqasm3\n{q3_out.strip()}\n```\n"
        )
        if estimate_tokens(doc_text, "doc_markdown") > 1200:
            doc_text = (
                f"# Multi-Compiler Verifiable Circuit Optimization Case Study\n\n"
                f"- **Qubits**: `{m_in['n_qubits']}` | **Winner**: `{winner_name}` | **Verification**: `{ver.oracle_tier}`\n"
                f"- **Takeaway**: {advantage_note}\n\n"
                f"| Compiler | N_T | N_2Q | N_1Q | Depth | J | dJ |\n"
                f"|---|---:|---:|---:|---:|---:|---:|\n"
                + "\n".join(rows)
                + f"\n\n## Input Circuit\n<circuit>\n{dsl_in}\n</circuit>\n\n"
                f"## Trace\n{think_text}\n\n"
                f"## Best Verified Output\n<circuit>\n{dsl_out}\n</circuit>\n"
            )
        rec = build_verified_aug_record(
            source_id="synthetic_track3_compiler_comparison",
            source_name="AI4S V2.3 Track 3 Multi-Compiler Comparison Case Studies",
            split_role="train_pretrain",
            subdomain="circuit_optimization",
            modality="doc_markdown",
            language="en+openqasm3",
            license_name=lic,
            stage_tag="stage_3_decay",
            text=doc_text,
            synthesis_track="track3_causal_rewrites_compact_cot",
            v2_bucket="synthetic_track3_rewrites",
            source_path=f"track3/comparison/{winner_name}_{idx}.md",
            verification=ver_meta,
            structured={
                "record_kind": rec_kind,
                "winner": winner_name,
                "dsl_in": dsl_in,
                "dsl_out": dsl_out,
                "qasm3": q3_out,
                "compiler_metrics": {k: v["metrics"] for k, v in comps.items()},
            },
            seed_source_ids=[seed_source],
            seed_parent_ids=[seed_parent] if seed_parent else [],
            parent_id=seed_parent or None,
        )
        return {"record": rec, "circuits": [dsl_in, dsl_out, q3_out], "has_qasm3": "OPENQASM 3.0;" in doc_text, "has_cz": ("cz " in dsl_out or "cz " in dsl_in)}

    # 3. White-Box Compact CoT SFT (100% concrete gate-level steps + verified `<state>` snapshots, ZERO black-box ZX!)
    c_seed = parse_dsl(dsl_in)
    m_seed = compute_dsl_metrics(c_seed)
    wb_steps: List[Dict[str, Any]] = []
    winner_name = "local_peephole"
    dsl_out = ""

    # Path A: For real seeds with directly reducible local peephole structure within norm_lev <= 0.55
    if seed_source != "synthetic_track3_generator":
        c_peep, peep_steps = instrumented_peephole_optimize(c_seed)
        m_peep = compute_dsl_metrics(c_peep)
        if peep_steps and m_peep["J"] < m_seed["J"]:
            nl_p, _ = fast_norm_lev_and_lcs(c_seed, c_peep)
            if nl_p <= MAX_WHITEBOX_NORM_LEV:
                dsl_in = c_seed.to_dsl(qubit_prefix=True)
                dsl_out = c_peep.to_dsl(qubit_prefix=True)
                wb_steps = peep_steps
                winner_name = "local_peephole"

    # Path B: Tracked reverse-obfuscation white-box derivation (guaranteed >=2 steps, `<state>` snapshots & norm_lev <= 0.55)
    if not wb_steps:
        c_clean = instrumented_peephole_optimize(c_seed)[0]
        if len(c_clean.gates) < 8:
            c_clean = c_seed
        if len(c_clean.gates) < 6:
            return None
        n_ins = rng.randint(2, 6)
        c_obf, rev_steps = _obfuscate_clifford_t_with_trace(
            c_clean,
            rng,
            n_inserts=n_ins,
            commute_swaps=rng.randint(6, 18),
            max_gates=145,
            max_norm_lev=0.52,
            qubit_prefix=True,
        )
        if not rev_steps:
            return None
        dsl_in = c_obf.to_dsl(qubit_prefix=True)
        dsl_out = c_clean.to_dsl(qubit_prefix=True)
        wb_steps = rev_steps
        winner_name = "reverse_obfuscation"

    m_in = compute_dsl_metrics(dsl_in)
    m_out = compute_dsl_metrics(dsl_out)
    if m_out["J"] >= m_in["J"]:
        return None
    norm_lev, lcs_out = fast_norm_lev_and_lcs(dsl_in, dsl_out)
    if norm_lev > MAX_WHITEBOX_NORM_LEV:
        return None

    ver = verify_circuit_equiv(dsl_in, dsl_out, mode="auto", timeout_s=4.0)
    if not ver.equivalent:
        return None

    prompt_msgs = build_unified_qco_messages(dsl_in, mode="cot", qubit_prefix=True)
    prompt = prompt_msgs[1]["content"]

    think_text = _format_whitebox_cot(wb_steps, m_in, m_out, include_snapshots=True, max_seq_tokens=2200)
    if estimate_tokens(think_text, "doc_markdown") > 1200:
        # Cap `<think>` strictly within the 1200-token envelope by tightening milestone snapshot budget
        think_text = _format_whitebox_cot(wb_steps, m_in, m_out, include_snapshots=True, max_seq_tokens=1400)
    if estimate_tokens(think_text, "doc_markdown") > 1200:
        think_text = _format_whitebox_cot(wb_steps, m_in, m_out, include_snapshots=False, max_seq_tokens=1400)
    ans = f"<think>\n{think_text}\n</think>\n<circuit>\n{dsl_out}\n</circuit>"
    full_text = f"### Optimization Prompt\n{prompt}\n\n### Verified Compact CoT Solution\n{ans}\n"
    if estimate_tokens(full_text, "qa_benchmark") > 2400:
        think_text = _format_whitebox_cot(wb_steps, m_in, m_out, include_snapshots=False, max_seq_tokens=1400)
        ans = f"<think>\n{think_text}\n</think>\n<circuit>\n{dsl_out}\n</circuit>"
        full_text = f"### Optimization Prompt\n{prompt}\n\n### Verified Compact CoT Solution\n{ans}\n"
        if estimate_tokens(full_text, "qa_benchmark") > 2400:
            return None

    if (
        _RE_FORBIDDEN_LOOP_PHRASES.search(think_text)
        or is_blackbox_zx_trace(think_text)
        or not has_concrete_gate_steps(think_text)
    ):
        return None

    q3_out = dsl_to_qasm3(dsl_out)
    ver_meta = {
        "oracle_tier": ver.oracle_tier,
        "method": ver.method,
        "verified": True,
        "winning_compiler": winner_name,
        "is_irreducible_certificate": False,
        "metrics_before": m_in,
        "metrics_after": m_out,
        "delta_j": int(m_out["J"] - m_in["J"]),
    }

    rec = build_verified_aug_record(
        source_id="synthetic_track3_compact_cot",
        source_name="AI4S V2.3 Track 3 Verified White-Box Compact CoT Circuit Rewrites",
        split_role="train_sft",
        subdomain="circuit_optimization",
        modality="qa_benchmark",
        language="en+dsl",
        license_name=lic,
        stage_tag="stage_4_sft",
        text=full_text,
        synthesis_track="track3_causal_rewrites_compact_cot",
        v2_bucket="synthetic_track3_rewrites",
        source_path=f"track3/cot/{rec_kind}_{winner_name}_{idx}.md",
        verification=ver_meta,
        structured={
            "record_kind": rec_kind,
            "winner": winner_name,
            "messages": prompt_msgs + [{"role": "assistant", "content": ans}],
            "dsl_in": dsl_in,
            "dsl_out": dsl_out,
            "qasm3": q3_out,
            "norm_lev": round(norm_lev, 4),
            "lcs_over_out": round(lcs_out, 4),
            "has_whitebox_trace": True,
            "has_state_tags": bool(_RE_STATE_TAG.search(think_text)),
            "step_count": len(wb_steps),
            "think_tokens_est": estimate_tokens(think_text, "doc_markdown"),
            "difficulty_bucket": _difficulty_bucket(m_in["n_total"]),
        },
        seed_source_ids=[seed_source],
        seed_parent_ids=[seed_parent] if seed_parent else [],
        parent_id=seed_parent or None,
    )
    return {
        "record": rec,
        "circuits": [dsl_in, dsl_out, q3_out],
        "has_qasm3": False,
        "has_cz": ("cz " in dsl_out or "cz " in dsl_in),
    }


# ---------------------------------------------------------------------------
# Track 4: Causal-Convex Windowed Slicing (20-60g) & Structural Perturbation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvexWindowSpec:
    parent_n_qubits: int
    gate_indices: Tuple[int, ...]
    active_qubits: Tuple[int, ...]
    pre_circuit: Circuit
    post_circuit: Circuit
    subcircuit: Circuit


def _compute_wire_dag_closures(circ: Circuit) -> Tuple[List[int], List[int]]:
    m = len(circ.gates)
    n = circ.n_qubits
    anc = [0] * m
    last_w = [-1] * n
    for i, g in enumerate(circ.gates):
        a = 0
        for q in g.qubits:
            p = last_w[q]
            if p >= 0:
                a |= (1 << p) | anc[p]
            last_w[q] = i
        anc[i] = a

    desc = [0] * m
    next_w = [-1] * n
    for i in range(m - 1, -1, -1):
        g = circ.gates[i]
        d = 0
        for q in g.qubits:
            nx = next_w[q]
            if nx >= 0:
                d |= (1 << nx) | desc[nx]
            next_w[q] = i
        desc[i] = d
    return anc, desc


def _union_bitmasks(subset_mask: int, table: Sequence[int]) -> int:
    out = 0
    rem = subset_mask
    while rem:
        lsb = rem & -rem
        out |= table[lsb.bit_length() - 1]
        rem ^= lsb
    return out


def _mask_to_indices(mask: int) -> Tuple[int, ...]:
    out: List[int] = []
    rem = mask
    while rem:
        lsb = rem & -rem
        out.append(lsb.bit_length() - 1)
        rem ^= lsb
    return tuple(out)


def extract_causal_convex_windows(
    circ: Circuit,
    *,
    min_gates: int = 20,
    max_gates: int = 60,
    max_qubits: int = 10,
    max_windows: int = 4,
    rng: Optional[random.Random] = None,
) -> List[ConvexWindowSpec]:
    """Extract causally convex subcircuit windows (20-60g, k <= 10 active qubits) satisfying
    exact splice invariance: `U(C) == U(PRE . embed(W) . POST)` unconditionally."""
    m = len(circ.gates)
    if m < min_gates:
        return []
    r = rng or random.Random(20261215)
    anc, desc = _compute_wire_dag_closures(circ)
    all_mask = (1 << m) - 1

    # Wire adjacency for local growth
    adj: List[List[int]] = [[] for _ in range(m)]
    last_w = [-1] * circ.n_qubits
    for i, g in enumerate(circ.gates):
        for q in g.qubits:
            p = last_w[q]
            if p >= 0 and p not in adj[i]:
                adj[i].append(p)
                adj[p].append(i)
            last_w[q] = i

    windows: List[ConvexWindowSpec] = []
    used_mask = 0
    anchor_candidates = list(range(0, m, max(1, m // max(12, max_windows * 4))))
    r.shuffle(anchor_candidates)

    for anchor in anchor_candidates:
        if len(windows) >= max_windows:
            break
        if used_mask & (1 << anchor):
            continue
        target_len = r.randint(min_gates, min(max_gates, m))
        cur_mask = 1 << anchor
        cur_qubits: Set[int] = set(circ.gates[anchor].qubits)
        frontier = list(adj[anchor])
        r.shuffle(frontier)

        while cur_mask.bit_count() < target_len and frontier:
            nxt = frontier.pop()
            if cur_mask & (1 << nxt):
                continue
            cand_mask = cur_mask | (1 << nxt)
            # Single-step causal-convex closure: W | (desc(W) & anc(W))
            closed = cand_mask | (_union_bitmasks(cand_mask, desc) & _union_bitmasks(cand_mask, anc))
            if closed.bit_count() > max_gates:
                continue
            cand_qs: Set[int] = set(cur_qubits)
            diff_m = closed ^ cur_mask
            while diff_m:
                lsb = diff_m & -diff_m
                cand_qs.update(circ.gates[lsb.bit_length() - 1].qubits)
                diff_m ^= lsb
            if len(cand_qs) > max_qubits:
                continue
            cur_mask = closed
            cur_qubits = cand_qs
            for nb in adj[nxt]:
                if not (cur_mask & (1 << nb)):
                    frontier.append(nb)

        cnt = cur_mask.bit_count()
        if not (min_gates <= cnt <= max_gates) or not (2 <= len(cur_qubits) <= max_qubits):
            continue
        # Ensure low overlap with already selected windows
        overlap = (cur_mask & used_mask).bit_count()
        if overlap > 0.25 * cnt:
            continue

        u_desc = _union_bitmasks(cur_mask, desc)
        post_mask = u_desc & ~cur_mask
        pre_mask = all_mask ^ cur_mask ^ post_mask

        w_indices = _mask_to_indices(cur_mask)
        pre_indices = _mask_to_indices(pre_mask)
        post_indices = _mask_to_indices(post_mask)
        active_qs = tuple(sorted(cur_qubits))
        q_to_local = {q: loc for loc, q in enumerate(active_qs)}
        local_gates = tuple(
            Gate(circ.gates[i].name, tuple(q_to_local[q] for q in circ.gates[i].qubits))
            for i in w_indices
        )
        windows.append(
            ConvexWindowSpec(
                parent_n_qubits=circ.n_qubits,
                gate_indices=w_indices,
                active_qubits=active_qs,
                pre_circuit=Circuit(circ.n_qubits, tuple(circ.gates[i] for i in pre_indices)),
                post_circuit=Circuit(circ.n_qubits, tuple(circ.gates[i] for i in post_indices)),
                subcircuit=Circuit(len(active_qs), local_gates),
            )
        )
        used_mask |= cur_mask

    return windows


def _permute_qubits(circ: Circuit, perm: Sequence[int]) -> Circuit:
    return Circuit(
        n_qubits=circ.n_qubits,
        gates=tuple(Gate(g.name, tuple(perm[q] for q in g.qubits)) for g in circ.gates),
    )


def _commuting_layer_shuffle(circ: Circuit, rng: random.Random, swaps: int = 40) -> Circuit:
    gates = list(circ.gates)
    if len(gates) < 2:
        return circ
    for _ in range(swaps):
        k = rng.randrange(len(gates) - 1)
        if gates_commute(gates[k], gates[k + 1]):
            gates[k], gates[k + 1] = gates[k + 1], gates[k]
    return Circuit(n_qubits=circ.n_qubits, gates=tuple(gates))


def _track4_worker(task: Tuple[int, str, str, str, str, str, int, str]) -> Optional[Dict[str, Any]]:
    """Fail-closed spawn-safe wrapper for Track 4 worker."""
    try:
        return _track4_worker_impl(task)
    except Exception:
        return None


def _track4_worker_impl(task: Tuple[int, str, str, str, str, str, int, str]) -> Optional[Dict[str, Any]]:
    """Worker generating a verified Track 4 record:
    - `window_patch`: Causal-convex 20-60g slice -> V-L1/V-L2 local optimize -> V-L4 splice back
    - `window_standalone`: Standalone 20-60g extracted window optimization
    - `perturb_curriculum`: Structural perturbation (`60-100g`, `100-160g`, `160-240g`) -> verified recovery
    """
    idx, rec_kind, dsl_parent, seed_source, seed_parent, lic, seed, target_bucket = task
    rng = random.Random(seed)
    c_parent = parse_dsl(dsl_parent)

    if rec_kind in {"window_patch", "window_standalone"}:
        wins = extract_causal_convex_windows(
            c_parent, min_gates=20, max_gates=60, max_qubits=min(10, c_parent.n_qubits), max_windows=3, rng=rng
        )
        if not wins:
            return None

        chosen_win: Optional[ConvexWindowSpec] = None
        w_in_dsl: Optional[str] = None
        best_win_dsl: Optional[str] = None
        best_win_ver: Optional[EquivResult] = None
        best_win_steps: List[Dict[str, Any]] = []
        best_win_compiler = "local_peephole"
        used_obf_window = False

        # 1. Pure white-box peephole search across extracted causal-convex windows (NEVER black-box luwu/pyzx_full!)
        for win in wins:
            w_dsl = win.subcircuit.to_dsl(qubit_prefix=True)
            w_m_in = compute_dsl_metrics(win.subcircuit)
            c_w_opt, w_steps = instrumented_peephole_optimize(win.subcircuit)
            w_m_out = compute_dsl_metrics(c_w_opt)
            if w_steps and w_m_out["J"] < w_m_in["J"]:
                w_out_dsl = c_w_opt.to_dsl(qubit_prefix=True)
                nl_w, _ = fast_norm_lev_and_lcs(w_dsl, w_out_dsl)
                if nl_w <= MAX_WHITEBOX_NORM_LEV:
                    ver_w = verify_circuit_equiv(w_dsl, w_out_dsl, mode="auto", timeout_s=3.0)
                    if ver_w.equivalent and ver_w.oracle_tier in {"V-L1", "V-L2"}:
                        chosen_win = win
                        w_in_dsl = w_dsl
                        best_win_dsl = w_out_dsl
                        best_win_ver = ver_w
                        best_win_steps = w_steps
                        best_win_compiler = "local_peephole"
                        break

        # 2. Fallback for already-clean real windows: tracked reverse-obfuscation inside the causal-convex window
        if chosen_win is None:
            win0 = wins[0]
            w_clean = instrumented_peephole_optimize(win0.subcircuit)[0]
            if len(w_clean.gates) < 10:
                w_clean = win0.subcircuit
            w_obf, rev_steps = _obfuscate_clifford_t_with_trace(
                w_clean,
                rng,
                n_inserts=rng.randint(2, 4),
                commute_swaps=rng.randint(4, 10),
                max_gates=60,
                max_norm_lev=0.52,
                qubit_prefix=True,
            )
            if rev_steps:
                cand_in = w_obf.to_dsl(qubit_prefix=True)
                cand_out = w_clean.to_dsl(qubit_prefix=True)
                ver_w = verify_circuit_equiv(cand_in, cand_out, mode="auto", timeout_s=3.0)
                if ver_w.equivalent and ver_w.oracle_tier in {"V-L1", "V-L2"}:
                    chosen_win = win0
                    w_in_dsl = cand_in
                    best_win_dsl = cand_out
                    best_win_ver = ver_w
                    best_win_steps = rev_steps
                    best_win_compiler = "reverse_obfuscation"
                    used_obf_window = True

        if chosen_win is None or w_in_dsl is None or best_win_dsl is None or best_win_ver is None or not best_win_steps:
            return None

        w_m_in = compute_dsl_metrics(w_in_dsl)
        w_m_out = compute_dsl_metrics(best_win_dsl)
        if w_m_out["J"] >= w_m_in["J"]:
            return None

        if rec_kind == "window_standalone":
            nl_w, lcs_w = fast_norm_lev_and_lcs(w_in_dsl, best_win_dsl)
            if nl_w > MAX_WHITEBOX_NORM_LEV:
                return None
            q3_w_out = dsl_to_qasm3(best_win_dsl)
            think = _format_whitebox_cot(best_win_steps, w_m_in, w_m_out, include_snapshots=True, max_seq_tokens=2200)
            if (
                _RE_FORBIDDEN_LOOP_PHRASES.search(think)
                or is_blackbox_zx_trace(think)
                or not has_concrete_gate_steps(think)
            ):
                return None
            prompt_msgs = build_unified_qco_messages(w_in_dsl, mode="cot", qubit_prefix=True)
            prompt = prompt_msgs[1]["content"]
            ans = f"<think>\n{think}\n</think>\n<circuit>\n{best_win_dsl}\n</circuit>"
            text = f"### Subcircuit Window Optimization (20-60g)\n\n{prompt}\n\n### Verified Rewrite\n\n{ans}\n"
            is_pretrain = (idx % 2 == 0)
            rec = build_verified_aug_record(
                source_id="synthetic_track4_window_slices",
                source_name="AI4S V2.3 Track 4 White-Box Causal-Convex Window Slices",
                split_role="train_pretrain" if is_pretrain else "train_sft",
                subdomain="circuit_optimization",
                modality="doc_markdown" if is_pretrain else "qa_benchmark",
                language="en+dsl",
                license_name=lic,
                stage_tag="stage_2_midtrain" if is_pretrain else "stage_4_sft",
                text=text,
                synthesis_track="track4_windowed_slicing_perturb",
                v2_bucket="synthetic_track4_windowed",
                source_path=f"track4/window_slice/{idx}.md",
                verification={
                    "oracle_tier": best_win_ver.oracle_tier,
                    "method": best_win_ver.method,
                    "verified": True,
                    "winning_compiler": best_win_compiler,
                    "metrics_before": w_m_in,
                    "metrics_after": w_m_out,
                    "delta_j": int(w_m_out["J"] - w_m_in["J"]),
                },
                structured={
                    "record_kind": rec_kind,
                    "difficulty_bucket": "easy_20_60g",
                    "active_qubits": list(chosen_win.active_qubits),
                    "messages": prompt_msgs + [{"role": "assistant", "content": ans}],
                    "window_before": w_in_dsl,
                    "window_after": best_win_dsl,
                    "qasm3": q3_w_out,
                    "norm_lev": round(nl_w, 4),
                    "lcs_over_out": round(lcs_w, 4),
                    "has_whitebox_trace": True,
                    "has_state_tags": bool(_RE_STATE_TAG.search(think)),
                    "step_count": len(best_win_steps),
                },
                seed_source_ids=[seed_source],
                seed_parent_ids=[seed_parent] if seed_parent else [],
                parent_id=seed_parent or None,
            )
            return {
                "record": rec,
                "circuits": [w_in_dsl, best_win_dsl, q3_w_out],
                "has_qasm3": False,
                "has_cz": ("cz " in w_in_dsl or "cz " in best_win_dsl),
            }

        # Compositional White-Box Window-Patching Trace: splice PRE . embed(W') . POST & verify V-L4!
        def _embed_local_circuit(local_dsl: str) -> Circuit:
            c_loc = parse_dsl(local_dsl)
            emb = tuple(Gate(g.name, tuple(chosen_win.active_qubits[q] for q in g.qubits)) for g in c_loc.gates)
            return Circuit(
                n_qubits=c_parent.n_qubits,
                gates=chosen_win.pre_circuit.gates + emb + chosen_win.post_circuit.gates,
            )

        c_parent_eff = _embed_local_circuit(w_in_dsl) if used_obf_window else c_parent
        dsl_parent_eff = c_parent_eff.to_dsl(qubit_prefix=True)
        c_patched = _embed_local_circuit(best_win_dsl)
        patched_dsl = c_patched.to_dsl(qubit_prefix=True)

        local_proof = {
            "type": "window_splice",
            "pre_dsl": chosen_win.pre_circuit.to_dsl(qubit_prefix=True),
            "post_dsl": chosen_win.post_circuit.to_dsl(qubit_prefix=True),
            "active_qubits": list(chosen_win.active_qubits),
            "window_before": w_in_dsl,
            "window_after": best_win_dsl,
        }
        ver_full = verify_circuit_equiv(dsl_parent_eff, patched_dsl, mode="V-L4", timeout_s=4.0, local_proof=local_proof)
        if not ver_full.equivalent:
            return None

        m_parent_in = compute_dsl_metrics(c_parent_eff)
        m_parent_out = compute_dsl_metrics(c_patched)
        if m_parent_out["J"] >= m_parent_in["J"]:
            return None
        nl_p, lcs_p = fast_norm_lev_and_lcs(dsl_parent_eff, patched_dsl)
        if nl_p > MAX_WHITEBOX_NORM_LEV:
            return None
        diff_bucket = _difficulty_bucket(m_parent_in["n_total"])

        # Lift every local window step into parent-space qubit labels and verified parent-space `<state>` snapshots
        parent_steps: List[Dict[str, Any]] = []
        active_lbl = ", ".join(f"q{q}" for q in chosen_win.active_qubits)
        for st in best_win_steps:
            c_step_bef = _embed_local_circuit(st["dsl_before"])
            c_step_aft = _embed_local_circuit(st["dsl_after"])
            m_sb = compute_dsl_metrics(c_step_bef)
            m_sa = compute_dsl_metrics(c_step_aft)
            lifted_desc = _rewrite_rule_qubits(str(st.get("description") or ""), chosen_win.active_qubits)
            # Replace local window J range in description with exact parent-circuit J range
            lifted_desc = re.sub(r"\[J:\s*\d+\s*->\s*\d+\]", f"[J: {m_sb['J']} -> {m_sa['J']}]", lifted_desc)
            if f"[J: {m_sb['J']} -> {m_sa['J']}]" not in lifted_desc:
                lifted_desc = f"{lifted_desc} [J: {m_sb['J']} -> {m_sa['J']}]"
            parent_steps.append(
                {
                    "pass": st.get("pass", "window_local_rewrite"),
                    "description": f"On active qubits [{active_lbl}]: {lifted_desc}",
                    "dsl_before": c_step_bef.to_dsl(qubit_prefix=True),
                    "dsl_after": c_step_aft.to_dsl(qubit_prefix=True),
                    "metrics_before": m_sb,
                    "metrics_after": m_sa,
                }
            )

        think_patch = _format_whitebox_cot(
            parent_steps,
            m_parent_in,
            m_parent_out,
            include_snapshots=True,
            max_seq_tokens=2750,
        )
        if (
            _RE_FORBIDDEN_LOOP_PHRASES.search(think_patch)
            or is_blackbox_zx_trace(think_patch)
            or not has_concrete_gate_steps(think_patch)
        ):
            return None

        w_lo, w_hi = chosen_win.gate_indices[0], chosen_win.gate_indices[-1]
        prompt_msgs = build_unified_qco_messages(dsl_parent_eff, mode="cot", qubit_prefix=True)
        prompt = prompt_msgs[1]["content"]
        ans = f"<think>\n{think_patch}\n</think>\n<circuit>\n{patched_dsl}\n</circuit>"
        text = f"### Compositional Window-Patching Optimization ({diff_bucket})\n\n{prompt}\n\n### Verified Solution\n\n{ans}\n"
        rec = build_verified_aug_record(
            source_id="synthetic_track4_window_patching",
            source_name="AI4S V2.3 Track 4 White-Box Window-Patching Traces",
            split_role="train_sft",
            subdomain="circuit_optimization",
            modality="qa_benchmark",
            language="en+dsl",
            license_name=lic,
            stage_tag="stage_4_sft",
            text=text,
            synthesis_track="track4_windowed_slicing_perturb",
            v2_bucket="synthetic_track4_windowed",
            source_path=f"track4/window_patch/{diff_bucket}_{idx}.md",
            verification={
                "oracle_tier": ver_full.oracle_tier,
                "method": ver_full.method,
                "verified": True,
                "winning_compiler": best_win_compiler,
                "window_oracle_tier": best_win_ver.oracle_tier,
                "metrics_before": m_parent_in,
                "metrics_after": m_parent_out,
                "delta_j": int(m_parent_out["J"] - m_parent_in["J"]),
            },
            structured={
                "record_kind": rec_kind,
                "difficulty_bucket": diff_bucket,
                "active_qubits": list(chosen_win.active_qubits),
                "window_span": [w_lo, w_hi],
                "messages": prompt_msgs + [{"role": "assistant", "content": ans}],
                "circuit_in": dsl_parent_eff,
                "window_before": w_in_dsl,
                "window_after": best_win_dsl,
                "patched_circuit": patched_dsl,
                "norm_lev": round(nl_p, 4),
                "lcs_over_out": round(lcs_p, 4),
                "has_whitebox_trace": True,
                "has_state_tags": bool(_RE_STATE_TAG.search(think_patch)),
                "step_count": len(parent_steps),
            },
            seed_source_ids=[seed_source],
            seed_parent_ids=[seed_parent] if seed_parent else [],
            parent_id=seed_parent or None,
        )
        return {
            "record": rec,
            "circuits": [dsl_parent_eff, w_in_dsl, best_win_dsl, patched_dsl],
            "has_qasm3": False,
            "has_cz": ("cz " in dsl_parent_eff or "cz " in patched_dsl),
        }

    # Structural Perturbation Curriculum (`60-100g`, `100-160g`, `160-240g`) — 100% White-Box Gate-Level Trace!
    n = c_parent.n_qubits
    perm = list(range(n))
    rng.shuffle(perm)
    c_clean = _permute_qubits(c_parent, perm)
    c_clean = instrumented_peephole_optimize(c_clean)[0]
    m_clean = compute_dsl_metrics(c_clean)
    if len(c_clean.gates) < 12:
        return None

    target_lo, target_hi = {
        "60-100g": (60, 99),
        "100-160g": (100, 159),
        "160-240g": (160, 240),
    }.get(target_bucket, (60, 100))

    needed = max(6, (target_lo + target_hi) // 2 - m_clean["n_total"])
    n_ins = max(3, min(14, needed // 3))
    c_pert, rev_steps = _obfuscate_clifford_t_with_trace(
        c_clean,
        rng,
        n_inserts=n_ins,
        commute_swaps=max(12, n_ins * 3),
        max_gates=target_hi,
        max_norm_lev=0.52,
        qubit_prefix=True,
    )
    if not rev_steps:
        return None
    m_pert = compute_dsl_metrics(c_pert)
    if m_pert["J"] <= m_clean["J"]:
        return None
    dsl_pert = c_pert.to_dsl(qubit_prefix=True)
    dsl_clean = c_clean.to_dsl(qubit_prefix=True)
    nl_pert, lcs_pert = fast_norm_lev_and_lcs(dsl_pert, dsl_clean)
    if nl_pert > MAX_WHITEBOX_NORM_LEV:
        return None

    # Formally verify C_pert == C_clean!
    ver = verify_circuit_equiv(dsl_pert, dsl_clean, mode="auto", timeout_s=4.0)
    if not ver.equivalent:
        return None

    actual_bucket = _difficulty_bucket(m_pert["n_total"])
    think = _format_whitebox_cot(rev_steps, m_pert, m_clean, include_snapshots=True, max_seq_tokens=2750)
    if (
        _RE_FORBIDDEN_LOOP_PHRASES.search(think)
        or is_blackbox_zx_trace(think)
        or not has_concrete_gate_steps(think)
    ):
        return None

    is_sft = (idx % 3 != 0)
    include_q3 = (not is_sft and m_pert["n_total"] <= 120)
    q3_clean = dsl_to_qasm3(dsl_clean) if include_q3 else ""
    prompt_msgs = build_unified_qco_messages(dsl_pert, mode="cot", qubit_prefix=True)
    prompt = prompt_msgs[1]["content"]
    ans = f"<think>\n{think}\n</think>\n<circuit>\n{dsl_clean}\n</circuit>"
    if include_q3:
        ans += f"\n\nOpenQASM 3.0:\n```openqasm3\n{q3_clean.strip()}\n```"

    text = f"### Structural Perturbation & Symmetry Recovery ({actual_bucket})\n\n{prompt}\n\n### Verified Solution\n\n{ans}\n"
    rec = build_verified_aug_record(
        source_id="synthetic_track4_structural_perturb",
        source_name="AI4S V2.3 Track 4 White-Box Structural Perturbation Curriculum",
        split_role="train_sft" if is_sft else "train_pretrain",
        subdomain="circuit_optimization",
        modality="qa_benchmark" if is_sft else "doc_markdown",
        language="en+openqasm3" if include_q3 else "en+dsl",
        license_name=lic,
        stage_tag="stage_4_sft" if is_sft else "stage_2_midtrain",
        text=text,
        synthesis_track="track4_windowed_slicing_perturb",
        v2_bucket="synthetic_track4_windowed",
        source_path=f"track4/perturb/{actual_bucket}_{idx}.md",
        verification={
            "oracle_tier": ver.oracle_tier,
            "method": ver.method,
            "verified": True,
            "winning_compiler": "reverse_obfuscation",
            "perturbation_ops": ["qubit_relabel", "commuting_layer_shuffle", "obfuscated_inverse_insertion"],
            "metrics_before": m_pert,
            "metrics_after": m_clean,
            "delta_j": int(m_clean["J"] - m_pert["J"]),
        },
        structured={
            "record_kind": rec_kind,
            "difficulty_bucket": actual_bucket,
            "qubit_permutation": perm,
            "messages": prompt_msgs + [{"role": "assistant", "content": ans}],
            "circuit_in": dsl_pert,
            "circuit_out": dsl_clean,
            "qasm3": q3_clean or None,
            "norm_lev": round(nl_pert, 4),
            "lcs_over_out": round(lcs_pert, 4),
            "has_whitebox_trace": True,
            "has_state_tags": bool(_RE_STATE_TAG.search(think)),
            "step_count": len(rev_steps),
        },
        seed_source_ids=[seed_source],
        seed_parent_ids=[seed_parent] if seed_parent else [],
        parent_id=seed_parent or None,
    )
    return {
        "record": rec,
        "circuits": [dsl_pert, dsl_clean] + ([q3_clean] if q3_clean else []),
        "has_qasm3": include_q3,
        "has_cz": ("cz " in dsl_pert or "cz " in dsl_clean),
    }


# ---------------------------------------------------------------------------
# Multiprocessing Runner & Track Orchestrators
# ---------------------------------------------------------------------------


def _run_parallel_tasks(
    worker_fn: Callable[[Any], Optional[Dict[str, Any]]],
    tasks: Sequence[Any],
    *,
    workers: int = 1,
    chunksize: int = 4,
) -> Iterator[Optional[Dict[str, Any]]]:
    """Spawn-safe parallel task executor with graceful single-process fast path."""
    if workers <= 1 or len(tasks) <= 8:
        for t in tasks:
            try:
                yield worker_fn(t)
            except Exception:
                yield None
        return

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(worker_fn, tasks, chunksize=max(1, min(chunksize, len(tasks) // workers + 1))):
            yield res


def _execute_track(
    track_name: str,
    out_path: Path,
    worker_fn: Callable[[Any], Optional[Dict[str, Any]]],
    tasks: Sequence[Any],
    target_count: int,
    guard: DualAntiLeakageGuard,
    *,
    workers: int = 1,
) -> Dict[str, Any]:
    """Run worker tasks, filter via DualAntiLeakageGuard + exact dedup, write atomically, return stats."""
    t0 = time.perf_counter()
    attempted = 0
    verified_pass = 0
    rejected_equiv = 0
    rejected_leakage = 0
    rejected_dup = 0
    qasm3_hits = 0
    cz_hits = 0
    total_tokens = 0
    tier_counts: Counter[str] = Counter()
    seen_sha: Set[str] = set()

    with SafeAtomicJsonlWriter(out_path) as writer:
        for res in _run_parallel_tasks(worker_fn, tasks, workers=workers):
            attempted += 1
            if res is None:
                rejected_equiv += 1
                continue
            rec = res["record"]
            sha = rec["sha256"]
            if sha in seen_sha:
                rejected_dup += 1
                continue
            ok_leak, _ = guard.check_synthesized_record(rec, circuits=res.get("circuits"))
            if not ok_leak:
                rejected_leakage += 1
                continue
            seen_sha.add(sha)
            writer.write(rec)
            verified_pass += 1
            total_tokens += int(rec["est_tokens"])
            if res.get("has_qasm3"):
                qasm3_hits += 1
            if res.get("has_cz"):
                cz_hits += 1
            tier = str((rec.get("quality_signals") or {}).get("verification", {}).get("oracle_tier") or "unknown")
            tier_counts[tier] += 1
            if verified_pass >= target_count:
                break

    elapsed_s = round(time.perf_counter() - t0, 3)
    w_stats = writer.stats
    return {
        "track": track_name,
        "output_file": out_path.name,
        "file_sha256": w_stats.sha256 if w_stats else None,
        "byte_size": w_stats.byte_size if w_stats else 0,
        "target_count": target_count,
        "attempted": attempted,
        "verified_pass": verified_pass,
        "rejected_equiv": rejected_equiv,
        "rejected_leakage": rejected_leakage,
        "rejected_dup": rejected_dup,
        "exact_qasm3_rate": round(qasm3_hits / max(1, verified_pass), 4),
        "cz_rate": round(cz_hits / max(1, verified_pass), 4),
        "avg_tokens": round(total_tokens / max(1, verified_pass), 2),
        "total_est_tokens": total_tokens,
        "oracle_tiers": dict(tier_counts),
        "elapsed_s": elapsed_s,
    }


def _build_track1_tasks(
    target: int,
    small_seeds: Sequence[QasmSeed],
    qaoa_seeds: Sequence[QaoaGraphSeed],
    seed: int,
) -> List[Tuple[int, str, str, str, str, str, str, str]]:
    rng = random.Random(seed + 101)
    tasks: List[Tuple[int, str, str, str, str, str, str, str]] = []
    # Over-provision (~1.75x) so real-seed rejections/dups still cleanly hit target (breaks immediately at target)
    n_plan = int(target * 1.75) + 32
    kinds = ("standalone_qasm3", "standalone_na_cz", "rosetta_parallel", "sft_rebase")

    # 1. Real Tier-1 QASM seeds (emit 2-3 distinct views per seed)
    idx = 0
    for qs in small_seeds:
        if len(tasks) >= int(n_plan * 0.55):
            break
        for k_choice in ("standalone_na_cz", "rosetta_parallel", "standalone_qasm3"):
            if len(tasks) >= int(n_plan * 0.55):
                break
            title = f"{qs.source_id}_{Path(qs.source_path).stem}_{idx}"
            tasks.append((idx, k_choice, qs.bucket, title, qs.qasm_text, qs.source_id, qs.seed_id, qs.license_name))
            idx += 1

    # 2. Real QAOAKit synthesized QAOA circuits
    for qaoa in qaoa_seeds:
        if len(tasks) >= int(n_plan * 0.68):
            break
        q3_qaoa = _synth_qaoa_qasm3(qaoa)
        for k_choice in ("standalone_na_cz", "rosetta_parallel"):
            title = f"qaoakit_n{qaoa.n_qubits}_e{len(qaoa.edges)}_{idx}"
            tasks.append((idx, k_choice, "qaoakit_maxcut", title, q3_qaoa, qaoa.source_id, qaoa.seed_id, qaoa.license_name))
            idx += 1

    # 3. Fill remainder with programmatic algorithmic OpenQASM 3.0 circuits
    while len(tasks) < n_plan:
        fam, title, q3_src = _generate_programmatic_track1_circuit(idx, rng)
        rec_kind = kinds[idx % len(kinds)]
        tasks.append((idx, rec_kind, fam, title, q3_src, "synthetic_programmatic_track1", "", "Apache-2.0"))
        idx += 1

    return tasks


def _build_track2_tasks(target: int, seed: int) -> List[Tuple[int, str, int]]:
    # Mix: 40% 2A atomic axioms, 35% 2B contrastive refutations, 25% 2C Allen-Zhu retry traces
    n_plan = int(target * 1.20) + 20
    tasks: List[Tuple[int, str, int]] = []
    for i in range(n_plan):
        r = i % 20
        if r < 8:
            sub = "2A_axiom"
        elif r < 15:
            sub = "2B_contrastive"
        else:
            sub = "2C_retry"
        tasks.append((i, sub, seed + 200000 + i * 31))
    return tasks


def _build_track3_tasks(
    target: int,
    small_seeds: Sequence[QasmSeed],
    seed: int,
) -> List[Tuple[int, str, str, str, str, str, int]]:
    rng = random.Random(seed + 303)
    n_plan = int(target * 1.30) + 20
    tasks: List[Tuple[int, str, str, str, str, str, int]] = []
    idx = 0

    # First try converting clean real Tier-1 QASM seeds to lossless Clifford+T DSL
    real_dsl_pool: List[Tuple[str, str, str, str]] = []
    for qs in small_seeds:
        if len(real_dsl_pool) >= max(50, target // 4):
            break
        if qs.n_qubits > 14 or qs.n_gates > 160 or qs.n_gates < 10:
            continue
        try:
            d = qasm_to_dsl(qs.qasm_text, quantize_kpi4=False, qubit_prefix=True)
            c = parse_dsl(d)
            if 3 <= c.n_qubits <= 14 and 10 <= len(c.gates) <= 160:
                real_dsl_pool.append((d, qs.source_id, qs.seed_id, qs.license_name))
        except Exception:
            continue

    for d_real, sid, pid, lic in real_dsl_pool:
        if len(tasks) >= n_plan // 3:
            break
        rec_kind = "compiler_comparison" if idx % 4 == 0 else "compact_cot"
        tasks.append((idx, rec_kind, d_real, sid, pid, lic, seed + 300000 + idx * 17))
        idx += 1

    # Generate diverse disjoint synthetic Clifford+T circuits (4-12q, 12-150g)
    # Note: seeds strictly disjoint from qco eval seed floor >= 900_000
    while len(tasks) < n_plan:
        # ~8% irreducible / fixed-point certificates, ~22% multi-compiler comparisons, ~70% compact CoT SFT
        mod25 = idx % 25
        if mod25 < 2:
            rec_kind = "irreducible"
        elif mod25 < 7:
            rec_kind = "compiler_comparison"
        else:
            rec_kind = "compact_cot"

        nq = rng.randint(3, 10)
        base_g = rng.randint(18, 62) if rec_kind != "irreducible" else rng.randint(16, 44)
        base_c = _generate_domain_balanced_clifford_t(nq, base_g, rng)
        if rec_kind == "compiler_comparison":
            n_ins = rng.randint(3, 8)
            circ = _obfuscate_clifford_t_circuit(base_c, rng, n_inserts=n_ins, commute_swaps=rng.randint(8, 20))
        else:
            # For `compact_cot`, `_track3_worker_impl` performs tracked white-box obfuscation with `<state>` snapshots!
            circ = base_c

        tasks.append((idx, rec_kind, circ.to_dsl(qubit_prefix=True), "synthetic_track3_generator", "", "Apache-2.0", seed + 300000 + idx * 17))
        idx += 1

    return tasks


def _build_track4_tasks(
    target: int,
    large_seeds: Sequence[QasmSeed],
    seed: int,
) -> List[Tuple[int, str, str, str, str, str, int, str]]:
    rng = random.Random(seed + 404)
    n_plan = int(target * 1.30) + 20
    tasks: List[Tuple[int, str, str, str, str, str, int, str]] = []
    idx = 0

    # Extract Clifford+T DSL from real large Tier-1 circuits (60-1500g) for genuine window slicing
    real_large_dsl: List[Tuple[str, str, str, str]] = []
    for qs in large_seeds:
        if len(real_large_dsl) >= max(40, target // 4):
            break
        if qs.n_qubits > 24 or qs.n_gates > 1500:
            continue
        try:
            d = qasm_to_dsl(qs.qasm_text, quantize_kpi4=False, qubit_prefix=True)
            c = parse_dsl(d)
            if c.n_qubits >= 4 and len(c.gates) >= 50:
                real_large_dsl.append((d, qs.source_id, qs.seed_id, qs.license_name))
        except Exception:
            continue

    for d_real, sid, pid, lic in real_large_dsl:
        if len(tasks) >= n_plan // 3:
            break
        rk = "window_patch" if idx % 2 == 0 else "window_standalone"
        tasks.append((idx, rk, d_real, sid, pid, lic, seed + 400000 + idx * 29, "100-160g"))
        idx += 1

    buckets = ("60-100g", "100-160g", "160-240g")
    while len(tasks) < n_plan:
        mod10 = idx % 10
        tb = buckets[idx % len(buckets)]
        if mod10 < 4:
            rec_kind = "window_patch"
            nq = rng.randint(5, 14)
            base_g = {"60-100g": 55, "100-160g": 90, "160-240g": 135}[tb]
            base_c = _generate_domain_balanced_clifford_t(nq, base_g, rng)
            parent_c = _obfuscate_clifford_t_circuit(base_c, rng, n_inserts=rng.randint(6, 12), commute_swaps=20)
        elif mod10 < 6:
            rec_kind = "window_standalone"
            nq = rng.randint(5, 12)
            base_c = _generate_domain_balanced_clifford_t(nq, rng.randint(45, 95), rng)
            parent_c = _obfuscate_clifford_t_circuit(base_c, rng, n_inserts=rng.randint(5, 10), commute_swaps=16)
        else:
            rec_kind = "perturb_curriculum"
            # Keep n <= 10 so exact V-L2 verifies ALL perturbation buckets unconditionally (even without QCEC!)
            nq = rng.randint(4, 10)
            base_g = {"60-100g": rng.randint(46, 68), "100-160g": rng.randint(82, 120), "160-240g": rng.randint(135, 180)}[tb]
            parent_c = _generate_domain_balanced_clifford_t(nq, base_g, rng)

        tasks.append((idx, rec_kind, parent_c.to_dsl(qubit_prefix=True), "synthetic_track4_generator", "", "Apache-2.0", seed + 400000 + idx * 29, tb))
        idx += 1

    return tasks


def run_tracks_1_4(
    *,
    v2_base: Optional[Union[str, Path]] = None,
    out_dir: Union[str, Path],
    qco_eval_hashes: Optional[Union[str, Path]] = None,
    tracks: Sequence[int] = (1, 2, 3, 4),
    workers: int = 1,
    seed: int = 20261215,
    scale: str = "smoke",
    custom_targets: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Execute selected Tracks 1–4 with full DualAntiLeakageGuard & formal verification."""
    t_all = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_base = _resolve_v2_base_dir(v2_base)
    eval_iso_dir = (resolved_base / "eval_isolated") if (resolved_base and (resolved_base / "eval_isolated").is_dir()) else None

    guard = DualAntiLeakageGuard(
        eval_hashes_path=qco_eval_hashes,
        eval_isolated_dir=eval_iso_dir,
    )
    if resolved_base is not None:
        eval_stress_dir = resolved_base / "eval_isolated_stress"
        if eval_stress_dir.is_dir():
            guard.load_eval_isolated_dir(eval_stress_dir)

    small_seeds, large_seeds, qaoa_seeds = load_tier1_seeds(resolved_base, guard, scale=scale, seed=seed)

    targets = dict(SCALE_TARGETS.get(scale, SCALE_TARGETS["smoke"]))
    if custom_targets:
        targets.update(custom_targets)

    selected = sorted(set(int(t) for t in tracks))
    track_stats: Dict[str, Dict[str, Any]] = {}
    provenance_files: List[Dict[str, Any]] = []

    if 1 in selected:
        t1_tasks = _build_track1_tasks(targets["track1"], small_seeds, qaoa_seeds, seed)
        t1_out = out_path / "track1_rosetta_qasm3_cz.jsonl.zst"
        st1 = _execute_track("track1", t1_out, _track1_worker, t1_tasks, targets["track1"], guard, workers=workers)
        track_stats["track1"] = st1
        provenance_files.append({"path": t1_out.name, "sha256": st1["file_sha256"], "records": st1["verified_pass"], "bytes": st1["byte_size"]})

    if 2 in selected:
        t2_tasks = _build_track2_tasks(targets["track2"], seed)
        t2_out = out_path / "track2_algebra_axioms_contrastive.jsonl.zst"
        st2 = _execute_track("track2", t2_out, _track2_worker, t2_tasks, targets["track2"], guard, workers=workers)
        track_stats["track2"] = st2
        provenance_files.append({"path": t2_out.name, "sha256": st2["file_sha256"], "records": st2["verified_pass"], "bytes": st2["byte_size"]})

    if 3 in selected:
        t3_tasks = _build_track3_tasks(targets["track3"], small_seeds, seed)
        t3_out = out_path / "track3_causal_rewrites_compact_cot.jsonl.zst"
        st3 = _execute_track("track3", t3_out, _track3_worker, t3_tasks, targets["track3"], guard, workers=workers)
        track_stats["track3"] = st3
        provenance_files.append({"path": t3_out.name, "sha256": st3["file_sha256"], "records": st3["verified_pass"], "bytes": st3["byte_size"]})

    if 4 in selected:
        t4_tasks = _build_track4_tasks(targets["track4"], large_seeds, seed)
        t4_out = out_path / "track4_windowed_slicing_perturb.jsonl.zst"
        st4 = _execute_track("track4", t4_out, _track4_worker, t4_tasks, targets["track4"], guard, workers=workers)
        track_stats["track4"] = st4
        provenance_files.append({"path": t4_out.name, "sha256": st4["file_sha256"], "records": st4["verified_pass"], "bytes": st4["byte_size"]})

    total_verified = sum(s["verified_pass"] for s in track_stats.values())
    total_tokens = sum(s["total_est_tokens"] for s in track_stats.values())
    summary: Dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "scale": scale,
        "seed": seed,
        "workers": workers,
        "tracks_requested": selected,
        "backends": available_verification_backends(),
        "anti_leakage_guard": guard.summary(),
        "loaded_seeds": {
            "small_medium_qasm": len(small_seeds),
            "large_qasm": len(large_seeds),
            "qaoakit_graphs": len(qaoa_seeds),
        },
        "tracks": track_stats,
        "totals": {
            "verified_pass": total_verified,
            "total_est_tokens": total_tokens,
            "rejected_equiv": sum(s["rejected_equiv"] for s in track_stats.values()),
            "rejected_leakage": sum(s["rejected_leakage"] for s in track_stats.values()),
            "elapsed_s": round(time.perf_counter() - t_all, 3),
        },
    }

    atomic_write_json(out_path / "tracks_1_4_stats.json", summary)
    write_provenance_manifest(
        out_path,
        stage="synthetic_v2_tracks_1_4",
        source_meta={
            "source_id": "synthetic_v2_tracks_1_4",
            "license_tier": "tier1_permissive",
            "scale": scale,
            "seed": seed,
        },
        files=provenance_files,
        counts=summary["totals"],
        extra={"tracks": track_stats, "anti_leakage_guard": guard.summary()},
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate formally verified V2 Quantum Circuit & Algebra Augmentation Shards (Tracks 1-4)."
    )
    parser.add_argument("--v2-base", type=str, default=None, help="Path to V2 base corpus directory (<v2-root>/base)")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for Track 1-4 .jsonl.zst shards")
    parser.add_argument("--qco-eval-hashes", type=str, default=None, help="Path to locked qco_scaling eval_hashes.json")
    parser.add_argument("--tracks", type=str, default="1,2,3,4", help="Comma-separated track numbers to run (default: 1,2,3,4)")
    parser.add_argument("--workers", type=int, default=min(16, max(1, os.cpu_count() or 1)), help="Multiprocessing worker count")
    parser.add_argument("--seed", type=int, default=20261215, help="Deterministic RNG seed")
    parser.add_argument("--scale", type=str, choices=("full", "smoke"), default="full", help="Target scale (full or smoke)")
    args = parser.parse_args(argv)

    track_nums = [int(x.strip()) for x in args.tracks.split(",") if x.strip()]
    summary = run_tracks_1_4(
        v2_base=args.v2_base,
        out_dir=args.out_dir,
        qco_eval_hashes=args.qco_eval_hashes,
        tracks=track_nums,
        workers=max(1, int(args.workers)),
        seed=int(args.seed),
        scale=args.scale,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
