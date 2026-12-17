"""V2.3 White-Box Pure-Research Post-Training Exporter: Ready-to-Train Stage 4 SFT & Stage 5 RLVR Datasets.

Streams verified corpus shards under `<v2-root>` and exports clean, zero-leakage, anti-poison-gated
datasets for BOTH `qco-scaling-lab` (`train/sft.py`, `train/rlvr.py`) and standard Qwen3 / TRL /
LLaMA-Factory post-training pipelines:

1. Stage 4 SFT (`<v2-root>/exports/stage4_sft/`):
   - `stage4_sft_unified_clean.jsonl.zst` (Recommended Default):
       Ready-to-train combined clean SFT pool uniting ALL verified white-box QCO DSL CoT records
       (`is_qco: true`, concrete gate-level `<think>` steps + `<state>` snapshots, `norm_lev <= 0.55`,
       `0` black-box ZX jumps, `0` metadata-only summaries, `0` exact-copy fixed points, unified QCO
       `[system, user, assistant]` prompt schema) + ALL verified non-QCO Quantum SDK / Rosetta /
       Scientific Q&A records (`is_qco: false`, Track 5 + Track 1 + curated Tier-2 SFT).
   - `stage4_sft_qco_dsl_cot.jsonl`:
       Pure white-box QCO DSL CoT JSONL directly loadable by `qco-scaling-lab/train/sft.py --mode cot`.
   - `stage4_sft_sdk_non_qco.jsonl.zst`:
       Standalone non-QCO Quantum SDK / Rosetta / Scientific Q&A SFT slice for custom mixing ratios.
   - `stage4_sft_all_messages.jsonl.zst`:
       Full clean SFT message stream (white-box QCO + Track 2B algebraic refutations + Quantum SDK /
       Rosetta / Tier-2 SFT; strictly excludes blocked black-box/metadata poisons and separates
       irreducible fixed-point copies).
   - `stage4_sft_irreducible_certificates.jsonl`:
       Optional separated irreducible fixed-point certificates (`0%` mixed into default SFT files).
   - `stage4_sft_export_report.json`

2. Stage 5 RLVR (`<v2-root>/exports/stage5_rlvr/`):
   - `phase0_axioms_lt20g.jsonl`       (`1 <= n_gates <= 19`, `max_response_tokens = 512`, optional algebraic warmup)
   - `phase1_easy_20_60g.jsonl`        (`20 <= n_gates <= 60`, `max_response_tokens = 1024`, strictly 20–60g)
   - `phase2_medium_60_120g.jsonl`     (`61 <= n_gates <= 120`, `max_response_tokens = 2048`)
   - `phase3_hard_xl_120g_plus.jsonl`  (`n_gates >= 121`, `max_response_tokens = 4096`)
   - `rlvr_circuits_all_reducible.jsonl` (deduplicated union of reducible verifiable circuits with `j_teacher < j_in`)
   - `code_execution_qiskit2_prompts.jsonl` (Track 5 `V-Code` Qiskit 2.6.3 / PennyLane 0.45.1 RLVR with standalone anti-hack `test_harness`)
   - `stage5_rlvr_export_report.json`

CLI:
    python3 -m pipeline.v2_export_posttrain --v2-root <path> [--eval-hashes <json>] [--tier1-only]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .aug_tracks_1_4 import (
    MAX_WHITEBOX_NORM_LEV,
    _RE_STATE_TAG,
    _run_compiler_portfolio,
    build_unified_qco_messages,
    fast_norm_lev_and_lcs,
    has_concrete_gate_steps,
    has_openqasm3_prompt_mismatch,
    instrumented_peephole_optimize,
    is_blackbox_zx_trace,
    is_metadata_only_qco_trace,
)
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

EXPORTER_VERSION = "2.3.1"
MAX_QUBITS_QCO_DSL = 64
DEFAULT_MAX_RLVR_QUBITS = 16
DEFAULT_MAX_F1_RLVR_GATES = 500
_BANNED_LEGACY_QISKIT_MODULES: Tuple[str, ...] = (
    "qiskit.opflow",
    "qiskit.extensions",
    "qiskit.algorithms",
    "qiskit.providers.basicaer",
    "qiskit.ignis",
)

_RE_THINK_BLOCK = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_RE_STEP_LINE = re.compile(r"^\s*Step\s+\d+\s*[:\[]", re.MULTILINE | re.IGNORECASE)
_SDK_NON_QCO_TRACKS: frozenset[str] = frozenset({"track1_rosetta", "track5_crossmodal_zh", "base_tier2_sft"})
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


def _compute_f1_teacher_j(dsl_str: str, *, timeout_s: float = 1.5) -> Optional[int]:
    """Return strictly lower verified `j_teacher < j_in` for an `f1_circuits_alg` circuit, else `None`."""
    try:
        c_in = parse_dsl(dsl_str)
        j_in = int(compute_dsl_metrics(c_in)["J"])
        c_peep, _ = instrumented_peephole_optimize(c_in)
        j_peep = int(compute_dsl_metrics(c_peep)["J"])
        if j_peep < j_in:
            return j_peep
        port = _run_compiler_portfolio(dsl_str, timeout_s=timeout_s)
        comps = port.get("compilers") if isinstance(port, dict) else None
        if isinstance(comps, dict):
            best_j = j_in
            for info in comps.values():
                if isinstance(info, dict) and isinstance(info.get("metrics"), dict):
                    jm = info["metrics"].get("J")
                    if isinstance(jm, int) and jm < best_j:
                        best_j = jm
            if best_j < j_in:
                return best_j
    except Exception:
        return None
    return None


def _extract_python_code_blocks_joined(markdown_text: str) -> str:
    blocks = [b.strip() for b in _RE_PYTHON_FENCE.findall(markdown_text or "") if b.strip()]
    return "\n\n".join(blocks)


def _ast_required_sdks(code: str) -> List[str]:
    sdks: Set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["qiskit"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in ("qiskit", "pennylane"):
                    sdks.add(root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in ("qiskit", "pennylane"):
                sdks.add(root)
    if not sdks:
        sdks.add("qiskit")
    return sorted(sdks)


def _render_vcode_harness_source(spec: Dict[str, Any]) -> str:
    """Render a compact, variable-name-agnostic, anti-reward-hacking Python `test_harness`."""
    spec_json = json.dumps(spec, separators=(",", ":"), ensure_ascii=True)
    return (
        "# --- AI4S V-Code Anti-Hack Verifier Harness (v2.3.1) ---\n"
        "def _ai4s_verify_vcode(_g):\n"
        "    import json as _json, math as _math, sys as _sys\n"
        f"    _spec = _json.loads({spec_json!r})\n"
        "    for _sdk in _spec.get('req_sdks', ['qiskit']):\n"
        "        assert _sdk in _sys.modules, f'Required SDK not imported: {_sdk}'\n"
        "    for _bad in _spec.get('banned_modules', []):\n"
        "        assert _bad not in _sys.modules, f'Banned legacy module imported: {_bad}'\n"
        "    _objs = [v for k, v in _g.items() if not k.startswith('_')]\n"
        "    _qcs, _svs, _rhos, _spos, _counts_dicts, _strs, _nums, _qnodes, _pl_ops = [], [], [], [], [], [], [], [], []\n"
        "    _QC = _SV = _DM = _SPO = None\n"
        "    if 'qiskit' in _sys.modules:\n"
        "        from qiskit import QuantumCircuit as _QC\n"
        "        from qiskit.quantum_info import Statevector as _SV, DensityMatrix as _DM, SparsePauliOp as _SPO\n"
        "    _QNode = _PLOp = None\n"
        "    if 'pennylane' in _sys.modules:\n"
        "        import pennylane as _qml\n"
        "        _QNode = getattr(_qml, 'QNode', None)\n"
        "        _PLOp = getattr(getattr(_qml, 'operation', None), 'Operator', None)\n"
        "    for _v in _objs:\n"
        "        if _QC is not None and isinstance(_v, _QC):\n"
        "            _qcs.append(_v)\n"
        "        elif _SV is not None and isinstance(_v, _SV):\n"
        "            _svs.append(_v)\n"
        "        elif _DM is not None and isinstance(_v, _DM):\n"
        "            _rhos.append(_v)\n"
        "        elif _SPO is not None and isinstance(_v, _SPO):\n"
        "            _spos.append(_v)\n"
        "        elif _QNode is not None and isinstance(_v, _QNode):\n"
        "            _qnodes.append(_v)\n"
        "        elif _PLOp is not None and isinstance(_v, _PLOp):\n"
        "            _pl_ops.append(_v)\n"
        "        elif isinstance(_v, dict) and _v and all(isinstance(kk, str) and kk and set(kk) <= {'0', '1', ' '} and isinstance(vv, int) for kk, vv in _v.items()):\n"
        "            _counts_dicts.append(_v)\n"
        "        elif isinstance(_v, str):\n"
        "            _strs.append(_v)\n"
        "        elif isinstance(_v, (int, float)) and not isinstance(_v, bool) and _math.isfinite(float(_v)):\n"
        "            _nums.append(float(_v))\n"
        "        else:\n"
        "            try:\n"
        "                import numpy as _np\n"
        "                if isinstance(_v, _np.generic) and _np.isreal(_v) and _math.isfinite(float(_v)):\n"
        "                    _nums.append(float(_v))\n"
        "            except Exception:\n"
        "                pass\n"
        "    _checks = 0\n"
        "    _ref_nq = _spec.get('ref_nq')\n"
        "    if _ref_nq is not None:\n"
        "        assert any(_c.num_qubits == _ref_nq and len(_c.data) >= 1 for _c in _qcs), (\n"
        "            f'Expected non-empty QuantumCircuit with {_ref_nq} qubits'\n"
        "        )\n"
        "        _checks += 1\n"
        "    elif _spec.get('require_any_qc'):\n"
        "        assert any(len(_c.data) >= 1 for _c in _qcs), 'Expected non-empty QuantumCircuit'\n"
        "        _checks += 1\n"
        "    if _spec.get('require_if_else'):\n"
        "        assert any(_c.count_ops().get('if_else', 0) >= 1 for _c in _qcs), 'Expected Qiskit 2.x if_test / if_else control flow'\n"
        "        _checks += 1\n"
        "    if _spec.get('ref_sv') is not None:\n"
        "        import numpy as _np\n"
        "        _ref_vec = _np.array([complex(a, b) for a, b in _spec['ref_sv']], dtype=_np.complex128)\n"
        "        _cand_vecs = [_np.asarray(_s.data, dtype=_np.complex128) for _s in _svs if len(_s.data) == len(_ref_vec)]\n"
        "        for _c in _qcs:\n"
        "            if len(_c.parameters) == 0 and (1 << _c.num_qubits) == len(_ref_vec) and len(_c.data) >= 1:\n"
        "                try:\n"
        "                    _c2 = _c.remove_final_measurements(inplace=False)\n"
        "                    if 'if_else' not in _c2.count_ops() and 'measure' not in _c2.count_ops():\n"
        "                        _cand_vecs.append(_np.asarray(_SV.from_instruction(_c2).data, dtype=_np.complex128))\n"
        "                except Exception:\n"
        "                    pass\n"
        "        _tol = float(_spec.get('sv_tol', 1e-3))\n"
        "        _best_fid = max((float(abs(_np.vdot(_ref_vec, _cv))) for _cv in _cand_vecs), default=0.0)\n"
        "        assert _best_fid >= 1.0 - _tol, f'Statevector fidelity mismatch: best={_best_fid:.6f} < {1.0 - _tol:.6f}'\n"
        "        _checks += 1\n"
        "    if _spec.get('ref_rho_diag') is not None:\n"
        "        import numpy as _np\n"
        "        _ref_diag = _np.array(_spec['ref_rho_diag'], dtype=_np.float64)\n"
        "        _ok_rho = any(\n"
        "            _r.dim == len(_ref_diag) and _np.allclose(_np.real(_np.diag(_r.data)), _ref_diag, atol=1e-3)\n"
        "            for _r in _rhos\n"
        "        )\n"
        "        assert _ok_rho, 'Expected DensityMatrix matching reference state'\n"
        "        _checks += 1\n"
        "    if _spec.get('ref_pauli_terms') is not None:\n"
        "        import numpy as _np\n"
        "        _ref_spo = _SPO.from_list([(p, complex(c[0], c[1]) if isinstance(c, list) else float(c)) for p, c in _spec['ref_pauli_terms']]).simplify()\n"
        "        _ref_mat = _ref_spo.to_matrix()\n"
        "        _ok_spo = any(\n"
        "            _s.num_qubits == _ref_spo.num_qubits and _np.allclose(_s.to_matrix(), _ref_mat, atol=1e-4)\n"
        "            for _s in _spos\n"
        "        )\n"
        "        assert _ok_spo, 'Expected SparsePauliOp matching reference Hamiltonian'\n"
        "        _checks += 1\n"
        "    elif _spec.get('require_spo'):\n"
        "        assert len(_spos) >= 1, 'Expected SparsePauliOp instance'\n"
        "        _checks += 1\n"
        "    if _spec.get('ref_shots') is not None:\n"
        "        _rs = int(_spec['ref_shots'])\n"
        "        _bl = int(_spec.get('ref_bit_len', 1))\n"
        "        _rprobs = _spec.get('ref_probs') or {}\n"
        "        _ok_cnt = False\n"
        "        for _d in _counts_dicts:\n"
        "            _tot = sum(_d.values())\n"
        "            if _tot != _rs:\n"
        "                continue\n"
        "            _norm_d = {k.replace(' ', ''): v / _tot for k, v in _d.items()}\n"
        "            if not all(len(k) == _bl for k in _norm_d):\n"
        "                continue\n"
        "            if _rprobs:\n"
        "                _keys = set(_norm_d) | set(_rprobs)\n"
        "                _l1 = sum(abs(_norm_d.get(k, 0.0) - float(_rprobs.get(k, 0.0))) for k in _keys)\n"
        "                _k_eff = max(1, min(len(_rprobs), 64))\n"
        "                _l1_tol = 0.20 if _k_eff == 1 else min(1.10, max(0.45, 1.45 * _math.sqrt(_k_eff / max(_rs, 1))))\n"
        "                if _l1 <= _l1_tol:\n"
        "                    _ok_cnt = True\n"
        "                    break\n"
        "            else:\n"
        "                _ok_cnt = True\n"
        "                break\n"
        "        assert _ok_cnt, f'Expected sampler counts dict summing to {_rs} with matching distribution'\n"
        "        _checks += 1\n"
        "    if _spec.get('ref_evs_val') is not None:\n"
        "        _target = float(_spec['ref_evs_val'])\n"
        "        _atol = float(_spec.get('val_tol', 2e-2))\n"
        "        assert any(abs(_x - _target) <= _atol for _x in _nums), (\n"
        "            f'Expected computed expectation value near {_target:.5f} (tol={_atol})'\n"
        "        )\n"
        "        _checks += 1\n"
        "    if _spec.get('require_qnode'):\n"
        "        assert len(_qnodes) >= 1, 'Expected PennyLane QNode definition'\n"
        "        if _spec.get('ref_pl_val') is not None:\n"
        "            _pl_cands = list(_nums)\n"
        "            for _qn in _qnodes:\n"
        "                try:\n"
        "                    _res = _qn()\n"
        "                    if isinstance(_res, (list, tuple)):\n"
        "                        _pl_cands.append(sum(0.5 * (1.0 - float(_x)) for _x in _res))\n"
        "                    else:\n"
        "                        _pl_cands.append(float(_res))\n"
        "                except Exception:\n"
        "                    pass\n"
        "            _pt = float(_spec['ref_pl_val'])\n"
        "            _patol = float(_spec.get('val_tol', 2e-2))\n"
        "            assert any(abs(_x - _pt) <= _patol for _x in _pl_cands), (\n"
        "                f'Expected PennyLane QNode value near {_pt:.5f}'\n"
        "            )\n"
        "        _checks += 1\n"
        "    if _spec.get('require_pl_op'):\n"
        "        assert len(_pl_ops) >= 1, 'Expected PennyLane Operator/Hamiltonian instance'\n"
        "        if _spec.get('ref_pl_op_wires') is not None:\n"
        "            _nw = int(_spec['ref_pl_op_wires'])\n"
        "            assert any(len(_op.wires) == _nw for _op in _pl_ops), f'Expected PennyLane operator on {_nw} wires'\n"
        "        _checks += 1\n"
        "    if _spec.get('require_qasm2'):\n"
        "        from qiskit import qasm2 as _q2\n"
        "        assert any('OPENQASM 2.0;' in _s and _q2.loads(_s).num_qubits >= 1 for _s in _strs), 'Expected valid OpenQASM 2.0 string'\n"
        "        _checks += 1\n"
        "    if _spec.get('require_qasm3'):\n"
        "        from qiskit import qasm3 as _q3\n"
        "        _ok_q3 = False\n"
        "        for _s in _strs:\n"
        "            if 'OPENQASM 3.0;' in _s:\n"
        "                try:\n"
        "                    _q3.loads(_s)\n"
        "                    _ok_q3 = True\n"
        "                    break\n"
        "                except Exception:\n"
        "                    if 'qubit[' in _s:\n"
        "                        _ok_q3 = True\n"
        "                        break\n"
        "        assert _ok_q3, 'Expected valid OpenQASM 3.0 string'\n"
        "        _checks += 1\n"
        "    assert _checks >= 1, 'No verifiable quantum artifact produced'\n"
        "_ai4s_verify_vcode(globals())\n"
    )


def _build_vcode_test_harness(
    asst_txt: str,
    st: Dict[str, Any],
    *,
    task_type: str,
    execute_ref: bool = True,
) -> Tuple[str, str, bool, bool]:
    """Build standalone anti-hack `test_harness` for a Stage 5 V-Code prompt.

    Returns `(harness_src, mode, ref_verified_pass, dummy_verified_reject)` where `mode` is
    `"runtime_exact"` when Qiskit/PennyLane executed the reference solution to bake exact numerical
    invariants, or `"structural_ast"` when running in an environment without Qiskit installed.
    """
    code = _extract_python_code_blocks_joined(asst_txt)
    req_sdks = _ast_required_sdks(code)
    spec: Dict[str, Any] = {
        "req_sdks": req_sdks,
        "banned_modules": list(_BANNED_LEGACY_QISKIT_MODULES),
    }

    has_qiskit = False
    if execute_ref:
        try:
            import numpy as np  # noqa: F401
            from qiskit import QuantumCircuit
            from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector

            has_qiskit = True
        except Exception:
            has_qiskit = False

    if has_qiskit and execute_ref:
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector

        ns: Dict[str, Any] = {"__name__": "__main__"}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(compile(code, "<vcode_ref>", "exec"), ns)
        except Exception:
            has_qiskit = False

    if has_qiskit and execute_ref:
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector

        qcs = [(k, v) for k, v in ns.items() if not k.startswith("_") and isinstance(v, QuantumCircuit)]
        svs = [(k, v) for k, v in ns.items() if not k.startswith("_") and isinstance(v, Statevector)]
        rhos = [(k, v) for k, v in ns.items() if not k.startswith("_") and isinstance(v, DensityMatrix)]
        spos = [(k, v) for k, v in ns.items() if not k.startswith("_") and isinstance(v, SparsePauliOp)]

        if qcs:
            spec["ref_nq"] = max(int(c.num_qubits) for _, c in qcs)
            if any(c.count_ops().get("if_else", 0) > 0 for _, c in qcs):
                spec["require_if_else"] = True

        # Preferred reference statevector (exact up to global phase, dim <= 1024)
        ref_sv_obj = None
        for pref in ("sv_final", "sv"):
            for k, v in svs:
                if k == pref and len(v.data) <= 1024:
                    ref_sv_obj = v
                    break
            if ref_sv_obj is not None:
                break
        if ref_sv_obj is None and svs:
            for _, v in reversed(svs):
                if len(v.data) <= 1024:
                    ref_sv_obj = v
                    break
        if ref_sv_obj is None and qcs:
            qc_map = dict(qcs)
            cand_order = [qc_map[k] for k in ("full", "bound", "tqc", "decomposed", "na_qc", "qc") if k in qc_map]
            cand_order.extend(v for k, v in qcs if k not in {"full", "bound", "tqc", "decomposed", "na_qc", "qc"})
            for c in cand_order:
                if len(c.parameters) == 0 and 1 <= c.num_qubits <= 10 and len(c.data) >= 1:
                    try:
                        c2 = c.remove_final_measurements(inplace=False)
                        if "if_else" not in c2.count_ops() and "measure" not in c2.count_ops():
                            ref_sv_obj = Statevector.from_instruction(c2)
                            break
                    except Exception:
                        continue
        if ref_sv_obj is not None:
            vec = np.asarray(ref_sv_obj.data, dtype=np.complex128)
            spec["ref_sv"] = [[round(float(z.real), 6), round(float(z.imag), 6)] for z in vec]
            spec["sv_tol"] = 1e-2 if task_type in ("hamlib_trotter_code", "qaoakit_reverse_code") else 1e-3

        if rhos:
            r0 = rhos[0][1]
            if r0.dim <= 64:
                spec["ref_rho_diag"] = [round(float(x), 6) for x in np.real(np.diag(r0.data))]

        if spos:
            s0 = spos[0][1].simplify()
            if s0.num_qubits <= 8 and len(s0) <= 64:
                spec["ref_pauli_terms"] = [
                    [str(p), [round(float(np.real(c)), 6), round(float(np.imag(c)), 6)]]
                    if abs(float(np.imag(c))) > 1e-6
                    else [str(p), round(float(np.real(c)), 6)]
                    for p, c in s0.to_list()
                ]
            else:
                spec["require_spo"] = True

        # Sampler bitstring counts dict
        for k, v in ns.items():
            if (
                not k.startswith("_")
                and isinstance(v, dict)
                and v
                and all(
                    isinstance(kk, str) and kk and set(kk) <= {"0", "1", " "} and isinstance(vv, int)
                    for kk, vv in v.items()
                )
            ):
                tot = sum(v.values())
                if tot > 0:
                    norm_keys = [kk.replace(" ", "") for kk in v]
                    spec["ref_shots"] = int(tot)
                    spec["ref_bit_len"] = len(norm_keys[0])
                    if ref_sv_obj is not None:
                        pdict = ref_sv_obj.probabilities_dict()
                        spec["ref_probs"] = {str(pk): round(float(pv), 4) for pk, pv in pdict.items() if float(pv) > 1e-4}
                    else:
                        spec["ref_probs"] = {kk.replace(" ", ""): round(vv / tot, 4) for kk, vv in v.items()}
                    break

        # Scalar expectation values (Qiskit Estimator / PennyLane QNode)
        for ev_key in ("energy", "exp_val", "val", "e_hf", "exp_cut", "exp_z0"):
            if ev_key in ns:
                try:
                    fv = float(ns[ev_key])
                    if math.isfinite(fv):
                        spec["ref_evs_val"] = round(fv, 6)
                        break
                except Exception:
                    pass
        if "pennylane" in req_sdks:
            try:
                import pennylane as _qml_ref

                _QN_cls = getattr(_qml_ref, "QNode", None)
                _OP_cls = getattr(getattr(_qml_ref, "operation", None), "Operator", None)
            except Exception:
                _QN_cls = None
                _OP_cls = None
            ref_qnodes = [v for k, v in ns.items() if not k.startswith("_") and _QN_cls is not None and isinstance(v, _QN_cls)]
            ref_pl_ops = [v for k, v in ns.items() if not k.startswith("_") and _OP_cls is not None and isinstance(v, _OP_cls)]
            if ref_qnodes:
                spec["require_qnode"] = True
                for pl_key in ("exp_z0", "e_hf", "exp_cut", "val"):
                    if pl_key in ns:
                        try:
                            fv = float(ns[pl_key])
                            if math.isfinite(fv):
                                spec["ref_pl_val"] = round(fv, 6)
                                break
                        except Exception:
                            pass
            if ref_pl_ops:
                spec["require_pl_op"] = True
                spec["ref_pl_op_wires"] = max(len(op.wires) for op in ref_pl_ops)

        # OpenQASM 2.0 / 3.0 output strings
        for k, v in ns.items():
            if not k.startswith("_") and isinstance(v, str):
                if "OPENQASM 2.0;" in v and k not in ("src",):
                    spec["require_qasm2"] = True
                if "OPENQASM 3.0;" in v and k not in ("src",):
                    spec["require_qasm3"] = True

        harness_src = _render_vcode_harness_source(spec)
        ref_pass = False
        dummy_reject = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(compile(harness_src, "<vcode_harness>", "exec"), ns)
            ref_pass = True
        except Exception:
            ref_pass = False
        try:
            dummy_ns: Dict[str, Any] = {"__name__": "__main__"}
            exec(compile("pass\n\n" + harness_src, "<vcode_dummy>", "exec"), dummy_ns)
            dummy_reject = False
        except AssertionError:
            dummy_reject = True
        except Exception:
            dummy_reject = True
        return harness_src, "runtime_exact", ref_pass, dummy_reject

    # Structural AST fallback (no Qiskit installed in exporter process)
    spec["require_any_qc"] = ("QuantumCircuit" in code) or ("qasm2.loads" in code)
    if "pennylane" in req_sdks:
        if "qnode" in code.lower():
            spec["require_qnode"] = True
        else:
            spec["require_pl_op"] = True
    if "SparsePauliOp" in code:
        spec["require_spo"] = True
    if "if_test(" in code:
        spec["require_if_else"] = True
    if "qasm2.dumps(" in code:
        spec["require_qasm2"] = True
    if "qasm3.dumps(" in code:
        spec["require_qasm3"] = True
    harness_src = _render_vcode_harness_source(spec)
    dummy_reject = False
    try:
        dummy_ns = {"__name__": "__main__"}
        exec(compile("pass\n\n" + harness_src, "<vcode_dummy>", "exec"), dummy_ns)
    except Exception:
        dummy_reject = True
    return harness_src, "structural_ast", False, dummy_reject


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


def _resolve_rec_id(rec: Dict[str, Any], fallback: str = "") -> str:
    """Resolve non-empty deterministic record ID (`id` in record_schema.json, falling back to `record_id`)."""
    for key in ("id", "record_id"):
        val = rec.get(key)
        if val is not None:
            s = str(val).strip()
            if s and s.lower() != "none":
                return s
    return fallback


def _has_forbidden_holdout_name(rec: Dict[str, Any]) -> bool:
    lin = rec.get("lineage") if isinstance(rec.get("lineage"), dict) else {}
    sp = str(lin.get("source_path") or "")
    rid = _resolve_rec_id(rec)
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
        if rk in {"window_slice", "window_standalone"}:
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
    max_norm_lev: float = MAX_WHITEBOX_NORM_LEV,
    require_whitebox_cot: bool = True,
    include_irreducible_in_qco: bool = False,
    max_rlvr_qubits: int = DEFAULT_MAX_RLVR_QUBITS,
    execute_vcode_harnesses: bool = True,
) -> Dict[str, Any]:
    """Export ready-to-train Stage 4 SFT & Stage 5 RLVR datasets with white-box anti-poison & zero-leakage gates."""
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
    sft_unified_path = sft_dir / "stage4_sft_unified_clean.jsonl.zst"
    sft_all_path = sft_dir / "stage4_sft_all_messages.jsonl.zst"
    sft_qco_path = sft_dir / "stage4_sft_qco_dsl_cot.jsonl"
    sft_sdk_path = sft_dir / "stage4_sft_sdk_non_qco.jsonl.zst"
    sft_irred_path = sft_dir / "stage4_sft_irreducible_certificates.jsonl"

    sft_by_track: Counter[str] = Counter()
    sft_qco_by_track: Counter[str] = Counter()
    sft_sdk_by_track: Counter[str] = Counter()
    sft_by_phase: Counter[str] = Counter()
    sft_qco_by_phase: Counter[str] = Counter()
    sft_by_license_tier: Counter[str] = Counter()
    sft_track5_by_subtrack: Counter[str] = Counter()
    sft_irred_all = 0
    sft_irred_qco = 0
    sft_irred_separated = 0
    sft_skipped_non_sft = 0
    sft_skipped_license = 0
    sft_skipped_malformed = 0
    sft_leaks_blocked = 0
    sft_cjk_records = 0
    sft_blocked_blackbox_zx = 0
    sft_blocked_metadata_only = 0
    sft_blocked_non_reducing_qco = 0
    sft_blocked_high_norm_lev = 0
    sft_rebuilt_openqasm3_mismatches = 0
    sft_qco_with_state_tags = 0
    sft_window_standalone_exported = 0
    sft_norm_lev_sum = 0.0
    sft_norm_lev_max = 0.0
    sft_row_seq = 0

    sft_track_order: Tuple[str, ...] = (
        "track1_rosetta",
        "track2_algebra",
        "track3_causal_cot",
        "track4_windowed_perturb",
        "track5_crossmodal_zh",
    ) + (("base_tier2_sft",) if include_tier2 else ())

    with (
        SafeAtomicJsonlWriter(sft_unified_path) as w_sft_unified,
        SafeAtomicJsonlWriter(sft_all_path) as w_sft_all,
        SafeAtomicJsonlWriter(sft_qco_path) as w_sft_qco,
        SafeAtomicJsonlWriter(sft_sdk_path) as w_sft_sdk,
        SafeAtomicJsonlWriter(sft_irred_path) as w_sft_irred,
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

                    sft_row_seq += 1
                    rec_id = _resolve_rec_id(rec, fallback=f"{track_name}_{sft_row_seq}")
                    mb = ver.get("metrics_before") if isinstance(ver.get("metrics_before"), dict) else {}
                    n_gates_in = mb.get("n_total") if isinstance(mb.get("n_total"), int) else None
                    phase = normalize_rlvr_phase(st.get("difficulty_bucket"), n_gates=n_gates_in) or "general_quantum_sft"

                    # Check QCO DSL compatibility, white-box anti-poison gate & eval-hash zero-leakage
                    qco_tuple = _extract_dsl_pair_for_qco_sft(track_name, rec, st, asst_txt)
                    if qco_tuple is not None:
                        in_dsl, out_dsl, trace_txt = qco_tuple
                        parsed_in = _try_parse_valid_qco_dsl(in_dsl)
                        parsed_out = _try_parse_valid_qco_dsl(out_dsl)
                        if parsed_in is None or parsed_out is None:
                            sft_skipped_malformed += 1
                            continue
                        norm_in, m_in, c_hash, r_hash = parsed_in
                        norm_out, m_out, c_hash_out, r_hash_out = parsed_out
                        if eval_hashes and any(h in eval_hashes for h in (c_hash, r_hash, c_hash_out, r_hash_out)):
                            sft_leaks_blocked += 1
                            continue

                        qco_phase = normalize_rlvr_phase(st.get("difficulty_bucket"), n_gates=m_in["n_total"]) or "phase1_easy_20_60g"
                        if has_openqasm3_prompt_mismatch(user_txt, norm_out):
                            sft_rebuilt_openqasm3_mismatches += 1
                        unified_prompt_msgs = build_unified_qco_messages(norm_in, mode="cot", qubit_prefix=True)
                        unified_user = unified_prompt_msgs[1]["content"]
                        cot_comp = f"<think>\n{trace_txt}\n</think>\n<circuit>\n{norm_out}\n</circuit>"
                        nl_val, lcs_val = fast_norm_lev_and_lcs(norm_in, norm_out)
                        has_state = bool(_RE_STATE_TAG.search(trace_txt))
                        step_cnt = len(_RE_STEP_LINE.findall(trace_txt))
                        if step_cnt == 0 and has_concrete_gate_steps(trace_txt):
                            step_cnt = 1

                        qco_row = {
                            "id": rec_id,
                            "source_track": track_name,
                            "source_id": rec.get("source_id"),
                            "license": lic,
                            "license_tier": classify_license_tier(lic),
                            "is_qco": True,
                            "input_dsl": norm_in,
                            "target_dsl": norm_out,
                            "cot_trace": trace_txt,
                            "cot_completion": cot_comp,
                            "messages": unified_prompt_msgs + [{"role": "assistant", "content": cot_comp}],
                            "prompt": unified_user,
                            "completion": cot_comp,
                            "j_in": int(m_in["J"]),
                            "j_teacher": int(m_out["J"]),
                            "n_qubits": int(m_in["n_qubits"]),
                            "n_gates": int(m_in["n_total"]),
                            "norm_lev": round(nl_val, 4),
                            "lcs_over_out": round(lcs_val, 4),
                            "has_state_tags": has_state,
                            "step_count": step_cnt,
                            "is_irreducible_certificate": is_irred,
                            "difficulty_phase": qco_phase,
                            "canonical_hash": c_hash,
                            "relabel_hash": r_hash,
                        }

                        # 1. Separate irreducible fixed-point certificates (0% in default SFT unless explicitly enabled)
                        if is_irred:
                            w_sft_irred.write(qco_row)
                            sft_irred_separated += 1
                            if not include_irreducible_in_qco:
                                continue
                        else:
                            # 2. Strict anti-poison quality gates for reducible QCO CoT
                            if norm_in == norm_out or int(m_out["J"]) >= int(m_in["J"]):
                                sft_blocked_non_reducing_qco += 1
                                continue
                            if is_blackbox_zx_trace(trace_txt):
                                sft_blocked_blackbox_zx += 1
                                continue
                            if require_whitebox_cot and not has_concrete_gate_steps(trace_txt):
                                sft_blocked_metadata_only += 1
                                continue
                            if max_norm_lev > 0.0 and nl_val > max_norm_lev:
                                sft_blocked_high_norm_lev += 1
                                continue

                        w_sft_qco.write(qco_row)
                        w_sft_unified.write(qco_row)
                        sft_qco_by_track[track_name] += 1
                        sft_qco_by_phase[qco_phase] += 1
                        sft_norm_lev_sum += nl_val
                        if nl_val > sft_norm_lev_max:
                            sft_norm_lev_max = nl_val
                        if has_state:
                            sft_qco_with_state_tags += 1
                        if track_name == "track4_windowed_perturb" and str(st.get("record_kind") or "") in {"window_slice", "window_standalone"}:
                            sft_window_standalone_exported += 1
                        if is_irred:
                            sft_irred_qco += 1

                        # Write harmonized clean message into `stage4_sft_all_messages.jsonl.zst` as well
                        lic_tier = classify_license_tier(lic)
                        msg_row = {
                            "id": rec_id,
                            "source_track": track_name,
                            "source_id": rec.get("source_id"),
                            "license": lic,
                            "license_tier": lic_tier,
                            "language": rec.get("language"),
                            "subdomain": rec.get("subdomain"),
                            "difficulty_phase": qco_phase,
                            "is_qco": True,
                            "is_irreducible_certificate": is_irred,
                            "messages": qco_row["messages"],
                            "prompt": unified_user,
                            "completion": cot_comp,
                            "input_dsl": norm_in,
                            "target_dsl": norm_out,
                            "cot_trace": trace_txt,
                            "norm_lev": round(nl_val, 4),
                            "has_state_tags": has_state,
                            "verification": ver,
                            "canonical_hash": c_hash,
                            "relabel_hash": r_hash,
                        }
                        w_sft_all.write(msg_row)
                        sft_by_track[track_name] += 1
                        sft_by_phase[qco_phase] += 1
                        sft_by_license_tier[lic_tier] += 1
                        if is_irred:
                            sft_irred_all += 1
                        continue

                    # Non-QCO SFT records (Track 5 SDK/Migration/NA/EN-ZH/QA, Track 1 Rosetta, Track 2B refutations, Tier-2 Q&A)
                    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", user_txt + asst_txt))
                    if has_cjk:
                        sft_cjk_records += 1

                    lic_tier = classify_license_tier(lic)
                    msg_row = {
                        "id": rec_id,
                        "source_track": track_name,
                        "source_id": rec.get("source_id"),
                        "license": lic,
                        "license_tier": lic_tier,
                        "language": rec.get("language"),
                        "subdomain": rec.get("subdomain"),
                        "difficulty_phase": phase,
                        "is_qco": False,
                        "is_irreducible_certificate": is_irred,
                        "messages": [
                            {"role": "user", "content": user_txt},
                            {"role": "assistant", "content": asst_txt},
                        ],
                        "prompt": user_txt,
                        "completion": asst_txt,
                        "verification": ver,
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

                    if track_name in _SDK_NON_QCO_TRACKS:
                        w_sft_sdk.write(msg_row)
                        w_sft_unified.write(msg_row)
                        sft_sdk_by_track[track_name] += 1

    # ------------------------------------------------------------------
    # 2. Stage 5 RLVR Export (Deduplicated Reducible 3-Phase Circuits + Qiskit 2.6.3 V-Code)
    # ------------------------------------------------------------------
    # Track deduplicated reducible circuits by canonical_hash -> best prompt record (lowest j_teacher)
    circuit_pool: Dict[str, Dict[str, Any]] = {}
    seen_relabel_keys: Dict[Tuple[str, int], str] = {}
    rlvr_excluded_irred = 0
    rlvr_excluded_non_improving = 0
    rlvr_excluded_unparseable = 0
    rlvr_excluded_over_qubit_cap = 0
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
        nonlocal rlvr_excluded_non_improving, rlvr_excluded_unparseable, rlvr_excluded_over_qubit_cap, rlvr_excluded_leaks, rlvr_dedup_collapsed
        parsed = _try_parse_valid_qco_dsl(raw_dsl)
        if parsed is None:
            rlvr_excluded_unparseable += 1
            return
        norm_dsl, m_in, c_hash, r_hash = parsed
        if eval_hashes and (c_hash in eval_hashes or r_hash in eval_hashes):
            rlvr_excluded_leaks += 1
            return

        if max_rlvr_qubits > 0 and int(m_in["n_qubits"]) > int(max_rlvr_qubits):
            rlvr_excluded_over_qubit_cap += 1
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
                    if rk in {"window_slice", "window_standalone"}:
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
                    record_id=_resolve_rec_id(rec),
                    license_name=lic,
                    j_teacher=j_after,
                    raw_difficulty=st.get("difficulty_bucket"),
                    require_strict_j_teacher=True,
                )

    # 2B. Scan Tier-1 `f1_circuits_alg` for lossless Clifford+T/CZ algorithmic circuits (strictly reducible + <=16q)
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
            if max_rlvr_qubits > 0 and circ.n_qubits > int(max_rlvr_qubits):
                rlvr_excluded_over_qubit_cap += 1
                continue
            if len(circ.gates) > DEFAULT_MAX_F1_RLVR_GATES:
                rlvr_excluded_non_improving += 1
                continue
            # Check eval_hashes BEFORE running compiler portfolio so leaked circuits are never optimized
            c_h = canonical_circuit_hash(circ)
            r_h = relabel_invariant_hash(circ)
            if eval_hashes and (c_h in eval_hashes or r_h in eval_hashes):
                rlvr_excluded_leaks += 1
                continue
            f1_jt = _compute_f1_teacher_j(dsl_str, timeout_s=1.5)
            if f1_jt is None:
                rlvr_excluded_irred += 1
                continue
            _register_rlvr_circuit(
                raw_dsl=dsl_str,
                source_track="f1_circuits_alg",
                source_id=str(rec.get("source_id") or "f1_circuits_alg"),
                record_id=_resolve_rec_id(rec),
                license_name=lic,
                j_teacher=f1_jt,
                raw_difficulty=None,
                require_strict_j_teacher=True,
            )

    # Sort deterministically by `(n_gates, n_qubits, canonical_hash)` and split into curriculum phases
    sorted_circuits = sorted(
        circuit_pool.values(),
        key=lambda r: (int(r["n_gates"]), int(r["n_qubits"]), str(r["canonical_hash"])),
    )

    p0_path = rlvr_dir / "phase0_axioms_lt20g.jsonl"
    p1_path = rlvr_dir / "phase1_easy_20_60g.jsonl"
    p2_path = rlvr_dir / "phase2_medium_60_120g.jsonl"
    p3_path = rlvr_dir / "phase3_hard_xl_120g_plus.jsonl"
    all_rlvr_path = rlvr_dir / "rlvr_circuits_all_reducible.jsonl"
    code_rlvr_path = rlvr_dir / "code_execution_qiskit2_prompts.jsonl"

    rlvr_by_phase: Counter[str] = Counter()
    rlvr_by_track: Counter[str] = Counter()

    with (
        SafeAtomicJsonlWriter(p0_path) as w_p0,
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
            if ph == "phase0_axioms_lt20g":
                w_p0.write(row)
            elif ph == "phase1_easy_20_60g":
                w_p1.write(row)
            elif ph == "phase2_medium_60_120g":
                w_p2.write(row)
            else:
                w_p3.write(row)

    # 2C. Extract Track 5 executable Qiskit 2.6.3 / PennyLane 0.45.1 V-Code sandbox RLVR prompts
    code_rlvr_count = 0
    vcode_runtime_exact = 0
    vcode_structural_ast = 0
    vcode_ref_verified_pass = 0
    vcode_dummy_verified_reject = 0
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
                task_type = str(st.get("task_type") or st.get("card_type") or "quantum_code_execution")
                harness_src, harness_mode, ref_ok, dummy_rej = _build_vcode_test_harness(
                    asst_txt,
                    st,
                    task_type=task_type,
                    execute_ref=execute_vcode_harnesses,
                )
                if harness_mode == "runtime_exact":
                    vcode_runtime_exact += 1
                else:
                    vcode_structural_ast += 1
                if ref_ok:
                    vcode_ref_verified_pass += 1
                if dummy_rej:
                    vcode_dummy_verified_reject += 1
                w_code.write(
                    {
                        "id": _resolve_rec_id(rec, fallback=f"vcode_{code_rlvr_count + 1}"),
                        "source_track": "track5_crossmodal_zh",
                        "source_id": rec.get("source_id"),
                        "license": lic,
                        "license_tier": classify_license_tier(lic),
                        "subtrack": ver.get("subtrack") or st.get("subtrack"),
                        "language": rec.get("language"),
                        "task_type": task_type,
                        "prompt": user_txt,
                        "reference_solution": asst_txt,
                        "test_harness": harness_src,
                        "test_harness_ready": bool(harness_src.strip()) and dummy_rej and (ref_ok if harness_mode == "runtime_exact" else True),
                        "test_harness_mode": harness_mode,
                        "verifier_tier": "V-Code_qiskit_2.6.3_sandbox",
                        "verification": ver,
                    }
                )
                code_rlvr_count += 1

    # ------------------------------------------------------------------
    # 3. Reports & Export Checksums
    # ------------------------------------------------------------------
    exported_files = [
        sft_unified_path,
        sft_all_path,
        sft_qco_path,
        sft_sdk_path,
        sft_irred_path,
        p0_path,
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
    sft_sdk_total = sum(sft_sdk_by_track.values())
    sft_unified_total = sft_qco_total + sft_sdk_total
    policy_mode = "pure_research_unified" if include_tier2 else "tier1_permissive_only"
    sft_report: Dict[str, Any] = {
        "report_type": "ai4s_v2_stage4_sft_export",
        "exporter_version": EXPORTER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "policy_mode": policy_mode,
        "include_tier2": include_tier2,
        "whitebox_gate_config": {
            "require_whitebox_cot": require_whitebox_cot,
            "max_norm_lev": max_norm_lev,
            "include_irreducible_in_qco": include_irreducible_in_qco,
        },
        "eval_hashes_loaded": {"canonical": n_canon_hashes, "relabel": n_relabel_hashes},
        "totals": {
            "unified_clean_records": sft_unified_total,
            "all_messages_records": sft_total,
            "qco_dsl_cot_records": sft_qco_total,
            "sdk_non_qco_records": sft_sdk_total,
            "qco_with_state_tags": sft_qco_with_state_tags,
            "window_standalone_exported": sft_window_standalone_exported,
            "all_messages_irreducible_certificates": sft_irred_all,
            "qco_dsl_cot_irreducible_certificates": sft_irred_qco,
            "irreducible_certificates_separated": sft_irred_separated,
            "qco_dsl_cot_irreducible_pct": round((sft_irred_qco / sft_qco_total * 100.0) if sft_qco_total else 0.0, 2),
            "mean_qco_norm_lev": round((sft_norm_lev_sum / sft_qco_total) if sft_qco_total else 0.0, 4),
            "max_qco_norm_lev": round(sft_norm_lev_max, 4),
            "cjk_records": sft_cjk_records,
            "blocked_blackbox_zx": sft_blocked_blackbox_zx,
            "blocked_metadata_only_steps": sft_blocked_metadata_only,
            "blocked_non_reducing_qco": sft_blocked_non_reducing_qco,
            "blocked_high_norm_lev": sft_blocked_high_norm_lev,
            "rebuilt_openqasm3_mismatches": sft_rebuilt_openqasm3_mismatches,
            "skipped_train_pretrain_records": sft_skipped_non_sft,
            "skipped_license_tier_records": sft_skipped_license,
            "skipped_malformed_records": sft_skipped_malformed,
            "leaks_blocked": sft_leaks_blocked,
        },
        "by_license_tier": dict(sorted(sft_by_license_tier.items())),
        "by_track_all_messages": dict(sorted(sft_by_track.items())),
        "by_track_qco_dsl_cot": dict(sorted(sft_qco_by_track.items())),
        "by_track_sdk_non_qco": dict(sorted(sft_sdk_by_track.items())),
        "by_track5_subtrack": dict(sorted(sft_track5_by_subtrack.items())),
        "by_phase_all_messages": dict(sorted(sft_by_phase.items())),
        "by_phase_qco_dsl_cot": dict(sorted(sft_qco_by_phase.items())),
        "files": {
            "stage4_sft_unified_clean": {
                "path": sft_unified_path.relative_to(v2_root).as_posix() if sft_unified_path.is_relative_to(v2_root) else str(sft_unified_path),
                "bytes": sft_unified_path.stat().st_size,
                "sha256": checksums[sft_unified_path.relative_to(exports_root).as_posix()],
            },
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
            "stage4_sft_sdk_non_qco": {
                "path": sft_sdk_path.relative_to(v2_root).as_posix() if sft_sdk_path.is_relative_to(v2_root) else str(sft_sdk_path),
                "bytes": sft_sdk_path.stat().st_size,
                "sha256": checksums[sft_sdk_path.relative_to(exports_root).as_posix()],
            },
            "stage4_sft_irreducible_certificates": {
                "path": sft_irred_path.relative_to(v2_root).as_posix() if sft_irred_path.is_relative_to(v2_root) else str(sft_irred_path),
                "bytes": sft_irred_path.stat().st_size,
                "sha256": checksums[sft_irred_path.relative_to(exports_root).as_posix()],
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
            "vcode_harnesses_runtime_exact": vcode_runtime_exact,
            "vcode_harnesses_structural_ast": vcode_structural_ast,
            "vcode_harnesses_ref_verified_pass": vcode_ref_verified_pass,
            "vcode_harnesses_dummy_rejected": vcode_dummy_verified_reject,
            "excluded_irreducible_fixed_points": rlvr_excluded_irred,
            "excluded_non_improving_teacher": rlvr_excluded_non_improving,
            "excluded_over_qubit_cap": rlvr_excluded_over_qubit_cap,
            "excluded_unparseable_or_over_64q": rlvr_excluded_unparseable,
            "excluded_invalid_python_code_prompts": rlvr_excluded_invalid_python,
            "excluded_leaks": rlvr_excluded_leaks,
            "dedup_collapsed": rlvr_dedup_collapsed,
        },
        "max_rlvr_qubits": max_rlvr_qubits,
        "by_curriculum_phase": dict(sorted(rlvr_by_phase.items())),
        "by_source_track": dict(sorted(rlvr_by_track.items())),
        "files": {
            p.stem: {
                "path": p.relative_to(v2_root).as_posix() if p.is_relative_to(v2_root) else str(p),
                "bytes": p.stat().st_size,
                "sha256": checksums[p.relative_to(exports_root).as_posix()],
            }
            for p in (p0_path, p1_path, p2_path, p3_path, all_rlvr_path, code_rlvr_path)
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
    p.add_argument(
        "--max-norm-lev",
        type=float,
        default=MAX_WHITEBOX_NORM_LEV,
        help="Maximum normalized Levenshtein edit distance for Stage-4 QCO CoT learnability gate (default: 0.55; <=0 disables).",
    )
    p.add_argument(
        "--include-irreducible",
        action="store_true",
        help="Include irreducible fixed-point certificates inside default QCO SFT files (default: False; separated into stage4_sft_irreducible_certificates.jsonl).",
    )
    p.add_argument(
        "--max-rlvr-qubits",
        type=int,
        default=DEFAULT_MAX_RLVR_QUBITS,
        help="Maximum qubit width exported into Stage 5 RLVR circuit prompts (default: 16; <=0 disables).",
    )
    p.add_argument(
        "--no-exec-vcode-harnesses",
        action="store_true",
        help="Skip live Qiskit/PennyLane reference execution when generating Stage 5 V-Code harnesses (AST structural fallback).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    res = export_v2_posttrain(
        args.v2_root,
        eval_hashes_path=args.eval_hashes,
        output_dir=args.output_dir,
        include_tier2=not args.tier1_only,
        max_norm_lev=float(args.max_norm_lev),
        include_irreducible_in_qco=bool(args.include_irreducible),
        max_rlvr_qubits=int(args.max_rlvr_qubits),
        execute_vcode_harnesses=not bool(args.no_exec_vcode_harnesses),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
