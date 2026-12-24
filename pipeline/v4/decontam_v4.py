#!/usr/bin/env python3
"""5-Level Anti-Isomorphism Decontamination Firewall v4.0 (Master Spec §7.4.3).

Zero raw benchmark text is ever stored in the serialized index (`decontam_v4_5level.json`):
only irreversible one-way cryptographic hashes and public benchmark IDs / forbidden paths.

Five Defense Levels:
  Level 1 — Metadata, Forbidden Paths & Hard Time-Blind Cutoff:
    - NA-CompBench 22 forbidden arXiv IDs (8 Dev + 14 Test, version-agnostic)
    - Frozen 200-paper heldout_arxiv_2026_bpb arXiv IDs & title hashes
    - Hard Post-Cutoff time-blind holdout gate (>= 2026-11-01 / arXiv >= 2611.*)
    - NA-CompBench 35 forbidden (repo, file_path) pairs & 33 unique filenames
      (adder_8.qasm, qft_n29.qasm, wstate_n380.qasm, adder_n10.qasm, 9 MQT Bench, 22 QuSpect)
    - FEYNMAN_OOD_EVAL_STEMS (52 stems) & internal H01-H05 holdout generator patterns
    - External quantum & general benchmark repo/URL/filename patterns
      (FTCircuitBench, QuOptBench, QBugLM, QCircuitBench, QuanBench+, Qiskit HumanEval, CMMLU, etc.)
  Level 2 — Text Exact SHA-256, 80-Char Boilerplate-Guarded Anchors, CRT-Coprime 13-gram & Python AST:
    - All 50 v3 sources + NA-CompBench raw SHA-256 + newly indexed external v4 benchmarks
    - Token-aligned 80-char start & middle anchors (with parity offsets 0 & 1 for 100% CRT recall
      under query stride=2, plus strict import/license/boilerplate false-positive guard)
    - LaTeX-safe 13-gram shingles (odd index strides coprime to query stride 2)
    - Comment/docstring-stripped Python AST function-body hashes
  Level 3 — 16-Gate Contiguous Sliding Window Hash (`pywin16:` + `pyseq1:`):
    - Bit-compatible with `decontaminate_na_compbench.py` & `build_rosetta_na_bench.py`
    - Local register alpha-renaming + symmetric 2Q sorting + entropy guard on new windows
  Level 4 — Qubit-Relabel Invariant WL-DAG Graph Isomorphism Hash (`pywl1:` + `pyskel1:` + legacy):
    - 4-round Weisfeiler-Lehman Gate-DAG orbit hash (invariant to qubit permutation,
      register renaming, angle formatting, and disjoint-wire reordering)
    - Angle-agnostic skeleton hash (`pyskel1:`) for holdout & nontrivial benchmark circuits
    - Legacy DSL canonical/relabel/wl2 hashes
  Level 5 — Eigen-Spectrum & Heisenberg Causal Lightcone Fingerprint (`spec:` + `heis:` + `heisl5:`):
    - Exact pure-NumPy unitary eigenphase-gap cyclic canonical spectrum (`spec:`) for 2 <= n <= 8
      (bit-compatible with `corpus_cleaner.py:compute_layer4_spectral_fingerprint`, invariant to
      global phase, qubit permutation, gate basis/decomposition rewrite, and U <-> U^dagger)
    - Commutation-aware Heisenberg X/Z causal lightcone profile (`heis:` + `heisl5:`) with
      anti-saturation guard for larger circuits.
"""

from __future__ import annotations

import ast
import cmath
import glob
import gzip
import hashlib
import json
import math
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

# Prevent OpenBLAS/MKL from spawning dozens of threads on small <=256x256 matrices
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import numpy as np
except Exception:  # pragma: no cover - optional pure-Python fallback
    np = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Constants & Canonical Blocklists (Public IDs / Filenames Only — Zero Raw Text)
# ---------------------------------------------------------------------------

DEFAULT_POST_CUTOFF_DATE = "2026-11-01"
DEFAULT_POST_CUTOFF_ARXIV_YYMM = 2611

NA_COMPBENCH_22_ARXIV_IDS: tuple[str, ...] = (
    # Dev (8)
    "2601.18767",
    "2605.00794",
    "2608.29756",
    "2611.17182",
    "2611.21840",
    "2611.23888",
    "2611.25723",
    "2611.26884",
    # Test (14)
    "2607.09976",
    "2607.11665",
    "2607.28499",
    "2608.03962",
    "2608.09509",
    "2608.09578",
    "2608.17136",
    "2608.20443",
    "2609.08233",
    "2610.03686",
    "2610.05222",
    "2610.25350",
    "2610.30315",
    "2610.33188",
)

# Additional known external quantum benchmark source arXiv papers (e.g. QuOptBench)
EXTERNAL_BENCH_ARXIV_IDS: tuple[str, ...] = (
    "2610.29170",  # QuOptBench (Turning Quantum Compiler Configuration Selection Upside Down)
)

NA_COMPBENCH_35_REPO_FILES: tuple[tuple[str, str], ...] = (
    ("meamy/feynman", "benchmarks/qasm/adder_8.qasm"),
    ("munich-quantum-toolkit/bench", "cdkm_ripple_carry_adder/mqt_cdkm_ripple_carry_adder_n10.qasm"),
    ("munich-quantum-toolkit/bench", "cdkm_ripple_carry_adder/mqt_cdkm_ripple_carry_adder_n24.qasm"),
    ("munich-quantum-toolkit/bench", "cdkm_ripple_carry_adder/mqt_cdkm_ripple_carry_adder_n48.qasm"),
    ("munich-quantum-toolkit/bench", "half_adder/mqt_half_adder_n11.qasm"),
    ("munich-quantum-toolkit/bench", "modular_adder/mqt_modular_adder_n10.qasm"),
    ("munich-quantum-toolkit/bench", "qftentangled/mqt_qftentangled_n12.qasm"),
    ("munich-quantum-toolkit/bench", "qftentangled/mqt_qftentangled_n14.qasm"),
    ("munich-quantum-toolkit/bench", "qftentangled/mqt_qftentangled_n7.qasm"),
    ("munich-quantum-toolkit/bench", "qwalk/mqt_qwalk_n4.qasm"),
    ("pnnl/nwqbench", "nwq_bench/adder/qasm/adder_n10.qasm"),
    ("pnnl/qasmbench", "large/qft_n29/qft_n29.qasm"),
    ("pnnl/qasmbench", "large/wstate_n380/wstate_n380.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2607.09976_vqe_style_diagnostic_kernel_4.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2607.11665_index_transposition_v3_4.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2607.28499_wave2d_bright_flux_rotation_rx_5.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2607.28499_wave2d_givens_transform_g_6.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2607.28499_wave2d_phase_transform_p_8.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.03962_poor_mans_cat_parity_sampler_9.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.09509_boson_sampling_4mode_2photon_5.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.09509_boson_sampling_optimized_1010_4.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.09509_three_photon_bs_unit_gray_4.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.09578_highest_bit_const_adder_dirty_7.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.09578_highest_bit_const_adder_uncompute_6.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.09578_mch_dirty_ancilla_9.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.17136_coin_controlled_increment_3q_4.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2608.20443_quantum_switch_fredkin_wiring_6.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2609.08233_global_cz_16_16.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.03686_aim_onebody_target_action_6.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.03686_complementary_pair_cswap_network_n5_10.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.03686_cswap_swap_tree_10leaf_14.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.05222_bcfe_bell_part_3q_6.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.25350_su3_singlet_prep_6.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.30315_deutsch_jozsa_n4_clifford_t_4.qasm"),
    ("quspect/arxiv-circuits", "circuits/arxiv2610.33188_hamming_weight_one_hot_counter_7.qasm"),
)

NA_COMPBENCH_UNIQUE_FILENAMES: frozenset[str] = frozenset(
    Path(fp).name.lower() for _, fp in NA_COMPBENCH_35_REPO_FILES
)

# Canonical locked Feynman OOD benchmark stems (52 stems, synced with pipeline/v2_refiner.py)
FEYNMAN_OOD_EVAL_STEMS: frozenset[str] = frozenset(
    {
        "tof_3", "tof_4", "tof_5",
        "barenco_tof_3", "barenco_tof_4", "barenco_tof_5",
        "mod5_4", "vbe_adder_3",
        "rc_adder_2", "rc_adder_3", "rc_adder_4", "rc_adder_6",
        "qcla_com_4", "qcla_com_7", "qcla_mod_4", "qcla_mod_7", "qcla_adder_10",
        "mod_mult_55", "mod_mult_55_core",
        "gf2^2_mult", "gf2^3_mult", "gf2^4_mult",
        "gf2_2_mult", "gf2_3_mult", "gf2_4_mult",
        "csla_mux_3", "csum_mux_9",
        "grover_4", "grover_5",
        "ham_3", "ham_7", "ham_7_core", "ham15-low",
        "hwb4", "hwb6", "miller_11",
        "decod24_v0", "decod24_v2",
        "4gt11_82", "4gt13_92", "alu_v0_27", "one_two_three_v0_98",
        "graycode6", "graycode6_ct", "mod_red_21", "qft_4", "adder_8",
    }
)

# Holdout generator / internal benchmark code signatures (checked in path AND raw text)
HOLDOUT_CODE_PATTERNS: tuple[str, ...] = (
    "benchmarks/na_compbench",
    "locked_test/test.jsonl",
    "na_compbench_decontam_fingerprints.json",
    "def generate_h01_dtqw",
    "def generate_h02_long_range_iqp",
    "def generate_h03_daubechies",
    "def generate_h04_crypto_sbox",
    "def generate_h05_givens",
    "h01_dtqw_coin_walk",
    "h02_long_range_iqp",
    "h03_daubechies_wavelet",
    "h04_crypto_sbox_rot",
    "h05_givens_fermionic_2d",
)

# External eval repo / URL / file path patterns (checked ONLY against metadata paths/URLs/repos,
# NEVER against arbitrary prose citations so papers referencing benchmarks are NOT false-positived)
FORBIDDEN_BENCHMARK_PATH_PATTERNS: tuple[str, ...] = (
    "peizhiliu168/ftcircuitbench",
    "ftcircuitbench",
    "qachub/qbuglm",
    "qbuglm",
    "quoptbench",
    "qcircuitbench",
    "quanbench",
    "qiskit-humaneval",
    "qiskit_humaneval",
    "quantum_humaneval",
    "quantum_api_drift",
    "qcore_cpt_bench",
    "qasm3_stim_fim_150",
    "quantum_matrix_40",
    "rosetta_na_eval",
    "hamsim_vqe_eval",
    "irreducible_100_eval",
    "long_stress_50_eval",
    "eval_isolated",
    "eval_nc_private",
    "heldout_arxiv_2024_2026_bpb",
    "heldout_arxiv_2026_bpb",
    "haonan-li/cmmlu",
    "ceval-exam",
    "tiger-lab/mmlu-pro",
    "mmlu_pro",
    "m-a-p/supergpqa",
    "supergpqa",
    "ugphysics",
    "quantumbench",
    "humaneval_plus",
    "humaneval+",
    "mbpp_plus",
    "livecodebench",
    "instruction_following_eval",
    "bigcodebench",
    "phybench",
    "olympiadbench",
)

# ---------------------------------------------------------------------------
# Regexes & Fast-Gate Tokens
# ---------------------------------------------------------------------------

_QUANTUM_FAST_TRIGGERS: tuple[str, ...] = (
    "OPENQASM",
    "openqasm",
    "qreg ",
    "qubit[",
    "QuantumCircuit",
    "@qfunc",
    "generate_h01_",
    "generate_h02_",
    "generate_h03_",
    "generate_h04_",
    "generate_h05_",
    "h01_dtqw_coin_walk",
    "h02_long_range_iqp",
    "h03_daubechies_wavelet",
    "h04_crypto_sbox_rot",
    "h05_givens_fermionic_2d",
    "na_compbench",
)

_RE_ARXIV_ID = re.compile(
    r"(?:arxiv(?:\.org/(?:abs|pdf|e-print)/|\s*:\s*|))?(\b\d{4}\.\d{4,5})(?:v\d+)?\b",
    re.IGNORECASE,
)
_RE_DATE_ISO = re.compile(r"\b(20\d{2})[-/.](\d{2})(?:[-/.](\d{2}))?\b")
_RE_LATEX_TITLE = re.compile(r"\\title\s*(?:\[[^\]]*\])?\s*\{([^{}]{15,400})\}", re.DOTALL)

_RE_LATEX_ENV = re.compile(r"\\(?:begin|end)\{[^}]+\}")
_RE_LATEX_CMD = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|left|right|bigl|bigr|Bigl|Bigr|mathrm|mathbf|mathcal|mathbb|mathfrak|"
    r"text|textbf|textit|operatorname|hat|bar|tilde|vec|dot|ddot|overline|underline|ket|bra|braket|"
    r"rangle|langle|cdot|cdots|ldots|times|otimes|oplus|dagger|hbar|partial|nabla|infty|approx|equiv|"
    r"sim|simeq|leq|geq|neq|pm|mp|sum|prod|int|oint|lim|sin|cos|tan|exp|log|ln|det|tr|Tr|quad|qquad|"
    r"displaystyle|scriptstyle|nonumber|notag|label|ref|eqref|cite|emph|rm|bf|it|cal)\b"
)
_RE_SYNTH_HEADER = re.compile(
    r"^(?:#\s*\[[^\n]+\]|#\s*===\s*File:[^\n]+|(?:#|//|--|%)\s*(?:File|Notebook|Source|Repo|Tier):\s*[^\n]+)\n+",
    re.M,
)
_RE_LICENSE_BOILERPLATE = re.compile(
    r"(?im)^(?:#|//|\*|/\*|\s)*(?:copyright\s*\(?c\)?|spdx-license-identifier|licensed\s+under|"
    r"permission\s+is\s+hereby\s+granted|redistribution\s+and\s+use\s+in\s+source|"
    r"this\s+code\s+is\s+part\s+of\s+qiskit|all\s+rights\s+reserved|apache\s+license|"
    r"mit\s+license|bsd\s+\d-clause).*$"
)
_RE_IMPORT_BOILERPLATE = re.compile(
    r"(?im)^\s*(?:from\s+[A-Za-z0-9_.]+\s+import\s+[^\n]+|import\s+[A-Za-z0-9_.,\s]+|"
    r"#include\s+[<\"][^>\"]+[>\"]|using\s+namespace\s+[^\n;]+;|"
    r"openqasm\s+\d+(?:\.\d+)?\s*;|include\s+\"(?:qelib1|stdgates)\.inc\"\s*;|"
    r"(?:qreg|creg)\s+[A-Za-z_]\w*\s*\[\s*\d+\s*\]\s*;|"
    r"(?:qubit|bit)\s*(?:\[\s*\d+\s*\])?\s+[A-Za-z_]\w*\s*;)\s*$"
)
_RE_WORD_TOK = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")
_RE_CODE_COMMENTS = re.compile(r"(?m)(?:#|//).*$|/\*[\s\S]*?\*/")
_RE_WS = re.compile(r"\s+")
_RE_QASM_HEADER = re.compile(r"\bOPENQASM\s+\d+(?:\.\d+)?\s*;", re.IGNORECASE)
_RE_QASM_COMMENT = re.compile(r"(?m)//.*$|/\*[\s\S]*?\*/")
_RE_QASM_REG = re.compile(
    r"\b(?:qreg|creg)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;|"
    r"\b(?:qubit|bit)\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"
)

_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FENCED_QASM_RE = re.compile(
    r"```(?:qasm|openqasm|openqasm2|openqasm3|qasm2|qasm3)?\s*(OPENQASM\s+[0-9.]+.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_INLINE_QASM_RE = re.compile(
    r"(OPENQASM\s+[0-9.]+\s*;.*?(?=(?:\n\s*\n\s*[^qcgmrbuo/\s@])|\Z))",
    re.IGNORECASE | re.DOTALL,
)
_DECL_QREG_RE = re.compile(
    r"^(?:qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]|qubit\s*\[\s*(\d+)\s*\]\s*([A-Za-z_]\w*))\s*$",
    re.IGNORECASE,
)
_GATE_STMT_RE = re.compile(r"^([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s+(.+)$")
_QARG_RE = re.compile(r"([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]")

_SYMMETRIC_2Q_GATES: frozenset[str] = frozenset(
    {"cz", "cp", "cu1", "rxx", "ryy", "rzz", "swap", "iswap", "ccz"}
)
_IGNORED_QASM_STMTS: frozenset[str] = frozenset(
    {"openqasm", "include", "creg", "bit", "barrier", "measure", "reset"}
)
_DIAGONAL_1Q_GATES: frozenset[str] = frozenset(
    {"rz", "p", "u1", "z", "s", "sdg", "t", "tdg", "id", "i"}
)
_DIAGONAL_MQ_GATES: frozenset[str] = frozenset(
    {"cz", "cp", "cu1", "rzz", "ccz", "crz"}
)

WINDOW_K_GATES = 16

_BOILERPLATE_SHINGLE_WORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
    "quantum", "state", "system", "equation", "given", "where", "find", "calculate", "determine",
    "import", "qiskit", "quantumcircuit", "def", "return", "none", "true", "false",
    "copyright", "license", "apache", "licensed", "under", "apache2", "mit", "bsd",
    "numpy", "scipy", "cirq", "pennylane", "torch", "self", "class", "init", "args", "kwargs",
})


# ---------------------------------------------------------------------------
# Basic Helpers
# ---------------------------------------------------------------------------

def _h64(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def strip_arxiv_version(aid: str) -> str:
    return re.sub(r"v\d+$", "", aid.strip().lower())


def normalize_title_for_hash(title: str) -> str:
    """Normalize LaTeX/Markdown paper title to lowercase alphanumeric tokens (bit-compatible with NA-CompBench)."""
    cleaned = re.sub(r"\\[a-zA-Z]+\s*", " ", title or "")
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return cleaned


def compute_title_hash(title: str) -> str:
    return "title:" + _sha256(normalize_title_for_hash(title))[:32]


def is_post_cutoff_arxiv_id(aid: str, cutoff_yymm: int = DEFAULT_POST_CUTOFF_ARXIV_YYMM) -> bool:
    """Return True if modern arXiv ID (`YYMM.NNNNN`) is on/after the time-blind cutoff (default `2611`, Nov 2026)."""
    base = strip_arxiv_version(aid)
    m = re.fullmatch(r"(\d{2})(\d{2})\.\d{4,5}", base)
    if not m:
        return False
    yy, mm = int(m.group(1)), int(m.group(2))
    if not (1 <= mm <= 12):
        return False
    # Modern arXiv IDs start at 0704 (April 2007). Treat 07..89 as 2007..2089.
    if yy >= 7 and yy <= 89:
        return (yy * 100 + mm) >= cutoff_yymm
    return False


def is_post_cutoff_date(date_str: str, cutoff_date: str = DEFAULT_POST_CUTOFF_DATE) -> bool:
    """Return True if ISO date string (`YYYY-MM-DD` or `YYYY-MM`) is >= `cutoff_date`."""
    if not date_str:
        return False
    m = _RE_DATE_ISO.search(date_str.strip())
    if not m:
        return False
    yyyy, mm, dd = m.group(1), m.group(2), m.group(3) or "01"
    iso = f"{yyyy}-{mm}-{dd}"
    return iso >= cutoff_date


# ---------------------------------------------------------------------------
# Level 2 Helpers: Normalization, Boilerplate-Guarded 80-Char Anchors, 13-gram, AST
# ---------------------------------------------------------------------------

def normalize_latex_safe(text: str) -> str:
    """Normalize prose/math text while stripping LaTeX formatting commands to avoid false 13-gram hits."""
    s = _RE_SYNTH_HEADER.sub("", text or "")
    s = _RE_LATEX_ENV.sub(" ", s)
    s = _RE_LATEX_CMD.sub(" ", s)
    s = s.replace("$", " ").replace("{", " ").replace("}", " ").replace("\\", " ")
    s = _RE_WS.sub(" ", s).strip().lower()
    return s


def strip_boilerplate_for_anchors(text: str, *, is_code: bool = False) -> str:
    """Strip headers, license blocks, and standard imports so generic boilerplate never creates 80-char anchors."""
    s = _RE_SYNTH_HEADER.sub("", text or "")
    s = _RE_LICENSE_BOILERPLATE.sub(" ", s)
    s = _RE_IMPORT_BOILERPLATE.sub(" ", s)
    if is_code:
        s = _RE_CODE_COMMENTS.sub(" ", s)
    return normalize_latex_safe(s)


def _make_anchor80_from_tokens(toks: list[str], start_idx: int) -> str | None:
    """Build a token-aligned 80-char anchor starting at `toks[start_idx]`, enforcing semantic diversity."""
    if start_idx >= len(toks):
        return None
    buf: list[str] = []
    char_len = 0
    end_idx = min(len(toks), start_idx + 45)
    for j in range(start_idx, end_idx):
        t = toks[j]
        buf.append(t)
        char_len += len(t) + (1 if len(buf) > 1 else 0)
        if char_len >= 80:
            break
    if char_len < 80:
        return None
    joined = " ".join(buf)[:80]
    if len(joined) < 80:
        return None
    uniq_toks = set(buf)
    cjk_count = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
    if cjk_count >= 20:
        # Chinese text: 1 char = 1 token; require >= 20 distinct chars
        if len(set(joined.replace(" ", ""))) < 18:
            return None
    else:
        if len(uniq_toks) < 8:
            return None
        non_boiler = [w for w in uniq_toks if w not in _BOILERPLATE_SHINGLE_WORDS]
        if len(non_boiler) < 6:
            return None
        if len(set(joined)) < 16:
            return None
    return "a80:" + _h64(joined)


def extract_index_anchors80(text: str, *, is_code: bool = False) -> list[str]:
    """Extract boilerplate-guarded start & middle 80-char anchors (parity offsets 0 & 1 for CRT stride-2 recall)."""
    cleaned = strip_boilerplate_for_anchors(text, is_code=is_code)
    if len(cleaned) < 85:
        return []
    toks = _RE_WORD_TOK.findall(cleaned)
    if len(toks) < 8:
        return []
    out: list[str] = []
    seen: set[str] = set()
    mid = max(2, len(toks) // 2)
    candidate_starts = [0, 1, mid, mid + 1]
    for idx in candidate_starts:
        a = _make_anchor80_from_tokens(toks, idx)
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def check_query_anchors80(text: str, anchor_set: set[str], *, is_code: bool = False) -> str | None:
    """Fast scan of a training document against indexed 80-char anchors.

    Because `extract_index_anchors80` stores parity pairs (offset 0 & 1, mid & mid+1),
    query stride=2 has 100% mathematical CRT recall at any token offset, and diversity
    checks are already enforced at index time so the query inner loop needs only hash lookup.
    """
    if not anchor_set:
        return None
    cleaned = strip_boilerplate_for_anchors(text, is_code=is_code)
    if len(cleaned) < 80:
        return None
    toks = _RE_WORD_TOK.findall(cleaned)
    n = len(toks)
    if n < 8:
        return None
    stride = 2 if n > 120 else 1
    blake2b = hashlib.blake2b
    for i in range(0, n, stride):
        # Fast join of enough tokens to reach >= 80 chars (avoid slicing >45 tokens)
        joined = " ".join(toks[i : i + 45])
        if len(joined) < 80:
            break
        key = "a80:" + blake2b(joined[:80].encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
        if key in anchor_set:
            return key
    return None


def extract_shingles(text: str, n: int = 13, stride: int = 1) -> list[str]:
    """Return LaTeX-safe one-way 64-bit hashes of informative n-grams."""
    norm = normalize_latex_safe(text)
    toks = _RE_WORD_TOK.findall(norm)
    if len(toks) < n:
        return []
    out: list[str] = []
    for i in range(0, len(toks) - n + 1, stride):
        win = toks[i : i + n]
        uniq = set(win)
        if len(uniq) < 6:
            continue
        non_boiler = [w for w in uniq if w not in _BOILERPLATE_SHINGLE_WORDS]
        if len(non_boiler) < 4:
            continue
        out.append(_h64(" ".join(win)))
    return out


def extract_python_ast_hashes(code: str) -> list[str]:
    """Extract normalized hashes of Python function bodies (comment-, docstring- & formatting-invariant)."""
    hashes: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return hashes
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if len(node.body) < 2 and len(ast.dump(node)) < 180:
                continue
            body_nodes = list(node.body)
            if (
                body_nodes
                and isinstance(body_nodes[0], ast.Expr)
                and isinstance(body_nodes[0].value, ast.Constant)
                and isinstance(body_nodes[0].value.value, str)
            ):
                body_nodes = body_nodes[1:]
            if not body_nodes:
                continue
            sig_dump = f"{node.name}:" + ";".join(ast.dump(b, include_attributes=False) for b in body_nodes)
            if len(sig_dump) >= 160:
                hashes.append(_h64(sig_dump))
    return hashes


def canonicalize_qasm(qasm_text: str) -> tuple[str, str]:
    """Return legacy v3 (canonical_hash, relabel_hash) for an OpenQASM 2/3 block."""
    s = _RE_QASM_COMMENT.sub("", qasm_text or "")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    canon = "\n".join(lines)
    canon_h = _sha256(canon)

    reg_map: dict[str, str] = {}
    q_idx = 0
    c_idx = 0
    for m in _RE_QASM_REG.finditer(canon):
        name = m.group(1) or m.group(4)
        if name and name not in reg_map:
            if (m.group(1) and "qreg" in m.group(0)) or (m.group(4) and "qubit" in m.group(0)):
                reg_map[name] = f"q{q_idx}"
                q_idx += 1
            else:
                reg_map[name] = f"c{c_idx}"
                c_idx += 1
    relabeled = canon
    for old, new in sorted(reg_map.items(), key=lambda kv: -len(kv[0])):
        relabeled = re.sub(rf"\b{re.escape(old)}\b", new, relabeled)
    relabel_h = _sha256(relabeled)
    return canon_h, relabel_h


# ---------------------------------------------------------------------------
# Level 3 & Level 4 Helpers: Bit-Compatible QASM Parser, 16-Gate Windows, WL-DAG
# ---------------------------------------------------------------------------

def _safe_eval_angle_expr(expr: str) -> str:
    """Safely evaluate elementary QASM angle expressions like `-3*pi/4` to 7 decimals (bit-compatible)."""
    s = expr.strip().lower().replace(" ", "")
    if not s:
        return "0"
    if not re.fullmatch(r"[0-9a-z._+\-*/()]+", s):
        return s
    s_replaced = re.sub(r"\bpi\b", repr(math.pi), s)
    if re.search(r"[a-df-z_]", s_replaced):
        return s
    try:
        val = float(eval(s_replaced, {"__builtins__": {}}, {}))  # noqa: S307
        if abs(val) < 1e-11:
            val = 0.0
        return f"{val:.7f}"
    except Exception:
        return s


def _safe_eval_angle_float(expr: str) -> float | None:
    s = expr.strip().lower().replace(" ", "")
    if not s:
        return 0.0
    if not re.fullmatch(r"[0-9a-z._+\-*/()]+", s):
        return None
    s_replaced = re.sub(r"\bpi\b", repr(math.pi), s)
    if re.search(r"[a-df-z_]", s_replaced):
        return None
    try:
        return float(eval(s_replaced, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return None


def parse_qasm_to_canonical_ops(
    qasm_text: str,
) -> tuple[int, list[tuple[str, tuple[str, ...], tuple[int, ...]]]]:
    """Bit-compatible parser matching `decontaminate_na_compbench.py:parse_qasm_to_canonical_ops`."""
    no_comments = _COMMENT_BLOCK_RE.sub(" ", qasm_text or "")
    no_comments = _COMMENT_LINE_RE.sub("", no_comments)
    no_gate_defs = re.sub(
        r"\bgate\s+[A-Za-z_]\w*(?:\s*\([^)]*\))?\s+[^{]+\{[^}]*\}",
        " ",
        no_comments,
        flags=re.DOTALL,
    )

    reg_offsets: dict[str, int] = {}
    total_qubits = 0
    parsed_ops: list[tuple[str, tuple[str, ...], tuple[int, ...]]] = []

    for raw_stmt in no_gate_defs.split(";"):
        stmt = " ".join(raw_stmt.strip().split())
        if not stmt:
            continue
        low = stmt.lower()
        first_tok = low.split()[0].rstrip("(")
        if first_tok in _IGNORED_QASM_STMTS or low.startswith("if(") or low.startswith("if ("):
            continue

        m_qreg = _DECL_QREG_RE.match(stmt)
        if m_qreg:
            if m_qreg.group(1) is not None:
                rname, rsize = m_qreg.group(1), int(m_qreg.group(2))
            else:
                rsize, rname = int(m_qreg.group(3)), m_qreg.group(4)
            if rname not in reg_offsets and 0 < rsize <= 10000:
                reg_offsets[rname] = total_qubits
                total_qubits += rsize
            continue

        m_gate = _GATE_STMT_RE.match(stmt)
        if not m_gate:
            continue
        gname = m_gate.group(1).lower()
        if gname in _IGNORED_QASM_STMTS:
            continue
        raw_params = m_gate.group(2)
        raw_qargs = m_gate.group(3)
        qargs_matches = _QARG_RE.findall(raw_qargs)
        if not qargs_matches:
            continue

        qubits: list[int] = []
        for rname, idx_str in qargs_matches:
            idx = int(idx_str)
            if rname not in reg_offsets:
                reg_offsets[rname] = total_qubits
                total_qubits = max(total_qubits, reg_offsets[rname] + idx + 1)
            q_abs = reg_offsets[rname] + idx
            total_qubits = max(total_qubits, q_abs + 1)
            qubits.append(q_abs)

        params: tuple[str, ...] = ()
        if raw_params is not None and raw_params.strip():
            params = tuple(_safe_eval_angle_expr(p) for p in raw_params.split(","))

        if gname in _SYMMETRIC_2Q_GATES and len(qubits) >= 2:
            qubits = sorted(qubits)
        elif gname == "ccx" and len(qubits) == 3:
            qubits = sorted(qubits[:2]) + [qubits[2]]

        parsed_ops.append((gname, params, tuple(qubits)))

    return total_qubits, parsed_ops


def extract_candidate_qasm_blocks(text: str) -> list[str]:
    """Extract OpenQASM blocks from raw `.qasm` files, Markdown code fences, or Python string literals."""
    stripped = (text or "").lstrip()
    if stripped.upper().startswith("OPENQASM"):
        return [text]
    blocks: list[str] = []
    for m in _FENCED_QASM_RE.finditer(text):
        blocks.append(m.group(1))
    if not blocks and ("OPENQASM" in text or "openqasm" in text):
        for m in _INLINE_QASM_RE.finditer(text):
            blocks.append(m.group(1))
    elif not blocks and ("qreg " in text and ";" in text and "[" in text):
        blocks.append(text)
    return blocks[:16]


def _is_informative_window16(sub_ops: Sequence[tuple[str, tuple[str, ...], tuple[int, ...]]]) -> bool:
    """Entropy guard for newly indexed non-NA-CompBench 16-gate windows (prevents generic H/CX ladder FPs)."""
    gate_names = {g for g, _, _ in sub_ops}
    if len(gate_names) < 2:
        return False
    n_2q = sum(1 for _, _, qs in sub_ops if len(qs) >= 2)
    distinct_gp = {(g, ps) for g, ps, _ in sub_ops}
    return n_2q >= 2 and len(distinct_gp) >= 3


def compute_pure_python_qasm_hashes(
    qasm_text: str,
    *,
    include_windows: bool = True,
    filter_trivial_windows: bool = False,
) -> dict[str, Any]:
    """Compute bit-compatible `pyseq1:`, `pywin16:`, `pywl1:`, and `pyskel1:` fingerprints."""
    num_q, ops = parse_qasm_to_canonical_ops(qasm_text)
    if len(ops) < 3:
        return {}

    seq_tokens = [f"{g}({','.join(ps)})[{','.join(str(q) for q in qs)}]" for g, ps, qs in ops]
    norm_seq_sha = "pyseq1:" + _sha256(";".join(seq_tokens))[:32]

    win_hashes: list[str] = []
    if include_windows and len(ops) >= WINDOW_K_GATES:
        max_start = len(ops) - WINDOW_K_GATES
        if max_start <= 512:
            starts = list(range(0, max_start + 1))
        else:
            step = max(1, max_start // 512)
            starts = sorted(set(range(0, max_start + 1, step)) | {0, max_start // 2, max_start})
        for start in starts:
            sub = ops[start : start + WINDOW_K_GATES]
            if filter_trivial_windows and not _is_informative_window16(sub):
                continue
            local_map: dict[int, int] = {}
            sub_toks: list[str] = []
            for g, ps, qs in sub:
                mapped_qs = [local_map.setdefault(q, len(local_map)) for q in qs]
                if g in _SYMMETRIC_2Q_GATES and len(mapped_qs) >= 2:
                    mapped_qs = sorted(mapped_qs)
                sub_toks.append(f"{g}({','.join(ps)})[{','.join(str(x) for x in mapped_qs)}]")
            win_hashes.append("pywin16:" + _sha256(";".join(sub_toks))[:28])

    def _wl_dag_hash(angle_agnostic: bool) -> str:
        n_ops = len(ops)
        last_on_wire: dict[int, tuple[int, str]] = {}
        in_edges: list[list[tuple[int, str]]] = [[] for _ in range(n_ops)]
        out_edges: list[list[tuple[int, str]]] = [[] for _ in range(n_ops)]
        colors: list[str] = []

        for idx, (g, ps, qs) in enumerate(ops):
            label_ps = ("*",) * len(ps) if angle_agnostic else ps
            colors.append(_sha256(f"{g}|({','.join(label_ps)})|arity={len(qs)}")[:16])
            is_sym = g in _SYMMETRIC_2Q_GATES
            for slot_i, q in enumerate(qs):
                port_role = "sym" if is_sym else (
                    "ctrl" if (g == "ccx" and slot_i < 2) else f"p{slot_i}"
                )
                if q in last_on_wire:
                    prev_idx, prev_role_code = last_on_wire[q]
                    edge_lbl = f"{prev_role_code}->{port_role}"
                    out_edges[prev_idx].append((idx, edge_lbl))
                    in_edges[idx].append((prev_idx, edge_lbl))
                last_on_wire[q] = (idx, port_role)

        for _ in range(4):
            next_colors: list[str] = []
            for idx in range(n_ops):
                in_sig = ",".join(sorted(f"{lbl}:{colors[u]}" for u, lbl in in_edges[idx]))
                out_sig = ",".join(sorted(f"{lbl}:{colors[v]}" for v, lbl in out_edges[idx]))
                next_colors.append(_sha256(f"{colors[idx]}|I[{in_sig}]|O[{out_sig}]")[:16])
            colors = next_colors

        prefix = "pyskel1:" if angle_agnostic else "pywl1:"
        active_wires = len(last_on_wire)
        return prefix + _sha256(f"w={active_wires}|n={n_ops}|" + ",".join(sorted(colors)))[:32]

    n_2q = sum(1 for _, _, qs in ops if len(qs) >= 2)
    return {
        "num_qubits": num_q,
        "num_ops": len(ops),
        "num_2q_ops": n_2q,
        "ops": ops,
        "norm_seq_sha": norm_seq_sha,
        "window_hashes": win_hashes,
        "wl_dag_hash": _wl_dag_hash(angle_agnostic=False),
        "skeleton_hash": _wl_dag_hash(angle_agnostic=True),
    }


# ---------------------------------------------------------------------------
# Level 5 Helpers: Eigen-Spectrum (`spec:`) + Heisenberg Causal Lightcone (`heis:`, `heisl5:`)
# ---------------------------------------------------------------------------

def _canonical_cyclic_tuple(seq: list[int]) -> tuple[int, ...]:
    """Lexicographically minimal cyclic rotation (Booth's algorithm, O(m), bit-compatible with NA-CompBench)."""
    m = len(seq)
    if m <= 1:
        return tuple(seq)
    s = seq + seq
    f = [-1] * (2 * m)
    k = 0
    for j in range(1, 2 * m):
        sj = s[j]
        i = f[j - k - 1]
        while i != -1 and sj != s[k + i + 1]:
            if sj < s[k + i + 1]:
                k = j - i - 1
            i = f[i]
        if sj != s[k + i + 1]:
            if sj < s[k]:
                k = j
            f[j - k] = -1
        else:
            f[j - k] = i + 1
    return tuple(s[k : k + m])


def _gate_1q_matrix(gname: str, params: tuple[float, ...]) -> Any:
    """Standard 2x2 unitary matrix for 1Q OpenQASM gates (exact match to Qiskit)."""
    if np is None:
        return None
    if gname in ("id", "i"):
        return np.eye(2, dtype=np.complex128)
    if gname == "x":
        return np.array([[0, 1], [1, 0]], dtype=np.complex128)
    if gname == "y":
        return np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    if gname == "z":
        return np.array([[1, 0], [0, -1]], dtype=np.complex128)
    if gname == "h":
        s = 1.0 / math.sqrt(2.0)
        return np.array([[s, s], [s, -s]], dtype=np.complex128)
    if gname == "s":
        return np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    if gname == "sdg":
        return np.array([[1, 0], [0, -1j]], dtype=np.complex128)
    if gname == "t":
        return np.array([[1, 0], [0, cmath.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
    if gname == "tdg":
        return np.array([[1, 0], [0, cmath.exp(-1j * math.pi / 4.0)]], dtype=np.complex128)
    if gname == "sx":
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
    if gname == "sxdg":
        return 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=np.complex128)
    if gname == "rx" and len(params) == 1:
        t = params[0] / 2.0
        c, s = math.cos(t), -1j * math.sin(t)
        return np.array([[c, s], [s, c]], dtype=np.complex128)
    if gname == "ry" and len(params) == 1:
        t = params[0] / 2.0
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if gname == "rz" and len(params) == 1:
        t = params[0] / 2.0
        return np.array([[cmath.exp(-1j * t), 0], [0, cmath.exp(1j * t)]], dtype=np.complex128)
    if gname in ("p", "u1") and len(params) == 1:
        return np.array([[1, 0], [0, cmath.exp(1j * params[0])]], dtype=np.complex128)
    if gname == "u2" and len(params) == 2:
        ph, lam = params
        s = 1.0 / math.sqrt(2.0)
        return s * np.array(
            [[1.0, -cmath.exp(1j * lam)], [cmath.exp(1j * ph), cmath.exp(1j * (ph + lam))]],
            dtype=np.complex128,
        )
    if gname in ("u", "u3") and len(params) == 3:
        th, ph, lam = params
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array(
            [
                [c, -cmath.exp(1j * lam) * s],
                [cmath.exp(1j * ph) * s, cmath.exp(1j * (ph + lam)) * c],
            ],
            dtype=np.complex128,
        )
    if gname == "r" and len(params) == 2:
        th, ph = params
        c, s = math.cos(th / 2.0), math.sin(th / 2.0)
        return np.array(
            [[c, -1j * cmath.exp(-1j * ph) * s], [-1j * cmath.exp(1j * ph) * s, c]],
            dtype=np.complex128,
        )
    return None


def _gate_mq_matrix(gname: str, params: tuple[float, ...], arity: int) -> Any:
    """Standard 4x4 or 8x8 unitary matrix for 2Q/3Q OpenQASM gates."""
    if np is None:
        return None
    if arity == 2:
        if gname in ("cx", "cnot"):
            return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
        if gname == "cz":
            return np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
        if gname == "cy":
            return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]], dtype=np.complex128)
        if gname == "ch":
            s = 1.0 / math.sqrt(2.0)
            return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, s, s], [0, 0, s, -s]], dtype=np.complex128)
        if gname == "swap":
            return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
        if gname == "iswap":
            return np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
        if gname in ("cp", "cu1") and len(params) == 1:
            return np.diag([1.0, 1.0, 1.0, cmath.exp(1j * params[0])]).astype(np.complex128)
        if gname == "rzz" and len(params) == 1:
            t = params[0] / 2.0
            e_m, e_p = cmath.exp(-1j * t), cmath.exp(1j * t)
            return np.diag([e_m, e_p, e_p, e_m]).astype(np.complex128)
        if gname == "rxx" and len(params) == 1:
            t = params[0] / 2.0
            c, s = math.cos(t), -1j * math.sin(t)
            return np.array([[c, 0, 0, s], [0, c, s, 0], [0, s, c, 0], [s, 0, 0, c]], dtype=np.complex128)
        if gname == "ryy" and len(params) == 1:
            t = params[0] / 2.0
            c, s = math.cos(t), 1j * math.sin(t)
            return np.array([[c, 0, 0, s], [0, c, -s, 0], [0, -s, c, 0], [s, 0, 0, c]], dtype=np.complex128)
        if gname in ("crx", "cry", "crz") and len(params) == 1:
            sub = _gate_1q_matrix(gname[1:], params)
            if sub is None:
                return None
            m = np.eye(4, dtype=np.complex128)
            m[2:, 2:] = sub
            return m
        return None
    if arity == 3:
        if gname == "ccx":
            m = np.eye(8, dtype=np.complex128)
            m[6, 6] = m[7, 7] = 0.0
            m[6, 7] = m[7, 6] = 1.0
            return m
        if gname == "ccz":
            d = np.ones(8, dtype=np.complex128)
            d[7] = -1.0
            return np.diag(d)
        if gname == "cswap":
            m = np.eye(8, dtype=np.complex128)
            m[5, 5] = m[6, 6] = 0.0
            m[5, 6] = m[6, 5] = 1.0
            return m
    return None


def simulate_small_unitary_numpy(
    num_qubits: int,
    ops: Sequence[tuple[str, tuple[str, ...], tuple[int, ...]]],
    *,
    max_qubits: int = 8,
    max_ops: int = 800,
) -> Any:
    """Fast zero-Qiskit exact unitary simulation for `2 <= num_qubits <= max_qubits`."""
    # Scale op ceiling with Hilbert space dimension so every circuit completes in < 20 ms
    dim_op_cap = max_ops if num_qubits <= 6 else (400 if num_qubits == 7 else 220)
    if np is None or not (2 <= num_qubits <= max_qubits) or not (1 <= len(ops) <= dim_op_cap):
        return None
    dim = 1 << num_qubits
    # Shape: (2, 2, ..., 2, dim) where axes 0..num_qubits-1 index row qubits
    state = np.eye(dim, dtype=np.complex128).reshape((2,) * num_qubits + (dim,))

    for gname, raw_params, qs in ops:
        if len(set(qs)) != len(qs) or any(q < 0 or q >= num_qubits for q in qs):
            return None
        f_params: list[float] = []
        for p in raw_params:
            v = _safe_eval_angle_float(p)
            if v is None:
                return None  # symbolic parameter
            f_params.append(v)
        p_tup = tuple(f_params)
        arity = len(qs)
        if arity == 1:
            mat = _gate_1q_matrix(gname, p_tup)
            if mat is None:
                return None
            q = qs[0]
            state = np.tensordot(mat, state, axes=([1], [q]))
            state = np.moveaxis(state, 0, q)
        elif arity in (2, 3):
            mat = _gate_mq_matrix(gname, p_tup, arity)
            if mat is None:
                return None
            mat_t = mat.reshape((2,) * arity + (2,) * arity)
            state = np.tensordot(mat_t, state, axes=(list(range(arity, 2 * arity)), list(qs)))
            state = np.moveaxis(state, list(range(arity)), list(qs))
        else:
            return None
    return state.reshape(dim, dim)


def compute_level5_spectral_fingerprint(
    num_qubits: int,
    ops: Sequence[tuple[str, tuple[str, ...], tuple[int, ...]]],
    *,
    max_qubits: int = 8,
    require_nontrivial: bool = True,
) -> str | None:
    """Level-5 exact unitary eigenphase-gap cyclic canonical hash (`spec:`), bit-compatible with NA-CompBench.

    Invariant under:
      - global phase `e^{i phi} U`,
      - arbitrary qubit relabeling `P U P^T`,
      - arbitrary gate decomposition / basis rewrite (e.g. `CX` <-> `H CZ H`, `U3` <-> `RZ RY RZ`),
      - adjoint reversal `U <-> U^dagger`.
    """
    if np is None or not (2 <= num_qubits <= max_qubits):
        return None
    if require_nontrivial:
        n_2q = sum(1 for _, _, qs in ops if len(qs) >= 2)
        if n_2q < 2:
            return None
        if num_qubits <= 3 and len(ops) < 8:
            return None
        if len(ops) < 6:
            return None

    u = simulate_small_unitary_numpy(num_qubits, ops, max_qubits=max_qubits)
    if u is None:
        return None
    eigvals = np.linalg.eigvals(u)
    phases = np.sort(np.mod(np.angle(eigvals), 2.0 * math.pi))
    gaps = np.diff(np.concatenate([phases, [phases[0] + 2.0 * math.pi]]))
    q_gaps = [int(round(float(x) * 1e5)) for x in gaps]
    fwd = _canonical_cyclic_tuple(q_gaps)
    rev = _canonical_cyclic_tuple(list(reversed(q_gaps)))
    canon = min(fwd, rev)
    raw = f"spec:n={num_qubits}:" + ",".join(str(v) for v in canon)
    return "spec:" + _sha256(raw)[:32]


def compute_level5_heisenberg_fingerprints(
    num_qubits: int,
    ops: Sequence[tuple[str, tuple[str, ...], tuple[int, ...]]],
) -> dict[str, str | None]:
    """Level-5 commutation-aware Heisenberg X/Z causal lightcone fingerprints (`heis:` & `heisl5:`).

    - `heis:` is bit-compatible with `corpus_cleaner.py:compute_heisenberg_pauli_fingerprint`
      when circuits are in `{rz, rx, ry, cz, ccz}`, and generalized to all OpenQASM gates.
    - Anti-saturation guard: skips saturated/uniform cones where all qubits reach full width `n`,
      eliminating false positives on deep generic circuits.
    """
    if num_qubits < 5 or len(ops) < 8:
        return {"heis_fp": None, "heis_l5_fp": None}

    def _cone_profile(
        seq: Sequence[tuple[str, tuple[str, ...], tuple[int, ...]]],
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
        z_support = [{i} for i in range(num_qubits)]
        x_support = [{i} for i in range(num_qubits)]
        z_is_pure_diag = [True] * num_qubits
        mid_step = max(1, len(seq) // 2)
        mid_prof: list[tuple[int, int, int]] = []

        for step_i, (gname, _, qs) in enumerate(seq):
            if len(qs) == 1:
                q = qs[0]
                if 0 <= q < num_qubits and gname not in _DIAGONAL_1Q_GATES:
                    z_is_pure_diag[q] = False
                    merged = z_support[q] | x_support[q]
                    z_support[q] = set(merged)
                    x_support[q] = set(merged)
            elif len(qs) >= 2:
                valid_qs = [q for q in qs if 0 <= q < num_qubits]
                if len(valid_qs) < 2:
                    continue
                if gname in _DIAGONAL_MQ_GATES:
                    union_x: set[int] = set()
                    union_z: set[int] = set()
                    any_non_diag_z = False
                    for q in valid_qs:
                        union_x |= x_support[q] | z_support[q]
                        if not z_is_pure_diag[q]:
                            any_non_diag_z = True
                            union_z |= z_support[q]
                    for q in valid_qs:
                        x_support[q] = set(union_x)
                        if not z_is_pure_diag[q] or any_non_diag_z:
                            z_support[q] |= union_z
                else:
                    # Non-diagonal entanglers (cx, swap, rxx, ryy, ccx, ...): mix X and Z across participating wires
                    union_all: set[int] = set()
                    for q in valid_qs:
                        union_all |= x_support[q] | z_support[q]
                    for q in valid_qs:
                        x_support[q] = set(union_all)
                        z_support[q] = set(union_all)
                        if gname not in ("cx", "cnot", "ccx") or q != valid_qs[0]:
                            z_is_pure_diag[q] = False
            if step_i + 1 == mid_step:
                mid_prof = sorted(
                    (len(x_support[i]), len(z_support[i]), int(z_is_pure_diag[i]))
                    for i in range(num_qubits)
                )

        full_prof = sorted(
            (len(x_support[i]), len(z_support[i]), int(z_is_pure_diag[i]))
            for i in range(num_qubits)
        )
        if not mid_prof:
            mid_prof = full_prof
        return mid_prof, full_prof

    fwd_mid, fwd_full = _cone_profile(ops)
    rev_mid, rev_full = _cone_profile(list(reversed(ops)))
    canon_full = min(fwd_full, rev_full)

    # Anti-saturation check: if every single qubit hits max width n with identical tuple, too coarse!
    distinct_full = len(set(canon_full))
    all_saturated = all(a >= num_qubits and b >= num_qubits for a, b, _ in canon_full)

    heis_fp: str | None = None
    if num_qubits >= 11 and distinct_full >= 3 and not all_saturated:
        raw = f"heis2:n={num_qubits}:" + ";".join(f"{a},{b},{c}" for a, b, c in canon_full)
        heis_fp = "heis:" + _sha256(raw)[:32]

    # Layered causal cone + 2Q interaction degree histogram (more discriminating for n >= 6)
    heis_l5_fp: str | None = None
    if num_qubits >= 6:
        deg = [0] * num_qubits
        for _, _, qs in ops:
            if len(qs) >= 2:
                for q in qs:
                    if 0 <= q < num_qubits:
                        deg[q] += 1
        deg_sorted = sorted(deg)
        canon_mid = min(fwd_mid, rev_mid)
        if (len(set(canon_mid)) >= 3 or (distinct_full >= 3 and not all_saturated)) and sum(deg_sorted) >= 6:
            raw_l5 = (
                f"heisl5:n={num_qubits}|deg={','.join(str(d) for d in deg_sorted)}|"
                f"m={';'.join(f'{a},{b},{c}' for a, b, c in canon_mid)}|"
                f"f={';'.join(f'{a},{b},{c}' for a, b, c in canon_full)}"
            )
            heis_l5_fp = "heisl5:" + _sha256(raw_l5)[:32]

    return {"heis_fp": heis_fp, "heis_l5_fp": heis_l5_fp}


# ---------------------------------------------------------------------------
# Unified 5-Level Decontaminator v4.0
# ---------------------------------------------------------------------------

class DecontaminatorV4:
    """5-Level Anti-Isomorphism Decontamination Firewall (zero raw benchmark text stored)."""

    def __init__(self) -> None:
        # Level 1: Metadata, Forbidden Paths & Cutoff
        self.post_cutoff_date: str = DEFAULT_POST_CUTOFF_DATE
        self.post_cutoff_arxiv_yymm: int = DEFAULT_POST_CUTOFF_ARXIV_YYMM
        self.blocked_arxiv_ids: set[str] = set(
            strip_arxiv_version(x) for x in (NA_COMPBENCH_22_ARXIV_IDS + EXTERNAL_BENCH_ARXIV_IDS)
        )
        self.blocked_title_hashes: set[str] = set()
        self.blocked_repo_files: set[tuple[str, str]] = {
            (r.lower(), f.lower()) for r, f in NA_COMPBENCH_35_REPO_FILES
        }
        self.blocked_unique_filenames: set[str] = set(NA_COMPBENCH_UNIQUE_FILENAMES)
        self.blocked_feynman_stems: set[str] = set(FEYNMAN_OOD_EVAL_STEMS)
        self.blocked_path_patterns: set[str] = set(FORBIDDEN_BENCHMARK_PATH_PATTERNS)

        # Level 2: Text Exact + 80-Char Anchors + CRT 13-gram Shingles + Python AST
        self.exact_hashes: set[str] = set()
        self.raw_sha256_hashes: set[str] = set()
        self.anchor80_hashes: set[str] = set()
        self.shingle_hashes: set[str] = set()
        self.code_ast_hashes: set[str] = set()

        # Level 3: 16-Gate Contiguous Sliding Window + Normalized Gate Sequence
        self.window16_hashes: set[str] = set()
        self.norm_seq_hashes: set[str] = set()

        # Level 4: WL-DAG Orbit + Skeleton + Legacy Circuit Hashes
        self.wl_dag_hashes: set[str] = set()
        self.skeleton_hashes: set[str] = set()
        self.circuit_hashes: set[str] = set()
        self.repo_cleaner_hashes: set[str] = set()

        # Level 5: Eigen-Spectrum (`spec:`) + Heisenberg Lightcone (`heis:`, `heisl5:`)
        self.spectral_hashes: set[str] = set()
        self.heisenberg_hashes: set[str] = set()

        self.sources: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # --- Ingestion / Index Building Methods ---

    def absorb_v3_index(self, v3_index_path: Path) -> dict[str, int]:
        """Carry over all 50 sources' one-way hashes from frozen `decontam_index_v3_final.json`."""
        if str(v3_index_path).endswith(".gz"):
            with gzip.open(v3_index_path, "rt", encoding="utf-8") as gz:
                data = json.load(gz)
        else:
            data = json.loads(Path(v3_index_path).read_text(encoding="utf-8"))

        ex = set(data.get("exact_hashes", []))
        sh = set(data.get("shingle_hashes", []))
        ast_h = set(data.get("code_ast_hashes", []))
        circ = set(data.get("circuit_hashes", []))

        self.exact_hashes.update(ex)
        self.shingle_hashes.update(sh)
        self.code_ast_hashes.update(ast_h)
        for h in circ:
            if h.startswith("pywl1:"):
                self.wl_dag_hashes.add(h)
            elif h.startswith("pyskel1:"):
                self.skeleton_hashes.add(h)
            elif h.startswith("pywin16:"):
                self.window16_hashes.add(h)
            elif h.startswith("pyseq1:"):
                self.norm_seq_hashes.add(h)
            elif h.startswith("spec:"):
                self.spectral_hashes.add(h)
            elif h.startswith("heis:") or h.startswith("heisl5:"):
                self.heisenberg_hashes.add(h)
            else:
                self.circuit_hashes.add(h)

        for k, v in (data.get("sources") or {}).items():
            for mk, mv in v.items():
                self.sources[k][mk] += int(mv)

        return {
            "exact": len(ex),
            "shingles": len(sh),
            "code_ast": len(ast_h),
            "circuit_legacy": len(circ),
        }

    def absorb_na_compbench_fingerprints(self, fp_json_path: Path) -> dict[str, int]:
        """Load the official NA-CompBench zero-plaintext cryptographic fingerprint manifest."""
        data = json.loads(Path(fp_json_path).read_text(encoding="utf-8"))
        src = "na_compbench_dev_locked_test"

        aids = [strip_arxiv_version(x) for x in data.get("blocked_arxiv_ids", []) if x]
        self.blocked_arxiv_ids.update(aids)
        self.sources[src]["blocked_arxiv_ids"] += len(aids)

        titles = [x for x in data.get("blocked_paper_title_sha256", []) if x]
        self.blocked_title_hashes.update(titles)
        self.sources[src]["blocked_title_hashes"] += len(titles)

        pairs = [
            (str(p[0]).lower(), str(p[1]).lower())
            for p in data.get("blocked_repo_file_pairs", [])
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        self.blocked_repo_files.update(pairs)
        self.sources[src]["blocked_repo_files"] += len(pairs)

        fnames = [str(x).lower() for x in data.get("blocked_unique_filenames", []) if x]
        self.blocked_unique_filenames.update(fnames)
        self.sources[src]["blocked_unique_filenames"] += len(fnames)

        raw_shas = [x for x in data.get("blocked_raw_sha256", []) if x]
        self.raw_sha256_hashes.update(raw_shas)
        self.sources[src]["raw_sha256"] += len(raw_shas)

        seqs = [x for x in data.get("blocked_norm_seq_hashes", []) if x]
        self.norm_seq_hashes.update(seqs)
        self.sources[src]["norm_seq_hashes"] += len(seqs)

        wins = [x for x in data.get("blocked_window_hashes", []) if x]
        self.window16_hashes.update(wins)
        self.sources[src]["window16_hashes"] += len(wins)

        wls = [x for x in data.get("blocked_wl_dag_hashes", []) if x]
        self.wl_dag_hashes.update(wls)
        self.sources[src]["wl_dag_hashes"] += len(wls)

        skels = [x for x in data.get("blocked_holdout_skeleton_hashes", []) if x]
        self.skeleton_hashes.update(skels)
        self.sources[src]["skeleton_hashes"] += len(skels)

        cleaner = [x for x in data.get("blocked_repo_cleaner_hashes", []) if x]
        self.repo_cleaner_hashes.update(cleaner)
        n_spec = 0
        n_heis = 0
        for h in cleaner:
            if h.startswith("spec:"):
                self.spectral_hashes.add(h)
                n_spec += 1
            elif h.startswith("heis:"):
                self.heisenberg_hashes.add(h)
                n_heis += 1
        self.sources[src]["repo_cleaner_hashes"] += len(cleaner)
        self.sources[src]["spectral_hashes"] += n_spec
        self.sources[src]["heisenberg_hashes"] += n_heis

        return {
            "arxiv_ids": len(aids),
            "repo_files": len(pairs),
            "window16": len(wins),
            "wl_dag": len(wls),
            "skeletons": len(skels),
            "spectral": n_spec,
            "heisenberg": n_heis,
        }

    def add_legacy_hash_files(self, benchmarks_dir: Path) -> int:
        """Load ALL legacy benchmark hash JSON files under benchmarks/ into Levels 3-5."""
        added = 0
        hash_fields = (
            "canonical_hashes",
            "relabel_hashes",
            "net_new_canonical_hashes",
            "net_new_relabel_hashes",
            "dsl_canonical_hashes",
            "dsl_relabel_hashes",
            "qasm_norm_seq_hashes",
            "qasm_wl_dag_hashes",
            "qasm_skeleton_hashes",
            "raw_sha256_hashes",
            "physics_problem_hashes",
            "task_hashes",
        )
        for p in sorted(glob.glob(str(benchmarks_dir / "*" / "*hashes*.json"))):
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            src_name = f"legacy_hash:{Path(p).parent.name}"
            for fld in hash_fields:
                vals = data.get(fld)
                items: list[str] = []
                if isinstance(vals, list):
                    items = [h for h in vals if isinstance(h, str) and len(h) >= 12]
                elif isinstance(vals, dict):
                    for h in vals.values():
                        if isinstance(h, str) and len(h) >= 12:
                            items.append(h)
                        elif isinstance(h, dict):
                            items.extend(s for s in h.values() if isinstance(s, str) and len(s) >= 12)
                for h in items:
                    if h.startswith("pywl1:"):
                        self.wl_dag_hashes.add(h)
                    elif h.startswith("pyskel1:"):
                        self.skeleton_hashes.add(h)
                    elif h.startswith("pywin16:"):
                        self.window16_hashes.add(h)
                    elif h.startswith("pyseq1:"):
                        self.norm_seq_hashes.add(h)
                    elif h.startswith("spec:"):
                        self.spectral_hashes.add(h)
                    elif h.startswith("heis:") or h.startswith("heisl5:"):
                        self.heisenberg_hashes.add(h)
                    else:
                        self.circuit_hashes.add(h)
                    self.sources[src_name]["circuit_hashes"] += 1
                    added += 1
        return added

    def add_eval_item(
        self,
        source_name: str,
        texts: Iterable[str] = (),
        *,
        code_texts: Iterable[str] = (),
        qasm_texts: Iterable[str] = (),
        arxiv_id: str = "",
        title: str = "",
        shingle_stride: int = 1,
        index_anchors: bool = True,
        index_circuit_levels_3_to_5: bool = True,
        index_skeleton: bool = False,
    ) -> None:
        """Index an evaluation item across Levels 1–5 using one-way hashes only."""
        self.sources[source_name]["items"] += 1
        if arxiv_id:
            base = strip_arxiv_version(arxiv_id)
            if base:
                self.blocked_arxiv_ids.add(base)
                self.sources[source_name]["blocked_arxiv_ids"] += 1
        if title and len(title.strip()) >= 15:
            self.blocked_title_hashes.add(compute_title_hash(title))
            self.sources[source_name]["blocked_title_hashes"] += 1

        for txt in texts:
            if not txt:
                continue
            norm = normalize_latex_safe(txt)
            if len(norm) >= 40:
                self.exact_hashes.add(_sha256(norm))
                self.sources[source_name]["exact_hashes"] += 1
            if index_anchors:
                for anc in extract_index_anchors80(txt, is_code=False):
                    self.anchor80_hashes.add(anc)
                    self.sources[source_name]["anchor80_hashes"] += 1
            for sh in extract_shingles(txt, n=13, stride=shingle_stride):
                self.shingle_hashes.add(sh)
                self.sources[source_name]["shingles"] += 1

        for code in code_texts:
            if not code:
                continue
            c_norm = _RE_WS.sub(" ", _RE_CODE_COMMENTS.sub(" ", code)).strip()
            if len(c_norm) >= 60:
                self.exact_hashes.add(_sha256(c_norm))
                self.sources[source_name]["exact_hashes"] += 1
            if index_anchors:
                for anc in extract_index_anchors80(code, is_code=True):
                    self.anchor80_hashes.add(anc)
                    self.sources[source_name]["anchor80_hashes"] += 1
            for ah in extract_python_ast_hashes(code):
                self.code_ast_hashes.add(ah)
                self.sources[source_name]["code_ast"] += 1

        for qasm in qasm_texts:
            if not qasm:
                continue
            self.raw_sha256_hashes.add("sha256:" + _sha256(qasm.strip()))
            ch, rh = canonicalize_qasm(qasm)
            self.circuit_hashes.add(ch)
            self.circuit_hashes.add(rh)
            self.sources[source_name]["circuit_hashes"] += 2
            if index_circuit_levels_3_to_5:
                info = compute_pure_python_qasm_hashes(
                    qasm,
                    include_windows=True,
                    filter_trivial_windows=True,
                )
                if info:
                    self.norm_seq_hashes.add(info["norm_seq_sha"])
                    self.sources[source_name]["norm_seq_hashes"] += 1
                    for wh in info["window_hashes"]:
                        self.window16_hashes.add(wh)
                        self.sources[source_name]["window16_hashes"] += 1
                    self.wl_dag_hashes.add(info["wl_dag_hash"])
                    self.sources[source_name]["wl_dag_hashes"] += 1
                    if index_skeleton and info["num_qubits"] >= 3 and info["num_2q_ops"] >= 3:
                        self.skeleton_hashes.add(info["skeleton_hash"])
                        self.sources[source_name]["skeleton_hashes"] += 1
                    # Level 5: Eigen-spectrum (2 <= n <= 8) + Heisenberg causal lightcone
                    spec_fp = compute_level5_spectral_fingerprint(
                        info["num_qubits"], info["ops"], max_qubits=8, require_nontrivial=True
                    )
                    if spec_fp:
                        self.spectral_hashes.add(spec_fp)
                        self.sources[source_name]["spectral_hashes"] += 1
                    heis_res = compute_level5_heisenberg_fingerprints(info["num_qubits"], info["ops"])
                    if heis_res["heis_fp"]:
                        self.heisenberg_hashes.add(heis_res["heis_fp"])
                        self.sources[source_name]["heisenberg_hashes"] += 1
                    if heis_res["heis_l5_fp"]:
                        self.heisenberg_hashes.add(heis_res["heis_l5_fp"])
                        self.sources[source_name]["heisenberg_hashes"] += 1

    # --- Runtime Contamination Gate (Levels 1 → 5) ---

    def check_doc(
        self,
        text: str,
        *,
        source_path: str = "",
        repo_name: str = "",
        url: str = "",
        arxiv_id: str = "",
        title: str = "",
        published_date: str = "",
        metadata: dict[str, Any] | None = None,
        is_code: bool = False,
        is_qasm: bool = False,
        is_paper: bool = False,
        min_shingle_hits: int = 2,
        check_anchors: bool = True,
        check_spectral: bool = True,
        enforce_date_cutoff: bool = True,
    ) -> tuple[bool, str]:
        """Run the full 5-Level anti-isomorphism decontamination check on a candidate training doc.

        Returns `(is_contaminated: bool, reason: str)` where `reason` is prefixed with `L1:`..`L5:`.
        """
        meta = metadata or {}

        # ===================================================================
        # LEVEL 1: O(1) Metadata, Forbidden Paths, arXiv IDs & Post-Cutoff Gate
        # ===================================================================
        meta_strings: list[str] = []
        path_strings: list[str] = []

        for val, is_path in (
            (source_path, True),
            (repo_name, True),
            (url, True),
            (arxiv_id, False),
            (title, False),
        ):
            if val:
                meta_strings.append(val)
                if is_path:
                    path_strings.append(val)

        for k in (
            "arxiv_id", "paper_id", "id", "doc_id", "url", "source_url",
            "repo", "repo_name", "max_stars_repo_name", "upstream_repo",
            "path", "file_path", "max_stars_repo_path", "filename", "source", "title",
        ):
            v = meta.get(k)
            if isinstance(v, str) and v:
                meta_strings.append(v)
                if k in {
                    "url", "source_url", "repo", "repo_name", "max_stars_repo_name",
                    "upstream_repo", "path", "file_path", "max_stars_repo_path", "filename",
                }:
                    path_strings.append(v)

        for nested_k in ("meta", "metadata", "origin"):
            sub = meta.get(nested_k)
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if isinstance(v, str) and v:
                        meta_strings.append(v)
                        if any(tok in k for tok in ("path", "repo", "url", "file")):
                            path_strings.append(v)

        # 1a. Explicit arXiv ID & post-cutoff check across metadata
        joined_meta = " | ".join(meta_strings)
        if arxiv_id:
            base_aid = strip_arxiv_version(arxiv_id)
            if base_aid in self.blocked_arxiv_ids:
                return True, f"L1:blocked_arxiv_id:{base_aid}"
            if enforce_date_cutoff and is_post_cutoff_arxiv_id(base_aid, self.post_cutoff_arxiv_yymm):
                return True, f"L1:post_cutoff_arxiv_id:{base_aid}"

        if joined_meta:
            for m_aid in _RE_ARXIV_ID.finditer(joined_meta):
                base_aid = strip_arxiv_version(m_aid.group(1))
                if base_aid in self.blocked_arxiv_ids:
                    return True, f"L1:blocked_arxiv_id_meta:{base_aid}"
                if enforce_date_cutoff and is_post_cutoff_arxiv_id(base_aid, self.post_cutoff_arxiv_yymm):
                    return True, f"L1:post_cutoff_arxiv_id_meta:{base_aid}"

        # 1b. Hard Post-Cutoff date check for literature / explicit published_date
        if enforce_date_cutoff:
            cand_dates: list[str] = []
            if published_date:
                cand_dates.append(published_date)
            if is_paper or arxiv_id or "arxiv" in joined_meta.lower():
                for dk in ("published_date", "submitted_date", "published", "date", "created"):
                    dv = meta.get(dk)
                    if isinstance(dv, str) and dv:
                        cand_dates.append(dv)
            for ds in cand_dates:
                if is_post_cutoff_date(ds, self.post_cutoff_date):
                    return True, f"L1:post_cutoff_date:{ds[:10]}"

        # 1c. Forbidden repo/file pairs, unique filenames, Feynman OOD stems, external bench paths
        if path_strings:
            joined_paths_low = "/".join(path_strings).replace("\\", "/").lower()
            for pat in HOLDOUT_CODE_PATTERNS:
                if pat in joined_paths_low:
                    return True, f"L1:blocked_holdout_path:{pat}"
            for bpat in self.blocked_path_patterns:
                if bpat in joined_paths_low:
                    return True, f"L1:blocked_benchmark_path:{bpat}"
            for p_raw in path_strings:
                p_low = p_raw.replace("\\", "/").lower()
                bname = p_low.rsplit("/", 1)[-1]
                if bname in self.blocked_unique_filenames:
                    return True, f"L1:blocked_unique_filename:{bname}"
                # Feynman OOD stems for `.qasm` / `.qc` circuit files
                if bname.endswith(".qasm") or bname.endswith(".qc"):
                    stem = bname.rsplit(".", 1)[0]
                    if stem in self.blocked_feynman_stems:
                        return True, f"L1:blocked_feynman_eval_stem:{stem}"
            for repo_sub, file_tail in self.blocked_repo_files:
                if repo_sub in joined_paths_low and file_tail in joined_paths_low:
                    return True, f"L1:blocked_repo_file:{repo_sub}:{file_tail}"

        # 1d. Blocked paper title hashes (explicit metadata or LaTeX `\title{...}`)
        title_cand = title or meta.get("title")
        if not title_cand and isinstance(meta.get("origin"), dict):
            title_cand = meta["origin"].get("paper_title")
        if isinstance(title_cand, str) and len(title_cand.strip()) >= 15:
            if compute_title_hash(title_cand) in self.blocked_title_hashes:
                return True, "L1:blocked_paper_title_meta"

        if not text:
            return False, ""

        # Check LaTeX header (`\title{...}` and first 2KB arXiv stamp before body/references)
        head_2k = text[:2048]
        if "\\title" in text[:16384]:
            m_t = _RE_LATEX_TITLE.search(text[:16384])
            if m_t and compute_title_hash(m_t.group(1)) in self.blocked_title_hashes:
                return True, "L1:blocked_latex_paper_title"
            for m_aid in _RE_ARXIV_ID.finditer(head_2k):
                base_aid = strip_arxiv_version(m_aid.group(1))
                if base_aid in self.blocked_arxiv_ids:
                    return True, f"L1:blocked_latex_header_arxiv_id:{base_aid}"
                if enforce_date_cutoff and is_post_cutoff_arxiv_id(base_aid, self.post_cutoff_arxiv_yymm):
                    return True, f"L1:post_cutoff_latex_header_arxiv_id:{base_aid}"

        # Check internal holdout generator code leaked into raw text
        for pat in HOLDOUT_CODE_PATTERNS:
            if pat in text:
                return True, f"L1:blocked_holdout_code:{pat}"

        # Check precomputed cleaner hashes if provided in metadata
        hashes_dict = meta.get("hashes")
        if isinstance(hashes_dict, dict):
            for hk in (
                "canonical_seq_hash",
                "wl_dag_orbit_hash",
                "b0_wl_dag_orbit_hash",
                "core_wl_no_boundary_swap_hash",
                "reversed_b0_wl_dag_orbit_hash",
                "spectral_semantic_fp",
            ):
                hv = hashes_dict.get(hk)
                if isinstance(hv, str) and hv:
                    if hv in self.repo_cleaner_hashes or hv in self.spectral_hashes or hv in self.heisenberg_hashes:
                        lvl = "L5" if (hv.startswith("spec:") or hv.startswith("heis")) else "L4"
                        return True, f"{lvl}:blocked_precomputed_hash:{hk}"

        # ===================================================================
        # LEVELS 3, 4, 5: Quantum Circuit Structural, WL-DAG & Spectral Funnel
        # ===================================================================
        has_q_trigger = is_qasm or any(tok in text for tok in _QUANTUM_FAST_TRIGGERS)
        if has_q_trigger:
            raw_digest = "sha256:" + _sha256(text.strip())
            if raw_digest in self.raw_sha256_hashes:
                return True, "L2:raw_sha256_hit"

            blocks = [text] if is_qasm else extract_candidate_qasm_blocks(text)
            for blk in blocks:
                ch, rh = canonicalize_qasm(blk)
                if ch in self.circuit_hashes or rh in self.circuit_hashes:
                    return True, "L4:legacy_circuit_hash_hit"
                if ("sha256:" + _sha256(blk.strip())) in self.raw_sha256_hashes:
                    return True, "L2:qasm_block_raw_sha256_hit"

                info = compute_pure_python_qasm_hashes(blk, include_windows=True)
                if not info:
                    continue

                # Level 3: Normalized full sequence & 16-gate sliding windows
                if info["norm_seq_sha"] in self.norm_seq_hashes:
                    return True, f"L3:norm_qasm_seq:{info['norm_seq_sha']}"
                for wh in info["window_hashes"]:
                    if wh in self.window16_hashes:
                        return True, f"L3:qasm_16gate_window:{wh}"

                # Level 4: Qubit-relabel invariant WL-DAG & holdout skeleton
                if info["wl_dag_hash"] in self.wl_dag_hashes:
                    return True, f"L4:wl_dag_isomorphism:{info['wl_dag_hash']}"
                if info["num_qubits"] >= 3 and info["num_2q_ops"] >= 3:
                    if info["skeleton_hash"] in self.skeleton_hashes:
                        return True, f"L4:wl_skeleton_isomorphism:{info['skeleton_hash']}"

                # Level 5: Exact Eigen-Spectrum (2 <= n <= 8) + Heisenberg Causal Lightcone
                if check_spectral:
                    if self.spectral_hashes and 2 <= info["num_qubits"] <= 8:
                        spec_fp = compute_level5_spectral_fingerprint(
                            info["num_qubits"], info["ops"], max_qubits=8, require_nontrivial=True
                        )
                        if spec_fp and spec_fp in self.spectral_hashes:
                            return True, f"L5:eigen_spectrum:{spec_fp}"
                    if self.heisenberg_hashes and info["num_qubits"] >= 6:
                        heis_res = compute_level5_heisenberg_fingerprints(info["num_qubits"], info["ops"])
                        if heis_res["heis_fp"] and heis_res["heis_fp"] in self.heisenberg_hashes:
                            return True, f"L5:heisenberg_lightcone:{heis_res['heis_fp']}"
                        if heis_res["heis_l5_fp"] and heis_res["heis_l5_fp"] in self.heisenberg_hashes:
                            return True, f"L5:heisenberg_layered_cone:{heis_res['heis_l5_fp']}"

            # For pure QASM files, never apply prose 13-gram / anchor80 matching (gate syntax boilerplate)
            if is_qasm:
                return False, ""

        # ===================================================================
        # LEVEL 2: Exact Normalized Text, Python AST, 80-Char Anchor, CRT 13-gram
        # ===================================================================
        norm = normalize_latex_safe(text)
        if len(norm) >= 40 and _sha256(norm) in self.exact_hashes:
            return True, "L2:exact_hash_hit"

        if is_code:
            c_norm = _RE_WS.sub(" ", _RE_CODE_COMMENTS.sub(" ", text)).strip()
            if len(c_norm) >= 60 and _sha256(c_norm) in self.exact_hashes:
                return True, "L2:code_exact_hit"
            for ah in extract_python_ast_hashes(text):
                if ah in self.code_ast_hashes:
                    return True, "L2:code_ast_hit"

        if check_anchors and self.anchor80_hashes:
            anc_hit = check_query_anchors80(text, self.anchor80_hashes, is_code=is_code)
            if anc_hit:
                return True, f"L2:anchor80_hit:{anc_hit}"

        stride = 2 if len(text) > 20_000 else 1
        hits = 0
        seen_hits: set[str] = set()
        for sh in extract_shingles(text, n=13, stride=stride):
            if sh in self.shingle_hashes and sh not in seen_hits:
                seen_hits.add(sh)
                hits += 1
                if hits >= min_shingle_hits:
                    return True, f"L2:shingle_13gram_hits>={min_shingle_hits}"

        return False, ""

    # --- Persistence (Atomic Write, Zero Raw Text) ---

    def summary_counts(self) -> dict[str, int]:
        return {
            "n_sources": len(self.sources),
            "L1_blocked_arxiv_ids": len(self.blocked_arxiv_ids),
            "L1_blocked_title_hashes": len(self.blocked_title_hashes),
            "L1_blocked_repo_files": len(self.blocked_repo_files),
            "L1_blocked_unique_filenames": len(self.blocked_unique_filenames),
            "L1_blocked_feynman_stems": len(self.blocked_feynman_stems),
            "L1_blocked_path_patterns": len(self.blocked_path_patterns),
            "L2_exact_hashes": len(self.exact_hashes),
            "L2_raw_sha256_hashes": len(self.raw_sha256_hashes),
            "L2_anchor80_hashes": len(self.anchor80_hashes),
            "L2_shingle_13gram_hashes": len(self.shingle_hashes),
            "L2_code_ast_hashes": len(self.code_ast_hashes),
            "L3_window16_hashes": len(self.window16_hashes),
            "L3_norm_seq_hashes": len(self.norm_seq_hashes),
            "L4_wl_dag_hashes": len(self.wl_dag_hashes),
            "L4_skeleton_hashes": len(self.skeleton_hashes),
            "L4_legacy_circuit_hashes": len(self.circuit_hashes),
            "L4_repo_cleaner_hashes": len(self.repo_cleaner_hashes),
            "L5_spectral_hashes": len(self.spectral_hashes),
            "L5_heisenberg_hashes": len(self.heisenberg_hashes),
        }

    def save(self, out_path: Path) -> dict[str, Any]:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        counts = self.summary_counts()
        payload = {
            "version": "4.0.0",
            "one_way_hashes_only": True,
            "zero_raw_text_guarantee": True,
            "post_cutoff_date": self.post_cutoff_date,
            "post_cutoff_arxiv_yymm": self.post_cutoff_arxiv_yymm,
            "counts": counts,
            "sources": {k: dict(v) for k, v in sorted(self.sources.items())},
            # Level 1
            "blocked_arxiv_ids": sorted(self.blocked_arxiv_ids),
            "blocked_title_hashes": sorted(self.blocked_title_hashes),
            "blocked_repo_files": sorted([list(p) for p in self.blocked_repo_files]),
            "blocked_unique_filenames": sorted(self.blocked_unique_filenames),
            "blocked_feynman_stems": sorted(self.blocked_feynman_stems),
            "blocked_path_patterns": sorted(self.blocked_path_patterns),
            # Level 2
            "exact_hashes": sorted(self.exact_hashes),
            "raw_sha256_hashes": sorted(self.raw_sha256_hashes),
            "anchor80_hashes": sorted(self.anchor80_hashes),
            "shingle_hashes": sorted(self.shingle_hashes),
            "code_ast_hashes": sorted(self.code_ast_hashes),
            # Level 3
            "window16_hashes": sorted(self.window16_hashes),
            "norm_seq_hashes": sorted(self.norm_seq_hashes),
            # Level 4
            "wl_dag_hashes": sorted(self.wl_dag_hashes),
            "skeleton_hashes": sorted(self.skeleton_hashes),
            "circuit_hashes": sorted(self.circuit_hashes),
            "repo_cleaner_hashes": sorted(self.repo_cleaner_hashes),
            # Level 5
            "spectral_hashes": sorted(self.spectral_hashes),
            "heisenberg_hashes": sorted(self.heisenberg_hashes),
        }
        serialized = json.dumps(payload, ensure_ascii=False)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        if str(out_path).endswith(".gz"):
            with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
                gz.write(serialized)
        else:
            tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(out_path)
        return counts

    @classmethod
    def load(cls, path: Path | str) -> "DecontaminatorV4":
        p = Path(path)
        if str(p).endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                data = json.load(gz)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
        inst = cls()
        inst.post_cutoff_date = str(data.get("post_cutoff_date") or DEFAULT_POST_CUTOFF_DATE)
        inst.post_cutoff_arxiv_yymm = int(data.get("post_cutoff_arxiv_yymm") or DEFAULT_POST_CUTOFF_ARXIV_YYMM)
        inst.blocked_arxiv_ids = set(data.get("blocked_arxiv_ids", []))
        inst.blocked_title_hashes = set(data.get("blocked_title_hashes", []))
        inst.blocked_repo_files = {
            (str(pair[0]).lower(), str(pair[1]).lower())
            for pair in data.get("blocked_repo_files", [])
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }
        inst.blocked_unique_filenames = set(data.get("blocked_unique_filenames", []))
        inst.blocked_feynman_stems = set(data.get("blocked_feynman_stems", []))
        inst.blocked_path_patterns = set(data.get("blocked_path_patterns", []))
        inst.exact_hashes = set(data.get("exact_hashes", []))
        inst.raw_sha256_hashes = set(data.get("raw_sha256_hashes", []))
        inst.anchor80_hashes = set(data.get("anchor80_hashes", []))
        inst.shingle_hashes = set(data.get("shingle_hashes", []))
        inst.code_ast_hashes = set(data.get("code_ast_hashes", []))
        inst.window16_hashes = set(data.get("window16_hashes", []))
        inst.norm_seq_hashes = set(data.get("norm_seq_hashes", []))
        inst.wl_dag_hashes = set(data.get("wl_dag_hashes", []))
        inst.skeleton_hashes = set(data.get("skeleton_hashes", []))
        inst.circuit_hashes = set(data.get("circuit_hashes", []))
        inst.repo_cleaner_hashes = set(data.get("repo_cleaner_hashes", []))
        inst.spectral_hashes = set(data.get("spectral_hashes", []))
        inst.heisenberg_hashes = set(data.get("heisenberg_hashes", []))
        for k, v in (data.get("sources") or {}).items():
            inst.sources[k] = defaultdict(int, v)
        return inst
