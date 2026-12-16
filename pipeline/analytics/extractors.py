"""Pure functional single-record feature extraction for AI4S corpus distribution analytics.

Zero cross-record state, stdlib-only, fast-path optimized for ASCII-heavy corpora
(uses O(1) ``str.isascii()`` checks to skip CJK scanning and UTF-8 re-encoding on
ASCII records while preserving 100% exact byte and character counts).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..common import classify_license_tier
from .schema import (
    DEFAULT_SOURCE_FUNCTIONAL_CATEGORY,
    FUNCTIONAL_CATEGORY_LABELS,
    PROG_LANG_CANONICAL_MAP,
    TWO_QUBIT_GATE_NAMES,
    assign_length_bucket,
    assign_qubit_bucket,
    assign_two_qubit_ratio_bin,
    classify_gate_family,
    classify_semantic_slice,
    normalize_algorithm_family,
    parse_functional_category_code,
)

# CJK Unified Ideographs + Extensions + Compatibility + Kana + Hangul
_RE_CJK = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
)

# LaTeX math regions: $$...$$, $...$, \[...\], \begin{equation|align|gather|multline|eqnarray}...
_RE_LATEX_MATH = re.compile(
    r"\$\$[\s\S]{1,4000}?\$\$"
    r"|\$[^$\n]{1,400}\$"
    r"|\\\[[\s\S]{1,4000}?\\\]"
    r"|\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}[\s\S]{1,6000}?\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}"
)

_RE_LANG_SPLIT = re.compile(r"[+,;/\s]+")
_RE_TEST_PATH = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|specs|testing)/|(?:^|/)(?:test_[^/]+|[^/]+_test\.[^/]+|[^/]+\.test\.[^/]+)$",
    re.IGNORECASE,
)
_RE_QASM_VERSION_LINE = re.compile(r"^\s*OPENQASM\s+([0-9]+(?:\.[0-9]+)?)\s*;", re.MULTILINE)
_RE_ARXIV_ID = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")

# Priority order when picking primary programming language from composite tags
_PROG_LANG_PRIORITY: Tuple[str, ...] = (
    "openqasm3",
    "openqasm2",
    "lean4",
    "qsharp",
    "cuda",
    "cpp",
    "rust",
    "c",
    "python",
    "latex",
    "typescript",
    "javascript",
    "julia",
    "haskell",
    "antlr_llvm",
    "bash",
    "cmake",
    "yaml",
    "json",
    "toml",
    "hdf5",
    "makefile",
    "ini",
    "xml",
    "dockerfile",
)
_PROG_LANG_RANK: Dict[str, int] = {lang: idx for idx, lang in enumerate(_PROG_LANG_PRIORITY)}


@dataclass
class QasmFeatures:
    """Extracted structural telemetry for a single OpenQASM circuit record."""

    qasm_version: str
    num_qubits: int
    qubit_bucket: str
    total_gates: int
    two_qubit_gates: int
    multi_qubit_gates: int
    two_qubit_gate_ratio: float
    two_qubit_ratio_bin: str
    idle_qubit_count: int
    has_idle_qubits: bool
    has_measurements: bool
    tokens_per_gate: Optional[float]
    gates_per_qubit: Optional[float]
    algorithm_family: str
    gate_counts: Dict[str, int] = field(default_factory=dict)
    gate_family_counts: Dict[str, int] = field(default_factory=dict)
    two_qubit_gate_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class RecordFeatures:
    """Compact extracted features for one corpus record (no raw text retained)."""

    record_id: str
    source_id: str
    source_name: str
    split: str  # "train" | "eval_isolated"
    split_role: str
    tier_bucket: str
    domain: str
    subdomain: str
    modality: str
    raw_language: str
    natural_lang: str
    prog_lang: str
    license: str
    license_tier: str
    stage_tag: str
    functional_category: str
    functional_category_label: str
    semantic_slice: str
    source_path: str
    char_count: int
    utf8_bytes: int
    est_tokens: int
    length_bucket: str
    exact_tokens: Optional[int] = None
    exact_length_bucket: Optional[str] = None
    # Text/language quality signals
    cjk_chars: int = 0
    cjk_char_ratio: float = 0.0
    latex_math_density: Optional[float] = None
    code_comment_density: Optional[float] = None
    # Hygiene signals
    line_count: int = 0
    whitespace_ratio: float = 0.0
    alnum_ratio: float = 0.0
    has_mojibake: bool = False
    has_secret_match: bool = False
    pii_email_count: int = 0
    # Modality-specific telemetry
    qasm: Optional[QasmFeatures] = None
    file_ext: Optional[str] = None
    is_test_file: Optional[bool] = None
    nb_code_cells: Optional[int] = None
    nb_markdown_cells: Optional[int] = None
    nb_stripped_binaries: Optional[int] = None
    # Adapter-specific unpacked payload
    adapter_name: Optional[str] = None
    adapter_payload: Dict[str, Any] = field(default_factory=dict)


def split_language_tags(raw_language: Optional[str]) -> Tuple[str, str, Tuple[str, ...]]:
    """Decompose compound language tags (e.g. 'zh+cpp+python', 'en+openqasm3+antlr+llvm_ir').

    Returns ``(natural_lang, primary_prog_lang, all_prog_langs)``.
    """
    raw = (raw_language or "").strip().lower()
    if not raw:
        return "none", "none", ()

    tokens = [t.strip() for t in _RE_LANG_SPLIT.split(raw) if t.strip()]
    has_en = False
    has_zh = False
    prog_langs: List[str] = []
    seen_prog: set[str] = set()

    for tok in tokens:
        if tok in ("en", "english"):
            has_en = True
        elif tok in ("zh", "cn", "chinese", "zh-cn", "zh_cn", "zh-hans", "zh-hant"):
            has_zh = True
        else:
            mapped = PROG_LANG_CANONICAL_MAP.get(tok)
            if mapped:
                if mapped not in seen_prog:
                    seen_prog.add(mapped)
                    prog_langs.append(mapped)
            elif tok not in ("none", "unknown", "other", "text", "plain", "markdown", "md", "rst", "html"):
                if "other" not in seen_prog:
                    seen_prog.add("other")
                    prog_langs.append("other")

    if has_en and has_zh:
        natural_lang = "bilingual"
    elif has_zh:
        natural_lang = "zh"
    elif has_en:
        natural_lang = "en"
    else:
        natural_lang = "none"

    if not prog_langs:
        return natural_lang, "none", ()

    prog_langs_sorted = sorted(prog_langs, key=lambda l: _PROG_LANG_RANK.get(l, 999))
    return natural_lang, prog_langs_sorted[0], tuple(prog_langs_sorted)


def compute_cjk_metrics(text: str) -> Tuple[int, float]:
    """Return exact ``(cjk_char_count, cjk_char_ratio)`` with O(1) ASCII fast-path."""
    if not text:
        return 0, 0.0
    if text.isascii():
        return 0, 0.0
    cjk_count = len(_RE_CJK.findall(text))
    return cjk_count, (cjk_count / len(text)) if text else 0.0


def compute_latex_math_density(text: str) -> float:
    """Compute fraction of characters inside LaTeX math spans (``$...$``, ``$$...$$``, math envs)."""
    if not text:
        return 0.0
    if "$" not in text and "\\begin{" not in text and "\\[" not in text:
        return 0.0
    # Bound pathological megabyte documents for predictable latency while staying exact on normal docs
    sample = text if len(text) <= 250_000 else text[:250_000]
    math_chars = sum(len(m.group(0)) for m in _RE_LATEX_MATH.finditer(sample))
    return min(1.0, math_chars / max(1, len(sample)))


def compute_code_comment_density(text: str) -> float:
    """Compute fraction of non-empty lines that are comment/docstring lines."""
    if not text:
        return 0.0
    sample = text if len(text) <= 250_000 else text[:250_000]
    non_empty = 0
    comment_lines = 0
    in_block = False
    for raw_line in sample.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        non_empty += 1
        if in_block:
            comment_lines += 1
            if "*/" in s:
                in_block = False
            continue
        if s.startswith(("#", "//", "--", "%", ";")):
            comment_lines += 1
        elif s.startswith("/*"):
            comment_lines += 1
            if "*/" not in s[2:]:
                in_block = True
        elif s.startswith("*"):
            comment_lines += 1
        elif s.startswith(('"""', "'''")):
            comment_lines += 1
    if non_empty == 0:
        return 0.0
    return comment_lines / non_empty


def _normalize_qasm_version(raw_ver: Any, raw_language: str, text: str) -> str:
    if raw_ver is not None:
        s = str(raw_ver).strip()
        if s.startswith("3"):
            return "3.0"
        if s.startswith("2"):
            return "2.0"
        if s:
            return s
    low_lang = (raw_language or "").lower()
    if "openqasm3" in low_lang or "qasm3" in low_lang:
        return "3.0"
    if "openqasm2" in low_lang or "qasm2" in low_lang:
        return "2.0"
    m = _RE_QASM_VERSION_LINE.search(text[:2048]) if text else None
    if m:
        v = m.group(1)
        if v.startswith("3"):
            return "3.0"
        if v.startswith("2"):
            return "2.0"
        return v
    return "unknown"


def _extract_qasm_features(
    rec: Dict[str, Any],
    *,
    est_tokens: int,
    source_id: str,
    source_path: str,
    raw_language: str,
    text: str,
) -> Optional[QasmFeatures]:
    qs = rec.get("quality_signals") or {}
    structured = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
    qm = qs.get("qasm_meta")
    if not isinstance(qm, dict):
        qm = structured.get("qasm_summary") if isinstance(structured.get("qasm_summary"), dict) else None
    if not isinstance(qm, dict):
        if rec.get("modality") != "circuit_qasm":
            return None
        qm = {}

    qasm_ver = _normalize_qasm_version(qm.get("qasm_version"), raw_language, text)
    num_qubits = int(qm.get("num_qubits") or 0)
    total_gates = int(qm.get("total_gates") or 0)
    two_qubit_gates = int(qm.get("two_qubit_gates") or 0)
    multi_qubit_gates = int(qm.get("multi_qubit_gates") or 0)
    if "two_qubit_gate_ratio" in qm and qm["two_qubit_gate_ratio"] is not None:
        two_q_ratio = float(qm["two_qubit_gate_ratio"])
    else:
        two_q_ratio = (two_qubit_gates / total_gates) if total_gates > 0 else 0.0
    idle_qubit_count = int(qm.get("idle_qubit_count") or 0)
    has_idle = bool(qm.get("has_idle_qubits") or idle_qubit_count > 0)
    has_meas = bool(qm.get("has_measurements"))

    raw_gate_counts = qm.get("gate_counts") if isinstance(qm.get("gate_counts"), dict) else {}
    gate_counts: Dict[str, int] = {}
    gate_family_counts: Dict[str, int] = {}
    two_q_gate_counts: Dict[str, int] = {}
    for gname, gcnt in raw_gate_counts.items():
        cnt = int(gcnt or 0)
        if cnt <= 0:
            continue
        gl = str(gname).strip().lower()
        gate_counts[gl] = gate_counts.get(gl, 0) + cnt
        fam = classify_gate_family(gl)
        gate_family_counts[fam] = gate_family_counts.get(fam, 0) + cnt
        if gl in TWO_QUBIT_GATE_NAMES:
            two_q_gate_counts[gl] = two_q_gate_counts.get(gl, 0) + cnt

    am = qs.get("adapter_meta") if isinstance(qs.get("adapter_meta"), dict) else {}
    explicit_alg = am.get("algorithm_family")
    if not explicit_alg and isinstance(structured, dict):
        explicit_alg = structured.get("algorithm_family") or structured.get("algorithm")
    alg_fam = normalize_algorithm_family(
        explicit_family=str(explicit_alg) if explicit_alg else None,
        source_path=source_path,
        source_id=source_id,
    )

    tokens_per_gate = (est_tokens / total_gates) if total_gates > 0 else None
    gates_per_qubit = (total_gates / num_qubits) if num_qubits > 0 else None

    return QasmFeatures(
        qasm_version=qasm_ver,
        num_qubits=num_qubits,
        qubit_bucket=assign_qubit_bucket(num_qubits),
        total_gates=total_gates,
        two_qubit_gates=two_qubit_gates,
        multi_qubit_gates=multi_qubit_gates,
        two_qubit_gate_ratio=two_q_ratio,
        two_qubit_ratio_bin=assign_two_qubit_ratio_bin(two_q_ratio),
        idle_qubit_count=idle_qubit_count,
        has_idle_qubits=has_idle,
        has_measurements=has_meas,
        tokens_per_gate=tokens_per_gate,
        gates_per_qubit=gates_per_qubit,
        algorithm_family=alg_fam,
        gate_counts=gate_counts,
        gate_family_counts=gate_family_counts,
        two_qubit_gate_counts=two_q_gate_counts,
    )


def _infer_hamlib_physics_category(source_path: str, dataset_key: str) -> str:
    combined = f"{source_path} {dataset_key}".lower()
    for pat, label in (
        ("binaryoptimization", "binary_optimization"),
        ("discreteoptimization", "discrete_optimization"),
        ("condensedmatter", "condensed_matter"),
        ("electronic", "chemistry_electronic"),
        ("vibrational", "chemistry_vibrational"),
        ("chemistry", "chemistry"),
        ("fermihubbard", "fermi_hubbard"),
        ("bosehubbard", "bose_hubbard"),
        ("heisenberg", "spin_heisenberg"),
        ("tfim", "spin_ising_tfim"),
        ("ising", "spin_ising_tfim"),
        ("maxcut", "binary_optimization"),
        ("maxksat", "binary_optimization"),
        ("maxsat", "binary_optimization"),
        ("tsp", "discrete_optimization"),
        ("knapsack", "discrete_optimization"),
        ("spin", "spin_models"),
    ):
        if pat in combined:
            return label
    # Fallback: first meaningful directory name from source_path
    parts = [p for p in re.split(r"[/\\:]", source_path) if p and not p.endswith((".hdf5", ".h5", ".zip"))]
    return parts[0].lower() if parts else "other"


def _infer_antiforgetting_sub_benchmark(source_path: str, structured: Dict[str, Any]) -> str:
    hints = [source_path]
    for k in ("benchmark", "dataset", "sub_benchmark", "task", "suite", "source"):
        v = structured.get(k)
        if v:
            hints.append(str(v))
    low = " ".join(hints).lower()
    if "mmlu" in low:
        return "mmlu_pro"
    if "livecodebench" in low or "live_code_bench" in low or "/lcb" in low or "lcb_" in low:
        return "livecodebench"
    if "ifeval" in low or "if_eval" in low:
        return "ifeval"
    if "humaneval" in low or "evalplus" in low or "human_eval" in low:
        return "humaneval_plus"
    return "other"


def _extract_adapter_payload(
    rec: Dict[str, Any],
    *,
    source_id: str,
    source_path: str,
) -> Tuple[Optional[str], Dict[str, Any]]:
    qs = rec.get("quality_signals") or {}
    am = qs.get("adapter_meta") if isinstance(qs.get("adapter_meta"), dict) else {}
    structured = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
    lin = rec.get("lineage") if isinstance(rec.get("lineage"), dict) else {}

    adapter = str(am.get("adapter") or "").strip().lower() or None
    sid = source_id.lower()

    if sid == "neura_parse_quantum_v3_1_0" or adapter == "neura_parse":
        payload = {
            "record_type": str(am.get("record_type") or structured.get("record_type") or "unspecified"),
            "category": str(structured.get("category") or "unspecified"),
            "topic": str(structured.get("topic") or structured.get("subtopic") or "unspecified"),
            "difficulty": str(structured.get("difficulty") or "unspecified"),
            "framework": str(structured.get("framework") or structured.get("sdk") or "unspecified"),
            "code_language": str(
                structured.get("code_language") or structured.get("programming_language") or "unspecified"
            ),
        }
        return "neura_parse", payload

    if sid == "hamlib" or adapter == "hamlib":
        hmeta = structured.get("hamiltonian_meta") if isinstance(structured.get("hamiltonian_meta"), dict) else {}
        dataset_key = str(am.get("dataset_key") or structured.get("hamiltonian_key") or "")
        included = am.get("included_terms", hmeta.get("included_terms"))
        total = am.get("total_terms", hmeta.get("total_terms"))
        payload = {
            "dataset_key": dataset_key,
            "physics_category": _infer_hamlib_physics_category(source_path, dataset_key),
            "truncated": bool(am.get("truncated", hmeta.get("truncated", False))),
            "scan_capped": bool(am.get("scan_capped", hmeta.get("scan_capped", False))),
            "included_terms": int(included) if included is not None else None,
            "total_terms": int(total) if total is not None else None,
        }
        return "hamlib", payload

    if sid == "queko_benchmark" or adapter == "queko":
        qmeta = structured.get("queko_meta") if isinstance(structured.get("queko_meta"), dict) else {}
        depth = am.get("known_opt_depth", qmeta.get("known_opt_depth"))
        tqubits = am.get("target_qubits", qmeta.get("target_qubits"))
        sol_map = am.get("solution_mapping", qmeta.get("solution_mapping"))
        payload = {
            "suite": str(am.get("suite") or qmeta.get("suite") or "unspecified"),
            "known_opt_depth": int(depth) if depth is not None else None,
            "target_qubits": int(tqubits) if tqubits is not None else None,
            "has_solution_mapping": sol_map is not None,
        }
        return "queko", payload

    if sid == "qaoakit" or adapter == "qaoakit":
        stratum = am.get("stratum") if isinstance(am.get("stratum"), dict) else {}
        payload = {
            "n_nodes": stratum.get("n_nodes", structured.get("n_nodes")),
            "avg_degree_bin": stratum.get("avg_degree_bin", structured.get("avg_degree_bin")),
            "p": stratum.get("p", structured.get("p")),
        }
        return "qaoakit", payload

    if sid == "mnisq_circuits" or adapter == "mnisq":
        mmeta = structured.get("mnisq_meta") if isinstance(structured.get("mnisq_meta"), dict) else {}
        subset = mmeta.get("subset") or am.get("subset")
        if not subset:
            parts = [p for p in source_path.split("/") if p]
            subset = parts[0] if len(parts) > 1 else "unspecified"
        payload = {
            "skeleton_hash": str(am.get("skeleton_hash") or ""),
            "subset": str(subset),
        }
        return "mnisq", payload

    if sid == "quantum_computing_stackexchange" or adapter == "qc_stackexchange":
        tags = am.get("tags") if isinstance(am.get("tags"), list) else structured.get("tags")
        if not isinstance(tags, list):
            tags = []
        qscore = am.get("question_score", structured.get("question_score"))
        ascore = am.get("answer_score", structured.get("answer_score"))
        payload = {
            "question_id": str(am.get("question_id") or structured.get("question_id") or ""),
            "question_score": int(qscore) if qscore is not None else None,
            "answer_score": int(ascore) if ascore is not None else None,
            "is_accepted": bool(am.get("is_accepted", structured.get("is_accepted", False))),
            "tags": [str(t).strip().lower() for t in tags if str(t).strip()],
        }
        return "qc_stackexchange", payload

    if sid == "arxiv_quant_ph_compilation_papers" or (
        adapter == "arxiv_paper_isolated"
        and sid != "quspect_arxiv_circuits"
        and rec.get("modality") == "paper_latex"
    ):
        arxiv_id = am.get("arxiv_id") or lin.get("group_id") or lin.get("problem_id")
        if not arxiv_id:
            m = _RE_ARXIV_ID.search(source_path)
            arxiv_id = m.group(1) if m else source_path
        paper_license = str(am.get("paper_license") or rec.get("license") or "UNKNOWN")
        payload = {
            "arxiv_id": str(arxiv_id),
            "paper_license": paper_license,
        }
        return "arxiv", payload

    if sid == "originq_qpanda2_qpanda3" or adapter == "qpanda":
        sdk_ver = str(am.get("sdk_version") or "unknown").lower()
        return "qpanda", {"sdk_version": sdk_ver}

    if sid == "general_antiforgetting_eval_suite":
        sub = _infer_antiforgetting_sub_benchmark(source_path, structured)
        return "general_antiforgetting_eval_suite", {"sub_benchmark": sub}

    return adapter, {}


def extract_record_features(
    rec: Dict[str, Any],
    *,
    tier_bucket: str = "train",
    catalog_meta: Optional[Dict[str, Dict[str, Any]]] = None,
    exact_tokens: Optional[int] = None,
) -> RecordFeatures:
    """Extract all compact structural, linguistic, quality, QASM, and adapter features from one record."""
    source_id = str(rec.get("source_id") or "unknown")
    source_name = str(rec.get("source_name") or source_id)
    split_role = str(rec.get("split_role") or "train_pretrain")
    split = "eval_isolated" if (split_role == "eval_only_isolated" or tier_bucket == "eval_isolated") else "train"
    domain = str(rec.get("domain") or "quantum_computing")
    subdomain = str(rec.get("subdomain") or "general")
    modality = str(rec.get("modality") or "doc_markdown")
    raw_language = str(rec.get("language") or "unknown")
    license_name = str(rec.get("license") or "UNKNOWN")
    license_tier = (
        "eval_isolated"
        if split == "eval_isolated"
        else classify_license_tier(license_name)
    )
    stage_tag = str(rec.get("stage_tag") or ("eval_isolated" if split == "eval_isolated" else "unknown"))

    lin = rec.get("lineage") if isinstance(rec.get("lineage"), dict) else {}
    source_path = str(lin.get("source_path") or "")

    # Catalog functional category & domain attribute enrichment
    cat_entry = (catalog_meta or {}).get(source_id) or {}
    raw_fc = cat_entry.get("functional_category")
    if raw_fc:
        fc_code = parse_functional_category_code(raw_fc)
    else:
        fc_code = DEFAULT_SOURCE_FUNCTIONAL_CATEGORY.get(source_id, "UNCLASSIFIED")
    fc_label = FUNCTIONAL_CATEGORY_LABELS.get(fc_code, fc_code)
    domain_attr = cat_entry.get("domain_attr")

    sem_slice = classify_semantic_slice(
        source_id=source_id,
        modality=modality,
        domain=domain,
        functional_category=fc_code,
        source_path=source_path,
        domain_attr=domain_attr,
    )

    text = rec.get("text")
    if not isinstance(text, str):
        text = ""
    char_count = int(rec.get("char_count") if rec.get("char_count") is not None else len(text))
    utf8_bytes = len(text) if text.isascii() else len(text.encode("utf-8"))
    est_tokens = int(rec.get("est_tokens") or 0)
    length_bucket = assign_length_bucket(est_tokens)

    exact_len_bucket = assign_length_bucket(exact_tokens) if exact_tokens is not None else None

    natural_lang, prog_lang, _ = split_language_tags(raw_language)
    cjk_chars, cjk_ratio = compute_cjk_metrics(text)

    latex_density: Optional[float] = None
    if modality in ("paper_latex", "doc_markdown", "notebook", "qa_benchmark"):
        latex_density = compute_latex_math_density(text)

    code_comment_density: Optional[float] = None
    if modality == "code":
        code_comment_density = compute_code_comment_density(text)

    qs = rec.get("quality_signals") if isinstance(rec.get("quality_signals"), dict) else {}
    line_count = int(qs.get("line_count") or (text.count("\n") + 1 if text else 0))
    whitespace_ratio = float(qs.get("whitespace_ratio") or 0.0)
    alnum_ratio = float(qs.get("alnum_ratio") or 0.0)
    has_mojibake = bool(qs.get("has_mojibake", False))
    has_secret_match = bool(qs.get("has_secret_match", False))
    pii_email_count = int(qs.get("pii_email_count") or 0)

    qasm_feat = _extract_qasm_features(
        rec,
        est_tokens=est_tokens,
        source_id=source_id,
        source_path=source_path,
        raw_language=raw_language,
        text=text,
    )

    file_ext: Optional[str] = None
    is_test_file: Optional[bool] = None
    if modality == "code":
        cm = qs.get("code_meta") if isinstance(qs.get("code_meta"), dict) else {}
        raw_ext = cm.get("file_ext")
        if not raw_ext and source_path:
            raw_ext = Path(source_path.split("#")[0]).suffix.lower()
        file_ext = str(raw_ext or "(no_ext)").lower()
        if "is_test_file" in cm:
            is_test_file = bool(cm["is_test_file"])
        else:
            is_test_file = bool(_RE_TEST_PATH.search(source_path))

    nb_code_cells: Optional[int] = None
    nb_markdown_cells: Optional[int] = None
    nb_stripped_binaries: Optional[int] = None
    if modality == "notebook":
        nm = qs.get("notebook_meta") if isinstance(qs.get("notebook_meta"), dict) else {}
        nb_code_cells = int(nm.get("code_cells") or 0)
        nb_markdown_cells = int(nm.get("markdown_cells") or 0)
        nb_stripped_binaries = int(nm.get("stripped_binary_outputs") or 0)

    adapter_name, adapter_payload = _extract_adapter_payload(
        rec,
        source_id=source_id,
        source_path=source_path,
    )

    return RecordFeatures(
        record_id=str(rec.get("id") or ""),
        source_id=source_id,
        source_name=source_name,
        split=split,
        split_role=split_role,
        tier_bucket=tier_bucket,
        domain=domain,
        subdomain=subdomain,
        modality=modality,
        raw_language=raw_language,
        natural_lang=natural_lang,
        prog_lang=prog_lang,
        license=license_name,
        license_tier=license_tier,
        stage_tag=stage_tag,
        functional_category=fc_code,
        functional_category_label=fc_label,
        semantic_slice=sem_slice,
        source_path=source_path,
        char_count=char_count,
        utf8_bytes=utf8_bytes,
        est_tokens=est_tokens,
        length_bucket=length_bucket,
        exact_tokens=exact_tokens,
        exact_length_bucket=exact_len_bucket,
        cjk_chars=cjk_chars,
        cjk_char_ratio=cjk_ratio,
        latex_math_density=latex_density,
        code_comment_density=code_comment_density,
        line_count=line_count,
        whitespace_ratio=whitespace_ratio,
        alnum_ratio=alnum_ratio,
        has_mojibake=has_mojibake,
        has_secret_match=has_secret_match,
        pii_email_count=pii_email_count,
        qasm=qasm_feat,
        file_ext=file_ext,
        is_test_file=is_test_file,
        nb_code_cells=nb_code_cells,
        nb_markdown_cells=nb_markdown_cells,
        nb_stripped_binaries=nb_stripped_binaries,
        adapter_name=adapter_name,
        adapter_payload=adapter_payload,
    )
