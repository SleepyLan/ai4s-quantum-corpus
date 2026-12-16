"""Canonical schema constants, bucket boundaries, and classification rules for AI4S corpus analytics.

Designed to be stdlib-only, extensible across future scientific disciplines
(physics, chemistry, materials, biology, math), and shared as the single source
of truth across core streaming analytics, CSV/JSON exporters, static charts,
and interactive dashboards.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Set, Tuple

ANALYTICS_SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Context-window length buckets (9 bins, half-open [lo, hi) except last bin)
# ---------------------------------------------------------------------------
LENGTH_BUCKETS: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("<512", 0, 512),
    ("512-2K", 512, 2048),
    ("2K-4K", 2048, 4096),
    ("4K-8K", 4096, 8192),
    ("8K-16K", 8192, 16384),
    ("16K-32K", 16384, 32768),
    ("32K-64K", 32768, 65536),
    ("64K-128K", 65536, 131072),
    (">128K", 131072, None),
)
LENGTH_BUCKET_LABELS: Tuple[str, ...] = tuple(label for label, _, _ in LENGTH_BUCKETS)

# Context-window simulation targets (4K / 8K / 32K / 128K)
CONTEXT_WINDOW_TARGETS: Tuple[int, ...] = (4096, 8192, 32768, 131072)
CONTEXT_WINDOW_LABELS: Dict[int, str] = {
    4096: "4K",
    8192: "8K",
    32768: "32K",
    131072: "128K",
}

# Standard quantile keys emitted by ExactMetricAccumulator
QUANTILE_POINTS: Tuple[Tuple[str, float], ...] = (
    ("p10", 10.0),
    ("p25", 25.0),
    ("p50", 50.0),
    ("p75", 75.0),
    ("p90", 90.0),
    ("p95", 95.0),
    ("p99", 99.0),
    ("p99_9", 99.9),
)

# ---------------------------------------------------------------------------
# QASM structural dimensions: qubit bins, gate families, canonical algorithms
# ---------------------------------------------------------------------------
QUBIT_BUCKETS: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("1-5", 1, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21-50", 21, 50),
    ("51-100", 51, 100),
    ("101-500", 101, 500),
    (">500", 501, None),
)
QUBIT_BUCKET_LABELS: Tuple[str, ...] = tuple(label for label, _, _ in QUBIT_BUCKETS)

TWO_QUBIT_RATIO_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("0.0-0.1", 0.0, 0.1),
    ("0.1-0.2", 0.1, 0.2),
    ("0.2-0.3", 0.2, 0.3),
    ("0.3-0.4", 0.3, 0.4),
    ("0.4-0.5", 0.4, 0.5),
    ("0.5-0.6", 0.5, 0.6),
    ("0.6-0.7", 0.6, 0.7),
    ("0.7-0.8", 0.7, 0.8),
    ("0.8-0.9", 0.8, 0.9),
    ("0.9-1.0", 0.9, 1.0001),
)

GATE_FAMILY_ORDER: Tuple[str, ...] = (
    "NA_NATIVE",
    "SC_NATIVE",
    "CLIFFORD_T",
    "MULTI_QUBIT",
    "CUSTOM_ORACLE",
)

GATE_FAMILY_SETS: Dict[str, Set[str]] = {
    "NA_NATIVE": {
        "cz",
        "rx",
        "ry",
        "rz",
        "r",
        "u",
        "u1",
        "u2",
        "u3",
        "phasedxz",
        "global_r",
    },
    "SC_NATIVE": {
        "cx",
        "cnot",
        "sx",
        "sxdg",
        "ecr",
        "iswap",
        "rzz",
        "rxx",
        "ryy",
    },
    "CLIFFORD_T": {
        "h",
        "x",
        "y",
        "z",
        "s",
        "sdg",
        "t",
        "tdg",
        "id",
        "swap",
    },
    "MULTI_QUBIT": {
        "ccx",
        "ccz",
        "cswap",
        "mcx",
        "mcz",
        "mcu",
        "toffoli",
        "c3x",
        "c4x",
        "c3sqrtx",
        "mcphase",
        "mcrx",
        "mcry",
        "mcrz",
        "rccx",
        "rc3x",
    },
}

_RE_MULTI_QUBIT_GATE = re.compile(r"^(?:c{2,}[a-z0-9_]+|mc[a-z0-9_]+|c\d+[a-z0-9_]+)$")

TWO_QUBIT_GATE_NAMES: Set[str] = {
    "cx",
    "cnot",
    "cz",
    "cy",
    "ch",
    "cp",
    "cphase",
    "crx",
    "cry",
    "crz",
    "cu",
    "cu1",
    "cu2",
    "cu3",
    "cs",
    "csdg",
    "csx",
    "swap",
    "iswap",
    "dcx",
    "ecr",
    "rxx",
    "ryy",
    "rzz",
    "rzx",
    "xx_minus_yy",
    "xx_plus_yy",
}

# Canonical algorithm family normalization rules (evaluated in priority order)
ALGORITHM_FAMILY_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("qwalk", re.compile(r"(?:^|[_\-/])qwalk|quantum[_\-\s]?walk", re.IGNORECASE)),
    ("qft", re.compile(r"(?:^|[_\-/])qft(?:[_\-\d]|$)|quantum[_\-\s]?fourier", re.IGNORECASE)),
    ("qaoa", re.compile(r"(?:^|[_\-/])qaoa|max[_\-]?cut", re.IGNORECASE)),
    ("grover", re.compile(r"grover|amplitude[_\-]?amp", re.IGNORECASE)),
    ("vqe", re.compile(r"(?:^|[_\-/])vqe|realamplitudes|efficientsu2|twolocal|su2random|ansatz", re.IGNORECASE)),
    (
        "ae",
        re.compile(
            r"(?:^|[_\-/])q?ae(?:[_\-\d]|$)|amplitude[_\-]?est|pricingcall|pricingput|portfolio(?:qaoa|vqe)?",
            re.IGNORECASE,
        ),
    ),
    ("qpe", re.compile(r"(?:^|[_\-/])qpe|phase[_\-]?est|qpeexact|qpeinexact", re.IGNORECASE)),
    ("ghz", re.compile(r"(?:^|[_\-/])ghz|(?:^|[_\-/])cat(?:[_\-\d]|$)|cat[_\-]?state", re.IGNORECASE)),
    ("wstate", re.compile(r"w[_\-]?state", re.IGNORECASE)),
    ("dj", re.compile(r"(?:^|[_\-/])dj(?:[_\-\d]|$)|deutsch[_\-]?jozsa", re.IGNORECASE)),
    ("bv", re.compile(r"(?:^|[_\-/])bv(?:[_\-\d]|$)|bernstein[_\-]?vazirani", re.IGNORECASE)),
    ("simon", re.compile(r"simon", re.IGNORECASE)),
    ("shor", re.compile(r"shor|mod[_\-]?exp|period[_\-]?find", re.IGNORECASE)),
    ("hhl", re.compile(r"(?:^|[_\-/])hhl(?:[_\-\d]|$)", re.IGNORECASE)),
    (
        "chemistry_uccsd",
        re.compile(
            r"uccsd|chemistry|groundstate|vqd|h2o|lih|beh2|nh3|molecule|electronic|jordan[_\-]?wigner|bravyi[_\-]?kitaev",
            re.IGNORECASE,
        ),
    ),
    (
        "ising_tfim",
        re.compile(
            r"ising|tfim|heisenberg|xy[_\-]?model|hubbard|fermi|bose|spin[_\-]?chain|hamlib|trotter|max[_\-]?k[_\-]?sat|maxsat|tsp|knapsack",
            re.IGNORECASE,
        ),
    ),
    (
        "arithmetic",
        re.compile(
            r"adder|add[_\d]|mult|mul[_\d]|mod5|mod[_\d]|alu\d|gf2|csla|csum|qcla|rc[_\-]?adder|"
            r"rd\d+|hwb\d*|sym\d+|tof[_\d]|barenco|vbe|cuccaro|draper|carry|sqrt|graycode|ham15|cycle10|urf\d+|inc\d+|dec\d+|4gt\d+|4mod\d+",
            re.IGNORECASE,
        ),
    ),
    (
        "qml_encoding",
        re.compile(
            r"mnisq|mnist|fashion|kuzushiji|qnn|qgan|qsvm|qml|classifier|feature[_\-]?map|zzfeature",
            re.IGNORECASE,
        ),
    ),
    (
        "qec_entanglement",
        re.compile(
            r"qec|surface[_\-]?code|steane|repetition|toric|color[_\-]?code|syndrome|stabilizer|"
            r"graph[_\-]?state|bell|teleport|superdense|swap[_\-]?test|entangl",
            re.IGNORECASE,
        ),
    ),
    (
        "random_qv",
        re.compile(
            r"random|(?:^|[_\-/])qv(?:[_\-\d]|$)|quantum[_\-]?volume|mirror|queko|"
            r"(?:^|[_\-/])(?:bigd|bss|bnft|bntf|bqv)\d*|clifford[_\-]?rb",
            re.IGNORECASE,
        ),
    ),
)

# ---------------------------------------------------------------------------
# Functional categories (F1-F6) and Semantic Slices (7 orthogonal slices)
# ---------------------------------------------------------------------------
FUNCTIONAL_CATEGORY_ORDER: Tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "UNCLASSIFIED")

FUNCTIONAL_CATEGORY_LABELS: Dict[str, str] = {
    "F1": "F1｜量子线路与算法库",
    "F2": "F2｜量子编译与SDK源码",
    "F3": "F3｜中性原子硬件与调度",
    "F4": "F4｜等价验证与测试工具",
    "F5": "F5｜手册教程与论文语料",
    "F6": "F6｜评测Benchmark（隔离）",
    "UNCLASSIFIED": "UNCLASSIFIED",
}

# Fallback functional category map for all 40 known corpus sources (overridden by catalog when supplied)
DEFAULT_SOURCE_FUNCTIONAL_CATEGORY: Dict[str, str] = {
    # F1
    "mqt_bench": "F1",
    "nwqbench": "F1",
    "feynman_circuits": "F1",
    "mnisq_circuits": "F1",
    "hamlib": "F1",
    "qaoakit": "F1",
    "queko_benchmark": "F1",
    "supermarq_and_qedc": "F1",
    "pennylane_datasets": "F1",
    "quspect_arxiv_circuits": "F1",
    # F2
    "ibm_qiskit_core": "F2",
    "google_cirq_recirq": "F2",
    "google_qualtran": "F2",
    "quantinuum_tket_pytket": "F2",
    "bqskit": "F2",
    "pyzx_and_quizx": "F2",
    "originq_qpanda2_qpanda3": "F2",
    "qudoor_qutrunk": "F2",
    "openqasm3_and_qir_spec": "F2",
    # F3
    "dasatom": "F3",
    "mqt_qmap": "F3",
    "baqis_zap": "F3",
    "quera_bloqade_kirin": "F3",
    "pasqal_pulser": "F3",
    "ucla_vast_zac": "F3",
    "ucla_vast_enola": "F3",
    # F4
    "stim_and_qiskit_aer": "F4",
    "mqt_qcec": "F4",
    # F5
    "neura_parse_quantum_v3_1_0": "F5",
    "quantum_computing_stackexchange": "F5",
    "arxiv_quant_ph_compilation_papers": "F5",
    "qiskit_transpiler_migration_docs": "F5",
    "pennylane_official_demos": "F5",
    "qiskit_textbook_and_quantumkatas": "F5",
    "deepmind_formal_quantum": "F5",
    # F6
    "qcircuitbench": "F6",
    "general_antiforgetting_eval_suite": "F6",
    "qiskit_humaneval": "F6",
    "quantum_api_drift": "F6",
    "quanbench_plus": "F6",
}

SEMANTIC_SLICE_ORDER: Tuple[str, ...] = (
    "na_compiler_sdk_ir",
    "na_pulse_analog",
    "na_bundled_circuits",
    "quantum_sdk_compiler",
    "quantum_circuits_benchmarks",
    "quantum_docs_papers_qa",
    "general_non_quantum",
)

SEMANTIC_SLICE_LABELS: Dict[str, str] = {
    "na_compiler_sdk_ir": "中性原子编译器 / SDK / IR",
    "na_pulse_analog": "中性原子脉冲 / 模拟仿真",
    "na_bundled_circuits": "F3 仓库附带通用 QASM 线路",
    "quantum_sdk_compiler": "通用量子 SDK / 编译器 / 验证工具源码",
    "quantum_circuits_benchmarks": "量子线路与哈密顿量基准库",
    "quantum_docs_papers_qa": "教程 / 文档 / 论文 / 问答 / 形式化证明",
    "general_non_quantum": "通用非量子底座（防遗忘）",
}

NEUTRAL_ATOM_SOURCE_IDS: Set[str] = {
    "dasatom",
    "mqt_qmap",
    "baqis_zap",
    "quera_bloqade_kirin",
    "pasqal_pulser",
    "ucla_vast_zac",
    "ucla_vast_enola",
}

_RE_NA_PULSE_PATH = re.compile(
    r"(?:^|/)(?:analog|ahs|pulse|pulser|rydberg|waveform|detuning|rabi|hamiltonian_pulse)(?:[/_.\-]|$)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Alignment dimensions (7 dimensions for Train vs Eval JSD / TVD)
# ---------------------------------------------------------------------------
ALIGNMENT_DIMENSIONS: Tuple[str, ...] = (
    "modality",
    "length_bin",
    "qasm_version",
    "qubit_bin",
    "gate_family",
    "algorithm_family",
    "domain",
)

# Natural and programming language taxonomies
NATURAL_LANG_ORDER: Tuple[str, ...] = ("en", "zh", "bilingual", "none")

PROG_LANG_CANONICAL_MAP: Dict[str, str] = {
    "py": "python",
    "python": "python",
    "cython": "python",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "c": "c",
    "rust": "rust",
    "rs": "rust",
    "lean": "lean4",
    "lean4": "lean4",
    "qsharp": "qsharp",
    "q#": "qsharp",
    "openqasm2": "openqasm2",
    "qasm2": "openqasm2",
    "openqasm3": "openqasm3",
    "qasm3": "openqasm3",
    "latex": "latex",
    "tex": "latex",
    "haskell": "haskell",
    "hs": "haskell",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "yaml": "yaml",
    "yml": "yaml",
    "json": "json",
    "toml": "toml",
    "cmake": "cmake",
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "cuda": "cuda",
    "cu": "cuda",
    "antlr": "antlr_llvm",
    "llvm_ir": "antlr_llvm",
    "llvm": "antlr_llvm",
    "hdf5": "hdf5",
    "makefile": "makefile",
    "ini": "ini",
    "xml": "xml",
    "julia": "julia",
    "dockerfile": "dockerfile",
}

# CSV export manifest (exact 12 flat tables under tables/)
CSV_TABLE_FILENAMES: Tuple[str, ...] = (
    "sources_full.csv",
    "source_x_modality.csv",
    "source_x_license.csv",
    "tier_stage_modality.csv",
    "semantic_slices.csv",
    "length_buckets.csv",
    "qasm_by_source.csv",
    "qasm_gate_inventory.csv",
    "algorithm_families.csv",
    "pipeline_funnel.csv",
    "train_eval_alignment.csv",
    "long_tail_top100.csv",
)

# ---------------------------------------------------------------------------
# Pure helper classifiers
# ---------------------------------------------------------------------------


def assign_length_bucket(token_count: int) -> str:
    """Assign a non-negative token count to one of the 9 canonical context-window bins."""
    t = max(0, int(token_count))
    for label, lo, hi in LENGTH_BUCKETS:
        if hi is None:
            if t >= lo:
                return label
        elif lo <= t < hi:
            return label
    return LENGTH_BUCKETS[-1][0]


def assign_qubit_bucket(num_qubits: int) -> str:
    """Assign a positive QASM qubit count to one of the 7 canonical qubit bins."""
    q = int(num_qubits)
    if q <= 0:
        return "0_or_unknown"
    for label, lo, hi in QUBIT_BUCKETS:
        if hi is None:
            if q >= lo:
                return label
        elif lo <= q <= hi:
            return label
    return QUBIT_BUCKETS[-1][0]


def assign_two_qubit_ratio_bin(ratio: float) -> str:
    """Assign a 2Q gate ratio in [0, 1] to one of 10 decile bins."""
    r = max(0.0, min(1.0, float(ratio)))
    for label, lo, hi in TWO_QUBIT_RATIO_BINS:
        if lo <= r < hi:
            return label
    return TWO_QUBIT_RATIO_BINS[-1][0]


def classify_gate_family(gate_name: str) -> str:
    """Map an OpenQASM gate identifier to one of the 5 canonical quantum gate families."""
    g = (gate_name or "").strip().lower()
    if not g:
        return "CUSTOM_ORACLE"
    for fam in ("NA_NATIVE", "SC_NATIVE", "CLIFFORD_T", "MULTI_QUBIT"):
        if g in GATE_FAMILY_SETS[fam]:
            return fam
    if _RE_MULTI_QUBIT_GATE.match(g):
        return "MULTI_QUBIT"
    return "CUSTOM_ORACLE"


def normalize_algorithm_family(
    *,
    explicit_family: Optional[str] = None,
    source_path: Optional[str] = None,
    source_id: Optional[str] = None,
) -> str:
    """Normalize diverse circuit benchmark names into canonical algorithm family tokens."""
    candidates = []
    if explicit_family:
        candidates.append(str(explicit_family))
    if source_path:
        candidates.append(str(source_path))
    if source_id:
        candidates.append(str(source_id))

    for text in candidates:
        low = text.strip().lower()
        if not low:
            continue
        for fam, pattern in ALGORITHM_FAMILY_RULES:
            if pattern.search(low):
                return fam
    return "other"


def parse_functional_category_code(raw_category: Optional[str]) -> str:
    """Extract canonical F1..F6 code from a catalog string such as 'F3｜中性原子硬件与调度'."""
    if not raw_category:
        return "UNCLASSIFIED"
    m = re.match(r"^\s*(F[1-6])\b", str(raw_category).strip(), re.IGNORECASE)
    if m:
        return m.group(1).upper()
    s = str(raw_category).strip().upper()
    if s in FUNCTIONAL_CATEGORY_LABELS:
        return s
    return "UNCLASSIFIED"


def classify_semantic_slice(
    *,
    source_id: str,
    modality: str,
    domain: str,
    functional_category: str = "UNCLASSIFIED",
    source_path: str = "",
    domain_attr: Optional[str] = None,
) -> str:
    """Assign each record to one of 7 fine-grained semantic slices.

    Critically separates true Neutral-Atom compiler/SDK/IR & pulse code/docs from
    generic OpenQASM benchmark circuits bundled inside F3 repositories (e.g.,
    dasatom, mqt_qmap, baqis_zap, ucla_vast_zac).
    """
    sid = (source_id or "").strip().lower()
    mod = (modality or "").strip().lower()
    dom = (domain or "").strip().lower()
    fc = parse_functional_category_code(functional_category)

    if (
        sid == "general_antiforgetting_eval_suite"
        or (dom and dom not in ("quantum_computing", "quantum", "unknown"))
        or (domain_attr and "非量子" in str(domain_attr))
    ):
        return "general_non_quantum"

    if sid in NEUTRAL_ATOM_SOURCE_IDS or fc == "F3":
        if mod == "circuit_qasm":
            return "na_bundled_circuits"
        if sid == "pasqal_pulser" or (sid == "quera_bloqade_kirin" and _RE_NA_PULSE_PATH.search(source_path or "")):
            return "na_pulse_analog"
        return "na_compiler_sdk_ir"

    if mod == "circuit_qasm":
        return "quantum_circuits_benchmarks"

    if sid == "deepmind_formal_quantum":
        return "quantum_docs_papers_qa"

    if mod == "structured_data":
        if fc == "F1":
            return "quantum_circuits_benchmarks"
        if fc in ("F2", "F4"):
            return "quantum_sdk_compiler"
        return "quantum_docs_papers_qa"

    if mod in ("doc_markdown", "paper_latex", "notebook", "qa_benchmark"):
        return "quantum_docs_papers_qa"

    # mod == "code" (non-NA, non-general, non-formal-quantum)
    return "quantum_sdk_compiler"
