"""V2 Corpus Refinement, Semantic Bucketing & Dual Anti-Leakage Pipeline.

Reads immutable V1 `final/{train_tier1_permissive,train_tier2_research,eval_isolated}/*.jsonl.zst`
strictly read-only and emits refined V2 shards under `<v2-root>/base/` and `<v2-root>/quarantine_v2/`,
enforcing:
- 100% record conservation per source (`v1_in == v2_base_kept + v2_long_context + v2_eval_stress + v2_quarantined`, delta == 0)
- 100% `schemas/record_schema.json` validity on every emitted record (base and quarantine)
- All 12 V1 audit defect remediations (`catalog/v1_40source_audit.md`)
- Semantic bucket tagging (`quality_signals["v2_bucket"]`) & >32K QASM length stratification
- Dual anti-leakage firewall (`qco_scaling/benchmarks/v1/eval_hashes.json` + Feynman OOD + cleaned `eval_isolated/`)

CLI:
    python3 -m pipeline.v2_refiner \
        --v1-root <path_to_v1_workspace_or_final> \
        --v2-root <path_to_v2_root> \
        --qco-eval-hashes <path_to_eval_hashes.json> \
        [--dry-run] [--compression zst|gz|none]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .cleaners import clean_text_hygiene, detect_mojibake, parse_qasm
from .common import (
    AtomicJsonlWriter,
    SCHEMA_VERSION,
    atomic_write_json,
    classify_license_tier,
    compression_extension,
    estimate_tokens,
    find_record_files,
    iter_jsonl,
    normalize_for_hash,
    sha256_text,
    utc_now_iso,
)
from .dedup_decontam import (
    ContaminationIndex,
    is_pure_qasm_text,
    normalize_qasm_for_fingerprint,
    strip_synthetic_header,
)
from .source_adapters import parse_feynman_qc_to_qasm2
from .validate import validate_record_schema

V2_REFINER_VERSION = "2.3.1"

V2_SEMANTIC_BUCKETS: Tuple[str, ...] = (
    "f1_circuits_alg",
    "f1_circuits_routing_qml",
    "f1_hamiltonians_variational",
    "f2_compilers_sdk_code",
    "f3a_neutral_atom_core",
    "f3b_neutral_atom_pulse",
    "f4_verifiers_simulators",
    "f5_docs_papers_formal",
    "long_context_circuits",
)

LONG_CONTEXT_TOKEN_THRESHOLD = 32_000
EVAL_STRESS_TOKEN_THRESHOLD = 64_000
QUALTRAN_CSV_KEEP_LIMIT = 20
MAX_HEADER_LINE_CHARS = 120

# Canonical locked Feynman OOD benchmark stems from qco_scaling Suite B (synced 1:1 with aug_verifier.FEYNMAN_EVAL_STEMS).
FEYNMAN_OOD_EVAL_STEMS: frozenset[str] = frozenset(
    {
        "tof_3",
        "tof_4",
        "tof_5",
        "barenco_tof_3",
        "barenco_tof_4",
        "barenco_tof_5",
        "mod5_4",
        "vbe_adder_3",
        "rc_adder_2",
        "rc_adder_3",
        "rc_adder_4",
        "rc_adder_6",
        "qcla_com_4",
        "qcla_com_7",
        "qcla_mod_4",
        "qcla_mod_7",
        "qcla_adder_10",
        "mod_mult_55",
        "mod_mult_55_core",
        "gf2^2_mult",
        "gf2^3_mult",
        "gf2^4_mult",
        "gf2_2_mult",
        "gf2_3_mult",
        "gf2_4_mult",
        "csla_mux_3",
        "csum_mux_9",
        "grover_4",
        "grover_5",
        "ham_3",
        "ham_7",
        "ham_7_core",
        "ham15-low",
        "hwb4",
        "hwb6",
        "miller_11",
        "decod24_v0",
        "decod24_v2",
        "4gt11_82",
        "4gt13_92",
        "alu_v0_27",
        "one_two_three_v0_98",
        "graycode6",
        "graycode6_ct",
        "mod_red_21",
        "qft_4",
        "adder_8",
    }
)


# ---------------------------------------------------------------------------
# Rule 1: `neura_parse_quantum_v3_1_0` Combinatorial Template Slop Filter
# ---------------------------------------------------------------------------

_RE_NEURA_SLOP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "combinatorial_rubric_kv",
        re.compile(r";\s*dimension\s*=[^;\n]+;\s*metric\s*=", re.IGNORECASE),
    ),
    (
        "combinatorial_caveat_source_kv",
        re.compile(r";\s*(?:caveat|counterpoint)\s*=[^;\n]+;\s*source\s*=", re.IGNORECASE),
    ),
    (
        "dummy_build_research_row_stub",
        re.compile(r"\bdef\s+build_research_row\s*\(", re.IGNORECASE),
    ),
    (
        "source_row_qa_helper_prompt",
        re.compile(r"Write a Python source-row QA helper", re.IGNORECASE),
    ),
    (
        "security_reviewer_rubric",
        re.compile(
            r"(?:audience\s*=\s*security reviewer|(?:for|intended for) a security reviewer during\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "neura_curation_template",
        re.compile(
            r"(?:Write the curation instruction\.|What should the Neura Parse research row assert\?|"
            r"Create one (?:Neura Parse research|source-backed training) item for topic_id\b|"
            r"Use the taxonomy summary ['\"]|to keep the item in-domain\.)",
            re.IGNORECASE,
        ),
    ),
    (
        "combinatorial_term_definition_slop",
        re.compile(
            r"(?:This concept item (?:links .+ to .+\.|explains .+ through source\b)|"
            r"The supported angle is\b|"
            r"supplies source-backed evidence that must be scoped to the topic|"
            r"In this taxonomy the concept is bounded by\b|"
            r"\s::\s[^\n]+\s::\s)",
            re.IGNORECASE,
        ),
    ),
    (
        "combinatorial_corpus_shard_header",
        re.compile(
            r"(?:^#[^\n]+\bcorpus shard for\b|This current-source corpus paragraph anchors\b)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)


def is_neura_parse_slop(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect combinatorial template slop and dummy stubs in `neura_parse_quantum_v3_1_0`."""
    sid = str(record.get("source_id") or "").lower()
    if sid != "neura_parse_quantum_v3_1_0":
        return False, ""
    text = str(record.get("text") or "")
    for reason, pat in _RE_NEURA_SLOP_PATTERNS:
        if pat.search(text):
            return True, f"neura_slop:{reason}"
    return False, ""


# ---------------------------------------------------------------------------
# Rule 2: `dasatom` Random Quantum Volume & `two_local_random` Purge
# ---------------------------------------------------------------------------

_RE_RANDOM_QV_PATH = re.compile(
    r"(?:quantum[_-]?volume|(?:^|/)qv[_-]n?\d+|two[_-]?local[_-]?random)",
    re.IGNORECASE,
)


def is_random_circuit_noise(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Identify random Quantum Volume & `two_local_random` circuit noise (primarily `dasatom`)."""
    sid = str(record.get("source_id") or "").lower()
    modality = str(record.get("modality") or "")
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    if sid == "dasatom" and _RE_RANDOM_QV_PATH.search(sp):
        if "two_local_random" in sp.lower():
            return True, "dasatom_two_local_random"
        return True, "dasatom_quantum_volume"
    if modality == "circuit_qasm" and re.search(r"(?:^|/)quantum[_-]?volume(?:/|_|-|\.)", sp, re.IGNORECASE):
        return True, "random_quantum_volume_circuit"
    return False, ""


# ---------------------------------------------------------------------------
# Rule 3: Syntax-Safe Header Rewriting Across All Languages
# ---------------------------------------------------------------------------

_SLASH_COMMENT_LANGS: frozenset[str] = frozenset(
    {
        "openqasm2",
        "openqasm3",
        "qasm",
        "c",
        "cpp",
        "c++",
        "cc",
        "cxx",
        "h",
        "hpp",
        "rust",
        "rs",
        "cuda",
        "cu",
        "cuh",
        "javascript",
        "js",
        "typescript",
        "ts",
        "qsharp",
        "qs",
        "java",
        "go",
        "scala",
        "swift",
        "kotlin",
        "zig",
    }
)

_SLASH_COMMENT_EXTS: frozenset[str] = frozenset(
    {
        ".qasm",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".rs",
        ".cu",
        ".cuh",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".qs",
    }
)

_JSON_STRUCT_EXTS: frozenset[str] = frozenset({".json", ".jsonl", ".csv", ".tsv"})

_RE_LEADING_BRACKET_HDR = re.compile(r"^(#|//|--|%)\s*(\[[^\n]+\])[ \t]*\n?")
_RE_LEADING_FILE_HDR = re.compile(r"^(#|//|--|%)\s*((?:File|Notebook|Table|Tutorial):\s*[^\n]+)[ \t]*\n?")
_RE_CONFIG_FILES_SEG = re.compile(r"\s*\|\s*config_files\s*=[^\]\n]*", re.IGNORECASE)
_RE_NON_QUANTUM_UTIL_NAME = re.compile(
    r"(?:^|/)(?:animation|anim|plot|plotting|draw|drawer|visualiz|vis_|render|figure|"
    r"logging|logger|cli|args|argparse|io_utils|file_utils|json_utils|formatting|helpers?|utils?)"
    r"[^/]*\.(?:py|sh|js|ts|rs|cpp|c)$",
    re.IGNORECASE,
)
_RE_QUANTUM_LOGIC_CUE = re.compile(
    r"(?:qubit|qreg|creg|openqasm|qasm|quantum|transpil|rydberg|blockade|"
    r"shuttl|bloqade|kirin|pulser|qmap|enola|dasatom|hamiltonian|pauli|"
    r"clifford|hadamard|cnot|toffoli|trotter|entangl|unitary|statevector|"
    r"pyzx|qcec|stim|qiskit|cirq|pennylane|tket|qpanda|qutrunk|circuit)|"
    r"(?<![A-Za-z])(?:aod|cz|cx|rz|rx|ry|ccx|ccz|zx|zac)(?![A-Za-z])",
    re.IGNORECASE,
)


def _shorten_bracket_header(comment_prefix: str, bracket_body: str, max_len: int = MAX_HEADER_LINE_CHARS) -> str:
    """Shorten a `[...]` header line cleanly to `<= max_len` chars, stripping verbose `config_files=`."""
    inner = bracket_body.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1].strip()
    # Always drop verbose config_files=... lists (already preserved in quality_signals.adapter_meta)
    inner = _RE_CONFIG_FILES_SEG.sub("", inner).strip()
    inner = re.sub(r"\s*\|\s*$", "", inner).strip()
    candidate = f"{comment_prefix} [{inner}]"
    if len(candidate) <= max_len:
        return candidate

    # Compact common verbose field names
    compact = (
        inner.replace("architecture=", "arch=")
        .replace("assumptions=", "notes=")
        .replace("hamiltonian:", "ham:")
        .replace("trotter_order:", "order:")
    )
    candidate = f"{comment_prefix} [{compact}]"
    if len(candidate) <= max_len:
        return candidate

    # Keep pipe-separated segments that fit cleanly within max_len
    segs = [s.strip() for s in compact.split("|") if s.strip()]
    kept_segs: List[str] = []
    for seg in segs:
        trial = f"{comment_prefix} [{' | '.join(kept_segs + [seg])}]"
        if len(trial) <= max_len:
            kept_segs.append(seg)
        else:
            break
    if kept_segs:
        return f"{comment_prefix} [{' | '.join(kept_segs)}]"

    # Final hard truncation with ASCII ellipsis and closing bracket
    avail = max(12, max_len - len(comment_prefix) - 6)
    return f"{comment_prefix} [{compact[:avail].rstrip()}...]"


def _is_non_quantum_utility_script(record: Dict[str, Any], body_after_header: str) -> bool:
    """Return True if a code/script record is a pure non-quantum utility (e.g. animation/plot/CLI)."""
    modality = str(record.get("modality") or "")
    if modality != "code":
        return False
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    if _RE_NON_QUANTUM_UTIL_NAME.search(sp):
        # Even if filename looks generic like `utils.py`, keep compiler header if body has rich quantum compiler logic
        hits = len(_RE_QUANTUM_LOGIC_CUE.findall(body_after_header[:4000]))
        if re.search(r"(?:^|/)(?:animation|anim|plot|plotting|draw|render|figure|logging|logger)[^/]*$", sp, re.IGNORECASE):
            return True
        if hits < 3:
            return True
    # Also strip hardware compiler header from any code script with zero quantum cues
    if not _RE_QUANTUM_LOGIC_CUE.search(body_after_header[:8000]):
        return True
    return False


def _header_mode_for_record(record: Dict[str, Any]) -> str:
    """Determine comment header policy: 'strip' | 'slash' | 'percent' | 'dash' | 'hash'."""
    modality = str(record.get("modality") or "")
    lang = str(record.get("language") or "").lower().strip()
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    base_sp = sp.split("#", 1)[0].split("::", 1)[0]
    ext = Path(base_sp).suffix.lower()

    if modality == "structured_data" or lang in ("json", "jsonl", "csv", "tsv") or ext in _JSON_STRUCT_EXTS:
        return "strip"
    if modality == "circuit_qasm" or lang in _SLASH_COMMENT_LANGS or ext in _SLASH_COMMENT_EXTS:
        return "slash"
    if modality == "paper_latex" or lang == "latex" or ext == ".tex":
        return "percent"
    if lang in ("lean", "lean4") or ext == ".lean":
        return "dash"
    return "hash"


def rewrite_header_for_language(record: Dict[str, Any]) -> Tuple[str, bool, Dict[str, Any]]:
    """Apply Rule 3 header hygiene to `record['text']`.

    Returns `(new_text, modified, header_actions_meta)`.
    """
    text = str(record.get("text") or "")
    mode = _header_mode_for_record(record)
    actions: Dict[str, Any] = {}
    prefix_by_mode = {"slash": "//", "percent": "%", "dash": "--", "hash": "#"}

    m_hdr = _RE_LEADING_BRACKET_HDR.match(text)
    if not m_hdr:
        # Handle leading `# File:` / `# Table:` / `# Notebook:` without a preceding `# [...]`
        m_file = _RE_LEADING_FILE_HDR.match(text)
        if m_file and m_file.group(1) == "#":
            rest_after_file = text[m_file.end() :]
            if mode == "strip":
                stripped_rest = rest_after_file.lstrip("\n")
                if stripped_rest.strip():
                    return stripped_rest, True, {"stripped_structured_header": True}
            elif mode in ("slash", "dash", "percent"):
                target_prefix = prefix_by_mode[mode]
                new_text = f"{target_prefix} {m_file.group(2)}\n{rest_after_file}" if rest_after_file else f"{target_prefix} {m_file.group(2)}"
                return new_text, True, {"file_header_rewritten": target_prefix}
        return text, False, actions

    orig_prefix = m_hdr.group(1)
    bracket_body = m_hdr.group(2)
    rest = text[m_hdr.end() :]
    is_compiler_hdr = bracket_body.lower().startswith("[compiler:")

    # Strip hardware compiler headers on non-quantum utility scripts
    if is_compiler_hdr and _is_non_quantum_utility_script(record, rest):
        actions["stripped_compiler_header_non_quantum"] = True
        new_text = rest.lstrip("\n")
        # Also rewrite any exposed `# File:` header on non-hash languages
        if mode in ("slash", "dash", "percent"):
            m_file = _RE_LEADING_FILE_HDR.match(new_text)
            if m_file and m_file.group(1) == "#":
                tp = prefix_by_mode[mode]
                new_text = f"{tp} {m_file.group(2)}\n{new_text[m_file.end():]}"
                actions["file_header_rewritten"] = tp
        return (new_text if new_text.strip() else text), bool(new_text.strip()), actions

    # Strip leading `# [...]` on JSON / structured_data
    if mode == "strip":
        actions["stripped_structured_header"] = True
        rest_clean = rest.lstrip("\n")
        m_file = _RE_LEADING_FILE_HDR.match(rest_clean)
        if m_file and m_file.group(1) == "#":
            after_file = rest_clean[m_file.end() :].lstrip("\n")
            if after_file.strip():
                rest_clean = after_file
        return (rest_clean if rest_clean.strip() else text), bool(rest_clean.strip()), actions

    target_prefix = prefix_by_mode[mode]
    shortened = _shorten_bracket_header(target_prefix, bracket_body, max_len=MAX_HEADER_LINE_CHARS)

    # Also rewrite a following `# File:` line (even after blank lines) on slash/percent/dash languages
    rest_l = rest.lstrip("\n")
    leading_nl = rest[: len(rest) - len(rest_l)]
    m_file = _RE_LEADING_FILE_HDR.match(rest_l)
    if m_file and m_file.group(1) == "#" and target_prefix != "#":
        rest = f"{leading_nl}{target_prefix} {m_file.group(2)}\n{rest_l[m_file.end():]}"
        actions["file_header_rewritten"] = target_prefix

    new_text = f"{shortened}\n{rest}" if rest else shortened
    changed = new_text != text
    if changed:
        if orig_prefix != target_prefix:
            actions["header_prefix_rewritten"] = f"{orig_prefix}->{target_prefix}"
        if len(m_hdr.group(0).strip()) > MAX_HEADER_LINE_CHARS or "config_files=" in bracket_body:
            actions["header_shortened"] = True
    return new_text, changed, actions


# ---------------------------------------------------------------------------
# Rule 4: `eval_isolated` Cleaning, Deduplication & Stress Isolation
# ---------------------------------------------------------------------------

_RE_EVAL_BOILERPLATE = re.compile(
    r"(?:^|/)(?:\.github/|\.gitlab/|readme[^/]*\.md|contributing[^/]*|code_of_conduct[^/]*|"
    r"license[^/]*|pyproject\.toml|setup\.py|setup\.cfg|environment\.ya?ml|"
    r"requirements[^/]*\.txt|dockerfile|makefile|docs\.md|eval\.ya?ml|setup_envs\.sh|"
    r"generate_circuit_images\.py|skill\.md)$",
    re.IGNORECASE,
)


def classify_eval_record(
    record: Dict[str, Any],
    seen_eval_keys: Dict[str, Set[str]],
) -> Tuple[str, str]:
    """Route an `eval_isolated` record to `'eval_isolated'`, `'eval_isolated_stress'`, or `'eval_aux'`.

    Guarantees deterministic deduplication & isolation across all 5 V1 eval shards.
    """
    sid = str(record.get("source_id") or "").lower()
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    sp_low = sp.lower()
    modality = str(record.get("modality") or "")
    est_tokens = int(record.get("est_tokens") or 0)
    text = str(record.get("text") or "")

    # 1. qcircuitbench
    if sid == "qcircuitbench":
        if "qcircuitbench_results/" in sp_low or "/rollout-" in sp_low or "encrypted_content" in text[:4096]:
            return "eval_aux", "qcircuitbench_agent_rollout_results"
        if Path(sp_low.split("#", 1)[0]).name == "skill.md":
            return "eval_aux", "qcircuitbench_duplicate_skill_md"
        if _RE_EVAL_BOILERPLATE.search(sp_low) or sp_low.split("#", 1)[0].endswith((".yaml", ".yml")):
            return "eval_aux", "qcircuitbench_boilerplate"
        if "random_circuits/" in sp_low:
            return "eval_isolated_stress", "qcircuitbench_random_circuits_stress"
        if "ternary_simon" in sp_low and est_tokens > EVAL_STRESS_TOKEN_THRESHOLD:
            return "eval_isolated_stress", "qcircuitbench_ternary_simon_gt64k_stress"
        if modality == "circuit_qasm" and est_tokens > EVAL_STRESS_TOKEN_THRESHOLD:
            return "eval_isolated_stress", "qcircuitbench_giant_qasm_gt64k_stress"

        # Deduplicate pure benchmark tasks within qcircuitbench (canonical QASM fingerprint or exact normalized hash)
        bucket_seen = seen_eval_keys.setdefault("qcircuitbench", set())
        dedup_key: Optional[str] = None
        if modality == "circuit_qasm":
            qfp = normalize_qasm_for_fingerprint(text)
            if qfp:
                dedup_key = f"qasm:{sha256_text(qfp)}"
        if dedup_key is None:
            dedup_key = f"text:{sha256_text(normalize_for_hash(strip_synthetic_header(text)))}"
        if dedup_key in bucket_seen:
            return "eval_aux", "qcircuitbench_duplicate_task"
        bucket_seen.add(dedup_key)
        return "eval_isolated", "qcircuitbench_clean_task"

    # 2. qiskit_humaneval
    if sid == "qiskit_humaneval":
        if "hf_qiskit_humaneval" in sp_low and ".parquet" in sp_low and modality == "qa_benchmark":
            bucket_seen = seen_eval_keys.setdefault("qiskit_humaneval", set())
            k = sha256_text(normalize_for_hash(text))
            if k in bucket_seen:
                return "eval_aux", "qiskit_humaneval_duplicate_task"
            bucket_seen.add(k)
            return "eval_isolated", "qiskit_humaneval_canonical_parquet"
        if "qiskit-human-eval/dataset" in sp_low or sp_low.endswith(".json"):
            return "eval_aux", "qiskit_humaneval_duplicate_json"
        return "eval_aux", "qiskit_humaneval_repo_script_or_bp"

    # 3. quantum_api_drift
    if sid == "quantum_api_drift":
        if "hf_quantum_api_drift/data/" in sp_low and ".jsonl" in sp_low and modality == "qa_benchmark":
            bucket_seen = seen_eval_keys.setdefault("quantum_api_drift", set())
            k = sha256_text(normalize_for_hash(text))
            if k in bucket_seen:
                return "eval_aux", "quantum_api_drift_duplicate_task"
            bucket_seen.add(k)
            return "eval_isolated", "quantum_api_drift_canonical_jsonl"
        if "quantum-api-drift/data/" in sp_low or sp_low.endswith(".json"):
            return "eval_aux", "quantum_api_drift_duplicate_json"
        return "eval_aux", "quantum_api_drift_harness_or_doc"

    # 4. quanbench_plus
    if sid == "quanbench_plus":
        if ("/prompts/" in sp_low or sp_low.startswith("prompts/") or "/canonical_results/" in sp_low or sp_low.startswith("canonical_results/")) and modality == "qa_benchmark":
            return "eval_isolated", "quanbench_plus_canonical_task"
        return "eval_aux", "quanbench_plus_harness_or_bp"

    # 5. general_antiforgetting_eval_suite
    if sid == "general_antiforgetting_eval_suite":
        if modality != "qa_benchmark" or _RE_EVAL_BOILERPLATE.search(sp_low):
            return "eval_aux", "general_antiforgetting_harness_or_doc"
        if "humaneval_plus/data/" in sp_low or ("humaneval_plus" in sp_low and ".parquet" in sp_low):
            return "eval_aux", "general_antiforgetting_humaneval_plus_dup_parquet"
        if "[TRUNCATED:" in text:
            return "eval_aux", "general_antiforgetting_truncated_item"
        if any(
            prefix in sp_low
            for prefix in ("mmlu_pro/data/", "livecodebench/", "ifeval/", "humaneval_plus/test.jsonl")
        ):
            return "eval_isolated", "general_antiforgetting_clean_task"
        return "eval_aux", "general_antiforgetting_other_aux"

    # Fallback for any future eval shard
    if _RE_EVAL_BOILERPLATE.search(sp_low):
        return "eval_aux", "eval_boilerplate"
    return "eval_isolated", "eval_clean_passthrough"


# ---------------------------------------------------------------------------
# Rule 5: `feynman_circuits` Cross-Format Deduplication & `.qc` -> OpenQASM 2.0
# ---------------------------------------------------------------------------

_RE_FENCED_QASM = re.compile(r"```(?:qasm|openqasm2?|openqasm)?\s*\n([\s\S]*?)```", re.IGNORECASE)
_RE_FENCED_QC = re.compile(r"```qc\s*\n([\s\S]*?)```", re.IGNORECASE)


def feynman_stem(source_path: str) -> str:
    """Return canonical benchmark stem for a Feynman `.qasm` or `.qc` path."""
    clean_p = source_path.split("#", 1)[0].split("::", 1)[0]
    return Path(clean_p).stem


def convert_feynman_qc_record_to_qasm2(record: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    """Convert a Feynman `.qc` (possibly Markdown-fenced) record into pure OpenQASM 2.0 text."""
    text = str(record.get("text") or "")
    meta: Dict[str, Any] = {
        "converted_from_qc": True,
        "qc_source_path": str((record.get("lineage") or {}).get("source_path") or ""),
    }
    am = (record.get("quality_signals") or {}).get("adapter_meta")
    if isinstance(am, dict):
        meta["qc_adapter_meta"] = copy.deepcopy(am)

    # 1. Prefer embedded ```qasm ... ``` block emitted by V1 adapt_feynman
    for m in _RE_FENCED_QASM.finditer(text):
        block = m.group(1).strip()
        if "OPENQASM" in block:
            return block, meta

    # 2. Fall back to parsing embedded ```qc ... ``` or raw `.qc` text
    m_qc = _RE_FENCED_QC.search(text)
    raw_qc = m_qc.group(1) if m_qc else strip_synthetic_header(text)
    qasm2, qc_meta, err = parse_feynman_qc_to_qasm2(raw_qc)
    if qasm2 and not err:
        meta["parsed_qc_meta"] = qc_meta
        return qasm2.strip(), meta

    # 3. Last resort: extract starting at OPENQASM header if unwrapped
    idx = text.find("OPENQASM")
    if idx != -1:
        body = text[idx:]
        fence = body.find("```")
        if fence != -1:
            body = body[:fence]
        body = body.strip()
        if body:
            return body, meta
    return None, meta


# ---------------------------------------------------------------------------
# Rule 6: `originq_qpanda2_qpanda3` ThirdParty, UCI CSV, Mojibake & Secret Purge
# ---------------------------------------------------------------------------

_RE_ORIGINQ_THIRDPARTY = re.compile(r"(?:^|/)third[_-]?party(?:/|$)", re.IGNORECASE)
_RE_ORIGINQ_UCI_CSV = re.compile(r"(?:^|/)(?:iris|traing\d*|uci[^/]*)\.csv(?:#|$)", re.IGNORECASE)
_RE_ORIGINQ_RAW_API_TOKEN = re.compile(
    r"(?i)\b(?:apitoken|api_token|api_key)\s*[:=]\s*['\"][0-9a-fA-F]{32,}['\"]"
)


def check_originq_defect(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect Rule 6 defects in `originq_qpanda2_qpanda3`."""
    sid = str(record.get("source_id") or "").lower()
    if sid != "originq_qpanda2_qpanda3":
        return False, ""
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    qs = record.get("quality_signals") or {}
    text = str(record.get("text") or "")

    if _RE_ORIGINQ_THIRDPARTY.search(sp):
        return True, "originq_vendored_thirdparty"
    if _RE_ORIGINQ_UCI_CSV.search(sp) or (
        str(record.get("modality") or "") == "structured_data" and ".csv" in sp.lower()
    ):
        return True, "originq_uci_csv_noise"
    if (
        bool(qs.get("has_secret_match"))
        or bool(qs.get("scrubbed_secrets"))
        or "[REDACTED_" in text
        or _RE_ORIGINQ_RAW_API_TOKEN.search(text)
    ):
        return True, "originq_scrubbed_secret_match"

    # GBK-mojibake check: replacement characters `\ufffd` or flagged mojibake/score
    moj_flag, moj_score = detect_mojibake(text)
    if (
        bool(qs.get("has_mojibake"))
        or moj_flag
        or float(qs.get("mojibake_score") or 0.0) > 0.0
        or moj_score > 0.0
        or "\ufffd" in text
    ):
        return True, "originq_gbk_mojibake"
    return False, ""


# ---------------------------------------------------------------------------
# Rule 7: `qiskit_transpiler_migration_docs` Dedup & MDX/JSX Stripping
# ---------------------------------------------------------------------------

_RE_QISKIT_VERSIONED_API = re.compile(r"(?:^|/)docs/api/qiskit/\d+\.\d+(?:/|$)", re.IGNORECASE)
_RE_QISKIT_RELEASE_NOTES_0X_PATH = re.compile(
    r"(?:^|/)docs/api/qiskit/release-notes/0\.\d+(?:\.mdx?|\.rst)?(?:#|$)",
    re.IGNORECASE,
)
_RE_QISKIT_RELEASE_NOTES_1X_PATH = re.compile(
    r"(?:^|/)docs/api/qiskit/release-notes/1\.\d+(?:\.mdx?|\.rst)?(?:#|$)",
    re.IGNORECASE,
)
_RE_QISKIT_ALLOWED_DOCS = re.compile(r"(?:^|/)docs/(?:api/qiskit/|guides/|qiskit/)", re.IGNORECASE)
_RE_FENCED_CODE_SPLIT = re.compile(r"(```[\s\S]*?```)")
_RE_MDX_IMPORT_EXPORT = re.compile(r"(?m)^[ \t]*(?:import\s+.+?\s+from\s+['\"][^'\"]+['\"];?|export\s+(?:default|const)\s+[^\n]+)[ \t]*\n?")
_RE_MDX_SPAN_ANCHOR = re.compile(r"<span\b[^>]*/>\s*|<span\b[^>]*>\s*</span>\s*", re.IGNORECASE)
_RE_MDX_DECL_OPEN = re.compile(r"<(Class|Function|Method|Attribute)\b([^>]*)>", re.IGNORECASE)
_RE_MDX_DECL_CLOSE = re.compile(r"</(?:Class|Function|Method|Attribute)\s*>", re.IGNORECASE)
_RE_MDX_ADMONITION_OPEN = re.compile(r"<Admonition\b([^>]*)>", re.IGNORECASE)
_RE_MDX_ADMONITION_CLOSE = re.compile(r"</Admonition\s*>", re.IGNORECASE)
_RE_MDX_SELF_CLOSING_COMP = re.compile(
    r"<(?:CodeAssistantAdmonition|Figure|Image|Img|Br|Hr|TabItem|Tabs|Grid|Card|CardGroup|Badge|Icon|LegacyRelease|Callout)\b[^>]*/\s*>",
    re.IGNORECASE,
)
_RE_MDX_WRAPPER_TAG = re.compile(
    r"</?(?:Tabs|TabItem|Grid|Card|CardGroup|Details|Summary|DefinitionTooltip|LegacyRelease|Callout|Accordion|AccordionItem|CodeBlock|Figure|div|section)\b[^>]*>",
    re.IGNORECASE,
)
_RE_ATTR_ID = re.compile(r'\bid\s*=\s*["\']([^"\']+)["\']')
_RE_ATTR_SIG = re.compile(r'\bsignature\s*=\s*["\']([^"\']+)["\']')
_RE_ATTR_TITLE = re.compile(r'\btitle\s*=\s*["\']([^"\']+)["\']')
_RE_ATTR_TYPE = re.compile(r'\btype\s*=\s*["\']([^"\']+)["\']')


def is_qiskit_versioned_api_dup(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Filter out versioned `docs/api/qiskit/2.0..2.5/` duplicates & legacy 1.x release notes."""
    sid = str(record.get("source_id") or "").lower()
    if sid != "qiskit_transpiler_migration_docs":
        return False, ""
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    if _RE_QISKIT_VERSIONED_API.search(sp):
        return True, "qiskit_versioned_api_duplicate"
    if _RE_QISKIT_RELEASE_NOTES_1X_PATH.search(sp):
        return True, "qiskit_legacy_1x_release_note"
    if not _RE_QISKIT_ALLOWED_DOCS.search(sp):
        return True, "qiskit_non_core_doc_path"
    return False, ""


def _strip_mdx_segment(seg: str) -> str:
    """Strip MDX/JSX components from a non-code Markdown segment into clean Markdown."""
    out = _RE_MDX_IMPORT_EXPORT.sub("", seg)
    out = _RE_MDX_SPAN_ANCHOR.sub("", out)

    def _repl_decl(m: re.Match[str]) -> str:
        kind = m.group(1).capitalize()
        attrs = m.group(2)
        m_id = _RE_ATTR_ID.search(attrs)
        m_sig = _RE_ATTR_SIG.search(attrs)
        level = "##" if kind in ("Class", "Function") else "###"
        pieces: List[str] = []
        if m_id:
            pieces.append(f"{level} {kind} `{m_id.group(1)}`")
        if m_sig:
            pieces.append(f"`{m_sig.group(1)}`")
        return ("\n\n".join(pieces) + "\n") if pieces else ""

    out = _RE_MDX_DECL_OPEN.sub(_repl_decl, out)
    out = _RE_MDX_DECL_CLOSE.sub("", out)

    def _repl_admon(m: re.Match[str]) -> str:
        attrs = m.group(1)
        m_title = _RE_ATTR_TITLE.search(attrs)
        m_type = _RE_ATTR_TYPE.search(attrs)
        label = m_title.group(1) if m_title else (m_type.group(1).capitalize() if m_type else "Note")
        return f"\n> **{label}:** "

    out = _RE_MDX_ADMONITION_OPEN.sub(_repl_admon, out)
    out = _RE_MDX_ADMONITION_CLOSE.sub("\n", out)
    out = _RE_MDX_SELF_CLOSING_COMP.sub("", out)
    out = _RE_MDX_WRAPPER_TAG.sub("", out)
    out = re.sub(r"<br\s*/?>", "\n", out, flags=re.IGNORECASE)
    return out


def strip_mdx_jsx_tags(text: str) -> Tuple[str, bool]:
    """Convert raw MDX/JSX `<Class>`, `<Function>`, `<Admonition>`, `<span .../>` tags to clean Markdown."""
    parts = _RE_FENCED_CODE_SPLIT.split(text)
    changed = False
    rebuilt: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside fenced code block — preserve verbatim
            rebuilt.append(part)
        else:
            cleaned = _strip_mdx_segment(part)
            if cleaned != part:
                changed = True
            rebuilt.append(cleaned)
    out = "".join(rebuilt)
    if changed:
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, changed


# ---------------------------------------------------------------------------
# Rule 8: `ucla_vast_zac` Giant / Truncated JSON Dumps & Runtime Timing Logs
# ---------------------------------------------------------------------------

_ZAC_TIMING_KEYS: frozenset[str] = frozenset(
    {
        "scheduling",
        "initial placement",
        "intermediate placement",
        "routing",
        "total",
        "placement",
        "compilation",
        "compile_time",
        "runtime",
        "elapsed",
        "reuse",
        "post_processing",
    }
)
_RE_ZAC_NUMERIC_VAL = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_RE_ZAC_NON_TIMING_GUARD = re.compile(
    r"\b(?:hardware_spec|storage_zones|entanglement_zones|operation_duration|"
    r"operation_fidelity|instructions|cir_fidelity|qasm_list|zac_setting)\b",
    re.IGNORECASE,
)


def is_zac_transpiled_dump(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Identify giant/truncated `*_transpiled_code.json` routing dumps in `ucla_vast_zac`."""
    sid = str(record.get("source_id") or "").lower()
    if sid != "ucla_vast_zac":
        return False, ""
    sp = str((record.get("lineage") or {}).get("source_path") or "").lower()
    text = str(record.get("text") or "")
    if sp.endswith("_transpiled_code.json") or "_transpiled_code.json" in sp:
        return True, "zac_transpiled_code_json_dump"
    if "[TRUNCATED:" in text:
        return True, "zac_hard_truncated_json"
    return False, ""


def is_zac_runtime_timing_log(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Identify `ucla_vast_zac` compiler runtime timing logs (0 FP on code/configs/fidelity).

    Targets `ZAC/result/zac/.../time/*_time.json` and flattened/JSON timing summaries containing
    only numeric runtime keys such as `scheduling`, `initial placement`, `routing`, and `total`.
    """
    sid = str(record.get("source_id") or "").lower()
    if sid != "ucla_vast_zac":
        return False, ""
    modality = str(record.get("modality") or "")
    if modality != "structured_data":
        return False, ""
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    base_sp = sp.split("#", 1)[0].split("::", 1)[0].lower()
    text = str(record.get("text") or "")
    body = strip_synthetic_header(text).strip()

    # Never quarantine ZAC hardware specs, experiment configs, compiled instruction dumps, or fidelity summaries
    if _RE_ZAC_NON_TIMING_GUARD.search(body):
        return False, ""

    # 1. Exact path match for ZAC timing output directory / `*_time.json`
    if "/time/" in base_sp or base_sp.endswith("_time.json"):
        return True, "zac_runtime_timing_log"

    # 2. Content match: raw JSON dict whose keys are strictly timing keys with numeric values
    if body.startswith("{") and body.endswith("}"):
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = None
        if isinstance(parsed, dict) and parsed:
            keys_low = {str(k).strip().lower() for k in parsed.keys()}
            vals_num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in parsed.values())
            if vals_num and keys_low.issubset(_ZAC_TIMING_KEYS) and (
                "scheduling" in keys_low or "initial placement" in keys_low
            ) and "total" in keys_low:
                return True, "zac_runtime_timing_log"

    # 3. Content match: V1-flattened `key: float` lines containing only timing metrics
    non_empty = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if 2 <= len(non_empty) <= 12:
        parsed_keys: Set[str] = set()
        all_numeric_timing = True
        for ln in non_empty:
            if ":" not in ln:
                all_numeric_timing = False
                break
            k_part, v_part = ln.split(":", 1)
            k_low = k_part.strip().lower()
            v_str = v_part.strip()
            if k_low not in _ZAC_TIMING_KEYS or not _RE_ZAC_NUMERIC_VAL.match(v_str):
                all_numeric_timing = False
                break
            parsed_keys.add(k_low)
        if (
            all_numeric_timing
            and ("scheduling" in parsed_keys or "initial placement" in parsed_keys)
            and "total" in parsed_keys
        ):
            return True, "zac_runtime_timing_log"

    return False, ""


# ---------------------------------------------------------------------------
# Rule 9: Strict Legacy Qiskit 0.x Leak Filter & Textbook Stale Output Strip
# ---------------------------------------------------------------------------

_RE_NB_OUTPUT_BLOCK = re.compile(r"```text\n# Output\n([\s\S]*?)```")
_RE_STALE_NB_OUTPUT_LINE = re.compile(
    r"(?:warn_package\s*\(\s*['\"](?:aqua|ignis|aer)['\"]|"
    r"DeprecationWarning:.*qiskit\.(?:aqua|ignis|providers\.aer|extensions)|"
    r"<IPython\.core\.display\.(?:HTML|Javascript|Latex|Image)\s+object>|"
    r"<Figure\s+size\s+\d+x\d+[^>]*>|"
    r"<matplotlib\.[^\n>]+>)",
    re.IGNORECASE,
)


def strip_textbook_stale_outputs(text: str) -> Tuple[str, bool]:
    """Strip stale `warn_package('aqua', ...)` & `<IPython.core.display.HTML object>` output blocks."""
    changed = False

    def _clean_output_block(m: re.Match[str]) -> str:
        nonlocal changed
        inner = m.group(1)
        if not _RE_STALE_NB_OUTPUT_LINE.search(inner):
            return m.group(0)
        kept_lines: List[str] = []
        skip_warn_continuation = False
        for ln in inner.splitlines():
            if _RE_STALE_NB_OUTPUT_LINE.search(ln):
                changed = True
                # Also drop immediate traceback/warning explanation lines tied to warn_package('aqua')
                if "warn_package" in ln or "DeprecationWarning" in ln:
                    skip_warn_continuation = True
                continue
            if skip_warn_continuation:
                if re.search(
                    r"(?:qiskit[.-]aqua|package is deprecated|has been moved|migrating|see https://qisk\.it)",
                    ln,
                    re.IGNORECASE,
                ):
                    changed = True
                    continue
                skip_warn_continuation = False
            kept_lines.append(ln)
        cleaned_inner = "\n".join(kept_lines).strip()
        if not cleaned_inner:
            changed = True
            return ""
        return f"```text\n# Output\n{cleaned_inner}\n```"

    out = _RE_NB_OUTPUT_BLOCK.sub(_clean_output_block, text)
    # Also strip any un-fenced bare stale IPython/warn_package lines
    if _RE_STALE_NB_OUTPUT_LINE.search(out):
        out_lines: List[str] = []
        for ln in out.splitlines():
            if _RE_STALE_NB_OUTPUT_LINE.search(ln):
                changed = True
                continue
            out_lines.append(ln)
        out = "\n".join(out_lines)

    if changed:
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, changed


_STRICT_QISKIT_0X_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("qasm_simulator", re.compile(r"\bqasm_simulator\b")),
    ("statevector_simulator", re.compile(r"\bstatevector_simulator\b")),
    ("unitary_simulator", re.compile(r"\bunitary_simulator\b")),
    ("qiskit.extensions", re.compile(r"\bqiskit\.extensions\b")),
    ("qiskit.Aer", re.compile(r"\bqiskit\.Aer\b|\bfrom\s+qiskit\s+import\b[^\n]*\bAer\b")),
    ("Aer.get_backend", re.compile(r"\bAer\.get_backend\s*\(")),
    ("BasicAer", re.compile(r"\bBasicAer\b")),
    ("IBMQ", re.compile(r"\bIBMQ\b")),
    ("qiskit.aqua", re.compile(r"\bqiskit\.aqua\b")),
    ("qiskit.ignis", re.compile(r"\bqiskit\.ignis\b")),
    ("qiskit.providers.aer", re.compile(r"\bqiskit\.providers\.aer\b")),
    ("snapshot_statevector", re.compile(r"\bsnapshot_statevector\b")),
)
_RE_EXECUTE_CALL = re.compile(r"(?<![.\w])(?:qiskit\.)?execute\s*\(")
_RE_QISKIT_EXECUTE_CTX = re.compile(
    r"\b(?:QuantumCircuit|from\s+qiskit\b|import\s+qiskit\b|qiskit\.execute|"
    r"AerSimulator|get_backend|shots\s*=)",
)
_RE_QISKIT_0X_RN_HEADING = re.compile(
    r"(?m)^#{1,4}\s*(?:Qiskit(?:\s+SDK)?\s+0\.\d+\s+release\s+notes|"
    r"(?:Qiskit\s+)?Terra\s+0\.\d+(?:\.\d+)?|"
    r"Ignis\s+0\.\d+(?:\.\d+)?|"
    r"Aqua\s+0\.\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_RE_QISKIT_ASSEMBLE_LEGACY = re.compile(
    r"(?:\[`assemble\(\)`\]\(/docs/api/qiskit/0\.|"
    r"\bqiskit(?:\.compiler)?\.assemble\s*\(|"
    r"\bfrom\s+qiskit(?:\.compiler)?\s+import\b[^\n]*\bassemble\b)",
    re.IGNORECASE,
)
_RE_QISKIT_ASSEMBLE_CALL = re.compile(
    r"(?<![.\w])assemble\s*\(\s*(?:qc|circ|circuit|circuits|transpiled)\b"
)
_RE_QISKIT_2X_LEADING_HDR = re.compile(r"^#\s*\[sdk:\s*qiskit==2\.x[^\]]*\][ \t]*\n?", re.IGNORECASE)


def is_explicit_migration_guide(record: Dict[str, Any]) -> bool:
    """Return True if the record is explicitly tagged as a Qiskit migration guide."""
    qs = record.get("quality_signals") or {}
    am = qs.get("adapter_meta") or {}
    if am.get("is_migration_guide") is True:
        return True
    head = "\n".join(str(record.get("text") or "").splitlines()[:3])
    if "migration_guide: true" in head.lower():
        return True
    return False


def is_qiskit_0x_release_note(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Identify legacy Qiskit 0.x / Terra 0.xx release notes (must NEVER be tagged `qiskit==2.x`)."""
    sid = str(record.get("source_id") or "").lower()
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    modality = str(record.get("modality") or "")
    text = str(record.get("text") or "")

    # Path-level catch: `docs/api/qiskit/release-notes/0.*.mdx` can NEVER be kept even if mis-tagged
    if _RE_QISKIT_RELEASE_NOTES_0X_PATH.search(sp):
        return True, "qiskit_0x_release_note_path"

    if sid == "qiskit_transpiler_migration_docs" and not is_explicit_migration_guide(record):
        if _RE_QISKIT_0X_RN_HEADING.search(text):
            return True, "qiskit_0x_terra_release_note"
        if _RE_QISKIT_ASSEMBLE_LEGACY.search(text):
            return True, "qiskit_0x_deprecated_assemble_doc"
    elif modality == "doc_markdown" and not is_explicit_migration_guide(record):
        # Catch stray Qiskit 0.x release notes in other doc sources
        if re.search(r"(?m)^#{1,3}\s*Qiskit(?:\s+SDK)?\s+0\.\d+\s+release\s+notes\b", text, re.IGNORECASE):
            return True, "qiskit_0x_release_note_doc"
    return False, ""


def strip_erroneous_qiskit_2x_tag(record: Dict[str, Any]) -> Dict[str, Any]:
    """Strip erroneous `# [sdk: qiskit==2.x]` header/metadata from a quarantined legacy 0.x/1.x record."""
    out = copy.deepcopy(record)
    text = str(out.get("text") or "")
    new_text = _RE_QISKIT_2X_LEADING_HDR.sub("", text, count=1).lstrip("\n")
    if new_text != text and new_text.strip():
        out = _refresh_record_after_text_edit(out, new_text)
    qs = dict(out.get("quality_signals") or {})
    am = qs.get("adapter_meta")
    if isinstance(am, dict) and str(am.get("sdk_version") or "").lower() == "qiskit==2.x":
        am_copy = dict(am)
        am_copy["sdk_version"] = "qiskit_legacy_quarantined"
        qs["adapter_meta"] = am_copy
        out["quality_signals"] = qs
    return out


def detect_strict_qiskit_0x_leak(record: Dict[str, Any]) -> List[str]:
    """Detect strict legacy Qiskit 0.x API & release-note leaks on training records (zero-FP)."""
    hits: List[str] = []
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    if _RE_QISKIT_RELEASE_NOTES_0X_PATH.search(sp):
        hits.append("qiskit_0x_release_note_path")
        return hits

    if is_explicit_migration_guide(record):
        return []
    text = str(record.get("text") or "")
    sid = str(record.get("source_id") or "").lower()
    modality = str(record.get("modality") or "")

    for name, pat in _STRICT_QISKIT_0X_PATTERNS:
        if pat.search(text):
            hits.append(name)
    if _RE_EXECUTE_CALL.search(text) and _RE_QISKIT_EXECUTE_CTX.search(text):
        # Verify `execute(` is called on a circuit/qiskit pattern rather than SQL/subprocess
        if re.search(r"(?:from\s+qiskit\b[^\n]*\bexecute\b|qiskit\.execute\s*\(|\bexecute\s*\(\s*(?:qc|circ|circuit|circuits)\b)", text):
            hits.append("execute_quantum_circuit")
        elif "QuantumCircuit" in text and re.search(r"\bexecute\s*\([^)]*(?:backend|shots|simulator)", text):
            hits.append("execute_quantum_circuit")
    if _RE_QISKIT_ASSEMBLE_LEGACY.search(text) or (
        _RE_QISKIT_ASSEMBLE_CALL.search(text) and _RE_QISKIT_EXECUTE_CTX.search(text)
    ):
        hits.append("qiskit_deprecated_assemble")
    if (sid == "qiskit_transpiler_migration_docs" or modality == "doc_markdown") and _RE_QISKIT_0X_RN_HEADING.search(text):
        hits.append("qiskit_0x_terra_release_note")
    return hits


# ---------------------------------------------------------------------------
# Rule 10: Repo Boilerplate, Reno YAML Flood, Cirq HTML & QuTrunk RST Stubs
# ---------------------------------------------------------------------------

_BOILERPLATE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "cmakelists.txt",
        "setup.py",
        "setup.cfg",
        "pyproject.toml",
        "cargo.toml",
        "cargo.lock",
        "noxfile.py",
        "conanfile.py",
        "conanfile.txt",
        "conf.py",
        "makefile",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        ".mypy.ini",
        "mypy.ini",
        "pytest.ini",
        "tox.ini",
        "ruff.toml",
        "environment.yml",
        "environment.yaml",
        ".travis.yml",
        "codecov.yml",
        ".codecov.yaml",
        ".codecov.yml",
        "azure-pipelines.yml",
        ".readthedocs.yml",
        ".readthedocs.yaml",
        ".yamllint.yaml",
        ".yamllint.yml",
        ".markdownlint.yaml",
        ".markdownlint.yml",
        ".gitlab-ci.yml",
        "release.md",
        "release_notes.md",
        "support.md",
        "governance.md",
        "security.md",
        "authors",
        "authors.md",
        "authors.txt",
        "contributors",
        "contributors.md",
        "license",
        "license.md",
        "license.txt",
        "copying",
        "notice",
        "doxygenlayout.xml",
    }
)

_BOILERPLATE_PREFIXES: Tuple[str, ...] = (
    ".pre-commit",
    "contributing",
    "changelog",
    "code_of_conduct",
    "issue_template",
    "pull_request_template",
)

_BOILERPLATE_DIR_PARTS: frozenset[str] = frozenset(
    {
        ".github",
        ".gitlab",
        ".circleci",
        ".agents",
        ".vscode",
        "doxygen-custom",
        "mathjax",
    }
)

_WEB_ASSET_EXTS: frozenset[str] = frozenset({".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"})

_RE_RENO_YAML = re.compile(
    r"(?:^|/)(?:(?:ast_|spec_)?releasenotes/notes|release_notes)/[^/]+\.ya?ml$",
    re.IGNORECASE,
)
_RE_RAW_HTML_TAGS = re.compile(
    r"<(?:div|table|tr|td|th|thead|tbody|img|p\s+align|details|iframe|html|body|style|script)\b",
    re.IGNORECASE,
)
_RE_RST_STUB_DIRECTIVE = re.compile(
    r"(?:\.\.\s+(?:automodule|autoclass|autofunction|toctree)::|^Submodules\s*\n-{3,}|^Module contents\s*\n-{3,})",
    re.MULTILINE,
)


def is_repo_boilerplate_or_reno(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Identify Rule 10 repo boilerplate, Reno YAML flood, stub `__init__.py`, Cirq HTML & QuTrunk RST stubs."""
    sid = str(record.get("source_id") or "").lower()
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    base_sp = sp.split("#", 1)[0].split("::", 1)[0]
    p = Path(base_sp)
    fname_low = p.name.lower()
    ext_low = p.suffix.lower()
    parts_low = [part.lower() for part in p.parts]
    modality = str(record.get("modality") or "")
    text = str(record.get("text") or "")

    # 1. Reno YAML release notes flood
    if _RE_RENO_YAML.search(base_sp) or (
        "releasenotes" in parts_low and ext_low in (".yaml", ".yml")
    ):
        return True, "reno_releasenotes_yaml"

    # 2. CI / hidden / asset directories
    for dpart in parts_low[:-1]:
        if dpart in _BOILERPLATE_DIR_PARTS:
            return True, f"boilerplate_dir:{dpart}"

    # 3. Exact build/config/meta basenames & prefixes
    if fname_low in _BOILERPLATE_EXACT_NAMES:
        return True, f"boilerplate_file:{fname_low}"
    for pref in _BOILERPLATE_PREFIXES:
        if fname_low.startswith(pref):
            return True, f"boilerplate_prefix:{pref}"

    # 4. Web JS/TS assets
    if ext_low in _WEB_ASSET_EXTS:
        return True, f"web_asset:{ext_low}"

    # 5. Stub __init__.py (<150 chars body after stripping synthetic headers)
    if fname_low == "__init__.py":
        stripped = strip_synthetic_header(text).strip()
        if len(stripped) < 150:
            return True, "stub_init_py"
        # Also catch copyright-header-only __init__.py with <60 chars of actual code
        code_lines = [
            ln.strip()
            for ln in stripped.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if len("\n".join(code_lines)) < 60:
            return True, "stub_init_py"

    # 6. Raw HTML docs in google_cirq_recirq (and raw .html files)
    if sid == "google_cirq_recirq":
        if ext_low in (".html", ".htm"):
            return True, "cirq_raw_html_file"
        if modality == "doc_markdown" and len(_RE_RAW_HTML_TAGS.findall(text)) >= 2:
            return True, "cirq_raw_html_doc"
    elif ext_low in (".html", ".htm") and len(strip_synthetic_header(text).strip()) < 400:
        return True, "tiny_html_boilerplate"

    # 7. Auto-generated RST stub files in qudoor_qutrunk
    if sid == "qudoor_qutrunk" and ext_low == ".rst":
        if _RE_RST_STUB_DIRECTIVE.search(text) or len(strip_synthetic_header(text).strip()) < 400:
            return True, "qutrunk_rst_stub"

    return False, ""


# ---------------------------------------------------------------------------
# Rule 10B: Short Config / Build / Version / Doc Stub Filter (Zero-FP on QASM/Lean4)
# ---------------------------------------------------------------------------

_SHORT_CONFIG_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "rustfmt.toml",
        "rust-toolchain.toml",
        "clippy.toml",
        ".cmake-format.yaml",
        ".cmake-format.yml",
        "mkdocs_theme.yml",
        "mkdocs_theme.yaml",
        "sitemap.xml",
        "constraints.txt",
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-doc.txt",
        "requirements-docs.txt",
        "requirements-test.txt",
        "antlr_versions.txt",
        "agents.md",
        "todo.md",
        "todo.markdown",
    }
)
_RE_MYST_INCLUDE_OR_TOC = re.compile(
    r"```\{(?:include|toctree|eval-rst)\}[\s\S]*?```",
    re.IGNORECASE,
)
_RE_STUB_DOC_DIRECTIVE_CUE = re.compile(
    r"(?:```\{(?:include|toctree|eval-rst)\}|"
    r"^[ \t]*\.\.\s+(?:automodule|autoclass|autofunction|automethod|autoattribute|"
    r"autosummary|currentmodule|module|toctree|include|literalinclude|release-notes|"
    r"bibliography|nbgallery|doxygenstruct|doxygengroup|doxygenenum|doxygenfunction|"
    r"doxygenunion|doxygentypedef)::)|"
    r"<CardGroup\b|@prev_tutorial\{|@next_tutorial\{|\[TOC\]",
    re.IGNORECASE | re.MULTILINE,
)
_RE_PLACEHOLDER_DOC_PHRASE = re.compile(
    r"(?:this page is (?:a )?work in progress|this page is under construction|"
    r"\bto be continue\b|have since been retired)",
    re.IGNORECASE,
)
_RE_JINJA_TAG = re.compile(r"\{\{[^}]+\}\}|\{%[^%]+%\}")


def _strip_doc_directives_for_stub_check(text: str) -> str:
    """Remove Sphinx/MyST/Doxygen directives, options, comments, headings, and empty MDX wrappers."""
    out = _RE_MYST_INCLUDE_OR_TOC.sub("", text)
    out = re.sub(r"</?CardGroup\b[^>]*>", "", out, flags=re.IGNORECASE)
    out = re.sub(r"<!--[\s\S]*?-->", "", out)
    out = re.sub(r"(?m)^[ \t]*@(?:prev_tutorial|next_tutorial|tableofcontents)\b[^\n]*$", "", out)
    out = re.sub(r"(?m)^[ \t]*\[TOC\][ \t]*$", "", out)
    # Remove Sphinx directives and indented option/body blocks for pure-index directives
    lines = out.splitlines()
    kept: List[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        # Anchor label `.. _label:` or bare RST comment `..`
        if re.match(r"^\.\.\s+_[A-Za-z0-9_.-]+:\s*$", s) or s == "..":
            if s == "..":
                base_ind = len(ln) - len(ln.lstrip(" \t"))
                i += 1
                while i < len(lines) and (
                    not lines[i].strip() or (len(lines[i]) - len(lines[i].lstrip(" \t"))) > base_ind
                ):
                    i += 1
                continue
            i += 1
            continue
        # RST comment lines `.. Note: ...` or `.. Hiding ...`
        if re.match(r"^\.\.\s+(?!\w+::)", s) and "::" not in s:
            base_ind = len(ln) - len(ln.lstrip(" \t"))
            i += 1
            while i < len(lines) and (
                not lines[i].strip() or (len(lines[i]) - len(lines[i].lstrip(" \t"))) > base_ind
            ):
                i += 1
            continue
        # Pure Sphinx index/autodoc/include directives
        if re.match(
            r"^\.\.\s+(?:automodule|autoclass|autofunction|automethod|autoattribute|"
            r"autosummary|currentmodule|module|toctree|include|literalinclude|release-notes|"
            r"bibliography|nbgallery|doxygenstruct|doxygengroup|doxygenenum|doxygenfunction|"
            r"doxygenunion|doxygentypedef)::",
            s,
            re.IGNORECASE,
        ):
            base_ind = len(ln) - len(ln.lstrip(" \t"))
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip():
                    i += 1
                    continue
                if (len(nxt) - len(nxt.lstrip(" \t"))) > base_ind:
                    i += 1
                    continue
                break
            continue
        # Underline decorations (`===`, `---`, `###`) and Markdown `# Title`
        if re.fullmatch(r"[=#\-~^*+`]{3,}", s) or re.match(r"^#{1,6}\s+\S", s):
            i += 1
            continue
        # RST title line immediately followed by an underline of matching decoration chars
        if i + 1 < len(lines) and re.fullmatch(r"[=#\-~^*+`]{3,}", lines[i + 1].strip()):
            i += 2
            continue
        kept.append(s)
        i += 1
    return "\n".join(kept).strip()


def _strip_python_comments_and_docstrings(text: str) -> List[str]:
    """Return non-empty Python code lines excluding `#` comments and triple-quoted docstrings."""
    no_doc = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", text)
    code_lines: List[str] = []
    for ln in no_doc.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        code_lines.append(s)
    return code_lines


def is_short_config_or_doc_stub(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Identify short config/build/version/doc stubs WITHOUT harming valid small QASM or Lean4."""
    sid = str(record.get("source_id") or "").lower()
    modality = str(record.get("modality") or "")
    lang = str(record.get("language") or "").lower().strip()
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    base_sp = sp.split("#", 1)[0].split("::", 1)[0]
    p = Path(base_sp)
    fname_low = p.name.lower()
    ext_low = p.suffix.lower()
    parts_low = [part.lower() for part in p.parts]

    # Hard guardrails: NEVER touch QASM circuits, Lean 4 proofs, structured datasets, LaTeX, or Q&A
    if modality in ("circuit_qasm", "structured_data", "paper_latex"):
        return False, ""
    if lang in ("lean", "lean4") or ext_low == ".lean" or sid == "deepmind_formal_quantum":
        return False, ""
    if sid in ("neura_parse_quantum_v3_1_0", "quantum_computing_stackexchange", "qaoakit"):
        return False, ""

    text = str(record.get("text") or "")
    stripped = strip_synthetic_header(text).strip()

    # 1. Exact tooling/formatter/linter/dependency config files
    if fname_low in _SHORT_CONFIG_EXACT_NAMES:
        return True, f"short_config_file:{fname_low}"
    if fname_low.startswith("requirements") and ext_low == ".txt":
        return True, f"short_config_file:{fname_low}"
    if ".cargo" in parts_low and fname_low == "config.toml":
        return True, "short_config_file:cargo_config_toml"

    # 2. Short CMake build helper files & CMake build hint READMEs
    if ext_low == ".cmake" and len(stripped) < 800:
        return True, "short_cmake_config"
    if "cmake" in parts_low[:-1] and fname_low == "readme.md" and len(stripped) < 400:
        return True, "short_cmake_readme_hint"

    # 3. Version-only Python boilerplate (`_version.py`, `_version_test.py`, `version_test.py`)
    if fname_low in ("_version.py", "_version_test.py", "version_test.py"):
        code_lines = _strip_python_comments_and_docstrings(stripped)
        if len(code_lines) <= 12:
            joined_code = "\n".join(code_lines)
            if (
                "__version" in joined_code
                or "test_version" in joined_code
                or not _RE_QUANTUM_LOGIC_CUE.search(joined_code)
            ):
                return True, f"version_stub:{fname_low}"

    # 4. Short build/install/CI shell scripts (`.sh`, `.bash`) with zero quantum logic
    if ext_low in (".sh", ".bash"):
        sh_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if (len(sh_lines) <= 12 or len(stripped) <= 350) and not _RE_QUANTUM_LOGIC_CUE.search(stripped):
            return True, "short_shell_build_script"

    # 5. Sphinx / RTD Jinja2 templates under `_templates/` or `_themes/`
    if ("_templates" in parts_low or "_themes" in parts_low) and _RE_JINJA_TAG.search(stripped):
        return True, "sphinx_jinja_template_stub"

    # 6. Short MyST `{include}` / Sphinx autodoc / empty `<CardGroup>` / Doxygen TOC doc stubs
    if modality == "doc_markdown" or ext_low in (".rst", ".md", ".markdown", ".mdx"):
        if _RE_STUB_DOC_DIRECTIVE_CUE.search(stripped):
            # Check if there is any real code/math block (fenced code or Sphinx code-block/math)
            has_real_code_or_math = bool(
                re.search(r"```(?!\{(?:include|toctree|eval-rst)\})[A-Za-z0-9_+-]*\s*\n[\s\S]+?```", stripped)
                or re.search(r"(?m)^[ \t]*\.\.\s+(?:code-block|sourcecode|math)::", stripped, re.IGNORECASE)
            )
            if not has_real_code_or_math:
                prose_left = _strip_doc_directives_for_stub_check(stripped)
                if len(prose_left) < 80:
                    return True, "short_doc_directive_or_include_stub"

    # 7. Explicit WIP / under-construction / retired / heading-only doc stubs & sys.path-only notebooks
    if modality == "doc_markdown" and len(stripped) < 300:
        if _RE_PLACEHOLDER_DOC_PHRASE.search(stripped):
            return True, "short_placeholder_doc_stub"
        non_heading = [
            ln.strip()
            for ln in stripped.splitlines()
            if ln.strip() and not re.match(r"^#{1,6}\s+", ln.strip())
        ]
        if len("\n".join(non_heading)) < 15:
            return True, "short_heading_only_doc_stub"

    if modality == "notebook" and len(stripped) < 180:
        nb_lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(nb_lines) <= 6 and "sys.path.append" in stripped:
            return True, "short_syspath_only_notebook_stub"

    # 8. Single-include-only auto-generated C/C++ stubs (e.g., pybind / ANTLR empty `.cpp`)
    if ext_low in (".c", ".cc", ".cpp", ".cxx"):
        no_cmt = re.sub(r"/\*[\s\S]*?\*/", "", stripped)
        no_cmt = re.sub(r"(?m)//.*$", "", no_cmt)
        cpp_lines = [ln.strip() for ln in no_cmt.splitlines() if ln.strip()]
        if cpp_lines and all(ln.startswith("#include") for ln in cpp_lines):
            return True, "single_include_cpp_stub"

    # 9. Tiny non-quantum YAML configs & trivial dummy test/conftest stubs
    if ext_low in (".yaml", ".yml") and len(stripped) < 60 and not _RE_QUANTUM_LOGIC_CUE.search(stripped):
        return True, "short_yaml_config_stub"

    if ext_low == ".py":
        if fname_low in ("test_hello.py", "conftest.py") and len(stripped) < 100 and not _RE_QUANTUM_LOGIC_CUE.search(stripped):
            return True, "short_trivial_code_stub"
        if "_compat_test_data" in parts_low and len(stripped) < 200:
            return True, "short_compat_test_fixture_stub"
        if "test" in fname_low and not _strip_python_comments_and_docstrings(stripped):
            return True, "short_comment_only_test_stub"

    return False, ""


# ---------------------------------------------------------------------------
# Rule 10C: Format Noise Cleanup (README HTML Logo Blocks & Sphinx RST Directives)
# ---------------------------------------------------------------------------

_RE_HTML_TFO_BUTTONS = re.compile(
    r"<table\b[^>]*class\s*=\s*[\"'][^\"']*tfo-notebook-buttons[^\"']*[\"'][^>]*>[\s\S]*?</table>",
    re.IGNORECASE,
)
_RE_HTML_PICTURE_BLOCK = re.compile(r"<picture\b[^>]*>[\s\S]*?</picture>", re.IGNORECASE)
_RE_HTML_LINKED_IMG = re.compile(
    r"<a\b[^>]*>\s*<img\b(?![^>]*latex\.codecogs\.com)[^>]*/?>\s*</a>",
    re.IGNORECASE,
)
_RE_HTML_IMG_TAG = re.compile(r"<img\b(?![^>]*latex\.codecogs\.com)[^>]*/?>", re.IGNORECASE)
_RE_HTML_CENTER_OPEN_DIV = re.compile(
    r"<div\b[^>]*(?:align\s*=\s*[\"']?center[\"']?|class\s*=\s*[\"'][^\"']*only-(?:light|dark)[^\"']*[\"'])[^>]*>",
    re.IGNORECASE,
)
_RE_HTML_DIV_TAG = re.compile(r"</?div\b[^>]*>", re.IGNORECASE)
_RE_HTML_CENTER_P = re.compile(
    r"<p\b[^>]*align\s*=\s*[\"']?center[\"']?[^>]*>([\s\S]*?)</p>",
    re.IGNORECASE,
)
_RE_HTML_CENTER_TAG = re.compile(r"<center\b[^>]*>([\s\S]*?)</center>", re.IGNORECASE)
_RE_HTML_BADGE_OR_NAV_LINE = re.compile(
    r"^(?:\[[^\]]+\]\(#[^)]+\)\s*(?:&ndash;|&mdash;|\||·|-)?\s*)+$"
)


def _clean_inner_center_logo_html(inner: str) -> str:
    """Strip logo/badge HTML inside a centered container while preserving real headings/prose."""
    out = _RE_HTML_PICTURE_BLOCK.sub("", inner)
    out = _RE_HTML_LINKED_IMG.sub("", out)
    out = _RE_HTML_IMG_TAG.sub("", out)
    out = re.sub(r"<br\s*/?>", "\n", out, flags=re.IGNORECASE)
    # Convert simple heading tags inside logo hero blocks to Markdown headings
    out = re.sub(
        r"<h1\b[^>]*>([\s\S]*?)</h1>",
        lambda m: f"\n# {m.group(1).strip()}\n",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"<h2\b[^>]*>([\s\S]*?)</h2>",
        lambda m: f"\n## {m.group(1).strip()}\n",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"</?div\b[^>]*>", "", out, flags=re.IGNORECASE)
    out = re.sub(r"</?a\b[^>]*>", "", out, flags=re.IGNORECASE)
    # Drop pure anchor-navbar lines (e.g. `[Installation](#installation) &ndash;`)
    kept_lines: List[str] = []
    for ln in out.splitlines():
        s = ln.strip()
        if not s:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue
        if _RE_HTML_BADGE_OR_NAV_LINE.match(s):
            continue
        kept_lines.append(s)
    return "\n".join(kept_lines).strip()


def _strip_centered_div_logo_blocks(seg: str) -> str:
    """Balanced-tag cleanup of `<div align="center">...</div>` blocks containing logos/images."""
    out_parts: List[str] = []
    pos = 0
    n = len(seg)
    while pos < n:
        m_open = _RE_HTML_CENTER_OPEN_DIV.search(seg, pos)
        if not m_open:
            out_parts.append(seg[pos:])
            break
        out_parts.append(seg[pos : m_open.start()])
        depth = 1
        scan = m_open.end()
        end_idx = -1
        for m_tag in _RE_HTML_DIV_TAG.finditer(seg, scan):
            tok = m_tag.group(0)
            if tok.lower().startswith("</"):
                depth -= 1
                if depth == 0:
                    end_idx = m_tag.end()
                    inner = seg[m_open.end() : m_tag.start()]
                    break
            else:
                depth += 1
        if end_idx == -1:
            # Unbalanced div — leave untouched to avoid eating content
            out_parts.append(seg[m_open.start() :])
            break
        if re.search(r"<(?:img|picture)\b", inner, re.IGNORECASE) and "latex.codecogs.com" not in inner.lower():
            cleaned_inner = _clean_inner_center_logo_html(inner)
            if cleaned_inner:
                out_parts.append(f"\n{cleaned_inner}\n")
        else:
            out_parts.append(seg[m_open.start() : end_idx])
        pos = end_idx
    return "".join(out_parts)


def _strip_html_logo_segment(seg: str) -> str:
    """Clean README/notebook HTML logo, banner, badge, and Colab button blocks outside code fences."""
    out = _RE_HTML_TFO_BUTTONS.sub("", seg)
    out = _strip_centered_div_logo_blocks(out)

    def _repl_center_wrapper(m: re.Match[str]) -> str:
        inner = m.group(1)
        if not re.search(r"<(?:img|picture)\b", inner, re.IGNORECASE):
            return m.group(0)
        if "latex.codecogs.com" in inner.lower():
            return m.group(0)
        cleaned = _clean_inner_center_logo_html(inner)
        return f"\n{cleaned}\n" if cleaned else ""

    out = _RE_HTML_CENTER_P.sub(_repl_center_wrapper, out)
    out = _RE_HTML_CENTER_TAG.sub(_repl_center_wrapper, out)
    out = _RE_HTML_PICTURE_BLOCK.sub("", out)
    out = _RE_HTML_LINKED_IMG.sub("", out)
    out = _RE_HTML_IMG_TAG.sub("", out)
    # Remove any empty centered wrappers left behind
    out = re.sub(r"<(?:div|p|center)\b[^>]*>\s*</(?:div|p|center)>", "", out, flags=re.IGNORECASE)
    return out


def strip_html_logo_blocks(text: str) -> Tuple[str, bool]:
    """Strip HTML logo/banner/button blocks from docs/notebooks while preserving fenced code blocks."""
    parts = _RE_FENCED_CODE_SPLIT.split(text)
    changed = False
    rebuilt: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            rebuilt.append(part)
        else:
            cleaned = _strip_html_logo_segment(part)
            if cleaned != part:
                changed = True
            rebuilt.append(cleaned)
    out = "".join(rebuilt)
    if changed:
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, changed


_RST_STRIP_DIRECTIVES: frozenset[str] = frozenset(
    {
        "toctree",
        "autosummary",
        "nbgallery",
        "bibliography",
        "release-notes",
        "currentmodule",
        "module",
        "role",
        "meta",
        "related",
        "raw",
        "only",
        "automodule",
        "autoclass",
        "autofunction",
        "automethod",
        "autoattribute",
        "doxygenstruct",
        "doxygengroup",
        "doxygenenum",
        "doxygenfunction",
        "doxygenunion",
        "doxygentypedef",
        "literalinclude",
        "include",
    }
)
_RST_ADMONITION_DIRECTIVES: frozenset[str] = frozenset(
    {
        "note",
        "warning",
        "tip",
        "important",
        "caution",
        "attention",
        "seealso",
        "hint",
        "danger",
        "error",
        "admonition",
    }
)
_RST_VERSION_DIRECTIVES: Dict[str, str] = {
    "deprecated": "Deprecated",
    "versionadded": "Added",
    "versionchanged": "Changed",
}
_RE_RST_DIRECTIVE_LINE = re.compile(r"^([ \t]*)\.\.\s+([A-Za-z][A-Za-z0-9_-]*)::[ \t]*(.*)$")
_RE_RST_ANCHOR_LINE = re.compile(r"^[ \t]*\.\.\s+_[A-Za-z0-9_.-]+:[ \t]*$")
_RE_RST_OPTION_LINE = re.compile(r"^[ \t]*:[A-Za-z0-9_-]+:(?:[ \t].*)?$")
_RE_RST_INLINE_MATH = re.compile(r":math:`([^`]{1,240})`")
_RE_MYST_TOCTREE_FENCE = re.compile(r"^```\{toctree\}", re.IGNORECASE)
_RE_MYST_EVAL_RST_FENCE = re.compile(r"^```\{eval-rst\}[ \t]*\n([\s\S]*?)```$", re.IGNORECASE)


def _dedent_rst_block(block_lines: List[str]) -> List[str]:
    """Dedent a Sphinx RST directive body block by its minimum non-empty indentation."""
    indents = [
        len(ln) - len(ln.lstrip(" \t"))
        for ln in block_lines
        if ln.strip()
    ]
    min_ind = min(indents) if indents else 0
    dedented: List[str] = []
    for ln in block_lines:
        if not ln.strip():
            dedented.append("")
        else:
            dedented.append(ln[min_ind:])
    # Trim leading/trailing blank lines
    while dedented and not dedented[0].strip():
        dedented.pop(0)
    while dedented and not dedented[-1].strip():
        dedented.pop()
    return dedented


def _consume_rst_directive_body(
    lines: List[str],
    start_idx: int,
    base_indent: int,
) -> Tuple[List[str], int]:
    """Consume indented option & body lines belonging to an RST directive starting at `start_idx`."""
    body_raw: List[str] = []
    i = start_idx
    n = len(lines)
    while i < n:
        ln = lines[i]
        if not ln.strip():
            body_raw.append("")
            i += 1
            continue
        ind = len(ln) - len(ln.lstrip(" \t"))
        if ind > base_indent:
            body_raw.append(ln)
            i += 1
        else:
            break
    # Trim trailing empty lines back so they remain in outer spacing
    while body_raw and not body_raw[-1].strip():
        body_raw.pop()
        i -= 1
    return body_raw, i


def _split_rst_options_and_body(body_raw: List[str]) -> List[str]:
    """Drop leading `:option: value` lines from an RST directive body and dedent the remainder."""
    idx = 0
    # Skip leading blank lines before options only? No: options immediately follow directive line
    while idx < len(body_raw):
        if _RE_RST_OPTION_LINE.match(body_raw[idx]):
            idx += 1
            # Continuation lines of multi-line option values (indented further than option)
            opt_ind = len(body_raw[idx - 1]) - len(body_raw[idx - 1].lstrip(" \t"))
            while idx < len(body_raw) and body_raw[idx].strip():
                cur_ind = len(body_raw[idx]) - len(body_raw[idx].lstrip(" \t"))
                if cur_ind > opt_ind and not _RE_RST_OPTION_LINE.match(body_raw[idx]):
                    idx += 1
                else:
                    break
        else:
            break
    return _dedent_rst_block(body_raw[idx:])


def _normalize_rst_segment(seg: str) -> Tuple[str, bool]:
    """Normalize Sphinx RST directives into clean Markdown on a non-code segment."""
    lines = seg.splitlines()
    out_lines: List[str] = []
    changed = False
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]

        # Strip standalone Sphinx anchor target lines (`.. _anchor-label:`)
        if _RE_RST_ANCHOR_LINE.match(ln):
            changed = True
            i += 1
            continue

        m_dir = _RE_RST_DIRECTIVE_LINE.match(ln)
        if not m_dir:
            out_lines.append(ln)
            i += 1
            continue

        base_indent = len(m_dir.group(1))
        dname = m_dir.group(2).lower()
        darg = m_dir.group(3).strip()
        body_raw, next_i = _consume_rst_directive_body(lines, i + 1, base_indent)

        if dname in _RST_STRIP_DIRECTIVES:
            changed = True
            i = next_i
            continue

        if dname in ("code-block", "sourcecode"):
            changed = True
            code_lines = _split_rst_options_and_body(body_raw)
            if code_lines:
                lang_tag = darg.split()[0] if darg else ""
                out_lines.append(f"```{lang_tag}")
                out_lines.extend(code_lines)
                out_lines.append("```")
            i = next_i
            continue

        if dname == "math":
            changed = True
            math_lines = _split_rst_options_and_body(body_raw)
            if darg:
                math_lines = [darg] + math_lines
            if math_lines:
                out_lines.append("$$")
                out_lines.extend(math_lines)
                out_lines.append("$$")
            i = next_i
            continue

        if dname in _RST_ADMONITION_DIRECTIVES:
            changed = True
            body_lines = _split_rst_options_and_body(body_raw)
            if dname == "admonition":
                label = darg if darg else "Note"
            else:
                label = "See Also" if dname == "seealso" else dname.capitalize()
                if darg:
                    body_lines = [darg] + body_lines
            if body_lines:
                out_lines.append(f"> **{label}:** {body_lines[0]}")
                for bln in body_lines[1:]:
                    out_lines.append(f"> {bln}" if bln else ">")
            i = next_i
            continue

        if dname in _RST_VERSION_DIRECTIVES:
            changed = True
            body_lines = _split_rst_options_and_body(body_raw)
            lbl = _RST_VERSION_DIRECTIVES[dname]
            tag = f"{lbl} ({darg})" if darg else lbl
            if body_lines:
                out_lines.append(f"> **{tag}:** {body_lines[0]}")
                for bln in body_lines[1:]:
                    out_lines.append(f"> {bln}" if bln else ">")
            i = next_i
            continue

        if dname == "rubric":
            changed = True
            if darg:
                out_lines.append(f"### {darg}")
            i = next_i
            continue

        if dname in ("figure", "image"):
            changed = True
            # Drop image path and `:width:`/`:align:`/`:alt:` options; keep caption prose if present
            cap_lines = _split_rst_options_and_body(body_raw)
            if cap_lines:
                out_lines.extend(cap_lines)
            i = next_i
            continue

        if dname in ("container", "topic"):
            changed = True
            body_lines = _split_rst_options_and_body(body_raw)
            if dname == "topic" and darg:
                out_lines.append(f"### {darg}")
            if body_lines:
                out_lines.extend(body_lines)
            i = next_i
            continue

        # Unknown directive: preserve untouched
        out_lines.append(ln)
        i += 1

    if not changed and not _RE_RST_INLINE_MATH.search(seg):
        return seg, False

    out = "\n".join(out_lines)
    if seg.endswith("\n"):
        out += "\n"
    # Normalize inline Sphinx `:math:`...`` role into `$...$`
    new_out = _RE_RST_INLINE_MATH.sub(
        lambda m: f"${re.sub(r'\\s*\\n\\s*', ' ', m.group(1)).strip()}$",
        out,
    )
    if new_out != out:
        changed = True
        out = new_out
    return out, changed


def normalize_sphinx_rst_directives(text: str) -> Tuple[str, bool]:
    """Normalize Sphinx RST directives (`.. toctree::`, `.. code-block::`, `.. math::`, etc.)
    into clean Markdown while preserving all standard fenced code blocks verbatim.
    """
    parts = _RE_FENCED_CODE_SPLIT.split(text)
    changed = False
    rebuilt: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Handle MyST `{toctree}` and `{eval-rst}` fences; preserve ALL other fenced code blocks!
            if _RE_MYST_TOCTREE_FENCE.match(part):
                changed = True
                continue
            m_eval = _RE_MYST_EVAL_RST_FENCE.match(part)
            if m_eval:
                cleaned_eval, _ = _normalize_rst_segment(m_eval.group(1))
                cleaned_eval = cleaned_eval.strip()
                changed = True
                if cleaned_eval:
                    rebuilt.append(cleaned_eval)
                continue
            rebuilt.append(part)
        else:
            cleaned, seg_changed = _normalize_rst_segment(part)
            if seg_changed:
                changed = True
            rebuilt.append(cleaned)
    if not changed:
        return text, False
    out = "".join(rebuilt)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, (out != text)


# ---------------------------------------------------------------------------
# Rule 11: LaTeX Preamble/TikZ/Drawer Noise + ArXiv Reclamation + Polish
# ---------------------------------------------------------------------------

_RE_LATEX_NOISE_FILENAME = re.compile(
    r"(?:^|/|[-_])(?:preamble|macros?|defs?|notations?|commands?|packages?|style|"
    r"tikz[^/]*|declaration|acknowledg[^/]*|ack|authors?|bib|references?)(?:[-_.]|$)",
    re.IGNORECASE,
)
_RE_LATEX_STRUCT = re.compile(
    r"\\(?:section|subsection|subsubsection|chapter|paragraph)\*?\{|"
    r"\\begin\{(?:abstract|theorem|lemma|proposition|corollary|definition|proof|algorithm)\}",
    re.IGNORECASE,
)
_RE_LATEX_MACRO_DEF = re.compile(
    r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator|usepackage|def\\|setlength|tikzset|tikzstyle|definecolor)\b"
)
_RE_LATEX_INPUT_CMD = re.compile(r"\\(?:input|include)\{[^}]+\}")
_RE_LATEX_DECL_PHRASE = re.compile(
    r"(?:I hereby declare|Declaration of Authorship|Certificate of Originality|"
    r"Statement of Originality|\\nocite\{\*\})",
    re.IGNORECASE,
)


def _strip_latex_commands_for_prose_count(text: str) -> int:
    """Count alphabetic prose words after stripping LaTeX comments, commands, and braces."""
    no_cmt = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    no_cmd = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", " ", no_cmt)
    words = re.findall(r"[A-Za-z]{2,}", no_cmd)
    return len(words)


def is_latex_noise(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Detect Rule 11 LaTeX preamble/macro/TikZ/drawer/shell/declaration `.tex` noise."""
    sp = str((record.get("lineage") or {}).get("source_path") or "")
    base_sp = sp.split("#", 1)[0].split("::", 1)[0]
    ext_low = Path(base_sp).suffix.lower()
    modality = str(record.get("modality") or "")

    if modality != "paper_latex" and ext_low != ".tex":
        return False, ""

    text = strip_synthetic_header(str(record.get("text") or ""))
    sp_low = base_sp.lower()
    fname_low = Path(base_sp).name.lower()

    # 1. Explicit circuit-drawer fixtures (`\Qcircuit`, `qpics/*.tex`) & bundled template how-to manuals
    if "/qpics/" in sp_low or sp_low.startswith("qpics/"):
        return True, "latex_qpics_tikz"
    if "\\Qcircuit" in text or "\\qcircuit" in text.lower():
        return True, "latex_qcircuit_drawer_fixture"
    if "ieeetran_how-to" in fname_low or "how to use the ieeetran" in text[:400].lower():
        return True, "latex_template_howto_manual"

    # 2. Preamble / macro / TikZ / declaration / authors filenames
    if ".tikz.tex" in fname_low or fname_low.startswith("tikz"):
        return True, "latex_tikz_filename"
    if _RE_LATEX_NOISE_FILENAME.search(fname_low):
        # Double-check that a real paper section didn't accidentally match (only drop if lacking prose structure)
        if not _RE_LATEX_STRUCT.search(text) or len(text) < 2500:
            return True, "latex_preamble_or_decl_filename"

    has_struct = bool(_RE_LATEX_STRUCT.search(text))
    prose_words = _strip_latex_commands_for_prose_count(text)

    # 3. Pure TikZ figure files
    if ("\\begin{tikzpicture}" in text or "\\tikzstyle" in text or "\\begin{pgfonlayer}" in text) and not has_struct:
        return True, "latex_tikz_only"

    # 4. Macro/preamble-only files
    macro_count = len(_RE_LATEX_MACRO_DEF.findall(text))
    if macro_count >= 5 and not has_struct and prose_words < 120:
        return True, "latex_macro_preamble_only"
    if "\\documentclass" in text and "\\begin{document}" not in text:
        return True, "latex_preamble_no_document"

    # 5. `\input`-only shell `main.tex`
    input_count = len(_RE_LATEX_INPUT_CMD.findall(text))
    if input_count >= 2 and not has_struct and prose_words < 60:
        return True, "latex_input_shell"

    # 6. Thesis declaration / ack / bib-only files
    if _RE_LATEX_DECL_PHRASE.search(text) and not has_struct and prose_words < 200:
        return True, "latex_declaration_or_bib"

    # 7. No structure and almost no prose
    if not has_struct and (len(text.strip()) < 200 or prose_words < 30):
        return True, "latex_no_struct_no_prose"

    return False, ""


# ---------------------------------------------------------------------------
# Rule 11A2: ArXiv LaTeX Residual Figure / Layout / Preamble Stripping
# ---------------------------------------------------------------------------

_RE_LATEX_SYNTH_HEADER_LINE = re.compile(
    r"^(?:#|//|--|%)\s*(?:\[[^\n]+\]|(?:File|Notebook|Table|Tutorial):[^\n]+)[ \t]*$"
)
_RE_LATEX_FIG_ENV_OPEN = re.compile(
    r"\\begin\{(figure\*?|wrapfigure|SCfigure|sidewaysfigure)\}"
)
_RE_LATEX_GRAPHIC_CUE = re.compile(
    r"\\(?:includegraphics|tikzfig|ctikzfig|includestandalone|epsfig|psfig|Qcircuit|qcircuit)\b|"
    r"\\begin\{(?:tikzpicture|quantikz|pgfonlayer)\}",
    re.IGNORECASE,
)
_RE_LATEX_PRESERVE_MATH_OR_TAB_CUE = re.compile(
    r"\\begin\{(?:equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?|tabular\*?|algorithm\*?|lstlisting|minted)\}",
    re.IGNORECASE,
)
_RE_LATEX_STANDALONE_FIG_TAGS = re.compile(
    r"\\(?:begin|end)\{(?:figure\*?|wrapfigure|SCfigure|sidewaysfigure)\}"
    r"(?:\[[^\]]*\])?(?:\{[^}]*\})?(?:\{[^}]*\})?",
    re.IGNORECASE,
)
_RE_LATEX_TIKZ_BLOCK = re.compile(
    r"\\begin\{(tikzpicture|quantikz)\}(?:\[[^\]]*\])?[\s\S]*?\\end\{\1\}",
    re.IGNORECASE,
)
_RE_LATEX_SUBFIGURE_BLOCK = re.compile(
    r"\\begin\{(subfigure\*?)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?[\s\S]*?\\end\{\1\}",
    re.IGNORECASE,
)
_RE_LATEX_INCLUDEGRAPHICS = re.compile(r"\\includegraphics\*?(?:\[[^\]]*\])?\{[^}]*\}")
_RE_LATEX_TIKZFIG_CMD = re.compile(r"\\c?tikzfig(?:\[[^\]]*\])?\{[^}]*\}")
_RE_LATEX_VSPACE = re.compile(r"\\vspace\*?\{[^}]*\}")
_RE_LATEX_HSPACE = re.compile(r"\\hspace\*?\{[^}]*\}")
_RE_LATEX_LAYOUT_LINE = re.compile(
    r"(?m)^[ \t]*\\(?:centering|raggedright|raggedleft|clearpage|cleardoublepage|"
    r"newpage|pagebreak|FloatBarrier|smallskip|medskip|bigskip|vfill|hfill)[ \t]*\n?"
)
_RE_LATEX_PREAMBLE_LINE = re.compile(
    r"(?m)^[ \t]*\\(?:documentclass|usepackage|settopmatter|pagestyle|thispagestyle|"
    r"bibliographystyle|special|preprint)(?:\[[^\]]*\])?\{[^}]*\}[ \t]*\n?"
)
_RE_LATEX_PREAMBLE_COUNTER = re.compile(
    r"(?m)^[ \t]*\\(?:renewcommand\*?\{\\(?:thefigure|figurename|thetable|tablename|arraystretch)\}\{[^}]*\}|"
    r"setcounter\{(?:figure|table|page)\}\{[^}]*\}|"
    r"setlength\{[^}]*\}\{[^}]*\})[ \t]*\n?"
)
_RE_LATEX_MAKEAT_BLOCK = re.compile(r"\\makeatletter[\s\S]*?\\makeatother")
_RE_LATEX_EMPTY_WRAPPER = re.compile(
    r"\\(?:scalebox\{[^}]*\}|resizebox\{[^}]*\}\{[^}]*\}|raisebox\{[^}]*\}(?:\[[^\]]*\]){0,2}|"
    r"vcenter|hbox|crest|centerline|fbox)\{\s*\}"
)
_RE_LATEX_EMPTY_NEWCMD = re.compile(
    r"(?m)^[ \t]*\\(?:re)?newcommand\*?\{\\[A-Za-z@]+\}(?:\[\d+\])?(?:\[[^\]]*\])?\{\s*\}[ \t]*\n?"
)


def _find_matching_brace(s: str, open_idx: int) -> int:
    """Return index of matching `}` for `{` at `open_idx`, or -1 if unbalanced."""
    if open_idx >= len(s) or s[open_idx] != "{":
        return -1
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _strip_latex_cmd_braced(s: str, cmd: str, *, keep_inner: bool = False) -> str:
    """Strip (or unwrap when `keep_inner=True`) `\\cmd[opt]{...}` with balanced braces."""
    pat = re.compile(rf"\\{cmd}\*?(?:\[[^\]]*\])?\s*\{{")
    out: List[str] = []
    pos = 0
    while True:
        m = pat.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos : m.start()])
        brace_open = m.end() - 1
        brace_close = _find_matching_brace(s, brace_open)
        if brace_close == -1:
            out.append(s[m.start() :])
            break
        if keep_inner:
            inner = s[brace_open + 1 : brace_close].strip()
            if inner:
                out.append(inner)
        pos = brace_close + 1
    return "".join(out)


def _strip_or_unwrap_latex_figures(text: str) -> str:
    """Remove graphic figure environments while unwrapping pure-math/tabular figure floats."""
    out_parts: List[str] = []
    pos = 0
    n = len(text)

    while pos < n:
        m_open = _RE_LATEX_FIG_ENV_OPEN.search(text, pos)
        if not m_open:
            out_parts.append(text[pos:])
            break
        out_parts.append(text[pos : m_open.start()])
        env_name = m_open.group(1)
        env_esc = re.escape(env_name)
        open_pat = re.compile(rf"\\begin\{{{env_esc}\}}")
        close_pat = re.compile(rf"\\end\{{{env_esc}\}}")

        # Skip optional placement `[htbp!]` and wrapfigure `{r}{0.5\textwidth}` args right after `\begin{...}`
        body_start = m_open.end()
        while body_start < n and text[body_start] in " \t":
            body_start += 1
        if body_start < n and text[body_start] == "[":
            rb = text.find("]", body_start)
            if rb != -1 and rb - body_start < 40:
                body_start = rb + 1
        if env_name.lower() == "wrapfigure":
            for _ in range(2):
                while body_start < n and text[body_start] in " \t":
                    body_start += 1
                if body_start < n and text[body_start] == "{":
                    cb = _find_matching_brace(text, body_start)
                    if cb != -1:
                        body_start = cb + 1

        # Find matching `\end{env_name}` tracking nesting depth
        depth = 1
        scan = body_start
        close_match: Optional[re.Match[str]] = None
        while scan < n and depth > 0:
            m_next_open = open_pat.search(text, scan)
            m_next_close = close_pat.search(text, scan)
            if m_next_close is None:
                break
            if m_next_open is not None and m_next_open.start() < m_next_close.start():
                depth += 1
                scan = m_next_open.end()
            else:
                depth -= 1
                scan = m_next_close.end()
                if depth == 0:
                    close_match = m_next_close

        if close_match is None:
            # Unbalanced `\begin{figure*}` — drop only the orphan opening tag, keep subsequent prose
            pos = body_start
            continue

        inner = text[body_start : close_match.start()]
        has_graphics = bool(_RE_LATEX_GRAPHIC_CUE.search(inner))
        has_math_or_tab = bool(_RE_LATEX_PRESERVE_MATH_OR_TAB_CUE.search(inner))

        if not has_graphics and has_math_or_tab:
            # Pure math/tabular/algorithm block wrapped inside a float: unwrap cleanly!
            unwrapped = _RE_LATEX_LAYOUT_LINE.sub("", inner)
            unwrapped = _RE_LATEX_VSPACE.sub("", unwrapped)
            unwrapped = _RE_LATEX_HSPACE.sub(" ", unwrapped)
            unwrapped = _strip_latex_cmd_braced(unwrapped, "caption", keep_inner=True)
            unwrapped = re.sub(r"\\label\{[^}]*\}", "", unwrapped)
            unwrapped = re.sub(r"(?m)^[ \t]*\\(?:small|footnotesize|scriptsize|normalsize|hrule)[ \t]*\n?", "", unwrapped)
            unwrapped = unwrapped.strip()
            if unwrapped:
                out_parts.append(f"\n{unwrapped}\n")
        # Otherwise (graphic figure, TikZ diagram, or empty float): strip entire figure block!
        pos = close_match.end()

    return "".join(out_parts)


def clean_arxiv_latex_noise(text: str) -> Tuple[str, bool]:
    """Strip residual LaTeX figures, `\\includegraphics`, layout spacing, and preamble noise
    while strictly preserving equations (`\\begin{equation}`, `\\begin{align}`), proofs, and prose.
    """
    lines = text.splitlines()
    header_lines: List[str] = []
    idx = 0
    while idx < len(lines) and _RE_LATEX_SYNTH_HEADER_LINE.match(lines[idx]):
        header_lines.append(lines[idx])
        idx += 1
    body = "\n".join(lines[idx:])
    orig_body = body

    # 1. Strip full LaTeX preamble before `\begin{document}` (retaining `\title{...}` if present)
    m_doc = re.search(r"\\begin\{document\}", body)
    if m_doc:
        preamble_part = body[: m_doc.start()]
        doc_part = body[m_doc.end() :]
        title_snippet = ""
        m_title = re.search(r"\\title(?:\[[^\]]*\])?\s*\{", preamble_part)
        if m_title:
            tb_close = _find_matching_brace(preamble_part, m_title.end() - 1)
            if tb_close != -1:
                title_snippet = preamble_part[m_title.start() : tb_close + 1] + "\n\n"
        body = title_snippet + doc_part
    body = re.sub(r"\\end\{document\}", "", body)
    body = re.sub(r"(?m)^[ \t]*\\(?:maketitle|tableofcontents)[ \t]*\n?", "", body)

    # 2. Strip/unwrap figure environments (`figure`, `figure*`, `wrapfigure`, `SCfigure`, `sidewaysfigure`)
    body = _strip_or_unwrap_latex_figures(body)
    body = _RE_LATEX_STANDALONE_FIG_TAGS.sub("", body)

    # 3. Strip remaining TikZ / quantikz / graphic subfigure / `\includegraphics` / `\tikzfig`
    body = _RE_LATEX_TIKZ_BLOCK.sub("", body)
    body = _RE_LATEX_SUBFIGURE_BLOCK.sub(
        lambda m: "" if _RE_LATEX_GRAPHIC_CUE.search(m.group(0)) else m.group(0),
        body,
    )
    body = _RE_LATEX_INCLUDEGRAPHICS.sub("", body)
    body = _RE_LATEX_TIKZFIG_CMD.sub("", body)
    # Clean empty graphic wrapper shells (up to 3 nesting levels, e.g. `\vcenter{\hbox{}}`)
    for _ in range(3):
        next_body = _RE_LATEX_EMPTY_WRAPPER.sub("", body)
        if next_body == body:
            break
        body = next_body
    body = _RE_LATEX_EMPTY_NEWCMD.sub("", body)

    # 4. Strip layout spacing & residual preamble/formatting commands
    body = _RE_LATEX_PREAMBLE_LINE.sub("", body)
    body = _RE_LATEX_PREAMBLE_COUNTER.sub("", body)
    body = _RE_LATEX_MAKEAT_BLOCK.sub(
        lambda m: "" if not _RE_LATEX_PRESERVE_MATH_OR_TAB_CUE.search(m.group(0)) and "\\section" not in m.group(0) else m.group(0),
        body,
    )
    body = _RE_LATEX_VSPACE.sub("", body)
    body = _RE_LATEX_HSPACE.sub(" ", body)
    body = _RE_LATEX_LAYOUT_LINE.sub("", body)
    body = re.sub(r"\\noindent\b[ \t]*", "", body)
    # Remove any `\begin{comment}...\end{comment}` leftover shells
    body = re.sub(r"\\begin\{comment\}[\s\S]*?\\end\{comment\}", "", body)

    changed = body != orig_body
    if not changed:
        return text, False

    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if header_lines:
        new_text = ("\n".join(header_lines) + "\n" + body).strip() if body else ""
    else:
        new_text = body
    return new_text, (new_text != text)


def is_quspect_rejected_review(record: Dict[str, Any]) -> bool:
    """Return True for `decision: reject` review log rows in `quspect_arxiv_circuits`."""
    sid = str(record.get("source_id") or "").lower()
    if sid != "quspect_arxiv_circuits":
        return False
    sp = str((record.get("lineage") or {}).get("source_path") or "").lower()
    structured = record.get("structured")
    if isinstance(structured, dict) and str(structured.get("decision") or "").lower() == "reject":
        return True
    if "review_log" in sp or "review" in sp:
        text = str(record.get("text") or "")
        if re.search(r'(?i)"?decision"?\s*:\s*"?reject\b', text):
            return True
    return False


_RE_LEAN_SORRY = re.compile(r"\bsorry\b")


def detect_lean_sorry(text: str) -> bool:
    """Detect Lean 4 `sorry` tactic outside `--` single-line comments."""
    for ln in text.splitlines():
        code_part = ln.split("--", 1)[0]
        if _RE_LEAN_SORRY.search(code_part):
            return True
    return False


# ---------------------------------------------------------------------------
# Rule 12: QASM Difficulty Metadata & Semantic Bucketing
# ---------------------------------------------------------------------------

_CLIFFORD_T_GATES: frozenset[str] = frozenset(
    {
        "h",
        "s",
        "sdg",
        "t",
        "tdg",
        "x",
        "y",
        "z",
        "cx",
        "cz",
        "cnot",
        "id",
        "swap",
        "ccx",
        "ccz",
        "sx",
        "sxdg",
    }
)
_NON_GATE_QASM_OPS: frozenset[str] = frozenset({"measure", "barrier", "reset", "delay", "opaque"})
_RE_QASM_VER = re.compile(r"\bOPENQASM\s+(\d+(?:\.\d+)?)\s*;")


def _qubits_bucket(n: int) -> str:
    if n <= 0:
        return "unknown"
    if n <= 4:
        return "q1_4"
    if n <= 10:
        return "q5_10"
    if n <= 24:
        return "q11_24"
    if n <= 64:
        return "q25_64"
    return "q65_plus"


def _gates_bucket(g: int) -> str:
    if g <= 0:
        return "g0"
    if g <= 20:
        return "g1_20"
    if g <= 60:
        return "g21_60"
    if g <= 120:
        return "g61_120"
    if g <= 240:
        return "g121_240"
    if g <= 1000:
        return "g241_1000"
    return "g1001_plus"


def compute_qasm_difficulty_meta(record: Dict[str, Any]) -> Dict[str, Any]:
    """Compute difficulty metadata (`qubits_bucket`, `gates_bucket`, `is_clifford_t`, `has_cz`, `qasm_version`)."""
    qs = record.get("quality_signals") or {}
    qmeta = qs.get("qasm_meta")
    text = str(record.get("text") or "")

    if not isinstance(qmeta, dict) or "num_qubits" not in qmeta or "gate_counts" not in qmeta:
        _, parsed_meta = parse_qasm(text, strip_comments=True)
        qmeta = parsed_meta

    n_qubits = int(qmeta.get("num_qubits") or 0)
    total_gates = int(qmeta.get("total_gates") or 0)
    gate_counts = qmeta.get("gate_counts") or {}
    lower_gates: Dict[str, int] = {}
    if isinstance(gate_counts, dict):
        for gname, cnt in gate_counts.items():
            # Strip QASM 3 modifiers like `ctrl@` / `inv@` when inspecting base gate name
            base_g = str(gname).lower().split("@")[-1].strip()
            lower_gates[base_g] = lower_gates.get(base_g, 0) + int(cnt)

    active_gate_names = [g for g, c in lower_gates.items() if c > 0 and g not in _NON_GATE_QASM_OPS]
    is_clifford_t = bool(active_gate_names) and all(g in _CLIFFORD_T_GATES for g in active_gate_names)
    has_cz = lower_gates.get("cz", 0) > 0

    qver = str(qmeta.get("qasm_version") or "").strip()
    if not qver:
        m_ver = _RE_QASM_VER.search(text[:1024])
        if m_ver:
            qver = m_ver.group(1)
        else:
            lang = str(record.get("language") or "").lower()
            qver = "3.0" if "3" in lang else "2.0"

    return {
        "qubits_bucket": _qubits_bucket(n_qubits),
        "gates_bucket": _gates_bucket(total_gates),
        "is_clifford_t": is_clifford_t,
        "has_cz": has_cz,
        "qasm_version": qver,
    }


_F1_ALG_SOURCES: frozenset[str] = frozenset(
    {"feynman_circuits", "mqt_bench", "nwqbench", "quspect_arxiv_circuits", "supermarq_and_qedc"}
)
_F1_ROUTING_QML_SOURCES: frozenset[str] = frozenset({"queko_benchmark", "mnisq_circuits"})
_F1_HAMILTONIAN_SOURCES: frozenset[str] = frozenset({"hamlib", "qaoakit", "pennylane_datasets"})
_F2_COMPILER_SDK_SOURCES: frozenset[str] = frozenset(
    {
        "bqskit",
        "google_cirq_recirq",
        "google_qualtran",
        "ibm_qiskit_core",
        "originq_qpanda2_qpanda3",
        "pyzx_and_quizx",
        "quantinuum_tket_pytket",
        "qudoor_qutrunk",
    }
)
_F3A_NA_CORE_SOURCES: frozenset[str] = frozenset(
    {"quera_bloqade_kirin", "mqt_qmap", "baqis_zap", "dasatom", "ucla_vast_enola", "ucla_vast_zac"}
)
_F3B_NA_PULSE_SOURCES: frozenset[str] = frozenset({"pasqal_pulser"})
_F4_VERIFIER_SIM_SOURCES: frozenset[str] = frozenset({"mqt_qcec", "stim_and_qiskit_aer"})
_F5_DOCS_PAPERS_FORMAL_SOURCES: frozenset[str] = frozenset(
    {
        "deepmind_formal_quantum",
        "neura_parse_quantum_v3_1_0",
        "pennylane_official_demos",
        "qiskit_textbook_and_quantumkatas",
        "qiskit_transpiler_migration_docs",
        "arxiv_quant_ph_compilation_papers",
        "quantum_computing_stackexchange",
    }
)


def classify_v2_bucket(
    record: Dict[str, Any],
    *,
    resolved_tier: str,
    ext: str = ".jsonl.zst",
) -> Tuple[str, str]:
    """Assign `(v2_bucket, relative_output_shard_path)` under `<v2-root>/base/`.

    Every surviving train record lands in exactly one bucket & one output shard so
    downstream training/mixing can sample cleanly by semantic bucket without QASM dilution.
    """
    sid = str(record.get("source_id") or "").lower()
    modality = str(record.get("modality") or "")
    est_tokens = int(record.get("est_tokens") or 0)
    tier_dir = "train_tier1_permissive" if resolved_tier == "tier1_permissive" else "train_tier2_research"

    # 1. Length stratification: >32K est_tokens QASM -> base/long_context_circuits/
    if modality == "circuit_qasm" and est_tokens > LONG_CONTEXT_TOKEN_THRESHOLD:
        return "long_context_circuits", f"long_context_circuits/{resolved_tier}{ext}"

    # 2. Dedicated arXiv Tier-1 reclaimed vs Tier-2 research shards (Rule 11)
    if sid == "arxiv_quant_ph_compilation_papers":
        if resolved_tier == "tier1_permissive":
            return "f5_docs_papers_formal", f"train_tier1_permissive/arxiv_quant_ph_ccby4{ext}"
        return "f5_docs_papers_formal", f"train_tier2_research/arxiv_quant_ph_research{ext}"

    # 3. F1 Hamiltonian / Variational
    if sid in _F1_HAMILTONIAN_SOURCES:
        return "f1_hamiltonians_variational", f"{tier_dir}/f1_hamiltonians_variational{ext}"

    # 4. F1 Routing / QML
    if sid in _F1_ROUTING_QML_SOURCES:
        return "f1_circuits_routing_qml", f"{tier_dir}/f1_circuits_routing_qml{ext}"

    # 5. Any bundled <=32K `circuit_qasm` from F2/F3/F4 or F1-Alg -> `f1_circuits_alg`
    #    (Cures V1's 93.2% F3 neutral-atom & F2/F4 QASM dilution!)
    if modality == "circuit_qasm":
        return "f1_circuits_alg", f"{tier_dir}/f1_circuits_alg{ext}"

    # 6. F1 Algorithmic non-QASM (e.g., SupermarQ Python benchmarks, QuSpect manifests/docs)
    if sid in _F1_ALG_SOURCES:
        if sid == "quspect_arxiv_circuits" and modality == "doc_markdown":
            return "f5_docs_papers_formal", f"{tier_dir}/f5_docs_papers_formal{ext}"
        return "f1_circuits_alg", f"{tier_dir}/f1_circuits_alg{ext}"

    # 7. F3 Neutral-Atom Pulse/Analog SDK (`pasqal_pulser`) + F3 structured arch/pulse JSONs
    if sid in _F3B_NA_PULSE_SOURCES:
        return "f3b_neutral_atom_pulse", f"{tier_dir}/f3b_neutral_atom_pulse{ext}"
    if sid in _F3A_NA_CORE_SOURCES:
        if modality == "structured_data":
            return "f3b_neutral_atom_pulse", f"{tier_dir}/f3b_neutral_atom_pulse{ext}"
        return "f3a_neutral_atom_core", f"{tier_dir}/f3a_neutral_atom_core{ext}"

    # 8. OpenQASM 3 / QIR spec: language specs -> F5 docs, AST/grammar code -> F2 compilers
    if sid == "openqasm3_and_qir_spec":
        if modality == "doc_markdown":
            return "f5_docs_papers_formal", f"{tier_dir}/f5_docs_papers_formal{ext}"
        return "f2_compilers_sdk_code", f"{tier_dir}/f2_compilers_sdk_code{ext}"

    # 9. F2 Compilers & SDK code
    if sid in _F2_COMPILER_SDK_SOURCES:
        return "f2_compilers_sdk_code", f"{tier_dir}/f2_compilers_sdk_code{ext}"

    # 10. F4 Verifiers & Simulators
    if sid in _F4_VERIFIER_SIM_SOURCES:
        return "f4_verifiers_simulators", f"{tier_dir}/f4_verifiers_simulators{ext}"

    # 11. F5 Docs / Papers / Formal
    if sid in _F5_DOCS_PAPERS_FORMAL_SOURCES or modality in ("doc_markdown", "paper_latex", "notebook"):
        return "f5_docs_papers_formal", f"{tier_dir}/f5_docs_papers_formal{ext}"

    return "f2_compilers_sdk_code", f"{tier_dir}/f2_compilers_sdk_code{ext}"


# ---------------------------------------------------------------------------
# Rule 12: Dual Anti-Leakage Firewall (`qco_scaling` eval_hashes + eval_isolated)
# ---------------------------------------------------------------------------

_QCO_ALLOWED_GATES: frozenset[str] = frozenset({"h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx", "cz"})
_QCO_Z_DIAG: frozenset[str] = frozenset({"z", "s", "sdg", "t", "tdg", "cz"})
_QCO_QREG_RE = re.compile(
    r"^(?:qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]|"
    r"qubit\s*\[\s*(\d+)\s*\]\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"qubit\s+([A-Za-z_][A-Za-z0-9_]*))\s*$"
)
_QCO_STMT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s+(.+)$")
_QCO_QARG_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[\s*(\d+)\s*\])?$")
_QCO_MAX_QUBITS = 64
_QCO_MAX_GATES = 5000


def _qco_angle_to_k8(theta: float) -> Optional[int]:
    """Convert angle in radians to exact multiple `k8` of `pi/4` (mod 8), or None if non-Clifford+T."""
    k = round(theta / (math.pi / 4.0))
    if abs(theta - k * (math.pi / 4.0)) > 1e-6:
        return None
    return int(k) % 8


def _qco_eval_angle(expr: str) -> Optional[float]:
    cleaned = expr.strip()
    if not re.fullmatch(r"[0-9eE.+\-*/()\s]*?(?:pi[0-9eE.+\-*/()\s]*)*", cleaned):
        return None
    try:
        return float(eval(cleaned, {"__builtins__": {}}, {"pi": math.pi}))
    except Exception:
        return None


def _qco_append_z8(gates: List[Tuple[str, Tuple[int, ...]]], q: int, k8: int) -> None:
    m = k8 % 8
    if m == 1:
        gates.append(("t", (q,)))
    elif m == 2:
        gates.append(("s", (q,)))
    elif m == 3:
        gates.extend([("s", (q,)), ("t", (q,))])
    elif m == 4:
        gates.append(("z", (q,)))
    elif m == 5:
        gates.extend([("z", (q,)), ("t", (q,))])
    elif m == 6:
        gates.append(("sdg", (q,)))
    elif m == 7:
        gates.append(("tdg", (q,)))


def _qco_append_y8(gates: List[Tuple[str, Tuple[int, ...]]], q: int, k8: int) -> None:
    m = k8 % 8
    if m == 0:
        return
    if m == 4:
        gates.append(("y", (q,)))
        return
    gates.extend([("sdg", (q,)), ("h", (q,))])
    _qco_append_z8(gates, q, m)
    gates.extend([("h", (q,)), ("s", (q,))])


def _qco_hashes_via_aug_verifier(qasm_text: str) -> Optional[Tuple[str, str]]:
    """Fallback exact QCO DSL hashing for custom gates / QASM 3.0 via `aug_verifier.qasm_to_dsl`."""
    if not qasm_text or len(qasm_text) > 65536:
        return None
    try:
        from .aug_verifier import (
            canonical_circuit_hash,
            parse_dsl,
            qasm_to_dsl,
            relabel_invariant_hash,
        )

        dsl = qasm_to_dsl(qasm_text, quantize_kpi4=False)
        circ = parse_dsl(dsl)
        if circ.n_qubits < 1 or circ.n_qubits > _QCO_MAX_QUBITS or len(circ.gates) > _QCO_MAX_GATES:
            return None
        return canonical_circuit_hash(circ), relabel_invariant_hash(circ)
    except Exception:
        return None


def _qco_append_ccz(gates: List[Tuple[str, Tuple[int, ...]]], a: int, b: int, c: int) -> None:
    gates.extend(
        [
            ("cx", (b, c)),
            ("tdg", (c,)),
            ("cx", (a, c)),
            ("t", (c,)),
            ("cx", (b, c)),
            ("tdg", (c,)),
            ("cx", (a, c)),
            ("t", (b,)),
            ("t", (c,)),
            ("cx", (a, b)),
            ("t", (a,)),
            ("tdg", (b,)),
            ("cx", (a, b)),
        ]
    )


def _qco_gates_commute(g1: Tuple[str, Tuple[int, ...]], g2: Tuple[str, Tuple[int, ...]]) -> bool:
    n1, q1 = g1
    n2, q2 = g2
    s1, s2 = set(q1), set(q2)
    if not (s1 & s2):
        return True
    if n1 in _QCO_Z_DIAG and n2 in _QCO_Z_DIAG:
        return True
    if n1 == "cx" and n2 in _QCO_Z_DIAG and q1[1] not in s2:
        return True
    if n2 == "cx" and n1 in _QCO_Z_DIAG and q2[1] not in s1:
        return True
    if n1 == "cx" and n2 == "x" and q2[0] == q1[1]:
        return True
    if n2 == "cx" and n1 == "x" and q1[0] == q2[1]:
        return True
    if n1 == "cx" and n2 == "cx":
        c1, t1 = q1
        c2, t2 = q2
        if (c1 == c2 and t1 != t2) or (t1 == t2 and c1 != c2) or (c1 == c2 and t1 == t2):
            return True
    return False


def _qco_canonical_topological(
    n_qubits: int,
    gates: Sequence[Tuple[str, Tuple[int, ...]]],
) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
    """Byte-for-byte match to `qco.dsl.canonical_topological_gates`."""
    m = len(gates)
    norm_gates = [
        (name, (qs[0], qs[1]) if (name == "cz" and qs[0] <= qs[1]) else ((qs[1], qs[0]) if name == "cz" else qs))
        for name, qs in gates
    ]
    if m <= 1:
        return tuple(norm_gates)

    adj: List[List[int]] = [[] for _ in range(m)]
    indeg = [0] * m
    last_on_qubit: List[List[int]] = [[] for _ in range(n_qubits)]
    for i, g in enumerate(norm_gates):
        deps: Set[int] = set()
        for q in g[1]:
            for prev in last_on_qubit[q]:
                if not _qco_gates_commute(norm_gates[prev], g):
                    deps.add(prev)
        for p in deps:
            adj[p].append(i)
            indeg[i] += 1
        for q in g[1]:
            if g[0] not in _QCO_Z_DIAG and g[0] != "cx" and g[0] != "x":
                last_on_qubit[q] = [i]
            else:
                last_on_qubit[q].append(i)

    heap: List[Tuple[str, Tuple[int, ...], int]] = []
    for i in range(m):
        if indeg[i] == 0:
            heapq.heappush(heap, (norm_gates[i][0], norm_gates[i][1], i))

    ordered: List[Tuple[str, Tuple[int, ...]]] = []
    while heap:
        _, _, idx = heapq.heappop(heap)
        ordered.append(norm_gates[idx])
        for nxt in adj[idx]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (norm_gates[nxt][0], norm_gates[nxt][1], nxt))
    return tuple(ordered)


def compute_qco_circuit_hashes(qasm_text: str) -> Optional[Tuple[str, str]]:
    """Compute `(canonical_hash, relabel_hash)` byte-for-byte compatible with `qco_scaling/benchmarks/v1/eval_hashes.json`.

    Returns `None` if the circuit exceeds `_QCO_MAX_QUBITS`/`_QCO_MAX_GATES` or uses continuous non-Clifford+T angles.
    """
    if not qasm_text or "OPENQASM" not in qasm_text:
        return None
    if len(qasm_text) > 250_000:
        return None

    cleaned_lines: List[str] = []
    for raw in qasm_text.splitlines():
        no_cmt = raw.split("//", 1)[0].strip()
        if no_cmt and not no_cmt.startswith("#"):
            cleaned_lines.append(no_cmt)
    joined = "\n".join(cleaned_lines)
    no_gate_defs = re.sub(r"\bgate\s+[A-Za-z_][A-Za-z0-9_]*[^{]*\{[^}]*\}", "", joined, flags=re.DOTALL)

    reg_offsets: Dict[str, Tuple[int, int]] = {}
    total_qubits = 0
    gates: List[Tuple[str, Tuple[int, ...]]] = []

    for raw_stmt in no_gate_defs.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        low = stmt.lower()
        if low.startswith(("openqasm", "include ", "creg ", "bit ", "bit[", "barrier", "id ", "measure ", "reset ")):
            continue
        if " = measure " in low:
            continue
        m_qreg = _QCO_QREG_RE.match(stmt)
        if m_qreg:
            if m_qreg.group(1):
                rname, rsize = m_qreg.group(1), int(m_qreg.group(2))
            elif m_qreg.group(3):
                rname, rsize = m_qreg.group(4), int(m_qreg.group(3))
            else:
                rname, rsize = m_qreg.group(5), 1
            reg_offsets[rname] = (total_qubits, rsize)
            total_qubits += rsize
            if total_qubits > _QCO_MAX_QUBITS:
                return None
            continue

        m_st = _QCO_STMT_RE.match(stmt)
        if not m_st:
            return None
        gname = m_st.group(1).lower()
        param_str = m_st.group(2)
        arg_str = m_st.group(3)

        qs: List[int] = []
        for tok in arg_str.split(","):
            tok = tok.strip()
            mq = _QCO_QARG_RE.match(tok)
            if not mq:
                return None
            rname = mq.group(1)
            ridx = int(mq.group(2)) if mq.group(2) is not None else 0
            if rname not in reg_offsets:
                return None
            base, size = reg_offsets[rname]
            if ridx < 0 or ridx >= size:
                return None
            qs.append(base + ridx)

        params: List[float] = []
        if param_str:
            for p_raw in param_str.split(","):
                if p_raw.strip():
                    val = _qco_eval_angle(p_raw)
                    if val is None:
                        return None
                    params.append(val)

        if gname == "cnot":
            gname = "cx"
        if gname == "u0":
            continue
        if gname in _QCO_ALLOWED_GATES:
            if (gname in ("cx", "cz") and len(qs) != 2) or (gname not in ("cx", "cz") and len(qs) != 1):
                return None
            if len(qs) == 2 and qs[0] == qs[1]:
                return None
            gates.append((gname, tuple(qs)))
        elif gname == "sx" and len(qs) == 1:
            q = qs[0]
            gates.extend([("sdg", (q,)), ("h", (q,)), ("sdg", (q,))])
        elif gname == "sxdg" and len(qs) == 1:
            q = qs[0]
            gates.extend([("s", (q,)), ("h", (q,)), ("s", (q,))])
        elif gname == "swap" and len(qs) == 2:
            a, b = qs
            gates.extend([("cx", (a, b)), ("cx", (b, a)), ("cx", (a, b))])
        elif gname == "cy" and len(qs) == 2:
            c, t = qs
            gates.extend([("sdg", (t,)), ("cx", (c, t)), ("s", (t,))])
        elif gname == "ccx" and len(qs) == 3:
            gates.append(("h", (qs[2],)))
            _qco_append_ccz(gates, qs[0], qs[1], qs[2])
            gates.append(("h", (qs[2],)))
        elif gname == "ccz" and len(qs) == 3:
            _qco_append_ccz(gates, qs[0], qs[1], qs[2])
        elif gname == "cswap" and len(qs) == 3:
            gates.append(("cx", (qs[2], qs[1])))
            gates.append(("h", (qs[2],)))
            _qco_append_ccz(gates, qs[0], qs[1], qs[2])
            gates.append(("h", (qs[2],)))
            gates.append(("cx", (qs[2], qs[1])))
        elif gname in ("rz", "p", "u1") and len(qs) == 1 and len(params) == 1:
            k8 = _qco_angle_to_k8(params[0])
            if k8 is None:
                return None
            _qco_append_z8(gates, qs[0], k8)
        elif gname == "rx" and len(qs) == 1 and len(params) == 1:
            k8 = _qco_angle_to_k8(params[0])
            if k8 is None:
                return None
            if k8 == 4:
                gates.append(("x", (qs[0],)))
            elif k8 != 0:
                gates.append(("h", (qs[0],)))
                _qco_append_z8(gates, qs[0], k8)
                gates.append(("h", (qs[0],)))
        elif gname == "ry" and len(qs) == 1 and len(params) == 1:
            k8 = _qco_angle_to_k8(params[0])
            if k8 is None:
                return None
            _qco_append_y8(gates, qs[0], k8)
        elif gname in ("u", "u3") and len(qs) == 1 and len(params) == 3:
            k_th = _qco_angle_to_k8(params[0])
            k_ph = _qco_angle_to_k8(params[1])
            k_lam = _qco_angle_to_k8(params[2])
            if k_th is None or k_ph is None or k_lam is None:
                return None
            _qco_append_z8(gates, qs[0], k_lam)
            _qco_append_y8(gates, qs[0], k_th)
            _qco_append_z8(gates, qs[0], k_ph)
        elif gname == "u2" and len(qs) == 1 and len(params) == 2:
            k_ph = _qco_angle_to_k8(params[0])
            k_lam = _qco_angle_to_k8(params[1])
            if k_ph is None or k_lam is None:
                return None
            _qco_append_z8(gates, qs[0], k_lam)
            _qco_append_y8(gates, qs[0], 2)
            _qco_append_z8(gates, qs[0], k_ph)
        elif gname in ("cp", "cu1") and len(qs) == 2 and len(params) == 1:
            k8 = _qco_angle_to_k8(params[0])
            if k8 is None or (k8 % 2) != 0:
                return None
            c, t = qs
            if k8 == 4:
                gates.append(("cz", (c, t)))
            elif k8 == 2:
                gates.extend([("t", (c,)), ("t", (t,)), ("cx", (c, t)), ("tdg", (t,)), ("cx", (c, t))])
            elif k8 == 6:
                gates.extend([("tdg", (c,)), ("tdg", (t,)), ("cx", (c, t)), ("t", (t,)), ("cx", (c, t))])
        elif gname in ("crz", "crx", "cry") and len(qs) == 2 and len(params) == 1:
            half_k8 = _qco_angle_to_k8(0.5 * params[0])
            if half_k8 is None:
                return None
            c, t = qs
            if half_k8:
                if gname == "crx":
                    gates.append(("h", (t,)))
                elif gname == "cry":
                    gates.extend([("sdg", (t,)), ("h", (t,))])
                _qco_append_z8(gates, t, half_k8)
                gates.append(("cx", (c, t)))
                _qco_append_z8(gates, t, (-half_k8) % 8)
                gates.append(("cx", (c, t)))
                if gname == "crx":
                    gates.append(("h", (t,)))
                elif gname == "cry":
                    gates.extend([("h", (t,)), ("s", (t,))])
        elif gname == "rzz" and len(qs) == 2 and len(params) == 1:
            k8 = _qco_angle_to_k8(params[0])
            if k8 is None:
                return None
            if k8:
                gates.append(("cx", (qs[0], qs[1])))
                _qco_append_z8(gates, qs[1], k8)
                gates.append(("cx", (qs[0], qs[1])))
        else:
            return _qco_hashes_via_aug_verifier(qasm_text)

        if len(gates) > _QCO_MAX_GATES:
            return None

    if total_qubits < 1:
        return None

    canon = _qco_canonical_topological(total_qubits, gates)
    payload_c = f"QUBITS {total_qubits}\n" + ";".join(
        f"{name} {' '.join(str(q) for q in qs)}" for name, qs in canon
    )
    canon_hash = hashlib.sha256(payload_c.encode("utf-8")).hexdigest()[:32]

    # Relabel-invariant hash (matching qco.dsl.relabel_invariant_hash)
    mapping: Dict[int, int] = {}
    remapped: List[Tuple[str, Tuple[int, ...]]] = []
    for name, qs in canon:
        nqs = tuple(mapping.setdefault(q, len(mapping)) for q in qs)
        if name == "cz" and nqs[0] > nqs[1]:
            nqs = (nqs[1], nqs[0])
        remapped.append((name, nqs))
    canon2 = _qco_canonical_topological(total_qubits, remapped)
    payload_r = f"QUBITS {total_qubits}\n" + ";".join(
        f"{name} {' '.join(str(q) for q in qs)}" for name, qs in canon2
    )
    relabel_hash = hashlib.sha256(payload_r.encode("utf-8")).hexdigest()[:32]
    return canon_hash, relabel_hash


def compute_structural_circuit_fingerprint(qasm_text: str, min_gates: int = 8) -> Optional[str]:
    """Layer-5 permutation-invariant structural QASM fingerprint (for any QASM2/3 circuit).

    Computes SHA256 over `(num_active_qubits, sorted_gate_multiset, sorted_qubit_degrees, canonical_depth_layers)`
    so qubit-relabeled copies of an eval circuit collide while distinct circuits stay disjoint.
    """
    if not qasm_text or "OPENQASM" not in qasm_text or len(qasm_text) > 500_000:
        return None
    cleaned_lines: List[str] = []
    for raw in qasm_text.splitlines():
        no_cmt = raw.split("//", 1)[0].strip()
        if no_cmt and not no_cmt.startswith("#"):
            cleaned_lines.append(no_cmt)
    joined = "\n".join(cleaned_lines)
    no_gate_defs = re.sub(r"\bgate\s+[A-Za-z_][A-Za-z0-9_]*[^{]*\{[^}]*\}", "", joined, flags=re.DOTALL)

    gate_hist: Counter[str] = Counter()
    qubit_deg: Counter[str] = Counter()
    qubit_layer: Dict[str, int] = {}
    layers: Dict[int, List[str]] = defaultdict(list)
    total_gates = 0

    for raw_stmt in no_gate_defs.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        low = stmt.lower()
        if low.startswith(
            ("openqasm", "include ", "qreg ", "creg ", "qubit", "bit", "barrier", "measure ", "reset ", "opaque ", "delay")
        ) or " = measure " in low:
            continue
        m = _QCO_STMT_RE.match(stmt)
        if not m:
            continue
        gname = m.group(1).lower()
        qargs = [tok.strip() for tok in m.group(3).split(",") if tok.strip()]
        if not qargs:
            continue
        total_gates += 1
        gate_hist[gname] += 1
        lvl = max((qubit_layer.get(q, 0) for q in qargs), default=0) + 1
        for q in qargs:
            qubit_deg[q] += 1
            qubit_layer[q] = lvl
        layers[lvl].append(f"{gname}/{len(qargs)}")

    if total_gates < min_gates:
        return None
    payload = {
        "n_active_qubits": len(qubit_deg),
        "gate_multiset": sorted(gate_hist.items()),
        "qubit_degrees": sorted(qubit_deg.values()),
        "layers": [sorted(layers[k]) for k in sorted(layers)],
    }
    return sha256_text(json.dumps(payload, separators=(",", ":")))


@dataclass
class QcoEvalHoldout:
    canonical_hashes: Set[str] = field(default_factory=set)
    relabel_hashes: Set[str] = field(default_factory=set)
    feynman_stems: Set[str] = field(default_factory=lambda: set(FEYNMAN_OOD_EVAL_STEMS))
    source_path: Optional[str] = None


def load_qco_eval_hashes(eval_hashes_path: Optional[Path]) -> QcoEvalHoldout:
    """Load `qco_scaling` locked `eval_hashes.json` (plus sibling `v1_eval.jsonl` Feynman stems if present)."""
    holdout = QcoEvalHoldout()
    if eval_hashes_path is None:
        return holdout
    p = Path(eval_hashes_path)
    if not p.is_file():
        raise FileNotFoundError(f"qco eval_hashes file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    holdout.canonical_hashes.update(str(x) for x in data.get("canonical_hashes", []))
    holdout.relabel_hashes.update(str(x) for x in data.get("relabel_hashes", []))
    for stem in data.get("feynman_stems", []):
        holdout.feynman_stems.add(str(stem).lower())
    holdout.source_path = str(p)

    # Also read Suite B Feynman stems from sibling `v1_eval.jsonl` if present
    sibling_eval = p.parent / "v1_eval.jsonl"
    if sibling_eval.is_file():
        try:
            with open(sibling_eval, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if str(obj.get("suite") or "").upper() == "B" or str(obj.get("tier") or "").lower() == "feynman":
                        alg = str(obj.get("algorithm") or "").strip().lower()
                        if alg:
                            holdout.feynman_stems.add(alg)
        except Exception:
            pass
    return holdout


_RE_QWALK = re.compile(r"qwalk", re.IGNORECASE)
_QWALK_CIRCUIT_SOURCES: frozenset[str] = frozenset(
    {"mqt_bench", "nwqbench", "feynman_circuits", "mnisq_circuits", "quspect_arxiv_circuits"}
)


class DualAntiLeakageFirewall:
    """Dual zero-leakage firewall checking `eval_hashes.json` + Feynman OOD + cleaned `eval_isolated/`."""

    def __init__(self, qco_holdout: QcoEvalHoldout) -> None:
        self.qco_holdout = qco_holdout
        self.eval_index = ContaminationIndex(ngram_size=13, min_ngram_hits=1, min_short_tokens=6)
        self._eval_struct_fps: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    def add_clean_eval_record(self, rec: Dict[str, Any]) -> None:
        self.eval_index.add_eval_record(rec)
        if str(rec.get("modality") or "") == "circuit_qasm":
            sfp = compute_structural_circuit_fingerprint(str(rec.get("text") or ""))
            if sfp:
                bucket = self._eval_struct_fps[sfp]
                if len(bucket) < 4:
                    bucket.append((str(rec.get("source_id") or ""), str(rec.get("id") or "")))

    def check_train_record(self, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return quarantine detail dict if contaminated, else None."""
        sid = str(rec.get("source_id") or "").lower()
        modality = str(rec.get("modality") or "")
        sp = str((rec.get("lineage") or {}).get("source_path") or "")
        text = str(rec.get("text") or "")

        # 1. NA-CompBench H01 `qwalk` holdout guard
        if modality == "circuit_qasm" or sid in _QWALK_CIRCUIT_SOURCES:
            if _RE_QWALK.search(sp):
                return {"reason": "holdout_qwalk_h01", "match_type": "qwalk_path"}

        # 2. Feynman OOD benchmark stem holdout
        if sid == "feynman_circuits" or (modality == "circuit_qasm" and "feynman" in sp.lower()):
            stem = feynman_stem(sp).lower()
            if stem in self.qco_holdout.feynman_stems:
                return {
                    "reason": "feynman_ood_eval_holdout",
                    "match_type": "feynman_stem",
                    "matched_stem": stem,
                }

        # 3. qco_scaling `eval_hashes.json` (canonical + relabel-invariant circuit hashes)
        if modality == "circuit_qasm" and (
            self.qco_holdout.canonical_hashes or self.qco_holdout.relabel_hashes
        ):
            hashes = compute_qco_circuit_hashes(text)
            if hashes is not None:
                ch, rh = hashes
                if ch in self.qco_holdout.canonical_hashes or rh in self.qco_holdout.relabel_hashes:
                    return {
                        "reason": "qco_eval_hash_match",
                        "match_type": "canonical_hash" if ch in self.qco_holdout.canonical_hashes else "relabel_hash",
                        "canonical_hash": ch,
                        "relabel_hash": rh,
                    }

        # 4. Cleaned `eval_isolated/` 4-layer decontamination index
        hit = self.eval_index.check_train_record(rec)
        if hit is not None:
            return {
                "reason": "eval_isolated_contamination",
                "match_types": hit.match_types,
                "matched_eval_sources": hit.matched_eval_sources,
                "matched_eval_ids": hit.matched_eval_ids[:5],
            }

        # 5. Layer-5 permutation-invariant structural QASM fingerprint against cleaned eval QASM
        if modality == "circuit_qasm" and self._eval_struct_fps:
            sfp = compute_structural_circuit_fingerprint(text)
            if sfp and sfp in self._eval_struct_fps:
                refs = self._eval_struct_fps[sfp]
                return {
                    "reason": "eval_isolated_structural_qasm_match",
                    "match_type": "layer5_permutation_invariant_qasm",
                    "matched_eval_sources": sorted({r[0] for r in refs}),
                    "matched_eval_ids": [r[1] for r in refs[:5]],
                }

        return None


# ---------------------------------------------------------------------------
# Record Mutation & Schema-Safe Helper Utilities
# ---------------------------------------------------------------------------


def _refresh_record_after_text_edit(
    rec: Dict[str, Any],
    new_text: str,
    *,
    reparse_qasm: bool = False,
) -> Dict[str, Any]:
    """Update text, char_count, est_tokens, sha256, and quality_signals while preserving schema validity."""
    out = copy.deepcopy(rec)
    old_sha = str(out.get("sha256") or "")
    old_qs = dict(out.get("quality_signals") or {})

    # Recompute text telemetry cleanly without altering secret redaction flags already recorded
    _, fresh_signals = clean_text_hygiene(new_text, scrub_secrets=False, collapse_blank_lines=False)
    for key in (
        "line_count",
        "avg_line_length",
        "max_line_length",
        "whitespace_ratio",
        "alnum_ratio",
        "has_mojibake",
        "mojibake_score",
        "pii_email_count",
    ):
        old_qs[key] = fresh_signals[key]
    old_qs["line_count"] = max(1, int(old_qs.get("line_count") or 1))
    old_qs["has_secret_match"] = bool(old_qs.get("has_secret_match", False))

    if reparse_qasm and str(out.get("modality") or "") == "circuit_qasm":
        _, qmeta = parse_qasm(new_text, strip_comments=True)
        old_qs["qasm_meta"] = qmeta

    out["text"] = new_text
    out["char_count"] = len(new_text)
    out["est_tokens"] = max(1, estimate_tokens(new_text, modality=str(out.get("modality") or "doc_markdown")))
    out["sha256"] = sha256_text(new_text)
    out["quality_signals"] = old_qs

    lin = dict(out.get("lineage") or {})
    if old_sha and old_sha != out["sha256"]:
        lin.setdefault("v1_sha256", old_sha)
    lin["v2_refiner_version"] = V2_REFINER_VERSION
    out["lineage"] = lin
    return out


def _annotate_quarantine_record(
    rec: Dict[str, Any],
    *,
    quarantine_bucket: str,
    reason: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a 100% schema-valid copy of `rec` carrying quarantine provenance inside `quality_signals`."""
    out = copy.deepcopy(rec)
    qs = dict(out.get("quality_signals") or {})
    q_info: Dict[str, Any] = {
        "bucket": quarantine_bucket,
        "reason": reason,
        "v2_refiner_version": V2_REFINER_VERSION,
    }
    if details:
        q_info["details"] = details
    qs["v2_quarantine"] = q_info
    out["quality_signals"] = qs
    return out


def _assert_schema_valid(rec: Dict[str, Any], context: str) -> None:
    errors, _ = validate_record_schema(rec, strict_license=False)
    if errors:
        raise RuntimeError(
            f"V2 schema violation ({context}) on id={rec.get('id')!r} source={rec.get('source_id')!r}: {errors}"
        )


def _resolve_v1_final_root(v1_root: Path) -> Path:
    """Accept either `<workspace>` (with `final/` subdir) or `<workspace>/final` directly."""
    v1_root = Path(v1_root)
    if (v1_root / "final").is_dir():
        return v1_root / "final"
    if any((v1_root / b).is_dir() for b in ("train_tier1_permissive", "train_tier2_research", "eval_isolated")):
        return v1_root
    raise FileNotFoundError(
        f"Could not find V1 split directories (`train_tier1_permissive`, `train_tier2_research`, `eval_isolated`) under {v1_root}"
    )


def _discover_v1_sources(final_root: Path, bucket: str) -> List[Tuple[str, List[Path]]]:
    """Discover `(source_id, shard_files)` under `final/<bucket>/`, supporting both dir-per-source and flat shards."""
    bdir = final_root / bucket
    if not bdir.is_dir():
        return []
    found: List[Tuple[str, List[Path]]] = []
    # 1. Standard V1 layout: `final/<bucket>/<source_id>/records.jsonl.zst`
    for child in sorted(bdir.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_dir():
            shards = find_record_files(child)
            if shards:
                found.append((child.name, shards))
        elif child.is_file() and child.name.lower().endswith((".jsonl", ".jsonl.gz", ".jsonl.zst")):
            stem = child.name
            for suf in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
                if stem.lower().endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            found.append((stem, [child]))
    return found


class _ShardWriterPool:
    """Lazy atomic writer pool for `.jsonl.zst` outputs with dry-run support and exact stats tracking."""

    def __init__(self, root_dir: Path, *, dry_run: bool = False) -> None:
        self.root_dir = Path(root_dir)
        self.dry_run = dry_run
        self._writers: Dict[str, AtomicJsonlWriter] = {}
        self.counts: Dict[str, int] = defaultdict(int)
        self.tokens: Dict[str, int] = defaultdict(int)
        self.written_stats: Dict[str, Dict[str, Any]] = {}

    def write(self, rel_path: str, record: Dict[str, Any]) -> None:
        _assert_schema_valid(record, rel_path)
        self.counts[rel_path] += 1
        self.tokens[rel_path] += int(record.get("est_tokens") or 0)
        if self.dry_run:
            return
        writer = self._writers.get(rel_path)
        if writer is None:
            full_path = self.root_dir / rel_path
            writer = AtomicJsonlWriter(full_path)
            writer.__enter__()
            self._writers[rel_path] = writer
        writer.write(record)

    def close(self, exc_info: Tuple[Any, Any, Any] = (None, None, None)) -> None:
        for rel_path in sorted(self._writers.keys()):
            w = self._writers[rel_path]
            w.__exit__(*exc_info)
            if exc_info[0] is None and w.stats is not None:
                self.written_stats[rel_path] = {
                    "record_count": w.stats.record_count,
                    "est_tokens": self.tokens[rel_path],
                    "byte_size": w.stats.byte_size,
                    "sha256": w.stats.sha256,
                }
        self._writers.clear()


# ---------------------------------------------------------------------------
# Main End-to-End V2 Refiner Runner
# ---------------------------------------------------------------------------


def _select_representative_indices(n: int, limit: int) -> Set[int]:
    """Deterministically select `min(n, limit)` evenly spaced indices covering `[0, n-1]`."""
    if n <= limit:
        return set(range(n))
    if limit <= 1:
        return {0}
    return {int(round(i * (n - 1) / (limit - 1))) for i in range(limit)}


def _process_single_train_record(
    rec: Dict[str, Any],
    *,
    v1_tier: str,
    firewall: DualAntiLeakageFirewall,
    ext: str,
    writer_pool: _ShardWriterPool,
    source_stats: Dict[str, Dict[str, Any]],
    bucket_stats: Dict[str, Dict[str, int]],
    quarantine_stats: Dict[str, Dict[str, int]],
    transform_stats: Counter[str],
) -> None:
    """Apply Rules 1–12 to one training record (after per-source pre-grouping like Feynman/Qualtran)."""
    sid = str(rec.get("source_id") or "")
    sstat = source_stats[sid]
    orig_tokens = int(rec.get("est_tokens") or 0)

    def _quarantine(
        q_bucket: str,
        reason: str,
        details: Optional[Dict[str, Any]] = None,
        *,
        strip_qiskit_2x: bool = False,
    ) -> None:
        base_rec = strip_erroneous_qiskit_2x_tag(rec) if strip_qiskit_2x else rec
        q_rec = _annotate_quarantine_record(base_rec, quarantine_bucket=q_bucket, reason=reason, details=details)
        q_rel = f"quarantine_v2/{q_bucket}{ext}"
        writer_pool.write(q_rel, q_rec)
        sstat["v2_quarantined"] += 1
        sstat["quarantine_reasons"][reason] = sstat["quarantine_reasons"].get(reason, 0) + 1
        qentry = quarantine_stats.setdefault(q_bucket, {"records": 0, "est_tokens": 0})
        qentry["records"] += 1
        qentry["est_tokens"] += orig_tokens

    # Rule 1: neura_parse template slop
    slop, slop_reason = is_neura_parse_slop(rec)
    if slop:
        _quarantine("neura_slop", slop_reason)
        return

    # Rule 2: dasatom random QV & two_local_random
    is_rand, rand_reason = is_random_circuit_noise(rec)
    if is_rand:
        _quarantine("random_circuits", rand_reason)
        return

    # Rule 6: originq_qpanda2_qpanda3 ThirdParty / UCI CSV / GBK mojibake / secrets
    oq_bad, oq_reason = check_originq_defect(rec)
    if oq_bad:
        _quarantine("originq_thirdparty_noise", oq_reason)
        return

    # Rule 9 (early guard): legacy Qiskit 0.x / Terra 0.xx release notes -> qiskit_0x_leaks (NEVER tagged qiskit==2.x)
    is_q0x_rn, q0x_rn_reason = is_qiskit_0x_release_note(rec)
    if is_q0x_rn:
        _quarantine("qiskit_0x_leaks", q0x_rn_reason, strip_qiskit_2x=True)
        return

    # Rule 7 (part A): qiskit_transpiler_migration_docs versioned 2.0..2.5 duplicates & legacy 1.x release notes
    q_dup, q_dup_reason = is_qiskit_versioned_api_dup(rec)
    if q_dup:
        _quarantine(
            "qiskit_version_dups",
            q_dup_reason,
            strip_qiskit_2x=(q_dup_reason == "qiskit_legacy_1x_release_note"),
        )
        return

    # Rule 8A: ucla_vast_zac giant/truncated *_transpiled_code.json dumps
    zac_bad, zac_reason = is_zac_transpiled_dump(rec)
    if zac_bad:
        _quarantine("zac_truncated_json", zac_reason)
        return

    # Rule 8B: ucla_vast_zac runtime timing logs -> quarantine_v2/zac_runtime_logs.jsonl.zst
    zac_time, zac_time_reason = is_zac_runtime_timing_log(rec)
    if zac_time:
        _quarantine("zac_runtime_logs", zac_time_reason)
        return

    # Rule 10A: repo boilerplate & Reno YAML flood + Cirq raw HTML + QuTrunk RST stubs
    is_bp, bp_reason = is_repo_boilerplate_or_reno(rec)
    if is_bp:
        _quarantine("boilerplate_reno", bp_reason)
        return

    # Rule 10B: short config/build/version/doc stubs -> quarantine_v2/short_config_stubs.jsonl.zst
    is_stub, stub_reason = is_short_config_or_doc_stub(rec)
    if is_stub:
        _quarantine("short_config_stubs", stub_reason)
        return

    # Rule 11 (part A): LaTeX preamble/macro/TikZ/drawer/shell/declaration noise
    is_ltx_noise, ltx_reason = is_latex_noise(rec)
    if is_ltx_noise:
        _quarantine("latex_noise", ltx_reason)
        return

    # Rule 11 (part D): quspect_arxiv_circuits rejected review logs
    if is_quspect_rejected_review(rec):
        _quarantine("quspect_rejected", "quspect_decision_reject")
        return

    # Rule 11 (part E): pennylane_datasets KetGPT safety guard
    if sid == "pennylane_datasets" and "ketgpt" in str((rec.get("lineage") or {}).get("source_path") or "").lower():
        _quarantine("boilerplate_reno", "pennylane_ketgpt_agpl_excluded")
        return

    # Now apply in-place text refinements (Rules 3, 7B, 9A, 10C, 11A2, 11E, 11F) on a clean copy
    cur = copy.deepcopy(rec)
    text_changed = False
    reparse_qasm = False

    # Rule 9A: strip stale notebook outputs BEFORE checking strict 0.x leaks
    if sid == "qiskit_textbook_and_quantumkatas" and str(cur.get("modality") or "") == "notebook":
        cleaned_nb, nb_changed = strip_textbook_stale_outputs(str(cur.get("text") or ""))
        if nb_changed:
            if not cleaned_nb.strip():
                _quarantine("qiskit_0x_leaks", "textbook_empty_after_stale_output_strip")
                return
            cur = _refresh_record_after_text_edit(cur, cleaned_nb)
            transform_stats["textbook_stale_outputs_stripped"] += 1
            text_changed = True

    # Rule 9B: strict legacy Qiskit 0.x train leak filter (preserving explicit is_migration_guide=True)
    q0x_hits = detect_strict_qiskit_0x_leak(cur)
    if q0x_hits:
        _quarantine(
            "qiskit_0x_leaks",
            "strict_qiskit_0x_leak",
            details={"patterns": q0x_hits},
            strip_qiskit_2x=True,
        )
        return

    # Rule 7B: strip raw MDX/JSX tags in qiskit_transpiler_migration_docs
    if sid == "qiskit_transpiler_migration_docs":
        mdx_clean, mdx_changed = strip_mdx_jsx_tags(str(cur.get("text") or ""))
        if mdx_changed:
            if not mdx_clean.strip():
                _quarantine("qiskit_version_dups", "qiskit_empty_after_mdx_strip")
                return
            cur = _refresh_record_after_text_edit(cur, mdx_clean)
            transform_stats["qiskit_mdx_stripped"] += 1
            text_changed = True

    # Rule 11A2: strip residual LaTeX figure/layout/preamble noise cleanly (preserving math & prose)
    sp_ltx_low = str((cur.get("lineage") or {}).get("source_path") or "").split("#", 1)[0].lower()
    if str(cur.get("modality") or "") == "paper_latex" or sp_ltx_low.endswith(".tex"):
        ltx_clean, ltx_changed = clean_arxiv_latex_noise(str(cur.get("text") or ""))
        if ltx_changed:
            cleaned_body = strip_synthetic_header(ltx_clean).strip()
            has_struct_or_math = bool(
                _RE_LATEX_STRUCT.search(cleaned_body)
                or _RE_LATEX_PRESERVE_MATH_OR_TAB_CUE.search(cleaned_body)
            )
            prose_w = _strip_latex_commands_for_prose_count(cleaned_body)
            if not cleaned_body or (not has_struct_or_math and (len(cleaned_body) < 120 or prose_w < 30)):
                _quarantine("latex_noise", "latex_figure_or_preamble_only_after_strip")
                return
            cur = _refresh_record_after_text_edit(cur, ltx_clean)
            transform_stats["arxiv_latex_noise_stripped"] += 1
            text_changed = True

    # Rule 10C: format noise cleanup (README HTML logo blocks & Sphinx RST directives; code blocks intact)
    if str(cur.get("modality") or "") in ("doc_markdown", "notebook"):
        html_clean, html_changed = strip_html_logo_blocks(str(cur.get("text") or ""))
        if html_changed:
            if not strip_synthetic_header(html_clean).strip():
                _quarantine("short_config_stubs", "empty_after_html_logo_strip")
                return
            cur = _refresh_record_after_text_edit(cur, html_clean)
            transform_stats["html_logo_blocks_stripped"] += 1
            text_changed = True

        rst_clean, rst_changed = normalize_sphinx_rst_directives(str(cur.get("text") or ""))
        if rst_changed:
            if not strip_synthetic_header(rst_clean).strip():
                _quarantine("short_config_stubs", "empty_after_rst_normalize")
                return
            cur = _refresh_record_after_text_edit(cur, rst_clean)
            transform_stats["sphinx_rst_directives_normalized"] += 1
            text_changed = True

    # Rule 3: fix syntax-breaking `# [...]` headers across all languages
    new_text, hdr_changed, hdr_actions = rewrite_header_for_language(cur)
    if hdr_changed:
        if not new_text.strip():
            _quarantine("boilerplate_reno", "empty_after_header_strip")
            return
        if hdr_actions.get("header_prefix_rewritten"):
            transform_stats[f"header_prefix:{hdr_actions['header_prefix_rewritten']}"] += 1
        if hdr_actions.get("header_shortened"):
            transform_stats["header_shortened_le120"] += 1
        if hdr_actions.get("stripped_structured_header"):
            transform_stats["header_stripped_structured"] += 1
        if hdr_actions.get("stripped_compiler_header_non_quantum"):
            transform_stats["header_stripped_non_quantum_script"] += 1
        # Only re-parse QASM when qasm_meta missing or had syntax_errors from `#` header
        qmeta_existing = (cur.get("quality_signals") or {}).get("qasm_meta")
        need_reparse = (
            str(cur.get("modality") or "") == "circuit_qasm"
            and (not isinstance(qmeta_existing, dict) or not qmeta_existing.get("syntax_valid", True))
        )
        cur = _refresh_record_after_text_edit(cur, new_text, reparse_qasm=need_reparse)
        text_changed = True

    # Rule 11E: normalize pennylane_datasets license to CC-BY-SA-4.0 (0 KetGPT)
    if sid == "pennylane_datasets":
        raw_lic = str(cur.get("license") or "")
        if raw_lic != "CC-BY-SA-4.0":
            lin = dict(cur.get("lineage") or {})
            lin["v1_raw_license"] = raw_lic
            cur["lineage"] = lin
            cur["license"] = "CC-BY-SA-4.0"
            transform_stats["pennylane_license_normalized"] += 1

    # Rule 11F: tag deepmind_formal_quantum files containing `sorry`
    if sid == "deepmind_formal_quantum":
        sp_low = str((cur.get("lineage") or {}).get("source_path") or "").lower()
        if sp_low.endswith(".lean") or str(cur.get("language") or "").lower() in ("lean", "lean4"):
            has_sorry = detect_lean_sorry(str(cur.get("text") or ""))
            qs = dict(cur.get("quality_signals") or {})
            qs["has_sorry"] = has_sorry
            cur["quality_signals"] = qs
            if has_sorry:
                transform_stats["deepmind_lean_has_sorry"] += 1

    # Rule 12 (part C): Dual Anti-Leakage Firewall (eval_hashes.json + Feynman OOD + cleaned eval_isolated)
    contam_hit = firewall.check_train_record(cur)
    if contam_hit is not None:
        _quarantine("v2_decontam", str(contam_hit.get("reason") or "v2_decontam_hit"), details=contam_hit)
        return

    # Rule 11B: Reclaim clean CC-BY-4.0 arXiv papers into Tier-1
    resolved_tier = v1_tier
    if sid == "arxiv_quant_ph_compilation_papers":
        lic = str(cur.get("license") or "").strip()
        if lic.lower() == "cc-by-4.0" or classify_license_tier(lic) == "tier1_permissive":
            resolved_tier = "tier1_permissive"
            qs = dict(cur.get("quality_signals") or {})
            qs["v2_reclaimed_tier1"] = True
            cur["quality_signals"] = qs
            transform_stats["arxiv_ccby4_reclaimed_tier1"] += 1
        else:
            resolved_tier = "tier2_research"

    # Rule 12 (part B): Tag QASM difficulty metadata
    if str(cur.get("modality") or "") == "circuit_qasm":
        diff_meta = compute_qasm_difficulty_meta(cur)
        qs = dict(cur.get("quality_signals") or {})
        qs["qasm_difficulty"] = diff_meta
        for dk, dv in diff_meta.items():
            qs[dk] = dv
        cur["quality_signals"] = qs

    # Rule 12 (part A): Semantic bucket tagging & length stratification (>32K QASM -> long_context_circuits)
    v2_bucket, rel_subpath = classify_v2_bucket(cur, resolved_tier=resolved_tier, ext=ext)
    qs = dict(cur.get("quality_signals") or {})
    qs["v2_bucket"] = v2_bucket
    qs["v2_tier"] = resolved_tier
    cur["quality_signals"] = qs

    lin = dict(cur.get("lineage") or {})
    lin["v2_refiner_version"] = V2_REFINER_VERSION
    cur["lineage"] = lin

    out_rel = f"base/{rel_subpath}"
    writer_pool.write(out_rel, cur)

    if v2_bucket == "long_context_circuits":
        sstat["v2_long_context"] += 1
    else:
        sstat["v2_base_kept"] += 1
    sstat["v2_est_tokens_kept"] += int(cur.get("est_tokens") or 0)
    b_key = f"{resolved_tier}:{v2_bucket}"
    bentry = bucket_stats.setdefault(b_key, {"records": 0, "est_tokens": 0})
    bentry["records"] += 1
    bentry["est_tokens"] += int(cur.get("est_tokens") or 0)


def run_v2_refiner(
    v1_root: Path,
    v2_root: Path,
    *,
    qco_eval_hashes: Optional[Path] = None,
    dry_run: bool = False,
    compression: str = "zst",
) -> Dict[str, Any]:
    """Execute the full 12-rule V1->V2 corpus refinement pipeline with strict conservation checks."""
    final_root = _resolve_v1_final_root(Path(v1_root))
    v2_root = Path(v2_root)
    ext = compression_extension(compression)

    qco_holdout = load_qco_eval_hashes(qco_eval_hashes)
    firewall = DualAntiLeakageFirewall(qco_holdout)

    writer_pool = _ShardWriterPool(v2_root, dry_run=dry_run)
    source_stats: Dict[str, Dict[str, Any]] = {}
    bucket_stats: Dict[str, Dict[str, int]] = {}
    quarantine_stats: Dict[str, Dict[str, int]] = {}
    transform_stats: Counter[str] = Counter()

    def _init_source_stat(sid: str, v1_bucket: str) -> Dict[str, Any]:
        return source_stats.setdefault(
            sid,
            {
                "v1_bucket": v1_bucket,
                "v1_in": 0,
                "v1_est_tokens": 0,
                "v2_base_kept": 0,
                "v2_long_context": 0,
                "v2_eval_stress": 0,
                "v2_quarantined": 0,
                "v2_est_tokens_kept": 0,
                "quarantine_reasons": {},
            },
        )

    exc_info: Tuple[Any, Any, Any] = (None, None, None)
    try:
        # ------------------------------------------------------------------
        # PASS 1: Clean `eval_isolated/` FIRST and populate DualAntiLeakageFirewall
        # ------------------------------------------------------------------
        seen_eval_keys: Dict[str, Set[str]] = {}
        for sid, shards in _discover_v1_sources(final_root, "eval_isolated"):
            sstat = _init_source_stat(sid, "eval_isolated")
            for shard in shards:
                for _, rec in iter_jsonl(shard):
                    sstat["v1_in"] += 1
                    sstat["v1_est_tokens"] += int(rec.get("est_tokens") or 0)
                    dest, reason = classify_eval_record(rec, seen_eval_keys)

                    if dest == "eval_aux":
                        q_rec = _annotate_quarantine_record(rec, quarantine_bucket="eval_aux", reason=reason)
                        writer_pool.write(f"quarantine_v2/eval_aux{ext}", q_rec)
                        sstat["v2_quarantined"] += 1
                        sstat["quarantine_reasons"][reason] = sstat["quarantine_reasons"].get(reason, 0) + 1
                        qentry = quarantine_stats.setdefault("eval_aux", {"records": 0, "est_tokens": 0})
                        qentry["records"] += 1
                        qentry["est_tokens"] += int(rec.get("est_tokens") or 0)
                        continue

                    out_rec = copy.deepcopy(rec)
                    # Tag QASM difficulty metadata on eval QASM too
                    if str(out_rec.get("modality") or "") == "circuit_qasm":
                        diff_meta = compute_qasm_difficulty_meta(out_rec)
                        qs = dict(out_rec.get("quality_signals") or {})
                        qs["qasm_difficulty"] = diff_meta
                        for dk, dv in diff_meta.items():
                            qs[dk] = dv
                        out_rec["quality_signals"] = qs

                    qs = dict(out_rec.get("quality_signals") or {})
                    qs["v2_eval_split"] = dest
                    qs["v2_eval_reason"] = reason
                    out_rec["quality_signals"] = qs
                    lin = dict(out_rec.get("lineage") or {})
                    lin["v2_refiner_version"] = V2_REFINER_VERSION
                    out_rec["lineage"] = lin

                    if dest == "eval_isolated_stress":
                        rel_out = f"base/eval_isolated_stress/{sid}_stress{ext}"
                        writer_pool.write(rel_out, out_rec)
                        sstat["v2_eval_stress"] += 1
                    else:
                        rel_out = f"base/eval_isolated/{sid}{ext}"
                        writer_pool.write(rel_out, out_rec)
                        sstat["v2_base_kept"] += 1
                    sstat["v2_est_tokens_kept"] += int(out_rec.get("est_tokens") or 0)

                    # Index EVERY clean eval & stress benchmark item in the anti-leakage firewall
                    firewall.add_clean_eval_record(out_rec)

                    bentry = bucket_stats.setdefault(f"{dest}:{sid}", {"records": 0, "est_tokens": 0})
                    bentry["records"] += 1
                    bentry["est_tokens"] += int(out_rec.get("est_tokens") or 0)

        # ------------------------------------------------------------------
        # PASS 2: Process `train_tier1_permissive` & `train_tier2_research`
        # ------------------------------------------------------------------
        for v1_bucket, v1_tier in (
            ("train_tier1_permissive", "tier1_permissive"),
            ("train_tier2_research", "tier2_research"),
        ):
            for sid, shards in _discover_v1_sources(final_root, v1_bucket):
                sstat = _init_source_stat(sid, v1_bucket)

                # Special per-source grouping A: Rule 5 `feynman_circuits` cross-format pairing
                if sid == "feynman_circuits":
                    feynman_recs: List[Dict[str, Any]] = []
                    for shard in shards:
                        for _, rec in iter_jsonl(shard):
                            sstat["v1_in"] += 1
                            sstat["v1_est_tokens"] += int(rec.get("est_tokens") or 0)
                            feynman_recs.append(rec)

                    qasm_by_stem: Dict[str, Dict[str, Any]] = {}
                    for r in feynman_recs:
                        sp = str((r.get("lineage") or {}).get("source_path") or "")
                        if sp.lower().endswith(".qasm"):
                            qasm_by_stem[feynman_stem(sp).lower()] = r

                    processed_feynman: List[Dict[str, Any]] = []
                    for r in feynman_recs:
                        sp = str((r.get("lineage") or {}).get("source_path") or "")
                        if sp.lower().endswith(".qc"):
                            stem_l = feynman_stem(sp).lower()
                            if stem_l in qasm_by_stem:
                                # Attach `.qc` companion metadata onto the matching `.qasm` record
                                target = qasm_by_stem[stem_l]
                                st = dict(target.get("structured") or {}) if isinstance(target.get("structured"), dict) else {}
                                st["feynman_qc_companion"] = {
                                    "qc_source_path": sp,
                                    "qc_id": r.get("id"),
                                    "qc_sha256": r.get("sha256"),
                                    "qc_adapter_meta": (r.get("quality_signals") or {}).get("adapter_meta"),
                                }
                                target["structured"] = st
                                q_rec = _annotate_quarantine_record(
                                    r,
                                    quarantine_bucket="feynman_dups",
                                    reason="feynman_duplicate_qc_pair",
                                    details={"kept_qasm_stem": stem_l, "kept_qasm_id": target.get("id")},
                                )
                                writer_pool.write(f"quarantine_v2/feynman_dups{ext}", q_rec)
                                sstat["v2_quarantined"] += 1
                                sstat["quarantine_reasons"]["feynman_duplicate_qc_pair"] = (
                                    sstat["quarantine_reasons"].get("feynman_duplicate_qc_pair", 0) + 1
                                )
                                qentry = quarantine_stats.setdefault("feynman_dups", {"records": 0, "est_tokens": 0})
                                qentry["records"] += 1
                                qentry["est_tokens"] += int(r.get("est_tokens") or 0)
                                continue

                            # Lone `.qc`-only record (e.g., `fprenorm.qc`) -> convert to pure OpenQASM 2.0
                            pure_qasm, qc_meta = convert_feynman_qc_record_to_qasm2(r)
                            if pure_qasm:
                                converted = _refresh_record_after_text_edit(r, pure_qasm, reparse_qasm=True)
                                st = dict(converted.get("structured") or {}) if isinstance(converted.get("structured"), dict) else {}
                                st["feynman_qc_meta"] = qc_meta
                                converted["structured"] = st
                                converted["modality"] = "circuit_qasm"
                                converted["language"] = "openqasm2"
                                transform_stats["feynman_qc_converted_to_qasm2"] += 1
                                processed_feynman.append(converted)
                            else:
                                q_rec = _annotate_quarantine_record(
                                    r, quarantine_bucket="feynman_dups", reason="feynman_qc_conversion_failed"
                                )
                                writer_pool.write(f"quarantine_v2/feynman_dups{ext}", q_rec)
                                sstat["v2_quarantined"] += 1
                                sstat["quarantine_reasons"]["feynman_qc_conversion_failed"] = (
                                    sstat["quarantine_reasons"].get("feynman_qc_conversion_failed", 0) + 1
                                )
                                qentry = quarantine_stats.setdefault("feynman_dups", {"records": 0, "est_tokens": 0})
                                qentry["records"] += 1
                                qentry["est_tokens"] += int(r.get("est_tokens") or 0)
                        else:
                            processed_feynman.append(r)

                    for r in processed_feynman:
                        _process_single_train_record(
                            r,
                            v1_tier=v1_tier,
                            firewall=firewall,
                            ext=ext,
                            writer_pool=writer_pool,
                            source_stats=source_stats,
                            bucket_stats=bucket_stats,
                            quarantine_stats=quarantine_stats,
                            transform_stats=transform_stats,
                        )
                    continue

                # Special per-source grouping B: Rule 11C `google_qualtran` CSV explosion cap (<=20 rows)
                if sid == "google_qualtran":
                    csv_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                    for shard in shards:
                        for _, rec in iter_jsonl(shard):
                            sstat["v1_in"] += 1
                            sstat["v1_est_tokens"] += int(rec.get("est_tokens") or 0)
                            sp = str((rec.get("lineage") or {}).get("source_path") or "")
                            base_sp = sp.split("#", 1)[0]
                            if (
                                "cultivation_simulation_summary.csv" in base_sp.lower()
                                or (str(rec.get("modality") or "") == "structured_data" and base_sp.lower().endswith(".csv"))
                            ):
                                csv_groups[base_sp].append(rec)
                            else:
                                _process_single_train_record(
                                    rec,
                                    v1_tier=v1_tier,
                                    firewall=firewall,
                                    ext=ext,
                                    writer_pool=writer_pool,
                                    source_stats=source_stats,
                                    bucket_stats=bucket_stats,
                                    quarantine_stats=quarantine_stats,
                                    transform_stats=transform_stats,
                                )

                    for csv_path, rows in sorted(csv_groups.items()):
                        total_rows = len(rows)
                        keep_idxs = _select_representative_indices(total_rows, QUALTRAN_CSV_KEEP_LIMIT)
                        for idx, row_rec in enumerate(rows):
                            if idx in keep_idxs:
                                enriched = copy.deepcopy(row_rec)
                                st = dict(enriched.get("structured") or {}) if isinstance(enriched.get("structured"), dict) else {}
                                st["csv_summary_cap"] = {
                                    "csv_path": csv_path,
                                    "total_rows": total_rows,
                                    "kept_representative_rows": len(keep_idxs),
                                    "selected_row_ordinal": idx,
                                }
                                enriched["structured"] = st
                                transform_stats["qualtran_csv_representative_kept"] += 1
                                _process_single_train_record(
                                    enriched,
                                    v1_tier=v1_tier,
                                    firewall=firewall,
                                    ext=ext,
                                    writer_pool=writer_pool,
                                    source_stats=source_stats,
                                    bucket_stats=bucket_stats,
                                    quarantine_stats=quarantine_stats,
                                    transform_stats=transform_stats,
                                )
                            else:
                                q_rec = _annotate_quarantine_record(
                                    row_rec,
                                    quarantine_bucket="csv_explosion",
                                    reason="qualtran_csv_row_explosion",
                                    details={"csv_path": csv_path, "total_rows": total_rows, "keep_limit": QUALTRAN_CSV_KEEP_LIMIT},
                                )
                                writer_pool.write(f"quarantine_v2/csv_explosion{ext}", q_rec)
                                sstat["v2_quarantined"] += 1
                                sstat["quarantine_reasons"]["qualtran_csv_row_explosion"] = (
                                    sstat["quarantine_reasons"].get("qualtran_csv_row_explosion", 0) + 1
                                )
                                qentry = quarantine_stats.setdefault("csv_explosion", {"records": 0, "est_tokens": 0})
                                qentry["records"] += 1
                                qentry["est_tokens"] += int(row_rec.get("est_tokens") or 0)
                    continue

                # Standard streaming path for all remaining training sources
                for shard in shards:
                    for _, rec in iter_jsonl(shard):
                        sstat["v1_in"] += 1
                        sstat["v1_est_tokens"] += int(rec.get("est_tokens") or 0)
                        _process_single_train_record(
                            rec,
                            v1_tier=v1_tier,
                            firewall=firewall,
                            ext=ext,
                            writer_pool=writer_pool,
                            source_stats=source_stats,
                            bucket_stats=bucket_stats,
                            quarantine_stats=quarantine_stats,
                            transform_stats=transform_stats,
                        )
    except Exception:
        exc_info = sys.exc_info()
        raise
    finally:
        writer_pool.close(exc_info)

    # ------------------------------------------------------------------
    # STRICT 100% RECORD CONSERVATION ASSERTION (delta == 0 per source!)
    # ------------------------------------------------------------------
    total_v1_in = 0
    total_v2_base_kept = 0
    total_v2_long_context = 0
    total_v2_eval_stress = 0
    total_v2_quarantined = 0
    conservation_per_source: Dict[str, Dict[str, int]] = {}
    conservation_violations: List[str] = []

    for sid, st in sorted(source_stats.items()):
        v1_in = st["v1_in"]
        v2_sum = st["v2_base_kept"] + st["v2_long_context"] + st["v2_eval_stress"] + st["v2_quarantined"]
        delta = v1_in - v2_sum
        st["conservation_delta"] = delta
        conservation_per_source[sid] = {
            "v1_in": v1_in,
            "v2_base_kept": st["v2_base_kept"],
            "v2_long_context": st["v2_long_context"],
            "v2_eval_stress": st["v2_eval_stress"],
            "v2_quarantined": st["v2_quarantined"],
            "delta": delta,
        }
        if delta != 0:
            conservation_violations.append(f"{sid}: v1_in={v1_in} != v2_sum={v2_sum} (delta={delta})")
        total_v1_in += v1_in
        total_v2_base_kept += st["v2_base_kept"]
        total_v2_long_context += st["v2_long_context"]
        total_v2_eval_stress += st["v2_eval_stress"]
        total_v2_quarantined += st["v2_quarantined"]

    global_delta = total_v1_in - (
        total_v2_base_kept + total_v2_long_context + total_v2_eval_stress + total_v2_quarantined
    )
    if conservation_violations or global_delta != 0:
        raise RuntimeError(
            f"V2 record conservation check FAILED (global_delta={global_delta}): {conservation_violations}"
        )

    report: Dict[str, Any] = {
        "report_type": "ai4s_v2_refinement_report",
        "schema_version": SCHEMA_VERSION,
        "v2_refiner_version": V2_REFINER_VERSION,
        "generated_at": utc_now_iso(),
        "dry_run": dry_run,
        "inputs": {
            "v1_final_root": str(final_root),
            "v2_root": str(v2_root),
            "qco_eval_hashes_path": qco_holdout.source_path,
            "qco_canonical_hashes_loaded": len(qco_holdout.canonical_hashes),
            "qco_relabel_hashes_loaded": len(qco_holdout.relabel_hashes),
            "feynman_ood_stems_loaded": len(qco_holdout.feynman_stems),
        },
        "global_summary": {
            "v1_in": total_v1_in,
            "v2_base_kept": total_v2_base_kept,
            "v2_long_context": total_v2_long_context,
            "v2_eval_stress": total_v2_eval_stress,
            "v2_quarantined": total_v2_quarantined,
            "conservation_delta": global_delta,
            "conservation_passed": global_delta == 0 and not conservation_violations,
            "v1_total_est_tokens": sum(s["v1_est_tokens"] for s in source_stats.values()),
            "v2_kept_est_tokens": sum(s["v2_est_tokens_kept"] for s in source_stats.values()),
        },
        "eval_firewall_summary": firewall.eval_index.summary(),
        "transforms_applied": dict(sorted(transform_stats.items())),
        "by_bucket": dict(sorted(bucket_stats.items())),
        "by_quarantine_bucket": dict(sorted(quarantine_stats.items())),
        "by_source": dict(sorted(source_stats.items())),
        "conservation_check": {
            "passed": True,
            "global_delta": global_delta,
            "per_source": conservation_per_source,
        },
        "written_shards": dict(sorted(writer_pool.written_stats.items())),
    }

    if not dry_run:
        atomic_write_json(v2_root / "manifests" / "v2_refinement_report.json", report)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Refine immutable V1 AI4S corpus into clean, semantically bucketed V2 base shards."
    )
    p.add_argument(
        "--v1-root",
        type=Path,
        required=True,
        help="Path to V1 workspace (containing `final/`) or directly to V1 `final/` (read-only).",
    )
    p.add_argument(
        "--v2-root",
        type=Path,
        required=True,
        help="Output V2 root directory (writes under `<v2-root>/base/`, `quarantine_v2/`, `manifests/`).",
    )
    p.add_argument(
        "--qco-eval-hashes",
        type=Path,
        default=None,
        help="Path to locked `qco_scaling/benchmarks/v1/eval_hashes.json` for dual anti-leakage firewall.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full refinement, conservation, and schema checks without writing output files.",
    )
    p.add_argument(
        "--compression",
        choices=("zst", "gz", "none"),
        default="zst",
        help="Output shard compression format (default: zst).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = run_v2_refiner(
        args.v1_root,
        args.v2_root,
        qco_eval_hashes=args.qco_eval_hashes,
        dry_run=args.dry_run,
        compression=args.compression,
    )
    print(
        json.dumps(
            {
                "dry_run": report["dry_run"],
                "global_summary": report["global_summary"],
                "transforms_applied": report["transforms_applied"],
                "by_bucket": report["by_bucket"],
                "by_quarantine_bucket": report["by_quarantine_bucket"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
