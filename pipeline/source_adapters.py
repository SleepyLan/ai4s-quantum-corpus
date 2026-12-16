"""Source-specific cleaning, conversion, sampling, and compliance adapters for AI4S corpora.

Implements every domain-specific caveat documented in the Notion "语料与数据集采集库":
1.  MQT Bench (`mqt_bench`): exclude qwalk (holdout H01) & Level 4 mapped/nativegates, keep Level 1/2
2.  NWQBench (`nwqbench`): strip idle qubits (with compact re-indexing) & strip measurements
3.  Feynman (`feynman`): parse `.qc` reversible circuits & pair with canonical OpenQASM 2.0
4.  MNISQ (`mnisq`): parameter-stripped gate-topology skeleton hashing + strict cap per skeleton
5.  QAOAKit (`qaoakit`): stratified sampling by `(n_nodes, avg_degree_bin, p)` + optional QAOA QASM
6.  HamLib (`hamlib`): HDF5 Pauli-sum reader (`h5py`) + bounded-depth 1st-order Trotter QASM serializer
7.  Quantum Computing Stack Exchange (`qc_stackexchange`): XML/JSON Q+A pairing (`score >= 2`),
    filtering deprecated Qiskit 0.x answers
8.  Qiskit Textbook (`qiskit_textbook`): strip deprecated Qiskit 0.x code cells while keeping clean
    physics/math Markdown/LaTeX derivations & 2.x-safe code
9.  Version & abstraction prefixing (`qiskit`, `qiskit_transpiler_docs`, `qpanda`, `pulser`,
    `dasatom`, `enola`, `zac`, `mqt_qmap`, `baqis_zap`, `bloqade`)
10. Neura Parse (`neura_parse`): streaming Parquet adapter (`pyarrow`) + Qiskit 0.x deprecation filter
11. PennyLane Demos (`pennylane_demos`): Sphinx-Gallery `.py` parser keeping `# %%` math + code
12. QuSpect / arXiv (`quspect_arxiv_circuits`, `arxiv_quant_ph`): paper-level `arxiv_id` as
    `group_id`/`problem_id` + per-paper license filtering/metadata
13. Universal F6 Eval-Isolation Guard (`enforce_eval_isolation`): guarantees protected benchmarks
    can ONLY ever land under `cleaned/eval_isolated/`, never `cleaned/train/`.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from .cleaners import (
    CleanResult,
    SKIP_DIRS,
    SKIP_FILENAMES,
    _CleanHTMLParser,
    _RE_BASE64_DATA_URI,
    _join_nb_source,
    _render_structured_to_text,
    _split_qasm_statements,
    _strip_qasm_comments,
    _to_jsonable,
    clean_code_text,
    clean_document_text,
    clean_notebook_text,
    clean_qasm_text,
    clean_source,
    clean_structured_file,
    clean_text_hygiene,
    decode_utf8_safe,
    parse_qasm,
    safe_load_pickle,
    strip_balanced_paren_args,
)
from .common import (
    SourceConfig,
    build_record,
    detect_git_commit,
    detect_git_commit_for_path,
    load_raw_provenance_commits,
    sha256_bytes,
    sha256_file,
    sha256_text,
)


def _iter_source_files(
    raw_dir: Path,
    *,
    suffixes: Optional[Sequence[str]] = None,
    double_suffixes: Optional[Sequence[str]] = None,
    extra_skip_names: Optional[Set[str]] = None,
) -> Tuple[List[Tuple[Path, str]], int]:
    """Deterministically walk `raw_dir`, pruning `SKIP_DIRS` and skipping `SKIP_FILENAMES` (incl. `provenance.json`)."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return [], 0
    suffix_set = {s.lower() for s in suffixes} if suffixes else None
    double_set = {s.lower() for s in double_suffixes} if double_suffixes else set()
    skip_names = set(SKIP_FILENAMES)
    if extra_skip_names:
        skip_names.update(n.lower() for n in extra_skip_names)

    def _matches(p: Path) -> bool:
        name_low = p.name.lower()
        if name_low in skip_names:
            return False
        if suffix_set is None and not double_set:
            return True
        if double_set and any(name_low.endswith(ds) for ds in double_set):
            return True
        if suffix_set is not None and p.suffix.lower() in suffix_set:
            return True
        return False

    if raw_dir.is_file():
        return ([(raw_dir, raw_dir.name)] if _matches(raw_dir) else []), 0

    found: List[Tuple[Path, str]] = []
    skipped_dirs = 0
    for root, dirs, files in os.walk(raw_dir):
        kept_dirs: List[str] = []
        for d in sorted(dirs):
            dlow = d.lower()
            if dlow in SKIP_DIRS or dlow.endswith(".egg-info"):
                skipped_dirs += 1
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        root_path = Path(root)
        for fname in sorted(files):
            fpath = root_path / fname
            if fpath.is_symlink() and not fpath.exists():
                continue
            if not _matches(fpath):
                continue
            found.append((fpath, fpath.relative_to(raw_dir).as_posix()))
    return found, skipped_dirs

# ---------------------------------------------------------------------------
# 13. Universal F6 Eval-Isolation Guard
# ---------------------------------------------------------------------------


class EvalIsolationViolationError(RuntimeError):
    """Raised when a protected F6 evaluation benchmark is misrouted into a training split."""


PROTECTED_EVAL_BENCHMARK_TOKENS: Tuple[str, ...] = (
    "quanbench",
    "quanbench_plus",
    "qiskit-humaneval",
    "qiskit_humaneval",
    "qiskithumaneval",
    "qcircuitbench",
    "quantum-api-drift",
    "quantum_api_drift",
    "general_antiforgetting_eval_suite",
    "mmlu-pro",
    "mmlu_pro",
    "humaneval-plus",
    "humaneval_plus",
    "humaneval+",
    "livecodebench",
    "ifeval",
    "na-compbench",
    "na_compbench",
    "existing_project_na_compbench",
    # Canonical arXiv IDs of protected F6 benchmarks
    "2604.08570",
    "2406.14712",
    "2410.07961",
    "2607.04072",
)


def is_protected_eval_benchmark(cfg: SourceConfig) -> Tuple[bool, Optional[str]]:
    """Detect whether a SourceConfig refers to a strictly isolated F6 evaluation benchmark."""
    haystacks = [
        cfg.source_id.lower(),
        cfg.source_name.lower(),
        cfg.source_url.lower(),
        cfg.stage_tag.lower(),
        str(cfg.extra_options.get("functional_category") or "").lower(),
    ]
    combined = " | ".join(haystacks)
    if "f6" in combined and ("eval" in combined or "bench" in combined or "隔离" in combined):
        return True, "f6_category_tag"
    for tok in PROTECTED_EVAL_BENCHMARK_TOKENS:
        if tok in combined:
            return True, tok
    return False, None


def enforce_eval_isolation(
    cfg: SourceConfig,
    *,
    target_split_dir: Optional[str] = None,
) -> SourceConfig:
    """Strictly verify that F6 benchmarks can ONLY ever be written under `eval_isolated/`.

    Raises `EvalIsolationViolationError` if a protected benchmark is configured with a
    training `split_role` or targeted at `train/`.
    """
    is_eval_bench, matched = is_protected_eval_benchmark(cfg)
    effective_split = target_split_dir or cfg.split_dir_name()

    if is_eval_bench:
        if cfg.split_role != "eval_only_isolated" or effective_split != "eval_isolated":
            raise EvalIsolationViolationError(
                f"Protected F6 benchmark {cfg.source_id!r} (matched {matched!r}) "
                f"MUST have split_role='eval_only_isolated' and target 'eval_isolated/', "
                f"got split_role={cfg.split_role!r}, target_split_dir={effective_split!r}."
            )

    if cfg.split_role == "eval_only_isolated" and effective_split != "eval_isolated":
        raise EvalIsolationViolationError(
            f"Source {cfg.source_id!r} has split_role='eval_only_isolated' "
            f"and cannot be written under {effective_split!r}."
        )
    if cfg.split_role != "eval_only_isolated" and effective_split == "eval_isolated":
        raise EvalIsolationViolationError(
            f"Training source {cfg.source_id!r} (split_role={cfg.split_role!r}) "
            f"cannot be written into 'eval_isolated/'."
        )
    return cfg


# ---------------------------------------------------------------------------
# Shared Qiskit 0.x Deprecation Detector
# ---------------------------------------------------------------------------

_QISKIT_0X_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "qiskit_execute",
        re.compile(r"(?:\bqiskit\.execute\s*\(|\bfrom\s+qiskit\s+import\s+[^;\n]*\bexecute\b|\bexecute\s*\([^)\n]*,\s*(?:backend|aer|sim|provider|Aer\.))"),
    ),
    ("aer_get_backend", re.compile(r"\b(?:Aer|BasicAer)\.get_backend\s*\(")),
    ("qiskit_aqua", re.compile(r"\bqiskit\.aqua\b")),
    ("qiskit_ignis", re.compile(r"\bqiskit\.ignis\b")),
    ("ibmq_legacy", re.compile(r"\bIBMQ\.(?:load_account|save_account|enable_account|get_provider)\s*\(|\bfrom\s+qiskit\s+import\s+[^;\n]*\bIBMQ\b")),
    ("qiskit_opflow", re.compile(r"\bqiskit\.opflow\b")),
    ("qiskit_providers_aer", re.compile(r"\bqiskit\.providers\.aer\b")),
    ("quantum_instance", re.compile(r"\bQuantumInstance\s*\(")),
)

_QISKIT_2X_POSITIVE_CUES = re.compile(
    r"\b(?:generate_preset_pass_manager|StatevectorSampler|StatevectorEstimator|"
    r"SamplerV2|EstimatorV2|qiskit_ibm_runtime|QiskitRuntimeService|qiskit==2)\b"
)


def detect_deprecated_qiskit_0x(text: str) -> List[str]:
    """Return list of deprecated Qiskit 0.x API tags found in text."""
    hits: List[str] = []
    for tag, pat in _QISKIT_0X_PATTERNS:
        if pat.search(text):
            hits.append(tag)
    return hits


def _prepend_prefix_to_record(record: Dict[str, Any], prefix: str, adapter_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Prepend a metadata prefix header to a record and recompute text integrity fields."""
    if not record["text"].startswith(prefix):
        new_text = f"{prefix}\n{record['text']}"
    else:
        new_text = record["text"]
    cleaned, base_sig = clean_text_hygiene(new_text, scrub_secrets=False)
    # Preserve existing modality-specific & secret signals while updating line/char stats
    qs = dict(record["quality_signals"])
    for k in ("line_count", "avg_line_length", "max_line_length", "whitespace_ratio", "alnum_ratio"):
        qs[k] = base_sig[k]
    qs["adapter_meta"] = {**(qs.get("adapter_meta") or {}), **adapter_meta}
    return build_record(
        source_id=record["source_id"],
        source_name=record["source_name"],
        split_role=record["split_role"],
        domain=record["domain"],
        subdomain=record["subdomain"],
        modality=record["modality"],
        language=record["language"],
        license_name=record["license"],
        stage_tag=record["stage_tag"],
        text=cleaned,
        structured=record["structured"],
        quality_signals=qs,
        lineage=record["lineage"],
        chunk_index=int(record["lineage"].get("chunk_index", 0)),
        chunk_total=int(record["lineage"].get("chunk_total", 1)),
        parent_id=record["lineage"].get("parent_id"),
    )


# ---------------------------------------------------------------------------
# 1. MQT Bench Adapter (`mqt_bench`)
# ---------------------------------------------------------------------------

_RE_MQT_QWALK = re.compile(r"qwalk", re.IGNORECASE)
_RE_MQT_EXCLUDED_LEVEL = re.compile(
    r"(?:^|[/_.-])(?:mapped|nativegates(?:_[a-z0-9]+)?|level[_-]?[34]|"
    r"superconducting|ibm_[a-z]+|rigetti|oqc|iqm)(?:[/_.-]|$)",
    re.IGNORECASE,
)
_RE_MQT_LEVEL1 = re.compile(r"(?:^|[/_.-])(?:alg|level[_-]?1)(?:[/_.-]|$)", re.IGNORECASE)
_RE_MQT_LEVEL2 = re.compile(r"(?:^|[/_.-])(?:indep|level[_-]?2)(?:[/_.-]|$)", re.IGNORECASE)


def adapt_mqt_bench(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """MQT Bench adapter: exclude qwalk (holdout H01) & Level 4 mapped/nativegates; keep Level 1/2."""
    result = CleanResult(source_id=cfg.source_id)
    stats: Dict[str, Any] = {
        "adapter": "mqt_bench",
        "holdout_qwalk_excluded": 0,
        "excluded_level4_or_mapped": 0,
        "kept_level1_alg": 0,
        "kept_level2_indep": 0,
        "kept_unspecified_alg_level": 0,
    }
    strict_level_tags = bool(cfg.extra_options.get("strict_level_tags", False))
    commit_cache: Dict[Path, Optional[str]] = {}
    prov_commits = load_raw_provenance_commits(raw_dir) if raw_dir.is_dir() else {}
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir, cache=commit_cache, prov_commits=prov_commits) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    qasm_files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".qasm",))
    result.skipped_dirs = skipped_dirs
    for fpath, rel in qasm_files:
        result.scanned_files += 1

        # Rule 1: Strict holdout H01 (qwalk) exclusion — NEVER enter training!
        if _RE_MQT_QWALK.search(rel):
            stats["holdout_qwalk_excluded"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "mqt_bench_holdout_qwalk_h01",
                    "details": {"holdout_family": "H01:qwalk"},
                }
            )
            continue

        # Rule 2: Exclude Level 4 mapped / superconducting SWAP / nativegates
        if _RE_MQT_EXCLUDED_LEVEL.search(rel):
            stats["excluded_level4_or_mapped"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "mqt_bench_excluded_level4_or_mapped",
                }
            )
            continue

        if _RE_MQT_LEVEL1.search(rel):
            level_tag = "level1_alg"
        elif _RE_MQT_LEVEL2.search(rel):
            level_tag = "level2_indep"
        else:
            if strict_level_tags:
                stats["excluded_level4_or_mapped"] += 1
                result.rejected.append(
                    {
                        "source_id": cfg.source_id,
                        "source_path": rel,
                        "reason": "mqt_bench_non_level12_tag",
                    }
                )
                continue
            level_tag = "level_unspecified_clean"

        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        # Scan first 30 lines of QASM header/comments for qwalk holdout identifier
        if _RE_MQT_QWALK.search("\n".join(decoded.splitlines()[:30])):
            stats["holdout_qwalk_excluded"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "mqt_bench_holdout_qwalk_h01",
                    "details": {"matched_in": "qasm_header_comment"},
                }
            )
            continue

        rec, rej = clean_qasm_text(
            decoded,
            cfg=eff_cfg,
            relative_path=rel,
            raw_sha256=sha256_bytes(raw_bytes),
            strip_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
        if rej:
            result.rejected.append(rej)
            continue
        assert rec is not None
        alg_family = fpath.stem.split("_")[0].lower()
        rec["quality_signals"]["adapter_meta"] = {
            "adapter": "mqt_bench",
            "mqt_level": level_tag,
            "algorithm_family": alg_family,
        }
        if level_tag == "level1_alg":
            stats["kept_level1_alg"] += 1
        elif level_tag == "level2_indep":
            stats["kept_level2_indep"] += 1
        else:
            stats["kept_unspecified_alg_level"] += 1
        result.records.append(rec)

    return result, stats


# ---------------------------------------------------------------------------
# 2. NWQBench Adapter (`nwqbench`): strip idle qubits (re-index) & measurements
# ---------------------------------------------------------------------------

_RE_QASM_ANY_QREG = re.compile(
    r"^(?:qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]|"
    r"qubit\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*))\s*;$"
)
_RE_QASM_ANY_CREG = re.compile(
    r"^(?:creg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]|"
    r"bit\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*))\s*;$"
)
_RE_MEASURE_STMT = re.compile(r"^(?:measure\s+.+->\s*.+|.+\s*=\s*measure\s+.+)\s*;$")
_RE_BARRIER_STMT = re.compile(r"^barrier(?:\s+(.*?))?\s*;$")


def clean_nwqbench_qasm(source: str) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Strip measurements and idle qubits from an OpenQASM circuit, compactly re-indexing active qubits."""
    canonical_orig, orig_meta = parse_qasm(source, strip_comments=True)
    if not orig_meta["syntax_valid"]:
        return None, {"original": orig_meta}, "qasm_syntax_error"
    if orig_meta["is_empty_circuit"]:
        return None, {"original": orig_meta}, "qasm_empty_circuit"

    stmts, _ = _split_qasm_statements(canonical_orig)
    is_qasm3 = str(orig_meta["qasm_version"]).startswith("3")

    # Pass 1: Collect declared qregs, drop measure statements, detect mid-circuit measurements
    qregs: Dict[str, int] = {}
    qreg_order: List[str] = []
    non_measure_stmts: List[str] = []
    stripped_measurements = 0
    seen_measure = False
    had_mid_circuit_measurement = False
    has_conditional = False

    for stmt in stmts:
        norm = re.sub(r"\s+", " ", stmt).strip()
        mq = _RE_QASM_ANY_QREG.match(norm)
        if mq:
            rname = mq.group(1) or mq.group(4)
            rsize = int(mq.group(2) or mq.group(3) or "1")
            qregs[rname] = rsize
            qreg_order.append(rname)
            non_measure_stmts.append(norm)
            continue
        if _RE_MEASURE_STMT.match(norm):
            stripped_measurements += 1
            seen_measure = True
            continue
        if norm.startswith("if ") or norm.startswith("if("):
            has_conditional = True
        if seen_measure and not (
            _RE_BARRIER_STMT.match(norm) or _RE_QASM_ANY_CREG.match(norm)
        ):
            had_mid_circuit_measurement = True
        non_measure_stmts.append(norm)

    # Pass 2: Parse the measurement-free circuit to find truly active unitary qubits
    no_meas_source = "\n".join(non_measure_stmts)
    _, no_meas_meta = parse_qasm(no_meas_source, strip_comments=True)
    if no_meas_meta["total_gates"] == 0:
        return None, {"original": orig_meta, "stripped_measurements": stripped_measurements}, "empty_after_stripping_measurements"

    idle_set = set(no_meas_meta["idle_qubits"])
    all_declared: List[str] = []
    for rname in qreg_order:
        for i in range(qregs[rname]):
            all_declared.append(f"{rname}[{i}]")

    active_ordered = [q for q in all_declared if q not in idle_set]
    qubit_remap = {old_q: f"q[{new_i}]" for new_i, old_q in enumerate(active_ordered)}

    # Pass 3: Rewrite declarations & gate statements onto compact `q[0..K-1]`
    out_stmts: List[str] = []
    emitted_qreg = False
    reg_broadcast_pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")

    for norm in non_measure_stmts:
        if _RE_QASM_ANY_QREG.match(norm):
            if not emitted_qreg:
                if is_qasm3:
                    out_stmts.append(f"qubit[{len(active_ordered)}] q;")
                else:
                    out_stmts.append(f"qreg q[{len(active_ordered)}];")
                emitted_qreg = True
            continue
        if _RE_QASM_ANY_CREG.match(norm) and not has_conditional:
            # Drop now-unused classical registers once all measurements are stripped
            continue

        # Handle barriers: keep only active qubits (or drop empty barrier)
        mbar = _RE_BARRIER_STMT.match(norm)
        if mbar:
            arg_str = (mbar.group(1) or "").strip()
            if not arg_str:
                out_stmts.append("barrier q;")
                continue
            remapped_args: List[str] = []
            for tok in [t.strip() for t in arg_str.split(",") if t.strip()]:
                if tok in qubit_remap:
                    remapped_args.append(qubit_remap[tok])
                elif tok in qregs:
                    for i in range(qregs[tok]):
                        fq = f"{tok}[{i}]"
                        if fq in qubit_remap:
                            remapped_args.append(qubit_remap[fq])
            if remapped_args:
                out_stmts.append(f"barrier {', '.join(remapped_args)};")
            continue

        # Handle whole-register single-arg broadcast e.g. `h q;`
        mbc = reg_broadcast_pat.match(norm)
        if mbc and mbc.group(2) in qregs and not norm.startswith(("OPENQASM ", "include ", "gate ", "opaque ")):
            op_prefix, rname = mbc.group(1), mbc.group(2)
            for i in range(qregs[rname]):
                fq = f"{rname}[{i}]"
                if fq in qubit_remap:
                    out_stmts.append(f"{op_prefix} {qubit_remap[fq]};")
            continue

        # Skip rewriting inside gate definitions
        if norm.startswith(("gate ", "opaque ", "OPENQASM ", "include ")):
            out_stmts.append(norm)
            continue

        # Replace indexed qubit references `reg[idx]` -> `q[new_idx]`
        def _repl_q(m: re.Match[str]) -> str:
            key = f"{m.group(1)}[{int(m.group(2))}]"
            return qubit_remap.get(key, m.group(0))

        rewritten = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", _repl_q, norm)
        out_stmts.append(rewritten)

    cleaned_qasm = "\n".join(out_stmts)
    final_canon, cleaned_meta = parse_qasm(cleaned_qasm, strip_comments=True)
    transform_info = {
        "original_num_qubits": orig_meta["num_qubits"],
        "cleaned_num_qubits": cleaned_meta["num_qubits"],
        "stripped_idle_qubits": sorted(idle_set),
        "stripped_idle_qubit_count": len(idle_set),
        "stripped_measurements": stripped_measurements,
        "had_mid_circuit_measurement": had_mid_circuit_measurement,
        "original_total_gates": orig_meta["total_gates"],
        "cleaned_total_gates": cleaned_meta["total_gates"],
        "qubit_remap": qubit_remap,
    }
    return final_canon, transform_info, None


def adapt_nwqbench(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """NWQBench adapter: exclude H01 qwalk holdout, strip idle qubits (re-index) & measurements."""
    result = CleanResult(source_id=cfg.source_id)
    stats = {
        "adapter": "nwqbench",
        "circuits_cleaned": 0,
        "holdout_qwalk_excluded": 0,
        "total_idle_qubits_stripped": 0,
        "total_measurements_stripped": 0,
        "mid_circuit_measurement_circuits": 0,
    }
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    qasm_files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".qasm",))
    result.skipped_dirs = skipped_dirs
    for fpath, rel in qasm_files:
        result.scanned_files += 1
        if cfg.split_role != "eval_only_isolated" and _RE_MQT_QWALK.search(rel):
            stats["holdout_qwalk_excluded"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "holdout_qwalk_h01",
                    "details": {"holdout_family": "H01:qwalk"},
                }
            )
            continue
        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        if cfg.split_role != "eval_only_isolated" and _RE_MQT_QWALK.search("\n".join(decoded.splitlines()[:30])):
            stats["holdout_qwalk_excluded"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "holdout_qwalk_h01",
                    "details": {"holdout_family": "H01:qwalk", "matched_in": "qasm_header_comment"},
                }
            )
            continue

        cleaned_qasm, tinfo, cerr = clean_nwqbench_qasm(decoded)
        if cerr or cleaned_qasm is None:
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": cerr or "nwqbench_clean_error"}
            )
            continue

        rec, rej = clean_qasm_text(
            cleaned_qasm,
            cfg=eff_cfg,
            relative_path=rel,
            raw_sha256=sha256_bytes(raw_bytes),
            strip_comments=True,
            reject_idle_qubits=True,
        )
        if rej:
            result.rejected.append(rej)
            continue
        assert rec is not None
        rec["quality_signals"]["adapter_meta"] = {"adapter": "nwqbench", **tinfo}
        if isinstance(rec["structured"], dict):
            rec["structured"]["nwqbench_transform"] = tinfo
        stats["circuits_cleaned"] += 1
        stats["total_idle_qubits_stripped"] += int(tinfo["stripped_idle_qubit_count"])
        stats["total_measurements_stripped"] += int(tinfo["stripped_measurements"])
        if tinfo["had_mid_circuit_measurement"]:
            stats["mid_circuit_measurement_circuits"] += 1
        result.records.append(rec)

    return result, stats


# ---------------------------------------------------------------------------
# 3. Feynman `.qc` Adapter (`feynman`)
# ---------------------------------------------------------------------------

_FEYNMAN_1Q_MAP: Dict[str, str] = {
    "t": "t",
    "t*": "tdg",
    "t+": "tdg",
    "tdg": "tdg",
    "h": "h",
    "s": "s",
    "p": "s",
    "s*": "sdg",
    "p*": "sdg",
    "sdg": "sdg",
    "x": "x",
    "not": "x",
    "y": "y",
    "z": "z",
    "v": "sx",
    "v*": "sxdg",
}


def parse_feynman_qc_to_qasm2(qc_text: str) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Parse a Feynman `.qc` reversible circuit file into canonical OpenQASM 2.0."""
    variables: List[str] = []
    inputs: List[str] = []
    outputs: List[str] = []
    in_body = False
    raw_ops: List[Tuple[str, List[str]]] = []

    for raw_line in qc_text.replace("\r\n", "\n").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(".v "):
            variables = line.split()[1:]
            continue
        if low.startswith(".i "):
            inputs = line.split()[1:]
            continue
        if low.startswith(".o "):
            outputs = line.split()[1:]
            continue
        if low.startswith((".c ", ".ol ", ".t ", ".t\t")) or low == ".t":
            continue
        if low == "begin":
            in_body = True
            continue
        if low == "end":
            in_body = False
            continue
        if in_body:
            parts = line.split()
            if len(parts) < 2:
                return None, {}, f"feynman_malformed_gate_line:{line}"
            raw_ops.append((parts[0], parts[1:]))

    if not raw_ops:
        return None, {}, "feynman_empty_circuit"

    # Discover any variables referenced in body if `.v` header was omitted
    if not variables:
        seen_vars: List[str] = []
        for _, qargs in raw_ops:
            for qa in qargs:
                if qa not in seen_vars:
                    seen_vars.append(qa)
        variables = seen_vars

    var_to_idx = {v: i for i, v in enumerate(variables)}
    mcx_arities_needed: Set[int] = set()
    mcz_arities_needed: Set[int] = set()
    qasm_ops: List[str] = []

    for gate_raw, qargs in raw_ops:
        g = gate_raw.lower()
        for qa in qargs:
            if qa not in var_to_idx:
                var_to_idx[qa] = len(variables)
                variables.append(qa)
        qrefs = [f"q[{var_to_idx[qa]}]" for qa in qargs]

        if g in _FEYNMAN_1Q_MAP and len(qrefs) == 1:
            qasm_ops.append(f"{_FEYNMAN_1Q_MAP[g]} {qrefs[0]};")
        elif g in ("cnot", "cx") and len(qrefs) == 2:
            qasm_ops.append(f"cx {qrefs[0]}, {qrefs[1]};")
        elif g == "cz" and len(qrefs) == 2:
            qasm_ops.append(f"cz {qrefs[0]}, {qrefs[1]};")
        elif g == "ccz" and len(qrefs) == 3:
            mcz_arities_needed.add(3)
            qasm_ops.append(f"ccz {qrefs[0]}, {qrefs[1]}, {qrefs[2]};")
        elif g == "z" and len(qrefs) >= 2:
            if len(qrefs) == 2:
                qasm_ops.append(f"cz {qrefs[0]}, {qrefs[1]};")
            elif len(qrefs) == 3:
                mcz_arities_needed.add(3)
                qasm_ops.append(f"ccz {qrefs[0]}, {qrefs[1]}, {qrefs[2]};")
            else:
                k = len(qrefs)
                mcz_arities_needed.add(k)
                qasm_ops.append(f"mcz_{k} {', '.join(qrefs)};")
        elif g == "swap" and len(qrefs) == 2:
            qasm_ops.append(f"swap {qrefs[0]}, {qrefs[1]};")
        elif g in ("tof", "toffoli", "ccx") or re.fullmatch(r"t\d+", g):
            if len(qrefs) == 1:
                qasm_ops.append(f"x {qrefs[0]};")
            elif len(qrefs) == 2:
                qasm_ops.append(f"cx {qrefs[0]}, {qrefs[1]};")
            elif len(qrefs) == 3:
                qasm_ops.append(f"ccx {qrefs[0]}, {qrefs[1]}, {qrefs[2]};")
            else:
                k = len(qrefs)
                mcx_arities_needed.add(k)
                qasm_ops.append(f"mcx_{k} {', '.join(qrefs)};")
        elif re.match(r"^(?:rx|ry|rz)\(.+\)$", g) and len(qrefs) == 1:
            qasm_ops.append(f"{g} {qrefs[0]};")
        elif re.match(r"^r\((.+)\)$", g) and len(qrefs) == 1:
            inner_angle = g[2:-1].strip()
            qasm_ops.append(f"rz({inner_angle}) {qrefs[0]};")
        else:
            return None, {}, f"feynman_unsupported_gate:{gate_raw}/{len(qrefs)}"

    lines: List[str] = ["OPENQASM 2.0;", 'include "qelib1.inc";']
    for k in sorted(mcx_arities_needed):
        params = ", ".join(f"a{i}" for i in range(k))
        lines.append(f"opaque mcx_{k} {params};")
    for k in sorted(mcz_arities_needed):
        params = ", ".join(f"a{i}" for i in range(k))
        gname = "ccz" if k == 3 else f"mcz_{k}"
        lines.append(f"opaque {gname} {params};")
    lines.append(f"qreg q[{len(variables)}];")
    lines.extend(qasm_ops)

    qasm2_text = "\n".join(lines)
    canonical, qasm_meta = parse_qasm(qasm2_text, strip_comments=True)
    if not qasm_meta["syntax_valid"]:
        return None, {"qasm_meta": qasm_meta}, f"feynman_qasm_validation_failed:{qasm_meta['syntax_errors']}"

    qc_meta = {
        "variables": variables,
        "inputs": inputs,
        "outputs": outputs,
        "qc_gate_count": len(raw_ops),
        "mcx_arities": sorted(mcx_arities_needed),
    }
    return canonical, qc_meta, None


def adapt_feynman(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """Feynman adapter: parse `.qc` files and pair with canonical OpenQASM 2.0."""
    result = CleanResult(source_id=cfg.source_id)
    stats = {"adapter": "feynman", "qc_converted": 0, "qasm_direct": 0}
    pair_in_text = bool(cfg.extra_options.get("pair_qc_and_qasm", True))
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".qc", ".qasm"))
    result.skipped_dirs = skipped_dirs
    for fpath, rel in files:
        result.scanned_files += 1
        if cfg.split_role != "eval_only_isolated" and _RE_MQT_QWALK.search(rel):
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "holdout_qwalk_h01",
                    "details": {"holdout_family": "H01:qwalk"},
                }
            )
            continue
        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        if fpath.suffix.lower() == ".qasm":
            rec, rej = clean_qasm_text(decoded, cfg=eff_cfg, relative_path=rel, raw_sha256=sha256_bytes(raw_bytes))
            if rej:
                result.rejected.append(rej)
            elif rec:
                stats["qasm_direct"] += 1
                result.records.append(rec)
            continue

        qasm2, qc_meta, ferr = parse_feynman_qc_to_qasm2(decoded)
        if ferr or qasm2 is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": ferr or "qc_parse_error"})
            continue

        _, qasm_meta = parse_qasm(qasm2, strip_comments=True)
        if pair_in_text:
            rendered = (
                f"# [source: feynman | format: qc+openqasm2 | file: {rel}]\n"
                f"## Feynman .qc\n```qc\n{decoded.strip()}\n```\n\n"
                f"## OpenQASM 2.0\n```qasm\n{qasm2}\n```"
            )
        else:
            rendered = qasm2

        cleaned_text, signals = clean_text_hygiene(rendered, scrub_secrets=True)
        signals["qasm_meta"] = qasm_meta
        signals["adapter_meta"] = {"adapter": "feynman", **qc_meta}
        rec = build_record(
            source_id=eff_cfg.source_id,
            source_name=eff_cfg.source_name,
            split_role=eff_cfg.split_role,
            domain=eff_cfg.domain,
            subdomain=eff_cfg.subdomain,
            modality="circuit_qasm",
            language="openqasm2",
            license_name=eff_cfg.license,
            stage_tag=eff_cfg.stage_tag,
            text=cleaned_text,
            structured={
                "qc_source": decoded.strip(),
                "openqasm2": qasm2,
                "feynman_meta": qc_meta,
                "qasm_summary": qasm_meta,
            },
            quality_signals=signals,
            lineage={
                "source_url": eff_cfg.source_url,
                "source_path": rel,
                "commit": eff_cfg.commit,
                "fetched_at": eff_cfg.fetched_at,
                "raw_sha256": sha256_bytes(raw_bytes),
            },
        )
        stats["qc_converted"] += 1
        result.records.append(rec)

    return result, stats


# ---------------------------------------------------------------------------
# 4. MNISQ Adapter (`mnisq`): gate-topology skeleton hashing + strict cap
# ---------------------------------------------------------------------------

def compute_qasm_skeleton_hash(qasm_text: str) -> Tuple[str, str]:
    """Strip numeric angle values (incl. nested parens) from QASM, keeping gate opcodes + qubit indices."""
    no_comments, _ = _strip_qasm_comments(qasm_text)
    stmts, _ = _split_qasm_statements(no_comments)
    skel_parts: List[str] = []
    for s in stmts:
        norm = re.sub(r"\s+", " ", s).strip()
        if norm.startswith(("OPENQASM ", "include ", "barrier")):
            continue
        # Strip numeric rotation angles inside balanced (...) -> () while keeping gate opcode & qubit args
        no_angles = strip_balanced_paren_args(norm)
        no_angles = re.sub(r"\s*([,;()\[\]])\s*", r"\1", no_angles)
        skel_parts.append(no_angles)
    skeleton = "\n".join(skel_parts)
    return sha256_text(skeleton), skeleton


def adapt_mnisq(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """MNISQ adapter: parameter-free gate-topology skeleton hashing + stratified total cap."""
    result = CleanResult(source_id=cfg.source_id)
    max_per_skeleton = int(cfg.extra_options.get("max_per_skeleton", 10))
    raw_max_total = cfg.extra_options.get("max_total_records", 2100)
    max_total_records = int(raw_max_total) if raw_max_total is not None else 0
    skeleton_counts: Counter[str] = Counter()
    subset_counts: Counter[str] = Counter()
    capped_rejected = 0
    total_cap_stopped_files = 0

    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    # Support either directory of .qasm files OR .jsonl/.json files with `qasm` field (skipping provenance.json)
    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".qasm", ".jsonl", ".json"))
    result.skipped_dirs = skipped_dirs

    jsonl_count = sum(1 for p, _ in files if p.suffix.lower() == ".jsonl")
    per_jsonl_cap = (
        max(1, math.ceil(max_total_records / jsonl_count))
        if (max_total_records > 0 and jsonl_count > 0)
        else 0
    )

    def _handle_qasm_item(
        qasm_src: str,
        rel: str,
        raw_sha: str,
        row_meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        nonlocal capped_rejected
        # Single fast-path skeleton cap check before full QASM parse/clean
        skel_hash, _ = compute_qasm_skeleton_hash(qasm_src)
        if skeleton_counts[skel_hash] >= max_per_skeleton:
            capped_rejected += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "mnisq_skeleton_cap_exceeded",
                    "details": {"skeleton_hash": skel_hash[:16], "cap": max_per_skeleton},
                }
            )
            return False

        rec, rej = clean_qasm_text(
            qasm_src,
            cfg=eff_cfg,
            relative_path=rel,
            raw_sha256=raw_sha,
            strip_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
        if rej:
            result.rejected.append(rej)
            return False
        assert rec is not None

        skeleton_counts[skel_hash] += 1
        rec["quality_signals"]["adapter_meta"] = {
            "adapter": "mnisq",
            "skeleton_hash": skel_hash,
            "skeleton_rank": skeleton_counts[skel_hash],
            "max_per_skeleton": max_per_skeleton,
        }
        if row_meta and isinstance(rec.get("structured"), dict):
            rec["structured"]["mnisq_meta"] = row_meta
            sub = str(row_meta.get("subset") or "").strip()
            if sub:
                subset_counts[sub] += 1
        result.records.append(rec)
        return True

    for fpath, rel in files:
        if max_total_records > 0 and len(result.records) >= max_total_records:
            total_cap_stopped_files += 1
            break
        result.scanned_files += 1
        ext = fpath.suffix.lower()
        if ext == ".qasm":
            raw_bytes = fpath.read_bytes()
            decoded, err = decode_utf8_safe(raw_bytes)
            if err or decoded is None:
                result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
                continue
            _handle_qasm_item(decoded, rel, sha256_bytes(raw_bytes))
        elif ext == ".jsonl":
            fsha = sha256_file(fpath)
            file_kept = 0
            with open(fpath, "r", encoding="utf-8-sig") as f:
                for idx, line in enumerate(f):
                    if max_total_records > 0 and (
                        len(result.records) >= max_total_records
                        or (per_jsonl_cap > 0 and file_kept >= per_jsonl_cap)
                    ):
                        total_cap_stopped_files += 1
                        break
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        result.rejected.append(
                            {
                                "source_id": cfg.source_id,
                                "source_path": f"{rel}#row={idx}",
                                "reason": "invalid_json",
                                "details": str(exc),
                            }
                        )
                        continue
                    if not isinstance(obj, dict):
                        continue
                    qstr = str(obj.get("qasm") or obj.get("circuit") or obj.get("text") or "")
                    if qstr:
                        rmeta = {k: obj[k] for k in ("subset", "label", "fidelity", "circuit_index") if k in obj}
                        if _handle_qasm_item(qstr, f"{rel}#row={idx}", fsha, row_meta=rmeta or None):
                            file_kept += 1
        elif ext == ".json":
            fsha = sha256_file(fpath)
            try:
                data = json.loads(fpath.read_text(encoding="utf-8-sig"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                result.rejected.append(
                    {
                        "source_id": cfg.source_id,
                        "source_path": rel,
                        "reason": "invalid_json",
                        "details": str(exc),
                    }
                )
                continue
            items = data if isinstance(data, list) else [data]
            for idx, obj in enumerate(items):
                if max_total_records > 0 and len(result.records) >= max_total_records:
                    total_cap_stopped_files += 1
                    break
                if isinstance(obj, dict):
                    qstr = str(obj.get("qasm") or obj.get("circuit") or obj.get("text") or "")
                    if qstr:
                        rmeta = {k: obj[k] for k in ("subset", "label", "fidelity", "circuit_index") if k in obj}
                        _handle_qasm_item(qstr, f"{rel}#row={idx}", fsha, row_meta=rmeta or None)

    stats = {
        "adapter": "mnisq",
        "max_per_skeleton": max_per_skeleton,
        "max_total_records": max_total_records,
        "per_jsonl_cap": per_jsonl_cap,
        "unique_skeletons": len(skeleton_counts),
        "kept_records": len(result.records),
        "capped_rejected": capped_rejected,
        "total_cap_stopped_files": total_cap_stopped_files,
        "subset_counts": dict(subset_counts),
    }
    return result, stats


# ---------------------------------------------------------------------------
# 5. QAOAKit Adapter (`qaoakit`): stratified sampling + optional QAOA circuit
# ---------------------------------------------------------------------------


def synthesize_qaoa_qasm2(
    n_nodes: int,
    edges: Sequence[Tuple[int, int]],
    gammas: Sequence[float],
    betas: Sequence[float],
) -> str:
    """Synthesize a clean OpenQASM 2.0 MaxCut QAOA circuit from graph edges & (gamma, beta)."""
    lines: List[str] = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n_nodes}];",
    ]
    for i in range(n_nodes):
        lines.append(f"h q[{i}];")
    for gamma, beta in zip(gammas, betas):
        g_angle = round(2.0 * float(gamma), 8)
        b_angle = round(2.0 * float(beta), 8)
        for u, v in edges:
            lines.append(f"cx q[{int(u)}], q[{int(v)}];")
            lines.append(f"rz({g_angle}) q[{int(v)}];")
            lines.append(f"cx q[{int(u)}], q[{int(v)}];")
        for i in range(n_nodes):
            lines.append(f"rx({b_angle}) q[{i}];")
    return "\n".join(lines)


def _extract_qaoa_stratum(item: Dict[str, Any]) -> Tuple[int, str, int, List[Tuple[int, int]], List[float], List[float]]:
    raw_edges = item.get("edges") or []
    edges: List[Tuple[int, int]] = []
    if isinstance(raw_edges, str):
        try:
            raw_edges = json.loads(raw_edges)
        except Exception:
            raw_edges = []
    if isinstance(raw_edges, list):
        for e in raw_edges:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                edges.append((int(e[0]), int(e[1])))

    def _to_float_list(v: Any) -> List[float]:
        if isinstance(v, list):
            return [float(x) for x in v]
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return [float(x) for x in parsed]
                return [float(parsed)]
            except Exception:
                return []
        if isinstance(v, (int, float)):
            return [float(v)]
        return []

    gammas = _to_float_list(item.get("gamma") if "gamma" in item else item.get("gammas"))
    betas = _to_float_list(item.get("beta") if "beta" in item else item.get("betas"))

    n_nodes = item.get("n_nodes") or item.get("n") or item.get("num_nodes")
    if n_nodes is not None:
        n_nodes_int = int(n_nodes)
    elif edges:
        n_nodes_int = max(max(u, v) for u, v in edges) + 1
    else:
        n_nodes_int = 0

    avg_deg_val = item.get("avg_degree") or item.get("degree") or item.get("d")
    if avg_deg_val is not None:
        avg_deg = float(avg_deg_val)
    elif n_nodes_int > 0 and edges:
        avg_deg = (2.0 * len(edges)) / n_nodes_int
    else:
        avg_deg = 0.0
    # Half-integer bin for clean degree stratification
    deg_bin = f"{math.floor(avg_deg * 2.0 + 0.5) / 2.0:.1f}"

    p_val = item.get("p") or item.get("depth")
    p_int = int(p_val) if p_val is not None else max(len(gammas), len(betas), 1)
    return n_nodes_int, deg_bin, p_int, edges, gammas, betas


def _decode_graph6_edges(g6: str) -> Tuple[int, List[Tuple[int, int]]]:
    """Decode a standard ASCII graph6 string (n <= 62) into `(n_nodes, edges)` in pure Python."""
    s = g6.strip()
    if s.startswith(">>graph6<<"):
        s = s[10:]
    if not s:
        return 0, []
    vals = [ord(ch) - 63 for ch in s]
    if vals[0] < 0 or vals[0] > 62:
        return 0, []
    n = vals[0]
    bits: List[int] = []
    for v in vals[1:]:
        if v < 0 or v > 63:
            return 0, []
        for shift in (5, 4, 3, 2, 1, 0):
            bits.append((v >> shift) & 1)
    edges: List[Tuple[int, int]] = []
    pos = 0
    for j in range(1, n):
        for i in range(j):
            if pos < len(bits) and bits[pos]:
                edges.append((i, j))
            pos += 1
    return n, edges


def _load_qaoakit_txt_results(fpath: Path, rel: str, raw_dir: Path) -> List[Dict[str, Any]]:
    """Parse QAOAKit whitespace-delimited `Results/p=*/n=*_p=*.txt` files (pairing sibling `Graphs/graph{n}c.txt` if present)."""
    m_np = re.search(r"n=(\d+)[_-]p=(\d+)", rel, re.IGNORECASE)
    if not m_np:
        return []
    n_nodes = int(m_np.group(1))
    p_depth = int(m_np.group(2))

    # Optionally load sibling graph6 strings (`Graphs/graph{n}c.txt`)
    graph6_lines: List[str] = []
    for cand_g in (
        fpath.parent.parent.parent / "Graphs" / f"graph{n_nodes}c.txt",
        raw_dir / "Graphs" / f"graph{n_nodes}c.txt",
    ):
        if cand_g.is_file():
            graph6_lines = [ln.strip() for ln in cand_g.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            break

    items: List[Dict[str, Any]] = []
    lines = [ln.strip() for ln in fpath.read_text(encoding="utf-8-sig", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return items

    header_tokens = lines[0].split()
    has_header = any(not re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", tok) for tok in header_tokens)
    data_lines = lines[1:] if has_header else lines
    cols = header_tokens if has_header else []

    for idx, line in enumerate(data_lines):
        parts = line.split()
        if not parts:
            continue
        row: Dict[str, Any] = {"n_nodes": n_nodes, "p": p_depth, "row_index": idx}
        if cols and len(cols) == len(parts):
            gammas: List[float] = []
            betas: List[float] = []
            for cname, val in zip(cols, parts):
                clow = cname.lower()
                try:
                    num: Any = float(val)
                except ValueError:
                    num = val
                row[cname] = num
                if clow.startswith("gamma") and isinstance(num, float):
                    gammas.append(num)
                elif clow.startswith("beta") and isinstance(num, float):
                    betas.append(num)
            if gammas:
                row["gamma"] = gammas
            if betas:
                row["beta"] = betas
        else:
            nums: List[float] = []
            for tok in parts:
                try:
                    nums.append(float(tok))
                except ValueError:
                    pass
            if len(nums) >= 2 * p_depth:
                row["gamma"] = nums[-2 * p_depth : -p_depth]
                row["beta"] = nums[-p_depth:]
            row["values"] = parts

        if idx < len(graph6_lines):
            g6 = graph6_lines[idx]
            gn, gedges = _decode_graph6_edges(g6)
            row["graph6"] = g6
            if gn == n_nodes and gedges:
                row["edges"] = [[u, v] for u, v in gedges]
        items.append(row)
    return items


def adapt_qaoakit(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """QAOAKit adapter: stratified sampling by `(n_nodes, avg_degree_bin, p)` + optional QAOA QASM."""
    result = CleanResult(source_id=cfg.source_id)
    max_per_stratum = int(cfg.extra_options.get("max_per_stratum", 50))
    emit_qaoa_qasm = bool(cfg.extra_options.get("emit_qaoa_qasm", True))
    stratum_counts: Counter[Tuple[int, str, int]] = Counter()
    capped_rejected = 0
    circuits_synthesized = 0

    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(
        raw_dir,
        suffixes=(".json", ".jsonl", ".csv", ".tsv", ".pkl", ".pickle", ".parquet", ".txt"),
        double_suffixes=(".json.gz", ".jsonl.gz"),
    )
    result.skipped_dirs = skipped_dirs

    for fpath, rel in files:
        result.scanned_files += 1
        name_low = fpath.name.lower()
        if fpath.suffix.lower() == ".txt":
            # Only ingest whitespace-delimited QAOA Results tables (`n=*_p=*.txt`); skip raw graph6 lists & docs
            if not re.search(r"n=\d+[_-]p=\d+", rel, re.IGNORECASE):
                continue
            fsha = sha256_file(fpath)
            raw_items = _load_qaoakit_txt_results(fpath, rel, raw_dir)
            recs = []
            rejs = []
            for idx, obj in enumerate(raw_items):
                txt = _render_structured_to_text(obj)
                ct, sig0 = clean_text_hygiene(txt, scrub_secrets=True)
                if not ct.strip():
                    continue
                recs.append(
                    build_record(
                        source_id=eff_cfg.source_id,
                        source_name=eff_cfg.source_name,
                        split_role=eff_cfg.split_role,
                        domain=eff_cfg.domain,
                        subdomain=eff_cfg.subdomain,
                        modality="structured_data",
                        language="json",
                        license_name=eff_cfg.license,
                        stage_tag=eff_cfg.stage_tag,
                        text=ct,
                        structured=_to_jsonable(obj),
                        quality_signals=sig0,
                        chunk_index=idx,
                        lineage={
                            "source_url": eff_cfg.source_url,
                            "source_path": f"{rel}#row={idx}",
                            "commit": eff_cfg.commit,
                            "fetched_at": eff_cfg.fetched_at,
                            "raw_sha256": fsha,
                        },
                    )
                )
        elif name_low.endswith((".json.gz", ".jsonl.gz")):
            recs = []
            rejs = []
            fsha = sha256_file(fpath)
            try:
                with gzip.open(fpath, "rt", encoding="utf-8-sig") as gz:
                    if name_low.endswith(".jsonl.gz"):
                        raw_items = [json.loads(line) for line in gz if line.strip()]
                    else:
                        loaded = json.load(gz)
                        if isinstance(loaded, list):
                            raw_items = loaded
                        elif isinstance(loaded, dict) and all(isinstance(v, dict) for v in loaded.values()) and len(loaded) > 1:
                            raw_items = [{"_key": str(k), **v} for k, v in loaded.items()]
                        else:
                            raw_items = [loaded]
                for idx, obj in enumerate(raw_items):
                    if not isinstance(obj, dict):
                        obj = {"value": obj}
                    txt = _render_structured_to_text(obj)
                    ct, sig0 = clean_text_hygiene(txt, scrub_secrets=True)
                    if not ct.strip():
                        continue
                    recs.append(
                        build_record(
                            source_id=eff_cfg.source_id,
                            source_name=eff_cfg.source_name,
                            split_role=eff_cfg.split_role,
                            domain=eff_cfg.domain,
                            subdomain=eff_cfg.subdomain,
                            modality="structured_data",
                            language="json",
                            license_name=eff_cfg.license,
                            stage_tag=eff_cfg.stage_tag,
                            text=ct,
                            structured=_to_jsonable(obj),
                            quality_signals=sig0,
                            chunk_index=idx,
                            lineage={
                                "source_url": eff_cfg.source_url,
                                "source_path": f"{rel}#row={idx}",
                                "commit": eff_cfg.commit,
                                "fetched_at": eff_cfg.fetched_at,
                                "raw_sha256": fsha,
                            },
                        )
                    )
            except Exception as exc:
                rejs.append({"source_id": cfg.source_id, "source_path": rel, "reason": "json_gz_read_error", "details": str(exc)})
        else:
            recs, rejs = clean_structured_file(fpath, cfg=eff_cfg, relative_path=rel)
        result.rejected.extend(rejs)

        for rec in recs:
            item = rec.get("structured") or {}
            n_nodes, deg_bin, p_depth, edges, gammas, betas = _extract_qaoa_stratum(item)
            stratum_key = (n_nodes, deg_bin, p_depth)

            if stratum_counts[stratum_key] >= max_per_stratum:
                capped_rejected += 1
                result.rejected.append(
                    {
                        "source_id": cfg.source_id,
                        "source_path": rec["lineage"]["source_path"],
                        "reason": "qaoakit_stratum_cap_exceeded",
                        "details": {
                            "stratum": {"n_nodes": n_nodes, "avg_degree_bin": deg_bin, "p": p_depth},
                            "cap": max_per_stratum,
                        },
                    }
                )
                continue

            stratum_counts[stratum_key] += 1
            qasm_text: Optional[str] = None
            qasm_meta: Optional[Dict[str, Any]] = None
            if emit_qaoa_qasm and n_nodes > 0 and edges and gammas and betas:
                qasm_text = synthesize_qaoa_qasm2(n_nodes, edges, gammas, betas)
                qasm_text, qasm_meta = parse_qasm(qasm_text, strip_comments=True)
                circuits_synthesized += 1

            params_json = json.dumps(item, ensure_ascii=False, sort_keys=True)
            header = f"# [source: qaoakit | n_nodes={n_nodes} | avg_degree_bin={deg_bin} | p={p_depth}]"
            if qasm_text:
                full_text = f"{header}\n## Parameters\n```json\n{params_json}\n```\n\n## QAOA OpenQASM 2.0\n```qasm\n{qasm_text}\n```"
            else:
                full_text = f"{header}\n{rec['text']}"

            cleaned_text, sig = clean_text_hygiene(full_text, scrub_secrets=True)
            if qasm_meta:
                sig["qasm_meta"] = qasm_meta
            sig["adapter_meta"] = {
                "adapter": "qaoakit",
                "stratum": {"n_nodes": n_nodes, "avg_degree_bin": deg_bin, "p": p_depth},
                "stratum_rank": stratum_counts[stratum_key],
                "max_per_stratum": max_per_stratum,
                "has_synthesized_qasm": qasm_text is not None,
            }
            enriched_struct = dict(item)
            enriched_struct["_qaoakit_stratum"] = {
                "n_nodes": n_nodes,
                "avg_degree_bin": deg_bin,
                "p": p_depth,
            }
            if qasm_text:
                enriched_struct["openqasm2"] = qasm_text

            new_rec = build_record(
                source_id=eff_cfg.source_id,
                source_name=eff_cfg.source_name,
                split_role=eff_cfg.split_role,
                domain=eff_cfg.domain,
                subdomain=eff_cfg.subdomain,
                modality="structured_data",
                language="json+openqasm2" if qasm_text else "json",
                license_name=eff_cfg.license,
                stage_tag=eff_cfg.stage_tag,
                text=cleaned_text,
                structured=enriched_struct,
                quality_signals=sig,
                lineage=rec["lineage"],
                chunk_index=int(rec["lineage"].get("chunk_index", 0)),
            )
            result.records.append(new_rec)

    stats = {
        "adapter": "qaoakit",
        "max_per_stratum": max_per_stratum,
        "unique_strata": len(stratum_counts),
        "kept_records": len(result.records),
        "capped_rejected": capped_rejected,
        "circuits_synthesized": circuits_synthesized,
    }
    return result, stats


# ---------------------------------------------------------------------------
# 6. HamLib Adapter (`hamlib`): HDF5 Pauli-sum -> bounded 1st-order Trotter QASM
# ---------------------------------------------------------------------------

_RE_OPENFERMION_TERM = re.compile(
    r"(?:([+-])\s*)?\(\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*[+-]\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?j)?)\s*\)\s*\[([^\]]*)\]"
    r"|([+-]?\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\[([^\]]*)\]"
)
_RE_PAULI_OP = re.compile(r"\b([XYZxyz])(\d+)\b")


def parse_hamlib_pauli_string(
    pauli_str: str,
    *,
    max_scan_chars: Optional[int] = 262_144,
    max_scan_terms: Optional[int] = 2000,
) -> List[Tuple[float, List[Tuple[int, str]]]]:
    """Parse OpenFermion/HamLib Pauli-sum string into `[(coeff, [(qubit, op), ...]), ...]`.

    Bounds regex scanning by `max_scan_chars` and `max_scan_terms` so multi-MB chemistry
    Hamiltonians never stall scanning hundreds of thousands of terms prior to Trotter truncation.
    """
    terms: List[Tuple[float, List[Tuple[int, str]]]] = []
    if max_scan_chars is not None and len(pauli_str) > max_scan_chars:
        cut = max(pauli_str.rfind("]", 0, max_scan_chars), pauli_str.rfind("\n", 0, max_scan_chars))
        if cut > max_scan_chars // 2:
            pauli_str = pauli_str[: cut + 1]
        else:
            pauli_str = pauli_str[:max_scan_chars]

    # Format A: OpenFermion / HamLib bracket syntax: `(-0.5) [Z0 Z1] + (1.0) [X0]` or `-0.5 [Z0 Z1]`
    matched_any = False
    for m in _RE_OPENFERMION_TERM.finditer(pauli_str):
        matched_any = True
        if max_scan_terms is not None and len(terms) >= max_scan_terms:
            break
        if m.group(2) is not None:
            sign = -1.0 if m.group(1) == "-" else 1.0
            raw_coeff = m.group(2).replace(" ", "")
            pauli_body = m.group(3)
        else:
            sign = 1.0
            raw_coeff = m.group(4).replace(" ", "")
            pauli_body = m.group(5)
        try:
            coeff = sign * complex(raw_coeff).real
        except ValueError:
            continue
        if abs(coeff) < 1e-12:
            continue
        ops = [(int(q), op.upper()) for op, q in _RE_PAULI_OP.findall(pauli_body)]
        terms.append((coeff, sorted(ops)))
    if matched_any:
        return terms

    # Format B: Line or `+`/`-` separated `0.5 * Z0 Z1`
    for line in pauli_str.replace(";", "\n").splitlines():
        if max_scan_terms is not None and len(terms) >= max_scan_terms:
            break
        line = line.strip()
        if not line:
            continue
        ops = [(int(q), op.upper()) for op, q in _RE_PAULI_OP.findall(line)]
        m_c = re.match(r"([+-]?\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", line)
        coeff = float(m_c.group(1).replace(" ", "")) if m_c else 1.0
        if ops and abs(coeff) >= 1e-12:
            terms.append((coeff, sorted(ops)))
    return terms


def pauli_sum_to_trotter_qasm(
    terms: Sequence[Tuple[float, Sequence[Tuple[int, str]]]],
    *,
    dt: float = 1.0,
    max_pauli_terms: int = 100,
    max_gates: int = 2000,
    max_qubits: int = 100,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Serialize a Pauli-sum Hamiltonian into a bounded-depth 1st-order Trotter OpenQASM 2.0 circuit."""
    non_id_terms = [(c, list(ops)) for c, ops in terms if ops and abs(c) >= 1e-12]
    total_terms = len(non_id_terms)
    if total_terms == 0:
        return None, {"total_terms": 0, "included_terms": 0, "truncated": False, "reason": "no_non_identity_terms"}

    # Sort by descending |coeff| so truncation keeps the physically dominant interaction terms!
    ranked = sorted(non_id_terms, key=lambda t: abs(t[0]), reverse=True)

    # Filter out terms exceeding max_qubits
    filtered = [(c, ops) for c, ops in ranked if all(q < max_qubits for q, _ in ops)]
    if not filtered:
        return None, {"total_terms": total_terms, "included_terms": 0, "truncated": True, "reason": "exceeds_max_qubits"}

    gate_lines: List[str] = []
    included_terms = 0
    used_qubits: Set[int] = set()
    truncated = len(filtered) < total_terms

    for coeff, ops in filtered:
        if included_terms >= max_pauli_terms:
            truncated = True
            break

        term_gates: List[str] = []
        # 1. Basis rotations into Z basis
        for q, p in ops:
            if p == "X":
                term_gates.append(f"h q[{q}];")
            elif p == "Y":
                term_gates.append(f"sdg q[{q}];")
                term_gates.append(f"h q[{q}];")
        # 2. CNOT parity ladder
        qs = [q for q, _ in ops]
        for i in range(len(qs) - 1):
            term_gates.append(f"cx q[{qs[i]}], q[{qs[i + 1]}];")
        # 3. Phase rotation on target qubit
        angle = round(2.0 * coeff * dt, 8)
        term_gates.append(f"rz({angle}) q[{qs[-1]}];")
        # 4. Uncompute CNOT ladder
        for i in range(len(qs) - 2, -1, -1):
            term_gates.append(f"cx q[{qs[i]}], q[{qs[i + 1]}];")
        # 5. Uncompute basis rotations
        for q, p in ops:
            if p == "X":
                term_gates.append(f"h q[{q}];")
            elif p == "Y":
                term_gates.append(f"h q[{q}];")
                term_gates.append(f"s q[{q}];")

        if len(gate_lines) + len(term_gates) > max_gates:
            truncated = True
            break

        gate_lines.extend(term_gates)
        used_qubits.update(qs)
        included_terms += 1

    if not gate_lines or not used_qubits:
        return None, {"total_terms": total_terms, "included_terms": 0, "truncated": True, "reason": "exceeds_max_gates"}

    # Compact qubit indices cleanly onto q[0..K-1]
    sorted_used = sorted(used_qubits)
    qmap = {old_q: new_i for new_i, old_q in enumerate(sorted_used)}
    remapped_lines = [
        re.sub(r"q\[(\d+)\]", lambda m: f"q[{qmap[int(m.group(1))]}]", ln) for ln in gate_lines
    ]
    header = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{len(sorted_used)}];"]
    qasm2 = "\n".join(header + remapped_lines)
    meta = {
        "total_terms": total_terms,
        "included_terms": included_terms,
        "truncated": truncated,
        "dt": dt,
        "max_pauli_terms": max_pauli_terms,
        "max_gates": max_gates,
        "num_qubits": len(sorted_used),
        "total_gates": len(remapped_lines),
    }
    return qasm2, meta


def _iter_hamlib_hdf5_datasets(
    h5_path: Path,
    *,
    max_dataset_bytes: int = 20 * 1024 * 1024,
) -> Iterator[Tuple[str, str, Dict[str, Any]]]:
    """Lazily yield `(dataset_key, pauli_sum_string, attrs_dict)` one dataset at a time via `h5py`.

    Uses an explicit DFS stack so callers stopping at `max_per_file` never load the entire
    HDF5 archive into RAM. Skips non-string numeric arrays (`dtype.kind not in ('S', 'U', 'O')`)
    and single datasets exceeding `max_dataset_bytes`.
    """
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "h5py is required to read HamLib .hdf5/.h5 files. "
            "Install h5py in the HPC conda env (e.g. ~/run/yhj/envs/ai4s-data)."
        ) from exc

    def _decode_dataset(name: str, obj: Any) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        dtype = getattr(obj, "dtype", None)
        if dtype is not None and getattr(dtype, "kind", None) not in ("S", "U", "O"):
            return None
        nbytes = getattr(obj, "nbytes", None)
        if isinstance(nbytes, int) and nbytes > max_dataset_bytes:
            return None
        val = obj[()]
        if isinstance(val, bytes):
            text = val.decode("utf-8", errors="replace")
        elif isinstance(val, str):
            text = val
        elif hasattr(val, "item") and getattr(val, "size", 2) == 1:
            item = val.item()
            if isinstance(item, bytes):
                text = item.decode("utf-8", errors="replace")
            elif isinstance(item, str):
                text = item
            else:
                return None
        else:
            return None
        attrs = {str(k): _to_jsonable(v) for k, v in getattr(obj, "attrs", {}).items()}
        return (name, text, attrs)

    with h5py.File(h5_path, "r") as f:
        if hasattr(f, "keys") and hasattr(f, "__getitem__"):
            stack: List[Tuple[str, Any]] = [("", f)]
            while stack:
                full_name, node = stack.pop()
                if isinstance(node, h5py.Dataset):
                    decoded = _decode_dataset(full_name, node)
                    if decoded is not None:
                        yield decoded
                elif hasattr(node, "keys") and hasattr(node, "__getitem__"):
                    # Push children in reverse order so popping visits all groups & datasets in ascending order
                    for key in sorted(node.keys(), reverse=True):
                        child_name = f"{full_name}/{key}" if full_name else str(key)
                        stack.append((child_name, node[key]))
        elif hasattr(f, "visititems"):
            # Lightweight fallback for custom mock objects implementing only visititems
            collected: List[Tuple[str, str, Dict[str, Any]]] = []

            def _visitor(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    decoded = _decode_dataset(name, obj)
                    if decoded is not None:
                        collected.append(decoded)

            f.visititems(_visitor)
            yield from collected


def adapt_hamlib(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """HamLib adapter: read HDF5 (or JSON/JSONL) Pauli sums and emit bounded 1st-order Trotter QASM."""
    result = CleanResult(source_id=cfg.source_id)
    max_pauli_terms = int(cfg.extra_options.get("max_pauli_terms", 100))
    max_gates = int(cfg.extra_options.get("max_gates", 2000))
    max_qubits = int(cfg.extra_options.get("max_qubits", 100))
    dt = float(cfg.extra_options.get("trotter_dt", 1.0))
    max_per_file = int(cfg.extra_options.get("max_hamiltonians_per_file", 20))
    max_scan_chars = int(cfg.extra_options.get("max_scan_chars", 262_144))
    max_scan_terms = int(cfg.extra_options.get("max_scan_terms", 2000))
    max_dataset_bytes = int(cfg.extra_options.get("max_dataset_bytes", 20 * 1024 * 1024))

    stats: Dict[str, Any] = {
        "adapter": "hamlib",
        "hamiltonians_expanded": 0,
        "truncated_count": 0,
        "scan_capped_count": 0,
        "zip_archives_read": 0,
        "max_hamiltonians_per_file": max_per_file,
        "max_scan_chars": max_scan_chars,
        "max_scan_terms": max_scan_terms,
    }
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".hdf5", ".h5", ".zip", ".json", ".jsonl"))
    result.skipped_dirs = skipped_dirs

    def _process_pauli_entry(name: str, pauli_str: str, attrs: Dict[str, Any], rel: str, raw_sha: str, idx: int) -> None:
        raw_len = len(pauli_str)
        terms = parse_hamlib_pauli_string(
            pauli_str,
            max_scan_chars=max_scan_chars,
            max_scan_terms=max_scan_terms,
        )
        scan_capped = (raw_len > max_scan_chars) or (len(terms) >= max_scan_terms)
        qasm2, hmeta = pauli_sum_to_trotter_qasm(
            terms,
            dt=dt,
            max_pauli_terms=max_pauli_terms,
            max_gates=max_gates,
            max_qubits=max_qubits,
        )
        if not qasm2:
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": f"{rel}::{name}",
                    "reason": f"hamlib_expansion_skipped:{hmeta.get('reason', 'empty')}",
                }
            )
            return

        if scan_capped:
            hmeta["truncated"] = True
            hmeta["scan_capped"] = True
            stats["scan_capped_count"] += 1

        canon_qasm, qasm_meta = parse_qasm(qasm2, strip_comments=True)
        header = (
            f"# [source: hamlib | hamiltonian: {name} | trotter_order: 1 | "
            f"terms: {hmeta['included_terms']}/{hmeta['total_terms']} | truncated: {hmeta['truncated']}]"
        )
        text = f"{header}\n{canon_qasm}"
        cleaned_text, signals = clean_text_hygiene(text, scrub_secrets=True)
        signals["qasm_meta"] = qasm_meta
        signals["adapter_meta"] = {"adapter": "hamlib", "dataset_key": name, **hmeta}

        rec = build_record(
            source_id=eff_cfg.source_id,
            source_name=eff_cfg.source_name,
            split_role=eff_cfg.split_role,
            domain=eff_cfg.domain,
            subdomain=eff_cfg.subdomain,
            modality="circuit_qasm",
            language="openqasm2",
            license_name=eff_cfg.license,
            stage_tag=eff_cfg.stage_tag,
            text=cleaned_text,
            structured={
                "hamiltonian_key": name,
                "hamiltonian_attrs": attrs,
                "hamiltonian_meta": hmeta,
                "qasm_summary": qasm_meta,
            },
            quality_signals=signals,
            chunk_index=idx,
            lineage={
                "source_url": eff_cfg.source_url,
                "source_path": f"{rel}::{name}",
                "commit": eff_cfg.commit,
                "fetched_at": eff_cfg.fetched_at,
                "raw_sha256": raw_sha,
            },
        )
        stats["hamiltonians_expanded"] += 1
        if hmeta["truncated"]:
            stats["truncated_count"] += 1
        result.records.append(rec)

    tmp_root = os.environ.get("TMPDIR") or None

    for fpath, rel in files:
        result.scanned_files += 1
        fsha = sha256_file(fpath)
        ext = fpath.suffix.lower()
        if ext in (".hdf5", ".h5"):
            try:
                for idx, (dkey, pstr, attrs) in enumerate(
                    _iter_hamlib_hdf5_datasets(fpath, max_dataset_bytes=max_dataset_bytes)
                ):
                    if idx >= max_per_file:
                        break
                    _process_pauli_entry(dkey, pstr, attrs, rel, fsha, idx)
            except Exception as exc:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": "hamlib_hdf5_error", "details": str(exc)}
                )
        elif ext == ".zip":
            try:
                with zipfile.ZipFile(fpath, "r") as zf:
                    stats["zip_archives_read"] += 1
                    for member in sorted(zf.namelist()):
                        if member.endswith("/") or "__MACOSX" in member:
                            continue
                        mlow = member.lower()
                        if mlow.endswith((".hdf5", ".h5")):
                            # Stream member to $TMPDIR (never ~ or full-RAM BytesIO for multi-GB HDF5!)
                            tmp_h5: Optional[Path] = None
                            try:
                                with tempfile.NamedTemporaryFile(
                                    prefix="hamlib_", suffix=".hdf5", dir=tmp_root, delete=False
                                ) as tf:
                                    tmp_h5 = Path(tf.name)
                                    with zf.open(member, "r") as src_stream:
                                        shutil.copyfileobj(src_stream, tf, length=4 * 1024 * 1024)
                                for idx, (dkey, pstr, attrs) in enumerate(
                                    _iter_hamlib_hdf5_datasets(tmp_h5, max_dataset_bytes=max_dataset_bytes)
                                ):
                                    if idx >= max_per_file:
                                        break
                                    _process_pauli_entry(dkey, pstr, attrs, f"{rel}!{member}", fsha, idx)
                            finally:
                                if tmp_h5 is not None:
                                    try:
                                        tmp_h5.unlink(missing_ok=True)
                                    except OSError:
                                        pass
                        elif mlow.endswith(".json"):
                            data = json.loads(zf.read(member).decode("utf-8-sig"))
                            items = data if isinstance(data, list) else [data]
                            for idx, obj in enumerate(items[:max_per_file]):
                                if isinstance(obj, dict):
                                    _process_pauli_entry(
                                        str(obj.get("name") or obj.get("key") or f"ham_{idx}"),
                                        str(obj.get("pauli_sum") or obj.get("hamiltonian") or ""),
                                        dict(obj.get("attrs") or {}),
                                        f"{rel}!{member}",
                                        fsha,
                                        idx,
                                    )
            except Exception as exc:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": "hamlib_zip_error", "details": str(exc)}
                )
        elif ext == ".jsonl":
            with open(fpath, "r", encoding="utf-8-sig") as f:
                emitted = 0
                for idx, line in enumerate(f):
                    if emitted >= max_per_file:
                        break
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    _process_pauli_entry(
                        str(obj.get("name") or obj.get("key") or f"ham_{idx}"),
                        str(obj.get("pauli_sum") or obj.get("hamiltonian") or ""),
                        dict(obj.get("attrs") or {}),
                        rel,
                        fsha,
                        idx,
                    )
                    emitted += 1
        elif ext == ".json":
            data = json.loads(fpath.read_text(encoding="utf-8-sig"))
            items = data if isinstance(data, list) else [data]
            for idx, obj in enumerate(items[:max_per_file]):
                if isinstance(obj, dict):
                    _process_pauli_entry(
                        str(obj.get("name") or obj.get("key") or f"ham_{idx}"),
                        str(obj.get("pauli_sum") or obj.get("hamiltonian") or ""),
                        dict(obj.get("attrs") or {}),
                        rel,
                        fsha,
                        idx,
                    )

    return result, stats


# ---------------------------------------------------------------------------
# 7. Quantum Computing Stack Exchange Adapter (`qc_stackexchange`)
# ---------------------------------------------------------------------------


def _html_to_clean_md(raw_html: str) -> str:
    parser = _CleanHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.get_markdown()


def adapt_qc_stackexchange(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """Parse StackExchange Posts.xml (or JSON/JSONL) into clean Q+A pairs (`score >= 2`), dropping Qiskit 0.x."""
    result = CleanResult(source_id=cfg.source_id)
    min_answer_score = int(cfg.extra_options.get("min_answer_score", 2))
    min_question_score = int(cfg.extra_options.get("min_question_score", 0))
    max_answers_per_q = int(cfg.extra_options.get("max_answers_per_question", 2))

    stats = {
        "adapter": "qc_stackexchange",
        "questions_seen": 0,
        "answers_seen": 0,
        "qa_pairs_kept": 0,
        "rejected_deprecated_qiskit_0x": 0,
        "rejected_low_score": 0,
        "skipped_duplicate_format_files": 0,
    }
    eff_cfg = SourceConfig(**cfg.to_meta_dict())

    all_files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".xml", ".json", ".jsonl", ".parquet"))
    result.skipped_dirs = skipped_dirs

    # Avoid double-ingesting when companion formats coexist (e.g., qa_pairs.jsonl + HF data/*.parquet):
    # Precedence: Posts.xml > .jsonl/.json > .parquet
    xml_files = [(p, r) for p, r in all_files if p.suffix.lower() == ".xml"]
    json_files = [(p, r) for p, r in all_files if p.suffix.lower() in (".jsonl", ".json")]
    parquet_files = [(p, r) for p, r in all_files if p.suffix.lower() == ".parquet"]
    if xml_files:
        files = xml_files
    elif json_files:
        files = json_files
    else:
        files = parquet_files
    stats["skipped_duplicate_format_files"] = len(all_files) - len(files)

    for fpath, rel in files:
        result.scanned_files += 1
        fsha = sha256_file(fpath)
        ext = fpath.suffix.lower()

        questions: Dict[str, Dict[str, Any]] = {}
        answers_by_parent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        if ext == ".xml":
            try:
                for _event, elem in ET.iterparse(fpath, events=("end",)):
                    if elem.tag != "row":
                        continue
                    ptype = elem.attrib.get("PostTypeId")
                    pid = elem.attrib.get("Id", "")
                    if ptype == "1":
                        stats["questions_seen"] += 1
                        questions[pid] = {
                            "id": pid,
                            "title": elem.attrib.get("Title", ""),
                            "body": elem.attrib.get("Body", ""),
                            "tags": re.findall(r"<([^>]+)>", elem.attrib.get("Tags", "")),
                            "score": int(elem.attrib.get("Score", "0")),
                            "accepted_answer_id": elem.attrib.get("AcceptedAnswerId"),
                            "creation_date": elem.attrib.get("CreationDate", ""),
                        }
                    elif ptype == "2":
                        stats["answers_seen"] += 1
                        parent_id = elem.attrib.get("ParentId", "")
                        answers_by_parent[parent_id].append(
                            {
                                "id": pid,
                                "parent_id": parent_id,
                                "body": elem.attrib.get("Body", ""),
                                "score": int(elem.attrib.get("Score", "0")),
                                "creation_date": elem.attrib.get("CreationDate", ""),
                            }
                        )
                    elem.clear()
            except ET.ParseError as exc:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": "xml_parse_error", "details": str(exc)}
                )
                continue
        else:
            raw_items: List[Dict[str, Any]] = []
            if ext == ".parquet":
                try:
                    raw_items = list(iter_parquet_rows(fpath))
                except Exception as exc:
                    result.rejected.append(
                        {"source_id": cfg.source_id, "source_path": rel, "reason": "parquet_read_error", "details": str(exc)}
                    )
                    continue
            elif ext == ".jsonl":
                with open(fpath, "r", encoding="utf-8-sig") as f:
                    for line in f:
                        if line.strip():
                            raw_items.append(json.loads(line))
            else:
                obj = json.loads(fpath.read_text(encoding="utf-8-sig"))
                raw_items = obj if isinstance(obj, list) else [obj]

            for idx, item in enumerate(raw_items):
                if not isinstance(item, dict):
                    continue
                if "question" in item and "answer" in item:
                    qid = str(item.get("id") or f"q{idx}")
                    questions[qid] = {
                        "id": qid,
                        "title": str(item.get("title") or ""),
                        "body": str(item.get("question") or ""),
                        "tags": list(item.get("tags") or []),
                        "score": int(item.get("question_score", item.get("score", 2))),
                        "accepted_answer_id": f"{qid}_a",
                        "creation_date": str(item.get("creation_date") or ""),
                    }
                    answers_by_parent[qid].append(
                        {
                            "id": f"{qid}_a",
                            "parent_id": qid,
                            "body": str(item.get("answer") or ""),
                            "score": int(item.get("answer_score", item.get("score", 2))),
                            "creation_date": str(item.get("creation_date") or ""),
                        }
                    )
                    stats["questions_seen"] += 1
                    stats["answers_seen"] += 1
                elif "question" in item and isinstance(item.get("answers"), list):
                    qid = str(item.get("qid") or item.get("id") or f"q{idx}")
                    questions[qid] = {
                        "id": qid,
                        "title": str(item.get("title") or ""),
                        "body": str(item.get("question") or ""),
                        "tags": list(item.get("tags") or []),
                        "score": int(item.get("score", item.get("question_score", 2))),
                        "accepted_answer_id": str(item.get("accepted_answer_id") or ""),
                        "creation_date": str(item.get("date") or item.get("creation_date") or ""),
                    }
                    stats["questions_seen"] += 1
                    for aidx, ans in enumerate(item["answers"]):
                        if not isinstance(ans, dict):
                            continue
                        aid = str(ans.get("id") or f"{qid}_a{aidx}")
                        answers_by_parent[qid].append(
                            {
                                "id": aid,
                                "parent_id": qid,
                                "body": str(ans.get("text") or ans.get("body") or ans.get("answer") or ""),
                                "score": int(ans.get("pm_score", ans.get("score", 2))),
                                "creation_date": str(ans.get("date") or ""),
                            }
                        )
                        stats["answers_seen"] += 1

        for qid in sorted(questions.keys()):
            q = questions[qid]
            if q["score"] < min_question_score:
                stats["rejected_low_score"] += 1
                continue
            cand_answers = answers_by_parent.get(qid, [])
            accepted_id = q.get("accepted_answer_id")
            # Select accepted answer (if score >= min_answer_score) + highest-scoring answers >= min_answer_score
            qualifying = [a for a in cand_answers if a["score"] >= min_answer_score]
            if not qualifying:
                stats["rejected_low_score"] += 1
                result.rejected.append(
                    {
                        "source_id": cfg.source_id,
                        "source_path": f"{rel}#q={qid}",
                        "reason": "qc_se_no_qualifying_answer",
                        "details": {"min_answer_score": min_answer_score},
                    }
                )
                continue

            qualifying.sort(key=lambda a: (a["id"] != accepted_id, -a["score"], a["id"]))
            q_body_md = _html_to_clean_md(q["body"]) if "<" in q["body"] else q["body"].strip()

            kept_for_q = 0
            for ans in qualifying:
                if kept_for_q >= max_answers_per_q:
                    break
                a_body_md = _html_to_clean_md(ans["body"]) if "<" in ans["body"] else ans["body"].strip()
                dep_hits = detect_deprecated_qiskit_0x(a_body_md)
                if dep_hits:
                    stats["rejected_deprecated_qiskit_0x"] += 1
                    result.rejected.append(
                        {
                            "source_id": cfg.source_id,
                            "source_path": f"{rel}#q={qid}&a={ans['id']}",
                            "reason": "qc_se_deprecated_qiskit_0x",
                            "details": {"deprecated_apis": dep_hits},
                        }
                    )
                    continue

                is_accepted = ans["id"] == accepted_id
                tags_str = ", ".join(q["tags"])
                rendered = (
                    f"# Question: {q['title'].strip() or 'Quantum Computing Q&A'}\n"
                    f"Tags: {tags_str}\n\n"
                    f"{q_body_md}\n\n"
                    f"## {'Accepted ' if is_accepted else ''}Answer (Score: {ans['score']})\n\n"
                    f"{a_body_md}"
                )
                cleaned_text, signals = clean_text_hygiene(rendered, scrub_secrets=True, collapse_blank_lines=True)
                if len(cleaned_text.strip()) < 40:
                    continue
                signals["adapter_meta"] = {
                    "adapter": "qc_stackexchange",
                    "question_id": qid,
                    "answer_id": ans["id"],
                    "question_score": q["score"],
                    "answer_score": ans["score"],
                    "is_accepted": is_accepted,
                    "tags": q["tags"],
                }
                rec = build_record(
                    source_id=eff_cfg.source_id,
                    source_name=eff_cfg.source_name,
                    split_role=eff_cfg.split_role,
                    domain=eff_cfg.domain,
                    subdomain=eff_cfg.subdomain,
                    modality="doc_markdown",
                    language="en",
                    license_name=eff_cfg.license,
                    stage_tag=eff_cfg.stage_tag,
                    text=cleaned_text,
                    structured={
                        "question_id": qid,
                        "title": q["title"],
                        "question": q_body_md,
                        "answer_id": ans["id"],
                        "answer": a_body_md,
                        "question_score": q["score"],
                        "answer_score": ans["score"],
                        "is_accepted": is_accepted,
                        "tags": q["tags"],
                        "creation_date": ans["creation_date"],
                    },
                    quality_signals=signals,
                    chunk_index=kept_for_q,
                    lineage={
                        "source_url": eff_cfg.source_url,
                        "source_path": f"{rel}#q={qid}&a={ans['id']}",
                        "commit": eff_cfg.commit,
                        "fetched_at": eff_cfg.fetched_at,
                        "raw_sha256": fsha,
                    },
                )
                result.records.append(rec)
                kept_for_q += 1
                stats["qa_pairs_kept"] += 1

    return result, stats


# ---------------------------------------------------------------------------
# 8. Qiskit Textbook Adapter (`qiskit_textbook`)
# ---------------------------------------------------------------------------


def clean_qiskit_textbook_notebook(
    raw_json_text: str,
    *,
    cfg: SourceConfig,
    relative_path: str,
    raw_sha256: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], int]:
    """Strip deprecated Qiskit 0.x code cells while keeping clean physics/math Markdown & 2.x-safe code."""
    try:
        nb = json.loads(raw_json_text)
    except json.JSONDecodeError as exc:
        return None, {"source_id": cfg.source_id, "source_path": relative_path, "reason": "invalid_ipynb_json", "details": str(exc)}, 0

    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        return None, {"source_id": cfg.source_id, "source_path": relative_path, "reason": "invalid_ipynb_structure"}, 0

    filtered_cells: List[Dict[str, Any]] = []
    stripped_0x_cells = 0
    found_patterns: Set[str] = set()

    for cell in nb["cells"]:
        if not isinstance(cell, dict):
            continue
        if cell.get("cell_type") == "code":
            src = _join_nb_source(cell.get("source"))
            dep_hits = detect_deprecated_qiskit_0x(src)
            if dep_hits:
                stripped_0x_cells += 1
                found_patterns.update(dep_hits)
                continue
        filtered_cells.append(cell)

    if not filtered_cells:
        return (
            None,
            {
                "source_id": cfg.source_id,
                "source_path": relative_path,
                "reason": "qiskit_textbook_all_cells_deprecated_0x",
                "details": {"stripped_0x_cells": stripped_0x_cells},
            },
            stripped_0x_cells,
        )

    nb_copy = dict(nb)
    nb_copy["cells"] = filtered_cells
    rec, rej = clean_notebook_text(
        json.dumps(nb_copy),
        cfg=cfg,
        relative_path=relative_path,
        raw_sha256=raw_sha256,
    )
    if rej or rec is None:
        return None, rej, stripped_0x_cells

    prefix = f"# [source: qiskit_textbook | deprecated_0x_code_stripped: {str(stripped_0x_cells > 0).lower()}]"
    rec = _prepend_prefix_to_record(
        rec,
        prefix,
        {
            "adapter": "qiskit_textbook",
            "stripped_deprecated_code_cells": stripped_0x_cells,
            "deprecated_patterns_found": sorted(found_patterns),
        },
    )
    return rec, None, stripped_0x_cells


def adapt_qiskit_textbook(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """Qiskit Textbook adapter: strip deprecated 0.x code cells; keep math derivations & clean code."""
    result = CleanResult(source_id=cfg.source_id)
    stats = {"adapter": "qiskit_textbook", "notebooks_processed": 0, "deprecated_0x_cells_stripped": 0}
    commit_cache: Dict[Path, Optional[str]] = {}
    prov_commits = load_raw_provenance_commits(raw_dir) if raw_dir.is_dir() else {}
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir, cache=commit_cache, prov_commits=prov_commits) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".ipynb", ".md", ".mdx", ".rst", ".qs"))
    result.skipped_dirs = skipped_dirs
    for fpath, rel in files:
        result.scanned_files += 1
        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        file_commit = cfg.commit or (
            detect_git_commit_for_path(raw_dir, fpath, cache=commit_cache, prov_commits=prov_commits)
            if raw_dir.is_dir()
            else eff_cfg.commit
        )
        f_cfg = eff_cfg if file_commit == eff_cfg.commit else SourceConfig(**{**eff_cfg.to_meta_dict(), "commit": file_commit})

        ext_low = fpath.suffix.lower()
        if ext_low == ".qs":
            rec, rej = clean_code_text(
                decoded, cfg=f_cfg, relative_path=rel, language="qsharp", raw_sha256=sha256_bytes(raw_bytes)
            )
            if rej:
                result.rejected.append(rej)
            elif rec:
                result.records.append(rec)
            continue

        if ext_low == ".ipynb":
            stats["notebooks_processed"] += 1
            rec, rej, n_stripped = clean_qiskit_textbook_notebook(
                decoded, cfg=f_cfg, relative_path=rel, raw_sha256=sha256_bytes(raw_bytes)
            )
            stats["deprecated_0x_cells_stripped"] += n_stripped
            if rej:
                result.rejected.append(rej)
            elif rec:
                result.records.append(rec)
        else:
            # Strip fenced python code blocks that contain deprecated 0.x APIs while keeping Markdown math!
            stripped_blocks = 0

            def _filter_fence(m: re.Match[str]) -> str:
                nonlocal stripped_blocks
                if detect_deprecated_qiskit_0x(m.group(0)):
                    stripped_blocks += 1
                    return ""
                return m.group(0)

            cleaned_md = re.sub(r"```(?:python|py)?\n[\s\S]*?```", _filter_fence, decoded)
            stats["deprecated_0x_cells_stripped"] += stripped_blocks
            rec, rej = clean_document_text(
                cleaned_md,
                doc_format=fpath.suffix.lstrip("."),
                cfg=f_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
            )
            if rej:
                result.rejected.append(rej)
            elif rec:
                prefix = f"# [source: qiskit_textbook | deprecated_0x_code_stripped: {str(stripped_blocks > 0).lower()}]"
                rec = _prepend_prefix_to_record(
                    rec,
                    prefix,
                    {"adapter": "qiskit_textbook", "stripped_deprecated_code_cells": stripped_blocks},
                )
                result.records.append(rec)

    return result, stats


# ---------------------------------------------------------------------------
# 9. Explicit Version / Abstraction Prefix Adapters
# ---------------------------------------------------------------------------

_HARDWARE_COMPILER_CONTEXT: Dict[str, Dict[str, str]] = {
    "dasatom": {
        "architecture": "dynamic_aod_shuttling_neutral_atom",
        "assumptions": "explicit_lattice_spacing_and_rydberg_blockade_radius",
    },
    "enola": {
        "architecture": "dpqa_reconfigurable_neutral_atom",
        "assumptions": "pure_2q_graph_state_gate_list_after_1q_absorption",
    },
    "zac": {
        "architecture": "dual_zone_compute_storage_neutral_atom",
        "assumptions": "native_gates=cz+u3_no_ccz_reusable_entanglement_zone",
    },
    "mqt_qmap": {
        "architecture": "zoned_and_hybrid_neutral_atom_router",
        "assumptions": "na.zoned_native_2q_gate=cz_no_ccz",
    },
    "baqis_zap": {
        "architecture": "baqis_zoned_neutral_atom_zap",
        "assumptions": "preserve_architecture_config_and_routing_constraints",
    },
    "bloqade": {
        "architecture": "quera_gemini_neutral_atom_kirin_ir",
        "assumptions": "native_gates=GlobalR+LocalRz+CZ_shuttling_and_noise",
    },
}


_RE_QISKIT_LEGACY_API_PATH = re.compile(r"(?:^|/)api/qiskit/[01]\.\d+(?:/|$)", re.IGNORECASE)


def adapt_qiskit_v2(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """Qiskit 2.x & Transpiler Docs adapter: reject legacy 0.x/1.x API docs & 0.x snippets, prepend `# [sdk: qiskit==2.x]`."""
    base = clean_source(
        raw_dir,
        cfg,
        scrub_secrets=scrub_secrets,
        strip_qasm_comments=strip_qasm_comments,
        reject_idle_qubits=reject_idle_qubits,
    )
    allow_migration = bool(cfg.extra_options.get("allow_migration_guides", True))
    kept: List[Dict[str, Any]] = []
    rejected = list(base.rejected)
    dep_rejected = 0
    legacy_ver_rejected = 0
    migration_kept = 0

    for rec in base.records:
        rel = str(rec["lineage"]["source_path"])
        if _RE_QISKIT_LEGACY_API_PATH.search(rel):
            legacy_ver_rejected += 1
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "qiskit_legacy_version_doc",
                }
            )
            continue
        dep_hits = detect_deprecated_qiskit_0x(rec["text"])
        is_migration = bool(
            re.search(r"(?i)migrat|1\.x.*2\.x|v1.*v2|upgrade", rel + "\n" + rec["text"][:300])
            and _QISKIT_2X_POSITIVE_CUES.search(rec["text"])
        )
        if dep_hits and not (allow_migration and is_migration):
            dep_rejected += 1
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "deprecated_qiskit_0x_api",
                    "details": {"deprecated_apis": dep_hits},
                }
            )
            continue
        if is_migration:
            migration_kept += 1
        prefix = "# [sdk: qiskit==2.x | migration_guide: true]" if is_migration else "# [sdk: qiskit==2.x]"
        rec = _prepend_prefix_to_record(
            rec,
            prefix,
            {
                "adapter": "qiskit_v2",
                "sdk_version": "qiskit==2.x",
                "is_migration_guide": is_migration,
            },
        )
        kept.append(rec)

    out = CleanResult(
        source_id=cfg.source_id,
        records=kept,
        rejected=rejected,
        scanned_files=base.scanned_files,
        skipped_dirs=base.skipped_dirs,
    )
    return out, {
        "adapter": "qiskit_v2",
        "kept_records": len(kept),
        "rejected_deprecated_0x": dep_rejected,
        "rejected_legacy_version_docs": legacy_ver_rejected,
        "migration_guides_kept": migration_kept,
    }


_RE_QPANDA2 = re.compile(r"qpanda[-_]?2", re.IGNORECASE)
_RE_QPANDA3 = re.compile(r"qpanda[-_]?3", re.IGNORECASE)
_RE_QPANDA3_SKILL_PATH = re.compile(r"(?:^|/)pyqpanda3[-_]skill(?:/|$)", re.IGNORECASE)


def adapt_qpanda(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """QPanda adapter: tag `qpanda2` vs `qpanda3` and enforce verified Apache-2.0 Tier-1 licensing.

    For verified Apache-2.0 subrepos (`QPanda-2`, `QPanda3-doc`, `pyqpanda-algorithm`, etc.),
    normalizes `record['license']` to `'Apache-2.0'` while preserving the catalog note in
    `adapter_meta`. For `pyqpanda3-skill/` (which lacks a root LICENSE file on GitHub),
    quarantines it when targeting `tier1_permissive` unless `extra_options['allow_unlicensed_skill']` is True.
    """
    base = clean_source(
        raw_dir,
        cfg,
        scrub_secrets=scrub_secrets,
        strip_qasm_comments=strip_qasm_comments,
        reject_idle_qubits=reject_idle_qubits,
    )
    default_ver = str(cfg.extra_options.get("qpanda_version") or "").lower()
    if default_ver not in ("qpanda2", "qpanda3"):
        hint = (cfg.source_id + " " + cfg.source_name + " " + cfg.source_url).lower()
        default_ver = "qpanda3" if (_RE_QPANDA3.search(hint) and not _RE_QPANDA2.search(hint)) else "qpanda2"

    allow_unlicensed_skill = bool(cfg.extra_options.get("allow_unlicensed_skill", False))
    is_tier1 = cfg.resolved_license_tier() == "tier1_permissive"
    raw_catalog_license = cfg.license

    kept: List[Dict[str, Any]] = []
    rejected = list(base.rejected)
    ver_counts: Counter[str] = Counter()
    unlicensed_skill_rejected = 0

    for rec in base.records:
        rel = str(rec["lineage"]["source_path"])
        txt = rec["text"]

        if _RE_QPANDA3_SKILL_PATH.search(rel) and is_tier1 and not allow_unlicensed_skill:
            unlicensed_skill_rejected += 1
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "qpanda3_skill_missing_root_license",
                    "details": {"catalog_license_note": raw_catalog_license},
                }
            )
            continue

        if _RE_QPANDA3.search(rel):
            ver = "qpanda3"
        elif _RE_QPANDA2.search(rel):
            ver = "qpanda2"
        elif "pyqpanda3" in txt or _RE_QPANDA3.search(txt):
            ver = "qpanda3"
        elif "pyqpanda" in txt or _RE_QPANDA2.search(txt) or "init_quantum_machine" in txt:
            ver = "qpanda2"
        else:
            ver = default_ver

        ver_counts[ver] += 1
        # Normalize verified Apache-2.0 subrepos to clean SPDX `Apache-2.0`
        if "apache-2.0" in str(rec.get("license") or "").lower() and not _RE_QPANDA3_SKILL_PATH.search(rel):
            rec = dict(rec)
            rec["license"] = "Apache-2.0"

        rec = _prepend_prefix_to_record(
            rec,
            f"# [sdk: {ver}]",
            {
                "adapter": "qpanda",
                "sdk_version": ver,
                "catalog_license_note": raw_catalog_license,
            },
        )
        kept.append(rec)

    out = CleanResult(
        source_id=cfg.source_id,
        records=kept,
        rejected=rejected,
        scanned_files=base.scanned_files,
        skipped_dirs=base.skipped_dirs,
    )
    return out, {
        "adapter": "qpanda",
        "version_counts": dict(ver_counts),
        "unlicensed_skill_rejected": unlicensed_skill_rejected,
    }


def adapt_pulser(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """Pulser adapter: tag `# [abstraction: pulse_analog_neutral_atom]` to separate from gate-level."""
    base = clean_source(
        raw_dir,
        cfg,
        scrub_secrets=scrub_secrets,
        strip_qasm_comments=strip_qasm_comments,
        reject_idle_qubits=reject_idle_qubits,
    )
    kept = [
        _prepend_prefix_to_record(
            rec,
            "# [abstraction: pulse_analog_neutral_atom | sdk: pasqal_pulser]",
            {
                "adapter": "pulser",
                "abstraction_level": "pulse_analog_neutral_atom",
                "sdk": "pulser",
            },
        )
        for rec in base.records
    ]
    out = CleanResult(
        source_id=cfg.source_id,
        records=kept,
        rejected=base.rejected,
        scanned_files=base.scanned_files,
        skipped_dirs=base.skipped_dirs,
    )
    return out, {"adapter": "pulser", "abstraction_level": "pulse_analog_neutral_atom", "kept_records": len(kept)}


def adapt_neutral_atom_compiler(
    raw_dir: Path,
    cfg: SourceConfig,
    compiler_key: str,
    *,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """Adapter for DasAtom/Enola/ZAC/MQT-QMAP/BAQIS-ZAP/Bloqade preserving hardware-config context."""
    base = clean_source(
        raw_dir,
        cfg,
        scrub_secrets=scrub_secrets,
        strip_qasm_comments=strip_qasm_comments,
        reject_idle_qubits=reject_idle_qubits,
    )
    hw_info = dict(_HARDWARE_COMPILER_CONTEXT.get(compiler_key, {"architecture": "neutral_atom_compiler"}))

    # Discover repo-level architecture/config files (pruning SKIP_DIRS & provenance.json)
    config_files: List[str] = []
    extra_config_records: List[Dict[str, Any]] = []
    if raw_dir.is_dir():
        json_files, _ = _iter_source_files(raw_dir, suffixes=(".json",))
        for p, rel in json_files:
            low = rel.lower()
            if any(k in low for k in ("arch", "config", "hardware", "device", "layout", "spec")):
                config_files.append(rel)
                recs_c, _ = clean_structured_file(p, cfg=cfg, relative_path=rel, scrub_secrets=scrub_secrets)
                extra_config_records.extend(recs_c)

    if config_files:
        hw_info["config_files"] = ",".join(config_files[:5])

    ctx_pairs = " | ".join(f"{k}={v}" for k, v in hw_info.items())
    prefix = f"# [compiler: {compiler_key} | {ctx_pairs}]"

    # Avoid duplicating any path already ingested
    existing_paths = {r["lineage"]["source_path"] for r in base.records}
    combined = list(base.records)
    for crec in extra_config_records:
        if crec["lineage"]["source_path"] not in existing_paths:
            combined.append(crec)

    kept = [
        _prepend_prefix_to_record(
            rec,
            prefix,
            {"adapter": compiler_key, "hardware_context": hw_info},
        )
        for rec in combined
    ]
    out = CleanResult(
        source_id=cfg.source_id,
        records=kept,
        rejected=base.rejected,
        scanned_files=base.scanned_files,
        skipped_dirs=base.skipped_dirs,
    )
    return out, {
        "adapter": compiler_key,
        "hardware_context": hw_info,
        "config_files_discovered": config_files,
        "kept_records": len(kept),
    }


# ---------------------------------------------------------------------------
# 10. Parquet / HF Streaming Adapter (`neura_parse`)
# ---------------------------------------------------------------------------


def iter_parquet_rows(parquet_path: Path, batch_size: int = 2048) -> Iterator[Dict[str, Any]]:
    """Stream rows from a `.parquet` file using `pyarrow.parquet.ParquetFile`."""
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to stream Parquet files (e.g. Neura Parse). "
            "Install pyarrow in the HPC conda env (e.g. ~/run/yhj/envs/ai4s-data)."
        ) from exc

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            if isinstance(row, dict):
                yield row


_RE_NEURA_TEST_SPLIT = re.compile(r"(?:^|/)test(?:[-_.]|$)", re.IGNORECASE)


def adapt_neura_parse(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """Stream `.parquet` (or `.jsonl`) HF dataset shards with Qiskit 0.x deprecation filter & hygiene.

    Keeps `test` parquet splits (e.g. `data/test-00000-of-00001.parquet`) strictly separated
    from training shards unless `extra_options['include_test_split']` is True or
    `extra_options['exclude_test_split']` is False.
    """
    result = CleanResult(source_id=cfg.source_id)
    batch_size = int(cfg.extra_options.get("batch_size", 2048))
    min_chars = int(cfg.extra_options.get("min_chars", 40))
    if "include_test_split" in cfg.extra_options:
        exclude_test_split = not bool(cfg.extra_options["include_test_split"])
    else:
        exclude_test_split = bool(cfg.extra_options.get("exclude_test_split", True))
    stats: Dict[str, Any] = {
        "adapter": "neura_parse",
        "rows_streamed": 0,
        "kept_records": 0,
        "rejected_deprecated_qiskit_0x": 0,
        "rejected_hygiene": 0,
        "test_split_files_excluded": 0,
        "record_type_counts": {},
    }
    record_type_counts: Counter[str] = Counter()
    eff_cfg = SourceConfig(**cfg.to_meta_dict())

    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".parquet", ".jsonl"))
    result.skipped_dirs = skipped_dirs

    _prose_fields = frozenset(
        {
            "text",
            "content",
            "document",
            "markdown",
            "body",
            "term",
            "definition",
            "explanation",
            "rationale",
            "prompt",
            "code",
            "response",
            "question",
            "answer",
            "instruction",
            "input",
            "output",
            "expected_output",
            "system",
            "title",
            "section",
        }
    )

    def _extract_row_text(row: Dict[str, Any]) -> str:
        # 1. Corpus / article / plain text records
        for col in ("text", "content", "document", "markdown", "body"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                title = str(row.get("title") or "").strip()
                section = str(row.get("section") or "").strip()
                hdr = ""
                if title:
                    hdr += f"# {title}\n\n"
                if section:
                    hdr += f"## {section}\n\n"
                return f"{hdr}{val.strip()}"

        # 2. Concept records (`term` + `definition` + optional `explanation`/`formulas`/`examples`)
        if isinstance(row.get("term"), str) and row["term"].strip() and (
            (isinstance(row.get("definition"), str) and row["definition"].strip())
            or (isinstance(row.get("explanation"), str) and row["explanation"].strip())
        ):
            parts = [f"### Term\n{row['term'].strip()}"]
            if isinstance(row.get("definition"), str) and row["definition"].strip():
                parts.append(f"### Definition\n{row['definition'].strip()}")
            if isinstance(row.get("explanation"), str) and row["explanation"].strip():
                parts.append(f"### Explanation\n{row['explanation'].strip()}")
            formulas = [str(f).strip() for f in (row.get("formulas") or []) if f is not None and str(f).strip()]
            if formulas:
                parts.append("### Formulas\n" + "\n".join(f"- {f}" for f in formulas))
            examples = [str(e).strip() for e in (row.get("examples") or []) if e is not None and str(e).strip()]
            if examples:
                parts.append("### Examples\n" + "\n".join(f"- {e}" for e in examples))
            return "\n\n".join(parts)

        # 3. Code records (`prompt` + `code` + optional `expected_output`/`explanation`)
        if (
            isinstance(row.get("prompt"), str)
            and row["prompt"].strip()
            and isinstance(row.get("code"), str)
            and row["code"].strip()
        ):
            lang = str(row.get("code_language") or "python").strip().lower()
            parts = [f"### Prompt\n{row['prompt'].strip()}", f"```{lang}\n{row['code'].strip()}\n```"]
            if isinstance(row.get("expected_output"), str) and row["expected_output"].strip():
                parts.append(f"### Expected Output\n{row['expected_output'].strip()}")
            if isinstance(row.get("explanation"), str) and row["explanation"].strip():
                parts.append(f"### Explanation\n{row['explanation'].strip()}")
            return "\n\n".join(parts)

        # 4. Prompt / response pairs
        if row.get("prompt") and row.get("response"):
            return f"### prompt\n{row['prompt']}\n\n### response\n{row['response']}"

        # 5. Multiple-choice Q&A (`qa_mcq`: `question` + `choices` + `answer_index`/`answer` + `explanation`)
        choices_raw = row.get("choices")
        if (
            isinstance(row.get("question"), str)
            and row["question"].strip()
            and isinstance(choices_raw, list)
            and choices_raw
        ):
            choices = [str(c).strip() for c in choices_raw if c is not None and str(c).strip()]
            parts = [f"### Question\n{row['question'].strip()}"]
            if choices:
                choice_lines = [f"- {chr(65 + i)}. {c}" for i, c in enumerate(choices)]
                parts.append("### Choices\n" + "\n".join(choice_lines))
            ans_str = ""
            ans_idx = row.get("answer_index")
            if isinstance(ans_idx, int) and 0 <= ans_idx < len(choices):
                ans_str = f"{chr(65 + ans_idx)}. {choices[ans_idx]}"
            elif isinstance(row.get("answer"), str) and row["answer"].strip():
                ans_str = row["answer"].strip()
            if ans_str:
                parts.append(f"### Answer\n{ans_str}")
            expl = row.get("explanation") or row.get("rationale")
            if isinstance(expl, str) and expl.strip():
                parts.append(f"### Explanation\n{expl.strip()}")
            return "\n\n".join(parts)

        # 6. Open-ended Q&A (`qa_open`)
        if row.get("question") and row.get("answer"):
            parts = [f"### question\n{row['question']}", f"### answer\n{row['answer']}"]
            expl = row.get("explanation") or row.get("rationale")
            if isinstance(expl, str) and expl.strip():
                parts.append(f"### explanation\n{expl.strip()}")
            return "\n\n".join(parts)

        # 7. Instruction / input / output
        if row.get("instruction") and (row.get("output") or row.get("response")):
            parts = []
            if isinstance(row.get("system"), str) and row["system"].strip():
                parts.append(f"### system\n{row['system'].strip()}")
            parts.append(f"### instruction\n{row['instruction']}")
            if row.get("input"):
                parts.append(f"### input\n{row['input']}")
            out = row.get("output") or row.get("response")
            parts.append(f"### output\n{out}")
            return "\n\n".join(parts)

        if isinstance(row.get("messages"), list):
            return _render_structured_to_text(row)
        non_null = {k: v for k, v in row.items() if v is not None and v != [] and v != "{}"}
        return _render_structured_to_text(non_null)

    for fpath, rel in files:
        result.scanned_files += 1
        if exclude_test_split and _RE_NEURA_TEST_SPLIT.search(rel):
            stats["test_split_files_excluded"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "neura_parse_test_split_excluded",
                }
            )
            continue
        fsha = sha256_file(fpath)

        try:
            if fpath.suffix.lower() == ".parquet":
                row_iter: Iterable[Dict[str, Any]] = iter_parquet_rows(fpath, batch_size=batch_size)
            else:
                def _jsonl_gen(p: Path) -> Iterator[Dict[str, Any]]:
                    with open(p, "r", encoding="utf-8-sig") as fh:
                        for line in fh:
                            if line.strip():
                                yield json.loads(line)

                row_iter = _jsonl_gen(fpath)

            for idx, row in enumerate(row_iter):
                stats["rows_streamed"] += 1
                raw_text = _extract_row_text(row)
                if not raw_text:
                    stats["rejected_hygiene"] += 1
                    result.rejected.append(
                        {"source_id": cfg.source_id, "source_path": f"{rel}#row={idx}", "reason": "empty_parquet_text"}
                    )
                    continue

                dep_hits = detect_deprecated_qiskit_0x(raw_text)
                if dep_hits:
                    stats["rejected_deprecated_qiskit_0x"] += 1
                    result.rejected.append(
                        {
                            "source_id": cfg.source_id,
                            "source_path": f"{rel}#row={idx}",
                            "reason": "neura_parse_deprecated_qiskit_0x",
                            "details": {"deprecated_apis": dep_hits},
                        }
                    )
                    continue

                cleaned, signals = clean_text_hygiene(raw_text, scrub_secrets=scrub_secrets, collapse_blank_lines=True)
                if len(cleaned.strip()) < min_chars or (
                    signals["has_mojibake"] and signals["mojibake_score"] > 0.05
                ):
                    stats["rejected_hygiene"] += 1
                    result.rejected.append(
                        {
                            "source_id": cfg.source_id,
                            "source_path": f"{rel}#row={idx}",
                            "reason": "neura_parse_hygiene_rejected",
                        }
                    )
                    continue

                meta_fields = {
                    k: _to_jsonable(v)
                    for k, v in row.items()
                    if k not in _prose_fields and v is not None and v != [] and v != "{}"
                }
                rec_type = str(row.get("record_type") or "").strip() or None
                if rec_type:
                    record_type_counts[rec_type] += 1
                signals["adapter_meta"] = {
                    "adapter": "neura_parse",
                    "row_index": idx,
                    **({"record_type": rec_type} if rec_type else {}),
                }
                rec = build_record(
                    source_id=eff_cfg.source_id,
                    source_name=eff_cfg.source_name,
                    split_role=eff_cfg.split_role,
                    domain=eff_cfg.domain,
                    subdomain=eff_cfg.subdomain,
                    modality="doc_markdown",
                    language=str(row.get("language") or eff_cfg.language or "en"),
                    license_name=str(row.get("license") or eff_cfg.license),
                    stage_tag=eff_cfg.stage_tag,
                    text=cleaned,
                    structured=meta_fields or None,
                    quality_signals=signals,
                    chunk_index=idx,
                    lineage={
                        "source_url": str(row.get("source_url") or row.get("url") or eff_cfg.source_url),
                        "source_path": f"{rel}#row={idx}",
                        "commit": eff_cfg.commit,
                        "fetched_at": eff_cfg.fetched_at,
                        "raw_sha256": fsha,
                    },
                )
                result.records.append(rec)
                stats["kept_records"] += 1
        except Exception as exc:
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": "parquet_stream_error", "details": str(exc)}
            )

    stats["record_type_counts"] = dict(record_type_counts)
    return result, stats


# ---------------------------------------------------------------------------
# 11. PennyLane Demos Sphinx-Gallery `.py` Adapter (`pennylane_demos`)
# ---------------------------------------------------------------------------

_RE_SG_BLOCK_SEP = re.compile(r"^(?:#\s*%%|#{20,})\s*(.*)$")


def parse_sphinx_gallery_py(source: str, relative_path: str) -> Tuple[str, Dict[str, Any]]:
    """Parse a Sphinx-Gallery `.py` tutorial preserving `# %%` markdown/LaTeX math paired with code."""
    norm = source.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.split("\n")
    parts: List[str] = [f"# Tutorial: {relative_path}"]

    idx = 0
    n = len(lines)
    markdown_blocks = 0
    code_blocks = 0

    # 1. Extract leading Sphinx-Gallery module docstring (`"""..."""`, `r"""..."""`, `'''...'''`)
    while idx < n and (not lines[idx].strip() or lines[idx].lstrip().startswith("# -*-")):
        idx += 1
    m_doc = re.match(r"^[rRuUfF]{0,2}(\"\"\"|''')", lines[idx].lstrip()) if idx < n else None
    if m_doc:
        quote = m_doc.group(1)
        doc_lines: List[str] = []
        first_rest = lines[idx].lstrip()[m_doc.end():]
        if first_rest.endswith(quote) and len(first_rest) >= 3:
            doc_lines.append(first_rest[:-3])
            idx += 1
        else:
            if first_rest:
                doc_lines.append(first_rest)
            idx += 1
            while idx < n:
                if quote in lines[idx]:
                    before = lines[idx].split(quote, 1)[0]
                    if before:
                        doc_lines.append(before)
                    idx += 1
                    break
                doc_lines.append(lines[idx])
                idx += 1
        doc_str = _clean_sphinx_gallery_prose("\n".join(doc_lines))
        if doc_str:
            parts.append(doc_str)
            markdown_blocks += 1

    # 2. Parse alternating `# %%` / `####...` prose blocks and Python code blocks
    cur_code: List[str] = []

    def _flush_code() -> None:
        nonlocal code_blocks
        code_str = "\n".join(cur_code).strip()
        cur_code.clear()
        if code_str:
            parts.append(f"```python\n{code_str}\n```")
            code_blocks += 1

    while idx < n:
        m_sep = _RE_SG_BLOCK_SEP.match(lines[idx])
        if m_sep:
            _flush_code()
            prose_lines: List[str] = []
            inline_heading = m_sep.group(1).strip()
            if inline_heading:
                prose_lines.append(f"## {inline_heading}")
            idx += 1
            while idx < n:
                ln = lines[idx]
                if ln.startswith("#"):
                    # Stop if a new separator starts immediately
                    if _RE_SG_BLOCK_SEP.match(ln):
                        break
                    # Strip leading `# ` from Sphinx-Gallery comment prose
                    stripped_c = ln[2:] if ln.startswith("# ") else ln[1:]
                    prose_lines.append(stripped_c)
                    idx += 1
                elif not ln.strip() and prose_lines and idx + 1 < n and lines[idx + 1].startswith("#") and not _RE_SG_BLOCK_SEP.match(lines[idx + 1]):
                    prose_lines.append("")
                    idx += 1
                else:
                    break
            prose_str = _clean_sphinx_gallery_prose("\n".join(prose_lines))
            if prose_str:
                parts.append(prose_str)
                markdown_blocks += 1
            continue

        cur_code.append(lines[idx])
        idx += 1

    _flush_code()
    rendered = "\n\n".join(parts)
    has_math = bool(re.search(r"\$[^$]+\$|\$\$[\s\S]+?\$\$|:math:`|\.\.\s+math::", rendered))
    meta = {
        "cell_count": markdown_blocks + code_blocks,
        "code_cells": code_blocks,
        "markdown_cells": markdown_blocks,
        "stripped_binary_outputs": 0,
        "has_latex_math": has_math,
    }
    return rendered, meta


def _clean_sphinx_gallery_prose(text: str) -> str:
    """Clean Sphinx-Gallery RST prose while strictly preserving LaTeX `:math:` and `.. math::`."""
    lines = text.split("\n")
    out: List[str] = []
    skip_indent: Optional[int] = None
    skip_dirs = (".. figure::", ".. image::", ".. rst-class::", ".. meta::", ".. related::", ".. only::", ".. raw::")

    for ln in lines:
        stripped = ln.strip()
        indent = len(ln) - len(ln.lstrip(" "))
        if skip_indent is not None:
            if not stripped:
                continue
            if indent > skip_indent:
                continue
            skip_indent = None
        if any(stripped.startswith(d) for d in skip_dirs):
            skip_indent = indent
            continue
        # Convert inline RST `:math:`expr`` to standard `$expr$` while preserving content verbatim
        converted = re.sub(r":math:`([^`]+)`", r"$\1$", ln)
        out.append(converted)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def adapt_pennylane_demos(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """PennyLane Demos adapter: parse Sphinx-Gallery `.py` tutorials preserving math + code."""
    result = CleanResult(source_id=cfg.source_id)
    stats = {"adapter": "pennylane_demos", "tutorials_parsed": 0, "with_latex_math": 0, "skipped_non_tutorials": 0}
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".py", ".ipynb", ".md"))
    result.skipped_dirs = skipped_dirs
    non_tutorial_names = {"setup.py", "conf.py", "conftest.py", "noxfile.py"}

    for fpath, rel in files:
        result.scanned_files += 1
        fname_low = fpath.name.lower()
        rel_parts = [p.lower() for p in Path(rel).parts]
        if (
            fname_low.startswith("_")
            or fname_low in non_tutorial_names
            or fname_low.startswith("test_")
            or fname_low.endswith("_test.py")
            or any(
                p in ("tests", "test", ".github", "doc_build", "scripts", "lib", "metadata_schemas")
                for p in rel_parts[:-1]
            )
        ):
            stats["skipped_non_tutorials"] += 1
            continue
        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        if fpath.suffix.lower() == ".py":
            # Match demonstrations/, demonstrations_v2/, demos/, tutorials/, tutorial_*.py, or Sphinx-Gallery markers
            has_sg_marker = bool(_RE_SG_BLOCK_SEP.search(decoded))
            in_demo_dir = (
                any(p.startswith(("demonstrations", "demos", "tutorials")) for p in rel_parts[:-1])
                or fname_low.startswith("tutorial_")
            )
            if not (has_sg_marker or in_demo_dir):
                stats["skipped_non_tutorials"] += 1
                continue
            rendered, nb_meta = parse_sphinx_gallery_py(decoded, rel)
            if nb_meta["cell_count"] == 0:
                result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": "empty_tutorial"})
                continue
            cleaned_text, signals = clean_text_hygiene(rendered, scrub_secrets=scrub_secrets, collapse_blank_lines=True)
            signals["notebook_meta"] = {
                "cell_count": nb_meta["cell_count"],
                "code_cells": nb_meta["code_cells"],
                "markdown_cells": nb_meta["markdown_cells"],
                "stripped_binary_outputs": 0,
            }
            signals["adapter_meta"] = {"adapter": "pennylane_demos", "has_latex_math": nb_meta["has_latex_math"]}
            rec = build_record(
                source_id=eff_cfg.source_id,
                source_name=eff_cfg.source_name,
                split_role=eff_cfg.split_role,
                domain=eff_cfg.domain,
                subdomain=eff_cfg.subdomain,
                modality="notebook",
                language="en+python",
                license_name=eff_cfg.license,
                stage_tag=eff_cfg.stage_tag,
                text=cleaned_text,
                structured=None,
                quality_signals=signals,
                lineage={
                    "source_url": eff_cfg.source_url,
                    "source_path": rel,
                    "commit": eff_cfg.commit,
                    "fetched_at": eff_cfg.fetched_at,
                    "raw_sha256": sha256_bytes(raw_bytes),
                },
            )
            stats["tutorials_parsed"] += 1
            if nb_meta["has_latex_math"]:
                stats["with_latex_math"] += 1
            result.records.append(rec)
        elif fpath.suffix.lower() == ".ipynb":
            rec, rej = clean_notebook_text(decoded, cfg=eff_cfg, relative_path=rel, raw_sha256=sha256_bytes(raw_bytes))
            if rej:
                result.rejected.append(rej)
            elif rec:
                stats["tutorials_parsed"] += 1
                result.records.append(rec)
        else:
            rec, rej = clean_document_text(
                decoded, doc_format="md", cfg=eff_cfg, relative_path=rel, raw_sha256=sha256_bytes(raw_bytes)
            )
            if rej:
                result.rejected.append(rej)
            elif rec:
                result.records.append(rec)

    return result, stats


# ---------------------------------------------------------------------------
# 12. QuSpect / arXiv Adapter (`quspect_arxiv_circuits`, `arxiv_quant_ph`)
# ---------------------------------------------------------------------------

_RE_ARXIV_ID = re.compile(r"(?<![0-9])(?:arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?(?![0-9])", re.IGNORECASE)
_RE_OLD_ARXIV_ID = re.compile(r"(?<![A-Za-z0-9])(quant-ph/\d{7})(?:v\d+)?(?![0-9])", re.IGNORECASE)
_DEFAULT_DISALLOWED_LICENSES = frozenset(
    {
        "all_rights_reserved",
        "proprietary",
        "cc-by-nc-nd-4.0",
        "cc-by-nc-nd",
        "unknown_restricted",
    }
)


def extract_arxiv_id(*candidates: str) -> Optional[str]:
    """Extract canonical paper-level arXiv ID (without version suffix) for paper-level isolation."""
    for text in candidates:
        if not text:
            continue
        m = _RE_ARXIV_ID.search(text)
        if m:
            return m.group(1)
        m2 = _RE_OLD_ARXIV_ID.search(text)
        if m2:
            return m2.group(1).lower()
    return None


def _normalize_arxiv_license_url(url_or_name: str) -> str:
    """Map arXiv / Creative Commons license URLs into canonical SPDX-style identifiers."""
    s = (url_or_name or "").strip()
    if not s:
        return ""
    low = s.lower()
    if "creativecommons.org/publicdomain/zero" in low:
        return "CC0-1.0"
    if "creativecommons.org/licenses/by-nc-nd" in low:
        return "CC-BY-NC-ND-4.0"
    if "creativecommons.org/licenses/by-nc-sa" in low:
        return "CC-BY-NC-SA-4.0"
    if "creativecommons.org/licenses/by-nc" in low:
        return "CC-BY-NC-4.0"
    if "creativecommons.org/licenses/by-sa" in low:
        return "CC-BY-SA-4.0"
    if "creativecommons.org/licenses/by/" in low:
        return "CC-BY-4.0"
    if "arxiv.org/licenses/nonexclusive-distrib" in low:
        return "arXiv-nonexclusive-distrib-1.0"
    return s


def _load_paper_metadata_map(raw_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load per-paper metadata from `metadata.json`, `licenses.json`, `papers_meta.jsonl`, `papers.jsonl`."""
    meta_map: Dict[str, Dict[str, Any]] = {}
    if not raw_dir.is_dir():
        return meta_map

    def _register_entry(item: Dict[str, Any], key_hint: Optional[str] = None) -> None:
        norm_item = dict(item)
        if not norm_item.get("license") and norm_item.get("license_url"):
            norm_item["license"] = _normalize_arxiv_license_url(str(norm_item["license_url"]))
        elif norm_item.get("license"):
            norm_item["license"] = _normalize_arxiv_license_url(str(norm_item["license"]))
        if key_hint:
            meta_map[key_hint] = norm_item
        aid = extract_arxiv_id(
            str(key_hint or ""),
            str(norm_item.get("arxiv_id") or ""),
            str(norm_item.get("id") or ""),
            str(norm_item.get("path") or ""),
        )
        if aid:
            meta_map[aid] = norm_item
        if norm_item.get("path"):
            meta_map[str(norm_item["path"])] = norm_item

    for name in ("metadata.json", "licenses.json", "papers.json", "manifest.json"):
        p = raw_dir / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    _register_entry(v, key_hint=str(k))
                elif isinstance(v, str):
                    _register_entry({"license": v}, key_hint=str(k))
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    _register_entry(item)

    for jname in ("papers_meta.jsonl", "papers.jsonl", "metadata.jsonl"):
        p = raw_dir / jname
        if not p.is_file():
            continue
        try:
            with open(p, "r", encoding="utf-8-sig") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        _register_entry(obj)
        except Exception:
            continue
    return meta_map


_ARXIV_META_FILENAMES: Set[str] = {
    "metadata.json",
    "licenses.json",
    "papers.json",
    "manifest.json",
    "papers_meta.jsonl",
    "papers.jsonl",
    "metadata.jsonl",
    "source_meta.json",
    "provenance.json",
}


def adapt_arxiv_paper_isolated(raw_dir: Path, cfg: SourceConfig) -> Tuple[CleanResult, Dict[str, Any]]:
    """QuSpect / arXiv adapter: preserve paper-level `arxiv_id` as `group_id`/`problem_id` + license filter."""
    result = CleanResult(source_id=cfg.source_id)
    paper_meta_map = _load_paper_metadata_map(raw_dir)
    allowed_licenses = {
        str(x).lower() for x in (cfg.extra_options.get("allowed_licenses") or []) if x
    }
    disallowed_licenses = {
        str(x).lower()
        for x in (cfg.extra_options.get("disallowed_licenses") or _DEFAULT_DISALLOWED_LICENSES)
    }

    stats = {
        "adapter": "arxiv_paper_isolated",
        "unique_papers": 0,
        "records_kept": 0,
        "rejected_disallowed_license": 0,
        "missing_arxiv_id": 0,
    }
    seen_papers: Set[str] = set()
    commit = cfg.commit or (detect_git_commit_for_path(raw_dir) if raw_dir.is_dir() else None)
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(
        raw_dir,
        suffixes=(".qasm", ".tex", ".latex", ".md", ".json", ".jsonl"),
        extra_skip_names=_ARXIV_META_FILENAMES,
    )
    result.skipped_dirs = skipped_dirs

    for fpath, rel in files:
        result.scanned_files += 1
        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        # Detect arxiv_id from filename/path, sidecar metadata, or file header
        pmeta = paper_meta_map.get(rel) or paper_meta_map.get(fpath.stem) or {}
        arxiv_id = extract_arxiv_id(
            str(pmeta.get("arxiv_id") or ""),
            rel,
            decoded[:1000],
        )
        if arxiv_id and not pmeta:
            pmeta = paper_meta_map.get(arxiv_id, {})

        # Resolve per-paper license (sidecar license/license_url -> header comment -> source default)
        paper_license = _normalize_arxiv_license_url(str(pmeta.get("license") or pmeta.get("license_url") or ""))
        if not paper_license:
            m_lic = re.search(r"(?im)^(?:%|//|#)\s*license\s*:\s*([A-Za-z0-9._+/:-]+)", decoded[:1000])
            if m_lic:
                paper_license = _normalize_arxiv_license_url(m_lic.group(1))
        if not paper_license:
            paper_license = eff_cfg.license

        lic_low = paper_license.lower()
        if lic_low in disallowed_licenses or (allowed_licenses and lic_low not in allowed_licenses):
            stats["rejected_disallowed_license"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "disallowed_paper_license",
                    "details": {"arxiv_id": arxiv_id, "license": paper_license},
                }
            )
            continue

        file_cfg = SourceConfig(**{**eff_cfg.to_meta_dict(), "license": paper_license})
        ext = fpath.suffix.lower()
        sub_records: List[Dict[str, Any]] = []
        if ext == ".qasm":
            rec, rej = clean_qasm_text(decoded, cfg=file_cfg, relative_path=rel, raw_sha256=sha256_bytes(raw_bytes))
            if rej:
                result.rejected.append(rej)
            elif rec:
                sub_records.append(rec)
        elif ext in (".tex", ".latex", ".md"):
            rec, rej = clean_document_text(
                decoded, doc_format=ext.lstrip("."), cfg=file_cfg, relative_path=rel, raw_sha256=sha256_bytes(raw_bytes)
            )
            if rej:
                result.rejected.append(rej)
            elif rec:
                sub_records.append(rec)
        else:
            recs_s, rejs_s = clean_structured_file(fpath, cfg=file_cfg, relative_path=rel)
            result.rejected.extend(rejs_s)
            sub_records.extend(recs_s)

        for rec in sub_records:
            # Also check structured payload for per-row arxiv_id / license
            st = rec.get("structured") or {}
            row_arxiv = extract_arxiv_id(str(st.get("arxiv_id") or st.get("paper_id") or "")) or arxiv_id
            row_lic = str(st.get("license") or paper_license).strip()
            if row_lic.lower() in disallowed_licenses or (allowed_licenses and row_lic.lower() not in allowed_licenses):
                stats["rejected_disallowed_license"] += 1
                result.rejected.append(
                    {
                        "source_id": cfg.source_id,
                        "source_path": rec["lineage"]["source_path"],
                        "reason": "disallowed_paper_license",
                        "details": {"arxiv_id": row_arxiv, "license": row_lic},
                    }
                )
                continue

            group_id = f"arxiv:{row_arxiv}" if row_arxiv else f"file:{fpath.stem}"
            if row_arxiv:
                seen_papers.add(row_arxiv)
            else:
                stats["missing_arxiv_id"] += 1

            rec["license"] = row_lic
            rec["lineage"]["arxiv_id"] = row_arxiv
            rec["lineage"]["group_id"] = group_id
            rec["lineage"]["problem_id"] = group_id
            rec["quality_signals"]["adapter_meta"] = {
                "adapter": "arxiv_paper_isolated",
                "arxiv_id": row_arxiv,
                "group_id": group_id,
                "paper_license": row_lic,
            }
            result.records.append(rec)
            stats["records_kept"] += 1

    stats["unique_papers"] = len(seen_papers)
    return result, stats


# ---------------------------------------------------------------------------
# 14. QUEKO Benchmark Adapter (`queko_benchmark`): skip headerless meta/*.csv,
#     preserve .qasm/.py/.md and attach known optimal depth + solution mapping
# ---------------------------------------------------------------------------

_RE_QUEKO_QBT = re.compile(r"(\d+)QBT", re.IGNORECASE)
_RE_QUEKO_CYC = re.compile(r"(\d+)CYC", re.IGNORECASE)
_RE_QUEKO_META_CSV = re.compile(r"(?:^|/)meta/[^/]+\.csv$", re.IGNORECASE)


def _parse_queko_solution_csv(path: Path) -> Optional[List[int]]:
    """Parse a QUEKO headerless `*_solution.csv` (physical qubit index per logical qubit line)."""
    try:
        mapping: List[int] = []
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            tok = raw.strip().strip(",")
            if not tok:
                continue
            for part in tok.split(","):
                p = part.strip()
                if p:
                    mapping.append(int(p))
        return mapping or None
    except Exception:
        return None


def adapt_queko(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """QUEKO adapter: skip headerless `meta/*.csv`, keep `.qasm`/`.py`/`.md`, attach optimal depth & mapping."""
    result = CleanResult(source_id=cfg.source_id)
    stats: Dict[str, Any] = {
        "adapter": "queko",
        "qasm_kept": 0,
        "code_kept": 0,
        "docs_kept": 0,
        "meta_csvs_skipped": 0,
        "solutions_attached": 0,
    }
    commit_cache: Dict[Path, Optional[str]] = {}
    prov_commits = load_raw_provenance_commits(raw_dir) if raw_dir.is_dir() else {}
    commit = cfg.commit or (
        detect_git_commit_for_path(raw_dir, cache=commit_cache, prov_commits=prov_commits) if raw_dir.is_dir() else None
    )
    eff_cfg = SourceConfig(**{**cfg.to_meta_dict(), "commit": commit})

    files, skipped_dirs = _iter_source_files(raw_dir, suffixes=(".qasm", ".csv", ".py", ".md", ".rst"))
    result.skipped_dirs = skipped_dirs

    # Index `meta/<stem>_solution.csv` files so each QASM circuit can attach its optimal initial mapping
    solution_by_stem: Dict[str, Path] = {}
    for fpath, rel in files:
        if _RE_QUEKO_META_CSV.search(rel) and fpath.name.lower().endswith("_solution.csv"):
            stem = fpath.name[: -len("_solution.csv")]
            solution_by_stem[stem] = fpath

    for fpath, rel in files:
        result.scanned_files += 1
        ext = fpath.suffix.lower()

        if ext == ".csv" and _RE_QUEKO_META_CSV.search(rel):
            stats["meta_csvs_skipped"] += 1
            result.rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": rel,
                    "reason": "queko_headerless_meta_csv_skipped",
                }
            )
            continue

        file_commit = cfg.commit or (
            detect_git_commit_for_path(raw_dir, fpath, cache=commit_cache, prov_commits=prov_commits)
            if raw_dir.is_dir()
            else eff_cfg.commit
        )
        f_cfg = eff_cfg if file_commit == eff_cfg.commit else SourceConfig(**{**eff_cfg.to_meta_dict(), "commit": file_commit})

        if ext == ".csv":
            recs_s, rejs_s = clean_structured_file(fpath, cfg=f_cfg, relative_path=rel, scrub_secrets=scrub_secrets)
            result.records.extend(recs_s)
            result.rejected.extend(rejs_s)
            continue

        raw_bytes = fpath.read_bytes()
        decoded, err = decode_utf8_safe(raw_bytes)
        if err or decoded is None:
            result.rejected.append({"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"})
            continue

        if ext == ".qasm":
            rec, rej = clean_qasm_text(
                decoded,
                cfg=f_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
                strip_comments=strip_qasm_comments,
                reject_idle_qubits=reject_idle_qubits,
            )
            if rej:
                result.rejected.append(rej)
                continue
            assert rec is not None
            stem = fpath.stem
            m_cyc = _RE_QUEKO_CYC.search(stem)
            m_qbt = _RE_QUEKO_QBT.search(stem)
            queko_meta: Dict[str, Any] = {
                "bench": stem,
                "suite": fpath.parent.name,
                "known_opt_depth": int(m_cyc.group(1)) if m_cyc else None,
                "target_qubits": int(m_qbt.group(1)) if m_qbt else None,
            }
            sol_path = solution_by_stem.get(stem)
            if sol_path is not None:
                sol_map = _parse_queko_solution_csv(sol_path)
                if sol_map is not None:
                    queko_meta["solution_mapping"] = sol_map
                    stats["solutions_attached"] += 1

            if isinstance(rec.get("structured"), dict):
                rec["structured"]["queko_meta"] = queko_meta
            rec["quality_signals"]["adapter_meta"] = {"adapter": "queko", **queko_meta}
            result.records.append(rec)
            stats["qasm_kept"] += 1
        elif ext == ".py":
            rec, rej = clean_code_text(
                decoded,
                cfg=f_cfg,
                relative_path=rel,
                language="python",
                raw_sha256=sha256_bytes(raw_bytes),
                scrub_secrets=scrub_secrets,
            )
            if rej:
                result.rejected.append(rej)
            elif rec:
                result.records.append(rec)
                stats["code_kept"] += 1
        elif ext in (".md", ".rst"):
            rec, rej = clean_document_text(
                decoded,
                doc_format=ext.lstrip("."),
                cfg=f_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
                scrub_secrets=scrub_secrets,
            )
            if rej:
                result.rejected.append(rej)
            elif rec:
                result.records.append(rec)
                stats["docs_kept"] += 1

    return result, stats


# ---------------------------------------------------------------------------
# Adapter Registry & Unified Dispatcher
# ---------------------------------------------------------------------------

# Exact mapping aligned 1:1 with `catalog/notion_catalog.json` `source_id` values
EXACT_SOURCE_ID_TO_ADAPTER: Dict[str, str] = {
    "mqt_bench": "mqt_bench",
    "nwqbench": "nwqbench",
    "feynman_circuits": "feynman",
    "feynman": "feynman",
    "mnisq_circuits": "mnisq",
    "mnisq": "mnisq",
    "queko_benchmark": "queko",
    "queko": "queko",
    "qaoakit": "qaoakit",
    "hamlib": "hamlib",
    "quantum_computing_stackexchange": "qc_stackexchange",
    "qc_stackexchange": "qc_stackexchange",
    "qiskit_textbook_and_quantumkatas": "qiskit_textbook",
    "qiskit_textbook": "qiskit_textbook",
    "qiskit_transpiler_migration_docs": "qiskit_v2",
    "qiskit_transpiler_docs": "qiskit_v2",
    "ibm_qiskit_core": "qiskit_v2",
    "qiskit": "qiskit_v2",
    "originq_qpanda2_qpanda3": "qpanda",
    "qpanda": "qpanda",
    "pasqal_pulser": "pulser",
    "pulser": "pulser",
    "dasatom": "dasatom",
    "ucla_vast_enola": "enola",
    "enola": "enola",
    "ucla_vast_zac": "zac",
    "zac": "zac",
    "mqt_qmap": "mqt_qmap",
    "baqis_zap": "baqis_zap",
    "quera_bloqade_kirin": "bloqade",
    "bloqade": "bloqade",
    "neura_parse_quantum_v3_1_0": "neura_parse",
    "neura_parse": "neura_parse",
    "pennylane_official_demos": "pennylane_demos",
    "pennylane_demos": "pennylane_demos",
    "quspect_arxiv_circuits": "arxiv_paper_isolated",
    "arxiv_quant_ph_compilation_papers": "arxiv_paper_isolated",
    "arxiv_quant_ph": "arxiv_paper_isolated",
}


def resolve_adapter_name(cfg: SourceConfig) -> str:
    """Resolve the domain adapter name from explicit `extra_options['adapter']` or `source_id`."""
    explicit = str(cfg.extra_options.get("adapter") or "").lower().strip()
    if explicit:
        return explicit

    sid = cfg.source_id.lower().replace("-", "_")
    if sid in EXACT_SOURCE_ID_TO_ADAPTER:
        return EXACT_SOURCE_ID_TO_ADAPTER[sid]

    if "mqt_bench" in sid or sid == "mqtbench":
        return "mqt_bench"
    if "nwqbench" in sid or "nwq_bench" in sid:
        return "nwqbench"
    if "feynman" in sid:
        return "feynman"
    if "mnisq" in sid:
        return "mnisq"
    if "queko" in sid:
        return "queko"
    if "qaoakit" in sid or "qaoa_kit" in sid:
        return "qaoakit"
    if "hamlib" in sid:
        return "hamlib"
    if "stackexchange" in sid or "stack_exchange" in sid or sid == "qc_se":
        return "qc_stackexchange"
    if "qiskit_textbook" in sid:
        return "qiskit_textbook"
    if "qiskit_transpiler" in sid or "ibm_qiskit" in sid or sid in ("qiskit", "qiskit_docs", "qiskit_v2"):
        return "qiskit_v2"
    if "qpanda" in sid:
        return "qpanda"
    if "pulser" in sid:
        return "pulser"
    for comp in ("dasatom", "enola", "zac", "mqt_qmap", "baqis_zap", "bloqade"):
        if comp in sid or (comp == "baqis_zap" and "zap" in sid and "neutral" in sid):
            return comp
    if "neura_parse" in sid or "neuraparse" in sid:
        return "neura_parse"
    if ("pennylane" in sid and "demo" in sid) or "pennylane_qml" in sid:
        return "pennylane_demos"
    if "quspect" in sid or "arxiv_circuit" in sid or "arxiv_quant_ph" in sid:
        return "arxiv_paper_isolated"
    return "generic"


def clean_source_with_adapter(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[CleanResult, Dict[str, Any]]:
    """Enforce F6 eval-isolation guard, verify raw_dir exists, and dispatch to domain adapter."""
    enforce_eval_isolation(cfg)
    raw_dir = Path(raw_dir)
    adapter_name = resolve_adapter_name(cfg)

    if not raw_dir.exists():
        missing = CleanResult(source_id=cfg.source_id)
        missing.rejected.append(
            {
                "source_id": cfg.source_id,
                "source_path": str(raw_dir),
                "reason": "raw_path_not_found",
            }
        )
        return missing, {"adapter": adapter_name, "error": "raw_path_not_found"}

    if adapter_name == "mqt_bench":
        return adapt_mqt_bench(
            raw_dir, cfg, strip_qasm_comments=strip_qasm_comments, reject_idle_qubits=reject_idle_qubits
        )
    if adapter_name == "nwqbench":
        return adapt_nwqbench(raw_dir, cfg)
    if adapter_name == "feynman":
        return adapt_feynman(raw_dir, cfg)
    if adapter_name == "mnisq":
        return adapt_mnisq(
            raw_dir, cfg, strip_qasm_comments=strip_qasm_comments, reject_idle_qubits=reject_idle_qubits
        )
    if adapter_name == "queko":
        return adapt_queko(
            raw_dir,
            cfg,
            scrub_secrets=scrub_secrets,
            strip_qasm_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
    if adapter_name == "qaoakit":
        return adapt_qaoakit(raw_dir, cfg)
    if adapter_name == "hamlib":
        return adapt_hamlib(raw_dir, cfg)
    if adapter_name == "qc_stackexchange":
        return adapt_qc_stackexchange(raw_dir, cfg)
    if adapter_name == "qiskit_textbook":
        return adapt_qiskit_textbook(raw_dir, cfg)
    if adapter_name in ("qiskit_v2", "qiskit", "qiskit_transpiler_docs"):
        return adapt_qiskit_v2(
            raw_dir,
            cfg,
            scrub_secrets=scrub_secrets,
            strip_qasm_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
    if adapter_name == "qpanda":
        return adapt_qpanda(
            raw_dir,
            cfg,
            scrub_secrets=scrub_secrets,
            strip_qasm_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
    if adapter_name == "pulser":
        return adapt_pulser(
            raw_dir,
            cfg,
            scrub_secrets=scrub_secrets,
            strip_qasm_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
    if adapter_name in _HARDWARE_COMPILER_CONTEXT:
        return adapt_neutral_atom_compiler(
            raw_dir,
            cfg,
            adapter_name,
            scrub_secrets=scrub_secrets,
            strip_qasm_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )
    if adapter_name == "neura_parse":
        return adapt_neura_parse(raw_dir, cfg, scrub_secrets=scrub_secrets)
    if adapter_name == "pennylane_demos":
        return adapt_pennylane_demos(raw_dir, cfg, scrub_secrets=scrub_secrets)
    if adapter_name in ("arxiv_paper_isolated", "quspect_arxiv_circuits", "arxiv_quant_ph"):
        return adapt_arxiv_paper_isolated(raw_dir, cfg)

    res = clean_source(
        raw_dir,
        cfg,
        scrub_secrets=scrub_secrets,
        strip_qasm_comments=strip_qasm_comments,
        reject_idle_qubits=reject_idle_qubits,
    )
    return res, {"adapter": "generic"}
