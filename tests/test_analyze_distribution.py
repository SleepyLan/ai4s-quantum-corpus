"""Comprehensive unit, regression, and end-to-end test suite for AI4S corpus distribution analytics.

Covers all 8 verification areas plus the ``pipeline/validate.py`` dominant
``modality``/``license`` regression fix:
  1. Multi-modality & multi-license single-source shards + ``validate.py`` regression
  2. Exact quantiles (p10..p99.9), Gini, HHI, N_eff, Lorenz curve, and JSD/TVD math
  3. 9-bin context-window bucketing and 4K/8K/32K/128K drop/truncate/chunk conservation
  4. QASM gate-family classification, canonical algorithm normalization, and Train-vs-Eval OOD detection
  5. Real CJK density, LaTeX math density, code comment ratio, semantic slices, and adapter unpackers
  6. Pipeline funnel conservation (cleaned - exact - near - contam == final) & decontamination matrix
  7. Deterministic tokenizer calibration (exact & stratified sample) and graceful degradation
     when ``tokenizers``, ``matplotlib``, or ``plotly`` are absent
  8. End-to-end workspace analysis, ``run_pipeline analyze``, ``--render-from``, 12 CSVs,
     real 300 DPI PNG+SVG chart rendering (when matplotlib present), and 100% offline HTML
     dashboard rendering (when plotly present)
"""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

from pipeline.analytics import charts as charts_mod
from pipeline.analytics import dashboard as dashboard_mod
from pipeline.analytics.aggregators import (
    ContextWindowSimulator,
    CorpusDistributionAnalyzer,
    ExactMetricAccumulator,
    build_funnel_report,
    compute_gini,
    compute_hhi_and_neff,
    compute_jsd_and_tvd,
    compute_lorenz_curve,
)
from pipeline.analytics.exporters import export_report_and_tables
from pipeline.analytics.extractors import (
    compute_cjk_metrics,
    compute_code_comment_density,
    compute_latex_math_density,
    extract_record_features,
    split_language_tags,
)
from pipeline.analytics.schema import (
    ALIGNMENT_DIMENSIONS,
    CSV_TABLE_FILENAMES,
    GATE_FAMILY_ORDER,
    LENGTH_BUCKET_LABELS,
    QUBIT_BUCKET_LABELS,
    assign_length_bucket,
    assign_qubit_bucket,
    classify_gate_family,
    classify_semantic_slice,
    normalize_algorithm_family,
)
from pipeline.analytics.tokenizer_calib import (
    CallableTokenizerBackend,
    TokenizerCalibrationSuite,
    parse_tokenizer_spec,
)
from pipeline.analyze_distribution import analyze_workspace, main as analyze_cli_main
from pipeline.cleaners import clean_text_hygiene
from pipeline.common import (
    AtomicJsonlWriter,
    atomic_write_json,
    build_record,
    sha256_file,
    sha256_text,
)
from pipeline.run_pipeline import main as pipeline_cli_main
from pipeline.validate import StreamingGroupStats


# ---------------------------------------------------------------------------
# Reusable synthetic record & workspace fixture builders
# ---------------------------------------------------------------------------
def _make_record(
    text: str,
    *,
    source_id: str = "src_a",
    source_name: str = "Source A",
    split_role: str = "train_pretrain",
    domain: str = "quantum_computing",
    subdomain: str = "quantum_algorithms",
    modality: str = "doc_markdown",
    language: str = "en",
    license_name: str = "Apache-2.0",
    stage_tag: str = "stage_1_quantum_base",
    source_path: str = "docs/readme.md",
    est_tokens_override: Optional[int] = None,
    extra_quality_signals: Optional[Dict[str, Any]] = None,
    structured: Optional[Dict[str, Any]] = None,
    extra_lineage: Optional[Dict[str, Any]] = None,
    record_id: Optional[str] = None,
) -> Dict[str, Any]:
    cleaned, signals = clean_text_hygiene(text, scrub_secrets=False)
    if extra_quality_signals:
        signals.update(extra_quality_signals)
    lineage: Dict[str, Any] = {
        "source_url": f"https://example.org/{source_id}",
        "source_path": source_path,
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "fetched_at": "2026-12-15T00:00:00Z",
        "raw_sha256": sha256_text(text),
    }
    if extra_lineage:
        lineage.update(extra_lineage)
    rec = build_record(
        source_id=source_id,
        source_name=source_name,
        split_role=split_role,
        domain=domain,
        subdomain=subdomain,
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag="eval_isolated" if split_role == "eval_only_isolated" else stage_tag,
        text=cleaned,
        structured=structured,
        quality_signals=signals,
        lineage=lineage,
        record_id=record_id,
    )
    if est_tokens_override is not None:
        rec["est_tokens"] = int(est_tokens_override)
    return rec


def _make_qasm_meta(
    *,
    qasm_version: str = "2.0",
    num_qubits: int = 8,
    gate_counts: Dict[str, int],
    idle_qubits: Optional[List[int]] = None,
    has_measurements: bool = True,
) -> Dict[str, Any]:
    total_gates = sum(gate_counts.values())
    two_q = sum(v for g, v in gate_counts.items() if g.lower() in {"cx", "cnot", "cz", "swap", "rzz", "ecr", "cp"})
    multi_q = sum(v for g, v in gate_counts.items() if g.lower() in {"ccx", "ccz", "mcx", "toffoli", "c3x"})
    idle = idle_qubits or []
    return {
        "qasm_version": qasm_version,
        "num_qubits": num_qubits,
        "num_clbits": num_qubits if has_measurements else 0,
        "total_gates": total_gates,
        "gate_counts": gate_counts,
        "two_qubit_gates": two_q,
        "multi_qubit_gates": multi_q,
        "two_qubit_gate_ratio": round(two_q / max(1, total_gates), 4),
        "idle_qubits": idle,
        "idle_qubit_count": len(idle),
        "has_idle_qubits": len(idle) > 0,
        "is_empty_circuit": total_gates == 0,
        "has_measurements": has_measurements,
        "custom_gates": [],
        "syntax_valid": True,
        "syntax_errors": [],
    }


def _build_rich_synthetic_workspace(root: Path) -> Dict[str, Any]:
    """Create a realistic mini workspace spanning Tier-1, Tier-2, Eval, manifests, and catalog."""
    final_dir = root / "final"
    manifests_dir = root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tier-1 Neutral-Atom F3 source with multi-modality records (README first, huge QASM later!)
    dasatom_records = [
        _make_record(
            "# DasAtom README\nDynamic neutral atom shuttling compiler documentation.",
            source_id="dasatom",
            source_name="DasAtom（动态原子穿梭编译器）",
            modality="doc_markdown",
            language="en",
            license_name="BSD-3-Clause",
            stage_tag="stage_2_neutral_atom",
            source_path="README.md",
            est_tokens_override=120,
        ),
        _make_record(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[16];\n" + ("cx q[0],q[1];\n" * 60),
            source_id="dasatom",
            source_name="DasAtom（动态原子穿梭编译器）",
            modality="circuit_qasm",
            language="openqasm2",
            license_name="BSD-3-Clause",
            stage_tag="stage_2_neutral_atom",
            source_path="benchmarks/qft_16.qasm",
            est_tokens_override=18000,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="2.0",
                    num_qubits=16,
                    gate_counts={"cx": 90, "rz": 60, "h": 30, "cz": 1},
                    idle_qubits=[15],
                )
            },
        ),
        _make_record(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[40];\n" + ("cx q[0],q[1];\n" * 120),
            source_id="dasatom",
            source_name="DasAtom（动态原子穿梭编译器）",
            modality="circuit_qasm",
            language="openqasm2",
            license_name="BSD-3-Clause",
            stage_tag="stage_2_neutral_atom",
            source_path="benchmarks/qaoa_maxcut_40.qasm",
            est_tokens_override=140000,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="2.0",
                    num_qubits=40,
                    gate_counts={"cx": 200, "ry": 80, "h": 40, "ccx": 4},
                )
            },
        ),
    ]

    # 2. Tier-1 Stage-3 Neutral-Atom SDK/Pulse + bundled QASM in mqt_qmap
    bloqade_records = [
        _make_record(
            "# Bloqade Neutral Atom compiler\n# 中性原子量子编译与调度实现\ndef compile_rydberg():\n    return 42\n",
            source_id="quera_bloqade_kirin",
            source_name="QuEra Bloqade / Kirin",
            modality="code",
            language="en+python",
            license_name="Apache-2.0",
            stage_tag="stage_3_high_quality_upsample",
            source_path="src/bloqade/compiler.py",
            est_tokens_override=600,
            extra_quality_signals={"code_meta": {"file_ext": ".py", "is_test_file": False}},
        ),
        _make_record(
            "# Unit test for pulse schedule\ndef test_pulse():\n    assert True\n",
            source_id="quera_bloqade_kirin",
            source_name="QuEra Bloqade / Kirin",
            modality="code",
            language="python",
            license_name="Apache-2.0",
            stage_tag="stage_3_high_quality_upsample",
            source_path="tests/analog/test_pulse.py",
            est_tokens_override=250,
            extra_quality_signals={"code_meta": {"file_ext": ".py", "is_test_file": True}},
        ),
    ]

    mqt_qmap_records = [
        _make_record(
            "OPENQASM 2.0;\nqreg q[64];\ncx q[0],q[1];\n",
            source_id="mqt_qmap",
            source_name="MQT QMAP",
            modality="circuit_qasm",
            language="openqasm2",
            license_name="MIT",
            stage_tag="stage_3_high_quality_upsample",
            source_path="examples/grover_64.qasm",
            est_tokens_override=9000,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="2.0",
                    num_qubits=64,
                    gate_counts={"cx": 150, "h": 64, "t": 32},
                )
            },
        ),
    ]

    # 3. Tier-1 Neura Parse (short docs) + HamLib + QUEKO + QAOAKit + QPanda (Chinese CJK!) + Notebook
    neura_records = [
        _make_record(
            "Explain quantum Fourier transform: $QFT|x\\rangle = \\frac{1}{\\sqrt{N}}\\sum_k e^{2\\pi i xk/N}|k\\rangle$.",
            source_id="neura_parse_quantum_v3_1_0",
            source_name="Neura Parse Quantum",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            stage_tag="stage_1_quantum_base",
            source_path="neura/0.json",
            est_tokens_override=310,
            extra_quality_signals={"adapter_meta": {"adapter": "neura_parse", "record_type": "qa_explanation"}},
            structured={
                "record_type": "qa_explanation",
                "category": "algorithms",
                "topic": "qft",
                "difficulty": "intermediate",
                "framework": "qiskit",
                "code_language": "python",
            },
        ),
        _make_record(
            "Write a Qiskit snippet for Bell state preparation with H and CX.",
            source_id="neura_parse_quantum_v3_1_0",
            source_name="Neura Parse Quantum",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            stage_tag="stage_1_quantum_base",
            source_path="neura/1.json",
            est_tokens_override=290,
            extra_quality_signals={"adapter_meta": {"adapter": "neura_parse", "record_type": "code_generation"}},
            structured={
                "record_type": "code_generation",
                "category": "sdk",
                "topic": "bell_state",
                "difficulty": "beginner",
                "framework": "qiskit",
                "code_language": "python",
            },
        ),
    ]

    qpanda_records = [
        _make_record(
            "// 本源量子 QPanda3 量子线路编译与噪声模拟中文文档和注释\n// 支持中性原子与超导量子芯片映射\nint build_circuit() { return 0; }\n",
            source_id="originq_qpanda2_qpanda3",
            source_name="本源量子 QPanda",
            modality="code",
            language="cpp",
            license_name="Apache-2.0",
            stage_tag="stage_1_quantum_base",
            source_path="qpanda3/src/compiler.cpp",
            est_tokens_override=800,
            extra_quality_signals={
                "code_meta": {"file_ext": ".cpp", "is_test_file": False},
                "adapter_meta": {"adapter": "qpanda", "sdk_version": "qpanda3"},
            },
        ),
    ]

    notebook_records = [
        _make_record(
            "# PennyLane Demo\nUse $H = -J \\sum Z_i Z_j$ for Ising simulation.",
            source_id="pennylane_official_demos",
            source_name="PennyLane Demos",
            modality="notebook",
            language="en+python",
            license_name="Apache-2.0",
            stage_tag="stage_3_high_quality_upsample",
            source_path="demos/ising_vqe.ipynb",
            est_tokens_override=1200,
            extra_quality_signals={
                "notebook_meta": {"code_cells": 6, "markdown_cells": 4, "stripped_binary_outputs": 2}
            },
        ),
    ]

    # 4. Tier-2 Research: arXiv (multi-license: CC-BY-4.0 & arXiv-nonexclusive) + MNISQ
    arxiv_records = [
        _make_record(
            "\\begin{equation} H = \\sum_i \\Omega_i \\sigma_x^i + \\sum_{i<j} V_{ij} n_i n_j \\end{equation} Neutral atom compilation.",
            source_id="arxiv_quant_ph_compilation_papers",
            source_name="arXiv quant-ph Papers",
            modality="paper_latex",
            language="en+latex",
            license_name="arXiv-nonexclusive-distrib-1.0",
            stage_tag="stage_1_quantum_base",
            source_path="2401.12345/main.tex",
            est_tokens_override=5200,
            extra_quality_signals={
                "adapter_meta": {
                    "adapter": "arxiv_paper_isolated",
                    "arxiv_id": "2401.12345",
                    "paper_license": "arXiv-nonexclusive-distrib-1.0",
                }
            },
            extra_lineage={"arxiv_id": "2401.12345", "group_id": "2401.12345"},
        ),
        _make_record(
            "Open access compilation paper under CC-BY-4.0 with formula $E_0 = \\langle \\psi | H | \\psi \\rangle$.",
            source_id="arxiv_quant_ph_compilation_papers",
            source_name="arXiv quant-ph Papers",
            modality="paper_latex",
            language="en+latex",
            license_name="CC-BY-4.0",
            stage_tag="stage_1_quantum_base",
            source_path="2402.54321/part1.tex",
            est_tokens_override=3400,
            extra_quality_signals={
                "adapter_meta": {
                    "adapter": "arxiv_paper_isolated",
                    "arxiv_id": "2402.54321",
                    "paper_license": "CC-BY-4.0",
                }
            },
            extra_lineage={"arxiv_id": "2402.54321", "group_id": "2402.54321"},
        ),
    ]

    # 5. Eval Isolated: QCircuitBench (100% OpenQASM 3.0 + heavy cz!) & General Anti-Forgetting
    qcb_records = [
        _make_record(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[8] q;\ncz q[0], q[1];\n",
            source_id="qcircuitbench",
            source_name="QCircuitBench",
            split_role="eval_only_isolated",
            modality="circuit_qasm",
            language="openqasm3",
            license_name="Apache-2.0",
            source_path="tasks/qft/qft_n8.qasm",
            est_tokens_override=900,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="3.0",
                    num_qubits=8,
                    gate_counts={"cz": 35, "cx": 15, "rx": 40, "ry": 30, "h": 12},
                )
            },
        ),
        _make_record(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[12] q;\ncz q[0], q[1];\n",
            source_id="qcircuitbench",
            source_name="QCircuitBench",
            split_role="eval_only_isolated",
            modality="circuit_qasm",
            language="openqasm3",
            license_name="Apache-2.0",
            source_path="tasks/vqe/vqe_n12.qasm",
            est_tokens_override=1500,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="3.0",
                    num_qubits=12,
                    gate_counts={"cz": 45, "cx": 10, "rz": 50, "my_custom_oracle": 5},
                )
            },
        ),
    ]

    antiforget_records = [
        _make_record(
            "Solve the following multiple choice chemistry problem from MMLU-Pro.",
            source_id="general_antiforgetting_eval_suite",
            source_name="General Anti-Forgetting Suite",
            split_role="eval_only_isolated",
            domain="general_reasoning",
            subdomain="mmlu_pro",
            modality="qa_benchmark",
            language="en",
            license_name="MIT",
            source_path="mmlu_pro/chem_01.json",
            est_tokens_override=400,
            structured={"benchmark": "mmlu_pro", "question": "What is pH?"},
        ),
        _make_record(
            "def has_close_elements(numbers, threshold): pass",
            source_id="general_antiforgetting_eval_suite",
            source_name="General Anti-Forgetting Suite",
            split_role="eval_only_isolated",
            domain="general_code",
            subdomain="humaneval_plus",
            modality="qa_benchmark",
            language="en+python",
            license_name="MIT",
            source_path="humaneval_plus/task_0.json",
            est_tokens_override=500,
            structured={"benchmark": "humaneval_plus", "task_id": "HumanEval/0"},
        ),
    ]

    shards = [
        ("train_tier1_permissive", "dasatom", dasatom_records),
        ("train_tier1_permissive", "quera_bloqade_kirin", bloqade_records),
        ("train_tier1_permissive", "mqt_qmap", mqt_qmap_records),
        ("train_tier1_permissive", "neura_parse_quantum_v3_1_0", neura_records),
        ("train_tier1_permissive", "originq_qpanda2_qpanda3", qpanda_records),
        ("train_tier1_permissive", "pennylane_official_demos", notebook_records),
        ("train_tier2_research", "arxiv_quant_ph_compilation_papers", arxiv_records),
        ("eval_isolated", "qcircuitbench", qcb_records),
        ("eval_isolated", "general_antiforgetting_eval_suite", antiforget_records),
    ]

    shard_hashes: Dict[str, str] = {}
    for tier_bucket, sid, recs in shards:
        p = final_dir / tier_bucket / sid / "records.jsonl"
        with AtomicJsonlWriter(p) as w:
            for r in recs:
                w.write(r)
        shard_hashes[str(p)] = sha256_file(p)

    # Create manifests with exact conservation: cleaned - exact - near - contam == final
    cleaning_sources = {
        "dasatom": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "scanned_files": 5, "record_count": 4, "rejected_count": 1},
        "quera_bloqade_kirin": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "scanned_files": 4, "record_count": 2, "rejected_count": 0},
        "mqt_qmap": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "scanned_files": 2, "record_count": 1, "rejected_count": 0},
        "neura_parse_quantum_v3_1_0": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "scanned_files": 1, "record_count": 5, "rejected_count": 0},
        "originq_qpanda2_qpanda3": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "scanned_files": 2, "record_count": 1, "rejected_count": 0},
        "pennylane_official_demos": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "scanned_files": 1, "record_count": 1, "rejected_count": 0},
        "arxiv_quant_ph_compilation_papers": {"split_role": "train_pretrain", "license_tier": "train_tier2_research", "scanned_files": 4, "record_count": 3, "rejected_count": 0},
        "qcircuitbench": {"split_role": "eval_only_isolated", "license_tier": "eval_isolated", "scanned_files": 2, "record_count": 2, "rejected_count": 0},
        "general_antiforgetting_eval_suite": {"split_role": "eval_only_isolated", "license_tier": "eval_isolated", "scanned_files": 2, "record_count": 2, "rejected_count": 0},
    }
    atomic_write_json(manifests_dir / "cleaning_report.json", {"sources": cleaning_sources})

    dedup_report = {
        "summary": {
            "exact_duplicates_removed": 2,
            "exact_within_source": 1,
            "exact_cross_source": 1,
            "near_duplicates_removed": 2,
            "near_within_source": 2,
            "near_cross_source": 0,
        },
        "sources": {
            "dasatom": {"record_count": 3, "bucket": "train_tier1_permissive"},
            "quera_bloqade_kirin": {"record_count": 2, "bucket": "train_tier1_permissive"},
            "mqt_qmap": {"record_count": 1, "bucket": "train_tier1_permissive"},
            "neura_parse_quantum_v3_1_0": {"record_count": 2, "bucket": "train_tier1_permissive"},
            "originq_qpanda2_qpanda3": {"record_count": 1, "bucket": "train_tier1_permissive"},
            "pennylane_official_demos": {"record_count": 1, "bucket": "train_tier1_permissive"},
            "arxiv_quant_ph_compilation_papers": {"record_count": 3, "bucket": "train_tier2_research"},
        },
        "exact_duplicate_audit": [
            {"duplicate_source_id": "dasatom", "kept_source_id": "mqt_qmap"},
            {"duplicate_source_id": "neura_parse_quantum_v3_1_0", "kept_source_id": "neura_parse_quantum_v3_1_0"},
        ],
        "near_duplicate_audit": [
            {"duplicate_source_id": "neura_parse_quantum_v3_1_0", "kept_source_id": "neura_parse_quantum_v3_1_0"},
            {"duplicate_source_id": "neura_parse_quantum_v3_1_0", "kept_source_id": "neura_parse_quantum_v3_1_0"},
        ],
    }
    atomic_write_json(manifests_dir / "dedup_report.json", dedup_report)

    decontam_report = {
        "by_train_source": {
            "dasatom": {"scanned": 3, "clean": 3, "contaminated": 0},
            "quera_bloqade_kirin": {"scanned": 2, "clean": 2, "contaminated": 0},
            "mqt_qmap": {"scanned": 1, "clean": 1, "contaminated": 0},
            "neura_parse_quantum_v3_1_0": {"scanned": 2, "clean": 2, "contaminated": 0},
            "originq_qpanda2_qpanda3": {"scanned": 1, "clean": 1, "contaminated": 0},
            "pennylane_official_demos": {"scanned": 1, "clean": 1, "contaminated": 0},
            "arxiv_quant_ph_compilation_papers": {"scanned": 3, "clean": 2, "contaminated": 1},
        },
        "matches": [
            {
                "train_source_id": "arxiv_quant_ph_compilation_papers",
                "matched_eval_sources": ["qcircuitbench"],
                "match_types": ["ngram_13"],
                "sample_span": "openqasm quantum fourier transform unitary gate decomposition",
            }
        ],
    }
    atomic_write_json(manifests_dir / "decontamination_report.json", decontam_report)

    catalog_path = root / "catalog.json"
    atomic_write_json(
        catalog_path,
        {
            "entries": [
                {"source_id": "dasatom", "notion_properties": {"功能分类": "F3｜中性原子硬件与调度"}},
                {"source_id": "quera_bloqade_kirin", "notion_properties": {"功能分类": "F3｜中性原子硬件与调度"}},
                {"source_id": "mqt_qmap", "notion_properties": {"功能分类": "F3｜中性原子硬件与调度"}},
                {"source_id": "neura_parse_quantum_v3_1_0", "notion_properties": {"功能分类": "F5｜手册教程与论文语料"}},
                {"source_id": "originq_qpanda2_qpanda3", "notion_properties": {"功能分类": "F2｜量子编译与SDK源码"}},
                {"source_id": "pennylane_official_demos", "notion_properties": {"功能分类": "F5｜手册教程与论文语料"}},
                {"source_id": "arxiv_quant_ph_compilation_papers", "notion_properties": {"功能分类": "F5｜手册教程与论文语料"}},
                {"source_id": "qcircuitbench", "notion_properties": {"功能分类": "F6｜评测Benchmark（隔离）"}},
                {
                    "source_id": "general_antiforgetting_eval_suite",
                    "notion_properties": {"功能分类": "F6｜评测Benchmark（隔离）", "领域归属": "非量子通用"},
                },
            ]
        },
    )

    train_records = (
        dasatom_records
        + bloqade_records
        + mqt_qmap_records
        + neura_records
        + qpanda_records
        + notebook_records
        + arxiv_records
    )
    eval_records = qcb_records + antiforget_records

    return {
        "workspace": root,
        "catalog_path": catalog_path,
        "shard_hashes": shard_hashes,
        "expected_train_records": len(train_records),
        "expected_eval_records": len(eval_records),
        "expected_train_tokens": sum(r["est_tokens"] for r in train_records),
        "expected_eval_tokens": sum(r["est_tokens"] for r in eval_records),
    }


# ---------------------------------------------------------------------------
# 1. Multi-modality / multi-license single-source & validate.py regression test
# ---------------------------------------------------------------------------
class TestMultimodalSingleSourceAndValidateFix(unittest.TestCase):
    def test_validate_by_source_uses_token_dominant_modality_and_license(self) -> None:
        """Regression test for validate.py:362-374 first-record modality/license latching bug."""
        stats = StreamingGroupStats()

        # First record is tiny README (doc_markdown, MIT), subsequent huge records are QASM (BSD-3-Clause)
        rec_readme = _make_record(
            "Tiny README",
            source_id="dasatom",
            modality="doc_markdown",
            license_name="MIT",
            est_tokens_override=50,
        )
        rec_qasm = _make_record(
            "OPENQASM 2.0; qreg q[4]; cx q[0], q[1];",
            source_id="dasatom",
            modality="circuit_qasm",
            license_name="BSD-3-Clause",
            est_tokens_override=50000,
        )
        # arXiv multi-license shard: first record nonexclusive, larger CC-BY-4.0 slice
        rec_arx_1 = _make_record(
            "Paper A nonexclusive",
            source_id="arxiv_quant_ph_compilation_papers",
            modality="paper_latex",
            license_name="arXiv-nonexclusive-distrib-1.0",
            est_tokens_override=1000,
        )
        rec_arx_2 = _make_record(
            "Paper B CC-BY-4.0",
            source_id="arxiv_quant_ph_compilation_papers",
            modality="paper_latex",
            license_name="CC-BY-4.0",
            est_tokens_override=4000,
        )

        stats.add_record(rec_readme, tier_bucket="train_tier1_permissive")
        stats.add_record(rec_qasm, tier_bucket="train_tier1_permissive")
        stats.add_record(rec_arx_1, tier_bucket="train_tier2_research")
        stats.add_record(rec_arx_2, tier_bucket="train_tier2_research")

        out = stats.finalize()
        by_src = out["distributions"]["by_source"]

        # Must reflect token-dominant modality & license, NOT first-record values!
        self.assertEqual(by_src["dasatom"]["modality"], "circuit_qasm")
        self.assertEqual(by_src["dasatom"]["license"], "BSD-3-Clause")
        self.assertEqual(by_src["dasatom"]["modalities"], {"circuit_qasm": 50000, "doc_markdown": 50})
        self.assertEqual(by_src["dasatom"]["licenses"], {"BSD-3-Clause": 50000, "MIT": 50})

        self.assertEqual(by_src["arxiv_quant_ph_compilation_papers"]["license"], "CC-BY-4.0")
        self.assertEqual(
            by_src["arxiv_quant_ph_compilation_papers"]["licenses"],
            {"CC-BY-4.0": 4000, "arXiv-nonexclusive-distrib-1.0": 1000},
        )

    def test_analyzer_source_x_modality_and_source_x_license_conservation(self) -> None:
        analyzer = CorpusDistributionAnalyzer()
        recs = [
            _make_record("README", source_id="dasatom", modality="doc_markdown", license_name="MIT", est_tokens_override=100),
            _make_record("QASM", source_id="dasatom", modality="circuit_qasm", license_name="BSD-3-Clause", est_tokens_override=9900),
            _make_record("Tex1", source_id="arxiv_quant_ph_compilation_papers", modality="paper_latex", license_name="arXiv-nonexclusive-distrib-1.0", est_tokens_override=3000),
            _make_record("Tex2", source_id="arxiv_quant_ph_compilation_papers", modality="paper_latex", license_name="CC-BY-4.0", est_tokens_override=2000),
        ]
        for r in recs:
            tier = "train_tier2_research" if "arxiv" in r["source_id"] else "train_tier1_permissive"
            analyzer.add_feature(extract_record_features(r, tier_bucket=tier))
        rep = analyzer.finalize()

        src_das = rep["train"]["by_source"]["dasatom"]
        self.assertEqual(src_das["dominant_modality"], "circuit_qasm")
        self.assertEqual(src_das["dominant_license"], "BSD-3-Clause")
        self.assertEqual(src_das["modalities"]["circuit_qasm"]["est_tokens"], 9900)
        self.assertEqual(src_das["modalities"]["doc_markdown"]["est_tokens"], 100)

        sx_mod = rep["cross_tabs"]["source_x_modality"]
        sx_lic = rep["cross_tabs"]["source_x_license"]
        self.assertEqual(sum(r["est_tokens"] for r in sx_mod), 15000)
        self.assertEqual(sum(r["est_tokens"] for r in sx_lic), 15000)

    def test_tier2_arxiv_ccby4_does_not_leak_into_tier1_alignment(self) -> None:
        """Regression test (#99/#100): Tier-2 arXiv CC-BY-4.0 must not bleed into tier1_vs_eval."""
        analyzer = CorpusDistributionAnalyzer()
        recs = [
            (
                _make_record(
                    "Tier1 QASM",
                    source_id="dasatom",
                    modality="circuit_qasm",
                    license_name="BSD-3-Clause",
                    est_tokens_override=10000,
                ),
                "train_tier1_permissive",
            ),
            (
                _make_record(
                    "Tier2 arXiv nonexclusive",
                    source_id="arxiv_quant_ph_compilation_papers",
                    modality="paper_latex",
                    license_name="arXiv-nonexclusive-distrib-1.0",
                    est_tokens_override=3000,
                ),
                "train_tier2_research",
            ),
            (
                _make_record(
                    "Tier2 arXiv CC-BY-4.0 (permissive license inside Tier-2 shard)",
                    source_id="arxiv_quant_ph_compilation_papers",
                    modality="paper_latex",
                    license_name="CC-BY-4.0",
                    est_tokens_override=2500,
                ),
                "train_tier2_research",
            ),
            (
                _make_record(
                    "Eval QASM",
                    source_id="qcircuitbench",
                    split_role="eval_only_isolated",
                    modality="circuit_qasm",
                    license_name="Apache-2.0",
                    est_tokens_override=1000,
                ),
                "eval_isolated",
            ),
        ]
        for r, tb in recs:
            analyzer.add_feature(extract_record_features(r, tier_bucket=tb))
        rep = analyzer.finalize()

        self.assertEqual(rep["overall"]["train_tier1_est_tokens"], 10000)
        self.assertEqual(rep["overall"]["train_tier2_est_tokens"], 5500)
        t1_align = rep["train_eval_alignment"]["tier1_vs_eval"]
        for dim in ("modality", "length_bin", "domain"):
            self.assertEqual(
                t1_align[dim]["train_total"],
                10000,
                msg=f"Tier-2 CC-BY-4.0 leaked into tier1_vs_eval.{dim}",
            )

    def test_quspect_arxiv_circuits_does_not_bleed_into_arxiv_adapter_breakdown(self) -> None:
        """Regression test (#99/#100): quspect_arxiv_circuits structured_data must not enter adapter_breakdowns.arxiv."""
        analyzer = CorpusDistributionAnalyzer()
        arx_paper = _make_record(
            "\\begin{equation} H = Z_0 Z_1 \\end{equation}",
            source_id="arxiv_quant_ph_compilation_papers",
            modality="paper_latex",
            license_name="CC-BY-4.0",
            est_tokens_override=4000,
            extra_quality_signals={
                "adapter_meta": {
                    "adapter": "arxiv_paper_isolated",
                    "arxiv_id": "2401.99999",
                    "paper_license": "CC-BY-4.0",
                }
            },
        )
        quspect_row = _make_record(
            '{"n_qubits": 8, "depth": 12}',
            source_id="quspect_arxiv_circuits",
            modality="structured_data",
            license_name="CC-BY-4.0 (data) / MIT (tools)",
            est_tokens_override=500,
            extra_quality_signals={
                "adapter_meta": {
                    "adapter": "arxiv_paper_isolated",
                    "arxiv_id": "2305.11111",
                    "paper_license": "CC-BY-4.0 (data) / MIT (tools)",
                }
            },
        )
        analyzer.add_feature(extract_record_features(arx_paper, tier_bucket="train_tier2_research"))
        analyzer.add_feature(extract_record_features(quspect_row, tier_bucket="train_tier1_permissive"))
        rep = analyzer.finalize()

        arx_adp = rep["adapter_breakdowns"]["arxiv"]
        self.assertEqual(arx_adp["record_count"], 1)
        self.assertEqual(arx_adp["est_tokens"], 4000)
        self.assertEqual(arx_adp["unique_papers"], 1)
        self.assertEqual(list(arx_adp["by_license_records"].keys()), ["CC-BY-4.0"])
        self.assertNotIn("CC-BY-4.0 (data) / MIT (tools)", arx_adp["by_license_records"])


# ---------------------------------------------------------------------------
# 2. Exact quantiles, Gini, HHI, N_eff, Lorenz curve, and JSD/TVD math
# ---------------------------------------------------------------------------
class TestExactMathAndConcentration(unittest.TestCase):
    def test_exact_metric_accumulator_quantiles_and_moments(self) -> None:
        acc = ExactMetricAccumulator(as_int=True)
        for v in range(1, 1001):  # 1..1000
            acc.add(v)
        st = acc.finalize()
        self.assertEqual(st["count"], 1000)
        self.assertEqual(st["sum"], 500500)
        self.assertAlmostEqual(st["mean"], 500.5, places=2)
        self.assertEqual(st["min"], 1)
        self.assertEqual(st["max"], 1000)
        self.assertEqual(st["p10"], 101)
        self.assertEqual(st["p25"], 251)
        self.assertEqual(st["p50"], 500)
        self.assertEqual(st["p75"], 750)
        self.assertEqual(st["p90"], 900)
        self.assertEqual(st["p95"], 950)
        self.assertEqual(st["p99"], 990)
        self.assertEqual(st["p99_9"], 999)

        empty = ExactMetricAccumulator(as_int=True).finalize()
        self.assertEqual(empty["count"], 0)
        self.assertEqual(empty["p99_9"], 0)

    def test_gini_hhi_neff_and_lorenz_analytic_values(self) -> None:
        # Uniform distribution: Gini=0, HHI=1/N, N_eff=N
        self.assertAlmostEqual(compute_gini([10, 10, 10, 10]), 0.0, places=6)
        hhi_u, neff_u = compute_hhi_and_neff([25, 25, 25, 25])
        self.assertAlmostEqual(hhi_u, 0.25, places=6)
        self.assertAlmostEqual(neff_u, 4.0, places=4)

        # Analytic Gini for [1, 2, 3, 4]: sum((2i-5)*x_i)/(4*10) = (-3*1 - 1*2 + 1*3 + 3*4)/40 = 10/40 = 0.25
        self.assertAlmostEqual(compute_gini([4, 1, 3, 2]), 0.25, places=6)
        # Extreme single-whale over 4 items: [0, 0, 0, 100] -> (3*100)/(4*100) = 0.75
        self.assertAlmostEqual(compute_gini([0, 0, 0, 100]), 0.75, places=6)

        # Two-element HHI: 0.8^2 + 0.2^2 = 0.68 -> N_eff = 1 / 0.68
        hhi_2, neff_2 = compute_hhi_and_neff([80, 20])
        self.assertAlmostEqual(hhi_2, 0.68, places=6)
        self.assertAlmostEqual(neff_2, 1.0 / 0.68, places=3)

        # Lorenz curve properties: 21 points, endpoints (0,0)-(1,1), monotone & below diagonal
        lorenz = compute_lorenz_curve([1, 2, 3, 4, 100], num_points=20)
        self.assertEqual(len(lorenz), 21)
        self.assertEqual(lorenz[0], {"pop_share": 0.0, "val_share": 0.0})
        self.assertEqual(lorenz[-1], {"pop_share": 1.0, "val_share": 1.0})
        for prev, cur in zip(lorenz, lorenz[1:]):
            self.assertLessEqual(prev["val_share"], cur["val_share"] + 1e-9)
            self.assertLessEqual(cur["val_share"], cur["pop_share"] + 1e-6)

    def test_jsd_and_tvd_analytic_values(self) -> None:
        # Identical distributions -> 0
        same = compute_jsd_and_tvd({"a": 50, "b": 50}, {"a": 100, "b": 100})
        self.assertTrue(same["comparable"])
        self.assertAlmostEqual(same["jsd"], 0.0, places=6)
        self.assertAlmostEqual(same["tvd"], 0.0, places=6)

        # Completely disjoint -> JSD = 1.0 (base-2), TVD = 1.0
        disj = compute_jsd_and_tvd({"a": 100}, {"b": 100})
        self.assertAlmostEqual(disj["jsd"], 1.0, places=6)
        self.assertAlmostEqual(disj["tvd"], 1.0, places=6)

        # Analytic P=(0.5, 0.5), Q=(1.0, 0.0) -> M=(0.75, 0.25)
        expected_jsd = 0.5 * (0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(0.5 / 0.25)) + 0.5 * (
            1.0 * math.log2(1.0 / 0.75)
        )
        res = compute_jsd_and_tvd({"a": 50, "b": 50}, {"a": 100, "b": 0})
        self.assertAlmostEqual(res["jsd"], expected_jsd, places=5)
        self.assertAlmostEqual(res["tvd"], 0.5, places=6)


# ---------------------------------------------------------------------------
# 3. Context-window 9-bin bucketing & 4K/8K/32K/128K simulation conservation
# ---------------------------------------------------------------------------
class TestContextBucketsAndWindowSimulation(unittest.TestCase):
    def test_length_bucket_boundaries(self) -> None:
        cases = [
            (0, "<512"),
            (511, "<512"),
            (512, "512-2K"),
            (2047, "512-2K"),
            (2048, "2K-4K"),
            (4095, "2K-4K"),
            (4096, "4K-8K"),
            (8191, "4K-8K"),
            (8192, "8K-16K"),
            (16383, "8K-16K"),
            (16384, "16K-32K"),
            (32767, "16K-32K"),
            (32768, "32K-64K"),
            (65535, "32K-64K"),
            (65536, "64K-128K"),
            (131071, "64K-128K"),
            (131072, ">128K"),
            (2_100_000, ">128K"),
        ]
        self.assertEqual(len(LENGTH_BUCKET_LABELS), 9)
        for tok, expected in cases:
            self.assertEqual(assign_length_bucket(tok), expected, msg=f"token={tok}")

    def test_context_window_simulation_conservation(self) -> None:
        sim = ContextWindowSimulator()
        docs = [
            (500, "doc_markdown", "src_short"),
            (6000, "code", "src_mid"),
            (40000, "circuit_qasm", "src_long"),
            (200000, "circuit_qasm", "src_whale"),
        ]
        total_tokens = sum(t for t, _, _ in docs)
        for t, mod, sid in docs:
            sim.add(t, modality=mod, source_id=sid)
        res = sim.finalize()

        self.assertEqual(set(res.keys()), {"4096", "8192", "32768", "131072"})
        for w_str, entry in res.items():
            w = int(w_str)
            self.assertEqual(entry["total_docs"], len(docs))
            self.assertEqual(entry["total_tokens"], total_tokens)
            # Conservation: drop_retained + overlong == total_tokens
            self.assertEqual(
                entry["drop_overlong"]["retained_tokens"] + entry["overlong_tokens"],
                total_tokens,
            )
            # Conservation: truncate_retained + truncated_tokens == total_tokens
            self.assertEqual(
                entry["truncate"]["retained_tokens"] + entry["truncate"]["truncated_tokens"],
                total_tokens,
            )
            expected_trunc = sum(min(t, w) for t, _, _ in docs)
            self.assertEqual(entry["truncate"]["retained_tokens"], expected_trunc)
            # Sliding chunk retains 100% unique tokens and expands >= 1.0x
            self.assertEqual(entry["sliding_chunk"]["unique_token_retention_pct"], 100.0)
            self.assertGreaterEqual(entry["sliding_chunk"]["chunk_expansion_ratio"], 1.0)
            # Monotonic retention: drop <= truncate <= 100%
            self.assertLessEqual(
                entry["drop_overlong"]["token_retention_pct"],
                entry["truncate"]["token_retention_pct"],
            )


# ---------------------------------------------------------------------------
# 4. QASM gate-family classification, algorithm normalization & OOD detection
# ---------------------------------------------------------------------------
class TestQasmFeaturesAndOodAlignment(unittest.TestCase):
    def test_gate_family_and_qubit_buckets(self) -> None:
        self.assertEqual(len(QUBIT_BUCKET_LABELS), 7)
        self.assertEqual(assign_qubit_bucket(5), "1-5")
        self.assertEqual(assign_qubit_bucket(6), "6-10")
        self.assertEqual(assign_qubit_bucket(50), "21-50")
        self.assertEqual(assign_qubit_bucket(501), ">500")

        self.assertEqual(classify_gate_family("cz"), "NA_NATIVE")
        self.assertEqual(classify_gate_family("phasedxz"), "NA_NATIVE")
        self.assertEqual(classify_gate_family("cx"), "SC_NATIVE")
        self.assertEqual(classify_gate_family("ecr"), "SC_NATIVE")
        self.assertEqual(classify_gate_family("h"), "CLIFFORD_T")
        self.assertEqual(classify_gate_family("t"), "CLIFFORD_T")
        self.assertEqual(classify_gate_family("ccx"), "MULTI_QUBIT")
        self.assertEqual(classify_gate_family("c4x"), "MULTI_QUBIT")
        self.assertEqual(classify_gate_family("oracle_blackbox"), "CUSTOM_ORACLE")

    def test_canonical_algorithm_family_normalization(self) -> None:
        self.assertEqual(normalize_algorithm_family(explicit_family="qft_16"), "qft")
        self.assertEqual(normalize_algorithm_family(explicit_family="quantum_fourier_transform"), "qft")
        self.assertEqual(normalize_algorithm_family(source_path="benchmarks/qaoa_maxcut_n12.qasm"), "qaoa")
        self.assertEqual(normalize_algorithm_family(source_path="feynman/grover_5.qasm"), "grover")
        self.assertEqual(normalize_algorithm_family(source_path="feynman/barenco_tof_10.qasm"), "arithmetic")
        self.assertEqual(normalize_algorithm_family(source_path="hamlib/tfim_1d_12q.qasm"), "ising_tfim")
        self.assertEqual(normalize_algorithm_family(source_path="queko/20QBT_45CYC_QSE_0.qasm", source_id="queko_benchmark"), "random_qv")

    def test_qasm_train_eval_ood_mismatch_detection(self) -> None:
        analyzer = CorpusDistributionAnalyzer()
        # Train: QASM 2.0, 99% cx / 1% cz among 2Q gates
        tr = _make_record(
            "OPENQASM 2.0;\nqreg q[12];\ncx q[0],q[1];\n",
            source_id="mqt_bench",
            modality="circuit_qasm",
            language="openqasm2",
            source_path="mqt/qft_12.qasm",
            est_tokens_override=2000,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="2.0",
                    num_qubits=12,
                    gate_counts={"cx": 99, "cz": 1, "h": 20},
                )
            },
        )
        # Eval: QASM 3.0, 50% cz / 50% cx among 2Q gates -> 50x cz ratio!
        ev = _make_record(
            "OPENQASM 3.0;\nqubit[6] q;\ncz q[0], q[1];\n",
            source_id="qcircuitbench",
            split_role="eval_only_isolated",
            modality="circuit_qasm",
            language="openqasm3",
            source_path="qcb/grover_6.qasm",
            est_tokens_override=1000,
            extra_quality_signals={
                "qasm_meta": _make_qasm_meta(
                    qasm_version="3.0",
                    num_qubits=6,
                    gate_counts={"cx": 25, "cz": 25, "rx": 30},
                )
            },
        )
        analyzer.add_feature(extract_record_features(tr, tier_bucket="train_tier1_permissive"))
        analyzer.add_feature(extract_record_features(ev, tier_bucket="eval_isolated"))
        rep = analyzer.finalize()

        kc = rep["qasm_deep_dive"]["key_contrasts"]
        self.assertAlmostEqual(kc["train_qasm2_pct"], 100.0, places=2)
        self.assertAlmostEqual(kc["eval_qasm3_pct"], 100.0, places=2)
        self.assertAlmostEqual(kc["train_cz_share_of_2q_pct"], 1.0, places=2)
        self.assertAlmostEqual(kc["eval_cz_share_of_2q_pct"], 50.0, places=2)
        self.assertAlmostEqual(kc["cz_2q_share_ratio_eval_vs_train"], 50.0, places=2)
        self.assertEqual(rep["train_eval_alignment"]["all_train_vs_eval"]["qasm_version"]["jsd"], 1.0)
        self.assertEqual(tuple(rep["train_eval_alignment"]["dimensions"]), ALIGNMENT_DIMENSIONS)


# ---------------------------------------------------------------------------
# 5. CJK density, LaTeX density, comment ratio, semantic slices & adapters
# ---------------------------------------------------------------------------
class TestLanguageQualityAndAdapterUnpackers(unittest.TestCase):
    def test_language_split_and_text_densities(self) -> None:
        self.assertEqual(split_language_tags("en+python")[:2], ("en", "python"))
        self.assertEqual(split_language_tags("zh+cpp+python")[:2], ("zh", "cpp"))
        self.assertEqual(split_language_tags("en+zh+openqasm3")[:2], ("bilingual", "openqasm3"))
        self.assertEqual(split_language_tags("openqasm2")[:2], ("none", "openqasm2"))

        cjk_n, cjk_r = compute_cjk_metrics("量子计算 quantum")
        self.assertEqual(cjk_n, 4)
        self.assertAlmostEqual(cjk_r, 4 / 12, places=4)
        self.assertEqual(compute_cjk_metrics("pure ascii text"), (0, 0.0))

        latex_d = compute_latex_math_density("Energy $E = mc^2$ and $$H|\\psi\\rangle = E|\\psi\\rangle$$.")
        self.assertGreater(latex_d, 0.35)

        comment_d = compute_code_comment_density("# comment 1\n// comment 2\nx = 1\ny = 2\n")
        self.assertAlmostEqual(comment_d, 0.5, places=4)

    def test_semantic_slice_decomposes_f3_bundled_qasm_from_true_na(self) -> None:
        self.assertEqual(
            classify_semantic_slice(source_id="dasatom", modality="circuit_qasm", domain="quantum_computing", functional_category="F3"),
            "na_bundled_circuits",
        )
        self.assertEqual(
            classify_semantic_slice(source_id="quera_bloqade_kirin", modality="code", domain="quantum_computing", functional_category="F3", source_path="src/kirin/ir.py"),
            "na_compiler_sdk_ir",
        )
        self.assertEqual(
            classify_semantic_slice(source_id="pasqal_pulser", modality="code", domain="quantum_computing", functional_category="F3", source_path="pulser/pulse.py"),
            "na_pulse_analog",
        )
        self.assertEqual(
            classify_semantic_slice(source_id="general_antiforgetting_eval_suite", modality="qa_benchmark", domain="general_reasoning", functional_category="F6"),
            "general_non_quantum",
        )

    def test_all_specialized_adapter_unpackers(self) -> None:
        analyzer = CorpusDistributionAnalyzer()
        adapter_recs = [
            _make_record(
                "Neura Q&A",
                source_id="neura_parse_quantum_v3_1_0",
                est_tokens_override=300,
                extra_quality_signals={"adapter_meta": {"adapter": "neura_parse", "record_type": "theory"}},
                structured={"record_type": "theory", "category": "qec", "topic": "surface_code", "difficulty": "hard", "framework": "stim", "code_language": "python"},
            ),
            _make_record(
                "HamLib Ising",
                source_id="hamlib",
                modality="circuit_qasm",
                source_path="condensedmatter/tfim/tfim_10.hdf5",
                est_tokens_override=1500,
                extra_quality_signals={"adapter_meta": {"adapter": "hamlib", "dataset_key": "tfim_1d", "truncated": True, "included_terms": 100, "total_terms": 200}},
            ),
            _make_record(
                "QUEKO",
                source_id="queko_benchmark",
                modality="circuit_qasm",
                est_tokens_override=2000,
                extra_quality_signals={"adapter_meta": {"adapter": "queko", "suite": "BNTF", "known_opt_depth": 25, "target_qubits": 16, "solution_mapping": [0, 1]}},
            ),
            _make_record(
                "QAOAKit",
                source_id="qaoakit",
                modality="structured_data",
                est_tokens_override=400,
                extra_quality_signals={"adapter_meta": {"adapter": "qaoakit", "stratum": {"n_nodes": 10, "avg_degree_bin": "3", "p": 2}}},
            ),
            _make_record(
                "MNISQ",
                source_id="mnisq_circuits",
                modality="circuit_qasm",
                source_path="mnist/circ_0.qasm",
                est_tokens_override=1200,
                extra_quality_signals={"adapter_meta": {"adapter": "mnisq", "skeleton_hash": "abc123", "subset": "mnist"}},
            ),
            _make_record(
                "QC SE QA",
                source_id="quantum_computing_stackexchange",
                modality="doc_markdown",
                est_tokens_override=500,
                extra_quality_signals={"adapter_meta": {"adapter": "qc_stackexchange", "question_id": "q1", "question_score": 12, "answer_score": 18, "is_accepted": True, "tags": ["qiskit", "transpiler"]}},
            ),
            _make_record(
                "arXiv chunk 1",
                source_id="arxiv_quant_ph_compilation_papers",
                modality="paper_latex",
                license_name="CC-BY-4.0",
                est_tokens_override=1000,
                extra_quality_signals={"adapter_meta": {"adapter": "arxiv_paper_isolated", "arxiv_id": "2405.00001", "paper_license": "CC-BY-4.0"}},
            ),
            _make_record(
                "arXiv chunk 2 same paper",
                source_id="arxiv_quant_ph_compilation_papers",
                modality="paper_latex",
                license_name="CC-BY-4.0",
                est_tokens_override=800,
                extra_quality_signals={"adapter_meta": {"adapter": "arxiv_paper_isolated", "arxiv_id": "2405.00001", "paper_license": "CC-BY-4.0"}},
            ),
            _make_record(
                "QPanda3 code",
                source_id="originq_qpanda2_qpanda3",
                modality="code",
                est_tokens_override=600,
                extra_quality_signals={"adapter_meta": {"adapter": "qpanda", "sdk_version": "qpanda3"}},
            ),
            _make_record(
                "LiveCodeBench eval",
                source_id="general_antiforgetting_eval_suite",
                split_role="eval_only_isolated",
                domain="general_code",
                modality="qa_benchmark",
                source_path="livecodebench/p1.json",
                est_tokens_override=700,
                structured={"benchmark": "livecodebench"},
            ),
        ]
        for r in adapter_recs:
            tb = "eval_isolated" if r["split_role"] == "eval_only_isolated" else "train_tier1_permissive"
            analyzer.add_feature(extract_record_features(r, tier_bucket=tb))
        adp = analyzer.finalize()["adapter_breakdowns"]

        self.assertEqual(adp["neura_parse"]["record_count"], 1)
        self.assertIn("theory", adp["neura_parse"]["by_record_type"])
        self.assertEqual(adp["hamlib"]["truncated_count"], 1)
        self.assertAlmostEqual(adp["hamlib"]["avg_term_retention_ratio"], 0.5, places=3)
        self.assertEqual(adp["queko"]["solution_mapping_attached_count"], 1)
        self.assertEqual(adp["queko"]["known_opt_depth_stats"]["max"], 25)
        self.assertEqual(adp["qaoakit"]["record_count"], 1)
        self.assertEqual(adp["mnisq"]["unique_skeletons"], 1)
        self.assertEqual(adp["qc_stackexchange"]["accepted_rate_pct"], 100.0)
        self.assertEqual(adp["arxiv"]["unique_papers"], 1)
        self.assertEqual(adp["arxiv"]["record_count"], 2)
        self.assertEqual(adp["arxiv"]["by_license_records"]["CC-BY-4.0"]["est_tokens"], 1800)
        self.assertIn("qpanda3", adp["qpanda"]["by_sdk_version"])
        self.assertIn("livecodebench", adp["general_antiforgetting_eval_suite"]["by_sub_benchmark"])


# ---------------------------------------------------------------------------
# 6. Pipeline funnel conservation & decontamination matrix
# ---------------------------------------------------------------------------
class TestPipelineFunnelAndDecontamConservation(unittest.TestCase):
    def test_funnel_conservation_and_numeric_matrix_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            atomic_write_json(
                mdir / "cleaning_report.json",
                {
                    "sources": {
                        "src_a": {"split_role": "train_pretrain", "license_tier": "train_tier1_permissive", "record_count": 100, "scanned_files": 10, "rejected_count": 5},
                        "eval_a": {"split_role": "eval_only_isolated", "license_tier": "eval_isolated", "record_count": 20, "scanned_files": 2, "rejected_count": 0},
                    }
                },
            )
            atomic_write_json(
                mdir / "dedup_report.json",
                {
                    "summary": {"exact_duplicates_removed": 10, "near_duplicates_removed": 15},
                    "sources": {"src_a": {"record_count": 75, "bucket": "train_tier1_permissive"}},
                    "exact_duplicate_audit": [{"duplicate_source_id": "src_a", "kept_source_id": "src_a"}] * 10,
                    "near_duplicate_audit": [{"duplicate_source_id": "src_a", "kept_source_id": "src_a"}] * 15,
                },
            )
            atomic_write_json(
                mdir / "decontamination_report.json",
                {
                    "by_train_source": {"src_a": {"scanned": 75, "clean": 73, "contaminated": 2}},
                    "matches": [
                        {
                            "train_source_id": "src_a",
                            "matched_eval_sources": ["eval_a"],
                            "match_types": ["ngram_13"],
                            "evidence": ["ngram_13:0 0 1 0 0 1 0 0 0 0 1 0 0"],
                        },
                        {
                            "train_source_id": "src_a",
                            "matched_eval_sources": ["eval_a"],
                            "match_types": ["exact_hash"],
                            "evidence": ["exact_hash:def solve_quantum_circuit(qc): return qc.depth()"],
                        },
                    ],
                },
            )

            funnel = build_funnel_report(
                mdir,
                final_train_sources={"src_a": {"record_count": 73, "tier_bucket": "train_tier1_permissive"}},
                final_eval_sources={"eval_a": {"record_count": 20, "tier_bucket": "eval_isolated"}},
            )
            src_row = next(r for r in funnel["by_source"] if r["source_id"] == "src_a")
            self.assertEqual(src_row["cleaned_records"], 100)
            self.assertEqual(src_row["exact_dedup_removed"], 10)
            self.assertEqual(src_row["near_dedup_removed"], 15)
            self.assertEqual(src_row["contaminated_removed"], 2)
            self.assertEqual(src_row["final_records"], 73)
            self.assertEqual(src_row["conservation_delta"], 0)
            self.assertAlmostEqual(src_row["clean_to_final_retention_pct"], 73.0, places=2)

            dm = funnel["decontamination_matrix"]
            self.assertEqual(dm["total_matches"], 2)
            self.assertEqual(dm["numeric_matrix_heuristic_matches"], 1)
            self.assertEqual(dm["substantive_matches"], 1)
            self.assertEqual(dm["cells"][0]["match_count"], 2)


# ---------------------------------------------------------------------------
# 7. Tokenizer calibration (exact + stratified) & graceful fallbacks
# ---------------------------------------------------------------------------
class TestTokenizerCalibrationAndGracefulFallback(unittest.TestCase):
    def test_exact_and_stratified_callable_backends(self) -> None:
        self.assertEqual(parse_tokenizer_spec("qwen3=/tmp/tok.json")[0], "qwen3")

        # Deterministic fake tokenizers: exact = 1 token per 2 chars; calib = 1 token per 4 chars
        exact_be = CallableTokenizerBackend(lambda s: max(1, len(s) // 2))
        calib_be = CallableTokenizerBackend(lambda s: max(1, len(s) // 4))

        with TokenizerCalibrationSuite(
            custom_backends={
                "mock_qwen3": ("exact", exact_be),
                "mock_llama31": ("stratified_sample", calib_be),
            },
            sample_fraction=0.5,
            sample_seed=42,
        ) as suite:
            prim = suite.primary_exact
            assert prim is not None
            texts = ["a" * 40, "b" * 80, "c" * 120, "d" * 160]
            metas = [
                ("train", "train_tier1_permissive", "stage_1", "code", "en", "src1", 20, 40),
                ("train", "train_tier1_permissive", "stage_1", "code", "en", "src1", 40, 80),
                ("train", "train_tier1_permissive", "stage_1", "circuit_qasm", "none", "src2", 60, 120),
                ("eval_isolated", "eval_isolated", "eval_isolated", "circuit_qasm", "none", "ev1", 80, 160),
            ]
            exact_counts = prim.count_exact_batch(texts, metas)
            self.assertEqual(exact_counts, [20, 40, 60, 80])

            sec = suite.secondary_calibrators[0]
            for idx, (txt, m) in enumerate(zip(texts, metas)):
                sec.consider_record(
                    record_id=f"rec-{idx}",
                    text=txt,
                    split=m[0],
                    tier_bucket=m[1],
                    stage_tag=m[2],
                    modality=m[3],
                    natural_lang=m[4],
                    source_id=m[5],
                    est_tokens=m[6],
                    char_count=m[7],
                )
            res = suite.finalize()

        self.assertTrue(res["available"])
        self.assertEqual(res["primary_exact_tokenizer"], "mock_qwen3")
        q3 = res["tokenizers"]["mock_qwen3"]
        self.assertEqual(q3["status"], "ok")
        self.assertEqual(q3["real_tokens_sampled"], 200)
        self.assertAlmostEqual(q3["real_to_est_ratio"], 1.0, places=4)
        self.assertAlmostEqual(q3["chars_per_real_token"], 2.0, places=4)

        ll = res["tokenizers"]["mock_llama31"]
        self.assertEqual(ll["status"], "ok")
        self.assertGreaterEqual(ll["records_tokenized"], 1)
        self.assertAlmostEqual(ll["real_to_est_ratio"], 0.5, places=3)

    def test_graceful_degradation_missing_tokenizer_matplotlib_and_plotly(self) -> None:
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            with TokenizerCalibrationSuite(
                exact_specs=[("missing_tok", Path("/nonexistent/path/tokenizer.json"))]
            ) as suite:
                res = suite.finalize()
        self.assertFalse(res["available"])
        self.assertEqual(res["tokenizers"]["missing_tok"]["status"], "unavailable")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # Mock missing matplotlib
            err_m = io.StringIO()
            with mock.patch.object(charts_mod, "HAS_MATPLOTLIB", False), redirect_stderr(err_m):
                paths = charts_mod.render_charts({}, out_dir)
            self.assertEqual(paths, [])
            self.assertIn("matplotlib", err_m.getvalue().lower())

            # Mock missing plotly
            err_p = io.StringIO()
            with mock.patch.object(dashboard_mod, "HAS_PLOTLY", False), redirect_stderr(err_p):
                dash = dashboard_mod.render_dashboard({}, out_dir)
            self.assertIsNone(dash)
            self.assertIn("plotly", err_p.getvalue().lower())


# ---------------------------------------------------------------------------
# 8. End-to-end workspace analysis, CLI, --render-from, 12 CSVs, Charts & Dashboard
# ---------------------------------------------------------------------------
class TestEndToEndWorkspaceCliAndRendering(unittest.TestCase):
    def test_end_to_end_workspace_read_only_csvs_cli_and_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _build_rich_synthetic_workspace(root)
            out_dir = root / "analysis_out"

            # 1. Programmatic analyze_workspace with mock exact & calib tokenizers
            res = analyze_workspace(
                fx["workspace"],
                catalog_path=fx["catalog_path"],
                output_dir=out_dir,
                custom_tokenizer_backends={
                    "qwen3": ("exact", CallableTokenizerBackend(lambda s: max(1, int(round(len(s) / 3.5))))),
                    "llama31": ("stratified_sample", CallableTokenizerBackend(lambda s: max(1, int(round(len(s) / 3.8))))),
                },
                sample_fraction=1.0,
                export_csv=True,
                render_charts_flag=False,
                render_dashboard_flag=False,
            )
            report = res["report"]

            # Verify strict read-only preservation of all final/ shards
            for shard_path, orig_sha in fx["shard_hashes"].items():
                self.assertEqual(sha256_file(Path(shard_path)), orig_sha)

            # Verify all 13 canonical top-level keys
            expected_keys = {
                "meta",
                "overall",
                "funnel",
                "train",
                "eval_isolated",
                "cross_tabs",
                "qasm_deep_dive",
                "adapter_breakdowns",
                "quality_and_language",
                "concentration_and_chunking",
                "train_eval_alignment",
                "tokenizer_calibration",
                "mixing_signals",
            }
            self.assertTrue(expected_keys.issubset(set(report.keys())))

            # Verify 100% exact record & token conservation
            ov = report["overall"]
            self.assertEqual(ov["train_records"], fx["expected_train_records"])
            self.assertEqual(ov["eval_isolated_records"], fx["expected_eval_records"])
            self.assertEqual(ov["train_est_tokens"], fx["expected_train_tokens"])
            self.assertEqual(ov["eval_isolated_est_tokens"], fx["expected_eval_tokens"])
            self.assertEqual(ov["total_records"], fx["expected_train_records"] + fx["expected_eval_records"])
            self.assertIsNotNone(ov["total_exact_tokens"])
            self.assertGreater(ov["total_exact_tokens"], 0)

            # Verify JSON and all 12 CSV tables exist and parse cleanly
            report_path = out_dir / "distribution_report.json"
            self.assertTrue(report_path.is_file())
            tables_dir = out_dir / "tables"
            for fname in CSV_TABLE_FILENAMES:
                csv_p = tables_dir / fname
                self.assertTrue(csv_p.is_file(), msg=f"Missing CSV table: {fname}")
                with open(csv_p, "r", encoding="utf-8", newline="") as f:
                    reader = list(csv.DictReader(f))
                self.assertIsInstance(reader, list)

            # Verify CLI: pipeline.analyze_distribution --render-from ... --export-csv --charts --dashboard
            render_dir = root / "render_out"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = analyze_cli_main(
                    [
                        "--render-from",
                        str(report_path),
                        "--output-dir",
                        str(render_dir),
                        "--export-csv",
                        "--charts",
                        "--dashboard",
                    ]
                )
            self.assertEqual(rc, 0)
            cli_payload = json.loads(out_buf.getvalue())
            self.assertEqual(cli_payload["mode"], "render_from")
            self.assertEqual(len(cli_payload["artifacts"]["csv_tables"]), 12)

            # Real matplotlib verification when available in current Python environment
            if charts_mod.HAS_MATPLOTLIB:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    rendered = charts_mod.render_charts(report, render_dir)
                self.assertEqual(len(rendered), 14)
                for stem in charts_mod.CHART_STEMS:
                    png_p = render_dir / "charts" / f"{stem}.png"
                    svg_p = render_dir / "charts" / f"{stem}.svg"
                    self.assertTrue(png_p.is_file(), msg=f"Missing PNG: {png_p}")
                    self.assertTrue(svg_p.is_file(), msg=f"Missing SVG: {svg_p}")
                    raw_png = png_p.read_bytes()
                    self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))
                    self.assertGreater(len(raw_png), 10_000)
                    raw_svg = svg_p.read_text(encoding="utf-8")
                    self.assertIn("<svg", raw_svg)
                glyph_warnings = [str(w.message) for w in caught if "Glyph" in str(w.message)]
                self.assertEqual(glyph_warnings, [], msg=f"Unexpected CJK glyph warnings: {glyph_warnings}")

            # Real plotly verification when available in current Python environment
            if dashboard_mod.HAS_PLOTLY:
                dash_path = render_dir / "dashboard.html"
                self.assertTrue(dash_path.is_file())
                html_text = dash_path.read_text(encoding="utf-8")
                self.assertIn("<!DOCTYPE html>", html_text)
                self.assertIn("plotly", html_text.lower())
                # Ensure 100% offline bundle (no remote CDN <script src=...> tags)
                self.assertNotIn('<script src="https://cdn.plot.ly', html_text)
                self.assertNotIn("<script src='https://cdn.plot.ly", html_text)
                self.assertIn("plotly.js", html_text.lower())
                self.assertIn("tab-sources", html_text)
                self.assertIn("dasatom", html_text)
                self.assertIn("All-Train", html_text)
                self.assertIn("Tier-1 Permissive", html_text)
                self.assertIn("applyPlotlyTheme", html_text)
                self.assertGreater(len(html_text), 500_000)

            # Verify formatted signal metrics helper in charts.py
            self.assertEqual(charts_mod._format_signal_metric(73.014, "pct"), " [73.0%]")
            self.assertEqual(charts_mod._format_signal_metric(0.0978, "pct"), " [0.10%]")
            self.assertEqual(charts_mod._format_signal_metric(0.929726, "jsd"), " [0.930 jsd]")
            self.assertEqual(charts_mod._format_signal_metric(1.285, "ratio"), " [1.285×]")

            # Verify run_pipeline.py `analyze` subcommand forwarding
            sub_out = root / "subcmd_out"
            sub_stdout = io.StringIO()
            with redirect_stdout(sub_stdout):
                rc2 = pipeline_cli_main(
                    [
                        "analyze",
                        "--workspace",
                        str(fx["workspace"]),
                        "--catalog",
                        str(fx["catalog_path"]),
                        "--output-dir",
                        str(sub_out),
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertTrue((sub_out / "distribution_report.json").is_file())
            self.assertEqual(len(list((sub_out / "tables").glob("*.csv"))), 12)

    def test_charts_and_dashboard_handle_minimal_empty_report_gracefully(self) -> None:
        minimal: Dict[str, Any] = {
            "meta": {"shards_scanned": 0, "generated_at": "2026-12-15T00:00:00Z"},
            "overall": {"total_records": 0, "train_records": 0, "eval_isolated_records": 0, "total_est_tokens": 0},
            "train": {},
            "eval_isolated": {},
            "cross_tabs": {},
            "concentration_and_chunking": {},
            "qasm_deep_dive": {},
            "adapter_breakdowns": {},
            "quality_and_language": {},
            "funnel": {},
            "train_eval_alignment": {},
            "tokenizer_calibration": {"available": False, "tokenizers": {}},
            "mixing_signals": [],
        }
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            if charts_mod.HAS_MATPLOTLIB:
                paths = charts_mod.render_charts(minimal, out_dir)
                self.assertEqual(len(paths), 14)
            if dashboard_mod.HAS_PLOTLY:
                dash = dashboard_mod.render_dashboard(minimal, out_dir)
                self.assertIsNotNone(dash)
                assert dash is not None
                self.assertTrue(dash.is_file())


if __name__ == "__main__":
    unittest.main()
