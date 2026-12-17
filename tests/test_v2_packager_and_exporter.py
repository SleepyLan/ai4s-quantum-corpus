"""Unit tests for V2.2 Pure-Research Packager, Muennighoff <=4x Guardrail & Stage 4/5 Post-Training Exporter."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from pipeline.aug_verifier import (
    SafeAtomicJsonlWriter,
    canonical_circuit_hash,
    iter_jsonl_safe,
    parse_dsl,
    relabel_invariant_hash,
)
from pipeline.common import build_record
from pipeline.v2_export_posttrain import export_v2_posttrain, main as exporter_main
from pipeline.v2_packager import (
    VENDOR_MANIFEST_FILENAMES,
    main as packager_main,
    normalize_rlvr_phase,
    run_v2_packager,
)


def _mk_rec(
    *,
    source_id: str,
    source_path: str,
    text: str,
    split_role: str = "train_pretrain",
    modality: str = "doc_markdown",
    language: str = "en",
    license_name: str = "Apache-2.0",
    structured: Dict[str, Any] | None = None,
    verification: Dict[str, Any] | None = None,
    is_llm_synthetic: bool = False,
) -> Dict[str, Any]:
    qs: Dict[str, Any] = {"line_count": max(1, len(text.splitlines()))}
    if verification is not None:
        qs["verification"] = verification
    return build_record(
        source_id=source_id,
        source_name=source_id,
        split_role=split_role,
        domain="quantum_computing",
        subdomain="circuit_optimization",
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag="stage_4_sft" if split_role == "train_sft" else "stage_2_midtrain",
        text=text,
        structured=structured,
        quality_signals=qs,
        lineage={
            "source_url": f"synthetic://{source_id}",
            "source_path": source_path,
            "commit": None,
            "fetched_at": "2026-12-16T00:00:00Z",
            "is_llm_synthetic": is_llm_synthetic,
        },
    )


def _write_shard(path: Path, recs: List[Dict[str, Any]]) -> None:
    with SafeAtomicJsonlWriter(path) as w:
        for r in recs:
            w.write(r)


class TestV2PackagerCalibrationAndExporter(unittest.TestCase):
    def test_normalize_rlvr_phase(self) -> None:
        self.assertEqual(normalize_rlvr_phase("easy_20_60g"), "phase1_easy_20_60g")
        self.assertEqual(normalize_rlvr_phase("60-100g"), "phase2_medium_60_120g")
        self.assertEqual(normalize_rlvr_phase("medium_60_120g"), "phase2_medium_60_120g")
        self.assertEqual(normalize_rlvr_phase("100-160g"), "phase3_hard_xl_120g_plus")
        self.assertEqual(normalize_rlvr_phase("160-240g"), "phase3_hard_xl_120g_plus")
        self.assertEqual(normalize_rlvr_phase("xl_gt240g"), "phase3_hard_xl_120g_plus")
        self.assertEqual(normalize_rlvr_phase("clifford_t_algebra"), "phase0_axioms_lt20g")
        self.assertEqual(normalize_rlvr_phase("qiskit_2x_execution"), "code_execution_qiskit2")
        self.assertEqual(normalize_rlvr_phase("anything", n_gates=8), "phase0_axioms_lt20g")
        self.assertEqual(normalize_rlvr_phase("anything", n_gates=19), "phase0_axioms_lt20g")
        self.assertEqual(normalize_rlvr_phase("anything", n_gates=20), "phase1_easy_20_60g")
        self.assertEqual(normalize_rlvr_phase("anything", n_gates=45), "phase1_easy_20_60g")
        self.assertEqual(normalize_rlvr_phase("anything", n_gates=85), "phase2_medium_60_120g")
        self.assertEqual(normalize_rlvr_phase("anything", n_gates=140), "phase3_hard_xl_120g_plus")

    def test_pure_research_default_opt_in_vendor_and_posttrain_export_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v2_root = Path(tmp) / "v2"
            stage_dir = v2_root / "manifests" / "stage_manifests"
            stage_dir.mkdir(parents=True)

            # Pre-seed stale commercial vendor manifests to verify default pure-research mode cleans them up!
            for vfname in VENDOR_MANIFEST_FILENAMES:
                (stage_dir / vfname).write_text('{"stale": true}\n', encoding="utf-8")

            # Create eval_hashes.json containing one leaked circuit (`QUBITS 2\nh q0; cx q0 q1; cx q0 q1; h q0`)
            leaked_dsl = "QUBITS 2\nh q0\ncx q0 q1\ncx q0 q1\nh q0"
            leaked_relabeled_dsl = "QUBITS 2\nh q1\ncx q1 q0\ncx q1 q0\nh q1"
            leaked_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[1];\ncx q[1], q[0];\ncx q[1], q[0];\nh q[1];\n'
            eval_hashes_path = Path(tmp) / "eval_hashes.json"
            eval_hashes_path.write_text(
                json.dumps(
                    {
                        "canonical_hashes": [canonical_circuit_hash(leaked_dsl)],
                        "relabel_hashes": [relabel_invariant_hash(leaked_dsl)],
                    }
                ),
                encoding="utf-8",
            )

            # Base Tier-1 shards
            _write_shard(
                v2_root / "base" / "train_tier1_permissive" / "f2_compilers_sdk_code.jsonl.zst",
                [_mk_rec(source_id="qiskit", source_path="pass.py", text="def run(dag): return dag\n", modality="code")],
            )
            _write_shard(
                v2_root / "base" / "train_tier1_permissive" / "f3a_neutral_atom_core.jsonl.zst",
                [_mk_rec(source_id="bloqade", source_path="na.py", text="def cz_layer(): pass\n", modality="code")],
            )
            _write_shard(
                v2_root / "base" / "train_tier1_permissive" / "f3b_neutral_atom_pulse.jsonl.zst",
                [_mk_rec(source_id="pulser", source_path="pulse.py", text="def rydberg_pulse(): pass\n", modality="code")],
            )
            _write_shard(
                v2_root / "base" / "train_tier1_permissive" / "f1_hamiltonians_variational.jsonl.zst",
                [_mk_rec(source_id="hamlib", source_path="h.qasm", text='OPENQASM 2.0;\nqreg q[2];\nh q[0];\n', modality="circuit_qasm")],
            )
            _write_shard(
                v2_root / "base" / "train_tier1_permissive" / "f1_circuits_alg.jsonl.zst",
                [
                    _mk_rec(
                        source_id="mqt_bench",
                        source_path="alg/ghz_3.qasm",
                        text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nt q[2];\ntdg q[2];\n',
                        modality="circuit_qasm",
                    ),
                    _mk_rec(
                        source_id="mqt_bench",
                        source_path="alg/qwalk_bad.qasm",
                        text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\ncx q[0], q[1];\n',
                        modality="circuit_qasm",
                    ),
                ],
            )
            _write_shard(
                v2_root / "base" / "long_context_circuits" / "tier1_permissive.jsonl.zst",
                [_mk_rec(source_id="big_qasm", source_path="big.qasm", text='OPENQASM 2.0;\nqreg q[2];\nh q[0];\n', modality="circuit_qasm")],
            )

            # Base Tier-2 research shards (MNISQ pretrain + curated QCSE with 1 train_sft Q&A + 1 train_pretrain)
            _write_shard(
                v2_root / "base" / "train_tier2_research" / "f1_circuits_routing_qml.jsonl.zst",
                [_mk_rec(source_id="mnisq", source_path="m.qasm", text='OPENQASM 2.0;\nqreg q[2];\nh q[0];\n', modality="circuit_qasm", license_name="CC-BY-SA-4.0")],
            )
            _write_shard(
                v2_root / "base" / "train_tier2_research" / "f5_docs_papers_formal.jsonl.zst",
                [
                    _mk_rec(
                        source_id="qcse",
                        source_path="qcse/q1.md",
                        text="## Question\nWhy is CZ native on neutral atoms?\n\n## Answer\nRydberg blockade directly implements a symmetric controlled-Z phase gate.",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="CC-BY-SA-4.0",
                    ),
                    _mk_rec(
                        source_id="qcse",
                        source_path="qcse/q2.md",
                        text="# Pretrain discussion on stabilizer formalism.",
                        split_role="train_pretrain",
                        modality="doc_markdown",
                        license_name="CC-BY-SA-4.0",
                    ),
                ],
            )

            # Eval isolated + Quarantine shards (MUST NEVER enter any training manifest or export!)
            _write_shard(
                v2_root / "base" / "eval_isolated" / "qcircuitbench.jsonl.zst",
                [_mk_rec(source_id="qcb", source_path="eval/0.qasm", text='OPENQASM 3.0;\nqubit[2] q;\nh q[0];\n', split_role="eval_only_isolated", modality="circuit_qasm")],
            )
            _write_shard(
                v2_root / "quarantine_v2" / "zac_runtime_logs.jsonl.zst",
                [_mk_rec(source_id="zac", source_path="log.txt", text="scheduling: 4.17e-5\ntotal: 17.53\n")],
            )

            # Synthetic Track 1 (1 pretrain + 1 SFT)
            _write_shard(
                v2_root / "synthetic" / "track1" / "track1_rosetta_qasm3_cz.jsonl.zst",
                [
                    _mk_rec(source_id="t1_pre", source_path="t1/0.qasm", text='OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncz q[0], q[1];\n', split_role="train_pretrain", modality="circuit_qasm"),
                    _mk_rec(
                        source_id="t1_sft",
                        source_path="t1/1.md",
                        text="### Task: Rebase\nRebase QASM2 to QASM3.\n\n### Verified Solution\n```openqasm3\nOPENQASM 3.0;\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={"messages": [{"role": "user", "content": "Rebase QASM2"}, {"role": "assistant", "content": "OPENQASM 3.0;"}]},
                    ),
                ],
            )

            # Synthetic Track 2 (1 white-box SFT axiom within norm_lev <= 0.55 + 1 pretrain retry)
            t2_in = "QUBITS 2\nh q0\ncx q0 q1\nt q0\ntdg q0\ns q1\nh q1"
            t2_out = "QUBITS 2\nh q0\ncx q0 q1\ns q1\nh q1"
            _write_shard(
                v2_root / "synthetic" / "track2" / "track2_algebra_axioms_contrastive.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t2_ax",
                        source_path="t2/0.md",
                        text="### Question\nSimplify.\n\n### Verified Answer\n<think>\nInitial circuit metrics: N_T=2, N_2Q=1, N_1Q=3, J=28.\nStep 1: Cancel inverse Z-phase pair `t q0; tdg q0 -> I` [J: 28 -> 8].\nFinal verified metrics: N_T=0, N_2Q=1, N_1Q=3, J=8 (Delta J = 20).\n</think>\n<circuit>\nQUBITS 2\nh q0; cx q0 q1; s q1; h q1\n</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "subkind": "2A_axiom",
                            "dsl_in": t2_in,
                            "dsl_out": t2_out,
                            "messages": [
                                {"role": "user", "content": "Simplify t q0; tdg q0"},
                                {
                                    "role": "assistant",
                                    "content": "<think>\nInitial circuit metrics: N_T=2, N_2Q=1, N_1Q=3, J=28.\nStep 1: Cancel inverse Z-phase pair `t q0; tdg q0 -> I` [J: 28 -> 8].\nFinal verified metrics: N_T=0, N_2Q=1, N_1Q=3, J=8 (Delta J = 20).\n</think>\n<circuit>\nQUBITS 2\nh q0; cx q0 q1; s q1; h q1\n</circuit>",
                                },
                            ],
                        },
                        verification={"metrics_before": {"J": 28, "n_total": 6}, "metrics_after": {"J": 8, "n_total": 4}},
                    ),
                    _mk_rec(source_id="t2_pre", source_path="t2/1.md", text="Retry trace doc.", split_role="train_pretrain"),
                ],
            )

            # Synthetic Track 3: 1 white-box reducible SFT, 1 irreducible fixed-point SFT (separated!), 1 non-improving pretrain, 1 leaked relabeled SFT, 1 pretrain
            t3_in = "QUBITS 2\nh q0\nh q0\ncx q0 q1\nt q1\ns q0\nh q1\ncz q0 q1\ns q1"
            t3_out = "QUBITS 2\ncx q0 q1\nt q1\ns q0\nh q1\ncz q0 q1\ns q1"
            t3_irred = "QUBITS 2\nh q0\ncx q0 q1\nt q1"
            t3_nonimp = "QUBITS 2\nh q0\ncz q0 q1\ns q1"
            _write_shard(
                v2_root / "synthetic" / "track3" / "track3_causal_rewrites_compact_cot.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t3_red",
                        source_path="t3/0.md",
                        text="### Optimization Prompt\nOpt\n\n### Verified Compact CoT Solution\n<think>\nStep 1: Cancel self-inverse pair `h q0; h q0 -> I` [J: 25 -> 23].\n</think>\n<circuit>\nQUBITS 2\ncx q0 q1; t q1; s q0; h q1; cz q0 q1; s q1\n</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "reducible",
                            "difficulty_bucket": "easy_20_60g",
                            "dsl_in": t3_in,
                            "dsl_out": t3_out,
                            "messages": [
                                {"role": "user", "content": "Opt t3"},
                                {
                                    "role": "assistant",
                                    "content": "<think>\nInitial circuit metrics: N_T=1, N_2Q=2, N_1Q=5, J=25.\nStep 1: Cancel self-inverse pair `h q0; h q0 -> I` [J: 25 -> 23].\nFinal verified metrics: N_T=1, N_2Q=2, N_1Q=3, J=23 (Delta J = 2).\n</think>\n<circuit>\nQUBITS 2\ncx q0 q1; t q1; s q0; h q1; cz q0 q1; s q1\n</circuit>",
                                },
                            ],
                        },
                        verification={"is_irreducible_certificate": False, "metrics_before": {"J": 25, "n_total": 8}, "metrics_after": {"J": 23, "n_total": 6}},
                    ),
                    _mk_rec(
                        source_id="t3_irred",
                        source_path="t3/1.md",
                        text="### Optimization Prompt\nOpt\n\n### Verified Compact CoT Solution\n<think>Fixed point</think><circuit>QUBITS 2\nh q0\ncx q0 q1\nt q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "irreducible",
                            "difficulty_bucket": "easy_20_60g",
                            "dsl_in": t3_irred,
                            "dsl_out": t3_irred,
                            "messages": [{"role": "user", "content": "Opt irred"}, {"role": "assistant", "content": "<think>\nFixed point\n</think>\n<circuit>\nQUBITS 2\nh q0\ncx q0 q1\nt q1\n</circuit>"}],
                        },
                        verification={"is_irreducible_certificate": True, "metrics_before": {"J": 16, "n_total": 3}, "metrics_after": {"J": 16, "n_total": 3}},
                    ),
                    _mk_rec(
                        source_id="t3_nonimp",
                        source_path="t3/1b.md",
                        text="### Optimization Prompt\nOpt\n\n### Verified Compact CoT Solution\n<think>No reduction</think><circuit>QUBITS 2\nh q0\ncz q0 q1\ns q1</circuit>",
                        split_role="train_pretrain",
                        modality="doc_markdown",
                        structured={
                            "record_kind": "reducible",
                            "difficulty_bucket": "easy_20_60g",
                            "dsl_in": t3_nonimp,
                            "dsl_out": t3_nonimp,
                        },
                        verification={"is_irreducible_certificate": False, "metrics_before": {"J": 7, "n_total": 3}},
                    ),
                    _mk_rec(
                        source_id="t3_leak",
                        source_path="t3/2.md",
                        text="### Optimization Prompt\nOpt\n\n### Verified Compact CoT Solution\n<think>Leak</think><circuit>QUBITS 2\nx q0</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "reducible",
                            "dsl_in": leaked_relabeled_dsl,
                            "dsl_out": "QUBITS 2\nx q0",
                            "messages": [{"role": "user", "content": "Opt leak"}, {"role": "assistant", "content": "<think>\nLeak\n</think>\n<circuit>\nQUBITS 2\nx q0\n</circuit>"}],
                        },
                        verification={"is_irreducible_certificate": False, "metrics_before": {"J": 12, "n_total": 4}, "metrics_after": {"J": 1, "n_total": 1}},
                    ),
                    _mk_rec(source_id="t3_pre", source_path="t3/3.md", text="# Comparison doc", split_role="train_pretrain"),
                ],
            )

            # Synthetic Track 4: window_standalone WITHOUT structured.messages, white-box medium 71g, white-box hard 131g
            med_core = ["h q0", "cx q0 q1", "s q1"] * 21  # 63 gates
            med_in = "QUBITS 2\n" + "\n".join(med_core + ["t q0", "tdg q0"] * 4)  # 71 gates (norm_lev = 8/71 = 0.11)
            med_out = "QUBITS 2\n" + "\n".join(med_core)
            hard_core = ["h q0", "cz q0 q1", "s q1"] * 41  # 123 gates
            hard_in = "QUBITS 2\n" + "\n".join(hard_core + ["cx q0 q1", "cx q0 q1"] * 4)  # 131 gates (norm_lev = 8/131 = 0.06)
            hard_out = "QUBITS 2\n" + "\n".join(hard_core)
            _write_shard(
                v2_root / "synthetic" / "track4" / "track4_windowed_slicing_perturb.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t4_win",
                        source_path="t4/0.md",
                        text="### Subcircuit Window Optimization (20-60g)\n\nOptimize window:\n<circuit>\nQUBITS 2\nh q0; cx q0 q1; x q0; x q0; z q1; s q1\n</circuit>\n\n### Verified Rewrite\n\n<think>\nStep 1: Cancel self-inverse pair `x q0; x q0 -> I` [J: 10 -> 8].\n</think>\n<circuit>\nQUBITS 2\nh q0; cx q0 q1; z q1; s q1\n</circuit>\n",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "window_standalone",
                            "difficulty_bucket": "easy_20_60g",
                            "window_before": "QUBITS 2\nh q0; cx q0 q1; x q0; x q0; z q1; s q1",
                            "window_after": "QUBITS 2\nh q0; cx q0 q1; z q1; s q1",
                        },
                        verification={"metrics_before": {"J": 10, "n_total": 6}, "metrics_after": {"J": 8, "n_total": 4}},
                    ),
                    _mk_rec(
                        source_id="t4_med",
                        source_path="t4/1.md",
                        text="### Structural Perturbation (60-100g)\n\nRecover.\n\n### Verified Solution\n\n<think>\nStep 1: Cancel inverse Z-phase pairs `t q0; tdg q0 -> I`.\n</think>\n<circuit>\n" + med_out + "\n</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "structural_perturb",
                            "difficulty_bucket": "60-100g",
                            "circuit_in": med_in,
                            "circuit_out": med_out,
                            "messages": [{"role": "user", "content": "Recover med"}, {"role": "assistant", "content": "<think>\nStep 1: Cancel inverse Z-phase pairs `t q0; tdg q0 -> I`.\n</think>\n<circuit>\n" + med_out + "\n</circuit>"}],
                        },
                        verification={"metrics_before": {"J": 227, "n_total": 71}, "metrics_after": {"J": 147, "n_total": 63}},
                    ),
                    _mk_rec(
                        source_id="t4_hard",
                        source_path="t4/2.md",
                        text="### Structural Perturbation (100-160g)\n\nRecover.\n\n### Verified Solution\n\n<think>\nStep 1: Cancel self-inverse pairs `cx q0 q1; cx q0 q1 -> I`.\n</think>\n<circuit>\n" + hard_out + "\n</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "structural_perturb",
                            "difficulty_bucket": "100-160g",
                            "circuit_in": hard_in,
                            "circuit_out": hard_out,
                            "messages": [{"role": "user", "content": "Recover hard"}, {"role": "assistant", "content": "<think>\nStep 1: Cancel self-inverse pairs `cx q0 q1; cx q0 q1 -> I`.\n</think>\n<circuit>\n" + hard_out + "\n</circuit>"}],
                        },
                        verification={"metrics_before": {"J": 327, "n_total": 131}, "metrics_after": {"J": 287, "n_total": 123}},
                    ),
                ],
            )

            # Synthetic Track 5 (5B V-Code Tier-1 + 5D ZH + 5E NA compiler code + 5E CZ schedule + 5F Tier-2 equiv + 5F leaked + 5G QCSE Tier-2 + 5G PennyLane V-Code Tier-2 + 5B broken AST + pretrain)
            _write_shard(
                v2_root / "synthetic" / "track5_knowledge" / "track5_crossmodal_migration_zh.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t5b_code",
                        source_path="t5/0.md",
                        text="### Instruction\nMigrate to Qiskit 2.6.3.\n\n### Response\n### Verified Qiskit 2.6.3 Code\n```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="Apache-2.0",
                        structured={
                            "task_type": "qiskit_migration",
                            "messages": [
                                {"role": "user", "content": "Migrate to Qiskit 2.6.3."},
                                {"role": "assistant", "content": "```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\n```"},
                            ],
                        },
                        verification={"oracle_tier": "V-Code", "subtrack": "5B", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5d_zh",
                        source_path="t5/1.md",
                        text="### Instruction\n请解释里德堡阻塞半径。\n\n### Response\n**里德堡阻塞半径**决定中性原子并行 CZ 纠缠距离。",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        language="zh+en",
                        license_name="CC-BY-4.0",
                        structured={
                            "card_type": "bilingual_concept_qa",
                            "messages": [
                                {"role": "user", "content": "请解释里德堡阻塞半径。"},
                                {"role": "assistant", "content": "**里德堡阻塞半径**决定中性原子并行 CZ 纠缠距离。"},
                            ],
                        },
                        verification={"oracle_tier": "V-Deterministic", "subtrack": "5D", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5e_bloqade",
                        source_path="t5/5e_0.md",
                        text="### Instruction\nExplain this Bloqade/Kirin AOD zone-scheduling function.\n\n### Response\n```python\ndef schedule_cz_layer(atoms):\n    return [(atoms[0], atoms[1])]\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="Apache-2.0",
                        structured={
                            "card_type": "na_compiler_code_task",
                            "task_type": "na_compiler_code_task",
                            "messages": [
                                {"role": "user", "content": "Explain this Bloqade/Kirin AOD zone-scheduling function."},
                                {"role": "assistant", "content": "```python\ndef schedule_cz_layer(atoms):\n    return [(atoms[0], atoms[1])]\n```"},
                            ],
                        },
                        verification={"oracle_tier": "V-Deterministic", "subtrack": "5E", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5e_cz_sched",
                        source_path="t5/5e_1.md",
                        text="### Instruction\nDecompose CX to neutral-atom {CZ, Rx, Ry, Rz} and schedule parallel CZ layers.\n\n### Response\nApply Ry(-pi/2), CZ, Ry(pi/2).",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="Apache-2.0",
                        structured={
                            "card_type": "na_verified_cz_decomposition_schedule",
                            "task_type": "na_verified_cz_decomposition_schedule",
                            "messages": [
                                {"role": "user", "content": "Decompose CX to neutral-atom {CZ, Rx, Ry, Rz}."},
                                {"role": "assistant", "content": "Apply Ry(-pi/2), CZ, Ry(pi/2)."},
                            ],
                        },
                        verification={"oracle_tier": "V-L2", "subtrack": "5E", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5f_mnisq_equiv",
                        source_path="t5/5f_0.md",
                        text="### Instruction\nAnalyze gate cancellations in this MNISQ circuit.\n\n### Response\nCancelling adjacent H pairs reduces 1Q count by 2.",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="CC-BY-SA-4.0",
                        structured={
                            "card_type": "circuit_structural_equiv_reasoning",
                            "task_type": "circuit_structural_equiv_reasoning",
                            "openqasm3": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\nh q[0];\ncx q[0], q[1];\n',
                            "messages": [
                                {"role": "user", "content": "Analyze gate cancellations in this MNISQ circuit."},
                                {"role": "assistant", "content": "Cancelling adjacent H pairs reduces 1Q count by 2."},
                            ],
                        },
                        verification={"oracle_tier": "V-L2", "subtrack": "5F", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5f_leaked",
                        source_path="t5/5f_leak.md",
                        text="### Instruction\nAnalyze leaked circuit.\n\n### Response\nShould be blocked.",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="CC-BY-SA-4.0",
                        structured={
                            "card_type": "circuit_structural_equiv_reasoning",
                            "qasm3_in": leaked_qasm,
                            "messages": [
                                {"role": "user", "content": "Analyze leaked circuit."},
                                {"role": "assistant", "content": "Should be blocked."},
                            ],
                        },
                        verification={"oracle_tier": "V-L2", "subtrack": "5F", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5e_leaked_na",
                        source_path="t5/5e_leak.md",
                        text="### Instruction\nSchedule leaked NA circuit.\n\n### Response\nShould be blocked.",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="Apache-2.0",
                        structured={
                            "card_type": "na_verified_cz_decomposition_schedule",
                            "na_cz_qasm3": leaked_qasm,
                            "messages": [
                                {"role": "user", "content": "Schedule leaked NA circuit."},
                                {"role": "assistant", "content": "Should be blocked."},
                            ],
                        },
                        verification={"oracle_tier": "V-L2", "subtrack": "5E", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5g_qcse",
                        source_path="t5/5g_0.md",
                        text="### Instruction\nHow does Qiskit's SabreLayout differ from trivial layout?\n\n### Response\nSABRE uses bidirectional heuristic routing.\n```python\n# illustrative snippet\nlayout = [0, 1]\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="CC-BY-SA-4.0",
                        structured={
                            "card_type": "qcse_scientific_qa",
                            "task_type": "qcse_scientific_qa",
                            "messages": [
                                {"role": "user", "content": "How does Qiskit's SabreLayout differ from trivial layout?"},
                                {"role": "assistant", "content": "SABRE uses bidirectional heuristic routing.\n```python\nlayout = [0, 1]\n```"},
                            ],
                        },
                        verification={"oracle_tier": "V-Deterministic", "subtrack": "5G", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5g_pennylane",
                        source_path="t5/5g_1.md",
                        text="### Instruction\nConstruct the H2 molecular Hamiltonian in PennyLane 0.45.1.\n\n### Response\n```python\nimport pennylane as qml\nH = qml.PauliZ(0) @ qml.PauliZ(1)\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="CC-BY-SA-4.0",
                        structured={
                            "card_type": "pennylane_qchem_hamiltonian",
                            "task_type": "pennylane_qchem_hamiltonian",
                            "messages": [
                                {"role": "user", "content": "Construct the H2 molecular Hamiltonian in PennyLane 0.45.1."},
                                {"role": "assistant", "content": "```python\nimport pennylane as qml\nH = qml.PauliZ(0) @ qml.PauliZ(1)\n```"},
                            ],
                        },
                        verification={"oracle_tier": "V-Code", "subtrack": "5G", "verified": True},
                    ),
                    _mk_rec(
                        source_id="t5b_bad_ast",
                        source_path="t5/bad_ast.md",
                        text="### Instruction\nWrite Qiskit code.\n\n### Response\n```python3\ndef broken(:\n    pass\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        license_name="Apache-2.0",
                        structured={
                            "task_type": "qiskit_migration",
                            "messages": [
                                {"role": "user", "content": "Write Qiskit code."},
                                {"role": "assistant", "content": "```python3\ndef broken(:\n    pass\n```"},
                            ],
                        },
                        verification={"oracle_tier": "V-Code", "subtrack": "5B", "verified": False},
                    ),
                    _mk_rec(source_id="t5_pre", source_path="t5/2.md", text="# Pretrain doc", split_role="train_pretrain"),
                ],
            )

            # Synthetic Track 6 ablation shard
            _write_shard(
                v2_root / "synthetic_ablation" / "track6_llm_prose" / "track6_llm_prose_ablation.jsonl.zst",
                [_mk_rec(source_id="t6", source_path="t6/0.md", text="WRAP prose.", is_llm_synthetic=True)],
            )

            # Write mock `v2_exact_qwen3_stats.json`
            exact_stats = {
                "by_bucket": {
                    "tier1_permissive:f2_compilers_sdk_code": {"exact_qwen3_tokens": 16_118_320},
                    "tier1_permissive:f3a_neutral_atom_core": {"exact_qwen3_tokens": 3_679_827},
                    "tier1_permissive:f3b_neutral_atom_pulse": {"exact_qwen3_tokens": 680_000},
                    "tier1_permissive:f1_hamiltonians_variational": {"exact_qwen3_tokens": 32_570_830},
                    "tier1_permissive:f1_circuits_alg": {"exact_qwen3_tokens": 5_777_347},
                    "tier1_permissive:long_context_circuits": {"exact_qwen3_tokens": 69_411_032},
                    "tier2_research:f1_circuits_routing_qml": {"exact_qwen3_tokens": 55_253_609},
                    "tier2_research:f5_docs_papers_formal": {"exact_qwen3_tokens": 4_753_770},
                    "tier1_permissive:track1_rosetta": {"exact_qwen3_tokens": 20_897_013},
                    "tier1_permissive:track2_algebra": {"exact_qwen3_tokens": 8_921_755},
                    "tier1_permissive:track3_causal_cot": {"exact_qwen3_tokens": 12_434_763},
                    "tier1_permissive:track4_windowed_perturb": {"exact_qwen3_tokens": 18_914_833},
                    "tier1_permissive:track5_crossmodal_zh": {"exact_qwen3_tokens": 11_500_000},
                    "tier1_permissive:track6_llm_prose": {"exact_qwen3_tokens": 471_291},
                }
            }
            (v2_root / "manifests" / "v2_exact_qwen3_stats.json").write_text(
                json.dumps(exact_stats), encoding="utf-8"
            )

            # 1. Default Pure-Research Unified Mode (include_tier2=True, emit_vendor=False, include_track6=False)
            summary = run_v2_packager(v2_root)
            self.assertEqual(summary["policy_mode"], "pure_research_unified")
            self.assertTrue(summary["options"]["include_tier2"])
            self.assertFalse(summary["options"]["emit_vendor"])
            self.assertFalse(summary["options"]["include_track6"])
            # Stale vendor manifests MUST be cleaned up and NOT emitted by default!
            self.assertEqual(len(summary["cleaned_stale_vendor_manifests"]), 2)
            for vfname in VENDOR_MANIFEST_FILENAMES:
                self.assertFalse((stage_dir / vfname).exists())
                self.assertNotIn(vfname, summary["stage_manifests"])
            # 5 stages + Track 6 ablation = 6 manifests
            self.assertEqual(len(summary["stage_manifests"]), 6)

            # Track 6 isolated & OFF by default
            t6_abl = json.loads((stage_dir / "ablation_track6_llm_prose.json").read_text(encoding="utf-8"))
            self.assertFalse(t6_abl["default_enabled"])
            self.assertLessEqual(t6_abl["safe_ablation_injection_caps"]["stage1_max_domain_weight"], 0.0045)

            # Stage 1 CPT unifies Tier-1 + Tier-2 + Scheme-B replay, excludes Track 6 / eval / quarantine
            s1 = json.loads((stage_dir / "stage1_cpt_domain.json").read_text(encoding="utf-8"))
            self.assertTrue(s1["include_tier2"])
            self.assertEqual(s1["license_policy"], "pure_research_unified_tier1_and_tier2")
            self.assertEqual(s1["replay_slot"]["replay_ratio"], 0.30)
            self.assertEqual(s1["replay_slot"]["chinese_general_replay_ratio"], 0.0)
            self.assertAlmostEqual(sum(x["weight"] for x in s1["qco_cpt_sources_with_replay"]), 1.0, places=4)
            self.assertTrue(any(x["bucket_id"] == "track2_algebra" for x in s1["shards"]))
            self.assertTrue(any(x["bucket_id"] == "track5_crossmodal_zh" for x in s1["shards"]))
            self.assertFalse(any(x["bucket_id"] == "track6_llm_prose" for x in s1["shards"]))
            self.assertFalse(any("eval_isolated" in x["path"] or "quarantine" in x["path"] for x in s1["shards"]))
            mnisq_s1 = [x for x in s1["shards"] if x["tier"] == "tier2_research" and x["bucket_id"] == "f1_circuits_routing_qml"]
            self.assertEqual(len(mnisq_s1), 1)
            self.assertLess(mnisq_s1[0]["within_domain_weight"], 0.015)

            # Stage 4 SFT unified mode: includes Tier-2 Q&A shard (has train_sft) AND mixed Tier-1+2 Track 5!
            s4 = json.loads((stage_dir / "stage4_sft_cot.json").read_text(encoding="utf-8"))
            self.assertTrue(s4["include_tier2"])
            self.assertTrue(s4["record_filter_policy"]["allow_tier2_research_sft"])
            s4_paths = {x["path"] for x in s4["shards"]}
            self.assertIn("synthetic/track5_knowledge/track5_crossmodal_migration_zh.jsonl.zst", s4_paths)
            self.assertIn("base/train_tier2_research/f5_docs_papers_formal.jsonl.zst", s4_paths)
            # MNISQ has no train_sft records so it must NOT enter Stage 4 SFT!
            self.assertNotIn("base/train_tier2_research/f1_circuits_routing_qml.jsonl.zst", s4_paths)

            # Stage 5 RLVR unified mode: STILL includes Track 5 even though Track 5 has Tier-2 records!
            s5 = json.loads((stage_dir / "stage5_rlvr_prompts.json").read_text(encoding="utf-8"))
            self.assertTrue(s5["include_tier2"])
            self.assertIn(
                "synthetic/track5_knowledge/track5_crossmodal_migration_zh.jsonl.zst",
                {x["path"] for x in s5["shards"]},
            )

            # 2. Opt-in `--emit-vendor` via CLI: emits strict Tier-1 vendor manifests without leaking Tier-2!
            with contextlib.redirect_stdout(io.StringIO()):
                rc_v = packager_main(["--v2-root", str(v2_root), "--emit-vendor"])
            self.assertEqual(rc_v, 0)
            for vfname in VENDOR_MANIFEST_FILENAMES:
                self.assertTrue((stage_dir / vfname).is_file())
            vendor = json.loads((stage_dir / "vendor_trillion_tier1_pure.json").read_text(encoding="utf-8"))
            self.assertTrue(vendor["summary"]["all_shards_strictly_tier1_permissive"])
            self.assertEqual(vendor["summary"]["llm_synthetic_shards_included"], 0)
            self.assertLess(vendor["recommended_bucket_weights"]["f1_hamiltonians_variational"], 0.16)
            self.assertLess(vendor["recommended_bucket_weights"]["long_context_circuits"], 0.06)
            # Mixed Tier-1+Tier-2 Track 5 must NOT leak into strict commercial Tier-1 vendor manifests!
            self.assertFalse(any("track5" in s["path"] or "train_tier2_research" in s["path"] for s in vendor["shards"]))

            vendor_mid = json.loads((stage_dir / "vendor_trillion_midtrain_decay.json").read_text(encoding="utf-8"))
            self.assertEqual(vendor_mid["summary"]["llm_synthetic_shards_included"], 0)
            self.assertNotIn("f1_hamiltonians_variational", vendor_mid["recommended_bucket_weights"])
            self.assertNotIn("long_context_circuits", vendor_mid["recommended_bucket_weights"])

            # 3. `--tier1-only` via CLI: drops Tier-2 shards & cleans vendor manifests when `--emit-vendor` omitted
            with contextlib.redirect_stdout(io.StringIO()):
                rc_t1 = packager_main(["--v2-root", str(v2_root), "--tier1-only"])
            self.assertEqual(rc_t1, 0)
            for vfname in VENDOR_MANIFEST_FILENAMES:
                self.assertFalse((stage_dir / vfname).exists())
            s1_t1 = json.loads((stage_dir / "stage1_cpt_domain.json").read_text(encoding="utf-8"))
            self.assertFalse(s1_t1["include_tier2"])
            self.assertFalse(any(x["tier"] == "tier2_research" for x in s1_t1["shards"]))
            s4_t1 = json.loads((stage_dir / "stage4_sft_cot.json").read_text(encoding="utf-8"))
            self.assertFalse(s4_t1["include_tier2"])
            self.assertFalse(any(x["tier"] == "tier2_research" for x in s4_t1["shards"]))

            # 3b. Backward-compatible `--include-tier2` flag via CLI works identically to pure-research default
            with contextlib.redirect_stdout(io.StringIO()):
                rc_t2 = packager_main(["--v2-root", str(v2_root), "--include-tier2"])
            self.assertEqual(rc_t2, 0)
            s1_t2 = json.loads((stage_dir / "stage1_cpt_domain.json").read_text(encoding="utf-8"))
            self.assertTrue(s1_t2["include_tier2"])
            self.assertTrue(any(x["tier"] == "tier2_research" for x in s1_t2["shards"]))

            # 4. Verify replay_pool_report.json auto-attaches verified stats to replay_slot
            (v2_root / "replay").mkdir(parents=True, exist_ok=True)
            (v2_root / "replay" / "replay_pool_report.json").write_text(
                json.dumps(
                    {
                        "replay_scheme": "scheme_b_code_math_stem_en",
                        "chinese_general_replay_ratio": 0.0,
                        "exact_qwen3_tokenizer_used": True,
                        "cpt_totals": {"records": 100, "est_tokens": 180_000_000, "exact_qwen3_tokens": 175_000_000, "bytes": 123456},
                        "cpt_shards": {
                            "replay_code_python_cpp": {"path": "replay_code_python_cpp.jsonl.zst", "records": 40, "est_tokens": 75_000_000, "exact_qwen3_tokens": 73_000_000, "bytes": 50000, "sha256": "aaa"},
                            "replay_math_symbolic": {"path": "replay_math_symbolic.jsonl.zst", "records": 35, "est_tokens": 60_000_000, "exact_qwen3_tokens": 58_000_000, "bytes": 40000, "sha256": "bbb"},
                            "replay_stem_edu_en": {"path": "replay_stem_edu_en.jsonl.zst", "records": 25, "est_tokens": 45_000_000, "exact_qwen3_tokens": 44_000_000, "bytes": 33456, "sha256": "ccc"},
                        },
                        "sft_replay": {"path": "replay_sft_code_math_ifeval_en.jsonl.zst", "records": 8000, "est_tokens": 4_000_000, "exact_qwen3_tokens": 3_900_000, "bytes": 9999, "sha256": "ddd"},
                    }
                ),
                encoding="utf-8",
            )
            summary_with_replay = run_v2_packager(v2_root)
            self.assertIsNotNone(summary_with_replay["replay_pool_summary"])
            s1_mat = json.loads((stage_dir / "stage1_cpt_domain.json").read_text(encoding="utf-8"))
            self.assertTrue(s1_mat["replay_slot"]["materialized_on_disk"])
            self.assertEqual(s1_mat["replay_slot"]["composition"][0]["exact_qwen3_tokens"], 73_000_000)
            s4_mat = json.loads((stage_dir / "stage4_sft_cot.json").read_text(encoding="utf-8"))
            self.assertTrue(s4_mat["replay_slot"]["materialized_on_disk"])
            self.assertEqual(s4_mat["replay_slot"]["composition"][0]["records"], 8000)

            # 5. Run Post-Training Exporter in Pure-Research Unified Default (`include_tier2=True`)
            exp = export_v2_posttrain(v2_root, eval_hashes_path=eval_hashes_path)
            sft_rep = exp["stage4_sft"]
            rlvr_rep = exp["stage5_rlvr"]

            # Stage 4 SFT unified (V2.3 separates irreducible fixed-point `t3_irred` into dedicated optional file!):
            # 1(t1) + 1(t2) + 1(t3_red; t3_irred separated, t3_leak blocked) + 3(t4 incl window_standalone!) + 8(t5) + 1(base_tier2_sft qcse) = 15!
            self.assertEqual(sft_rep["policy_mode"], "pure_research_unified")
            self.assertEqual(sft_rep["totals"]["all_messages_records"], 15)
            self.assertEqual(sft_rep["totals"]["unified_clean_records"], 15)
            self.assertEqual(sft_rep["totals"]["sdk_non_qco_records"], 10)  # 1(t1) + 8(t5) + 1(base_tier2_sft)
            self.assertEqual(sft_rep["totals"]["irreducible_certificates_separated"], 1)
            self.assertEqual(sft_rep["totals"]["window_standalone_exported"], 1)
            self.assertEqual(sft_rep["totals"]["blocked_blackbox_zx"], 0)
            self.assertEqual(sft_rep["totals"]["blocked_metadata_only_steps"], 0)
            self.assertEqual(sft_rep["totals"]["skipped_malformed_records"], 0)
            self.assertEqual(sft_rep["totals"]["leaks_blocked"], 3)  # t3_leak + t5f_leaked (qasm3_in) + t5e_leaked_na (na_cz_qasm3)
            self.assertEqual(sft_rep["totals"]["cjk_records"], 1)
            self.assertEqual(sft_rep["by_license_tier"]["tier2_research"], 4)  # 5F_mnisq + 5G_qcse + 5G_pl + base_tier2_sft
            self.assertEqual(sft_rep["by_track5_subtrack"]["5E"], 2)
            self.assertEqual(sft_rep["by_track5_subtrack"]["5F"], 1)
            self.assertEqual(sft_rep["by_track5_subtrack"]["5G"], 2)

            # Verify every single row in stage4_sft_all_messages.jsonl.zst has valid canonical messages, non-empty ID & 0 leaks
            msg_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage4_sft" / "stage4_sft_all_messages.jsonl.zst")]
            self.assertEqual(len(msg_rows), 15)
            for row in msg_rows:
                self.assertTrue(row["id"])
                self.assertGreaterEqual(len(row["messages"]), 2)
                self.assertEqual(row["messages"][-2]["role"], "user")
                self.assertEqual(row["messages"][-1]["role"], "assistant")
                self.assertTrue(row["messages"][-2]["content"].strip())
                self.assertTrue(row["messages"][-1]["content"].strip())
                self.assertNotIn(row["source_id"], {"t3_leak", "t3_irred", "t5f_leaked", "t5e_leaked_na", "qcb", "zac"})

            # QCO DSL CoT SFT (V2.3): strictly white-box reducible, 0 irreducible copies -> 1(t2) + 1(t3_red) + 3(t4) = 5 records!
            self.assertEqual(sft_rep["totals"]["qco_dsl_cot_records"], 5)
            self.assertEqual(sft_rep["totals"]["qco_dsl_cot_irreducible_certificates"], 0)
            qco_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage4_sft" / "stage4_sft_qco_dsl_cot.jsonl")]
            self.assertEqual(len(qco_rows), 5)
            for row in qco_rows:
                for req_k in ("id", "input_dsl", "target_dsl", "cot_trace", "cot_completion", "messages", "prompt", "completion", "j_in", "j_teacher", "norm_lev", "canonical_hash", "relabel_hash"):
                    self.assertIn(req_k, row)
                self.assertTrue(row["id"])
                self.assertLess(row["j_teacher"], row["j_in"])
                self.assertLessEqual(row["norm_lev"], 0.55)
                parse_dsl(row["input_dsl"])
                parse_dsl(row["target_dsl"])

            # Separated irreducible certificates file has exactly 1 record (`t3_irred`)
            irred_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage4_sft" / "stage4_sft_irreducible_certificates.jsonl")]
            self.assertEqual(len(irred_rows), 1)
            self.assertTrue(irred_rows[0]["is_irreducible_certificate"])

            # Unified clean SFT file combines all 5 white-box QCO + 10 SDK/Rosetta/Tier-2 SFT = 15 rows
            unified_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage4_sft" / "stage4_sft_unified_clean.jsonl.zst")]
            self.assertEqual(len(unified_rows), 15)
            self.assertEqual(sum(1 for r in unified_rows if r.get("is_qco")), 5)
            self.assertEqual(sum(1 for r in unified_rows if not r.get("is_qco")), 10)

            # Stage 5 RLVR:
            # - irreducible fixed point excluded (1)
            # - non-improving teacher (t3_nonimp computed from dsl_out == dsl_in) excluded (1)
            # - leaked circuits blocked (t3_leak + qwalk_bad + t5f_leaked + t5e_leaked_na = 4)
            # - invalid Python AST V-Code blocked (t5b_bad_ast with ```python3 fence = 1)
            # - code_execution_qiskit2_prompts: ONLY 5B t5b_code + 5G t5g_pennylane = 2!
            #   (na_compiler_code_task & qcse_scientific_qa MUST NOT leak into Qiskit 2.6.3 sandbox RLVR!)
            self.assertEqual(rlvr_rep["totals"]["excluded_irreducible_fixed_points"], 1)
            self.assertEqual(rlvr_rep["totals"]["excluded_non_improving_teacher"], 1)
            self.assertEqual(rlvr_rep["totals"]["excluded_leaks"], 4)
            self.assertEqual(rlvr_rep["totals"]["excluded_invalid_python_code_prompts"], 1)
            self.assertEqual(rlvr_rep["totals"]["reducible_circuit_prompts_total"], 6)
            self.assertEqual(rlvr_rep["by_curriculum_phase"]["phase0_axioms_lt20g"], 4)
            self.assertEqual(rlvr_rep["by_curriculum_phase"]["phase2_medium_60_120g"], 1)
            self.assertEqual(rlvr_rep["by_curriculum_phase"]["phase3_hard_xl_120g_plus"], 1)
            self.assertEqual(rlvr_rep["totals"]["code_execution_qiskit2_prompts"], 2)

            code_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage5_rlvr" / "code_execution_qiskit2_prompts.jsonl")]
            code_sources = {r["source_id"] for r in code_rows}
            self.assertEqual(code_sources, {"t5b_code", "t5g_pennylane"})
            for crow in code_rows:
                self.assertTrue(crow.get("test_harness"), "Stage 5 V-Code prompt must carry non-empty test_harness")
                self.assertTrue(crow.get("test_harness_ready"), "Stage 5 V-Code harness must be ready and reject dummy pass")

            # Verify exported RLVR circuits are 100% parseable QCO DSL and strictly J_teacher < J_in
            all_rlvr_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage5_rlvr" / "rlvr_circuits_all_reducible.jsonl")]
            self.assertEqual(len(all_rlvr_rows), 6)
            for row in all_rlvr_rows:
                circ = parse_dsl(row["input_dsl"])
                self.assertGreaterEqual(circ.n_qubits, 1)
                self.assertLessEqual(circ.n_qubits, 64)
                if row["j_teacher"] is not None:
                    self.assertLess(row["j_teacher"], row["j_in"])

            # 6. Verify `--tier1-only` exporter CLI cleanly excludes Tier-2 SFT & V-Code records
            t1_out = v2_root / "exports_tier1"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_exp = exporter_main(["--v2-root", str(v2_root), "--eval-hashes", str(eval_hashes_path), "--output-dir", str(t1_out), "--tier1-only"])
            self.assertEqual(rc_exp, 0)
            sft_t1_rep = json.loads((t1_out / "stage4_sft" / "stage4_sft_export_report.json").read_text(encoding="utf-8"))
            rlvr_t1_rep = json.loads((t1_out / "stage5_rlvr" / "stage5_rlvr_export_report.json").read_text(encoding="utf-8"))
            self.assertEqual(sft_t1_rep["policy_mode"], "tier1_permissive_only")
            self.assertEqual(sft_t1_rep["totals"]["all_messages_records"], 11)  # excludes 5F_mnisq, 5F_leaked, 5G_qcse, 5G_pl, base_tier2_sft & separated t3_irred
            self.assertNotIn("tier2_research", sft_t1_rep["by_license_tier"])
            self.assertEqual(rlvr_t1_rep["totals"]["code_execution_qiskit2_prompts"], 1)  # only t5b_code

    def test_v2_3_stage4_anti_poison_gate_window_standalone_and_prompt_harmonization(self) -> None:
        """Regression gate for all 4 V2.2 Stage-4 poisons: bracket/paren black-box ZX, metadata-only summaries,
        irreducible exact copies, OpenQASM-3.0 prompt mismatch, and Track-4 `window_standalone` recovery."""
        with tempfile.TemporaryDirectory() as tmp:
            v2_root = Path(tmp) / "v2"
            c_in = "QUBITS 2\nh q0; cx q0 q1; h q0; h q0; s q1; cz q0 q1"
            c_out = "QUBITS 2\nh q0; cx q0 q1; s q1; cz q0 q1"
            c_high_lev_in = "QUBITS 2\nt q0; tdg q0; h q0; h q0; s q1"
            c_high_lev_out = "QUBITS 2\ns q1"

            _write_shard(
                v2_root / "synthetic" / "track3" / "track3_causal_rewrites_compact_cot.jsonl.zst",
                [
                    # Poison 1A: bracket `[luwu]` black-box ZX without `<state>`
                    _mk_rec(
                        source_id="t3_bb_bracket",
                        source_path="t3/bb1.md",
                        text="### Prompt\nOpt\n\n### Response\n<think>Step 1 [luwu]: apply bounded-excursion ZX graph rewriting | (J: 15->13).</think><circuit>QUBITS 2\nh q0; cx q0 q1; s q1; cz q0 q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "compact_cot",
                            "dsl_in": c_in,
                            "dsl_out": c_out,
                            "messages": [
                                {"role": "user", "content": "Opt"},
                                {"role": "assistant", "content": "<think>\nStep 1 [luwu]: apply bounded-excursion ZX graph rewriting | (J: 15->13).\n</think>\n<circuit>\n" + c_out + "\n</circuit>"},
                            ],
                        },
                    ),
                    # Poison 2: high norm_lev (> 0.55)
                    _mk_rec(
                        source_id="t3_high_lev",
                        source_path="t3/hl.md",
                        text="### Prompt\nOpt\n\n### Response\n<think>Step 1: Cancel `t q0; tdg q0` and `h q0; h q0`.</think><circuit>QUBITS 2\ns q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "compact_cot",
                            "dsl_in": c_high_lev_in,
                            "dsl_out": c_high_lev_out,
                            "messages": [
                                {"role": "user", "content": "Opt"},
                                {"role": "assistant", "content": "<think>\nStep 1: Cancel `t q0; tdg q0 -> I` and `h q0; h q0 -> I`.\n</think>\n<circuit>\n" + c_high_lev_out + "\n</circuit>"},
                            ],
                        },
                    ),
                    # Clean white-box record with OpenQASM 3.0 prompt -> MUST be harmonized to DSL prompt!
                    _mk_rec(
                        source_id="t3_clean_qasm3_prompt",
                        source_path="t3/clean.md",
                        text="### Prompt\nOptimize OpenQASM 3.0\n\n### Response\n<think>Step 1: Cancel `h q0; h q0 -> I`.</think><circuit>QUBITS 2\nh q0; cx q0 q1; s q1; cz q0 q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "compact_cot",
                            "dsl_in": c_in,
                            "dsl_out": c_out,
                            "messages": [
                                {"role": "user", "content": "Optimize the following OpenQASM 3.0 circuit:\n```openqasm3\nOPENQASM 3.0;\n```"},
                                {
                                    "role": "assistant",
                                    "content": "<think>\nInitial circuit metrics: N_T=0, N_2Q=2, N_1Q=4, J=14.\nStep 1: Cancel self-inverse pair `h q0; h q0 -> I` [J: 14 -> 12].\n<state>\n" + c_out + "\n</state>\nFinal verified metrics: N_T=0, N_2Q=2, N_1Q=2, J=12 (Delta J = 2).\n</think>\n<circuit>\n" + c_out + "\n</circuit>",
                                },
                            ],
                        },
                    ),
                ],
            )
            _write_shard(
                v2_root / "synthetic" / "track4" / "track4_windowed_slicing_perturb.jsonl.zst",
                [
                    # Poison 1B: parenthesized `(luwu, V-L2)` black-box ZX in Track 4 window_patch!
                    _mk_rec(
                        source_id="t4_bb_paren",
                        source_path="t4/bb2.md",
                        text="### Prompt\nOpt\n\n### Response\n<think>Window Selection: [0:5].\nLocal Rewrite (luwu, V-L2): window J 14 -> 12.</think><circuit>QUBITS 2\nh q0; cx q0 q1; s q1; cz q0 q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "window_patch",
                            "circuit_in": c_in,
                            "patched_circuit": c_out,
                            "messages": [
                                {"role": "user", "content": "Opt"},
                                {"role": "assistant", "content": "<think>\nWindow Selection: isolated window [0:5].\nLocal Rewrite (luwu, V-L2): window J 14 -> 12.\n</think>\n<circuit>\n" + c_out + "\n</circuit>"},
                            ],
                        },
                    ),
                    # Poison 2B: Track 4 perturb 4-line metadata-only prose without concrete gates!
                    _mk_rec(
                        source_id="t4_meta_only",
                        source_path="t4/meta.md",
                        text="### Prompt\nOpt\n\n### Response\n<think>Structure: non-local commuting layers.\nRecovery: commute Z-diagonal gates.</think><circuit>QUBITS 2\nh q0; cx q0 q1; s q1; cz q0 q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "perturb_curriculum",
                            "circuit_in": c_in,
                            "circuit_out": c_out,
                            "messages": [
                                {"role": "user", "content": "Opt"},
                                {"role": "assistant", "content": "<think>\nProfile: 2 qubits.\nStructure: non-local commuting layers separate inverse gate pairs.\nRecovery: commute Z-diagonal gates to recover canonical target.\n</think>\n<circuit>\n" + c_out + "\n</circuit>"},
                            ],
                        },
                    ),
                    # Clean `window_standalone` record (was silently dropped in V2.2!)
                    _mk_rec(
                        source_id="t4_ws_clean",
                        source_path="t4/ws.md",
                        text="### Prompt\nOpt window\n\n### Response\n<think>Step 1: Cancel `h q0; h q0 -> I`.</think><circuit>QUBITS 2\nh q0; cx q0 q1; s q1; cz q0 q1</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "record_kind": "window_standalone",
                            "difficulty_bucket": "easy_20_60g",
                            "window_before": c_in,
                            "window_after": c_out,
                            "messages": [
                                {"role": "user", "content": "Opt window"},
                                {"role": "assistant", "content": "<think>\nStep 1: Cancel self-inverse pair `h q0; h q0 -> I` [J: 14 -> 12].\n</think>\n<circuit>\n" + c_out + "\n</circuit>"},
                            ],
                        },
                    ),
                ],
            )
            _write_shard(
                v2_root / "synthetic" / "track5_knowledge" / "track5_crossmodal_migration_zh.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t5_sdk",
                        source_path="t5/sdk.md",
                        text="### Instruction\nWrite Qiskit 2.6.3 Bell circuit.\n\n### Response\n```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\nqc.cx(0, 1)\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={
                            "task_type": "qiskit_migration",
                            "messages": [
                                {"role": "user", "content": "Write Qiskit 2.6.3 Bell circuit."},
                                {"role": "assistant", "content": "```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\nqc.cx(0, 1)\n```"},
                            ],
                        },
                        verification={"oracle_tier": "V-Code", "subtrack": "5B", "verified": True},
                    ),
                ],
            )

            exp = export_v2_posttrain(v2_root)
            s4 = exp["stage4_sft"]["totals"]
            self.assertEqual(s4["blocked_blackbox_zx"], 2)  # both `[luwu]` AND `(luwu, V-L2)` caught!
            self.assertEqual(s4["blocked_metadata_only_steps"], 1)
            self.assertEqual(s4["blocked_high_norm_lev"], 1)
            self.assertEqual(s4["rebuilt_openqasm3_mismatches"], 1)
            self.assertEqual(s4["window_standalone_exported"], 1)
            self.assertEqual(s4["qco_dsl_cot_records"], 2)
            self.assertEqual(s4["qco_with_state_tags"], 1)
            self.assertEqual(s4["sdk_non_qco_records"], 1)
            self.assertEqual(s4["unified_clean_records"], 3)

            # Verify zero OpenQASM 3.0 prompt mismatches remain in exported QCO JSONL!
            qco_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage4_sft" / "stage4_sft_qco_dsl_cot.jsonl")]
            self.assertEqual(len(qco_rows), 2)
            for row in qco_rows:
                self.assertNotIn("OpenQASM 3.0", row["prompt"])
                self.assertIn("QUBITS 2", row["prompt"])
                self.assertEqual(row["messages"][0]["role"], "system")
                self.assertEqual(row["messages"][1]["role"], "user")
                self.assertEqual(row["messages"][2]["role"], "assistant")

            # Verify `window_standalone` was ALSO recovered into Stage 5 RLVR!
            rlvr_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage5_rlvr" / "rlvr_circuits_all_reducible.jsonl")]
            self.assertGreaterEqual(len(rlvr_rows), 1)
            self.assertTrue(all(r["id"] for r in rlvr_rows))

    def test_muennighoff_4x_epoch_guardrail_shrunk_f3b_and_grown_track5(self) -> None:
        """Verify strict <=4.0x cumulative CPT effective epochs across ALL 19 shards after V2.2 cleaning & Track 5 growth."""
        with tempfile.TemporaryDirectory() as tmp:
            v2_root = Path(tmp) / "v2"
            (v2_root / "manifests").mkdir(parents=True)

            # Create all 19 real-layout shards + Track 6 ablation + eval_isolated + quarantine
            tier1_base_buckets = [
                "arxiv_quant_ph_ccby4",
                "f1_circuits_alg",
                "f1_circuits_routing_qml",
                "f1_hamiltonians_variational",
                "f2_compilers_sdk_code",
                "f3a_neutral_atom_core",
                "f3b_neutral_atom_pulse",
                "f4_verifiers_simulators",
                "f5_docs_papers_formal",
            ]
            for b in tier1_base_buckets:
                _write_shard(
                    v2_root / "base" / "train_tier1_permissive" / f"{b}.jsonl.zst",
                    [_mk_rec(source_id=b, source_path=f"{b}/0.txt", text=f"Sample content for {b}.\n")],
                )
            _write_shard(
                v2_root / "base" / "long_context_circuits" / "tier1_permissive.jsonl.zst",
                [_mk_rec(source_id="long_qasm", source_path="big.qasm", text='OPENQASM 2.0;\nqreg q[2];\nh q[0];\n', modality="circuit_qasm")],
            )
            for b in ("arxiv_quant_ph_research", "f1_circuits_routing_qml", "f1_hamiltonians_variational", "f5_docs_papers_formal"):
                _write_shard(
                    v2_root / "base" / "train_tier2_research" / f"{b}.jsonl.zst",
                    [_mk_rec(source_id=f"t2_{b}", source_path=f"{b}/0.txt", text=f"Tier-2 content for {b}.\n", license_name="CC-BY-SA-4.0")],
                )
            for sub, fname in (
                ("track1", "track1_rosetta_qasm3_cz.jsonl.zst"),
                ("track2", "track2_algebra_axioms_contrastive.jsonl.zst"),
                ("track3", "track3_causal_rewrites_compact_cot.jsonl.zst"),
                ("track4", "track4_windowed_slicing_perturb.jsonl.zst"),
                ("track5_knowledge", "track5_crossmodal_migration_zh.jsonl.zst"),
            ):
                _write_shard(
                    v2_root / "synthetic" / sub / fname,
                    [_mk_rec(source_id=sub, source_path=f"{sub}/0.md", text=f"Synthetic {sub}.\n")],
                )
            _write_shard(
                v2_root / "synthetic_ablation" / "track6_llm_prose" / "track6_llm_prose_ablation.jsonl.zst",
                [_mk_rec(source_id="track6", source_path="t6/0.md", text="LLM prose.", is_llm_synthetic=True)],
            )

            # Simulate V2.2 post-cleaning token counts: f3b shrunk 20% (from 823K -> 658K), arxiv -10%, f2/f4/f5 -3..-5%
            base_v22_tokens = {
                "tier1_permissive:arxiv_quant_ph_ccby4": {"exact_qwen3_tokens": 2_254_336},
                "tier1_permissive:f1_circuits_alg": {"exact_qwen3_tokens": 5_777_347},
                "tier1_permissive:f1_circuits_routing_qml": {"exact_qwen3_tokens": 4_304_853},
                "tier1_permissive:f1_hamiltonians_variational": {"exact_qwen3_tokens": 32_570_830},
                "tier1_permissive:f2_compilers_sdk_code": {"exact_qwen3_tokens": 15_634_770},
                "tier1_permissive:f3a_neutral_atom_core": {"exact_qwen3_tokens": 3_679_827},
                "tier1_permissive:f3b_neutral_atom_pulse": {"exact_qwen3_tokens": 658_190},
                "tier1_permissive:f4_verifiers_simulators": {"exact_qwen3_tokens": 2_685_927},
                "tier1_permissive:f5_docs_papers_formal": {"exact_qwen3_tokens": 3_508_470},
                "tier1_permissive:long_context_circuits": {"exact_qwen3_tokens": 69_411_032},
                "tier2_research:arxiv_quant_ph_research": {"exact_qwen3_tokens": 1_688_986},
                "tier2_research:f1_circuits_routing_qml": {"exact_qwen3_tokens": 55_253_609},
                "tier2_research:f1_hamiltonians_variational": {"exact_qwen3_tokens": 644_966},
                "tier2_research:f5_docs_papers_formal": {"exact_qwen3_tokens": 4_753_770},
                "tier1_permissive:track1_rosetta": {"exact_qwen3_tokens": 20_897_013},
                "tier1_permissive:track2_algebra": {"exact_qwen3_tokens": 8_921_755},
                "tier1_permissive:track3_causal_cot": {"exact_qwen3_tokens": 12_434_763},
                "tier1_permissive:track4_windowed_perturb": {"exact_qwen3_tokens": 18_914_833},
                "tier1_permissive:track6_llm_prose": {"exact_qwen3_tokens": 471_291},
            }

            # Test across multiple Track 5 sizes (baseline 5.8M, medium 11M, expanded 15M) and BOTH policy modes!
            for t5_toks in (5_819_266, 11_000_000, 15_000_000):
                stats = {"by_bucket": {**base_v22_tokens, "tier1_permissive:track5_crossmodal_zh": {"exact_qwen3_tokens": t5_toks}}}
                (v2_root / "manifests" / "v2_exact_qwen3_stats.json").write_text(json.dumps(stats), encoding="utf-8")

                for inc_t2 in (True, False):
                    summary = run_v2_packager(v2_root, include_tier2=inc_t2, include_track6=False, emit_vendor=False)
                    audit = summary["cumulative_cpt_epoch_audit"]
                    self.assertTrue(
                        audit["muennighoff_4x_guardrail_passed"],
                        f"Muennighoff <=4x failed for t5={t5_toks}, inc_t2={inc_t2}: over={audit['shards_over_4x_epochs']} max={audit['max_cumulative_effective_epochs']}",
                    )
                    self.assertEqual(audit["shards_over_4x_epochs"], [])
                    self.assertLessEqual(audit["max_cumulative_effective_epochs"], 4.0)
                    for spath, row in audit["per_shard"].items():
                        self.assertLessEqual(row["cumulative_effective_epochs"], 4.0, f"Shard {spath} exceeded 4.0x")
                    f3b_ep = audit["per_shard"]["base/train_tier1_permissive/f3b_neutral_atom_pulse.jsonl.zst"]["cumulative_effective_epochs"]
                    self.assertLessEqual(f3b_ep, 3.5)
                    if inc_t2:
                        self.assertGreaterEqual(audit["cumulative_real_domain_pct"], 50.0)

    def test_scheme_b_replay_hygiene_and_anti_contam(self) -> None:
        from pipeline.build_replay_pool import EvalAntiContamIndex, _classify_tulu_bucket, _is_clean_english_text

        with tempfile.TemporaryDirectory() as tmp:
            v2_root = Path(tmp) / "v2"
            eval_prompt = (
                "Write a Python function to compute the exact matrix exponential of a skew-Hermitian operator "
                "using Padé approximation with error bound 1e-12 and verify unitarity on 4x4 matrices."
            )
            _write_shard(
                v2_root / "base" / "eval_isolated" / "general_antiforgetting_eval_suite.jsonl.zst",
                [_mk_rec(source_id="eval", source_path="eval/0.md", text=eval_prompt, split_role="eval_only_isolated")],
            )
            idx = EvalAntiContamIndex.from_v2_root(v2_root)
            self.assertEqual(idx.indexed_records, 1)
            self.assertTrue(idx.is_contaminated(eval_prompt))
            self.assertTrue(idx.is_contaminated(eval_prompt[:90] + " extra trailing explanation text."))
            self.assertFalse(idx.is_contaminated("A completely unrelated linear algebra derivation about eigenvalues and eigenvectors." * 4))

        self.assertFalse(_is_clean_english_text("from qiskit import QuantumCircuit\n" * 20))
        self.assertFalse(_is_clean_english_text("这是一段用于测试方案B过滤器的中文科学长文本内容。" * 20))
        self.assertTrue(_is_clean_english_text("Consider a symmetric positive-definite matrix A in R^{n x n} with Cholesky factorization. " * 6))
        self.assertEqual(_classify_tulu_bucket("ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980", "hi", "ok"), "ifeval_guard")
        self.assertEqual(_classify_tulu_bucket("ai2-adapt-dev/evol_codealpaca_heval_decontaminated", "hi", "ok"), "code")
        self.assertEqual(_classify_tulu_bucket("ai2-adapt-dev/numinamath_tir_math_decontaminated", "hi", "ok"), "math_reasoning")

    def test_v2_3_1_refiner_u2_u3_mqt_bench_dj_anti_leakage(self) -> None:
        """Regression test: `v2_refiner.compute_qco_circuit_hashes` must decompose OpenQASM `u2`/`u3`/`u`
        gates identically to `aug_verifier.qasm_to_dsl` so MQT-Bench DJ circuits cannot bypass CPT filtering."""
        from pipeline.aug_verifier import qasm_to_dsl
        from pipeline.v2_refiner import compute_qco_circuit_hashes

        dj_qasm = (
            'OPENQASM 2.0;\n'
            'include "qelib1.inc";\n'
            'qreg q[3];\n'
            'creg c[2];\n'
            'u2(0,pi) q[0];\n'
            'u2(0,pi) q[1];\n'
            'u2(-pi,0) q[2];\n'
            'cx q[0],q[2];\n'
            'cx q[1],q[2];\n'
            'u2(0,pi) q[0];\n'
            'u2(0,pi) q[1];\n'
            'u3(pi/2,0,pi) q[2];\n'
            'barrier q[0],q[1],q[2];\n'
            'measure q[0] -> c[0];\n'
            'measure q[1] -> c[1];\n'
        )
        hashes = compute_qco_circuit_hashes(dj_qasm)
        self.assertIsNotNone(hashes, "compute_qco_circuit_hashes failed to parse u2/u3 DJ circuit!")
        assert hashes is not None
        dsl_ref = qasm_to_dsl(dj_qasm, quantize_kpi4=False)
        self.assertEqual(hashes[0], canonical_circuit_hash(dsl_ref))
        self.assertEqual(hashes[1], relabel_invariant_hash(dsl_ref))

    def test_v2_3_1_stage5_phase0_split_f1_reducibility_vcode_antihack_and_manifest_sync(self) -> None:
        """Regression test for v2.3.1 Stage-5 hardening:
        1. `<20g` axioms split into `phase0_axioms_lt20g.jsonl`; `phase1_easy_20_60g.jsonl` is strictly 20-60g.
        2. Irreducible & `>16q` `f1_circuits_alg` circuits are excluded; reducible ones receive verified `j_teacher < j_in`.
        3. `code_execution_qiskit2_prompts.jsonl` carries standalone anti-hack `test_harness` rejecting `pass`.
        4. Re-running `run_v2_packager` syncs `stage5_rlvr_prompts.json` phase counts with the export report.
        """
        with tempfile.TemporaryDirectory() as tmp:
            v2_root = Path(tmp) / "v2"
            # 1) Track 2 short 6-gate axiom -> MUST land in phase0_axioms_lt20g (NOT phase1!)
            t2_in = "QUBITS 2\nh q0; h q0; t q1; tdg q1; cx q0 q1; s q0"
            t2_out = "QUBITS 2\ncx q0 q1; s q0"
            _write_shard(
                v2_root / "synthetic" / "track2" / "track2_algebra_axioms_contrastive.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t2_short",
                        source_path="t2/0.md",
                        text="### Prompt\nOpt\n\n### Response\n<think>Step 1: Cancel h q0; h q0 -> I.</think><circuit>" + t2_out + "</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={"subkind": "2A_axiom", "dsl_in": t2_in, "dsl_out": t2_out},
                    )
                ],
            )
            # 2) Track 3 genuine 24-gate reducible circuit -> MUST land in phase1_easy_20_60g!
            t3_in = "QUBITS 3\n" + "; ".join(["h q0; h q0; cx q0 q1; t q1; tdg q1; cz q1 q2"] * 4)
            t3_out = "QUBITS 3\n" + "; ".join(["cx q0 q1; cz q1 q2"] * 4)
            _write_shard(
                v2_root / "synthetic" / "track3" / "track3_causal_rewrites_compact_cot.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t3_24g",
                        source_path="t3/0.md",
                        text="### Prompt\nOpt\n\n### Response\n<think>Step 1: Cancel h q0; h q0 and t q1; tdg q1.</think><circuit>" + t3_out + "</circuit>",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={"record_kind": "compact_cot", "dsl_in": t3_in, "dsl_out": t3_out},
                    )
                ],
            )
            # 3) f1_circuits_alg: 1 irreducible (4g GHZ), 1 wide (>16q), 1 genuinely reducible (22g)!
            f1_irred_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0],q[1];\ncx q[1],q[2];\nt q[2];\n'
            f1_wide_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[18];\nh q[0];\nh q[0];\ncx q[0],q[17];\nt q[17];\ntdg q[17];\n'
            f1_red_qasm = (
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\n'
                + "h q[0];\nh q[0];\ncx q[0],q[1];\nt q[1];\ntdg q[1];\ncz q[1],q[2];\n" * 4
            )
            _write_shard(
                v2_root / "base" / "train_tier1_permissive" / "f1_circuits_alg.jsonl.zst",
                [
                    _mk_rec(source_id="f1_irred", source_path="alg/irred.qasm", text=f1_irred_qasm, modality="circuit_qasm"),
                    _mk_rec(source_id="f1_wide", source_path="alg/wide.qasm", text=f1_wide_qasm, modality="circuit_qasm"),
                    _mk_rec(source_id="f1_red", source_path="alg/red.qasm", text=f1_red_qasm, modality="circuit_qasm"),
                ],
            )
            # 4) Track 5 V-Code prompt
            _write_shard(
                v2_root / "synthetic" / "track5_knowledge" / "track5_crossmodal_migration_zh.jsonl.zst",
                [
                    _mk_rec(
                        source_id="t5_vcode",
                        source_path="t5/0.md",
                        text="### Instruction\nMigrate to Qiskit 2.6.3\n\n### Response\n```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\nqc.cx(0, 1)\n```",
                        split_role="train_sft",
                        modality="qa_benchmark",
                        structured={"subtrack": "5B", "task_type": "qiskit2_traceback_fix"},
                        verification={"oracle_tier": "V-Code", "verified": True, "subtrack": "5B"},
                    )
                ],
            )

            exp = export_v2_posttrain(v2_root, max_rlvr_qubits=16)
            rlvr_rep = exp["stage5_rlvr"]
            # f1_irred excluded (1), f1_wide excluded (>16q, 1); t2_short -> phase0 (1); t3_24g + f1_red deduped (same hash!) -> phase1 (1)!
            self.assertEqual(rlvr_rep["totals"]["excluded_irreducible_fixed_points"], 1)
            self.assertEqual(rlvr_rep["totals"]["excluded_over_qubit_cap"], 1)
            self.assertEqual(rlvr_rep["by_curriculum_phase"].get("phase0_axioms_lt20g"), 1)
            self.assertEqual(rlvr_rep["by_curriculum_phase"].get("phase1_easy_20_60g"), 1)

            p0_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage5_rlvr" / "phase0_axioms_lt20g.jsonl")]
            p1_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage5_rlvr" / "phase1_easy_20_60g.jsonl")]
            self.assertTrue(all(1 <= r["n_gates"] < 20 for r in p0_rows))
            self.assertTrue(all(20 <= r["n_gates"] <= 60 for r in p1_rows))
            self.assertTrue(all(r["j_teacher"] is not None and r["j_teacher"] < r["j_in"] for r in p0_rows + p1_rows))

            vcode_rows = [r for _, r in iter_jsonl_safe(v2_root / "exports" / "stage5_rlvr" / "code_execution_qiskit2_prompts.jsonl")]
            self.assertEqual(len(vcode_rows), 1)
            harness = vcode_rows[0]["test_harness"]
            self.assertTrue(harness.strip())
            self.assertTrue(vcode_rows[0]["test_harness_ready"])
            # Prove anti-hack: running `pass` against `test_harness` MUST fail!
            with self.assertRaises(AssertionError):
                exec(compile("pass\n\n" + harness, "<antihack_test>", "exec"), {"__name__": "__main__"})

            # Re-run packager and prove stage5_rlvr_prompts.json syncs exact exported phase counts!
            run_v2_packager(v2_root)
            s5_man = json.loads((v2_root / "manifests" / "stage_manifests" / "stage5_rlvr_prompts.json").read_text(encoding="utf-8"))
            self.assertEqual(s5_man["progressive_curriculum"]["counts_source"], "exports/stage5_rlvr/stage5_rlvr_export_report.json")
            self.assertEqual(s5_man["progressive_curriculum"]["unified_phase_counts_reducible"], rlvr_rep["by_curriculum_phase"])
            self.assertIn("phase0_axioms_lt20g_jsonl", s5_man["prompt_filter_policy"]["exports"])


if __name__ == "__main__":
    unittest.main()
