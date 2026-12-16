"""Comprehensive unit and integration tests for Track 5 (Cross-Modal, Qiskit 2.x Migration,
Neutral-Atom Hardware Q&A, EN<->ZH Bridges) and Track 6 (Isolated Grounded LLM WRAP/EntiGraph Prose).

Runs completely locally without requiring a GPU or local qiskit/pennylane installation, while
exercising real isolated subprocess sandbox verification, deprecation rejection, timeout safety,
4-layer decontamination, schema validation, EntiGraph entity pairing, grounding/anti-slop filters,
and checkpoint resumability.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence

from pipeline.aug_track5_knowledge import (
    BILINGUAL_QUANTUM_ONTOLOGY,
    BILINGUAL_TOPIC_CLUSTERS,
    SandboxBatchVerifier,
    Track5DecontamGuard,
    _build_migration_case,
    _infer_code_fence_language,
    _make_safe_non_python_excerpt,
    analyze_interaction_graph_na,
    build_arg_parser,
    check_ast_valid,
    check_legacy_qiskit_0x_symbols,
    decompose_to_native_na_cz_rx_ry_rz,
    extract_ast_complete_python_excerpt,
    extract_fenced_python_blocks,
    generate_track5d_candidates,
    get_bilingual_topic_cluster,
    optimize_circuit_with_causal_log,
    parse_qasm_lite,
    render_openqasm3,
    render_pennylane_code_from_parsed,
    render_qiskit2_code_from_parsed,
    run_track5,
    schedule_parallel_rydberg_cz_stages,
    strip_latex_figure_and_layout_noise,
    validate_all_python_fences_in_record,
    verify_python_snippet_sandbox,
)
from pipeline.aug_track6_llm_prose import (
    ProseChunk,
    SynthesisTask,
    build_entigraph_pairs,
    build_track6_tasks,
    check_latex_integrity,
    chunk_prose_record,
    is_eligible_track6_seed,
    run_track6,
    validate_track6_output,
)
from pipeline.cleaners import clean_text_hygiene
from pipeline.common import (
    AtomicJsonlWriter,
    build_record,
    classify_license_tier,
    iter_jsonl,
    utc_now_iso,
)
from pipeline.validate import validate_record_schema


def _make_dummy_record(
    *,
    source_id: str,
    source_path: str,
    text: str,
    modality: str = "doc_markdown",
    language: str = "en",
    license_name: str = "Apache-2.0",
    split_role: str = "train_pretrain",
    structured: Dict[str, Any] | None = None,
    v2_bucket: str = "f5_docs_papers_formal",
) -> Dict[str, Any]:
    cleaned, sig = clean_text_hygiene(text, scrub_secrets=True)
    sig["v2_bucket"] = v2_bucket
    return build_record(
        source_id=source_id,
        source_name=source_id,
        split_role=split_role,
        domain="quantum_computing",
        subdomain="general",
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag="eval_isolated" if split_role == "eval_only_isolated" else "stage_a_pretrain",
        text=cleaned,
        structured=structured,
        quality_signals=sig,
        lineage={
            "source_url": f"https://example.org/{source_id}",
            "source_path": source_path,
            "commit": "abc1234",
            "fetched_at": utc_now_iso(),
        },
    )


class TestTrack5SandboxAndDenylist(unittest.TestCase):
    def test_legacy_0x_denylist_catches_all_major_breaking_axes(self) -> None:
        bad_snippets = [
            "from qiskit import Aer, execute\nexecute(qc, Aer.get_backend('qasm_simulator'))",
            "from qiskit import BasicAer\nb = BasicAer.get_backend('statevector_simulator')",
            "from qiskit.extensions import UnitaryGate",
            "from qiskit.aqua.operators import PauliSumOp",
            "from qiskit.ignis.verification.tomography import StateTomographyFitter",
            "from qiskit.opflow import X, Z",
            "from qiskit.primitives import Sampler\ns = Sampler()\nq = s.run([qc]).result().quasi_dists",
            "from qiskit.primitives import Estimator\ne = Estimator()",
            "qc.x(0).c_if(cr, 1)",
            "s = qc.qasm()",
            "b = qc.bind_parameters({theta: 0.5})",
            "qc.cnot(0, 1); qc.u3(0.1, 0.2, 0.3, 0); qc.toffoli(0, 1, 2)",
            "from qiskit.compiler import assemble\nqobj = assemble(tqc)",
            "qc = QuantumCircuit.from_qasm_str(src)",
            "qc.snapshot_statevector('mid')",
            "from qiskit import IBMQ\nIBMQ.load_account()",
        ]
        for snip in bad_snippets:
            hits = check_legacy_qiskit_0x_symbols(snip)
            self.assertTrue(len(hits) > 0, f"Expected legacy 0.x detection for: {snip}")

    def test_legacy_0x_denylist_allows_clean_qiskit2_code(self) -> None:
        clean_code = """
from qiskit import QuantumCircuit, qasm2, qasm3
from qiskit.circuit import Parameter
from qiskit.circuit.library import PauliEvolutionGate, UnitaryGate
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit.transpiler import generate_preset_pass_manager

p = Parameter("p")
qc = QuantumCircuit(2, 1)
qc.ry(p, 0)
qc.cz(0, 1)
bound = qc.assign_parameters({p: 0.4})
bound.measure(0, 0)
with bound.if_test((bound.clbits[0], 1)):
    bound.x(1)
pm = generate_preset_pass_manager(optimization_level=2, basis_gates=["cz", "rx", "ry", "rz"])
out = qasm3.dumps(bound)
"""
        ok, err = check_ast_valid(clean_code)
        self.assertTrue(ok, err)
        self.assertEqual(check_legacy_qiskit_0x_symbols(clean_code), [])

    def test_sandbox_isolated_subprocess_pass_fail_deprecation_and_timeout(self) -> None:
        # 1. Clean execution passes
        res_ok = verify_python_snippet_sandbox("x = sum(range(10))\nassert x == 45\n", timeout_s=4.0)
        self.assertTrue(res_ok.passed)
        self.assertTrue(res_ok.executed)
        self.assertEqual(res_ok.exit_code, 0)
        self.assertEqual(res_ok.deprecation_warnings, [])

        # 2. Runtime exception fails
        res_err = verify_python_snippet_sandbox("raise ValueError('boom')\n", timeout_s=4.0)
        self.assertFalse(res_err.passed)
        self.assertIn("ValueError", res_err.error or "")

        # 3. DeprecationWarning fails strictly
        dep_code = "import warnings\nwarnings.warn('qiskit deprecated API used', DeprecationWarning)\n"
        res_dep = verify_python_snippet_sandbox(dep_code, timeout_s=4.0)
        self.assertFalse(res_dep.passed)
        self.assertTrue(len(res_dep.deprecation_warnings) >= 1)

        # 4. SyntaxError rejected before execution
        res_syn = verify_python_snippet_sandbox("def broken(:\n    pass\n", timeout_s=4.0)
        self.assertFalse(res_syn.passed)
        self.assertFalse(res_syn.ast_ok)
        self.assertFalse(res_syn.executed)

        # 5. Legacy 0.x rejected before execution
        res_leg = verify_python_snippet_sandbox("from qiskit import Aer\n", timeout_s=4.0)
        self.assertFalse(res_leg.passed)
        self.assertTrue(len(res_leg.legacy_hits) > 0)
        self.assertFalse(res_leg.executed)

        # 6. Timeout triggers cleanly
        res_to = verify_python_snippet_sandbox("import time\ntime.sleep(5)\n", timeout_s=1.0)
        self.assertFalse(res_to.passed)
        self.assertTrue(res_to.executed)

    def test_sandbox_batch_verifier_caching_and_isolation(self) -> None:
        verifier = SandboxBatchVerifier(timeout_s=4.0, workers=2, batch_size=2, execute_live=True)
        snippets = [
            "a = 2 + 2\nassert a == 4\n",
            "a = 2 + 2\nassert a == 4\n",  # exact duplicate -> cache hit
            "raise RuntimeError('isolated failure')\n",
            "b = [i * i for i in range(5)]\nassert b[-1] == 16\n",
        ]
        results = verifier.verify_many(snippets)
        self.assertEqual([r.passed for r in results], [True, True, False, True])
        self.assertEqual(verifier.stats["cache_hits"], 1)
        self.assertEqual(verifier.stats["live_passed"], 2)
        self.assertEqual(verifier.stats["live_failed"], 1)


class TestTrack5GeneratorsAndEndToEnd(unittest.TestCase):
    def test_all_18_track5b_migration_axes_clean_ast_and_zero_legacy(self) -> None:
        import random

        rng = random.Random(20261215)
        seen_axes = set()
        for axis_id in range(18):
            axis_name, symptom, legacy, critique, modern, broken = _build_migration_case(axis_id, axis_id * 7, rng)
            seen_axes.add(axis_name)
            self.assertTrue(len(symptom) > 10)
            self.assertTrue(len(critique) > 20)
            self.assertTrue(len(broken) >= 1)
            # Legacy snippet MUST contain detectable legacy 0.x/1.x symbols
            self.assertTrue(
                len(check_legacy_qiskit_0x_symbols(legacy)) > 0,
                f"Axis {axis_id} ({axis_name}) legacy snippet missed denylist!",
            )
            # Modern Qiskit 2.6.3 replacement MUST parse cleanly & contain ZERO legacy 0.x symbols
            ok_ast, err = check_ast_valid(modern)
            self.assertTrue(ok_ast, f"Axis {axis_id} ({axis_name}) AST failed: {err}")
            self.assertEqual(
                check_legacy_qiskit_0x_symbols(modern),
                [],
                f"Axis {axis_id} ({axis_name}) modern code leaked legacy symbols!",
            )
        self.assertEqual(len(seen_axes), 18)

    def test_qasm_lite_parser_openqasm3_and_na_graph_analysis(self) -> None:
        qasm2 = """// sample circuit
OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
h q[0];
cx q[0], q[1];
cx q[0], q[2];
cx q[1], q[3];
rz(pi/4) q[3];
t q[2];
"""
        parsed = parse_qasm_lite(qasm2)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.num_qubits, 4)
        self.assertEqual(len(parsed.two_qubit_edges), 3)

        qasm3, nq = render_openqasm3(parsed, header_comment="Converted sample")
        self.assertEqual(nq, 4)
        self.assertIn("OPENQASM 3.0;", qasm3)
        self.assertIn('include "stdgates.inc";', qasm3)
        self.assertIn("qubit[4] q;", qasm3)
        for line in qasm3.splitlines():
            self.assertFalse(line.lstrip().startswith("#"), "QASM must never contain # comments")

        qk_code = render_qiskit2_code_from_parsed(parsed)
        pl_code = render_pennylane_code_from_parsed(parsed)
        self.assertTrue(check_ast_valid(qk_code)[0])
        self.assertEqual(check_legacy_qiskit_0x_symbols(qk_code), [])
        self.assertIsNotNone(pl_code)
        assert pl_code is not None
        self.assertTrue(check_ast_valid(pl_code)[0])

        prof = analyze_interaction_graph_na(4, parsed.two_qubit_edges)
        self.assertEqual(prof["max_qubit_degree"], 2)
        self.assertIn(prof["edge_coloring_cz_layers"], (2, 3))
        self.assertEqual(prof["connected_components"], 1)

    def test_track5_end_to_end_smoke_schema_tier1_and_decontam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2_base = root / "base"
            t1_dir = v2_base / "train_tier1_permissive"
            eval_dir = v2_base / "eval_isolated"
            out_dir = root / "out_t5"

            # Create mock Tier-1 seed shards matching V2 bucketed structure
            ham_qasm = (
                "// HamLib H2\nOPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[4];\n"
                "h q[0]; cx q[0], q[1]; rz(0.5) q[1]; cx q[0], q[1]; h q[0];\n"
                "cx q[1], q[2]; rz(-0.25) q[2]; cx q[1], q[2];\n"
            )
            ham_rec = _make_dummy_record(
                source_id="hamlib",
                source_path="chem/h2.hdf5::ham_jw",
                text=ham_qasm,
                modality="circuit_qasm",
                language="openqasm2",
                license_name="CC-BY-4.0",
                structured={
                    "hamiltonian_key": "ham_jw_h2",
                    "hamiltonian_attrs": {"nqubits": 4, "mapping": "jordan_wigner"},
                    "hamiltonian_meta": {"included_terms": 4, "total_terms": 4, "truncated": False},
                },
                v2_bucket="f1_hamiltonians_variational",
            )
            qaoa_rec = _make_dummy_record(
                source_id="qaoakit",
                source_path="data/qaoa-dataset-version1/n=4_p=2.txt#row=0",
                text='{"n_nodes": 4, "p": 2, "edges": [[0,1],[1,2],[2,3],[3,0]], "gamma": [0.42, 0.71], "beta": [0.35, 0.21], "MaxCut": 4}',
                modality="structured_data",
                language="json",
                license_name="BSD-2-Clause",
                structured={
                    "n_nodes": 4,
                    "p": 2,
                    "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
                    "gamma": [0.42, 0.71],
                    "beta": [0.35, 0.21],
                    "MaxCut": 4,
                },
                v2_bucket="f1_hamiltonians_variational",
            )
            mqt_rec = _make_dummy_record(
                source_id="mqt_bench",
                source_path="qft_indep_4.qasm",
                text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncp(1.570796) q[1], q[0];\nh q[1];\ncx q[1], q[2];\ncx q[2], q[3];\n',
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                v2_bucket="f1_circuits_alg",
            )
            # Holdouts & non-Tier-1 records that MUST be excluded
            qwalk_rec = _make_dummy_record(
                source_id="mqt_bench",
                source_path="qwalk_indep_4.qasm",
                text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\n',
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                v2_bucket="f1_circuits_alg",
            )
            feynman_eval_rec = _make_dummy_record(
                source_id="feynman_circuits",
                source_path="tof_5.qasm",
                text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[5];\nh q[0];\ncx q[0], q[1];\nt q[1];\ncx q[0], q[1];\n',
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                v2_bucket="f1_circuits_alg",
            )
            tier2_rec = _make_dummy_record(
                source_id="mnisq_circuits",
                source_path="mnist_0.qasm",
                text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\n',
                modality="circuit_qasm",
                language="openqasm2",
                license_name="CC-BY-SA-4.0",
                v2_bucket="f1_circuits_routing_qml",
            )
            bloqade_rec = _make_dummy_record(
                source_id="quera_bloqade_kirin",
                source_path="src/bloqade/zoned/scheduler.py",
                text=(
                    '"""Zoned neutral-atom AOD shuttling and Rydberg blockade CZ scheduler."""\n'
                    "class ZonedScheduler:\n"
                    '    """Schedules parallel Rydberg CZ stages across storage and entanglement zones."""\n'
                    "    def schedule_aod_moves(self, pairs, blockade_radius=8.5):\n"
                    "        return [(u, v) for u, v in pairs]\n"
                ),
                modality="code",
                language="python",
                license_name="Apache-2.0 WITH LLVM-exception",
                v2_bucket="f3a_neutral_atom_core",
            )
            pulser_rec = _make_dummy_record(
                source_id="pasqal_pulser",
                source_path="pulser/sequence.py",
                text=(
                    '"""Pasqal Pulser Rydberg pulse sequence with Rabi amplitude Omega and detuning delta."""\n'
                    "class PulseSequenceBuilder:\n"
                    '    """Builds validated Rydberg Register and Pulse waveforms under Device constraints."""\n'
                    "    def add_rydberg_pulse(self, omega_max: float, detuning: float):\n"
                    "        return omega_max, detuning\n"
                ),
                modality="code",
                language="python",
                license_name="Apache-2.0",
                v2_bucket="f3b_neutral_atom_pulse",
            )
            qpanda_rec = _make_dummy_record(
                source_id="originq_qpanda2_qpanda3",
                source_path="pyqpanda/demo_bell.py",
                text=(
                    "# OriginQ QPanda Bell state demo\n"
                    "def build_bell_qprog(qvm):\n"
                    '    """Allocate 2 qubits and apply H + CNOT in QPanda."""\n'
                    "    q = qvm.qAlloc_many(2)\n"
                    "    return q\n"
                ),
                modality="code",
                language="python",
                license_name="Apache-2.0",
                v2_bucket="f2_compilers_sdk_code",
            )

            with AtomicJsonlWriter(t1_dir / "f1_hamiltonians_variational.jsonl.zst") as w:
                w.write(ham_rec)
                w.write(qaoa_rec)
            with AtomicJsonlWriter(t1_dir / "f1_circuits_alg.jsonl.zst") as w:
                w.write(mqt_rec)
                w.write(qwalk_rec)
                w.write(feynman_eval_rec)
                w.write(tier2_rec)
            with AtomicJsonlWriter(t1_dir / "f3a_neutral_atom_core.jsonl.zst") as w:
                w.write(bloqade_rec)
            with AtomicJsonlWriter(t1_dir / "f3b_neutral_atom_pulse.jsonl.zst") as w:
                w.write(pulser_rec)
            with AtomicJsonlWriter(t1_dir / "f2_compilers_sdk_code.jsonl.zst") as w:
                w.write(qpanda_rec)

            # Eval isolated shards + eval_hashes.json holding out Feynman `tof_5`
            eval_rec = _make_dummy_record(
                source_id="quantum_api_drift",
                source_path="problem_001.json",
                text="Unique eval benchmark problem string for quantum api drift contamination testing sentinel token alpha beta gamma delta.",
                modality="qa_benchmark",
                language="en",
                license_name="MIT",
                split_role="eval_only_isolated",
            )
            with AtomicJsonlWriter(eval_dir / "quantum_api_drift.jsonl.zst") as w:
                w.write(eval_rec)

            eval_hashes_path = root / "eval_hashes.json"
            eval_hashes_path.write_text(
                json.dumps({"canonical_hashes": [], "feynman_stems": ["tof_5"]}),
                encoding="utf-8",
            )

            stats = run_track5(
                v2_base=v2_base,
                out_dir=out_dir,
                seed=20261215,
                scale="smoke",
                workers=2,
                qco_eval_hashes=eval_hashes_path,
                skip_live_exec=True,
                include_tier2=False,
            )

            out_shard = out_dir / "track5_crossmodal_migration_zh.jsonl.zst"
            self.assertTrue(out_shard.is_file())
            self.assertTrue((out_dir / "track5_stats.json").is_file())
            self.assertTrue((out_dir / "provenance.json").is_file())

            # Every Tier-1 sub-track 5A..5F produced clean records; 5G is skipped in --tier1-only mode
            for st in ("5A", "5B", "5C", "5D", "5E", "5F"):
                self.assertGreater(stats["by_subtrack"][st]["kept"], 0, f"Subtrack {st} empty")
            self.assertEqual(stats["by_subtrack"]["5G"]["kept"], 0)
            self.assertEqual(stats["python_fence_ast_audit"]["ast_failures_emitted"], 0)

            # Verify pre-seed exclusions worked (via DualAntiLeakageGuard)
            self.assertGreaterEqual(stats["seed_discovery_counts"].get("excluded_holdout_qwalk_seed", 0), 1)
            self.assertGreaterEqual(stats["seed_discovery_counts"].get("excluded_feynman_ood_eval_stem", 0), 1)
            self.assertGreaterEqual(stats["seed_discovery_counts"].get("excluded_non_tier1_license", 0), 1)

            # Verify 100% schema compliance, Tier-1 license, 0 Python AST errors, no qwalk/tof_5 leakage, and CJK presence
            recs = [rec for _, rec in iter_jsonl(out_shard)]
            self.assertEqual(len(recs), stats["totals"]["kept"])
            self.assertGreater(stats["totals"]["cjk_records"], 0)
            for rec in recs:
                errs, _ = validate_record_schema(rec, strict_license=True)
                self.assertEqual(errs, [], f"Schema errors on {rec['id']}: {errs}")
                ok_py, py_errs, _ = validate_all_python_fences_in_record(rec)
                self.assertTrue(ok_py, f"Python AST errors on {rec['id']}: {py_errs}")
                self.assertEqual(classify_license_tier(rec["license"]), "tier1_permissive")
                self.assertNotIn("qwalk", rec["lineage"]["source_path"].lower())
                self.assertNotIn("tof_5", rec["lineage"]["source_path"].lower())
                self.assertFalse(rec["lineage"]["is_llm_synthetic"])
                self.assertTrue(rec["quality_signals"]["verification"]["verified"])

    def test_track5_decontam_blocks_eval_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval_isolated"
            eval_text = (
                "def solve_quantum_drift_benchmark(qc, shots=1024):\n"
                "    # sentinel benchmark function from quantum_api_drift evaluation suite\n"
                "    return qc.num_qubits + shots\n"
            )
            er = _make_dummy_record(
                source_id="quantum_api_drift",
                source_path="drift_42.py",
                text=eval_text,
                modality="code",
                language="python",
                split_role="eval_only_isolated",
            )
            with AtomicJsonlWriter(eval_dir / "quantum_api_drift.jsonl.zst") as w:
                w.write(er)

            guard = Track5DecontamGuard(eval_dirs=[eval_dir])
            leaked_cand = _make_dummy_record(
                source_id="ai4s_v2_track5b_qiskit2_migration",
                source_path="track5b/leaked.md",
                text=f"Migration example:\n```python\n{eval_text}\n```",
                modality="doc_markdown",
                language="en+python",
            )
            ok, reason = guard.check_candidate_record(leaked_cand)
            self.assertFalse(ok)
            self.assertIn("decontam_hit", reason or "")

    def test_regression_p0_eval_hashes_relabel_feynman_and_emitted_qasm3(self) -> None:
        """Regression (#119 #5): real qco_scaling eval_hashes.json (32-char canonical+relabel,
        no feynman_stems key) must block tof_3, relabeled circuits, and emitted 5A QASM3."""
        from pipeline.aug_verifier import (
            canonical_circuit_hash,
            parse_dsl,
            relabel_invariant_hash,
        )

        dsl_eval = "QUBITS 3\nH 0\nCX 0 1\nT 1\nCX 1 2\nTDG 2\n"
        circ_eval = parse_dsl(dsl_eval)
        c_hash = canonical_circuit_hash(circ_eval)
        r_hash = relabel_invariant_hash(circ_eval)

        with tempfile.TemporaryDirectory() as tmp:
            # Real qco_scaling schema: ONLY canonical_hashes & relabel_hashes (no feynman_stems key!)
            eh_path = Path(tmp) / "eval_hashes.json"
            eh_path.write_text(
                json.dumps({"canonical_hashes": [c_hash], "relabel_hashes": [r_hash]}),
                encoding="utf-8",
            )
            guard = Track5DecontamGuard(qco_eval_hashes_path=eh_path)

            # 1. Built-in 47 Feynman OOD stems block tof_3.qasm without needing feynman_stems key
            tof3_rec = _make_dummy_record(
                source_id="feynman_circuits",
                source_path="benchmarks/tof_3.qasm",
                text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[5];\nh q[0];\ncx q[0], q[1];\n',
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
            )
            excl_tof = guard.is_excluded_seed(tof3_rec)
            self.assertIsNotNone(excl_tof)
            self.assertIn("feynman_ood_eval_stem", excl_tof or "")

            # 2. Relabeled circuit (qubits 0,1,2 -> 2,0,1) matches relabel_hashes on seed AND emitted 5A QASM3
            qasm3_relabeled = (
                "OPENQASM 3.0;\n"
                'include "stdgates.inc";\n'
                "qubit[3] q;\n"
                "h q[2];\n"
                "cx q[2], q[0];\n"
                "t q[0];\n"
                "cx q[0], q[1];\n"
                "tdg q[1];\n"
            )
            seed_relabeled = _make_dummy_record(
                source_id="mqt_bench",
                source_path="custom_relabeled.qasm",
                text=qasm3_relabeled,
                modality="circuit_qasm",
                language="openqasm3",
                license_name="MIT",
            )
            excl_rel = guard.is_excluded_seed(seed_relabeled)
            self.assertIsNotNone(excl_rel)
            self.assertIn("relabel_hash", excl_rel or "")

            emitted_5a = _make_dummy_record(
                source_id="ai4s_v2_track5a_crossmodal",
                source_path="track5a/rosetta_001.md",
                text=f"# Cross-Modal Card\n```openqasm3\n{qasm3_relabeled}```\n",
                modality="doc_markdown",
                language="en+python",
                license_name="Apache-2.0",
            )
            ok_5a, reason_5a = guard.check_candidate_record(emitted_5a)
            self.assertFalse(ok_5a)
            self.assertIn("relabel_hash", reason_5a or "")

    def test_regression_p1_qasm3_stdgates_and_controlled_s_math(self) -> None:
        """Regression (#119 #6): render_openqasm3 must emit stdgates.inc-valid QASM3 (U, inv @ sx,
        decomposed rzz/rxx/ryy), Track 5D must label T(a)T(b)CX Tdg(b)CX as Controlled-S (not CT),
        and QASM3 bridge snippet must use ```openqasm3 fence."""
        from pipeline.aug_track5_knowledge import (
            _BILINGUAL_ALGEBRA_REFUTATIONS,
            generate_track5d_candidates,
        )
        from pipeline.aug_verifier import parse_any_circuit as verifier_parse_qasm

        qasm_in = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\n'
            "u3(0.3, 0.4, 0.5) q[0];\n"
            "sxdg q[1];\n"
            "rzz(0.7) q[0], q[1];\n"
            "rxx(0.5) q[1], q[2];\n"
            "ryy(0.6) q[0], q[2];\n"
        )
        parsed = parse_qasm_lite(qasm_in)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        qasm3, _ = render_openqasm3(parsed, header_comment="stdgates test")
        self.assertIn("U(0.3, 0.4, 0.5) q[0];", qasm3)
        self.assertIn("inv @ sx q[1];", qasm3)
        for bad_gate in ("sxdg ", "rzz(", "rxx(", "ryy(", "\nu("):
            self.assertNotIn(bad_gate, qasm3)
        # Must parse cleanly under strict aug_verifier QASM3 parser AND match V-L2 exact unitary (<1e-8)
        gc = verifier_parse_qasm(qasm3)
        self.assertEqual(gc.n_qubits, 3)
        from pipeline.aug_verifier import verify_circuit_equiv
        eq_res = verify_circuit_equiv(qasm_in, qasm3, mode="auto")
        self.assertTrue(eq_res.equivalent, f"ryy/rxx/rzz/sxdg QASM3 V-L2 mismatch: {eq_res}")
        self.assertIn("rx(pi/2)", qasm3)
        self.assertIn("rx(-pi/2)", qasm3)

        # Verify Controlled-S math correction across ontology and refutation cards
        cs_entries = [e for e in BILINGUAL_QUANTUM_ONTOLOGY if "T(a) T(b) CX(a,b)" in e[3]]
        self.assertEqual(len(cs_entries), 1)
        self.assertIn("Controlled-S", cs_entries[0][0])
        self.assertIn("受控 S 门", cs_entries[0][1])

        ref_cs = [r for r in _BILINGUAL_ALGEBRA_REFUTATIONS if "ZZ Phase Gadget" in r[0]]
        self.assertEqual(len(ref_cs), 1)
        self.assertIn("Controlled-S", ref_cs[0][3])
        self.assertIn("受控 S 门", ref_cs[0][4])

        # Verify Track 5D dynamic if_test bridge uses ```openqasm3 fence, not ```python
        cands_5d = generate_track5d_candidates({}, scale="smoke", seed=20261215)
        bridge_texts = [c.text for c in cands_5d if c.structured.get("card_type") == "bilingual_sdk_bridge"]
        dyn_bridges = [t for t in bridge_texts if "OpenQASM 3.0 dynamic branching equivalent" in t]
        self.assertEqual(len(dyn_bridges), 1)
        self.assertIn("```openqasm3\n// OpenQASM 3.0 dynamic branching equivalent:", dyn_bridges[0])

    def test_ast_boundary_extraction_and_fail_closed_python_fence_validator(self) -> None:
        # 1. Reproduces real Bloqade/Kirin multi-line parenthesized expression + decorators + large class
        long_na_src = (
            '"""Bloqade zoned neutral-atom scheduler module."""\n'
            "import typing\n"
            "from dataclasses import dataclass\n\n"
            "_SchedulableStmt = (\n"
            "    'R'\n"
            "    | 'Rz'\n"
            "    | 'StarRz'\n"
            "    | 'CZ'\n"
            "    | 'Initialize'\n"
            "    | 'EndMeasure'\n"
            ")\n\n"
            "@typing.overload\n"
            "def range_span(start: int, stop: int) -> list[int]: ...\n\n"
            "@typing.overload\n"
            "def range_span(start: int, stop: int, step: int) -> list[int]: ...\n\n"
            "def range_span(start: int, stop: int, step: int = 1) -> list[int]:\n"
            "    return list(range(start, stop, step))\n\n"
            "@dataclass\n"
            "class LargeZonedRouter:\n"
            '    """Schedules non-crossing AOD moves across entanglement zones."""\n'
            "    blockade_radius: float = 8.5\n\n"
            "    def compute_layers(self, edges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:\n"
            "        used: set[int] = set()\n"
            "        layer: list[tuple[int, int]] = []\n"
            "        for u, v in edges:\n"
            "            if u not in used and v not in used:\n"
            "                layer.append((u, v))\n"
            "                used.update((u, v))\n"
            "        return [layer]\n\n"
            + "".join(
                f"    def helper_step_{k}(self, x: int) -> int:\n        return x + {k}\n\n"
                for k in range(30)
            )
            + "def doc_with_fence() -> int:\n"
            '    """Example:\n    ```python\n    doc_with_fence(\n    ```\n    """\n'
            "    return 1\n"
        )
        excerpt = extract_ast_complete_python_excerpt(long_na_src, max_lines=36, max_chars=1200)
        self.assertIsNotNone(excerpt)
        assert excerpt is not None
        ok_ast, err_ast = check_ast_valid(excerpt)
        self.assertTrue(ok_ast, f"AST-boundary excerpt failed ast.parse: {err_ast}\n{excerpt}")
        self.assertNotIn("```", excerpt)

        # 2. Non-Python files (AGENTS.md / config.json / metrics.csv tagged language="python+en") must NEVER emit ```python
        self.assertEqual(_infer_code_fence_language("bloqade/AGENTS.md", "doc_markdown", "python+en", "# Docs"), "markdown")
        self.assertEqual(_infer_code_fence_language("ZAC/arch.json", "structured_data", "python+en", '{"a": 1}'), "json")
        self.assertEqual(_infer_code_fence_language("bloqade/latest.csv", "structured_data", "python+en", "a,b\n1,2"), "csv")
        self.assertEqual(_infer_code_fence_language("src/router.py", "code", "python+en", "x = 1"), "python")

        md_with_broken_py = (
            "# README\n\n"
            "```python\n"
            "def broken_pseudo(:\n"
            "    ...\n"
            "```\n\n"
            "```python\n"
            "def unclosed_tail(x):\n"
        )
        safe_md, safe_fence = _make_safe_non_python_excerpt(md_with_broken_py, "markdown", max_lines=20)
        rendered_md = f"{safe_fence}markdown\n{safe_md}\n{safe_fence}"
        blocks_md, unclosed_md = extract_fenced_python_blocks(rendered_md)
        self.assertEqual(unclosed_md, 0)
        for blk in blocks_md:
            self.assertTrue(check_ast_valid(blk)[0], f"Broken inner python survived: {blk}")

        # 3. Fail-closed validator catches broken Python in text, prompt, response, AND structured.messages
        guard = Track5DecontamGuard(allow_tier2=True)
        for bad_label, rec in (
            (
                "text_truncated",
                _make_dummy_record(
                    source_id="ai4s_v2_track5c_neutral_atom_hw",
                    source_path="t5c/bad1.md",
                    text="# Card\n```python\ndef cut_mid_block(a, b:\n```",
                ),
            ),
            (
                "messages_truncated",
                _make_dummy_record(
                    source_id="ai4s_v2_track5e_neutral_atom_compile",
                    source_path="t5e/bad2.md",
                    text="Clean outer prose without python blocks.",
                    split_role="train_sft",
                    modality="qa_benchmark",
                    structured={
                        "messages": [
                            {"role": "user", "content": "Analyze:\n```python\n_X = (\n    1 + 2\n```"},
                            {"role": "assistant", "content": "Answer"},
                        ]
                    },
                ),
            ),
            (
                "prompt_unclosed",
                _make_dummy_record(
                    source_id="ai4s_v2_track5e_neutral_atom_compile",
                    source_path="t5e/bad3.md",
                    text="Clean outer prose.",
                    structured={"prompt": "```python\ndef f():\n    return 1"},
                ),
            ),
        ):
            ok_v, errs_v, _ = validate_all_python_fences_in_record(rec)
            self.assertFalse(ok_v, f"Expected AST failure for {bad_label}")
            self.assertTrue(len(errs_v) >= 1)
            ok_g, reason_g = guard.check_candidate_record(rec)
            self.assertFalse(ok_g, f"Guard must fail-closed on {bad_label}")
            self.assertIn("python_ast_error", reason_g or "")

    def test_track5d_domain_coherent_bilingual_clusters_zero_cross_domain_pairs(self) -> None:
        long_qpanda_py = (
            '"""OriginQ QPanda Bell and GHZ helper module."""\n'
            "def build_ghz_prog(n: int) -> list[tuple[str, int]]:\n"
            "    ops = [('H', 0)]\n"
            "    for i in range(n - 1):\n"
            "        ops.append(('CNOT', i + 1))\n"
            "    return ops\n\n"
            + "".join(
                f"def extra_helper_{k}(x: int) -> int:\n    return (x + {k}) * 2\n\n"
                for k in range(25)
            )
        )
        dom_py = _make_dummy_record(
            source_id="originq_qpanda2_qpanda3",
            source_path="pyqpanda/ghz_demo.py",
            text=long_qpanda_py,
            modality="code",
            language="python",
        )
        dom_cpp = _make_dummy_record(
            source_id="originq_qpanda2_qpanda3",
            source_path="Core/QuantumCircuit/QGate.cpp",
            text="namespace QPanda {\nint apply_cz(int q0, int q1) { return q0 ^ q1; }\n}\n" * 6,
            modality="code",
            language="cpp",
        )
        cands = generate_track5d_candidates({"domestic_sdks": [dom_py, dom_cpp]}, scale="full", seed=20261215)
        bridges = [c for c in cands if c.structured.get("card_type") == "bilingual_entity_bridge"]
        standalone = [
            c
            for c in cands
            if c.structured.get("card_type")
            in ("bilingual_concept_card", "bilingual_concept_qa", "bilingual_concept_deep_dive")
        ]
        self.assertGreater(len(bridges), 200)
        self.assertGreaterEqual(len(standalone), len(BILINGUAL_QUANTUM_ONTOLOGY) * 3)

        clusters_seen = set()
        for c in bridges:
            ea = c.structured["entity_a"]
            eb = c.structured["entity_b"]
            cl = c.structured["topic_cluster"]
            self.assertIn(cl, BILINGUAL_TOPIC_CLUSTERS)
            self.assertEqual(ea["cluster"], cl)
            self.assertEqual(eb["cluster"], cl)
            self.assertEqual(get_bilingual_topic_cluster(ea["category"]), cl)
            self.assertEqual(get_bilingual_topic_cluster(eb["category"]), cl)
            # Specifically assert the historical forced cross-domain bug NEVER occurs
            pair_terms = {ea["en"], eb["en"]}
            self.assertFalse(
                "Pauli involution" in pair_terms and "Acousto-Optic Deflector (AOD) atom shuttling" in pair_terms
            )
            clusters_seen.add(cl)
        self.assertEqual(clusters_seen, set(BILINGUAL_TOPIC_CLUSTERS.keys()))

        # Assert 0 AST errors across all 5D cards (including domestic SDK excerpts)
        for c in cands:
            rec_mock = {"text": c.text, "structured": c.structured}
            ok_py, py_errs, _ = validate_all_python_fences_in_record(rec_mock)
            self.assertTrue(ok_py, f"5D Python AST error on {c.lineage['source_path']}: {py_errs}")

    def test_track5_pure_research_include_tier2_5e_5f_5g_and_anti_leakage(self) -> None:
        from pipeline.aug_verifier import verify_circuit_equiv
        from pipeline.v2_export_posttrain import _extract_messages

        # Verify CLI default is pure-research (--include-tier2 True), toggleable via --tier1-only
        parser = build_arg_parser()
        args_default = parser.parse_args(["--v2-base", "/tmp/b", "--out-dir", "/tmp/o"])
        self.assertTrue(args_default.include_tier2)
        args_t2 = parser.parse_args(["--v2-base", "/tmp/b", "--out-dir", "/tmp/o", "--include-tier2"])
        self.assertTrue(args_t2.include_tier2)
        args_t1 = parser.parse_args(["--v2-base", "/tmp/b", "--out-dir", "/tmp/o", "--tier1-only"])
        self.assertFalse(args_t1.include_tier2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2_base = root / "base"
            t1_dir = v2_base / "train_tier1_permissive"
            t2_dir = v2_base / "train_tier2_research"
            eval_dir = v2_base / "eval_isolated"
            out_dir = root / "out_t5_research"

            # Tier-1 seeds: HamLib, QAOAKit, MQT, QUEKO (with redundant CX-CX!), BAQIS ZAP, Bloqade, DasAtom, ZAC timing log, Pulser, QPanda
            ham_rec = _make_dummy_record(
                source_id="hamlib",
                source_path="chem/h2.hdf5::ham_jw",
                text=(
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\n'
                    "h q[0]; cx q[0], q[1]; rz(0.5) q[1]; cx q[0], q[1]; h q[0];\n"
                    "cx q[1], q[2]; rz(-0.25) q[2]; cx q[1], q[2];\n"
                ),
                modality="circuit_qasm",
                language="openqasm2",
                license_name="CC-BY-4.0",
                structured={"hamiltonian_key": "ham_jw_h2"},
                v2_bucket="f1_hamiltonians_variational",
            )
            qaoa_rec = _make_dummy_record(
                source_id="qaoakit",
                source_path="qaoa/n4_p1.json",
                text='{"n_nodes": 4, "p": 1, "edges": [[0,1],[1,2],[2,3],[3,0]], "gamma": [0.42], "beta": [0.35]}',
                modality="structured_data",
                language="json",
                license_name="BSD-2-Clause",
                structured={"n_nodes": 4, "p": 1, "edges": [[0, 1], [1, 2], [2, 3], [3, 0]], "gamma": [0.42], "beta": [0.35]},
                v2_bucket="f1_hamiltonians_variational",
            )
            queko_rec = _make_dummy_record(
                source_id="queko_benchmark",
                source_path="QUEKO-benchmark/BIGD/16QBT_10CYC_0.qasm",
                text=(
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[16];\n'
                    "cx q[0], q[1];\ncx q[0], q[1];\ncx q[0], q[1];\n"
                    "cx q[2], q[3];\ncx q[2], q[3];\ncx q[1], q[2];\ncx q[3], q[4];\n"
                ),
                modality="circuit_qasm",
                language="openqasm2",
                license_name="BSD-3-Clause",
                structured={"queko_meta": {"suite": "BIGD", "known_opt_depth": 10}},
                v2_bucket="f1_circuits_routing_qml",
            )
            baqis_qasm_rec = _make_dummy_record(
                source_id="baqis_zap",
                source_path="neutral-atom-compilation/benchmark/qft_n4.qasm",
                text=(
                    'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\n'
                    "h q[0];\ncp(pi/2) q[0], q[1];\nh q[1];\ncp(pi/4) q[0], q[2];\n"
                    "cp(pi/2) q[1], q[2];\nh q[2];\nswap q[0], q[3];\n"
                ),
                modality="circuit_qasm",
                language="openqasm3",
                license_name="MIT",
                v2_bucket="f1_circuits_alg",
            )
            bloqade_py = _make_dummy_record(
                source_id="quera_bloqade_kirin",
                source_path="src/bloqade/zoned/aod_pass.py",
                text=(
                    '"""Bloqade Kirin zoned neutral-atom AOD shuttling pass."""\n'
                    "from dataclasses import dataclass\n\n"
                    "@dataclass\n"
                    "class ZonedAodPass:\n"
                    '    """Plans non-crossing AOD trajectories for parallel Rydberg CZ stages."""\n'
                    "    blockade_radius_um: float = 8.5\n\n"
                    "    def schedule(self, pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "        return sorted(pairs)\n"
                ),
                modality="code",
                language="python",
                license_name="Apache-2.0 WITH LLVM-exception",
                v2_bucket="f3a_neutral_atom_core",
            )
            bloqade_md = _make_dummy_record(
                source_id="quera_bloqade_kirin",
                source_path="bloqade/AGENTS.md",
                text="# Bloqade Repository Guide\n\nNeutral-atom Rydberg blockade & AOD shuttling notes.\n" * 6,
                modality="doc_markdown",
                language="python+en",
                license_name="Apache-2.0 WITH LLVM-exception",
                v2_bucket="f3a_neutral_atom_core",
            )
            dasatom_py = _make_dummy_record(
                source_id="dasatom",
                source_path="DasAtom/DasAtom.py",
                text=(
                    '"""DasAtom dynamic AOD shuttling router."""\n'
                    "def partition_cz_layers(edges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:\n"
                    '    """Partition 2Q CZ interaction edges into parallel Rydberg stages."""\n'
                    "    return [edges]\n"
                ),
                modality="code",
                language="python",
                license_name="BSD-3-Clause",
                v2_bucket="f3a_neutral_atom_core",
            )
            zac_timing_log = _make_dummy_record(
                source_id="ucla_vast_zac",
                source_path="ZAC/results/bv_time.json",
                text="scheduling: 4.17e-5\ninitial placement: 17.47\nrouting: 0.06\ntotal: 17.53\n",
                modality="structured_data",
                language="python+en",
                license_name="BSD-3-Clause",
                v2_bucket="f3b_neutral_atom_pulse",
            )
            qpanda_py = _make_dummy_record(
                source_id="originq_qpanda2_qpanda3",
                source_path="pyqpanda/demo.py",
                text=(
                    "def make_entangler(n: int) -> list[tuple[int, int]]:\n"
                    '    """Construct linear CNOT chain indices for QPanda QCircuit."""\n'
                    "    return [(i, i + 1) for i in range(n - 1)]\n"
                ),
                modality="code",
                language="python",
                license_name="Apache-2.0",
                v2_bucket="f2_compilers_sdk_code",
            )

            # Tier-2 seeds: QCSE (1 clean + 1 broken python + 1 eval-contaminated), arXiv (with figure* + theorem/proof), MNISQ, PennyLane dataset
            qcse_clean = _make_dummy_record(
                source_id="quantum_computing_stackexchange",
                source_path="qa_pairs.jsonl#q=1001",
                text="# Question: Why does CZ commute with Rz?\n## Answer\nDiagonal matrices commute.",
                modality="doc_markdown",
                language="en",
                license_name="CC-BY-SA-4.0",
                structured={
                    "question_id": "qcse_1001",
                    "title": "Why do diagonal Rz and CZ gates commute in neutral-atom compilation?",
                    "question": (
                        "In neutral-atom quantum compilation targeting native `{CZ, Rx, Ry, Rz}`, why can "
                        "single-qubit `Rz(theta)` phase shifts be commuted freely across symmetric `CZ` gates "
                        "without changing the circuit unitary?"
                    ),
                    "answer": (
                        "Both $R_z(\\theta) = \\text{diag}(e^{-i\\theta/2}, e^{i\\theta/2})$ and "
                        "$\\text{CZ} = \\text{diag}(1, 1, 1, -1)$ are diagonal in the computational basis "
                        "$\\{|00\\rangle, |01\\rangle, |10\\rangle, |11\\rangle\\}$. Since diagonal matrices always "
                        "commute ($AB = BA$), any tensor product $R_z(\\theta_0) \\otimes R_z(\\theta_1)$ commutes "
                        "exactly with $\\text{CZ}_{0,1}$, allowing compilers to push local Z rotations past Rydberg "
                        "CZ layers and merge adjacent phases."
                    ),
                    "question_score": 8,
                    "answer_score": 14,
                    "is_accepted": True,
                    "tags": ["quantum-gates", "compilation", "cz"],
                },
                v2_bucket="f5_docs_papers_formal",
            )
            qcse_bad_py = _make_dummy_record(
                source_id="quantum_computing_stackexchange",
                source_path="qa_pairs.jsonl#q=1002",
                text="# Question: Broken code\n## Answer\nBroken snippet",
                modality="doc_markdown",
                language="en",
                license_name="CC-BY-SA-4.0",
                structured={
                    "question_id": "qcse_1002",
                    "title": "Broken python example",
                    "question": "Why does my Qiskit script fail when running on a simulator backend with Aer.get_backend? " * 2,
                    "answer": (
                        "Try running this snippet with legacy Aer simulator and execute API:\n"
                        "```python\n"
                        "def broken_fn(x:\n"
                        "    return x\n"
                        "```\n" + "Extra text for length threshold. " * 10
                    ),
                    "question_score": 5,
                    "answer_score": 9,
                    "is_accepted": True,
                    "tags": ["qiskit"],
                },
                v2_bucket="f5_docs_papers_formal",
            )
            eval_sentinel = (
                "Sentinel evaluation benchmark problem verifying quantum api drift leakage prevention "
                "across tier two stackexchange questions zeta eta theta iota kappa lambda mu nu."
            )
            qcse_leaked = _make_dummy_record(
                source_id="quantum_computing_stackexchange",
                source_path="qa_pairs.jsonl#q=1003",
                text=eval_sentinel,
                modality="doc_markdown",
                language="en",
                license_name="CC-BY-SA-4.0",
                structured={
                    "question_id": "qcse_1003",
                    "title": "Leaked eval question",
                    "question": eval_sentinel,
                    "answer": "Detailed mathematical derivation referencing $H = \\sum Z_i$ and unitary equivalence. " * 6,
                    "question_score": 10,
                    "answer_score": 20,
                    "is_accepted": True,
                    "tags": ["quantum-computing"],
                },
                v2_bucket="f5_docs_papers_formal",
            )
            arxiv_noisy = _make_dummy_record(
                source_id="arxiv_quant_ph_compilation_papers",
                source_path="tex/2501.99999/main.tex",
                text=(
                    "\\documentclass{article}\n"
                    "\\title{Optimal Phase-Polynomial Compilation for Neutral-Atom Arrays}\n"
                    "\\begin{document}\n"
                    "\\begin{abstract}\n"
                    "We establish tight bounds on T-count and parallel Rydberg CZ stages for phase-polynomial circuits.\n"
                    "\\end{abstract}\n"
                    "\\begin{figure*}[t]\n"
                    "\\centering\n"
                    "\\includegraphics[width=0.9\\linewidth]{fig_layout.pdf}\n"
                    "\\caption{Optical tweezer array diagram.}\n"
                    "\\label{fig:layout}\n"
                    "\\end{figure*}\n"
                    "\\section{Main Theorem}\n"
                    "\\begin{theorem}\n"
                    "Every $n$-qubit CNOT-dihedral phase polynomial $f(x) = \\sum_j c_j (a_j \\cdot x \\bmod 2)$ admits "
                    "a native $\\{\\mathrm{CZ}, R_x, R_y, R_z\\}$ circuit with at most $\\Delta(G) + 1$ parallel Rydberg stages.\n"
                    "\\end{theorem}\n"
                    "\\begin{proof}\n"
                    "Convert each CNOT gate via $\\mathrm{CX}_{c,t} = (I \\otimes R_y(\\pi/2))\\mathrm{CZ}_{c,t}(I \\otimes R_y(-\\pi/2))$ "
                    "and apply Vizing's edge-coloring theorem to the 2-qubit interaction graph $G=(V,E)$:\n"
                    "\\begin{equation}\n"
                    "\\chi'(G) \\le \\Delta(G) + 1.\n"
                    "\\end{equation}\n"
                    "Each color class is a matching executable within a single global Rydberg pulse.\n"
                    "\\end{proof}\n"
                    "\\end{document}\n"
                ),
                modality="paper_latex",
                language="latex",
                license_name="arXiv-nonexclusive-distrib-1.0",
                v2_bucket="arxiv_quant_ph_research",
            )
            mnisq_rec = _make_dummy_record(
                source_id="mnisq_circuits",
                source_path="base_test_Fashion-MNIST_f90.jsonl#row=0",
                text=(
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[10];\n'
                    "x q[0];\nx q[6];\nu(1.485,-1.570796,-3.141593) q[2];\n"
                    "u(2.411,1.585,-1.559) q[6];\ncx q[2], q[6];\n"
                    "u(0.75,0.2,-0.3) q[2];\ncx q[2], q[0];\n"
                ),
                modality="circuit_qasm",
                language="openqasm2",
                license_name="CC-BY-SA-4.0",
                structured={"mnisq_meta": {"dataset": "Fashion-MNIST", "fidelity": 0.9}},
                v2_bucket="f1_circuits_routing_qml",
            )
            pl_ds_rec = _make_dummy_record(
                source_id="pennylane_datasets",
                source_path="qchem_molecules.jsonl#row=0",
                text="id: pennylane_qchem_H2_STO3G\nmolname: H2\nbasis: STO-3G",
                modality="structured_data",
                language="hdf5+openqasm2+python",
                license_name="CC-BY-SA-4.0",
                structured={
                    "id": "pennylane_qchem_H2_STO3G_bl0.74",
                    "molname": "H2",
                    "basis": "STO-3G",
                    "bondlength": 0.74,
                    "num_qubits": 4,
                    "fci_energy": -1.13727,
                    "vqe_energy": -1.13726,
                    "hf_state": [1, 1, 0, 0],
                    "hamiltonian": {
                        "num_qubits": 4,
                        "terms": [
                            {"coeff": -0.0988, "pauli": "I()"},
                            {"coeff": 0.1712, "pauli": "Z(0)"},
                            {"coeff": -0.2228, "pauli": "Z(2)"},
                            {"coeff": 0.1686, "pauli": "Z(0) @ Z(1)"},
                        ],
                    },
                },
                v2_bucket="f1_hamiltonians_variational",
            )

            with AtomicJsonlWriter(t1_dir / "f1_hamiltonians_variational.jsonl.zst") as w:
                w.write(ham_rec)
                w.write(qaoa_rec)
            with AtomicJsonlWriter(t1_dir / "f1_circuits_routing_qml.jsonl.zst") as w:
                w.write(queko_rec)
            with AtomicJsonlWriter(t1_dir / "f1_circuits_alg.jsonl.zst") as w:
                w.write(baqis_qasm_rec)
            with AtomicJsonlWriter(t1_dir / "f3a_neutral_atom_core.jsonl.zst") as w:
                w.write(bloqade_py)
                w.write(bloqade_md)
                w.write(dasatom_py)
            with AtomicJsonlWriter(t1_dir / "f3b_neutral_atom_pulse.jsonl.zst") as w:
                w.write(zac_timing_log)
            with AtomicJsonlWriter(t1_dir / "f2_compilers_sdk_code.jsonl.zst") as w:
                w.write(qpanda_py)

            with AtomicJsonlWriter(t2_dir / "f5_docs_papers_formal.jsonl.zst") as w:
                w.write(qcse_clean)
                w.write(qcse_bad_py)
                w.write(qcse_leaked)
            with AtomicJsonlWriter(t2_dir / "arxiv_quant_ph_research.jsonl.zst") as w:
                w.write(arxiv_noisy)
            with AtomicJsonlWriter(t2_dir / "f1_circuits_routing_qml.jsonl.zst") as w:
                w.write(mnisq_rec)
            with AtomicJsonlWriter(t2_dir / "f1_hamiltonians_variational.jsonl.zst") as w:
                w.write(pl_ds_rec)

            # Eval isolated shard containing the leaked QCSE sentinel
            with AtomicJsonlWriter(eval_dir / "quantum_api_drift.jsonl.zst") as w:
                w.write(
                    _make_dummy_record(
                        source_id="quantum_api_drift",
                        source_path="eval_sentinel.md",
                        text=eval_sentinel,
                        modality="qa_benchmark",
                        split_role="eval_only_isolated",
                    )
                )

            stats = run_track5(
                v2_base=v2_base,
                out_dir=out_dir,
                seed=20261215,
                scale="smoke",
                workers=2,
                skip_live_exec=True,
                include_tier2=True,
            )

            # All 7 sub-tracks populated in Pure-Research mode
            for st in ("5A", "5B", "5C", "5D", "5E", "5F", "5G"):
                self.assertGreater(stats["by_subtrack"][st]["kept"], 0, f"Subtrack {st} empty: {stats['by_subtrack']}")
            self.assertEqual(stats["python_fence_ast_audit"]["ast_failures_emitted"], 0)
            self.assertGreaterEqual(stats["seed_discovery_counts"].get("excluded_zac_timing_log", 0), 1)
            self.assertGreaterEqual(stats["seed_discovery_counts"].get("excluded_eval_isolated_seed_contam", 0), 1)

            recs = [rec for _, rec in iter_jsonl(out_dir / "track5_crossmodal_migration_zh.jsonl.zst")]
            self.assertEqual(len(recs), stats["totals"]["kept"])

            seen_5e_cz = 0
            seen_5f_families = set()
            seen_5g_cards = set()
            for rec in recs:
                errs, _ = validate_record_schema(rec, strict_license=True)
                self.assertEqual(errs, [], f"Schema error on {rec['id']}: {errs}")
                # 0 Python AST errors across ALL fields (`text`, `prompt`, `response`, `messages`)
                ok_py, py_errs, _ = validate_all_python_fences_in_record(rec)
                self.assertTrue(ok_py, f"Python AST error on {rec['id']}: {py_errs}")
                # 0 malformed SFT records under Stage 4 SFT exporter!
                if rec["split_role"] == "train_sft":
                    pair = _extract_messages(rec)
                    self.assertIsNotNone(pair, f"Malformed SFT record for Stage 4 exporter: {rec['id']}")
                # 0 eval sentinel leakage!
                self.assertNotIn("zeta eta theta iota kappa lambda", rec["text"].lower())

                st_obj = rec.get("structured") or {}
                ctype = st_obj.get("card_type")
                ver = (rec.get("quality_signals") or {}).get("verification") or {}

                if ctype == "bilingual_entity_bridge":
                    self.assertEqual(st_obj["entity_a"]["cluster"], st_obj["entity_b"]["cluster"])
                    self.assertEqual(st_obj["entity_a"]["cluster"], st_obj["topic_cluster"])

                if ctype == "na_verified_cz_decomposition_schedule":
                    seen_5e_cz += 1
                    self.assertIn(ver.get("oracle_tier"), ("V-L1", "V-L2", "V-L3"))
                    q_in = st_obj["qasm3_in"]
                    q_na = st_obj["na_cz_qasm3"]
                    self.assertNotIn("\ncx ", q_na)
                    eq = verify_circuit_equiv(q_in, q_na, mode="auto")
                    self.assertTrue(eq.equivalent, f"5E NA-CZ mismatch on {rec['id']}: {eq}")

                if ctype == "circuit_structural_equiv_reasoning":
                    seen_5f_families.add(st_obj["seed_family"])
                    self.assertIn(ver.get("oracle_tier"), ("V-L1", "V-L2", "V-L3"))
                    eq = verify_circuit_equiv(st_obj["qasm3_in"], st_obj["qasm3_out"], mode="auto")
                    self.assertTrue(eq.equivalent, f"5F transform mismatch on {rec['id']}: {eq}")
                    if st_obj["seed_family"] == "queko_benchmark":
                        # QUEKO had redundant CX-CX pairs -> must strictly reduce 2Q count!
                        self.assertLess(st_obj["cost_delta"]["delta_2q"], 0)

                if ctype in ("qcse_scientific_qa", "arxiv_paper_derivation", "pennylane_qchem_hamiltonian"):
                    seen_5g_cards.add(ctype)
                    if ctype == "arxiv_paper_derivation":
                        self.assertNotIn("\\begin{figure", rec["text"])
                        self.assertNotIn("\\includegraphics", rec["text"])
                        self.assertIn("\\begin{equation}", rec["text"])
                        self.assertIn("\\begin{theorem}", rec["text"])
                    if ctype == "qcse_scientific_qa":
                        # Broken-python QCSE qcse_1002 must have been dropped!
                        self.assertNotEqual(st_obj.get("question_id"), "qcse_1002")
                        self.assertNotEqual(st_obj.get("question_id"), "qcse_1003")
                    if ctype == "pennylane_qchem_hamiltonian":
                        self.assertEqual(ver.get("oracle_tier"), "V-Code")

            self.assertGreater(seen_5e_cz, 0)
            self.assertTrue({"hamlib", "queko_benchmark", "baqis_zap", "mnisq_circuits"}.issubset(seen_5f_families))
            self.assertEqual(seen_5g_cards, {"qcse_scientific_qa", "arxiv_paper_derivation", "pennylane_qchem_hamiltonian"})


class TestTrack6ProseGroundingAndPipeline(unittest.TestCase):
    def test_track6_hard_safety_rule_rejects_qasm_circuits_and_tier2(self) -> None:
        # 1. Must REJECT raw QASM circuit
        qasm_rec = _make_dummy_record(
            source_id="mqt_bench",
            source_path="qft_4.qasm",
            text='OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\nh q[0];\ncz q[0], q[1];\n' * 10,
            modality="circuit_qasm",
            language="openqasm3",
        )
        ok, reason = is_eligible_track6_seed(qasm_rec)
        self.assertFalse(ok)
        self.assertIn("disallowed_modality", reason or "")

        # 2. Must REJECT raw QASM disguised as doc_markdown
        disguised_qasm = _make_dummy_record(
            source_id="openqasm3_and_qir_spec",
            source_path="examples/raw_dump.md",
            text="OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[4] q;\n" + "cx q[0], q[1];\nh q[0];\n" * 25,
            modality="doc_markdown",
            language="en",
        )
        ok, _ = is_eligible_track6_seed(disguised_qasm)
        self.assertFalse(ok)

        # 2b. Must REJECT compact Clifford+T gate list disguised as doc_markdown
        disguised_dsl = _make_dummy_record(
            source_id="openqasm3_and_qir_spec",
            source_path="examples/clifford_t_dump.md",
            text="H q0\nCX q0 q1\nT q1\nTDG q0\nS q1\nCZ q0 q2\n" * 12,
            modality="doc_markdown",
            language="en",
        )
        self.assertFalse(is_eligible_track6_seed(disguised_dsl)[0])

        # 3. Must REJECT non-CC-BY-4.0 arXiv papers
        arxiv_nonexc = _make_dummy_record(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2501.00001/main.tex",
            text="ZX-calculus spider fusion reduces T-count in Clifford+T circuits. " * 20,
            modality="paper_latex",
            language="latex",
            license_name="arXiv-nonexclusive-distrib-1.0",
        )
        ok, _ = is_eligible_track6_seed(arxiv_nonexc)
        self.assertFalse(ok)

        # 4. Must REJECT old Qiskit 2.3 versioned docs & LaTeX preamble files
        old_qiskit = _make_dummy_record(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/api/qiskit/2.3/transpiler.mdx",
            text="The Qiskit transpiler pass manager optimizes CZ gate depth. " * 20,
            modality="doc_markdown",
            language="en",
        )
        self.assertFalse(is_eligible_track6_seed(old_qiskit)[0])

        preamble_tex = _make_dummy_record(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2501.00002/preamble.tex",
            text="\\newcommand{\\ket}[1]{|#1\\rangle} ZX-calculus paper preamble. " * 15,
            modality="paper_latex",
            language="latex",
            license_name="CC-BY-4.0",
        )
        self.assertFalse(is_eligible_track6_seed(preamble_tex)[0])

        # 5. Must ACCEPT clean Tier-1 CC-BY-4.0 arXiv prose & Bloqade docs
        clean_arxiv = _make_dummy_record(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2501.00003/section_zx.tex",
            text=(
                "In ZX-calculus optimization, spider fusion merges adjacent green Z-spiders and red X-spiders "
                "to minimize non-Clifford T-count and T-depth prior to circuit extraction via gFlow. "
                "When compiling for neutral-atom arrays, converting CNOT gates into native CZ gates enables "
                "parallel Rydberg blockade execution without SWAP routing overhead. "
            ) * 3,
            modality="paper_latex",
            language="latex",
            license_name="CC-BY-4.0",
        )
        ok, reason = is_eligible_track6_seed(clean_arxiv)
        self.assertTrue(ok, reason)

    def test_track6_entigraph_cross_document_pairing(self) -> None:
        chunk_a = ProseChunk(
            chunk_id="c_a",
            seed_record_id="doc_a",
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="zx_tcount.tex",
            source_url="local",
            commit=None,
            license_name="CC-BY-4.0",
            modality="paper_latex",
            text=(
                "ZX-calculus spider fusion and phase teleportation significantly reduce T-count in "
                "Clifford+T circuits while preserving unitary equivalence. Circuit extraction converts "
                "graph-like diagrams back into CZ gate and Hadamard sequences."
            ),
            est_tokens=220,
            entities=["ZX-calculus", "spider fusion", "T-count", "Clifford+T", "CZ gate", "circuit extraction"],
        )
        chunk_b = ProseChunk(
            chunk_id="c_b",
            seed_record_id="doc_b",
            source_id="openqasm3_and_qir_spec",
            source_path="spec/gates.rst",
            source_url="local",
            commit=None,
            license_name="Apache-2.0",
            modality="doc_markdown",
            text=(
                "OpenQASM 3.0 standard gates in stdgates.inc include native CZ gate operations and "
                "Clifford+T primitives. Compilers targeting neutral-atom hardware track T-count and "
                "emit canonical OpenQASM 3.0 output."
            ),
            est_tokens=210,
            entities=["OpenQASM 3.0", "CZ gate", "Clifford+T", "T-count", "neutral atom"],
        )
        chunk_c = ProseChunk(
            chunk_id="c_c",
            seed_record_id="doc_c",
            source_id="quera_bloqade_kirin",
            source_path="docs/zoned_arch.md",
            source_url="local",
            commit=None,
            license_name="Apache-2.0",
            modality="doc_markdown",
            text=(
                "Neutral-atom processors use Rydberg blockade and AOD shuttling across zoned architectures "
                "to execute parallel CZ gate layers with minimal coherence loss in Bloqade."
            ),
            est_tokens=200,
            entities=["neutral atom", "Rydberg blockade", "AOD shuttling", "zoned architecture", "CZ gate", "Bloqade"],
        )

        pairs = build_entigraph_pairs([chunk_a, chunk_b, chunk_c], max_pairs=5, seed=20261215)
        self.assertGreaterEqual(len(pairs), 2)
        for ca, cb, (e1, e2) in pairs:
            self.assertNotEqual(ca.seed_record_id, cb.seed_record_id)
            self.assertNotEqual(e1, e2)
            # Both entities must appear in the union of paired chunks
            union_ents = set(ca.entities) | set(cb.entities)
            self.assertIn(e1, union_ents)
            self.assertIn(e2, union_ents)

    def test_validate_track6_output_grounding_and_antislop(self) -> None:
        seed_en = (
            "In neutral-atom quantum compilation, Rydberg blockade enables parallel CZ gate execution "
            "when interacting atoms are positioned within the blockade radius $R_b = (C_6 / \\Omega)^{1/6}$. "
            "Using AOD shuttling across a zoned architecture, compilers like Bloqade and MQT QMAP move qubits "
            "between storage and entanglement zones while preserving non-crossing row and column constraints."
        )
        seed_b = (
            "OpenQASM 3.0 defines typed `qubit[n]` registers and `stdgates.inc` supporting native CZ gate "
            "operations alongside EstimatorV2 and SparsePauliOp workflows in Qiskit 2.x."
        )

        # 1. Clean grounded EN WRAP output -> PASS
        good_en = (
            "## Neutral-Atom Rydberg Blockade and AOD Shuttling\n\n"
            "Neutral-atom compilers achieve parallel entangling gates by exploiting the Rydberg blockade mechanism: "
            "two atoms separated by less than $R_b = (C_6 / \\Omega)^{1/6}$ undergo a native CZ gate when illuminated "
            "by a global Rydberg pulse. Within a zoned architecture, Bloqade and MQT QMAP coordinate AOD shuttling "
            "to transport qubits between storage and entanglement regions without violating row/column monotonicity.\n\n"
            "### Concept Check\n"
            "**Q1:** What determines the Rydberg blockade radius?\n"
            "**A1:** It scales as $R_b = (C_6 / \\Omega)^{1/6}$ from the van der Waals coefficient and Rabi drive $\\Omega$.\n\n"
            "**Q2:** Why must AOD shuttling preserve row and column order?\n"
            "**A2:** Crossing tweezer rows or columns causes optical trap interference inside the zoned architecture."
        )
        ok, reasons, metrics = validate_track6_output(
            good_en, [seed_en], style="wrap_textbook_en", linked_entities=["Rydberg blockade", "AOD shuttling", "CZ gate"]
        )
        self.assertTrue(ok, f"Expected pass, got reasons={reasons}, metrics={metrics}")
        self.assertGreaterEqual(metrics["grounding_overlap"], 0.60)

        # 2. Clean grounded ZH WRAP summary -> PASS
        good_zh = (
            "## 中性原子里德堡阻塞与 AOD 穿梭编译要点\n\n"
            "在中性原子量子编译体系中，当纠缠原子间距小于里德堡阻塞半径 $R_b = (C_6 / \\Omega)^{1/6}$ 时，"
            "全局里德堡激光脉冲可并行执行原生 CZ 门（CZ gate）。在分区中性原子架构（zoned architecture）下，"
            "Bloqade 与 MQT QMAP 通过声光偏转器 AOD 穿梭（AOD shuttling）在存储区与纠缠区之间动态搬运比特，"
            "同时严格满足光镊行列不交叉约束。\n\n"
            "### 概念自测问答\n"
            "**问1**：里德堡阻塞半径与哪些物理量有关？\n"
            "**答1**：由公式 $R_b = (C_6 / \\Omega)^{1/6}$ 决定，依赖范德华系数 $C_6$ 与拉比频率 $\\Omega$。\n"
            "**问2**：Bloqade 与 MQT QMAP 如何调度 CZ 门？\n"
            "**答2**：在满足行列不交叉约束的前提下，利用 AOD 穿梭将比特对送入纠缠区执行并行 CZ 门。"
        )
        ok_zh, reasons_zh, metrics_zh = validate_track6_output(
            good_zh, [seed_en], style="wrap_summary_zh", linked_entities=["Rydberg blockade", "AOD shuttling", "CZ gate"]
        )
        self.assertTrue(ok_zh, f"Expected ZH pass, got reasons={reasons_zh}, metrics={metrics_zh}")
        self.assertGreaterEqual(metrics_zh["cjk_ratio"], 0.18)

        # 3. Clean grounded EntiGraph cross-document output -> PASS
        good_eg = (
            "## Connecting OpenQASM 3.0 Native Gates with Neutral-Atom CZ Execution\n\n"
            "Across the two excerpts, the CZ gate acts as the shared bridge between language-level IR and "
            "physical Rydberg hardware. Excerpt B highlights that OpenQASM 3.0 specifies typed `qubit[n]` "
            "registers and `stdgates.inc` supporting native CZ gate circuits compatible with EstimatorV2 and "
            "SparsePauliOp pipelines in Qiskit 2.x. Excerpt A explains how neutral-atom compilers such as "
            "Bloqade and MQT QMAP physically execute those CZ gate layers via Rydberg blockade ($R_b = (C_6/\\Omega)^{1/6}$) "
            "and non-crossing AOD shuttling inside a zoned architecture."
        )
        ok_eg, reasons_eg, _ = validate_track6_output(
            good_eg,
            [seed_en, seed_b],
            style="entigraph_crossdoc_en",
            linked_entities=["OpenQASM 3.0", "CZ gate"],
        )
        self.assertTrue(ok_eg, f"Expected EntiGraph pass, got reasons={reasons_eg}")

        # 4. Hedging / meta chatter / think bleed -> REJECT
        bad_hedge = "Sure, here is the rewritten textbook section! Wait, let me double check. " + good_en
        self.assertFalse(validate_track6_output(bad_hedge, [seed_en], style="wrap_textbook_en")[0])

        bad_think = "<think>let me analyze this</think>\n" + good_en
        self.assertFalse(validate_track6_output(bad_think, [seed_en], style="wrap_textbook_en")[0])

        # 5. Legacy Qiskit 0.x symbol -> REJECT
        bad_0x = good_en + "\n```python\nfrom qiskit import Aer, execute\nexecute(qc, Aer.get_backend('qasm_simulator'))\n```"
        ok_0x, r_0x, _ = validate_track6_output(bad_0x, [seed_en], style="wrap_textbook_en")
        self.assertFalse(ok_0x)
        self.assertTrue(any("legacy_qiskit_0x" in r for r in r_0x))

        # 6. Broken LaTeX -> REJECT
        self.assertFalse(check_latex_integrity("Broken math $R_b = (C_6 / \\Omega)^{1/6} without closing dollar")[0])
        bad_tex = good_en + "\nUnclosed formula: $H = \\sum Z_i"
        self.assertFalse(validate_track6_output(bad_tex, [seed_en], style="wrap_textbook_en")[0])

        # 7. Low factual/entity overlap -> REJECT
        off_topic = (
            "## Unrelated Classical Database Indexing\n\n"
            "B-trees and hash tables organize relational database records on disk pages to minimize "
            "random seek latency during range queries. Write-ahead logging ensures transactional durability "
            "across power failures while multi-version concurrency control enables snapshot isolation."
        )
        ok_off, r_off, _ = validate_track6_output(off_topic, [seed_en], style="wrap_textbook_en")
        self.assertFalse(ok_off)
        self.assertTrue(any("low_grounding_overlap" in r for r in r_off))

        # 8. Missing EntiGraph target entity -> REJECT
        ok_miss, r_miss, _ = validate_track6_output(
            good_en, [seed_en, seed_b], style="entigraph_crossdoc_en", linked_entities=["OpenQASM 3.0", "CZ gate"]
        )
        self.assertFalse(ok_miss)
        self.assertTrue(any("missing_entigraph_entity" in r for r in r_miss))

        # 9. Non-Chinese text for wrap_summary_zh -> REJECT
        ok_nozh, r_nozh, _ = validate_track6_output(good_en, [seed_en], style="wrap_summary_zh")
        self.assertFalse(ok_nozh)
        self.assertTrue(any("insufficient_cjk_ratio" in r for r in r_nozh))

    def test_track6_end_to_end_pipeline_checkpoint_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2_base = root / "base"
            t1_dir = v2_base / "train_tier1_permissive"
            eval_dir = v2_base / "eval_isolated"
            out_dir = root / "out_t6"

            doc1 = _make_dummy_record(
                source_id="arxiv_quant_ph_compilation_papers",
                source_path="tex/2505.11111/main.tex",
                text=(
                    "ZX-calculus optimization applies spider fusion and local complementation to reduce "
                    "non-Clifford T-count and T-depth in Clifford+T circuits. After phase teleportation, "
                    "circuit extraction relies on gFlow to recover an executable CZ gate and Hadamard network. "
                    "Formal equivalence checking via MQT QCEC confirms unitary equivalence up to global phase "
                    "across large benchmark circuits without introducing compilation regressions.\n\n"
                    "When targeting neutral-atom arrays, minimizing CZ gate depth directly reduces the number "
                    "of global Rydberg blockade pulses and shortens AOD shuttling schedules across zoned "
                    "architectures, improving overall circuit fidelity under finite coherence budgets."
                ) * 2,
                modality="paper_latex",
                language="latex",
                license_name="CC-BY-4.0",
                v2_bucket="f5_docs_papers_formal",
            )
            doc2 = _make_dummy_record(
                source_id="openqasm3_and_qir_spec",
                source_path="docs/source/language/gates.rst",
                text=(
                    "OpenQASM 3.0 introduces typed `qubit[n]` and `bit[n]` declarations together with "
                    "`stdgates.inc`, providing standard CZ gate, CNOT gate, and Clifford+T operations "
                    "alongside real-time dynamic circuits and gate modifiers (`ctrl @`, `inv @`). "
                    "Downstream compilers lower OpenQASM 3.0 into QIR or hardware-native neutral-atom "
                    "pulse schedules while verifying T-count and unitary equivalence constraints.\n\n"
                    "In Qiskit 2.x, circuits exported via OpenQASM 3.0 integrate with EstimatorV2, "
                    "SparsePauliOp observables, and preset transpiler pass manager pipelines without "
                    "relying on legacy simulator interfaces."
                ) * 2,
                modality="doc_markdown",
                language="en",
                license_name="Apache-2.0",
                v2_bucket="f5_docs_papers_formal",
            )
            doc3 = _make_dummy_record(
                source_id="quera_bloqade_kirin",
                source_path="docs/neutral_atom_compiler.md",
                text=(
                    "Bloqade and Kirin compile digital and analog quantum programs for neutral-atom "
                    "processors using Rydberg blockade ($R_b = (C_6 / \\Omega)^{1/6}$) and AOD shuttling "
                    "over SLM traps in a zoned architecture. Parallel CZ gate stages are scheduled via "
                    "edge coloring to minimize atom transport overhead between storage and entanglement zones.\n\n"
                    "Both Bloqade and Pasqal Pulser enforce physical Rabi frequency $\\Omega(t)$ and detuning "
                    "$\\delta(t)$ bounds while accepting standard OpenQASM 3.0 circuit descriptions."
                ) * 2,
                modality="doc_markdown",
                language="en",
                license_name="Apache-2.0",
                v2_bucket="f3a_neutral_atom_core",
            )
            with AtomicJsonlWriter(t1_dir / "f5_docs_papers_formal.jsonl.zst") as w:
                w.write(doc1)
                w.write(doc2)
            with AtomicJsonlWriter(t1_dir / "f3a_neutral_atom_core.jsonl.zst") as w:
                w.write(doc3)

            eval_sentinel = "unique evaluation benchmark sentence alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
            with AtomicJsonlWriter(eval_dir / "qcircuitbench.jsonl.zst") as w:
                w.write(
                    _make_dummy_record(
                        source_id="qcircuitbench",
                        source_path="eval_0.md",
                        text=eval_sentinel,
                        modality="doc_markdown",
                        split_role="eval_only_isolated",
                    )
                )

            call_counter = {"batches": 0, "tasks": 0}

            def mock_generate(batch: Sequence[SynthesisTask]) -> List[str]:
                call_counter["batches"] += 1
                outs: List[str] = []
                for idx, task in enumerate(batch):
                    call_counter["tasks"] += 1
                    ents = ", ".join(task.linked_entities)
                    if call_counter["tasks"] == 2:
                        # Inject intentional anti-slop failure (hedging + legacy 0.x)
                        outs.append("As an AI, sure, here is a summary using Aer.get_backend('qasm_simulator')!")
                        continue
                    if task.style == "wrap_summary_zh":
                        outs.append(
                            f"## 量子编译与硬件核心技术摘要（{ents}）\n\n"
                            f"本文系统梳理了原文围绕 {ents} 展开的核心技术机制：在 ZX-calculus、OpenQASM 3.0、"
                            f"Clifford+T 与中性原子（Rydberg blockade、AOD shuttling、zoned architecture、CZ gate、"
                            f"Bloqade、Pulser、EstimatorV2、SparsePauliOp、T-count、T-depth、spider fusion、gFlow、"
                            f"QIR、Qiskit、MQT QCEC）等关键环节中，通过形式化等价性验证与原生门集编译实现高保真执行。\n\n"
                            f"### 概念自测问答\n"
                            f"**问1**：上述体系中的核心优化目标是什么？\n"
                            f"**答1**：在严格保持酉等价的前提下降低 T-count、T-depth 与双比特 CZ 门深度及原子穿梭开销。\n"
                            f"**问2**：该流程如何对接标准量子中间表示？\n"
                            f"**答2**：借助 OpenQASM 3.0 与 `stdgates.inc` 标准门集实现跨编译器互通。"
                        )
                    elif task.style == "entigraph_crossdoc_en":
                        outs.append(
                            f"## Cross-Document Synthesis: {ents}\n\n"
                            f"Comparing Excerpt A and Excerpt B reveals how {ents} unify compilation layers across "
                            f"ZX-calculus, OpenQASM 3.0, Clifford+T, CZ gate execution, T-count, T-depth, spider fusion, "
                            f"circuit extraction, Rydberg blockade, AOD shuttling, SLM traps, zoned architecture, "
                            f"Bloqade, Pulser, QIR, EstimatorV2, SparsePauliOp, and equivalence checking. "
                            f"Specifically, Excerpt A establishes the formal optimization or hardware constraint mechanism, "
                            f"whereas Excerpt B defines the complementary intermediate representation and execution interface "
                            f"without introducing ungrounded assumptions."
                        )
                    else:
                        outs.append(
                            f"## Structured Technical Walkthrough: {ents}\n\n"
                            f"This grounded synthesis explains the core workflow connecting {ents} together with "
                            f"ZX-calculus, spider fusion, Clifford+T, T-count, T-depth, circuit extraction, OpenQASM 3.0, "
                            f"CZ gate, QIR, Rydberg blockade ($R_b = (C_6 / \\Omega)^{{1/6}}$), AOD shuttling, SLM traps, "
                            f"zoned architecture, Bloqade, Pulser, EstimatorV2, SparsePauliOp, and equivalence checking.\n\n"
                            f"### Concept Check Q&A\n"
                            f"**Q1:** Why is preserving formal equivalence essential during compilation?\n"
                            f"**A1:** Maintaining unitary equivalence up to global phase guarantees exact algorithmic semantics.\n"
                            f"**Q2:** How does native CZ gate alignment aid neutral-atom compilation?\n"
                            f"**A2:** Native CZ gates execute in parallel via Rydberg blockade across zoned arrays."
                        )
                return outs

            stats1 = run_track6(
                v2_base=v2_base,
                out_dir=out_dir,
                model_path=Path("/nonexistent/Qwen3-8B"),
                max_records=4,
                batch_size=2,
                seed=20261215,
                resume=True,
                generate_fn=mock_generate,
            )
            self.assertGreaterEqual(stats1["totals"]["kept"], 2)
            self.assertGreaterEqual(stats1["rejection_reasons"].get("anti_slop", 0), 1)

            out_shard = out_dir / "track6_llm_prose_ablation.jsonl.zst"
            self.assertTrue(out_shard.is_file())
            from pipeline.common import find_record_files
            self.assertEqual(find_record_files(out_dir), [out_shard])
            recs = [r for _, r in iter_jsonl(out_shard)]
            self.assertEqual(len(recs), stats1["totals"]["kept"])
            for r in recs:
                errs, _ = validate_record_schema(r, strict_license=True)
                self.assertEqual(errs, [], f"Schema errors: {errs}")
                self.assertEqual(classify_license_tier(r["license"]), "tier1_permissive")
                self.assertTrue(r["lineage"]["is_llm_synthetic"])
                self.assertFalse(r["lineage"]["enable_thinking"])
                self.assertIn(
                    r["lineage"]["synthesis_style"],
                    {"wrap_textbook_en", "wrap_summary_zh", "entigraph_crossdoc_en"},
                )

            # Re-running with resume=True must reuse checkpoint and NOT re-invoke generator if target met
            tasks_before = call_counter["tasks"]
            stats2 = run_track6(
                v2_base=v2_base,
                out_dir=out_dir,
                model_path=Path("/nonexistent/Qwen3-8B"),
                max_records=stats1["totals"]["kept"],
                batch_size=2,
                seed=20261215,
                resume=True,
                generate_fn=mock_generate,
            )
            self.assertEqual(call_counter["tasks"], tasks_before)
            self.assertEqual(stats2["totals"]["kept"], stats1["totals"]["kept"])

    def test_track6_dry_run_prompts_and_slurm_script_directives(self) -> None:
        slurm_path = Path(__file__).resolve().parent.parent / "scripts" / "run_v2_track6_slurm.sh"
        self.assertTrue(slurm_path.is_file())
        content = slurm_path.read_text(encoding="utf-8")
        for required in (
            "#SBATCH -J yhj_ai4s_t6",
            "#SBATCH -p gpu",
            "#SBATCH --gres=gpu:1",
            "#SBATCH --time=01:00:00",
            "ai4s_corpus/env.sh",
            "PYTORCH_CUDA_ALLOC_CONF",
            "expandable_segments:True",
            "HF_HUB_OFFLINE=1",
            "TRANSFORMERS_OFFLINE=1",
            "Qwen3-8B",
            "pipeline.aug_track6_llm_prose",
            "--qco-eval-hashes",
            "XDG_CONFIG_HOME",
        ):
            self.assertIn(required, content, f"Missing directive/setting in Slurm script: {required}")
        self.assertNotIn("#SBATCH --mem", content, "BSCC-N16R4 forbids explicit --mem in #SBATCH")

        # Verify Track 6 output guard rejects raw OPENQASM, dense gate lists, and qwalk (#119 #7)
        seed_prose = (
            "OpenQASM 3.0 defines native CZ gate operations and typed registers for neutral-atom "
            "compilers using Rydberg blockade and AOD shuttling."
        )
        ok_q, r_q, _ = validate_track6_output(
            "## Spec\nOpenQASM 3.0 CZ gate Rydberg blockade AOD shuttling:\n"
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncz q[0], q[1];\n' * 3,
            [seed_prose],
            style="wrap_textbook_en",
        )
        self.assertFalse(ok_q)
        self.assertIn("raw_qasm_output_forbidden", r_q)

        ok_qw, r_qw, _ = validate_track6_output(
            "## Quantum Walk Notes\nThis benchmark evaluates qwalk circuits under OpenQASM 3.0, "
            "CZ gate decomposition, Rydberg blockade, and AOD shuttling across zoned architectures. " * 3,
            [seed_prose],
            style="wrap_textbook_en",
        )
        self.assertFalse(ok_qw)
        self.assertIn("holdout_qwalk_token", r_qw)

        # Verify Track 6 zstd CLI fallback (simulating sczc457 qco env where Python zstandard=None, #119 #4)
        import pipeline.aug_verifier as av

        orig_zstd = av._zstd
        try:
            av._zstd = None
            with tempfile.TemporaryDirectory() as tmp_cli:
                r_cli = Path(tmp_cli)
                t1_cli = r_cli / "base" / "train_tier1_permissive"
                out_cli = r_cli / "out_cli"
                doc_cli = _make_dummy_record(
                    source_id="openqasm3_and_qir_spec",
                    source_path="docs/cli_test.md",
                    text=(
                        "OpenQASM 3.0 supports native CZ gate instructions, typed qubit arrays, and QIR lowering "
                        "for neutral-atom and superconducting compilation pipelines using Rydberg blockade. "
                    ) * 8,
                    modality="doc_markdown",
                    language="en",
                )
                with av.SafeAtomicJsonlWriter(t1_cli / "f5_docs_papers_formal.jsonl.zst") as w:
                    w.write(doc_cli)

                def _gen_one(batch: Sequence[SynthesisTask]) -> List[str]:
                    return [
                        "## OpenQASM 3.0 and QIR Compilation Overview\n\n"
                        "Modern OpenQASM 3.0 provides typed qubit arrays and native CZ gate instructions that "
                        "lower cleanly into QIR for both neutral-atom Rydberg blockade arrays and superconducting "
                        "compilation pipelines.\n\n"
                        "### Concept Check\n"
                        "**Q1:** Why use OpenQASM 3.0 with QIR?\n"
                        "**A1:** Typed qubit arrays and native CZ gates unify compilation across diverse backends."
                        for _ in batch
                    ]

                st_cli = run_track6(
                    v2_base=r_cli / "base",
                    out_dir=out_cli,
                    model_path=Path("/nonexistent/Qwen3-8B"),
                    max_records=1,
                    batch_size=1,
                    resume=False,
                    generate_fn=_gen_one,
                )
                self.assertEqual(st_cli["totals"]["kept"], 1)
                loaded_cli = list(av.iter_jsonl_safe(out_cli / "track6_llm_prose_ablation.jsonl.zst"))
                self.assertEqual(len(loaded_cli), 1)
        finally:
            av._zstd = orig_zstd

        # Dry-run prompt preview works on CPU with zero GPU/torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t1_dir = root / "base" / "train_tier1_permissive"
            out_dir = root / "out_dry"
            doc = _make_dummy_record(
                source_id="openqasm3_and_qir_spec",
                source_path="docs/spec.md",
                text=(
                    "OpenQASM 3.0 supports native CZ gate instructions, typed qubit arrays, and QIR lowering "
                    "for neutral-atom and superconducting compilation pipelines. "
                ) * 10,
                modality="doc_markdown",
                language="en",
            )
            with AtomicJsonlWriter(t1_dir / "f5_docs_papers_formal.jsonl.zst") as w:
                w.write(doc)
            preview = run_track6(
                v2_base=root / "base",
                out_dir=out_dir,
                model_path=Path("/nonexistent/Qwen3-8B"),
                max_records=10,
                dry_run_prompts=True,
            )
            self.assertTrue(preview["dry_run"])
            self.assertGreater(preview["total_tasks"], 0)
            self.assertTrue((out_dir / "track6_dry_run_prompts.json").is_file())


if __name__ == "__main__":
    unittest.main()
