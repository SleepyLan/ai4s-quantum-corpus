"""Comprehensive tests for all 13 domain-specific source adapters, F6 eval guard, and 3-bucket tier split."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

from pipeline.common import SourceConfig, classify_license_tier, iter_jsonl, load_sources_config
from pipeline.run_pipeline import init_workspace, main as cli_main, run_all_stages, run_clean_stage
from pipeline.source_adapters import (
    EvalIsolationViolationError,
    clean_nwqbench_qasm,
    clean_source_with_adapter,
    compute_qasm_skeleton_hash,
    detect_deprecated_qiskit_0x,
    enforce_eval_isolation,
    is_protected_eval_benchmark,
    parse_feynman_qc_to_qasm2,
    parse_hamlib_pauli_string,
    parse_sphinx_gallery_py,
    pauli_sum_to_trotter_qasm,
    resolve_adapter_name,
)
from pipeline.validate import validate_record_schema, validate_workspace


REPO_ROOT = Path(__file__).resolve().parent.parent


def _cfg(source_id: str, **overrides: Any) -> SourceConfig:
    base: Dict[str, Any] = {
        "source_id": source_id,
        "source_name": source_id,
        "split_role": "train_pretrain",
        "domain": "quantum_computing",
        "subdomain": "general",
        "modality": "code",
        "language": "python",
        "license": "MIT",
        "stage_tag": "stage_a_pretrain",
        "source_url": f"https://example.org/{source_id}",
        "commit": "abc1234",
        "fetched_at": "2026-12-15T00:00:00Z",
    }
    base.update(overrides)
    return SourceConfig(**base)


class TestCatalogAlignmentAndEvalGuard(unittest.TestCase):
    def test_exact_catalog_source_id_alignment(self) -> None:
        catalog_path = REPO_ROOT / "catalog" / "notion_catalog.json"
        if not catalog_path.is_file():
            self.skipTest("catalog/notion_catalog.json not present")

        # Load active + ambiguous (still excluding existing project data)
        all_sources = load_sources_config(catalog_path, REPO_ROOT, include_ambiguous=True)
        by_id = {s.source_id: s for s in all_sources}

        # Verify excluded existing project entries are NEVER loaded
        for excluded_id in (
            "existing_project_na_verifier_v2",
            "existing_project_na_compbench",
            "existing_project_task_ir_82k",
            "existing_project_train_pool_8743",
            "existing_project_f1_phase_derivation_60k",
        ):
            self.assertNotIn(excluded_id, by_id)

        # Verify exact adapter resolution for all specialized catalog source_ids
        expected_adapters = {
            "mqt_bench": "mqt_bench",
            "nwqbench": "nwqbench",
            "feynman_circuits": "feynman",
            "mnisq_circuits": "mnisq",
            "queko_benchmark": "queko",
            "qaoakit": "qaoakit",
            "hamlib": "hamlib",
            "quantum_computing_stackexchange": "qc_stackexchange",
            "qiskit_textbook_and_quantumkatas": "qiskit_textbook",
            "qiskit_transpiler_migration_docs": "qiskit_v2",
            "ibm_qiskit_core": "qiskit_v2",
            "originq_qpanda2_qpanda3": "qpanda",
            "pasqal_pulser": "pulser",
            "dasatom": "dasatom",
            "ucla_vast_enola": "enola",
            "ucla_vast_zac": "zac",
            "mqt_qmap": "mqt_qmap",
            "baqis_zap": "baqis_zap",
            "quera_bloqade_kirin": "bloqade",
            "neura_parse_quantum_v3_1_0": "neura_parse",
            "pennylane_official_demos": "pennylane_demos",
            "quspect_arxiv_circuits": "arxiv_paper_isolated",
            "arxiv_quant_ph_compilation_papers": "arxiv_paper_isolated",
        }
        for sid, expected in expected_adapters.items():
            self.assertIn(sid, by_id, f"Missing expected catalog source_id: {sid}")
            self.assertEqual(resolve_adapter_name(by_id[sid]), expected, f"Mismatch for {sid}")

        # Verify all 5 F6 eval benchmarks are recognized by eval-isolation guard
        for eval_sid in (
            "quanbench_plus",
            "qiskit_humaneval",
            "general_antiforgetting_eval_suite",
            "qcircuitbench",
            "quantum_api_drift",
        ):
            self.assertIn(eval_sid, by_id)
            is_bench, _ = is_protected_eval_benchmark(by_id[eval_sid])
            self.assertTrue(is_bench, f"{eval_sid} must be protected by F6 eval guard")
            self.assertEqual(by_id[eval_sid].split_dir_name(tier_split=True), "eval_isolated")

        # Verify Tier-1 vs Tier-2 bucket routing
        self.assertEqual(by_id["mqt_bench"].split_dir_name(tier_split=True), "train_tier1_permissive")
        self.assertEqual(by_id["pasqal_pulser"].split_dir_name(tier_split=True), "train_tier1_permissive")
        self.assertEqual(
            by_id["quantum_computing_stackexchange"].split_dir_name(tier_split=True),
            "train_tier2_research",
        )
        self.assertEqual(by_id["mnisq_circuits"].split_dir_name(tier_split=True), "train_tier2_research")

    def test_universal_eval_isolation_guard_blocks_f6_in_train(self) -> None:
        protected_ids = [
            "quanbench_plus",
            "qiskit_humaneval",
            "qcircuitbench",
            "quantum_api_drift",
            "general_antiforgetting_eval_suite",
            "mmlu_pro",
            "livecodebench",
            "ifeval",
        ]
        for pid in protected_ids:
            bad_cfg = _cfg(pid, split_role="train_pretrain")
            with self.assertRaises(EvalIsolationViolationError):
                enforce_eval_isolation(bad_cfg)
            with self.assertRaises(EvalIsolationViolationError):
                clean_source_with_adapter(Path("/nonexistent"), bad_cfg)

            good_cfg = _cfg(pid, split_role="eval_only_isolated", modality="qa_benchmark")
            enforce_eval_isolation(good_cfg, target_split_dir="eval_isolated")
            with self.assertRaises(EvalIsolationViolationError):
                enforce_eval_isolation(good_cfg, target_split_dir="train")
            with self.assertRaises(EvalIsolationViolationError):
                enforce_eval_isolation(good_cfg, target_split_dir="train_tier1_permissive")


class TestIndividualSourceAdapters(unittest.TestCase):
    def test_01_mqt_bench_excludes_qwalk_and_level4(self) -> None:
        valid_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qwalk-noancilla_indep_qiskit_5.qasm").write_text(valid_qasm, encoding="utf-8")
            (root / "hidden_algo_indep_4.qasm").write_text("// benchmark: qwalk\n" + valid_qasm, encoding="utf-8")
            (root / "ghz_mapped_ibm_washington_3.qasm").write_text(valid_qasm, encoding="utf-8")
            (root / "qft_nativegates_ibm_qiskit_3.qasm").write_text(valid_qasm, encoding="utf-8")
            (root / "ghz_alg_3.qasm").write_text(valid_qasm, encoding="utf-8")
            (root / "qft_indep_qiskit_3.qasm").write_text(valid_qasm, encoding="utf-8")

            res, stats = clean_source_with_adapter(root, _cfg("mqt_bench", modality="circuit_qasm"))
            kept_paths = {r["lineage"]["source_path"] for r in res.records}
            self.assertEqual(kept_paths, {"ghz_alg_3.qasm", "qft_indep_qiskit_3.qasm"})
            self.assertEqual(stats["holdout_qwalk_excluded"], 2)
            self.assertEqual(stats["excluded_level4_or_mapped"], 2)
            self.assertEqual(stats["kept_level1_alg"], 1)
            self.assertEqual(stats["kept_level2_indep"], 1)
            for r in res.records:
                self.assertEqual(validate_record_schema(r)[0], [])

    def test_02_nwqbench_strips_idle_qubits_and_measurements(self) -> None:
        raw_qasm = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
            "qreg q[5];\ncreg c[5];\n"
            "h q[0];\n"
            "barrier q[1];\n"
            "measure q[0] -> c[0];\n"
            "cx q[2], q[4];\n"
            "measure q[2] -> c[2];\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "uccsd_5.qasm"
            p.write_text(raw_qasm, encoding="utf-8")
            res, stats = clean_source_with_adapter(Path(tmp), _cfg("nwqbench", modality="circuit_qasm"))
            self.assertEqual(len(res.records), 1)
            rec = res.records[0]
            self.assertEqual(validate_record_schema(rec)[0], [])
            self.assertNotIn("measure", rec["text"])
            self.assertIn("qreg q[3];", rec["text"])
            qm = rec["quality_signals"]["qasm_meta"]
            self.assertEqual(qm["num_qubits"], 3)
            self.assertFalse(qm["has_idle_qubits"])
            self.assertFalse(qm["has_measurements"])
            am = rec["quality_signals"]["adapter_meta"]
            self.assertEqual(am["original_num_qubits"], 5)
            self.assertEqual(am["cleaned_num_qubits"], 3)
            self.assertEqual(am["stripped_idle_qubit_count"], 2)
            self.assertEqual(am["stripped_measurements"], 2)
            self.assertTrue(am["had_mid_circuit_measurement"])
            self.assertEqual(stats["mid_circuit_measurement_circuits"], 1)

    def test_03_feynman_qc_to_openqasm2_pairing(self) -> None:
        qc = (
            "# Reversible Toffoli + Clifford+T benchmark\n"
            ".v a b c d\n"
            ".i a b c\n"
            ".o d\n"
            "BEGIN\n"
            "H a\n"
            "T a\n"
            "T* b\n"
            "S c\n"
            "S* d\n"
            "X a\n"
            "cnot a b\n"
            "tof a b c\n"
            "tof a b c d\n"
            "END\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "mod5_4.qc").write_text(qc, encoding="utf-8")
            res, stats = clean_source_with_adapter(Path(tmp), _cfg("feynman_circuits", modality="circuit_qasm"))
            self.assertEqual(len(res.records), 1)
            self.assertEqual(stats["qc_converted"], 1)
            rec = res.records[0]
            self.assertEqual(validate_record_schema(rec)[0], [])
            qasm2 = rec["structured"]["openqasm2"]
            self.assertIn("OPENQASM 2.0;", qasm2)
            self.assertIn("opaque mcx_4 a0, a1, a2, a3;", qasm2)
            self.assertIn("tdg q[1];", qasm2)
            self.assertIn("sdg q[3];", qasm2)
            self.assertIn("cx q[0], q[1];", qasm2)
            self.assertIn("ccx q[0], q[1], q[2];", qasm2)
            self.assertIn("mcx_4 q[0], q[1], q[2], q[3];", qasm2)
            self.assertIn("## Feynman .qc", rec["text"])
            self.assertIn("## OpenQASM 2.0", rec["text"])

    def test_04_mnisq_skeleton_hashing_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 10 circuits with identical gate skeleton but different angles
            for i in range(10):
                q = (
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
                    f"rx({0.1 + i * 0.05:.3f}) q[0];\n"
                    f"ry({0.2 + i * 0.03:.3f}) q[1];\n"
                    "cx q[0], q[1];\n"
                )
                (root / f"img_{i:02d}.qasm").write_text(q, encoding="utf-8")
            # 2 circuits with a different topology
            for j in range(2):
                q2 = (
                    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
                    f"rz({0.3 + j * 0.1:.3f}) q[0];\n"
                    "cz q[0], q[1];\n"
                )
                (root / f"alt_{j:02d}.qasm").write_text(q2, encoding="utf-8")

            cfg = _cfg("mnisq_circuits", modality="circuit_qasm", extra_options={"max_per_skeleton": 3})
            res, stats = clean_source_with_adapter(root, cfg)
            self.assertEqual(stats["unique_skeletons"], 2)
            self.assertEqual(stats["kept_records"], 5)  # 3 from skeleton A + 2 from skeleton B
            self.assertEqual(stats["capped_rejected"], 7)
            self.assertEqual(len(res.records), 5)

    def test_05_qaoakit_stratified_sampling_and_qaoa_qasm(self) -> None:
        items: List[Dict[str, Any]] = []
        # 6 items in same stratum (n=4, avg_degree=2.0, p=1)
        for i in range(6):
            items.append(
                {
                    "graph_id": f"c4_{i}",
                    "n_nodes": 4,
                    "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
                    "p": 1,
                    "gamma": [0.3 + i * 0.01],
                    "beta": [0.2 + i * 0.01],
                    "approx_ratio": 0.88,
                }
            )
        # 2 items in a second stratum (n=4, avg_degree=3.0, p=2)
        for j in range(2):
            items.append(
                {
                    "graph_id": f"k4_{j}",
                    "n_nodes": 4,
                    "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
                    "p": 2,
                    "gamma": [0.25, 0.55],
                    "beta": [0.35, 0.15],
                    "approx_ratio": 0.94,
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "qaoa_params.json").write_text(json.dumps(items), encoding="utf-8")
            cfg = _cfg("qaoakit", modality="structured_data", extra_options={"max_per_stratum": 2})
            res, stats = clean_source_with_adapter(Path(tmp), cfg)
            self.assertEqual(stats["unique_strata"], 2)
            self.assertEqual(stats["kept_records"], 4)  # 2 per stratum
            self.assertEqual(stats["capped_rejected"], 4)
            self.assertEqual(stats["circuits_synthesized"], 4)
            for r in res.records:
                self.assertEqual(validate_record_schema(r)[0], [])
                self.assertIn("OPENQASM 2.0;", r["structured"]["openqasm2"])
                self.assertIn("qasm_meta", r["quality_signals"])

    def test_06_hamlib_hdf5_mock_and_trotter_truncation(self) -> None:
        pauli_str = "(-1.5) [Z0 Z1] + (0.9) [X0 Y2] + (0.2) [Z1 Z2 Z3] + (0.05) [X3]"
        terms = parse_hamlib_pauli_string(pauli_str)
        self.assertEqual(len(terms), 4)

        qasm, meta = pauli_sum_to_trotter_qasm(terms, dt=0.5, max_pauli_terms=2, max_gates=50)
        assert qasm is not None
        self.assertTrue(meta["truncated"])
        self.assertEqual(meta["included_terms"], 2)
        self.assertEqual(meta["total_terms"], 4)
        self.assertIn("OPENQASM 2.0;", qasm)

        # Test real HDF5 code path via mocked h5py module
        class _FakeDataset:
            def __init__(self, payload: bytes, attrs: Dict[str, Any]) -> None:
                self._payload = payload
                self.attrs = attrs

            def __getitem__(self, _idx: Any) -> bytes:
                return self._payload

        class _FakeH5File:
            def __init__(self, _path: Path, _mode: str) -> None:
                pass

            def __enter__(self) -> "_FakeH5File":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def visititems(self, fn: Any) -> None:
                fn("tfim/n4_h1.0", _FakeDataset(pauli_str.encode("utf-8"), {"model": "TFIM"}))

        fake_h5py = types.ModuleType("h5py")
        fake_h5py.Dataset = _FakeDataset  # type: ignore[attr-defined]
        fake_h5py.File = _FakeH5File  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            h5_file = Path(tmp) / "spin.hdf5"
            h5_file.write_bytes(b"fake-hdf5-bytes")
            cfg = _cfg(
                "hamlib",
                modality="circuit_qasm",
                extra_options={"max_pauli_terms": 2, "max_gates": 40},
            )
            with mock.patch.dict(sys.modules, {"h5py": fake_h5py}):
                res, stats = clean_source_with_adapter(Path(tmp), cfg)
            self.assertEqual(len(res.records), 1)
            self.assertEqual(stats["hamiltonians_expanded"], 1)
            self.assertEqual(stats["truncated_count"], 1)
            rec = res.records[0]
            self.assertEqual(validate_record_schema(rec)[0], [])
            self.assertEqual(rec["structured"]["hamiltonian_attrs"]["model"], "TFIM")
            self.assertTrue(rec["structured"]["hamiltonian_meta"]["truncated"])

    def test_07_qc_stackexchange_xml_and_qiskit_0x_filtering(self) -> None:
        xml_content = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" AcceptedAnswerId="2" Score="12" Title="How does the CNOT gate act on Bell states?" Body="&lt;p&gt;How does $CX (H \\otimes I)|00\\rangle$ create entanglement?&lt;/p&gt;" Tags="&lt;quantum-gates&gt;&lt;entanglement&gt;" CreationDate="2025-05-01T00:00:00Z" />
  <row Id="2" PostTypeId="2" ParentId="1" Score="9" Body="&lt;p&gt;Applying $H$ gives $(|0\\rangle + |1\\rangle)|0\\rangle/\\sqrt{2}$, then $CX$ yields $(|00\\rangle + |11\\rangle)/\\sqrt{2}$.&lt;/p&gt;" CreationDate="2025-05-01T01:00:00Z" />
  <row Id="3" PostTypeId="1" AcceptedAnswerId="4" Score="6" Title="Running circuit in Qiskit" Body="&lt;p&gt;How do I run a circuit on simulator?&lt;/p&gt;" Tags="&lt;qiskit&gt;" CreationDate="2020-03-01T00:00:00Z" />
  <row Id="4" PostTypeId="2" ParentId="3" Score="8" Body="&lt;p&gt;Use legacy API:&lt;/p&gt;&lt;pre&gt;&lt;code&gt;from qiskit import Aer, execute, IBMQ\nIBMQ.load_account()\njob = execute(qc, Aer.get_backend('qasm_simulator'))&lt;/code&gt;&lt;/pre&gt;" CreationDate="2020-03-01T02:00:00Z" />
  <row Id="5" PostTypeId="1" Score="2" Title="Low score answer" Body="&lt;p&gt;Simple question?&lt;/p&gt;" Tags="&lt;theory&gt;" CreationDate="2025-01-01T00:00:00Z" />
  <row Id="6" PostTypeId="2" ParentId="5" Score="1" Body="&lt;p&gt;Unverified short reply.&lt;/p&gt;" CreationDate="2025-01-01T01:00:00Z" />
</posts>
"""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "Posts.xml").write_text(xml_content, encoding="utf-8")
            res, stats = clean_source_with_adapter(
                Path(tmp),
                _cfg("quantum_computing_stackexchange", modality="doc_markdown", license="CC-BY-SA-4.0"),
            )
            self.assertEqual(stats["qa_pairs_kept"], 1)
            self.assertEqual(stats["rejected_deprecated_qiskit_0x"], 1)
            self.assertEqual(stats["rejected_low_score"], 1)
            self.assertEqual(len(res.records), 1)
            rec = res.records[0]
            self.assertIn("How does the CNOT gate act on Bell states?", rec["text"])
            self.assertIn("Accepted Answer (Score: 9)", rec["text"])
            self.assertEqual(validate_record_schema(rec)[0], [])

    def test_08_qiskit_textbook_strips_0x_cells_preserves_math(self) -> None:
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"kernelspec": {"language": "python"}},
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": ["# Grover's Algorithm\n", "The diffusion operator is $2|s\\rangle\\langle s| - I$.\n"],
                },
                {
                    "cell_type": "code",
                    "source": [
                        "from qiskit import Aer, execute\n",
                        "from qiskit.aqua import QuantumInstance\n",
                        "res = execute(qc, Aer.get_backend('statevector_simulator')).result()\n",
                    ],
                    "outputs": [],
                },
                {
                    "cell_type": "code",
                    "source": [
                        "from qiskit.primitives import StatevectorSampler\n",
                        "sampler = StatevectorSampler()\n",
                    ],
                    "outputs": [],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "grover.ipynb").write_text(json.dumps(nb), encoding="utf-8")
            res, stats = clean_source_with_adapter(
                Path(tmp), _cfg("qiskit_textbook_and_quantumkatas", modality="notebook")
            )
            self.assertEqual(len(res.records), 1)
            self.assertEqual(stats["deprecated_0x_cells_stripped"], 1)
            rec = res.records[0]
            self.assertIn("2|s\\rangle\\langle s| - I", rec["text"])
            self.assertIn("StatevectorSampler", rec["text"])
            self.assertNotIn("Aer.get_backend", rec["text"])
            self.assertNotIn("qiskit.aqua", rec["text"])
            self.assertEqual(validate_record_schema(rec)[0], [])

    def test_09_version_and_abstraction_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # A. Qiskit 2.x docs + migration guide + rejected legacy 0.x file
            qdir = root / "qiskit_docs"
            qdir.mkdir()
            (qdir / "legacy_bad.py").write_text(
                "from qiskit import Aer, execute\nres = execute(qc, Aer.get_backend('qasm_simulator'))\n",
                encoding="utf-8",
            )
            (qdir / "preset_pm.py").write_text(
                "from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager\n"
                "pm = generate_preset_pass_manager(optimization_level=3)\n",
                encoding="utf-8",
            )
            (qdir / "migrate_1x_to_2x.mdx").write_text(
                "import Admonition from '@theme/Admonition';\n"
                "# Qiskit 1.x to 2.x Migration Guide\n\n"
                "Replace legacy `Aer.get_backend('qasm_simulator')` with `StatevectorSampler` in `qiskit==2.x`.\n",
                encoding="utf-8",
            )
            qres, qstats = clean_source_with_adapter(qdir, _cfg("qiskit_transpiler_migration_docs"))
            self.assertEqual(qstats["rejected_deprecated_0x"], 1)
            self.assertEqual(qstats["migration_guides_kept"], 1)
            self.assertEqual(len(qres.records), 2)
            for r in qres.records:
                self.assertTrue(r["text"].startswith("# [sdk: qiskit==2.x"))
                self.assertNotIn("import Admonition", r["text"])

            # B. QPanda2 vs QPanda3 tagging
            qpdir = root / "qpanda"
            qpdir.mkdir()
            (qpdir / "v2_demo.py").write_text(
                "import pyqpanda as pq\nmachine = pq.init_quantum_machine(pq.QMachineType.CPU)\n",
                encoding="utf-8",
            )
            (qpdir / "v3_demo.py").write_text(
                "from pyqpanda3.core import QCircuit, H, CNOT\ncirc = QCircuit(2)\n",
                encoding="utf-8",
            )
            qpres, qpstats = clean_source_with_adapter(qpdir, _cfg("originq_qpanda2_qpanda3"))
            self.assertEqual(qpstats["version_counts"], {"qpanda2": 1, "qpanda3": 1})
            by_p = {r["lineage"]["source_path"]: r for r in qpres.records}
            self.assertTrue(by_p["v2_demo.py"]["text"].startswith("# [sdk: qpanda2]\n"))
            self.assertTrue(by_p["v3_demo.py"]["text"].startswith("# [sdk: qpanda3]\n"))

            # C. Pulser pulse-level abstraction prefix
            pdir = root / "pulser"
            pdir.mkdir()
            (pdir / "rydberg.py").write_text(
                "from pulser import Register, Sequence\nreg = Register.square(3, spacing=5.0)\n",
                encoding="utf-8",
            )
            pres, _ = clean_source_with_adapter(pdir, _cfg("pasqal_pulser"))
            self.assertEqual(len(pres.records), 1)
            self.assertTrue(pres.records[0]["text"].startswith("# [abstraction: pulse_analog_neutral_atom"))

            # D. Neutral-atom compiler hardware context (BAQIS ZAP + architecture JSON)
            zdir = root / "zap"
            (zdir / "architecture").mkdir(parents=True)
            (zdir / "zap").mkdir()
            (zdir / "architecture" / "zoned_arch.json").write_text(
                json.dumps({"entanglement_zone_spacing_um": 6.0, "blockade_radius_um": 8.5}),
                encoding="utf-8",
            )
            (zdir / "zap" / "router.py").write_text(
                "def route_atoms(qubits, arch_cfg):\n    return {'moves': len(qubits), 'cfg': arch_cfg}\n",
                encoding="utf-8",
            )
            zres, zstats = clean_source_with_adapter(zdir, _cfg("baqis_zap"))
            self.assertEqual(len(zres.records), 2)  # both router.py AND architecture/zoned_arch.json!
            self.assertIn("architecture/zoned_arch.json", zstats["config_files_discovered"])
            for r in zres.records:
                self.assertTrue(r["text"].startswith("# [compiler: baqis_zap |"))
                self.assertEqual(validate_record_schema(r)[0], [])

    def test_10_neura_parse_parquet_streaming_and_test_split_isolation(self) -> None:
        class _FakeBatch:
            def __init__(self, rows: List[Dict[str, Any]]) -> None:
                self._rows = rows

            def to_pylist(self) -> List[Dict[str, Any]]:
                return self._rows

        class _FakeParquetFile:
            def __init__(self, path: Path) -> None:
                self._path = path

            def iter_batches(self, batch_size: int = 2048) -> Any:
                yield _FakeBatch(
                    [
                        {
                            "text": "KAK decomposition factorizes any two-qubit unitary into at most three CNOT gates.",
                            "license": "CC-BY-4.0",
                            "language": "en",
                        },
                        {
                            "text": "Deprecated example: from qiskit.ignis.mitigation import complete_meas_cal; execute(qc, Aer.get_backend('qasm_simulator'))",
                            "license": "CC-BY-4.0",
                            "language": "python",
                        },
                    ]
                )

        fake_pa = types.ModuleType("pyarrow")
        fake_pq = types.ModuleType("pyarrow.parquet")
        fake_pq.ParquetFile = _FakeParquetFile  # type: ignore[attr-defined]
        fake_pa.parquet = fake_pq  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            (data_dir / "train-00000-of-00001.parquet").write_bytes(b"PAR1")
            (data_dir / "test-00000-of-00001.parquet").write_bytes(b"PAR1")

            cfg = _cfg("neura_parse_quantum_v3_1_0", modality="structured_data", license="CC-BY-4.0")
            with mock.patch.dict(sys.modules, {"pyarrow": fake_pa, "pyarrow.parquet": fake_pq}):
                res, stats = clean_source_with_adapter(Path(tmp), cfg)

            self.assertEqual(stats["test_split_files_excluded"], 1)
            self.assertEqual(stats["rows_streamed"], 2)
            self.assertEqual(stats["rejected_deprecated_qiskit_0x"], 1)
            self.assertEqual(stats["kept_records"], 1)
            self.assertIn("KAK decomposition", res.records[0]["text"])
            self.assertEqual(validate_record_schema(res.records[0])[0], [])

    def test_11_pennylane_demos_sphinx_gallery(self) -> None:
        tutorial_py = '''r"""
Variational Quantum Eigensolver
===============================

We minimize the expectation value :math:`E(\\theta) = \\langle \\psi(\\theta) | H | \\psi(\\theta) \\rangle`.

.. figure:: /_static/demo_plot.png
   :align: center
"""

import pennylane as qml
dev = qml.device("default.qubit", wires=2)

# %%
# Building the Ansatz
# -------------------
# We apply a parameterized :math:`R_y(\\theta)` rotation followed by CNOT.

@qml.qnode(dev)
def circuit(theta):
    qml.RY(theta, wires=0)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))
'''
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tutorial_vqe.py").write_text(tutorial_py, encoding="utf-8")
            res, stats = clean_source_with_adapter(Path(tmp), _cfg("pennylane_official_demos"))
            self.assertEqual(stats["tutorials_parsed"], 1)
            self.assertEqual(stats["with_latex_math"], 1)
            rec = res.records[0]
            self.assertEqual(rec["modality"], "notebook")
            self.assertIn("$E(\\theta) = \\langle \\psi(\\theta) | H | \\psi(\\theta) \\rangle$", rec["text"])
            self.assertIn("```python\n@qml.qnode(dev)", rec["text"])
            self.assertNotIn(".. figure::", rec["text"])
            self.assertEqual(validate_record_schema(rec)[0], [])

    def test_12_quspect_and_arxiv_paper_isolation_and_license(self) -> None:
        qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(
                json.dumps(
                    {
                        "2601.12345": {"arxiv_id": "2601.12345", "license": "CC-BY-4.0"},
                        "2602.54321": {"arxiv_id": "2602.54321", "license": "all_rights_reserved"},
                    }
                ),
                encoding="utf-8",
            )
            (root / "2601.12345_fig1.qasm").write_text(qasm, encoding="utf-8")
            (root / "2601.12345_fig2.qasm").write_text(qasm.replace("h q[0];", "x q[0];"), encoding="utf-8")
            (root / "2602.54321_fig1.qasm").write_text(qasm, encoding="utf-8")

            res, stats = clean_source_with_adapter(root, _cfg("quspect_arxiv_circuits", modality="circuit_qasm"))
            self.assertEqual(stats["unique_papers"], 1)
            self.assertEqual(stats["records_kept"], 2)
            self.assertEqual(stats["rejected_disallowed_license"], 1)
            for r in res.records:
                self.assertEqual(r["lineage"]["arxiv_id"], "2601.12345")
                self.assertEqual(r["lineage"]["group_id"], "arxiv:2601.12345")
                self.assertEqual(r["lineage"]["problem_id"], "arxiv:2601.12345")
                self.assertEqual(r["license"], "CC-BY-4.0")
                self.assertEqual(validate_record_schema(r)[0], [])


class TestThreeBucketTierSplitEndToEnd(unittest.TestCase):
    def test_tier_split_three_buckets_clean_dedup_decontam_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ai4s_corpus"
            init_workspace(ws)

            # 1. Tier-1 permissive source (mqt_bench, MIT)
            mqt_dir = ws / "raw" / "train" / "mqt_bench"
            mqt_dir.mkdir(parents=True)
            (mqt_dir / "ghz_indep_3.qasm").write_text(
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n',
                encoding="utf-8",
            )
            (mqt_dir / "qwalk_indep_4.qasm").write_text(
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\n',
                encoding="utf-8",
            )

            # 2. Tier-2 research source (quantum_computing_stackexchange, CC-BY-SA-4.0)
            se_dir = ws / "raw" / "train" / "quantum_computing_stackexchange"
            se_dir.mkdir(parents=True)
            (se_dir / "qa.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "10",
                            "title": "Pauli commutation rules",
                            "question": "Why do Pauli X and Z anticommute on a single qubit?",
                            "answer": "Because XZ = -ZX = -iY directly from their 2x2 matrix representation.",
                            "score": 5,
                        },
                        {
                            "id": "11",
                            "title": "Leaked benchmark question",
                            "question": "Write a cross-framework quantum circuit implementing iterative quantum phase estimation on neutral atom arrays.",
                            "answer": "Use controlled unitary powers and ancilla reset between estimation rounds.",
                            "score": 4,
                        },
                    ]
                ),
                encoding="utf-8",
            )

            # 3. Protected F6 Eval Benchmark (quanbench_plus, eval_only_isolated)
            eval_dir = ws / "raw" / "eval_isolated" / "quanbench_plus"
            eval_dir.mkdir(parents=True)
            (eval_dir / "bench.json").write_text(
                json.dumps(
                    [
                        {
                            "question": "Write a cross-framework quantum circuit implementing iterative quantum phase estimation on neutral atom arrays.",
                            "answer": "Iterative phase estimation requires one ancilla qubit and adaptive phase feedback.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            sources_file = ws / "manifests" / "sources.json"
            sources_file.write_text(
                json.dumps(
                    {
                        "sources": [
                            {
                                "source_id": "mqt_bench",
                                "source_name": "MQT Bench",
                                "split_role": "train_pretrain",
                                "modality": "circuit_qasm",
                                "license": "MIT",
                                "license_tier": "tier_1_permissive_commercial",
                                "raw_path": "raw/train/mqt_bench",
                            },
                            {
                                "source_id": "quantum_computing_stackexchange",
                                "source_name": "QC StackExchange",
                                "split_role": "train_pretrain",
                                "modality": "doc_markdown",
                                "license": "CC-BY-SA-4.0",
                                "license_tier": "tier_2_copyleft_research_review",
                                "raw_path": "raw/train/quantum_computing_stackexchange",
                            },
                            {
                                "source_id": "quanbench_plus",
                                "source_name": "QuanBench+",
                                "split_role": "eval_only_isolated",
                                "modality": "qa_benchmark",
                                "license": "MIT",
                                "raw_path": "raw/eval_isolated/quanbench_plus",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            rc = cli_main(
                [
                    "all",
                    "--workspace",
                    str(ws),
                    "--sources",
                    str(sources_file),
                    "--tier-split",
                    "--compression",
                    "gz",
                ]
            )
            self.assertEqual(rc, 0)

            # Verify exact 3-bucket placement across cleaned -> deduped -> final!
            for stage in ("cleaned", "deduped", "final"):
                self.assertTrue((ws / stage / "train_tier1_permissive" / "mqt_bench" / "records.jsonl.gz").is_file())
                self.assertTrue(
                    (ws / stage / "train_tier2_research" / "quantum_computing_stackexchange" / "records.jsonl.gz").is_file()
                )
                self.assertTrue((ws / stage / "eval_isolated" / "quanbench_plus" / "records.jsonl.gz").is_file())

            # Verify qwalk was excluded in cleaning report
            clean_rep = json.loads((ws / "manifests" / "cleaning_report.json").read_text(encoding="utf-8"))
            self.assertEqual(clean_rep["sources"]["mqt_bench"]["adapter_stats"]["holdout_qwalk_excluded"], 1)

            # Verify leaked Tier-2 StackExchange item was quarantined by decontamination
            decontam_rep = json.loads((ws / "manifests" / "decontamination_report.json").read_text(encoding="utf-8"))
            self.assertEqual(decontam_rep["train_scan_summary"]["contaminated_records"], 1)
            self.assertEqual(decontam_rep["train_scan_summary"]["clean_records"], 2)

            # Verify final validation passed 100%
            val_rep = json.loads((ws / "manifests" / "validation_report.json").read_text(encoding="utf-8"))
            self.assertTrue(val_rep["passed"], f"Validation errors: {val_rep['errors']}")
            self.assertEqual(val_rep["counts"]["train_records"], 2)
            self.assertEqual(val_rep["counts"]["eval_isolated_records"], 1)
            stats = json.loads((ws / "manifests" / "corpus_stats.json").read_text(encoding="utf-8"))
            self.assertIn("by_tier_bucket", stats["train"]["distributions"])
            self.assertIn("train_tier1_permissive", stats["train"]["distributions"]["by_tier_bucket"])
            self.assertIn("train_tier2_research", stats["train"]["distributions"]["by_tier_bucket"])


class TestVerifierP0P1AndCollectorRegressions(unittest.TestCase):
    def test_p0_1_raw_path_resolution_flat_vs_eval_and_missing_dir_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            # Collector writes train source to flat `raw/mqt_bench/` while catalog says `raw/train/mqt_bench`
            (ws / "raw" / "mqt_bench").mkdir(parents=True)
            cfg_train = _cfg("mqt_bench", raw_path="raw/train/mqt_bench")
            self.assertEqual(cfg_train.resolve_raw_path(ws), ws / "raw" / "mqt_bench")

            # Eval source MUST NEVER resolve to flat `raw/<sid>`, ONLY `raw/eval_isolated/<sid>`
            (ws / "raw" / "quanbench_plus").mkdir(parents=True)
            (ws / "raw" / "eval_isolated" / "quanbench_plus").mkdir(parents=True)
            cfg_eval = _cfg("quanbench_plus", split_role="eval_only_isolated", raw_path="raw/quanbench_plus")
            self.assertEqual(cfg_eval.resolve_raw_path(ws), ws / "raw" / "eval_isolated" / "quanbench_plus")

            # Missing raw dir on a custom adapter MUST record `raw_path_not_found`, not silent 0/0
            res_missing, meta_missing = clean_source_with_adapter(ws / "raw" / "does_not_exist", _cfg("mqt_bench"))
            self.assertEqual(res_missing.records, [])
            self.assertEqual(len(res_missing.rejected), 1)
            self.assertEqual(res_missing.rejected[0]["reason"], "raw_path_not_found")
            self.assertEqual(meta_missing["error"], "raw_path_not_found")

            # Auto-discovery discovers flat `raw/<sid>/` and skips reserved split dir names
            (ws / "raw" / "train").mkdir(parents=True, exist_ok=True)
            auto = load_sources_config(None, ws)
            auto_ids = {s.source_id for s in auto}
            self.assertIn("mqt_bench", auto_ids)
            self.assertIn("quanbench_plus", auto_ids)
            self.assertNotIn("train", auto_ids)
            self.assertNotIn("eval_isolated", auto_ids)

    def test_p0_2_parquet_in_eval_isolated_and_skip_provenance_json(self) -> None:
        class _FakeBatch:
            def __init__(self, rows: List[Dict[str, Any]]) -> None:
                self._rows = rows

            def to_pylist(self) -> List[Dict[str, Any]]:
                return self._rows

        class _FakeParquetFile:
            def __init__(self, _path: Path) -> None:
                pass

            def iter_batches(self, batch_size: int = 2048) -> Any:
                yield _FakeBatch(
                    [
                        {"question": "What is the trace of a density matrix?", "answer": "The trace is always equal to 1."},
                        {"instruction": "Explain SWAP decomposition.", "output": "Three alternating CNOT gates implement SWAP."},
                    ]
                )

        fake_pa = types.ModuleType("pyarrow")
        fake_pq = types.ModuleType("pyarrow.parquet")
        fake_pq.ParquetFile = _FakeParquetFile  # type: ignore[attr-defined]
        fake_pa.parquet = fake_pq  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "raw" / "eval_isolated" / "general_antiforgetting_eval_suite"
            eval_dir.mkdir(parents=True)
            (eval_dir / "provenance.json").write_text(json.dumps({"source_id": "general_antiforgetting_eval_suite"}), encoding="utf-8")
            (eval_dir / "mmlu_pro.parquet").write_bytes(b"PAR1")

            cfg = _cfg(
                "general_antiforgetting_eval_suite",
                split_role="eval_only_isolated",
                modality="qa_benchmark",
                raw_path=str(eval_dir),
            )
            with mock.patch.dict(sys.modules, {"pyarrow": fake_pa, "pyarrow.parquet": fake_pq}):
                res, _ = clean_source_with_adapter(eval_dir, cfg)
            self.assertEqual(len(res.records), 2)
            # Ensure provenance.json was skipped and NOT ingested as eval benchmark record
            for r in res.records:
                self.assertNotIn("provenance.json", r["lineage"]["source_path"])
                self.assertEqual(validate_record_schema(r)[0], [])

            # Also verify adapt_neura_parse honors `include_test_split=True` & instruction+output fallback
            np_dir = Path(tmp) / "neura"
            (np_dir / "data").mkdir(parents=True)
            (np_dir / "data" / "test-00000-of-00001.parquet").write_bytes(b"PAR1")
            np_cfg = _cfg(
                "neura_parse_quantum_v3_1_0",
                modality="structured_data",
                license="CC-BY-4.0",
                extra_options={"include_test_split": True, "min_chars": 10},
            )
            with mock.patch.dict(sys.modules, {"pyarrow": fake_pa, "pyarrow.parquet": fake_pq}):
                np_res, np_stats = clean_source_with_adapter(np_dir, np_cfg)
            self.assertEqual(np_stats["test_split_files_excluded"], 0)
            self.assertEqual(len(np_res.records), 2)

    def test_p0_3_qasm_no_false_positive_and_compact_decontam_and_lsh(self) -> None:
        from pipeline.dedup_decontam import ContaminationIndex, MinHashLSH, deduplicate_exact, extract_shingle_hashes
        from tests.test_pipeline import _sample_record

        # Exact verifier repro: distinct 4q Grover vs 4q QAOA sharing identical QASM header & H-init
        grover_4q = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\ncreg c[4];\n'
            "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
            "x q[0];\nx q[1];\nx q[2];\nx q[3];\n"
            "h q[3];\nccx q[0], q[1], q[2];\ncx q[2], q[3];\nh q[3];\n"
        )
        qaoa_4q = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\ncreg c[4];\n'
            "h q[0];\nh q[1];\nh q[2];\nh q[3];\n"
            "cx q[0], q[1];\nrz(0.72) q[1];\ncx q[0], q[1];\n"
            "cx q[2], q[3];\nrz(0.72) q[3];\ncx q[2], q[3];\n"
            "rx(0.41) q[0];\nrx(0.41) q[1];\n"
        )
        eval_qaoa = _sample_record(
            qaoa_4q,
            source_id="qcircuitbench",
            split_role="eval_only_isolated",
            modality="circuit_qasm",
            language="openqasm2",
            source_path="qaoa_4q.qasm",
        )
        eval_short = _sample_record(
            "compute exact stabilizer rank for magic state",
            source_id="quanbench_plus",
            split_role="eval_only_isolated",
            modality="qa_benchmark",
            source_path="short_q.json",
        )
        idx = ContaminationIndex(ngram_size=13, min_ngram_hits=1)
        idx.add_eval_record(eval_qaoa)
        idx.add_eval_record(eval_short)

        # Distinct 4q Grover MUST NOT be falsely quarantined!
        train_grover = _sample_record(
            grover_4q, source_id="mqt_bench", modality="circuit_qasm", language="openqasm2", source_path="grover_4q.qasm"
        )
        self.assertIsNone(idx.check_train_record(train_grover))

        # Renamed-register copy of 4q QAOA MUST still be caught via canonical_qasm_fingerprint!
        qaoa_renamed = qaoa_4q.replace("qreg q[4];", "qreg qubits[4];").replace("q[", "qubits[")
        train_qaoa_leak = _sample_record(
            qaoa_renamed, source_id="mqt_bench", modality="circuit_qasm", language="openqasm2", source_path="leak.qasm"
        )
        hit_qaoa = idx.check_train_record(train_qaoa_leak)
        self.assertIsNotNone(hit_qaoa)
        assert hit_qaoa is not None
        self.assertIn("canonical_qasm_fingerprint", hit_qaoa.match_types)

        # Short 7-token span embedded in a longer doc caught via O(1) prefix lookup!
        train_short_leak = _sample_record(
            "In fault-tolerant compilation we often compute exact stabilizer rank for magic state distillation protocols.",
            source_id="docs",
            source_path="short_leak.md",
        )
        hit_short = idx.check_train_record(train_short_leak)
        self.assertIsNotNone(hit_short)

        # Adapter prefix `# [...]` stripped in exact dedup
        r_pref = _sample_record("# [sdk: qiskit==2.x]\n# File: a.py\ndef foo(x):\n    return x + 1\n", source_id="a", modality="code")
        r_plain = _sample_record("# File: b.py\ndef foo(x):\n    return x + 1\n", source_id="b", modality="code")
        ex_res = deduplicate_exact([r_pref, r_plain])
        self.assertEqual(len(ex_res.kept_records), 1)
        self.assertEqual(ex_res.cross_source_count, 1)

        # MinHashLSH respects max_bucket_size and default signature Jaccard (verify_exact_jaccard=False)
        lsh = MinHashLSH(num_perm=128, threshold=0.95, verify_exact_jaccard=False, max_bucket_size=2)
        for i in range(5):
            sh = extract_shingle_hashes(f"shared boilerplate prefix alpha beta gamma delta epsilon doc {i} unique tail {i*17}", 5)
            lsh.query_and_insert(f"id_{i}", "src", sh)
        for band_dict in lsh._buckets:
            for bkt in band_dict.values():
                self.assertLessEqual(len(bkt), 2)

    def test_p1_4_and_p1_7_tier_split_ambiguous_default_only_and_skip_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            (ws / "raw" / "src_t1").mkdir(parents=True)
            (ws / "raw" / "src_t1" / "a.py").write_text("def alpha_fn(x):\n    return x * 2\n", encoding="utf-8")
            (ws / "raw" / "src_t2").mkdir(parents=True)
            (ws / "raw" / "src_t2" / "b.md").write_text("# Tier-2 Research Note\n\nDetailed quantum compilation derivations here.\n", encoding="utf-8")

            cat_path = ws / "manifests" / "mini_catalog.json"
            cat_path.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "source_id": "src_t1",
                                "source_name": "Source T1",
                                "classification": "included_train",
                                "license": "MIT",
                                "license_tier": "tier_1_permissive_commercial",
                                "modality": "code",
                            },
                            {
                                "source_id": "src_t2",
                                "source_name": "Source T2",
                                "classification": "ambiguous",
                                "license": "CC-BY-SA-4.0",
                                "license_tier": "tier_2_copyleft_research_review",
                                "modality": "doc_markdown",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 1. `--tier-split --exclude-ambiguous` skips src_t2 and logs skipped_ambiguous_sources
            rc1 = cli_main(["clean", "--workspace", str(ws), "--sources", str(cat_path), "--tier-split", "--exclude-ambiguous"])
            self.assertEqual(rc1, 0)
            rep1 = json.loads((ws / "manifests" / "cleaning_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep1["summary"]["skipped_ambiguous_sources"], ["src_t2"])
            self.assertIn("src_t1", rep1["sources"])
            self.assertNotIn("src_t2", rep1["sources"])

            # 2. `--tier-split --only src_t2` includes ambiguous by default AND merges into existing report!
            rc2 = cli_main(["clean", "--workspace", str(ws), "--sources", str(cat_path), "--tier-split", "--only", "src_t2"])
            self.assertEqual(rc2, 0)
            rep2 = json.loads((ws / "manifests" / "cleaning_report.json").read_text(encoding="utf-8"))
            self.assertIn("src_t1", rep2["sources"])
            self.assertIn("src_t2", rep2["sources"])
            self.assertEqual(rep2["sources"]["src_t2"]["split_dir"], "train_tier2_research")

            # 3. `--tier-split --skip-existing` skips both already-verified sources
            rc3 = cli_main(["clean", "--workspace", str(ws), "--sources", str(cat_path), "--tier-split", "--skip-existing"])
            self.assertEqual(rc3, 0)
            rep3 = json.loads((ws / "manifests" / "cleaning_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep3["summary"]["sources_skipped_existing"], 2)

    def test_p1_5_openqasm_nested_parentheses_and_skeleton_hash(self) -> None:
        from pipeline.cleaners import parse_qasm

        qasm_nested = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            "qubit[2] q;\nbit[2] c;\n"
            "ry(2*acos(sqrt(1/3))) q[0];\n"
            "u3(pi/2, 0, -(pi/4)) q[1];\n"
            "pow(2*(1+1)) @ rz(pi/8) q[0];\n"
            "if ((c[0] == 1)) x q[1];\n"
        )
        _, meta = parse_qasm(qasm_nested)
        self.assertTrue(meta["syntax_valid"], f"Unexpected syntax errors: {meta['syntax_errors']}")
        self.assertEqual(meta["gate_counts"]["ry"], 1)
        self.assertEqual(meta["gate_counts"]["u3"], 1)
        self.assertEqual(meta["gate_counts"]["pow(2*(1+1))@rz"], 1)
        self.assertEqual(meta["gate_counts"]["x"], 1)

        # Skeleton hash must strip nested parens identically for different angle values
        h1, s1 = compute_qasm_skeleton_hash("OPENQASM 2.0;\nqreg q[2];\nry(2*acos(sqrt(1/3))) q[0];\ncx q[0], q[1];\n")
        h2, s2 = compute_qasm_skeleton_hash("OPENQASM 2.0;\nqreg q[2];\nry(0.9553) q[0];\ncx q[0], q[1];\n")
        self.assertEqual(h1, h2, f"Skeletons differed: {s1!r} vs {s2!r}")

    def test_p1_6_license_tier_classifier_and_validator_qwalk_tier1_orphan_guards(self) -> None:
        from pipeline.common import AtomicJsonlWriter, write_provenance_manifest
        from tests.test_pipeline import _sample_record

        # Parenthetical & composite Tier-1 permissive license strings
        for lic in (
            "BSD-3-Clause-LBNL",
            "BSD-3-Clause (Battelle Memorial Institute)",
            "CC-BY-4.0 (data) / MIT (tools)",
            "Apache-2.0 (OpenQASM) / Community-Spec-1.0 + MIT (QIR)",
            "Apache-2.0 WITH LLVM-exception",
        ):
            self.assertEqual(classify_license_tier(lic), "tier1_permissive", f"Expected tier1 for {lic!r}")

        for lic in ("CC-BY-SA-4.0", "AGPL-3.0", "arXiv-nonexclusive-distrib-1.0", "UNKNOWN", "CC-BY-NC-ND-4.0"):
            self.assertEqual(classify_license_tier(lic), "tier2_research", f"Expected tier2 for {lic!r}")

        # Validator catches qwalk H01, Tier-1 license violation, and orphan F6 shard in train!
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            t1_dir = ws / "final" / "train_tier1_permissive" / "bad_src"
            t1_dir.mkdir(parents=True)
            r_qwalk = _sample_record(
                'OPENQASM 2.0;\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n',
                source_id="bad_src",
                modality="circuit_qasm",
                source_path="qwalk_indep_2.qasm",
                license_name="CC-BY-SA-4.0",
            )
            shard = t1_dir / "records.jsonl"
            with AtomicJsonlWriter(shard) as w:
                w.write(r_qwalk)
            assert w.stats is not None
            write_provenance_manifest(
                t1_dir,
                stage="final",
                source_meta={"source_id": "bad_src"},
                files=[{"filename": "records.jsonl", "record_count": 1, "byte_size": w.stats.byte_size, "sha256": w.stats.sha256}],
                counts={"record_count": 1},
            )
            # Also drop an orphan shard containing a protected F6 source_id inside train/
            orphan_dir = ws / "final" / "train" / "orphan_eval"
            orphan_dir.mkdir(parents=True)
            r_orphan = _sample_record("Orphan leaked F6 eval record.", source_id="qiskit_humaneval", source_path="t.py")
            with AtomicJsonlWriter(orphan_dir / "records.jsonl") as ow:
                ow.write(r_orphan)

            val = validate_workspace(ws, stage="final")
            self.assertFalse(val["passed"])
            self.assertFalse(val["checks"]["zero_holdout_qwalk"])
            self.assertFalse(val["checks"]["tier1_license_compliance"])
            self.assertFalse(val["checks"]["split_isolation"])

    def test_p1_8_and_collector_22_subrepo_commits_qpanda_arxiv_feynman_hamlib_zip_qaoakit_txt(self) -> None:
        import gzip
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Multi-repo per-subrepo git commit + QPanda-2 hyphen detection (using verified Apache-2.0 subrepos)
            qp_root = root / "originq_qpanda2_qpanda3"
            (qp_root / "QPanda-2" / ".git" / "refs" / "heads").mkdir(parents=True)
            (qp_root / "QPanda-2" / ".git" / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
            (qp_root / "QPanda-2" / ".git" / "refs" / "heads" / "master").write_text("1" * 40 + "\n", encoding="utf-8")
            (qp_root / "QPanda-2" / "core.cpp").write_text("int run_qpanda_circuit(int n) { return n + 1; }\n", encoding="utf-8")
            (qp_root / "QPanda3-doc" / ".git").mkdir(parents=True)
            (qp_root / "QPanda3-doc" / ".git" / "HEAD").write_text("2" * 40 + "\n", encoding="utf-8")
            (qp_root / "QPanda3-doc" / "demo.py").write_text("def run_demo():\n    return 'pyqpanda3 ok'\n", encoding="utf-8")

            qp_res, qp_stats = clean_source_with_adapter(qp_root, _cfg("originq_qpanda2_qpanda3", commit=None))
            self.assertEqual(qp_stats["version_counts"], {"qpanda2": 1, "qpanda3": 1})
            by_rel = {r["lineage"]["source_path"]: r for r in qp_res.records}
            self.assertEqual(by_rel["QPanda-2/core.cpp"]["lineage"]["commit"], "1" * 40)
            self.assertEqual(by_rel["QPanda3-doc/demo.py"]["lineage"]["commit"], "2" * 40)

            # 2. Feynman `.t` directive + multi-arg `Z` (`cz`/`ccz`) + `R(pi/4)`
            qc_adv = ".v a b c\n.i a b c\n.o a b c\n.t 3\nBEGIN\nZ a b\nZ a b c\nR(pi/4) a\nEND\n"
            qasm_adv, _, ferr = parse_feynman_qc_to_qasm2(qc_adv)
            self.assertIsNone(ferr)
            assert qasm_adv is not None
            self.assertIn("cz q[0], q[1];", qasm_adv)
            self.assertIn("ccz q[0], q[1], q[2];", qasm_adv)
            self.assertIn("rz(pi/4) q[0];", qasm_adv)

            # 3. arXiv `papers_meta.jsonl` + `license_url` mapping (and excluding papers_meta.jsonl from records)
            ax_root = root / "arxiv"
            ax_root.mkdir()
            (ax_root / "provenance.json").write_text('{"source_id": "arxiv"}', encoding="utf-8")
            (ax_root / "papers_meta.jsonl").write_text(
                json.dumps({"arxiv_id": "2603.11111", "license_url": "http://creativecommons.org/licenses/by/4.0/"}) + "\n"
                + json.dumps({"arxiv_id": "2603.22222", "license_url": "http://creativecommons.org/licenses/by-nc-nd/4.0/"}) + "\n",
                encoding="utf-8",
            )
            (ax_root / "2603.11111.tex").write_text(
                "\\begin{document}\nNeutral atom routing achieves logarithmic depth via dynamic AOD shuttling.\n\\end{document}\n",
                encoding="utf-8",
            )
            (ax_root / "2603.22222.tex").write_text(
                "\\begin{document}\nRestricted license paper that must be rejected.\n\\end{document}\n",
                encoding="utf-8",
            )
            ax_res, ax_stats = clean_source_with_adapter(ax_root, _cfg("arxiv_quant_ph_compilation_papers", modality="paper_latex"))
            self.assertEqual(ax_stats["records_kept"], 1)
            self.assertEqual(ax_stats["rejected_disallowed_license"], 1)
            self.assertEqual(ax_res.records[0]["license"], "CC-BY-4.0")
            self.assertEqual(ax_res.records[0]["lineage"]["group_id"], "arxiv:2603.11111")

            # 4. PennyLane Demos skips `conf.py` & `tests/test_helper.py`
            pl_root = root / "pl_demos"
            (pl_root / "tests").mkdir(parents=True)
            (pl_root / "demonstrations").mkdir()
            (pl_root / "conf.py").write_text("project = 'PennyLane'\n", encoding="utf-8")
            (pl_root / "tests" / "test_helper.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
            (pl_root / "demonstrations" / "tutorial_qaoa.py").write_text(
                'r"""QAOA Demo :math:`H_C`"""\n# %%\n# Intro\nx = 1\n', encoding="utf-8"
            )
            pl_res, pl_stats = clean_source_with_adapter(pl_root, _cfg("pennylane_official_demos"))
            self.assertEqual(len(pl_res.records), 1)
            self.assertGreaterEqual(pl_stats["skipped_non_tutorials"], 2)

            # 5. HamLib `.zip`-wrapped `.hdf5` archive (per collector-circuits #22)
            hl_root = root / "hamlib_zip"
            hl_root.mkdir()
            zpath = hl_root / "tfim.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("tfim.hdf5", b"fake-hdf5-inside-zip")

            class _FakeDS:
                def __init__(self, b: bytes) -> None:
                    self._b = b
                    self.attrs = {"family": "TFIM"}

                def __getitem__(self, _idx: Any) -> bytes:
                    return self._b

            class _FakeH5:
                def __init__(self, _p: Path, _m: str) -> None:
                    pass

                def __enter__(self) -> "_FakeH5":
                    return self

                def __exit__(self, *a: Any) -> None:
                    pass

                def visititems(self, fn: Any) -> None:
                    fn("graph_4", _FakeDS(b"(-1.0) [Z0 Z1] + (0.5) [X0]"))

            fake_h5py = types.ModuleType("h5py")
            fake_h5py.Dataset = _FakeDS  # type: ignore[attr-defined]
            fake_h5py.File = _FakeH5  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"h5py": fake_h5py}):
                hl_res, hl_stats = clean_source_with_adapter(hl_root, _cfg("hamlib", modality="circuit_qasm"))
            self.assertEqual(hl_stats["zip_archives_read"], 1)
            self.assertEqual(hl_stats["hamiltonians_expanded"], 1)
            self.assertIn("tfim.zip!tfim.hdf5::graph_4", hl_res.records[0]["lineage"]["source_path"])

            # 6. QAOAKit `.json.gz` + `Results/p=1/n=4_p=1.txt` paired with `Graphs/graph4c.txt` (graph6!)
            qa_root = root / "qaoakit_real"
            (qa_root / "qaoa-dataset-version1" / "Results" / "p=1").mkdir(parents=True)
            (qa_root / "qaoa-dataset-version1" / "Graphs").mkdir(parents=True)
            # Graph6 "C~" is K_4 (complete graph on 4 vertices); "CR" is C_4 cycle
            (qa_root / "qaoa-dataset-version1" / "Graphs" / "graph4c.txt").write_text("CR\n", encoding="utf-8")
            (qa_root / "qaoa-dataset-version1" / "Results" / "p=1" / "n=4_p=1.txt").write_text(
                "graph_idx C_true gamma_1 beta_1\n0 4.0 0.3927 0.1963\n",
                encoding="utf-8",
            )
            with gzip.open(qa_root / "extra.json.gz", "wt", encoding="utf-8") as gz:
                json.dump([{"n_nodes": 3, "edges": [[0, 1], [1, 2]], "p": 1, "gamma": [0.4], "beta": [0.2]}], gz)

            qa_res, qa_stats = clean_source_with_adapter(qa_root, _cfg("qaoakit", modality="structured_data"))
            self.assertEqual(qa_stats["kept_records"], 2)
            self.assertEqual(qa_stats["circuits_synthesized"], 2)
            for r in qa_res.records:
                self.assertIn("OPENQASM 2.0;", r["structured"]["openqasm2"])
                self.assertEqual(validate_record_schema(r)[0], [])

    def test_reverify_25_qpanda_tier1_license_and_skill_quarantine(self) -> None:
        catalog_path = REPO_ROOT / "catalog" / "notion_catalog.json"
        if not catalog_path.is_file():
            self.skipTest("catalog/notion_catalog.json not present")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)
            qp = ws / "raw" / "originq_qpanda2_qpanda3"
            (qp / "QPanda-2").mkdir(parents=True)
            (qp / "QPanda3-doc").mkdir(parents=True)
            (qp / "pyqpanda3-skill").mkdir(parents=True)
            (qp / "QPanda-2" / "circuit.cpp").write_text("int build_qprog(int n) { return n * 2; }\n", encoding="utf-8")
            (qp / "QPanda3-doc" / "guide.md").write_text("# QPanda3 Guide\n\nBuild quantum circuits with pyqpanda3 cleanly.\n", encoding="utf-8")
            (qp / "pyqpanda3-skill" / "skill.py").write_text("def run_skill():\n    return 'unlicensed skill repo'\n", encoding="utf-8")

            rep = run_clean_stage(
                ws,
                sources_path=catalog_path,
                tier_split=True,
                only_sources=["originq_qpanda2_qpanda3"],
            )
            src_info = rep["sources"]["originq_qpanda2_qpanda3"]
            self.assertEqual(src_info["split_dir"], "train_tier1_permissive")
            self.assertEqual(src_info["record_count"], 2)
            self.assertEqual(src_info["adapter_stats"]["unlicensed_skill_rejected"], 1)

            val = validate_workspace(ws, stage="cleaned")
            self.assertTrue(val["passed"], f"Validation failed: {val['errors']}")
            self.assertTrue(val["checks"]["tier1_license_compliance"])

    def test_reverify_25_universal_qwalk_block_and_compiler_code_allowed(self) -> None:
        valid_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n'
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            init_workspace(ws)

            # 1. NWQBench qwalk_n3.qasm MUST be blocked while ghz_n3.qasm is kept
            nwq = ws / "raw" / "nwqbench"
            nwq.mkdir(parents=True)
            (nwq / "qwalk_n3.qasm").write_text(valid_qasm, encoding="utf-8")
            (nwq / "ghz_n3.qasm").write_text(valid_qasm, encoding="utf-8")
            res_nwq, stats_nwq = clean_source_with_adapter(nwq, _cfg("nwqbench", modality="circuit_qasm"))
            self.assertEqual(len(res_nwq.records), 1)
            self.assertEqual(res_nwq.records[0]["lineage"]["source_path"], "ghz_n3.qasm")
            self.assertEqual(stats_nwq["holdout_qwalk_excluded"], 1)

            # 2. Generic training QASM source also blocks qwalk via clean_qasm_text
            gen = ws / "raw" / "custom_qasm_src"
            gen.mkdir(parents=True)
            (gen / "qwalk_custom.qasm").write_text(valid_qasm, encoding="utf-8")
            res_gen, _ = clean_source_with_adapter(gen, _cfg("custom_qasm_src", modality="circuit_qasm"))
            self.assertEqual(len(res_gen.records), 0)
            self.assertEqual(res_gen.rejected[0]["reason"], "holdout_qwalk_h01")

            # 3. Compiler code repo containing `tests/test_qwalk.py` MUST NOT false-trigger validate_workspace!
            qcore = ws / "raw" / "ibm_qiskit_core" / "tests"
            qcore.mkdir(parents=True)
            (qcore / "test_qwalk.py").write_text(
                "def test_qwalk_unitary():\n    '''Unit test for quantum walk compiler pass.'''\n    assert 2 + 2 == 4\n",
                encoding="utf-8",
            )
            sources_file = ws / "manifests" / "s.json"
            sources_file.write_text(
                json.dumps(
                    {
                        "sources": [
                            {"source_id": "nwqbench", "source_name": "NWQBench", "modality": "circuit_qasm", "license": "BSD-3-Clause"},
                            {"source_id": "ibm_qiskit_core", "source_name": "Qiskit", "modality": "code", "license": "Apache-2.0"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            run_clean_stage(ws, sources_path=sources_file, tier_split=True)
            val = validate_workspace(ws, stage="cleaned")
            self.assertTrue(val["passed"], f"Validation failed: {val['errors']}")
            self.assertTrue(val["checks"]["zero_holdout_qwalk"])

    def test_reverify_25_hamlib_lazy_hdf5_skips_numeric_and_oversized_and_stops_early(self) -> None:
        class _FakeDType:
            def __init__(self, kind: str) -> None:
                self.kind = kind

        class _LazyDS:
            def __init__(self, payload: Any, kind: str = "S", nbytes: int = 100, forbid_read: bool = False) -> None:
                self._payload = payload
                self.dtype = _FakeDType(kind)
                self.nbytes = nbytes
                self.attrs = {"kind": kind}
                self._forbid = forbid_read
                self.was_read = False

            def __getitem__(self, _idx: Any) -> Any:
                if self._forbid:
                    raise AssertionError("Lazy HDF5 iterator must NOT read skipped or post-cap datasets!")
                self.was_read = True
                return self._payload

        ds_numeric = _LazyDS([1.0, 2.0, 3.0], kind="f", nbytes=24, forbid_read=True)
        ds_giant = _LazyDS(b"huge", kind="S", nbytes=50 * 1024 * 1024, forbid_read=True)
        ds_ok1 = _LazyDS(b"(-1.0) [Z0 Z1] + (0.5) [X0]", kind="S", nbytes=64)
        ds_ok2 = _LazyDS(b"(0.8) [X0 X1] + (-0.3) [Z1]", kind="S", nbytes=64)
        ds_post_cap = _LazyDS(b"(0.7) [Z0 Z2]", kind="S", nbytes=64, forbid_read=True)

        class _FakeGroup(dict):
            pass

        class _FakeH5File(_FakeGroup):
            def __init__(self, _p: Path, _m: str) -> None:
                super().__init__(
                    {
                        "0_numeric": ds_numeric,
                        "1_giant": ds_giant,
                        "2_ok1": ds_ok1,
                        "3_ok2": ds_ok2,
                        "4_post_cap": ds_post_cap,
                    }
                )

            def __enter__(self) -> "_FakeH5File":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

        fake_h5py = types.ModuleType("h5py")
        fake_h5py.Dataset = _LazyDS  # type: ignore[attr-defined]
        fake_h5py.File = _FakeH5File  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "chem.hdf5").write_bytes(b"HDF5")
            cfg = _cfg(
                "hamlib",
                modality="circuit_qasm",
                extra_options={"max_hamiltonians_per_file": 2, "max_dataset_bytes": 1024 * 1024},
            )
            with mock.patch.dict(sys.modules, {"h5py": fake_h5py}):
                res, stats = clean_source_with_adapter(Path(tmp), cfg)
            self.assertEqual(stats["hamiltonians_expanded"], 2)
            self.assertTrue(ds_ok1.was_read and ds_ok2.was_read)
            self.assertFalse(ds_numeric.was_read)
            self.assertFalse(ds_giant.was_read)
            self.assertFalse(ds_post_cap.was_read)

    def test_reverify_27_livecodebench_strips_giant_private_test_cases(self) -> None:
        giant_b64 = "eJxL" + ("A" * 120000)
        row = {
            "question_title": "Minimum Cost Quantum Path",
            "question_content": "Given a weighted DAG of gates, return the minimum depth path across all nodes.",
            "starter_code": "class Solution:\n    def minPath(self, edges: list[list[int]]) -> int:\n        pass",
            "public_test_cases": "[{\"input\": \"[[0,1]]\", \"output\": \"1\"}]",
            "private_test_cases": giant_b64,
        }
        with tempfile.TemporaryDirectory() as tmp:
            lcb_dir = Path(tmp) / "raw" / "eval_isolated" / "general_antiforgetting_eval_suite" / "livecodebench"
            lcb_dir.mkdir(parents=True)
            (lcb_dir / "test.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            cfg = _cfg(
                "general_antiforgetting_eval_suite",
                split_role="eval_only_isolated",
                modality="qa_benchmark",
                raw_path=str(lcb_dir.parent),
            )
            res, _ = clean_source_with_adapter(lcb_dir.parent, cfg)
            self.assertEqual(len(res.records), 1)
            rec = res.records[0]
            self.assertLess(len(rec["text"]), 4096)
            self.assertNotIn("AAAAA" * 100, rec["text"])
            self.assertIn("Minimum Cost Quantum Path", rec["text"])
            self.assertIn("def minPath", rec["text"])
            self.assertTrue(str(rec["structured"]["private_test_cases"]).startswith("[OMITTED_BLOB:"))
            self.assertGreaterEqual(rec["quality_signals"]["table_meta"]["omitted_or_truncated_blobs"], 1)
            self.assertEqual(validate_record_schema(rec)[0], [])

    def test_slice_c_preflight_compatibility_all_six_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. mnisq_circuits: .jsonl with `qasm` + `label`/`fidelity` + fast-path skeleton cap
            mn = root / "mnisq_circuits"
            mn.mkdir()
            (mn / "provenance.json").write_text('{"source_id": "mnisq_circuits"}', encoding="utf-8")
            with open(mn / "base_test_mnist.jsonl", "w", encoding="utf-8") as f:
                for i in range(6):
                    q = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nu({0.1+i*0.05:.3f},0.2,0.3) q[0];\ncx q[0],q[1];\n'
                    f.write(json.dumps({"id": f"m_{i}", "subset": "mnist", "label": str(i), "fidelity": 0.95, "qasm": q}) + "\n")
            mn_res, mn_stats = clean_source_with_adapter(
                mn, _cfg("mnisq_circuits", modality="circuit_qasm", extra_options={"max_per_skeleton": 2})
            )
            self.assertEqual(mn_stats["kept_records"], 2)
            self.assertEqual(mn_stats["capped_rejected"], 4)
            self.assertEqual(mn_res.records[0]["structured"]["mnisq_meta"]["subset"], "mnist")

            # 2. quantum_computing_stackexchange: BOTH qa_pairs.jsonl AND data/*.parquet -> NO double-ingestion!
            se = root / "quantum_computing_stackexchange"
            (se / "data").mkdir(parents=True)
            (se / "provenance.json").write_text('{"source_id": "quantum_computing_stackexchange"}', encoding="utf-8")
            (se / "data" / "train.parquet").write_bytes(b"PAR1-should-not-be-read-when-qa-pairs-exists")
            (se / "qa_pairs.jsonl").write_text(
                json.dumps(
                    {
                        "id": "qcse_1_a1",
                        "question_id": "1",
                        "title": "Turing machine simulating quantum computer",
                        "question": "<p>Can a classical Turing machine simulate a quantum computer?</p>",
                        "answer": "<p>Yes, in exponential time via matrix multiplication of statevectors.</p>",
                        "question_score": 2,
                        "answer_score": 2,
                        "score": 2,
                        "tags": ["quantum-computing"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            se_res, se_stats = clean_source_with_adapter(se, _cfg("quantum_computing_stackexchange", modality="doc_markdown", license="CC-BY-SA-4.0"))
            self.assertEqual(se_stats["qa_pairs_kept"], 1)
            self.assertEqual(se_stats["skipped_duplicate_format_files"], 1)

            # 3. pennylane_official_demos: demonstrations_v2/<demo>/demo.py matched, lib/ skipped, .. related:: stripped
            pl = root / "pennylane_official_demos"
            (pl / "demonstrations_v2" / "exploring_trotterization").mkdir(parents=True)
            (pl / "lib" / "demo").mkdir(parents=True)
            (pl / "lib" / "demo" / "helper.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
            (pl / "demonstrations_v2" / "exploring_trotterization" / "demo.py").write_text(
                'r"""\nTrotterization\n==============\n\n.. related::\n\n   tutorial_vqe VQE\n\n'
                'We simulate :math:`e^{-iHt}` using product formulas.\n"""\nimport pennylane as qml\nx = 1\n',
                encoding="utf-8",
            )
            pl_res, pl_stats = clean_source_with_adapter(pl, _cfg("pennylane_official_demos"))
            self.assertEqual(pl_stats["tutorials_parsed"], 1)
            self.assertGreaterEqual(pl_stats["skipped_non_tutorials"], 1)
            self.assertNotIn(".. related::", pl_res.records[0]["text"])
            self.assertIn("$e^{-iHt}$", pl_res.records[0]["text"])

            # 4. qiskit_transpiler_migration_docs: rejects docs/api/qiskit/0.46 & 1.3, keeps docs/qiskit, docs/guides, docs/api/qiskit/2.5
            qd = root / "qiskit_transpiler_migration_docs"
            for sub in ("docs/api/qiskit/0.46", "docs/api/qiskit/1.3", "docs/api/qiskit/2.5", "docs/qiskit", "docs/guides"):
                (qd / sub).mkdir(parents=True)
            (qd / "docs/api/qiskit/0.46/old.mdx").write_text("# Old 0.46 API\n\nLegacy circuit docs for 0.46 release.\n", encoding="utf-8")
            (qd / "docs/api/qiskit/1.3/v1.mdx").write_text("# Old 1.3 API\n\nLegacy circuit docs for 1.3 release.\n", encoding="utf-8")
            (qd / "docs/api/qiskit/2.5/transpile.mdx").write_text("# Qiskit 2.5 Transpile\n\nUse generate_preset_pass_manager in Qiskit 2.x.\n", encoding="utf-8")
            (qd / "docs/qiskit/passes.mdx").write_text("# Transpiler Passes\n\nCustom pass manager stages for circuit optimization.\n", encoding="utf-8")
            (qd / "docs/guides/intro.mdx").write_text("# Guides Intro\n\nGetting started with Qiskit 2.x primitives and transpiler.\n", encoding="utf-8")
            qd_res, qd_stats = clean_source_with_adapter(qd, _cfg("qiskit_transpiler_migration_docs", modality="doc_markdown"))
            self.assertEqual(qd_stats["rejected_legacy_version_docs"], 2)
            self.assertEqual(qd_stats["kept_records"], 3)
            kept_rels = {r["lineage"]["source_path"] for r in qd_res.records}
            self.assertEqual(kept_rels, {"docs/api/qiskit/2.5/transpile.mdx", "docs/qiskit/passes.mdx", "docs/guides/intro.mdx"})

            # 5. neura_parse_quantum_v3_1_0: all 6 record_types formatted cleanly without null-key JSON dumps
            np_dir = root / "neura_parse_quantum_v3_1_0" / "data"
            np_dir.mkdir(parents=True)
            np_rows = [
                {
                    "id": "np-concept",
                    "record_type": "concept",
                    "term": "Solovay-Kitaev theorem",
                    "definition": "Approximates arbitrary SU(2) gates in polylogarithmic depth over a universal finite set.",
                    "formulas": [r"O(\log^c(1/\epsilon))"],
                    "text": None,
                    "prompt": None,
                    "source_url": "https://openqasm.com/",
                    "license": "CC-BY-4.0",
                },
                {
                    "id": "np-code",
                    "record_type": "code",
                    "prompt": "Transpile a 2-qubit Bell circuit using Qiskit 2.x preset pass manager.",
                    "code": "from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager\npm = generate_preset_pass_manager(optimization_level=2)",
                    "code_language": "python",
                    "explanation": "Uses Qiskit 2.x preset pass manager.",
                    "text": None,
                    "source_url": "https://openqasm.com/",
                    "license": "CC-BY-4.0",
                },
                {
                    "id": "np-mcq",
                    "record_type": "qa_mcq",
                    "question": "Minimum CNOT count for a generic two-qubit SU(4) unitary?",
                    "choices": ["1", "2", "3", "4"],
                    "answer_index": 2,
                    "explanation": "By KAK Cartan decomposition, 3 CNOT gates suffice for any SU(4).",
                    "answer": None,
                    "text": None,
                    "source_url": "https://openqasm.com/",
                    "license": "CC-BY-4.0",
                },
                {
                    "id": "np-corpus",
                    "record_type": "corpus",
                    "title": "Quantum Programming Languages Overview",
                    "text": "Embedded SDKs like Qiskit and Cirq coexist with standalone languages like Q# and Silq.",
                    "source_url": "https://openqasm.com/",
                    "license": "CC-BY-4.0",
                },
            ]
            (np_dir / "train-00000-of-00001.jsonl").write_text(
                "\n".join(json.dumps(r) for r in np_rows) + "\n", encoding="utf-8"
            )
            (np_dir / "test-00000-of-00001.jsonl").write_text(json.dumps(np_rows[0]) + "\n", encoding="utf-8")
            np_res, np_stats = clean_source_with_adapter(np_dir.parent, _cfg("neura_parse_quantum_v3_1_0", modality="doc_markdown", license="CC-BY-4.0"))
            self.assertEqual(np_stats["kept_records"], 4)
            self.assertEqual(np_stats["test_split_files_excluded"], 1)
            self.assertEqual(np_stats["record_type_counts"], {"concept": 1, "code": 1, "qa_mcq": 1, "corpus": 1})
            by_np = {r["structured"]["id"]: r for r in np_res.records}
            self.assertIn("### Term\nSolovay-Kitaev theorem", by_np["np-concept"]["text"])
            self.assertNotIn('"prompt": null', by_np["np-concept"]["text"])
            self.assertIn("```python\nfrom qiskit.transpiler.preset_passmanagers", by_np["np-code"]["text"])
            self.assertIn("### Answer\nC. 3", by_np["np-mcq"]["text"])
            self.assertEqual(by_np["np-mcq"]["lineage"]["source_url"], "https://openqasm.com/")
            self.assertIn("# Quantum Programming Languages Overview", by_np["np-corpus"]["text"])

            # 6. arxiv_quant_ph_compilation_papers: skips licenses.json & papers_meta.jsonl, maps license_url & arxiv_id
            ax = root / "arxiv_quant_ph_compilation_papers"
            (ax / "tex" / "2501.01234").mkdir(parents=True)
            (ax / "provenance.json").write_text('{"source_id": "arxiv_quant_ph_compilation_papers"}', encoding="utf-8")
            (ax / "licenses.json").write_text(
                json.dumps({"2501.01234": {"license_url": "http://creativecommons.org/licenses/by/4.0/"}}),
                encoding="utf-8",
            )
            (ax / "papers_meta.jsonl").write_text(
                json.dumps({"arxiv_id": "2501.01234", "license_url": "http://creativecommons.org/licenses/by/4.0/"}) + "\n",
                encoding="utf-8",
            )
            (ax / "tex" / "2501.01234" / "main.tex").write_text(
                "\\section{Neutral Atom Routing}\nWe optimize AOD shuttling schedules for zoned architectures.\n",
                encoding="utf-8",
            )
            ax_res, ax_stats = clean_source_with_adapter(ax, _cfg("arxiv_quant_ph_compilation_papers", modality="paper_latex"))
            self.assertEqual(ax_stats["records_kept"], 1)
            self.assertEqual(ax_res.records[0]["license"], "CC-BY-4.0")
            self.assertEqual(ax_res.records[0]["lineage"]["arxiv_id"], "2501.01234")
            self.assertEqual(ax_res.records[0]["lineage"]["group_id"], "arxiv:2501.01234")

    def test_hamlib_fast_path_default_cap_and_bounded_pauli_scan(self) -> None:
        import os
        import zipfile

        # 1. Bounded regex scan on a ~1.6 MB chemistry-like Pauli string (100,000 terms)
        huge_pauli = " + ".join(f"(0.{(i % 9) + 1}) [Z{i % 8} Z{(i + 1) % 8}]" for i in range(100000))
        self.assertGreater(len(huge_pauli), 1_500_000)
        parsed = parse_hamlib_pauli_string(huge_pauli)
        self.assertLessEqual(len(parsed), 2000)
        self.assertGreater(len(parsed), 500)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 2. Default max_hamiltonians_per_file=20 stops cleanly at 20 + marks scan_capped
            hdir = root / "hamlib_jsonl"
            hdir.mkdir()
            with open(hdir / "many.jsonl", "w", encoding="utf-8") as f:
                f.write(json.dumps({"name": "huge_chem", "pauli_sum": huge_pauli}) + "\n")
                for i in range(1, 30):
                    f.write(json.dumps({"name": f"ham_{i}", "pauli_sum": f"(-0.5) [Z0 Z1] + (0.{i%9+1}) [X0]"}) + "\n")
            res, stats = clean_source_with_adapter(hdir, _cfg("hamlib", modality="circuit_qasm"))
            self.assertEqual(stats["max_hamiltonians_per_file"], 20)
            self.assertEqual(len(res.records), 20)
            self.assertEqual(stats["scan_capped_count"], 1)
            self.assertTrue(res.records[0]["structured"]["hamiltonian_meta"]["scan_capped"])
            self.assertTrue(res.records[0]["structured"]["hamiltonian_meta"]["truncated"])

            # 3. Zip extraction always unlinks temp hamlib_*.hdf5 in $TMPDIR even on h5py error
            zdir = root / "hamlib_zip"
            tdir = root / "tmpdir"
            zdir.mkdir()
            tdir.mkdir()
            zpath = zdir / "broken.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("inner.hdf5", b"not-a-real-hdf5")

            class _BrokenH5:
                Dataset = object

                @staticmethod
                def File(*_a: Any, **_k: Any) -> Any:
                    raise OSError("simulated corrupt hdf5")

            with mock.patch.dict(os.environ, {"TMPDIR": str(tdir)}), mock.patch.dict(sys.modules, {"h5py": _BrokenH5}):
                zres, _ = clean_source_with_adapter(zdir, _cfg("hamlib", modality="circuit_qasm"))
            self.assertEqual(len(zres.records), 0)
            self.assertEqual(list(tdir.glob("hamlib_*")), [])

    def test_mnisq_jsonc_resilience_and_stratified_total_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mn = Path(tmp) / "mnisq_circuits"
            (mn / "repo" / ".devcontainer").mkdir(parents=True)
            # JSONC with // comments in .devcontainer (pruned by SKIP_DIRS) AND a top-level corrupt .json (caught cleanly)
            (mn / "repo" / ".devcontainer" / "devcontainer.json").write_text(
                "// JSONC comment that must not crash adapt_mnisq\n{\"name\": \"mnisq\"}\n",
                encoding="utf-8",
            )
            (mn / "broken_config.json").write_text("// stray jsonc comment\n{invalid}\n", encoding="utf-8")

            # 3 .jsonl subsets, 5 unique-skeleton circuits each + 1 malformed jsonl line
            for sub_idx, subset in enumerate(("Fashion-MNIST", "Kuzushiji-MNIST", "MNIST")):
                with open(mn / f"base_test_{subset}.jsonl", "w", encoding="utf-8") as f:
                    if sub_idx == 0:
                        f.write("{corrupt json line\n")
                    for i in range(5):
                        # Unique gate topologies per circuit (different target qubits)
                        gates = "\n".join(f"cx q[{k}],q[{(k + 1 + i) % 5}];" for k in range(sub_idx + 1))
                        q = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[5];\nh q[{i}];\n{gates}\n'
                        f.write(json.dumps({"id": f"{subset}_{i}", "subset": subset, "label": str(i), "qasm": q}) + "\n")

            res, stats = clean_source_with_adapter(
                mn,
                _cfg(
                    "mnisq_circuits",
                    modality="circuit_qasm",
                    extra_options={"max_total_records": 6, "max_per_skeleton": 10},
                ),
            )
            self.assertEqual(stats["kept_records"], 6)
            self.assertEqual(stats["per_jsonl_cap"], 2)
            self.assertEqual(
                stats["subset_counts"],
                {"Fashion-MNIST": 2, "Kuzushiji-MNIST": 2, "MNIST": 2},
            )
            self.assertGreaterEqual(res.skipped_dirs, 1)
            rej_reasons = {r["reason"] for r in res.rejected}
            self.assertIn("invalid_json", rej_reasons)

    def test_queko_adapter_skips_headerless_meta_csvs_and_attaches_solution_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp) / "queko_benchmark"
            (qdir / "QUEKO-benchmark" / "BNTF").mkdir(parents=True)
            (qdir / "QUEKO-benchmark" / "meta").mkdir(parents=True)
            (qdir / "provenance.json").write_text('{"source_id": "queko_benchmark"}', encoding="utf-8")
            (qdir / "QUEKO-benchmark" / "README.md").write_text(
                "# QUEKO Benchmark\n\nQuantum layout synthesis benchmarks with known optimal depth.\n",
                encoding="utf-8",
            )
            (qdir / "QUEKO-benchmark" / "generate.py").write_text(
                "def build_queko(n: int) -> int:\n    return n * 2\n",
                encoding="utf-8",
            )
            qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\ncx q[2], q[3];\n'
            (qdir / "QUEKO-benchmark" / "BNTF" / "16QBT_05CYC_TFL_0.qasm").write_text(qasm, encoding="utf-8")
            # Headerless meta CSVs (cycle table + optimal solution mapping)
            (qdir / "QUEKO-benchmark" / "meta" / "16QBT_05CYC_TFL_0.csv").write_text(
                "2,2\n11,9\n(14, 6)\n",
                encoding="utf-8",
            )
            (qdir / "QUEKO-benchmark" / "meta" / "16QBT_05CYC_TFL_0_solution.csv").write_text(
                "5\n13\n1\n9\n",
                encoding="utf-8",
            )
            # Holdout qwalk guard still active
            (qdir / "QUEKO-benchmark" / "BNTF" / "qwalk_leak.qasm").write_text(qasm, encoding="utf-8")

            res, stats = clean_source_with_adapter(qdir, _cfg("queko_benchmark", modality="circuit_qasm"))
            self.assertEqual(stats["qasm_kept"], 1)
            self.assertEqual(stats["code_kept"], 1)
            self.assertEqual(stats["docs_kept"], 1)
            self.assertEqual(stats["meta_csvs_skipped"], 2)
            self.assertEqual(stats["solutions_attached"], 1)
            self.assertEqual(len(res.records), 3)

            qasm_recs = [r for r in res.records if r["modality"] == "circuit_qasm"]
            self.assertEqual(len(qasm_recs), 1)
            qmeta = qasm_recs[0]["structured"]["queko_meta"]
            self.assertEqual(qmeta["bench"], "16QBT_05CYC_TFL_0")
            self.assertEqual(qmeta["suite"], "BNTF")
            self.assertEqual(qmeta["known_opt_depth"], 5)
            self.assertEqual(qmeta["target_qubits"], 16)
            self.assertEqual(qmeta["solution_mapping"], [5, 13, 1, 9])

            rej_reasons = {r["reason"] for r in res.rejected}
            self.assertIn("queko_headerless_meta_csv_skipped", rej_reasons)
            self.assertIn("holdout_qwalk_h01", rej_reasons)


if __name__ == "__main__":
    unittest.main()
