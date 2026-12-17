"""Comprehensive unit tests for V2 Augmentation Verifier (4-tier oracle + Dual Anti-Leakage
Firewall) and Tracks 1–4 formally verified circuit/algebra synthesis pipeline.

Runs cleanly both locally (pure stdlib + NumPy fallback without Qiskit/PyZX/LuWu) and on
`para-4090-N16R4-sczc457` inside `~/run/yhj/envs/qco/bin/python` (exercising live Qiskit,
OpenQASM 3, PyZX, MQT QCEC, TKET, and LuWu).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import tempfile
import unittest
from unittest import mock

from pipeline import aug_verifier as av
from pipeline import aug_tracks_1_4 as t14
from pipeline.common import build_record, classify_license_tier, sha256_file
from pipeline.cleaners import clean_text_hygiene
from pipeline.validate import validate_record_schema


def _make_dummy_corpus_record(
    *,
    source_id: str,
    split_role: str,
    modality: str,
    language: str,
    license_name: str,
    text: str,
    source_path: str,
    structured: dict | None = None,
    v2_bucket: str = "f1_circuits_alg",
) -> dict:
    cleaned, sig = clean_text_hygiene(text, scrub_secrets=False, scrub_emails=False)
    sig["v2_bucket"] = v2_bucket
    return build_record(
        source_id=source_id,
        source_name=source_id,
        split_role=split_role,
        domain="quantum_computing",
        subdomain="quantum_circuits",
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag="eval_isolated" if split_role == "eval_only_isolated" else "stage_a_pretrain",
        text=cleaned,
        quality_signals=sig,
        lineage={
            "source_url": "local://test",
            "source_path": source_path,
            "commit": None,
            "fetched_at": "2026-12-15T00:00:00Z",
        },
        structured=structured,
    )


class TestTransparentZstdIO(unittest.TestCase):
    def test_zstd_writer_reader_and_cli_fallback(self) -> None:
        sample = [{"id": "rec_1", "val": "αβγ"}, {"id": "rec_2", "val": 42}]
        with tempfile.TemporaryDirectory() as tmp:
            p_zst = Path(tmp) / "test_native.jsonl.zst"
            with av.SafeAtomicJsonlWriter(p_zst) as w:
                for row in sample:
                    w.write(row)
            self.assertIsNotNone(w.stats)
            self.assertEqual(w.stats.record_count, 2)
            loaded = [r for _, r in av.iter_jsonl_safe(p_zst)]
            self.assertEqual(loaded, sample)

            # Force subprocess `zstd` CLI fallback (mimicking `qco` env lacking Python `zstandard`)
            if av.find_zstd_binary() is not None:
                p_cli = Path(tmp) / "test_cli.jsonl.zst"
                with mock.patch.object(av, "_zstd", None):
                    with av.SafeAtomicJsonlWriter(p_cli) as w2:
                        for row in sample:
                            w2.write(row)
                    loaded_cli = [r for _, r in av.iter_jsonl_safe(p_cli)]
                    self.assertEqual(loaded_cli, sample)

            # Verify .jsonl.gz and .jsonl also work transparently
            for fname in ("test.jsonl.gz", "test.jsonl"):
                p = Path(tmp) / fname
                with av.SafeAtomicJsonlWriter(p) as wg:
                    for row in sample:
                        wg.write(row)
                self.assertEqual([r for _, r in av.iter_jsonl_safe(p)], sample)


class TestFourTierEquivalenceOracle(unittest.TestCase):
    def test_v_l1_pure_clifford_small_and_wide(self) -> None:
        # 2-qubit H-CX-H == CZ
        q_a = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[1];\ncx q[0], q[1];\nh q[1];\n'
        q_b = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncz q[0], q[1];\n'
        res = av.verify_circuit_equiv(q_a, q_b, mode="auto")
        self.assertTrue(res.equivalent)
        self.assertEqual(res.oracle_tier, "V-L1")

        # 24-qubit pure Clifford (exceeds dense unitary 10q limit, proves via V-L1 tableau!)
        lines_a = ['OPENQASM 3.0;', 'include "stdgates.inc";', "qubit[24] q;"]
        lines_b = ['OPENQASM 3.0;', 'include "stdgates.inc";', "qubit[24] q;"]
        for i in range(0, 22, 2):
            lines_a.extend([f"h q[{i + 1}];", f"cx q[{i}], q[{i + 1}];", f"h q[{i + 1}];"])
            lines_b.append(f"cz q[{i}], q[{i + 1}];")
        res24 = av.verify_circuit_equiv("\n".join(lines_a) + "\n", "\n".join(lines_b) + "\n", mode="auto")
        self.assertTrue(res24.equivalent)
        self.assertEqual(res24.oracle_tier, "V-L1")

        # Reject swapped CX control/target
        bad = av.verify_circuit_equiv("QUBITS 2\ncx q0 q1", "QUBITS 2\ncx q1 q0", mode="V-L1")
        self.assertFalse(bad.equivalent)

    def test_v_l2_universal_and_qwen3_8b_hallucinations(self) -> None:
        # Exact positive Neutral-Atom CZ decomposition
        cx_q3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\ncx q[0], q[1];\n'
        na_q3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nry(-pi/2) q[1];\ncz q[0], q[1];\nry(pi/2) q[1];\n'
        r_na = av.verify_circuit_equiv(cx_q3, na_q3, mode="V-L2")
        self.assertTrue(r_na.equivalent, r_na.reason)
        self.assertEqual(r_na.oracle_tier, "V-L2")

        # Exact positive OpenQASM 3.0 custom gate oracle expansion
        q_custom = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
            "gate my_ccz a0, a1, a2 {\n  h a2;\n  ccx a0, a1, a2;\n  h a2;\n}\n"
            "qubit[3] q;\nmy_ccz q[0], q[1], q[2];\n"
        )
        g_ccz = []
        av.append_exact_7t_ccz(g_ccz, 0, 1, 2)
        q_ct = av.dsl_to_qasm3(av.Circuit(3, tuple(g_ccz)))
        r_ccz = av.verify_circuit_equiv(q_custom, q_ct, mode="V-L2")
        self.assertTrue(r_ccz.equivalent, r_ccz.reason)

        # Reject EVERY empirical Qwen3-8B hallucination + verify explicit counterexample witness!
        hallucinations = [
            ("QUBITS 1\ny q0; y q0", "QUBITS 1\nz q0"),
            ("QUBITS 1\ntdg q0; tdg q0", "QUBITS 1\ns q0"),
            ("QUBITS 1\nz q0; s q0", "QUBITS 1\nz q0"),
            ("QUBITS 1\nh q0; s q0; h q0", "QUBITS 1\nz q0"),
            ("QUBITS 2\ncx q0 q1; t q1; cx q0 q1", "QUBITS 2\nt q1"),
            ("QUBITS 2\ncx q0 q1; t q1; cx q0 q1", "QUBITS 2\nt q0; t q1; cx q0 q1; tdg q1; cx q0 q1"),
            ("QUBITS 2\nh q0; cz q0 q1; h q0", "QUBITS 2\ncx q0 q1"),
        ]
        for orig, bad in hallucinations:
            r = av.verify_circuit_equiv(orig, bad, mode="V-L2")
            self.assertFalse(r.equivalent, f"Incorrectly accepted hallucination {orig} == {bad}")
            ce = av.find_non_equiv_counterexample(orig, bad)
            self.assertIsNotNone(ce, f"No counterexample witness for {orig} != {bad}")
            self.assertTrue(ce["verified_non_equivalent"])
            self.assertLess(ce["state_fidelity"], 0.99)

    def test_v_l3_falsification_and_v_l4_local_proofs(self) -> None:
        # 12-qubit non-Clifford circuit with single phase bug -> V-L3 probes catch & reject immediately!
        c_ok = av.Circuit(12, tuple([av.Gate("h", (i,)) for i in range(12)] + [av.Gate("t", (0,)), av.Gate("cx", (0, 11))]))
        c_bad = av.Circuit(12, tuple([av.Gate("h", (i,)) for i in range(12)] + [av.Gate("tdg", (0,)), av.Gate("cx", (0, 11))]))
        res = av.verify_circuit_equiv(c_ok.to_dsl(), c_bad.to_dsl(), mode="auto")
        self.assertFalse(res.equivalent)

        # V-L4 causal-convex window splice on a 14-qubit Clifford+T circuit!
        rng = random.Random(12345)
        base = t14._generate_random_clifford_t_circuit(14, 70, rng)
        parent = t14._obfuscate_clifford_t_circuit(base, rng, n_inserts=10, commute_swaps=20)
        wins = t14.extract_causal_convex_windows(parent, min_gates=20, max_gates=60, max_qubits=10, max_windows=4, rng=rng)
        self.assertGreater(len(wins), 0)
        patched_ok = False
        for w in wins:
            w_opt, _ = t14.instrumented_peephole_optimize(w.subcircuit)
            if av.compute_dsl_metrics(w_opt)["J"] < av.compute_dsl_metrics(w.subcircuit)["J"]:
                emb = tuple(av.Gate(g.name, tuple(w.active_qubits[q] for q in g.qubits)) for g in w_opt.gates)
                patched = av.Circuit(parent.n_qubits, w.pre_circuit.gates + emb + w.post_circuit.gates)
                proof = {
                    "type": "window_splice",
                    "pre_dsl": w.pre_circuit.to_dsl(),
                    "post_dsl": w.post_circuit.to_dsl(),
                    "active_qubits": list(w.active_qubits),
                    "window_before": w.subcircuit.to_dsl(),
                    "window_after": w_opt.to_dsl(),
                }
                v4 = av.verify_circuit_equiv(parent.to_dsl(), patched.to_dsl(), mode="V-L4", local_proof=proof)
                self.assertTrue(v4.equivalent, v4.reason)
                self.assertEqual(v4.oracle_tier, "V-L4")

                # Tampered splice must FAIL closed!
                tampered_proof = dict(proof, window_after=w_opt.to_dsl() + "; x q0")
                v4_bad = av.verify_circuit_equiv(parent.to_dsl(), patched.to_dsl(), mode="V-L4", local_proof=tampered_proof)
                self.assertFalse(v4_bad.equivalent)
                patched_ok = True
                break
        self.assertTrue(patched_ok, "Expected at least one reducible window in obfuscated 14q circuit")

    def test_rejects_hash_comments_on_qasm(self) -> None:
        bad_qasm = '# [source: leaky]\nOPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\n'
        good_qasm = '// clean comment\nOPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\n'
        self.assertTrue(av.has_forbidden_qasm_hash_comment(bad_qasm))
        self.assertFalse(av.has_forbidden_qasm_hash_comment(good_qasm))
        res = av.verify_circuit_equiv(bad_qasm, good_qasm)
        self.assertFalse(res.syntax_ok)
        self.assertFalse(res.equivalent)

    def test_extended_standard_gates_and_fail_closed_worker_safety(self) -> None:
        # Neutral-atom R(theta, phi) == rz(-phi); rx(theta); rz(phi)
        q_r = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nr(pi/3, pi/4) q[0];\nrzx(pi/5) q[0], q[1];\n'
        q_dec = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\n'
            "rz(-pi/4) q[0];\nrx(pi/3) q[0];\nrz(pi/4) q[0];\n"
            "h q[1];\ncx q[0], q[1];\nrz(pi/5) q[1];\ncx q[0], q[1];\nh q[1];\n"
        )
        r1 = av.verify_circuit_equiv(q_r, q_dec, mode="V-L2")
        self.assertTrue(r1.equivalent, r1.reason)

        # ECR^2 == I, iSWAP * inv @ iSWAP == I, DCX * inv @ DCX == I, RCCX * inv @ RCCX == I
        q_exotic = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\n'
            "ecr q[0], q[1];\necr q[0], q[1];\n"
            "iswap q[0], q[1];\ninv @ iswap q[0], q[1];\n"
            "dcx q[1], q[2];\ninv @ dcx q[1], q[2];\n"
            "xx_plus_yy(pi/3, pi/5) q[0], q[1];\ninv @ xx_plus_yy(pi/3, pi/5) q[0], q[1];\n"
            "rccx q[0], q[1], q[2];\ninv @ rccx q[0], q[1], q[2];\n"
            "rc3x q[0], q[1], q[2], q[3];\ninv @ rc3x q[0], q[1], q[2], q[3];\n"
        )
        q_id = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\n'
        r2 = av.verify_circuit_equiv(q_exotic, q_id, mode="V-L2")
        self.assertTrue(r2.equivalent, r2.reason)

        # Unknown exotic gate NEVER raises uncaught exception from verifier or worker (strictly fail-closed!)
        q_unknown = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nweird_vendor_gate(0.5) q[0];\n'
        r_unk = av.verify_circuit_equiv(q_unknown, 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n')
        self.assertFalse(r_unk.equivalent)
        self.assertEqual(r_unk.oracle_tier, "FAIL")

        # Worker returns None cleanly on malformed / unsupported gate instead of crashing pool
        self.assertIsNone(
            t14._track1_worker((0, "standalone_na_cz", "exotic", "bad_seed", q_unknown, "test", "", "MIT"))
        )
        # Track 1 converts a circuit with `r(theta, phi)` cleanly to NA-CZ OpenQASM 3.0!
        ok_r = t14._track1_worker((1, "standalone_na_cz", "na_r", "r_seed", q_r, "test", "", "MIT"))
        self.assertIsNotNone(ok_r)
        self.assertTrue(ok_r["record"]["quality_signals"]["verification"]["verified"])

        # Wide 11q & 20q non-Clifford circuits (hamlib Trotter style) verify fast via V-L4 macro_substitution (<0.5s, tiny RAM)
        import time

        for nq_wide in (11, 20):
            lines_w = ['OPENQASM 2.0;', 'include "qelib1.inc";', f"qreg q[{nq_wide}];"]
            for i in range(nq_wide - 1):
                lines_w.extend([f"cx q[{i}], q[{i + 1}];", f"rz(0.314159) q[{i + 1}];", f"cx q[{i}], q[{i + 1}];"])
                lines_w.append(f"rx(0.25) q[{i}];")
            qw = "\n".join(lines_w) + "\n"
            t_start = time.perf_counter()
            okw = t14._track1_worker((2, "standalone_na_cz", "hamlib_wide", f"ham{nq_wide}", qw, "hamlib", "", "Apache-2.0"))
            elapsed_w = time.perf_counter() - t_start
            self.assertIsNotNone(okw)
            self.assertLess(elapsed_w, 1.0)
            self.assertEqual(okw["record"]["quality_signals"]["verification"]["oracle_tier"], "V-L4")
            self.assertTrue(okw["has_cz"])


class TestDualAntiLeakageGuard(unittest.TestCase):
    def test_blocks_eval_hashes_relabel_feynman_qwalk_and_layer5_permutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Build a mock qco eval_hashes.json containing one locked circuit
            locked_circ = av.parse_dsl("QUBITS 4\nh q0; cx q0 q1; t q1; cx q1 q2; tdg q2; cz q2 q3; s q3; h q0; cx q0 q2")
            eval_hashes_path = root / "eval_hashes.json"
            eval_hashes_path.write_text(
                json.dumps(
                    {
                        "version": "v1",
                        "canonical_hashes": [av.canonical_circuit_hash(locked_circ)],
                        "relabel_hashes": [av.relabel_invariant_hash(locked_circ)],
                    }
                ),
                encoding="utf-8",
            )

            # 2. Build a mock eval_isolated shard with a 12-gate parameterized circuit
            eval_iso_dir = root / "eval_isolated"
            eval_iso_dir.mkdir(parents=True, exist_ok=True)
            eval_qasm = (
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] reg;\n'
                "h reg[0];\nrz(pi/3) reg[1];\ncx reg[0], reg[1];\ncz reg[1], reg[2];\n"
                "ry(pi/5) reg[2];\ncx reg[2], reg[3];\nt reg[3];\nh reg[1];\n"
                "cz reg[0], reg[3];\ns reg[2];\ncx reg[1], reg[3];\nrz(pi/7) reg[0];\n"
            )
            eval_rec = _make_dummy_corpus_record(
                source_id="qcircuitbench",
                split_role="eval_only_isolated",
                modality="circuit_qasm",
                language="openqasm3",
                license_name="MIT",
                text=eval_qasm,
                source_path="qcircuitbench/oracle_test.qasm",
            )
            with av.SafeAtomicJsonlWriter(eval_iso_dir / "qcircuitbench.jsonl.zst") as w:
                w.write(eval_rec)

            guard = av.DualAntiLeakageGuard(
                eval_hashes_path=eval_hashes_path,
                eval_isolated_dir=eval_iso_dir,
            )

            # A. Blocks relabeled permutation of locked qco circuit!
            relabeled = t14._permute_qubits(locked_circ, [3, 2, 1, 0])
            relabeled_rec = _make_dummy_corpus_record(
                source_id="mqt_bench",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                text=av.dsl_to_qasm2(relabeled),
                source_path="mqt_bench/test.qasm",
            )
            ok, reason = guard.is_seed_allowed(relabeled_rec)
            self.assertFalse(ok)
            self.assertIn("qco_eval", str(reason))

            # B. Blocks Feynman OOD eval stem & qwalk & Tier-2 license!
            feyn_rec = _make_dummy_corpus_record(
                source_id="feynman_circuits",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                text="OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\n",
                source_path="benchmarks/qasm/tof_3.qasm",
            )
            ok_f, reason_f = guard.is_seed_allowed(feyn_rec)
            self.assertFalse(ok_f)
            self.assertIn("feynman_ood_eval_stem", str(reason_f))

            qwalk_rec = _make_dummy_corpus_record(
                source_id="mqt_bench",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                text="OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nh q[0];\n",
                source_path="mqt_bench/qwalk_indep_qiskit_3.qasm",
            )
            ok_q, reason_q = guard.is_seed_allowed(qwalk_rec)
            self.assertFalse(ok_q)
            self.assertIn("qwalk", str(reason_q))

            t2_rec = _make_dummy_corpus_record(
                source_id="mnisq_circuits",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm2",
                license_name="CC-BY-SA-4.0",
                text="OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nh q[0];\n",
                source_path="mnisq/c1.qasm",
            )
            ok_t2, reason_t2 = guard.is_seed_allowed(t2_rec)
            self.assertFalse(ok_t2)
            self.assertIn("non_tier1", str(reason_t2))

            # C. Layer-5 permutation-invariant structural circuit fingerprint blocks permuted eval_isolated circuit!
            # Permute qubits 0->2, 1->3, 2->0, 3->1 and rename register `reg` -> `wire`
            permuted_eval_qasm = (
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] wire;\n'
                "h wire[2];\nrz(pi/3) wire[3];\ncx wire[2], wire[3];\ncz wire[3], wire[0];\n"
                "ry(pi/5) wire[0];\ncx wire[0], wire[1];\nt wire[1];\nh wire[3];\n"
                "cz wire[2], wire[1];\ns wire[0];\ncx wire[3], wire[1];\nrz(pi/7) wire[2];\n"
            )
            synth_leak_rec = _make_dummy_corpus_record(
                source_id="synthetic_track1_rosetta_qasm3",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm3",
                license_name="MIT",
                text=permuted_eval_qasm,
                source_path="track1/leaked_perm.qasm",
            )
            ok_l5, reason_l5 = guard.check_synthesized_record(synth_leak_rec, circuits=[permuted_eval_qasm])
            self.assertFalse(ok_l5)
            self.assertIn("layer5_structural_circuit_fingerprint", str(reason_l5))

    def test_macro_bomb_and_giant_eval_stress_never_hang(self) -> None:
        import time

        # Construct a 10-level exponential nested custom-gate bomb (4^10 = 1,048,576 ops!)
        bomb_lines = ['OPENQASM 3.0;', 'include "stdgates.inc";', "gate g0 a, b { cx a, b; h a; }"]
        for lvl in range(1, 11):
            prev = f"g{lvl - 1}"
            bomb_lines.append(f"gate g{lvl} a, b {{ {prev} a, b; {prev} a, b; {prev} a, b; {prev} a, b; }}")
        bomb_lines.extend(["qubit[2] q;", "g10 q[0], q[1];"])
        bomb_qasm = "\n".join(bomb_lines) + "\n"

        t0 = time.perf_counter()
        with self.assertRaises(av.QasmParseError):
            av.parse_any_circuit(bomb_qasm, max_ops=25_000)
        self.assertLess(time.perf_counter() - t0, 1.0)

        # Also construct a >70KB flat stress circuit
        giant_qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\n' + ("cx q[0], q[1];\n" * 5200)
        self.assertGreater(len(giant_qasm), 65_536)

        with tempfile.TemporaryDirectory() as tmp:
            stress_dir = Path(tmp) / "eval_isolated_stress"
            stress_dir.mkdir(parents=True, exist_ok=True)
            with av.SafeAtomicJsonlWriter(stress_dir / "qcircuitbench_stress.jsonl.zst") as w:
                w.write(
                    _make_dummy_corpus_record(
                        source_id="qcircuitbench",
                        split_role="eval_only_isolated",
                        modality="circuit_qasm",
                        language="openqasm3",
                        license_name="MIT",
                        text=bomb_qasm,
                        source_path="qcircuitbench/ternary_simon_bomb.qasm",
                    )
                )
                w.write(
                    _make_dummy_corpus_record(
                        source_id="qcircuitbench",
                        split_role="eval_only_isolated",
                        modality="circuit_qasm",
                        language="openqasm3",
                        license_name="MIT",
                        text=giant_qasm,
                        source_path="qcircuitbench/giant_stress.qasm",
                    )
                )

            t1 = time.perf_counter()
            guard = av.DualAntiLeakageGuard(eval_isolated_dir=stress_dir)
            self.assertLess(time.perf_counter() - t1, 2.0)
            self.assertEqual(guard.loaded_eval_records, 2)

            # Even without macro expansion, exact/alpha-canonical QASM leakage is still blocked!
            renamed_bomb = bomb_qasm.replace("qubit[2] q;", "qubit[2] w;").replace("q[", "w[")
            leak_rec = _make_dummy_corpus_record(
                source_id="synthetic_track1",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm3",
                license_name="MIT",
                text=renamed_bomb,
                source_path="track1/bomb_leak.qasm",
            )
            ok_b, reason_b = guard.check_synthesized_record(leak_rec, circuits=[renamed_bomb])
            self.assertFalse(ok_b)
            self.assertIsNotNone(reason_b)


class TestEndToEndTracks1To4Smoke(unittest.TestCase):
    def test_tracks_1_4_smoke_pipeline_multiprocess_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v2_base = root / "base"
            t1_dir = v2_base / "train_tier1_permissive"
            eval_dir = v2_base / "eval_isolated"
            out_dir = root / "synthetic_v2"
            t1_dir.mkdir(parents=True, exist_ok=True)
            eval_dir.mkdir(parents=True, exist_ok=True)

            # Seed 1: Real Tier-1 QASM circuit
            seed_qasm = (
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\n'
                "h q[0];\ncx q[0], q[1];\nt q[1];\nt q[1];\ncx q[1], q[2];\n"
                "h q[3];\ncz q[2], q[3];\nh q[3];\ns q[0];\nsdg q[0];\n"
            )
            r_alg = _make_dummy_corpus_record(
                source_id="mqt_bench",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm2",
                license_name="MIT",
                text=seed_qasm,
                source_path="mqt_bench/ghz_like_4.qasm",
                v2_bucket="f1_circuits_alg",
            )
            # Seed 2: Real QAOAKit graph/angle JSON
            qaoa_payload = {
                "n": 4,
                "edges": [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]],
                "angles": {"gamma": [0.4, 0.7], "beta": [0.25, 0.35]},
            }
            r_qaoa = _make_dummy_corpus_record(
                source_id="qaoakit",
                split_role="train_pretrain",
                modality="structured_data",
                language="json",
                license_name="Apache-2.0",
                text=json.dumps(qaoa_payload),
                source_path="qaoakit/maxcut_4_p2.json",
                structured=qaoa_payload,
                v2_bucket="f1_hamiltonians_variational",
            )
            # Seed 3: Large 80-gate Tier-1 circuit for Track 4 windowing
            rng = random.Random(777)
            large_c = t14._obfuscate_clifford_t_circuit(
                t14._generate_random_clifford_t_circuit(8, 60, rng), rng, n_inserts=10, commute_swaps=20
            )
            r_large = _make_dummy_corpus_record(
                source_id="nwqbench",
                split_role="train_pretrain",
                modality="circuit_qasm",
                language="openqasm2",
                license_name="BSD-3-Clause",
                text=av.dsl_to_qasm2(large_c),
                source_path="nwqbench/medium_8q.qasm",
                v2_bucket="f1_circuits_alg",
            )
            with av.SafeAtomicJsonlWriter(t1_dir / "f1_circuits_alg.jsonl.zst") as w:
                w.write(r_alg)
                w.write(r_qaoa)
                w.write(r_large)

            # Eval isolated + eval_isolated_stress + eval_hashes.json
            eval_c = av.parse_dsl("QUBITS 4\nh q0; t q0; cx q0 q1; s q1; cz q1 q2; tdg q2; cx q2 q3; h q3; t q3")
            stress_c = av.parse_dsl("QUBITS 4\nx q0; h q1; cx q0 q1; t q2; cz q1 q2; s q3; cx q2 q3; tdg q0; h q2")
            eval_hashes = root / "eval_hashes.json"
            eval_hashes.write_text(
                json.dumps(
                    {
                        "canonical_hashes": [av.canonical_circuit_hash(eval_c)],
                        "relabel_hashes": [av.relabel_invariant_hash(eval_c)],
                    }
                ),
                encoding="utf-8",
            )
            with av.SafeAtomicJsonlWriter(eval_dir / "qcircuitbench.jsonl.zst") as we:
                we.write(
                    _make_dummy_corpus_record(
                        source_id="qcircuitbench",
                        split_role="eval_only_isolated",
                        modality="circuit_qasm",
                        language="openqasm3",
                        license_name="MIT",
                        text=av.dsl_to_qasm3(eval_c),
                        source_path="qcircuitbench/eval_item.qasm",
                    )
                )
            eval_stress_dir = v2_base / "eval_isolated_stress"
            eval_stress_dir.mkdir(parents=True, exist_ok=True)
            with av.SafeAtomicJsonlWriter(eval_stress_dir / "qcircuitbench_stress.jsonl.zst") as ws:
                ws.write(
                    _make_dummy_corpus_record(
                        source_id="qcircuitbench",
                        split_role="eval_only_isolated",
                        modality="circuit_qasm",
                        language="openqasm3",
                        license_name="MIT",
                        text=av.dsl_to_qasm3(stress_c),
                        source_path="qcircuitbench/stress_item.qasm",
                    )
                )

            # Verify stdgates.inc hygiene for sxdg/rxx/ryy in _ops_to_qasm3
            q3_sxdg = t14._ops_to_qasm3(2, [av.Op("sxdg", (0,)), av.Op("rxx", (0, 1), (0.5,)), av.Op("ryy", (0, 1), (0.5,))])
            self.assertIn("inv @ sx q[0];", q3_sxdg)
            self.assertNotIn("sxdg ", q3_sxdg)
            self.assertNotIn("rxx(", q3_sxdg)
            self.assertNotIn("ryy(", q3_sxdg)
            self.assertTrue(av.verify_circuit_equiv(
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nsxdg q[0];\nrxx(0.5) q[0], q[1];\nryy(0.5) q[0], q[1];\n',
                q3_sxdg,
                mode="V-L2",
            ).equivalent)

            # Run full 4-track smoke test with spawn multiprocessing (`workers=2`)!
            summary = t14.run_tracks_1_4(
                v2_base=v2_base,
                out_dir=out_dir,
                qco_eval_hashes=eval_hashes,
                tracks=(1, 2, 3, 4),
                workers=2,
                seed=20261215,
                scale="smoke",
                custom_targets={"track1": 36, "track2": 48, "track3": 36, "track4": 36},
            )
            # Confirm both eval_isolated AND eval_isolated_stress records were loaded into guard!
            self.assertEqual(summary["anti_leakage_guard"]["eval_isolated_records"], 2)

            self.assertTrue((out_dir / "tracks_1_4_stats.json").is_file())
            self.assertTrue((out_dir / "provenance.json").is_file())

            # Validate every single record across all 4 output shards!
            expected_files = {
                "track1": out_dir / "track1_rosetta_qasm3_cz.jsonl.zst",
                "track2": out_dir / "track2_algebra_axioms_contrastive.jsonl.zst",
                "track3": out_dir / "track3_causal_rewrites_compact_cot.jsonl.zst",
                "track4": out_dir / "track4_windowed_slicing_perturb.jsonl.zst",
            }
            valid_tiers = {"V-L1", "V-L2", "V-L3", "V-L4"}
            qasm_fence_re = re.compile(r"```(?:openqasm[23]?|qasm[23]?)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

            track_records = {}
            for tkey, fpath in expected_files.items():
                self.assertTrue(fpath.is_file(), f"Missing output shard {fpath}")
                self.assertEqual(sha256_file(fpath), summary["tracks"][tkey]["file_sha256"])
                recs = [r for _, r in av.iter_jsonl_safe(fpath)]
                self.assertGreaterEqual(len(recs), 20, f"Too few verified records in {tkey}: {len(recs)}")
                track_records[tkey] = recs

                for rec in recs:
                    errs, _ = validate_record_schema(rec, strict_license=True)
                    self.assertEqual(errs, [], f"Schema errors in {tkey}: {errs}")
                    self.assertEqual(classify_license_tier(rec["license"]), "tier1_permissive")
                    ver = rec["quality_signals"]["verification"]
                    self.assertTrue(ver["verified"])
                    self.assertIn(ver["oracle_tier"], valid_tiers)
                    self.assertIn("metrics_before", ver)
                    self.assertIn("metrics_after", ver)
                    self.assertIn("delta_j", ver)
                    # ZERO `#` comments on any standalone QASM or embedded QASM code fence!
                    if rec["modality"] == "circuit_qasm":
                        self.assertFalse(av.has_forbidden_qasm_hash_comment(rec["text"]))
                    for fm in qasm_fence_re.finditer(rec["text"]):
                        self.assertFalse(av.has_forbidden_qasm_hash_comment(fm.group(1)))

            # Track 1 checks: high QASM3 rate, high CZ rate, QAOAKit synthesis & Grover oracle present
            self.assertGreaterEqual(summary["tracks"]["track1"]["exact_qasm3_rate"], 0.90)
            self.assertGreaterEqual(summary["tracks"]["track1"]["cz_rate"], 0.50)
            t1_families = {r["structured"].get("family") for r in track_records["track1"]}
            self.assertIn("qaoakit_maxcut", t1_families)
            self.assertIn("grover_custom_oracle", t1_families)

            # Track 2 checks: 2A white-box axioms, 2B contrastive with witness, 2C retry with zero wait-loops
            t2_subs = {r["structured"].get("subkind") for r in track_records["track2"]}
            self.assertEqual(t2_subs, {"2A_axiom", "2B_contrastive", "2C_retry"})
            t2_sft_axioms = 0
            for r in track_records["track2"]:
                if r["structured"]["subkind"] == "2A_axiom" and r["split_role"] == "train_sft":
                    t2_sft_axioms += 1
                    msgs = r["structured"]["messages"]
                    asst = msgs[-1]["content"]
                    m_th = re.search(r"<think>\s*(.*?)\s*</think>", asst, re.DOTALL)
                    self.assertIsNotNone(m_th)
                    th = m_th.group(1)
                    self.assertTrue(t14.has_concrete_gate_steps(th))
                    self.assertFalse(t14.is_blackbox_zx_trace(th))
                    self.assertLess(r["quality_signals"]["verification"]["delta_j"], 0)
                    nl, _ = t14.fast_norm_lev_and_lcs(r["structured"]["dsl_in"], r["structured"]["dsl_out"])
                    self.assertLessEqual(nl, t14.MAX_WHITEBOX_NORM_LEV)
                if r["structured"]["subkind"] == "2B_contrastive":
                    self.assertTrue(r["quality_signals"]["verification"]["refutation_verified"])
                    self.assertTrue(r["structured"]["counterexample"]["witness_label"])
                if r["structured"]["subkind"] == "2C_retry":
                    self.assertIsNone(t14._RE_FORBIDDEN_LOOP_PHRASES.search(r["text"]))
            self.assertGreater(t2_sft_axioms, 0)

            # Track 3 checks: white-box compact CoT (<=1200 tokens, 0 black-box ZX, 0 wait-loops), strict delta_j < 0, irreducible cert present
            t3_kinds = {r["structured"].get("record_kind") for r in track_records["track3"]}
            self.assertIn("compact_cot", t3_kinds)
            self.assertIn("compiler_comparison", t3_kinds)
            self.assertIn("irreducible", t3_kinds)
            t3_state_hits = 0
            for r in track_records["track3"]:
                self.assertLessEqual(r["est_tokens"], 2400)
                if "think_tokens_est" in r["structured"]:
                    self.assertLessEqual(r["structured"]["think_tokens_est"], 1200)
                self.assertIsNone(t14._RE_FORBIDDEN_LOOP_PHRASES.search(r["text"]))
                if r["structured"]["record_kind"] == "irreducible":
                    self.assertEqual(r["quality_signals"]["verification"]["delta_j"], 0)
                else:
                    self.assertLess(r["quality_signals"]["verification"]["delta_j"], 0)
                if r["structured"]["record_kind"] == "compact_cot" and r["split_role"] == "train_sft":
                    msgs = r["structured"]["messages"]
                    asst = msgs[-1]["content"]
                    user_p = msgs[-2]["content"]
                    m_th = re.search(r"<think>\s*(.*?)\s*</think>", asst, re.DOTALL)
                    self.assertIsNotNone(m_th)
                    th = m_th.group(1)
                    self.assertFalse(t14.is_blackbox_zx_trace(th), f"Blackbox ZX leaked in Track 3: {th}")
                    self.assertFalse(t14.is_metadata_only_qco_trace(th), f"Metadata-only trace in Track 3: {th}")
                    self.assertTrue(t14.has_concrete_gate_steps(th), f"Missing concrete gate steps in Track 3: {th}")
                    self.assertFalse(t14.has_openqasm3_prompt_mismatch(user_p, r["structured"]["dsl_out"]))
                    nl, _ = t14.fast_norm_lev_and_lcs(r["structured"]["dsl_in"], r["structured"]["dsl_out"])
                    self.assertLessEqual(nl, t14.MAX_WHITEBOX_NORM_LEV)
                    if "<state>" in th:
                        t3_state_hits += 1
                        for st_block in re.findall(r"<state>\s*(.*?)\s*</state>", th, re.DOTALL):
                            av.parse_dsl(st_block)
            self.assertGreater(t3_state_hits, 0)

            # Track 4 checks: 100% white-box window_patch (V-L4), window_standalone, perturb_curriculum & difficulty buckets
            t4_kinds = {r["structured"].get("record_kind") for r in track_records["track4"]}
            self.assertIn("window_patch", t4_kinds)
            self.assertIn("window_standalone", t4_kinds)
            self.assertIn("perturb_curriculum", t4_kinds)
            t4_buckets = {r["structured"].get("difficulty_bucket") for r in track_records["track4"]}
            self.assertIn("easy_20_60g", t4_buckets)
            self.assertTrue(bool(t4_buckets & {"60-100g", "100-160g", "160-240g"}))
            t4_state_hits = 0
            for r in track_records["track4"]:
                rk = r["structured"]["record_kind"]
                if rk == "window_patch":
                    self.assertEqual(r["quality_signals"]["verification"]["oracle_tier"], "V-L4")
                    self.assertLess(r["quality_signals"]["verification"]["delta_j"], 0)
                msgs = r["structured"]["messages"]
                asst = msgs[-1]["content"]
                m_th = re.search(r"<think>\s*(.*?)\s*</think>", asst, re.DOTALL)
                self.assertIsNotNone(m_th)
                th = m_th.group(1)
                self.assertFalse(t14.is_blackbox_zx_trace(th), f"Blackbox ZX leaked in Track 4 ({rk}): {th}")
                self.assertFalse(t14.is_metadata_only_qco_trace(th), f"Metadata-only trace in Track 4 ({rk}): {th}")
                self.assertTrue(t14.has_concrete_gate_steps(th), f"Missing concrete gate steps in Track 4 ({rk}): {th}")
                if "<state>" in th:
                    t4_state_hits += 1
                    for st_block in re.findall(r"<state>\s*(.*?)\s*</state>", th, re.DOTALL):
                        av.parse_dsl(st_block)
            self.assertGreater(t4_state_hits, 0)


if __name__ == "__main__":
    unittest.main()
