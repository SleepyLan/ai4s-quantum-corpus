"""Comprehensive unit and end-to-end tests for V2 corpus refinement and multi-stage packaging.

Covers all 12 V1->V2 refinement rules (`pipeline/v2_refiner.py`), 100% per-source record
conservation (`delta == 0`), 100% `record_schema.json` validity, dual anti-leakage firewall
(including exact `qco/dsl.py` canonical + relabel-invariant hash compatibility), and all 6
deterministic stage manifests + SHA256 checksums (`pipeline/v2_packager.py`).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline import common as pipeline_common
from pipeline.cleaners import clean_text_hygiene, parse_qasm
from pipeline.common import (
    AtomicJsonlWriter,
    build_record,
    classify_license_tier,
    find_record_files,
    iter_jsonl,
    sha256_file,
)
from pipeline.v2_packager import main as packager_main
from pipeline.v2_packager import run_v2_packager
from pipeline.v2_refiner import (
    FEYNMAN_OOD_EVAL_STEMS,
    V2_SEMANTIC_BUCKETS,
    clean_arxiv_latex_noise,
    compute_qasm_difficulty_meta,
    compute_qco_circuit_hashes,
    compute_structural_circuit_fingerprint,
    convert_feynman_qc_record_to_qasm2,
    detect_lean_sorry,
    detect_strict_qiskit_0x_leak,
    is_latex_noise,
    is_neura_parse_slop,
    is_qiskit_0x_release_note,
    is_qiskit_versioned_api_dup,
    is_random_circuit_noise,
    is_repo_boilerplate_or_reno,
    is_short_config_or_doc_stub,
    is_zac_runtime_timing_log,
    main as refiner_main,
    normalize_sphinx_rst_directives,
    rewrite_header_for_language,
    run_v2_refiner,
    strip_erroneous_qiskit_2x_tag,
    strip_html_logo_blocks,
    strip_mdx_jsx_tags,
    strip_textbook_stale_outputs,
)
from pipeline.validate import validate_record_schema


def _make_rec(
    *,
    source_id: str,
    source_path: str,
    text: str,
    modality: str = "code",
    language: str = "python",
    license_name: str = "Apache-2.0",
    split_role: str = "train_pretrain",
    stage_tag: str = "stage_a_pretrain",
    structured: Optional[Dict[str, Any]] = None,
    extra_quality: Optional[Dict[str, Any]] = None,
    chunk_index: int = 0,
) -> Dict[str, Any]:
    cleaned, signals = clean_text_hygiene(text, scrub_secrets=False, collapse_blank_lines=False)
    if not cleaned:
        cleaned = text
        signals["line_count"] = max(1, len(text.splitlines()))
    if modality == "circuit_qasm" and "OPENQASM" in cleaned:
        _, qmeta = parse_qasm(cleaned, strip_comments=True)
        signals["qasm_meta"] = qmeta
    if extra_quality:
        signals.update(extra_quality)
    return build_record(
        source_id=source_id,
        source_name=source_id,
        split_role=split_role,
        domain="quantum_computing",
        subdomain="general",
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag=stage_tag,
        text=cleaned,
        structured=structured,
        quality_signals=signals,
        chunk_index=chunk_index,
        lineage={
            "source_url": f"https://example.org/{source_id}",
            "source_path": source_path,
            "commit": "abcdef1",
            "fetched_at": "2026-12-15T00:00:00Z",
        },
    )


def _write_v1_shard(v1_final: Path, bucket: str, sid: str, records: List[Dict[str, Any]]) -> Path:
    out_path = v1_final / bucket / sid / "records.jsonl.zst"
    with AtomicJsonlWriter(out_path) as w:
        for r in records:
            w.write(r)
    return out_path


class TestV2RefinerRules(unittest.TestCase):
    """Focused unit tests verifying each of the 12 refinement rules."""

    def test_rule1_neura_parse_slop_vs_clean(self) -> None:
        slop_rubric = _make_rec(
            source_id="neura_parse_quantum_v3_1_0",
            source_path="data/train-00000.parquet#row=1029",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            text=(
                "### Question\nBenchmark Audit for Scheduling; dimension=active-space choice; "
                "metric=secret-key rate; caveat=shot-noise; source=Qiskit Docs; audience=security reviewer."
            ),
        )
        slop_stub = _make_rec(
            source_id="neura_parse_quantum_v3_1_0",
            source_path="data/train-00000.parquet#row=81203",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            text="### Prompt\nWrite a Python source-row QA helper.\n```python\ndef build_research_row():\n    return {}\n```",
        )
        slop_term = _make_rec(
            source_id="neura_parse_quantum_v3_1_0",
            source_path="data/train-00000.parquet#row=96397",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            text=(
                "### Term\nZX-Calculus Optimization\n### Definition\n"
                "This concept item links ZX-Calculus Optimization to PyZX docs. "
                "In this taxonomy the concept is bounded by ZX-Calculus Optimization."
            ),
        )
        slop_term_live = _make_rec(
            source_id="neura_parse_quantum_v3_1_0",
            source_path="data/train-00000.parquet#row=99001",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            text=(
                "### Term\nTranspiler Passes :: Routing :: SabreLayout\n### Definition\n"
                "This concept item explains Transpiler Passes through source 'Qiskit Docs'. "
                "The supported angle is topology-aware mapping."
            ),
        )
        slop_shard_live = _make_rec(
            source_id="neura_parse_quantum_v3_1_0",
            source_path="data/train-00000.parquet#row=99002",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            text=(
                "# Neutral-Atom Architecture corpus shard for Layout Synthesis\n\n"
                "This current-source corpus paragraph anchors layout synthesis."
            ),
        )
        clean_row = _make_rec(
            source_id="neura_parse_quantum_v3_1_0",
            source_path="data/train-00000.parquet#row=3",
            modality="doc_markdown",
            language="en",
            license_name="CC-BY-4.0",
            text=(
                "### Question\nWhat is the Solovay-Kitaev theorem in fault-tolerant quantum compilation?\n\n"
                "### Answer\nAny single-qubit unitary in SU(2) can be approximated to accuracy epsilon using "
                "O(log^c(1/epsilon)) gates from a finite universal gate set such as {H, T}."
            ),
        )
        self.assertTrue(is_neura_parse_slop(slop_rubric)[0])
        self.assertTrue(is_neura_parse_slop(slop_stub)[0])
        self.assertTrue(is_neura_parse_slop(slop_term)[0])
        self.assertTrue(is_neura_parse_slop(slop_term_live)[0])
        self.assertTrue(is_neura_parse_slop(slop_shard_live)[0])
        self.assertFalse(is_neura_parse_slop(clean_row)[0])

    def test_rule2_dasatom_random_qv_and_two_local(self) -> None:
        qv1 = _make_rec(
            source_id="dasatom",
            source_path="Data/qiskit-bench/quantum_volume/qv_16.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n',
        )
        qv2 = _make_rec(
            source_id="dasatom",
            source_path="Data/Q_Tetris/qv_n12_d10.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n',
        )
        tlr = _make_rec(
            source_id="dasatom",
            source_path="Data/mqt-bench/two_local_random/two_local_random_8.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nry(0.5) q[0];\n',
        )
        qft = _make_rec(
            source_id="dasatom",
            source_path="Data/qiskit-bench/qft/qft_n8.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n',
        )
        self.assertTrue(is_random_circuit_noise(qv1)[0])
        self.assertTrue(is_random_circuit_noise(qv2)[0])
        self.assertTrue(is_random_circuit_noise(tlr)[0])
        self.assertFalse(is_random_circuit_noise(qft)[0])

    def test_rule3_header_rewrites_all_languages(self) -> None:
        # OpenQASM 3 with bloated config_files=... -> `// [...]` <= 120 chars
        long_cfgs = ",".join(f"bloqade-lanes/crates/fixtures/cfg_{i}.json" for i in range(15))
        qasm_rec = _make_rec(
            source_id="quera_bloqade_kirin",
            source_path="bloqade-circuit/test/reset.qasm",
            modality="circuit_qasm",
            language="openqasm3",
            text=(
                f"# [compiler: bloqade | architecture=quera_gemini_neutral_atom_kirin_ir | "
                f"assumptions=native_gates=GlobalR+LocalRz+CZ | config_files={long_cfgs}]\n"
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncz q[0], q[1];\n'
            ),
        )
        new_qasm, changed, _ = rewrite_header_for_language(qasm_rec)
        self.assertTrue(changed)
        first_line = new_qasm.splitlines()[0]
        self.assertTrue(first_line.startswith("// ["))
        self.assertLessEqual(len(first_line), 120)
        self.assertNotIn("config_files=", first_line)

        # C++ with `# [sdk: qpanda2]` + `# File:` -> `//` while preserving `#include`
        cpp_rec = _make_rec(
            source_id="originq_qpanda2_qpanda3",
            source_path="QPanda-2/Core/Gate.cpp",
            modality="code",
            language="cpp",
            text='# [sdk: qpanda2]\n# File: QPanda-2/Core/Gate.cpp\n#include <vector>\nint apply_cz() { return 0; }\n',
        )
        new_cpp, changed_cpp, _ = rewrite_header_for_language(cpp_rec)
        self.assertTrue(changed_cpp)
        cpp_lines = new_cpp.splitlines()
        self.assertEqual(cpp_lines[0], "// [sdk: qpanda2]")
        self.assertEqual(cpp_lines[1], "// File: QPanda-2/Core/Gate.cpp")
        self.assertEqual(cpp_lines[2], "#include <vector>")

        # JSON / structured_data (`qaoakit`) -> strip `# [...]` completely
        qaoa_rec = _make_rec(
            source_id="qaoakit",
            source_path="data/3_regular/g1.json",
            modality="structured_data",
            language="json",
            text='# [source: qaoakit | n_nodes=8 | p=1]\n{"edges": [[0, 1], [1, 2]], "p": 1}\n',
        )
        new_json, changed_json, _ = rewrite_header_for_language(qaoa_rec)
        self.assertTrue(changed_json)
        self.assertTrue(new_json.startswith('{"edges":'))
        self.assertEqual(json.loads(new_json)["p"], 1)

        # Non-quantum utility script (`Enola/animation.py`) -> strip `[compiler: ...]` header completely
        anim_rec = _make_rec(
            source_id="ucla_vast_enola",
            source_path="Enola/animation.py",
            modality="code",
            language="python",
            text=(
                "# [compiler: enola | architecture=dpqa_reconfigurable_neutral_atom | config_files=a.json,b.json]\n"
                "import matplotlib.pyplot as plt\ndef draw_frame(xs, ys):\n    plt.scatter(xs, ys)\n"
            ),
        )
        new_anim, changed_anim, actions = rewrite_header_for_language(anim_rec)
        self.assertTrue(changed_anim)
        self.assertTrue(actions.get("stripped_compiler_header_non_quantum"))
        self.assertFalse(new_anim.startswith("# [compiler:"))

        # Real neutral-atom router script -> keep shortened `# [compiler: ...]` <= 120 chars
        router_rec = _make_rec(
            source_id="ucla_vast_enola",
            source_path="Enola/enola/router/codegen.py",
            modality="code",
            language="python",
            text=(
                f"# [compiler: enola | architecture=dpqa_reconfigurable_neutral_atom | config_files={long_cfgs}]\n"
                "def schedule_cz_layers(qubits, aod_zones):\n    return [('cz', q0, q1) for q0, q1 in qubits]\n"
            ),
        )
        new_router, changed_router, _ = rewrite_header_for_language(router_rec)
        self.assertTrue(changed_router)
        self.assertTrue(new_router.splitlines()[0].startswith("# [compiler: enola"))
        self.assertLessEqual(len(new_router.splitlines()[0]), 120)

        # Verifier P1 regressions: Lean 4 `# File:` -> `-- File:`, LaTeX `# File:` -> `% File:`,
        # JSON `# File:` stripped, and blank line between `# [...]` and `# File:` on C++
        lean_rec = _make_rec(
            source_id="deepmind_formal_quantum",
            source_path="QuantumComputation/Gate.lean",
            modality="code",
            language="lean",
            text="# File: QuantumComputation/Gate.lean\ntheorem h_sq : True := by trivial\n",
        )
        new_lean, ch_lean, _ = rewrite_header_for_language(lean_rec)
        self.assertTrue(ch_lean)
        self.assertTrue(new_lean.startswith("-- File: QuantumComputation/Gate.lean\n"))

        tex_rec = _make_rec(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2405.06183/main.tex",
            modality="paper_latex",
            language="latex",
            text="# File: tex/2405.06183/main.tex\n\\section{Intro}\nQuantum compilation.\n",
        )
        new_tex, ch_tex, _ = rewrite_header_for_language(tex_rec)
        self.assertTrue(ch_tex)
        self.assertTrue(new_tex.startswith("% File: tex/2405.06183/main.tex\n"))

        json_file_rec = _make_rec(
            source_id="qaoakit",
            source_path="data/table.json",
            modality="structured_data",
            language="json",
            text='# Table: data/table.json\n{"edges": [[0, 1]]}\n',
        )
        new_jf, ch_jf, _ = rewrite_header_for_language(json_file_rec)
        self.assertTrue(ch_jf)
        self.assertTrue(new_jf.startswith('{"edges":'))

        cpp_blank_rec = _make_rec(
            source_id="originq_qpanda2_qpanda3",
            source_path="QPanda-2/Core/Gate.cpp",
            modality="code",
            language="cpp",
            text="# [sdk: qpanda2]\n\n# File: QPanda-2/Core/Gate.cpp\n#include <vector>\n",
        )
        new_cpp_b, ch_cpp_b, _ = rewrite_header_for_language(cpp_blank_rec)
        self.assertTrue(ch_cpp_b)
        self.assertEqual(new_cpp_b.splitlines()[0], "// [sdk: qpanda2]")
        self.assertEqual(new_cpp_b.splitlines()[2], "// File: QPanda-2/Core/Gate.cpp")

    def test_verifier_p0_mpl2_tier2_and_zstd_cli_fallback_and_feynman_stems(self) -> None:
        # P0 #1: MPL-2.0 MUST be Tier-2 (never Tier-1 commercial permissive)
        self.assertEqual(classify_license_tier("MPL-2.0"), "tier2_research")
        self.assertEqual(classify_license_tier("MIT / MPL-2.0"), "tier2_research")
        self.assertEqual(classify_license_tier("Apache-2.0"), "tier1_permissive")
        self.assertEqual(classify_license_tier("CC-BY-4.0"), "tier1_permissive")

        # P1 #3: All 47 Feynman stems synced with aug_verifier.FEYNMAN_EVAL_STEMS
        self.assertGreaterEqual(len(FEYNMAN_OOD_EVAL_STEMS), 47)
        for stem in ("tof_3", "adder_8", "ham_7", "hwb4", "miller_11", "graycode6", "decod24_v2", "4gt13_92"):
            self.assertIn(stem, FEYNMAN_OOD_EVAL_STEMS)

        # P0 #2: AtomicJsonlWriter & iter_jsonl work cleanly under zstd CLI fallback (`_zstd = None`)
        if pipeline_common._find_zstd_cli() is not None:
            orig_zstd = pipeline_common._zstd
            try:
                pipeline_common._zstd = None
                with tempfile.TemporaryDirectory() as tmp:
                    out_p = Path(tmp) / "cli_fallback.jsonl.zst"
                    rec = _make_rec(
                        source_id="test_cli_zstd",
                        source_path="a.py",
                        text="print('zstd cli fallback ok')\n",
                    )
                    with AtomicJsonlWriter(out_p) as w:
                        w.write(rec)
                    self.assertIsNotNone(w.stats)
                    assert w.stats is not None
                    self.assertEqual(w.stats.record_count, 1)
                    rows = [r for _, r in iter_jsonl(out_p)]
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["id"], rec["id"])
            finally:
                pipeline_common._zstd = orig_zstd

    def test_rule5_feynman_qc_conversion_pure_qasm2(self) -> None:
        qc_rec = _make_rec(
            source_id="feynman_circuits",
            source_path="feynman/benchmarks/qc/fprenorm.qc",
            modality="circuit_qasm",
            language="openqasm2",
            license_name="BSD-3-Clause",
            text=(
                "# [source: feynman | format: qc+openqasm2 | file: feynman/benchmarks/qc/fprenorm.qc]\n"
                "## Feynman .qc\n```qc\n.v a b\nBEGIN\nH a\ntof a b\nEND\n```\n\n"
                "## OpenQASM 2.0\n```qasm\nOPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n```"
            ),
        )
        pure_qasm, meta = convert_feynman_qc_record_to_qasm2(qc_rec)
        self.assertIsNotNone(pure_qasm)
        assert pure_qasm is not None
        self.assertTrue(pure_qasm.startswith("OPENQASM 2.0;"))
        self.assertNotIn("```", pure_qasm)
        self.assertTrue(meta["converted_from_qc"])

    def test_rule7_strip_mdx_jsx_preserves_code_blocks(self) -> None:
        mdx = (
            '# [sdk: qiskit==2.x]\n<span id="qiskit-transpile" />\n\n'
            '<Class id="qiskit.transpiler.PassManager" isDedicatedPage={true}>\n'
            "Runs transpiler passes.\n"
            '<Admonition type="note" title="Migration">\nUse `generate_preset_pass_manager`.\n</Admonition>\n'
            "```cpp\nstd::vector<int> v;\n```\n"
            "</Class>\n"
        )
        cleaned, changed = strip_mdx_jsx_tags(mdx)
        self.assertTrue(changed)
        self.assertNotIn("<span", cleaned)
        self.assertNotIn("<Class", cleaned)
        self.assertNotIn("</Class>", cleaned)
        self.assertIn("## Class `qiskit.transpiler.PassManager`", cleaned)
        self.assertIn("> **Migration:**", cleaned)
        self.assertIn("std::vector<int> v;", cleaned)

    def test_rule9_strict_qiskit_0x_and_textbook_stale_outputs(self) -> None:
        nb_text = (
            "# [source: qiskit_textbook | deprecated_0x_code_stripped: true]\n"
            "# Notebook: textbook/notebooks/simon.ipynb\n\n"
            "## Simon's Algorithm\nDerivation of quantum period finding.\n\n"
            "```python\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\n```\n"
            "```text\n# Output\nwarn_package('aqua', 'qiskit-terra', 'qiskit.aqua')\n"
            "The qiskit-aqua package is deprecated.\n<IPython.core.display.HTML object>\n```\n"
        )
        cleaned_nb, changed = strip_textbook_stale_outputs(nb_text)
        self.assertTrue(changed)
        self.assertNotIn("warn_package", cleaned_nb)
        self.assertNotIn("IPython.core.display.HTML", cleaned_nb)
        self.assertIn("Simon's Algorithm", cleaned_nb)
        # After stripping stale output, no strict 0.x leak remains!
        nb_rec = _make_rec(
            source_id="qiskit_textbook_and_quantumkatas",
            source_path="textbook/notebooks/simon.ipynb",
            modality="notebook",
            language="en+python",
            text=cleaned_nb,
        )
        self.assertEqual(detect_strict_qiskit_0x_leak(nb_rec), [])

        # Strict 0.x leak dropped on non-migration record
        leak_rec = _make_rec(
            source_id="supermarq_and_qedc",
            source_path="qedc/qft.py",
            modality="code",
            language="python",
            text="from qiskit import QuantumCircuit, Aer, execute\nbackend = Aer.get_backend('qasm_simulator')\nexecute(qc, backend, shots=1024)\n",
        )
        hits = detect_strict_qiskit_0x_leak(leak_rec)
        self.assertIn("qasm_simulator", hits)
        self.assertIn("Aer.get_backend", hits)
        self.assertIn("execute_quantum_circuit", hits)

        # Explicit migration guide MUST be preserved!
        mig_rec = _make_rec(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/guides/v2-migration.mdx",
            modality="doc_markdown",
            language="en+python",
            text="# [sdk: qiskit==2.x | migration_guide: true]\nReplace `Aer.get_backend('qasm_simulator')` and `BasicAer` with `StatevectorSampler`.\n",
            extra_quality={"adapter_meta": {"is_migration_guide": True}},
        )
        self.assertEqual(detect_strict_qiskit_0x_leak(mig_rec), [])

    def test_rule10_boilerplate_reno_cirq_html_qutrunk_rst(self) -> None:
        reno = _make_rec(
            source_id="ibm_qiskit_core",
            source_path="qiskit/releasenotes/notes/0.x/fix-bug-1234.yaml",
            modality="code",
            language="yaml",
            text="fixes:\n  - Fixed legacy bug.\n",
        )
        stub_init = _make_rec(
            source_id="google_cirq_recirq",
            source_path="Cirq/cirq-core/cirq/foo/__init__.py",
            modality="code",
            language="python",
            text="# File: Cirq/cirq-core/cirq/foo/__init__.py\nfrom .bar import Baz\n",
        )
        cirq_html = _make_rec(
            source_id="google_cirq_recirq",
            source_path="Cirq/cirq-core/README.md",
            modality="doc_markdown",
            language="en",
            text='<div align="center">\n<img width="220px" src="logo.svg">\n<table><tr><td>Hi</td></tr></table></div>',
        )
        qutrunk_rst = _make_rec(
            source_id="qudoor_qutrunk",
            source_path="qutrunk/docs/qutrunk.backends.rst",
            modality="doc_markdown",
            language="en",
            text="qutrunk.backends package\n========================\n\nSubmodules\n----------\n\n.. automodule:: qutrunk.backends\n",
        )
        self.assertTrue(is_repo_boilerplate_or_reno(reno)[0])
        self.assertTrue(is_repo_boilerplate_or_reno(stub_init)[0])
        self.assertTrue(is_repo_boilerplate_or_reno(cirq_html)[0])
        self.assertTrue(is_repo_boilerplate_or_reno(qutrunk_rst)[0])

    def test_rule11_latex_noise_and_lean_sorry(self) -> None:
        preamble = _make_rec(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/1902.03178/defs.tex",
            modality="paper_latex",
            language="latex",
            text="\\newcommand{\\ket}[1]{|#1\\rangle}\n\\newcommand{\\bra}[1]{\\langle#1|}\n",
        )
        qcircuit = _make_rec(
            source_id="ibm_qiskit_core",
            source_path="qiskit/test/python/visualization/references/test_cnot.tex",
            modality="paper_latex",
            language="latex",
            text="\\scalebox{1.0}{\\Qcircuit @C=1.0em { \\gate{X} & \\qw }}",
        )
        shell_tex = _make_rec(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2401.00001/main.tex",
            modality="paper_latex",
            language="latex",
            text="\\documentclass{article}\n\\begin{document}\n\\input{sec1}\n\\input{sec2}\n\\end{document}\n",
        )
        clean_paper = _make_rec(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2405.06183/paper.tex",
            modality="paper_latex",
            language="latex",
            license_name="CC-BY-4.0",
            text=(
                "\\section{Neutral-Atom Compilation}\n"
                "We study zoned neutral-atom architectures with acousto-optic deflectors (AOD) and "
                "Rydberg blockade CZ entanglement zones, minimizing shuttling overhead and parallel CZ depth."
            ),
        )
        self.assertTrue(is_latex_noise(preamble)[0])
        self.assertTrue(is_latex_noise(qcircuit)[0])
        self.assertTrue(is_latex_noise(shell_tex)[0])
        self.assertFalse(is_latex_noise(clean_paper)[0])

        self.assertTrue(detect_lean_sorry("theorem foo : True := by\n  sorry\n"))
        self.assertFalse(detect_lean_sorry("-- comment mentioning sorry\ntheorem foo : True := by\n  trivial\n"))

    def test_rule12_qco_hash_parity_and_difficulty_meta(self) -> None:
        qasm_a = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
            "qreg q[3];\nh q[0];\nt q[1];\ncx q[0], q[1];\ncz q[1], q[2];\n"
        )
        # Relabeled qubit order (swap 0 <-> 2)
        qasm_relabeled = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
            "qreg q[3];\nh q[2];\nt q[1];\ncx q[2], q[1];\ncz q[1], q[0];\n"
        )
        hashes_a = compute_qco_circuit_hashes(qasm_a)
        hashes_b = compute_qco_circuit_hashes(qasm_relabeled)
        self.assertIsNotNone(hashes_a)
        self.assertIsNotNone(hashes_b)
        assert hashes_a is not None and hashes_b is not None
        # Canonical hashes differ under relabeling, but relabel-invariant hashes MUST match identically!
        self.assertNotEqual(hashes_a[0], hashes_b[0])
        self.assertEqual(hashes_a[1], hashes_b[1])

        # Verify byte-for-byte parity with real `qco.dsl` if present in sibling workspace or QCO_SCALING_LAB_DIR
        qco_repo = Path(
            os.environ.get("QCO_SCALING_LAB_DIR")
            or (Path(__file__).resolve().parents[2] / "qco-scaling-lab")
        )
        if (qco_repo / "qco" / "dsl.py").is_file():
            sys.path.insert(0, str(qco_repo))
            try:
                from qco.dsl import canonical_circuit_hash, qasm_to_dsl, relabel_invariant_hash  # type: ignore

                dsl_a = qasm_to_dsl(qasm_a)
                self.assertEqual(hashes_a[0], canonical_circuit_hash(dsl_a))
                self.assertEqual(hashes_a[1], relabel_invariant_hash(dsl_a))
            finally:
                sys.path.remove(str(qco_repo))

        # Check Layer-5 structural fingerprint invariance under qubit relabeling
        qasm_8g_a = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\n'
            "h q[0];\ncx q[0],q[1];\nt q[1];\ncz q[1],q[2];\n"
            "h q[2];\ncx q[2],q[0];\ns q[0];\ntdg q[1];\n"
        )
        qasm_8g_b = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\n'
            "h q[2];\ncx q[2],q[0];\nt q[0];\ncz q[0],q[1];\n"
            "h q[1];\ncx q[1],q[2];\ns q[2];\ntdg q[0];\n"
        )
        self.assertEqual(
            compute_structural_circuit_fingerprint(qasm_8g_a),
            compute_structural_circuit_fingerprint(qasm_8g_b),
        )

        # Check difficulty metadata
        rec_ct = _make_rec(
            source_id="mqt_bench",
            source_path="alg/test.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text=qasm_a,
        )
        dmeta = compute_qasm_difficulty_meta(rec_ct)
        self.assertEqual(dmeta["qubits_bucket"], "q1_4")
        self.assertEqual(dmeta["gates_bucket"], "g1_20")
        self.assertTrue(dmeta["is_clifford_t"])
        self.assertTrue(dmeta["has_cz"])
        self.assertEqual(dmeta["qasm_version"], "2.0")

    def test_v2_2_fix1_zac_runtime_timing_logs_zero_fp(self) -> None:
        # True positive 1: ZAC result/time flattened log
        timing_flat = _make_rec(
            source_id="ucla_vast_zac",
            source_path="ZAC/result/zac/arch_eval/full_2aod/time/bv_n14_transpiled_time.json",
            modality="structured_data",
            language="python+en",
            text=(
                "# [compiler: zac | arch=zoned_neutral_atom]\n"
                "scheduling: 4.17e-5\n"
                "initial placement: 17.47\n"
                "intermediate placement: 0.036\n"
                "routing: 0.004\n"
                "total: 17.53\n"
            ),
        )
        # True positive 2: raw JSON timing log even at generic path
        timing_json = _make_rec(
            source_id="ucla_vast_zac",
            source_path="ZAC/result/zac/exp1/metrics.json",
            modality="structured_data",
            language="json",
            text='{"scheduling": 0.0001, "initial placement": 12.4, "routing": 0.02, "total": 12.42}',
        )
        # Zero FP: real ZAC hardware spec JSON
        hw_spec = _make_rec(
            source_id="ucla_vast_zac",
            source_path="ZAC/hardware_spec/full_architecture.json",
            modality="structured_data",
            language="python+en",
            text=(
                "name: full_compute_store_architecture\n"
                'operation_duration: {"1qGate": 52, "atom_transfer": 15, "rydberg": 0.36}\n'
                'storage_zones: [{"zone_id": 0}]\n'
            ),
        )
        # Zero FP: real ZAC fidelity summary JSON
        fidelity_rec = _make_rec(
            source_id="ucla_vast_zac",
            source_path="ZAC/result/zac/arch_eval/full_2aod/fidelity/bv_n14_transpiled_fidelity.json",
            modality="structured_data",
            language="python+en",
            text=(
                "cir_fidelity: 0.866\ncir_fidelity_1q_gate: 0.991\n"
                "cir_fidelity_2q_gate: 0.937\ncir_duration: 1634.0\n"
            ),
        )
        # Zero FP: ZAC router Python code & QASM benchmark
        zac_py = _make_rec(
            source_id="ucla_vast_zac",
            source_path="ZAC/zac/scheduler/scheduler.py",
            modality="code",
            language="python",
            text="def schedule_layers(cz_gates):\n    return {'scheduling': 0, 'total': len(cz_gates)}\n",
        )
        zac_qasm = _make_rec(
            source_id="ucla_vast_zac",
            source_path="ZAC/benchmark/toy_example/ghz_time.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\n',
        )
        self.assertTrue(is_zac_runtime_timing_log(timing_flat)[0])
        self.assertTrue(is_zac_runtime_timing_log(timing_json)[0])
        self.assertFalse(is_zac_runtime_timing_log(hw_spec)[0])
        self.assertFalse(is_zac_runtime_timing_log(fidelity_rec)[0])
        self.assertFalse(is_zac_runtime_timing_log(zac_py)[0])
        self.assertFalse(is_zac_runtime_timing_log(zac_qasm)[0])

    def test_v2_2_fix2_qiskit_0x_release_notes_never_tagged_2x(self) -> None:
        rn_029 = _make_rec(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/api/qiskit/release-notes/0.29.mdx",
            modality="doc_markdown",
            language="en+python",
            text=(
                "# [sdk: qiskit==2.x]\n# Qiskit 0.29 release notes\n\n"
                "## 0.29.1\n\n### Terra 0.18.2\n\n#### Bug Fixes\n\n"
                "* Fixed an issue with [`assemble()`](/docs/api/qiskit/0.46/compiler#qiskit.compiler.assemble).\n"
            ),
            extra_quality={"adapter_meta": {"adapter": "qiskit_v2", "sdk_version": "qiskit==2.x", "is_migration_guide": False}},
        )
        rn_042 = _make_rec(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/api/qiskit/release-notes/0.42.mdx",
            modality="doc_markdown",
            language="en+python",
            text="# [sdk: qiskit==2.x]\n# Qiskit 0.42 release notes\n\n### Terra 0.23.3\n\nBug fixes.\n",
        )
        rn_14 = _make_rec(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/api/qiskit/release-notes/1.4.mdx",
            modality="doc_markdown",
            language="en+python",
            text="# [sdk: qiskit==2.x]\n# Qiskit SDK 1.4 release notes\n\nFinal 1.x release.\n",
        )
        rn_26 = _make_rec(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/api/qiskit/release-notes/2.6.mdx",
            modality="doc_markdown",
            language="en+python",
            text="# [sdk: qiskit==2.x]\n# Qiskit SDK 2.6 release notes\n\nUse `generate_preset_pass_manager`.\n",
        )
        core_comment = _make_rec(
            source_id="ibm_qiskit_core",
            source_path="qiskit/qiskit/circuit/instructionset.py",
            modality="code",
            language="python",
            text="# [sdk: qiskit==2.x]\n# Historically updated since Terra 0.25.\nclass InstructionSet:\n    pass\n",
        )
        mig_guide = _make_rec(
            source_id="qiskit_transpiler_migration_docs",
            source_path="docs/guides/v2-migration.mdx",
            modality="doc_markdown",
            language="en+python",
            text="# [sdk: qiskit==2.x | migration_guide: true]\nMigrate from `qiskit.compiler.assemble()` to SamplerV2.\n",
            extra_quality={"adapter_meta": {"is_migration_guide": True}},
        )
        self.assertTrue(is_qiskit_0x_release_note(rn_029)[0])
        self.assertTrue(is_qiskit_0x_release_note(rn_042)[0])
        self.assertIn("qiskit_0x_release_note_path", detect_strict_qiskit_0x_leak(rn_029))
        stripped_029 = strip_erroneous_qiskit_2x_tag(rn_029)
        self.assertNotIn("qiskit==2.x", stripped_029["text"])
        self.assertNotEqual(stripped_029["quality_signals"]["adapter_meta"]["sdk_version"], "qiskit==2.x")

        # 1.x release note routed to version dups; 2.6 release note, core Python comment, and migration guide preserved!
        self.assertTrue(is_qiskit_versioned_api_dup(rn_14)[0])
        self.assertFalse(is_qiskit_0x_release_note(rn_26)[0])
        self.assertFalse(is_qiskit_versioned_api_dup(rn_26)[0])
        self.assertEqual(detect_strict_qiskit_0x_leak(rn_26), [])
        self.assertFalse(is_qiskit_0x_release_note(core_comment)[0])
        self.assertEqual(detect_strict_qiskit_0x_leak(core_comment), [])
        self.assertFalse(is_qiskit_0x_release_note(mig_guide)[0])
        self.assertEqual(detect_strict_qiskit_0x_leak(mig_guide), [])

    def test_v2_2_fix3_arxiv_latex_figure_layout_strip_preserves_math(self) -> None:
        noisy_paper = (
            "\\documentclass[twocolumn]{article}\n"
            "\\usepackage{graphicx}\n"
            "\\title{Neutral-Atom Routing}\n"
            "\\begin{document}\n"
            "\\maketitle\n"
            "\\begin{figure*}[!t]\n"
            "\\centering\n"
            "\\includegraphics[width=0.8\\textwidth]{figs/arch.pdf}\n"
            "\\caption{Overview of the zoned array.}\n"
            "\\label{fig:arch}\n"
            "\\end{figure*}\n\n"
            "\\section{Formulation}\n"
            "\\noindent We minimize Rydberg CZ depth.\\vspace{-10pt}\n"
            "Let $H = \\sum_i Z_i$\\hspace{1em}denote the Hamiltonian:\n"
            "\\begin{equation}\n"
            "U(\\theta) = \\exp(-i \\theta H)\n"
            "\\end{equation}\n"
            "\\begin{figure}\n"
            "\\centering\n"
            "\\begin{align}\n"
            "X Z &= - Z X \\\\\n"
            "H X H &= Z\n"
            "\\end{align}\n"
            "\\caption{Clifford conjugation identities.}\n"
            "\\end{figure}\n"
            "Inline diagram \\scalebox{0.75}{\\includegraphics{inline.pdf}} ends here.\n"
            "\\begin{proof}\nImmediate from $H^2 = I$.\n\\end{proof}\n"
            "\\end{document}\n"
        )
        cleaned, changed = clean_arxiv_latex_noise(noisy_paper)
        self.assertTrue(changed)
        self.assertNotIn("\\begin{figure", cleaned)
        self.assertNotIn("\\end{figure", cleaned)
        self.assertNotIn("\\includegraphics", cleaned)
        self.assertNotIn("\\vspace", cleaned)
        self.assertNotIn("\\hspace", cleaned)
        self.assertNotIn("\\documentclass", cleaned)
        self.assertNotIn("\\usepackage", cleaned)
        self.assertNotIn("\\begin{document}", cleaned)
        # Equations, pure-math figure content, title, proofs, and prose MUST be preserved!
        self.assertIn("\\title{Neutral-Atom Routing}", cleaned)
        self.assertIn("\\section{Formulation}", cleaned)
        self.assertIn("\\begin{equation}\nU(\\theta) = \\exp(-i \\theta H)\n\\end{equation}", cleaned)
        self.assertIn("\\begin{align}\nX Z &= - Z X \\\\\nH X H &= Z\n\\end{align}", cleaned)
        self.assertIn("\\begin{proof}\nImmediate from $H^2 = I$.\n\\end{proof}", cleaned)
        self.assertIn("Let $H = \\sum_i Z_i$ denote the Hamiltonian:", cleaned)

        # Figure-only `.tex` file cleans down to empty string
        fig_only = (
            "\\begin{figure}[t]\n\\centering\n"
            "\\includegraphics[width=\\columnwidth]{figures/err.pdf}\n"
            "\\caption{Error rate plot.}\n\\end{figure}\n"
        )
        cleaned_fo, ch_fo = clean_arxiv_latex_noise(fig_only)
        self.assertTrue(ch_fo)
        self.assertEqual(cleaned_fo, "")

        # Bundled IEEEtran template how-to manual quarantined by is_latex_noise
        ieee_manual = _make_rec(
            source_id="arxiv_quant_ph_compilation_papers",
            source_path="tex/2306.02264/New_IEEEtran_how-to.tex",
            modality="paper_latex",
            language="latex",
            text="\\title{How to Use the IEEEtran \\LaTeX \\ Templates}\n\\section{Introduction}\nTemplate guide.\n",
        )
        self.assertTrue(is_latex_noise(ieee_manual)[0])

    def test_v2_2_fix4_short_config_stubs_preserve_small_qasm_and_lean4(self) -> None:
        rustfmt = _make_rec(
            source_id="ibm_qiskit_core",
            source_path="qiskit/rustfmt.toml",
            modality="code",
            language="toml",
            text='# [sdk: qiskit==2.x]\n# File: qiskit/rustfmt.toml\nedition = "2024"\nstyle_edition = "2024"\n',
        )
        myst_inc = _make_rec(
            source_id="mqt_qcec",
            source_path="qcec/docs/UPGRADING.md",
            modality="doc_markdown",
            language="cpp+python",
            text="```{include} ../UPGRADING.md\n\n```\n",
        )
        ver_py = _make_rec(
            source_id="pasqal_pulser",
            source_path="Pulser/pulser-core/pulser/_version.py",
            modality="code",
            language="python",
            text='# [sdk: pasqal_pulser]\n# Copyright 2020 Pulser\n__version__ = "1.5.0"\n',
        )
        build_sh = _make_rec(
            source_id="originq_qpanda2_qpanda3",
            source_path="QPanda-2/build.sh",
            modality="code",
            language="bash",
            text="#!/bin/sh\nmkdir -p build\ncd build\ncmake ..\nmake\n",
        )
        cmake_hint = _make_rec(
            source_id="stim_and_qiskit_aer",
            source_path="qiskit-aer/cmake/README.md",
            modality="doc_markdown",
            language="cpp+python",
            text="Copy FindBLAS.cmake to your cmake Modules directory.\n",
        )
        apidoc_rst = _make_rec(
            source_id="ibm_qiskit_core",
            source_path="qiskit/docs/apidoc/circuit.rst",
            modality="doc_markdown",
            language="python+rust+en",
            text="# [sdk: qiskit==2.x]\n.. _qiskit-circuit:\n\n.. automodule:: qiskit.circuit\n   :no-members:\n",
        )
        # MUST NOT be harmed: small valid QASM circuit, small Lean4 proof, real Qiskit C API doc, real small quantum code
        small_qasm = _make_rec(
            source_id="mqt_bench",
            source_path="alg/bell.qasm",
            modality="circuit_qasm",
            language="openqasm2",
            text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n',
        )
        small_lean = _make_rec(
            source_id="deepmind_formal_quantum",
            source_path="QuantumComputation/XGate.lean",
            modality="code",
            language="lean",
            text="theorem x_sq : True := by trivial\n",
        )
        small_c_doc = _make_rec(
            source_id="ibm_qiskit_core",
            source_path="qiskit/docs/cdoc/qk-circuit.rst",
            modality="doc_markdown",
            language="python+rust+en",
            text=(
                "# [sdk: qiskit==2.x]\n.. code-block:: c\n\n   typedef struct QkCircuit QkCircuit;\n\n"
                "The fundamental element of quantum computing is the quantum circuit.\n"
            ),
        )
        small_cpp_code = _make_rec(
            source_id="mqt_qcec",
            source_path="src/EquivalenceChecker.cpp",
            modality="code",
            language="cpp",
            text="bool verify_dd_equivalence() { return true; }\n",
        )

        self.assertTrue(is_short_config_or_doc_stub(rustfmt)[0])
        self.assertTrue(is_short_config_or_doc_stub(myst_inc)[0])
        self.assertTrue(is_short_config_or_doc_stub(ver_py)[0])
        self.assertTrue(is_short_config_or_doc_stub(build_sh)[0])
        self.assertTrue(is_short_config_or_doc_stub(cmake_hint)[0])
        self.assertTrue(is_short_config_or_doc_stub(apidoc_rst)[0])
        self.assertFalse(is_short_config_or_doc_stub(small_qasm)[0])
        self.assertFalse(is_short_config_or_doc_stub(small_lean)[0])
        self.assertFalse(is_short_config_or_doc_stub(small_c_doc)[0])
        self.assertFalse(is_short_config_or_doc_stub(small_cpp_code)[0])

    def test_v2_2_fix5_html_logo_strip_and_sphinx_rst_preserve_fenced_code(self) -> None:
        doc_html = (
            '<div align="center">\n'
            '<img alt="Qualtran logo" width="340px" src="https://example.org/logo.svg">\n'
            "<br>\n\n"
            "Python package for fault-tolerant quantum algorithms research.\n\n"
            "[Installation](#installation) &ndash;\n[Usage](#usage)\n"
            "</div>\n\n"
            '<table class="tfo-notebook-buttons" align="left">\n'
            '  <td><a href="https://colab.research.google.com"><img src="colab.png" />Run in Colab</a></td>\n'
            "</table>\n\n"
            "```html\n<div align=\"center\"><img src=\"keep_me_in_code.png\"></div>\n```\n\n"
            "Inline math <img align=center src=\"https://latex.codecogs.com/svg.latex?P,Q\"> stays.\n"
        )
        cleaned_html, ch_html = strip_html_logo_blocks(doc_html)
        self.assertTrue(ch_html)
        self.assertNotIn("Qualtran logo", cleaned_html)
        self.assertNotIn("tfo-notebook-buttons", cleaned_html)
        self.assertIn("Python package for fault-tolerant quantum algorithms research.", cleaned_html)
        # Fenced HTML code block and codecogs inline LaTeX image MUST be preserved verbatim!
        self.assertIn('<div align="center"><img src="keep_me_in_code.png"></div>', cleaned_html)
        self.assertIn("latex.codecogs.com/svg.latex?P,Q", cleaned_html)

        doc_rst = (
            ".. _demo-anchor:\n\n"
            "Rydberg Demo\n============\n\n"
            ".. toctree::\n   :maxdepth: 2\n\n   page1\n   page2\n\n"
            ".. math::\n   :label: eq:ryd\n\n"
            "   H = \\sum_{i<j} \\frac{C_6}{R_{ij}^6} n_i n_j\n\n"
            "Where :math:`n_i = |r_i\\rangle\\langle r_i|`.\n\n"
            ".. note::\n\n   Use Rydberg blockade for native CZ gates.\n\n"
            ".. code-block:: python\n   :linenos:\n\n"
            "   def build_cz():\n"
            "       return 'cz q[0], q[1];'\n\n"
            "```python\n# Existing fenced block with literal RST comment must stay untouched!\n"
            "s = '.. toctree::\\n   .. code-block:: python'\n```\n"
        )
        cleaned_rst, ch_rst = normalize_sphinx_rst_directives(doc_rst)
        self.assertTrue(ch_rst)
        self.assertNotIn(".. _demo-anchor:", cleaned_rst)
        self.assertIn("$$\nH = \\sum_{i<j} \\frac{C_6}{R_{ij}^6} n_i n_j\n$$", cleaned_rst)
        self.assertIn("Where $n_i = |r_i\\rangle\\langle r_i|$.", cleaned_rst)
        self.assertIn("> **Note:** Use Rydberg blockade for native CZ gates.", cleaned_rst)
        self.assertIn("```python\ndef build_cz():\n    return 'cz q[0], q[1];'\n```", cleaned_rst)
        # Fenced block preserved verbatim while outer `.. toctree::` was stripped!
        self.assertIn("s = '.. toctree::\\n   .. code-block:: python'", cleaned_rst)
        non_code_rst = "\n".join(cleaned_rst.split("```")[0::2])
        self.assertNotIn(".. toctree::", non_code_rst)
        self.assertNotIn(".. code-block::", non_code_rst)

        # Clean Markdown doc without RST directives MUST return unchanged `(text, False)`!
        clean_md = "# Quantum Fourier Transform\n\nUses $O(n^2)$ controlled phase gates.\n\n```python\nprint('ok')\n```\n"
        unchanged_md, md_ch = normalize_sphinx_rst_directives(clean_md)
        self.assertFalse(md_ch)
        self.assertEqual(unchanged_md, clean_md)


class TestV2RefinerAndPackagerEndToEnd(unittest.TestCase):
    """End-to-end integration test exercising all 12 refiner rules, conservation, schema, and all 6 manifests."""

    def _build_mock_v1_corpus(self, v1_root: Path) -> Tuple[Path, Path]:
        v1_root.mkdir(parents=True, exist_ok=True)
        v1_final = v1_root / "final"

        # Build a locked qco eval_hashes.json containing one canonical/relabel circuit hash
        eval_circuit_qasm = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\n'
            "h q[0];\ncx q[0], q[1];\nt q[1];\ncx q[1], q[2];\ns q[2];\ncz q[2], q[3];\ntdg q[3];\nh q[3];\n"
        )
        qco_ch, qco_rh = compute_qco_circuit_hashes(eval_circuit_qasm)  # type: ignore[misc]
        eval_hashes_path = v1_root / "eval_hashes.json"
        eval_hashes_path.write_text(
            json.dumps(
                {
                    "version": "v1",
                    "canonical_hashes": [qco_ch],
                    "relabel_hashes": [qco_rh],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # --- EVAL ISOLATED (All 5 shards) ---
        giant_ternary = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[7] q;\n'
            + ("cx q[0], q[1];\n" * 18000)
        )
        clean_eval_qasm = (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\n'
            "h q[0];\ncz q[0], q[1];\nt q[1];\ncx q[1], q[2];\n"
            "h q[2];\ns q[0];\ncz q[2], q[0];\ntdg q[1];\n"
        )
        _write_v1_shard(
            v1_final,
            "eval_isolated",
            "qcircuitbench",
            [
                _make_rec(
                    source_id="qcircuitbench",
                    source_path="QCircuitBench/qcircuitbench_results/run1/rollout-0.jsonl",
                    modality="qa_benchmark",
                    language="json",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text='{"model": "gpt-5.2", "encrypted_content": "gAAAAABxyz1234567890"}',
                ),
                _make_rec(
                    source_id="qcircuitbench",
                    source_path="QCircuitBench/qcircuitbench_results/run1/skill.md",
                    modality="doc_markdown",
                    language="en",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="# Duplicate Skill Doc\nInstructions for agent rollout.",
                ),
                _make_rec(
                    source_id="qcircuitbench",
                    source_path="QCircuitBench/Oracle_Construction/ternary_simon_n7_k01.qasm",
                    modality="circuit_qasm",
                    language="openqasm3",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text=giant_ternary,
                ),
                _make_rec(
                    source_id="qcircuitbench",
                    source_path="QCircuitBench/Random_Circuits/rand_01.qasm",
                    modality="circuit_qasm",
                    language="openqasm3",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text='OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncz q[0], q[1];\n',
                ),
                _make_rec(
                    source_id="qcircuitbench",
                    source_path="QCircuitBench/Algorithm_Design/grover_3.qasm",
                    modality="circuit_qasm",
                    language="openqasm3",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text=clean_eval_qasm,
                ),
                # Duplicate copy of grover_3.qasm inside benchmark_subset
                _make_rec(
                    source_id="qcircuitbench",
                    source_path="QCircuitBench/benchmark_subset/grover_3.qasm",
                    modality="circuit_qasm",
                    language="openqasm3",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text=clean_eval_qasm,
                ),
            ],
        )

        _write_v1_shard(
            v1_final,
            "eval_isolated",
            "qiskit_humaneval",
            [
                _make_rec(
                    source_id="qiskit_humaneval",
                    source_path="hf_qiskit_humaneval/data/test-00000.parquet#row=0",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="task_id: qiskitHumanEval/0\ndef bell_state_circuit():\n    pass",
                ),
                _make_rec(
                    source_id="qiskit_humaneval",
                    source_path="qiskit-human-eval/dataset/qiskit_humaneval.json#row=0",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="task_id: qiskitHumanEval/0\ndef bell_state_circuit():\n    pass",
                ),
                _make_rec(
                    source_id="qiskit_humaneval",
                    source_path="qiskit-human-eval/scripts/eval.py",
                    modality="code",
                    language="python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="def run_eval_harness():\n    return True\n",
                ),
            ],
        )

        _write_v1_shard(
            v1_final,
            "eval_isolated",
            "quantum_api_drift",
            [
                _make_rec(
                    source_id="quantum_api_drift",
                    source_path="hf_quantum_api_drift/data/test.jsonl#row=0",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="id: qiskitHumanEval/4\nMigrate SamplerV1 to StatevectorSampler in Qiskit 2.0.",
                ),
                _make_rec(
                    source_id="quantum_api_drift",
                    source_path="quantum-api-drift/data/problems/p0.json",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="id: qiskitHumanEval/4\nMigrate SamplerV1 to StatevectorSampler in Qiskit 2.0.",
                ),
                _make_rec(
                    source_id="quantum_api_drift",
                    source_path="quantum-api-drift/lib/rate_limits.py",
                    modality="code",
                    language="python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="MAX_RPM = 60\n",
                ),
            ],
        )

        _write_v1_shard(
            v1_final,
            "eval_isolated",
            "quanbench_plus",
            [
                _make_rec(
                    source_id="quanbench_plus",
                    source_path="quanbench-plus/prompts/qiskit/task_01.json",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="task_id: 01\nConstruct a 3-qubit GHZ state using Qiskit.",
                ),
                _make_rec(
                    source_id="quanbench_plus",
                    source_path="quanbench-plus/canonical_results/task_01.json",
                    modality="qa_benchmark",
                    language="json",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text='{"task_id": "01", "probs": [0.5, 0, 0, 0, 0, 0, 0, 0.5]}',
                ),
                _make_rec(
                    source_id="quanbench_plus",
                    source_path="quanbench-plus/pass_at_k_pipeline/runner.py",
                    modality="code",
                    language="python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="def compute_pass_at_k(n, c, k): return 1.0\n",
                ),
            ],
        )

        _write_v1_shard(
            v1_final,
            "eval_isolated",
            "general_antiforgetting_eval_suite",
            [
                _make_rec(
                    source_id="general_antiforgetting_eval_suite",
                    source_path="mmlu_pro/data/test-00000.parquet#row=0",
                    modality="qa_benchmark",
                    language="en",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="### question\nWhat percent is 131 of 42?\n\n### answer\nJ",
                ),
                _make_rec(
                    source_id="general_antiforgetting_eval_suite",
                    source_path="humaneval_plus/test.jsonl#row=0",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="task_id: HumanEval/0\ndef has_close_elements(numbers, threshold): pass",
                ),
                _make_rec(
                    source_id="general_antiforgetting_eval_suite",
                    source_path="humaneval_plus/data/test-00000.parquet#row=0",
                    modality="qa_benchmark",
                    language="en+python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="task_id: HumanEval/0\ndef has_close_elements(...) [TRUNCATED:100_chars]",
                ),
                _make_rec(
                    source_id="general_antiforgetting_eval_suite",
                    source_path="mmlu_pro/run_gpt4o.py",
                    modality="code",
                    language="python",
                    split_role="eval_only_isolated",
                    stage_tag="eval_isolated",
                    text="def eval_gpt4o(): pass\n",
                ),
            ],
        )

        # --- TRAIN TIER 1 ---
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "neura_parse_quantum_v3_1_0",
            [
                _make_rec(
                    source_id="neura_parse_quantum_v3_1_0",
                    source_path="data/train.parquet#row=100",
                    modality="doc_markdown",
                    language="en",
                    license_name="CC-BY-4.0",
                    text="### Prompt\nReview Checklist; dimension=calibration; metric=secret-key rate; caveat=foo; source=bar. Write a Python source-row QA helper.\ndef build_research_row(): pass",
                ),
                _make_rec(
                    source_id="neura_parse_quantum_v3_1_0",
                    source_path="data/train.parquet#row=1",
                    modality="doc_markdown",
                    language="en",
                    license_name="CC-BY-4.0",
                    text="### Question\nExplain magic state distillation.\n\n### Answer\nMagic state distillation purifies noisy T states using stabilizer codes.",
                ),
            ],
        )

        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "dasatom",
            [
                _make_rec(
                    source_id="dasatom",
                    source_path="Data/qiskit-bench/quantum_volume/qv_32.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text='# [compiler: dasatom | arch=aod]\nOPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n',
                ),
                _make_rec(
                    source_id="dasatom",
                    source_path="DasAtom/DasAtom_fun.py",
                    modality="code",
                    language="python",
                    license_name="BSD-3-Clause",
                    text="# [compiler: dasatom | architecture=dynamic_aod_shuttling_neutral_atom]\ndef route_aod_atoms(qubits, cz_gates):\n    return cz_gates\n",
                ),
                _make_rec(
                    source_id="dasatom",
                    source_path="Data/qiskit-bench/qft/qft_n4.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text='# [compiler: dasatom | architecture=dynamic_aod_shuttling_neutral_atom]\nOPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncz q[0], q[1];\nt q[2];\ncx q[2], q[3];\n',
                ),
            ],
        )

        # Feynman: 1 dup pair (`gf2^32_mult`), 1 lone `.qc` (`fprenorm.qc`), 1 Feynman OOD eval stem (`adder_8.qasm`)
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "feynman_circuits",
            [
                _make_rec(
                    source_id="feynman_circuits",
                    source_path="feynman/benchmarks/qasm/gf2^32_mult.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\nt q[1];\ncx q[0], q[1];\n',
                ),
                _make_rec(
                    source_id="feynman_circuits",
                    source_path="feynman/benchmarks/qc/gf2^32_mult.qc",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text="# [source: feynman | format: qc+openqasm2]\n## OpenQASM 2.0\n```qasm\nOPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[4];\nh q[0];\nt q[1];\ncx q[0], q[1];\n```",
                ),
                _make_rec(
                    source_id="feynman_circuits",
                    source_path="feynman/benchmarks/qc/fprenorm.qc",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text="# [source: feynman | format: qc+openqasm2]\n## Feynman .qc\n```qc\n.v a b\nBEGIN\nH a\ntof a b\nEND\n```\n## OpenQASM 2.0\n```qasm\nOPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n```",
                ),
                _make_rec(
                    source_id="feynman_circuits",
                    source_path="feynman/benchmarks/qasm/adder_8.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\nt q[0];\ncx q[0], q[1];\n',
                ),
            ],
        )

        # MQT Bench: 1 relabeled copy of `eval_circuit_qasm` (MUST hit qco eval_hashes!), 1 giant >32K QASM, 1 clean QASM
        relabeled_qco_leak = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\n'
            "h q[3];\ncx q[3], q[2];\nt q[2];\ncx q[2], q[1];\ns q[1];\ncz q[1], q[0];\ntdg q[0];\nh q[0];\n"
        )
        long_ctx_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[6];\n' + ("cx q[0], q[1];\n" * 10000)
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "mqt_bench",
            [
                _make_rec(
                    source_id="mqt_bench",
                    source_path="alg/leaked_relabeled.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="MIT",
                    text=relabeled_qco_leak,
                ),
                _make_rec(
                    source_id="mqt_bench",
                    source_path="alg/long_circuit.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="MIT",
                    text=long_ctx_qasm,
                ),
                _make_rec(
                    source_id="mqt_bench",
                    source_path="alg/clean_dj_n4.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="MIT",
                    text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nx q[3];\nh q[0];\nh q[1];\nh q[2];\nh q[3];\ncx q[0], q[3];\n',
                ),
            ],
        )

        # OriginQ QPanda2/3: ThirdParty, iris.csv, mojibake, scrubbed secret, clean C++
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "originq_qpanda2_qpanda3",
            [
                _make_rec(
                    source_id="originq_qpanda2_qpanda3",
                    source_path="QPanda-2/ThirdParty/Eigen/Core.h",
                    modality="code",
                    language="cpp",
                    license_name="Apache-2.0",
                    text="# [sdk: qpanda2]\nnamespace Eigen { struct Matrix {}; }\n",
                ),
                _make_rec(
                    source_id="originq_qpanda2_qpanda3",
                    source_path="pyqpanda-algorithm/data/iris.csv#row=1",
                    modality="structured_data",
                    language="csv",
                    license_name="Apache-2.0",
                    text="sepal_length: 5.1, species: setosa",
                ),
                _make_rec(
                    source_id="originq_qpanda2_qpanda3",
                    source_path="QPanda-2/Core/Mojibake.cpp",
                    modality="code",
                    language="cpp",
                    license_name="Apache-2.0",
                    text="# [sdk: qpanda2]\n// \ufffd\ufffd broken gbk comment\nint f() { return 1; }\n",
                ),
                _make_rec(
                    source_id="originq_qpanda2_qpanda3",
                    source_path="QPanda3-doc/tutorials/qcloud.md",
                    modality="doc_markdown",
                    language="en",
                    license_name="Apache-2.0",
                    text="api_key = '[REDACTED_GENERIC_TOKEN_ASSIGNMENT]'\n",
                    extra_quality={"has_secret_match": True, "scrubbed_secrets": True},
                ),
                _make_rec(
                    source_id="originq_qpanda2_qpanda3",
                    source_path="QPanda-2/Core/QCircuit.cpp",
                    modality="code",
                    language="cpp",
                    license_name="Apache-2.0",
                    text="# [sdk: qpanda2]\n#include <iostream>\nvoid apply_h_gate(int q) {}\n",
                ),
            ],
        )

        # Qiskit migration docs: 1 dup v2.3, 1 latest MDX, 1 migration guide with 0.x reference
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "qiskit_transpiler_migration_docs",
            [
                _make_rec(
                    source_id="qiskit_transpiler_migration_docs",
                    source_path="docs/api/qiskit/2.3/qiskit.circuit.QuantumCircuit.mdx",
                    modality="doc_markdown",
                    language="en+python",
                    license_name="Apache-2.0",
                    text="# [sdk: qiskit==2.x]\nOld duplicate v2.3 API doc.",
                ),
                _make_rec(
                    source_id="qiskit_transpiler_migration_docs",
                    source_path="docs/api/qiskit/qiskit.circuit.QuantumCircuit.mdx",
                    modality="doc_markdown",
                    language="en+python",
                    license_name="Apache-2.0",
                    text='# [sdk: qiskit==2.x]\n<span id="qc" />\n<Class id="qiskit.circuit.QuantumCircuit">Represents a circuit.</Class>',
                ),
                _make_rec(
                    source_id="qiskit_transpiler_migration_docs",
                    source_path="docs/guides/v2-migration.mdx",
                    modality="doc_markdown",
                    language="en+python",
                    license_name="Apache-2.0",
                    text="# [sdk: qiskit==2.x | migration_guide: true]\nMigrate from `qasm_simulator` and `Aer.get_backend` to `StatevectorSampler`.",
                    extra_quality={"adapter_meta": {"is_migration_guide": True}},
                ),
            ],
        )

        # UCLA VAST ZAC: 1 truncated transpiled dump, 1 clean arch json, 1 core .py
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "ucla_vast_zac",
            [
                _make_rec(
                    source_id="ucla_vast_zac",
                    source_path="ZAC/result/code/cat_n35_transpiled_code.json",
                    modality="structured_data",
                    language="json",
                    license_name="BSD-3-Clause",
                    text="# [compiler: zac]\n{\"ops\": [1, 2, 3 [TRUNCATED:5000_chars]",
                ),
                _make_rec(
                    source_id="ucla_vast_zac",
                    source_path="ZAC/exp_setting/arch.json",
                    modality="structured_data",
                    language="json",
                    license_name="BSD-3-Clause",
                    text='# [compiler: zac | architecture=dual_zone]\n{"entanglement_zone": [0, 10], "storage_zone": [11, 40]}',
                ),
                _make_rec(
                    source_id="ucla_vast_zac",
                    source_path="ZAC/zac/router.py",
                    modality="code",
                    language="python",
                    license_name="BSD-3-Clause",
                    text="# [compiler: zac | architecture=dual_zone_neutral_atom]\ndef route_zoned_cz(qubits, cz_pairs):\n    return cz_pairs\n",
                ),
            ],
        )

        # Google Qualtran: 35 rows of cultivation_simulation_summary.csv -> cap to 20 kept + 15 quarantined!
        qualtran_rows = [
            _make_rec(
                source_id="google_qualtran",
                source_path=f"Qualtran/qualtran/cultivation_simulation_summary.csv#row={i}",
                modality="structured_data",
                language="csv",
                license_name="Apache-2.0",
                text=f"row_index: {i}, distance: {3 + (i % 5)}, error_rate: {1e-4 * (i + 1):.6f}",
                chunk_index=i,
            )
            for i in range(35)
        ]
        _write_v1_shard(v1_final, "train_tier1_permissive", "google_qualtran", qualtran_rows)

        # QuSpect: 1 decision:reject, 1 decision:accept
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "quspect_arxiv_circuits",
            [
                _make_rec(
                    source_id="quspect_arxiv_circuits",
                    source_path="quspect/review_log.jsonl#row=0",
                    modality="structured_data",
                    language="json",
                    license_name="MIT",
                    text='{"paper": "2401.0001", "decision": "reject", "reason": "incomplete"}',
                    structured={"decision": "reject"},
                ),
                _make_rec(
                    source_id="quspect_arxiv_circuits",
                    source_path="quspect/review_log.jsonl#row=1",
                    modality="structured_data",
                    language="json",
                    license_name="MIT",
                    text='{"paper": "2401.0002", "decision": "accept", "gates": 12}',
                    structured={"decision": "accept"},
                ),
            ],
        )

        # DeepMind formal quantum: 1 sorry spec, 1 clean proof
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "deepmind_formal_quantum",
            [
                _make_rec(
                    source_id="deepmind_formal_quantum",
                    source_path="QuantumComputationSpecs/OpenProblem.lean",
                    modality="code",
                    language="lean",
                    license_name="Apache-2.0",
                    text="theorem open_spec : 1 = 1 := by\n  sorry\n",
                ),
                _make_rec(
                    source_id="deepmind_formal_quantum",
                    source_path="QuantumComputation/Hadamard.lean",
                    modality="code",
                    language="lean",
                    license_name="Apache-2.0",
                    text="theorem h_involution : True := by\n  trivial\n",
                ),
            ],
        )

        # Additional Tier-1 buckets: hamlib, queko, pasqal_pulser, mqt_qcec
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "hamlib",
            [
                _make_rec(
                    source_id="hamlib",
                    source_path="chemistry/H2.hdf5::ham_JW",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="CC-BY-4.0",
                    text='# [source: hamlib | hamiltonian: ham_JW | trotter_order: 1]\nOPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncx q[0], q[1];\nrz(0.314) q[1];\ncx q[0], q[1];\n',
                )
            ],
        )
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "queko_benchmark",
            [
                _make_rec(
                    source_id="queko_benchmark",
                    source_path="queko/16QBT_05CYC.qasm",
                    modality="circuit_qasm",
                    language="openqasm2",
                    license_name="BSD-3-Clause",
                    text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nx q[0];\ncx q[0], q[1];\nx q[2];\n',
                )
            ],
        )
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "pasqal_pulser",
            [
                _make_rec(
                    source_id="pasqal_pulser",
                    source_path="pulser/pulse.py",
                    modality="code",
                    language="python",
                    license_name="Apache-2.0",
                    text="def rydberg_pulse(omega, detuning):\n    return (omega, detuning)\n",
                )
            ],
        )
        _write_v1_shard(
            v1_final,
            "train_tier1_permissive",
            "mqt_qcec",
            [
                _make_rec(
                    source_id="mqt_qcec",
                    source_path="src/EquivalenceChecker.cpp",
                    modality="code",
                    language="cpp",
                    license_name="MIT",
                    text="bool verify_dd_equivalence() { return true; }\n",
                )
            ],
        )

        # --- TRAIN TIER 2 ---
        # ArXiv: 1 clean CC-BY-4.0 (RECLAIM -> Tier-1!), 1 clean arXiv-nonexclusive (stay Tier-2), 1 TikZ noise (DROP)
        _write_v1_shard(
            v1_final,
            "train_tier2_research",
            "arxiv_quant_ph_compilation_papers",
            [
                _make_rec(
                    source_id="arxiv_quant_ph_compilation_papers",
                    source_path="tex/2405.06183/main.tex",
                    modality="paper_latex",
                    language="latex",
                    license_name="CC-BY-4.0",
                    text="\\section{Introduction}\nNeutral-atom quantum compilation with reconfigurable AOD arrays minimizes CZ depth and shuttling overhead across zones.",
                ),
                _make_rec(
                    source_id="arxiv_quant_ph_compilation_papers",
                    source_path="tex/2301.11935/paper.tex",
                    modality="paper_latex",
                    language="latex",
                    license_name="arXiv-nonexclusive-distrib-1.0",
                    text="\\section{Mapping}\nDecision diagrams and SMT formulations enable optimal neutral-atom circuit routing with Rydberg interactions.",
                ),
                _make_rec(
                    source_id="arxiv_quant_ph_compilation_papers",
                    source_path="tex/2409.03185/fig1.tikz.tex",
                    modality="paper_latex",
                    language="latex",
                    license_name="CC-BY-4.0",
                    text="\\begin{tikzpicture}\n\\node (a) at (0,0) {};\n\\end{tikzpicture}\n",
                ),
            ],
        )

        # PennyLane datasets: raw unparsed license string -> normalized CC-BY-SA-4.0
        _write_v1_shard(
            v1_final,
            "train_tier2_research",
            "pennylane_datasets",
            [
                _make_rec(
                    source_id="pennylane_datasets",
                    source_path="qchem_molecules.jsonl#row=0",
                    modality="structured_data",
                    language="json",
                    license_name="Per-subset (CC-BY-SA-4.0 / Apache-2.0; KetGPT upstream repo is AGPL-3.0)",
                    text='{"molecule": "H2", "bondlength": 0.74, "hamiltonian": "Z(0) @ Z(1)"}',
                )
            ],
        )

        return v1_final, eval_hashes_path

    def test_full_refiner_dry_run_conservation_schema_and_packager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1_root = root / "v1"
            v2_root = root / "v2"
            _, eval_hashes_path = self._build_mock_v1_corpus(v1_root)

            # 1. Dry-run MUST NOT create output files yet must verify 100% conservation!
            dry_report = run_v2_refiner(
                v1_root,
                v2_root,
                qco_eval_hashes=eval_hashes_path,
                dry_run=True,
            )
            self.assertTrue(dry_report["dry_run"])
            self.assertTrue(dry_report["conservation_check"]["passed"])
            self.assertEqual(dry_report["conservation_check"]["global_delta"], 0)
            self.assertFalse(v2_root.exists())

            # 2. Full run via CLI main()
            rc = refiner_main(
                [
                    "--v1-root",
                    str(v1_root),
                    "--v2-root",
                    str(v2_root),
                    "--qco-eval-hashes",
                    str(eval_hashes_path),
                ]
            )
            self.assertEqual(rc, 0)

            report_path = v2_root / "manifests" / "v2_refinement_report.json"
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["conservation_check"]["passed"])
            self.assertEqual(report["conservation_check"]["global_delta"], 0)
            for sid, cs in report["conservation_check"]["per_source"].items():
                self.assertEqual(cs["delta"], 0, f"Conservation delta != 0 for {sid}: {cs}")

            # 3. Verify EVERY emitted record across base/ and quarantine_v2/ is 100% record_schema.json valid!
            all_v2_shards = find_record_files(v2_root)
            self.assertGreater(len(all_v2_shards), 10)
            for shard in all_v2_shards:
                for _, rec in iter_jsonl(shard):
                    errs, _ = validate_record_schema(rec, strict_license=False)
                    self.assertEqual(errs, [], f"Schema error in {shard}: {errs}")

            # 4. Verify key rule outcomes:
            # Rule 1: neura_slop quarantined, 1 clean kept
            self.assertEqual(report["by_quarantine_bucket"]["neura_slop"]["records"], 1)
            self.assertEqual(report["by_source"]["neura_parse_quantum_v3_1_0"]["v2_base_kept"], 1)

            # Rule 2: dasatom QV quarantined, compiler .py -> f3a (keeping compiler header!), qft -> f1_circuits_alg
            self.assertEqual(report["by_quarantine_bucket"]["random_circuits"]["records"], 1)
            f3a_path = v2_root / "base" / "train_tier1_permissive" / "f3a_neutral_atom_core.jsonl.zst"
            f3a_recs = [r for _, r in iter_jsonl(f3a_path)]
            das_code = [r for r in f3a_recs if r["source_id"] == "dasatom"]
            self.assertEqual(len(das_code), 1)
            self.assertTrue(das_code[0]["text"].startswith("# [compiler: dasatom"))
            self.assertTrue(all(r["modality"] != "circuit_qasm" for r in f3a_recs))

            # Rule 3: hamlib QASM `#` header rewritten to `//`
            ham_path = v2_root / "base" / "train_tier1_permissive" / "f1_hamiltonians_variational.jsonl.zst"
            ham_recs = [r for _, r in iter_jsonl(ham_path)]
            self.assertTrue(ham_recs[0]["text"].startswith("// [source: hamlib"))

            # Rule 4: eval_isolated clean vs stress vs eval_aux
            self.assertTrue((v2_root / "base" / "eval_isolated" / "qcircuitbench.jsonl.zst").is_file())
            self.assertTrue((v2_root / "base" / "eval_isolated_stress" / "qcircuitbench_stress.jsonl.zst").is_file())
            qcb_clean = [r for _, r in iter_jsonl(v2_root / "base" / "eval_isolated" / "qcircuitbench.jsonl.zst")]
            qcb_stress = [r for _, r in iter_jsonl(v2_root / "base" / "eval_isolated_stress" / "qcircuitbench_stress.jsonl.zst")]
            self.assertEqual(len(qcb_clean), 1)
            self.assertEqual(len(qcb_stress), 2)
            gen_clean = [
                r
                for _, r in iter_jsonl(
                    v2_root / "base" / "eval_isolated" / "general_antiforgetting_eval_suite.jsonl.zst"
                )
            ]
            # Short mmlu_pro + untruncated humaneval_plus/test.jsonl kept (2); truncated parquet + script in eval_aux
            self.assertEqual(len(gen_clean), 2)

            # Rule 5: feynman dup .qc dropped, companion attached, fprenorm.qc converted to pure QASM2
            self.assertEqual(report["by_quarantine_bucket"]["feynman_dups"]["records"], 1)
            f1_alg_recs = [
                r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f1_circuits_alg.jsonl.zst")
            ]
            feyn_kept = {
                Path(r["lineage"]["source_path"]).name: r
                for r in f1_alg_recs
                if r["source_id"] == "feynman_circuits"
            }
            self.assertIn("gf2^32_mult.qasm", feyn_kept)
            self.assertIn("feynman_qc_companion", feyn_kept["gf2^32_mult.qasm"]["structured"])
            self.assertIn("fprenorm.qc", feyn_kept)
            self.assertTrue(feyn_kept["fprenorm.qc"]["text"].startswith("OPENQASM 2.0;"))
            self.assertNotIn("```", feyn_kept["fprenorm.qc"]["text"])

            # Rule 6: originq 4 defects quarantined, 1 clean C++ kept with `// [sdk: qpanda2]`
            self.assertEqual(report["by_quarantine_bucket"]["originq_thirdparty_noise"]["records"], 4)
            f2_recs = [
                r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f2_compilers_sdk_code.jsonl.zst")
            ]
            oq_kept = [r for r in f2_recs if r["source_id"] == "originq_qpanda2_qpanda3"]
            self.assertEqual(len(oq_kept), 1)
            self.assertTrue(oq_kept[0]["text"].startswith("// [sdk: qpanda2]"))

            # Rule 7 & 9: qiskit migration docs v2.3 dropped, latest MDX stripped, migration guide preserved
            self.assertEqual(report["by_quarantine_bucket"]["qiskit_version_dups"]["records"], 1)
            f5_recs = [
                r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f5_docs_papers_formal.jsonl.zst")
            ]
            qm_kept = [r for r in f5_recs if r["source_id"] == "qiskit_transpiler_migration_docs"]
            self.assertEqual(len(qm_kept), 2)
            self.assertTrue(all("<Class" not in r["text"] and "<span" not in r["text"] for r in qm_kept))

            # Rule 8: zac transpiled dump dropped, arch JSON -> f3b without `#`, router.py -> f3a
            self.assertEqual(report["by_quarantine_bucket"]["zac_truncated_json"]["records"], 1)
            f3b_recs = [
                r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f3b_neutral_atom_pulse.jsonl.zst")
            ]
            zac_arch = [r for r in f3b_recs if r["source_id"] == "ucla_vast_zac"]
            self.assertEqual(len(zac_arch), 1)
            self.assertTrue(zac_arch[0]["text"].startswith("{"))

            # Rule 11: arXiv CC-BY-4.0 reclaimed to Tier-1, nonexclusive stays Tier-2, TikZ dropped
            ccby4_path = v2_root / "base" / "train_tier1_permissive" / "arxiv_quant_ph_ccby4.jsonl.zst"
            res_path = v2_root / "base" / "train_tier2_research" / "arxiv_quant_ph_research.jsonl.zst"
            self.assertTrue(ccby4_path.is_file())
            self.assertTrue(res_path.is_file())
            self.assertEqual(len(list(iter_jsonl(ccby4_path))), 1)
            self.assertEqual(len(list(iter_jsonl(res_path))), 1)
            self.assertEqual(report["by_quarantine_bucket"]["latex_noise"]["records"], 1)

            # Rule 11: Qualtran CSV capped at 20 kept + 15 quarantined
            self.assertEqual(report["by_quarantine_bucket"]["csv_explosion"]["records"], 15)
            qualtran_kept = [r for r in f2_recs if r["source_id"] == "google_qualtran"]
            self.assertEqual(len(qualtran_kept), 20)

            # Rule 11: QuSpect reject dropped
            self.assertEqual(report["by_quarantine_bucket"]["quspect_rejected"]["records"], 1)

            # Rule 11: PennyLane license normalized to CC-BY-SA-4.0
            pl_t2 = [
                r for _, r in iter_jsonl(v2_root / "base" / "train_tier2_research" / "f1_hamiltonians_variational.jsonl.zst")
            ]
            self.assertEqual(pl_t2[0]["license"], "CC-BY-SA-4.0")

            # Rule 11: DeepMind `has_sorry` tagged accurately
            dm_kept = {
                Path(r["lineage"]["source_path"]).name: r["quality_signals"]["has_sorry"]
                for r in f5_recs
                if r["source_id"] == "deepmind_formal_quantum"
            }
            self.assertEqual(dm_kept, {"OpenProblem.lean": True, "Hadamard.lean": False})

            # Rule 12: >32K QASM routed to `base/long_context_circuits/`
            lc_path = v2_root / "base" / "long_context_circuits" / "tier1_permissive.jsonl.zst"
            self.assertTrue(lc_path.is_file())
            lc_recs = [r for _, r in iter_jsonl(lc_path)]
            self.assertEqual(len(lc_recs), 1)
            self.assertEqual(lc_recs[0]["quality_signals"]["v2_bucket"], "long_context_circuits")

            # Rule 12: Dual Anti-Leakage Firewall caught BOTH `adder_8.qasm` (Feynman OOD) AND `leaked_relabeled.qasm` (qco relabel_hash)!
            decontam_recs = [r for _, r in iter_jsonl(v2_root / "quarantine_v2" / "v2_decontam.jsonl.zst")]
            decontam_reasons = {r["quality_signals"]["v2_quarantine"]["reason"] for r in decontam_recs}
            self.assertIn("feynman_ood_eval_holdout", decontam_reasons)
            self.assertIn("qco_eval_hash_match", decontam_reasons)

            # Verify all surviving train records have valid `v2_bucket` tags
            for shard in find_record_files(v2_root / "base"):
                if "eval_isolated" in shard.parts or "eval_isolated_stress" in shard.parts:
                    continue
                for _, r in iter_jsonl(shard):
                    self.assertIn(r["quality_signals"]["v2_bucket"], V2_SEMANTIC_BUCKETS)

            # ------------------------------------------------------------------
            # 5. Add mock synthetic Tracks 1-5 + Track 6 ablation & test v2_packager
            # ------------------------------------------------------------------
            syn_dir = v2_root / "synthetic"
            abl_dir = v2_root / "synthetic_ablation"
            track_specs = [
                ("track1_rosetta_qasm3_cz.jsonl.zst", "train_pretrain", "circuit_qasm", "openqasm3", None),
                ("track2_algebra_axioms_contrastive.jsonl.zst", "train_sft", "qa_benchmark", "en", {"difficulty_bucket": "clifford_t_algebra"}),
                ("track3_causal_rewrites_compact_cot.jsonl.zst", "train_sft", "qa_benchmark", "en", {"difficulty_bucket": "medium_60_120g"}),
                ("track4_windowed_slicing_perturb.jsonl.zst", "train_sft", "qa_benchmark", "en", {"difficulty_bucket": "hard_120_240g"}),
                ("track5_crossmodal_migration_zh.jsonl.zst", "train_sft", "doc_markdown", "en+zh", {"difficulty_bucket": "qiskit_2x_execution"}),
            ]
            for fname, srole, mod, lang, st in track_specs:
                with AtomicJsonlWriter(syn_dir / fname) as w:
                    w.write(
                        _make_rec(
                            source_id=fname.split("_")[0],
                            source_path=f"synthetic/{fname}",
                            modality=mod,
                            language=lang,
                            license_name="Apache-2.0",
                            split_role=srole,
                            stage_tag="stage_2_midtrain",
                            text='OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncz q[0], q[1];\n'
                            if mod == "circuit_qasm"
                            else "Verified synthetic quantum compilation reasoning example.",
                            structured=st,
                        )
                    )
            with AtomicJsonlWriter(abl_dir / "track6_llm_prose.jsonl.zst") as w:
                t6_rec = _make_rec(
                    source_id="track6_llm_prose",
                    source_path="synthetic_ablation/track6.jsonl",
                    modality="doc_markdown",
                    language="en+zh",
                    license_name="CC-BY-4.0",
                    text="Grounded WRAP synthesis of neutral-atom Rydberg blockade compilation.",
                )
                t6_rec["lineage"]["is_llm_synthetic"] = True
                w.write(t6_rec)

            # Run packager with default Pure-Research Unified mode (`include_tier2=True`, `emit_vendor=False`, `include_track6=False`)
            pkg_rc = packager_main(["--v2-root", str(v2_root)])
            self.assertEqual(pkg_rc, 0)

            stage_dir = v2_root / "manifests" / "stage_manifests"
            expected_default_manifests = [
                "stage1_cpt_domain.json",
                "stage2_cpt_na_opt.json",
                "stage3_cpt_anneal.json",
                "stage4_sft_cot.json",
                "stage5_rlvr_prompts.json",
                "ablation_track6_llm_prose.json",
            ]
            for mf in expected_default_manifests:
                self.assertTrue((stage_dir / mf).is_file(), f"Missing manifest: {mf}")
            self.assertFalse((stage_dir / "vendor_trillion_tier1_pure.json").exists())
            self.assertFalse((stage_dir / "vendor_trillion_midtrain_decay.json").exists())

            s1 = json.loads((stage_dir / "stage1_cpt_domain.json").read_text(encoding="utf-8"))
            s2 = json.loads((stage_dir / "stage2_cpt_na_opt.json").read_text(encoding="utf-8"))
            s3 = json.loads((stage_dir / "stage3_cpt_anneal.json").read_text(encoding="utf-8"))
            s4 = json.loads((stage_dir / "stage4_sft_cot.json").read_text(encoding="utf-8"))
            s5 = json.loads((stage_dir / "stage5_rlvr_prompts.json").read_text(encoding="utf-8"))

            self.assertEqual(s1["replay_slot"]["replay_ratio"], 0.30)
            self.assertAlmostEqual(s1["summary"]["domain_weight_sum"], 0.70, places=4)
            # Stage 1 includes Track 2 algebraic axioms AND Tier-2 research shards by default!
            self.assertTrue(any(x["bucket_id"] == "track2_algebra" for x in s1["shards"]))
            self.assertTrue(any("train_tier2_research" in x["path"] for x in s1["shards"]))
            self.assertFalse(any("track6" in x["path"] for x in s1["shards"]))
            self.assertEqual(s2["replay_slot"]["replay_ratio"], 0.25)
            self.assertAlmostEqual(s2["summary"]["domain_weight_sum"], 0.75, places=4)
            f3a_s2 = [x for x in s2["shards"] if x["bucket_id"] == "f3a_neutral_atom_core"]
            self.assertEqual(f3a_s2[0]["upsampling_factor"], 2.6)
            self.assertEqual(s3["replay_slot"]["replay_ratio"], 0.25)
            self.assertAlmostEqual(s3["summary"]["domain_weight_sum"], 0.75, places=4)
            # Stage 3 preserves Stage-1/2 compiler snowball replay!
            self.assertTrue(any(x["bucket_id"] == "f2_compilers_sdk_code" for x in s3["shards"]))
            self.assertEqual(s4["summary"]["explicit_train_sft_records"], 4)
            self.assertIn("hard_120_240g", s5["progressive_curriculum"]["difficulty_bucket_counts"])
            self.assertIn("phase3_hard_xl_120g_plus", s5["progressive_curriculum"]["unified_phase_counts_reducible"])
            self.assertTrue(s5["zero_leakage_attestation"]["eval_isolated_strictly_excluded"])

            # Verify checksums.sha256 covers EVERY .jsonl.zst shard and matches sha256_file()
            cs_file = v2_root / "manifests" / "checksums.sha256"
            self.assertTrue(cs_file.is_file())
            cs_map = {}
            for line in cs_file.read_text(encoding="utf-8").splitlines():
                digest, relp = line.split("  ", 1)
                cs_map[relp] = digest
                self.assertEqual(digest, sha256_file(v2_root / relp))
            all_zst_rel = {p.relative_to(v2_root).as_posix() for p in find_record_files(v2_root)}
            self.assertEqual(set(cs_map.keys()), all_zst_rel)

            # 6. Run packager WITH opt-in `--emit-vendor` + `--include-track6`:
            #    Vendor manifests appear and STILL exclude Tier-2, while Stage 1 picks up Tier-2 & Track 6!
            run_v2_packager(v2_root, include_tier2=True, include_track6=True, emit_vendor=True)
            self.assertTrue((stage_dir / "vendor_trillion_tier1_pure.json").is_file())
            self.assertTrue((stage_dir / "vendor_trillion_midtrain_decay.json").is_file())
            vendor_t6 = json.loads((stage_dir / "vendor_trillion_tier1_pure.json").read_text(encoding="utf-8"))
            self.assertEqual(vendor_t6["replay_slot"]["replay_ratio"], 0.0)
            self.assertTrue(vendor_t6["summary"]["all_shards_strictly_tier1_permissive"])
            vendor_paths = [s["path"] for s in vendor_t6["shards"]]
            self.assertFalse(any("train_tier2_research" in p or "eval_isolated" in p or "quarantine" in p for p in vendor_paths))
            self.assertIn("base/train_tier1_permissive/arxiv_quant_ph_ccby4.jsonl.zst", vendor_paths)
            self.assertTrue(any("track6" in p for p in vendor_paths))
            s1_t2_t6 = json.loads((stage_dir / "stage1_cpt_domain.json").read_text(encoding="utf-8"))
            self.assertTrue(any("train_tier2_research" in s["path"] for s in s1_t2_t6["shards"]))
            self.assertTrue(any("track6" in s["path"] for s in s1_t2_t6["shards"]))

    def test_eval_isolated_layer5_leakage_textbook_repair_and_base_only_packager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1_final = root / "final"
            v2_root = root / "v2"

            # Eval QASM with 8 gates (indexed into Layer-5 permutation-invariant firewall)
            eval_qasm = (
                'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\n'
                "h q[0];\ncx q[0], q[1];\nt q[1];\ncz q[1], q[2];\n"
                "h q[2];\ns q[0];\ncx q[2], q[0];\ntdg q[1];\n"
            )
            # Relabeled train copy of the same 8-gate eval circuit (q0->q2, q1->q0, q2->q1)
            relabeled_eval_leak = (
                'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg r[3];\n'
                "h r[2];\ncx r[2], r[0];\nt r[0];\ncz r[0], r[1];\n"
                "h r[1];\ns r[2];\ncx r[1], r[2];\ntdg r[0];\n"
            )
            _write_v1_shard(
                v1_final,
                "eval_isolated",
                "qcircuitbench",
                [
                    _make_rec(
                        source_id="qcircuitbench",
                        source_path="QCircuitBench/Algorithm_Design/oracle_3.qasm",
                        modality="circuit_qasm",
                        language="openqasm3",
                        split_role="eval_only_isolated",
                        stage_tag="eval_isolated",
                        text=eval_qasm,
                    )
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "mqt_bench",
                [
                    _make_rec(
                        source_id="mqt_bench",
                        source_path="alg/relabeled_eval_copy.qasm",
                        modality="circuit_qasm",
                        language="openqasm2",
                        license_name="MIT",
                        text=relabeled_eval_leak,
                    ),
                    _make_rec(
                        source_id="mqt_bench",
                        source_path="alg/qwalk_n5.qasm",
                        modality="circuit_qasm",
                        language="openqasm2",
                        license_name="MIT",
                        text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n',
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "qiskit_textbook_and_quantumkatas",
                [
                    _make_rec(
                        source_id="qiskit_textbook_and_quantumkatas",
                        source_path="textbook/notebooks/grover.ipynb",
                        modality="notebook",
                        language="en+python",
                        license_name="Apache-2.0",
                        text=(
                            "# [source: qiskit_textbook | deprecated_0x_code_stripped: true]\n"
                            "# Notebook: textbook/notebooks/grover.ipynb\n\n"
                            "## Grover Search\nAmplitude amplification derivation.\n\n"
                            "```text\n# Output\nwarn_package('aqua', 'qiskit-terra', 'qiskit.aqua')\n"
                            "<IPython.core.display.HTML object>\n```\n"
                        ),
                    )
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "supermarq_and_qedc",
                [
                    _make_rec(
                        source_id="supermarq_and_qedc",
                        source_path="qedc/vqe.py",
                        modality="code",
                        language="python",
                        license_name="Apache-2.0",
                        text="from qiskit import QuantumCircuit, Aer, execute\nbackend = Aer.get_backend('statevector_simulator')\nexecute(qc, backend)\n",
                    )
                ],
            )

            # Pass `v1_final` directly as `--v1-root` (verifying both workspace & final/ paths work!)
            report = run_v2_refiner(v1_final, v2_root)
            self.assertTrue(report["conservation_check"]["passed"])
            self.assertEqual(report["conservation_check"]["global_delta"], 0)
            # Both relabeled Layer-5 eval leak and qwalk H01 holdout caught in v2_decontam!
            self.assertEqual(report["by_quarantine_bucket"]["v2_decontam"]["records"], 2)
            # Textbook notebook survived after stale output strip; QED-C 0.x leak dropped!
            self.assertEqual(report["by_source"]["qiskit_textbook_and_quantumkatas"]["v2_base_kept"], 1)
            self.assertEqual(report["by_quarantine_bucket"]["qiskit_0x_leaks"]["records"], 1)

            # Verify packager works cleanly when ONLY `base/` exists (no synthetic/ yet; 5 pure-research manifests by default)
            summary = run_v2_packager(v2_root)
            self.assertEqual(len(summary["stage_manifests"]), 5)
            s1 = json.loads(
                (v2_root / "manifests" / "stage_manifests" / "stage1_cpt_domain.json").read_text(encoding="utf-8")
            )
            self.assertIn("track1_rosetta", s1["summary"]["missing_optional_synthetic_tracks"])
            self.assertGreater(summary["total_shards_checksummed"], 0)

    def test_v2_2_end_to_end_all_five_fixes_and_strict_conservation(self) -> None:
        """End-to-end refiner test covering all 5 V2.2 dirt fixes, quarantine buckets, and delta == 0."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v1_final = root / "final"
            v2_root = root / "v2"

            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "ucla_vast_zac",
                [
                    _make_rec(
                        source_id="ucla_vast_zac",
                        source_path="ZAC/result/zac/arch_eval/full_2aod/time/bv_n14_transpiled_time.json",
                        modality="structured_data",
                        language="python+en",
                        license_name="BSD-3-Clause",
                        text=(
                            "# [compiler: zac]\nscheduling: 4.17e-5\n"
                            "initial placement: 17.47\nintermediate placement: 0.03\n"
                            "routing: 0.01\ntotal: 17.53\n"
                        ),
                    ),
                    _make_rec(
                        source_id="ucla_vast_zac",
                        source_path="ZAC/hardware_spec/full_architecture.json",
                        modality="structured_data",
                        language="python+en",
                        license_name="BSD-3-Clause",
                        text='name: full_compute_store_architecture\noperation_duration: {"rydberg": 0.36}\n',
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "qiskit_transpiler_migration_docs",
                [
                    _make_rec(
                        source_id="qiskit_transpiler_migration_docs",
                        source_path="docs/api/qiskit/release-notes/0.29.mdx",
                        modality="doc_markdown",
                        language="en+python",
                        license_name="Apache-2.0",
                        text=(
                            "# [sdk: qiskit==2.x]\n# Qiskit 0.29 release notes\n\n"
                            "### Terra 0.18.2\n* Fixed `assemble()` bug.\n"
                        ),
                        extra_quality={"adapter_meta": {"sdk_version": "qiskit==2.x", "is_migration_guide": False}},
                    ),
                    _make_rec(
                        source_id="qiskit_transpiler_migration_docs",
                        source_path="docs/api/qiskit/release-notes/2.6.mdx",
                        modality="doc_markdown",
                        language="en+python",
                        license_name="Apache-2.0",
                        text="# [sdk: qiskit==2.x]\n# Qiskit SDK 2.6 release notes\n\nImproved SABRE routing.\n",
                        extra_quality={"adapter_meta": {"sdk_version": "qiskit==2.x", "is_migration_guide": False}},
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier2_research",
                "arxiv_quant_ph_compilation_papers",
                [
                    _make_rec(
                        source_id="arxiv_quant_ph_compilation_papers",
                        source_path="tex/2501.00001/paper.tex",
                        modality="paper_latex",
                        language="latex",
                        license_name="CC-BY-4.0",
                        text=(
                            "\\begin{figure*}[t]\n\\centering\n"
                            "\\includegraphics[width=0.9\\textwidth]{fig1.pdf}\n"
                            "\\caption{Chip layout.}\n\\end{figure*}\n\n"
                            "\\section{Compilation}\nWe prove optimal CZ scheduling.\\vspace{-6pt}\n"
                            "\\begin{equation}\nH = \\sum_i Z_i\n\\end{equation}\n"
                        ),
                    ),
                    _make_rec(
                        source_id="arxiv_quant_ph_compilation_papers",
                        source_path="tex/2501.00001/figtex/fig_only.tex",
                        modality="paper_latex",
                        language="latex",
                        license_name="CC-BY-4.0",
                        text=(
                            "\\begin{figure}[t]\n\\centering\n"
                            "\\includegraphics[width=\\columnwidth]{fig_only.pdf}\n"
                            "\\caption{Plot only.}\n\\end{figure}\n"
                        ),
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "ibm_qiskit_core",
                [
                    _make_rec(
                        source_id="ibm_qiskit_core",
                        source_path="qiskit/rustfmt.toml",
                        modality="code",
                        language="toml",
                        license_name="Apache-2.0",
                        text='# [sdk: qiskit==2.x]\nedition = "2024"\nstyle_edition = "2024"\n',
                    ),
                    _make_rec(
                        source_id="ibm_qiskit_core",
                        source_path="qiskit/docs/cdoc/qk-circuit.rst",
                        modality="doc_markdown",
                        language="python+rust+en",
                        license_name="Apache-2.0",
                        text=(
                            "# [sdk: qiskit==2.x]\n.. toctree::\n   :maxdepth: 1\n\n   sub\n\n"
                            "Quantum Circuit C API\n=====================\n\n"
                            ".. code-block:: c\n\n   QkCircuit *qc = qk_circuit_new(2, 0);\n"
                        ),
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "mqt_qcec",
                [
                    _make_rec(
                        source_id="mqt_qcec",
                        source_path="qcec/docs/UPGRADING.md",
                        modality="doc_markdown",
                        language="cpp+python",
                        license_name="MIT",
                        text="```{include} ../UPGRADING.md\n\n```\n",
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "google_qualtran",
                [
                    _make_rec(
                        source_id="google_qualtran",
                        source_path="Qualtran/README.md",
                        modality="doc_markdown",
                        language="python+en",
                        license_name="Apache-2.0",
                        text=(
                            '<div align="center">\n<img alt="Qualtran logo" src="logo.svg">\n</div>\n\n'
                            "Qualtran estimates fault-tolerant quantum algorithm costs.\n"
                        ),
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "deepmind_formal_quantum",
                [
                    _make_rec(
                        source_id="deepmind_formal_quantum",
                        source_path="QuantumComputation/Tiny.lean",
                        modality="code",
                        language="lean",
                        license_name="Apache-2.0",
                        text="theorem id_gate : True := by trivial\n",
                    ),
                ],
            )
            _write_v1_shard(
                v1_final,
                "train_tier1_permissive",
                "mqt_bench",
                [
                    _make_rec(
                        source_id="mqt_bench",
                        source_path="alg/bell_2q.qasm",
                        modality="circuit_qasm",
                        language="openqasm2",
                        license_name="MIT",
                        text='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0], q[1];\n',
                    ),
                ],
            )

            report = run_v2_refiner(v1_final, v2_root)
            self.assertTrue(report["conservation_check"]["passed"])
            self.assertEqual(report["conservation_check"]["global_delta"], 0)
            for sid, cs in report["conservation_check"]["per_source"].items():
                self.assertEqual(cs["delta"], 0, f"Conservation violation on {sid}: {cs}")

            # 1. ZAC runtime log quarantined to `zac_runtime_logs`, hardware_spec kept in f3b
            self.assertEqual(report["by_quarantine_bucket"]["zac_runtime_logs"]["records"], 1)
            f3b = [r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f3b_neutral_atom_pulse.jsonl.zst")]
            self.assertEqual(len(f3b), 1)
            self.assertIn("full_compute_store_architecture", f3b[0]["text"])

            # 2. Qiskit 0.29 release note quarantined to `qiskit_0x_leaks` and NOT tagged `qiskit==2.x`
            self.assertEqual(report["by_quarantine_bucket"]["qiskit_0x_leaks"]["records"], 1)
            q0x_recs = [r for _, r in iter_jsonl(v2_root / "quarantine_v2" / "qiskit_0x_leaks.jsonl.zst")]
            self.assertEqual(len(q0x_recs), 1)
            self.assertNotIn("qiskit==2.x", q0x_recs[0]["text"])
            f5 = [r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f5_docs_papers_formal.jsonl.zst")]
            q_kept = [r for r in f5 if r["source_id"] == "qiskit_transpiler_migration_docs"]
            self.assertEqual(len(q_kept), 1)
            self.assertIn("2.6 release notes", q_kept[0]["text"])

            # 3. ArXiv paper stripped of figure/vspace while preserving equation; figure-only file quarantined to latex_noise
            self.assertEqual(report["by_quarantine_bucket"]["latex_noise"]["records"], 1)
            ccby4 = [r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "arxiv_quant_ph_ccby4.jsonl.zst")]
            self.assertEqual(len(ccby4), 1)
            self.assertNotIn("\\begin{figure", ccby4[0]["text"])
            self.assertNotIn("\\includegraphics", ccby4[0]["text"])
            self.assertNotIn("\\vspace", ccby4[0]["text"])
            self.assertIn("\\begin{equation}\nH = \\sum_i Z_i\n\\end{equation}", ccby4[0]["text"])

            # 4. Short config stubs quarantined (`rustfmt.toml` + `UPGRADING.md`), small QASM & Lean4 preserved!
            self.assertEqual(report["by_quarantine_bucket"]["short_config_stubs"]["records"], 2)
            self.assertEqual(report["by_source"]["mqt_bench"]["v2_base_kept"], 1)
            self.assertEqual(report["by_source"]["deepmind_formal_quantum"]["v2_base_kept"], 1)

            # 5. HTML logo stripped from Qualtran README & Sphinx RST normalized in Qiskit C API doc!
            f2 = [r for _, r in iter_jsonl(v2_root / "base" / "train_tier1_permissive" / "f2_compilers_sdk_code.jsonl.zst")]
            qualtran_readme = [r for r in f2 if r["source_id"] == "google_qualtran"][0]
            self.assertNotIn("Qualtran logo", qualtran_readme["text"])
            self.assertIn("fault-tolerant quantum algorithm costs", qualtran_readme["text"])
            qiskit_cdoc = [r for r in f2 if r["source_id"] == "ibm_qiskit_core"][0]
            self.assertNotIn(".. toctree::", qiskit_cdoc["text"])
            self.assertNotIn(".. code-block::", qiskit_cdoc["text"])
            self.assertIn("```c\nQkCircuit *qc = qk_circuit_new(2, 0);\n```", qiskit_cdoc["text"])

            # Every emitted record across base/ and quarantine_v2/ must be 100% schema valid!
            for shard in find_record_files(v2_root):
                for _, rec in iter_jsonl(shard):
                    errs, _ = validate_record_schema(rec, strict_license=False)
                    self.assertEqual(errs, [], f"Schema error in {shard}: {errs}")


if __name__ == "__main__":
    unittest.main()
