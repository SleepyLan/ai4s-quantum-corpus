"""Comprehensive unit & end-to-end test suite for the AI4S corpus pipeline."""

from __future__ import annotations

import json
import os
import pickle
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from pipeline.cleaners import (
    UnsafePickleError,
    clean_code_text,
    clean_document_text,
    clean_notebook_text,
    clean_qasm_text,
    clean_source,
    clean_structured_file,
    clean_text_hygiene,
    parse_qasm,
    safe_load_pickle,
)
from pipeline.common import (
    AtomicJsonlWriter,
    HAS_ZSTD_CLI,
    HAS_ZSTD_PY,
    SourceConfig,
    build_record,
    detect_git_commit,
    estimate_tokens,
    iter_jsonl,
    load_sources_config,
    make_record_id,
    sha256_file,
    sha256_text,
)
from pipeline.dedup_decontam import (
    ContaminationIndex,
    deduplicate_exact,
    deduplicate_near,
    run_decontamination_stage,
    run_dedup_stage,
)
from pipeline.run_pipeline import init_workspace, main as cli_main, run_all_stages
from pipeline.validate import validate_record_schema, validate_workspace


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_cfg(**overrides: Any) -> SourceConfig:
    defaults: Dict[str, Any] = {
        "source_id": "qiskit-sample",
        "source_name": "Qiskit Sample",
        "split_role": "train_pretrain",
        "domain": "quantum_computing",
        "subdomain": "quantum_sdk",
        "modality": "code",
        "language": "python",
        "license": "Apache-2.0",
        "stage_tag": "stage_a_pretrain",
        "source_url": "https://github.com/Qiskit/qiskit",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "fetched_at": "2026-12-15T00:00:00Z",
    }
    defaults.update(overrides)
    return SourceConfig(**defaults)


def _sample_record(
    text: str,
    *,
    source_id: str = "src-a",
    source_name: str = "Source A",
    split_role: str = "train_pretrain",
    modality: str = "doc_markdown",
    language: str = "en",
    source_path: str = "doc.md",
    structured: Any = None,
    license_name: str = "Apache-2.0",
    record_id: str | None = None,
) -> Dict[str, Any]:
    cleaned, signals = clean_text_hygiene(text, scrub_secrets=False)
    return build_record(
        source_id=source_id,
        source_name=source_name,
        split_role=split_role,
        domain="quantum_computing",
        subdomain="quantum_algorithms",
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag="eval_isolated" if split_role == "eval_only_isolated" else "stage_a_pretrain",
        text=cleaned,
        structured=structured,
        quality_signals=signals,
        lineage={
            "source_url": f"https://example.org/{source_id}",
            "source_path": source_path,
            "commit": "abc1234",
            "fetched_at": "2026-12-15T00:00:00Z",
            "raw_sha256": sha256_text(text),
        },
        record_id=record_id,
    )


class TestSchemaAndCommon(unittest.TestCase):
    def test_record_schema_json_valid_and_complete(self) -> None:
        schema_path = REPO_ROOT / "schemas" / "record_schema.json"
        self.assertTrue(schema_path.is_file())
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        required = set(schema["required"])
        expected = {
            "id",
            "source_id",
            "source_name",
            "split_role",
            "domain",
            "subdomain",
            "modality",
            "language",
            "license",
            "stage_tag",
            "text",
            "structured",
            "char_count",
            "est_tokens",
            "sha256",
            "quality_signals",
            "lineage",
        }
        self.assertTrue(expected.issubset(required))
        self.assertEqual(
            schema["properties"]["split_role"]["enum"],
            ["train_pretrain", "train_sft", "eval_only_isolated"],
        )
        self.assertEqual(
            schema["properties"]["modality"]["enum"],
            [
                "code",
                "circuit_qasm",
                "doc_markdown",
                "paper_latex",
                "notebook",
                "structured_data",
                "qa_benchmark",
            ],
        )

    def test_atomic_jsonl_roundtrip_plain_gz_and_optional_zst(self) -> None:
        recs = [
            _sample_record("Quantum phase estimation computes eigenphases.", source_path="a.md"),
            _sample_record("Variational quantum eigensolver optimizes ansatz angles.", source_path="b.md"),
        ]
        extensions = [".jsonl", ".jsonl.gz"]
        if HAS_ZSTD_PY or HAS_ZSTD_CLI:
            extensions.append(".jsonl.zst")

        with tempfile.TemporaryDirectory() as tmp:
            for ext in extensions:
                out = Path(tmp) / f"records{ext}"
                with AtomicJsonlWriter(out) as w:
                    for r in recs:
                        w.write(r)
                assert w.stats is not None
                self.assertEqual(w.stats.record_count, 2)
                self.assertEqual(w.stats.sha256, sha256_file(out))
                # Ensure no temp artifacts remain
                leftovers = [p for p in Path(tmp).iterdir() if ".tmp." in p.name]
                self.assertEqual(leftovers, [])

                loaded = [rec for _, rec in iter_jsonl(out)]
                self.assertEqual(loaded, recs)

    def test_deterministic_id_and_token_estimation(self) -> None:
        h = sha256_text("hello quantum")
        id1 = make_record_id("qiskit", "circuit/bell.py", 0, h)
        id2 = make_record_id("qiskit", "circuit/bell.py", 0, h)
        id3 = make_record_id("qiskit", "circuit/bell.py", 1, h)
        self.assertEqual(id1, id2)
        self.assertNotEqual(id1, id3)

        self.assertEqual(estimate_tokens("", modality="doc_markdown"), 0)
        prose_toks = estimate_tokens(
            "Quantum error correction protects logical qubits from physical decoherence.",
            modality="doc_markdown",
        )
        self.assertGreaterEqual(prose_toks, 8)
        self.assertLessEqual(prose_toks, 22)

        qasm_toks = estimate_tokens("OPENQASM 2.0;\nqreg q[2];\nh q[0];\ncx q[0], q[1];", modality="circuit_qasm")
        self.assertGreaterEqual(qasm_toks, 14)

        cjk_toks = estimate_tokens("量子纠错码可以保护逻辑量子比特免受退相干影响。", modality="doc_markdown")
        self.assertGreaterEqual(cjk_toks, 15)

    def test_git_commit_detection_and_notion_catalog_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            git_dir = root / "repo" / ".git" / "refs" / "heads"
            git_dir.mkdir(parents=True)
            (root / "repo" / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            sha = "a" * 40
            (git_dir / "main").write_text(sha + "\n", encoding="utf-8")
            self.assertEqual(detect_git_commit(root / "repo"), sha)

            catalog_path = root / "notion_catalog.json"
            catalog_path.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "name": "MQT Bench",
                                "source_id": "mqt-bench",
                                "classification": "included_train",
                                "format": "OpenQASM",
                                "license": "MIT",
                                "download_url": "https://github.com/cda-tum/mqt-bench",
                            },
                            {
                                "name": "QuanBench+",
                                "source_id": "quanbench-plus",
                                "classification": "included_eval_isolated",
                                "format": "qa_benchmark",
                                "license": "MIT",
                                "download_url": "https://github.com/example/quanbench",
                            },
                            {
                                "name": "Internal Proprietary Corpus",
                                "source_id": "internal-proj",
                                "classification": "excluded_existing_project",
                                "license": "Proprietary",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_sources_config(catalog_path, root)
            ids = [s.source_id for s in loaded]
            self.assertEqual(ids, ["mqt-bench", "quanbench-plus"])
            self.assertEqual(loaded[0].modality, "circuit_qasm")
            self.assertEqual(loaded[0].split_role, "train_pretrain")
            self.assertEqual(loaded[1].split_role, "eval_only_isolated")


class TestCleaners(unittest.TestCase):
    def test_text_hygiene_mojibake_and_secrets(self) -> None:
        dirty = (
            "\ufeffLine1\r\nLine2\x00\x07with\x1bctrl\r"
            "token = 'AKIA1234567890ABCDEF'\n"
            "hf = 'hf_abcdefghijklmnopqrstuv1234'\n"
            "contact alice.researcher@quantum-lab.org or bob@example.com\n"
        )
        cleaned, sig = clean_text_hygiene(dirty, scrub_secrets=True)
        self.assertNotIn("\x00", cleaned)
        self.assertNotIn("\r", cleaned)
        self.assertNotIn("AKIA1234567890ABCDEF", cleaned)
        self.assertNotIn("hf_abcdefghijklmnopqrstuv1234", cleaned)
        self.assertIn("[REDACTED_AWS_ACCESS_KEY]", cleaned)
        self.assertIn("[REDACTED_HUGGINGFACE_TOKEN]", cleaned)
        self.assertTrue(sig["has_secret_match"])
        self.assertTrue(sig["scrubbed_secrets"])
        self.assertIn("aws_access_key", sig["secret_types"])
        self.assertIn("huggingface_token", sig["secret_types"])
        # alice.researcher@quantum-lab.org counted, bob@example.com ignored as benign
        self.assertEqual(sig["pii_email_count"], 1)

        mojibake_text = "Quantum state Ã©volves via â€™operatorâ€œ with \ufffd\ufffd\ufffd corruption."
        _, msig = clean_text_hygiene(mojibake_text)
        self.assertTrue(msig["has_mojibake"])

    def test_repo_cleaner_filters_noise_and_keeps_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "qiskit_repo"
            (repo / ".git" / "refs" / "heads").mkdir(parents=True)
            (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (repo / ".git" / "refs" / "heads" / "main").write_text("b" * 40 + "\n", encoding="utf-8")
            (repo / "node_modules" / "pkg").mkdir(parents=True)
            (repo / "node_modules" / "pkg" / "index.js").write_text("console.log('vendored');\n", encoding="utf-8")
            (repo / "vendor").mkdir()
            (repo / "vendor" / "lib.c").write_text("int vendored() { return 0; }\n", encoding="utf-8")
            (repo / "package-lock.json").write_text('{"lockfileVersion": 3}', encoding="utf-8")
            (repo / "app.min.js").write_text("var a=1;var b=2;", encoding="utf-8")
            (repo / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR")
            (repo / "src").mkdir()
            (repo / "src" / "generated_pb2.py").write_text("# generated protobuf\n", encoding="utf-8")
            (repo / "src" / "auto.py").write_text(
                "# DO NOT EDIT - Automatically generated by codegen\nx = 1\ny = 2\n",
                encoding="utf-8",
            )
            (repo / "src" / "bell.py").write_text(
                "def build_bell_circuit():\n"
                "    '''Construct a two-qubit Bell state circuit.'''\n"
                "    return ['h 0', 'cx 0 1']\n",
                encoding="utf-8",
            )
            (repo / "src" / "mapper.cpp").write_text(
                "#include <vector>\n"
                "int map_qubits(const std::vector<int>& layout) {\n"
                "    return static_cast<int>(layout.size());\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "README.md").write_text(
                "[![CI](https://img.shields.io/badge/ci-pass-green)](https://ci.example)\n"
                "# Quantum Mapper\n\n"
                "Maps logical circuits onto heavy-hex coupling maps with minimal SWAP overhead.\n",
                encoding="utf-8",
            )

            cfg = _make_cfg(commit=None)
            res = clean_source(repo, cfg)
            kept_paths = {r["lineage"]["source_path"] for r in res.records}
            self.assertEqual(kept_paths, {"src/bell.py", "src/mapper.cpp", "README.md"})
            self.assertGreaterEqual(res.skipped_dirs, 3)  # .git, node_modules, vendor

            by_path = {r["lineage"]["source_path"]: r for r in res.records}
            self.assertTrue(by_path["src/bell.py"]["text"].startswith("# File: src/bell.py\n"))
            self.assertTrue(by_path["src/mapper.cpp"]["text"].startswith("// File: src/mapper.cpp\n"))
            self.assertEqual(by_path["src/bell.py"]["lineage"]["commit"], "b" * 40)
            self.assertNotIn("shields.io", by_path["README.md"]["text"])

            for r in res.records:
                errs, _ = validate_record_schema(r)
                self.assertEqual(errs, [], f"Schema errors for {r['lineage']['source_path']}: {errs}")

    def test_notebook_cleaner_strips_base64_preserves_markdown_code_text_output(self) -> None:
        fake_b64 = "A" * 120
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"kernelspec": {"language": "python"}},
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": [
                        "# VQE Tutorial\n",
                        f"Inline diagram: ![plot](data:image/png;base64,{fake_b64})\n",
                    ],
                },
                {
                    "cell_type": "code",
                    "source": ["import numpy as np\n", "print('Ground energy:', -1.137)\n"],
                    "outputs": [
                        {"output_type": "stream", "name": "stdout", "text": ["Ground energy: -1.137\n"]},
                        {
                            "output_type": "display_data",
                            "data": {
                                "image/png": fake_b64,
                                "text/plain": ["<Figure size 640x480 with 1 Axes>"],
                            },
                        },
                        {
                            "output_type": "execute_result",
                            "data": {
                                "text/plain": ["array([0.7071, 0.7071])"],
                                "text/html": [f"<img src='data:image/jpeg;base64,{fake_b64}'/>"],
                            },
                        },
                    ],
                },
            ],
        }
        rec, rej = clean_notebook_text(
            json.dumps(nb), cfg=_make_cfg(modality="notebook"), relative_path="tutorials/vqe.ipynb"
        )
        self.assertIsNone(rej)
        assert rec is not None
        self.assertNotIn(fake_b64, rec["text"])
        self.assertIn("# VQE Tutorial", rec["text"])
        self.assertIn("print('Ground energy:', -1.137)", rec["text"])
        self.assertIn("Ground energy: -1.137", rec["text"])
        self.assertIn("array([0.7071, 0.7071])", rec["text"])
        self.assertNotIn("<Figure size", rec["text"])
        self.assertEqual(rec["quality_signals"]["notebook_meta"]["stripped_binary_outputs"], 3)
        self.assertEqual(validate_record_schema(rec)[0], [])

    def test_qasm2_and_qasm3_parsing_idle_qubits_and_syntax_rejection(self) -> None:
        # 1. Valid OpenQASM 2.0 with idle qubits (including one only touched by barrier!)
        qasm2_idle = """
        // Bell circuit with 2 idle qubits
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[4];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        barrier q[2];
        measure q[0] -> c[0];
        measure q[1] -> c[1];
        """
        rec, rej = clean_qasm_text(
            qasm2_idle,
            cfg=_make_cfg(modality="circuit_qasm"),
            relative_path="circuits/bell_idle.qasm",
            strip_comments=True,
            reject_idle_qubits=False,
        )
        self.assertIsNone(rej)
        assert rec is not None
        self.assertNotIn("// Bell circuit", rec["text"])
        qm = rec["quality_signals"]["qasm_meta"]
        self.assertEqual(qm["qasm_version"], "2.0")
        self.assertEqual(qm["num_qubits"], 4)
        self.assertEqual(qm["num_clbits"], 2)
        self.assertEqual(qm["gate_counts"], {"cx": 1, "h": 1})
        self.assertEqual(qm["two_qubit_gates"], 1)
        self.assertTrue(qm["has_idle_qubits"])
        self.assertEqual(qm["idle_qubits"], ["q[2]", "q[3]"])
        self.assertTrue(qm["has_measurements"])
        self.assertFalse(qm["is_empty_circuit"])
        self.assertTrue(qm["syntax_valid"])
        self.assertEqual(validate_record_schema(rec)[0], [])

        # Same circuit rejected when reject_idle_qubits=True
        rec_strict, rej_strict = clean_qasm_text(
            qasm2_idle,
            cfg=_make_cfg(modality="circuit_qasm"),
            relative_path="circuits/bell_idle.qasm",
            reject_idle_qubits=True,
        )
        self.assertIsNone(rec_strict)
        assert rej_strict is not None
        self.assertEqual(rej_strict["reason"], "qasm_idle_qubits")

        # 2. Valid OpenQASM 3.0 with custom gate definition, modifiers, and broadcast
        qasm3 = """
        OPENQASM 3.0;
        include "stdgates.inc";
        gate my_bell a, b {
            h a;
            cx a, b;
        }
        qubit[3] q;
        bit[3] c;
        h q;
        ctrl @ x q[0], q[1];
        rz(pi/4) q[2];
        c = measure q;
        """
        rec3, rej3 = clean_qasm_text(
            qasm3, cfg=_make_cfg(modality="circuit_qasm"), relative_path="circuits/q3.qasm"
        )
        self.assertIsNone(rej3)
        assert rec3 is not None
        self.assertEqual(rec3["language"], "openqasm3")
        qm3 = rec3["quality_signals"]["qasm_meta"]
        self.assertEqual(qm3["qasm_version"], "3.0")
        self.assertEqual(qm3["num_qubits"], 3)
        self.assertEqual(qm3["num_clbits"], 3)
        self.assertEqual(qm3["gate_counts"]["h"], 3)  # broadcast over q[0..2]
        self.assertEqual(qm3["gate_counts"]["ctrl@x"], 1)
        self.assertEqual(qm3["gate_counts"]["rz"], 1)
        self.assertEqual(qm3["two_qubit_gates"], 1)
        self.assertFalse(qm3["has_idle_qubits"])

        # 3. Empty circuit rejected
        qasm_empty = "OPENQASM 2.0;\nqreg q[3];\nbarrier q;\n"
        rec_e, rej_e = clean_qasm_text(
            qasm_empty, cfg=_make_cfg(modality="circuit_qasm"), relative_path="empty.qasm"
        )
        self.assertIsNone(rec_e)
        assert rej_e is not None
        self.assertEqual(rej_e["reason"], "qasm_empty_circuit")

        # 4. Syntax errors rejected (missing header, unmatched delimiter, out-of-bounds, unclosed comment)
        bad_circuits = [
            "qreg q[2]; h q[0];",  # missing OPENQASM header
            "OPENQASM 2.0;\nqreg q[2];\nh q[5];",  # out-of-bounds qubit
            "OPENQASM 2.0;\nqreg q[2];\nh q[0]",  # missing semicolon
            "OPENQASM 2.0;\n/* unclosed comment\nqreg q[2];\nh q[0];",  # unclosed comment
            "OPENQASM 2.0;\nqreg q[abc];\nh q[0];",  # invalid reg size
        ]
        for idx, bad in enumerate(bad_circuits):
            rec_b, rej_b = clean_qasm_text(
                bad, cfg=_make_cfg(modality="circuit_qasm"), relative_path=f"bad_{idx}.qasm"
            )
            self.assertIsNone(rec_b, f"Expected bad circuit #{idx} to be rejected")
            assert rej_b is not None
            self.assertEqual(rej_b["reason"], "qasm_syntax_error")

    def test_document_cleaners_md_rst_latex_html(self) -> None:
        cfg = _make_cfg(modality="doc_markdown", language="en")

        # Markdown: keep math & fenced code, strip nav/badges/comments
        md = (
            "---\ntitle: Surface Codes\nauthor: Alice\n---\n"
            "Skip to main content\n"
            "[![Build](https://img.shields.io/badge/build-passing-green)](https://x)\n"
            "<!-- internal note -->\n"
            "The threshold theorem satisfies:\n\n"
            "$$\n\\epsilon_L \\propto (p / p_{\\text{th}})^{(d+1)/2}\n$$\n\n"
            "```python\n# preserved code\nprint('surface code')\n```\n"
            "[Previous](prev.md) | [Next](next.md)\n"
        )
        rec_md, rej_md = clean_document_text(md, doc_format="md", cfg=cfg, relative_path="docs/surface.md")
        self.assertIsNone(rej_md)
        assert rec_md is not None
        self.assertIn("# Surface Codes", rec_md["text"])
        self.assertIn("\\epsilon_L \\propto", rec_md["text"])
        self.assertIn("print('surface code')", rec_md["text"])
        self.assertNotIn("Skip to main content", rec_md["text"])
        self.assertNotIn("shields.io", rec_md["text"])
        self.assertNotIn("internal note", rec_md["text"])
        self.assertNotIn("[Previous]", rec_md["text"])

        # RST: strip toctree & orphan, keep code-block & math
        rst = (
            ":orphan:\n\n"
            ".. toctree::\n   :maxdepth: 2\n\n   api/index\n\n"
            "Hamiltonian Simulation\n======================\n\n"
            ".. math::\n\n   U(t) = e^{-i H t}\n\n"
            ".. code-block:: python\n\n   qc.rzz(0.5, 0, 1)\n"
        )
        rec_rst, rej_rst = clean_document_text(rst, doc_format="rst", cfg=cfg, relative_path="docs/ham.rst")
        self.assertIsNone(rej_rst)
        assert rec_rst is not None
        self.assertNotIn("toctree", rec_rst["text"])
        self.assertNotIn(":orphan:", rec_rst["text"])
        self.assertIn("U(t) = e^{-i H t}", rec_rst["text"])
        self.assertIn("qc.rzz(0.5, 0, 1)", rec_rst["text"])

        # LaTeX: strip preamble/comments/layout, keep 50\% and equation
        tex = (
            "\\documentclass{article}\n"
            "\\usepackage{amsmath}\n"
            "\\title{Neutral Atom Quantum Compilation}\n"
            "% hidden author comment\n"
            "\\begin{document}\n"
            "\\maketitle\n"
            "\\vspace{1cm}\n"
            "We achieve 50\\% fewer Rydberg pulses. % strip this comment\n"
            "\\begin{equation}\nH_{\\text{Ryd}} = \\sum_i \\frac{\\Omega}{2} \\sigma_x^{(i)}\n\\end{equation}\n"
            "\\newpage\n"
            "\\end{document}\n"
        )
        rec_tex, rej_tex = clean_document_text(tex, doc_format="tex", cfg=cfg, relative_path="papers/ryd.tex")
        self.assertIsNone(rej_tex)
        assert rec_tex is not None
        self.assertEqual(rec_tex["modality"], "paper_latex")
        self.assertIn("Neutral Atom Quantum Compilation", rec_tex["text"])
        self.assertIn("50\\% fewer Rydberg pulses.", rec_tex["text"])
        self.assertNotIn("strip this comment", rec_tex["text"])
        self.assertNotIn("\\vspace", rec_tex["text"])
        self.assertIn("H_{\\text{Ryd}}", rec_tex["text"])

        # HTML: strip nav/footer/script/sidebar, preserve heading, math, code
        html_doc = (
            "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
            "<body><nav><a href='/'>Home</a></nav>"
            "<div class='sidebar-nav'>Menu links</div>"
            "<article><h1>QAOA MaxCut</h1><p>Cost Hamiltonian $H_C = \\sum_{(u,v)} Z_u Z_v$.</p>"
            "<pre class='language-python'><code>gamma = 0.42\nprint(gamma)</code></pre>"
            "</article><footer>Copyright 2026</footer></body></html>"
        )
        rec_html, rej_html = clean_document_text(html_doc, doc_format="html", cfg=cfg, relative_path="web/qaoa.html")
        self.assertIsNone(rej_html)
        assert rec_html is not None
        self.assertIn("# QAOA MaxCut", rec_html["text"])
        self.assertIn("$H_C = \\sum_{(u,v)} Z_u Z_v$", rec_html["text"])
        self.assertIn("```python", rec_html["text"])
        self.assertIn("gamma = 0.42", rec_html["text"])
        self.assertNotIn("alert(1)", rec_html["text"])
        self.assertNotIn("Menu links", rec_html["text"])
        self.assertNotIn("Copyright 2026", rec_html["text"])

    def test_structured_ingestors_csv_json_sqlite_and_pickle_safety(self) -> None:
        cfg = _make_cfg(source_id="qaoakit-params", modality="structured_data", language="json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # CSV
            csv_path = root / "params.csv"
            csv_path.write_text("graph_id,p,gamma,beta,approx_ratio\ng0,1,0.41,0.39,0.87\ng1,2,0.52,0.31,0.93\n", encoding="utf-8")
            recs_csv, rejs_csv = clean_structured_file(csv_path, cfg=cfg, relative_path="params.csv")
            self.assertEqual(len(recs_csv), 2)
            self.assertEqual(rejs_csv, [])
            self.assertEqual(recs_csv[0]["structured"]["graph_id"], "g0")

            # SQLite
            db_path = root / "qaoa.sqlite"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE optimal_angles (graph TEXT, depth INT, ratio REAL)")
            conn.execute("INSERT INTO optimal_angles VALUES ('3reg_n8', 3, 0.945)")
            conn.commit()
            conn.close()
            recs_db, rejs_db = clean_structured_file(db_path, cfg=cfg, relative_path="qaoa.sqlite")
            self.assertEqual(len(recs_db), 1)
            self.assertEqual(rejs_db, [])
            self.assertEqual(recs_db[0]["structured"]["graph"], "3reg_n8")
            self.assertEqual(recs_db[0]["quality_signals"]["table_meta"]["table_name"], "optimal_angles")

            # Safe Pickle
            safe_pkl = root / "safe_angles.pkl"
            safe_pkl.write_bytes(
                pickle.dumps(
                    {
                        "graph_a": {"p": 2, "gamma": [0.3, 0.6], "beta": [0.2, 0.1]},
                        "graph_b": {"p": 2, "gamma": [0.4, 0.7], "beta": [0.25, 0.15]},
                    }
                )
            )
            recs_pkl, rejs_pkl = clean_structured_file(safe_pkl, cfg=cfg, relative_path="safe_angles.pkl")
            self.assertEqual(len(recs_pkl), 2)
            self.assertEqual(rejs_pkl, [])

            # Malicious Pickle MUST be rejected without executing os.system!
            sentinel_file = root / "pwned.txt"

            class _Exploit:
                def __reduce__(self) -> Any:
                    return (os.system, (f"touch {sentinel_file}",))

            evil_bytes = pickle.dumps(_Exploit())
            with self.assertRaises(UnsafePickleError):
                safe_load_pickle(evil_bytes)
            self.assertFalse(sentinel_file.exists())

            evil_pkl = root / "evil.pkl"
            evil_pkl.write_bytes(evil_bytes)
            recs_evil, rejs_evil = clean_structured_file(evil_pkl, cfg=cfg, relative_path="evil.pkl")
            self.assertEqual(recs_evil, [])
            self.assertEqual(len(rejs_evil), 1)
            self.assertEqual(rejs_evil[0]["reason"], "unsafe_pickle_object")
            self.assertFalse(sentinel_file.exists())


class TestDedupAndDecontamination(unittest.TestCase):
    def test_exact_dedup_within_and_cross_source(self) -> None:
        r1 = _sample_record(
            "# File: repo_a/bell.py\ndef bell():\n    return 'h 0; cx 0 1'\n",
            source_id="src-a",
            modality="code",
            source_path="bell.py",
        )
        # Within-source exact duplicate with different path header & trailing whitespace
        r2 = _sample_record(
            "# File: repo_a/copy_bell.py\ndef bell():   \r\n    return 'h 0; cx 0 1'\n",
            source_id="src-a",
            modality="code",
            source_path="copy_bell.py",
        )
        # Cross-source exact duplicate
        r3 = _sample_record(
            "# File: repo_b/utils/bell.py\ndef bell():\n    return 'h 0; cx 0 1'\n",
            source_id="src-b",
            modality="code",
            source_path="utils/bell.py",
        )
        r4 = _sample_record(
            "# File: repo_b/ghz.py\ndef ghz(n):\n    return ['h 0'] + [f'cx {i} {i+1}' for i in range(n-1)]\n",
            source_id="src-b",
            modality="code",
            source_path="ghz.py",
        )
        res = deduplicate_exact([r1, r2, r3, r4])
        self.assertEqual(len(res.kept_records), 2)
        self.assertEqual(res.within_source_count, 1)
        self.assertEqual(res.cross_source_count, 1)
        self.assertEqual({r["id"] for r in res.kept_records}, {r1["id"], r4["id"]})

    def test_near_dedup_minhash_lsh(self) -> None:
        base = (
            "The Quantum Approximate Optimization Algorithm alternates between a problem "
            "cost Hamiltonian unitary parameterized by gamma and a transverse field mixer "
            "Hamiltonian unitary parameterized by beta across p layers to approximate MaxCut "
            "solutions on three regular graphs with provable performance guarantees. "
            "In practice, optimal variational angles exhibit strong concentration across "
            "random graph instances drawn from the same degree distribution, enabling "
            "parameter transfer from small graphs to large hardware circuits without "
            "expensive classical optimization loops on noisy intermediate scale quantum devices "
            "while preserving competitive approximation ratios across varying circuit depths."
        )
        # Single-word edit -> true 5-gram Jaccard = 79/89 = 0.8876 (>= 0.85 threshold)
        near_dup = base.replace("provable", "strong")
        # Two-word edit -> true 5-gram Jaccard = 74/94 = 0.7872 (< 0.85 threshold, kept)
        below_thresh = base.replace("provable", "strong").replace("competitive", "high")
        # Completely unrelated document
        distinct = (
            "Neutral atom quantum processors trap rubidium eighty seven atoms in reconfigurable "
            "optical tweezers and entangle adjacent pairs through Rydberg blockade interactions "
            "controlled by global and local laser pulses in two dimensional arrays."
        )
        r1 = _sample_record(base, source_id="src-a", source_path="doc1.md")
        r2 = _sample_record(near_dup, source_id="src-b", source_path="doc2.md")
        r3 = _sample_record(below_thresh, source_id="src-b", source_path="doc3.md")
        r4 = _sample_record(distinct, source_id="src-b", source_path="doc4.md")

        res = deduplicate_near([r1, r2, r3, r4], threshold=0.85, num_perm=128, shingle_size=5)
        self.assertEqual(len(res.kept_records), 3)
        self.assertEqual(len(res.duplicates), 1)
        self.assertEqual(res.duplicates[0]["id"], r2["id"])
        self.assertEqual(res.cross_source_count, 1)
        self.assertGreaterEqual(res.duplicate_audit[0]["jaccard_similarity"], 0.85)

    def test_strict_benchmark_decontamination_all_four_vectors(self) -> None:
        # Build eval benchmark items (QuanBench+-style QA + code + OpenQASM)
        eval_qa = _sample_record(
            "### question\nWrite a Qiskit function to synthesize a controlled rotation gate for quantum phase estimation on four ancilla qubits.\n\n"
            "### answer\nApply Hadamard gates to ancilla qubits followed by controlled unitary powers and inverse QFT.",
            source_id="quanbench-plus",
            source_name="QuanBench+",
            split_role="eval_only_isolated",
            modality="qa_benchmark",
            source_path="qa_001.json",
            structured={
                "question": "Write a Qiskit function to synthesize a controlled rotation gate for quantum phase estimation on four ancilla qubits.",
                "answer": "Apply Hadamard gates to ancilla qubits followed by controlled unitary powers and inverse QFT.",
            },
        )
        eval_code = _sample_record(
            "def synthesize_qft_benchmark(num_qubits):\n"
            "    ops = []\n"
            "    for target in range(num_qubits):\n"
            "        ops.append(('h', target))\n"
            "        for ctrl in range(target + 1, num_qubits):\n"
            "            ops.append(('cp', ctrl, target))\n"
            "    return ops\n",
            source_id="quanbench-plus",
            source_name="QuanBench+",
            split_role="eval_only_isolated",
            modality="code",
            language="python",
            source_path="code_002.py",
        )
        eval_qasm = _sample_record(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nrz(0.785398) q[2];\nmeasure q -> c;",
            source_id="quanbench-plus",
            source_name="QuanBench+",
            split_role="eval_only_isolated",
            modality="circuit_qasm",
            language="openqasm2",
            source_path="bench_ghz.qasm",
        )

        idx = ContaminationIndex(ngram_size=13, min_ngram_hits=1)
        for ev in (eval_qa, eval_code, eval_qasm):
            idx.add_eval_record(ev)

        # Attack 1: Exact leak
        train_exact = _sample_record(eval_qa["text"], source_id="web-docs", source_path="leak1.md")
        hit1 = idx.check_train_record(train_exact)
        self.assertIsNotNone(hit1)
        assert hit1 is not None
        self.assertIn("exact_sha256", hit1.match_types)

        # Attack 2: Partial 13-gram leak hidden inside a longer tutorial
        train_13gram = _sample_record(
            "Introductory notes on quantum algorithms in 2026.\n"
            "Here is a sample prompt: Write a Qiskit function to synthesize a controlled rotation gate for quantum phase estimation on four ancilla qubits.\n"
            "Additional unrelated commentary follows here.",
            source_id="web-docs",
            source_path="leak2.md",
        )
        hit2 = idx.check_train_record(train_13gram)
        self.assertIsNotNone(hit2)
        assert hit2 is not None
        self.assertIn("ngram_13", hit2.match_types)

        # Attack 3: Reformatted & commented code function pasted inside larger Python module
        train_code_leak = _sample_record(
            "# File: repo/qft_helpers.py\n"
            "import math\n\n"
            "def synthesize_qft_benchmark(num_qubits):  # copied with comments!\n"
            "    ops = []\n"
            "    for target in range(num_qubits):\n"
            "        ops.append(('h', target))  # hadamard\n"
            "        for ctrl in range(target + 1, num_qubits):\n"
            "            ops.append(('cp', ctrl, target))\n"
            "    return ops\n",
            source_id="github-repo",
            modality="code",
            language="python",
            source_path="qft_helpers.py",
        )
        hit3 = idx.check_train_record(train_code_leak)
        self.assertIsNotNone(hit3)
        assert hit3 is not None
        self.assertTrue(
            any("code" in mt or "ngram_13" in mt for mt in hit3.match_types),
            f"Unexpected match types: {hit3.match_types}",
        )

        # Attack 4: Renamed-register OpenQASM circuit leak (`q` -> `my_reg`, `c` -> `bits`)
        train_qasm_renamed = _sample_record(
            "// Reformatted circuit with renamed registers\n"
            "OPENQASM 3.0;\n"
            "include \"stdgates.inc\";\n"
            "qubit[3] my_reg;\n"
            "bit[3] bits;\n"
            "h my_reg[0];\n"
            "cx my_reg[0], my_reg[1];\n"
            "cx my_reg[1], my_reg[2];\n"
            "rz(0.785398) my_reg[2];\n"
            "measure my_reg -> bits;\n",
            source_id="mqt-bench",
            modality="circuit_qasm",
            language="openqasm3",
            source_path="renamed_ghz.qasm",
        )
        hit4 = idx.check_train_record(train_qasm_renamed)
        self.assertIsNotNone(hit4)
        assert hit4 is not None
        self.assertIn("canonical_qasm_fingerprint", hit4.match_types)

        # Control: Clean non-contaminated training record
        train_clean = _sample_record(
            "Surface code decoding via minimum-weight perfect matching maps syndrome defects "
            "to probable Pauli error chains on a planar lattice.",
            source_id="arxiv-papers",
            source_path="qec.md",
        )
        self.assertIsNone(idx.check_train_record(train_clean))


class TestEndToEndPipelineAndValidation(unittest.TestCase):
    def _populate_workspace(self, ws: Path) -> Path:
        init_workspace(ws)

        # 1. Training repo (contains valid code, an exact duplicate file, and a leaked benchmark snippet)
        sdk_dir = ws / "raw" / "train" / "qiskit-mini"
        (sdk_dir / "src").mkdir(parents=True)
        (sdk_dir / "src" / "circuit.py").write_text(
            "def create_entangled_pair(backend_name='aer'):\n"
            "    '''Build an entangled pair on the selected simulator backend.'''\n"
            "    return {'backend': backend_name, 'ops': ['h 0', 'cx 0 1']}\n",
            encoding="utf-8",
        )
        # Exact duplicate inside same repo
        (sdk_dir / "src" / "circuit_backup.py").write_text(
            "def create_entangled_pair(backend_name='aer'):\n"
            "    '''Build an entangled pair on the selected simulator backend.'''\n"
            "    return {'backend': backend_name, 'ops': ['h 0', 'cx 0 1']}\n",
            encoding="utf-8",
        )
        # Leaked QuanBench+ prompt hidden in docs
        (sdk_dir / "leaked_note.md").write_text(
            "# Quantum Benchmark Notes\n\n"
            "Determine the exact CNOT gate count required to decompose a Toffoli gate into Clifford plus T gates on linear topology.\n",
            encoding="utf-8",
        )

        # 2. Training OpenQASM circuit source (contains 1 clean circuit, 1 idle-qubit circuit, 1 syntax error, 1 leaked eval circuit)
        qasm_dir = ws / "raw" / "train" / "mqt-bench-mini"
        qasm_dir.mkdir(parents=True)
        (qasm_dir / "qft2.qasm").write_text(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0], q[1];\nmeasure q -> c;\n",
            encoding="utf-8",
        )
        (qasm_dir / "idle3.qasm").write_text(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nh q[0];\ncx q[0], q[1];\n",
            encoding="utf-8",
        )
        (qasm_dir / "broken.qasm").write_text("NOT_QASM_HEADER;\nqreg q[2];\n", encoding="utf-8")
        # Renamed-register copy of isolated eval circuit
        (qasm_dir / "leaked_eval_circuit.qasm").write_text(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg r[3];\ncreg m[3];\nh r[0];\ncx r[0], r[1];\ncx r[1], r[2];\nt r[2];\nmeasure r -> m;\n",
            encoding="utf-8",
        )

        # 3. Structured variational parameters (QAOAKit-style)
        qaoa_dir = ws / "raw" / "train" / "qaoakit-mini"
        qaoa_dir.mkdir(parents=True)
        (qaoa_dir / "angles.csv").write_text(
            "graph,p,gamma,beta,ratio\n3reg_n6,1,0.42,0.39,0.88\n3reg_n8,2,0.51,0.33,0.92\n",
            encoding="utf-8",
        )

        # 4. Strictly isolated Eval benchmark (QuanBench+-style)
        eval_dir = ws / "raw" / "eval_isolated" / "quanbench-plus"
        eval_dir.mkdir(parents=True)
        (eval_dir / "tasks.json").write_text(
            json.dumps(
                [
                    {
                        "id": "qb-1",
                        "question": "Determine the exact CNOT gate count required to decompose a Toffoli gate into Clifford plus T gates on linear topology.",
                        "answer": "Six CNOT gates on all-to-all connectivity and eight with linear nearest-neighbor SWAP overhead.",
                    }
                ]
            ),
            encoding="utf-8",
        )
        (eval_dir / "eval_ghz_t.qasm").write_text(
            "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\nt q[2];\nmeasure q -> c;\n",
            encoding="utf-8",
        )

        sources_file = ws / "manifests" / "sources.json"
        sources_file.write_text(
            json.dumps(
                {
                    "sources": [
                        {
                            "source_id": "qiskit-mini",
                            "source_name": "Qiskit Mini",
                            "split_role": "train_pretrain",
                            "domain": "quantum_computing",
                            "subdomain": "quantum_sdk",
                            "modality": "code",
                            "language": "python",
                            "license": "Apache-2.0",
                            "stage_tag": "stage_a_pretrain",
                            "source_url": "https://github.com/Qiskit/qiskit",
                        },
                        {
                            "source_id": "mqt-bench-mini",
                            "source_name": "MQT Bench Mini",
                            "split_role": "train_pretrain",
                            "domain": "quantum_computing",
                            "subdomain": "quantum_circuits",
                            "modality": "circuit_qasm",
                            "language": "openqasm2",
                            "license": "MIT",
                            "stage_tag": "stage_a_pretrain",
                            "source_url": "https://github.com/cda-tum/mqt-bench",
                        },
                        {
                            "source_id": "qaoakit-mini",
                            "source_name": "QAOAKit Mini",
                            "split_role": "train_sft",
                            "domain": "quantum_computing",
                            "subdomain": "variational_algorithms",
                            "modality": "structured_data",
                            "language": "json",
                            "license": "Apache-2.0",
                            "stage_tag": "stage_b_midtrain",
                            "source_url": "https://github.com/QAOAKit/QAOAKit",
                        },
                        {
                            "source_id": "quanbench-plus",
                            "source_name": "QuanBench+",
                            "split_role": "eval_only_isolated",
                            "domain": "quantum_computing",
                            "subdomain": "benchmark_eval",
                            "modality": "qa_benchmark",
                            "language": "en",
                            "license": "MIT",
                            "stage_tag": "eval_isolated",
                            "source_url": "https://github.com/example/quanbench-plus",
                        },
                    ]
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return sources_file

    def test_full_cli_pipeline_and_stats_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ai4s_corpus"
            sources_file = self._populate_workspace(ws)

            rc = cli_main(
                [
                    "all",
                    "--workspace",
                    str(ws),
                    "--sources",
                    str(sources_file),
                    "--compression",
                    "gz",
                    "--strict-license",
                ]
            )
            self.assertEqual(rc, 0)

            # Verify decontamination report caught BOTH leaked items (text 13-gram + renamed QASM)
            decontam_rep = json.loads((ws / "manifests" / "decontamination_report.json").read_text(encoding="utf-8"))
            self.assertEqual(decontam_rep["train_scan_summary"]["contaminated_records"], 2)
            self.assertTrue((ws / "quarantine" / "contaminated" / "qiskit-mini" / "contaminated.jsonl").is_file())
            self.assertTrue((ws / "quarantine" / "contaminated" / "mqt-bench-mini" / "contaminated.jsonl").is_file())

            # Verify dedup caught exact duplicate circuit_backup.py
            dedup_rep = json.loads((ws / "manifests" / "dedup_report.json").read_text(encoding="utf-8"))
            self.assertEqual(dedup_rep["summary"]["exact_duplicates_removed"], 1)

            # Verify cleaning rejected broken.qasm
            clean_rep = json.loads((ws / "manifests" / "cleaning_report.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(clean_rep["summary"]["rejection_reasons"].get("qasm_syntax_error", 0), 1)

            # Verify validation passed all checks
            val_rep = json.loads((ws / "manifests" / "validation_report.json").read_text(encoding="utf-8"))
            self.assertTrue(val_rep["passed"], f"Validation failed: {val_rep['errors']}")
            self.assertTrue(all(val_rep["checks"].values()))
            self.assertEqual(val_rep["counts"]["eval_isolated_records"], 2)
            # Clean surviving train records: 1 python + 2 qasm (qft2, idle3) + 2 csv rows = 5
            self.assertEqual(val_rep["counts"]["train_records"], 5)

            # Verify corpus_stats.json distributions
            stats = json.loads((ws / "manifests" / "corpus_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["train"]["summary"]["record_count"], 5)
            self.assertEqual(stats["eval_isolated"]["summary"]["record_count"], 2)
            train_dists = stats["train"]["distributions"]
            for key in (
                "by_source",
                "by_split_role",
                "by_domain",
                "by_subdomain",
                "by_modality",
                "by_language",
                "by_license",
                "by_stage_tag",
            ):
                self.assertIn(key, train_dists)
                self.assertGreater(len(train_dists[key]), 0)
            # Ensure eval benchmark never contaminates train distribution stats
            self.assertNotIn("quanbench-plus", train_dists["by_source"])
            self.assertIn("quanbench-plus", stats["eval_isolated"]["distributions"]["by_source"])
            # QASM telemetry captured idle qubit circuit
            self.assertEqual(stats["train"]["quality_telemetry"]["qasm_stats"]["circuit_count"], 2)
            self.assertEqual(stats["train"]["quality_telemetry"]["qasm_stats"]["idle_qubit_circuits"], 1)

            # Verify checksums.sha256 exists and contains entries
            checksums = (ws / "manifests" / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(checksums), 4)

    def test_validator_catches_tampering_contamination_and_schema_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ai4s_corpus"
            sources_file = self._populate_workspace(ws)
            run_all_stages(ws, sources_path=sources_file, compression="none")

            # 1. Baseline passes
            base_val = validate_workspace(ws, stage="final")
            self.assertTrue(base_val["passed"])

            # 2. Tamper with a shard (checksum mismatch + injected contaminated eval text + duplicate ID)
            shard = ws / "final" / "train" / "qiskit-mini" / "records.jsonl"
            existing = [rec for _, rec in iter_jsonl(shard)]
            leaked = _sample_record(
                "Determine the exact CNOT gate count required to decompose a Toffoli gate into Clifford plus T gates on linear topology.",
                source_id="qiskit-mini",
                source_name="Qiskit Mini",
                source_path="injected_leak.md",
            )
            bad_role = _sample_record(
                "This eval record does not belong inside train directory.",
                source_id="qiskit-mini",
                source_name="Qiskit Mini",
                split_role="eval_only_isolated",
                source_path="bad_role.md",
            )
            dup_id = dict(existing[0])  # exact duplicate record ID
            with open(shard, "w", encoding="utf-8") as f:
                for r in existing + [leaked, bad_role, dup_id]:
                    f.write(json.dumps(r) + "\n")

            tampered_val = validate_workspace(ws, stage="final")
            self.assertFalse(tampered_val["passed"])
            self.assertFalse(tampered_val["checks"]["file_sha256_checksums"])
            self.assertFalse(tampered_val["checks"]["zero_duplicate_ids"])
            self.assertFalse(tampered_val["checks"]["split_isolation"])
            self.assertFalse(tampered_val["checks"]["zero_train_eval_contamination"])

    def test_record_schema_validator_rejects_malformed_records(self) -> None:
        valid = _sample_record("Quantum circuits implement unitary evolutions.")
        self.assertEqual(validate_record_schema(valid)[0], [])

        # Tampered sha256
        bad_sha = dict(valid, sha256="0" * 64)
        self.assertIn("sha256_content_mismatch", validate_record_schema(bad_sha)[0])

        # Empty text
        bad_empty = dict(valid, text="   ", char_count=3)
        self.assertIn("empty_or_non_string_text", validate_record_schema(bad_empty)[0])

        # Invalid modality & split_role
        bad_enum = dict(valid, modality="audio", split_role="validation")
        errs = validate_record_schema(bad_enum)[0]
        self.assertTrue(any("invalid_modality" in e for e in errs))
        self.assertTrue(any("invalid_split_role" in e for e in errs))

        # Missing lineage field
        bad_lin = dict(valid, lineage={"source_url": "", "source_path": "a", "commit": None, "fetched_at": ""})
        errs_lin = validate_record_schema(bad_lin)[0]
        self.assertIn("empty_lineage_field:source_url", errs_lin)
        self.assertIn("empty_lineage_field:fetched_at", errs_lin)


if __name__ == "__main__":
    unittest.main()
