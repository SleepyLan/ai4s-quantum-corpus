#!/usr/bin/env python3
"""Unit tests for AI4S Quantum Corpus v3.0 (Decontam Firewall, Method-1 IR Norm, Pass-1/2 Cleaners, Clean-Room Gold)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "v3"))

from clean_pass1_conventional import conventional_clean  # noqa: E402
from clean_pass2_tailored import (  # noqa: E402
    FastLSHDedup,
    clean_arxiv_scientific,
    clean_pdf_lectures,
    clean_sdk_code,
    clean_wiki,
    normalize_qasm_method1,
)
from decontam_v3 import DecontaminatorV3, canonicalize_qasm  # noqa: E402


def test_decontam_catches_verbatim_and_paraphrase_and_avoids_latex_fp():
    dec = DecontaminatorV3()
    eval_q = (
        "A spin-half particle is prepared in a normalized superposition state inside a non-uniform magnetic "
        "gradient along the z-axis with coupling constant lambda equals three halves."
    )
    eval_code = (
        "def build_bell_pair(n_qubits: int):\n"
        "    qc = QuantumCircuit(n_qubits)\n"
        "    qc.h(0)\n"
        "    for idx in range(n_qubits - 1):\n"
        "        qc.cx(idx, idx + 1)\n"
        "    return qc\n"
    )
    eval_qasm = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n"
    dec.add_eval_item("test_bench", [eval_q], [eval_code], [eval_qasm])

    # 1. Exact & slightly wrapped question MUST be caught
    bad, reason = dec.check_doc("Problem 42:\n" + eval_q + "\nAnswer: B")
    assert bad, f"Expected verbatim hit, got {bad}/{reason}"

    # 2. Relabeled QASM circuit MUST be caught
    relabeled_qasm = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] reg;\nh reg[0];\ncx reg[0], reg[1];\n"
    bad_q, reason_q = dec.check_doc(relabeled_qasm, is_qasm=True)
    assert bad_q and reason_q == "circuit_hash_hit"

    # 3. Same Python function body with different comments MUST be caught via AST hash
    commented_code = "# Modified comment\n" + eval_code.replace("qc.h(0)", "qc.h(0)  # Hadamard")
    bad_c, reason_c = dec.check_doc(commented_code, is_code=True)
    assert bad_c, f"Expected code AST hit, got {bad_c}/{reason_c}"

    # 4. Generic unrelated LaTeX physics equation MUST NOT trigger false positive
    unrelated_latex = (
        r"Consider the Hamiltonian $\hat{H} = \frac{\hbar^2}{2m}\nabla^2 + \frac{1}{2} m \omega^2 x^2$ "
        r"where $\left\langle \psi \middle| \hat{H} \middle| \psi \right\rangle = \hbar\omega(n + \frac{1}{2})$."
    )
    bad_fp, _ = dec.check_doc(unrelated_latex)
    assert not bad_fp, "Unexpected false positive on unrelated LaTeX formula"


def test_method1_qasm_normalization_fixes_floats_and_neg_pi():
    raw = "OPENQASM 3.0;\nqubit[2] q;\nrz(0.7853981633974483) q[0];\nrx(-pi/2) q[1];\nry(0.123456789012345) q[0];\n"
    norm = normalize_qasm_method1(raw)
    assert "pi / 4" in norm, norm
    assert "- pi / 2" in norm, norm
    assert "-pi/2" not in norm, norm
    assert "0.7853981633974483" not in norm, norm
    assert "0.12346" in norm, norm


def test_pass2_tailored_cleaners():
    # arXiv: strips preamble, TikZ, and trailing References
    raw_arxiv = (
        "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n"
        + ("Quantum entanglement is a fundamental resource in quantum information processing. " * 25)
        + "\n\\begin{tikzpicture}\\draw (0,0)--(1,1);\\end{tikzpicture}\n"
        + "\n## References\n[1] A. Einstein et al., 1935.\n"
    )
    out_a = clean_arxiv_scientific(raw_arxiv)
    assert len(out_a) == 1
    assert "\\documentclass" not in out_a[0]
    assert "tikzpicture" not in out_a[0]
    assert "[1] A. Einstein" not in out_a[0]

    # PDF lectures: rejoins hyphenated breaks & fixes ligatures
    raw_pdf = "Page 12\nQuantum super-\nposition and ﬁdelity ﬂow in Hilbert space.\n" * 12
    out_p = clean_pdf_lectures(raw_pdf)
    assert len(out_p) == 1
    assert "superposition" in out_p[0]
    assert "fidelity" in out_p[0]
    assert "Page 12" not in out_p[0]

    # Wiki: strips citations & See also tail
    raw_wiki = ("Quantum mechanics[1][citation needed] describes nature at atomic scales. " * 12) + "\n== See also ==\n* Quantum field theory\n"
    out_w = clean_wiki(raw_wiki)
    assert len(out_w) == 1
    assert "[citation needed]" not in out_w[0]
    assert "See also" not in out_w[0]

    # SDK code: strips copyright header, enforces Python AST, drops Qiskit 0.x
    raw_py_bad = "from qiskit import QuantumCircuit, execute\nAer.get_backend('qasm_simulator')\n" * 10
    assert clean_sdk_code(raw_py_bad, {"ext": ".py", "source": "gh_qiskit", "file_path": "a.py"}) == []

    raw_py_syntax_err = "def broken(:\n    pass\n" * 20
    assert clean_sdk_code(raw_py_syntax_err, {"ext": ".py", "source": "gh_qiskit", "file_path": "b.py"}) == []

    raw_py_ok = "# Copyright 2024 Apache License 2.0\n# Licensed under Apache\n\n" + (
        "def bell(qc):\n    qc.h(0)\n    qc.cx(0, 1)\n    return qc\n\n" * 6
    )
    out_py = clean_sdk_code(raw_py_ok, {"ext": ".py", "source": "gh_qiskit", "file_path": "bell.py"})
    assert len(out_py) == 1 and "Copyright 2024" not in out_py[0] and "# File: qiskit/bell.py" in out_py[0]


def test_lsh_near_dedup():
    lsh = FastLSHDedup()
    base_doc = " ".join(f"quantum_token_{i}" for i in range(120))
    near_doc = " ".join(f"quantum_token_{i}" for i in range(118)) + " extra_end_1 extra_end_2"
    diff_doc = " ".join(f"classical_mechanics_word_{i}" for i in range(120))
    assert not lsh.is_near_dup_and_add(base_doc)
    assert lsh.is_near_dup_and_add(near_doc)
    assert not lsh.is_near_dup_and_add(diff_doc)


def test_conventional_clean():
    assert conventional_clean("a\x00b\r\n\r\n\r\n\r\n\r\nc  \n") == "ab\n\n\nc"
