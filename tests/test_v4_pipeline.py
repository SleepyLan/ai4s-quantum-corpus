#!/usr/bin/env python3
"""Comprehensive Unit Tests for AI4S Quantum Corpus v4.0 Pipeline.

Covers:
  1. 5-Level Anti-Isomorphism Decontamination Firewall (`decontam_v4.py`):
     - Level 1: NA-CompBench 22 arXiv IDs, 35 repo/file pairs, Feynman OOD stems,
       external benchmark paths (with zero FP on prose citations), and hard post-cutoff
       date/arXiv gate (`>= 2026-11-01` / `arXiv >= 2611.*`).
     - Level 2: Exact SHA-256, boilerplate-guarded 80-char anchors (CRT stride-2 parity recall
       on shifted docs + zero FP on generic imports/license headers), CRT 13-gram shingles,
       and Python AST function-body matching.
     - Level 3: 16-gate contiguous sliding window (`pywin16:`) embedded in a wrapper circuit
       with renamed registers & entropy guard against trivial 16-gate H/X ladders.
     - Level 4: Qubit-relabel + register-rename + disjoint-wire-order invariant WL-DAG (`pywl1:`).
     - Level 5: Basis-rewrite (`CX -> H CZ H`) + qubit-permutation + adjoint-invariant exact
       eigenphase-gap spectrum (`spec:`) AND anti-saturated Heisenberg lightcone (`heisl5:`).
     - Zero raw benchmark text stored in serialized JSON/JSON.GZ index.
  2. Domain-First Exclusion Index (`export_domain_index.py`):
     - All 112 Spec §5.1 flagship repos loaded, arXiv/DOI/title/domain/import/exact/MinHash LSH
       scrubbing of L0 docs, and zero FP on clean general STEM/code/Chinese L0 docs.
  3. Exact Qwen3 Mixer, Epoch Ceilings & FIM-15% Transform (`mix_and_package_v4.py`):
     - Hard Epoch ceiling enforcement (`L0 <= 1.0x`, `L2 <= 3.5x`, `L3/L4 <= 1.8x`) under both
       abundant and scarce supply (water-filling + accurate shortfall & max_feasible reporting).
     - Spec §8 proportions (`25/25/16/14/20` default & `25/18/15/17/25` comp_focus).
     - Lossless PSM/SPM FIM transform on L2–L4 with 100% 17-digit double-precision float
       preservation (`0.39269908169872414`) and `verified_domain_whitelist = true`.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from pipeline.v4.decontam_v4 import (
    DecontaminatorV4,
    NA_COMPBENCH_22_ARXIV_IDS,
    NA_COMPBENCH_35_REPO_FILES,
    compute_level5_heisenberg_fingerprints,
    compute_level5_spectral_fingerprint,
    compute_pure_python_qasm_hashes,
    extract_index_anchors80,
    is_post_cutoff_arxiv_id,
    is_post_cutoff_date,
)
from pipeline.v4.export_domain_index import (
    DomainExclusionIndex,
    FLAGSHIP_112_QUANTUM_REPOS,
    compute_minhash_bands,
)
from pipeline.v4.mix_and_package_v4 import (
    HARD_EPOCH_CEILINGS,
    QWEN3_FIM_MIDDLE,
    QWEN3_FIM_PREFIX,
    QWEN3_FIM_SUFFIX,
    STAGE1_RECIPES,
    apply_qwen3_fim_transform,
    build_v4_mix_recipe,
    infer_layer_and_subtier,
    verify_float_preservation,
)


SAMPLE_5Q_CIRCUIT = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
h q[0];
rx(0.39269908169872414) q[1];
ry(1.2345678901234567) q[2];
rz(0.7853981633974483) q[3];
cx q[0], q[1];
cz q[1], q[2];
t q[2];
cx q[2], q[3];
rx(0.9182736455012345) q[4];
cz q[3], q[4];
rzz(0.5123456789012345) q[0], q[4];
ccx q[0], q[1], q[2];
h q[3];
cx q[3], q[4];
s q[0];
cx q[1], q[4];
tdg q[2];
"""


# ---------------------------------------------------------------------------
# 1. Level 1 Tests: Metadata, NA-CompBench Blocklists & Hard Post-Cutoff Gate
# ---------------------------------------------------------------------------

def test_level1_na_compbench_and_post_cutoff_gates() -> None:
    assert len(NA_COMPBENCH_22_ARXIV_IDS) == 22
    assert len(NA_COMPBENCH_35_REPO_FILES) == 35

    dec = DecontaminatorV4()

    # NA-CompBench 22 arXiv IDs (version-agnostic)
    hit, reason = dec.check_doc("neutral atom paper", arxiv_id="2601.18767v3")
    assert hit and reason.startswith("L1:blocked_arxiv_id")
    hit, reason = dec.check_doc("quspect test paper", arxiv_id="2610.33188")
    assert hit and reason.startswith("L1:blocked_arxiv_id")

    # Hard Post-Cutoff (>= 2026-11-01 / arXiv >= 2611.*)
    assert is_post_cutoff_arxiv_id("2611.00001")
    assert is_post_cutoff_arxiv_id("2612.99999v2")
    assert is_post_cutoff_arxiv_id("2701.00123")
    assert not is_post_cutoff_arxiv_id("2610.99999")
    assert not is_post_cutoff_arxiv_id("0704.0001")
    assert is_post_cutoff_date("2026-11-01")
    assert is_post_cutoff_date("2026-12-15")
    assert not is_post_cutoff_date("2026-10-31")

    hit, reason = dec.check_doc("future paper text", arxiv_id="2611.04567")
    assert hit and reason.startswith("L1:post_cutoff_arxiv_id")
    hit, reason = dec.check_doc("future paper text", published_date="2026-11-12", is_paper=True)
    assert hit and reason.startswith("L1:post_cutoff_date")
    hit, _ = dec.check_doc(
        "Clean pre-cutoff quantum error correction study on Rydberg neutral atom arrays.",
        arxiv_id="2610.12345",
        published_date="2026-10-28",
        is_paper=True,
    )
    assert not hit

    # NA-CompBench 35 forbidden files + Feynman stems + external benchmark paths
    for path in (
        "meamy/feynman/benchmarks/qasm/adder_8.qasm",
        "munich-quantum-toolkit/bench/qwalk/mqt_qwalk_n4.qasm",
        "pnnl/QASMBench/large/wstate_n380/wstate_n380.qasm",
        "pnnl/NWQBench/NWQ_Bench/adder/qasm/adder_n10.qasm",
        "foo/bar/tof_4.qasm",
        "https://github.com/peizhiliu168/FTCircuitBench/blob/main/qasm/qft_4q.qasm",
    ):
        hit, reason = dec.check_doc("OPENQASM 2.0;", source_path=path)
        assert hit and reason.startswith("L1:"), f"Failed to block {path}: {reason}"

    # Prose citing benchmark names MUST NOT trigger L1 false positive
    hit, reason = dec.check_doc(
        "We analyze stabilizer compilation overhead and discuss evaluation methodology "
        "from FTCircuitBench, QuOptBench, QBugLM, and MMLU-Pro without quoting test items."
    )
    assert not hit, f"Unexpected FP on prose citation: {reason}"


# ---------------------------------------------------------------------------
# 2. Level 2 Tests: Boilerplate-Guarded 80-Char Anchors, CRT 13-gram & AST
# ---------------------------------------------------------------------------

def test_level2_anchors80_boilerplate_guard_and_crt_recall() -> None:
    # Boilerplate-only imports & Apache license must NEVER generate 80-char anchors
    boilerplate = (
        "# Copyright 2025 IBM Corp.\n"
        "# Licensed under the Apache License, Version 2.0.\n"
        "from qiskit import QuantumCircuit\n"
        "import numpy as np\n"
        "import scipy.linalg as la\n"
    )
    assert extract_index_anchors80(boilerplate, is_code=True) == []

    dec = DecontaminatorV4()
    eval_q = (
        "Consider a four-mode bosonic interferometer implementing a discrete Fourier "
        "unitary transform where two indistinguishable photons enter ports zero and two; "
        "compute the exact coincidence probability across output ports one and three."
    )
    dec.add_eval_item("test_bench_q", texts=[eval_q], index_anchors=True, index_circuit_levels_3_to_5=False)
    # Remove exact & shingle hashes to isolate Level-2 80-char anchor recall
    dec.exact_hashes.clear()
    dec.shingle_hashes.clear()

    # Embed eval_q after BOTH an even and odd number of prefix words in a long document (>120 tokens -> stride=2)
    filler = " ".join(f"backgroundword{i}" for i in range(150))
    hit_even, r_even = dec.check_doc(f"{filler} {eval_q} trailing notes.")
    hit_odd, r_odd = dec.check_doc(f"extra {filler} {eval_q} trailing notes.")
    assert hit_even and r_even.startswith("L2:anchor80_hit")
    assert hit_odd and r_odd.startswith("L2:anchor80_hit")

    # Python AST function body match (comment- & docstring-invariant)
    gold_py = '''
def prepare_ghz_rotated(n_qubits, theta):
    """Original docstring."""
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for idx in range(n_qubits - 1):
        qc.cx(idx, idx + 1)
    qc.rz(theta, n_qubits - 1)
    return qc
'''
    paraphrased_py = '''
# Different comment and no docstring
def prepare_ghz_rotated(n_qubits, theta):
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for idx in range(n_qubits - 1):
        qc.cx(idx, idx + 1)
    qc.rz(theta, n_qubits - 1)
    return qc
'''
    dec2 = DecontaminatorV4()
    dec2.add_eval_item("code_bench", code_texts=[gold_py], index_anchors=False, index_circuit_levels_3_to_5=False)
    dec2.exact_hashes.clear()
    hit_ast, r_ast = dec2.check_doc(paraphrased_py, is_code=True)
    assert hit_ast and r_ast == "L2:code_ast_hit"


# ---------------------------------------------------------------------------
# 3. Levels 3, 4, 5 Tests: 16-Gate Window, WL-DAG & Eigen-Spectrum / Heisenberg
# ---------------------------------------------------------------------------

def test_levels_3_4_5_anti_isomorphism_and_zero_plaintext(tmp_path: Path) -> None:
    dec = DecontaminatorV4()
    dec.add_eval_item("q_bench", qasm_texts=[SAMPLE_5Q_CIRCUIT], index_anchors=False)

    # Level 3: Embed 16-gate window inside a larger unrelated circuit with renamed registers
    body_lines = SAMPLE_5Q_CIRCUIT.splitlines()[3:20]
    embedded = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg reg[6];\nx reg[5];\ny reg[5];\n'
        + "\n".join(ln.replace("q[", "reg[") for ln in body_lines)
        + "\nh reg[5];\n"
    )
    dec_l3 = DecontaminatorV4()
    dec_l3.window16_hashes = set(dec.window16_hashes)
    hit3, r3 = dec_l3.check_doc(embedded, is_qasm=True)
    assert hit3 and r3.startswith("L3:qasm_16gate_window")

    # Level 4: Permute all 5 qubits (0->4, 1->3, ...) & rename q -> wire (defeats exact, pyseq1, pywin16)
    perm = {0: 4, 1: 3, 2: 2, 3: 1, 4: 0}
    lines = SAMPLE_5Q_CIRCUIT.splitlines()
    relab = "\n".join(
        [lines[0], lines[1], "qreg wire[5];"]
        + [re.sub(r"q\[(\d+)\]", lambda m: f"wire[{perm[int(m.group(1))]}]", ln) for ln in lines[3:]]
    )
    dec_l4 = DecontaminatorV4()
    dec_l4.wl_dag_hashes = set(dec.wl_dag_hashes)
    hit4, r4 = dec_l4.check_doc(relab, is_qasm=True)
    assert hit4 and r4.startswith("L4:wl_dag_isomorphism")

    # Level 5: Rewrite EVERY `cx a, b;` -> `h b; cz a, b; h b;` + full qubit permutation!
    # Completely changes gate set, gate count, 16-gate windows, AND WL-DAG graph structure!
    rewritten = re.sub(r"\bcx\s+([^,;]+),\s*([^;]+);", r"h \2;\ncz \1, \2;\nh \2;", relab)
    # Confirm L4 alone does NOT catch a basis rewrite, whereas L5 spectral DOES!
    assert not dec_l4.check_doc(rewritten, is_qasm=True)[0]
    dec_l5 = DecontaminatorV4()
    dec_l5.spectral_hashes = set(dec.spectral_hashes)
    hit5, r5 = dec_l5.check_doc(rewritten, is_qasm=True)
    assert hit5 and r5.startswith("L5:eigen_spectrum")

    # Trivial 16-gate H-layer must NOT trigger L3 or L5 false positive
    trivial_h = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[16];\n' + "\n".join(f"h q[{i}];" for i in range(16))
    assert not dec.check_doc(trivial_h, is_qasm=True)[0]

    # Non-saturated Heisenberg causal lightcone test (n=8 sparse ladder)
    sparse_8q = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[8];\n'
        "h q[0]; rx(0.3) q[1]; cz q[0], q[1]; cz q[1], q[2]; ry(0.5) q[2]; "
        "cz q[2], q[3]; rz(0.7) q[4]; cz q[4], q[5]; h q[6]; cz q[6], q[7];"
    )
    info8 = compute_pure_python_qasm_hashes(sparse_8q, include_windows=False)
    heis8 = compute_level5_heisenberg_fingerprints(info8["num_qubits"], info8["ops"])
    assert heis8["heis_l5_fp"] and heis8["heis_l5_fp"].startswith("heisl5:")

    # Save & reload roundtrip + verify ZERO raw text in serialized index
    out_p = tmp_path / "decontam_test.json"
    dec.save(out_p)
    raw_json = out_p.read_text(encoding="utf-8")
    assert "OPENQASM" not in raw_json
    assert "0.39269908169872414" not in raw_json
    reloaded = DecontaminatorV4.load(out_p)
    assert reloaded.spectral_hashes == dec.spectral_hashes
    assert reloaded.wl_dag_hashes == dec.wl_dag_hashes


# ---------------------------------------------------------------------------
# 4. Domain-First Exclusion Index Tests
# ---------------------------------------------------------------------------

def test_domain_first_exclusion_index(tmp_path: Path) -> None:
    assert len(FLAGSHIP_112_QUANTUM_REPOS) == 112

    idx = DomainExclusionIndex(mode="final_v4")
    idx.l1_arxiv_ids.add("2311.15123")
    idx.l1_dois.add("10.1103/prxquantum.5.010301")

    l1_paper_text = (
        "Neutral atom architectures enable dynamic reconfiguration of optical tweezers "
        "for fault-tolerant transversal logical entangling gates across storage and "
        "entanglement zones with low shuttling heating overhead in two-dimensional grids. "
        "We analyze correlated Rydberg blockade phase errors, transversal CNOT compilation, "
        "and zoned acoustic-optic deflector scheduling for surface code magic-state factories."
    )
    l1_shard = tmp_path / "l1_test.jsonl"
    l1_shard.write_text(
        json.dumps({"text": l1_paper_text, "arxiv_id": "2505.00123", "title": "Dynamic Reconfiguration of Neutral Atoms"}) + "\n",
        encoding="utf-8",
    )
    idx.ingest_shard(l1_shard, layer="L1")

    # 1. Flagship L2 repo excluded from L0
    hit, r = idx.check_l0_doc("def foo(): return 1", repo_name="Qiskit/qiskit")
    assert hit and "l2_repo_name" in r

    # 2. Quantum import excluded from L0 code bucket
    hit, r = idx.check_l0_doc("from pennylane import numpy as pnp\nimport pennylane as qml\n", bucket="code")
    assert hit and "quantum_code_import" in r

    # 3. Curated L1-B/D quantum URL domain excluded from L0 web/math bucket
    hit, r = idx.check_l0_doc("Some tutorial", url="https://docs.quantum.ibm.com/guides/transpile")
    assert hit and "quantum_domain_url" in r

    # 4. L1 arXiv ID & peS2o quant-ph excluded from L0
    hit, r = idx.check_l0_doc("paper text", arxiv_id="2505.00123v2")
    assert hit and "l1_arxiv_id" in r
    hit, r = idx.check_l0_doc("paper text", categories="quant-ph cs.ET", bucket="pes2o")
    assert hit and "quant_ph_category" in r

    # 5. MinHash LSH near-duplicate catch on slightly edited L1 paper text
    near_dup = l1_paper_text.replace("two-dimensional grids", "2D optical lattices")
    hit, r = idx.check_l0_doc(near_dup)
    assert hit and ("minhash_lsh" in r or "exact_sha256" in r)

    # 6. Clean general L0 code & math docs MUST PASS (0 false positive!)
    clean_code = "import numpy as np\ndef solve_tridiagonal(a, b, c, d):\n    return np.linalg.solve(np.diag(b), d)\n"
    assert not idx.check_l0_doc(clean_code, repo_name="scipy/scipy", bucket="code")[0]
    clean_math = "Let M be a compact smooth Riemannian manifold and consider the Laplace-Beltrami operator spectrum."
    assert not idx.check_l0_doc(clean_math, url="https://math.mit.edu/notes/riemannian.html", bucket="finemath")[0]

    # Save & reload roundtrip
    out_p = tmp_path / "domain_idx.json"
    idx.save(out_p)
    reloaded = DomainExclusionIndex.load(out_p)
    assert "2505.00123" in reloaded.l1_arxiv_ids
    assert len(compute_minhash_bands(l1_paper_text)) == 16


# ---------------------------------------------------------------------------
# 5. Exact Mixer, Hard Epoch Ceilings & Lossless FIM-15% Float Preservation Tests
# ---------------------------------------------------------------------------

def test_v4_mixer_epoch_ceilings_and_fim_float17_preservation() -> None:
    # Abundant pool: 15B horizon should be 100% met with all ceilings passed
    abundant_shards = [
        {"shard_name": "l0.zst", "shard_path": "/l0.zst", "layer": "L0", "subtier": "L0_General", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 4_500_000_000},
        {"shard_name": "l1_comp.zst", "shard_path": "/l1c.zst", "layer": "L1", "subtier": "L1_QCompilation", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 1_000_000_000},
        {"shard_name": "l1_qcomp.zst", "shard_path": "/l1q.zst", "layer": "L1", "subtier": "L1_QComputing", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 2_000_000_000},
        {"shard_name": "l2_flag.zst", "shard_path": "/l2f.zst", "layer": "L2", "subtier": "L2_Flagship_Modern", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 700_000_000},
        {"shard_name": "l2_comm.zst", "shard_path": "/l2c.zst", "layer": "L2", "subtier": "L2_Community", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 600_000_000},
        {"shard_name": "l3.zst", "shard_path": "/l3.zst", "layer": "L3", "subtier": "L3_Parallel", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 1_800_000_000},
        {"shard_name": "l4.zst", "shard_path": "/l4.zst", "layer": "L4", "subtier": "L4_Algebra", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 2_200_000_000},
    ]
    r_def = build_v4_mix_recipe(
        "tier_m_15b_default",
        abundant_shards,
        layer_ratios=STAGE1_RECIPES["default"]["ratios"],
        horizon_tokens=15_000_000_000,
    )
    assert r_def["horizon_fully_met"] is True
    assert r_def["epoch_ceilings_all_passed"] is True
    assert r_def["verified_domain_whitelist"] is True
    assert r_def["float17_truncation_allowed"] is False
    for lyr, cap in HARD_EPOCH_CEILINGS.items():
        assert r_def["max_epoch_by_layer"][lyr] <= cap + 1e-6

    # Scarce L0 / L2 pool: MUST enforce hard ceilings (L0 <= 1.0, L2 <= 3.5, L3/L4 <= 1.8) and report exact shortfall
    scarce_shards = [
        {"shard_name": "l0.zst", "shard_path": "/l0.zst", "layer": "L0", "subtier": "L0_General", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 500_000_000},
        {"shard_name": "l1.zst", "shard_path": "/l1.zst", "layer": "L1", "subtier": "L1_QCompilation", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 300_000_000},
        {"shard_name": "l2.zst", "shard_path": "/l2.zst", "layer": "L2", "subtier": "L2_Flagship_Modern", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 100_000_000},
        {"shard_name": "l3.zst", "shard_path": "/l3.zst", "layer": "L3", "subtier": "L3_Parallel", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 200_000_000},
        {"shard_name": "l4.zst", "shard_path": "/l4.zst", "layer": "L4", "subtier": "L4_Algebra", "license_tier": "tier1_permissive", "exact_qwen3_tokens": 250_000_000},
    ]
    r_sc = build_v4_mix_recipe(
        "tier_s_3b_fim15",
        scarce_shards,
        layer_ratios=STAGE1_RECIPES["fim15"]["ratios"],
        horizon_tokens=3_000_000_000,
        fim_rate=0.15,
        fim_layers=["L2", "L3", "L4"],
        tokenizer_fim_verified=True,
    )
    assert r_sc["epoch_ceilings_all_passed"] is True
    assert r_sc["max_epoch_by_layer"]["L0"] <= 1.0
    assert r_sc["max_epoch_by_layer"]["L2"] <= 3.0  # L2_Flagship_Modern cap 3.0 <= hard 3.5
    assert r_sc["max_epoch_by_layer"]["L3"] <= 1.8
    assert r_sc["max_epoch_by_layer"]["L4"] <= 1.8
    assert r_sc["by_layer"]["L0"]["shortfall_tokens"] == 250_000_000
    assert r_sc["by_layer"]["L0"]["fim_enabled"] is False
    assert r_sc["by_layer"]["L2"]["fim_enabled"] is True
    assert r_sc["by_layer"]["L3"]["fim_enabled"] is True
    assert r_sc["by_layer"]["L4"]["fim_enabled"] is True

    # FIM transform must preserve 17-digit floats verbatim across BOTH PSM and SPM modes!
    rng = random.Random(2026)
    modes_seen: set[str] = set()
    for _ in range(30):
        out_txt, mode = apply_qwen3_fim_transform(SAMPLE_5Q_CIRCUIT, rng=rng, spm_prob=0.5)
        assert mode in ("psm", "spm")
        modes_seen.add(mode)
        assert QWEN3_FIM_PREFIX in out_txt and QWEN3_FIM_SUFFIX in out_txt and QWEN3_FIM_MIDDLE in out_txt
        assert "0.39269908169872414" in out_txt
        assert "1.2345678901234567" in out_txt
        assert verify_float_preservation(SAMPLE_5Q_CIRCUIT, out_txt)
    assert modes_seen == {"psm", "spm"}


def test_v4_mixer_subtier_and_license_inference() -> None:
    # Regression checks for #839 verifier audit findings
    assert infer_layer_and_subtier(Path("/data/L1_literature/l1a_quantum_t1.jsonl.zst")) == (
        "L1", "L1_Quantum", "tier1_permissive",
    )
    assert infer_layer_and_subtier(Path("/data/L1_literature/l1a_quantum_t2.jsonl.zst")) == (
        "L1", "L1_Quantum", "tier2_research_sa",
    )
    assert infer_layer_and_subtier(
        Path("/data/L1_literature/custom_shard.jsonl.zst"),
        {"tier_tag": "Tier-L1-Quantum"},
    ) == ("L1", "L1_Quantum", "tier1_permissive")
    assert infer_layer_and_subtier(
        Path("/data/L1_literature/custom_shard.jsonl.zst"),
        {"meta": {"tier_tag": "Tier-L1-QCompilation"}},
    ) == ("L1", "L1_QCompilation", "tier1_permissive")
    assert infer_layer_and_subtier(Path("/data/L2_code/l2a_flagship_112_t2.jsonl.zst")) == (
        "L2", "L2_Flagship_Modern", "tier2_research_sa",
    )
    assert infer_layer_and_subtier(Path("/data/L1_theses/l1c_oa_theses_t1.jsonl.zst")) == (
        "L1", "L1_Thesis", "tier1_permissive",
    )
    # Multi-tier thesis/textbook shards must keep L1_Thesis/L1_Textbook even if 1st chapter has Tier-L1-Quantum tag
    assert infer_layer_and_subtier(
        Path("/data/L1_literature/l1c_oa_theses_t1.jsonl.zst"),
        {"tier_tag": "Tier-L1-Quantum"},
    ) == ("L1", "L1_Thesis", "tier1_permissive")
    assert infer_layer_and_subtier(
        Path("/data/L1_literature/l1b_pdf_lectures_t2.jsonl.zst"),
        {"tier_tag": "Tier-L1-Quantum"},
    ) == ("L1", "L1_Textbook", "tier2_research_sa")
    # Must NOT false-match raw substring `"sa"` in `sample` / `usage`!
    assert infer_layer_and_subtier(Path("/data/L2_code/l2_sample_usage_t1.jsonl.zst")) == (
        "L2", "L2_Flagship_Modern", "tier1_permissive",
    )
    # L0 4-bucket subtier recognition
    assert infer_layer_and_subtier(Path("/data/L0_replay/l0_code_t1.jsonl.zst")) == ("L0", "L0_Code", "tier1_permissive")
    assert infer_layer_and_subtier(Path("/data/L0_replay/l0_math_t1.jsonl.zst")) == ("L0", "L0_Math", "tier1_permissive")
    assert infer_layer_and_subtier(Path("/data/L0_replay/l0_stem_en_t1.jsonl.zst")) == ("L0", "L0_Stem_EN", "tier1_permissive")
    assert infer_layer_and_subtier(Path("/data/L0_replay/l0_stem_zh_t1.jsonl.zst")) == ("L0", "L0_Stem_ZH", "tier1_permissive")
