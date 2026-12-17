# `long_stress_50` — Long-Circuit Iterative-Window Stress Benchmark (Row 4)

## 1. Benchmark Overview

- **Version**: `long_stress_50` (`long_stress_50_eval.jsonl`)
- **Total Locked Circuits**: **50** (`16` verbatim reused V2 `200–393g` circuits + `34` net-new `400–800g` strictly reducible circuits; 100% reducible: 50/50)
- **Scale Bounds**: `n_qubits` ∈ `[10, 16]` (spec `[10, 16]`), `n_gates` ∈ `[206, 770]` (spec `[200, 800]`)
  - Reused V2 slice (`reused_from_v2: true`, N=16): `n_qubits` ∈ `[10, 16]`, `n_gates` ∈ `[206, 379]`
  - Net-new stress slice (`reused_from_v2: false`, N=34): `n_qubits` ∈ `[10, 16]`, `n_gates` ∈ `[428, 770]`
- **Aggregate Profile**: mean qubits `12.92`, mean gates `502.6`, mean T-gates `154.0`, mean 2Q-gates `226.3`, mean J `2947.9`
- **Post-Build Zero-Leakage Re-Verification (34 Net-New)**: `canonical_hash` overlaps = **0**, `relabel_hash` overlaps = **0**, internal duplicates (all 50) = **0**
- **Net-New Classical Equivalence Verification Methods** (170 compiler runs): `exact_unitary`: 25, `mqt_qcec`: 145

## 2. Composition by Slice & Tier

| Slice | Tier | Count | Qubits (min–max) | Gates (min–max) | Mean J_in | Mean Best Classical J |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Reused V2 (`200–393g`) | `feynman` | 5 | 11–15 | 210–379 | 1824.4 | 1371.6 |
| Reused V2 (`200–393g`) | `luwu_hamiltonian` | 3 | 10–16 | 214–292 | 1167.3 | 853.3 |
| Reused V2 (`200–393g`) | `qasmbench_medium` | 3 | 11–15 | 309–340 | 2382.3 | 1269.7 |
| Reused V2 (`200–393g`) | `qasmbench_small` | 2 | 10–10 | 206–340 | 1482.0 | 764.5 |
| Reused V2 (`200–393g`) | `revlib` | 2 | 12–15 | 308–322 | 2272.0 | 1871.5 |
| Reused V2 (`200–393g`) | `voqc_nam` | 1 | 10–10 | 260–260 | 900.0 | 800.0 |
| Net-New (`400–800g`) | `luwu_arithmetic` | 2 | 14–16 | 490–640 | 4664.0 | 2526.0 |
| Net-New (`400–800g`) | `luwu_pauli_trotter` | 7 | 10–16 | 428–744 | 2688.6 | 1972.3 |
| Net-New (`400–800g`) | `structured_adder_chain` | 5 | 10–16 | 430–756 | 4123.4 | 2955.4 |
| Net-New (`400–800g`) | `structured_grover_oracle` | 4 | 10–14 | 526–763 | 3804.2 | 2982.8 |
| Net-New (`400–800g`) | `structured_phase_poly` | 4 | 12–16 | 429–770 | 2926.8 | 2688.5 |
| Net-New (`400–800g`) | `structured_qft_discrete` | 4 | 10–14 | 438–766 | 3555.8 | 2038.2 |
| Net-New (`400–800g`) | `structured_toffoli_cascade` | 4 | 12–16 | 517–770 | 4530.5 | 3697.5 |
| Net-New (`400–800g`) | `structured_trotter_spin` | 4 | 10–14 | 432–767 | 2796.0 | 1921.0 |

## 3. Zero-Leakage Exclusion Index (Checked for all 34 Net-New Circuits)

- **Total Unique Excluded `canonical_hash`**: `124,489`
- **Total Unique Excluded `relabel_hash`**: `121,771`
- **Candidate Leak Rejections**: `2` (hits: `{'ai4s_v2_3_f1_circuits_alg': 2, 'ai4s_v2_3_stage5_rlvr': 1}`)

| Exclusion Source | Files | Records Scanned | Circuits Hashed | Unique `canonical_hash` | Unique `relabel_hash` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_eval_sczc457` | 2 | 206 | 206 | 206 | 206 |
| `v2_external_eval` | 2 | 121 | 121 | 121 | 121 |
| `ai4s_v2_3_f1_circuits_alg` | 1 | 2,040 | 743 | 663 | 645 |
| `ai4s_v2_3_f1_routing_qml` | 1 | 648 | 100 | 100 | 100 |
| `ai4s_v2_3_long_context_circuits` | 1 | 331 | 0 | 0 | 0 |
| `ai4s_v2_3_stage4_sft` | 4 | 85,881 | 67,932 | 44,904 | 44,575 |
| `ai4s_v2_3_stage5_rlvr` | 5 | 61,156 | 61,156 | 30,578 | 30,578 |
| `ai4s_v2_3_synth_track1` | 1 | 15,000 | 2,524 | 2,327 | 2,296 |
| `ai4s_v2_3_synth_track2` | 1 | 22,500 | 4,425 | 8,503 | 7,859 |
| `ai4s_v2_3_synth_track3` | 1 | 12,000 | 10,539 | 20,337 | 20,336 |
| `ai4s_v2_3_synth_track4` | 1 | 12,000 | 11,981 | 27,872 | 27,868 |
| `qco_lab_stage4_clean_qco_cot` | 1 | 18,156 | 18,156 | 35,618 | 34,145 |
| `qco_lab_rlvr_prompts` | 1 | 15,000 | 15,000 | 15,000 | 15,000 |
| `irreducible_100_eval` | 1 | 100 | 100 | 100 | 100 |

## 4. Classical Compiler Baselines (5 Verified Compilers, 口径 A)

### Overall `long_stress_50` Benchmark

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 50 | 100.0% | 100.0% | 86.0% | 86.0% | 86.0% | — | +1.34% | +0.37% | +1.15% | 0.0% | 0.0% |
| `pyzx_full` | 50 | 100.0% | 100.0% | 42.0% | 42.0% | 42.0% | — | -3.89% | +26.07% | -63.11% | 0.0% | 42.0% |
| `pyzx_teleport` | 50 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +10.50% | +12.11% | +2.51% | 0.0% | 96.0% |
| `local_peephole` | 50 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +9.05% | +11.75% | +1.15% | 2.0% | 64.0% |
| `luwu` | 50 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +26.98% | +25.81% | +22.44% | 84.0% | 98.0% |

### Suite D (Official Nam / Feynman & RevLib)

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +4.45% | +0.00% | +5.28% | 0.0% | 0.0% |
| `pyzx_full` | 8 | 100.0% | 100.0% | 25.0% | 25.0% | 25.0% | — | -21.45% | +26.41% | -136.45% | 0.0% | 25.0% |
| `pyzx_teleport` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +14.19% | +13.34% | +6.64% | 0.0% | 100.0% |
| `local_peephole` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +12.65% | +12.04% | +5.28% | 0.0% | 100.0% |
| `luwu` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +20.79% | +26.41% | +15.45% | 62.5% | 100.0% |

### Suite E (QASMBench Real Quantum Algorithms)

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 5 | 100.0% | 100.0% | 80.0% | 80.0% | 80.0% | — | +2.87% | +1.22% | +1.67% | 0.0% | 0.0% |
| `pyzx_full` | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +26.05% | +54.62% | -51.14% | 0.0% | 100.0% |
| `pyzx_teleport` | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +19.67% | +23.93% | +2.90% | 0.0% | 100.0% |
| `local_peephole` | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +19.23% | +23.93% | +1.67% | 20.0% | 100.0% |
| `luwu` | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +46.30% | +54.62% | +35.70% | 100.0% | 100.0% |

### Suite F (LuWu Physics, QEC & Hamiltonian)

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +0.22% | +0.00% | +0.00% | 0.0% | 0.0% |
| `pyzx_full` | 3 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | — | -19.75% | +0.00% | -38.31% | 0.0% | 0.0% |
| `pyzx_teleport` | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +2.48% | +0.00% | +0.24% | 0.0% | 100.0% |
| `local_peephole` | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +0.22% | +0.00% | +0.00% | 0.0% | 0.0% |
| `luwu` | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +26.91% | +0.00% | +49.13% | 100.0% | 100.0% |

## 5. Complete Circuit Manifest (N=50)

| ID | Reused V2 | Tier | Qubits | Gates | T | 2Q | J_in | Best Classical J | Best Solver | Equiv Methods | Origin |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `suite_d_feynman_mod_red_21` | `yes` | `feynman` | 11 | 346 | 119 | 105 | 1956 | 1317 | `luwu` | `v2_verified` | `meamy/feynman/benchmarks/qasm/mod_red_21.qasm` |
| `suite_d_feynman_gf2_4_mult` | `yes` | `feynman` | 12 | 289 | 112 | 99 | 1805 | 1333 | `luwu` | `v2_verified` | `meamy/feynman/benchmarks/qasm/gf2^4_mult.qasm` |
| `suite_d_feynman_rc_adder_6` | `yes` | `feynman` | 14 | 244 | 77 | 93 | 1386 | 953 | `luwu` | `v2_verified` | `meamy/feynman/benchmarks/qasm/rc_adder_6.qasm` |
| `suite_d_feynman_csla_mux_3` | `yes` | `feynman` | 15 | 210 | 70 | 80 | 1230 | 1075 | `pyzx_teleport` | `v2_verified` | `meamy/feynman/benchmarks/qasm/csla_mux_3.qasm` |
| `suite_d_feynman_gf2_5_mult` | `yes` | `feynman` | 15 | 379 | 175 | 154 | 2745 | 2180 | `luwu` | `v2_verified` | `inQWIRE/VOQC-benchmarks/staq-benchmarks/gf2^5_mult.qasm` |
| `suite_d_revlib_sym9_146` | `yes` | `revlib` | 12 | 308 | 140 | 128 | 2220 | 1844 | `pyzx_teleport` | `v2_verified` | `RevLib/Real2QASM/source/sym9_146.real` |
| `suite_d_revlib_rd84_142` | `yes` | `revlib` | 15 | 322 | 147 | 133 | 2324 | 1899 | `luwu` | `v2_verified` | `RevLib/Real2QASM/source/rd84_142.real` |
| `suite_d_voqc_nam_pf1_10` | `yes` | `voqc_nam` | 10 | 260 | 40 | 60 | 900 | 800 | `pyzx_teleport` | `v2_verified` | `inQWIRE/VOQC-benchmarks/Nam-benchmarks/PF/pf1_10.qasm` |
| `suite_e_qasmbench_medium_sat_n11_prefix340` | `yes` | `qasmbench_medium` | 11 | 340 | 149 | 128 | 2342 | 1315 | `luwu` | `v2_verified` | `pnnl/QASMBench/medium/sat_n11/sat_n11.qasm#prefix340` |
| `suite_e_qasmbench_medium_multiplier_n15_prefix340` | `yes` | `qasmbench_medium` | 14 | 340 | 149 | 144 | 2406 | 1168 | `luwu` | `v2_verified` | `pnnl/QASMBench/medium/multiplier_n15/multiplier_n15.qasm#prefix340` |
| `suite_e_qasmbench_medium_qf21_n15` | `yes` | `qasmbench_medium` | 15 | 309 | 163 | 115 | 2399 | 1326 | `luwu` | `v2_verified` | `pnnl/QASMBench/medium/qf21_n15/qf21_n15.qasm` |
| `suite_e_qasmbench_small_adder_n10_transpiled` | `yes` | `qasmbench_small` | 10 | 206 | 56 | 65 | 1026 | 646 | `luwu` | `v2_verified` | `pnnl/QASMBench/small/adder_n10/adder_n10_transpiled.qasm` |
| `suite_e_qasmbench_small_ising_n10_prefix340` | `yes` | `qasmbench_small` | 10 | 340 | 131 | 72 | 1938 | 883 | `luwu` | `v2_verified` | `pnnl/QASMBench/small/ising_n10/ising_n10.qasm#prefix340` |
| `suite_f_luwu_hamiltonian_pauli_trotter_10q_s2` | `yes` | `luwu_hamiltonian` | 10 | 292 | 52 | 136 | 1356 | 994 | `luwu` | `v2_verified` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(10,steps=2)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_14q_s1` | `yes` | `luwu_hamiltonian` | 14 | 214 | 38 | 100 | 994 | 726 | `luwu` | `v2_verified` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(14,steps=1)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_16q_s1` | `yes` | `luwu_hamiltonian` | 16 | 248 | 44 | 116 | 1152 | 840 | `luwu` | `v2_verified` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(16,steps=1)` |
| `long_luwu_arithmetic_approx_qft_14q_d14` | `no` | `luwu_arithmetic` | 14 | 490 | 273 | 203 | 4032 | 2202 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_approx_qft(14,max_dist=14)` |
| `long_luwu_arithmetic_approx_qft_16q_d16` | `no` | `luwu_arithmetic` | 16 | 640 | 360 | 264 | 5296 | 2850 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_approx_qft(16,max_dist=16)` |
| `long_luwu_pauli_trotter_pauli_trotter_10q_s3` | `no` | `luwu_pauli_trotter` | 10 | 438 | 78 | 204 | 2034 | 1500 | `luwu` | `exact_unitary` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(10,steps=3)` |
| `long_luwu_pauli_trotter_pauli_trotter_11q_s3` | `no` | `luwu_pauli_trotter` | 11 | 489 | 87 | 228 | 2271 | 1671 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(11,steps=3)` |
| `long_luwu_pauli_trotter_pauli_trotter_12q_s3` | `no` | `luwu_pauli_trotter` | 12 | 540 | 96 | 252 | 2508 | 1842 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(12,steps=3)` |
| `long_luwu_pauli_trotter_pauli_trotter_12q_s4` | `no` | `luwu_pauli_trotter` | 12 | 720 | 128 | 336 | 3344 | 2456 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(12,steps=4)` |
| `long_luwu_pauli_trotter_pauli_trotter_14q_s2` | `no` | `luwu_pauli_trotter` | 14 | 428 | 76 | 200 | 1988 | 1456 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(14,steps=2)` |
| `long_luwu_pauli_trotter_pauli_trotter_15q_s3` | `no` | `luwu_pauli_trotter` | 15 | 693 | 123 | 324 | 3219 | 2355 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(15,steps=3)` |
| `long_luwu_pauli_trotter_pauli_trotter_16q_s3` | `no` | `luwu_pauli_trotter` | 16 | 744 | 132 | 348 | 3456 | 2526 | `luwu` | `mqt_qcec` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(16,steps=3)` |
| `long_structured_adder_chain_adder_chain_10q_s960014` | `no` | `structured_adder_chain` | 10 | 756 | 301 | 369 | 5242 | 3696 | `luwu` | `exact_unitary` | `qco/build_irred_and_long_bench.py::structured_adder_chain(nq=10,target_g=770,seed=960014)` |
| `long_structured_adder_chain_adder_chain_12q_s960016` | `no` | `structured_adder_chain` | 12 | 676 | 266 | 334 | 4672 | 3268 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_adder_chain(nq=12,target_g=710,seed=960016)` |
| `long_structured_adder_chain_adder_chain_13q_s960017` | `no` | `structured_adder_chain` | 13 | 430 | 168 | 214 | 2966 | 2213 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_adder_chain(nq=13,target_g=440,seed=960017)` |
| `long_structured_adder_chain_adder_chain_14q_s960018` | `no` | `structured_adder_chain` | 14 | 607 | 238 | 301 | 4191 | 3076 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_adder_chain(nq=14,target_g=610,seed=960018)` |
| `long_structured_adder_chain_adder_chain_16q_s960020` | `no` | `structured_adder_chain` | 16 | 512 | 203 | 251 | 3546 | 2524 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_adder_chain(nq=16,target_g=520,seed=960020)` |
| `long_structured_grover_oracle_grover_oracle_10q_s960028` | `no` | `structured_grover_oracle` | 10 | 689 | 252 | 225 | 4109 | 3212 | `luwu` | `exact_unitary` | `qco/build_irred_and_long_bench.py::structured_grover_oracle(nq=10,target_g=710,seed=960028)` |
| `long_structured_grover_oracle_grover_oracle_12q_s960030` | `no` | `structured_grover_oracle` | 12 | 601 | 217 | 194 | 3547 | 2809 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_grover_oracle(nq=12,target_g=610,seed=960030)` |
| `long_structured_grover_oracle_grover_oracle_13q_s960031` | `no` | `structured_grover_oracle` | 13 | 763 | 273 | 244 | 4469 | 3488 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_grover_oracle(nq=13,target_g=770,seed=960031)` |
| `long_structured_grover_oracle_grover_oracle_14q_s960032` | `no` | `structured_grover_oracle` | 14 | 526 | 189 | 169 | 3092 | 2422 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_grover_oracle(nq=14,target_g=520,seed=960032)` |
| `long_structured_phase_poly_phase_poly_12q_s960009` | `no` | `structured_phase_poly` | 12 | 509 | 48 | 376 | 2493 | 2075 | `pyzx_full` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_phase_poly(nq=12,target_g=520,seed=960009)` |
| `long_structured_phase_poly_phase_poly_13q_s960010` | `no` | `structured_phase_poly` | 13 | 705 | 66 | 512 | 3413 | 2894 | `pyzx_full` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_phase_poly(nq=13,target_g=710,seed=960010)` |
| `long_structured_phase_poly_phase_poly_14q_s960011` | `no` | `structured_phase_poly` | 14 | 429 | 41 | 302 | 2047 | 2043 | `qiskit_o3` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_phase_poly(nq=14,target_g=440,seed=960011)` |
| `long_structured_phase_poly_phase_poly_16q_s960013` | `no` | `structured_phase_poly` | 16 | 770 | 68 | 576 | 3754 | 3742 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_phase_poly(nq=16,target_g=770,seed=960013)` |
| `long_structured_qft_discrete_qft_discrete_10q_s960021` | `no` | `structured_qft_discrete` | 10 | 518 | 168 | 190 | 2958 | 1515 | `pyzx_full` | `exact_unitary` | `qco/build_irred_and_long_bench.py::structured_qft_discrete(nq=10,target_g=520,seed=960021)` |
| `long_structured_qft_discrete_qft_discrete_12q_s960023` | `no` | `structured_qft_discrete` | 12 | 438 | 168 | 164 | 2774 | 1639 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_qft_discrete(nq=12,target_g=440,seed=960023)` |
| `long_structured_qft_discrete_qft_discrete_13q_s960024` | `no` | `structured_qft_discrete` | 13 | 607 | 222 | 226 | 3731 | 2128 | `pyzx_full` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_qft_discrete(nq=13,target_g=610,seed=960024)` |
| `long_structured_qft_discrete_qft_discrete_14q_s960025` | `no` | `structured_qft_discrete` | 14 | 766 | 285 | 286 | 4760 | 2871 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_qft_discrete(nq=14,target_g=770,seed=960025)` |
| `long_structured_toffoli_cascade_toffoli_cascade_12q_s960002` | `no` | `structured_toffoli_cascade` | 12 | 770 | 322 | 369 | 5466 | 4477 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_toffoli_cascade(nq=12,target_g=770,seed=960002)` |
| `long_structured_toffoli_cascade_toffoli_cascade_13q_s960003` | `no` | `structured_toffoli_cascade` | 13 | 517 | 210 | 243 | 3589 | 3013 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_toffoli_cascade(nq=13,target_g=520,seed=960003)` |
| `long_structured_toffoli_cascade_toffoli_cascade_14q_s960004` | `no` | `structured_toffoli_cascade` | 14 | 695 | 287 | 327 | 4873 | 3818 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_toffoli_cascade(nq=14,target_g=710,seed=960004)` |
| `long_structured_toffoli_cascade_toffoli_cascade_16q_s960006` | `no` | `structured_toffoli_cascade` | 16 | 600 | 245 | 286 | 4194 | 3482 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_toffoli_cascade(nq=16,target_g=610,seed=960006)` |
| `long_structured_trotter_spin_trotter_spin_10q_s960035` | `no` | `structured_trotter_spin` | 10 | 432 | 80 | 192 | 2000 | 1476 | `luwu` | `exact_unitary` | `qco/build_irred_and_long_bench.py::structured_trotter_spin(nq=10,target_g=440,seed=960035)` |
| `long_structured_trotter_spin_trotter_spin_12q_s960037` | `no` | `structured_trotter_spin` | 12 | 767 | 141 | 344 | 3553 | 2053 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_trotter_spin(nq=12,target_g=770,seed=960037)` |
| `long_structured_trotter_spin_trotter_spin_13q_s960038` | `no` | `structured_trotter_spin` | 13 | 512 | 96 | 224 | 2368 | 1748 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_trotter_spin(nq=13,target_g=520,seed=960038)` |
| `long_structured_trotter_spin_trotter_spin_14q_s960039` | `no` | `structured_trotter_spin` | 14 | 705 | 131 | 312 | 3263 | 2407 | `luwu` | `mqt_qcec` | `qco/build_irred_and_long_bench.py::structured_trotter_spin(nq=14,target_g=710,seed=960039)` |
