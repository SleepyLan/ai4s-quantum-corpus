# V2 External Quantum Circuit Optimization Benchmark — Provenance & Zero-Leakage Audit Report

## 1. Benchmark Overview

- **Version**: `v2_external` (`v2_eval.jsonl`)
- **Total Locked Circuits**: **121** (Reducible under 口径 A: **115**, Irreducible: **6**)
- **Scale Bounds**: `n_qubits` ∈ `[4, 16]` (target `[4, 16]`), `n_gates` ∈ `[15, 393]` (target `[15, 400]`)
- **Aggregate Profile**: mean qubits `7.64`, mean gates `146.1`, mean T-gates `39.2`, mean 2Q-gates `48.9`, mean J `733.8`
- **Gate Set & Cost**: Discrete Clifford+T `{h, s, sdg, t, tdg, x, y, z, cx, cz}`, `J = 10*N_T + 5*N_2Q + 1*N_1Q` (100% aligned with V1)
- **Post-Build Zero-Leakage Re-Verification**: `canonical_hash` overlaps = **0**, `relabel_hash` overlaps = **0**, internal duplicates = **0**

## 2. Suite Composition & Scale Breakdown

| Suite | Description | N | Reducible / Irreducible | Qubits (min–max) | Gates (min–max) | Tiers |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Suite D** | Official Nam / Feynman & RevLib Standard Suite | 45 | 43 / 2 | 4–16 | 18–379 | `feynman`: 16, `revlib`: 27, `voqc_nam`: 2 |
| **Suite E** | QASMBench Real Quantum Algorithm Suite (`small` + `medium`) | 38 | 38 / 0 | 4–15 | 25–361 | `qasmbench_medium`: 8, `qasmbench_small`: 30 |
| **Suite F** | Team LuWu Physics, QEC, StatePrep & Hamiltonian Suite | 38 | 34 / 4 | 4–16 | 15–393 | `luwu_arithmetic`: 9, `luwu_hamiltonian`: 14, `luwu_qec`: 7, `luwu_stateprep`: 8 |

## 3. Zero-Leakage Exclusion Index (All Checked Datasets)

- **Total Unique Excluded `canonical_hash`**: `103,814`
- **Total Unique Excluded `relabel_hash`**: `101,559`

| Exclusion Source | Files | Records Scanned | Circuits Hashed | Unique `canonical_hash` | Unique `relabel_hash` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_eval_sczc457` | 2 | 206 | 206 | 206 | 206 |
| `v1_eval_scxm320` | 1 | 206 | 206 | 206 | 206 |
| `ai4s_v2_3_f1_circuits_alg` | 1 | 2,040 | 803 | 709 | 691 |
| `ai4s_v2_3_stage4_sft` | 4 | 85,881 | 71,575 | 58,313 | 57,596 |
| `ai4s_v2_3_stage5_rlvr` | 5 | 61,156 | 61,156 | 30,578 | 30,578 |
| `qco_lab_stage4_clean_qco_cot` | 1 | 18,156 | 18,156 | 35,618 | 34,145 |
| `ai4s_v2_3_extra_cpt_and_synth` | 6 | 76,339 | 647 | 647 | 647 |

## 4. Per-Suite Candidate Funnel & Overlap Rejections

| Suite | Valid In-Bound Candidates | Dropped (Leak Overlap) | Dropped (Internal Dup) | Clean Zero-Leak Pool | Selected | Overlap Breakdown by Source |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Suite D** | 208 | 21 | 69 | 118 | **45** | `ai4s_v2_3_f1_circuits_alg`: 13, `ai4s_v2_3_stage4_sft`: 1, `ai4s_v2_3_stage5_rlvr`: 8, `v1_eval_scxm320`: 8, `v1_eval_sczc457`: 8 |
| **Suite E** | 48 | 9 | 1 | 38 | **38** | `ai4s_v2_3_f1_circuits_alg`: 8, `ai4s_v2_3_stage4_sft`: 5, `ai4s_v2_3_stage5_rlvr`: 5, `qco_lab_stage4_clean_qco_cot`: 2 |
| **Suite F** | 65 | 13 | 0 | 52 | **38** | `ai4s_v2_3_f1_circuits_alg`: 7, `ai4s_v2_3_stage4_sft`: 3, `ai4s_v2_3_stage5_rlvr`: 7, `qco_lab_stage4_clean_qco_cot`: 1, `v1_eval_scxm320`: 6, `v1_eval_sczc457`: 6 |

### Sample Excluded Overlap Records (Proof of Active Anti-Leakage)

- **Suite D** (21 excluded):
  - `fprenorm` (`meamy/feynman/benchmarks/qc/fprenorm.qc`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage5_rlvr`
  - `barenco_tof_3` (`inQWIRE/VOQC-benchmarks/staq-benchmarks/barenco_tof_3.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `mod5_4` (`inQWIRE/VOQC-benchmarks/staq-benchmarks/mod5_4.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `tof_4` (`inQWIRE/VOQC-benchmarks/staq-benchmarks/tof_4.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `barenco_tof_4` (`inQWIRE/VOQC-benchmarks/staq-benchmarks/barenco_tof_4.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `tof_5` (`inQWIRE/VOQC-benchmarks/staq-benchmarks/tof_5.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `barenco_tof_5` (`inQWIRE/VOQC-benchmarks/staq-benchmarks/barenco_tof_5.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `tof_4` (`inQWIRE/VOQC-benchmarks/Nam-benchmarks/Arithmetic_and_Toffoli/tof_4.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `tof_5` (`inQWIRE/VOQC-benchmarks/Nam-benchmarks/Arithmetic_and_Toffoli/tof_5.qasm`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `qe_qft_4` (`inQWIRE/VOQC-benchmarks/QMAP-benchmarks/qe_qft_4.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`
  - `qe_qft_5` (`inQWIRE/VOQC-benchmarks/QMAP-benchmarks/qe_qft_5.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`
  - `4mod5-v1_22` (`inQWIRE/VOQC-benchmarks/QMAP-benchmarks/4mod5-v1_22.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`
- **Suite E** (9 excluded):
  - `adder_n4` (`pnnl/QASMBench/small/adder_n4/adder_n4.qasm`) → matched `ai4s_v2_3_stage4_sft`, `qco_lab_stage4_clean_qco_cot`
  - `qft_n4` (`pnnl/QASMBench/small/qft_n4/qft_n4.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`
  - `vqe_n4` (`pnnl/QASMBench/small/vqe_n4/vqe_n4.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`
  - `adder_n10` (`pnnl/QASMBench/small/adder_n10/adder_n10.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`
  - `seca_n11_transpiled` (`pnnl/QASMBench/medium/seca_n11/seca_n11_transpiled.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`
  - `multiply_n13_transpiled` (`pnnl/QASMBench/medium/multiply_n13/multiply_n13_transpiled.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`
  - `bv_n14_transpiled` (`pnnl/QASMBench/medium/bv_n14/bv_n14_transpiled.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage5_rlvr`
  - `adder_n4_transpiled` (`pnnl/QASMBench/small/adder_n4/adder_n4_transpiled.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`, `qco_lab_stage4_clean_qco_cot`
  - `qft_n4_transpiled` (`pnnl/QASMBench/small/qft_n4/qft_n4_transpiled.qasm`) → matched `ai4s_v2_3_f1_circuits_alg`
- **Suite F** (13 excluded):
  - `cuccaro_adder_1b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(1)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage5_rlvr`, `qco_lab_stage4_clean_qco_cot`
  - `cuccaro_adder_2b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(2)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`
  - `cuccaro_adder_3b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(3)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`
  - `cuccaro_adder_4b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(4)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage4_sft`, `ai4s_v2_3_stage5_rlvr`
  - `cuccaro_adder_5b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(5)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage5_rlvr`
  - `cuccaro_adder_6b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(6)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage5_rlvr`
  - `cuccaro_adder_7b` (`LuWu_github/benchmarks/scaling_generators.py::build_cuccaro_adder(7)`) → matched `ai4s_v2_3_f1_circuits_alg`, `ai4s_v2_3_stage5_rlvr`
  - `luwu_tof_3` (`LuWu_github/benchmarks/scaling_generators.py::build_tof_n(3)`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `luwu_barenco_tof_3` (`LuWu_github/benchmarks/scaling_generators.py::build_barenco_tof(3)`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `luwu_tof_4` (`LuWu_github/benchmarks/scaling_generators.py::build_tof_n(4)`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `luwu_barenco_tof_4` (`LuWu_github/benchmarks/scaling_generators.py::build_barenco_tof(4)`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`
  - `luwu_tof_5` (`LuWu_github/benchmarks/scaling_generators.py::build_tof_n(5)`) → matched `v1_eval_scxm320`, `v1_eval_sczc457`

### Raw Parsing / Out-of-Bounds Filter Summary

- **Suite D**: `revlib:parse_failed`=193, `feynman:parse_failed`=28, `voqc_nam:file_too_large`=18, `feynman:file_too_large`=11, `feynman:n_qubits=24_out_of_range`=8, `feynman:n_qubits=30_out_of_range`=6, `feynman:n_qubits=17_out_of_range`=5, `voqc_nam:n_qubits=30_out_of_range`=5, `feynman:n_qubits=19_out_of_range`=4, `revlib:n_gates=7_out_of_range`=4
- **Suite E**: `qasmbench_small:n_qubits=3_out_of_range`=14, `qasmbench_small:n_qubits=2_out_of_range`=12, `qasmbench_small:parse_or_classical_if`=6, `qasmbench_medium:n_qubits=18_out_of_range`=6, `qasmbench_medium:n_qubits=25_out_of_range`=4, `qasmbench_small:no_2q_gates`=3, `qasmbench_small:out_of_bounds_q4_g4`=2, `qasmbench_medium:n_qubits=19_out_of_range`=2, `qasmbench_medium:n_qubits=22_out_of_range`=2, `qasmbench_medium:parse_or_classical_if`=2
- **Suite F**: `luwu_arithmetic:non_unitary_or_width`=6, `luwu_stateprep:n_gates=624_out_of_range`=2, `luwu_qec:n_gates=8_out_of_range`=2, `luwu_hamiltonian:non_unitary_or_width`=2, `luwu_stateprep:n_gates=620_out_of_range`=1, `luwu_stateprep:n_gates=2543_out_of_range`=1, `luwu_qec:n_gates=14_out_of_range`=1, `luwu_stateprep:non_unitary_or_width`=1, `luwu_hamiltonian:quantized_lcu_collapse_J0`=1, `luwu_hamiltonian:n_gates=2112_out_of_range`=1

## 5. Classical Compiler Baselines (5 Verified Compilers, 口径 A)

### Overall V2 External Benchmark

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 121 | 100.0% | 100.0% | 64.5% | 69.4% | 67.8% | 100.0% | +5.00% | +0.44% | +2.44% | 0.0% | 0.0% |
| `pyzx_full` | 121 | 100.0% | 100.0% | 64.5% | 66.9% | 67.8% | 50.0% | +15.88% | +31.91% | -34.20% | 0.0% | 59.5% |
| `pyzx_teleport` | 121 | 100.0% | 100.0% | 86.8% | 91.7% | 91.3% | 100.0% | +15.85% | +10.30% | +7.93% | 0.0% | 82.6% |
| `local_peephole` | 121 | 100.0% | 100.0% | 79.3% | 84.3% | 83.5% | 100.0% | +11.03% | +9.35% | +2.44% | 1.7% | 61.2% |
| `luwu` | 121 | 100.0% | 100.0% | 91.7% | 95.0% | 96.5% | 66.7% | +34.22% | +31.91% | +30.60% | 66.9% | 90.1% |

### Suite D (Official Nam / Feynman & RevLib)

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 45 | 100.0% | 100.0% | 75.6% | 80.0% | 79.1% | 100.0% | +2.29% | +0.00% | +2.37% | 0.0% | 0.0% |
| `pyzx_full` | 45 | 100.0% | 100.0% | 57.8% | 57.8% | 60.5% | 0.0% | +4.30% | +33.90% | -63.19% | 0.0% | 55.6% |
| `pyzx_teleport` | 45 | 100.0% | 100.0% | 91.1% | 95.6% | 95.3% | 100.0% | +9.67% | +10.40% | +4.01% | 0.0% | 84.4% |
| `local_peephole` | 45 | 100.0% | 100.0% | 84.4% | 88.9% | 88.4% | 100.0% | +9.00% | +10.08% | +2.37% | 0.0% | 77.8% |
| `luwu` | 45 | 100.0% | 100.0% | 88.9% | 88.9% | 93.0% | 0.0% | +26.39% | +33.90% | +19.97% | 77.8% | 88.9% |

### Suite E (QASMBench Real Quantum Algorithms)

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 38 | 100.0% | 100.0% | 76.3% | 76.3% | 76.3% | — | +10.18% | +1.45% | +1.58% | 0.0% | 0.0% |
| `pyzx_full` | 38 | 100.0% | 100.0% | 86.8% | 86.8% | 86.8% | — | +39.19% | +41.10% | -8.36% | 0.0% | 81.6% |
| `pyzx_teleport` | 38 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +30.10% | +16.56% | +13.93% | 0.0% | 100.0% |
| `local_peephole` | 38 | 100.0% | 100.0% | 97.4% | 97.4% | 97.4% | — | +19.49% | +14.29% | +1.58% | 5.3% | 73.7% |
| `luwu` | 38 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | — | +50.37% | +41.10% | +42.93% | 65.8% | 100.0% |

### Suite F (LuWu Physics, QEC & Hamiltonian)

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 38 | 100.0% | 100.0% | 39.5% | 50.0% | 44.1% | 100.0% | +3.05% | +0.00% | +3.39% | 0.0% | 0.0% |
| `pyzx_full` | 38 | 100.0% | 100.0% | 50.0% | 57.9% | 55.9% | 75.0% | +6.29% | +18.68% | -25.71% | 0.0% | 42.1% |
| `pyzx_teleport` | 38 | 100.0% | 100.0% | 68.4% | 79.0% | 76.5% | 100.0% | +8.91% | +3.23% | +6.57% | 0.0% | 63.2% |
| `local_peephole` | 38 | 100.0% | 100.0% | 55.3% | 65.8% | 61.8% | 100.0% | +4.98% | +2.77% | +3.39% | 0.0% | 28.9% |
| `luwu` | 38 | 100.0% | 100.0% | 86.8% | 97.4% | 97.1% | 100.0% | +27.34% | +18.68% | +30.87% | 55.3% | 81.6% |

## 6. Complete Circuit Manifest

| ID | Suite | Tier | Algorithm | Qubits | Gates | T | 2Q | J_in | Best Classical J | Best Solver | Origin |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `suite_d_feynman_tof_3` | D | `feynman` | `tof_3` | 5 | 57 | 21 | 18 | 339 | 256 | `luwu` | `meamy/feynman/benchmarks/qasm/tof_3.qasm` |
| `suite_d_feynman_barenco_tof_3` | D | `feynman` | `barenco_tof_3` | 5 | 76 | 28 | 24 | 452 | 299 | `luwu` | `meamy/feynman/benchmarks/qasm/barenco_tof_3.qasm` |
| `suite_d_feynman_mod5_4` | D | `feynman` | `mod5_4` | 5 | 79 | 28 | 28 | 471 | 204 | `pyzx_full` | `meamy/feynman/benchmarks/qasm/mod5_4.qasm` |
| `suite_d_feynman_qft_4` | D | `feynman` | `qft_4` | 5 | 179 | 69 | 46 | 1053 | 1025 | `pyzx_teleport` | `meamy/feynman/benchmarks/qc/qft_4.qc` |
| `suite_d_feynman_tof_4` | D | `feynman` | `tof_4` | 7 | 95 | 35 | 30 | 565 | 389 | `luwu` | `meamy/feynman/benchmarks/qasm/tof_4.qasm` |
| `suite_d_feynman_barenco_tof_4` | D | `feynman` | `barenco_tof_4` | 7 | 146 | 56 | 48 | 898 | 555 | `luwu` | `meamy/feynman/benchmarks/qasm/barenco_tof_4.qasm` |
| `suite_d_feynman_hwb6` | D | `feynman` | `hwb6` | 7 | 319 | 105 | 116 | 1833 | 1368 | `luwu` | `meamy/feynman/benchmarks/qasm/hwb6.qasm` |
| `suite_d_feynman_tof_5` | D | `feynman` | `tof_5` | 9 | 133 | 49 | 42 | 791 | 528 | `luwu` | `meamy/feynman/benchmarks/qasm/tof_5.qasm` |
| `suite_d_feynman_mod_mult_55` | D | `feynman` | `mod_mult_55` | 9 | 147 | 49 | 48 | 829 | 649 | `luwu` | `meamy/feynman/benchmarks/qasm/mod_mult_55.qasm` |
| `suite_d_feynman_barenco_tof_5` | D | `feynman` | `barenco_tof_5` | 9 | 218 | 84 | 72 | 1346 | 817 | `luwu` | `meamy/feynman/benchmarks/qasm/barenco_tof_5.qasm` |
| `suite_d_feynman_vbe_adder_3` | D | `feynman` | `vbe_adder_3` | 10 | 190 | 70 | 70 | 1170 | 541 | `luwu` | `meamy/feynman/benchmarks/qasm/vbe_adder_3.qasm` |
| `suite_d_feynman_mod_red_21` | D | `feynman` | `mod_red_21` | 11 | 346 | 119 | 105 | 1956 | 1317 | `luwu` | `meamy/feynman/benchmarks/qasm/mod_red_21.qasm` |
| `suite_d_feynman_gf2_4_mult` | D | `feynman` | `gf2^4_mult` | 12 | 289 | 112 | 99 | 1805 | 1333 | `luwu` | `meamy/feynman/benchmarks/qasm/gf2^4_mult.qasm` |
| `suite_d_feynman_rc_adder_6` | D | `feynman` | `rc_adder_6` | 14 | 244 | 77 | 93 | 1386 | 953 | `luwu` | `meamy/feynman/benchmarks/qasm/rc_adder_6.qasm` |
| `suite_d_feynman_csla_mux_3` | D | `feynman` | `csla_mux_3` | 15 | 210 | 70 | 80 | 1230 | 1075 | `pyzx_teleport` | `meamy/feynman/benchmarks/qasm/csla_mux_3.qasm` |
| `suite_d_feynman_gf2_5_mult` | D | `feynman` | `gf2^5_mult` | 15 | 379 | 175 | 154 | 2745 | 2180 | `luwu` | `inQWIRE/VOQC-benchmarks/staq-benchmarks/gf2^5_mult.qasm` |
| `suite_d_revlib_toffoli_double_4` | D | `revlib` | `toffoli_double_4` | 4 | 30 | 14 | 12 | 218 | 150 | `luwu` | `RevLib/Real2QASM/source/toffoli_double_4.real` |
| `suite_d_revlib_rd32_v0_66` | D | `revlib` | `rd32-v0_66` | 4 | 32 | 14 | 14 | 228 | 133 | `luwu` | `RevLib/Real2QASM/source/rd32-v0_66.real` |
| `suite_d_revlib_decod24_v2_43` | D | `revlib` | `decod24-v2_43` | 4 | 48 | 21 | 19 | 334 | 257 | `luwu` | `RevLib/Real2QASM/source/decod24-v2_43.real` |
| `suite_d_revlib_4gt11_v1_85` | D | `revlib` | `4gt11-v1_85` | 5 | 18 | 7 | 8 | 120 | 120 | `input` | `RevLib/Real2QASM/source/4gt11-v1_85.real` |
| `suite_d_revlib_4mod5_v0_20` | D | `revlib` | `4mod5-v0_20` | 5 | 19 | 7 | 9 | 125 | 125 | `input` | `RevLib/Real2QASM/source/4mod5-v0_20.real` |
| `suite_d_revlib_4gt11_82` | D | `revlib` | `4gt11_82` | 5 | 26 | 7 | 17 | 164 | 158 | `luwu` | `RevLib/Real2QASM/source/4gt11_82.real` |
| `suite_d_revlib_mod5mils_65` | D | `revlib` | `mod5mils_65` | 5 | 33 | 14 | 14 | 229 | 146 | `luwu` | `RevLib/Real2QASM/source/mod5mils_65.real` |
| `suite_d_revlib_alu_v0_27` | D | `revlib` | `alu-v0_27` | 5 | 34 | 14 | 15 | 234 | 229 | `pyzx_teleport` | `RevLib/Real2QASM/source/alu-v0_27.real` |
| `suite_d_revlib_alu_v3_35` | D | `revlib` | `alu-v3_35` | 5 | 35 | 14 | 16 | 239 | 234 | `pyzx_teleport` | `RevLib/Real2QASM/source/alu-v3_35.real` |
| `suite_d_revlib_rd32_272` | D | `revlib` | `rd32_272` | 5 | 48 | 21 | 21 | 342 | 172 | `pyzx_full` | `RevLib/Real2QASM/source/rd32_272.real` |
| `suite_d_revlib_mod5d2_64` | D | `revlib` | `mod5d2_64` | 5 | 50 | 21 | 22 | 348 | 285 | `luwu` | `RevLib/Real2QASM/source/mod5d2_64.real` |
| `suite_d_revlib_one_two_three_v3_101` | D | `revlib` | `one-two-three-v3_101` | 5 | 64 | 28 | 28 | 456 | 449 | `luwu` | `RevLib/Real2QASM/source/one-two-three-v3_101.real` |
| `suite_d_revlib_4mod5_v0_18` | D | `revlib` | `4mod5-v0_18` | 5 | 65 | 28 | 27 | 453 | 180 | `luwu` | `RevLib/Real2QASM/source/4mod5-v0_18.real` |
| `suite_d_revlib_rd32_271` | D | `revlib` | `rd32_271` | 5 | 79 | 35 | 31 | 553 | 172 | `luwu` | `RevLib/Real2QASM/source/rd32_271.real` |
| `suite_d_revlib_4gt13_90` | D | `revlib` | `4gt13_90` | 5 | 101 | 42 | 47 | 709 | 474 | `luwu` | `RevLib/Real2QASM/source/4gt13_90.real` |
| `suite_d_revlib_alu_v4_36` | D | `revlib` | `alu-v4_36` | 5 | 108 | 49 | 44 | 774 | 616 | `luwu` | `RevLib/Real2QASM/source/alu-v4_36.real` |
| `suite_d_revlib_4mod7_v0_94` | D | `revlib` | `4mod7-v0_94` | 5 | 152 | 70 | 62 | 1100 | 795 | `luwu` | `RevLib/Real2QASM/source/4mod7-v0_94.real` |
| `suite_d_revlib_4mod7_v1_96` | D | `revlib` | `4mod7-v1_96` | 5 | 153 | 70 | 62 | 1101 | 794 | `luwu` | `RevLib/Real2QASM/source/4mod7-v1_96.real` |
| `suite_d_revlib_sf_275` | D | `revlib` | `sf_275` | 5 | 185 | 84 | 72 | 1313 | 666 | `luwu` | `RevLib/Real2QASM/source/sf_275.real` |
| `suite_d_revlib_decod24_bdd_294` | D | `revlib` | `decod24-bdd_294` | 6 | 67 | 28 | 28 | 459 | 301 | `luwu` | `RevLib/Real2QASM/source/decod24-bdd_294.real` |
| `suite_d_revlib_decod24_enable_126` | D | `revlib` | `decod24-enable_126` | 6 | 317 | 147 | 128 | 2299 | 1752 | `luwu` | `RevLib/Real2QASM/source/decod24-enable_126.real` |
| `suite_d_revlib_alu_bdd_288` | D | `revlib` | `alu-bdd_288` | 7 | 79 | 35 | 33 | 561 | 389 | `luwu` | `RevLib/Real2QASM/source/alu-bdd_288.real` |
| `suite_d_revlib_ham7_104` | D | `revlib` | `ham7_104` | 7 | 301 | 133 | 130 | 2151 | 1530 | `luwu` | `RevLib/Real2QASM/source/ham7_104.real` |
| `suite_d_revlib_rd53_138` | D | `revlib` | `rd53_138` | 8 | 124 | 56 | 52 | 892 | 669 | `luwu` | `RevLib/Real2QASM/source/rd53_138.real` |
| `suite_d_revlib_sym9_146` | D | `revlib` | `sym9_146` | 12 | 308 | 140 | 128 | 2220 | 1844 | `pyzx_teleport` | `RevLib/Real2QASM/source/sym9_146.real` |
| `suite_d_revlib_rd84_142` | D | `revlib` | `rd84_142` | 15 | 322 | 147 | 133 | 2324 | 1899 | `luwu` | `RevLib/Real2QASM/source/rd84_142.real` |
| `suite_d_revlib_cnt3_5_179` | D | `revlib` | `cnt3-5_179` | 16 | 165 | 70 | 75 | 1165 | 1038 | `luwu` | `RevLib/Real2QASM/source/cnt3-5_179.real` |
| `suite_d_voqc_nam_qft8` | D | `voqc_nam` | `QFT8` | 8 | 148 | 84 | 56 | 1212 | 732 | `luwu` | `inQWIRE/VOQC-benchmarks/Nam-benchmarks/QFT_and_Adders/QFT8.qasm` |
| `suite_d_voqc_nam_pf1_10` | D | `voqc_nam` | `pf1_10` | 10 | 260 | 40 | 60 | 900 | 800 | `pyzx_teleport` | `inQWIRE/VOQC-benchmarks/Nam-benchmarks/PF/pf1_10.qasm` |
| `suite_e_qasmbench_medium_gcm_n13_prefix340` | E | `qasmbench_medium` | `gcm_n13_prefix340` | 5 | 340 | 64 | 43 | 1152 | 653 | `luwu` | `pnnl/QASMBench/medium/gcm_n13/gcm_h6.qasm#prefix340` |
| `suite_e_qasmbench_medium_dnn_n16_prefix340` | E | `qasmbench_medium` | `dnn_n16_prefix340` | 6 | 340 | 40 | 18 | 812 | 355 | `pyzx_teleport` | `pnnl/QASMBench/medium/dnn_n16/dnn_n16.qasm#prefix340` |
| `suite_e_qasmbench_medium_seca_n11` | E | `qasmbench_medium` | `seca_n11` | 11 | 182 | 56 | 84 | 1078 | 607 | `luwu` | `pnnl/QASMBench/medium/seca_n11/seca_n11.qasm` |
| `suite_e_qasmbench_medium_sat_n11_prefix340` | E | `qasmbench_medium` | `sat_n11_prefix340` | 11 | 340 | 149 | 128 | 2342 | 1315 | `luwu` | `pnnl/QASMBench/medium/sat_n11/sat_n11.qasm#prefix340` |
| `suite_e_qasmbench_medium_multiply_n13` | E | `qasmbench_medium` | `multiply_n13` | 13 | 98 | 42 | 40 | 678 | 603 | `luwu` | `pnnl/QASMBench/medium/multiply_n13/multiply_n13.qasm` |
| `suite_e_qasmbench_medium_bv_n14` | E | `qasmbench_medium` | `bv_n14` | 14 | 41 | 0 | 13 | 93 | 67 | `luwu` | `pnnl/QASMBench/medium/bv_n14/bv_n14.qasm` |
| `suite_e_qasmbench_medium_multiplier_n15_prefix340` | E | `qasmbench_medium` | `multiplier_n15_prefix340` | 14 | 340 | 149 | 144 | 2406 | 1168 | `luwu` | `pnnl/QASMBench/medium/multiplier_n15/multiplier_n15.qasm#prefix340` |
| `suite_e_qasmbench_medium_qf21_n15` | E | `qasmbench_medium` | `qf21_n15` | 15 | 309 | 163 | 115 | 2399 | 1326 | `luwu` | `pnnl/QASMBench/medium/qf21_n15/qf21_n15.qasm` |
| `suite_e_qasmbench_small_hs4_n4` | E | `qasmbench_small` | `hs4_n4` | 4 | 28 | 0 | 4 | 44 | 26 | `luwu` | `pnnl/QASMBench/small/hs4_n4/hs4_n4.qasm` |
| `suite_e_qasmbench_small_hs4_n4_transpiled` | E | `qasmbench_small` | `hs4_n4_transpiled` | 4 | 44 | 0 | 4 | 60 | 26 | `luwu` | `pnnl/QASMBench/small/hs4_n4/hs4_n4_transpiled.qasm` |
| `suite_e_qasmbench_small_variational_n4` | E | `qasmbench_small` | `variational_n4` | 4 | 50 | 22 | 16 | 334 | 237 | `pyzx_teleport` | `pnnl/QASMBench/small/variational_n4/variational_n4.qasm` |
| `suite_e_qasmbench_small_variational_n4_transpiled` | E | `qasmbench_small` | `variational_n4_transpiled` | 4 | 76 | 14 | 16 | 280 | 232 | `pyzx_teleport` | `pnnl/QASMBench/small/variational_n4/variational_n4_transpiled.qasm` |
| `suite_e_qasmbench_small_bell_n4_transpiled` | E | `qasmbench_small` | `bell_n4_transpiled` | 4 | 92 | 5 | 7 | 170 | 85 | `pyzx_teleport` | `pnnl/QASMBench/small/bell_n4/bell_n4_transpiled.qasm` |
| `suite_e_qasmbench_small_basis_trotter_n4` | E | `qasmbench_small` | `basis_trotter_n4` | 4 | 110 | 40 | 46 | 694 | 336 | `luwu` | `pnnl/QASMBench/small/basis_trotter_n4/basis_test_n4.qasm` |
| `suite_e_qasmbench_small_bell_n4` | E | `qasmbench_small` | `bell_n4` | 4 | 117 | 7 | 7 | 215 | 85 | `pyzx_full` | `pnnl/QASMBench/small/bell_n4/bell_n4.qasm` |
| `suite_e_qasmbench_small_basis_trotter_n4_transpiled` | E | `qasmbench_small` | `basis_trotter_n4_transpiled` | 4 | 145 | 16 | 46 | 489 | 265 | `luwu` | `pnnl/QASMBench/small/basis_trotter_n4/basis_test_n4_transpiled.qasm` |
| `suite_e_qasmbench_small_vqe_n4_transpiled` | E | `qasmbench_small` | `vqe_n4_transpiled` | 4 | 148 | 19 | 9 | 374 | 301 | `pyzx_teleport` | `pnnl/QASMBench/small/vqe_n4/vqe_n4_transpiled.qasm` |
| `suite_e_qasmbench_small_vqe_uccsd_n4` | E | `qasmbench_small` | `vqe_uccsd_n4` | 4 | 232 | 16 | 88 | 744 | 206 | `pyzx_full` | `pnnl/QASMBench/small/vqe_uccsd_n4/vqe_uccsd_n4.qasm` |
| `suite_e_qasmbench_small_vqe_uccsd_n4_transpiled` | E | `qasmbench_small` | `vqe_uccsd_n4_transpiled` | 4 | 326 | 16 | 88 | 838 | 245 | `pyzx_full` | `pnnl/QASMBench/small/vqe_uccsd_n4/vqe_uccsd_n4_transpiled.qasm` |
| `suite_e_qasmbench_small_basis_trotter_n4_prefix340` | E | `qasmbench_small` | `basis_trotter_n4_prefix340` | 4 | 340 | 49 | 62 | 1078 | 331 | `luwu` | `pnnl/QASMBench/small/basis_trotter_n4/basis_trotter_n4.qasm#prefix340` |
| `suite_e_qasmbench_small_qec_en_n5` | E | `qasmbench_small` | `qec_en_n5` | 5 | 25 | 1 | 10 | 75 | 53 | `luwu` | `pnnl/QASMBench/small/qec_en_n5/qec_en_n5.qasm` |
| `suite_e_qasmbench_small_lpn_n5_transpiled` | E | `qasmbench_small` | `lpn_n5_transpiled` | 5 | 27 | 0 | 2 | 35 | 11 | `pyzx_full` | `pnnl/QASMBench/small/lpn_n5/lpn_n5_transpiled.qasm` |
| `suite_e_qasmbench_small_qec_en_n5_transpiled` | E | `qasmbench_small` | `qec_en_n5_transpiled` | 5 | 71 | 1 | 10 | 121 | 53 | `luwu` | `pnnl/QASMBench/small/qec_en_n5/qec_en_n5_transpiled.qasm` |
| `suite_e_qasmbench_small_pea_n5` | E | `qasmbench_small` | `pea_n5` | 5 | 98 | 18 | 42 | 446 | 198 | `luwu` | `pnnl/QASMBench/small/pea_n5/pea_n5.qasm` |
| `suite_e_qasmbench_small_error_correctiond3_n5` | E | `qasmbench_small` | `error_correctiond3_n5` | 5 | 113 | 0 | 49 | 309 | 49 | `luwu` | `pnnl/QASMBench/small/error_correctiond3_n5/error_correctiond3_n5.qasm` |
| `suite_e_qasmbench_small_pea_n5_transpiled` | E | `qasmbench_small` | `pea_n5_transpiled` | 5 | 124 | 18 | 42 | 472 | 200 | `luwu` | `pnnl/QASMBench/small/pea_n5/pea_n5_transpiled.qasm` |
| `suite_e_qasmbench_small_vqe_uccsd_n6_prefix340` | E | `qasmbench_small` | `vqe_uccsd_n6_prefix340` | 5 | 340 | 14 | 146 | 1064 | 159 | `pyzx_full` | `pnnl/QASMBench/small/vqe_uccsd_n6/vqe_uccsd_n6.qasm#prefix340` |
| `suite_e_qasmbench_small_vqe_uccsd_n8_prefix340` | E | `qasmbench_small` | `vqe_uccsd_n8_prefix340` | 5 | 340 | 8 | 142 | 988 | 50 | `pyzx_full` | `pnnl/QASMBench/small/vqe_uccsd_n8/vqe_uccsd_n8.qasm#prefix340` |
| `suite_e_qasmbench_small_error_correctiond3_n5_transpiled` | E | `qasmbench_small` | `error_correctiond3_n5_transpiled` | 5 | 361 | 0 | 49 | 557 | 49 | `luwu` | `pnnl/QASMBench/small/error_correctiond3_n5/error_correctiond3_n5_transpiled.qasm` |
| `suite_e_qasmbench_small_simon_n6` | E | `qasmbench_small` | `simon_n6` | 6 | 44 | 14 | 14 | 240 | 31 | `luwu` | `pnnl/QASMBench/small/simon_n6/simon_n6.qasm` |
| `suite_e_qasmbench_small_simon_n6_transpiled` | E | `qasmbench_small` | `simon_n6_transpiled` | 6 | 72 | 14 | 14 | 268 | 25 | `pyzx_full` | `pnnl/QASMBench/small/simon_n6/simon_n6_transpiled.qasm` |
| `suite_e_qasmbench_small_hhl_n7_prefix340` | E | `qasmbench_small` | `hhl_n7_prefix340` | 6 | 340 | 91 | 35 | 1390 | 1108 | `luwu` | `pnnl/QASMBench/small/hhl_n7/hhl_n7.qasm#prefix340` |
| `suite_e_qasmbench_small_qaoa_n6_prefix340` | E | `qasmbench_small` | `qaoa_n6_prefix340` | 6 | 340 | 3 | 21 | 454 | 46 | `pyzx_full` | `pnnl/QASMBench/small/qaoa_n6/qaoa_n6.qasm#prefix340` |
| `suite_e_qasmbench_small_sat_n7` | E | `qasmbench_small` | `sat_n7` | 7 | 180 | 70 | 60 | 1120 | 828 | `luwu` | `pnnl/QASMBench/small/sat_n7/sat_n7.qasm` |
| `suite_e_qasmbench_small_qpe_n9` | E | `qasmbench_small` | `qpe_n9` | 9 | 121 | 59 | 43 | 883 | 536 | `luwu` | `pnnl/QASMBench/small/qpe_n9/qpe_n9.qasm` |
| `suite_e_qasmbench_small_qpe_n9_transpiled` | E | `qasmbench_small` | `qpe_n9_transpiled` | 9 | 191 | 53 | 43 | 893 | 498 | `luwu` | `pnnl/QASMBench/small/qpe_n9/qpe_n9_transpiled.qasm` |
| `suite_e_qasmbench_small_adder_n10_transpiled` | E | `qasmbench_small` | `adder_n10_transpiled` | 10 | 206 | 56 | 65 | 1026 | 646 | `luwu` | `pnnl/QASMBench/small/adder_n10/adder_n10_transpiled.qasm` |
| `suite_e_qasmbench_small_ising_n10_prefix340` | E | `qasmbench_small` | `ising_n10_prefix340` | 10 | 340 | 131 | 72 | 1938 | 883 | `luwu` | `pnnl/QASMBench/small/ising_n10/ising_n10.qasm#prefix340` |
| `suite_f_luwu_arithmetic_approx_qft_4q` | F | `luwu_arithmetic` | `approx_qft_4q` | 4 | 40 | 18 | 18 | 292 | 190 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_approx_qft(4)` |
| `suite_f_luwu_arithmetic_approx_qft_6q` | F | `luwu_arithmetic` | `approx_qft_6q` | 6 | 75 | 36 | 33 | 567 | 417 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_approx_qft(6)` |
| `suite_f_luwu_arithmetic_f5_parity_network_8q` | F | `luwu_arithmetic` | `f5_parity_network_8q` | 8 | 31 | 2 | 28 | 163 | 8 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::f5_parity_network_8q` |
| `suite_f_luwu_arithmetic_approx_qft_8q` | F | `luwu_arithmetic` | `approx_qft_8q` | 8 | 110 | 54 | 48 | 842 | 606 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_approx_qft(8)` |
| `suite_f_luwu_arithmetic_f5_parity_network_10q` | F | `luwu_arithmetic` | `f5_parity_network_10q` | 10 | 39 | 2 | 36 | 203 | 10 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::_build_parity_network(10)` |
| `suite_f_luwu_arithmetic_f5_shallow_qft_block_10q` | F | `luwu_arithmetic` | `f5_shallow_qft_block_10q` | 10 | 127 | 27 | 90 | 757 | 397 | `qiskit_o3` | `LuWu_github/benchmarks/linear_map_suite.py::_build_shallow_qft_block(10)` |
| `suite_f_luwu_arithmetic_f2_qubit_reuse_bv_6q` | F | `luwu_arithmetic` | `f2_qubit_reuse_bv_6q` | 11 | 28 | 0 | 6 | 52 | 32 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::f2_qubit_reuse_bv_6q` |
| `suite_f_luwu_arithmetic_f5_parity_network_12q` | F | `luwu_arithmetic` | `f5_parity_network_12q` | 12 | 47 | 2 | 44 | 243 | 12 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::_build_parity_network(12)` |
| `suite_f_luwu_arithmetic_f5_cnot_fanout_16q` | F | `luwu_arithmetic` | `f5_cnot_fanout_16q` | 16 | 15 | 0 | 15 | 75 | 75 | `input` | `LuWu_github/benchmarks/linear_map_suite.py::_build_cnot_fanout(16)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_4q_s2` | F | `luwu_hamiltonian` | `pauli_trotter_4q_s2` | 4 | 88 | 16 | 40 | 408 | 316 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(4,steps=2)` |
| `suite_f_luwu_hamiltonian_f2_open_stinespring_ampdamp_6q` | F | `luwu_hamiltonian` | `f2_open_stinespring_ampdamp_6q` | 6 | 37 | 5 | 13 | 139 | 97 | `qiskit_o3` | `LuWu_github/benchmarks/linear_map_suite.py::f2_open_stinespring_ampdamp_6q` |
| `suite_f_luwu_hamiltonian_f5_pauli_gadget_commuting_6q` | F | `luwu_hamiltonian` | `f5_pauli_gadget_commuting_6q` | 6 | 37 | 2 | 22 | 145 | 122 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::f5_pauli_gadget_commuting_6q` |
| `suite_f_luwu_hamiltonian_qaoa_ring_chords_6q_l2` | F | `luwu_hamiltonian` | `qaoa_ring_chords_6q_l2` | 6 | 96 | 21 | 36 | 450 | 402 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_qaoa_ring_chords(6,layers=2)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_6q_s2` | F | `luwu_hamiltonian` | `pauli_trotter_6q_s2` | 6 | 156 | 28 | 72 | 724 | 538 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(6,steps=2)` |
| `suite_f_luwu_hamiltonian_f4_ite_chebyshev_proj_6q` | F | `luwu_hamiltonian` | `f4_ite_chebyshev_proj_6q` | 6 | 183 | 59 | 76 | 1077 | 43 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::f4_ite_chebyshev_proj_6q` |
| `suite_f_luwu_hamiltonian_pauli_trotter_8q_s2` | F | `luwu_hamiltonian` | `pauli_trotter_8q_s2` | 8 | 224 | 40 | 104 | 1040 | 766 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(8,steps=2)` |
| `suite_f_luwu_hamiltonian_f5_pauli_gadget_commuting_10q` | F | `luwu_hamiltonian` | `f5_pauli_gadget_commuting_10q` | 10 | 65 | 2 | 42 | 253 | 214 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::_build_commuting_pauli_gadgets(10)` |
| `suite_f_luwu_hamiltonian_qaoa_ring_chords_10q_l2` | F | `luwu_hamiltonian` | `qaoa_ring_chords_10q_l2` | 10 | 160 | 35 | 60 | 750 | 670 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_qaoa_ring_chords(10,layers=2)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_10q_s2` | F | `luwu_hamiltonian` | `pauli_trotter_10q_s2` | 10 | 292 | 52 | 136 | 1356 | 994 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(10,steps=2)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_12q_s1` | F | `luwu_hamiltonian` | `pauli_trotter_12q_s1` | 12 | 180 | 32 | 84 | 836 | 612 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(12,steps=1)` |
| `suite_f_luwu_hamiltonian_qaoa_ring_chords_14q_l1` | F | `luwu_hamiltonian` | `qaoa_ring_chords_14q_l1` | 14 | 119 | 35 | 42 | 637 | 637 | `input` | `LuWu_github/benchmarks/scaling_generators.py::build_qaoa_ring_chords(14,layers=1)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_14q_s1` | F | `luwu_hamiltonian` | `pauli_trotter_14q_s1` | 14 | 214 | 38 | 100 | 994 | 726 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(14,steps=1)` |
| `suite_f_luwu_hamiltonian_pauli_trotter_16q_s1` | F | `luwu_hamiltonian` | `pauli_trotter_16q_s1` | 16 | 248 | 44 | 116 | 1152 | 840 | `luwu` | `LuWu_github/benchmarks/scaling_generators.py::build_pauli_trotter(16,steps=1)` |
| `suite_f_luwu_qec_f1_qec_enc_513_5q` | F | `luwu_qec` | `f1_qec_enc_513_5q` | 5 | 16 | 0 | 9 | 52 | 48 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::f1_qec_enc_513_5q` |
| `suite_f_luwu_qec_f5_stabilizer_prep_block_8q` | F | `luwu_qec` | `f5_stabilizer_prep_block_8q` | 8 | 29 | 0 | 21 | 113 | 81 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::f5_stabilizer_prep_block_8q` |
| `suite_f_luwu_qec_qec_513_enc_syndrome_9q` | F | `luwu_qec` | `qec_513_enc_syndrome_9q` | 9 | 40 | 0 | 25 | 140 | 121 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::f1_qec_enc_513_5q+stabilizers` |
| `suite_f_luwu_qec_f2_qec_steane_synd_r1_8q` | F | `luwu_qec` | `f2_qec_steane_synd_r1_8q` | 13 | 30 | 0 | 24 | 126 | 126 | `input` | `LuWu_github/benchmarks/linear_map_suite.py::f2_qec_steane_synd_r1_8q` |
| `suite_f_luwu_qec_qec_steane_7q_enc_syndrome_13q` | F | `luwu_qec` | `qec_steane_7q_enc_syndrome_13q` | 13 | 50 | 0 | 35 | 190 | 137 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::f1_qec_enc_steane_7q+stabilizers` |
| `suite_f_luwu_qec_f1_qec_enc_rm15_15q` | F | `luwu_qec` | `f1_qec_enc_rm15_15q` | 15 | 38 | 0 | 34 | 174 | 154 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::f1_qec_enc_rm15_15q` |
| `suite_f_luwu_qec_f4_msd_15to1_bk_15q` | F | `luwu_qec` | `f4_msd_15to1_bk_15q` | 15 | 68 | 15 | 34 | 354 | 334 | `pyzx_full` | `LuWu_github/benchmarks/linear_map_suite.py::f4_msd_15to1_bk_15q` |
| `suite_f_luwu_stateprep_sp_dicke_4_2` | F | `luwu_stateprep` | `sp_dicke_4_2` | 4 | 74 | 9 | 11 | 208 | 170 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::Dicke_4_2_stateprep` |
| `suite_f_luwu_stateprep_sp_chem_sparse_4q` | F | `luwu_stateprep` | `sp_chem_sparse_4q` | 4 | 103 | 24 | 9 | 379 | 348 | `pyzx_teleport` | `LuWu_github/benchmarks/linear_map_suite.py::chem_sparse_4q_ci` |
| `suite_f_luwu_stateprep_sp_aklt_4q` | F | `luwu_stateprep` | `sp_aklt_4q` | 4 | 104 | 13 | 11 | 278 | 221 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::AKLT_4q_mps_stateprep` |
| `suite_f_luwu_stateprep_sp_w_5q` | F | `luwu_stateprep` | `sp_w_5q` | 5 | 160 | 24 | 26 | 504 | 436 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::W_5_stateprep` |
| `suite_f_luwu_stateprep_sp_dicke_5_2` | F | `luwu_stateprep` | `sp_dicke_5_2` | 5 | 176 | 21 | 26 | 490 | 347 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::Dicke_5_2_stateprep` |
| `suite_f_luwu_stateprep_sp_w_6q` | F | `luwu_stateprep` | `sp_w_6q` | 6 | 259 | 50 | 57 | 987 | 817 | `pyzx_teleport` | `LuWu_github/benchmarks/linear_map_suite.py::W_6_stateprep` |
| `suite_f_luwu_stateprep_sp_chem_sparse_6q` | F | `luwu_stateprep` | `sp_chem_sparse_6q` | 6 | 393 | 32 | 49 | 909 | 544 | `luwu` | `LuWu_github/benchmarks/linear_map_suite.py::chem_sparse_6q_ci` |
| `suite_f_luwu_stateprep_f5_ghz_unitary_16q` | F | `luwu_stateprep` | `f5_ghz_unitary_16q` | 16 | 16 | 0 | 15 | 76 | 76 | `input` | `LuWu_github/benchmarks/linear_map_suite.py::_build_ghz_unitary(16)` |
