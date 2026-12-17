# `irreducible_100` — Non-Trivial Clifford+T Exact Fixed-Point Benchmark (Row 1)

## 1. Benchmark Overview

- **Version**: `irreducible_100` (`irreducible_100_eval.jsonl`)
- **Total Locked Circuits**: **100** (100% Irreducible exact 5-compiler fixed points; `best_classical_j == J` on all 100/100)
- **Scale Bounds**: `n_qubits` ∈ `[4, 10]` (spec `[4, 10]`), `n_gates` ∈ `[15, 120]` (spec `[15, 120]`), `n_t` ∈ `[4, 46]` (spec `>= 4`, zero pure-Clifford T=0 graphs)
- **Aggregate Profile**: mean qubits `6.95`, mean gates `57.0`, mean T-gates `15.5`, mean 2Q-gates `25.9`, mean J `315.4`
- **Equivalence Verifier**: Exact V-L2 dense unitary up to global phase (`n_qubits <= 10`, zero approximation)
- **Post-Build Zero-Leakage Re-Verification**: `canonical_hash` overlaps = **0**, `relabel_hash` overlaps = **0**, internal duplicates = **0**

## 2. Composition by Family & Qubit Width

| Tier / Family | Count | Qubits (min–max) | Gates (min–max) | T-gates (min–max) | Mean J |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `irred_adder` | 15 | 4–10 | 19–107 | 7–24 | 285.3 |
| `irred_grover` | 15 | 4–10 | 34–96 | 14–38 | 383.4 |
| `irred_phase_poly` | 14 | 4–10 | 28–120 | 4–16 | 301.7 |
| `irred_qft` | 14 | 4–10 | 19–96 | 9–30 | 353.3 |
| `irred_random` | 14 | 4–10 | 19–92 | 4–23 | 256.8 |
| `irred_toffoli` | 14 | 4–10 | 15–118 | 7–46 | 391.5 |
| `irred_trotter` | 14 | 4–10 | 26–105 | 4–16 | 232.7 |

- **Qubit Distribution**: `4q`: 15, `5q`: 15, `6q`: 14, `7q`: 14, `8q`: 14, `9q`: 14, `10q`: 14
- **Fixed-Point Construction**: Seed floor `>= 970000`, iteratively reduced across all 5 compilers until convergence, then verified that all 5 compilers (`qiskit_o3`, `pyzx_full`, `pyzx_teleport`, `local_peephole`, `luwu`) return verified circuits with `J_out >= J_in`.

## 3. Zero-Leakage Exclusion Index

- **Total Unique Excluded `canonical_hash`**: `124,389`
- **Total Unique Excluded `relabel_hash`**: `121,671`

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

## 4. Classical Compiler Baselines (5 Verified Compilers, 口径 A)

### Overall `irreducible_100` Benchmark

| Model / Compiler | N | Syntax | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 100 | 100.0% | 100.0% | 0.0% | 100.0% | — | 100.0% | +0.00% | +0.00% | +0.00% | 0.0% | 0.0% |
| `pyzx_full` | 100 | 100.0% | 100.0% | 0.0% | 9.0% | — | 9.0% | -25.12% | +0.00% | -64.26% | 0.0% | 0.0% |
| `pyzx_teleport` | 100 | 100.0% | 100.0% | 0.0% | 100.0% | — | 100.0% | +0.00% | +0.00% | +0.00% | 0.0% | 0.0% |
| `local_peephole` | 100 | 100.0% | 100.0% | 0.0% | 100.0% | — | 100.0% | +0.00% | +0.00% | +0.00% | 0.0% | 0.0% |
| `luwu` | 100 | 100.0% | 100.0% | 0.0% | 75.0% | — | 75.0% | -0.40% | +0.00% | +0.50% | 0.0% | 0.0% |

## 5. Complete Circuit Manifest

| ID | Tier | Qubits | Gates | T | 2Q | J_in | Best Classical J | Fixed-Point Iters | Seed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `irred_001_adder_4q_19g` | `irred_adder` | 4 | 19 | 7 | 7 | 117 | 117 | 1 | 970168 |
| `irred_002_qft_4q_19g` | `irred_qft` | 4 | 19 | 9 | 6 | 133 | 133 | 1 | 970126 |
| `irred_003_random_4q_20g` | `irred_random` | 4 | 20 | 7 | 9 | 126 | 126 | 3 | 970049 |
| `irred_004_toffoli_4q_20g` | `irred_toffoli` | 4 | 20 | 7 | 9 | 126 | 126 | 1 | 970007 |
| `irred_005_phase_poly_4q_28g` | `irred_phase_poly` | 4 | 28 | 6 | 15 | 148 | 148 | 2 | 970014 |
| `irred_006_grover_4q_34g` | `irred_grover` | 4 | 34 | 14 | 12 | 222 | 222 | 1 | 970084 |
| `irred_007_trotter_4q_35g` | `irred_trotter` | 4 | 35 | 6 | 10 | 135 | 135 | 2 | 970042 |
| `irred_008_grover_4q_36g` | `irred_grover` | 4 | 36 | 14 | 12 | 224 | 224 | 1 | 970133 |
| `irred_009_phase_poly_4q_40g` | `irred_phase_poly` | 4 | 40 | 10 | 20 | 220 | 220 | 2 | 970161 |
| `irred_010_random_4q_43g` | `irred_random` | 4 | 43 | 8 | 23 | 215 | 215 | 1 | 970147 |
| `irred_011_adder_4q_50g` | `irred_adder` | 4 | 50 | 12 | 23 | 262 | 262 | 1 | 970070 |
| `irred_012_qft_4q_80g` | `irred_qft` | 4 | 80 | 23 | 33 | 442 | 442 | 2 | 970028 |
| `irred_013_trotter_4q_80g` | `irred_trotter` | 4 | 80 | 15 | 32 | 358 | 358 | 5 | 970238 |
| `irred_014_toffoli_4q_89g` | `irred_toffoli` | 4 | 89 | 28 | 42 | 537 | 537 | 4 | 970154 |
| `irred_015_grover_4q_91g` | `irred_grover` | 4 | 91 | 36 | 34 | 587 | 587 | 3 | 970035 |
| `irred_016_toffoli_5q_22g` | `irred_toffoli` | 5 | 22 | 8 | 8 | 134 | 134 | 2 | 970253 |
| `irred_017_random_5q_24g` | `irred_random` | 5 | 24 | 4 | 13 | 116 | 116 | 1 | 970001 |
| `irred_018_adder_5q_29g` | `irred_adder` | 5 | 29 | 7 | 10 | 139 | 139 | 2 | 970022 |
| `irred_019_phase_poly_5q_29g` | `irred_phase_poly` | 5 | 29 | 5 | 18 | 151 | 151 | 3 | 970015 |
| `irred_020_qft_5q_32g` | `irred_qft` | 5 | 32 | 12 | 10 | 192 | 192 | 2 | 970176 |
| `irred_021_trotter_5q_32g` | `irred_trotter` | 5 | 32 | 6 | 12 | 140 | 140 | 1 | 970043 |
| `irred_022_grover_5q_35g` | `irred_grover` | 5 | 35 | 14 | 12 | 223 | 223 | 1 | 970085 |
| `irred_023_adder_5q_38g` | `irred_adder` | 5 | 38 | 8 | 19 | 194 | 194 | 2 | 970071 |
| `irred_024_adder_5q_58g` | `irred_adder` | 5 | 58 | 12 | 31 | 302 | 302 | 3 | 970120 |
| `irred_025_toffoli_5q_63g` | `irred_toffoli` | 5 | 63 | 23 | 28 | 405 | 405 | 2 | 970106 |
| `irred_026_trotter_5q_66g` | `irred_trotter` | 5 | 66 | 11 | 28 | 288 | 288 | 2 | 970239 |
| `irred_027_phase_poly_5q_68g` | `irred_phase_poly` | 5 | 68 | 14 | 33 | 340 | 340 | 4 | 970162 |
| `irred_028_random_5q_72g` | `irred_random` | 5 | 72 | 17 | 43 | 414 | 414 | 2 | 970246 |
| `irred_029_grover_5q_96g` | `irred_grover` | 5 | 96 | 38 | 36 | 620 | 620 | 2 | 970183 |
| `irred_030_qft_5q_96g` | `irred_qft` | 5 | 96 | 25 | 39 | 502 | 502 | 2 | 970078 |
| `irred_031_random_6q_20g` | `irred_random` | 6 | 20 | 4 | 6 | 84 | 84 | 1 | 970051 |
| `irred_032_toffoli_6q_21g` | `irred_toffoli` | 6 | 21 | 8 | 7 | 129 | 129 | 2 | 970009 |
| `irred_033_adder_6q_25g` | `irred_adder` | 6 | 25 | 8 | 11 | 149 | 149 | 2 | 970170 |
| `irred_034_qft_6q_31g` | `irred_qft` | 6 | 31 | 15 | 10 | 221 | 221 | 2 | 970128 |
| `irred_035_trotter_6q_33g` | `irred_trotter` | 6 | 33 | 5 | 17 | 151 | 151 | 1 | 970044 |
| `irred_036_grover_6q_34g` | `irred_grover` | 6 | 34 | 14 | 12 | 222 | 222 | 1 | 970135 |
| `irred_037_phase_poly_6q_51g` | `irred_phase_poly` | 6 | 51 | 8 | 32 | 259 | 259 | 5 | 970163 |
| `irred_038_adder_6q_62g` | `irred_adder` | 6 | 62 | 16 | 27 | 330 | 330 | 4 | 970121 |
| `irred_039_random_6q_67g` | `irred_random` | 6 | 67 | 11 | 35 | 317 | 317 | 2 | 970198 |
| `irred_040_phase_poly_6q_80g` | `irred_phase_poly` | 6 | 80 | 15 | 49 | 426 | 426 | 2 | 970114 |
| `irred_041_qft_6q_83g` | `irred_qft` | 6 | 83 | 25 | 36 | 477 | 477 | 2 | 970030 |
| `irred_042_toffoli_6q_84g` | `irred_toffoli` | 6 | 84 | 30 | 38 | 536 | 536 | 2 | 970156 |
| `irred_043_trotter_6q_86g` | `irred_trotter` | 6 | 86 | 15 | 34 | 372 | 372 | 4 | 970240 |
| `irred_044_grover_6q_96g` | `irred_grover` | 6 | 96 | 34 | 36 | 580 | 580 | 2 | 970233 |
| `irred_045_adder_7q_19g` | `irred_adder` | 7 | 19 | 7 | 7 | 117 | 117 | 1 | 970220 |
| `irred_046_random_7q_25g` | `irred_random` | 7 | 25 | 7 | 8 | 127 | 127 | 2 | 970003 |
| `irred_047_toffoli_7q_27g` | `irred_toffoli` | 7 | 27 | 12 | 13 | 199 | 199 | 1 | 970255 |
| `irred_048_trotter_7q_30g` | `irred_trotter` | 7 | 30 | 5 | 9 | 116 | 116 | 1 | 970094 |
| `irred_049_qft_7q_32g` | `irred_qft` | 7 | 32 | 15 | 12 | 230 | 230 | 2 | 970178 |
| `irred_050_phase_poly_7q_33g` | `irred_phase_poly` | 7 | 33 | 4 | 22 | 161 | 161 | 1 | 970213 |
| `irred_051_grover_7q_35g` | `irred_grover` | 7 | 35 | 14 | 12 | 223 | 223 | 1 | 970087 |
| `irred_052_trotter_7q_73g` | `irred_trotter` | 7 | 73 | 13 | 28 | 315 | 315 | 2 | 970241 |
| `irred_053_adder_7q_87g` | `irred_adder` | 7 | 87 | 18 | 38 | 419 | 419 | 3 | 970122 |
| `irred_054_random_7q_87g` | `irred_random` | 7 | 87 | 23 | 41 | 481 | 481 | 1 | 970199 |
| `irred_055_phase_poly_7q_92g` | `irred_phase_poly` | 7 | 92 | 16 | 55 | 472 | 472 | 3 | 970164 |
| `irred_056_qft_7q_94g` | `irred_qft` | 7 | 94 | 28 | 41 | 538 | 538 | 2 | 970080 |
| `irred_057_grover_7q_95g` | `irred_grover` | 7 | 95 | 36 | 34 | 591 | 591 | 4 | 970038 |
| `irred_058_toffoli_7q_110g` | `irred_toffoli` | 7 | 110 | 41 | 53 | 732 | 732 | 4 | 970157 |
| `irred_059_adder_8q_19g` | `irred_adder` | 8 | 19 | 7 | 7 | 117 | 117 | 1 | 970221 |
| `irred_060_trotter_8q_26g` | `irred_trotter` | 8 | 26 | 4 | 8 | 98 | 98 | 1 | 970046 |
| `irred_061_random_8q_27g` | `irred_random` | 8 | 27 | 7 | 11 | 141 | 141 | 1 | 970004 |
| `irred_062_phase_poly_8q_34g` | `irred_phase_poly` | 8 | 34 | 6 | 19 | 170 | 170 | 2 | 970214 |
| `irred_063_grover_8q_36g` | `irred_grover` | 8 | 36 | 14 | 12 | 224 | 224 | 1 | 970088 |
| `irred_064_qft_8q_38g` | `irred_qft` | 8 | 38 | 18 | 14 | 274 | 274 | 2 | 970130 |
| `irred_065_toffoli_8q_41g` | `irred_toffoli` | 8 | 41 | 15 | 15 | 251 | 251 | 1 | 970011 |
| `irred_066_trotter_8q_69g` | `irred_trotter` | 8 | 69 | 10 | 23 | 261 | 261 | 3 | 970193 |
| `irred_067_phase_poly_8q_77g` | `irred_phase_poly` | 8 | 77 | 8 | 55 | 377 | 377 | 1 | 970165 |
| `irred_068_grover_8q_81g` | `irred_grover` | 8 | 81 | 26 | 37 | 489 | 489 | 2 | 970039 |
| `irred_069_random_8q_88g` | `irred_random` | 8 | 88 | 15 | 52 | 446 | 446 | 1 | 970200 |
| `irred_070_qft_8q_92g` | `irred_qft` | 8 | 92 | 30 | 40 | 552 | 552 | 2 | 970032 |
| `irred_071_adder_8q_106g` | `irred_adder` | 8 | 106 | 19 | 45 | 476 | 476 | 3 | 970123 |
| `irred_072_toffoli_8q_118g` | `irred_toffoli` | 8 | 118 | 46 | 55 | 798 | 798 | 1 | 970207 |
| `irred_073_random_9q_22g` | `irred_random` | 9 | 22 | 8 | 9 | 138 | 138 | 1 | 970005 |
| `irred_074_toffoli_9q_28g` | `irred_toffoli` | 9 | 28 | 14 | 13 | 220 | 220 | 0 | 970257 |
| `irred_075_grover_9q_35g` | `irred_grover` | 9 | 35 | 14 | 12 | 223 | 223 | 1 | 970089 |
| `irred_076_phase_poly_9q_35g` | `irred_phase_poly` | 9 | 35 | 4 | 24 | 171 | 171 | 0 | 970215 |
| `irred_077_trotter_9q_41g` | `irred_trotter` | 9 | 41 | 6 | 14 | 157 | 157 | 1 | 970096 |
| `irred_078_qft_9q_44g` | `irred_qft` | 9 | 44 | 21 | 16 | 318 | 318 | 2 | 970131 |
| `irred_079_qft_9q_82g` | `irred_qft` | 9 | 82 | 25 | 38 | 484 | 484 | 1 | 970082 |
| `irred_080_grover_9q_85g` | `irred_grover` | 9 | 85 | 31 | 33 | 527 | 527 | 2 | 970236 |
| `irred_081_adder_9q_89g` | `irred_adder` | 9 | 89 | 21 | 39 | 455 | 455 | 2 | 970075 |
| `irred_082_adder_9q_90g` | `irred_adder` | 9 | 90 | 22 | 39 | 466 | 466 | 2 | 970124 |
| `irred_083_random_9q_92g` | `irred_random` | 9 | 92 | 18 | 49 | 468 | 468 | 2 | 970201 |
| `irred_084_toffoli_9q_105g` | `irred_toffoli` | 9 | 105 | 41 | 46 | 699 | 699 | 2 | 970159 |
| `irred_085_trotter_9q_105g` | `irred_trotter` | 9 | 105 | 16 | 41 | 429 | 429 | 2 | 970243 |
| `irred_086_phase_poly_9q_113g` | `irred_phase_poly` | 9 | 113 | 13 | 84 | 579 | 579 | 1 | 970166 |
| `irred_087_toffoli_10q_15g` | `irred_toffoli` | 10 | 15 | 7 | 7 | 113 | 113 | 0 | 970258 |
| `irred_088_random_10q_19g` | `irred_random` | 10 | 19 | 6 | 8 | 111 | 111 | 1 | 970055 |
| `irred_089_qft_10q_26g` | `irred_qft` | 10 | 26 | 12 | 10 | 186 | 186 | 2 | 970132 |
| `irred_090_phase_poly_10q_28g` | `irred_phase_poly` | 10 | 28 | 4 | 20 | 148 | 148 | 0 | 970216 |
| `irred_091_trotter_10q_29g` | `irred_trotter` | 10 | 29 | 4 | 8 | 101 | 101 | 0 | 970048 |
| `irred_092_grover_10q_36g` | `irred_grover` | 10 | 36 | 14 | 12 | 224 | 224 | 1 | 970090 |
| `irred_093_adder_10q_38g` | `irred_adder` | 10 | 38 | 8 | 19 | 194 | 194 | 2 | 970027 |
| `irred_094_qft_10q_55g` | `irred_qft` | 10 | 55 | 27 | 18 | 397 | 397 | 3 | 970034 |
| `irred_095_trotter_10q_77g` | `irred_trotter` | 10 | 77 | 14 | 30 | 337 | 337 | 2 | 970244 |
| `irred_096_random_10q_81g` | `irred_random` | 10 | 81 | 19 | 35 | 411 | 411 | 1 | 970251 |
| `irred_097_grover_10q_92g` | `irred_grover` | 10 | 92 | 34 | 35 | 572 | 572 | 2 | 970041 |
| `irred_098_toffoli_10q_98g` | `irred_toffoli` | 10 | 98 | 32 | 46 | 602 | 602 | 2 | 970160 |
| `irred_099_adder_10q_107g` | `irred_adder` | 10 | 107 | 24 | 49 | 543 | 543 | 2 | 970076 |
| `irred_100_phase_poly_10q_120g` | `irred_phase_poly` | 10 | 120 | 13 | 88 | 602 | 602 | 1 | 970118 |
