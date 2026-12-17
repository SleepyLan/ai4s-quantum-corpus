# Rosetta + NA-Native-Bench (`N=170`, `2 <= n_qubits <= 8`)

Unified, strictly zero-leakage evaluation benchmark covering **Row 5 (Cross-Format Rosetta Translation)** and **Row 6 (Neutral-Atom Native Compilation & 2D AOD/Blockade Hardware Physics Constraints)** with a separate **IBM Native Basis OOD Probe**.

## 1. Non-Overlapping Slice Composition (`N=170`)

| Slice | Task Type(s) | Count | Qubit Range | `is_ood_basis` | Primary Automatic Verification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`na_forward_cz`** | `na_forward_cz` (30 unseen `H01–H05` + 30 fresh non-dyadic/Clifford+T, `8–36g`) | **60** | `4–8` | `false` | Exact `2^n x 2^n` unitary (`atol=1e-6`) + strict `{cz, rx, ry, rz}` whitelist + parallel Rydberg CZ stages & NA physical cost delta vs reference |
| **`na_physics_constraints`** | `na_rydberg_stage_scheduling` (15) + `na_aod_move_batching` (15) | **30** | `4–8` | `false` | Exact geometric blockade (`d <= R_b`) & isolation (`d >= alpha*R_b`) checker + 2D AOD strict X/Y order & collinearity checker (`auditor.py`) + exact optimal stage/batch count |
| **`rosetta_cross_sdk_reverse`** | `qasm3_to_qiskit` (20) + `qiskit_to_qasm3` (20) + `na_cz_to_standard_qasm3` (20) | **60** | `2–8` | `false` | Strict AST firewall (bans `qasm2/qasm3/from_qasm_*/transpile`) + `Operator(qc).reverse_qargs().data` endianness guard + strict gate reduction on reverse decompilation |
| **`ibm_basis_ood_probe`** | `ibm_basis_ood_probe` (`QASM3 -> IBM {cz, sx, rz}`) | **20** | `3–8` | `true` | Scored separately (`ibm_ood_probe`); exact unitary (`atol=1e-6`) + strict `{cz, sx, rz}` whitelist |

## 2. Live Verification Summary

- **Reference Solutions (`chat`)**: `170/170` PASS
- **Reference Solutions (`fewshot`)**: `170/170` PASS
- **Adversarial Dummy Cheats (`chat`)**: `0/170` PASS (`100%` rejected: wrong basis, endian-flipped, AST-banned QASM loaders, verbatim copy, illegal 1-stage / non-optimal schedules)
- **Adversarial Dummy Cheats (`fewshot`)**: `0/170` PASS (`100%` rejected)
- **Anti-Leakage Overlaps**: **`0`** overlaps (`0` canonical, `0` relabel, `0` WL-DAG, `0` norm-seq, `0` holdout-skeleton, `0` 16g-window, `0` internal duplicates)

## 3. Anti-Leakage Cross-Check Coverage

| Exclusion Source | Indexed Summary |
| :--- | :--- |
| `ai4s_f1_circuits_alg` | `{"records_scanned": 2040, "entries_indexed": 587}` |
| `ai4s_f1_circuits_routing_qml` | `{"records_scanned": 648, "entries_indexed": 0}` |
| `ai4s_stage4_sft_irred` | `{"records_scanned": 794, "entries_indexed": 794}` |
| `ai4s_stage4_sft_sdk` | `{"records_scanned": 7153, "entries_indexed": 2}` |
| `ai4s_stage4_sft_unified` | `{"records_scanned": 29029, "entries_indexed": 21876}` |
| `ai4s_stage5_rlvr` | `{"records_scanned": 30578, "entries_indexed": 30578}` |
| `ai4s_track1_rosetta` | `{"records_scanned": 15000, "entries_indexed": 10079}` |
| `na_compbench_fingerprints` | `{"raw_sha256": 2454, "norm_seq": 2373, "wl_dag": 2303, "holdout_skeleton": 402, "window16": 4870}` |
| `qco_lab_stage4_clean` | `{"records_scanned": 18156, "entries_indexed": 18156}` |
| `v1_eval` | `{"records_scanned": 206, "entries_indexed": 412}` |
| `v2_external` | `{"records_scanned": 121, "entries_indexed": 242}` |

## 4. Usage

```bash
# Single-env verification (zero extra deps; runs cleanly in sczc457 envs/ai4s-data)
PYTHONPATH=. python qco/eval_rosetta_na.py --benchmark benchmarks/rosetta_na/rosetta_na_eval.jsonl --mode reference --prompt-style chat
PYTHONPATH=. python qco/eval_rosetta_na.py --benchmark benchmarks/rosetta_na/rosetta_na_eval.jsonl --mode dummy_cheat --prompt-style chat

# Evaluate Base/CPT models (1-shot Rosetta Markdown completion)
PYTHONPATH=. python qco/eval_rosetta_na.py --benchmark benchmarks/rosetta_na/rosetta_na_eval.jsonl --mode hf --model-path <MODEL> --prompt-style fewshot

# Evaluate SFT/RLVR models (chat template with <think>...</think> stripping)
PYTHONPATH=. python qco/eval_rosetta_na.py --benchmark benchmarks/rosetta_na/rosetta_na_eval.jsonl --mode hf --model-path <MODEL> --prompt-style chat --enable-thinking
```
