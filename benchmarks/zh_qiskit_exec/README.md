# `zh_qiskit_exec` — Paired Zero-Leak EN↔ZH Pure-Qiskit / PennyLane Execution Benchmark

## Overview

A strictly zero-leakage paired bilingual (`EN` ↔ `ZH`) quantum programming execution benchmark built directly from the locked `base/eval_isolated/` suites of `ai4s_corpus_v2_3`. Every item provides both an English specification (`prompt_en`) and natural, idiomatic Chinese quantum engineering prose (`prompt_zh`) while preserving **100% identical function signatures, `entry_point`, parameter names, and runtime unit-test / numerical-equivalence verifiers**, enabling exact measurement of cross-lingual transfer gap:

$$\Delta_{\text{ZH}-\text{EN}} = \text{Pass@1}(\text{ZH}) - \text{Pass@1}(\text{EN})$$

## Composition

- **Total paired tasks**: `227` (`187` deduplicated unique tasks; `40` `quantum_api_drift_v2` tasks tagged `overlaps_qiskit_humaneval=True`)
- **Runtime target**: Pure `qiskit==2.6.3` + `pennylane==0.45.1` (`envs/ai4s-data/bin/python`, **zero** `qiskit_ibm_runtime` or `qiskit_aer` dependencies)

| Slice (`source_suite`) | Framework | Count | Verifier Type | Notes |
| :--- | :--- | ---: | :--- | :--- |
| `qiskit_humaneval_hard` | Qiskit 2.6.3 | 93 | Unit test (`check`) | Exact live-runnable pure-Qiskit subset of 151 `hard` prose tasks |
| `quantum_api_drift_v2` | Qiskit 2.6.3 | 50 | Unit test (`test_call`) | All 50 v2 tasks (40 overlap `qh_hard`, 10 unique) |
| `quanbench_plus_qiskit` | Qiskit 2.6.3 | 42 | Numerical dist (`KL<0.08` or `TVD<0.08`) | Upgraded from weak `isinstance` check; uses `Statevector`/`StatevectorSampler` + dynamic IPE sim |
| `quanbench_plus_pennylane` | PennyLane 0.45.1 | 42 | Numerical dist (`KL<0.08` or `TVD<0.08`) | Genuine live-verified PennyLane 0.45.1 reference solutions + `qml.sample()` distribution check |
| **Total (All Slices)** | **Mixed** | **227** | — | **Deduplicated unique total = 187** |

## Live Sandbox Verification (`sczc457` `envs/ai4s-data/bin/python`)

- **Canonical reference pass rate**: `227/227` (`100.00%`)
- **Dummy `pass` cheat pass rate**: `0/227` (`0.00%` — 100% rejected)
- **Dummy empty `QuantumCircuit(1)` cheat pass rate**: `0/227` (`0.00%` — 100% rejected)
- **Environment**: `/data/home/sczc457/run/yhj/envs/ai4s-data/bin/python` (`qiskit==2.6.3`, `pennylane==0.45.1`)

## Evaluation Usage

```bash
# Verify canonical solutions & dummy rejection in isolated subprocess sandbox
python -m qco.eval_zh_qiskit_exec --mode reference \
  --benchmark benchmarks/zh_qiskit_exec/zh_qiskit_exec.jsonl \
  --python_bin /data/home/sczc457/run/yhj/envs/ai4s-data/bin/python

python -m qco.eval_zh_qiskit_exec --mode dummy_cheat \
  --benchmark benchmarks/zh_qiskit_exec/zh_qiskit_exec.jsonl \
  --python_bin /data/home/sczc457/run/yhj/envs/ai4s-data/bin/python

# Paired EN vs ZH model evaluation (computes exact Delta_ZH_EN)
python -m qco.eval_zh_qiskit_exec --mode hf --lang both \
  --model /path/to/checkpoint \
  --benchmark benchmarks/zh_qiskit_exec/zh_qiskit_exec.jsonl \
  --python_bin /data/home/sczc457/run/yhj/envs/ai4s-data/bin/python \
  --out_dir outputs/zh_qiskit_exec_eval
```
