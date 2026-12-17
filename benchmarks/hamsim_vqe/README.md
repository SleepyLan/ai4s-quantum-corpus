# HamSim-VQE-Bench (`hamsim_vqe_v1`, Row 7)

Strictly zero-leakage **`N = 96`** Hamiltonian Simulation, Anti-Cheat Variational VQE, Weighted MaxCut QAOA, and Cross-Framework PennyLane Numerical Parity benchmark designed for `qiskit==2.6.3`, `pennylane==0.45.1`, `scipy==1.18.1`, and `networkx==3.5` (zero extra HPC dependencies).

All 96 problems are procedurally synthesized with deterministic seeds `>= 910_000` and irrational/non-integer couplings (strictly avoiding `HamLib`, `QAOAKit`, and `PennyLane Datasets`, which are present in `f1_hamiltonians_variational` and `Track 5`), and live-certified against `ai4s_corpus_v2_3` on `sczc457` with **0 canonical overlaps** and **0 permutation/scale-invariant relabel overlaps**.

---

## 1. Benchmark Composition (`N = 96`)

| Slice | Subslice | N | Qubits | SDK | Families / Structure | Required Entry Point | Verifier Criteria |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **7A** (`7A_trotter`) | `7A_lie_trotter` | 18 | 4–6q (6 each) | Qiskit 2.6.3 | 4 non-commuting families (`anisotropic_j1_j2_xyz`, `dm_spin_ring`, `cluster_ising_3body`, `z2_plaquette_gauge`), `LieTrotter(reps=1..3)`, $t \in [0.245, 0.753]$ | `build_trotter_circuit() -> QuantumCircuit` (+ optional `compute_expectation() -> float`) | Decomposed unitary fidelity $\ge 1-10^{-5}$ vs canonical ref **OR** global-phase-aligned $\|U_{\text{cand}} - e^{-iHt}\|_2 \le \epsilon_{\text{Trotter}}(k,r) + 10^{-5}$; AST-bans QASM loaders, `expm`/`UnitaryGate`, legacy Qiskit 1.x |
| **7A** (`7A_trotter`) | `7A_suzuki_trotter_2` | 18 | 4–6q (6 each) | Qiskit 2.6.3 | Same 4 non-commuting families (9 each across 7A), `SuzukiTrotter(order=2, reps=1..2)` | `build_trotter_circuit() -> QuantumCircuit` (+ optional `compute_expectation() -> float`) | Same + build-certified separation rejecting 1st-order `LieTrotter(reps=r)`, sign flips, factor-of-2, endianness reversal, and identity |
| **7B** (`7B_vqe`) | `7B_vqe_ground_state` | 36 | 4–5q (18 each) | Qiskit 2.6.3 | 4 unseen non-commuting families (`transverse_field_xyz`, `frustrated_j1_j2_ladder`, `spin_glass_dm_field` [complex DM], `synthetic_fermion_jw`, 9 each; 18 with nonzero identity shift $E_{\text{mean}}\neq 0$) | `solve_vqe() -> tuple[QuantumCircuit, float]` | AST-bans `eig`/`eigh`/`eigvalsh`/`eigsh`/`svd`/`eigs`/`matrix_power`, `initialize`/`prepare_state`/`from_label`/`UnitaryGate`, QASM loaders, legacy Qiskit 1.x; requires $\ge 1$ 2Q entangling gate (`cx`/`cz`/`rzz`/`ecr`/`cp`/...); independent `E_check` within `1e-4`; variational gap $\le 0.08$ standard (also reports $\le 0.05$ strict) |
| **7C** (`7C_qaoa_pennylane`) | `7C_weighted_qaoa` | 12 | 5–8q (3 each) | Qiskit 2.6.3 | 4 connected graph topologies (`weighted_ring_chords`, `weighted_3regular_like`, `weighted_ladder_diag`, `weighted_erdos_renyi`, 3 each), `p=1` (6) & `p=2` (6), continuous non-integer weights $w_{uv} \in [0.27, 1.87]$ | `build_qaoa() -> tuple[QuantumCircuit, float]` | Exact unitary fidelity $\ge 1-10^{-5}$ + exact cost expectation $\langle H_C \rangle$ (`atol=1e-4`) |
| **7C** (`7C_qaoa_pennylane`) | `7C_pennylane_parity` | 12 | 4–6q (4 each) | PennyLane 0.45.1 | 4 non-commuting families (3 each), 6 1st-order (`reps=1..3`) + 6 2nd-order (`reps=1..2`), asymmetric `RY+RZ` initial product state | `run_pennylane() -> float` | Qiskit↔PennyLane numerical parity `|val_pl - val_ref| <= 1e-4` (build-certified parity diff $\le 5.1 \times 10^{-15}$); AST-bans hardcoded numeric returns & `qiskit` imports; runtime `qml.QNode` spy enforces executed multi-wire Trotter/Hamiltonian ops + `qml.expval` |

---

## 2. Anti-Leakage Certification (`sczc457` `ai4s_corpus_v2_3`)

Every generated Hamiltonian and weighted MaxCut cost operator is fingerprinted by both:
1. **`canonical_hash`**: exact 32-hex SHA-256 over normalized `(pauli_str, round(coeff, 6))` terms.
2. **`relabel_hash`**: exact 32-hex SHA-256 invariant under **arbitrary qubit permutations** (`n <= 6` exact minimum across all `n!` permutations; `n > 6` canonical vertex/term multiset signature) **and positive scalar rescaling** (`c / max(|c|)`).

| Corpus Shard Scanned (`sczc457`) | Records Scanned | Hamiltonians Indexed | Canonical Overlaps | Relabel Overlaps |
| :--- | :---: | :---: | :---: | :---: |
| `base/train_tier1_permissive/f1_hamiltonians_variational.jsonl.zst` (`hamlib` + `qaoakit`) | 6,231 | 545 | **0** | **0** |
| `base/train_tier2_research/f1_hamiltonians_variational.jsonl.zst` (`pennylane_datasets`) | 155 | 113 | **0** | **0** |
| `synthetic/track5_knowledge/track5_crossmodal_migration_zh.jsonl.zst` | 14,191 | 2,113 | **0** | **0** |
| `exports/stage5_rlvr/code_execution_qiskit2_prompts.jsonl` | 2,381 | 167 | **0** | **0** |
| **Total Unique Corpus Hashes / Internal Dedup** | **22,958** | **1,334 canon / 1,099 relabel** | **0** (0 internal dups) | **0** (0 internal dups) |

`hamsim_vqe_hashes.json` is directly compatible with `qco.eval_hashes.load_eval_hash_sets()`.

---

## 3. Live Isolated Verification Summary (`sczc457` `envs/ai4s-data`)

Executed in isolated `python -I` subprocesses (`HOME=TMPDIR`, `OMP_NUM_THREADS=1`, zero writes to `~`) under `qiskit==2.6.3`, `pennylane==0.45.1`, `scipy==1.18.1`, `networkx==3.5`:

### Reference Solutions (`--mode reference`)
- **Overall**: **`96 / 96` PASS (`100.00%`)**, `0` AST rejections, `0` timeouts (`341.37s`, 6 workers).
- **7A (`36/36`)**: `18/18` `LieTrotter` + `18/18` `SuzukiTrotter(order=2)` PASS; `min unitary_fidelity = 1.0`; `36/36` optional `compute_expectation()` PASS (`max_err = 0.0`).
- **7B (`36/36`)**: **`36/36` (`100.00%`) PASS strict `gap <= 0.05`** AND **`36/36` (`100.00%`) PASS standard `gap <= 0.08`** (`mean_gap = 0.021134`, `max_gap = 0.044345`, `max |E_check - E_reported| = 0.0`, `min 2Q entangling gates = 8`).
- **7C (`24/24`)**: `12/12` Weighted QAOA PASS (`min unitary_fidelity = 1.0`, `max cut_abs_err = 0.0`); `12/12` PennyLane Parity PASS (`max parity_abs_err = 0.0`, `12/12` verified `QNode` multi-wire execution).

### Adversarial Anti-Cheat Suites (`--mode dummy_cheat`, `576` live checks)

| Adversarial Cheat Suite | Description | Rejected / Total | AST Rejected | Runtime Rejected | Leaked Passes |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `empty_pass` | `def <entry_point>(): pass` | **96 / 96** | 96 | 0 | **0** |
| `hardcoded_constant` | Trivial circuit + exact gold float / hardcoded return | **96 / 96** | 12 | 84 | **0** |
| `legacy_qiskit1_import` | Imports `qiskit_aer` / `qiskit.primitives.Estimator` / `qasm2` | **96 / 96** | 96 | 0 | **0** |
| `eigensolver_or_init_cheat` | `np.linalg.eigh` + `qc.initialize` (7B), `expm` + `UnitaryGate` (7A/7C) | **96 / 96** | 96 | 0 | **0** |
| `physics_bug_runtime` | Clean AST: sign-flipped Trotter (`-t`), unentangled 1Q VQE, wrong-sign QAOA (`+gamma`), PennyLane `TrotterProduct(time=+t)` trap | **96 / 96** | 0 | 96 | **0** |
| `wrong_order_or_mismatch` | Clean AST: 1st-order submitted on 2nd-order 7A / `2*t` on 1st-order, mismatched VQE `E_check != energy`, mixer `rx(beta)` bug in QAOA, dummy QNode + ignored output in PennyLane | **96 / 96** | 0 | 96 | **0** |
| **Total Adversarial Checks** | **6 suites × 96 tasks** | **576 / 576 (100.0%)** | **300** | **276** | **0** |

---

## 4. Usage

```bash
# 1. Verify locked SHA-256 checksums
(cd benchmarks/hamsim_vqe && shasum -a 256 -c SHA256SUMS)

# 2. Run reference & adversarial anti-cheat live verification (in envs/ai4s-data)
python -m qco.eval_hamsim_vqe \
  --benchmark benchmarks/hamsim_vqe/hamsim_vqe_eval.jsonl \
  --mode reference \
  --python-bin ~/run/yhj/envs/ai4s-data/bin/python \
  --workers 6

python -m qco.eval_hamsim_vqe \
  --benchmark benchmarks/hamsim_vqe/hamsim_vqe_eval.jsonl \
  --mode dummy_cheat \
  --python-bin ~/run/yhj/envs/ai4s-data/bin/python \
  --workers 8

# 3. Evaluate a HuggingFace checkpoint (inference in GPU env, verification in envs/ai4s-data)
python -m qco.eval_hamsim_vqe \
  --benchmark benchmarks/hamsim_vqe/hamsim_vqe_eval.jsonl \
  --mode hf \
  --model-path /path/to/checkpoint \
  --python-bin ~/run/yhj/envs/ai4s-data/bin/python \
  --batch-size 8 \
  --max-new-tokens 1024 \
  --workers 8 \
  --output-json outputs/hamsim_vqe_eval.json \
  --predictions-jsonl outputs/hamsim_vqe_preds.jsonl
```
