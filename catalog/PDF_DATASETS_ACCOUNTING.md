# PDF Datasets Accounting & Cross-Benchmark Deduplication Report (`v3.0`)

> **Strict Scope Notice**: This accounting report tracks **exclusively** the evaluation datasets listed in `CPT预训练测试集方案_两页简报_v2.2.pdf` and their deduplication / isolation status against existing `ai4s-quantum-corpus` assets. No non-dataset methodology from that document is imported or referenced here.
>
> **Zero NC / HF-Gated Text in Git**: All `CC-BY-NC-SA` datasets (`QuantumBench`, `UGPhysics`, `C-Eval`) are staged strictly in private HPC evaluation storage (`eval_nc_private/`) and represented inside this repository **only** by one-way hashes (`benchmarks/v3_cpt/decontam_index_v3.json.gz`), item-ID metadata (`manifests/eval_cross_dedup_whitelist_v3.json`), and audit reports (`benchmarks/external_nc_eval_reports/`). `GPQA Diamond` (`HF-gated`) has zero raw text stored anywhere.

---

## 1. Accounting Summary (`26` Datasets Referenced in the PDF, `Δ = 0`)

| Disposition Category | Count | Datasets |
| :--- | ---: | :--- |
| **Already Owned — Reused Directly (0 Duplication)** | **6** | `LiveCodeBench`, `Qiskit HumanEval`, `QuanBench+`, `QCircuitBench`, `QuantumBench`, `MMLU-Pro` |
| **Already Owned — Expanded Cleanly (Subsumes Legacy Slice)** | **2** | `HumanEval+` (`96 → 164`), `UGPhysics` (`400 QM → 4,986 EN+ZH QM/Atomic/StatMech`) |
| **Already Owned — HF-Gated Metadata Only (0 Raw Text)** | **1** | `GPQA Diamond` (`198` total / `86` Physics) |
| **Newly Added — External Benchmarks Staged & Indexed** | **13** | `MBPP+`, `BigCodeBench-Complete`, `UGMathBench`, `MATH-500`, `NLGraph`, `GraphArena`, `SuperGPQA-QM`, `PHYBench`, `BBH`, `HellaSwag`, `ARC-Challenge`, `C-Eval (STEM)`, `RULER (8K)` |
| **Newly Built — Clean-Room Original Benchmarks** | **3** | `quantum_matrix_40`, `qasm3_stim_fim_150`, `qcore_cpt_bench` (`510` total, `0` dups, `100%` Gold PASS) |
| **Newly Added — Live Frontier Held-Out Papers (Frozen & Indexed)** | **1** | `200 Held-Out 2024–2026 arXiv BPB Papers` (`final_v3/eval_isolated_v3/heldout_arxiv_2024_2026_bpb.jsonl.zst`) |
| **Total Accounted** | **26** | **Machine-readable summary**: [`pdf_datasets_accounting.json`](pdf_datasets_accounting.json) |

---

## 2. Full Per-Dataset Accounting Table (M1–M6)

| Module | Dataset (from PDF) | Status | Staged / Built Rows | Canonical Unique | License & Isolation Tier | Decontam Indexed | Dedup & Overlap Resolution |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: | :--- |
| **M1 Code** | **HumanEval+ (EvalPlus)** | Already Owned → Expanded | `164` | `164` | `MIT` (`eval_staging`) | ✅ (exact + 13g + 142 AST) | Expanded from legacy `96`-row slice inside `eval_isolated/general_antiforgetting_eval_suite` to full `164`; `0` internal dups |
| **M1 Code** | **MBPP+ (EvalPlus)** | **Newly Added** | `378` | `376` | `CC-BY-4.0 / Apache-2.0` (`eval_staging`) | ✅ (exact + 13g + 345 AST) | Excluded `2` internal prompt dups (`141→71`, `569→104`) |
| **M1 Code** | **BigCodeBench-Complete** | **Newly Added** | `1,140` | `1,139` | `Apache-2.0` (`eval_staging`) | ✅ (exact + 13g + 1,124 AST) | Excluded `1` internal prompt dup (`BigCodeBench/1121→1120`) |
| **M1 Code** | **LiveCodeBench** | Already Owned (Reused) | `1,055` | `1,055` | `MIT` (`eval_isolated`) | ✅ (exact + 13g) | Reused directly from `eval_isolated/general_antiforgetting_eval_suite` (`test` + `test2..test6`) |
| **M2 Math** | **UGMathBench** (`Linear_algebra`, `Abstract_algebra`, `Combinatorics`) | **Newly Added** | `628` (`1,884` variants) | `628` | `MIT / Apache-2.0` (`eval_staging`) | ✅ (`1,878` exact + `63,693` 13g) | `498` Linear Algebra + `42` Abstract Algebra + `88` Combinatorics × 3 variants (`v1/v2/v3`); `0` dups |
| **M2 Math** | **MATH-500** | **Newly Added** | `500` | `500` | `MIT` (`eval_staging`) | ✅ (exact + 13g) | `5` exact overlaps with `MMLU-Pro` resolved (keep `MATH-500` intact at `500`, exclude `5` IDs from `MMLU-Pro`) |
| **M2 Math** | **NLGraph** | **Newly Added** | `1,000` | `1,000` | `MIT` (`eval_staging`) | ✅ (exact + 13g) | `0` within- or cross-benchmark dups |
| **M2 Math** | **GraphArena** (incl. MIS / NP-hard tasks) | **Newly Added** | `32` (templates/examples) | `32` | `MIT` (`eval_staging/GraphArena_repo`) | ✅ (exact + 13g + 27 AST) | Cloned `squareRoot3/GraphArena`; indexed all 10 task scripts & example blocks (dynamic graph generator) |
| **M2 Math** | **Quantum Matrix 40** | **Newly Built (Clean-Room)** | `40` | `40` | `Apache-2.0` (`benchmarks/v3_cpt/`) | ✅ (exact + 13g) | `40/40` SymPy verified; `0` dups, `0` legacy overlaps |
| **M3 Physics** | **UGPhysics** (`QM` / `Atomic` / `StatMech`, EN+ZH) | Already Owned → Expanded | `4,986` (`2,493` EN + `2,493` ZH) | `4,983` | **`CC-BY-NC-SA-4.0`** (`eval_nc_private`, 0 raw in Git) | ✅ (one-way hash only) | `1,019` QM + `914` Atomic + `560` StatMech per language; subsumes prior `400`-item QM subset (`200` EN + `200` ZH); excluded `3` ZH AtomicPhysics dups |
| **M3 Physics** | **SuperGPQA-QM** (within full `26,529` SuperGPQA) | **Newly Added** | `26,529` (`206` QM) | `206` QM (`26,529` full) | `ODC-BY / Apache-2.0` (`eval_staging`) | ✅ (exact + 13g) | Exact `206` QM IDs isolated; `42` QM overlaps (`1,235` full stem overlaps) with `MMLU-Pro` resolved (keep `SuperGPQA-QM` intact, exclude overlapping `MMLU-Pro` IDs) |
| **M3 Physics** | **PHYBench** | **Newly Added** | `1,000` | `500` | `Apache-2.0 / MIT` (`eval_staging`) | ✅ (exact + 13g) | Upstream HF split duplicates all `500` items 2×; `500` exact duplicate rows excluded via whitelist |
| **M3 Physics** | **GPQA (Diamond)** | Already Owned (HF-Gated Metadata Only) | `0` in repo | `198` (`86` Phys) | **`CC-BY-4.0` (`HF-gated`)** (0 raw in repo) | ⏸️ (requires `HF_TOKEN`) | Metadata & local fetch docs only in `benchmarks/external_nc_eval_reports/README.md` |
| **M4 Q-Code** | **Qiskit HumanEval** (Std + Hard) | Already Owned (Reused) | `302` (`151` + `151`) | `302` | `Apache-2.0` (`eval_isolated` + `eval_staging`) | ✅ (exact + 13g + AST) | Canonical over `Quantum API Drift v2` (`50/50` task IDs overlap Hard: `46` exact desc + `4` edited) & `93`-item Hard slice in `zh_qiskit_exec` |
| **M4 Q-Code** | **QuanBench+** (Qiskit / PennyLane / Cirq) | Already Owned (Reused) | `126` (`42×3`) | `126` (`42` Cirq net-unique) | `MIT` (`eval_isolated` + `eval_staging`) | ✅ (exact + 13g + 162 AST) | `42` Qiskit + `42` PennyLane (`84` total) already upgraded with KL/TVD verifiers in `benchmarks/zh_qiskit_exec/`; `42` Cirq tasks net-unique |
| **M4 Q-Code** | **QCircuitBench** | Already Owned (Reused) | `22,195` | `22,167` | `MIT` (`eval_isolated`) | ✅ (`18,852` circuit + `14,403` AST) | Reused directly from `eval_isolated/qcircuitbench`; `28` internal dups recorded |
| **M4 Q-Code** | **QASM3 / Stim / Order-Convex FIM 150** | **Newly Built (Clean-Room)** | `150` | `150` | `Apache-2.0` (`benchmarks/v3_cpt/`) | ✅ (exact + 13g + AST + circuit) | Expands `50` QASM3/Stim exec items + `100` FIM items (`50` QASM3 + `50` Qiskit2); `150/150` Gold PASS, `0/150` cheat pass, `0` dups |
| **M5 QC** | **QuantumBench** (8-option MCQ) | Already Owned (Reused) | `769` (`358` Core Q) | `769` | **`CC-BY-NC-SA`** (`eval_nc_private`, 0 raw in Git) | ✅ (one-way hash only) | Reused; `0` within-dups; one-way hashed across all training pipelines to purge prior `6` v2 leaks |
| **M5 QC** | **QCore-Bench (CPT-Level)** | **Newly Built (Clean-Room)** | `320` | `320` | `Apache-2.0` (`benchmarks/v3_cpt/`) | ✅ (exact + 13g) | `320/320` exact unitary/SymPy/BFS/symplectic verified across 12 subpillars; `0` dups, `0` legacy hash collisions |
| **M5 QC** | **200 Held-Out 2024–2026 arXiv BPB Papers** | **Newly Added (Frozen & Indexed)** | `200` | `200` | `arXiv / CC-BY` (`eval_isolated_v3`) | ✅ (`200` exact + `433,116` 13g) | Frozen by `@cleaner-papers` at `final_v3/eval_isolated_v3/heldout_arxiv_2024_2026_bpb.jsonl.zst`; indexed into `decontam_index_v3_final.json` (`200/200` full & odd-shifted recall verified) |
| **M6 Guardrail** | **BBH (BIG-Bench Hard)** | **Newly Added** | `5,761` | `5,757` | `MIT` (`eval_staging`) | ✅ (exact + 13g) | `24` BBH subtasks staged; `4` internal exact dups excluded |
| **M6 Guardrail** | **MMLU-Pro** | Already Owned (Reused) | `12,032` | `11,874` (internal unique) | `MIT` (`eval_isolated` + `eval_staging`) | ✅ (exact + 13g) | Reused (`12,032` test + `70` val in `eval_isolated`); `158` true `(question+options)` internal dups excluded; cross-overlaps excluded (`42` vs `SuperGPQA-QM`, `1,280` vs full `SuperGPQA`, `5` vs `MATH-500`) |
| **M6 Guardrail** | **HellaSwag** | **Newly Added** | `10,042` | `10,042` | `MIT` (`eval_staging`) | ✅ (exact + 13g) | Validation split staged; `0` within-dups |
| **M6 Guardrail** | **ARC-Challenge (ARC-C)** | **Newly Added** | `1,172` | `1,172` | `CC-BY-SA-4.0` (`eval_staging`) | ✅ (exact + 13g) | Test split staged; `0` within-dups |
| **M6 Guardrail** | **C-Eval (STEM)** | **Newly Added** | `964` | `964` | **`CC-BY-NC-SA-4.0`** (`eval_nc_private`, 0 raw in Git) | ✅ (one-way hash only) | `5` STEM subjects (`val` 94 + `test` 870); `0` within-dups |
| **M6 Guardrail** | **RULER (8K Context)** | **Newly Added** | `2,000` (`4×500`) | `2,000` | `Apache-2.0` (`eval_staging`) | ✅ (exact + tail-only 13g) | `niah_single_1`, `qa_2`, `vt`, `fwe`; exact full-input hash + tail-question 13-grams (synthetic haystacks excluded from shingling) |

---

## 3. Exact Cross-Dataset & Within-Dataset Overlaps Resolved

All exact unique ID whitelists and exclusion lists are frozen in [`manifests/eval_cross_dedup_whitelist_v3.json`](../manifests/eval_cross_dedup_whitelist_v3.json):

| Overlap Pair / Benchmark | Exact Overlap / Dup Count | Resolution Policy (Zero Double-Counting) |
| :--- | ---: | :--- |
| `PHYBench` (internal exact duplicates) | **`500`** (`1,000 → 500`) | Keep first canonical occurrence of each of the `500` unique IDs; exclude `500` duplicate row indices |
| `MMLU-Pro` (internal true `question+options` duplicates) | **`158`** (`12,032 → 11,874`) | Keep first occurrence per `(question, sorted options)` pair (distinguishing true duplicates from generic stems with different options) |
| `MMLU-Pro` ↔ `SuperGPQA` (full `26,529` / `QM-206`) | **`1,235`** full (`1,280` MMLU-Pro IDs) / **`42`** in `SuperGPQA-QM` | Keep `SuperGPQA-QM` (`206`) intact; exclude the `42` (or `1,280` for full SuperGPQA) overlapping IDs from `MMLU-Pro` |
| `MATH-500` ↔ `MMLU-Pro` | **`5`** | Keep `MATH-500` (`500`) intact; exclude the `5` overlapping IDs (`7744`, `8289`, `8591`, `8823`, `8830`) from `MMLU-Pro` |
| `Qiskit HumanEval Hard` ↔ `Quantum API Drift v2` | **`50`** by `task_id` (`46` exact desc + `4` edited) | Treat `Qiskit HumanEval Hard` (`151`) as canonical; do not double-count `Quantum API Drift v2` (`50`) with `QHE-Hard` |
| `legacy_zh_qiskit_exec` (internal `QAD-v2 ∩ QHE-Hard`) | **`40`** (`227 → 187`) | Exclude the `40` rows flagged `overlaps_qiskit_humaneval=True`; report `187` canonical unique EN↔ZH tasks |
| `legacy_zh_qiskit_exec` ↔ `QuanBench+` | **`84`** (`42` Qiskit + `42` PennyLane) | `zh_qiskit_exec` hosts upgraded KL/TVD verifiers for Qiskit+PennyLane (`84`); `42` Cirq tasks remain net-unique in `QuanBench+` |
| `legacy_long_stress_50` ↔ `legacy_v2_external` | **`16`** (`50 → 34` net-new) | Track the `16` pre-declared V2 circuits via `reused_from_v2=True`; never double-count when pooling V2 + Long-Stress-50 |
| `local_nc_ugphysics_qm` (`400`) ↔ `UGPhysics Expanded` (`4,986`) | **`400`** (`100%` subsumed) | Fully subsumed by `UGPhysics Expanded` (`2,493` EN + `2,493` ZH); plus `3` ZH `AtomicPhysics` within-dups excluded |
| `BigCodeBench-Complete` / `MBPP+` / `BBH` (internal dups) | **`1`** / **`2`** / **`4`** | Exclude exact duplicate IDs listed in `manifests/eval_cross_dedup_whitelist_v3.json` |
| **Clean-Room v3 CPT Benchmarks** (`qmat_40`, `qasm3_stim_fim_150`, `qcore_cpt_bench`) | **`0`** within / **`0`** cross / **`0`** legacy hash collisions | All `510` items are strictly unique and verified disjoint from all legacy & external benchmarks |

---

## 4. Non-PDF Existing Benchmarks Retained in `ai4s-quantum-corpus`

In addition to the 26 PDF datasets above, all existing `ai4s-quantum-corpus` benchmarks remain audited, deduplicated, and indexed in the frozen 50-source firewall (`decontam_index_v3_final.json` / `decontam_index_v3.json` / `benchmarks/v3_cpt/decontam_index_v3.json.gz`, SHA-256 `a5efccb56733944d...`):
- **SFT / RLVR QCO & Physics Benchmarks**: `v1` (`206`), `v2_external` (`121`), `irreducible_100` (`100`), `long_stress_50` (`50` / `34` net-new), `hamsim_vqe` (`96`), `rosetta_na` (`170`).
- **Paired Bilingual & SDK Freshness Benchmarks**: `zh_qiskit_exec` (`227` / `187` unique), `quantum_api_drift` (`200` across versions / `50` v2).
- **Additional Open Eval Suites**: `OlympiadBench-Physics` (`376`), `GSM8K` (`1,319`), `IFEval` (`541`, inside `eval_isolated/general_antiforgetting_eval_suite`).
