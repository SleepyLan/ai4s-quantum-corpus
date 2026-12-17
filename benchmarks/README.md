# Held-Out External Benchmarks (`benchmarks/`)

本目录存放与 `ai4s_corpus_v2_3` 训练语料及现有 V1 评测集（206 条）**严格零泄露互补**的权威外部 OOD 量子线路优化评测基准（**严禁用于任何阶段的训练**）。

## `v2_external/` — V2 权威外部量子线路优化评测集（121 条）

- **规模与门集**：`4 <= n_qubits <= 16`、`15 <= n_gates <= 393`（门数上限 400），标准离散 Clifford+T DSL（`{h, s, sdg, t, tdg, x, y, z, cx, cz}`），优化代价 `J = 10*N_T + 5*N_2Q + 1*N_1Q`（与 V1 100% 一致）。
- **三大套件**：
  - **Suite D（45 条）**：官方 `meamy/feynman`（16）+ `VOQC/Nam`（2）+ `RevLib`（27），按算法名去重，无同类重复。
  - **Suite E（38 条）**：`pnnl/QASMBench` 真实量子算法程序库（`small` 30 + `medium` 8），离散化至 Clifford+T。
  - **Suite F（38 条）**：团队 `LuWu_github` 物理、纠错码与哈密顿量套件（QEC 7 + 态制备 8 + 哈密顿量/LCU/QAOA 14 + 算术/QFT 9）。
- **零泄露保证**：基于 `canonical_hash` 与 `relabel_hash` 针对 **103,814 个唯一规范哈希 / 101,559 个唯一比特重标哈希**（覆盖 V1 双集群并集、`f1_circuits_alg`、`stage4_sft`、`stage5_rlvr`、`stage4_clean_qco_cot` 等全部训练分片）执行全量去重，终版 0 重叠、0 内部重复。
- **文件清单**（均可通过 `cd benchmarks/v2_external && sha256sum -c SHA256SUMS` 校验）：
  - `v2_eval.jsonl`：121 条锁定评测电路 + 5 款经典编译器精确等价验证基线（`qiskit_o3`, `pyzx_full`, `pyzx_teleport`, `local_peephole`, `luwu`）。
  - `v2_eval_hashes.json`：121 条 `canonical_hash` / `relabel_hash` 黑名单（供后续 `v2.4+` 清洗流程直接接入防泄露）。
  - `classical_baselines_v2.json`：`qco.evaluator --mode classical` 产出的口径 A 聚合基线（含 `composite_acc@1`、`reducible_acc@1`、`irreducible_acc@1` 与 `suite_D`/`suite_E`/`suite_F` 分片）。
  - `README_v2_dedup_report.md`：完整零泄露去重审计报告、基线对照表与 121 条全量电路清单。
  - `SHA256SUMS`：上述 4 份文件的 SHA-256 校验和。
