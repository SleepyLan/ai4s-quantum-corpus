# Held-Out QCO Benchmarks (`benchmarks/`)

本目录存放与 `ai4s_corpus_v2_3` 训练语料**严格零泄露隔离**的两套互补量子线路优化评测基准（**总计 `327` 条，严禁用于任何阶段的训练**）。所有后续 SFT / RLVR 数据加载与导出脚本的 `--eval_hashes` 必须同时加载以下两份防泄露黑名单：

- `benchmarks/v1/eval_hashes.json`（`206` 条）
- `benchmarks/v2_external/v2_eval_hashes.json`（`121` 条）

> 两套基准经实测 **`canonical_hash` 与 `relabel_hash` 重叠均为 `0`**，且全部采用统一离散 Clifford+T DSL（`{h, s, sdg, t, tdg, x, y, z, cx, cz}`）、统一代价函数 `J = 10*N_T + 5*N_2Q + 1*N_1Q` 与统一口径 A（`CompAcc@1` / `RedAcc@1` / `IrrAcc@1`）。

---

## 1. [`v1/`](v1/README.md) — V1 权威锁定量子线路优化评测集（206 条，Suites A/B/C）

- **定位**：项目核心对比基准（`sczc457` 唯一权威快照，`v1_eval.jsonl` SHA-256 `54a267c7...`，`eval_hashes.json` SHA-256 `d6f5a970...`）。
- **规模**：`3 <= n_qubits <= 15`、`15 <= n_gates <= 280`（`191` 可化简 / `15` 不可化简）。
- **三大套件**：
  - **Suite A（90 条）**：合成留出集（`easy` 30 + `medium` 30 + `hard` 30）
  - **Suite B（36 条）**：Feynman Clifford+T 公开标准线路
  - **Suite C（80 条）**：MQT-Bench / OOD 算法电路
- **文件清单**（`cd benchmarks/v1 && sha256sum -c SHA256SUMS`）：`v1_eval.jsonl`、`eval_hashes.json`、`classical_baselines_v1.json`、`SHA256SUMS`、`README.md`（同步打包为 Release `v2.3.1` 附件 `v1_qco_eval.tar.gz`）。

---

## 2. [`v2_external/`](v2_external/README_v2_dedup_report.md) — V2 权威外部 OOD 量子线路优化评测集（121 条，Suites D/E/F）

- **定位**：与 V1 及全量 `v2.3.1` 训练语料严格零泄露互补的终极 OOD 外推基准。
- **规模**：`4 <= n_qubits <= 16`、`15 <= n_gates <= 393`（`115` 可化简 / `6` 不可化简）。
- **三大套件**：
  - **Suite D（45 条）**：官方 `meamy/feynman`（16）+ `VOQC/Nam`（2）+ `RevLib`（27），按算法名去重。
  - **Suite E（38 条）**：`pnnl/QASMBench` 真实量子算法程序库（`small` 30 + `medium` 8），离散化至 Clifford+T。
  - **Suite F（38 条）**：团队 `LuWu_github` 物理、纠错码与哈密顿量套件（QEC 7 + 态制备 8 + 哈密顿量/LCU/QAOA 14 + 算术/QFT 9）。
- **零泄露保证**：针对 **103,814 个唯一规范哈希 / 101,559 个唯一比特重标哈希**（覆盖 V1 双集群并集、`f1_circuits_alg`、`stage4_sft`、`stage5_rlvr`、`stage4_clean_qco_cot` 等全部训练分片）执行全量去重，终版 0 重叠、0 内部重复。
- **文件清单**（`cd benchmarks/v2_external && sha256sum -c SHA256SUMS`）：`v2_eval.jsonl`、`v2_eval_hashes.json`、`classical_baselines_v2.json`、`README_v2_dedup_report.md`、`SHA256SUMS`（同步打包为 Release `v2.3.1` 附件 `v2_external_qco_eval.tar.gz`）。
