# Held-Out Quantum Benchmarks (`benchmarks/`)

本目录统一归档与 `ai4s_corpus_v2_3` 训练语料**严格零泄露隔离**的评测基准与审计清单（**全部基准严禁用于任何阶段的 CPT / SFT / RLVR / 合成训练**）：

- **7 套商业宽松许可 / 原创净室基准（完整入库）**：`v1`（206）、`v2_external`（121）、`irreducible_100`（100）、`long_stress_50`（50，含 34 条 net-new）、`hamsim_vqe`（96）、`rosetta_na`（170）、`zh_qiskit_exec`（227 对 EN↔ZH / 187 去重唯一）。
- **3 套外部受限基准（`CC-BY-NC-SA` / `HF-gated`，仅归档审计报告，零原始题目入库）**：[`external_nc_eval_reports/`](external_nc_eval_reports/README.md)（覆盖 `QuantumBench` 769、`UGPhysics-QM` 200 对 = 400、`GPQA Diamond` 198）。

---

## 一、统一评测基准总表（Unified Held-Out Benchmarks）

| 基准目录 / 名称 | 任务领域 | 规模（N） | 许可与归档策略 | 核心验证 / 零泄露认证 | 归档路径 / 附件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[`v1/`](v1/README.md)** | 离散 Clifford+T 电路优化（Suites A/B/C） | **`206`**（`191` 可化简 / `15` 不可化简；`3–15q, 15–280g`） | 原创合成 + 公开标准库（完整归档） | 5 编译器 `1,030/1,030` 精确等价验证；与 V2 及训练集 `0` 重叠 | `benchmarks/v1/` · `v1_qco_eval.tar.gz` |
| **[`v2_external/`](v2_external/README_v2_dedup_report.md)** | 外部 OOD 离散 Clifford+T 优化（Suites D/E/F） | **`121`**（`115` 可化简 / `6` 不可化简；`4–16q, 15–393g`） | 公开标准库 + LuWu 物理套件（完整归档） | 扫描 `103,814` 规范 / `101,559` 重标哈希 `0` 重叠；5 编译器 `605/605` 精确等价 | `benchmarks/v2_external/` · `v2_external_qco_eval.tar.gz` |
| **[`irreducible_100/`](irreducible_100/README.md)** | 非平凡 Clifford+T 不可约不动点（Exact V-L2） | **`100`**（100% 5-编译器不动点；`4–10q, 15–120g, T≥4`） | 原创程序合成 / 净室（完整归档） | Exact V-L2 稠密酉矩阵零近似校验；扫描 `124,389` 哈希 `0` 重叠 | `benchmarks/irreducible_100/` · `capability_eval_benchmarks_v2.3.1.tar.gz` |
| **[`long_stress_50/`](long_stress_50/README.md)** | 长线路迭代窗口压测（`200–800g`） | **`50`**（**`34` net-new** `400–800g` + `16` 复用 V2 `200–393g`；`10–16q`） | 原创净室 + V2 长线路切片（完整归档） | `34` 条 net-new 扫描 `124,489` 哈希 `0` 重叠；170 次经典编译全通过（`exact_unitary` + `mqt_qcec`） | `benchmarks/long_stress_50/` · `capability_eval_benchmarks_v2.3.1.tar.gz` |
| **[`hamsim_vqe/`](hamsim_vqe/README.md)** | 哈密顿量 Trotter / 防作弊 VQE / 加权 QAOA / PennyLane 数值对齐 | **`96`**（`7A` 36 + `7B` 36 + `7C` 24；`4–8q`） | 原创程序合成 / 净室（完整归档） | 扫描 `22,958` 语料记录 `0` 重叠；参考金标 `96/96` PASS、6 组对抗作弊 `576/576` 拦截 | `benchmarks/hamsim_vqe/` · `capability_eval_benchmarks_v2.3.1.tar.gz` |
| **[`rosetta_na/`](rosetta_na/README.md)** | 跨方言 Rosetta 互译 + 中性原子原生编译 / 2D AOD 物理约束 + IBM OOD 探针 | **`170`**（`na_forward_cz` 60 + `na_physics` 30 + `rosetta` 60 + `ibm_ood` 20；`2–8q`） | 原创净室（完整归档） | 跨 11 源全量指纹 `0` 重叠；`chat`/`fewshot` 参考金标 `170/170` PASS、作弊 `0/170` | `benchmarks/rosetta_na/` · `capability_eval_benchmarks_v2.3.1.tar.gz` |
| **[`zh_qiskit_exec/`](zh_qiskit_exec/README.md)** | 中英平行纯 Qiskit `2.6.3` / PennyLane `0.45.1` 执行基准（`Δ_ZH-EN`） | **`227`**（`187` 去重唯一：QH-hard 93 + QAD-v2 50 + QB+ Qiskit 42 + QB+ PL 42） | **经审计全宽松许可**：`qiskit_humaneval` **Apache-2.0**、`quanbench_plus` **MIT**、`quantum_api_drift` **Apache-2.0**（完整归档） | 源自已隔离 `base/eval_isolated/`；`sczc457` 隔离沙箱参考金标 `227/227` PASS，`pass` 与空电路作弊均 `0/227` | `benchmarks/zh_qiskit_exec/` · `capability_eval_benchmarks_v2.3.1.tar.gz` |
| **[`QuantumBench`](external_nc_eval_reports/README.md)** | 8 选 1 量子科学 MCQ（`A–H`） | **`769`**（**`358`** 核心量子；**`763`** 13-gram Clean） | **`CC-BY-NC-SA-eval-only`**（**仅归档审计报告，零原始题目**） | 4 分片 13-gram 审计：`763/769`（`99.22%`）干净，`352/358` 核心量子干净 | `benchmarks/external_nc_eval_reports/`（本地经 `qco-scaling-lab` 拉取） |
| **[`UGPhysics-QM`](external_nc_eval_reports/README.md)** | 双语平行量子力学符号推导（EN+ZH） | **`400`**（`200` 对 EN+ZH；**`398`** 13-gram Clean） | **`CC-BY-NC-SA-4.0-eval-only`**（**仅归档审计报告，零原始题目**） | 6 分片 13-gram 审计：`398/400`（`99.50%`）干净；SymPy 参考金标 `400/400` PASS、作弊 `0/1,600` | `benchmarks/external_nc_eval_reports/`（本地经 `qco-scaling-lab` 拉取） |
| **[`GPQA Diamond`](external_nc_eval_reports/README.md)** | 研究生级科学 4 选 1 MCQ（`A–D`） | **`198`**（**`86`** Physics + `93` Chem + `19` Bio） | **`HF-gated`**（**零原始题目入库**，需 `HF_TOKEN` 本地认证拉取） | 按需经 `qco.eval_gpqa_diamond --fetch` 本地拉取 | `benchmarks/external_nc_eval_reports/README.md` |

> **Companion Release Tarball**：上述 5 套新增宽松许可能力评测集（`irreducible_100`、`long_stress_50`、`hamsim_vqe`、`rosetta_na`、`zh_qiskit_exec`）同步打包为 GitHub Release `v2.3.1` 附件 **`capability_eval_benchmarks_v2.3.1.tar.gz`**（`349,873 B` / `342 KB`，SHA-256 `86a3a28fef501315d70ee7d3f2ea7b4c5c3cb925e4a50daefd15b7eafdebae21`，严格零 NC / 门控数据）。

---

## 二、联合防泄露哈希黑名单（Combined Anti-Leakage Hash Blacklist）

所有后续 CPT / SFT / RLVR 数据加载、合成与导出脚本的 `--eval_hashes`（如 `qco.eval_hashes.load_eval_hash_sets()`）必须联合加载以下 **6 份防泄露哈希黑名单**（外加 `base/eval_isolated/` 针对 `zh_qiskit_exec` 上游 3 源的文本/代码 13-gram 与函数签名隔离索引）：

| 黑名单文件 | 所属基准 | `canonical_hash` 数 | `relabel_hash` 数 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| `benchmarks/v1/eval_hashes.json` | V1 QCO（Suites A/B/C） | `206` | `206` | 权威锁定 Clifford+T 电路指纹 |
| `benchmarks/v2_external/v2_eval_hashes.json` | V2 External OOD（Suites D/E/F） | `121` | `121` | 与 V1 重叠为 `0` |
| `benchmarks/irreducible_100/irreducible_100_hashes.json` | Irreducible-100（Exact V-L2） | `100` | `100` | 与 V1/V2 重叠均为 `0` |
| `benchmarks/long_stress_50/long_stress_50_hashes.json` | Long-Stress-50（`200–800g`） | `50`（`34` net-new） | `50`（`34` net-new） | 含 `16` 条预设复用 V2 长线路，其余 `34` 条与全部套件 `0` 重叠 |
| **QCO 四套合计（去重并集）** | **全部离散 Clifford+T QCO 基准** | **`461`** | **`461`** | 统一门集 `{h, s, sdg, t, tdg, x, y, z, cx, cz}` 与代价 `J = 10*N_T + 5*N_2Q + 1*N_1Q` |
| `benchmarks/hamsim_vqe/hamsim_vqe_hashes.json` | HamSim-VQE-Bench | `96` | `96` | 哈密顿量 Pauli 项规范哈希 + 置换/尺度不变重标哈希 |
| `benchmarks/rosetta_na/rosetta_na_hashes.json` | Rosetta + NA-Native-Bench | `479` | `479` | 另含 WL-DAG / `norm_seq` / skeleton / 16g 窗口及 2D 物理题指纹 |
| **全量六份合计（去重并集）** | **全部结构化电路 / 哈密顿量基准** | **`1,036`** | **`1,036`** | 除预设 V2×Long50 16 条复用外，其余跨套件两两重叠均为 **`0`** |

---

## 三、分套件说明与完整性校验

1. **[`v1/`](v1/README.md)** — V1 权威锁定量子线路优化评测集（206 条，Suites A/B/C；`sczc457` 唯一快照，`v1_eval.jsonl` SHA-256 `54a267c7...`）。
2. **[`v2_external/`](v2_external/README_v2_dedup_report.md)** — V2 权威外部 OOD 量子线路优化评测集（121 条，Suites D/E/F：`meamy/feynman`、`VOQC/Nam`、`RevLib`、`pnnl/QASMBench`、`LuWu`）。
3. **[`irreducible_100/`](irreducible_100/README.md)** — 非平凡 Clifford+T 不可约精确不动点评测集（100 条，Exact V-L2 校验，`4–10q`、`15–120g`、`T≥4`，专测过度改写/幻觉与不可约守恒）。
4. **[`long_stress_50/`](long_stress_50/README.md)** — 长线路迭代窗口压测集（50 条，`10–16q`、`206–770g`，含 34 条 net-new `400–800g` 与 16 条复用 V2 `200–393g`）。
5. **[`hamsim_vqe/`](hamsim_vqe/README.md)** — 哈密顿量模拟（7A Lie/Suzuki-Trotter 36）、防作弊变分 VQE（7B 36）、加权 MaxCut QAOA 与 PennyLane 数值等价（7C 24）基准（共 96 题）。
6. **[`rosetta_na/`](rosetta_na/README.md)** — 跨方言 Rosetta 互译（60）、中性原子原生 `{cz, rx, ry, rz}` 编译（60）、2D Rydberg 阻塞/AOD 调度约束（30）与 IBM `{cz, sx, rz}` OOD 探针（20）（共 170 题）。
7. **[`zh_qiskit_exec/`](zh_qiskit_exec/README.md)** — 中英平行纯 Qiskit `2.6.3` / PennyLane `0.45.1` 执行基准（227 对 / 187 唯一；上游三源均为 `Apache-2.0` / `MIT` 商业宽松许可）。
8. **[`external_nc_eval_reports/`](external_nc_eval_reports/README.md)** — `QuantumBench`、`UGPhysics-QM`、`GPQA Diamond` 三套 `CC-BY-NC-SA` / `HF-gated` 外部受限评测集的去污染/验证审计报告与 `qco-scaling-lab` 本地拉取指南（零原始题目）。

一键校验全部 8 个子目录的 `SHA256SUMS`：

```bash
# macOS
for d in benchmarks/*/; do (cd "$d" && shasum -a 256 -c SHA256SUMS); done

# Linux
for d in benchmarks/*/; do (cd "$d" && sha256sum -c SHA256SUMS); done
```
