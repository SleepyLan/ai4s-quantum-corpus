# `catalog/` — 量子语料采集源清单

本目录存放 [`notion_catalog.json`](notion_catalog.json)，它从 Notion「语料与数据集采集库」同步并经人工与脚本逐项核验 URL、许可证、下载方式与清洗规则，是整个 AI4S 量子语料采集与去污染流程的单一事实源（Single Source of Truth）。

---

## 一、资产全景与 V2.2 许可准入策略

[`notion_catalog.json`](notion_catalog.json) 共登记 **45 项**量子数据资产（覆盖 **64 个**可解析下载目标），按 `classification` 分为 4 类：

| 分类 (`classification`) | 数量 | V2.2 处理策略 |
| :--- | ---: | :--- |
| `included_train`（Tier-1 宽松许可） | **31** | 全部入训（MIT / Apache-2.0 / BSD / CC-BY-4.0） |
| `ambiguous`（Tier-2 科研许可） | **4** | **V2.2 面向学术研究整合纳入训练与增强种子**（CC-BY-SA-4.0 / arXiv 非独占；`pennylane_datasets` 剔除 AGPL-3.0 的 `ketgpt`） |
| `included_eval_isolated`（F6 评测隔离） | **5** | 全部采集至 `raw/eval_isolated/`，**严禁入训**，并强制注册至五层防泄露防火墙 |
| `excluded_existing_project`（项目已有资产） | **5** | 不重复外采；但其中 `NA-CompBench` 的保留评测族（如 H01 `qwalk`）**仍强制纳入去污染规则** |

> **40 个活跃外部量子源** = **35 个可训练源**（31 Tier-1 + 4 Tier-2）+ **5 个评测隔离源**（F6）。关于 V2.2 实际清洗落盘后的逐源记录数、Token 规模与清洗漏斗，请参见 [`docs/CORPUS_REPORT_V2.2.md`](../docs/CORPUS_REPORT_V2.2.md) 与 [`manifests/v2_refinement_report.json`](../manifests/v2_refinement_report.json)。

---

## 二、40 个活跃数据源明细（按 `notion_properties.功能分类` F1–F6）

### F1｜量子线路与算法库（10 活跃源：8 Tier-1 + 2 Tier-2）

| `source_id` | 许可分层 / 协议 | 推荐阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- |
| `nwqbench` | Tier-1 (`BSD-3-Clause`) | `stage_1_quantum_base` | 标准量子算法 OpenQASM 线路集（QFT、Grover、QPE、VQE 等） |
| `feynman_circuits` | Tier-1 (`BSD-3-Clause`) | `stage_1_quantum_base` | 可逆算术与 Clifford+T 基准（V2.2 已剔除 52 个评测 OOD 词干） |
| `mqt_bench` | Tier-1 (`MIT`) | `stage_1_quantum_base` | 跨抽象层量子算法基准（严格剔除 holdout `qwalk`） |
| `queko_benchmark` | Tier-1 (`BSD-3-Clause`) | `stage_1_quantum_base` | 已知最优深度的路由映射基准（>32K 超长电路隔离至 `long_ctx`） |
| `supermarq_and_qedc` | Tier-1 (`Apache-2.0`) | `stage_1_quantum_base` | 应用级量子基准与拓扑特征代码 |
| `qaoakit` | Tier-1 (`BSD-2-Clause`) | `stage_2_neutral_atom` | MaxCut 图集合与 QAOA 最优参数先验 |
| `hamlib` | Tier-1 (`CC-BY-4.0`) | `stage_2_neutral_atom` | 凝聚态、量子化学与组合优化哈密顿量及 Trotter 线路 |
| `quspect_arxiv_circuits` | Tier-1 (`CC-BY-4.0 / MIT`) | `stage_3_high_quality_upsample` | 论文抽提的规范电路与元信息 |
| `pennylane_datasets` *(Tier-2)* | Tier-2 (`CC-BY-SA-4.0 / Apache-2.0`) | `stage_1_quantum_base` | 分子量子化学与自旋模型数据（剔除 AGPL-3.0 `ketgpt`） |
| `mnisq_circuits` *(Tier-2)* | Tier-2 (`CC-BY-SA-4.0`) | `stage_1_quantum_base` | QML 变分线路结构（采样限额防淹没） |

### F2｜通用编译与 IR 框架（9 活跃源：全 Tier-1）

| `source_id` | 协议 | 推荐阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- |
| `ibm_qiskit_core` | `Apache-2.0` | `stage_1_quantum_base` | Qiskit 2.x Transpiler Pass、DAGCircuit 与 Rust/Python 编译器 |
| `google_cirq_recirq` | `Apache-2.0` | `stage_1_quantum_base` | Cirq 线路构建、噪声模型与实验框架 |
| `google_qualtran` | `Apache-2.0` | `stage_1_quantum_base` | 容错量子计算（FTQC）Bloq 与资源估算 |
| `quantinuum_tket_pytket` | `Apache-2.0` | `stage_1_quantum_base` | TKET / pyTKET 图优化 Pass 与门集重基 |
| `bqskit` | `BSD-3-Clause-LBNL` | `stage_1_quantum_base` | 数值综合与分区编译框架 |
| `pyzx_and_quizx` | `Apache-2.0` | `stage_1_quantum_base` | ZX-Calculus 图形化约简与相位多项式优化 |
| `originq_qpanda2_qpanda3` | `Apache-2.0` | `stage_1_quantum_base` | 本源量子 QPanda 2/3 C++/Python SDK |
| `qudoor_qutrunk` | `Apache-2.0` | `stage_1_quantum_base` | 启科 QuTrunk 中文量子编程接口与示例 |
| `openqasm3_and_qir_spec` | `Apache-2.0 / MIT` | `stage_3_high_quality_upsample` | OpenQASM 3.0 语言规范与 LLVM-QIR 规范 |

### F3｜中性原子硬件与调度（7 活跃源：全 Tier-1）

| `source_id` | 协议 | 推荐阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- |
| `pasqal_pulser` | `Apache-2.0` | `stage_2_neutral_atom` | 脉冲级中性原子 Rydberg 仿真、寄存器几何与波形控制（F3-B） |
| `quera_bloqade_kirin` | `Apache-2.0 WITH LLVM-exception` | `stage_3_high_quality_upsample` | QuEra Bloqade / Kirin 编译器 IR 与模拟/数字混合编程 |
| `mqt_qmap` | `MIT` | `stage_3_high_quality_upsample` | SMT/启发式中性原子比特映射与原子穿梭代价建模 |
| `dasatom` | `BSD-3-Clause` | `stage_2_neutral_atom` | DasAtom 分治原子阵列重排编译 |
| `baqis_zap` | `MIT` | `stage_2_neutral_atom` | 中性原子分区与映射编译代码及电路基准 |
| `ucla_vast_zac` | `BSD-3-Clause` | `stage_2_neutral_atom` | ZAC 区带架构编译与硬件配置（V2.2 已剥离运行耗时日志） |
| `ucla_vast_enola` | `BSD-3-Clause` | `stage_2_neutral_atom` | Enola 中性原子并行重配置编译算法 |

### F4｜等价验证与测试工具（2 活跃源：全 Tier-1）

| `source_id` | 协议 | 推荐阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- |
| `mqt_qcec` | `MIT` | `tool_verification_and_stage_1` | 决策图（DD）与 ZX-Calculus 电路形式化等价性验证器 |
| `stim_and_qiskit_aer` | `Apache-2.0` | `tool_verification_and_stage_1` | Stim 稳定子/QEC 高速仿真与 Qiskit Aer 态矢/噪声仿真器 |

### F5｜手册教程与论文语料（7 活跃源：5 Tier-1 + 2 Tier-2）

| `source_id` | 许可分层 / 协议 | 推荐阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- |
| `qiskit_transpiler_migration_docs` | Tier-1 (`Apache-2.0`) | `stage_3_high_quality_upsample` | Qiskit 1.x → 2.x 官方迁移与编译指南（V2.2 已清净 0.x 旧发行注记） |
| `pennylane_official_demos` | Tier-1 (`Apache-2.0`) | `stage_3_high_quality_upsample` | 量子化学、变分算法与可微编译官方教程 |
| `qiskit_textbook_and_quantumkatas` | Tier-1 (`MIT / Apache-2.0`) | `stage_1_quantum_base` | 量子计算教材推导与编程练习 |
| `deepmind_formal_quantum` | Tier-1 (`Apache-2.0`) | `stage_1_quantum_base` | Lean 4 量子信息形式化定理证明 |
| `neura_parse_quantum_v3_1_0` | Tier-1 (`CC-BY-4.0`) | `stage_1_quantum_base` | 精筛概念卡（V2.2 隔离了 53,846 条低质解析噪声） |
| `quantum_computing_stackexchange` *(Tier-2)* | Tier-2 (`CC-BY-SA-4.0`) | `stage_1_quantum_base` | Quantum Computing StackExchange 高分问答（Archive.org 镜像） |
| `arxiv_quant_ph_compilation_papers` *(Tier-2)* | Tier-2 (`arXiv / CC-BY-4.0`) | `stage_1_quantum_base` | 量子编译、中性原子调度与 Clifford+T 学术论文（已去排版噪声留公式） |

### F6｜评测 Benchmark（5 活跃源：`eval_only_isolated`，严禁入训）

| `source_id` | 协议 | 落盘目录 | 说明 |
| :--- | :--- | :--- | :--- |
| `qcircuitbench` | `MIT` | `raw/eval_isolated/qcircuitbench` | 量子电路设计基准（V2.2 拆分常规与 stress 子集） |
| `general_antiforgetting_eval_suite` | `MIT / Apache-2.0 / CC` | `raw/eval_isolated/general_antiforgetting_eval_suite` | 通用防遗忘对照评测基准 |
| `qiskit_humaneval` | `Apache-2.0` | `raw/eval_isolated/qiskit_humaneval` | Qiskit 代码生成评测集 |
| `quantum_api_drift` | `Apache-2.0` | `raw/eval_isolated/quantum_api_drift` | Qiskit 1.x → 2.x API 迁移漂移评测集 |
| `quanbench_plus` | `MIT` | `raw/eval_isolated/quanbench_plus` | 跨 Qiskit / PennyLane / Cirq 三框架对齐评测题 |

### 已排除的项目自有资产（5 项，`excluded_existing_project`）

`existing_project_na_verifier_v2`（F4）、`existing_project_na_compbench`（F6，其 holdout `qwalk` 仍参与去污染）、`existing_project_task_ir_82k`（F1）、`existing_project_train_pool_8743`（F1）、`existing_project_f1_phase_derivation_60k`（F1）。

---

## 三、清单结构与上游消费方式

- `notion_source` / `collection_policy` / `summary`：记录采集时间、隔离与去污染原则、Tier-2 审核说明、45 项分类汇总、体积估算及 8 项已核验 URL 重定向/异常处置记录。
- `entries[]`：每项包含 `source_id`、`classification`、`split_role`、`license_tier`、`download_targets[]`（含 `git_clone` / 归档下载参数与 HTTP 探测状态）和 `cleaning_rules[]`。
- 消费入口：[`pipeline/run_pipeline.py`](../pipeline/run_pipeline.py) 与 [`pipeline/source_adapters.py`](../pipeline/source_adapters.py) 读取本目录配置执行采集解析、分桶与去污染索引构建。
