# `catalog/` — 量子计算原始采集源清单

本目录存放 [`notion_catalog.json`](notion_catalog.json)，它从语料采集元数据同步，并经人工与脚本逐项核验官方 URL、开源协议、下载方式与清洗规则，是整个量子计算语料采集、分级准入与防泄露隔离的单一事实源（Single Source of Truth）。

---

## 一、采集源全景与许可准入策略

[`notion_catalog.json`](notion_catalog.json) 共登记 **45 项**量子计算数据资产（覆盖 **64 个**可解析下载目标），按 `classification` 分为 4 类：

| 分类 (`classification`) | 数量 | 处理与入训策略 |
| :--- | ---: | :--- |
| `included_train`（宽松开源许可） | **31** | 全部纳入训练与增强种子（MIT / Apache-2.0 / BSD / CC-BY-4.0） |
| `ambiguous`（学术研究许可） | **4** | 面向科研训练纳入语料池与增强种子（CC-BY-SA-4.0 / arXiv 非独占；`pennylane_datasets` 已剥离 AGPL-3.0 的 `ketgpt`） |
| `included_eval_isolated`（独立评测基准） | **5** | 全部采集至独立隔离目录 `raw/eval_isolated/`，**严禁入训**，并强制注册至五层防泄露防火墙 |
| `excluded_existing_project`（已有内部资产） | **5** | 不重复外部采集；但其中 `NA-CompBench` 的保留评测族（如 `qwalk`）**仍强制纳入去污染防火墙** |

> **40 个活跃外部数据源** = **35 个可训练来源**（31 个宽松开源 + 4 个学术许可）+ **5 个独立评测隔离基准**。各来源经清洗去污染后的实际保留记录数与精确 Token 规模，参见 [`docs/CORPUS_REPORT_V2.2.md`](../docs/CORPUS_REPORT_V2.2.md) 与 [`manifests/v2_refinement_report.json`](../manifests/v2_refinement_report.json)。

---

## 二、40 个活跃外部数据源明细（按功能大类）

### 1. 量子算法与电路库（10 活跃源：8 宽松开源 + 2 学术许可）

| `source_id` | 官方来源 URL | 许可层级 / 协议 | 默认课程阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- | :--- |
| `nwqbench` | [pnnl/NWQBench](https://github.com/pnnl/NWQBench) | 宽松开源 (`BSD-3-Clause`) | `stage_1_quantum_base` | 标准量子算法 OpenQASM 线路集（QFT、Grover、QPE、VQE 等） |
| `feynman_circuits` | [meamy/feynman](https://github.com/meamy/feynman) | 宽松开源 (`BSD-3-Clause`) | `stage_1_quantum_base` | 可逆算术与 Clifford+T 基准（已剔除 52 个评测 OOD 词干） |
| `mqt_bench` | [munich-quantum-toolkit/bench](https://github.com/munich-quantum-toolkit/bench) | 宽松开源 (`MIT`) | `stage_1_quantum_base` | 跨抽象层量子算法基准（严格剔除保留评测族 `qwalk`） |
| `queko_benchmark` | [qu-tan-um/QUEKO-benchmark](https://github.com/qu-tan-um/QUEKO-benchmark) | 宽松开源 (`BSD-3-Clause`) | `stage_1_quantum_base` | 已知最优深度的路由映射基准（>32K 超长电路隔离至长上下文分片） |
| `supermarq_and_qedc` | [client-superstaq](https://github.com/Infleqtion/client-superstaq)、[QC-App-Oriented-Benchmarks](https://github.com/SRI-International/QC-App-Oriented-Benchmarks) | 宽松开源 (`Apache-2.0`) | `stage_1_quantum_base` | 应用级量子基准与拓扑特征代码 |
| `qaoakit` | [QAOAKit/QAOAKit](https://github.com/QAOAKit/QAOAKit)、[QAOAKit/data](https://github.com/QAOAKit/data) | 宽松开源 (`BSD-2-Clause`) | `stage_2_neutral_atom` | MaxCut 图集合与 QAOA 最优参数先验 |
| `hamlib` | [NERSC HamLib](https://portal.nersc.gov/cfs/m888/dcamps/hamlib/) | 宽松开源 (`CC-BY-4.0`) | `stage_2_neutral_atom` | 凝聚态、量子化学与组合优化哈密顿量及 Trotter 线路 |
| `quspect_arxiv_circuits` | [QuSpect/arxiv-circuits](https://github.com/QuSpect/arxiv-circuits) | 宽松开源 (`CC-BY-4.0 / MIT`) | `stage_3_high_quality_upsample` | 学术论文抽提的规范电路与元信息 |
| `pennylane_datasets` *(学术许可)* | [pennylane.ai/datasets](https://pennylane.ai/datasets/) | 学术许可 (`CC-BY-SA-4.0 / Apache-2.0`) | `stage_1_quantum_base` | 分子量子化学与自旋模型数据（已剔除 AGPL-3.0 的 `ketgpt`） |
| `mnisq_circuits` *(学术许可)* | [MNISQ-quantum-circuit-dataset](https://github.com/FujiiLabCollaboration/MNISQ-quantum-circuit-dataset) | 学术许可 (`CC-BY-SA-4.0`) | `stage_1_quantum_base` | 量子机器学习变分线路结构（已施加采样限额防单源淹没） |

### 2. 编译器与 SDK 源码（9 活跃源：全部宽松开源）

| `source_id` | 官方来源 URL | 协议 | 默认课程阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- | :--- |
| `ibm_qiskit_core` | [Qiskit/qiskit](https://github.com/Qiskit/qiskit) | `Apache-2.0` | `stage_1_quantum_base` | Qiskit 2.x Transpiler Pass、DAGCircuit 与 Rust/Python 编译器 |
| `google_cirq_recirq` | [quantumlib/Cirq](https://github.com/quantumlib/Cirq)、[quantumlib/ReCirq](https://github.com/quantumlib/ReCirq) | `Apache-2.0` | `stage_1_quantum_base` | Cirq 线路构建、噪声模型与实验框架 |
| `google_qualtran` | [quantumlib/Qualtran](https://github.com/quantumlib/Qualtran) | `Apache-2.0` | `stage_1_quantum_base` | 容错量子计算（FTQC）Bloq 与资源估算 |
| `quantinuum_tket_pytket` | [Quantinuum/tket](https://github.com/Quantinuum/tket) | `Apache-2.0` | `stage_1_quantum_base` | TKET / pyTKET 图优化 Pass 与门集重基 |
| `bqskit` | [BQSKit/bqskit](https://github.com/BQSKit/bqskit) | `BSD-3-Clause-LBNL` | `stage_1_quantum_base` | 数值综合与分区编译框架 |
| `pyzx_and_quizx` | [zxcalc/pyzx](https://github.com/zxcalc/pyzx)、[zxcalc/quizx](https://github.com/zxcalc/quizx) | `Apache-2.0` | `stage_1_quantum_base` | ZX-Calculus 图形化约简与相位多项式优化 |
| `originq_qpanda2_qpanda3` | [QPanda-2](https://github.com/OriginQ/QPanda-2)、[QPanda3-doc](https://github.com/OriginQ/QPanda3-doc)、[pyqpanda3-skill](https://github.com/OriginQ/pyqpanda3-skill)、[pyqpanda-algorithm](https://github.com/OriginQ/pyqpanda-algorithm) | `Apache-2.0` | `stage_1_quantum_base` | 本源量子 QPanda 2/3 C++/Python SDK |
| `qudoor_qutrunk` | [qudoor/qutrunk](https://github.com/qudoor/qutrunk) | `Apache-2.0` | `stage_1_quantum_base` | 启科 QuTrunk 中文量子编程接口与示例 |
| `openqasm3_and_qir_spec` | [openqasm/openqasm](https://github.com/openqasm/openqasm)、[qir-alliance/qir-spec](https://github.com/qir-alliance/qir-spec) | `Apache-2.0 / MIT` | `stage_3_high_quality_upsample` | OpenQASM 3.0 语言规范与 LLVM-QIR 规范 |

### 3. 中性原子编译与脉冲硬件（7 活跃源：全部宽松开源）

| `source_id` | 官方来源 URL | 协议 | 默认课程阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- | :--- |
| `pasqal_pulser` | [pasqal-io/Pulser](https://github.com/pasqal-io/Pulser) | `Apache-2.0` | `stage_2_neutral_atom` | 脉冲级中性原子 Rydberg 仿真、寄存器几何与波形控制 |
| `quera_bloqade_kirin` | [bloqade](https://github.com/QuEraComputing/bloqade)、[bloqade-circuit](https://github.com/QuEraComputing/bloqade-circuit)、[kirin](https://github.com/QuEraComputing/kirin)、[bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes) | `Apache-2.0 WITH LLVM-exception` | `stage_3_high_quality_upsample` | QuEra Bloqade / Kirin 编译器 IR 与模拟/数字混合编程 |
| `mqt_qmap` | [munich-quantum-toolkit/qmap](https://github.com/munich-quantum-toolkit/qmap) | `MIT` | `stage_3_high_quality_upsample` | SMT/启发式中性原子比特映射与原子穿梭代价建模 |
| `dasatom` | [Huangyunqi/DasAtom](https://github.com/Huangyunqi/DasAtom) | `BSD-3-Clause` | `stage_2_neutral_atom` | DasAtom 分治原子阵列重排编译 |
| `baqis_zap` | [BAQIS-Quantum/neutral-atom-compilation](https://github.com/BAQIS-Quantum/neutral-atom-compilation) | `MIT` | `stage_2_neutral_atom` | 中性原子分区与映射编译代码及电路基准 |
| `ucla_vast_zac` | [UCLA-VAST/ZAC](https://github.com/UCLA-VAST/ZAC) | `BSD-3-Clause` | `stage_2_neutral_atom` | ZAC 区带架构编译与硬件配置（已剥离运行耗时日志） |
| `ucla_vast_enola` | [UCLA-VAST/Enola](https://github.com/UCLA-VAST/Enola) | `BSD-3-Clause` | `stage_2_neutral_atom` | Enola 中性原子并行重配置编译算法 |

### 4. 等价验证与仿真器（2 活跃源：全部宽松开源）

| `source_id` | 官方来源 URL | 协议 | 默认课程阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- | :--- |
| `mqt_qcec` | [munich-quantum-toolkit/qcec](https://github.com/munich-quantum-toolkit/qcec) | `MIT` | `tool_verification_and_stage_1` | 决策图（DD）与 ZX-Calculus 电路形式化等价性验证器 |
| `stim_and_qiskit_aer` | [quantumlib/Stim](https://github.com/quantumlib/Stim)、[Qiskit/qiskit-aer](https://github.com/Qiskit/qiskit-aer) | `Apache-2.0` | `tool_verification_and_stage_1` | Stim 稳定子/QEC 高速仿真与 Qiskit Aer 态矢/噪声仿真器 |

### 5. 论文、教材与专业问答（7 活跃源：5 宽松开源 + 2 学术许可）

| `source_id` | 官方来源 URL | 许可层级 / 协议 | 默认课程阶段 (`stage_tag`) | 核心内容 |
| :--- | :--- | :--- | :--- | :--- |
| `qiskit_transpiler_migration_docs` | [Qiskit/documentation](https://github.com/Qiskit/documentation) | 宽松开源 (`Apache-2.0`) | `stage_3_high_quality_upsample` | Qiskit 1.x → 2.x 官方迁移与编译指南（已剥离 0.x 旧发行注记） |
| `pennylane_official_demos` | [PennyLaneAI/demos](https://github.com/PennyLaneAI/demos) | 宽松开源 (`Apache-2.0`) | `stage_3_high_quality_upsample` | 量子化学、变分算法与可微编译官方教程 |
| `qiskit_textbook_and_quantumkatas` | [microsoft/QuantumKatas](https://github.com/microsoft/QuantumKatas)、[Qiskit/textbook](https://github.com/Qiskit/textbook) | 宽松开源 (`MIT / Apache-2.0`) | `stage_1_quantum_base` | 量子计算教材推导与编程练习 |
| `deepmind_formal_quantum` | [google-deepmind/formal-quantum-computation](https://github.com/google-deepmind/formal-quantum-computation) | 宽松开源 (`Apache-2.0`) | `stage_1_quantum_base` | Lean 4 量子信息形式化定理证明 |
| `neura_parse_quantum_v3_1_0` | [HF: Neura-parse/quantum-compilation-and-programming](https://huggingface.co/datasets/Neura-parse/quantum-compilation-and-programming) | 宽松开源 (`CC-BY-4.0`) | `stage_1_quantum_base` | 精筛概念卡（已隔离 53,846 条低质解析噪声） |
| `quantum_computing_stackexchange` *(学术许可)* | [Archive.org QCSE](https://archive.org/download/stackexchange/quantumcomputing.stackexchange.com.7z) | 学术许可 (`CC-BY-SA-4.0`) | `stage_1_quantum_base` | Quantum Computing StackExchange 高分问答（Archive.org 镜像） |
| `arxiv_quant_ph_compilation_papers` *(学术许可)* | [arXiv Export API](https://export.arxiv.org/api/query) | 学术许可 (`arXiv / CC-BY-4.0`) | `stage_1_quantum_base` | 量子编译、中性原子调度与 Clifford+T 学术论文（已去排版噪声保留公式） |

### 6. 独立评测隔离基准（5 活跃源：`eval_only_isolated`，严禁入训）

| `source_id` | 官方来源 URL | 协议 | 隔离目录 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `qcircuitbench` | [EstelYang/QCircuitBench](https://github.com/EstelYang/QCircuitBench) | `MIT` | `raw/eval_isolated/qcircuitbench` | 量子电路设计基准（常规题集与超大规模压力子集分桶存放） |
| `general_antiforgetting_eval_suite` | [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)、[HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus)、[LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite)、[IFEval](https://huggingface.co/datasets/google/IFEval) | `MIT / Apache-2.0 / CC` | `raw/eval_isolated/general_antiforgetting_eval_suite` | 通用能力防遗忘对照评测基准 |
| `qiskit_humaneval` | [qiskit-human-eval](https://github.com/qiskit-community/qiskit-human-eval)、[HF](https://huggingface.co/datasets/Qiskit/qiskit_humaneval) | `Apache-2.0` | `raw/eval_isolated/qiskit_humaneval` | Qiskit 代码生成评测集 |
| `quantum_api_drift` | [HF: arasyi/quantum-api-drift](https://huggingface.co/datasets/arasyi/quantum-api-drift)、[GitHub](https://github.com/arasyi/quantum-api-drift) | `Apache-2.0` | `raw/eval_isolated/quantum_api_drift` | Qiskit 1.x → 2.x API 迁移漂移评测集 |
| `quanbench_plus` | [JawadKotaichh/quanbench-plus](https://github.com/JawadKotaichh/quanbench-plus) | `MIT` | `raw/eval_isolated/quanbench_plus` | 跨 Qiskit / PennyLane / Cirq 三框架对齐评测题 |

### 7. 已排除的内部已有资产（5 项，`excluded_existing_project`）

`existing_project_na_verifier_v2`、`existing_project_na_compbench`（其保留评测族 `qwalk` 仍强制参与去污染）、`existing_project_task_ir_82k`、`existing_project_train_pool_8743`、`existing_project_f1_phase_derivation_60k`。

---

## 三、清单结构与消费入口

- `notion_source` / `collection_policy` / `summary`：记录采集时间、隔离与去污染原则、学术许可审核说明、45 项分类汇总、体积估算及已核验的 URL 重定向处置记录。
- `entries[]`：每项包含 `source_id`、`classification`、`split_role`、`license_tier`、`download_targets[]`（含 `git_clone` / 归档下载参数与 HTTP 探测状态）和 `cleaning_rules[]`。
- 消费入口：[`pipeline/run_pipeline.py`](../pipeline/run_pipeline.py) 与 [`pipeline/source_adapters.py`](../pipeline/source_adapters.py) 读取本目录配置执行采集解析、分桶与去污染索引构建。
