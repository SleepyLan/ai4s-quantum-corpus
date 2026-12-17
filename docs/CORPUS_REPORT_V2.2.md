# AI4S 量子计算与中性原子编译语料库 — 技术报告

> **发布标签**：`v2.3.1`（`2026-12-17`）  
> **精确词元口径**：全量使用 `Qwen3-1.7B/tokenizer.json` 实测校准（守恒误差 `Δ=0`）  
> **核心质量保证**：清洗守恒误差 `Δ=0`｜Python AST 语法错误 `0`（全检 `48,122` 个代码块）｜Qiskit `2.6.3` / PennyLane `0.45.1` 实时沙箱 `9,580/9,580` 全通过｜白盒 SFT 黑盒跳转/纯摘要/原样复制/格式错位/评测泄露 **`0`**（`norm_lev ≤ 0.55`）｜Stage 5 RLVR 全部 `2,381/2,381` V-Code 题自带实盘防作弊 `test_harness`（100% 真值通过、100% 拒收 `pass`）｜五层评测防火墙（含 OpenQASM `u2/u3` 门展开）`0` 泄露｜跨阶段最高重复轮次 **`3.215× ≤ 4.0×`**

---

## 一、语料库全景总盘

本语料库面向 **Scaling AI for Science（量子计算、量子电路优化、中性原子编译）** 学术研究模型训练闭环（`Qwen3-1.7B / 4B / 8B`，覆盖继续预训练 CPT → 紧凑思维链微调 CoT-SFT → 可验证强化学习 RLVR），系统整合了开源宽松许可（MIT / Apache-2.0 / BSD / CC-BY-4.0）与学术研究许可（CC-BY-SA-4.0 / arXiv 非独占许可）的高质量量子数据集。

![Corpus Scale & Composition Overview](figures/01_v2_2_corpus_overview.svg)

| 语料板块 | 分片数 | 记录数 | **精确 Qwen3 Tokens** | 压缩体积 | 训练角色与准入政策 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1. 基础真实语料（开源宽松许可）** | 9 | 21,199 | **71,566,514** | 34.1 MB | 继续预训练全阶段主干（已清除全部 7 条 `u2/u3` DJ 评测碰撞） |
| **2. 基础真实语料（学术研究许可）** | 4 | 10,524 | **62,346,274** | 26.5 MB | 继续预训练 + 增强种子源 |
| **3. 超长电路隔离桶（>32K）** | 1 | 331 | **69,411,032** | 11.2 MB | 仅在 32K 退火阶段限额（≤4.2% 领域比）引入，防短窗截断 |
| **4. 形式化与沙箱验证合成集** | 5 | 75,691 | **83,875,195** | 37.5 MB | CPT / 白盒 CoT-SFT / RLVR 推演、互译与编译知识增强 |
| **小计｜领域可训练池** | **19** | **107,745** | **287,199,015** | **109.3 MB** | 量子计算与中性原子编译核心底座 |
| **5. 通用防遗忘回放集（代码/数学/STEM/指令）** | 4 | 198,091 | **192,166,223** | 251.0 MB | CPT 回放 `187.92M` + SFT 回放 `4.25M` |
| **合计｜全量可训练总盘** | **23** | **305,836** | **479,365,238** | **360.3 MB** | 支撑多尺度模型完整训练闭环 |
| **6. LLM 文本改写消融集（默认关闭）** | 1 | 843 | 471,291 | 4.9 MB | 独立隔离于 `synthetic_ablation/`，仅作 A/B 消融对照 |
| **7. 独立评测隔离池（含超长压测）** | 6 | 44,046 | 29,630,055 | 10.9 MB | **严禁入训**，用于评测与防泄露防火墙索引 |
| **8. 清洗隔离归档（`quarantine_v2/`）** | 15 | 79,723 | 108,816,750 (est) | 41.0 MB | **严禁入训**，留存可追溯审计（守恒误差 `Δ=0`，含 `v2_decontam` 76 条） |
| **9. 后训练即训导出（`exports/`）** | 11 | 统一 SFT `29,029` / RLVR `32,959` | 派生自合成集 | 49.5 MB (`.tar.zst`) | 直接对接下游 CoT-SFT 与 RLVR（含 `phase0 <20g` 独立拆分与 2,381 实盘防作弊 V-Code） |

> 完整分片统计见 [`manifests/tables/v2_2_shards_summary.csv`](../manifests/tables/v2_2_shards_summary.csv) 与 [`manifests/v2_package_summary.json`](../manifests/v2_package_summary.json)。

---

## 二、全量数据来源明细（40 原始源 + 6 类合成集 + 4 个通用回放源）

### 2.1 真实可训练数据源（35 个开源与学术源，按学科功能分类）

#### （1）量子算法、路由基准与哈密顿量（9 源）
| 数据源标识 (`source_id`) | 官方来源 URL | 对应分片 | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 提供的知识与能力 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `queko_benchmark` | [qu-tan-um/QUEKO-benchmark](https://github.com/qu-tan-um/QUEKO-benchmark) | `f1_routing` + `long_ctx` | 890 | 23.69M | `2,790 / 135,076 / 173,664` | 已知最优深度的路由映射基准（>32K 已单独隔离） |
| `hamlib` | [NERSC HamLib](https://portal.nersc.gov/cfs/m888/dcamps/hamlib/) | `f1_hamiltonians` | 5,363 | 22.62M | `2,238 / 11,573 / 13,802` | 凝聚态、量子化学与组合优化 Pauli 哈密顿量及 Trotter 线路 |
| `mnisq_circuits` *(学术许可)* | [MNISQ-quantum-circuit-dataset](https://github.com/FujiiLabCollaboration/MNISQ-quantum-circuit-dataset) | `t2/f1_routing` | 2,100 | 18.31M | `7,540 / 15,013 / 15,566` | 量子机器学习（QML）变分线路（已控低权防淹没） |
| `feynman_circuits` | [meamy/feynman](https://github.com/meamy/feynman) | `f1_alg` + `long_ctx` | 21 | 4.12M | `6,474 / 1.18M / 1.53M` | 算术与 Clifford+T 优化基准（已排除 52 个评测 OOD 电路族） |
| `nwqbench` | [pnnl/NWQBench](https://github.com/pnnl/NWQBench) | `f1_alg` + `long_ctx` | 96 | 2.52M | `588 / 20,980 / 1.35M` | 标准量子算法电路（QFT、Grover、QPE、VQE） |
| `mqt_bench` | [munich-quantum-toolkit/bench](https://github.com/munich-quantum-toolkit/bench) | `f1_alg` + `long_ctx` | 875 | 1.76M | `667 / 5,450 / 269,422` | 跨抽象层量子算法基准（已剔除保留测试族 `qwalk`） |
| `supermarq_and_qedc` | [client-superstaq](https://github.com/Infleqtion/client-superstaq)、[QC-App-Oriented-Benchmarks](https://github.com/SRI-International/QC-App-Oriented-Benchmarks) | `f1_alg` | 326 | 0.77M | `1,337 / 7,923 / 36,936` | 应用级量子基准与拓扑特征提取代码 |
| `pennylane_datasets` *(学术许可)* | [pennylane.ai/datasets](https://pennylane.ai/datasets/) | `t2/f1_hamiltonians` | 155 | 0.30M | `736 / 5,814 / 6,450` | 分子量子化学哈密顿量与基态物理数据 |
| `qaoakit` | [QAOAKit/QAOAKit](https://github.com/QAOAKit/QAOAKit)、[QAOAKit/data](https://github.com/QAOAKit/data) | `f1_hamiltonians` | 868 | 0.17M | `106 / 549 / 1,893` | MaxCut 图集合与 QAOA 最优参数先验 |

#### （2）量子编译器与 SDK 源码（9 源）
| 数据源标识 (`source_id`) | 官方来源 URL | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 提供的知识与能力 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `ibm_qiskit_core` | [Qiskit/qiskit](https://github.com/Qiskit/qiskit) | 1,531 | 5.35M | `1,455 / 11,430 / 433,652` | Qiskit 2.x Transpiler Pass、DAGCircuit 与 Rust/Python 编译器 |
| `google_cirq_recirq` | [quantumlib/Cirq](https://github.com/quantumlib/Cirq)、[quantumlib/ReCirq](https://github.com/quantumlib/ReCirq) | 1,465 | 3.16M | `1,304 / 6,678 / 59,910` | Cirq 线路构建、硬件噪声模型与实验工作流 |
| `google_qualtran` | [quantumlib/Qualtran](https://github.com/quantumlib/Qualtran) | 1,282 | 2.26M | `974 / 5,478 / 47,270` | 容错量子计算（FTQC）Bloq 资源估算与 T 门计数 |
| `originq_qpanda2_qpanda3` | [QPanda-2](https://github.com/OriginQ/QPanda-2)、[QPanda3-doc](https://github.com/OriginQ/QPanda3-doc)、[pyqpanda3-skill](https://github.com/OriginQ/pyqpanda3-skill)、[pyqpanda-algorithm](https://github.com/OriginQ/pyqpanda-algorithm) | 814 | 1.98M | `1,011 / 9,795 / 81,706` | 本源量子 QPanda 2/3 C++/Python SDK（已过滤第三方依赖与硬编码凭证） |
| `quantinuum_tket_pytket` | [Quantinuum/tket](https://github.com/Quantinuum/tket) | 856 | 1.92M | `1,103 / 8,207 / 40,647` | TKET / pyTKET 工业级图优化 Pass 与门集重基 |
| `bqskit` | [BQSKit/bqskit](https://github.com/BQSKit/bqskit) | 474 | 1.77M | `447 / 4,506 / 388,794` | 数值综合与分区编译框架（BQSKit） |
| `pyzx_and_quizx` | [zxcalc/pyzx](https://github.com/zxcalc/pyzx)、[zxcalc/quizx](https://github.com/zxcalc/quizx) | 321 | 0.69M | `1,029 / 7,605 / 19,179` | ZX-Calculus 图形化约简与相位多项式优化 |
| `qudoor_qutrunk` | [qudoor/qutrunk](https://github.com/qudoor/qutrunk) | 275 | 0.21M | `357 / 3,096 / 15,144` | 启科 QuTrunk 编程接口与中文量子编程示例 |
| `openqasm3_and_qir_spec` | [openqasm/openqasm](https://github.com/openqasm/openqasm)、[qir-alliance/qir-spec](https://github.com/qir-alliance/qir-spec) | 97 | 0.17M | `589 / 8,503 / 20,427` | OpenQASM 3.0 语言规范与 LLVM-QIR 中间表示 |

#### （3）中性原子编译与脉冲硬件（7 源）
| 数据源标识 (`source_id`) | 官方来源 URL | 对应分片 | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 提供的知识与能力 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `mqt_qmap` | [munich-quantum-toolkit/qmap](https://github.com/munich-quantum-toolkit/qmap) | `f3a` + `f3b` + `f1/long` | 440 | 10.66M | `1,118 / 93,185 / 2.10M` | SMT/启发式中性原子比特映射与原子穿梭代价建模 |
| `baqis_zap` | [BAQIS-Quantum/neutral-atom-compilation](https://github.com/BAQIS-Quantum/neutral-atom-compilation) | `f3a` + `f3b` + `f1/long` | 178 | 6.32M | `934 / 205,833 / 1.25M` | 中性原子分区编译代码与电路基准 |
| `quera_bloqade_kirin` | [bloqade](https://github.com/QuEraComputing/bloqade)、[bloqade-circuit](https://github.com/QuEraComputing/bloqade-circuit)、[kirin](https://github.com/QuEraComputing/kirin)、[bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes) | `f3a` + `f3b` + `f1` | 1,920 | 2.90M | `607 / 5,454 / 38,725` | QuEra Bloqade / Kirin 编译器 IR 与模拟/数字混合编程 |
| `dasatom` | [Huangyunqi/DasAtom](https://github.com/Huangyunqi/DasAtom) | `f3a` + `f1/long` | 142 | 1.32M | `1,191 / 41,403 / 186,455` | DasAtom 分治原子阵列重排编译 |
| `pasqal_pulser` | [pasqal-io/Pulser](https://github.com/pasqal-io/Pulser) | `f3b_pulse` | 175 | 0.55M | `2,017 / 9,335 / 34,956` | Pasqal Pulser 模拟脉冲序列、Rabi/失谐波形与里德堡物理 |
| `ucla_vast_zac` | [UCLA-VAST/ZAC](https://github.com/UCLA-VAST/ZAC) | `f3a` + `f3b` + `f1` | 153 | 0.20M | `63 / 7,409 / 20,476` | ZAC 区带架构编译与硬件配置（已剔除 110 条纯耗时日志） |
| `ucla_vast_enola` | [UCLA-VAST/Enola](https://github.com/UCLA-VAST/Enola) | `f3a` + `f3b` + `f1` | 20 | 0.06M | `1,237 / 21,400 / 21,400` | Enola 中性原子并行重配置编译算法 |

#### （4）等价验证器与仿真器（2 源）
| 数据源标识 (`source_id`) | 官方来源 URL | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 提供的知识与能力 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `stim_and_qiskit_aer` | [quantumlib/Stim](https://github.com/quantumlib/Stim)、[Qiskit/qiskit-aer](https://github.com/Qiskit/qiskit-aer) | 981 | 2.41M | `1,092 / 9,218 / 92,729` | Stim 稳定子与量子纠错高速仿真；Qiskit Aer 噪声/态矢量仿真 |
| `mqt_qcec` | [munich-quantum-toolkit/qcec](https://github.com/munich-quantum-toolkit/qcec) | 191 | 1.33M | `1,218 / 30,754 / 202,746` | 决策图（DD）与 ZX-Calculus 电路形式化等价性验证 |

#### （5）论文、迁移文档、专业问答与形式化证明（8 源）
| 数据源标识 (`source_id`) | 官方来源 URL | 对应分片 | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 提供的知识与能力 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `quantum_computing_stackexchange` *(学术许可)* | [Archive.org QCSE Dump](https://archive.org/download/stackexchange/quantumcomputing.stackexchange.com.7z)（站点：[QCSE](https://quantumcomputing.stackexchange.com/)） | `t2/f5_docs` | 7,924 | 4.30M | `441 / 1,266 / 3,644` | 高分量子物理、电路设计与算法同行评议问答 |
| `arxiv_quant_ph_compilation_papers` | [arXiv Export API](https://export.arxiv.org/api/query)（说明：[arXiv Bulk Data](https://github.com/arXiv/arxiv-docs/blob/develop/source/help/bulk_data_s3.md)） | `t1_ccby4` (439) + `t2_res` (345) | 784 | 3.47M | `1,579 / 19,109 / 51,219` | 前沿量子编译、中性原子调度与 Clifford+T 论文（已剥离图注排版、保留公式） |
| `qiskit_transpiler_migration_docs` | [Qiskit/documentation](https://github.com/Qiskit/documentation) | `f5_docs` | 600 | 1.25M | `1,271 / 5,303 / 20,028` | Qiskit 1.x → 2.x 官方迁移指南（已剔除旧版 0.x 发行说明） |
| `pennylane_official_demos` | [PennyLaneAI/demos](https://github.com/PennyLaneAI/demos) | `f5_docs` | 206 | 1.04M | `4,377 / 9,693 / 12,602` | 量子化学、变分算法与可微编译官方教程 |
| `qiskit_textbook_and_quantumkatas` | [microsoft/QuantumKatas](https://github.com/microsoft/QuantumKatas)、[Qiskit/textbook](https://github.com/Qiskit/textbook) | `f5_docs` | 270 | 0.74M | `1,946 / 8,645 / 12,725` | 教材理论推导与交互式习题 |
| `deepmind_formal_quantum` | [google-deepmind/formal-quantum-computation](https://github.com/google-deepmind/formal-quantum-computation) | `f5_docs` | 72 | 0.20M | `1,758 / 6,064 / 44,214` | Lean 4 量子信息形式化定理证明 |
| `quspect_arxiv_circuits` | [QuSpect/arxiv-circuits](https://github.com/QuSpect/arxiv-circuits) | `f1_alg` + `f5_docs` | 167 | 0.05M | `189 / 716 / 8,271` | 论文抽提的规范电路与元信息 |
| `neura_parse_quantum_v3_1_0` | [HF: Neura-parse/quantum-compilation-and-programming](https://huggingface.co/datasets/Neura-parse/quantum-compilation-and-programming) | `f5_docs` | 29 | 0.003M | `54 / 263 / 266` | 精筛留存的概念卡（其余 53,846 条低质解析已隔离） |

### 2.2 独立评测隔离基准（5 源 / 44,046 条 / 29.63M Qwen3 tok，严禁入训）

| 基准标识 (`source_id`) | 官方来源 URL | 记录数 | 说明 |
| :--- | :--- | ---: | :--- |
| `qcircuitbench` | [EstelYang/QCircuitBench](https://github.com/EstelYang/QCircuitBench)（[arXiv:2410.07961](https://arxiv.org/abs/2410.07961)） | 22,195 + 7,387 stress | 量子电路生成与算法设计评测基准 |
| `general_antiforgetting_eval_suite` | [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)、[HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus)、[LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite)、[IFEval](https://huggingface.co/datasets/google/IFEval) | 13,794 | 通用能力防遗忘四大基准组合 |
| `qiskit_humaneval` | [qiskit-human-eval](https://github.com/qiskit-community/qiskit-human-eval)、[HF](https://huggingface.co/datasets/Qiskit/qiskit_humaneval)（[arXiv:2406.14712](https://arxiv.org/abs/2406.14712)） | 302 | Qiskit 代码生成评测集 |
| `quantum_api_drift` | [HF: arasyi/quantum-api-drift](https://huggingface.co/datasets/arasyi/quantum-api-drift)、[GitHub](https://github.com/arasyi/quantum-api-drift) | 200 | Qiskit 1.x → 2.x API 迁移漂移抗幻觉评测 |
| `quanbench_plus` | [JawadKotaichh/quanbench-plus](https://github.com/JawadKotaichh/quanbench-plus) | 168 | 跨 Qiskit / PennyLane / Cirq 三框架对齐评测 |

### 2.3 形式化与沙箱验证合成数据集（5 个核心集 + 1 个隔离消融集）

![Knowledge Synthesis, Post-Training Exports & General Replay](figures/04_v2_2_track5_and_replay_breakdown.svg)

| 合成数据集（底层分片名） | 生成与校验代码入口 | 记录数 | 精确 Qwen3 Tokens | 长度 (`p50 / p95 / max`) | 校验方式 | 补齐的能力与知识 |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **多方言电路等价互译集**<br>(`track1_rosetta_qasm3_cz`) | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 15,000 | **20.90M** | `701 / 2,691 / 17,896` | 稳定子表 / 精确酉矩阵 / 局部等价证明 | QASM 2.0 ↔ QASM 3.0（100% 覆盖）↔ 中性原子原生 `{CZ, Rx, Ry, Rz}`（74.6%）↔ QCO DSL 四向互译 |
| **量子门代数公理与纠错对比集**<br>(`track2_algebra_axioms_contrastive`) | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 22,500 | **9.75M** | 精确 Qwen3 实测 | 稳定子表 / 精确酉矩阵 | 实例化具体比特标的 Clifford+T / CZ 门对易、消去与合并白盒推导（严格 `dJ < 0`、`norm_lev ≤ 0.55`）+ 对比式错误电路诊断与修复 |
| **白盒 CoT 电路优化轨迹集**<br>(`track3_causal_rewrites_compact_cot`) | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 12,000 | **16.13M** | 精确 Qwen3 实测 | 稳定子表 / 精确酉矩阵 / QCEC+ZX | 100% 门级白盒分步重写与验证中间 `<state>` 电路快照（`<think> ≤ 1,200` tok，0 黑盒 ZX 跳转，`norm_lev ≤ 0.55`）；另含 **794 条**独立拆分的不可约最简电路证书 |
| **大电路窗口切片与扰动恢复集**<br>(`track4_windowed_slicing_perturb`) | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 12,000 | **24.54M** | 精确 Qwen3 实测 | 精确酉矩阵 / 局部窗口等价证明 | 因果凸窗口（`window_standalone` + `window_patch`）与结构扰动恢复全部采用门级白盒步骤与父空间 `<state>` 快照（60–240+ 门阶梯难度，0 纯元数据模板） |
| **跨模态知识、SDK 迁移与中性原子编译集**<br>(`track5_crossmodal_migration_zh`) | [`pipeline/aug_track5_knowledge.py`](../pipeline/aug_track5_knowledge.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | **14,191** | **12.55M** | `499 / 1,951 / 2,816` | Qiskit `2.6.3`/PennyLane `0.45.1` 沙箱 `9,580/9,580` + 酉等价 + **0 AST 错** | 跨模态文档对齐 (2,137)、Qiskit 2.6.3 迁移 (2,349)、中性原子硬件代码 (2,499)、5 主题簇内中英术语桥 (1,977)、原生 CZ 分解与里德堡并行调度 (1,605)、裸电路结构等价推理 (1,549)、QCSE 问答与无图 arXiv 推导 (2,075) |
| **LLM 文本改写消融集（默认关闭）**<br>(`track6_llm_prose_ablation`) | [`pipeline/aug_track6_llm_prose.py`](../pipeline/aug_track6_llm_prose.py)（基于 [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)） | 843 | 0.47M | `599 / 852 / 978` | 源文档 grounding 抽检 | 隔离存放于 `synthetic_ablation/`，不进入默认训练，仅作 A/B 消融对照 |

### 2.4 通用防遗忘回放集（4 分片，192.17M 精确 Qwen3 tok）

构建脚本：[`pipeline/build_replay_pool.py`](../pipeline/build_replay_pool.py)（流式抽样自公开高质量代码/数学/英文 STEM/指令数据集，全部经商业宽松协议筛选与评测防污染过滤；因量子中英术语已由双语术语桥锚定，回放预算全部投入代码、数学与英文 STEM，避免稀释领域与推理能力）：

| 分片文件 | 官方来源 URL | 记录数 | 精确 Qwen3 Tokens | 长度 (`p50 / p95 / max`) | 构成与防遗忘目标 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `replay_code_python_cpp.jsonl.zst` | [HF: codeparrot/codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | 47,266 | **72.17M** | `1,041 / 4,837 / 7,498` | 纯宽松开源 Python 代码（MIT/Apache/BSD）；保护 HumanEval+ / LiveCodeBench |
| `replay_math_symbolic.jsonl.zst` | [HF: HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath)（`finemath-4plus`） | 58,313 | **72.39M** | `704 / 3,143 / 7,489` | 高质量符号数学与推导语料；保护数学与线性代数推理 |
| `replay_stem_edu_en.jsonl.zst` | [HF: allenai/dolmino-mix-1124](https://huggingface.co/datasets/allenai/dolmino-mix-1124)（`pes2o`）+ [HF: HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)（`sample/10BT`） | 84,512 | **43.35M** | `325 / 1,649 / 6,419` | `peS2o` 科研论文（15M est）+ `FineWeb-Edu≥3.2`（30M est）；保护 MMLU-Pro |
| `replay_sft_code_math_ifeval_en.jsonl.zst` | [HF: allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)（分片 `0..5`） | 8,000 | **4.25M** | `426 / 960 / 1,499` | 分层抽样：代码 3,200 + 数学/SciRIFF 2,400 + IFEval 1,600 + 通用英文 800（已剔除安全拒答与多语噪声） |

---

## 三、清洗漏斗、防泄露与质量保障

![Cleaning Funnel & 15 Quarantine Categories](figures/02_v2_2_cleaning_funnel.svg)

1. **严格守恒清洗（`conservation_delta = 0`）**：`155,823` 条原始输入 = `68,389` 基础留存 + `331` 超长电路隔离 + `7,387` 评测压测集 + `79,716` 隔离归档（15 类噪声明细见 [`manifests/tables/v2_2_quarantine_audit.csv`](../manifests/tables/v2_2_quarantine_audit.csv)）。
2. **关键质检项实测零残留**：
   - **纯运行耗时日志**：`110` 条 ZAC 编译耗时日志已隔离，中性原子脉冲/硬件配置桶零污染；
   - **旧版 Qiskit 0.x API**：彻底剔除旧版 `0.x` / `Terra` 发行注记与已废弃 `assemble()`，且不误标 `qiskit==2.x`；
   - **学术论文排版噪点**：原地剥离 `490` 篇 arXiv 论文中的 `\begin{figure*}` / `\includegraphics` / `\vspace` / `\documentclass`（并隔离 65 篇纯图模板），完整保留 `3,168` 个 `equation`/`align` 公式块；
   - **极短配置与文档桩**：隔离 `176` 个 `rustfmt.toml` / `_version.py` / 单行 `{include}` 桩文件，同时硬保护短 QASM 电路与 Lean4 证明；
   - **Python 代码语法与沙箱**：采用完整 AST 函数/类边界切分 + fail-closed `ast.parse()` 门禁，全部合成与导出集共检测 `48,122` 个代码块，**`0` 语法错、`0` 未闭合围栏**，且 `9,580/9,580` 代码片段在真实 Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱运行通过；
   - **双语概念卡连贯性**：按 5 大量子主题簇内配对，`0 / 717` 跨领域硬凑配对。
3. **五层防泄露防火墙**：综合锁定基准哈希（`eval_hashes.json` 206 canonical + 206 relabel）、52 个 Feynman OOD 词干、`qwalk` 保留族与 44,046 条隔离评测集（58,749 精确哈希、138.6 万 13-gram、16,142 QASM 指纹、5,432 结构指纹），独立复核泄露 **`0`**。

---

## 四、五阶段训练课程配比与重复护栏

![CPT Curriculum Mix & 4.0x Epoch Guardrail](figures/03_v2_2_stage_mixing_and_epochs.svg)

| 训练阶段 | 清单文件 | 上下文与调度 | 规模与领域/回放比 | 关键护栏指标 |
| :--- | :--- | :--- | :--- | :--- |
| **一、继续预训练：基础打底（CPT - Base）** | [`stage1_cpt_domain.json`](../manifests/stage_manifests/stage1_cpt_domain.json) | `8K` / WSD 热身恒定 | `228.6M`（**70% 领域 `160M`** + 30% 通用回放：14% 代码 / 9% 数学 / 7% STEM） | 单阶段最高 `2.168×`；真实领域 62.98% / 合成 37.02% |
| **二、继续预训练：中性原子与优化专精（CPT - Specialization）** | [`stage2_cpt_na_opt.json`](../manifests/stage_manifests/stage2_cpt_na_opt.json) | `16K` / WSD 恒定 | `120.0M`（**75% 领域 `90M`** + 25% 通用回放：12% / 8% / 5%） | 中性原子核心峰值（`u=2.6`）；≥20% 基础阶段雪球回放；最高 `1.608×` |
| **三、继续预训练：长上下文退火（CPT - Annealing）** | [`stage3_cpt_anneal.json`](../manifests/stage_manifests/stage3_cpt_anneal.json) | `32K` / WSD 余弦退火至 0 | `60.0M`（**75% 领域 `45M`** + 25% 通用回放：10% / 10% / 5%） | `>32K` 长电路限压 3.2% 总比；≥17% 雪球回放；**跨三阶段最高累计 `3.215× ≤ 4.0×`** |
| **四、紧凑思维链监督微调（CoT-SFT）** | [`stage4_sft_cot.json`](../manifests/stage_manifests/stage4_sft_cot.json) | BF16 Completion-Only | **85% 领域**（推荐统一纯净集 `29,029` 条 = `21,876` 白盒电路 CoT 含 `12,412` `<state>` 快照 + `7,153` 量子 SDK/互译）+ **15% 英文指令回放**（`8,000` 条） | `0` 黑盒跳转，`0` 纯摘要，`0` 原样复制，`0` 格式错位，`0` 泄露，`mean norm_lev = 0.3536` |
| **五、可验证强化学习（RLVR）** | [`stage5_rlvr_prompts.json`](../manifests/stage_manifests/stage5_rlvr_prompts.json) | MaxRL / 四档门数课程（`≤16q`） | **30,578** 严格可约简电路（`P0 <20g` `7,451` / `P1 20–60g` `11,124` / `P2 61–120g` `6,778` / `P3 121+g` `5,225`）+ **2,381** 实盘防作弊 V-Code 沙箱题 | 零复制奖励（`r_copy=0.0`），`f1_circuits_alg` 实测可约简门禁，`2,381/2,381` 防作弊 `test_harness`，`0` 不动点，`0` 泄露 |

> 完整逐分片配比与轮次明细见 [`manifests/tables/v2_2_stage_mixing_weights.csv`](../manifests/tables/v2_2_stage_mixing_weights.csv) 与 [`manifests/tables/v2_2_posttrain_exports.csv`](../manifests/tables/v2_2_posttrain_exports.csv)。

---

## 五、核心概念通俗速查

- **增强种子（Seed）**：用于二次加工合成高质量推理/互译样本的原始真实数据（如标准算法电路、学术论文、StackExchange 问答）。
- **超长电路（>32K）退火局限额**：331 条单条超长电路（最长约 210 万 tokens）在 8K/16K 阶段先隔离，到 32K 退火阶段再按 ≤4.2% 领域占比引入，避免在短上下文中被切碎或稀释高密度知识。
- **累计重复轮次 ≤ 4.0× 护栏（Muennighoff Ceiling）**：控制同一分片跨三个继续预训练阶段最多只被模型学习 4 遍（当前最高 `3.215×`），防止过拟合与性能平台期。
- **不可约最简电路证书**：本身已达到最优、无法再减少量子门数的电路（`794` 条）。为防止微调阶段诱发模型「偷懒原样复制输入」，默认 CoT-SFT 与 RLVR 训练集均 **0% 混入**，而是单独导出至 `stage4_sft_irreducible_certificates.jsonl` 供显式消融使用。
- **通用防遗忘回放集（General Replay）**：在垂类训练中按 15%–30% 掺入高质量通用 Python 代码、数学与英文 STEM/指令遵循数据，保护模型原有的通用编程、数学与指令遵循能力不发生灾难性遗忘。
