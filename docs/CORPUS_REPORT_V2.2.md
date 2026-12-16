# AI4S Quantum Computing & Neutral-Atom Compilation Corpus — V2.2 Technical Report

> **版本**：`v2.2`（`2026-12-16`）  
> **精确分词口径**：全量基于 `Qwen3-1.7B/tokenizer.json` 实测（独立抽检 `25/25` 误差 `0`）  
> **质量门禁**：V1→V2 守恒误差 `Δ=0`、Python AST 全量 `0` 报错（检测 `48,122` 块）、实时 Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱 `9,580/9,580` 全通过、五层评测防火墙 `0` 泄露、跨三阶段最高累计 epoch **`3.419× ≤ 4.0×`**

---

## 一、语料库全景总盘（Scale & Storage）

本语料库服务于 **Scaling AI for Science（量子计算、量子电路优化、中性原子编译）** 学术研究模型闭环训练（`Qwen3-1.7B / 4B / 8B`，Stage 1–3 CPT → Stage 4 CoT-SFT → Stage 5 RLVR），整合了开源宽松许可（Tier-1：MIT / Apache-2.0 / BSD / CC-BY-4.0）与学术研究许可（Tier-2：CC-BY-SA-4.0 / arXiv-nonexclusive）的高质量量子数据集，并下线商用 `vendor_trillion_*` 交付包。

![V2.2 Corpus Overview](figures/01_v2_2_corpus_overview.svg)

| 语料板块 | 分片数 | 记录数 | **精确 Qwen3 Tokens** | 压缩体积 | 定位与训练准入 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1. 基础真实语料（Tier-1 常规）** | 9 | 21,206 | **71,569,283** | 34.1 MB | CPT 全阶段主干 |
| **2. 基础真实语料（Tier-2 科研）** | 4 | 10,524 | **62,346,274** | 26.5 MB | CPT + 增强种子（学术研究许可） |
| **3. 超长电路隔离桶（>32K）** | 1 | 331 | **69,411,032** | 11.2 MB | 仅 Stage 3（32K）限额 ≤4.2% 防截断稀释 |
| **4. 形式化/沙箱验证合成（Tracks 1–5）** | 5 | 75,691 | **73,720,458** | 35.0 MB | CPT + SFT + RLVR 核心推演与互译增强 |
| **小计｜领域可训练池（不含 Track 6）** | **19** | **107,752** | **277,047,047** | **106.8 MB** | 量子垂类核心底座 |
| **5. 方案 B 通用防遗忘回放池（CPT + SFT）** | 4 | 198,091 | **192,166,223** | 251.0 MB | CPT `187.92M` + SFT `4.25M`（`0%` 通用中文） |
| **合计｜全量可训练总盘（领域 + 回放）** | **23** | **305,843** | **469,213,270** | **357.8 MB** | 支撑多尺度自研闭环 |
| **6. Track 6 消融隔离（Qwen3-8B 散文）** | 1 | 843 | 471,291 | 4.9 MB | 默认关闭（`default_enabled: false`），仅供 A/B 消融 |
| **7. 评测隔离池（Eval + Stress）** | 6 | 44,046 | 29,630,055 | 10.9 MB | **严禁入训**，五层防泄露防火墙索引源 |
| **8. 清洗隔离区（`quarantine_v2/`）** | 15 | 79,716 | 108,812,581 (est) | 41.0 MB | **严禁入训**，留存审计（`Δ=0`） |
| **9. 后训练即训导出（`exports/`）** | 7 | 65,977* | 派生自 Tracks 1–5 | 30.0 MB (`.tar.zst`) | 直接对接 `qco-scaling-lab/train/{sft,rlvr}.py` |

> 原始 CSV 明细表见 [`manifests/tables/v2_2_shards_summary.csv`](../manifests/tables/v2_2_shards_summary.csv) 与 [`manifests/v2_package_summary.json`](../manifests/v2_package_summary.json)。

---

## 二、40 个原始来源 + 6 条合成轨道 + 4 个回放源明细

### 2.1 真实可训练数据源（35 源，按 F1–F5 功能分组）

#### F1｜算法电路、路由基准与哈密顿量（9 源）
| `source_id` | 官方来源 URL | 落盘分片 | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 补齐的知识与能力 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `queko_benchmark` | [qu-tan-um/QUEKO-benchmark](https://github.com/qu-tan-um/QUEKO-benchmark) | `f1_routing` + `long_ctx` | 890 | 23.69M | `2,790 / 135,076 / 173,664` | 已知最优深度的路由映射基准（>32K 已隔离） |
| `hamlib` | [NERSC HamLib](https://portal.nersc.gov/cfs/m888/dcamps/hamlib/) | `f1_hamiltonians` | 5,363 | 22.62M | `2,238 / 11,573 / 13,802` | 凝聚态/化学/组合优化哈密顿量与 Trotter 线路 |
| `mnisq_circuits` *(Tier-2)* | [MNISQ-quantum-circuit-dataset](https://github.com/FujiiLabCollaboration/MNISQ-quantum-circuit-dataset) | `t2/f1_routing` | 2,100 | 18.31M | `7,540 / 15,013 / 15,566` | QML 变分线路结构（已限低权防止淹没） |
| `feynman_circuits` | [meamy/feynman](https://github.com/meamy/feynman) | `f1_alg` + `long_ctx` | 21 | 4.12M | `6,474 / 1.18M / 1.53M` | 算术与 Clifford+T 基准（已排除 52 个评测 OOD 词干） |
| `nwqbench` | [pnnl/NWQBench](https://github.com/pnnl/NWQBench) | `f1_alg` + `long_ctx` | 96 | 2.52M | `588 / 20,980 / 1.35M` | 标准量子算法电路（QFT、Grover、QPE、VQE） |
| `mqt_bench` | [munich-quantum-toolkit/bench](https://github.com/munich-quantum-toolkit/bench) | `f1_alg` + `long_ctx` | 875 | 1.76M | `667 / 5,450 / 269,422` | 跨层量子算法基准（严格剔除 holdout `qwalk`） |
| `supermarq_and_qedc` | [client-superstaq](https://github.com/Infleqtion/client-superstaq)、[QC-App-Oriented-Benchmarks](https://github.com/SRI-International/QC-App-Oriented-Benchmarks) | `f1_alg` | 326 | 0.77M | `1,337 / 7,923 / 36,936` | 应用级量子基准与拓扑特征代码 |
| `pennylane_datasets` *(Tier-2)* | [pennylane.ai/datasets](https://pennylane.ai/datasets/) | `t2/f1_hamiltonians` | 155 | 0.30M | `736 / 5,814 / 6,450` | 分子量子化学哈密顿量与基态物理数据 |
| `qaoakit` | [QAOAKit/QAOAKit](https://github.com/QAOAKit/QAOAKit)、[QAOAKit/data](https://github.com/QAOAKit/data) | `f1_hamiltonians` | 868 | 0.17M | `106 / 549 / 1,893` | MaxCut 图与 QAOA 最优参数先验 |

#### F2｜量子编译器与 SDK 源码（9 源）
| `source_id` | 官方来源 URL | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 补齐的知识与能力 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `ibm_qiskit_core` | [Qiskit/qiskit](https://github.com/Qiskit/qiskit) | 1,531 | 5.35M | `1,455 / 11,430 / 433,652` | Qiskit 2.x Transpiler Pass、DAGCircuit 与 Rust/Python 编译器 |
| `google_cirq_recirq` | [quantumlib/Cirq](https://github.com/quantumlib/Cirq)、[quantumlib/ReCirq](https://github.com/quantumlib/ReCirq) | 1,465 | 3.16M | `1,304 / 6,678 / 59,910` | Cirq 线路构建、噪声模型与实验工作流 |
| `google_qualtran` | [quantumlib/Qualtran](https://github.com/quantumlib/Qualtran) | 1,282 | 2.26M | `974 / 5,478 / 47,270` | 容错量子计算（FTQC）Bloq 资源估算与 T-count |
| `originq_qpanda2_qpanda3` | [OriginQ/QPanda-2](https://github.com/OriginQ/QPanda-2)、[QPanda3-doc](https://github.com/OriginQ/QPanda3-doc)、[pyqpanda3-skill](https://github.com/OriginQ/pyqpanda3-skill)、[pyqpanda-algorithm](https://github.com/OriginQ/pyqpanda-algorithm) | 814 | 1.98M | `1,011 / 9,795 / 81,706` | 本源量子 QPanda 2/3 C++/Python SDK（已清除硬编码 API key） |
| `quantinuum_tket_pytket` | [Quantinuum/tket](https://github.com/Quantinuum/tket) | 856 | 1.92M | `1,103 / 8,207 / 40,647` | TKET / pyTKET 图优化 Pass 与门集重基 |
| `bqskit` | [BQSKit/bqskit](https://github.com/BQSKit/bqskit) | 474 | 1.77M | `447 / 4,506 / 388,794` | 数值综合与分区编译（BQSKit） |
| `pyzx_and_quizx` | [zxcalc/pyzx](https://github.com/zxcalc/pyzx)、[zxcalc/quizx](https://github.com/zxcalc/quizx) | 321 | 0.69M | `1,029 / 7,605 / 19,179` | ZX-Calculus 图形化约简与相位多项式优化 |
| `qudoor_qutrunk` | [qudoor/qutrunk](https://github.com/qudoor/qutrunk) | 275 | 0.21M | `357 / 3,096 / 15,144` | 启科 QuTrunk 编程接口与中文量子编程示例 |
| `openqasm3_and_qir_spec` | [openqasm/openqasm](https://github.com/openqasm/openqasm)、[qir-alliance/qir-spec](https://github.com/qir-alliance/qir-spec) | 97 | 0.17M | `589 / 8,503 / 20,427` | OpenQASM 3.0 语言规范与 LLVM-QIR 表示 |

#### F3｜中性原子核心编译（F3-A）与脉冲硬件（F3-B）（7 源）
| `source_id` | 官方来源 URL | 落盘分片 | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 补齐的知识与能力 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `mqt_qmap` | [munich-quantum-toolkit/qmap](https://github.com/munich-quantum-toolkit/qmap) | `f3a` + `f3b` + `f1/long` | 440 | 10.66M | `1,118 / 93,185 / 2.10M` | SMT/启发式中性原子比特映射与穿梭代价建模 |
| `baqis_zap` | [BAQIS-Quantum/neutral-atom-compilation](https://github.com/BAQIS-Quantum/neutral-atom-compilation) | `f3a` + `f3b` + `f1/long` | 178 | 6.32M | `934 / 205,833 / 1.25M` | 中性原子/分区编译代码与电路基准 |
| `quera_bloqade_kirin` | [bloqade](https://github.com/QuEraComputing/bloqade)、[bloqade-circuit](https://github.com/QuEraComputing/bloqade-circuit)、[kirin](https://github.com/QuEraComputing/kirin)、[bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes) | `f3a` + `f3b` + `f1` | 1,920 | 2.90M | `607 / 5,454 / 38,725` | QuEra Bloqade / Kirin 编译器 IR 与模拟/数字混合编程 |
| `dasatom` | [Huangyunqi/DasAtom](https://github.com/Huangyunqi/DasAtom) | `f3a` + `f1/long` | 142 | 1.32M | `1,191 / 41,403 / 186,455` | DasAtom 分治原子阵列重排编译 |
| `pasqal_pulser` | [pasqal-io/Pulser](https://github.com/pasqal-io/Pulser) | `f3b_pulse` | 175 | 0.55M | `2,017 / 9,335 / 34,956` | Pasqal Pulser 模拟脉冲序列、Rabi/失谐波形 |
| `ucla_vast_zac` | [UCLA-VAST/ZAC](https://github.com/UCLA-VAST/ZAC) | `f3a` + `f3b` + `f1` | 153 | 0.20M | `63 / 7,409 / 20,476` | ZAC 区带架构编译与硬件配置（已剥离 110 条耗时日志） |
| `ucla_vast_enola` | [UCLA-VAST/Enola](https://github.com/UCLA-VAST/Enola) | `f3a` + `f3b` + `f1` | 20 | 0.06M | `1,237 / 21,400 / 21,400` | Enola 中性原子并行重配置编译算法 |

#### F4｜验证器与仿真器（2 源）
| `source_id` | 官方来源 URL | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 补齐的知识与能力 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `stim_and_qiskit_aer` | [quantumlib/Stim](https://github.com/quantumlib/Stim)、[Qiskit/qiskit-aer](https://github.com/Qiskit/qiskit-aer) | 981 | 2.41M | `1,092 / 9,218 / 92,729` | Stim 稳定子与量子纠错高速仿真；Qiskit Aer 噪声/态矢量仿真 |
| `mqt_qcec` | [munich-quantum-toolkit/qcec](https://github.com/munich-quantum-toolkit/qcec) | 191 | 1.33M | `1,218 / 30,754 / 202,746` | 决策图（DD）与 ZX-Calculus 电路形式化等价性验证 |

#### F5｜论文、迁移文档、专业问答与形式化证明（8 源）
| `source_id` | 官方来源 URL | 落盘分片 | 记录数 | 估算 Tokens | 长度 (`p50 / p95 / max`) | 补齐的知识与能力 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `quantum_computing_stackexchange` *(Tier-2)* | [Archive.org QCSE Dump](https://archive.org/download/stackexchange/quantumcomputing.stackexchange.com.7z)（站点：[quantumcomputing.stackexchange.com](https://quantumcomputing.stackexchange.com/)） | `t2/f5_docs` | 7,924 | 4.30M | `441 / 1,266 / 3,644` | 高分量子物理、电路设计与算法同行评议问答 |
| `arxiv_quant_ph_compilation_papers` | [arXiv Export API](https://export.arxiv.org/api/query)（说明：[arXiv Bulk Data Docs](https://github.com/arXiv/arxiv-docs/blob/develop/source/help/bulk_data_s3.md)） | `t1_ccby4` (439) + `t2_res` (345) | 784 | 3.47M | `1,579 / 19,109 / 51,219` | 前沿量子编译、中性原子调度与 Clifford+T 学术论文（已去图注留公式） |
| `qiskit_transpiler_migration_docs` | [Qiskit/documentation](https://github.com/Qiskit/documentation) | `f5_docs` | 600 | 1.25M | `1,271 / 5,303 / 20,028` | Qiskit 1.x → 2.x 官方迁移指南（已清净 0.x release notes） |
| `pennylane_official_demos` | [PennyLaneAI/demos](https://github.com/PennyLaneAI/demos) | `f5_docs` | 206 | 1.04M | `4,377 / 9,693 / 12,602` | 量子化学、变分算法与可微编译教程 |
| `qiskit_textbook_and_quantumkatas` | [microsoft/QuantumKatas](https://github.com/microsoft/QuantumKatas)、[Qiskit/textbook](https://github.com/Qiskit/textbook) | `f5_docs` | 270 | 0.74M | `1,946 / 8,645 / 12,725` | 教材理论推导与习题 |
| `deepmind_formal_quantum` | [google-deepmind/formal-quantum-computation](https://github.com/google-deepmind/formal-quantum-computation) | `f5_docs` | 72 | 0.20M | `1,758 / 6,064 / 44,214` | Lean 4 量子信息形式化定理证明 |
| `quspect_arxiv_circuits` | [QuSpect/arxiv-circuits](https://github.com/QuSpect/arxiv-circuits) | `f1_alg` + `f5_docs` | 167 | 0.05M | `189 / 716 / 8,271` | 论文抽提的规范电路与元信息 |
| `neura_parse_quantum_v3_1_0` | [HF: Neura-parse/quantum-compilation-and-programming](https://huggingface.co/datasets/Neura-parse/quantum-compilation-and-programming) | `f5_docs` | 29 | 0.003M | `54 / 263 / 266` | 精筛干净概念卡（其余 53,846 条低质解析已隔离） |

### 2.2 评测隔离源（F6，5 源 / 44,046 条 / 29.63M Qwen3 tok，严禁入训）

| `source_id` | 官方来源 URL | 记录数 | 说明 |
| :--- | :--- | ---: | :--- |
| `qcircuitbench` | [EstelYang/QCircuitBench](https://github.com/EstelYang/QCircuitBench)（[arXiv:2410.07961](https://arxiv.org/abs/2410.07961)） | 22,195 + 7,387 stress | 量子电路生成与算法设计评测基准 |
| `general_antiforgetting_eval_suite` | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)、[evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus)、[livecodebench/code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite)、[google/IFEval](https://huggingface.co/datasets/google/IFEval) | 13,794 | 通用能力防遗忘四大基准组合 |
| `qiskit_humaneval` | [qiskit-community/qiskit-human-eval](https://github.com/qiskit-community/qiskit-human-eval)、[HF: Qiskit/qiskit_humaneval](https://huggingface.co/datasets/Qiskit/qiskit_humaneval)（[arXiv:2406.14712](https://arxiv.org/abs/2406.14712)） | 302 | Qiskit 代码生成评测集 |
| `quantum_api_drift` | [HF: arasyi/quantum-api-drift](https://huggingface.co/datasets/arasyi/quantum-api-drift)、[GitHub](https://github.com/arasyi/quantum-api-drift) | 200 | Qiskit 1.x → 2.x API 迁移漂移抗幻觉评测 |
| `quanbench_plus` | [JawadKotaichh/quanbench-plus](https://github.com/JawadKotaichh/quanbench-plus) | 168 | 跨 Qiskit / PennyLane / Cirq 三框架对齐评测 |

### 2.3 合成增强轨道（Tracks 1–5 形式化/沙箱验证 + Track 6 隔离）

![Track 5, Post-Training Exports & Scheme-B Replay](figures/04_v2_2_track5_and_replay_breakdown.svg)

| 轨道 | 生成器与验证入口（本仓库） | 记录数 | 精确 Qwen3 Tokens | 长度 (`p50 / p95 / max`) | 验证门禁 | 补齐的能力与知识 |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **Track 1 (`rosetta`)** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 15,000 | **20.90M** | `701 / 2,691 / 17,896` | `V-L1/L2/L4` 100% 酉等价 | QASM 2.0 ↔ QASM 3.0（100%）↔ 原生 CZ（74.6%）↔ QCO DSL 四向互译 |
| **Track 2 (`algebra`)** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 22,500 | **8.92M** | `253 / 403 / 489` | `V-L1/L2` 100% 酉等价 | Clifford+T / CZ 代数公理化简 + 对比式错误诊断与修复 |
| **Track 3 (`causal_cot`)** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 12,000 | **12.43M** | `616 / 919 / 1,179` | `V-L1/L2/L3` 100% 酉等价 | 紧凑 `<think>`（`200–1200` tok，0 wait-loop）因果重写 + **835 条不可约不动点证书** |
| **Track 4 (`windowed_perturb`)** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | 12,000 | **18.91M** | `802 / 1,330 / 9,246` | `V-L1/L2/L4` 局部证明 | 大电路因果凸窗口切片优化 + 局部结构扰动恢复 |
| **Track 5 (`crossmodal_zh`, V2.2)** | [`pipeline/aug_track5_knowledge.py`](../pipeline/aug_track5_knowledge.py) + [`aug_verifier.py`](../pipeline/aug_verifier.py) | **14,191** | **12.55M** | `499 / 1,951 / 2,816` | `V-Code` 9,580/9,580 + `V-L1/L2` + **0 AST 错** | `5A` 跨模态 (2,137)、`5B` Qiskit 2.6.3 迁移 (2,349)、`5C` 中性原子代码卡 (2,499)、`5D` 5 主题簇内中英桥 (1,977)、`5E` 原生 CZ 分解与 Rydberg 调度 (1,605)、`5F` 裸电路结构等价推理 (1,549)、`5G` 解禁 Tier-2 QCSE/arXiv/QChem (2,075) |
| **Track 6 (`llm_prose`, 隔离)** | [`pipeline/aug_track6_llm_prose.py`](../pipeline/aug_track6_llm_prose.py)（基于 [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)） | 843 | 0.47M | `599 / 852 / 978` | Qwen3-8B `/no_think` | 默认关闭，仅作 A/B 消融对照 |

### 2.4 方案 B 通用防遗忘回放池（4 分片，192.17M 精确 Qwen3 tok，0% 通用中文）

构建脚本：[`pipeline/build_replay_pool.py`](../pipeline/build_replay_pool.py)（直接从公开数据集流式抽样，经许可证筛选与评测防污染过滤）：

| 分片文件 | 官方来源 URL | 记录数 | 精确 Qwen3 Tokens | 长度 (`p50 / p95 / max`) | 构成与防遗忘目标 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `replay_code_python_cpp.jsonl.zst` | [HF: codeparrot/codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) | 47,266 | **72.17M** | `1,041 / 4,837 / 7,498` | 100% 宽松许可 Python 代码（MIT/Apache/BSD）；保护 HumanEval+ / LiveCodeBench |
| `replay_math_symbolic.jsonl.zst` | [HF: HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath)（`finemath-4plus` 子集） | 58,313 | **72.39M** | `704 / 3,143 / 7,489` | 高质量符号数学与推导语料；保护数学与线性代数泛化 |
| `replay_stem_edu_en.jsonl.zst` | [HF: allenai/dolmino-mix-1124](https://huggingface.co/datasets/allenai/dolmino-mix-1124)（`pes2o`）+ [HF: HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)（`sample/10BT`） | 84,512 | **43.35M** | `325 / 1,649 / 6,419` | `peS2o` 科研论文（15M est）+ `FineWeb-Edu≥3.2`（30M est）；保护 MMLU-Pro |
| `replay_sft_code_math_ifeval_en.jsonl.zst` | [HF: allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)（分片 `0..5`） | 8,000 | **4.25M** | `426 / 960 / 1,499` | 代码 3,200 + 数学/SciRIFF 2,400 + IFEval 1,600 + 通用 EN 800（已剔除安全拒答与多语噪声） |

---

## 三、清洗漏斗、防泄露与质量门禁

![V1 -> V2.2 Cleaning Funnel & 15 Quarantine Buckets](figures/02_v2_2_cleaning_funnel.svg)

1. **严格守恒精修（`conservation_delta = 0`）**：`155,823` V1 输入 = `68,389` base + `331` long_context + `7,387` stress + `79,716` quarantine（15 个隔离桶，明细见 [`manifests/tables/v2_2_quarantine_audit.csv`](../manifests/tables/v2_2_quarantine_audit.csv)）。
2. **V2.2 实盘缺陷零残留复核**：
   - `0` 条 ZAC 编译耗时日志残留在 `f3b`（`110` 条隔离至 `zac_runtime_logs`）；
   - `0` 条旧版 Qiskit `0.x` / Terra `0.xx` release notes 残留或被误标 `qiskit==2.x`；
   - `0` 处 `\begin{figure*}` / `\includegraphics` / `\vspace` / `\documentclass` 残留在 784 篇留存 arXiv 论文中（完整保留 `3,168` 个 `equation`/`align` 公式）；
   - `0` 个 `rustfmt.toml` / `_version.py` / `{include}` 短配置桩残留（`176` 条隔离，QASM/Lean4 `0` 误伤）；
   - `0` 个 Python AST 语法错误（检测 Track 5 `19,239` 块 + Stage 4 SFT `11,190` 块 + Stage 5 RLVR `1,648` 块全通过）；
   - `0 / 717` 跨簇硬凑中英双语概念卡。
3. **五层防泄露防火墙**：基于锁定 V1 `eval_hashes.json`（206 canonical + 206 relabel）+ 52 Feynman OOD 词干 + `qwalk` + 44,046 `eval_isolated`（58,749 精确哈希、138.6 万 13-gram、16,142 QASM 指纹、5,432 结构指纹），独立复核泄露 **`0`**。

---

## 四、五阶段自研闭环配比与 Muennighoff 护栏

![CPT Stage Mixing & Cumulative Epochs](figures/03_v2_2_stage_mixing_and_epochs.svg)

| 训练阶段 | 清单文件 | 上下文 / 调度 | 规模与领域/回放比 | 关键护栏指标 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1：CPT DAPT 广谱打底** | [`stage1_cpt_domain.json`](../manifests/stage_manifests/stage1_cpt_domain.json) | `8K` / WSD Warmup-Const | `228.6M`（**70% 领域 `160M`** + 30% 回放：14% 代码 / 9% 数学 / 7% STEM） | 单阶段最高 `2.18×`；真实领域 63.35% / 合成 36.65% |
| **Stage 2：CPT TAPT 中性原子优化** | [`stage2_cpt_na_opt.json`](../manifests/stage_manifests/stage2_cpt_na_opt.json) | `16K` / WSD Const | `120.0M`（**75% 领域 `90M`** + 25% 回放：12% / 8% / 5%） | F3-A 峰值 (`u=2.6`)；≥20% Stage-1 雪球回放；最高 `1.75×` |
| **Stage 3：CPT WSD 退火与长上下文** | [`stage3_cpt_anneal.json`](../manifests/stage_manifests/stage3_cpt_anneal.json) | `32K` / WSD Cosine→0 | `60.0M`（**75% 领域 `45M`** + 25% 回放：10% / 10% / 5%） | `>32K` 限压 3.2% 总比；≥17% 雪球回放；**跨三阶段最高累计 `3.419× ≤ 4.0×`** |
| **Stage 4：紧凑可验证 CoT-SFT** | [`stage4_sft_cot.json`](../manifests/stage_manifests/stage4_sft_cot.json) | BF16 Completion-Only | **85% 领域**（`35,283` 全量对话 / `21,536` QCO CoT，含 `3.88%` 不可约证书）+ **15% EN SFT 回放**（`8,000` 条） | `0` 畸形，`0` AST 报错，`0` 泄露 |
| **Stage 5：可验证强化学习（RLVR）** | [`stage5_rlvr_prompts.json`](../manifests/stage_manifests/stage5_rlvr_prompts.json) | MaxRL / 3 阶段课程 | **28,313** 可约简电路（Easy `12,849` / Med `9,615` / Hard `5,849`）+ **2,381** Qiskit `2.6.3` `V-Code` 沙箱题 | `r_copy=0.0`，`0` 不动点，`0` 解析错，`0` 泄露 |

> 完整逐分片配比与轮次明细见 [`manifests/tables/v2_2_stage_mixing_weights.csv`](../manifests/tables/v2_2_stage_mixing_weights.csv) 与 [`manifests/tables/v2_2_posttrain_exports.csv`](../manifests/tables/v2_2_posttrain_exports.csv)。

---

## 五、常用术语大白话速查

- **增强种子（Seed）**：用来二次加工生成高质量习题的原始材料（如裸电路、论文、StackExchange 问答）。
- **>32K 仅 Stage 3 限额**：331 条单条超长电路（最长 210 万 tokens）在 8K/16K 阶段先隔离，到 32K 退火阶段才放开 ≤4.2% 领域占比，防止切碎或稀释主体语料。
- **核心推演与互译增强（Tracks 1–5）**：用数学证明器与真实 Python 沙箱生成的四向电路互译（Track 1）、代数公理与纠错（Track 2）、紧凑推理链（Track 3）、大电路切片恢复（Track 4）及跨模态/迁移/中英双语补盲（Track 5）。
- **Epoch ≤ 4.0× 护栏**：同一分片跨 CPT 三阶段累计最多看 4 遍，防死记硬背（当前最高 `3.419×`）。
- **不可约不动点证书**：已达最优、不可再省门的样本（SFT 留 3.88% 防过度改写，RLVR 剔除防无奖励梯度）。
- **方案 B 通用回放池**：训练量子模型时掺入 15%–30% 通用 Python/数学/英文科学数据保住基本功，不占用额外通用中文回放槽。
