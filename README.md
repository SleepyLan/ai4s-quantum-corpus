# AI4S Quantum Computing & Neutral-Atom Compilation Corpus

面向**量子计算、量子电路优化与中性原子编译**领域的大模型语料构建流水线与训练清单仓库，覆盖从原始开源数据采集、守恒清洗、形式化验证合成（全白盒门级 CoT + 中间状态快照）、通用防遗忘回放构建，到多阶段训练配比与即训集导出的完整工程链路。

> **代码与数据分层托管**：本 Git 仓库仅存放干净的流水线代码、测试、Schema、统计清单、轻量宽松许可评测基准与文档图表；完整压缩语料包挂载于集群与 [GitHub Release (`v2.3.1`)](https://github.com/SleepyLan/ai4s-quantum-corpus/releases/tag/v2.3.1) 附件，不污染 Git 历史；所有 `CC-BY-NC-SA` / `HF-gated` 外部受限基准严格**零原始题目入库**，仅留存去污染审计报告与单向哈希索引。

---

## v4.0 主线升级总览（Master Spec `L0–L4` · `Tier-S 3B` + Post-Cutoff + GPU 视觉 OCR）

本仓库现已补充完整的 **`v3.0` → `v4.0` 领域持续预训练（CPT）数据工程流水线与红队审校清单**，面向 `L0–L4` 五层互斥语料架构、Post-Cutoff（`2025.05–2026.10`）增量数据源与五级抗同构去污染，全部模块可直接复用或嵌入外部 CPT/评测流水线：

| 模块与代码入口 | 核心能力与实测产出（全部经独立红队抽样签字 + `129/129 pytest` 通过） | 清单 / 审计归档 |
| :--- | :--- | :--- |
| **`L0` 通用高密回放与 `Domain-First` 反向净身** [`pipeline/v4/l0_replay_v4.py`](pipeline/v4/l0_replay_v4.py) | 四桶 `1.038B` 唯一 `Qwen3` Tokens（`Code 341.9M` 含 `SwallowCode-v2`/`OpenCoder`/`Z3/SymPy/NetworkX/NumPy`、`Math 337.8M` 含 `LLM360/MegaMath`/`FineMath-4+`、`EN STEM 203.1M` 含 `92.3%` `peS2o`、`ZH STEM 155.2M`）；对 `L1∪L2` 反向剔除 **`0/816,671` 量子泄漏**、`0` `<\|im_start\|>` | [`manifests/v4/audit_logs/l0_replay_summary_audit.json`](manifests/v4/audit_logs/l0_replay_summary_audit.json) |
| **`L1-A/B/D` 三层同心圆文献、规范与 SE** [`pipeline/v4/l1_literature_v4.py`](pipeline/v4/l1_literature_v4.py) | `305,818` 篇 / `680.94M` Tokens；`Tier-L1-QCompilation / QComputing / Quantum` 严格互斥 `0` 冲突，含 **`4,314` 篇 Post-Cutoff `2025.05–2026.10` 宏展开 `.tex` 论文**（保留 `quantikz` 与 17 位浮点）+ 非 PDF 规范/文档/百科 + `222,609` 篇 SE 问答；自动导出 `E1` 论文关联仓清单与 `arXiv` 排重索引 | [`manifests/v4/audit_logs/l1a_arxiv_v4_audit.json`](manifests/v4/audit_logs/l1a_arxiv_v4_audit.json) |
| **`L1-B/C` GPU 视觉公式 OCR（零 `pdftotext`）** [`pipeline/v4/l1c_oa_theses_harvest.py`](pipeline/v4/l1c_oa_theses_harvest.py) · [`l1c_gpu_ocr.py`](pipeline/v4/l1c_gpu_ocr.py) | 基于 **`MinerU2.5-2509-1.2B`** 视觉解析 `279/279` 份纯 PDF（`45,009` 页 → `4,293` 章节 / `24.72M` Tokens / `478K` 公式块，括号不配平率 `0.0029%`）：覆盖 Steck / Tong / Preskill / Gottesman / Childs / Aaronson / Watrous 公开讲义 + **`206` 篇 31 校 OA 博士论文（`56.6%` 为 2025–2026）**；并预备 `3,016` 篇已去重 Tier-M 队列 | [`manifests/v4/audit_logs/l1c_oa_theses_audit.json`](manifests/v4/audit_logs/l1c_oa_theses_audit.json) |
| **`L2` 112 旗舰仓 + Post-Cutoff PR + `E1/E3`** [`pipeline/v4/crawl_112_flagship.py`](pipeline/v4/crawl_112_flagship.py) · [`l2_code_v4.py`](pipeline/v4/l2_code_v4.py) · [`mine_flagship_prs.py`](pipeline/v4/mine_flagship_prs.py) | **`112/112` 旗舰仓零缺失** + **`7,131` 条编译仓 Merged PR/Issue（`83.94%` Post-Cutoff）** + **`1,612` 个非 Fork 社区仓**（`15,064` 条 Repo-Level `import` 拓扑拼接包 / `147.79M` Tokens）；AST 精准标注 `SDK >= 2.0` vs `Legacy 0.x`、`36,160/36,160` Python `ast.parse` **`100%`**、保留 17 位浮点、严守 GPL/No-License/专有头排雷黑名单 | [`manifests/v4/audit_logs/l2_final_reverify_report.json`](manifests/v4/audit_logs/l2_final_reverify_report.json) |
| **`L3/L4` 独立 `Pool-CPT` 无偏合成** [`pipeline/v4/l3_l4_synthesizer_v4.py`](pipeline/v4/l3_l4_synthesizer_v4.py) | `278,515` 篇 / `1.345B` Tokens（`L3` 36 算法族 × 16 方言中英平行 `650.84M` + `L4` 基础态/双向门代数/硬件架构通识 `694.37M`），`seed ≥ 2,000,000` 零消耗 `Pool-SFT/RL`，`100%` Qiskit/SymPy/Stim 精确验算，零下游优化偏置 | [`manifests/v4/audit_logs/l3_bilingual_parallel_audit.json`](manifests/v4/audit_logs/l3_bilingual_parallel_audit.json) · [`l4_foundational_algebra_audit.json`](manifests/v4/audit_logs/l4_foundational_algebra_audit.json) |
| **94-源五级抗同构防火墙、排他索引与 `Qwen3` 混池** [`pipeline/v4/decontam_v4.py`](pipeline/v4/decontam_v4.py) · [`export_domain_index.py`](pipeline/v4/export_domain_index.py) · [`mix_and_package_v4.py`](pipeline/v4/mix_and_package_v4.py) | 五级去污染（L1 223 禁入 arXiv + 35 NA-CompBench 文件 + `≥2026-11-01` 时间硬截断 / L2 精确+80c锚点+13-gram+AST / L3 16-门滑窗 / L4 WL-DAG 100% 抗重标 / L5 本征谱与海森堡光锥）；全池 **`3.2365B` 精确唯一 Qwen3 Tokens**，产出 `9/9` 套 `Tier-S (3B)` / `FIM-15%` / `Tier-M (15B)` 硬上限配比配方 | [`manifests/v4/recipes/v4_exact_qwen3_stats.json`](manifests/v4/recipes/v4_exact_qwen3_stats.json) · [`manifests/v4/recipes/`](manifests/v4/recipes/) · [`catalog/PDF_DATASETS_ACCOUNTING.md`](catalog/PDF_DATASETS_ACCOUNTING.md) |

> **历史基线档案（`v2.3.1`）**：下方保留早期 `v2.3.1` 全链路说明、Release 附件清单与既有评测基准目录，便于追溯对照。

---

## 项目总览（Overview）

### 一句话定位
构建一套**零评测泄露、零语法损坏、零黑盒思维链污染、零奖励作弊、全量精确分词校准**的量子计算垂类语料库（总可训练规模 **`305,836` 条 / `479.37M` Qwen3 Tokens**），支撑 `Qwen3-1.7B / 4B / 8B` 等模型完成「**继续预训练（CPT）→ 白盒思维链微调（CoT-SFT）→ 可验证强化学习（RLVR）**」的端到端训练闭环。

### 端到端数据流总览

```mermaid
flowchart LR
    A["40 个开源/学术原始源<br/>(35 训练源 + 5 独立评测基准)"] --> B["精细清洗与去污染<br/>155,823 条严格守恒 (Δ=0)<br/>44,046 条评测集绝对隔离"]
    B --> C["基础真实语料<br/>32,054 条 / 203.32M tok<br/>(含 331 条 >32K 长电路隔离)"]
    B --> D["形式化与沙箱验证合成<br/>75,691 条 / 83.88M tok<br/>(互译/公理/白盒CoT/切片/编译知识)"]
    E["公开高质量通用源<br/>(Python/FineMath/peS2o/Tulu-3)"] --> F["通用防遗忘回放集<br/>198,091 条 / 192.17M tok<br/>(代码/数学/英文 STEM/EN 指令)"]
    C --> G["三阶段继续预训练 CPT<br/>基础打底 8K → 中性原子专精 16K → 长文退火 32K<br/>(累计最高 3.215× ≤ 4.0× 轮次)"]
    D --> G
    F --> G
    D --> H["白盒 CoT-SFT 监督微调<br/>29,029 统一纯净集 (21,876 白盒电路 CoT<br/>+ 7,153 量子 SDK) + 15% 通用回放"]
    F --> H
    D --> I["可验证强化学习 RLVR<br/>30,578 可约简电路 (≤16q, 4 档课程)<br/>+ 2,381 含实盘防作弊单测 V-Code 题"]
```

### 核心数据规模与质量门禁一览

| 维度 | 核心指标（均按 `Qwen3-1.7B` 分词器精确校验） |
| :--- | :--- |
| **领域真实语料** | `32,054` 条 / **`203.32M` tokens**（常规训练语料 `133.91M` + 独立隔离的 `>32K` 超长电路 `69.41M`） |
| **形式化/沙箱验证合成集** | `75,691` 条 / **`83.88M` tokens**（覆盖电路多方言互译、代数公理纠错、门级白盒 CoT 与 `<state>` 快照、窗口切片恢复、SDK 迁移与中性原子编译；不含 LLM 散文） |
| **通用防遗忘回放集** | `198,091` 条 / **`192.17M` tokens**（预训练回放 `187.92M`：Python 代码 / 数学 / 英文 STEM + 微调回放 `4.25M`：8,000 条英文代码/数学/指令遵循） |
| **总可训练规模** | **`305,836` 条 / `479.37M` tokens**（另保留 843 条 LLM 改写文本隔离在独立消融目录，默认关闭） |
| **独立评测隔离库** | `44,046` 条 / `29.63M` tokens（5 个公开评测基准，严禁入训，并构建五层防泄露防火墙，含 `u2/u3` 门展开零泄露校验） |
| **实测质量红线** | 清洗守恒误差 **`0`**｜Python AST 语法报错 **`0`**（全检 48,122 块）｜Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱 **`9,580/9,580` 全通过**｜白盒 SFT 黑盒跳转/纯摘要/原样复制/格式错位/评测泄露 **`0`**（`norm_lev ≤ 0.55`、均值为 `0.3536`）｜RLVR V-Code 防作弊单测 **`2,381/2,381` 实盘真值全通过且 100% 拦截 `pass`**｜跨阶段最高重复轮次 **`3.215× ≤ 4.0×`**｜单元测试 **`118/118` 全绿** |

### 训练阶段速览

| 训练阶段 | 上下文 / 调度 | 混合规模与占比 | 核心目标 |
| :--- | :--- | :--- | :--- |
| **一、继续预训练：基础打底（CPT - Base）** | `8K` / WSD 热身恒定 | `228.6M`（70% 量子领域 + 30% 通用回放） | 建立量子算法、编译器源码、OpenQASM 3.0 与基础代数表示 |
| **二、继续预训练：中性原子与优化专精（CPT - Specialization）** | `16K` / WSD 恒定 | `120.0M`（75% 量子领域 + 25% 通用回放） | 强化中性原子编译（Bloqade/QMAP/ZAC/DasAtom）、原生 CZ 调度与电路化简 |
| **三、继续预训练：长上下文退火（CPT - Annealing）** | `32K` / WSD 余弦退火 | `60.0M`（75% 量子领域 + 25% 通用回放） | 汇聚高密度推理链/论文/形式化证明，并限额（≤3.2%）引入 `>32K` 长电路 |
| **四、紧凑思维链监督微调（CoT-SFT）** | 全参 BF16 | **`29,029` 通用纯净集**（`21,876` 白盒电路 CoT 含 `12,412` `<state>` 快照 + `7,153` 量子 SDK）+ 15% 通用回放；另归档实证闭环快照 **`stage4_v2_clean`**（`18,156` 条 `91.2%` 位于 `20–120g` 高密度白盒 CoT + `5,933` SDK + 18% 回放，详见 [`stage4_v2_clean_closedloop/`](manifests/exports_reports/stage4_v2_clean_closedloop/README.md)） | 对齐可学习、结构保持的门级白盒推理（`norm_lev ≤ 0.55`，0 黑盒跳转，0 原样复制；`794` 条最简不动点单独拆至可选文件） |
| **五、可验证强化学习（RLVR）** | 四档门数课程（`≤16q`） | **`30,578` 严格可约简电路**（`Phase 0 <20g` `7,451` 独立拆分 + `Phase 1–3` `23,127`）+ **`2,381` 含实盘防作弊 `test_harness` 沙箱题** | 由数学等价验证器与 Qiskit `2.6.3`/PennyLane `0.45.1` 数值断言沙箱实时打分，零死题、零奖励作弊 |

![Corpus Scale & Composition Overview](docs/figures/01_v2_2_corpus_overview.svg)

---

## 核心方法与论文来源

本语料库从清洗、增强、回放到五阶段配比的每一项关键工程决策均锚定学术文献与技术报告，确保方法可复现、可审计（详见 [`docs/AUGMENTATION_DESIGN.md`](docs/AUGMENTATION_DESIGN.md)）：

### 1. 构建方法总览

| 链路环节 | 采用的核心方法 | 关键工程指标 |
| :--- | :--- | :--- |
| **深度清洗与防泄露** | 15 类守恒清洗隔离（`Δ=0`）+ 中性原子数字编译/模拟脉冲拆分 + `>32K` 超长电路分桶 + **五层防泄露防火墙**（精确哈希、13-gram、归一化代码指纹、OpenQASM `u2/u3` 门展开与寄存器规范指纹、比特置换不变拓扑指纹） | 清洗守恒 `Δ=0`；全库 0 评测泄露；`Qwen3-1.7B` 真实分词器精确计量 |
| **形式化与沙箱验证增强** | **神经—符号分离（Formal-First）**：确定性编译器与符号引擎生成 + **四层形式化校验器**（`L1` Clifford 稳定子表 / `L2` 精确酉矩阵 / `L3` MQT QCEC + PyZX + Haar 态矢探针 / `L4` 因果凸窗口局部证明）+ Qiskit `2.6.3`/PennyLane `0.45.1` 实时代码沙箱；涵盖**多视图等价互译**、**错题注入与对比纠错**、**门级白盒 CoT + `<state>` 快照**（`norm_lev ≤ 0.55`）、**20–60 门因果凸窗口分解回拼**与**5 主题簇中英术语桥** | 主干 0% LLM 自由散文（843 条 LLM 改写独立隔离消融）；48,122 代码块 0 AST 错；9,580/9,580 沙箱通过 |
| **通用防遗忘回放** | 放弃低信噪比通用中文网页（中英专业对齐由双语量子术语桥承担），将 25%–30% CPT / 15% SFT 回放预算全部投入高迁移率英文 **Python 代码 + 符号数学 + 英文 STEM + 分层指令遵循** | `192.17M` 精确 tokens，保护 `HumanEval+` / `LiveCodeBench` / `MMLU-Pro` / `IFEval` |
| **五阶段课程与配比** | **8K 基础打底 → 16K 专精中训 → 32K WSD 余弦退火 → 白盒 CoT-SFT → 四档 RLVR**：强制全库跨三阶段累计重复 **≤ 4.0×**、后两阶段保留 **≥17%–20%** 上游雪球回放、阶段内前 15% 易→难课程热身、`>32K` 长电路在 32K 阶段限压 **≤3.2%** | 跨阶段最高 `3.215× ≤ 4.0×`；真实领域主干占比 `50.66%` |
| **后训练去毒与防作弊** | **SFT 白盒门禁**：剔除黑盒 ZX 跳转与无步骤元数据摘要、拆离 794 条不可约原样复制不动点、合并输出统一纯净集；**RLVR 防奖励作弊**：`r_copy = 0.0`、拆分 `Phase 0 <20g` 公理、强制 `≤16q` 与实测 `j_teacher < j_in`、为全部 `2,381` 条 V-Code 题实盘烘焙变量名无关数值真值 `test_harness` | SFT 0 黑盒/0 原样复制；V-Code `2,381/2,381` 真值全通过且 100% 拦 `pass` |

### 2. 核心参考文献与技术报告来源

#### （1）数据合成、形式化验证与防模型坍塌
- **防模型坍塌与校验器护航**：Shumailov et al. (*Nature* 2024), *AI models collapse when trained on recursively generated data*; Gerstgrasser et al. (COLM 2024), *Is Model Collapse Inevitable? Accumulating Real and Synthetic Data*, [`arXiv:2404.01413`](https://arxiv.org/abs/2404.01413); *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification* (ICLR 2025), [`arXiv:2406.07515`](https://arxiv.org/abs/2406.07515)
- **多视图等价互译（Multi-View Augmentation）**：Allen-Zhu & Li (ICML 2024), *Physics of Language Models: Part 3.1*, [`arXiv:2309.14316`](https://arxiv.org/abs/2309.14316)
- **错误诊断与修复轨迹（Retry / Critique Data）**：Ye et al. (2024), *Physics of Language Models: Part 2.2 (Retry Data)*, [`arXiv:2408.16293`](https://arxiv.org/abs/2408.16293)
- **递归分解、长链推理激励与可验证量子奖励**：Ren et al. (2025), *DeepSeek-Prover-V2*, [`arXiv:2504.21801`](https://arxiv.org/abs/2504.21801); Wang et al. (2025), *OctoThinker: Mid-training Incentivizes RL Scaling*, [`arXiv:2506.20512`](https://arxiv.org/abs/2506.20512); Dupuis et al. (IBM, 2024–2025), *Qiskit Code Assistant & Quantum Verifiable Rewards*, [`arXiv:2405.19495`](https://arxiv.org/abs/2405.19495), [`arXiv:2508.20907`](https://arxiv.org/abs/2508.20907)
- **独立消融改写方法（默认关闭）**：Maini et al. (2024), *Rephrasing the Web (WRAP)*, [`arXiv:2401.16380`](https://arxiv.org/abs/2401.16380); Yang et al. (2024), *Synthetic Continued Pretraining (EntiGraph)*, [`arXiv:2409.07431`](https://arxiv.org/abs/2409.07431)

#### （2）数据配比、重复上限、回放与长上下文课程
- **领域/通用回放黄金比例**：Que et al. (NeurIPS 2024), *D-CPT Law*, [`arXiv:2406.01375`](https://arxiv.org/abs/2406.01375); Liu et al. (CMU 2025), *Midtraining Bridges Pretraining and Posttraining Distributions*, [`arXiv:2510.14865`](https://arxiv.org/abs/2510.14865); Abbes et al. (Mila/IBM CoLLAs 2025), *Revisiting Replay and Gradient Alignment for CPT*, [`arXiv:2508.01908`](https://arxiv.org/abs/2508.01908); NVIDIA (2026), *Priming Base Models for Agentic Post-Training*, [`arXiv:2610.22019`](https://arxiv.org/abs/2610.22019); Qwen2.5-Coder ([`arXiv:2409.12186`](https://arxiv.org/abs/2409.12186)); DeepSeek-Coder-V2 ([`arXiv:2406.11931`](https://arxiv.org/abs/2406.11931))
- **跨阶段重复轮次 ≤ 4.0× 护栏**：Muennighoff et al. (NeurIPS 2023), *Scaling Data-Constrained Language Models*, [`arXiv:2305.16264`](https://arxiv.org/abs/2305.16264); *Scaling Domain Data Repetition* (2026), [`arXiv:2608.14071`](https://arxiv.org/abs/2608.14071), [`arXiv:2606.24998`](https://arxiv.org/abs/2606.24998)
- **WSD 三阶段退火、雪球回放与阶段内课程**：Yang et al. (2025), *Qwen3 Technical Report*, [`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388); Cummins et al. (Meta 2024), *Large Language Model Compiler*, [`arXiv:2407.02524`](https://arxiv.org/abs/2407.02524); SmolLM2 ([`arXiv:2502.02737`](https://arxiv.org/abs/2502.02737)); Mosaic ([`arXiv:2406.03476`](https://arxiv.org/abs/2406.03476)); Zhang et al. (EACL 2026), *Beyond Random Sampling: Curriculum Learning*, [`arXiv:2506.11300`](https://arxiv.org/abs/2506.11300); *Perplexity-Aware Data Scaling Law (DOS)* (2025), [`arXiv:2512.21515`](https://arxiv.org/abs/2512.21515)
- **长上下文（32K）混配护栏**：Gao et al. (ACL 2025), *ProLong: How to Train Long-Context Language Models*, [`arXiv:2410.02660`](https://arxiv.org/abs/2410.02660); Fu et al. (ICML 2024), *Data Engineering for Scaling Language Models to 128K Context*, [`arXiv:2402.10171`](https://arxiv.org/abs/2402.10171)

#### （3）量子编译引擎、形式化验证器与评测基准
- **等价验证与仿真工具**：MQT QCEC ([`arXiv:2004.08420`](https://arxiv.org/abs/2004.08420))、PyZX ([`arXiv:1904.04735`](https://arxiv.org/abs/1904.04735))、Stim ([`arXiv:2103.02202`](https://arxiv.org/abs/2103.02202))
- **中性原子编译与形式化量子定理库**：Enola ([`arXiv:2405.06183`](https://arxiv.org/abs/2405.06183))、DasAtom ([`arXiv:2408.08288`](https://arxiv.org/abs/2408.08288))、ZAC ([`arXiv:2411.11784`](https://arxiv.org/abs/2411.11784))、DeepMind Formal Quantum Computation ([`arXiv:2611.09822`](https://arxiv.org/abs/2611.09822))
- **独立评测隔离库**（严禁入训）：QCircuitBench ([`arXiv:2410.07961`](https://arxiv.org/abs/2410.07961))、Qiskit HumanEval ([`arXiv:2406.14712`](https://arxiv.org/abs/2406.14712))、QuanBench+ ([`arXiv:2604.08570`](https://arxiv.org/abs/2604.08570))、quantum-api-drift ([`arXiv:2607.04072`](https://arxiv.org/abs/2607.04072))、V1 锁定 QCO 基准（[`benchmarks/v1/`](benchmarks/v1/README.md)，206 条）与 V2 权威外部 QCO 基准（[`benchmarks/v2_external/`](benchmarks/v2_external/README_v2_dedup_report.md)，121 条：`meamy/feynman`、`VOQC/Nam`、`RevLib`、`pnnl/QASMBench`、`LuWu` QEC/态制备/哈密顿量）

---

## 独立量子评测基准体系（[`benchmarks/`](benchmarks/README.md)）

仓库统一维护 **7 套宽松许可 / 原创净室评测基准（完整归档）** 与 **3 套外部受限基准审计报告（`CC-BY-NC-SA` / `HF-gated`，零原始题目入库）**，全部与 `ai4s_corpus_v2_3` 训练语料**严格零泄露隔离、严禁用于任何阶段训练**：

| 评测基准 | 领域与核心评测维度 | 规模（N） | 许可与归档状态 | 防泄露黑名单 / 审计摘要 |
| :--- | :--- | :--- | :--- | :--- |
| **[`v1/`](benchmarks/v1/README.md)** | 离散 Clifford+T 线路优化（Suites A/B/C） | **`206`**（`191` 可化简 / `15` 不可化简，`3–15q`） | 宽松 / 原创（完整归档） | `eval_hashes.json`（`206` canon/relabel）；5 编译器 `100%` Equiv |
| **[`v2_external/`](benchmarks/v2_external/README_v2_dedup_report.md)** | 外部 OOD 线路优化（Suites D/E/F） | **`121`**（`115` 可化简 / `6` 不可化简，`4–16q`） | 宽松 / 公开库（完整归档） | `v2_eval_hashes.json`（`121`）；扫 `103,814` 哈希 `0` 重叠 |
| **[`irreducible_100/`](benchmarks/irreducible_100/README.md)** | 非平凡 Clifford+T 不可约不动点（Exact V-L2） | **`100`**（100% 5-编译器不动点，`4–10q, T≥4`） | 原创净室（完整归档） | `irreducible_100_hashes.json`（`100`）；扫 `124,389` 哈希 `0` 重叠 |
| **[`long_stress_50/`](benchmarks/long_stress_50/README.md)** | 长线路迭代窗口压测（`200–800g`） | **`50`**（**`34` net-new** + `16` 复用 V2，`10–16q`） | 原创净室 + V2（完整归档） | `long_stress_50_hashes.json`（`50` / `34` net-new）；`0` 泄露 |
| **[`hamsim_vqe/`](benchmarks/hamsim_vqe/README.md)** | 哈密顿量 Trotter / 防作弊 VQE / QAOA / PennyLane | **`96`**（`7A` 36 + `7B` 36 + `7C` 24，`4–8q`） | 原创净室（完整归档） | `hamsim_vqe_hashes.json`（`96`）；金标 `96/96`、作弊拦截 `576/576` |
| **[`rosetta_na/`](benchmarks/rosetta_na/README.md)** | Rosetta 互译 + 中性原子编译 / 2D AOD + IBM OOD | **`170`**（`60 + 30 + 60 + 20`，`2–8q`） | 原创净室（完整归档） | `rosetta_na_hashes.json`（`479` + WL-DAG/skeleton）；金标 `170/170` |
| **[`zh_qiskit_exec/`](benchmarks/zh_qiskit_exec/README.md)** | 中英平行纯 Qiskit `2.6.3` / PennyLane 执行（`Δ_ZH-EN`） | **`227`**（`187` 去重唯一） | **Apache-2.0 / MIT**（完整归档） | 源自 `base/eval_isolated/`；金标 `227/227`、`pass`/空电路作弊 `0/227` |
| **[`QuantumBench`](benchmarks/external_nc_eval_reports/README.md)** | 8 选 1 量子科学 MCQ（`A–H`） | **`769`**（`358` 核心量子 / **`763` Clean**） | `CC-BY-NC-SA-eval-only`（**仅审计报告**） | `quantumbench_decontam_report.json`（4 分片 13-gram `99.22%` 净） |
| **[`UGPhysics-QM`](benchmarks/external_nc_eval_reports/README.md)** | 双语平行量子力学符号推导（EN+ZH） | **`400`**（`200` 对 / **`398` Clean**） | `CC-BY-NC-SA-4.0-eval-only`（**仅审计报告**） | `ugphysics_qm_*_report.json`（6 分片 `99.5%` 净；SymPy `400/400`） |
| **[`GPQA Diamond`](benchmarks/external_nc_eval_reports/README.md)** | 研究生级科学 4 选 1 MCQ（`A–D`） | **`198`**（**`86` Physics** + `93` Chem + `19` Bio） | `HF-gated`（**零原始数据**） | 通过 `qco-scaling-lab` + `HF_TOKEN` 按需本地安全拉取 |

- **联合防泄露哈希黑名单（Combined Anti-Leakage Blacklist）**：所有下游训练与导出脚本的 `--eval_hashes` 必须联合加载全部 **6 份结构化哈希黑名单**——4 套离散 Clifford+T QCO 基准（`v1` + `v2_external` + `irreducible_100` + `long_stress_50`）合并去重共 **`461`** 个唯一 `canonical_hash` / `relabel_hash`；叠加 `hamsim_vqe`（`96`）与 `rosetta_na`（`479`）全量 6 份合并去重共 **`1,036`** 个唯一 `canonical_hash` / `relabel_hash`（除预设 `v2_external`×`long_stress_50` 16 条复用外，跨套件重叠均为 `0`），另配合 `base/eval_isolated/` 针对 `zh_qiskit_exec` 上游 3 源的 13-gram 与签名防火墙。

### 1. V1 权威锁定评测集（[`benchmarks/v1/`](benchmarks/v1/README.md)，206 条，Suites A/B/C）
- **权威快照**：同步自 `sczc457` 主实验集群（`v1_eval.jsonl` SHA-256 `54a267c7...`，`eval_hashes.json` SHA-256 `d6f5a970...`），规模 `3 <= n_qubits <= 15`、`15 <= n_gates <= 280`（`191` 可化简 / `15` 不可化简）。
- **三大套件**：Suite A（合成留出集 90 条：Easy 30 + Medium 30 + Hard 30）、Suite B（Feynman Clifford+T 36 条）、Suite C（MQT-Bench / OOD 算法 80 条）。
- **经典基线（口径 A，5 款编译器全量 100% Equiv@1）**：`qiskit_o3` CompAcc@1 `48.5%`（ΔJ `+2.17%`）、`pyzx_full` `60.2%`（`+4.40%`）、`local_peephole` `87.9%`（`+11.57%`）、`pyzx_teleport` `91.8%`（`+16.97%`）、`luwu` **`93.7%`**（**`+27.64%`**）。

### 2. V2 权威外部 OOD 评测集（[`benchmarks/v2_external/`](benchmarks/v2_external/README_v2_dedup_report.md)，121 条，Suites D/E/F）

作为下游模型外推能力评测基准，与既有 V1（206 条）及全量 `v2.3.1` 训练语料（扫描 `103,814` 个规范哈希 / `101,559` 个重标不变哈希）**严格零泄露互补**（`canonical_hash` / `relabel_hash` 重叠均为 `0`），严禁用于任何阶段训练：

- **三大套件（共 121 条，`4 <= n_qubits <= 16`、`15 <= n_gates <= 393`；115 条可化简 / 6 条不可化简）**：
  - **Suite D（45 条）**：官方 `meamy/feynman`（16）+ `VOQC/Nam`（2）+ `RevLib`（27）标准库
  - **Suite E（38 条）**：`pnnl/QASMBench` 真实量子算法库（`small` 30 + `medium` 8）
  - **Suite F（38 条）**：团队 `LuWu_github` 物理、纠错码（`[[5,1,3]]`、Steane `[[7,1,3]]`、RM15 `[[15,1,3]]`、15-to-1 MSD）、态制备（W/Dicke/AKLT/化学稀疏态）、Pauli-Trotter 哈密顿量模拟与 QFT/算术套件
- **5 款经典编译器精确验证基线（605/605 次精确等价验证全通过，对齐口径 A）**：

| 经典编译器 | N | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 121 | 100.0% | 64.5% | 69.4% | 67.8% | 100.0% | +5.00% | +0.44% | +2.44% | 0.0% | 0.0% |
| `pyzx_full` | 121 | 100.0% | 64.5% | 66.9% | 67.8% | 50.0% | +15.88% | +31.91% | -34.20% | 0.0% | 59.5% |
| `local_peephole` | 121 | 100.0% | 79.3% | 84.3% | 83.5% | 100.0% | +11.03% | +9.35% | +2.44% | 1.7% | 61.2% |
| `pyzx_teleport` | 121 | 100.0% | 86.8% | 91.7% | 91.3% | 100.0% | +15.85% | +10.30% | +7.93% | 0.0% | 82.6% |
| `luwu` | 121 | 100.0% | 91.7% | **95.0%** | **96.5%** | 66.7% | **+34.22%** | **+31.91%** | **+30.60%** | **66.9%** | **90.1%** |

---

## 仓库目录结构（每个文件夹均含详细 `README.md`）

```text
ai4s-quantum-corpus/
├── README.md                    # 项目总览与快速上手（本文件）
├── pyproject.toml               # Python 项目配置与分层可选依赖
├── docs/                        # 完整语料白皮书、合成方法论与 4 张矢量统计图
│   ├── README.md
│   ├── CORPUS_REPORT_V2.2.md    # 详细技术报告（全部 40 原始源 URL、合成构成、回放源与配比表）
│   ├── AUGMENTATION_DESIGN.md   # 形式化验证合成、白盒 CoT 约束与数据配比文献依据
│   └── figures/                 # 4 张可直接预览的矢量 SVG 统计图表
├── pipeline/                    # 数据采集、清洗、形式化验证合成、回放抽样、配比与导出源码
│   ├── README.md
│   └── analytics/               # 分布统计、精确分词校准与可视化分析库
├── manifests/                   # 清洗审计、精确分词统计、训练阶段清单、SHA256 与 CSV 汇总表
│   ├── README.md
│   ├── stage_manifests/         # 各训练阶段数据混合权重清单与消融开关
│   ├── exports_reports/         # CoT-SFT 与 RLVR 导出报告、实证闭环 SFT 快照清单及校验码
│   ├── replay_reports/          # 通用防遗忘回放集统计与校验码
│   ├── track_stats/             # 各类合成数据集生成与验证日志汇总
│   └── tables/                  # 4 张可直接导入 Excel / Pandas 的 CSV 汇总表
├── benchmarks/                  # 独立评测基准体系（7 套宽松许可/净室基准 + 3 套外部受限审计报告，联合 1,036 唯一哈希黑名单）
│   ├── README.md
│   ├── v1/                      # V1 权威锁定 QCO 基准（206 条：Suite A 合成 + Suite B Feynman + Suite C MQT）
│   ├── v2_external/             # V2 权威外部 OOD 基准（121 条：Feynman/Nam/RevLib + QASMBench + LuWu）
│   ├── irreducible_100/         # 非平凡 Clifford+T 不可约不动点基准（100 条，Exact V-L2）
│   ├── long_stress_50/          # 长线路迭代窗口压测基准（50 条：34 net-new 400–800g + 16 复用 V2）
│   ├── hamsim_vqe/              # 哈密顿量 Trotter / 防作弊 VQE / 加权 QAOA / PennyLane 基准（96 条）
│   ├── rosetta_na/              # Rosetta 互译 + 中性原子原生编译 / 2D AOD + IBM OOD 探针（170 条）
│   ├── zh_qiskit_exec/          # 中英平行纯 Qiskit 2.6.3 / PennyLane 执行基准（227 对，Apache-2.0/MIT）
│   └── external_nc_eval_reports/# QuantumBench / UGPhysics-QM / GPQA Diamond 审计报告与拉取指南（零原始题目）
├── catalog/                     # 40 个原始数据源目录、许可说明与官方 URL（notion_catalog.json）
├── schemas/                     # 统一 JSONL 数据格式规范（record_schema.json）
├── scripts/                     # 集群复现脚本、图表/CSV 生成脚本与 Release 校验解压脚本
└── tests/                       # 118 项端到端、防毒门禁、防作弊与回归单元测试套件
```

---

## 快速上手

### 1. 运行全量单元测试（仅需 Python 3.10+ 与 NumPy）

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 下载并校验语料压缩包（GitHub Release `v2.3.1`，共 ~425 MB）

| Release 附件 | 体积 | 内容说明 |
| :--- | ---: | :--- |
| `ai4s_corpus_v2.3.1_core_domain.tar` | **116 MB** | 真实清洗语料（0 MQT-Bench DJ 泄露）+ 独立评测集 + 全部白盒验证合成集 + 清单文件 |
| `ai4s_corpus_v2.3.1_exports.tar.zst` | **50 MB** | CoT-SFT（统一纯净集/纯电路白盒 CoT/纯量子 SDK/独立不动点）与 RLVR（4 档 `≤16q` 可约简电路 + 2,381 实盘防作弊 V-Code 单测）直接可训导出文件 |
| `ai4s_corpus_v2.3.1_replay_scheme_b.tar` | **251 MB** | 通用防遗忘回放集（Python 代码 + 数学 + 英文 STEM + 8K 英文指令） |
| `stage4_v2_clean_closedloop_sft.tar.gz` | **7.2 MB** | 实证闭环 Stage-4 白盒 CoT-SFT 主线快照（`18,156` QCO `91.2%` 位于 `20–120g` + `5,933` SDK + 统计与 V1 锁表，V1+V2 双重 `0` 泄露，SHA-256 `6137ce1f...`） |
| `v1_qco_eval.tar.gz` | **72 KB** | V1 权威锁定量子线路优化评测集（206 条 Suites A/B/C + 哈希黑名单 + 口径 A 经典基线，SHA-256 `94caa535...`） |
| `v2_external_qco_eval.tar.gz` | **53 KB** | V2 权威外部 OOD 量子线路优化评测集（121 条 Suites D/E/F + 哈希黑名单 + 口径 A 经典基线 + 去重审计报告，SHA-256 `349e1119...`） |
| `capability_eval_benchmarks_v2.3.1.tar.gz` | **342 KB** | P0+P1 宽松许可能力评测归档包（`irreducible_100` 100 + `long_stress_50` 50 + `hamsim_vqe` 96 + `rosetta_na` 170 + `zh_qiskit_exec` 227，含全套防泄露哈希/基线/验证报告/SHA256SUMS，零 NC/门控原始数据，SHA-256 `86a3a28f...`） |
| `RELEASE_SHA256SUMS.txt` | 307 B | 上述 3 个主语料归档包的 SHA256 校验码（同步存于 [`manifests/RELEASE_SHA256SUMS.txt`](manifests/RELEASE_SHA256SUMS.txt)） |

一键拉取、校验并解压到目标目录：

```bash
gh release download v2.3.1 -D ./downloads
./scripts/verify_release_assets.sh ./downloads ./ai4s_corpus_v2_3
```

### 3. 从 `manifests/` 一键重新生成矢量图表与 CSV 汇总表

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```

---

## 深入阅读

- **完整数据白皮书**（含 40 个原始数据源 URL、各类合成构成、回放源与详细配比表）：[`docs/CORPUS_REPORT_V2.2.md`](docs/CORPUS_REPORT_V2.2.md)
- **数据增强与验证方法论**（含白盒 CoT 设计规范、参考文献与四层等价校验架构）：[`docs/AUGMENTATION_DESIGN.md`](docs/AUGMENTATION_DESIGN.md)
- **流水线模块与 CLI 文档**：[`pipeline/README.md`](pipeline/README.md)
- **训练清单与下游接入说明**：[`manifests/README.md`](manifests/README.md)
