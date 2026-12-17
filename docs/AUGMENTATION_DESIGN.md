# 形式化验证数据合成与训练配比方法论

本文档说明本语料库在**合成数据构建、等价性形式化校验、五层防泄露隔离与多阶段训练配比**上的核心设计原则与文献依据。

---

## 一、核心设计原则：形式化验证优先（Formal-First Neuro-Symbolic）

通用大语言模型在未经领域训练前直接生成量子电路优化轨迹时，普遍存在严重的代数幻觉（如错误断言 $Y^2 = Z$、$(T^\dagger)^2 = S$ 或混淆 `CX;T;CX` 与受控 $T$ 门）以及思维链自疑循环。直接用未经验证的 LLM 输出自训练会引发分布坍塌（Shumailov et al., *Nature* 2024）。

因此，本语料库严格采用**神经—符号分离**原则：

1. **零 LLM 幻觉主干**：全部 **75,691 条（83.88M Qwen3 tokens）**核心合成样本均由确定性编译器、符号重写引擎与真实运行沙箱生成，并经严格数学等价校验或 Python AST/沙箱执行通过后才允许落盘。
2. **LLM 改写独立隔离**：基于 `Qwen3-8B`（关闭思维链模式）对学术散文进行的复述改写实验集（`843` 条 / `0.47M` tokens）单独存放在 `synthetic_ablation/`，默认不参与训练，仅用于可控 A/B 消融验证。

---

## 二、五大验证合成模块与解决的能力缺口

| 合成模块 | 对应实现文件 | 解决的数据缺口 | 核心构造方法 |
| :--- | :--- | :--- | :--- |
| **1. 多方言电路等价互译** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) | 原始公开电路 98% 为旧版 OpenQASM 2.0 + `CX`，极缺 OpenQASM 3.0 与中性原子原生 `{CZ, Rx, Ry, Rz}` 门集 | 将同一电路确定性编译为 OpenQASM 2.0 / OpenQASM 3.0 / 原生 CZ / QCO DSL 四种等价视图，参考 Multi-View Augmentation（Allen-Zhu & Li, ICML 2024）提升闭卷提取能力 |
| **2. 量子门代数公理与纠错对比** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) | 预训练模型缺乏底层 Clifford+T / CZ 门代数消去与错题辨识能力 | 构造正样本代数恒等式练习（SFT 严格降代价 `dJ < 0`、带实例化具体比特门级步骤且 `norm_lev ≤ 0.55`），并程序化注入真实非等价错误（验证确不等价）生成「诊断错误 → 给出修复」对比轨迹（参考 Retry Data, Ye et al. 2024；Critique Fine-Tuning, 2025） |
| **3. 门级白盒 CoT 电路优化轨迹** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) | 黑盒全局 ZX 跳转（`norm_lev ~ 0.83`）难以自回归学习，且无步骤摘要与原样复制易诱发 SFT 坍塌 | CPT 保留多编译器对比案例；SFT 全部采用可追溯的局部窥孔与逆向扰动白盒重写（具体门+比特操作 + 经校验的中间 `<state>` 电路快照，`norm_lev ≤ 0.55`，`<think> ≤ 1,200` tok、零黑盒跳转与自疑循环）；`794` 条最简不动点证书独立拆分不默认混入 |
| **4. 大电路局部窗口切片与扰动恢复** | [`pipeline/aug_tracks_1_4.py`](../pipeline/aug_tracks_1_4.py) | 全电路端到端微调在 120–240+ 门长电路上难以泛化 | 基于因果凸窗口（`20–60` 门）进行白盒局部切片优化与父空间回拼（Least-to-Most / DeepSeek-Prover-V2 递归分解思想），所有窗口切片、父电路回拼与结构扰动均输出具体父比特门级步骤与中间 `<state>` 快照，彻底杜绝纯元数据摘要模板 |
| **5. 跨模态知识、SDK 迁移与中性原子编译** | [`pipeline/aug_track5_knowledge.py`](../pipeline/aug_track5_knowledge.py) | 中性原子源码稀缺、Qiskit 0.x→2.x API 漂移严重、中英量子术语断层、裸电路缺乏结构解释 | 涵盖跨模态文档代码对齐、Qiskit `2.6.3` 沙箱验证迁移、AST 边界完整的中性原子编译代码、5 主题簇内中英术语桥、原生 CZ 分解与里德堡并行调度、裸电路结构等价推理，以及高质量学术问答与无图注论文推导 |

---

## 三、四层确定性校验器与实时代码沙箱

实现于 [`pipeline/aug_verifier.py`](../pipeline/aug_verifier.py)，任何电路变换均按比特规模与门集自动路由至最严格的确定性证明层，未通过即 fail-closed 拒收：

| 校验层级 | 适用范围 | 判定引擎与容差 |
| :--- | :--- | :--- |
| **L1：Clifford 稳定子表校验** | 纯 Clifford 电路（$n \le 100$） | `stim.Tableau` / `qiskit.quantum_info.Clifford` 精确辛矩阵与符号一致（零数值误差） |
| **L2：精确酉矩阵等价校验** | 通用 / Clifford+T / 参数化电路（$n \le 10$） | 精确酉矩阵 up to global phase 比较（$\epsilon = 10^{-8}$） |
| **L3：混合形式化 + 随机探针** | 中等规模非 Clifford 电路（$10 < n \le 24$） | `mqt.qcec` 决策图 / `pyzx` ZX 演算约简 + 8 组确定性 Haar/计算基态矢量探针（$\epsilon = 10^{-9}$） |
| **L4：构造保持局部证明** | 大规模电路（$n > 24$）与窗口切片 | 仅接受由局部经 L1/L2 认证的因果凸子窗口拼接、构造保持 ZX 规则或精确门宏替换组成的变换 |
| **代码沙箱与 AST 门禁** | 全部 Python / Qiskit / PennyLane / Bloqade 代码块 | 全部围栏代码块强制通过 `ast.parse()`（零截断语法错）；可运行样例在隔离 `Qiskit 2.6.3 + PennyLane 0.45.1` 沙箱实测零报错、零旧版废弃警告 |

---

## 四、五层防泄露防火墙

为防止经过格式改写、比特重标号或局部切片的电路间接撞题评测集，所有真实清洗与合成流程均执行**种子准入前过滤 + 产出后五层复查**（[`pipeline/dedup_decontam.py`](../pipeline/dedup_decontam.py) 与 [`pipeline/aug_verifier.py`](../pipeline/aug_verifier.py)）：

1. **精确文本与规范哈希**：比对全部 `44,046` 条独立评测记录（`58,749` 条精确哈希）及锁定基准 `eval_hashes.json`（`206` canonical + `206` qubit-relabel 哈希）。
2. **13-gram 文本与短片段匹配**：覆盖 `138.6 万` 13-gram 文本指纹与 `4,033` 短片段。
3. **归一化代码指纹**：剥离注释与空白后的代码块哈希及 `134.4 万` 归一化代码 13-gram。
4. **OpenQASM 规范指纹与保留族黑名单**：寄存器 alpha 规范化电路指纹（`16,142` 条）+ 屏蔽 `qwalk` 保留算法族与 52 个 Feynman OOD 评测电路词干。
5. **置换不变拓扑结构指纹**：基于活跃比特数、门类型多重集、两比特交互图度序列与深度层哈希的置换不变指纹（`5,432` 条），撞车即触发精确等价核验与隔离。

---

## 五、多阶段配比与防遗忘理论依据

- **精确词元加权与重复轮次上限**：按 `Qwen3` 真实 token 数加权采样，并依据 Muennighoff et al.（*Scaling Data-Constrained Language Models*）将全库每个分片跨三阶段 CPT 的累计有效轮次严格控制在 **`≤ 4.0×`**（实测最高 `3.215×`），避免小分片过采样退化。
- **白盒 CoT 可学习性与防坍塌门禁**：在 SFT 导出阶段（[`pipeline/v2_export_posttrain.py`](../pipeline/v2_export_posttrain.py)）强制拦截所有无 `<state>` 快照的全局黑盒 ZX 跳转、无具体门操作的纯元数据摘要、高编辑距离跳变（`norm_lev > 0.55`）与 OpenQASM/DSL 提示格式错位，并将最简不动点证书拆至独立可选文件，同步导出「白盒电路 CoT + 量子 SDK/互译」统一纯净训练集（`stage4_sft_unified_clean.jsonl.zst`）。
- **阶段递进与雪球回放**：参照 Qwen3、Meta LLM Compiler、NVIDIA Nemotron Priming 与 Abbes (2025)，采用 **8K 基础打底 → 16K 专精中训 → 32K WSD 余弦退火**三阶段递进；后两阶段保留 `≥17%–20%` 基础代码/文档雪球回放，且每阶段前 15% 步采用由浅入深难度预热（Zhang et al., EACL 2026）。
- **通用防遗忘回放策略**：参照 Qwen2.5-Coder、DeepSeek-Coder-V2、IBM Qiskit Code Assistant 与 Apple（ICML 2025）遗忘标度律，在 400M 级 CPT 预算下将 25%–30% 回放槽（SFT 为 15%）集中投入 **Python 代码、符号数学与英文 STEM/指令遵循**，同时保护通用能力与促进科学推理正迁移。
- **长上下文混配护栏**：参照 ProLong（Gao et al. 2024），`>32K` 超长单调电路在 8K/16K 阶段完全隔离，在 32K 退火阶段严格限制在总混合比 `3.2%` 以内。

---

## 六、核心参考文献索引

- **合成数据与防模型坍塌**：
  - Allen-Zhu & Li (ICML 2024), *Physics of Language Models: Part 3.1*, [`arXiv:2309.14316`](https://arxiv.org/abs/2309.14316)
  - Ye et al. (2024), *Physics of Language Models: Part 2.2 (Retry Data)*, [`arXiv:2408.16293`](https://arxiv.org/abs/2408.16293)
  - Shumailov et al. (*Nature* 2024), *AI models collapse when trained on recursively generated data*
  - Gerstgrasser et al. (COLM 2024), *Is Model Collapse Inevitable? Accumulating Real and Synthetic Data*, [`arXiv:2404.01413`](https://arxiv.org/abs/2404.01413)
  - *Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification* (ICLR 2025), [`arXiv:2406.07515`](https://arxiv.org/abs/2406.07515)
  - Maini et al. (2024), *Rephrasing the Web (WRAP)*, [`arXiv:2401.16380`](https://arxiv.org/abs/2401.16380); Yang et al. (2024), *EntiGraph*, [`arXiv:2409.07431`](https://arxiv.org/abs/2409.07431) *(仅用于独立隔离消融集)*
- **数据配比、重复上限、回放与长上下文课程**：
  - Muennighoff et al. (NeurIPS 2023), *Scaling Data-Constrained Language Models*, [`arXiv:2305.16264`](https://arxiv.org/abs/2305.16264); *Scaling Domain Data Repetition* (2026), [`arXiv:2608.14071`](https://arxiv.org/abs/2608.14071), [`arXiv:2606.24998`](https://arxiv.org/abs/2606.24998)
  - Que et al. (NeurIPS 2024), *D-CPT Law*, [`arXiv:2406.01375`](https://arxiv.org/abs/2406.01375); Liu et al. (CMU 2025), *Midtraining Bridges Pretraining and Posttraining Distributions*, [`arXiv:2510.14865`](https://arxiv.org/abs/2510.14865)
  - Abbes et al. (Mila/IBM CoLLAs 2025), *Revisiting Replay and Gradient Alignment for CPT*, [`arXiv:2508.01908`](https://arxiv.org/abs/2508.01908); NVIDIA (2026), *Priming Base Models for Agentic Post-Training*, [`arXiv:2610.22019`](https://arxiv.org/abs/2610.22019)
  - Qwen2.5-Coder ([`arXiv:2409.12186`](https://arxiv.org/abs/2409.12186)); DeepSeek-Coder-V2 ([`arXiv:2406.11931`](https://arxiv.org/abs/2406.11931)); Yang et al. (2025), *Qwen3 Technical Report*, [`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388)
  - Cummins et al. (Meta 2024), *Large Language Model Compiler*, [`arXiv:2407.02524`](https://arxiv.org/abs/2407.02524); SmolLM2 ([`arXiv:2502.02737`](https://arxiv.org/abs/2502.02737)); Mosaic ([`arXiv:2406.03476`](https://arxiv.org/abs/2406.03476)); Zhang et al. (EACL 2026), *Beyond Random Sampling*, [`arXiv:2506.11300`](https://arxiv.org/abs/2506.11300); *DOS* ([`arXiv:2512.21515`](https://arxiv.org/abs/2512.21515))
  - Gao et al. (ACL 2025), *ProLong*, [`arXiv:2410.02660`](https://arxiv.org/abs/2410.02660); Fu et al. (ICML 2024), *128K Context Data Engineering*, [`arXiv:2402.10171`](https://arxiv.org/abs/2402.10171)
- **推理激励、形式化证明与量子领域工具/基准**：
  - Wang et al. (2025), *OctoThinker: Mid-training Incentivizes RL Scaling*, [`arXiv:2506.20512`](https://arxiv.org/abs/2506.20512); Ren et al. (2025), *DeepSeek-Prover-V2*, [`arXiv:2504.21801`](https://arxiv.org/abs/2504.21801)
  - Dupuis et al. (IBM, 2024–2025), *Qiskit Code Assistant & Quantum Verifiable Rewards*, [`arXiv:2405.19495`](https://arxiv.org/abs/2405.19495), [`arXiv:2508.20907`](https://arxiv.org/abs/2508.20907)
  - QCircuitBench ([`arXiv:2410.07961`](https://arxiv.org/abs/2410.07961)), Qiskit HumanEval ([`arXiv:2406.14712`](https://arxiv.org/abs/2406.14712)), QuanBench+ ([`arXiv:2604.08570`](https://arxiv.org/abs/2604.08570)), quantum-api-drift ([`arXiv:2607.04072`](https://arxiv.org/abs/2607.04072))
  - MQT QCEC ([`arXiv:2004.08420`](https://arxiv.org/abs/2004.08420)), PyZX ([`arXiv:1904.04735`](https://arxiv.org/abs/1904.04735)), Stim ([`arXiv:2103.02202`](https://arxiv.org/abs/2103.02202)), Enola ([`arXiv:2405.06183`](https://arxiv.org/abs/2405.06183)), DasAtom ([`arXiv:2408.08288`](https://arxiv.org/abs/2408.08288)), ZAC ([`arXiv:2411.11784`](https://arxiv.org/abs/2411.11784)), DeepMind Formal Quantum Computation ([`arXiv:2611.09822`](https://arxiv.org/abs/2611.09822))
