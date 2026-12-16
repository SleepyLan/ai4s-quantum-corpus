# `manifests/stage_manifests/` — 六份分阶段训练与消融清单说明

本目录包含由 [`pipeline/v2_packager.py`](../../pipeline/v2_packager.py)（`2.2.0`）基于精确 Qwen3 分词统计（[`../v2_exact_qwen3_stats.json`](../v2_exact_qwen3_stats.json)）生成的 **6 份训练与消融清单**。清单整合宽松开源许可与学术研究许可语料，默认关闭 LLM 文本改写消融集（`include_track6: false`），并内嵌防泄露声明与独立评测隔离审计列表。

---

## 一、六份清单总览（实测精确分词数值）

| 清单文件 | 训练阶段定位 | 上下文 / 调度 | 参考规模与领域/回放配比 | 参与分片与池内精确 Qwen3 Tokens | 关键护栏指标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`stage1_cpt_domain.json`](stage1_cpt_domain.json) | **继续预训练（一）：领域广谱打底** | `8,192` / `warmup_constant_wsd` | **228.57M**（70% 领域 `160.0M` + 30% 回放） | 16 分片 / `83,421` 条 / `176,286,419` tok | 单阶段最高 **`2.18×`**；领域内 63.35% 真实 + 36.65% 合成 |
| [`stage2_cpt_na_opt.json`](stage2_cpt_na_opt.json) | **继续预训练（二）：中性原子与优化专精** | `16,384` / `constant_stable_wsd` | **120.00M**（75% 领域 `90.0M` + 25% 回放） | 16 分片 / `104,673` 条 / `148,077,553` tok | 单阶段最高 **`1.75×`**；领域内 41.91% 真实 + 58.09% 合成 |
| [`stage3_cpt_anneal.json`](stage3_cpt_anneal.json) | **继续预训练（三）：长上下文退火** | `32,768` / `cosine_decay_to_zero_wsd` | **60.00M**（75% 领域 `45.0M` + 25% 回放） | 14 分片 / `98,088` 条 / `183,465,846` tok | 单阶段最高 **`0.72×`**；**跨三阶段累计最高 `3.419× ≤ 4.0×`** |
| [`stage4_sft_cot.json`](stage4_sft_cot.json) | **后训练（一）：紧凑思维链监督微调（CoT-SFT）** | `train_sft` 对话微调 | **85% 领域 + 15% 通用英文指令回放** | 5 源分片 / `35,283` 条 `train_sft`（源池 `73.72M` tok） | `<think>` 限长 `200–1200` tok、无自我重复循环、保留不可约证书 |
| [`stage5_rlvr_prompts.json`](stage5_rlvr_prompts.json) | **后训练（二）：可验证强化学习（RLVR）** | 三档难度课程 / `maxrl_hybrid` | 100% 严格可约简电路 + 沙箱代码题 | 5 源分片 / `62,738` 源池条（`58.60M` tok） | 剔除全部 `835` 条不可约不动点、`non_improving_reward = 0.0` |
| [`ablation_track6_llm_prose.json`](ablation_track6_llm_prose.json) | **独立消融开关：LLM 文本改写集** | `default_enabled: false` | 仅作 A/B 对照注入（默认 0%） | 1 分片 / `843` 条 / `471,291` tok | 建议上限：打底 `≤0.4418%`、退火 `≤0.5%`、累计 `≤2.0×` |

---

## 二、继续预训练三阶段配比详情（CPT）

### 2.1 通用防遗忘回放配比（Python 代码 + 符号数学 + 英文 STEM，不混入通用中文网页）

| 阶段清单 | 领域占比 | 通用回放总占比 | Python 代码 (`replay_code_python_cpp`) | 符号数学 (`replay_math_symbolic`) | 英文 STEM (`replay_stem_edu_en`) | 含回放真实数据占比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1_cpt_domain`（基础打底 8K） | 70% (`160M`) | **30%** (`68.57M`) | **14%** | **9%** | **7%** | 74.34% |
| `stage2_cpt_na_opt`（专精优化 16K） | 75% (`90M`) | **25%** (`30.00M`) | **12%** | **8%** | **5%** | 56.43% |
| `stage3_cpt_anneal`（退火长窗 32K） | 75% (`45M`) | **25%** (`15.00M`) | **10%** | **10%** | **5%** | 51.03% |

### 2.2 阶段课程、知识保持回放与长上下文策略

- **基础打底 8K（`stage1_cpt_domain.json`）**：广泛注入编译器与 SDK 源码（`f2_compilers_sdk_code` 单阶段 `2.18×`）、量子算法与哈密顿量、多方言电路互译、量子门代数公理以及跨模态/中英知识桥；同时刻意为中性原子编译核心（`f3a_neutral_atom_core`）保留重复预算（`u=0.85`，`1.123×`），留待专精阶段集中强化。
- **中性原子与优化专精 16K（`stage2_cpt_na_opt.json`）**：将中性原子编译核心权重提升至峰值（`f3a_neutral_atom_core` `u=2.6`，`1.75×`），正式引入紧凑思维链优化轨迹（`0.909×`）与大电路局部窗口切片恢复（`0.673×`），并在领域内维持 **≥20%** 基础打底语料回放防止遗忘。
- **长上下文退火 32K（`stage3_cpt_anneal.json`）**：在 `32,768` 上下文余弦退火至 0 阶段接入超长电路分片 `base/long_context_circuits/tier1_permissive.jsonl.zst`（限压为领域内 `4.21%` / 总权重 `3.16%`，仅读取 `0.027×` epoch），同时保持 **≥17%** 基础领域回放保护 SDK API 记忆。
- **阶段内难度热身**：三个 CPT 阶段均建议前 15% 步数按易→中→难三级热身，后 85% 全量随机混合。完整 19 分片权重与跨阶段累计轮次明细见 [`../tables/v2_2_stage_mixing_weights.csv`](../tables/v2_2_stage_mixing_weights.csv)。

---

## 三、后训练与消融清单说明

### 3.1 紧凑思维链监督微调（`stage4_sft_cot.json`）
- **领域内 5 类合成集权重**（合计占总采样 `85%`）：多方言互译（`track1_rosetta`）`8%`、代数公理与纠错（`track2_algebra`）`19%`、紧凑思维链轨迹（`track3_causal_cot`）`33%`、窗口切片与扰动（`track4_windowed_perturb`）`20%`、跨模态与双语/沙箱知识（`track5_crossmodal_zh`）`20%`。
- **通用英文指令回放槽位**（合计 `15%`，来自 `replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst`，`8,000` 条 / `4,247,192` tok）：`10%` 精简推理与代码 + `5%` 指令遵循护栏，保护 `IFEval`、`HumanEval+`、`LiveCodeBench` 与 `MMLU-Pro`。
- **即训导出路径**：直接指向 `exports/stage4_sft/stage4_sft_all_messages.jsonl.zst`（`35,283` 条）与 `exports/stage4_sft/stage4_sft_qco_dsl_cot.jsonl`（`21,536` 条）。

### 3.2 可验证强化学习（`stage5_rlvr_prompts.json`）
- **源池权重**：真实算法电路（`f1_circuits_alg`）`5%`、代数公理（`track2_algebra`）`15%`、紧凑优化轨迹（`track3_causal_cot`）`25%`、局部窗口扰动（`track4_windowed_perturb`）`45%`、沙箱代码题（`track5_crossmodal_zh`）`10%`。
- **三档渐进门数难度课程**（去重清洗后的实际导出条数见 [`../exports_reports/README.md`](../exports_reports/README.md)）：
  - `phase1_easy_20_60g`：`1–60` 门，`max_response_tokens = 1024`
  - `phase2_medium_60_120g`：`61–120` 门，`max_response_tokens = 2048`
  - `phase3_hard_xl_120g_plus`：`121+` 门，`max_response_tokens = 4096`
- **奖励与验证器规范**：推荐 `maxrl_hybrid`，严禁对零改进复制输出给分（`non_improving_reward = 0.0`），并剔除全部 `835` 条不可约不动点证书；奖励项涵盖语法合法性 `R_syntax`、形式化等价与沙箱验真 `R_equiv_oracle`（四层形式化验证器 / Qiskit `2.6.3` 沙箱）、代价降幅 `R_cost_reduction_delta_J`、长度预算惩罚 `P_length_budget` 与重复循环惩罚 `P_wait_loop_penalty`。

### 3.3 独立消融开关（`ablation_track6_llm_prose.json`）
- 包含 1 个由 `Qwen3-8B`（关闭思维链）生成的文本改写消融分片（`843` 条 / `471,291` 精确 Qwen3 tok），默认禁用（`default_enabled: false`）。
- 由于体量仅 `0.47M` tok，若做 A/B 对照注入，清单明确限制注入上限（CPT 基础打底 `≤0.4418%`、退火 `≤0.5%`）以避免突破 `2.0×` 重复上限导致文本分布塌缩。
