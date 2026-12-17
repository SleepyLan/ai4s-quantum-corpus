# `manifests/stage_manifests/` — 六份分阶段训练与消融清单说明

本目录包含由 [`pipeline/v2_packager.py`](../../pipeline/v2_packager.py)（`2.3.1`）基于精确 Qwen3 分词统计（[`../v2_exact_qwen3_stats.json`](../v2_exact_qwen3_stats.json)）生成的 **6 份训练与消融清单**。清单整合宽松开源许可与学术研究许可语料，默认关闭 LLM 文本改写消融集（`include_track6: false`），并内嵌防泄露声明与独立评测隔离审计列表。

---

## 一、六份清单总览（实测精确分词数值）

| 清单文件 | 训练阶段定位 | 上下文 / 调度 | 参考规模与领域/回放配比 | 参与分片与池内精确 Qwen3 Tokens | 关键护栏指标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`stage1_cpt_domain.json`](stage1_cpt_domain.json) | **继续预训练（一）：领域广谱打底** | `8,192` / `warmup_constant_wsd` | **228.57M**（70% 领域 `160.0M` + 30% 回放） | 16 分片 / `83,414` 条 / `177,110,743` tok | 单阶段最高 **`2.168×`**；领域内 62.98% 真实 + 37.02% 合成 |
| [`stage2_cpt_na_opt.json`](stage2_cpt_na_opt.json) | **继续预训练（二）：中性原子与优化专精** | `16,384` / `constant_stable_wsd` | **120.00M**（75% 领域 `90.0M` + 25% 回放） | 16 分片 / `104,666` 条 / `158,229,521` tok | 单阶段最高 **`1.608×`**；领域内 38.52% 真实 + 61.48% 合成 |
| [`stage3_cpt_anneal.json`](stage3_cpt_anneal.json) | **继续预训练（三）：长上下文退火** | `32,768` / `cosine_decay_to_zero_wsd` | **60.00M**（75% 领域 `45.0M` + 25% 回放） | 14 分片 / `98,081` 条 / `193,617,814` tok | 单阶段最高 **`0.645×`**；**跨三阶段累计最高 `3.215× ≤ 4.0×`** |
| [`stage4_sft_cot.json`](stage4_sft_cot.json) | **后训练（一）：白盒思维链监督微调（CoT-SFT）** | `train_sft` 对话微调 | **85% 领域 + 15% 通用英文指令回放** | 5 源分片 / 推荐统一纯净集 **`29,029` 条**（源池 `83.88M` tok） | 门级白盒步骤 + `<state>` 快照、`norm_lev ≤ 0.55`、0 黑盒/0 原样复制 |
| [`stage5_rlvr_prompts.json`](stage5_rlvr_prompts.json) | **后训练（二）：可验证强化学习（RLVR）** | 四档门数课程（`≤16q`）/ `maxrl_hybrid` | 100% 严格可约简电路 + 防作弊 V-Code | 5 源分片 / `62,731` 源池条（`68.75M` tok） | 与导出报告精确同步、`non_improving_reward = 0.0`、`2,381` 实盘防作弊单测 |
| [`ablation_track6_llm_prose.json`](ablation_track6_llm_prose.json) | **独立消融开关：LLM 文本改写集** | `default_enabled: false` | 仅作 A/B 对照注入（默认 0%） | 1 分片 / `843` 条 / `471,291` tok | 建议上限：打底 `≤0.4418%`、退火 `≤0.5%`、累计 `≤2.0×` |

---

## 二、继续预训练三阶段配比详情（CPT）

### 2.1 通用防遗忘回放配比（Python 代码 + 符号数学 + 英文 STEM，不混入通用中文网页）

| 阶段清单 | 领域占比 | 通用回放总占比 | Python 代码 (`replay_code_python_cpp`) | 符号数学 (`replay_math_symbolic`) | 英文 STEM (`replay_stem_edu_en`) | 含回放真实数据占比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1_cpt_domain`（基础打底 8K） | 70% (`160M`) | **30%** (`68.57M`) | **14%** | **9%** | **7%** | 74.09% |
| `stage2_cpt_na_opt`（专精优化 16K） | 75% (`90M`) | **25%** (`30.00M`) | **12%** | **8%** | **5%** | 53.89% |
| `stage3_cpt_anneal`（退火长窗 32K） | 75% (`45M`) | **25%** (`15.00M`) | **10%** | **10%** | **5%** | 48.33% |

### 2.2 阶段课程、知识保持回放与长上下文策略

- **基础打底 8K（`stage1_cpt_domain.json`）**：广泛注入编译器与 SDK 源码（`f2_compilers_sdk_code` 单阶段 `2.168×`）、量子算法与哈密顿量、多方言电路互译、量子门代数公理以及跨模态/中英知识桥；同时刻意为中性原子编译核心（`f3a_neutral_atom_core`）保留重复预算（`u=0.85`），留待专精阶段集中强化。
- **中性原子与优化专精 16K（`stage2_cpt_na_opt.json`）**：将中性原子编译核心权重提升至峰值（`f3a_neutral_atom_core` `u=2.6`，`1.608×`），正式引入门级白盒思维链优化轨迹与大电路局部窗口切片恢复，并在领域内维持 **≥20%** 基础打底语料回放防止遗忘。
- **长上下文退火 32K（`stage3_cpt_anneal.json`）**：在 `32,768` 上下文余弦退火至 0 阶段接入超长电路分片 `base/long_context_circuits/tier1_permissive.jsonl.zst`（限压为总权重 `≤3.2%`，仅读取 `~0.025×` epoch），同时保持 **≥17%** 基础领域回放保护 SDK API 记忆。
- **阶段内难度热身**：三个 CPT 阶段均建议前 15% 步数按易→中→难三级热身，后 85% 全量随机混合。完整 19 分片权重与跨阶段累计轮次明细见 [`../tables/v2_2_stage_mixing_weights.csv`](../tables/v2_2_stage_mixing_weights.csv)。

---

## 三、后训练与消融清单说明

### 3.1 白盒思维链监督微调（`stage4_sft_cot.json`）
- **白盒防毒护栏**：`require_whitebox_gate_steps: true`、`forbid_blackbox_zx_without_state: true`、`max_norm_lev: 0.55`、`include_irreducible_certificates_pct: 0`（最简不动点证书拆至独立可选文件）。
- **推荐默认导出**：`exports/stage4_sft/stage4_sft_unified_clean.jsonl.zst`（**`29,029` 条** = `21,876` 白盒电路 CoT + `7,153` 量子 SDK/互译），另有拆分文件 `stage4_sft_qco_dsl_cot.jsonl`（`21,876`）、`stage4_sft_sdk_non_qco.jsonl.zst`（`7,153`）、`stage4_sft_all_messages.jsonl.zst`（`34,182`，含代数纠错对话）与 `stage4_sft_irreducible_certificates.jsonl`（`794`）。
- **通用英文指令回放槽位**（单一条目不重复路径，合计 `15%`，来自 `replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst`，`8,000` 条 / `4,247,192` tok）：内含 `40%` 代码 / `30%` 数学推理 / `20%` 指令遵循护栏 / `10%` 通用英文，保护 `IFEval`、`HumanEval+`、`LiveCodeBench` 与 `MMLU-Pro`。

### 3.2 可验证强化学习（`stage5_rlvr_prompts.json`）
- **源池权重**：真实算法电路（`f1_circuits_alg`）`5%`、代数公理（`track2_algebra`）`15%`、白盒优化轨迹（`track3_causal_cot`）`25%`、局部窗口扰动（`track4_windowed_perturb`）`45%`、沙箱代码题（`track5_crossmodal_zh`）`10%`。
- **四档渐进门数难度课程**（与 [`../exports_reports/stage5_rlvr_export_report.json`](../exports_reports/stage5_rlvr_export_report.json) 精确同步，全部严格 `n_qubits ≤ 16` 且 `j_teacher < j_in`）：
  - `phase0_axioms_lt20g`：`1–19` 门独立热身公理（`7,451` 条），`max_response_tokens = 512`
  - `phase1_easy_20_60g`：严格 `20–60` 门（`11,124` 条），`max_response_tokens = 1024`
  - `phase2_medium_60_120g`：`61–120` 门（`6,778` 条），`max_response_tokens = 2048`
  - `phase3_hard_xl_120g_plus`：`121+` 门（`5,225` 条），`max_response_tokens = 4096`
- **奖励与验证器规范**：推荐 `maxrl_hybrid`，严禁对零改进复制输出给分（`non_improving_reward = 0.0`），并剔除全部 `794` 条不可约不动点证书；奖励项涵盖语法合法性 `R_syntax`、形式化等价与沙箱验真 `R_equiv_oracle`（四层形式化验证器 / Qiskit `2.6.3` 沙箱）、代价降幅 `R_cost_reduction_delta_J`、长度预算惩罚 `P_length_budget` 与重复循环惩罚 `P_wait_loop_penalty`。

### 3.3 独立消融开关（`ablation_track6_llm_prose.json`）
- 包含 1 个由 `Qwen3-8B`（关闭思维链）生成的文本改写消融分片（`843` 条 / `471,291` 精确 Qwen3 tok），默认禁用（`default_enabled: false`）。
- 若做 A/B 对照注入，清单限制注入上限（CPT 基础打底 `≤0.4418%`、退火 `≤0.5%`）以避免突破 `2.0×` 重复上限导致文本分布塌缩。
