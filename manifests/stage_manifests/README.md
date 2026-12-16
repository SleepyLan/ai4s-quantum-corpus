# `manifests/stage_manifests/` — 六份分阶段训练清单说明

本目录包含由 [`pipeline/v2_packager.py`](../../pipeline/v2_packager.py)（`2.2.0`）基于精确 Qwen3 分词统计（[`../v2_exact_qwen3_stats.json`](../v2_exact_qwen3_stats.json)）生成的 **6 份训练与消融清单**，整合开源宽松许可（Tier-1）与学术研究许可（Tier-2）数据，默认关闭 LLM 散文合成轨道（`include_track6: false`），并内嵌防泄露声明与隔离评测集审计列表。

---

## 一、六份清单总览（V2.2 实测数值）

| 清单文件 | 阶段定位 | 上下文 / 调度 | 参考规模与领域/回放比 | 参与分片与池内精确 Qwen3 Tokens | 关键护栏指标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`stage1_cpt_domain.json`](stage1_cpt_domain.json) | Stage 1：CPT DAPT 广谱打底 | `8,192` / `warmup_constant_wsd` | **228.57M**（70% 领域 `160.0M` + 30% 回放） | 16 分片 / `83,421` 条 / `176,286,419` tok | 单阶段最高 **`2.18×`**；领域内 63.35% 真实 + 36.65% 合成 |
| [`stage2_cpt_na_opt.json`](stage2_cpt_na_opt.json) | Stage 2：CPT TAPT 中性原子优化 | `16,384` / `constant_stable_wsd` | **120.00M**（75% 领域 `90.0M` + 25% 回放） | 16 分片 / `104,673` 条 / `148,077,553` tok | 单阶段最高 **`1.75×`**；领域内 41.91% 真实 + 58.09% 合成 |
| [`stage3_cpt_anneal.json`](stage3_cpt_anneal.json) | Stage 3：CPT WSD 退火与长上下文 | `32,768` / `cosine_decay_to_zero_wsd` | **60.00M**（75% 领域 `45.0M` + 25% 回放） | 14 分片 / `98,088` 条 / `183,465,846` tok | 单阶段最高 **`0.72×`**；**跨三阶段最高累计 `3.419× ≤ 4.0×`** |
| [`stage4_sft_cot.json`](stage4_sft_cot.json) | Stage 4：紧凑可验证 CoT-SFT | `train_sft` 对话微调 | **85% 领域 + 15% EN SFT 回放** | 5 源分片 / `35,283` 条 `train_sft`（源池 `73.72M` tok） | `<think>` `200–1200` tok、0 wait-loop、保留不可约证书 |
| [`stage5_rlvr_prompts.json`](stage5_rlvr_prompts.json) | Stage 5：可验证强化学习（RLVR） | 3 阶段难度课程 / `maxrl_hybrid` | 100% 严格可约简电路 + `V-Code` 沙箱题 | 5 源分片 / `62,738` 源池条（`58.60M` tok） | 剔除全部 `835` 条不可约证书、`non_improving_reward = 0.0` |
| [`ablation_track6_llm_prose.json`](ablation_track6_llm_prose.json) | Track 6：LLM 散文独立消融开关 | `default_enabled: false` | 仅作 A/B 对照注入（默认 0%） | 1 分片 / `843` 条 / `471,291` tok | 建议上限：Stage 1 `≤0.4418%`、Stage 3 `≤0.5%`、累计 `≤2.0×` |

---

## 二、CPT 三阶段详细配置（Stage 1 → 2 → 3）

### 2.1 方案 B 通用防遗忘回放配比（0% 通用中文回放）

| 阶段 | 领域占比 | 回放总占比 | Python 代码 (`replay_code_python_cpp`) | 符号数学 (`replay_math_symbolic`) | 英文 STEM (`replay_stem_edu_en`) | 含回放真实数据占比 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage1_cpt_domain` | 70% (`160M`) | **30%** (`68.57M`) | **14%** | **9%** | **7%** | 74.34% |
| `stage2_cpt_na_opt` | 75% (`90M`) | **25%** (`30.00M`) | **12%** | **8%** | **5%** | 56.43% |
| `stage3_cpt_anneal` | 75% (`45M`) | **25%** (`15.00M`) | **10%** | **10%** | **5%** | 51.03% |

### 2.2 阶段课程、雪球回放与长上下文策略

- **Stage 1（`stage1_cpt_domain.json`）**：广泛注入量子 SDK/编译器（`f2_compilers_sdk_code` 单阶段 `2.18×`）、算法与哈密顿量、Track 1 Rosetta 互译、Track 2 代数公理与 Track 5 跨模态/中英知识桥；刻意保留 `f3a_neutral_atom_core` 的重复预算（`u=0.85`，`1.123×`）留给 Stage 2 聚焦。
- **Stage 2（`stage2_cpt_na_opt.json`）**：中性原子编译峰值阶段（`f3a_neutral_atom_core` `u=2.6`，`1.75×`），正式引入 Track 3 紧凑 CoT（`0.909×`）与 Track 4 窗口切片优化（`0.673×`），并维持 **≥20%** 领域内 Stage-1 基础雪球回放。
- **Stage 3（`stage3_cpt_anneal.json`）**：在 `32,768` 上下文 WSD 余弦退火至 0 阶段引入超长电路桶 `base/long_context_circuits/tier1_permissive.jsonl.zst`（限压为领域内 `4.21%` / 总权重 `3.16%`，仅读取 `0.027×` epoch），同时保持 **≥17%** 领域内基础雪球回放保护 SDK API 记忆。
- **阶段内课程**：三个 CPT 阶段均建议前 15% 步数按 Level 1 → 2 → 3 难度热身，后 85% 全量随机混合。完整 19 分片权重与累计轮次明细见 [`../tables/v2_2_stage_mixing_weights.csv`](../tables/v2_2_stage_mixing_weights.csv)。

---

## 三、后训练与消融清单（Stage 4 / Stage 5 / Track 6）

### 3.1 `stage4_sft_cot.json`
- **领域内 5 轨权重**（合计占总采样 `85%`）：`track1_rosetta` `8%`、`track2_algebra` `19%`、`track3_causal_cot` `33%`、`track4_windowed_perturb` `20%`、`track5_crossmodal_zh` `20%`。
- **回放槽位**（合计 `15%`，来自 `replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst`，`8,000` 条 / `4,247,192` tok）：`10%` 精简推理与代码 + `5%` IFEval 指令遵循护栏，保护 `ifeval`、`humaneval_plus`、`livecodebench` 与 `mmlu_pro`。
- **导出路径**：直接指向 `exports/stage4_sft/stage4_sft_all_messages.jsonl.zst`（`35,283` 条）与 `exports/stage4_sft/stage4_sft_qco_dsl_cot.jsonl`（`21,536` 条）。

### 3.2 `stage5_rlvr_prompts.json`
- **源池权重**：`f1_circuits_alg` `5%`、`track2_algebra` `15%`、`track3_causal_cot` `25%`、`track4_windowed_perturb` `45%`、`track5_crossmodal_zh` `10%`。
- **3 阶段渐进长度课程**（去重并清洗后的实际导出条数见 [`../exports_reports/README.md`](../exports_reports/README.md)）：
  - `phase1_easy_20_60g`：`1–60` 门，`max_response_tokens = 1024`
  - `phase2_medium_60_120g`：`61–120` 门，`max_response_tokens = 2048`
  - `phase3_hard_xl_120g_plus`：`121+` 门，`max_response_tokens = 4096`
- **奖励与验证器规范**：推荐 `maxrl_hybrid`，严禁对无改进复制给分（`non_improving_reward = 0.0`），并剔除全部 `835` 条不可约不动点证书；奖励项涵盖 `R_syntax`、`R_equiv_oracle`（`V-L1..V-L4` / `V-Code_qiskit_2.6.3_sandbox`）、`R_cost_reduction_delta_J`、`P_length_budget` 与 `P_wait_loop_penalty`。

### 3.3 `ablation_track6_llm_prose.json`
- 包含 1 个由 `Qwen3-8B`（`enable_thinking: false`）生成的散文分片（`843` 条 / `471,291` 精确 Qwen3 tok），默认禁用（`default_enabled: false`）。
- 由于体量仅 `0.47M` tok，若做 A/B 消融注入，清单明确限制注入上限（Stage 1 `≤0.4418%`、Stage 3 `≤0.5%`）以避免突破 `2.0×` 重复率上限引发分布坍缩。
