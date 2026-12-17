# `manifests/` — 审计报告、分阶段训练清单与 SHA256 校验和

本目录汇总量子计算语料库（Release `v2.3.1`）的全部质量审计报告、精确 Qwen3 分词统计、分阶段训练配比清单、结构化 CSV 汇总表与 SHA256 完整性校验文件。训练框架无需翻阅原始压缩包，即可直接基于本目录完成数据核验、混合采样与实验复现。

---

## 一、目录与核心文件索引

| 文件 / 子目录 | 生成模块 / 来源 | 核心内容 |
| :--- | :--- | :--- |
| [`v2_refinement_report.json`](v2_refinement_report.json) | `v2_refiner` (`2.3.1`) | 深度清洗守恒审计（`155,823` 条原始输入 = `68,382` 基础分片 + `331` 超长 `>32K` + `7,387` 压力评测 + `79,723` 审计隔离，**`Δ = 0`**；含 `v2.3.1` 清除的 7 条 `u2/u3` MQT-Bench DJ 电路，共 `76` 条防泄露隔离） |
| [`v2_exact_qwen3_stats.json`](v2_exact_qwen3_stats.json) | `Qwen3-1.7B` 分词器全量实测 | 对全部 26 个领域、验证合成、消融与评测隔离分片（`152,634` 条）精确计量 **`317,300,361`** Qwen3 Tokens（守恒 `Δ = 0`，QASM `#` 注释零残留） |
| [`v2_package_summary.json`](v2_package_summary.json) | `v2_packager` (`2.3.1`) | 全库 41 个归档分片分类汇总、继续预训练三阶段跨阶段累计有效轮次审计（最高 **`3.215× ≤ 4.0×`**，零分片超限）、通用防遗忘回放池与 6 份阶段清单总览 |
| [`checksums.sha256`](checksums.sha256) | `v2_packager` (`2.3.1`) | `base/`、`quarantine_v2/`、`synthetic/` 与 `synthetic_ablation/` 共 **41 个** `.jsonl.zst` 分片的 SHA256 校验值 |
| [`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt) | Release 打包脚本 | GitHub Release `v2.3.1` 三个归档分包（`core_domain.tar`、`exports.tar.zst`、`replay_scheme_b.tar`）的 SHA256 校验清单 |
| [`stage_manifests/`](stage_manifests/README.md) | `v2_packager` (`2.3.1`) | 6 份训练与消融清单（CPT 基础打底 / 中性原子专精 / 长上下文退火、白盒 CoT-SFT、RLVR 导出数精确同步与独立消融开关） |
| [`exports_reports/`](exports_reports/README.md) | `v2_export_posttrain` (`2.3.1`) | 白盒 CoT-SFT 与 RLVR 即训导出审计报告及 **11 份**导出文件 SHA256（含 `phase0_axioms_lt20g` 独立拆分与 2,381 条实盘防作弊 V-Code 单测） |
| [`replay_reports/`](replay_reports/README.md) | `build_replay_pool` (`2.1.0`) | 通用防遗忘回放池（`187.92M` CPT + `4.25M` SFT）统计报告与 4 份分片 SHA256 |
| [`track_stats/`](track_stats/README.md) | 合成生成器套件 | 5 类形式化/沙箱验证合成集与 1 个独立 LLM 改写消融集的验真统计、Oracle 层级分布与防泄露拦截明细 |
| [`tables/`](tables/README.md) | [`generate_v2_2_reports.py`](../scripts/generate_v2_2_reports.py) | 4 张结构化 CSV 汇总表（全库分片、配比轮次、清洗隔离桶、后训练导出） |

---

## 二、关键质量与守恒指标速览

- **零丢失清洗守恒**（[`v2_refinement_report.json`](v2_refinement_report.json)）：`155,823` 条输入记录实现 `conservation_delta = 0`（全部 40 个数据源逐源 `delta = 0`），五层防火墙覆盖 `44,046` 条独立评测隔离记录（`58,749` 精确哈希、`1,385,747` 条 13-gram、`15,937` 条电路规范指纹）。
- **精确 Qwen3 分词校准**（[`v2_exact_qwen3_stats.json`](v2_exact_qwen3_stats.json)）：使用 `Qwen3-1.7B/tokenizer.json`（`add_special_tokens=false`）全量实测——领域训练池 `287,199,015` tok（不含消融集）、LLM 改写消融集 `471,291` tok、独立评测隔离集 `29,630,055` tok；加上通用防遗忘回放池 `192,166,223` tok，可训练总规模为 **`479,365,238`（479.37M）** 精确 Qwen3 Tokens。
- **跨阶段重复率护栏**（[`v2_package_summary.json`](v2_package_summary.json)）：在继续预训练三阶段合计 `295.0M` 领域参考 Token 预算下（真实领域 `50.66%` + 形式化/沙箱验证合成 `49.34%` + LLM 散文 `0.0%`），19 个领域分片中最高累计有效轮次为中性原子编译核心分片（`f3a_neutral_atom_core`）的 **`3.215×`**，严格低于 `4.0×` 过拟合红线。

---

## 三、下游训练器（`qco-scaling-lab` / TRL / LLaMA-Factory）接入指南

先通过 [`scripts/verify_release_assets.sh`](../scripts/verify_release_assets.sh) 校验并解压 GitHub Release `v2.3.1` 归档至 `<DATA_ROOT>`（例如 `./ai4s_corpus_v2_3`），再按训练流程加载对应清单：

1. **继续预训练（CPT：基础打底 8K → 中性原子专精 16K → 长上下文退火 32K）**：
   - 读取 [`stage_manifests/stage1_cpt_domain.json`](stage_manifests/stage1_cpt_domain.json)、[`stage_manifests/stage2_cpt_na_opt.json`](stage_manifests/stage2_cpt_na_opt.json)、[`stage_manifests/stage3_cpt_anneal.json`](stage_manifests/stage3_cpt_anneal.json)。
   - 清单内置可直接接入混合采样器的 `qco_cpt_sources`（纯领域归一化权重）与 **`qco_cpt_sources_with_replay`**（含通用防遗忘回放的全局权重），所有 `path` 均相对于 `<DATA_ROOT>` 解析。
   - `training_regime` 字段给出了建议上下文窗口（`8K → 16K → 32K`）、WSD 学习率调度与阶段内前 15% 课程热身设置。
2. **白盒思维链监督微调（CoT-SFT）**：
   - 遵循 [`stage_manifests/stage4_sft_cot.json`](stage_manifests/stage4_sft_cot.json) 中的 `record_filter_policy.exports`：
     - **实证闭环主线（`1.7B / 4B` `G1-v2` 与 `G2` 严格同构推荐）**：拉取 GitHub Release `v2.3.1` 伴随包 `stage4_v2_clean_closedloop_sft.tar.gz`（[`exports_reports/stage4_v2_clean_closedloop/README.md`](exports_reports/stage4_v2_clean_closedloop/README.md)）：`stage4_clean_qco_cot.jsonl.zst`（**`18,156` 条**，`91.2%` 落在 `20–120g` 黄金区间、`max 220g/14q`、`mean norm_lev = 0.2731`、经 V1+V2 双重零泄露核验）+ `stage4_clean_sdk.jsonl.zst`（`5,933` 条）+ **`18%`** `<DATA_ROOT>/replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst`；
     - **通用 `v2.3.1` 全库导出（适合大窗口 / `8B+` 或 SDK 增量消融）**：`<DATA_ROOT>/exports/stage4_sft/stage4_sft_unified_clean.jsonl.zst`（**`29,029` 条** = `21,876` 白盒电路 CoT 含 `12,412` `<state>` 快照 + `7,153` 量子 SDK/互译）+ `15%` 通用英文回放；若需自定义电路与 SDK 比例，可分别加载 `stage4_sft_qco_dsl_cot.jsonl` 与升级版 `stage4_sft_sdk_non_qco.jsonl.zst`（`7,153` 条）；最简不动点证书单独存放于 `stage4_sft_irreducible_certificates.jsonl`（`794` 条，默认不混入）。
3. **可验证强化学习（RLVR）**：
   - 遵循 [`stage_manifests/stage5_rlvr_prompts.json`](stage_manifests/stage5_rlvr_prompts.json) 中的 `prompt_filter_policy.exports` 与 `progressive_curriculum`：
     - `qco-scaling-lab/train/rlvr.py` 按门数难度课程加载 `phase1_easy_20_60g.jsonl`（严格 `20–60` 门，`11,124` 条）、`phase2_medium_60_120g.jsonl`（`61–120` 门，`6,778` 条）、`phase3_hard_xl_120g_plus.jsonl`（`121+` 门，`5,225` 条），独立热身公理 `phase0_axioms_lt20g.jsonl`（`1–19` 门，`7,451` 条），或去重合集 `rlvr_circuits_all_reducible.jsonl`（全部 `≤16q` 严格可约简，`30,578` 条）；
     - Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱代码强化学习加载 `code_execution_qiskit2_prompts.jsonl`（`2,381` 条，100% 附带实盘数值真值防作弊 `test_harness`）。
4. **完整性校验**：
   - 核验核心与合成/隔离分片：`(cd <DATA_ROOT> && sha256sum -c <REPO_ROOT>/manifests/checksums.sha256)`（macOS 可用 `shasum -a 256 -c`）。
   - 核验后训练导出与通用回放分片：分别使用 [`exports_reports/checksums.sha256`](exports_reports/checksums.sha256) 与 [`replay_reports/checksums.sha256`](replay_reports/checksums.sha256)。
