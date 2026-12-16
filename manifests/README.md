# `manifests/` — V2.2 验证报告、阶段训练清单与校验和

本目录汇总 **AI4S Quantum Corpus v2.2** 的全部审计报告、精确 Qwen3 分词统计、分阶段训练配比清单、CSV 汇总表与 SHA256 完整性校验文件。训练框架无需翻阅原始压缩包，即可直接基于本目录完成分片校验、配比加载与实验复现。

---

## 一、目录与核心文件索引

| 文件 / 子目录 | 生成模块 / 来源 | 核心内容 |
| :--- | :--- | :--- |
| [`v2_refinement_report.json`](v2_refinement_report.json) | `v2_refiner` (`2.2.0`) | V1 → V2.2 清洗守恒审计（`155,823` 进 = `68,389` base + `331` >32K + `7,387` stress + `79,716` quarantine，**`Δ = 0`**）、40 源逐源明细、14 项规范化变换计数与五层评测防火墙索引摘要 |
| [`v2_exact_qwen3_stats.json`](v2_exact_qwen3_stats.json) | `Qwen3-1.7B` 分词器实测 | 对全部 26 个领域/合成/消融/评测分片（`152,641` 条）精确统计 **`307,148,393`** Qwen3 Tokens（守恒 `Δ = 0`，`25/25` 抽检误差 `0`，QASM `#` 注释残留 `0`） |
| [`v2_package_summary.json`](v2_package_summary.json) | `v2_packager` (`2.2.0`) | 全库 41 个归档分片分类汇总、CPT 三阶段跨阶段累计有效轮次审计（最高 **`3.419× ≤ 4.0×`**，0 分片超限）、方案 B 回放池与 6 份阶段清单总览 |
| [`checksums.sha256`](checksums.sha256) | `v2_packager` (`2.2.0`) | `base/`、`quarantine_v2/`、`synthetic/` 与 `synthetic_ablation/` 共 **41 个** `.jsonl.zst` 分片的 SHA256 校验值 |
| [`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt) | Release 打包脚本 | GitHub Release `v2.2` 三个归档分包（`core_domain.tar`、`exports.tar.zst`、`replay_scheme_b.tar`）的 SHA256 校验清单 |
| [`stage_manifests/`](stage_manifests/README.md) | `v2_packager` (`2.2.0`) | 6 份阶段训练清单（Stage 1–3 CPT、Stage 4 SFT、Stage 5 RLVR 与 Track 6 消融开关） |
| [`exports_reports/`](exports_reports/README.md) | `v2_export_posttrain` (`2.2.0`) | Stage 4 CoT-SFT 与 Stage 5 RLVR 即训导出报告及 7 份导出文件 SHA256 |
| [`replay_reports/`](replay_reports/README.md) | `build_replay_pool` (`2.1.0`) | 方案 B 通用防遗忘回放池（`187.92M` CPT + `4.25M` SFT）统计报告与 4 份分片 SHA256 |
| [`track_stats/`](track_stats/README.md) | Tracks 1–6 生成器 | `track1_stats.json`..`track6_stats.json` 形式化/沙箱验证通过数、Oracle 分层与防泄露拦截明细 |
| [`tables/`](tables/README.md) | [`generate_v2_2_reports.py`](../scripts/generate_v2_2_reports.py) | 4 张结构化 CSV 汇总表（分片、配比轮次、隔离桶、后训练导出） |

---

## 二、关键质量与守恒指标速览

- **V1 → V2.2 守恒审计**（[`v2_refinement_report.json`](v2_refinement_report.json)）：`155,823` 输入记录实现 `conservation_delta = 0`（逐源 40 项全部 `delta = 0`），五层防火墙覆盖 `44,046` 条隔离评测记录（`58,749` 精确哈希、`1,385,747` 条 13-gram、`15,937` 条 QASM 指纹）。
- **精确 Qwen3 分词校准**（[`v2_exact_qwen3_stats.json`](v2_exact_qwen3_stats.json)）：采用 `Qwen3-1.7B/tokenizer.json`（`add_special_tokens=false`）全量实测，覆盖领域训练池 `277,047,047` tok（不含 Track 6）、Track 6 消融 `471,291` tok 与评测隔离池 `29,630,055` tok；结合方案 B 回放池 `192,166,223` tok，全量可训练总盘为 **`469,213,270`（469.21M）** 精确 Qwen3 Tokens。
- **跨阶段重复率护栏**（[`v2_package_summary.json`](v2_package_summary.json)）：在 CPT 三阶段合计 `295.0M` 领域参考 Token 预算下（真实领域 `52.44%` + 形式化/沙箱合成 `47.56%` + LLM 散文 `0.0%`），19 个领域分片中最高累计轮次为 `f3a_neutral_atom_core` 的 **`3.419×`**，严格满足 Muennighoff `≤ 4.0×` 护栏。

---

## 三、下游训练器（`qco-scaling-lab`）接入指南

先通过 [`scripts/verify_release_assets.sh`](../scripts/verify_release_assets.sh) 校验并解压 Release `v2.2` 数据包至 `<DATA_ROOT>`（如 `./ai4s_corpus_v2`），再按训练阶段直接消费本目录清单：

1. **Stage 1–3 CPT（持续预训练）**：
   - 读取 [`stage_manifests/stage1_cpt_domain.json`](stage_manifests/stage1_cpt_domain.json)、[`stage2_cpt_na_opt.json`](stage_manifests/stage2_cpt_na_opt.json)、[`stage3_cpt_anneal.json`](stage_manifests/stage3_cpt_anneal.json)。
   - 清单内置可直接喂给训练器数据混合器的 `qco_cpt_sources`（纯领域归一化权重）与 **`qco_cpt_sources_with_replay`**（含方案 B 回放池的端到端权重），所有 `path` 字段均相对于 `<DATA_ROOT>` 解析。
   - `training_regime` 字段给出建议上下文长度（`8K → 16K → 32K`）、WSD 学习率调度与阶段内前 15% 课程热身策略。
2. **Stage 4 CoT-SFT（紧凑思维链监督微调）**：
   - 遵循 [`stage_manifests/stage4_sft_cot.json`](stage_manifests/stage4_sft_cot.json) 中的 `record_filter_policy.exports`：
     - `qco-scaling-lab/train/sft.py --mode cot` 直接加载 `<DATA_ROOT>/exports/stage4_sft/stage4_sft_qco_dsl_cot.jsonl`（`21,536` 条 QCO DSL CoT）；
     - 全量多能力 SFT 加载 `<DATA_ROOT>/exports/stage4_sft/stage4_sft_all_messages.jsonl.zst`（`35,283` 条），并按 `85:15` 混入 `<DATA_ROOT>/replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst`（`8,000` 条）。
3. **Stage 5 RLVR（可验证强化学习）**：
   - 遵循 [`stage_manifests/stage5_rlvr_prompts.json`](stage_manifests/stage5_rlvr_prompts.json) 中的 `prompt_filter_policy.exports` 与 `progressive_curriculum`：
     - `qco-scaling-lab/train/rlvr.py` 按难度课程依次加载 `phase1_easy_20_60g.jsonl`（`12,849`）、`phase2_medium_60_120g.jsonl`（`9,615`）、`phase3_hard_xl_120g_plus.jsonl`（`5,849`），或直接加载合并池 `rlvr_circuits_all_reducible.jsonl`（`28,313`）；
     - Qiskit `2.6.3` / PennyLane `0.45.1` 代码执行强化学习加载 `code_execution_qiskit2_prompts.jsonl`（`2,381`）。
4. **完整性校验**：
   - 核验核心分片：`(cd <DATA_ROOT> && sha256sum -c <REPO_ROOT>/manifests/checksums.sha256)`（macOS 可用 `shasum -a 256 -c`）。
   - 核验导出与回放分片：分别使用 [`exports_reports/checksums.sha256`](exports_reports/checksums.sha256) 与 [`replay_reports/checksums.sha256`](replay_reports/checksums.sha256)。
