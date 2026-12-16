# `docs/` — 技术白皮书、方法论与矢量统计图表

本目录存放 **AI4S 量子计算与中性原子编译语料库** 的完整数据报告、合成验证方法论文档与矢量统计图表。

## 文档导航

| 文件 / 目录 | 说明 |
| :--- | :--- |
| [`CORPUS_REPORT_V2.2.md`](CORPUS_REPORT_V2.2.md) | **完整语料库技术报告**：涵盖全库规模、40 个原始源（附官方 URL）、5 类形式化/沙箱验证合成集、通用防遗忘回放集、清洗漏斗、五阶段训练配比与术语说明 |
| [`AUGMENTATION_DESIGN.md`](AUGMENTATION_DESIGN.md) | **数据增强与形式化验证方法论**：梳理相关研究文献、四层电路等价校验器、实时代码沙箱与五层评测防泄露防火墙的设计原理 |
| [`figures/`](figures/) | 4 张由 [`scripts/generate_v2_2_reports.py`](../scripts/generate_v2_2_reports.py) 直接从验证统计 JSON 生成的矢量 SVG 图表（无外部依赖、可无限缩放） |

## 统计图表一览

1. [`figures/01_v2_2_corpus_overview.svg`](figures/01_v2_2_corpus_overview.svg) — 全库精确 Qwen3 Token 构成与 Top-14 领域分片规模分布
2. [`figures/02_v2_2_cleaning_funnel.svg`](figures/02_v2_2_cleaning_funnel.svg) — 原始语料到精修语料的严格守恒漏斗（`Δ=0`）与 15 类隔离噪声明细
3. [`figures/03_v2_2_stage_mixing_and_epochs.svg`](figures/03_v2_2_stage_mixing_and_epochs.svg) — 继续预训练三阶段混合配比与 19 个领域分片累计重复轮次审计（严格 `≤ 4.0×`）
4. [`figures/04_v2_2_track5_and_replay_breakdown.svg`](figures/04_v2_2_track5_and_replay_breakdown.svg) — 跨模态与中性原子知识增强分布、CoT-SFT / RLVR 导出规模与通用防遗忘回放构成
