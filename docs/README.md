# `docs/` — 技术白皮书、增强设计与统计图表

本目录存放 **AI4S Quantum Corpus v2.2** 的完整技术报告、方法论文档与矢量统计图表。

## 目录索引

| 文件 / 目录 | 说明 |
| :--- | :--- |
| [`CORPUS_REPORT_V2.2.md`](CORPUS_REPORT_V2.2.md) | **V2.2 完整语料库技术报告**（40 原始源、6 条合成轨道、方案 B 回放池、清洗漏斗、五阶段配比与人话术语速查） |
| [`AUGMENTATION_DESIGN.md`](AUGMENTATION_DESIGN.md) | 数据增强文献调研与 Tracks 1–6 工程设计方案（含形式化等价验证、精简 CoT、窗口切片、反坍缩护栏） |
| [`figures/`](figures/) | 4 张由 [`scripts/generate_v2_2_reports.py`](../scripts/generate_v2_2_reports.py) 直接从验证 JSON 生成的矢量 SVG 统计图 |

## 图表一览

1. `figures/01_v2_2_corpus_overview.svg` — V2.2 全库精确 Qwen3 Token 规模与 Top-14 领域分片分布
2. `figures/02_v2_2_cleaning_funnel.svg` — V1 → V2.2 精确守恒（`Δ=0`）漏斗与 15 类隔离垃圾分布
3. `figures/03_v2_2_stage_mixing_and_epochs.svg` — CPT 三阶段配比演进与全库 19 分片跨阶段累计 Epoch 审计（≤4.0× 护栏）
4. `figures/04_v2_2_track5_and_replay_breakdown.svg` — Track 5 七大子轨（0 AST 错）、Stage 4/5 导出与方案 B 回放构成
