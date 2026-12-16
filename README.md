# AI4S Quantum Computing & Neutral-Atom Compilation Corpus (v2.2)

面向 **Scaling AI for Science（量子计算 / 量子电路优化 / 中性原子编译）** 的端到端数据工程流水线与 **v2.2** 语料清单仓库。本仓库整合开源宽松许可（Tier-1）与学术研究许可（Tier-2）的高质量量子数据集，结合形式化验证合成与防遗忘通用回放池，完整支撑 `Qwen3-1.7B / 4B / 8B` 的 **CPT（Stage 1–3）→ 紧凑 CoT-SFT（Stage 4）→ 可验证强化学习 RLVR（Stage 5）** 全闭环训练。

> **仓库与大文件分层托管设计**：本 Git 仓库仅存放干净的代码、测试、Schema、v2.2 清单、报告与矢量图表（总计 **~3.0 MB**）；**400 MB** 压缩后的 v2.2 语料数据分包挂载于本仓库的 **[GitHub Release `v2.2`](../../releases/tag/v2.2)** 附件，避免污染 Git 历史与触发 Git LFS 流量限制。

---

## 项目总览（Overview）

### 一图看懂全流程

```mermaid
flowchart LR
    S["40 活跃量子源<br/>(35 可训练 + 5 评测隔离)<br/>catalog/notion_catalog.json"] --> R["V2.2 守恒精修<br/>v2_refiner 2.2.0<br/>Δ=0 | 15 类隔离审计"]
    R --> B["基础领域真实语料<br/>14 分片 | 32,061 条<br/>203.33M Qwen3 tok"]
    R --> E["评测隔离防火墙<br/>6 分片 | 44,046 条<br/>0 泄露门禁索引"]
    B --> T["Tracks 1–5 形式化/沙箱合成<br/>5 分片 | 75,691 条<br/>73.72M Qwen3 tok | 0 AST 错"]
    E -.->|"五层防泄露拦截"| T
    P["方案 B 通用防遗忘回放<br/>Code + Math + STEM-EN + SFT<br/>4 分片 | 192.17M tok | 0% 通用中文"] --> M["五阶段训练闭环<br/>v2_packager & v2_export_posttrain"]
    B --> M
    T --> M
    M --> C1["Stage 1–3 CPT<br/>8K → 16K → 32K WSD<br/>累计 Epoch ≤ 3.419×"]
    M --> C2["Stage 4 CoT-SFT<br/>35,283 全量 / 21,536 QCO CoT<br/>+ 15% EN SFT 回放"]
    M --> C3["Stage 5 RLVR<br/>28,313 可约简电路 (3 阶段)<br/>+ 2,381 Qiskit 2.6.3 V-Code"]
```

### 一眼看清核心指标与五阶段训练闭环

| 维度 / 阶段 | 规模与构成（精确 `Qwen3` 分词实测） | 核心定位与质量门禁 | 对应清单 / 产物 |
| :--- | :--- | :--- | :--- |
| **全量可训练总盘** | **`305,843` 条 / `469.21M` tok**（23 分片） | 领域真实 `203.33M`（14 分片）+ 形式化/沙箱合成 `73.72M`（5 分片，0% LLM 散文）+ 方案 B 回放 `192.17M`（4 分片，0% 通用中文） | [`manifests/v2_package_summary.json`](manifests/v2_package_summary.json) |
| **Stage 1：CPT 广谱打底** | `228.57M`（70% 领域 `160M` + 30% 回放） | `8K` / WSD Warmup-Const；单阶段最高 `2.18×`；领域内 63.35% 真实 + 36.65% 合成 | [`stage1_cpt_domain.json`](manifests/stage_manifests/stage1_cpt_domain.json) |
| **Stage 2：CPT 中性原子聚焦** | `120.00M`（75% 领域 `90M` + 25% 回放） | `16K` / WSD Const；中性原子 `F3-A` 峰值 (`u=2.6`)；≥20% Stage-1 雪球回放；最高 `1.75×` | [`stage2_cpt_na_opt.json`](manifests/stage_manifests/stage2_cpt_na_opt.json) |
| **Stage 3：CPT 退火与长上下文** | `60.00M`（75% 领域 `45M` + 25% 回放） | `32K` / WSD Cosine→0；`>32K` 限压总比 `3.16%`；**跨三阶段最高累计 `3.419× ≤ 4.0×`** | [`stage3_cpt_anneal.json`](manifests/stage_manifests/stage3_cpt_anneal.json) |
| **Stage 4：紧凑 CoT-SFT** | **85% 领域**（`35,283` 全量 / `21,536` QCO CoT）+ **15% EN SFT 回放**（`8,000` 条） | `<think>` `200–1200` tok、0 wait-loop、保留 `3.88%` 不可约证书；`0` 畸形 / `0` AST 错 | [`stage4_sft_cot.json`](manifests/stage_manifests/stage4_sft_cot.json) |
| **Stage 5：可验证 RLVR** | **`28,313`** 可约简电路（Easy / Med / Hard）+ **`2,381`** Qiskit `2.6.3` `V-Code` 题 | 适配 `r_copy=0.0` Fixed MaxRL，严格剔除全部 `835` 条不可约不动点；`0` 解析错 | [`stage5_rlvr_prompts.json`](manifests/stage_manifests/stage5_rlvr_prompts.json) |
| **独立复核红线** | 守恒 **`Δ = 0`** · AST 报错 **`0`** · 实时沙箱 **`9,580/9,580`** · 评测泄露 **`0`** · 单测 **`115/115`** | 覆盖 `44,046` 条隔离评测集 + 锁定 `eval_hashes.json`；Track 6 LLM 散文默认隔离关闭 | [`docs/CORPUS_REPORT_V2.2.md`](docs/CORPUS_REPORT_V2.2.md) |

### 1 分钟速查指南

- **直接拉数据开训** → 按下方「快速上手 #2」用 `gh release download v2.2` + `./scripts/verify_release_assets.sh` 校验解压，再按 [`manifests/README.md`](manifests/README.md) 接入 `qco-scaling-lab` 或 TRL / LLaMA-Factory。
- **看懂语料构成、配比与术语** → 读技术白皮书 [`docs/CORPUS_REPORT_V2.2.md`](docs/CORPUS_REPORT_V2.2.md)（含 40 源明细、4 张矢量图与大白话术语表）或直接导入 [`manifests/tables/`](manifests/tables/README.md) 的 4 张 CSV 表。
- **复现数据清洗、合成或运行测试** → 查看 [`pipeline/README.md`](pipeline/README.md)（完整 CLI 与模块依赖）、[`scripts/README.md`](scripts/README.md)（Slurm 与报表脚本）及 [`tests/README.md`](tests/README.md)（115 项单元测试）。

![AI4S Quantum Corpus v2.2 Overview](docs/figures/01_v2_2_corpus_overview.svg)

---

## 仓库目录导航（每个文件夹均配独立 `README.md`）

| 路径 | 职责说明 |
| :--- | :--- |
| [`README.md`](README.md) / [`pyproject.toml`](pyproject.toml) | 项目总览、快速上手与 Python 分层可选依赖声明 |
| [`docs/`](docs/README.md) | v2.2 完整技术报告（[`CORPUS_REPORT_V2.2.md`](docs/CORPUS_REPORT_V2.2.md)）、增强设计（[`AUGMENTATION_DESIGN.md`](docs/AUGMENTATION_DESIGN.md)）与 4 张矢量 SVG 图（[`figures/`](docs/figures/)） |
| [`pipeline/`](pipeline/README.md) | V1 核心清洗/适配/去污染引擎与 V2.2 精修、形式化验证合成（Tracks 1–6）、方案 B 回放、打包与后训练导出模块 |
| [`pipeline/analytics/`](pipeline/analytics/README.md) | 只读低内存分布统计、真实 BPE 分词校准、12 张 CSV 导出、7 张静态图与单文件离线 HTML 仪表盘库 |
| [`manifests/`](manifests/README.md) | V2.2 全量精修报告、精确 Qwen3 分词统计、打包总览、41 分片校验和与 Release SHA256 |
| [`manifests/stage_manifests/`](manifests/stage_manifests/README.md) | 6 份分阶段训练清单（Stage 1–3 CPT、Stage 4 SFT、Stage 5 RLVR、Track 6 消融开关） |
| [`manifests/exports_reports/`](manifests/exports_reports/README.md) | Stage 4 CoT-SFT（`35,283` / `21,536`）与 Stage 5 RLVR（`28,313` + `2,381`）导出审计与 SHA256 |
| [`manifests/replay_reports/`](manifests/replay_reports/README.md) | 方案 B 通用防遗忘回放池（`187.92M` CPT + `4.25M` SFT，0% 通用中文）报告与 SHA256 |
| [`manifests/track_stats/`](manifests/track_stats/README.md) | Tracks 1–6 生成验收统计（Oracle 分层、AST=0、实时沙箱 `9,580/9,580`、防泄露拦截数） |
| [`manifests/tables/`](manifests/tables/README.md) | 4 张结构化 CSV 汇总表（分片、配比轮次、15 类隔离桶、后训练导出） |
| [`catalog/`](catalog/README.md) | 40 个活跃量子数据源目录清单（[`notion_catalog.json`](catalog/notion_catalog.json)：35 可训练 + 5 评测隔离） |
| [`schemas/`](schemas/README.md) | 统一 JSONL 记录契约（[`record_schema.json`](schemas/record_schema.json)）、V2.2 验证溯源字段与 Stage 4/5 导出格式 |
| [`scripts/`](scripts/README.md) | 报表/图表生成脚本、Release 校验解压脚本与 Paracloud HPC Slurm 复现脚本 |
| [`tests/`](tests/README.md) | 7 个测试套件共 **115 项** 单元与端到端回归测试 |

---

## 快速上手

### 1. 运行全量单元测试（纯 Python 3.10+ 标准库 + NumPy，无需 GPU）

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 下载并校验 GitHub Release `v2.2` 语料压缩包（总计 400 MB）

Release `v2.2` 包含 3 个确定性归档分包 + 校验清单：

| 附件名 | 体积 | 包含内容 |
| :--- | ---: | :--- |
| `ai4s_corpus_v2.2_core_domain.tar` | **119 MB** | `base/`（14 训练 + 6 评测隔离）+ `synthetic/`（Tracks 1–5）+ `synthetic_ablation/`（Track 6）+ `manifests/` |
| `ai4s_corpus_v2.2_exports.tar.zst` | **30 MB** | `exports/`（Stage 4 SFT 与 Stage 5 RLVR 即训文件，解压后 177 MB） |
| `ai4s_corpus_v2.2_replay_scheme_b.tar` | **251 MB** | `replay/`（方案 B 通用防遗忘回放池：187.92M CPT + 4.25M SFT） |
| `RELEASE_SHA256SUMS.txt` | 301 B | 上述 3 个压缩包的 SHA256 摘要（同步存于 [`manifests/RELEASE_SHA256SUMS.txt`](manifests/RELEASE_SHA256SUMS.txt)） |

一键拉取、校验并解压（自动递归校验内部 37 个活跃分片）：

```bash
gh release download v2.2 -D ./downloads
./scripts/verify_release_assets.sh ./downloads ./ai4s_corpus_v2
```

### 3. 从 `manifests/` 重新生成图表与 CSV 汇总表

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```
