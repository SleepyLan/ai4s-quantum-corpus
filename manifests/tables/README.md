# `manifests/tables/` — V2.2 结构化 CSV 汇总表

本目录存放 4 张由 [`scripts/generate_v2_2_reports.py`](../../scripts/generate_v2_2_reports.py) 直接从 [`manifests/`](../README.md) 权威 JSON 报告派生的标准 CSV 表格，方便研究人员使用 Pandas、Excel 或 LaTeX 制表工具做二次统计与论文排版。

---

## 一、表格清单与字段含义

### 1. [`v2_2_shards_summary.csv`](v2_2_shards_summary.csv)（30 行数据，覆盖全库活跃/评测/消融/回放分片）

汇总 6 个评测隔离分片、14 个基础真实领域分片、5 个验证合成轨道、1 个 Track 6 消融分片与 4 个方案 B 回放分片的精确分词与校验信息：

| 列名 | 含义 |
| :--- | :--- |
| `group` | 分片所属大类（`eval_isolated`、`base_real`、`synthetic_verified`、`synthetic_ablation`、`replay_scheme_b_cpt`、`replay_scheme_b_sft`） |
| `path` | 相对于语料根目录的 `.jsonl.zst` 路径 |
| `records` | 分片内总记录条数 |
| `est_tokens` | 清洗阶段启发式估算 Token 数 |
| `exact_qwen3_tokens` | `Qwen3-1.7B/tokenizer.json` 全量实测精确 Token 数 |
| `exact_to_est_ratio` | `exact_qwen3_tokens / est_tokens` 校准系数（如密集 QASM 分片约为 `1.38–3.02`，常规代码约为 `1.01–1.05`） |
| `bytes` | 压缩分片字节大小 |
| `sha256` | 分片文件 64 位小写 SHA256 摘要 |

### 2. [`v2_2_stage_mixing_weights.csv`](v2_2_stage_mixing_weights.csv)（19 行数据，覆盖全部 CPT 可训练领域分片）

记录 19 个领域分片在 CPT Stage 1 / Stage 2 / Stage 3 中的上采样倍率、领域内与全盘权重、以及跨三阶段累计有效轮次（验证 Muennighoff `≤ 4.0×` 护栏）：

| 列名 | 含义 |
| :--- | :--- |
| `path` / `tier` / `bucket_id` | 分片路径、许可分层（`tier1_permissive` / `tier2_research`）与逻辑分桶名 |
| `exact_qwen3_tokens` | 该分片自身精确 Qwen3 Token 总量 |
| `s1_upsampling` / `s2_upsampling` / `s3_upsampling` | 该分片在 Stage 1 / 2 / 3 中的上采样因子 `u`（`0.0` 表示该阶段未启用） |
| `s1_within_domain_weight` / `s2_within_domain_weight` / `s3_within_domain_weight` | 仅在领域分片内部归一化后的采样权重（同阶段求和为 `1.0`） |
| `s1_total_weight` / `s2_total_weight` / `s3_total_weight` | 计入方案 B 回放池后的全局采样权重（Stage 1 领域求和 `0.70`，Stage 2/3 求和 `0.75`） |
| `s1_stage_epochs` / `s2_stage_epochs` / `s3_stage_epochs` | 按参考预算（`160M` / `90M` / `45M` 领域 tok）计算的单阶段有效轮次 |
| `cumulative_tokens_read` | 跨 CPT 三阶段累计读取该分片的精确 Qwen3 Token 总数 |
| `cumulative_effective_epochs` | 跨 CPT 三阶段累计有效轮次（全表最大值 `3.419`，0 项超过 `4.0`） |

### 3. [`v2_2_quarantine_audit.csv`](v2_2_quarantine_audit.csv)（15 行数据，合计 `79,716` 条隔离记录）

按记录数降序展示 V2.2 清洗隔离区（`quarantine_v2/`）全部 15 个审计桶，支撑 V1 → V2.2 `conservation_delta = 0` 的完全可追溯性：

| 列名 | 含义 |
| :--- | :--- |
| `quarantine_bucket` | 隔离桶标识（如 `neura_slop` `53,846`、`eval_aux` `12,503`、`csv_explosion` `5,575`、`boilerplate_reno` `3,384`、`zac_runtime_logs` `110` 等） |
| `records` | 落入该隔离桶的记录条数 |
| `est_tokens` | 该隔离桶的估算 Token 总数 |

### 4. [`v2_2_posttrain_exports.csv`](v2_2_posttrain_exports.csv)（7 行数据，覆盖 Stage 4/5 全部即训导出文件）

| 列名 | 含义 |
| :--- | :--- |
| `stage` | 所属后训练阶段（`stage4_sft` 或 `stage5_rlvr`） |
| `export_name` | 导出数据集逻辑名（如 `stage4_sft_qco_dsl_cot`、`phase1_easy_20_60g`、`code_execution_qiskit2_prompts`） |
| `path` | 相对于语料根目录的导出路径 |
| `records` | 导出记录数 |
| `bytes` | 文件字节数 |
| `sha256` | 文件 64 位小写 SHA256 摘要 |

---

## 二、一键复现命令

在仓库根目录执行以下命令即可从 [`manifests/`](../README.md) 中的 JSON 重新生成本目录 4 张 CSV 表与 [`docs/figures/`](../../docs/figures/) 下 4 张矢量 SVG 图：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```
