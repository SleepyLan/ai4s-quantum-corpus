# `manifests/tables/` — 结构化 CSV 汇总表

本目录存放 4 张由 [`scripts/generate_v2_2_reports.py`](../../scripts/generate_v2_2_reports.py) 直接从 [`manifests/`](../README.md) 权威 JSON 报告派生的标准 CSV 表格，方便使用 Pandas、Excel 或 LaTeX 制表工具进行二次分析与论文排版。

---

## 一、表格清单与字段含义

### 1. [`v2_2_shards_summary.csv`](v2_2_shards_summary.csv)（30 行数据，覆盖全库活跃/评测/消融/回放分片）

汇总 6 个独立评测隔离分片、14 个清洗后真实领域分片、5 个形式化/沙箱验证合成集、1 个独立 LLM 文本改写消融分片与 4 个通用防遗忘回放分片的精确分词与校验和信息：

| 列名 | 含义 |
| :--- | :--- |
| `group` | 分片所属大类（`eval_isolated`、`base_real`、`synthetic_verified`、`synthetic_ablation`、`replay_scheme_b_cpt`、`replay_scheme_b_sft`） |
| `path` | 相对于语料根目录的 `.jsonl.zst` 路径 |
| `records` | 分片内总记录条数 |
| `est_tokens` | 清洗阶段启发式估算 Token 数 |
| `exact_qwen3_tokens` | `Qwen3-1.7B/tokenizer.json` 全量实测精确 Token 数 |
| `exact_to_est_ratio` | `exact_qwen3_tokens / est_tokens` 校准系数（密集电路分片约为 `1.38–3.02`，常规代码约为 `1.01–1.05`） |
| `bytes` | 压缩分片字节大小 |
| `sha256` | 分片文件 64 位小写 SHA256 摘要 |

### 2. [`v2_2_stage_mixing_weights.csv`](v2_2_stage_mixing_weights.csv)（19 行数据，覆盖全部 CPT 可训练领域分片）

记录 19 个领域分片在继续预训练三阶段（基础打底 8K / 中性原子专精 16K / 长上下文退火 32K）中的上采样倍率、领域内与全局权重，以及跨三阶段累计有效轮次（验证 `≤ 4.0×` 重复率上限）：

| 列名 | 含义 |
| :--- | :--- |
| `path` / `tier` / `bucket_id` | 分片路径、许可层级（`tier1_permissive` / `tier2_research`）与逻辑分桶名 |
| `exact_qwen3_tokens` | 该分片自身精确 Qwen3 Token 总量 |
| `s1_upsampling` / `s2_upsampling` / `s3_upsampling` | 该分片在 CPT 基础打底 / 专精 / 退火三阶段中的上采样因子 `u`（`0.0` 表示该阶段未启用） |
| `s1_within_domain_weight` / `s2_within_domain_weight` / `s3_within_domain_weight` | 仅在领域分片内部归一化后的采样权重（同阶段求和为 `1.0`） |
| `s1_total_weight` / `s2_total_weight` / `s3_total_weight` | 计入通用防遗忘回放池后的全局采样权重（基础打底领域合计 `0.70`，专精与退火合计 `0.75`） |
| `s1_stage_epochs` / `s2_stage_epochs` / `s3_stage_epochs` | 按参考预算（`160M` / `90M` / `45M` 领域 tok）计算的单阶段有效轮次 |
| `cumulative_tokens_read` | 跨 CPT 三阶段累计读取该分片的精确 Qwen3 Token 总数 |
| `cumulative_effective_epochs` | 跨 CPT 三阶段累计有效轮次（全表最高 `3.215`，0 项超过 `4.0`） |

### 3. [`v2_2_quarantine_audit.csv`](v2_2_quarantine_audit.csv)（15 行数据，合计 `79,716` 条隔离记录）

按记录数降序展示清洗隔离审计区（`quarantine_v2/`）全部 15 个审计桶，支撑深度清洗 `conservation_delta = 0`（零静默丢失）的完全可追溯性：

| 列名 | 含义 |
| :--- | :--- |
| `quarantine_bucket` | 隔离桶标识（如 `neura_slop` `53,846`、`eval_aux` `12,503`、`csv_explosion` `5,575`、`boilerplate_reno` `3,384`、`zac_runtime_logs` `110` 等） |
| `records` | 落入该隔离桶的记录条数 |
| `est_tokens` | 该隔离桶的估算 Token 总数 |

### 4. [`v2_2_posttrain_exports.csv`](v2_2_posttrain_exports.csv)（10 行数据，覆盖 CoT-SFT / RLVR 全部即训导出文件）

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

在仓库根目录执行以下命令，即可从 [`manifests/`](../README.md) 中的 JSON 重新生成本目录 4 张 CSV 表与 [`docs/figures/`](../../docs/figures/) 下的 4 张矢量 SVG 图：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```
