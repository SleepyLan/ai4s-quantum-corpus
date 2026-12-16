# `pipeline/analytics/` — 只读分布统计、分词校准与可视化子包

本子包为 [`pipeline/analyze_distribution.py`](../analyze_distribution.py)（及 `pipeline.run_pipeline analyze`）提供**只读、低内存流式**语料分布分析、真实 BPE 分词器校准、12 张平面 CSV 导出、7 张出版级静态图表渲染与单文件离线 HTML 仪表盘生成能力。核心计算层完全基于 Python 标准库，可视化层（`matplotlib` / `plotly`）与分词器层（`tokenizers`）均实现解耦与优雅降级。

---

## 一、8 个模块职责明细

| 模块 | 行数 | 核心导出类 / 函数 | 职责说明 |
| :--- | ---: | :--- | :--- |
| [`__init__.py`](__init__.py) | 127 | 统一导出 `__all__`（含惰性包装 `render_charts`、`render_dashboard`） | 包公共 API 门面；对 `charts` 与 `dashboard` 延迟导入，确保无图形依赖环境零报错导入 |
| [`schema.py`](schema.py) | 568 | `ANALYTICS_SCHEMA_VERSION` (`1.0.0`)、`LENGTH_BUCKETS`、`QUBIT_BUCKETS`、`GATE_FAMILY_ORDER`、`CSV_TABLE_FILENAMES`、`assign_length_bucket`、`classify_semantic_slice`、`normalize_algorithm_family` | 分析层单一事实源：定义长度/量子比特分桶边界、门族分类、F1–F6 功能代码、语义切片规则与 12 张标准 CSV 表名 |
| [`extractors.py`](extractors.py) | 686 | `QasmFeatures`、`RecordFeatures`、`extract_record_features`、`split_language_tags`、`compute_cjk_metrics`、`compute_latex_math_density`、`compute_code_comment_density` | 纯函数单条记录特征提取（零跨记录状态）；利用 `O(1)` `str.isascii()` 快路径加速 ASCII 主导语料，同时保持精确字符/字节统计 |
| [`aggregators.py`](aggregators.py) | 2,645 | `ExactMetricAccumulator`、`ContextWindowSimulator`、`CorpusDistributionAnalyzer`、`compute_gini`、`compute_hhi_and_neff`、`compute_lorenz_curve`、`compute_jsd_and_tvd`、`build_funnel_report` | 低内存流式聚合引擎（200K+ 记录峰值内存 `<150 MiB`，仅保留紧凑 `array('q')`/`array('d')` 向量），计算精确分位数、基尼系数/HHI/有效源数 `N_eff`、洛伦兹曲线、上下文窗口截断仿真、清洗漏斗及 Train↔Eval 分布对齐（JSD/TVD） |
| [`tokenizer_calib.py`](tokenizer_calib.py) | 1,000 | `InProcessTokenizerBackend`、`SubprocessTokenizerBackend`、`CallableTokenizerBackend`、`StreamingTokenizerCalibrator`、`TokenizerCalibrationSuite`、`open_tokenizer_backend` | 真实 BPE 分词器精确计数与多分词器分层校准：支持进程内 Rust `tokenizers`、通过 `--tokenizer-python` 跨环境管道流式调用（`15–30 Mchar/s`，零 `~` 写入）、测试用可调用后端及离线自动降级 |
| [`exporters.py`](exporters.py) | 486 | `export_report_and_tables` | 原子输出规范 `distribution_report.json` 与 **12 张扁平 CSV 统计表**（见下表） |
| [`charts.py`](charts.py) | 2,019 | `detect_cjk_font_chain`、`render_charts` | 与计算完全解耦：仅读取 `distribution_report.json`，基于 `matplotlib` 与 Okabe-Ito 色盲安全色板、跨平台 CJK 字体自动探测渲染 **7 张 300 DPI PNG + 矢量 SVG 图**；缺 `matplotlib` 时优雅告警跳过 |
| [`dashboard.py`](dashboard.py) | 1,809 | `render_dashboard` | 与计算完全解耦：仅读取 `distribution_report.json`，生成 **100% 离线单文件 `dashboard.html`**（内嵌 `plotly.min.js`，零外部 CDN 请求），内置 KPI 总览条、亮/暗主题切换与 7 个交互分析标签页 |

---

## 二、标准输出产物

### 2.1 12 张平面 CSV 表（[`exporters.py`](exporters.py)）

`sources_full.csv`、`source_x_modality.csv`、`source_x_license.csv`、`tier_stage_modality.csv`、`semantic_slices.csv`、`length_buckets.csv`、`qasm_by_source.csv`、`qasm_gate_inventory.csv`、`algorithm_families.csv`、`pipeline_funnel.csv`、`train_eval_alignment.csv`、`long_tail_top100.csv`。

### 2.2 7 张静态图表与 7 个仪表盘标签页（[`charts.py`](charts.py) / [`dashboard.py`](dashboard.py)）

1. `01_source_concentration_lorenz` — 数据源体量集中度与洛伦兹曲线（Gini / HHI / `N_eff`）
2. `02_context_window_length` — 9 档长度分布与 `4K/8K/16K/32K` 上下文窗口仿真
3. `03_tier_stage_modality_heatmaps` — 许可分层 × 阶段 × 模态二维热力图
4. `04_qasm_structural_profile` — OpenQASM 比特数、双比特门占比、门族与算法族分布
5. `05_pipeline_funnel_decontam` — 清洗、去重与去污染守恒漏斗
6. `06_language_quality_adapter` — 语言/CJK 占比、代码注释与 LaTeX 数学密度及卫生质量信号
7. `07_train_eval_alignment_dashboard` — Train 与 Eval 隔离集多维分布对齐（JSD / TVD）

---

## 三、解耦重渲染示例

在无图形库的 HPC 节点完成只读统计导出 `distribution_report.json` 后，可在本地仅凭该 JSON 重新渲染图表与仪表盘：

```bash
# HPC 仅计算统计与分词校准（无需 matplotlib / plotly）
python3 -m pipeline.analyze_distribution \
  --workspace ./ai4s_corpus_v1 \
  --catalog catalog/notion_catalog.json \
  --output-dir ./analysis_out \
  --exact-tokenizer qwen3=/path/to/Qwen3-1.7B/tokenizer.json \
  --tokenizer-python /path/to/qco/bin/python

# 本地直接从 JSON 离线渲染 7 张静态图与交互式 HTML 仪表盘
python3 -m pipeline.analyze_distribution \
  --render-from ./analysis_out/distribution_report.json \
  --output-dir ./analysis_out \
  --charts --dashboard
```
