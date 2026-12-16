# `schemas/` — 统一语料记录与后训练导出 Schema 说明

本目录存放 AI4S 量子计算语料库的统一 JSONL 记录契约 [`record_schema.json`](record_schema.json)（JSON Schema Draft 2020-12，`schema_version: 1.0.0`），并说明 V2.2 合成验证溯源扩展字段与 Stage 4/5 即训导出格式。所有 V1/V2 清洗与合成记录在落盘前均由 [`pipeline/validate.py`](../pipeline/validate.py)（纯标准库实现）按本 Schema 强制校验。

---

## 一、[`record_schema.json`](record_schema.json) 顶层字段规范

顶层严格设置 `"additionalProperties": false`，仅允许以下 **17 个必填字段 + 1 个可选字段**：

### 1.1 必填字段（17 项）

| 字段名 | 类型 / 约束 | 说明 |
| :--- | :--- | :--- |
| `id` | `string` (`^[a-zA-Z0-9._:-]{8,160}$`) | 全局唯一、确定性生成的记录标识符 |
| `source_id` | `string` (`^[a-z0-9][a-z0-9._-]{0,127}$`) | 上游数据集或合成轨道的规范短名（对应 [`catalog/notion_catalog.json`](../catalog/notion_catalog.json)） |
| `source_name` | `string` (1–256 chars) | 人类可读的数据集或轨道名称 |
| `split_role` | `enum`（见下文） | 严格控制训练与评测隔离的数据用途分区 |
| `domain` | `string` (1–128 chars) | 顶层学科领域（如 `quantum_computing`、`mathematics`） |
| `subdomain` | `string` (1–128 chars) | 细分领域（如 `quantum_circuits`、`neutral_atoms`、`compiler_mapping`） |
| `modality` | `enum`（见下文） | 内容模态，决定清洗规则、分词校准与阶段配比 |
| `language` | `string` (1–64 chars) | 主自然语言或编程语言（如 `python`、`openqasm2`、`openqasm3`、`en+python`、`zh+en`） |
| `license` | `string` (1–128 chars) | SPDX 许可证标识或显式许可声明（如 `Apache-2.0`、`MIT`、`CC-BY-SA-4.0`） |
| `stage_tag` | `string` (1–128 chars) | 课程训练阶段标签（如 `stage_1_quantum_base`、`stage_2_neutral_atom`、`stage_4_sft`、`eval_isolated`） |
| `text` | `string` (`minLength: 1`) | 经清洗的规范 UTF-8 文本正文，严禁为空 |
| `structured` | `object \| null` | 可选结构化载荷（对话 `messages`、DSL 线路对、表格行、题目元数据等，允许扩展键） |
| `char_count` | `integer` (`>= 1`) | `len(text)` 精确 Unicode 字符数 |
| `est_tokens` | `integer` (`>= 1`) | 代码/文本/CJK 感知的启发式 Token 估算值（精确分词以 `Qwen3` 实测为准） |
| `sha256` | `string` (`^[0-9a-f]{64}$`) | `text` UTF-8 编码后的 64 位小写 SHA256 摘要 |
| `quality_signals` | `object`（见下文） | 自动化卫生检查、安全扫描、模态元数据与 V2.2 验证报告 |
| `lineage` | `object`（见下文） | 端到端数据来源与加工血缘追踪 |

### 1.2 可选顶层字段（1 项）

| 字段名 | 类型 / 约束 | 说明 |
| :--- | :--- | :--- |
| `schema_version` | `string` (`^[0-9]+\.[0-9]+\.[0-9]+$`) | Schema 语义版本号，默认 `"1.0.0"` |

---

## 二、核心枚举值

### 2.1 `split_role`（训练 / 评测强隔离）

| 枚举值 | 语义与准入红线 |
| :--- | :--- |
| `train_pretrain` | 用于 Stage 1–3 持续预训练（CPT）的非对话文档、代码、论文、规范电路 |
| `train_sft` | 用于 Stage 4 监督微调（CoT-SFT）与 Stage 5 RLVR 导出的指令/对话/推导记录 |
| `eval_only_isolated` | **评测绝对隔离区**（F6 基准），严禁进入任何训练分片，并强制注册至五层防泄露防火墙 |

### 2.2 `modality`（内容模态）

| 枚举值 | 典型数据示例 |
| :--- | :--- |
| `code` | 量子编译器/SDK 源码（Qiskit、Cirq、TKET、Bloqade、Pulser、QPanda、Lean 4） |
| `circuit_qasm` | OpenQASM 2.0 / 3.0 与原生 CZ 量子电路 |
| `doc_markdown` | API 迁移指南、官方文档、StackExchange 问答、双语概念卡 |
| `paper_latex` | arXiv `quant-ph` 量子编译与中性原子论文（已清理排版噪音并保留数学公式） |
| `notebook` | Jupyter 教程（已剥离二进制/Base64 图像输出） |
| `structured_data` | HamLib 哈密顿量、QAOAKit 图参数、PennyLane 量子化学数据、CSV 摘要 |
| `qa_benchmark` | 合成指令对话（Tracks 1–5 SFT）与 F6 评测基准题 |

---

## 三、`quality_signals`、`verification` 与 `lineage` 溯源字段

### 3.1 `quality_signals`（允许模态与 V2.2 扩展键）

- **必填卫生指标（6 项）**：`line_count`、`whitespace_ratio`、`alnum_ratio`、`has_mojibake`、`has_secret_match`、`pii_email_count`。
- **可选卫生与模态元数据**：
  - 卫生补充：`avg_line_length`、`max_line_length`、`mojibake_score`、`secret_types`、`scrubbed_secrets`
  - `qasm_meta`：`qasm_version`、`num_qubits`、`num_clbits`、`total_gates`、`gate_counts`、`two_qubit_gates`、`multi_qubit_gates`、`idle_qubits`、`idle_qubit_count`、`has_idle_qubits`、`is_empty_circuit`、`has_measurements`、`syntax_valid`、`syntax_errors`
  - `notebook_meta`：`cell_count`、`code_cells`、`markdown_cells`、`stripped_binary_outputs`
  - `code_meta`：`file_ext`、`relative_path`、`is_test_file`
  - `table_meta`：`format`、`table_name`、`row_index`、`columns`
- **V2.2 精修与验证扩展字段**：
  - `v2_bucket`：精修或合成落盘分桶名（如 `f3a_na_compiler`、`synthetic_track3_causal_cot`）
  - `v2_eval_split` / `v2_eval_reason`：评测集路由标记（`eval_isolated` 或 `eval_isolated_stress`）
  - **`verification`**（Tracks 1–5 形式化与沙箱验真核心载荷，由 [`pipeline/aug_verifier.py`](../pipeline/aug_verifier.py) 强制要求 `verified: true`）：
    - `oracle_tier`：`V-L1`（Clifford 稳定子表）、`V-L2`（精确酉矩阵）、`V-L3`（MQT QCEC / PyZX + 态矢探测）、`V-L4`（局部构造保真证明）、`V-Code`（Qiskit `2.6.3` / PennyLane `0.45.1` 实时沙箱）或 `V-Deterministic`（确定性构造/AST 核验）
    - `verified`（`bool`）、`method`（验证后端名称）、`subtrack`（Track 5 子轨标识，如 `5A`–`5G`）
    - 电路优化专属：`metrics_before` / `metrics_after`（含 `n_qubits`、`n_total`、`n_2q`、`n_t`、`depth`、`J`）、`delta_j`、`winning_compiler`、`is_irreducible_certificate`
    - 代码沙箱专属：`python_snippets_checked`、`live_executed`、`deprecation_warnings`

### 3.2 `lineage`（端到端血缘）

- **必填字段（4 项）**：`source_url`、`source_path`、`commit`（`string | null`）、`fetched_at`（UTC ISO-8601）。
- **Schema 定义的可选字段**：`raw_sha256`、`cleaner_version`、`chunk_index`、`chunk_total`、`parent_id`。
- **V2.2 精修与合成扩展字段**（`additionalProperties: true`）：
  - `v2_refiner_version`：精修器版本（`2.2.0`）
  - `synthesis_track`：合成轨道标识（如 `track1_rosetta_qasm3_cz`）
  - `generator_version`：生成器版本（如 `ai4s-aug-v2/...`）
  - `seed_source_ids` / `seed_parent_ids`：追溯合成题目所依赖的真实种子来源与父记录 ID

---

## 四、Stage 4 / Stage 5 后训练即训导出 Schema

[`pipeline/v2_export_posttrain.py`](../pipeline/v2_export_posttrain.py) 从验证后的 V2.2 分片中派生以下 4 类直接可供 `qco-scaling-lab`、TRL 或 LLaMA-Factory 读取的扁平 JSONL 格式（详见 [`manifests/exports_reports/README.md`](../manifests/exports_reports/README.md)）：

### 4.1 Stage 4 全量 SFT（`stage4_sft_all_messages.jsonl.zst`）

```json
{
  "id": "...", "source_track": "track3_causal_cot", "source_id": "...",
  "license": "MIT", "license_tier": "tier1_permissive",
  "language": "en", "subdomain": "quantum_circuits",
  "difficulty_phase": "phase1_easy_20_60g",
  "is_irreducible_certificate": false,
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "prompt": "...", "completion": "...",
  "verification": {"oracle_tier": "V-L2", "verified": true},
  "canonical_hash": "...", "relabel_hash": "..."
}
```
> `canonical_hash` 与 `relabel_hash` 在记录包含合法 QCO DSL 线路对时附加。

### 4.2 Stage 4 QCO DSL CoT（`stage4_sft_qco_dsl_cot.jsonl`）

直接对接 `qco-scaling-lab/train/sft.py --mode cot`：
- 标识与元信息：`id`、`source_track`、`source_id`、`license`、`difficulty_phase`、`is_irreducible_certificate`
- 电路与思维链：`input_dsl`、`target_dsl`、`cot_trace`、`cot_completion`（格式 `<think>...</think>\n<circuit>...</circuit>`）、`prompt`、`completion`
- 复杂度与去重指纹：`j_in`、`j_teacher`、`n_qubits`、`n_gates`、`canonical_hash`、`relabel_hash`

### 4.3 Stage 5 RLVR 可约简电路（`phase1/2/3` 与 `rlvr_circuits_all_reducible.jsonl`）

严格剔除全部不可约不动点证书（`is_irreducible_certificate == true` 或 `j_teacher >= j_in`），适配 `r_copy = 0.0` 的 Fixed MaxRL：
- 字段：`id`、`source_track`、`source_id`、`license`、`category`、`input_dsl`、`j_in`、`j_teacher`（`int | null`，真实电路种子为 `null` 由在线验证器打分）、`n_qubits`、`n_gates`、`n_2q`、`n_t`、`difficulty_phase`、`canonical_hash`、`relabel_hash`

### 4.4 Stage 5 RLVR 代码沙箱题（`code_execution_qiskit2_prompts.jsonl`）

仅收录通过 Python AST 校验与 Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱执行验证的 `V-Code` 任务：
- 字段：`id`、`source_track`、`source_id`、`license`、`license_tier`、`subtrack`、`language`、`task_type`、`prompt`、`reference_solution`、`verifier_tier`（`"V-Code_qiskit_2.6.3_sandbox"`）、`verification`
