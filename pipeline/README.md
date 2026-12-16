# `pipeline/` — 核心数据清洗、形式化验证合成、回放与导出流水线

本目录是 **AI4S Quantum Corpus v2.2** 的核心 Python 包，按 **V1 基础采集清洗内核** 与 **V2.2 精修/合成/回放/配比/导出层** 两层架构组织。除可选重型形式化栈（Qiskit、PennyLane、PyZX、MQT QCEC）与 GPU 推理（Track 6）外，核心管线与全部 115 项单元测试均可在纯 Python 3.10+ 标准库 + NumPy 环境下直接运行。

---

## 一、端到端模块依赖流

```mermaid
flowchart LR
    Raw["40 原始数据源<br/>(catalog/notion_catalog.json)"] --> V1["V1 内核<br/>run_pipeline + source_adapters<br/>cleaners + dedup_decontam + validate"]
    V1 --> Ref["V2.2 守恒精修<br/>v2_refiner (2.2.0)"]
    Ref --> Base["base/ (14 训练 + 6 评测隔离)<br/>quarantine_v2/ (15 审计桶)"]
    Base --> T14["Tracks 1–4 形式化合成<br/>aug_tracks_1_4 + aug_verifier"]
    Base --> T5["Track 5 知识与沙箱<br/>aug_track5_knowledge (2.2.0)"]
    Base --> T6["Track 6 消融隔离<br/>aug_track6_llm_prose (2.0.0)"]
    Base --> Rep["方案 B 通用回放池<br/>build_replay_pool (2.1.0)"]
    Base --> Pkg["阶段清单与轮次审计<br/>v2_packager (2.2.0)"]
    T14 --> Pkg
    T5 --> Pkg
    T6 -.-> Pkg
    Rep --> Pkg
    T14 --> Exp["Stage 4/5 即训导出<br/>v2_export_posttrain (2.2.0)"]
    T5 --> Exp
    Base --> Exp
    V1 --> Dist["只读分布统计<br/>analyze_distribution + analytics/"]
```

---

## 二、V2.2 核心流水线模块（8 个）

| 模块 | 版本 | 依赖的内部模块 | 核心职责 |
| :--- | :--- | :--- | :--- |
| [`v2_refiner.py`](v2_refiner.py) | `2.2.0` | `cleaners`, `common`, `dedup_decontam`, `source_adapters`, `validate` | 只读扫描不可变 V1 产出，执行 15 类深度清洗与隔离（ZAC 日志、Qiskit 0.x 发行注记、arXiv LaTeX 排版噪音、短配置桩、QASM `#→//`、超长 `>32K` 分桶、双防泄露防火墙），强制守恒 `conservation_delta = 0` |
| [`aug_verifier.py`](aug_verifier.py) | — | `cleaners`, `common`, `dedup_decontam`, `validate` | **4 层形式化电路等价验证器**（`V-L1` Clifford 稳定子表、`V-L2` 精确酉矩阵、`V-L3` MQT QCEC / PyZX + 态矢探测、`V-L4` 局部窗口保真证明）、透明 `.jsonl.zst` 原子读写、紧凑 Clifford+T DSL 互操作与五层双防泄露防火墙 |
| [`aug_tracks_1_4.py`](aug_tracks_1_4.py) | — | `aug_verifier`, `common`, `dedup_decontam` | 多进程 CPU 生成 **Tracks 1–4** 形式化验真合成数据：Track 1（四向互译 Rosetta）、Track 2（Clifford+T/CZ 代数公理与错误诊断）、Track 3（紧凑因果 CoT + 不可约证书）、Track 4（因果凸窗口切片与局部扰动） |
| [`aug_track5_knowledge.py`](aug_track5_knowledge.py) | `2.2.0` | `aug_verifier`, `cleaners`, `common`, `dedup_decontam`, `validate` | 100% 确定性/沙箱验真生成 **Track 5 七大子轨（`5A`–`5G`）**：跨模态互译、Qiskit `2.6.3` 迁移、中性原子代码卡、5 主题簇内中英知识桥、原生 CZ/Rydberg 调度、裸电路结构等价推理、Tier-2 科研问答；强制全量 Python AST 校验（0 错）与 `V-Code` 实时沙箱执行 |
| [`aug_track6_llm_prose.py`](aug_track6_llm_prose.py) | `2.0.0` | `aug_track5_knowledge`, `aug_verifier`, `cleaners`, `common`, `dedup_decontam`, `validate` | **隔离消融轨 Track 6**：单卡 GPU 本地调用 `Qwen3-8B`（`enable_thinking=False`）执行受忠实度门禁约束的 WRAP（EN/ZH）与 EntiGraph 散文重写，支持断点续跑（`--resume`），默认关闭不入主训 |
| [`build_replay_pool.py`](build_replay_pool.py) | `2.1.0` | `aug_verifier`, `common` | 构建 **方案 B（Scheme-B）通用防遗忘回放池**（0% 通用中文）：流式拉取并清洗宽松许可 Python 代码（`codeparrot-clean`）、数学（`finemath-4plus`）、英文 STEM（`pes2o` + `fineweb-edu`）与 8 源分层 `tulu-3` SFT，支持 `--tokenize-existing` 精确 Qwen3 分词重算 |
| [`v2_packager.py`](v2_packager.py) | `2.2.0` | `common` | 扫描 `base/`、`synthetic/`、`synthetic_ablation/` 与 `quarantine_v2/`（仅校验和，严禁入训），加载精确 Qwen3 分词统计，校验 Muennighoff 跨阶段 `≤ 4.0×` 重复护栏，产出 6 份阶段清单（[`manifests/stage_manifests/`](../manifests/stage_manifests/README.md)）、[`v2_package_summary.json`](../manifests/v2_package_summary.json) 与 [`checksums.sha256`](../manifests/checksums.sha256) |
| [`v2_export_posttrain.py`](v2_export_posttrain.py) | `2.2.0` | `aug_verifier`, `common`, `v2_packager`, `v2_refiner` | 派生即训后训练数据集：Stage 4 SFT（全量消息 + `qco-scaling-lab` QCO DSL CoT，保留不可约证书）与 Stage 5 RLVR（3 阶段去重可约简电路，严格剔除不可约不动点 + AST/沙箱验真 `V-Code` 题），输出报告与 SHA256 |

---

## 三、V1 核心基础设施与分析模块（8 个文件 + `analytics/`）

| 模块 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 包入口，暴露基础版本与公共工具 |
| [`common.py`](common.py) | 共享 I/O（`.jsonl` / `.gz` / `.zst`）、原子写盘、SHA256、许可分层（`classify_license_tier`）、代码/CJK 感知 Token 估算与统一记录构造（`build_record`） |
| [`cleaners.py`](cleaners.py) | 领域感知清洗与解析：文本卫生、密钥/PII 扫描脱敏、OpenQASM 2/3 解析（`parse_qasm`）、Jupyter Notebook 剥离二进制输出、Markdown/LaTeX/结构化数据规范化 |
| [`source_adapters.py`](source_adapters.py) | 覆盖 13 类量子数据源的专用适配规则（MQT Bench 剔除 `qwalk`/Level 4、NWQBench 清除空比特与测量、Feynman `.qc↔.qasm` 配对、HamLib/QAOAKit/QCSE/arXiv 专用解析、F6 评测隔离护栏） |
| [`dedup_decontam.py`](dedup_decontam.py) | 精确 SHA256 去重、NumPy 加速 MinHash+LSH 近似去重、紧凑内存 `ContaminationIndex`（支持精确哈希、13-gram、规范代码与寄存器无关 QASM 指纹去污染） |
| [`validate.py`](validate.py) | 流式 Schema 校验（纯标准库核验 [`schemas/record_schema.json`](../schemas/record_schema.json)）、跨分片 ID 唯一性、隔离分区与 `qwalk` 零泄露审计 |
| [`run_pipeline.py`](run_pipeline.py) | V1 端到端 CLI 编排入口，提供 `init`、`clean`、`dedup`、`decontaminate`、`validate`、`all` 与 `analyze` 七个子命令 |
| [`analyze_distribution.py`](analyze_distribution.py) | 只读细粒度分布分析 CLI，驱动 [`analytics/`](analytics/README.md) 计算分位数/集中度/QASM 特征/分词校准，并渲染 12 张 CSV、7 张静态图与离线 HTML 仪表盘 |

---

## 四、常用 CLI 示例

### 1. V1 全流程采集清洗与校验

```bash
python3 -m pipeline.run_pipeline all \
  --workspace ./ai4s_corpus_v1 \
  --sources catalog/notion_catalog.json \
  --tier-split \
  --compression zst
```

### 2. V2.2 守恒精修（只读 V1 → 产出 V2 `base/` 与 `quarantine_v2/`）

```bash
python3 -m pipeline.v2_refiner \
  --v1-root ./ai4s_corpus_v1/final \
  --v2-root ./ai4s_corpus_v2 \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json
```

### 3. 形式化合成（Tracks 1–4）与 Track 5 知识/沙箱增强

```bash
# Tracks 1–4（支持 --scale smoke|full 与 --tracks 1,2,3,4）
python3 -m pipeline.aug_tracks_1_4 \
  --v2-base ./ai4s_corpus_v2/base \
  --out-dir ./ai4s_corpus_v2/synthetic \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json \
  --tracks 1,2,3,4 --scale full --seed 20261215 --workers 16

# Track 5（默认启用 Tier-1 + Tier-2；可加 --tier1-only 切换；--python-bin 指定沙箱解释器）
python3 -m pipeline.aug_track5_knowledge \
  --v2-base ./ai4s_corpus_v2/base \
  --out-dir ./ai4s_corpus_v2/synthetic/track5_knowledge \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json \
  --python-bin /path/to/ai4s-data/bin/python \
  --include-tier2 --scale full --seed 20261215 --workers 8 --timeout 15
```

### 4. Track 6 消融隔离（本地 GPU `Qwen3-8B`，默认关闭）

```bash
python3 -m pipeline.aug_track6_llm_prose \
  --v2-base ./ai4s_corpus_v2/base \
  --out-dir ./ai4s_corpus_v2/synthetic_ablation/track6_llm_prose \
  --model-path /path/to/models/Qwen3-8B \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json \
  --max-records 1500 --batch-size 8 --seed 20261215 --resume
```

### 5. 方案 B 通用回放池构建与精确分词校准

```bash
# 从 HuggingFace（或 HF_ENDPOINT）流式构建 4 个回放分片
python3 -m pipeline.build_replay_pool \
  --v2-root ./ai4s_corpus_v2 \
  --tokenizer /path/to/Qwen3-1.7B/tokenizer.json

# 仅对已落盘回放分片重新计算精确 Qwen3 Token 数
python3 -m pipeline.build_replay_pool \
  --v2-root ./ai4s_corpus_v2 \
  --tokenizer /path/to/Qwen3-1.7B/tokenizer.json \
  --tokenize-existing
```

### 6. V2.2 阶段清单打包与 Stage 4/5 后训练即训导出

```bash
# 生成 6 份阶段清单、跨阶段轮次审计与 41 分片 SHA256（可选 --tier1-only / --include-track6）
python3 -m pipeline.v2_packager --v2-root ./ai4s_corpus_v2

# 导出 Stage 4 SFT 与 Stage 5 RLVR 即训数据集及报告
python3 -m pipeline.v2_export_posttrain \
  --v2-root ./ai4s_corpus_v2 \
  --eval-hashes ./benchmarks/v1/eval_hashes.json
```

### 7. 只读细粒度分布分析与离线仪表盘渲染

```bash
python3 -m pipeline.analyze_distribution \
  --workspace ./ai4s_corpus_v1 \
  --catalog catalog/notion_catalog.json \
  --output-dir ./analysis_out \
  --exact-tokenizer qwen3=/path/to/Qwen3-1.7B/tokenizer.json \
  --charts --dashboard
```
