# `pipeline/` — 核心清洗、形式化验证合成、回放与导出流水线

本目录是量子计算垂类语料库的核心 Python 包，由 **基础采集清洗与分析内核**（8 个模块 + `analytics/` 子包）与 **深度精修、形式化/沙箱合成、通用回放与后训练导出层**（8 个模块）组成。除可选的重型形式化验证栈（Qiskit、PennyLane、PyZX、MQT QCEC）与 GPU 消融推理外，核心管线与全部 118 项单元测试均可在纯 Python 3.10+ 标准库 + NumPy 环境下直接运行。

---

## 一、端到端模块依赖流

```mermaid
flowchart LR
    Raw["40 个外部数据源<br/>(catalog/notion_catalog.json)"] --> Ingest["基础采集与初洗<br/>run_pipeline + source_adapters<br/>cleaners + dedup_decontam + validate"]
    Ingest --> Ref["深度守恒清洗与隔离<br/>v2_refiner (2.2.0)"]
    Ref --> Base["base/ (14 训练 + 6 评测隔离)<br/>quarantine_v2/ (15 审计桶)"]
    Base --> T14["形式化电路合成<br/>aug_tracks_1_4 + aug_verifier"]
    Base --> T5["跨模态知识与代码沙箱合成<br/>aug_track5_knowledge (2.2.0)"]
    Base --> T6["LLM 文本改写消融（隔离）<br/>aug_track6_llm_prose (2.0.0)"]
    Base --> Rep["通用防遗忘回放池<br/>build_replay_pool (2.1.0)"]
    Base --> Pkg["阶段清单与重复率审计<br/>v2_packager (2.2.0)"]
    T14 --> Pkg
    T5 --> Pkg
    T6 -.-> Pkg
    Rep --> Pkg
    T14 --> Exp["CoT-SFT / RLVR 即训导出<br/>v2_export_posttrain (2.2.0)"]
    T5 --> Exp
    Base --> Exp
    Ingest --> Dist["只读分布统计与分词校准<br/>analyze_distribution + analytics/"]
```

---

## 二、深度精修、合成、回放与导出模块（8 个）

| 模块 | 版本 | 依赖的内部模块 | 核心职责 |
| :--- | :--- | :--- | :--- |
| [`v2_refiner.py`](v2_refiner.py) | `2.3.1` | `cleaners`, `common`, `dedup_decontam`, `source_adapters`, `validate` | 只读扫描初洗快照，执行 15 类深度清洗与隔离（运行耗时日志、旧版 0.x 发行注记、arXiv LaTeX 排版噪音、短配置桩、OpenQASM `#→//` 规范化、超长 `>32K` 分桶、五层评测防泄露防火墙并支持 `u2/u3/u/cnot/cswap/cr*` 门展开零泄露校验），强制零记录丢失守恒（`conservation_delta = 0`） |
| [`aug_verifier.py`](aug_verifier.py) | — | `cleaners`, `common`, `dedup_decontam`, `validate` | **四层形式化电路等价验证器**（`V-L1` Clifford 稳定子表、`V-L2` 精确酉矩阵、`V-L3` MQT QCEC / PyZX + 态矢探测、`V-L4` 局部窗口保真证明）、透明 `.jsonl.zst` 原子读写、紧凑量子线路 DSL 互操作与五层防泄露防火墙 |
| [`aug_tracks_1_4.py`](aug_tracks_1_4.py) | `2.3.0` | `aug_verifier`, `common`, `dedup_decontam` | 多进程 CPU 生成 4 类经形式化验真的电路合成集：多方言电路等价互译（`track1`）、实例化白盒量子门代数公理与纠错对比（`track2`）、门级白盒 CoT 优化轨迹与 `<state>` 快照（`track3`）、大电路因果凸窗口切片/父空间白盒回拼与扰动恢复（`track4`），内置 `norm_lev ≤ 0.55` 与黑盒拦截校验 |
| [`aug_track5_knowledge.py`](aug_track5_knowledge.py) | `2.2.0` | `aug_verifier`, `cleaners`, `common`, `dedup_decontam`, `validate` | 100% 确定性/沙箱验真生成跨模态知识、SDK 迁移与中性原子编译合成集（`track5`，含 7 类子任务：跨模态文档对齐、Qiskit `2.6.3` 迁移、中性原子硬件代码、5 主题簇内中英术语桥、原生 CZ 分解与里德堡调度、裸电路结构等价推理、学术问答与论文推导）；强制全量 Python AST 零错误与实时沙箱执行 |
| [`aug_track6_llm_prose.py`](aug_track6_llm_prose.py) | `2.0.0` | `aug_track5_knowledge`, `aug_verifier`, `cleaners`, `common`, `dedup_decontam`, `validate` | **独立隔离消融生成器**（`track6`）：单卡 GPU 本地调用 `Qwen3-8B`（关闭思维链）执行受忠实度门禁约束的英文/中文教材式改写与跨文档推理合成，支持 `--resume` 断点续跑，默认关闭不进入主训 |
| [`build_replay_pool.py`](build_replay_pool.py) | `2.1.0` | `aug_verifier`, `common` | 构建**通用防遗忘回放池**（仅保留高迁移 Python 代码、符号数学、英文 STEM 与英文指令，不混入通用中文网页）：流式拉取并清洗 `codeparrot-clean`、`finemath-4plus`、`pes2o` + `fineweb-edu` 与 8 源分层 `tulu-3` SFT，支持 `--tokenize-existing` 精确 Qwen3 分词重算 |
| [`v2_packager.py`](v2_packager.py) | `2.3.1` | `common` | 扫描领域基础分片、验证合成集、消融分片与隔离区（仅计校验和，严禁入训），加载精确 Qwen3 分词统计，强制校验跨阶段累计重复上限 `≤ 4.0×`，精确同步 Stage 5 导出分档计数（含 `phase0_axioms_lt20g`），生成 6 份阶段清单（[`manifests/stage_manifests/`](../manifests/stage_manifests/README.md)）、[`v2_package_summary.json`](../manifests/v2_package_summary.json) 与 [`checksums.sha256`](../manifests/checksums.sha256) |
| [`v2_export_posttrain.py`](v2_export_posttrain.py) | `2.3.1` | `aug_tracks_1_4`, `aug_verifier`, `common`, `v2_packager`, `v2_refiner` | 派生后训练即训数据集（内置白盒防毒与防奖励作弊门禁）：导出统一纯净 CoT-SFT（白盒电路 + 量子 SDK）、纯电路白盒 CoT、纯量子 SDK、独立最简不动点证书，以及 `≤16q` 严格可约简四档 RLVR 电路（`phase0 <20g` 独立拆分 + `f1_circuits_alg` 实测可约简门禁）与 100% 带实盘数值防作弊 `test_harness` 的 V-Code 沙箱题 |

---

## 三、基础采集、清洗与分析内核模块（8 个文件 + `analytics/`）

| 模块 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 包入口，暴露基础版本与公共工具 |
| [`common.py`](common.py) | 共享流式 I/O（`.jsonl` / `.gz` / `.zst`）、原子写盘、SHA256、许可分层（`classify_license_tier`）、代码/CJK 感知 Token 估算与统一记录构造（`build_record`） |
| [`cleaners.py`](cleaners.py) | 领域感知清洗与解析：文本卫生、密钥/PII 扫描脱敏、OpenQASM 2/3 解析（`parse_qasm`）、Jupyter Notebook 剥离二进制输出、Markdown/LaTeX/结构化数据规范化 |
| [`source_adapters.py`](source_adapters.py) | 覆盖 13 类量子数据源的专用适配规则（MQT Bench 剔除保留族 `qwalk`、NWQBench 清除空比特与测量、Feynman `.qc↔.qasm` 配对、HamLib/QAOAKit/QCSE/arXiv 专用解析与独立评测隔离护栏） |
| [`dedup_decontam.py`](dedup_decontam.py) | 精确 SHA256 去重、NumPy 加速 MinHash+LSH 近似去重、紧凑内存 `ContaminationIndex`（精确哈希、13-gram、规范代码与寄存器无关 QASM 指纹去污染） |
| [`validate.py`](validate.py) | 流式 Schema 校验（纯标准库核验 [`schemas/record_schema.json`](../schemas/record_schema.json)）、跨分片 ID 唯一性、隔离分区与保留评测族零泄露审计 |
| [`run_pipeline.py`](run_pipeline.py) | 基础清洗 CLI 编排入口，提供 `init`、`clean`、`dedup`、`decontaminate`、`validate`、`all` 与 `analyze` 七个子命令 |
| [`analyze_distribution.py`](analyze_distribution.py) | 只读细粒度分布分析 CLI，驱动 [`analytics/`](analytics/README.md) 计算分位数/集中度/QASM 特征/分词校准，并渲染 12 张 CSV、7 张静态图与离线 HTML 仪表盘 |

---

## 四、常用 CLI 示例

### 1. 基础采集清洗与 Schema 校验

```bash
python3 -m pipeline.run_pipeline all \
  --workspace ./ai4s_corpus_v1 \
  --sources catalog/notion_catalog.json \
  --tier-split \
  --compression zst
```

### 2. 深度守恒清洗与评测隔离

```bash
python3 -m pipeline.v2_refiner \
  --v1-root ./ai4s_corpus_v1/final \
  --v2-root ./ai4s_corpus_v2 \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json
```

### 3. 形式化电路合成与跨模态/代码沙箱合成

```bash
# 4 类形式化电路合成（支持 --scale smoke|full 与 --tracks 1,2,3,4）
python3 -m pipeline.aug_tracks_1_4 \
  --v2-base ./ai4s_corpus_v2/base \
  --out-dir ./ai4s_corpus_v2/synthetic \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json \
  --tracks 1,2,3,4 --scale full --seed 20261215 --workers 16

# 跨模态知识、SDK 迁移与中性原子沙箱合成（默认含宽松+学术许可；--tier1-only 仅用宽松许可）
python3 -m pipeline.aug_track5_knowledge \
  --v2-base ./ai4s_corpus_v2/base \
  --out-dir ./ai4s_corpus_v2/synthetic/track5_knowledge \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json \
  --python-bin /path/to/ai4s-data/bin/python \
  --include-tier2 --scale full --seed 20261215 --workers 8 --timeout 15
```

### 4. LLM 文本改写消融实验（本地 GPU `Qwen3-8B`，默认隔离关闭）

```bash
python3 -m pipeline.aug_track6_llm_prose \
  --v2-base ./ai4s_corpus_v2/base \
  --out-dir ./ai4s_corpus_v2/synthetic_ablation/track6_llm_prose \
  --model-path /path/to/models/Qwen3-8B \
  --qco-eval-hashes ./benchmarks/v1/eval_hashes.json \
  --max-records 1500 --batch-size 8 --seed 20261215 --resume
```

### 5. 通用防遗忘回放池构建与精确分词校准

```bash
# 从 HuggingFace（或 HF_ENDPOINT）流式构建 4 个通用回放分片
python3 -m pipeline.build_replay_pool \
  --v2-root ./ai4s_corpus_v2 \
  --tokenizer /path/to/Qwen3-1.7B/tokenizer.json

# 仅对已落盘的回放分片重新计算精确 Qwen3 Token 数
python3 -m pipeline.build_replay_pool \
  --v2-root ./ai4s_corpus_v2 \
  --tokenizer /path/to/Qwen3-1.7B/tokenizer.json \
  --tokenize-existing
```

### 6. 阶段清单打包与 CoT-SFT / RLVR 后训练即训导出

```bash
# 生成 6 份阶段清单、跨阶段重复率审计与 41 分片 SHA256（可选 --tier1-only / --include-track6）
python3 -m pipeline.v2_packager --v2-root ./ai4s_corpus_v2

# 导出 CoT-SFT 与 RLVR 即训数据集及审计报告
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
