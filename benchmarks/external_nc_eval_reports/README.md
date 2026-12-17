# External Eval-Only Benchmark Audit Reports (`external_nc_eval_reports/`)

> **STRICT LICENSE & GOVERNANCE NOTICE (ZERO RAW QUESTIONS ARCHIVED)**
>
> 本目录仅归档外部非商用（`CC-BY-NC-SA`）或门控（`HF-gated`）评测基准的**去污染审计报告与验证元数据**，**严禁在 `ai4s-quantum-corpus` Git 仓库或 GitHub Release 压缩包中提交/上传任何原始题目文本（`.jsonl`）**。
>
> 以下三套外部基准均严格限定为 **Evaluation-Only**，**严禁用于任何阶段的训练（CPT / SFT / RLVR / 合成数据生成）**。

---

## 1. 外部受限评测基准总览与审计摘要

| Benchmark | 上游来源 | 许可 / 访问治理 | 规模与核心子集 | 去污染与验证结论 | 本目录归档内容 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`QuantumBench`** | [`shunyaist/QuantumBench`](https://github.com/shunyaist/QuantumBench)（[arXiv:2511.00092](https://arxiv.org/abs/2511.00092)） | **`CC-BY-NC-SA-eval-only`**（加密压缩包，非商用仅评测） | **`769`** 题 8 选 1 MCQ（`A–H`）；**`358`** 核心量子题（`QM 212` + `QChem 86` + `QC 60`） | 全量 13-gram 扫描 `ai4s_corpus_v2_3` 4 份语料分片：**`763 / 769`** 严格纯净（`352 / 358` 核心量子纯净；仅 `6` 题即 `0.78%` 触发 LaTeX 公式片段命中，全部位于 `Quantum Computation`） | [`quantumbench_decontam_report.json`](quantumbench_decontam_report.json) |
| **`UGPhysics-QM`** | [`UGPhysics/ugphysics`](https://huggingface.co/datasets/UGPhysics/ugphysics)（`QuantumMechanics` 配置） | **`CC-BY-NC-SA-4.0-eval-only`**（非商用仅评测） | **`200`** 对 EN+ZH 平行题 = **`400`** 实例（`200` EN + `200` ZH；4 类答案：`symbolic_expr 91` / `numeric_value 58` / `multi_part 28` / `equation 23`） | 全量 13-gram 扫描 6 份语料分片：**`398 / 400`** 严格纯净（EN `198/200`、ZH `200/200`、`198/200` 双语对全净，`0.50%` 命中）；SymPy `1.14.0` 评测器参考金标 **`400/400`（100%）PASS**，4 组作弊探测 **`0/1,600`（0%）**（本地与 `sczc457` 双端一致） | [`ugphysics_qm_decontam_report.json`](ugphysics_qm_decontam_report.json)、[`ugphysics_qm_reference_verification_report.json`](ugphysics_qm_reference_verification_report.json) |
| **`GPQA Diamond`** | [`Idavidrein/gpqa`](https://huggingface.co/datasets/Idavidrein/gpqa)（`gpqa_diamond` 配置） | **`HF-gated`**（需在 HuggingFace 同意门控条款并配置 `HF_TOKEN`） | **`198`** 题 4 选 1 MCQ（`A–D`）；**`86`** Physics（另含 `93` Chemistry / `19` Biology，报告 `Quantum Mechanics` 子领域指标及小样本统计方差提示） | 按需本地认证拉取，绝不落盘至本仓库或公开 Release | 仅保留拉取说明（无原始题目与答案） |

---

## 2. 通过 `qco-scaling-lab` 本地安全拉取与评测指南

所有三套受限基准的本地拉取、确定性构建与评测入口均维护于下游评测工程 **`qco-scaling-lab`** 中（请确保本地构建产物目录受 `.gitignore` 保护，切勿提交原始题目至公开 Git）：

### （1）`QuantumBench`（`769` 题 / `358` Core Quantum / `763` 13-gram Clean）

```bash
# 在 qco-scaling-lab 仓库根目录执行：
# 方式 A：复用本目录已审计的 decontam_report.json 直接生成本地评测集（免全库重扫）
python -m qco.build_quantumbench \
  --out-dir benchmarks/quantumbench \
  --decontam-report /path/to/ai4s-quantum-corpus/benchmarks/external_nc_eval_reports/quantumbench_decontam_report.json

# 方式 B：针对本地 ai4s_corpus_v2_3 实时重跑 13-gram 去污染扫描
python -m qco.build_quantumbench \
  --out-dir benchmarks/quantumbench \
  --corpus-root /path/to/ai4s_corpus_v2_3

# 本地评测（干跑自检 / HF 模型 0-shot logprob 评测）
python -m qco.eval_quantumbench --mode dry_run \
  --benchmark benchmarks/quantumbench/quantumbench_eval.jsonl
python -m qco.eval_quantumbench --mode hf \
  --model /path/to/checkpoint \
  --benchmark benchmarks/quantumbench/quantumbench_eval.jsonl \
  --batch_size 16 --out_dir outputs/quantumbench_eval
```

### （2）`UGPhysics-QM`（`200` 对 EN+ZH = `400` 实例 / `398` 13-gram Clean）

```bash
# 在 qco-scaling-lab 仓库根目录执行（默认固定分层抽样种子 seed=20260417）：
# 方式 A：复用本目录已审计的 decontam_report.json
python -m qco.build_ugphysics_qm \
  --out-dir benchmarks/ugphysics_qm \
  --decontam-report /path/to/ai4s-quantum-corpus/benchmarks/external_nc_eval_reports/ugphysics_qm_decontam_report.json

# 方式 B：针对本地 ai4s_corpus_v2_3 实时重跑 6 分片 13-gram 扫描
python -m qco.build_ugphysics_qm \
  --out-dir benchmarks/ugphysics_qm \
  --corpus-root /path/to/ai4s_corpus_v2_3

# 参考金标与防作弊自检 + 双语对照评测（精确输出 Delta_ZH_EN）
python -m qco.eval_ugphysics_qm --mode reference \
  --benchmark benchmarks/ugphysics_qm/ugphysics_qm_eval.jsonl
python -m qco.eval_ugphysics_qm --mode dummy_cheat \
  --benchmark benchmarks/ugphysics_qm/ugphysics_qm_eval.jsonl
python -m qco.eval_ugphysics_qm --mode hf --lang both \
  --model /path/to/checkpoint \
  --benchmark benchmarks/ugphysics_qm/ugphysics_qm_eval.jsonl \
  --batch_size 16 --out_dir outputs/ugphysics_qm_eval
```

### （3）`GPQA Diamond`（`198` 题 / `86` Physics，HF-Gated）

```bash
# 1. 在 https://huggingface.co/datasets/Idavidrein/gpqa 同意门控协议并导出 HF_TOKEN
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxx"

# 2. 在 qco-scaling-lab 仓库根目录安全拉取并确定性打乱选项（seed=42）
python -m qco.eval_gpqa_diamond \
  --fetch \
  --out benchmarks/gpqa_diamond/gpqa_diamond_eval.jsonl

# 3. 评测（支持 logprob 与 CoT 双模式；无 token 时 --mode dry_run 自动使用 198 条同构合成夹具自检）
python -m qco.eval_gpqa_diamond --mode hf --eval-style logprob \
  --model /path/to/checkpoint \
  --benchmark benchmarks/gpqa_diamond/gpqa_diamond_eval.jsonl \
  --batch_size 16 --out_dir outputs/gpqa_diamond_eval
```

---

## 3. 文件清单与校验

```bash
# macOS
(cd benchmarks/external_nc_eval_reports && shasum -a 256 -c SHA256SUMS)

# Linux
(cd benchmarks/external_nc_eval_reports && sha256sum -c SHA256SUMS)
```
