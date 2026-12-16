# `manifests/replay_reports/` — 通用防遗忘回放池审计报告

本目录存放 [`pipeline/build_replay_pool.py`](../../pipeline/build_replay_pool.py)（`2.1.0`）构建**通用防遗忘回放池（Python 代码 / 符号数学 / 英文 STEM / 英文指令）**时生成的统计报告与 SHA256 校验和。对应的 4 个数据分片打包于 GitHub Release `v2.2` 的 `ai4s_corpus_v2.2_replay_scheme_b.tar`（`251 MB`）。

---

## 一、通用防遗忘回放池设计原则

- **不混入通用中文网页语料（`chinese_general_replay_ratio: 0.0`）**：避免低质量通用中文网页稀释科学推理与代码能力；量子计算中文专业术语与双语知识对齐已由跨模态中英术语桥（`track5` 双语子集）精准覆盖。
- **聚焦高迁移通用能力**：继续预训练（CPT）回放池严格由「宽松许可 Python 代码 + 高质量符号数学 + 英文 STEM 学术与教材」构成；监督微调（SFT）回放池由 `tulu-3-sft-mixture` 8 个精筛子源分层采样构成，直接守护 `MMLU-Pro`、`HumanEval+`、`LiveCodeBench` 与 `IFEval` 通用基线。
- **防泄露与精确分词**：构建时对 `36,659` 条隔离评测记录建立去污染索引（`contaminated_blocked: 0`），并使用 `Qwen3-1.7B/tokenizer.json` 全量实测精确 Token 数。

---

## 二、回放分片明细（[`replay_pool_report.json`](replay_pool_report.json)）

### 2.1 继续预训练（CPT）通用防遗忘回放池（3 分片，合计 **`190,091` 条 / `187.92M` 精确 Qwen3 Tokens**）

| 分片路径（位于 `replay/cpt/`） | 上游数据源与筛选策略 | 记录数 | 估算 Tokens | **精确 Qwen3 Tokens** | `exact/est` | 体积 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `replay_code_python_cpp.jsonl.zst` | [`codeparrot/codeparrot-clean`](https://huggingface.co/datasets/codeparrot/codeparrot-clean)（严格筛选宽松许可：Apache-2.0 `18,092`、MIT `14,186`、BSD-3 `12,685`、BSD-2 `1,354`、Unlicense `675`、CC0 `144`、ISC `130`；跳过非宽松许可 `35,989` 条、低质 `3,909` 条） | 47,266 | 75,001,039 | **72,174,799** | `0.9623` | `81.30 MB` |
| `replay_math_symbolic.jsonl.zst` | [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath)（`finemath-4plus`，跳过低质 `1,833` 条） | 58,313 | 60,000,776 | **72,391,327** | `1.2065` | `91.47 MB` |
| `replay_stem_edu_en.jsonl.zst` | [`allenai/dolmino-mix-1124` (`pes2o`)](https://huggingface.co/datasets/allenai/dolmino-mix-1124)（`52,446` 条 / `15.00M` est）+ [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)（`32,066` 条 / `30.00M` est；跳过低质 `84,240` 条） | 84,512 | 45,000,710 | **43,352,905** | `0.9634` | `84.58 MB` |
| **CPT 回放合计** | `0` 条评测污染拦截 | **190,091** | **180,002,525** | **187,919,031** | `1.0440` | **`257.35 MB`** |

### 2.2 监督微调（SFT）通用英文指令回放池（1 分片，**`8,000` 条 / `4.25M` 精确 Qwen3 Tokens**）

| 分片路径（位于 `replay/sft/`） | 上游来源 | 记录数 | 估算 Tokens | **精确 Qwen3 Tokens** | `exact/est` | 体积 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `replay_sft_code_math_ifeval_en.jsonl.zst` | [`allenai/tulu-3-sft-mixture`](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | **8,000** | 3,816,766 | **4,247,192** | `1.1128` | `5.25 MB` |

- **4 桶分层配比**（跳过低质/拒答/多语噪声 `446` 条，`0` 污染）：
  - `code`（`3,200` 条）：`personahub_code_v2_34999` (`1,600`) + `evol_codealpaca_heval_decontaminated` (`1,600`)
  - `math_reasoning`（`2,400` 条）：`numinamath_tir_math_decontaminated` (`800`) + `tulu_v3.9_personahub_math_interm_algebra_20k` (`800`) + `tulu_v3.9_sciriff_10k` (`800`)
  - `ifeval_guard`（`1,600` 条）：`personahub_ifdata_manual_seed_v3_29980` (`1,600`)
  - `general_en`（`800` 条）：`tulu_v3.9_table_gpt_5k` (`400`) + `oasst1_converted` (`400`)

---

## 三、完整性校验命令

解压 `ai4s_corpus_v2.2_replay_scheme_b.tar` 后，在 `<DATA_ROOT>/replay` 目录下核验 [`checksums.sha256`](checksums.sha256) 中的 4 个分片：

```bash
# Linux
(cd <DATA_ROOT>/replay && sha256sum -c <REPO_ROOT>/manifests/replay_reports/checksums.sha256)

# macOS
(cd <DATA_ROOT>/replay && shasum -a 256 -c <REPO_ROOT>/manifests/replay_reports/checksums.sha256)
```
