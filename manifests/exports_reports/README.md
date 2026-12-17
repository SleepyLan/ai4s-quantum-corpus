# `manifests/exports_reports/` — CoT-SFT 与 RLVR 后训练导出报告

本目录存放 [`pipeline/v2_export_posttrain.py`](../../pipeline/v2_export_posttrain.py)（`2.3.1`）生成后训练即训数据集时的完整审计报告与 SHA256 校验和。对应数据文件打包于 GitHub Release `v2.3.1` 的 `ai4s_corpus_v2.3.1_exports.tar.zst`（压缩 `50 MB`）。

---

## 一、目录文件索引

| 文件 | 说明 |
| :--- | :--- |
| [`stage4_sft_export_report.json`](stage4_sft_export_report.json) | 白盒思维链监督微调（CoT-SFT）导出统计（统一纯净集 / 纯电路白盒 CoT / 纯量子 SDK / 全量对话 / 独立不动点证书，以及防毒门禁审计计数） |
| [`stage5_rlvr_export_report.json`](stage5_rlvr_export_report.json) | 可验证强化学习（RLVR）导出统计（四档 `≤16q` 严格可约简电路课程 + 2,381 条实盘防作弊 V-Code 单测校验计数） |
| [`checksums.sha256`](checksums.sha256) | `exports/` 下全部 **11 个**导出文件的 SHA256 校验值 |
| [`stage4_v2_clean_closedloop/`](stage4_v2_clean_closedloop/README.md) | 实证闭环 Stage-4 白盒 CoT-SFT 快照（`18,156` QCO 黄金区间 `20–120g` 占 `91.2%` + `5,933` SDK；对应 Release 伴随包 `stage4_v2_clean_closedloop_sft.tar.gz`）的统计与校验清单 |

---

## 二、白盒思维链监督微调（CoT-SFT）导出明细（[`stage4_sft_export_report.json`](stage4_sft_export_report.json)）

仅扫描 5 类验证合成集中显式标记 `split_role == "train_sft"` 的记录（跳过 `51,239` 条 `train_pretrain` 记录），强制施加白盒门级 CoT 防毒门禁（`norm_lev ≤ 0.55`、禁止黑盒 ZX 跳转与纯元数据摘要、统一 `[system, user, assistant]` 提示模板、单独拆分不可约不动点）以及 `eval_hashes.json` 防泄露过滤：

| 导出文件（位于 `exports/stage4_sft/`） | 记录数 | 体积 | 关键统计与用途 |
| :--- | ---: | ---: | :--- |
| **`stage4_sft_unified_clean.jsonl.zst`** *(推荐默认)* | **29,029** | `14.19 MB` (`14,190,448` B) | **即插即用统一纯净集**：`21,876` 白盒电路 CoT + `7,153` 量子 SDK/互译；经下游 `qco/v2_adapter.py` 实测 **100.0% 零毒放行** |
| `stage4_sft_qco_dsl_cot.jsonl` | **21,876** | `241.74 MB` (`241,738,712` B) | 纯白盒电路优化 CoT（含 **`12,412`** 条 `<state>` 中间电路快照、**`1,479`** 条独立窗口样本；`mean norm_lev = 0.3536`、`max = 0.55`、`0` 不动点、`0` 黑盒、`0` 格式错位） |
| `stage4_sft_sdk_non_qco.jsonl.zst` | **7,153** | `2.41 MB` (`2,405,302` B) | 纯量子 SDK / 迁移 / 中性原子代码 / 中英术语桥 / 科研问答（`6,750`）+ 多方言互译（`403`），用于自定义电路与 SDK 混配比例 |
| `stage4_sft_all_messages.jsonl.zst` | **34,182** | `15.31 MB` (`15,308,317` B) | 全量纯净对话（统一纯净集 + `5,153` 条量子门错误诊断与修复对话；`410` 条含中文/双语；`0` 畸形 / `0` 泄露） |
| `stage4_sft_irreducible_certificates.jsonl` | **794** | `4.19 MB` (`4,194,087` B) | 独立拆分的最简不动点证书（默认 **0%** 混入主训练集，仅供显式不动点消融使用） |

- **白盒电路 CoT 按来源分布（`21,876` 条）**：量子门代数公理 `3,821`、门级白盒优化轨迹 `8,831`、大电路窗口切片与扰动恢复 `9,224`（含 `1,479` 条 `window_standalone`）。
- **白盒电路 CoT 按难度分档**：`phase1_easy_20_60g` `10,162`、`phase2_medium_60_120g` `6,343`、`phase3_hard_xl_120g_plus` `5,371`。
- **上游防毒门禁审计计数**：`blocked_blackbox_zx = 0`、`blocked_metadata_only_steps = 0`、`blocked_non_reducing_qco = 0`、`blocked_high_norm_lev = 0`、`rebuilt_openqasm3_mismatches = 0`、`leaks_blocked = 0`。
- **实证闭环主线伴随快照（[`stage4_v2_clean_closedloop/`](stage4_v2_clean_closedloop/README.md)）**：下游 `1.7B / 4B` `G1-v2` 与 `G2` 严格同构训练主线使用实证优化版 `stage4_v2_clean_closedloop_sft.tar.gz`（`18,156` 条 `91.2%` 位于 `20–120g` 高密度非局域改写白盒 CoT，`norm_lev=0.2731`，`max 220g/14q` + `5,933` 条 SDK + `18%` 通用回放，经 V1+V2 双重零泄露核验），以避免 `stage4_sft_unified_clean.jsonl.zst` 中 `24.6%` `>120g`（最高 `2,016g/24q`）在 `3072` 窗口下的截断与 `17.1%` `<20g` 短公理稀释风险；`stage4_sft_sdk_non_qco.jsonl.zst`（`7,153` 条）保留供主线完成后的 SDK 增量消融与 `8B+` 路线使用。

---

## 三、可验证强化学习（RLVR）导出明细（[`stage5_rlvr_export_report.json`](stage5_rlvr_export_report.json)）

导出两类面向可验证奖励强化学习的提示集：对电路强制 `n_qubits ≤ 16` 验真上限、真实算法电路（`f1_circuits_alg`）实测严格可约简（`j_teacher < j_in`）及规范哈希/重标记去重（合并重复 `168` 条），严格剔除 `956` 条不可约不动点、`652` 条非改进样本、`435` 条超 16 比特样本与 `3` 条评测碰撞样本；对全部 `2,381` 条 V-Code 题在真实 Qiskit `2.6.3` / PennyLane `0.45.1` 环境下烘焙变量名无关的数值真值 `test_harness`（**`2,381/2,381` 实盘真值通过、`2,381/2,381` 拒收 `pass` 占位作弊**）：

| 导出文件（位于 `exports/stage5_rlvr/`） | 记录数 | 体积 | 说明 |
| :--- | ---: | ---: | :--- |
| `phase0_axioms_lt20g.jsonl` | **7,451** | `3.76 MB` (`3,763,915` B) | 独立拆分的热身公理小电路（严格 `1–19` 门、`≤16q`，避免挤占 Phase 1 探索预算） |
| `phase1_easy_20_60g.jsonl` | **11,124** | `8.89 MB` (`8,885,106` B) | 难度课程第一档（严格 `20–60` 门、`≤16q`，含独立因果凸窗口电路，`max_response_tokens = 1024`） |
| `phase2_medium_60_120g.jsonl` | **6,778** | `7.61 MB` (`7,608,907` B) | 难度课程第二档（`61–120` 门、`≤16q`，`max_response_tokens = 2048`） |
| `phase3_hard_xl_120g_plus.jsonl` | **5,225** | `9.39 MB` (`9,387,139` B) | 难度课程第三档（`121+` 门、`≤16q`，`max_response_tokens = 4096`） |
| `rlvr_circuits_all_reducible.jsonl` | **30,578** | `29.65 MB` (`29,645,067` B) | 上述四档严格可约简 `≤16q` 电路去重合集（来源：真实算法电路 `89`、代数公理 `7,503`、白盒优化轨迹 `11,199`、局部窗口与扰动 `11,787`） |
| `code_execution_qiskit2_prompts.jsonl` | **2,381** | `26.81 MB` (`26,806,521` B) | Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱可执行代码题（**100% 附带实盘数值防作弊 `test_harness`**，`test_harness_ready=true`） |

---

## 四、完整性校验命令

解压 `ai4s_corpus_v2.3.1_exports.tar.zst` 后，在 `<DATA_ROOT>/exports` 目录下执行：

```bash
# Linux
(cd <DATA_ROOT>/exports && sha256sum -c <REPO_ROOT>/manifests/exports_reports/checksums.sha256)

# macOS
(cd <DATA_ROOT>/exports && shasum -a 256 -c <REPO_ROOT>/manifests/exports_reports/checksums.sha256)
```

导出字段定义参见 [`../../schemas/README.md`](../../schemas/README.md)，汇总表格参见 [`../tables/v2_2_posttrain_exports.csv`](../tables/v2_2_posttrain_exports.csv)。
