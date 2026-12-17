# `manifests/exports_reports/` — CoT-SFT 与 RLVR 后训练导出报告

本目录存放 [`pipeline/v2_export_posttrain.py`](../../pipeline/v2_export_posttrain.py)（`2.3.0`）生成后训练即训数据集时的完整审计报告与 SHA256 校验和。对应数据文件打包于 GitHub Release `v2.3` 的 `ai4s_corpus_v2.3_exports.tar.zst`（压缩 `52 MB`）。

---

## 一、目录文件索引

| 文件 | 说明 |
| :--- | :--- |
| [`stage4_sft_export_report.json`](stage4_sft_export_report.json) | 白盒思维链监督微调（CoT-SFT）导出统计（统一纯净集 / 纯电路白盒 CoT / 纯量子 SDK / 全量对话 / 独立不动点证书，以及防毒门禁审计计数） |
| [`stage5_rlvr_export_report.json`](stage5_rlvr_export_report.json) | 可验证强化学习（RLVR）导出统计（三档难度可约简电路课程 + Qiskit `2.6.3` 沙箱代码题与过滤计数） |
| [`checksums.sha256`](checksums.sha256) | `exports/` 下全部 **10 个**导出文件的 SHA256 校验值 |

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

---

## 三、可验证强化学习（RLVR）导出明细（[`stage5_rlvr_export_report.json`](stage5_rlvr_export_report.json)）

导出两类面向可验证奖励强化学习的提示集，并对电路执行规范哈希与重标记不变量去重（合并重复 `234` 条），严格剔除 `794` 条不可约不动点、`619` 条非改进样本与 `10` 条评测边界碰撞样本，**`0` 条解析失败、`0` 条 Python AST 语法错误**：

| 导出文件（位于 `exports/stage5_rlvr/`） | 记录数 | 体积 | 说明 |
| :--- | ---: | ---: | :--- |
| `phase1_easy_20_60g.jsonl` | **18,785** | `12.77 MB` (`12,773,409` B) | 难度课程第一档（`1–60` 门，含完整找回的独立因果凸窗口电路，`max_response_tokens = 1024`） |
| `phase2_medium_60_120g.jsonl` | **6,839** | `7.68 MB` (`7,684,333` B) | 难度课程第二档（`61–120` 门，`max_response_tokens = 2048`） |
| `phase3_hard_xl_120g_plus.jsonl` | **5,518** | `11.28 MB` (`11,279,271` B) | 难度课程第三档（`121+` 门，`max_response_tokens = 4096`） |
| `rlvr_circuits_all_reducible.jsonl` | **31,142** | `31.74 MB` (`31,737,013` B) | 上述三档严格可约简电路去重合集（来源：真实算法电路 `445`、代数公理 `7,503`、白盒优化轨迹 `11,199`、局部窗口与扰动 `11,995`） |
| `code_execution_qiskit2_prompts.jsonl` | **2,381** | `4.83 MB` (`4,830,361` B) | Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱可执行代码题（全部通过 AST 与实时执行验真） |

---

## 四、完整性校验命令

解压 `ai4s_corpus_v2.3_exports.tar.zst` 后，在 `<DATA_ROOT>/exports` 目录下执行：

```bash
# Linux
(cd <DATA_ROOT>/exports && sha256sum -c <REPO_ROOT>/manifests/exports_reports/checksums.sha256)

# macOS
(cd <DATA_ROOT>/exports && shasum -a 256 -c <REPO_ROOT>/manifests/exports_reports/checksums.sha256)
```

导出字段定义参见 [`../../schemas/README.md`](../../schemas/README.md)，汇总表格参见 [`../tables/v2_2_posttrain_exports.csv`](../tables/v2_2_posttrain_exports.csv)。
