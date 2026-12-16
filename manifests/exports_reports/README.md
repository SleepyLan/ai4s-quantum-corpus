# `manifests/exports_reports/` — CoT-SFT 与 RLVR 后训练导出报告

本目录存放 [`pipeline/v2_export_posttrain.py`](../../pipeline/v2_export_posttrain.py)（`2.2.0`）生成后训练即训数据集时的完整审计报告与 SHA256 校验和。对应数据文件打包于 GitHub Release `v2.2` 的 `ai4s_corpus_v2.2_exports.tar.zst`（压缩 `30 MB` / 解压 `177 MB`）。

---

## 一、目录文件索引

| 文件 | 说明 |
| :--- | :--- |
| [`stage4_sft_export_report.json`](stage4_sft_export_report.json) | 紧凑思维链监督微调（CoT-SFT）导出统计（全量对话 + QCO DSL CoT、分任务/难度/许可与防泄露审计） |
| [`stage5_rlvr_export_report.json`](stage5_rlvr_export_report.json) | 可验证强化学习（RLVR）导出统计（三档难度可约简电路课程 + Qiskit `2.6.3` 沙箱代码题与过滤计数） |
| [`checksums.sha256`](checksums.sha256) | `exports/` 下全部 **7 个**导出文件的 SHA256 校验值 |

---

## 二、紧凑思维链监督微调（CoT-SFT）导出明细（[`stage4_sft_export_report.json`](stage4_sft_export_report.json)）

仅扫描 5 类验证合成集中显式标记 `split_role == "train_sft"` 的记录（跳过 `50,932` 条 `train_pretrain` 记录），并叠加锁定 `eval_hashes.json`（`206` canonical + `206` relabel）及保留评测算法名防泄露过滤。

| 导出文件（位于 `exports/stage4_sft/`） | 记录数 | 体积 | 关键统计 |
| :--- | ---: | ---: | :--- |
| `stage4_sft_all_messages.jsonl.zst` | **35,283** | `14.11 MB` (`14,108,863` B) | 宽松开源 `33,811` + 学术许可 `1,472`；含 `835` 条不可约证书、`410` 条中文/双语记录；**`0` 畸形 / `0` 泄露** |
| `stage4_sft_qco_dsl_cot.jsonl` | **21,536** | `108.00 MB` (`108,000,577` B) | 直接兼容 `qco-scaling-lab/train/sft.py --mode cot`；含 `835` 条不可约证书（**`3.88%`**） |

- **按合成任务类型分布**：
  - `stage4_sft_all_messages`：多方言电路互译 `403`、量子门代数与纠错 `9,220`、紧凑思维链优化轨迹 `9,573`、大电路窗口切片与扰动 `9,337`、跨模态知识与代码沙箱 **`6,750`**（细分：跨模态对齐 `716`、Qiskit `2.x` 迁移 `1,648`、中性原子硬件代码 `1,252`、中英术语桥 `409`、原生 CZ 与里德堡调度 `910`、裸电路结构等价推理 `777`、学术问答与推导 `1,038`）。
  - `stage4_sft_qco_dsl_cot`：量子门代数与纠错 `4,042`、紧凑思维链优化轨迹 `9,573`、大电路窗口切片与扰动 `7,921`。
- **按难度分档分布**：
  - 全量对话：`general_quantum_sft` `5,530`、`phase1_easy_20_60g` `17,271`、`phase2_medium_60_120g` `6,771`、`phase3_hard_xl_120g_plus` `5,711`。
  - QCO DSL CoT：`phase1_easy_20_60g` `9,054`、`phase2_medium_60_120g` `6,771`、`phase3_hard_xl_120g_plus` `5,711`。

---

## 三、可验证强化学习（RLVR）导出明细（[`stage5_rlvr_export_report.json`](stage5_rlvr_export_report.json)）

导出两类面向可验证奖励强化学习的提示集，并对电路执行规范哈希与重标记不变量去重（合并重复 `392` 条），严格剔除 `835` 条不可约不动点、`620` 条非改进样本与 `10` 条评测边界碰撞样本，**`0` 条解析失败、`0` 条 Python AST 语法错误**：

| 导出文件（位于 `exports/stage5_rlvr/`） | 记录数 | 体积 | 说明 |
| :--- | ---: | ---: | :--- |
| `phase1_easy_20_60g.jsonl` | **12,849** | `7.44 MB` (`7,436,625` B) | 难度课程第一档（`1–60` 门，`max_response_tokens = 1024`） |
| `phase2_medium_60_120g.jsonl` | **9,615** | `10.13 MB` (`10,130,349` B) | 难度课程第二档（`61–120` 门，`max_response_tokens = 2048`） |
| `phase3_hard_xl_120g_plus.jsonl` | **5,849** | `11.71 MB` (`11,711,939` B) | 难度课程第三档（`121+` 门，`max_response_tokens = 4096`） |
| `rlvr_circuits_all_reducible.jsonl` | **28,313** | `29.28 MB` (`29,278,913` B) | 上述三档严格可约简电路去重合集（来源：真实算法电路 `411`、代数公理 `7,310`、紧凑优化轨迹 `11,161`、局部窗口扰动 `9,431`） |
| `code_execution_qiskit2_prompts.jsonl` | **2,381** | `4.70 MB` (`4,701,935` B) | Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱可执行代码题（全部通过 AST 与实时执行验真） |

---

## 四、完整性校验命令

解压 `ai4s_corpus_v2.2_exports.tar.zst` 后，在 `<DATA_ROOT>/exports` 目录下执行：

```bash
# Linux
(cd <DATA_ROOT>/exports && sha256sum -c <REPO_ROOT>/manifests/exports_reports/checksums.sha256)

# macOS
(cd <DATA_ROOT>/exports && shasum -a 256 -c <REPO_ROOT>/manifests/exports_reports/checksums.sha256)
```

导出字段定义参见 [`../../schemas/README.md`](../../schemas/README.md)，汇总表格参见 [`../tables/v2_2_posttrain_exports.csv`](../tables/v2_2_posttrain_exports.csv)。
