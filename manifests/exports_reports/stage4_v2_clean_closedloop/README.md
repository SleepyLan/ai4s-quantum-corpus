# `stage4_v2_clean_closedloop/` — 实证闭环 Stage-4 白盒 CoT-SFT 快照归档

本目录存放下游 `qco-scaling-lab` 实验闭环（`1.7B / 4B` `G1-v2` 与 `G2` 主线）**实际使用并已实证验证**的 Stage-4 CoT-SFT 统计报告与 SHA-256 校验清单。对应数据文件（总计 **`7.2 MB`**）打包归档于 GitHub Release `v2.3.1` 附件 **`stage4_v2_clean_closedloop_sft.tar.gz`**（不直接提交大型二进制到 Git 历史）。

---

## 一、为什么单独归档本快照（与 `stage4_sft_unified_clean.jsonl.zst` 的定位区别）

| 对比维度 | **`stage4_v2_clean_closedloop_sft.tar.gz`** *(实证闭环主线)* | `exports/stage4_sft/stage4_sft_unified_clean.jsonl.zst` *(`v2.3.1` 通用导出)* |
| :--- | :--- | :--- |
| **纯 QCO 白盒 CoT 规模** | **`18,156` 条**（全部严格可约简，`0` 不动点） | `21,876` 条（全部严格可约简，`0` 不动点） |
| **门数分布（黄金窗口 `20–120g`）** | `<20g` `1.9%`（341） / **`20–60g` `57.0%`（10,356）** / **`61–120g` `34.2%`（6,217）** / `>120g` `6.8%`（1,242，max `220g / 14q`）→ **`91.2%` 落在 `20–120g`** | `<20g` `17.1%` / `20–120g` `58.3%` / `>120g` `24.6%`（最高 `2,016g / 24q`，在 `max_seq_len=3072` 下存在截断风险） |
| **结构编辑与 `<state>` 快照** | `mean norm_lev = 0.2731`（`max = 0.55`），含 **`11,345`（`62.5%`）** `<state>` 快照；高密度非局域 CCZ / phase-gadget 反向混淆轨迹（`58.8%`） | `mean norm_lev = 0.3536`（`max = 0.55`），含 `12,412`（`56.7%`）`<state>` 快照；偏重全库长窗与局部切片覆盖 |
| **配套量子 SDK / 互译** | `stage4_clean_sdk.jsonl.zst`（`5,933` 条：`track5_crossmodal_zh` `5,530` + `track1_rosetta` `403`） | `stage4_sft_sdk_non_qco.jsonl.zst`（`7,153` 条，含新版 `v2.3.1` Track 5 增量 `+1,220` 条） |
| **防泄露核验** | 经 V1（206 条）+ V2（121 条）双黑名单逐条校验 `input_dsl` & `target_dsl`：**`v1_in=0, v1_out=0, v2_in=0, v2_out=0`** | 经 `v2.3.1` 导出门禁核验：`leaks_blocked = 0` |
| **适用场景** | **`Qwen3-1.7B / 4B` `G1-v2` 与 `G2` 严格同构闭环训练**（已实证将 `1.7B` 在 V1 Feynman 上从 `0.0%` 抬升至 `52.8% / 61.1%`） | 通用大窗口 / `8B+` / 联合预训练外发参考导出，或单独取用其升级版 `stage4_sft_sdk_non_qco.jsonl.zst`（`7,153` 条）做 SDK 增量消融 |

---

## 二、归档明细与精确构成

### 1. `stage4_clean_qco_cot.jsonl.zst`（`18,156` 条，`5,937,088 B`）
- **生成策略构成（`source_track`）**：
  - `reverse_obfuscation`：`10,684`（`58.8%`）——基于反向混淆构造的高密度非局域 CCZ / phase-gadget / T-gate 白盒化简链
  - `multi_teacher`：`4,200`（`23.1%`）——多编译器教师择优白盒门级步骤
  - `convex_window`：`3,000`（`16.5%`）——因果凸局部窗口白盒改写
  - `track3_causal_cot`：`272`（`1.5%`）——上游 `v2.2/v2.3` Track 3 通过严格门级步骤与 `norm_lev ≤ 0.55` 筛选的样本
- **电路家族分布（`domain`）**：`reversible_arithmetic` `5,734`、`structured_algorithm` `5,284`、`random_clifford_t` `3,554`、`algorithmic_template` `3,312`、`track3` `272`
- **规模边界**：`3 <= n_qubits <= 14`、`10 <= n_gates <= 220`
- **零毒防线（[`stage4_clean_qco_cot_stats.json`](stage4_clean_qco_cot_stats.json)）**：`dropped_blackbox_zx = 0`、`dropped_exact_copy_qco = 0`、`n_qco_irred_kept = 0`、`leaks_blocked = 0`（从 `18,664` 条原始候选中过滤 `116` 条纯元数据步骤和 `392` 条高编辑距离样本，并重建修正 `85` 条 OpenQASM3 错位）

### 2. `stage4_clean_sdk.jsonl.zst`（`5,933` 条，`1,607,353 B`）
- `track5_crossmodal_zh`：`5,530` 条（Qiskit `2.6.3` 迁移、中性原子代码、线路分析与中英术语桥）
- `track1_rosetta`：`403` 条（多方言互译 SFT）

### 3. 实盘混配配方（`G1-v2` & `G2` 严格同构）
- `stage4_clean_qco_cot.jsonl.zst`（`18,156`）+ `stage4_clean_sdk.jsonl.zst`（`5,933`）+ **`18%` 通用英文回放**（`5,288` 条，抽样自 `ai4s_corpus_v2_3/replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst`，SHA-256 `f365c3ea...`）= 总计 `29,377` 条（`28,873` train + `500` val）。

---

## 三、下载与完整性校验

```bash
gh release download v2.3.1 -p stage4_v2_clean_closedloop_sft.tar.gz -D ./downloads
mkdir -p ./stage4_v2_clean && tar -xzf ./downloads/stage4_v2_clean_closedloop_sft.tar.gz -C ./stage4_v2_clean

# Linux
(cd ./stage4_v2_clean && sha256sum -c SHA256SUMS)

# macOS
(cd ./stage4_v2_clean && shasum -a 256 -c SHA256SUMS)
```
