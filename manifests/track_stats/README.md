# `manifests/track_stats/` — Tracks 1–6 合成验证与防泄露统计

本目录存放 6 条合成数据轨道的独立生成与验证统计报告（`track1_stats.json`..`track6_stats.json`），记录每条轨道的尝试数、验证通过数、Oracle 分层分布、Python AST / 实时沙箱通过率、以及五层防泄露防火墙拦截计数。方法论背景详见 [`../../docs/AUGMENTATION_DESIGN.md`](../../docs/AUGMENTATION_DESIGN.md)。

---

## 一、六条合成轨道总览（精确自各 `track*_stats.json` 与精确分词表）

| 文件 | 轨道定位 | 尝试数 (`attempted`) | 通过数 (`verified_pass` / `kept`) | 精确 Qwen3 Tokens | 验证 Oracle 分布 | 防泄露拦截 | 去重拦截 | 验真失败拦截 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| [`track1_stats.json`](track1_stats.json) | Track 1：`rosetta` 四向互译（QASM2/3 ↔ 原生 CZ ↔ DSL） | 24,350 | **15,000** | **20,897,013** | `V-L1`: 1,461 / `V-L2`: 12,079 / `V-L4`: 1,460 | 3,832 | 5,368 | 150 |
| [`track2_stats.json`](track2_stats.json) | Track 2：`algebra` Clifford+T/CZ 公理化简与错误诊断 | 23,377 | **22,500** | **8,921,755** | `V-L1`: 162 / `V-L2`: 22,338 | 580 | 297 | 0 |
| [`track3_stats.json`](track3_stats.json) | Track 3：`causal_cot` 紧凑因果 CoT 与不可约证书 | 12,301 | **12,000** | **12,434,763** | `V-L1`: 56 / `V-L2`: 11,942 / `V-L3`: 2 | 130 | 3 | 168 |
| [`track4_stats.json`](track4_stats.json) | Track 4：`windowed_perturb` 因果凸窗口切片与局部扰动 | 12,024 | **12,000** | **18,914,833** | `V-L1`: 230 / `V-L2`: 6,907 / `V-L4`: 4,863 | 22 | 0 | 2 |
| [`track5_stats.json`](track5_stats.json) | Track 5：`crossmodal_zh`（V2.2 七大子轨知识与代码沙箱） | 17,158 | **14,191** | **12,552,094** | `V-Code`: 4,521 / `V-Det`: 7,216 / `V-L1`: 804 / `V-L2`: 1,650 | 2,725 | 242 | 0 |
| [`track6_stats.json`](track6_stats.json) | Track 6：`llm_prose` 消融隔离（Qwen3-8B `/no_think`，**默认关闭**） | 1,804 | **843** | 471,291 | Qwen3-8B 文本校验与忠实度门禁（`avg_grounding_overlap = 0.8479`） | — | — | 961* |

> **Tracks 1–5 形式化/沙箱验证合计**：**`75,691` 条 / `73,720,458`（73.72M）精确 Qwen3 Tokens**。Tracks 1–4 启用了全部形式化后端（`numpy_exact`、`qiskit`、`qiskit_qasm3`、`pyzx`、`mqt_qcec`、`pytket`、`luwu`），并在全局种子 `20261215` 下可复现。Track 1 的 `exact_qasm3_rate = 1.000`、`cz_rate = 0.746`；Track 3 的 `cz_rate = 0.9772`；Track 4 的 `cz_rate = 0.9553`。  
> \*Track 6 共拒收 961 条候选（接受率 `46.73%`），主要拦截原因为低忠实度（`low_grounding_overlap: 731`）、6-gram 重复（`157`）与代码块语法缺陷（`76`）。

---

## 二、统一五层防泄露防火墙指标（Tracks 1–6 共享）

所有轨道在生成与落盘前均通过同一份双防火墙索引校验：
- **QCO 评测哈希锁**：`7,016` 条 canonical 哈希 + `6,550` 条 relabel 哈希 + `52` 个 Feynman OOD 词干 + `qwalk` (`H01`)；
- **隔离评测集全量索引**：`44,046` 条 `eval_isolated` 记录、`58,749` 条精确哈希、`1,385,747` 条 13-gram、`1,343,881` 条规范化代码 13-gram、`16,142` 条 QASM 规范哈希与 `5,432` 条 Layer-5 结构指纹。

---

## 三、Track 5（V2.2）七大子轨、AST 与实时沙箱明细

[`track5_stats.json`](track5_stats.json)（`generator_version: track5-knowledge/2.2.0`）汇总了 `5A`–`5G` 七个子轨的精准验收指标：

| 子轨 | 定位 | 尝试数 | 保留数 | 防泄露拦截 | 去重拦截 | AST / 沙箱报错 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **5A** | 跨模态代码/电路/文档互译 | 4,000 | **2,137** | 1,799 | 64 | `0 / 0` |
| **5B** | Qiskit 1.x → `2.6.3` 迁移与可执行修复 | 3,000 | **2,349** | 512 | 139 | `0 / 0` |
| **5C** | 中性原子编译器代码卡（Bloqade / Pulser / QMAP / ZAC / Enola） | 2,504 | **2,499** | 0 | 5 | `0 / 0` |
| **5D** | 5 主题簇内中英双语知识桥（`1,978` 条含中文，占比 `13.94%`） | 1,979 | **1,977** | 2 | 0 | `0 / 0` |
| **5E** | 原生 CZ 分解与 Rydberg 调度（`V-L1/L2` 形式化等价） | 1,800 | **1,605** | 193 | 2 | `0 / 0` |
| **5F** | 裸电路结构等价推理（`V-L1/L2` 形式化等价） | 1,800 | **1,549** | 219 | 32 | `0 / 0` |
| **5G** | Tier-2 科研问答与论文推导（QCSE / arXiv / PennyLane QChem） | 2,075 | **2,075** | 0 | 0 | `0 / 0` |
| **合计** | `train_pretrain: 7,441` + `train_sft: 6,750` | **17,158** | **14,191** | **2,725** | **242** | **`0 / 0`** |

- **Python 代码块 AST 全量扫描**：检查 `48,122` 个 Markdown Python 代码块（含全部候选与最终落盘记录），**`ast_failures_emitted = 0`**。
- **实时沙箱执行验收**：提交 `10,886` 段代码片段（缓存命中 `1,306` + 实时执行 **`9,580 / 9,580` 100% 通过**），运行环境为 `Qiskit 2.6.3`、`PennyLane 0.45.1`、`NumPy 2.5.5`、`SciPy 1.18.1`、`NetworkX 3.7`。

---

## 四、Track 6（消融隔离）分风格明细

[`track6_stats.json`](track6_stats.json)（`Qwen3-8B`，`enable_thinking: false`，`default_enabled: false`）：
- `wrap_textbook_en`：尝试 `668` → 保留 `447`（接受率 `66.92%`）
- `wrap_summary_zh`：尝试 `502` → 保留 `278`（接受率 `55.38%`）
- `entigraph_crossdoc_en`：尝试 `634` → 保留 `118`（接受率 `18.61%`）
