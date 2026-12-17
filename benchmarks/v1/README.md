# V1 Held-Out QCO Benchmark (`benchmarks/v1/`)

本目录存放 **V1 权威锁定版量子线路优化评测集（206 条）**——来自 `sczc457` 主实验集群的唯一权威基线快照（`v1_eval.jsonl` SHA-256 `54a267c751131e8e6f320c8652fbef2269102e6e3330fd3e87d8c94597d968df`，`eval_hashes.json` SHA-256 `d6f5a970f23f32b7599c9e56537afbd376d94a0e254e4c7df8237e39b6de2167`）。**严禁用于任何阶段的训练。**

> **跨集群一致性说明**：历史曾在多集群独立生成 V1 时，因 `mqt.bench` `graphstate`（`q8..q12` 共 5 条）未固定随机种子导致次集群差异；**仓库本目录与 `v1_qco_eval.tar.gz` 为全项目唯一权威锁定版本**，与 `benchmarks/v2_external/`（121 条）经实测 **`canonical_hash` / `relabel_hash` 重叠均为 `0`**，共同构成 **327 条**防泄露双黑名单。

---

## 一、规模与三大套件

- **总规模**：`206` 条离散 Clifford+T 量子线路（`3 <= n_qubits <= 15`，`15 <= n_gates <= 280`；`191` 条严格可化简 / `15` 条不可化简）
- **允许门集**：`{h, s, sdg, t, tdg, x, y, z, cx, cz}`，代价函数 `J = 10*N_T + 5*N_2Q + 1*N_1Q`
- **三大套件**：
  - **Suite A（90 条）**：合成留出集（`easy` 30 + `medium` 30 + `hard` 30）
  - **Suite B（36 条）**：Feynman Clifford+T 经典公开线路基准
  - **Suite C（80 条）**：MQT-Bench / OOD 算法电路

---

## 二、5 款经典编译器精确验证基线（口径 A，`classical_baselines_v1.json`）

全部 `206 × 5 = 1,030` 次经典编译结果均通过精确等价验证（`Syntax = 100.0%`、`Equiv@1 = 100.0%`）：

| 经典编译器 | N | Equiv@1 | NonCopy@1 | CompAcc@1 | RedAcc@1 | IrrAcc@1 | Mean ΔJ% | Mean ΔT% | Mean Δ2Q% | Win vs PyZX | Win vs Qiskit O3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit_o3` | 206 | 100.0% | 41.3% | 48.5% | 44.5% | 100.0% | +2.17% | +2.96% | +1.48% | 0.0% | 0.0% |
| `pyzx_full` | 206 | 100.0% | 57.8% | 60.2% | 62.3% | 33.3% | +4.40% | +34.42% | -64.89% | 0.0% | 54.4% |
| `local_peephole` | 206 | 100.0% | 80.6% | 87.9% | 86.9% | 100.0% | +11.57% | +15.72% | +2.24% | 1.0% | 74.3% |
| `pyzx_teleport` | 206 | 100.0% | 84.5% | 91.8% | 91.1% | 100.0% | +16.97% | +18.46% | +6.01% | 0.0% | 81.5% |
| `luwu` | 206 | 100.0% | 88.3% | **93.7%** | **95.3%** | 73.3% | **+27.64%** | **+34.42%** | **+17.71%** | **67.5%** | **86.9%** |

---

## 三、文件清单与校验

| 文件 | 体积 | 说明 |
| :--- | ---: | :--- |
| `v1_eval.jsonl` | `474 KB` | 206 条权威锁定评测电路及经典编译器基线 |
| `eval_hashes.json` | `16 KB` | 206 条 `canonical_hash` / `relabel_hash` 防泄露黑名单（与 `stage4_v2_clean` 的 `eval_hashes_v1_locked.json` 逐字节一致） |
| `classical_baselines_v1.json` | `46 KB` | `qco.evaluator --mode classical` 产出的口径 A 聚合基线（含 Overall 与 Suite A/B/C 分片） |
| `SHA256SUMS` | `257 B` | 上述 3 份文件的 SHA-256 校验清单 |

```bash
# Linux
(cd benchmarks/v1 && sha256sum -c SHA256SUMS)

# macOS
(cd benchmarks/v1 && shasum -a 256 -c SHA256SUMS)
```
