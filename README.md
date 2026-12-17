# AI4S Quantum Computing & Neutral-Atom Compilation Corpus

面向**量子计算、量子电路优化与中性原子编译**领域的大模型语料构建流水线与训练清单仓库，覆盖从原始开源数据采集、守恒清洗、形式化验证合成（全白盒门级 CoT + 中间状态快照）、通用防遗忘回放构建，到多阶段训练配比与即训集导出的完整工程链路。

> **代码与数据分层托管**：本 Git 仓库仅存放干净的流水线代码、测试、Schema、统计清单与文档图表（总计 **~3 MB**）；完整压缩语料包（**416 MB**）挂载于本仓库的 [GitHub Release (`v2.3.1`)](https://github.com/SleepyLan/ai4s-quantum-corpus/releases/tag/v2.3.1) 附件，方便校验拉取且不污染 Git 历史。

---

## 项目总览（Overview）

### 一句话定位
构建一套**零评测泄露、零语法损坏、零黑盒思维链污染、零奖励作弊、全量精确分词校准**的量子计算垂类语料库（总可训练规模 **`305,836` 条 / `479.37M` Qwen3 Tokens**），支撑 `Qwen3-1.7B / 4B / 8B` 等模型完成「**继续预训练（CPT）→ 白盒思维链微调（CoT-SFT）→ 可验证强化学习（RLVR）**」的端到端训练闭环。

### 端到端数据流总览

```mermaid
flowchart LR
    A["40 个开源/学术原始源<br/>(35 训练源 + 5 独立评测基准)"] --> B["精细清洗与去污染<br/>155,823 条严格守恒 (Δ=0)<br/>44,046 条评测集绝对隔离"]
    B --> C["基础真实语料<br/>32,054 条 / 203.32M tok<br/>(含 331 条 >32K 长电路隔离)"]
    B --> D["形式化与沙箱验证合成<br/>75,691 条 / 83.88M tok<br/>(互译/公理/白盒CoT/切片/编译知识)"]
    E["公开高质量通用源<br/>(Python/FineMath/peS2o/Tulu-3)"] --> F["通用防遗忘回放集<br/>198,091 条 / 192.17M tok<br/>(代码/数学/英文 STEM/EN 指令)"]
    C --> G["三阶段继续预训练 CPT<br/>基础打底 8K → 中性原子专精 16K → 长文退火 32K<br/>(累计最高 3.215× ≤ 4.0× 轮次)"]
    D --> G
    F --> G
    D --> H["白盒 CoT-SFT 监督微调<br/>29,029 统一纯净集 (21,876 白盒电路 CoT<br/>+ 7,153 量子 SDK) + 15% 通用回放"]
    F --> H
    D --> I["可验证强化学习 RLVR<br/>30,578 可约简电路 (≤16q, 4 档课程)<br/>+ 2,381 含实盘防作弊单测 V-Code 题"]
```

### 核心数据规模与质量门禁一览

| 维度 | 核心指标（均按 `Qwen3-1.7B` 分词器精确校验） |
| :--- | :--- |
| **领域真实语料** | `32,054` 条 / **`203.32M` tokens**（常规训练语料 `133.91M` + 独立隔离的 `>32K` 超长电路 `69.41M`） |
| **形式化/沙箱验证合成集** | `75,691` 条 / **`83.88M` tokens**（覆盖电路多方言互译、代数公理纠错、门级白盒 CoT 与 `<state>` 快照、窗口切片恢复、SDK 迁移与中性原子编译；不含 LLM 散文） |
| **通用防遗忘回放集** | `198,091` 条 / **`192.17M` tokens**（预训练回放 `187.92M`：Python 代码 / 数学 / 英文 STEM + 微调回放 `4.25M`：8,000 条英文代码/数学/指令遵循） |
| **总可训练规模** | **`305,836` 条 / `479.37M` tokens**（另保留 843 条 LLM 改写文本隔离在独立消融目录，默认关闭） |
| **独立评测隔离库** | `44,046` 条 / `29.63M` tokens（5 个公开评测基准，严禁入训，并构建五层防泄露防火墙，含 `u2/u3` 门展开零泄露校验） |
| **实测质量红线** | 清洗守恒误差 **`0`**｜Python AST 语法报错 **`0`**（全检 48,122 块）｜Qiskit `2.6.3` / PennyLane `0.45.1` 沙箱 **`9,580/9,580` 全通过**｜白盒 SFT 黑盒跳转/纯摘要/原样复制/格式错位/评测泄露 **`0`**（`norm_lev ≤ 0.55`、均值为 `0.3536`）｜RLVR V-Code 防作弊单测 **`2,381/2,381` 实盘真值全通过且 100% 拦截 `pass`**｜跨阶段最高重复轮次 **`3.215× ≤ 4.0×`**｜单元测试 **`118/118` 全绿** |

### 训练阶段速览

| 训练阶段 | 上下文 / 调度 | 混合规模与占比 | 核心目标 |
| :--- | :--- | :--- | :--- |
| **一、继续预训练：基础打底（CPT - Base）** | `8K` / WSD 热身恒定 | `228.6M`（70% 量子领域 + 30% 通用回放） | 建立量子算法、编译器源码、OpenQASM 3.0 与基础代数表示 |
| **二、继续预训练：中性原子与优化专精（CPT - Specialization）** | `16K` / WSD 恒定 | `120.0M`（75% 量子领域 + 25% 通用回放） | 强化中性原子编译（Bloqade/QMAP/ZAC/DasAtom）、原生 CZ 调度与电路化简 |
| **三、继续预训练：长上下文退火（CPT - Annealing）** | `32K` / WSD 余弦退火 | `60.0M`（75% 量子领域 + 25% 通用回放） | 汇聚高密度推理链/论文/形式化证明，并限额（≤3.2%）引入 `>32K` 长电路 |
| **四、紧凑思维链监督微调（CoT-SFT）** | 全参 BF16 | **`29,029` 统一纯净集**（`21,876` 白盒电路 CoT 含 `12,412` `<state>` 快照 + `7,153` 量子 SDK/互译）+ 15% 通用英文指令回放 | 对齐可学习、结构保持的门级白盒推理（`norm_lev ≤ 0.55`，0 黑盒跳转，0 原样复制；`794` 条最简不动点单独拆至可选文件） |
| **五、可验证强化学习（RLVR）** | 四档门数课程（`≤16q`） | **`30,578` 严格可约简电路**（`Phase 0 <20g` `7,451` 独立拆分 + `Phase 1–3` `23,127`）+ **`2,381` 含实盘防作弊 `test_harness` 沙箱题** | 由数学等价验证器与 Qiskit `2.6.3`/PennyLane `0.45.1` 数值断言沙箱实时打分，零死题、零奖励作弊 |

![Corpus Scale & Composition Overview](docs/figures/01_v2_2_corpus_overview.svg)

---

## 仓库目录结构（每个文件夹均含详细 `README.md`）

```text
ai4s-quantum-corpus/
├── README.md                    # 项目总览与快速上手（本文件）
├── pyproject.toml               # Python 项目配置与分层可选依赖
├── docs/                        # 完整语料白皮书、合成方法论与 4 张矢量统计图
│   ├── README.md
│   ├── CORPUS_REPORT_V2.2.md    # 详细技术报告（全部 40 原始源 URL、合成构成、回放源与配比表）
│   ├── AUGMENTATION_DESIGN.md   # 形式化验证合成、白盒 CoT 约束与数据配比文献依据
│   └── figures/                 # 4 张可直接预览的矢量 SVG 统计图表
├── pipeline/                    # 数据采集、清洗、形式化验证合成、回放抽样、配比与导出源码
│   ├── README.md
│   └── analytics/               # 分布统计、精确分词校准与可视化分析库
├── manifests/                   # 清洗审计、精确分词统计、训练阶段清单、SHA256 与 CSV 汇总表
│   ├── README.md
│   ├── stage_manifests/         # 各训练阶段数据混合权重清单与消融开关
│   ├── exports_reports/         # CoT-SFT 与 RLVR 导出报告及校验码
│   ├── replay_reports/          # 通用防遗忘回放集统计与校验码
│   ├── track_stats/             # 各类合成数据集生成与验证日志汇总
│   └── tables/                  # 4 张可直接导入 Excel / Pandas 的 CSV 汇总表
├── catalog/                     # 40 个原始数据源目录、许可说明与官方 URL（notion_catalog.json）
├── schemas/                     # 统一 JSONL 数据格式规范（record_schema.json）
├── scripts/                     # 集群复现脚本、图表/CSV 生成脚本与 Release 校验解压脚本
└── tests/                       # 118 项端到端、防毒门禁、防作弊与回归单元测试套件
```

---

## 快速上手

### 1. 运行全量单元测试（仅需 Python 3.10+ 与 NumPy）

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 下载并校验语料压缩包（GitHub Release `v2.3.1`，共 416 MB）

| Release 附件 | 体积 | 内容说明 |
| :--- | ---: | :--- |
| `ai4s_corpus_v2.3.1_core_domain.tar` | **116 MB** | 真实清洗语料（0 MQT-Bench DJ 泄露）+ 独立评测集 + 全部白盒验证合成集 + 清单文件 |
| `ai4s_corpus_v2.3.1_exports.tar.zst` | **50 MB** | CoT-SFT（统一纯净集/纯电路白盒 CoT/纯量子 SDK/独立不动点）与 RLVR（4 档 `≤16q` 可约简电路 + 2,381 实盘防作弊 V-Code 单测）直接可训导出文件 |
| `ai4s_corpus_v2.3.1_replay_scheme_b.tar` | **251 MB** | 通用防遗忘回放集（Python 代码 + 数学 + 英文 STEM + 8K 英文指令） |
| `RELEASE_SHA256SUMS.txt` | 307 B | 上述 3 个归档包的 SHA256 校验码（同步存于 [`manifests/RELEASE_SHA256SUMS.txt`](manifests/RELEASE_SHA256SUMS.txt)） |

一键拉取、校验并解压到目标目录：

```bash
gh release download v2.3.1 -D ./downloads
./scripts/verify_release_assets.sh ./downloads ./ai4s_corpus_v2_3
```

### 3. 从 `manifests/` 一键重新生成矢量图表与 CSV 汇总表

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```

---

## 深入阅读

- **完整数据白皮书**（含 40 个原始数据源 URL、各类合成构成、回放源与详细配比表）：[`docs/CORPUS_REPORT_V2.2.md`](docs/CORPUS_REPORT_V2.2.md)
- **数据增强与验证方法论**（含白盒 CoT 设计规范、参考文献与四层等价校验架构）：[`docs/AUGMENTATION_DESIGN.md`](docs/AUGMENTATION_DESIGN.md)
- **流水线模块与 CLI 文档**：[`pipeline/README.md`](pipeline/README.md)
- **训练清单与下游接入说明**：[`manifests/README.md`](manifests/README.md)
