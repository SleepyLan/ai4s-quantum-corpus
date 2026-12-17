# `tests/` — 116 项单元测试与防毒回归测试套件

本目录包含 **7 个测试模块、共 116 项测试用例**，覆盖基础采集清洗、13 个数据源专用适配器、分布统计与分词校准、深度守恒清洗、四层形式化电路验证器、门级白盒电路合成流水线、跨阶段重复率护栏以及 CoT-SFT / RLVR 后训练防毒门禁导出的全部核心逻辑与回归场景。

全量测试仅依赖 **Python 3.10+ 标准库与 NumPy**（无需 GPU、外网或商业软件），可在任意本地开发机或 CI 环境中快速运行。

---

## 一、运行全量测试（官方门禁命令）

在仓库根目录执行以下命令，要求 **`116 / 116 OK`** 且 **`0` 条 `SyntaxWarning`**：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py" -v
```

> `PYTHONDONTWRITEBYTECODE=1` 避免在工作树中生成 `__pycache__/` 或 `*.pyc` 残留；`-W error::SyntaxWarning` 将正则转义等语法隐患直接升级为测试失败。

运行单个测试模块示例：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest tests/test_v2_packager_and_exporter.py -v
```

---

## 二、7 个测试套件明细（合计 116 项）

| 测试文件 | 用例数 | 核心测试类 | 覆盖范围与回归验证点 |
| :--- | ---: | :--- | :--- |
| [`test_pipeline.py`](test_pipeline.py) | **16** | `TestSchemaAndCommon` (4)、`TestCleaners` (6)、`TestDedupAndDecontamination` (3)、`TestEndToEndPipelineAndValidation` (3) | 统一 Schema 校验、文本卫生与密钥脱敏、OpenQASM 解析、精确哈希/13-gram/电路指纹去污染、端到端管线与校验报告 |
| [`test_source_adapters.py`](test_source_adapters.py) | **30** | `TestCatalogAlignmentAndEvalGuard` (2)、`TestIndividualSourceAdapters` (12)、`TestThreeBucketTierSplitEndToEnd` (1)、`TestVerifierP0P1AndCollectorRegressions` (15) | 采集源清单对齐与评测隔离防线、13 个数据源专用适配器、宽松开源/学术许可/评测隔离三桶拆分及采集器回归用例 |
| [`test_analyze_distribution.py`](test_analyze_distribution.py) | **20** | `TestMultimodalSingleSourceAndValidateFix` (4)、`TestExactMathAndConcentration` (3)、`TestContextBucketsAndWindowSimulation` (2)、`TestQasmFeaturesAndOodAlignment` (3)、`TestLanguageQualityAndAdapterUnpackers` (3)、`TestPipelineFunnelAndDecontamConservation` (1)、`TestTokenizerCalibrationAndGracefulFallback` (2)、`TestEndToEndWorkspaceCliAndRendering` (2) | 多模态单源统计、精确分位数/集中度数学、上下文窗口分桶、QASM 特征与 Train↔Eval 对齐、分词器校准与离线降级、仪表盘渲染 |
| [`test_v2_refiner.py`](test_v2_refiner.py) | **18** | `TestV2RefinerRules` (15)、`TestV2RefinerAndPackagerEndToEnd` (3) | 15 类深度清洗与隔离规则（运行耗时日志、旧版 0.x 发行注记、arXiv LaTeX 排版噪音、短配置桩、QASM `#` 注释转 `//`、超长 `>32K` 分桶等）及零记录丢失守恒（`Δ=0`）端到端测试 |
| [`test_aug_tracks_1_4.py`](test_aug_tracks_1_4.py) | **9** | `TestTransparentZstdIO` (1)、`TestFourTierEquivalenceOracle` (5)、`TestDualAntiLeakageGuard` (2)、`TestEndToEndTracks1To4Smoke` (1) | 透明 `.jsonl.zst` 原子读写、四层形式化电路等价验证器（稳定子表 / 精确酉矩阵 / QCEC+ZX / 局部窗口证明）、五层双防泄露防火墙及 4 类电路合成任务端到端冒烟 |
| [`test_aug_track5_6.py`](test_aug_track5_6.py) | **18** | `TestTrack5SandboxAndDenylist` (4)、`TestTrack5GeneratorsAndEndToEnd` (9)、`TestTrack6ProseGroundingAndPipeline` (5) | 代码沙箱安全禁令与 Python AST 门禁、跨模态知识/SDK 迁移/中性原子/术语桥/调度/结构推理/学术问答 7 类子任务生成、以及 LLM 文本改写消融实验的忠实度与反模板过滤门禁 |
| [`test_v2_packager_and_exporter.py`](test_v2_packager_and_exporter.py) | **5** | `TestV2PackagerCalibrationAndExporter` (5) | 精确 Qwen3 分词校准打包、跨阶段累计轮次护栏（`≤ 4.0×`）、白盒 CoT-SFT 防毒门禁（拦截方/圆括号黑盒 ZX、纯元数据摘要、高编辑距离与格式错位，拆分不动点，找回独立窗口与统一合并导出）与 RLVR 导出 |
| **合计** | **116** | 24 个测试类 | **端到端覆盖 `pipeline/` 全部核心模块** |
