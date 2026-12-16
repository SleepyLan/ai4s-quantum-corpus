# `tests/` — 115 项单元测试与端到端回归测试套件

本目录包含 **7 个测试模块、共 115 项测试用例**，覆盖从 V1 清洗、13 个领域适配器与分布统计，到 V2.2 守恒精修、4 层形式化验证器、Tracks 1–6 合成流水线、Muennighoff 重复率护栏以及 Stage 4/5 后训练导出的全部核心逻辑与历史回归缺陷。

全量测试仅依赖 **Python 3.10+ 标准库与 NumPy**（无需 GPU、网络或商业工具），可在任意开发机或 CI 环境中快速执行。

---

## 一、运行全量测试（官方门禁命令）

在仓库根目录执行以下命令，要求 **`115 / 115 OK`** 且 **`0` 条 `SyntaxWarning`**：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest discover -s tests -p "test_*.py" -v
```

> 使用 `PYTHONDONTWRITEBYTECODE=1` 可防止在仓库中产生 `__pycache__/` 或 `*.pyc` 残留文件；`-W error::SyntaxWarning` 将正则转义等潜在语法警告直接升级为错误门禁。

运行单个测试模块示例：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::SyntaxWarning -m unittest tests/test_v2_packager_and_exporter.py -v
```

---

## 二、7 个测试套件明细（合计 115 项）

| 测试文件 | 用例数 | 核心测试类 | 覆盖范围与回归验证点 |
| :--- | ---: | :--- | :--- |
| [`test_pipeline.py`](test_pipeline.py) | **16** | `TestSchemaAndCommon` (4)、`TestCleaners` (6)、`TestDedupAndDecontamination` (3)、`TestEndToEndPipelineAndValidation` (3) | Schema 校验、文本卫生与密钥脱敏、QASM 解析、精确/13-gram/QASM 指纹去污染、端到端管线与校验报告 |
| [`test_source_adapters.py`](test_source_adapters.py) | **30** | `TestCatalogAlignmentAndEvalGuard` (2)、`TestIndividualSourceAdapters` (12)、`TestThreeBucketTierSplitEndToEnd` (1)、`TestVerifierP0P1AndCollectorRegressions` (15) | Catalog 对齐与 F6 评测隔离防线、13 个专用数据源适配器、Tier-1/Tier-2/Eval 三桶拆分及 P0/P1 采集器回归用例 |
| [`test_analyze_distribution.py`](test_analyze_distribution.py) | **20** | `TestMultimodalSingleSourceAndValidateFix` (4)、`TestExactMathAndConcentration` (3)、`TestContextBucketsAndWindowSimulation` (2)、`TestQasmFeaturesAndOodAlignment` (3)、`TestLanguageQualityAndAdapterUnpackers` (3)、`TestPipelineFunnelAndDecontamConservation` (1)、`TestTokenizerCalibrationAndGracefulFallback` (2)、`TestEndToEndWorkspaceCliAndRendering` (2) | 多模态单源统计、精确分位数/集中度数学、上下文窗口分桶、QASM 特征与 OOD 对齐、分词器校准与离线降级、仪表盘渲染 |
| [`test_v2_refiner.py`](test_v2_refiner.py) | **18** | `TestV2RefinerRules` (15)、`TestV2RefinerAndPackagerEndToEnd` (3) | V2.2 深度清洗 15 类规则（ZAC 运行日志、Qiskit 0.x 发行注记、arXiv LaTeX 排版噪音、短配置桩、`#` 注释转 `//`、超长 >32K 隔离等）及 V1 → V2 守恒 `Δ=0` 端到端测试 |
| [`test_aug_tracks_1_4.py`](test_aug_tracks_1_4.py) | **9** | `TestTransparentZstdIO` (1)、`TestFourTierEquivalenceOracle` (5)、`TestDualAntiLeakageGuard` (2)、`TestEndToEndTracks1To4Smoke` (1) | 透明 `.jsonl.zst` 读写、`V-L1`–`V-L4` 四层等价验证器、双防泄露防火墙（canonical + relabel + 5-layer）及 Tracks 1–4 端到端冒烟 |
| [`test_aug_track5_6.py`](test_aug_track5_6.py) | **18** | `TestTrack5SandboxAndDenylist` (4)、`TestTrack5GeneratorsAndEndToEnd` (9)、`TestTrack6ProseGroundingAndPipeline` (5) | Track 5 沙箱执行安全禁令与 Python AST 门禁、`5A`–`5G` 七子轨生成与同簇中英桥、Track 6 忠实度门禁与反 Slop 过滤 |
| [`test_v2_packager_and_exporter.py`](test_v2_packager_and_exporter.py) | **4** | `TestV2PackagerCalibrationAndExporter` (4) | 精确 Qwen3 校准打包、Muennighoff `≤ 4.0×` 跨阶段累计轮次护栏、Stage 4 CoT-SFT 导出（保留不可约证书）与 Stage 5 RLVR 导出（剔除不可约不动点与 `V-Code` 筛选） |
| **合计** | **115** | 24 个测试类 | **端到端覆盖 `pipeline/` 全部 V1 与 V2.2 模块** |
