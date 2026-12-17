# `scripts/` — 报表复现、Release 校验与集群作业脚本

本目录提供 7 个可执行脚本，覆盖本地零依赖报表与 SVG 图表重建、GitHub Release `v2.3.1`（兼容 `v2.2`/`v2.3`）数据归档的 SHA256 完整性校验与解压，以及在 Slurm GPU 集群（`para-4090-N16R4-sczc457`）上的全流程复现作业。

---

## 一、脚本一览

| 脚本文件 | 运行环境 | 功能职责 |
| :--- | :--- | :--- |
| [`generate_v2_2_reports.py`](generate_v2_2_reports.py) | 本地 / 任意 Python 3.10+（**纯标准库零外依赖**） | 从 [`manifests/`](../manifests/README.md) 权威 JSON 清单重新生成 4 张 CSV 统计表（[`manifests/tables/`](../manifests/tables/README.md)）与 4 张矢量 SVG 图表（[`docs/figures/`](../docs/figures/)） |
| [`verify_release_assets.sh`](verify_release_assets.sh) | 本地 / 集群（`bash` + `tar` + `zstd` + `sha256sum`/`shasum`） | 校验 GitHub Release `v2.3.1`（兼容 `v2.2`/`v2.3`）的 3 个归档压缩包 SHA256；指定目标目录时自动解压并递归复核内部 41 个活跃分片（26 核心 + 11 后训练导出 + 4 通用回放）的 SHA256 |
| [`run_v2_3_1_harden_slurm.sh`](run_v2_3_1_harden_slurm.sh) | Slurm GPU 节点（`gpu:1`, `cpus=8`, `00:45:00`） | 全阶段防泄露与防作弊硬化作业（`v2.3.1`）：远程 `118/118` 单测 → 原子清除 7 条 `u2/u3` MQT-Bench DJ 泄漏电路（零改动 `v2.2` 硬链接、`Δ=0`）→ 精确 Qwen3 分词校准 → 导出 Stage 5 四档 `≤16q` 严格可约简电路 + `2,381/2,381` 实盘数值防作弊 V-Code 单测 → `v2_packager` 精确同步清单 → 子进程对抗验证与构建 Release `v2.3.1` 归档 |
| [`run_v2_3_whitebox_slurm.sh`](run_v2_3_whitebox_slurm.sh) | Slurm GPU 节点（`gpu:1`, `cpus=8`, `01:30:00`） | 白盒 CoT-SFT 全量升级作业（`v2.3`）：独立目录硬链接未改动底盘 → 远程 `116/116` 单测 → 全量重生成门级白盒电路合成集 → 精确 Qwen3 分词重算 → `v2_packager`（`≤4.0×`）+ `v2_export_posttrain`（统一纯净集 + 拆分不动点）→ `qco/v2_adapter.py` 跨库零毒验收 → 构建 Release `v2.3` 归档与主目录零写入门禁 |
| [`run_v2_2_patch_slurm.sh`](run_v2_2_patch_slurm.sh) | Slurm GPU 节点（`gpu:1`, `cpus=8`, `01:30:00`） | 端到端数据刷新作业：运行单元测试 → `v2_refiner` 深度守恒清洗（`Δ=0`）→ `aug_track5_knowledge --include-tier2` 跨模态/沙箱合成（AST=0 + 实时执行）→ 精确 Qwen3 分词重算 → `v2_packager` 阶段清单与重复率审计（`≤4.0×`）+ `v2_export_posttrain` 后训练导出 → 全量校验与主目录零写入门禁 |
| [`run_v2_scheme_b_finalize.sh`](run_v2_scheme_b_finalize.sh) | Slurm GPU 节点（`gpu:1`, `cpus=8`, `00:20:00`） | 通用防遗忘回放池收尾作业：运行打包单测 → 对已落盘的通用回放分片执行 `build_replay_pool --tokenize-existing` 精确 Qwen3 分词校准 → 刷新阶段清单 → 核验核心/导出/回放全部 SHA256 |
| [`run_v2_track6_slurm.sh`](run_v2_track6_slurm.sh) | Slurm GPU 节点（`gpu:1`, `cpus=8`, `01:00:00`, `TERM@120`） | 隔离运行基于本地 `Qwen3-8B`（关闭思维链）的 LLM 文本改写消融实验（支持 `--resume` 断点续跑，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），产出默认隔离不入主训 |

---

## 二、常用命令示例

### 1. 本地重新生成 4 张矢量 SVG 图与 4 张 CSV 汇总表

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```

### 2. 下载、校验并解压 GitHub Release `v2.3.1` 数据包

```bash
# 下载 Release v2.3.1 的 3 个数据归档包与 RELEASE_SHA256SUMS.txt
gh release download v2.3.1 -D ./downloads

# 仅校验 3 个归档压缩包的 SHA256
./scripts/verify_release_assets.sh ./downloads

# 校验、解压至 ./ai4s_corpus_v2_3，并复核内部 41 个活跃分片的 SHA256
./scripts/verify_release_assets.sh ./downloads ./ai4s_corpus_v2_3
```

### 3. 在 Slurm GPU 集群提交复现作业

```bash
# 首次提交前确保日志目录位于数据盘 ~/run/yhj 下
mkdir -p ~/run/yhj/ai4s_corpus_v2_3/logs

sbatch scripts/run_v2_3_whitebox_slurm.sh
sbatch scripts/run_v2_2_patch_slurm.sh
sbatch scripts/run_v2_scheme_b_finalize.sh
sbatch scripts/run_v2_track6_slurm.sh
```

---

## 三、集群运维约束（全部 Slurm 脚本强制遵守）

1. **禁止声明 `#SBATCH --mem=...`**：目标 Slurm 集群的 Lua 调度钩子会自动拒绝包含 `--mem` 的作业，所有脚本均按 GPU/CPU 配额自动获取内存。
2. **主目录 `~` 严格零写入（`0 B`）**：计算节点 `~` 配额极小，脚本统一将 `HF_HOME`、`XDG_CACHE_HOME`、`XDG_CONFIG_HOME`、`MPLCONFIGDIR`、`QISKIT_SETTINGS`、`TMPDIR` 全部重定向至高速数据盘 `${HOME}/run/yhj/...`，并启用 `PYTHONDONTWRITEBYTECODE=1`、`PYTHONNOUSERSITE=1`、`HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。脚本起止均以 `df -B1 "${HOME}"` 监测磁盘增量，若主目录产生写入则直接失败退出。
3. **不可变基线保护**：`run_v2_2_patch_slurm.sh` 在执行前对既有形式化电路合成与消融分片生成临时 SHA256 快照，结束后连同上游原始清洗快照一并复核，防止增量刷新意外破坏历史产出。
