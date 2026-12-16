# `scripts/` — 报告复现、Release 校验与 Paracloud HPC Slurm 脚本

本目录提供 5 个可执行脚本，分别覆盖本地零依赖报表/图表生成、GitHub Release `v2.2` 资产完整性校验解压，以及在 Paracloud GPU 集群（`para-4090-N16R4-sczc457`）上的全流程复现作业。

---

## 一、脚本一览

| 脚本文件 | 运行环境 | 功能职责 |
| :--- | :--- | :--- |
| [`generate_v2_2_reports.py`](generate_v2_2_reports.py) | 本地 / 任意 Python 3.10+（**纯标准库零外依赖**） | 从 [`manifests/`](../manifests/README.md) 权威 JSON 清单重新生成 4 张 CSV 表（[`manifests/tables/`](../manifests/tables/README.md)）与 4 张矢量 SVG 图（[`docs/figures/`](../docs/figures/)） |
| [`verify_release_assets.sh`](verify_release_assets.sh) | 本地 / HPC（`bash` + `tar` + `zstd` + `sha256sum`/`shasum`） | 校验 GitHub Release `v2.2` 的 3 个压缩包 SHA256；若指定目标目录，则自动解压并递归核验内部 37 个活跃分片（26 核心 + 7 导出 + 4 回放）的 SHA256 |
| [`run_v2_2_patch_slurm.sh`](run_v2_2_patch_slurm.sh) | Paracloud Slurm（`gpu:1`, `cpus=8`, `01:30:00`） | V2.2 全量端到端刷新作业：单元测试 → `v2_refiner`（守恒 `Δ=0`）→ `aug_track5_knowledge --include-tier2`（AST=0 + 实时沙箱）→ 精确 Qwen3 分词重算 → `v2_packager`（Muennighoff ≤4.0×）+ `v2_export_posttrain` → 全库/不可变分片/V1 校验与 `HOME_DELTA == 0 B` 门禁 |
| [`run_v2_scheme_b_finalize.sh`](run_v2_scheme_b_finalize.sh) | Paracloud Slurm（`gpu:1`, `cpus=8`, `00:20:00`） | 方案 B 通用回放池收尾作业：运行打包单测 → 对已落盘回放分片执行 `build_replay_pool --tokenize-existing` 精确 Qwen3 分词 → 刷新阶段清单 → 核验核心/导出/回放全部 SHA256 |
| [`run_v2_track6_slurm.sh`](run_v2_track6_slurm.sh) | Paracloud Slurm（`gpu:1`, `cpus=8`, `01:00:00`, `TERM@120`） | 隔离运行 Track 6 本地 `Qwen3-8B`（`/no_think`）散文消融生成器（支持 `--resume` 断点续跑，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），产出默认隔离不入主训 |

---

## 二、常用命令示例

### 1. 本地重新生成 4 张矢量 SVG 图与 4 张 CSV 汇总表

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/generate_v2_2_reports.py --repo-root .
```

### 2. 下载、校验并解压 GitHub Release `v2.2` 数据包

```bash
# 下载 Release v2.2 的 3 个数据分包与 RELEASE_SHA256SUMS.txt
gh release download v2.2 -D ./downloads

# 仅校验 3 个归档压缩包 SHA256
./scripts/verify_release_assets.sh ./downloads

# 校验、解压至 ./ai4s_corpus_v2，并复核内部 37 个分片的 SHA256
./scripts/verify_release_assets.sh ./downloads ./ai4s_corpus_v2
```

### 3. 在 Paracloud 集群提交 Slurm 作业

```bash
# 首次提交前确保日志目录位于 ~/run/yhj 下
mkdir -p ~/run/yhj/ai4s_corpus_v2/logs

sbatch scripts/run_v2_2_patch_slurm.sh
sbatch scripts/run_v2_scheme_b_finalize.sh
sbatch scripts/run_v2_track6_slurm.sh
```

---

## 三、Paracloud HPC 运维红线（全部 Slurm 脚本强制遵守）

1. **严禁使用 `#SBATCH --mem=...`**：`para-4090-N16R4-sczc457` 的 Slurm Lua 钩子会直接拒绝声明 `--mem` 的作业，所有脚本均按 GPU/CPU 配额自动分配内存。
2. **主目录 `~` 严格零写入（`0 B`）**：计算节点 `~` 配额极小，脚本统一加载 `${HOME}/run/yhj/ai4s_corpus/env.sh` 并将 `HF_HOME`、`XDG_CACHE_HOME`、`XDG_CONFIG_HOME`、`MPLCONFIGDIR`、`QISKIT_SETTINGS`、`TMPDIR` 全部重定向至 `${HOME}/run/yhj/...`，同时设置 `PYTHONDONTWRITEBYTECODE=1`、`PYTHONNOUSERSITE=1`、`HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。脚本起止均以 `df -B1 "${HOME}"` 监测增量，`run_v2_2_patch_slurm.sh` 在检测到 `HOME_DELTA != 0` 时直接以非零状态失败退出。
3. **不可变基线保护**：`run_v2_2_patch_slurm.sh` 在执行前对既有的 Tracks 1–4 与 Track 6 分片生成临时 SHA256 快照，结束后连同不可变 V1 语料校验清单一并复核，确保增量刷新绝不误改历史资产。
