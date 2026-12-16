"""Publication-grade static chart renderer (300 DPI PNG + vector SVG) for AI4S corpus analytics.

Strictly decoupled from corpus computation: reads only the canonical
``distribution_report.json`` dictionary and renders 7 high-information-density
figures into ``<output_dir>/charts/`` using ``matplotlib`` with native CJK font
auto-detection (macOS ``Hiragino Sans GB`` / ``STHeiti`` / ``Songti SC`` /
``Arial Unicode MS`` -> Linux CJK -> ``DejaVu Sans``) and the Okabe-Ito
colorblind-safe palette.

Gracefully degrades (emits a warning to ``sys.stderr`` and returns ``[]``) when
``matplotlib`` or its ``numpy`` runtime dependency is unavailable.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from pipeline.analytics.schema import (
    ALIGNMENT_DIMENSIONS,
    CONTEXT_WINDOW_LABELS,
    CONTEXT_WINDOW_TARGETS,
    FUNCTIONAL_CATEGORY_LABELS,
    FUNCTIONAL_CATEGORY_ORDER,
    GATE_FAMILY_ORDER,
    LENGTH_BUCKET_LABELS,
    QUBIT_BUCKET_LABELS,
    SEMANTIC_SLICE_LABELS,
    SEMANTIC_SLICE_ORDER,
    TWO_QUBIT_RATIO_BINS,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.font_manager as fm
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover - optional dependency or broken runtime
    matplotlib = None  # type: ignore[assignment]
    mcolors = None  # type: ignore[assignment]
    fm = None  # type: ignore[assignment]
    gridspec = None  # type: ignore[assignment]
    mpatches = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    mticker = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    HAS_MATPLOTLIB = False


# ---------------------------------------------------------------------------
# Colorblind-safe Okabe-Ito palette & semantic visual language
# ---------------------------------------------------------------------------
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "bluish_green": "#009E73",
    "sky_blue": "#56B4E9",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "yellow_ochre": "#B89300",
    "charcoal": "#1F2937",
    "slate": "#64748B",
    "light_gray": "#E5E7EB",
    "bg_panel": "#F8FAFC",
}

MODALITY_ORDER: Tuple[str, ...] = (
    "circuit_qasm",
    "doc_markdown",
    "code",
    "paper_latex",
    "structured_data",
    "notebook",
    "qa_benchmark",
)

MODALITY_COLORS: Dict[str, str] = {
    "circuit_qasm": "#0072B2",
    "doc_markdown": "#009E73",
    "code": "#E69F00",
    "paper_latex": "#CC79A7",
    "structured_data": "#56B4E9",
    "notebook": "#D55E00",
    "qa_benchmark": "#B89300",
}

MODALITY_LABELS: Dict[str, str] = {
    "circuit_qasm": "QASM 线路",
    "doc_markdown": "文档 Markdown",
    "code": "代码 Code",
    "paper_latex": "论文 LaTeX",
    "structured_data": "结构化数据",
    "notebook": "Notebook",
    "qa_benchmark": "QA / 评测",
}

GATE_FAMILY_LABELS: Dict[str, str] = {
    "NA_NATIVE": "中性原子原生 (NA)",
    "SC_NATIVE": "超导原生 (SC)",
    "CLIFFORD_T": "Clifford+T",
    "MULTI_QUBIT": "多比特门 (3Q+)",
    "CUSTOM_ORACLE": "自定义/Oracle",
}

ALIGNMENT_DIM_LABELS: Dict[str, str] = {
    "modality": "模态分布 (Modality)",
    "length_bin": "上下文长度桶 (Length)",
    "qasm_version": "QASM 版本 (2.0 vs 3.0)",
    "qubit_bin": "QASM 比特数桶 (Qubits)",
    "gate_family": "量子门族 (Gate Family)",
    "algorithm_family": "算法族 (Algorithm)",
    "domain": "学科域 (Domain)",
}

SEVERITY_COLORS: Dict[str, str] = {
    "critical": "#B91C1C",
    "high": "#D55E00",
    "medium": "#B89300",
    "low": "#0072B2",
    "info": "#64748B",
}

CJK_FONT_CANDIDATES: Tuple[str, ...] = (
    "Hiragino Sans GB",
    "Heiti SC",
    "STHeiti",
    "PingFang SC",
    "Songti SC",
    "Arial Unicode MS",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
)

CHART_STEMS: Tuple[str, ...] = (
    "01_source_concentration_lorenz",
    "02_context_window_length",
    "03_tier_stage_modality_heatmaps",
    "04_qasm_structural_profile",
    "05_pipeline_funnel_decontam",
    "06_language_quality_adapter",
    "07_train_eval_alignment_dashboard",
)


# ---------------------------------------------------------------------------
# Typography, formatting, and defensive extraction helpers
# ---------------------------------------------------------------------------
def detect_cjk_font_chain() -> List[str]:
    """Return an ordered list of installed sans-serif fonts with CJK priority."""
    if not HAS_MATPLOTLIB or fm is None:
        return ["DejaVu Sans"]
    installed = {f.name for f in fm.fontManager.ttflist}
    chain = [name for name in CJK_FONT_CANDIDATES if name in installed]
    if "DejaVu Sans" not in chain:
        chain.append("DejaVu Sans")
    return chain


def _configure_matplotlib_style() -> List[str]:
    """Apply publication-grade typography and CJK-safe rcParams."""
    chain = detect_cjk_font_chain()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": chain,
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelsize": 9.8,
            "axes.labelcolor": "#1E293B",
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
        }
    )
    return chain


def _short_label(text: Any, max_len: int = 26) -> str:
    s = str(text or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip("_- ") + "…"


def _fmt_tokens(val: Optional[float]) -> str:
    if val is None:
        return "-"
    v = float(val)
    av = abs(v)
    if av >= 1e9:
        return f"{v / 1e9:.2f}B"
    if av >= 1e6:
        return f"{v / 1e6:.2f}M"
    if av >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{int(round(v))}"


def _fmt_int(val: Optional[float]) -> str:
    if val is None:
        return "-"
    return f"{int(round(float(val))):,}"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _format_signal_metric(val: Any, unit: str) -> str:
    """Format mixing-signal metric values cleanly for publication display."""
    if val is None:
        return ""
    u = (unit or "").strip().lower()
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return f" [{val} {unit}]".replace(" ]", "]")
    if u in ("pct", "%"):
        s = f"{fv:.2f}%" if abs(fv) < 1.0 else f"{fv:.1f}%"
        return f" [{s}]"
    if u == "ratio":
        s = f"{fv:.1f}×" if abs(fv) >= 10.0 else f"{fv:.3f}×"
        return f" [{s}]"
    if u in ("jsd", "tvd", "gini", "hhi"):
        return f" [{fv:.3f} {u}]"
    if u:
        return f" [{fv:.3g} {unit.strip()}]"
    return f" [{fv:.3g}]"


def _style_axis(ax: Any, *, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, zorder=0)
        ax.set_axisbelow(True)


def _draw_empty_panel(ax: Any, title: str, message: str = "无可用数据 / No data available") -> None:
    ax.set_title(title, loc="left", color="#0F172A")
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=10.5,
        color="#64748B",
        transform=ax.transAxes,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _save_figure(fig: Any, charts_dir: Path, stem: str) -> List[Path]:
    """Save figure as both 300 DPI PNG and vector SVG, then close it."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    png_path = charts_dir / f"{stem}.png"
    svg_path = charts_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return [png_path, svg_path]


def _ordered_modalities(present: Iterable[str]) -> List[str]:
    present_set = set(present)
    ordered = [m for m in MODALITY_ORDER if m in present_set]
    extras = sorted(present_set - set(ordered))
    return ordered + extras


def _modality_color(mod: str, idx: int = 0) -> str:
    if mod in MODALITY_COLORS:
        return MODALITY_COLORS[mod]
    fallbacks = list(OKABE_ITO.values())
    return fallbacks[idx % len(fallbacks)]


def _extract_value(d: Dict[str, Any], keys: Sequence[str], default: Any = 0.0) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _draw_heatmap(
    ax: Any,
    matrix: Any,
    row_labels: List[str],
    col_labels: List[str],
    *,
    title: str,
    cmap: str = "YlGnBu",
    total_mass: Optional[float] = None,
    fmt_cell: Optional[Callable[[float], str]] = None,
    highlight_rows: Optional[Sequence[int]] = None,
) -> None:
    """Render an annotated scientific heatmap with auto-contrasted text."""
    if matrix.size == 0 or len(row_labels) == 0 or len(col_labels) == 0:
        _draw_empty_panel(ax, title)
        return

    vmax = float(np.max(matrix)) if np.max(matrix) > 0 else 1.0
    # Use slight power norm so small non-zero cells remain visually legible
    norm = mcolors.PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax)
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)

    ax.set_title(title, loc="left", color="#0F172A")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=8.4)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.4)

    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")

    denom = total_mass if (total_mass and total_mass > 0) else float(np.sum(matrix)) or 1.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = float(matrix[i, j])
            if fmt_cell is not None:
                txt = fmt_cell(val)
            else:
                if val <= 0:
                    txt = "-"
                else:
                    pct = 100.0 * val / denom
                    txt = f"{_fmt_tokens(val)}\n({pct:.1f}%)" if pct >= 0.05 else f"{_fmt_tokens(val)}"
            scaled = float(norm(val)) if val > 0 else 0.0
            color = "#FFFFFF" if scaled > 0.58 else "#0F172A"
            if val <= 0:
                color = "#94A3B8"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=color, fontweight="medium")

    if highlight_rows:
        for r_idx in highlight_rows:
            if 0 <= r_idx < matrix.shape[0]:
                rect = mpatches.Rectangle(
                    (-0.5, r_idx - 0.5),
                    matrix.shape[1],
                    1.0,
                    fill=False,
                    edgecolor="#D55E00",
                    linewidth=2.0,
                    zorder=5,
                )
                ax.add_patch(rect)

    cbar = plt.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    if fmt_cell is None:
        cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _pos: _fmt_tokens(x)))
    cbar.ax.tick_params(labelsize=7.8)
    cbar.outline.set_edgecolor("#CBD5E1")


# ---------------------------------------------------------------------------
# Chart 01: Source Concentration & Lorenz Curve
# ---------------------------------------------------------------------------
def _render_01_source_concentration_lorenz(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    train = report.get("train") or {}
    by_source: Dict[str, Dict[str, Any]] = train.get("by_source") or {}
    conc = report.get("concentration_and_chunking") or {}
    src_conc = conc.get("train_source_concentration") or {}
    doc_conc = conc.get("train_doc_concentration") or {}
    exact_conc = conc.get("train_source_concentration_exact") or {}

    fig = plt.figure(figsize=(16.0, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.48, 1.0], wspace=0.26)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_lor = fig.add_subplot(gs[0, 1])

    # Panel A: Top-20 Train Sources Token Share vs Doc Share
    if not by_source:
        _draw_empty_panel(ax_bar, "A. 训练集 Top-20 数据源 Token 占比 vs 文档占比")
    else:
        sorted_items = sorted(
            by_source.items(),
            key=lambda kv: _safe_float(kv[1].get("est_tokens")),
            reverse=True,
        )[:20]
        # Reverse so top-1 sits at top of horizontal bar chart
        sorted_items = list(reversed(sorted_items))

        labels: List[str] = []
        tok_shares: List[float] = []
        doc_shares: List[float] = []
        exact_shares: List[Optional[float]] = []
        for sid, info in sorted_items:
            tier = str(info.get("tier_bucket") or "")
            tag = " [T2]" if "tier2" in tier.lower() else ""
            labels.append(f"{_short_label(sid, 24)}{tag}")
            tok_shares.append(_safe_float(info.get("token_share_pct")))
            doc_shares.append(_safe_float(info.get("doc_share_pct")))
            ex = info.get("exact_token_share_pct")
            exact_shares.append(_safe_float(ex) if ex is not None else None)

        y = np.arange(len(labels))
        h = 0.37
        ax_bar.barh(
            y + h / 2,
            tok_shares,
            height=h,
            color=OKABE_ITO["blue"],
            alpha=0.92,
            label="估算 Token 占比 (%)",
            zorder=3,
        )
        ax_bar.barh(
            y - h / 2,
            doc_shares,
            height=h,
            color=OKABE_ITO["orange"],
            alpha=0.88,
            label="文档数占比 (%)",
            zorder=3,
        )

        has_exact = any(v is not None for v in exact_shares)
        if has_exact:
            ex_vals = [v if v is not None else 0.0 for v in exact_shares]
            exact_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact BPE"
            ax_bar.scatter(
                ex_vals,
                y + h / 2,
                marker="D",
                s=22,
                color=OKABE_ITO["vermillion"],
                edgecolor="#FFFFFF",
                linewidth=0.5,
                zorder=5,
                label=f"{exact_name} 真实 Token 占比 (%)",
            )

        valid_exact = [v for v in exact_shares if v is not None]
        max_x = max(
            max(tok_shares, default=1.0),
            max(doc_shares, default=1.0),
            max(valid_exact, default=0.0),
            1.0,
        )
        ax_bar.set_xlim(0, max_x * 1.32)
        for idx_i, (ts, ds, ex_s) in enumerate(zip(tok_shares, doc_shares, exact_shares)):
            x_pos = max(ts, ds, ex_s if ex_s is not None else 0.0) + max_x * 0.018
            ax_bar.text(
                x_pos,
                idx_i,
                f"Tok {ts:.1f}% | Doc {ds:.1f}%",
                va="center",
                ha="left",
                fontsize=7.6,
                color="#334155",
            )

        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels(labels, fontsize=8.3)
        ax_bar.set_xlabel("占训练集总量的百分比 (%)")
        ax_bar.set_title(
            "A. 训练集 Top-20 源: Token 质量占比 vs 文档数占比 ([T2]=Tier-2 科研层)",
            loc="left",
            color="#0F172A",
        )
        _style_axis(ax_bar, grid_axis="x")
        ax_bar.legend(loc="lower right", framealpha=0.94)

    # Panel B: Lorenz Concentration Curves (Source-level & Doc-level)
    src_lorenz = src_conc.get("lorenz_curve") or []
    doc_lorenz = doc_conc.get("lorenz_curve") or []
    exact_lorenz = exact_conc.get("lorenz_curve") or []
    if not src_lorenz and not doc_lorenz:
        _draw_empty_panel(ax_lor, "B. Lorenz 集中度曲线 (Gini & N_eff)")
    else:
        ax_lor.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="完全均匀基线 (y = x)")
        if src_lorenz:
            sx = [_safe_float(p.get("pop_share")) for p in src_lorenz]
            sy = [_safe_float(p.get("val_share")) for p in src_lorenz]
            ax_lor.plot(
                sx,
                sy,
                color=OKABE_ITO["blue"],
                linewidth=2.3,
                marker="o",
                markersize=3.2,
                label=f"源级 Token (Gini={_safe_float(src_conc.get('gini')):.3f})",
            )
            ax_lor.fill_between(sx, sy, sx, color=OKABE_ITO["blue"], alpha=0.08)

        if exact_lorenz:
            ex_x = [_safe_float(p.get("pop_share")) for p in exact_lorenz]
            ex_y = [_safe_float(p.get("val_share")) for p in exact_lorenz]
            tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
            ax_lor.plot(
                ex_x,
                ex_y,
                color=OKABE_ITO["bluish_green"],
                linestyle=":",
                linewidth=2.0,
                label=f"源级 {tok_name} (Gini={_safe_float(exact_conc.get('gini')):.3f})",
            )

        if doc_lorenz:
            dx = [_safe_float(p.get("pop_share")) for p in doc_lorenz]
            dy = [_safe_float(p.get("val_share")) for p in doc_lorenz]
            ax_lor.plot(
                dx,
                dy,
                color=OKABE_ITO["vermillion"],
                linewidth=2.2,
                linestyle="-.",
                label=f"文档级 Token (Gini={_safe_float(doc_conc.get('gini')):.3f})",
            )

        ax_lor.set_xlim(0.0, 1.0)
        ax_lor.set_ylim(0.0, 1.0)
        ax_lor.set_xlabel("累计实体占比 (按 Token 从小到大排序)")
        ax_lor.set_ylabel("累计 Token 质量占比")
        ax_lor.set_title("B. 训练集 Lorenz 集中度曲线与有效源数", loc="left", color="#0F172A")
        _style_axis(ax_lor, grid_axis="both")

        # Key diagnostic KPI card inside plot
        n_src = int(src_conc.get("n_items") or len(by_source))
        neff = _safe_float(src_conc.get("n_eff"))
        hhi = _safe_float(src_conc.get("hhi"))
        top1 = _safe_float(src_conc.get("top1_token_share_pct"))
        top3 = _safe_float(src_conc.get("top3_token_share_pct"))
        top3_doc = _safe_float(src_conc.get("top3_doc_share_pct"))
        top5 = _safe_float(src_conc.get("top5_token_share_pct"))
        top10 = _safe_float(src_conc.get("top10_token_share_pct"))
        summary_box = (
            f"源级 Gini = {_safe_float(src_conc.get('gini')):.3f}  |  HHI = {hhi:.4f}\n"
            f"有效源数 $N_{{\\mathrm{{eff}}}}$ = {neff:.1f} / {n_src}\n"
            f"Top-1 / Top-3 源 Token = {top1:.1f}% / {top3:.1f}%\n"
            f"Top-3 源仅占文档数 = {top3_doc:.2f}%\n"
            f"Top-5 / Top-10 源 Token = {top5:.1f}% / {top10:.1f}%"
        )
        ax_lor.text(
            0.04,
            0.95,
            summary_box,
            transform=ax_lor.transAxes,
            va="top",
            ha="left",
            fontsize=8.4,
            color="#0F172A",
            bbox={
                "boxstyle": "round,pad=0.55",
                "facecolor": "#F8FAFC",
                "edgecolor": "#94A3B8",
                "alpha": 0.96,
            },
        )
        ax_lor.legend(loc="lower right", framealpha=0.94)

    overall = report.get("overall") or {}
    subtitle = (
        f"Train: {_fmt_int(overall.get('train_records'))} docs / "
        f"{_fmt_tokens(overall.get('train_est_tokens'))} est tokens"
    )
    if overall.get("train_exact_tokens"):
        tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
        subtitle += f" ({_fmt_tokens(overall.get('train_exact_tokens'))} {tok_name} exact)"
    fig.suptitle(
        f"AI4S 语料库源级集中度与长尾诊断  |  {subtitle}",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    return _save_figure(fig, charts_dir, "01_source_concentration_lorenz")


# ---------------------------------------------------------------------------
# Chart 02: Context-Window Length Buckets & Truncation/Chunking Simulation
# ---------------------------------------------------------------------------
def _extract_modality_trunc_retention(mod_entry: Dict[str, Any]) -> float:
    if not isinstance(mod_entry, dict):
        return 0.0
    if isinstance(mod_entry.get("truncate"), dict):
        return _safe_float(mod_entry["truncate"].get("token_retention_pct"))
    return _safe_float(
        _extract_value(
            mod_entry,
            ("truncate_token_retention_pct", "token_retention_pct", "retained_token_pct"),
            0.0,
        )
    )


def _render_02_context_window_length(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    train = report.get("train") or {}
    lb = train.get("length_buckets") or {}
    exact_lb = train.get("exact_length_buckets") or {}
    sim_root = (report.get("concentration_and_chunking") or {}).get("context_window_simulation") or {}
    sim_est = sim_root.get("train_est") or {}
    sim_exact = sim_root.get("train_exact") or {}

    bins = list((report.get("meta") or {}).get("length_bucket_labels") or LENGTH_BUCKET_LABELS)

    # Collect present modalities across length buckets
    present_mods: set[str] = set()
    for b in bins:
        for m in ((lb.get(b) or {}).get("by_modality") or {}).keys():
            present_mods.add(str(m))
    mods = _ordered_modalities(present_mods)

    fig = plt.figure(figsize=(16.2, 9.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.24)
    ax_doc = fig.add_subplot(gs[0, 0])
    ax_tok = fig.add_subplot(gs[0, 1])
    ax_sim = fig.add_subplot(gs[1, 0])
    ax_mod = fig.add_subplot(gs[1, 1])

    x = np.arange(len(bins))
    total_train_docs = max(1.0, _safe_float((train.get("summary") or {}).get("record_count")))
    total_train_toks = max(1.0, _safe_float((train.get("summary") or {}).get("est_tokens")))

    # Panel A: Doc share (%) by context bucket stacked by modality
    if not lb:
        _draw_empty_panel(ax_doc, "A. 上下文长度分桶: 文档数占比 (%)")
    else:
        bottom = np.zeros(len(bins))
        if mods:
            for idx_m, mod in enumerate(mods):
                vals = np.array(
                    [
                        100.0
                        * _safe_float((((lb.get(b) or {}).get("by_modality") or {}).get(mod) or {}).get("record_count"))
                        / total_train_docs
                        for b in bins
                    ]
                )
                ax_doc.bar(
                    x,
                    vals,
                    bottom=bottom,
                    width=0.66,
                    color=_modality_color(mod, idx_m),
                    label=MODALITY_LABELS.get(mod, mod),
                    zorder=3,
                )
                bottom += vals
        else:
            totals = np.array([_safe_float((lb.get(b) or {}).get("doc_share_pct")) for b in bins])
            ax_doc.bar(x, totals, width=0.66, color=OKABE_ITO["blue"], zorder=3)
            bottom = totals

        max_y = max(float(np.max(bottom)), 1.0)
        ax_doc.set_ylim(0, max_y * 1.18)
        for xi, tot in zip(x, bottom):
            if tot >= 0.05:
                ax_doc.text(xi, tot + max_y * 0.018, f"{tot:.1f}%", ha="center", va="bottom", fontsize=7.6)

        ax_doc.set_xticks(x)
        ax_doc.set_xticklabels(bins, rotation=24, ha="right")
        ax_doc.set_ylabel("文档数占比 (%)")
        ax_doc.set_title("A. 9 档上下文长度分桶: 文档数占比 (按模态堆叠)", loc="left", color="#0F172A")
        _style_axis(ax_doc, grid_axis="y")

    # Panel B: Token mass share (%) by context bucket stacked by modality (+ exact overlay)
    if not lb:
        _draw_empty_panel(ax_tok, "B. 上下文长度分桶: Token 质量占比 (%)")
    else:
        bottom = np.zeros(len(bins))
        if mods:
            for idx_m, mod in enumerate(mods):
                vals = np.array(
                    [
                        100.0
                        * _safe_float((((lb.get(b) or {}).get("by_modality") or {}).get(mod) or {}).get("est_tokens"))
                        / total_train_toks
                        for b in bins
                    ]
                )
                ax_tok.bar(
                    x,
                    vals,
                    bottom=bottom,
                    width=0.66,
                    color=_modality_color(mod, idx_m),
                    label=MODALITY_LABELS.get(mod, mod),
                    zorder=3,
                )
                bottom += vals
        else:
            totals = np.array([_safe_float((lb.get(b) or {}).get("token_share_pct")) for b in bins])
            ax_tok.bar(x, totals, width=0.66, color=OKABE_ITO["blue"], zorder=3)
            bottom = totals

        ex_overlay = None
        if isinstance(exact_lb, dict) and exact_lb:
            ex_overlay = np.array([_safe_float((exact_lb.get(b) or {}).get("token_share_pct")) for b in bins])
            tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
            ax_tok.plot(
                x,
                ex_overlay,
                color="#0F172A",
                linestyle="--",
                marker="D",
                markersize=4.5,
                linewidth=1.6,
                zorder=5,
                label=f"{tok_name} 真实 Token 占比",
            )

        peak_y = max(
            float(np.max(bottom)),
            float(np.max(ex_overlay)) if ex_overlay is not None else 0.0,
            1.0,
        )
        ax_tok.set_ylim(0, peak_y * 1.28)
        n_bins = len(x)
        for idx_b, (xi, tot) in enumerate(zip(x, bottom)):
            ex_v = float(ex_overlay[idx_b]) if ex_overlay is not None else None
            top_v = max(float(tot), ex_v if ex_v is not None else 0.0)
            if top_v < 0.05:
                continue
            # Avoid steep diagonal segments cutting across bar labels
            steep_climb_right = (
                ex_overlay is not None
                and idx_b + 1 < n_bins
                and float(ex_overlay[idx_b + 1]) - float(ex_overlay[idx_b]) > peak_y * 0.35
            )
            lbl_x = float(xi) - (0.14 if steep_climb_right else 0.0)
            lbl_ha = "right" if steep_climb_right else "center"
            if ex_v is not None and abs(ex_v - float(tot)) >= 4.0:
                lbl_txt = f"{tot:.1f}%\n({ex_v:.1f}%)"
            else:
                lbl_txt = f"{tot:.1f}%"
            ax_tok.text(
                lbl_x,
                top_v + peak_y * 0.025,
                lbl_txt,
                ha=lbl_ha,
                va="bottom",
                fontsize=7.2,
                color="#1E293B",
                zorder=7,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
            )

        ax_tok.set_xticks(x)
        ax_tok.set_xticklabels(bins, rotation=24, ha="right")
        ax_tok.set_ylabel("Token 质量占比 (%)")
        ax_tok.set_title("B. 9 档上下文长度分桶: Token 质量占比 (揭示超长尾占比)", loc="left", color="#0F172A")
        _style_axis(ax_tok, grid_axis="y")
        ax_tok.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.92)

    # Panel C: Context Window Retention Simulation (4K / 8K / 32K / 128K)
    win_keys = [str(w) for w in ((report.get("meta") or {}).get("context_window_targets") or CONTEXT_WINDOW_TARGETS)]
    present_wins = [wk for wk in win_keys if wk in sim_est]
    if not present_wins:
        _draw_empty_panel(ax_sim, "C. 4K / 8K / 32K / 128K 窗口留存率模拟")
    else:
        xw = np.arange(len(present_wins))
        w_labels = [
            str((sim_est[wk] or {}).get("window_label") or CONTEXT_WINDOW_LABELS.get(int(wk), wk))
            for wk in present_wins
        ]
        drop_tok = [_safe_float(((sim_est[wk] or {}).get("drop_overlong") or {}).get("token_retention_pct")) for wk in present_wins]
        trunc_tok = [_safe_float(((sim_est[wk] or {}).get("truncate") or {}).get("token_retention_pct")) for wk in present_wins]
        overlong_doc = [_safe_float((sim_est[wk] or {}).get("overlong_doc_pct")) for wk in present_wins]

        bw = 0.28
        b1 = ax_sim.bar(xw - bw / 2, drop_tok, width=bw, color=OKABE_ITO["vermillion"], alpha=0.9, label="丢弃超长文档 (Drop) Token 留存%", zorder=3)
        b2 = ax_sim.bar(xw + bw / 2, trunc_tok, width=bw, color=OKABE_ITO["blue"], alpha=0.9, label="截断至窗口 (Truncate) Token 留存%", zorder=3)

        if isinstance(sim_exact, dict) and all(wk in sim_exact for wk in present_wins):
            ex_trunc = [
                _safe_float(((sim_exact[wk] or {}).get("truncate") or {}).get("token_retention_pct"))
                for wk in present_wins
            ]
            tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
            ax_sim.plot(
                xw + bw / 2,
                ex_trunc,
                color="#0F172A",
                marker="D",
                markersize=5,
                linestyle="--",
                linewidth=1.5,
                zorder=5,
                label=f"{tok_name} 真实截断留存%",
            )

        for bar in list(b1) + list(b2):
            v = bar.get_height()
            ax_sim.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.4,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

        # Annotate overlong doc % along bottom labels
        xtick_labels = [f"{wl}\n(超长文档 {od:.1f}%)" for wl, od in zip(w_labels, overlong_doc)]
        ax_sim.set_xticks(xw)
        ax_sim.set_xticklabels(xtick_labels, fontsize=8.4)
        ax_sim.set_ylim(0, 120)
        ax_sim.set_ylabel("Token 留存率 (%)")
        ax_sim.set_title("C. 不同训练上下文窗口下的 Token 留存率 (Drop vs Truncate)", loc="left", color="#0F172A")
        _style_axis(ax_sim, grid_axis="y")
        ax_sim.legend(loc="upper left", framealpha=0.94, fontsize=7.9)

    # Panel D: Modality Truncation Retention at 8K vs 32K
    s8 = (sim_est.get("8192") or {}).get("by_modality") or {}
    s32 = (sim_est.get("32768") or {}).get("by_modality") or {}
    mod_keys = _ordered_modalities(set(s8.keys()) | set(s32.keys()))
    if not mod_keys:
        _draw_empty_panel(ax_mod, "D. 分模态 8K vs 32K 截断留存率对比")
    else:
        ym = np.arange(len(mod_keys))
        r8 = [_extract_modality_trunc_retention(s8.get(m, {})) for m in mod_keys]
        r32 = [_extract_modality_trunc_retention(s32.get(m, {})) for m in mod_keys]
        h = 0.35
        ax_mod.barh(ym - h / 2, r8, height=h, color=OKABE_ITO["orange"], label="8K 窗口截断留存%", zorder=3)
        ax_mod.barh(ym + h / 2, r32, height=h, color=OKABE_ITO["bluish_green"], label="32K 窗口截断留存%", zorder=3)
        for yi, (v8, v32) in enumerate(zip(r8, r32)):
            ax_mod.text(v8 + 1.2, yi - h / 2, f"{v8:.1f}%", va="center", ha="left", fontsize=7.6)
            ax_mod.text(v32 + 1.2, yi + h / 2, f"{v32:.1f}%", va="center", ha="left", fontsize=7.6)
        ax_mod.set_yticks(ym)
        ax_mod.set_yticklabels([MODALITY_LABELS.get(m, m) for m in mod_keys], fontsize=8.6)
        ax_mod.set_xlim(0, 114)
        ax_mod.set_xlabel("截断后 Token 留存率 (%)")
        ax_mod.set_title("D. 各模态在 8K / 32K 上下文窗口的截断留存率", loc="left", color="#0F172A")
        _style_axis(ax_mod, grid_axis="x")
        ax_mod.legend(loc="lower right", framealpha=0.94)

    fig.suptitle(
        "上下文窗口长度分布与截断/切分留存模拟 (Context-Window Distribution & Chunking Simulation)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    return _save_figure(fig, charts_dir, "02_context_window_length")


# ---------------------------------------------------------------------------
# Chart 03: Tier × Stage × Modality & F1-F6 / Semantic Slice Heatmaps
# ---------------------------------------------------------------------------
def _render_03_tier_stage_modality_heatmaps(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    cross = report.get("cross_tabs") or {}
    tsm_rows = cross.get("tier_x_stage_x_modality") or []
    fcm_rows = cross.get("functional_category_x_modality") or []
    sst_rows = cross.get("semantic_slice_x_tier") or []

    fig = plt.figure(figsize=(17.8, 10.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 0.92], hspace=0.40, wspace=0.52)
    ax_tsm = fig.add_subplot(gs[0, 0])
    ax_fcm = fig.add_subplot(gs[0, 1])
    ax_sem = fig.add_subplot(gs[1, :])

    # Panel A: Tier × Stage × Modality Heatmap
    if not tsm_rows:
        _draw_empty_panel(ax_tsm, "A. Tier × Stage × Modality Token 分布热力图")
    else:
        pair_totals: Dict[Tuple[str, str], float] = {}
        mods_set: set[str] = set()
        cell_map: Dict[Tuple[Tuple[str, str], str], float] = {}
        for row in tsm_rows:
            tier = str(_extract_value(row, ("tier_bucket", "tier"), "unknown"))
            stage = str(_extract_value(row, ("stage_tag", "stage"), "unknown"))
            mod = str(row.get("modality") or "unknown")
            toks = _safe_float(row.get("est_tokens"))
            pair = (tier, stage)
            pair_totals[pair] = pair_totals.get(pair, 0.0) + toks
            mods_set.add(mod)
            cell_map[(pair, mod)] = cell_map.get((pair, mod), 0.0) + toks

        ordered_pairs = sorted(pair_totals.keys(), key=lambda p: (p[0], -pair_totals[p]))
        col_mods = _ordered_modalities(mods_set)
        mat = np.zeros((len(ordered_pairs), len(col_mods)), dtype=float)
        row_labels: List[str] = []
        highlight_rows: List[int] = []
        stage3_qasm_share: Optional[float] = None
        for r_i, pair in enumerate(ordered_pairs):
            tier_short = (
                pair[0]
                .replace("train_tier1_permissive", "T1")
                .replace("train_tier2_research", "T2")
                .replace("eval_isolated", "Eval")
            )
            stage_short = pair[1].replace("stage_", "S").replace("_high_quality_upsample", "_upsample")
            row_labels.append(f"{tier_short} | {_short_label(stage_short, 20)}")
            if "stage_3" in pair[1].lower():
                highlight_rows.append(r_i)
                rtot = pair_totals[pair]
                q_tok = cell_map.get((pair, "circuit_qasm"), 0.0)
                if rtot > 0:
                    stage3_qasm_share = 100.0 * q_tok / rtot
            for c_i, mod in enumerate(col_mods):
                mat[r_i, c_i] = cell_map.get((pair, mod), 0.0)

        col_labels = [MODALITY_LABELS.get(m, m) for m in col_mods]
        title_a = "A. Tier × Stage × Modality Token 质量热力图"
        if stage3_qasm_share is not None:
            title_a += f" (橙框 Stage-3 QASM={stage3_qasm_share:.1f}%)"
        _draw_heatmap(
            ax_tsm,
            mat,
            row_labels,
            col_labels,
            title=title_a,
            cmap="YlGnBu",
            highlight_rows=highlight_rows,
        )

    # Panel B: Functional Category (F1-F6) × Modality Heatmap
    if not fcm_rows:
        _draw_empty_panel(ax_fcm, "B. 功能分类 (F1-F6) × Modality Token 热力图")
    else:
        fc_present: set[str] = set()
        mods_set_b: set[str] = set()
        cell_b: Dict[Tuple[str, str], float] = {}
        fc_totals: Dict[str, float] = {}
        for row in fcm_rows:
            fc = str(_extract_value(row, ("functional_category", "category"), "UNCLASSIFIED"))
            mod = str(row.get("modality") or "unknown")
            toks = _safe_float(row.get("est_tokens"))
            fc_present.add(fc)
            mods_set_b.add(mod)
            cell_b[(fc, mod)] = cell_b.get((fc, mod), 0.0) + toks
            fc_totals[fc] = fc_totals.get(fc, 0.0) + toks

        ordered_fcs = [f for f in FUNCTIONAL_CATEGORY_ORDER if f in fc_present]
        ordered_fcs += sorted(fc_present - set(ordered_fcs))
        col_mods_b = _ordered_modalities(mods_set_b)
        mat_b = np.zeros((len(ordered_fcs), len(col_mods_b)), dtype=float)
        row_labels_b: List[str] = []
        highlight_f3: List[int] = []
        f3_qasm_share: Optional[float] = None
        for r_i, fc in enumerate(ordered_fcs):
            row_labels_b.append(_short_label(FUNCTIONAL_CATEGORY_LABELS.get(fc, fc), 22))
            if fc == "F3":
                highlight_f3.append(r_i)
                if fc_totals.get(fc, 0.0) > 0:
                    f3_qasm_share = 100.0 * cell_b.get((fc, "circuit_qasm"), 0.0) / fc_totals[fc]
            for c_i, mod in enumerate(col_mods_b):
                mat_b[r_i, c_i] = cell_b.get((fc, mod), 0.0)

        title_b = "B. 功能分类 (F1-F6) × Modality Token 热力图"
        if f3_qasm_share is not None:
            title_b += f" (橙框 F3 QASM={f3_qasm_share:.1f}%)"
        _draw_heatmap(
            ax_fcm,
            mat_b,
            row_labels_b,
            [MODALITY_LABELS.get(m, m) for m in col_mods_b],
            title=title_b,
            cmap="PuBuGn",
            highlight_rows=highlight_f3,
        )

    # Panel C: Semantic Slices × Tier (decomposing F3 bundled QASM vs true NA SDK/Pulse)
    tier_order = ("train_tier1_permissive", "train_tier2_research", "eval_isolated")
    tier_labels = {
        "train_tier1_permissive": "Train Tier-1 (Permissive)",
        "train_tier2_research": "Train Tier-2 (Research)",
        "eval_isolated": "Eval Isolated",
    }
    tier_colors = {
        "train_tier1_permissive": OKABE_ITO["blue"],
        "train_tier2_research": OKABE_ITO["orange"],
        "eval_isolated": OKABE_ITO["reddish_purple"],
    }

    slice_tier_map: Dict[Tuple[str, str], float] = {}
    slices_present: set[str] = set()
    if sst_rows:
        for row in sst_rows:
            sl = str(_extract_value(row, ("semantic_slice", "slice"), "unknown"))
            tb = str(_extract_value(row, ("tier_bucket", "tier"), "unknown"))
            toks = _safe_float(row.get("est_tokens"))
            slices_present.add(sl)
            slice_tier_map[(sl, tb)] = slice_tier_map.get((sl, tb), 0.0) + toks
    else:
        for split_key, default_tb in (("train", "train_tier1_permissive"), ("eval_isolated", "eval_isolated")):
            by_sl = (report.get(split_key) or {}).get("by_semantic_slice") or {}
            for sl, info in by_sl.items():
                slices_present.add(sl)
                slice_tier_map[(sl, default_tb)] = slice_tier_map.get((sl, default_tb), 0.0) + _safe_float(
                    info.get("est_tokens")
                )

    if not slices_present:
        _draw_empty_panel(ax_sem, "C. 真实语义切片 (Semantic Slices) 分层 Token 质量分布")
    else:
        ordered_slices = [s for s in SEMANTIC_SLICE_ORDER if s in slices_present]
        ordered_slices += sorted(slices_present - set(ordered_slices))
        ordered_slices = list(reversed(ordered_slices))

        ys = np.arange(len(ordered_slices))
        left = np.zeros(len(ordered_slices))
        extra_tiers = sorted({tb for _, tb in slice_tier_map.keys()} - set(tier_order))
        all_tiers = [t for t in tier_order if any((sl, t) in slice_tier_map for sl in ordered_slices)] + extra_tiers

        for idx_t, tb in enumerate(all_tiers):
            vals = np.array([slice_tier_map.get((sl, tb), 0.0) / 1e6 for sl in ordered_slices])
            ax_sem.barh(
                ys,
                vals,
                left=left,
                height=0.62,
                color=tier_colors.get(tb, OKABE_ITO["slate"]),
                label=tier_labels.get(tb, tb),
                zorder=3,
            )
            left += vals

        total_m = float(np.sum(left)) or 1.0
        max_m = max(float(np.max(left)), 0.01)
        ax_sem.set_xlim(0, max_m * 1.24)
        for yi, (sl, m_val) in enumerate(zip(ordered_slices, left)):
            pct = 100.0 * m_val / total_m
            ax_sem.text(
                m_val + max_m * 0.012,
                yi,
                f"{_fmt_tokens(m_val * 1e6)} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if sl in ("na_bundled_circuits", "na_compiler_sdk_ir", "na_pulse_analog") else "normal",
                color="#B91C1C" if sl == "na_bundled_circuits" else "#1E293B",
            )

        ax_sem.set_yticks(ys)
        ax_sem.set_yticklabels([SEMANTIC_SLICE_LABELS.get(s, s) for s in ordered_slices], fontsize=8.8)
        ax_sem.set_xlabel("估算 Token 总量 (Millions, M)")
        ax_sem.set_title(
            "C. 7 维真实语义切片 (剥离 F3/Stage-3 仓库附带通用 QASM 后的真实中性原子 SDK/IR/Pulse 占比)",
            loc="left",
            color="#0F172A",
        )
        _style_axis(ax_sem, grid_axis="x")
        ax_sem.legend(loc="lower right", ncol=3, framealpha=0.94)

    fig.suptitle(
        "分层阶段、功能分类与真实语义切片交叉分析 (Tier × Stage × Modality & Semantic Slices)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    return _save_figure(fig, charts_dir, "03_tier_stage_modality_heatmaps")


# ---------------------------------------------------------------------------
# Chart 04: QASM Structural Profile & Train vs Eval Gate/Dialect Contrast
# ---------------------------------------------------------------------------
def _bucket_pct_map(raw: Dict[str, Any], ordered_keys: Sequence[str]) -> Tuple[List[str], List[float]]:
    if not raw:
        return list(ordered_keys), [0.0] * len(ordered_keys)
    counts: List[float] = []
    for k in ordered_keys:
        v = raw.get(k)
        if isinstance(v, dict):
            counts.append(_safe_float(_extract_value(v, ("gate_count", "record_count", "circuit_count", "count", "gates"), 0.0)))
        else:
            counts.append(_safe_float(v))
    tot = sum(counts)
    pcts = [(100.0 * c / tot) if tot > 0 else 0.0 for c in counts]
    return list(ordered_keys), pcts


def _render_04_qasm_structural_profile(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    qasm = report.get("qasm_deep_dive") or {}
    q_train = qasm.get("train") or {}
    q_eval = qasm.get("eval_isolated") or {}
    contrasts = qasm.get("key_contrasts") or {}
    gate_cmp = qasm.get("gate_inventory_comparison") or []

    fig = plt.figure(figsize=(16.2, 9.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.25)
    ax_q = fig.add_subplot(gs[0, 0])
    ax_2q = fig.add_subplot(gs[0, 1])
    ax_fam = fig.add_subplot(gs[1, 0])
    ax_gate = fig.add_subplot(gs[1, 1])

    # Panel A: Qubit Buckets (Train vs Eval)
    q_bins = list((report.get("meta") or {}).get("qubit_bucket_labels") or QUBIT_BUCKET_LABELS)
    tr_cnt = int(q_train.get("circuit_count") or 0)
    ev_cnt = int(q_eval.get("circuit_count") or 0)
    if tr_cnt == 0 and ev_cnt == 0:
        _draw_empty_panel(ax_q, "A. QASM 量子比特数分布 (Train vs Eval)")
    else:
        _, tr_q_pct = _bucket_pct_map(q_train.get("qubit_buckets") or {}, q_bins)
        _, ev_q_pct = _bucket_pct_map(q_eval.get("qubit_buckets") or {}, q_bins)
        xq = np.arange(len(q_bins))
        w = 0.36
        ax_q.bar(xq - w / 2, tr_q_pct, width=w, color=OKABE_ITO["blue"], label=f"Train ({tr_cnt:,} 条)", zorder=3)
        ax_q.bar(xq + w / 2, ev_q_pct, width=w, color=OKABE_ITO["vermillion"], label=f"Eval ({ev_cnt:,} 条)", zorder=3)
        ymax = max(max(tr_q_pct, default=1.0), max(ev_q_pct, default=1.0), 1.0)
        ax_q.set_ylim(0, ymax * 1.24)
        for xi, (tv, ev) in enumerate(zip(tr_q_pct, ev_q_pct)):
            close_pair = tv >= 0.5 and ev >= 0.5 and abs(tv - ev) < max(4.5, ymax * 0.07)
            if tv >= 0.5:
                ax_q.text(
                    xi - (0.04 if close_pair else w / 2),
                    tv + ymax * 0.016,
                    f"{tv:.1f}%",
                    ha="right" if close_pair else "center",
                    va="bottom",
                    fontsize=7.0,
                )
            if ev >= 0.5:
                ax_q.text(
                    xi + (0.04 if close_pair else w / 2),
                    ev + ymax * 0.016,
                    f"{ev:.1f}%",
                    ha="left" if close_pair else "center",
                    va="bottom",
                    fontsize=7.0,
                )
        ax_q.set_xticks(xq)
        ax_q.set_xticklabels(q_bins)
        ax_q.set_xlabel("量子比特数分桶 (num_qubits)")
        ax_q.set_ylabel("线路数占比 (%)")
        ax_q.set_title("A. QASM 比特数分布: Train vs Eval", loc="left", color="#0F172A")
        _style_axis(ax_q, grid_axis="y")
        ax_q.legend(loc="upper right", framealpha=0.94)
        tr_idle = _safe_float(q_train.get("idle_qubit_rate_pct"))
        tr_meas = _safe_float(q_train.get("measurement_rate_pct"))
        ax_q.text(
            0.03,
            0.94,
            f"Train 空闲比特率: {tr_idle:.1f}% | 含测量率: {tr_meas:.1f}%",
            transform=ax_q.transAxes,
            va="top",
            ha="left",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )

    # Panel B: 2Q Gate Ratio Histogram (Train vs Eval)
    r_bins = [label for label, _, _ in TWO_QUBIT_RATIO_BINS]
    tr_r_hist = q_train.get("two_qubit_ratio_hist") or {}
    ev_r_hist = q_eval.get("two_qubit_ratio_hist") or {}
    if not tr_r_hist and not ev_r_hist:
        _draw_empty_panel(ax_2q, "B. 双比特门比例 (2Q Gate Ratio) 分布")
    else:
        _, tr_r_pct = _bucket_pct_map(tr_r_hist, r_bins)
        _, ev_r_pct = _bucket_pct_map(ev_r_hist, r_bins)
        xr = np.arange(len(r_bins))
        w = 0.38
        ax_2q.bar(xr - w / 2, tr_r_pct, width=w, color=OKABE_ITO["blue"], alpha=0.88, label="Train", zorder=3)
        ax_2q.bar(xr + w / 2, ev_r_pct, width=w, color=OKABE_ITO["vermillion"], alpha=0.88, label="Eval", zorder=3)
        ymax_2q = max(max(tr_r_pct, default=1.0), max(ev_r_pct, default=1.0), 1.0)
        ax_2q.set_ylim(0, ymax_2q * 1.24)
        ax_2q.set_xticks(xr)
        ax_2q.set_xticklabels(r_bins, rotation=28, ha="right", fontsize=7.9)
        ax_2q.set_xlabel("双比特门占总门数比例 (two_qubit_gate_ratio)")
        ax_2q.set_ylabel("线路数占比 (%)")
        ax_2q.set_title("B. 双比特门比例分布 (Train vs Eval)", loc="left", color="#0F172A")
        _style_axis(ax_2q, grid_axis="y")
        tr_p50 = _safe_float((q_train.get("two_qubit_ratio_stats") or {}).get("p50"))
        ev_p50 = _safe_float((q_eval.get("two_qubit_ratio_stats") or {}).get("p50"))
        ax_2q.text(
            0.98,
            0.95,
            f"中位数 p50: Train = {tr_p50:.2f} | Eval = {ev_p50:.2f}",
            transform=ax_2q.transAxes,
            va="top",
            ha="right",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )
        ax_2q.legend(loc="upper right", bbox_to_anchor=(0.99, 0.83), framealpha=0.94)

    # Panel C: Gate Families + OpenQASM 2.0 vs 3.0 Dialect Split
    fams = list((report.get("meta") or {}).get("gate_family_order") or GATE_FAMILY_ORDER)
    tr_gf = q_train.get("gate_families") or {}
    ev_gf = q_eval.get("gate_families") or {}
    if not tr_gf and not ev_gf:
        _draw_empty_panel(ax_fam, "C. 量子门族分布 & OpenQASM 2.0 vs 3.0 占比")
    else:
        _, tr_gf_pct = _bucket_pct_map(tr_gf, fams)
        _, ev_gf_pct = _bucket_pct_map(ev_gf, fams)
        yf = np.arange(len(fams))
        h = 0.36
        ax_fam.barh(yf + h / 2, tr_gf_pct, height=h, color=OKABE_ITO["blue"], label="Train 门数占比%", zorder=3)
        ax_fam.barh(yf - h / 2, ev_gf_pct, height=h, color=OKABE_ITO["vermillion"], label="Eval 门数占比%", zorder=3)
        xmax = max(max(tr_gf_pct, default=1.0), max(ev_gf_pct, default=1.0), 1.0)
        ax_fam.set_xlim(0, xmax * 1.24)
        for yi, (tv, ev) in enumerate(zip(tr_gf_pct, ev_gf_pct)):
            ax_fam.text(tv + xmax * 0.015, yi + h / 2, f"{tv:.1f}%", va="center", fontsize=7.6)
            ax_fam.text(ev + xmax * 0.015, yi - h / 2, f"{ev:.1f}%", va="center", fontsize=7.6)
        ax_fam.set_yticks(yf)
        ax_fam.set_yticklabels([GATE_FAMILY_LABELS.get(f, f) for f in fams], fontsize=8.4)
        ax_fam.set_xlabel("占总量子门次数的百分比 (%)")
        ax_fam.set_title("C. 5 大量子门族分布与 OpenQASM 方言错位", loc="left", color="#0F172A")
        _style_axis(ax_fam, grid_axis="x")
        ax_fam.legend(loc="upper right", framealpha=0.94)

        tr_q2 = _safe_float(contrasts.get("train_qasm2_pct"))
        ev_q3 = _safe_float(contrasts.get("eval_qasm3_pct"))
        if tr_q2 > 0 or ev_q3 > 0:
            ax_fam.text(
                0.98,
                0.73,
                f"方言错位: Train QASM 2.0 = {tr_q2:.1f}%\nEval QASM 3.0 = {ev_q3:.1f}%",
                transform=ax_fam.transAxes,
                va="top",
                ha="right",
                fontsize=8.1,
                fontweight="bold",
                color="#9A3412",
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFF7ED", "edgecolor": "#D55E00"},
            )

    # Panel D: Top Gates & 2Q Native Gate Contrast (cx vs cz gap)
    if not gate_cmp and not (q_train.get("top_gates") or q_eval.get("top_gates")):
        _draw_empty_panel(ax_gate, "D. 关键量子门 Train vs Eval 占比对照 (cx vs cz)")
    else:
        rows_for_plot: List[Tuple[str, float, float]] = []
        if gate_cmp:
            # Ensure cx and cz appear if present, plus top gates by max share
            parsed = []
            for row in gate_cmp:
                g = str(_extract_value(row, ("gate", "gate_name"), ""))
                tr_p = _safe_float(_extract_value(row, ("train_share_pct", "train_pct"), 0.0))
                ev_p = _safe_float(_extract_value(row, ("eval_share_pct", "eval_pct"), 0.0))
                if g:
                    parsed.append((g, tr_p, ev_p))
            parsed.sort(key=lambda t: max(t[1], t[2]), reverse=True)
            chosen = parsed[:12]
            chosen_names = {t[0] for t in chosen}
            for must in ("cz", "cx", "ccx"):
                if must not in chosen_names:
                    for item in parsed:
                        if item[0] == must:
                            chosen.append(item)
                            break
            rows_for_plot = chosen[:13]
        else:
            tr_tg = q_train.get("top_gates") or {}
            ev_tg = q_eval.get("top_gates") or {}
            tr_tot = max(1.0, _safe_float(q_train.get("total_gates"), sum(tr_tg.values()) or 1.0))
            ev_tot = max(1.0, _safe_float(q_eval.get("total_gates"), sum(ev_tg.values()) or 1.0))
            all_g = set(tr_tg.keys()) | set(ev_tg.keys())
            parsed = [(g, 100.0 * _safe_float(tr_tg.get(g)) / tr_tot, 100.0 * _safe_float(ev_tg.get(g)) / ev_tot) for g in all_g]
            parsed.sort(key=lambda t: max(t[1], t[2]), reverse=True)
            rows_for_plot = parsed[:12]

        rows_for_plot = list(reversed(rows_for_plot))
        yg = np.arange(len(rows_for_plot))
        h = 0.36
        g_names = [t[0] for t in rows_for_plot]
        g_tr = [t[1] for t in rows_for_plot]
        g_ev = [t[2] for t in rows_for_plot]

        ax_gate.barh(yg + h / 2, g_tr, height=h, color=OKABE_ITO["blue"], label="Train 全门占比%", zorder=3)
        ax_gate.barh(yg - h / 2, g_ev, height=h, color=OKABE_ITO["vermillion"], label="Eval 全门占比%", zorder=3)
        xmax = max(max(g_tr, default=1.0), max(g_ev, default=1.0), 1.0)
        ax_gate.set_xlim(0, xmax * 1.38)
        for yi, (gname, tv, ev) in enumerate(rows_for_plot):
            fw = "bold" if gname in ("cx", "cz") else "normal"
            col = "#B91C1C" if gname == "cz" else "#334155"
            ax_gate.text(max(tv, ev) + xmax * 0.015, yi, f"T:{tv:.2f}% / E:{ev:.2f}%", va="center", fontsize=7.4, fontweight=fw, color=col)

        ax_gate.set_yticks(yg)
        ax_gate.set_yticklabels(g_names, fontsize=8.5)
        ax_gate.set_xlabel("占全门次数百分比 (%)")
        ax_gate.set_title("D. Top 量子门 Train vs Eval 对照 (重点关注 cx vs cz)", loc="left", color="#0F172A")
        _style_axis(ax_gate, grid_axis="x")
        ax_gate.legend(loc="lower right", framealpha=0.94)

        cz_ratio = _safe_float(
            _extract_value(
                contrasts,
                ("cz_2q_share_ratio_eval_vs_train", "cz_all_gate_share_ratio_eval_vs_train"),
                0.0,
            )
        )
        tr_cx_2q = _safe_float(contrasts.get("train_cx_share_of_2q_pct"))
        tr_cz_2q = _safe_float(contrasts.get("train_cz_share_of_2q_pct"))
        ev_cz_2q = _safe_float(contrasts.get("eval_cz_share_of_2q_pct"))
        if cz_ratio > 0 or tr_cx_2q > 0:
            callout = (
                f"2Q 门结构落差:\n"
                f"Train cx = {tr_cx_2q:.1f}% | cz = {tr_cz_2q:.2f}%\n"
                f"Eval cz = {ev_cz_2q:.2f}% ({cz_ratio:.1f}× 落差!)"
            )
            ax_gate.text(
                0.98,
                0.23,
                callout,
                transform=ax_gate.transAxes,
                va="bottom",
                ha="right",
                fontsize=8.0,
                fontweight="bold",
                color="#991B1B",
                bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FEF2F2", "edgecolor": "#DC2626"},
            )

    fig.suptitle(
        "OpenQASM 量子线路结构剖析与 Train vs Eval 门集/方言错位 (QASM Structural Profile)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    return _save_figure(fig, charts_dir, "04_qasm_structural_profile")


# ---------------------------------------------------------------------------
# Chart 05: Pipeline Survival Funnel & Decontamination Matrix
# ---------------------------------------------------------------------------
def _render_05_pipeline_funnel_decontam(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    funnel = report.get("funnel") or {}
    by_source = funnel.get("by_source") or []
    decontam = funnel.get("decontamination_matrix") or {}
    overall_tr = funnel.get("overall_train") or {}

    fig = plt.figure(figsize=(16.2, 8.8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.2, 0.9], wspace=0.28, hspace=0.38)
    ax_fun = fig.add_subplot(gs[:, 0])
    ax_mat = fig.add_subplot(gs[0, 1])
    ax_type = fig.add_subplot(gs[1, 1])

    # Panel A: Per-source Clean -> Exact -> Near -> Decontam -> Final stacked survival bar
    if not by_source:
        _draw_empty_panel(ax_fun, "A. 数据清洗 → 去重 → 去污染留存漏斗", "未提供 manifests 漏斗报告")
    else:
        # Prioritize train sources with non-trivial drops + highest cleaned volume (top 22)
        enriched = []
        for row in by_source:
            cleaned = _safe_float(row.get("cleaned_records"))
            final_r = _safe_float(row.get("final_records"))
            if cleaned <= 0 and final_r <= 0:
                continue
            denom = max(1.0, cleaned)
            drop_frac = max(0.0, 1.0 - final_r / denom)
            enriched.append((drop_frac > 0.001, cleaned, row))
        # Sort so sources with drops and largest volume are highlighted cleanly (up to 22)
        enriched.sort(key=lambda t: (t[0], t[1]), reverse=True)
        selected = [t[2] for t in enriched[:22]]
        # Sort display by retention ascending (lowest retention at top for immediate attention)
        selected.sort(key=lambda r: _safe_float(r.get("clean_to_final_retention_pct"), 100.0), reverse=True)

        ys = np.arange(len(selected))
        labels: List[str] = []
        p_final, p_exact, p_near, p_contam = [], [], [], []
        annotations: List[str] = []

        for row in selected:
            sid = str(row.get("source_id") or "unknown")
            cleaned = max(1.0, _safe_float(row.get("cleaned_records"), _safe_float(row.get("final_records"))))
            fin = _safe_float(row.get("final_records"))
            ex_rm = _safe_float(row.get("exact_dedup_removed"))
            nr_rm = _safe_float(row.get("near_dedup_removed"))
            ct_rm = _safe_float(row.get("contaminated_removed"))
            tot = max(cleaned, fin + ex_rm + nr_rm + ct_rm, 1.0)
            labels.append(_short_label(sid, 24))
            p_final.append(100.0 * fin / tot)
            p_exact.append(100.0 * ex_rm / tot)
            p_near.append(100.0 * nr_rm / tot)
            p_contam.append(100.0 * ct_rm / tot)
            ret = _safe_float(row.get("clean_to_final_retention_pct"), 100.0 * fin / cleaned)
            annotations.append(f"{int(round(fin)):,}/{int(round(cleaned)):,} ({ret:.1f}%)")

        a_fin = np.array(p_final)
        a_ex = np.array(p_exact)
        a_nr = np.array(p_near)
        a_ct = np.array(p_contam)

        ax_fun.barh(ys, a_fin, height=0.68, color=OKABE_ITO["bluish_green"], label="最终保留 (Final)", zorder=3)
        ax_fun.barh(ys, a_ex, left=a_fin, height=0.68, color=OKABE_ITO["sky_blue"], label="精确去重移除 (Exact)", zorder=3)
        ax_fun.barh(ys, a_nr, left=a_fin + a_ex, height=0.68, color=OKABE_ITO["orange"], label="近重去重移除 (Near)", zorder=3)
        ax_fun.barh(ys, a_ct, left=a_fin + a_ex + a_nr, height=0.68, color=OKABE_ITO["vermillion"], label="评测去污染移除 (Contam)", zorder=3)

        ax_fun.set_xlim(0, 134)
        for yi, ann in enumerate(annotations):
            ax_fun.text(101.5, yi, ann, va="center", ha="left", fontsize=7.6, color="#334155")

        ax_fun.set_yticks(ys)
        ax_fun.set_yticklabels(labels, fontsize=8.2)
        ax_fun.set_xlabel("占清洗后记录数的比例 (%)")
        ax_fun.set_title("A. 各数据源清洗 → 去重 → 去污染留存分解 (低留存优先展示)", loc="left", color="#0F172A")
        _style_axis(ax_fun, grid_axis="x")
        ax_fun.legend(
            loc="upper center",
            bbox_to_anchor=(0.48, -0.09),
            ncol=2,
            fontsize=8.0,
            framealpha=0.95,
        )

    # Panel B: Decontamination Matrix Heatmap (Train Source × Eval Source)
    cells = decontam.get("cells") or []
    if not cells:
        _draw_empty_panel(ax_mat, "B. 去污染命中矩阵 (Train × Eval)", "无去污染命中记录或缺少清单")
    else:
        tr_totals: Dict[str, int] = {}
        ev_totals: Dict[str, int] = {}
        cell_counts: Dict[Tuple[str, str], int] = {}
        for c in cells:
            ts = str(_extract_value(c, ("train_source", "train_source_id", "source_id"), "unknown"))
            es = str(_extract_value(c, ("eval_source", "eval_source_id"), "unknown"))
            cnt = int(_safe_float(_extract_value(c, ("match_count", "count", "matches", "record_count"), 0)))
            if cnt <= 0:
                continue
            tr_totals[ts] = tr_totals.get(ts, 0) + cnt
            ev_totals[es] = ev_totals.get(es, 0) + cnt
            cell_counts[(ts, es)] = cell_counts.get((ts, es), 0) + cnt

        top_tr = [k for k, _ in sorted(tr_totals.items(), key=lambda kv: kv[1], reverse=True)[:10]]
        top_ev = [k for k, _ in sorted(ev_totals.items(), key=lambda kv: kv[1], reverse=True)]
        if not top_tr or not top_ev:
            _draw_empty_panel(ax_mat, "B. 去污染命中矩阵 (Train × Eval)")
        else:
            mat = np.zeros((len(top_tr), len(top_ev)), dtype=float)
            for ri, ts in enumerate(top_tr):
                for ci, es in enumerate(top_ev):
                    mat[ri, ci] = float(cell_counts.get((ts, es), 0))
            _draw_heatmap(
                ax_mat,
                mat,
                [_short_label(s, 20) for s in top_tr],
                [_short_label(s, 16) for s in top_ev],
                title="B. 去污染来源矩阵 (Top-10 Train × Eval 命中数)",
                cmap="OrRd",
                fmt_cell=lambda v: f"{int(round(v))}" if v > 0 else "-",
            )

    # Panel C: Match Type Breakdown (Substantive vs Numeric Matrix Heuristics)
    by_mtype = decontam.get("by_match_type") or {}
    if not by_mtype:
        _draw_empty_panel(ax_type, "C. 去污染命中类型与实质性泄漏拆分")
    else:
        items = sorted(by_mtype.items(), key=lambda kv: _safe_float(kv[1]), reverse=True)
        items = list(reversed(items[:8]))
        yt = np.arange(len(items))
        m_labels = [_short_label(k, 24) for k, _ in items]
        m_vals = [_safe_float(v) for _, v in items]
        colors = [
            OKABE_ITO["orange"] if "ngram" in k.lower() else OKABE_ITO["vermillion"]
            for k, _ in items
        ]
        ax_type.barh(yt, m_vals, height=0.6, color=colors, zorder=3)
        xmax = max(m_vals, default=1.0) or 1.0
        ax_type.set_xlim(0, xmax * 1.24)
        for yi, v in enumerate(m_vals):
            ax_type.text(v + xmax * 0.02, yi, f"{int(round(v)):,}", va="center", fontsize=8.0)
        ax_type.set_yticks(yt)
        ax_type.set_yticklabels(m_labels, fontsize=8.2)
        ax_type.set_xlabel("命中记录数")
        ax_type.set_title("C. 去污染命中类型分布", loc="left", color="#0F172A")
        _style_axis(ax_type, grid_axis="x")

        sub_m = int(_safe_float(decontam.get("substantive_matches")))
        num_m = int(_safe_float(decontam.get("numeric_matrix_heuristic_matches")))
        if sub_m > 0 or num_m > 0:
            ax_type.text(
                0.98,
                0.08,
                f"实质命中: {sub_m:,}\n数值矩阵启发命中: {num_m:,}",
                transform=ax_type.transAxes,
                va="bottom",
                ha="right",
                fontsize=7.9,
                bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FFFBEB", "edgecolor": "#E69F00"},
            )

    ov_str = ""
    if overall_tr:
        c_tr = int(_safe_float(overall_tr.get("cleaned_records")))
        f_tr = int(_safe_float(overall_tr.get("final_records")))
        ret_tr = _safe_float(_extract_value(overall_tr, ("overall_retention_pct", "clean_to_final_retention_pct"), 0.0))
        ov_str = f"  |  Train 总漏斗: {c_tr:,} → {f_tr:,} ({ret_tr:.1f}% 留存)"
    fig.suptitle(
        f"数据管线留存漏斗与评测去污染诊断 (Pipeline Funnel & Decontamination){ov_str}",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    return _save_figure(fig, charts_dir, "05_pipeline_funnel_decontam")


# ---------------------------------------------------------------------------
# Chart 06: Language, Real CJK Density, Code Hygiene & Adapter Breakdowns
# ---------------------------------------------------------------------------
def _extract_token_or_count_dict(raw: Any) -> List[Tuple[str, float, Optional[float]]]:
    """Normalize dict/list breakdowns into [(label, primary_val, secondary_count)]."""
    out: List[Tuple[str, float, Optional[float]]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                tok = _safe_float(_extract_value(v, ("est_tokens", "tokens", "count", "record_count", "papers"), 0.0))
                cnt = _safe_float(_extract_value(v, ("record_count", "count", "papers"), 0.0))
                out.append((str(k), tok, cnt))
            else:
                out.append((str(k), _safe_float(v), None))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                lbl = str(_extract_value(item, ("key", "name", "license", "record_type", "benchmark", "source_id"), "unknown"))
                tok = _safe_float(_extract_value(item, ("est_tokens", "tokens", "record_count", "count", "cjk_char_ratio"), 0.0))
                cnt = _safe_float(_extract_value(item, ("record_count", "count"), 0.0))
                out.append((lbl, tok, cnt))
    return out


def _render_06_language_quality_adapter(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    ql = report.get("quality_and_language") or {}
    lang_tr = (ql.get("language") or {}).get("train") or {}
    code_tr = (ql.get("code_profile") or {}).get("train") or {}
    adapters = report.get("adapter_breakdowns") or {}

    fig = plt.figure(figsize=(16.4, 9.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.28)
    ax_cjk = fig.add_subplot(gs[0, 0])
    ax_code = fig.add_subplot(gs[0, 1])
    ax_neura = fig.add_subplot(gs[1, 0])
    ax_adp = fig.add_subplot(gs[1, 1])

    # Panel A: True CJK character density by source
    by_src_cjk = lang_tr.get("by_source_cjk") or []
    cjk_rows: List[Tuple[str, float, int]] = []
    if isinstance(by_src_cjk, list):
        for row in by_src_cjk:
            if isinstance(row, dict):
                sid = str(row.get("source_id") or "unknown")
                ratio = _safe_float(row.get("cjk_char_ratio")) * 100.0
                docs_gt5 = int(_safe_float(row.get("docs_with_cjk_gt5pct") or row.get("cjk_docs_gt5pct")))
                if ratio > 0 or docs_gt5 > 0:
                    cjk_rows.append((sid, ratio, docs_gt5))
    elif isinstance(by_src_cjk, dict):
        for sid, info in by_src_cjk.items():
            if isinstance(info, dict):
                ratio = _safe_float(info.get("cjk_char_ratio")) * 100.0
                docs_gt5 = int(_safe_float(info.get("docs_with_cjk_gt5pct") or info.get("cjk_docs_gt5pct")))
            else:
                ratio = _safe_float(info) * 100.0
                docs_gt5 = 0
            if ratio > 0 or docs_gt5 > 0:
                cjk_rows.append((str(sid), ratio, docs_gt5))

    if not cjk_rows:
        # Fallback to train.by_source cjk_char_ratio
        for sid, info in ((report.get("train") or {}).get("by_source") or {}).items():
            ratio = _safe_float(info.get("cjk_char_ratio")) * 100.0
            docs_gt5 = int(_safe_float(info.get("cjk_docs_gt5pct")))
            if ratio > 0 or docs_gt5 > 0:
                cjk_rows.append((sid, ratio, docs_gt5))

    if not cjk_rows:
        _draw_empty_panel(ax_cjk, "A. 真实中文 (CJK) 字符密度 Top 数据源", "未检测到含 CJK 字符的数据源")
    else:
        cjk_rows.sort(key=lambda t: t[1], reverse=True)
        top_cjk = list(reversed(cjk_rows[:12]))
        yc = np.arange(len(top_cjk))
        vals = [t[1] for t in top_cjk]
        ax_cjk.barh(yc, vals, height=0.62, color=OKABE_ITO["vermillion"], alpha=0.88, zorder=3)
        xmax = max(vals, default=1.0) or 1.0
        ax_cjk.set_xlim(0, xmax * 1.32)
        for yi, (_, pct, d5) in enumerate(top_cjk):
            extra = f" ({d5:,} docs>5%)" if d5 > 0 else ""
            ax_cjk.text(pct + xmax * 0.02, yi, f"{pct:.2f}%{extra}", va="center", fontsize=7.6)
        ax_cjk.set_yticks(yc)
        ax_cjk.set_yticklabels([_short_label(t[0], 22) for t in top_cjk], fontsize=8.2)
        ax_cjk.set_xlabel("真实 CJK 字符占该源总字符数比例 (%)")
        ax_cjk.set_title("A. 各源真实 CJK 字符密度 (揭示隐藏中文语料)", loc="left", color="#0F172A")
        _style_axis(ax_cjk, grid_axis="x")

        decl_zh = _safe_float(lang_tr.get("declared_zh_token_share_pct"))
        real_zh = _safe_float(lang_tr.get("token_share_cjk_gt5pct_pct"))
        docs_cjk = int(_safe_float(lang_tr.get("docs_with_cjk_gt5pct")))
        ax_cjk.text(
            0.98,
            0.06,
            f"声明 zh* 标签 Token: {decl_zh:.2f}%\n真实 CJK>5% 文档: {docs_cjk:,} ({real_zh:.2f}% Tok)",
            transform=ax_cjk.transAxes,
            va="bottom",
            ha="right",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FEF2F2", "edgecolor": "#D55E00"},
        )

    # Panel B: Programming Language Distribution + Prod vs Test Code Split
    by_prog = _extract_token_or_count_dict(lang_tr.get("by_prog_lang") or {})
    by_prog = [t for t in by_prog if t[0] not in ("none", "", "unknown") and t[1] > 0]
    if not by_prog:
        _draw_empty_panel(ax_code, "B. 编程语言分布与生产/测试代码占比")
    else:
        by_prog.sort(key=lambda t: t[1], reverse=True)
        top_prog = list(reversed(by_prog[:10]))
        yp = np.arange(len(top_prog))
        p_vals_m = [t[1] / 1e6 for t in top_prog]
        ax_code.barh(yp, p_vals_m, height=0.62, color=OKABE_ITO["blue"], alpha=0.9, zorder=3)
        xmax = max(p_vals_m, default=0.01) or 0.01
        ax_code.set_xlim(0, xmax * 1.28)
        for yi, (_, tok, _) in enumerate(top_prog):
            ax_code.text(tok / 1e6 + xmax * 0.02, yi, _fmt_tokens(tok), va="center", fontsize=7.9)
        ax_code.set_yticks(yp)
        ax_code.set_yticklabels([t[0] for t in top_prog], fontsize=8.5)
        ax_code.set_xlabel("估算 Token 总量 (Millions, M)")
        ax_code.set_title("B. 训练集编程语言分布 (Top-10) & 生产/测试代码占比", loc="left", color="#0F172A")
        _style_axis(ax_code, grid_axis="x")

        prod_tok = _safe_float(code_tr.get("production_tokens"))
        test_tok = _safe_float(code_tr.get("test_tokens"))
        test_pct = _safe_float(code_tr.get("test_token_share_pct"))
        if prod_tok > 0 or test_tok > 0:
            ax_code.text(
                0.98,
                0.08,
                f"Code 模态内部切分:\n生产代码: {_fmt_tokens(prod_tok)} ({100.0 - test_pct:.1f}%)\n测试代码: {_fmt_tokens(test_tok)} ({test_pct:.1f}%)",
                transform=ax_code.transAxes,
                va="bottom",
                ha="right",
                fontsize=8.0,
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F0F9FF", "edgecolor": "#0072B2"},
            )

    # Panel C: neura_parse post-dedup record_type / category breakdown
    neura = adapters.get("neura_parse") or {}
    neura_rt = _extract_token_or_count_dict(
        neura.get("by_record_type") or neura.get("by_category") or {}
    )
    if not neura_rt:
        _draw_empty_panel(ax_neura, "C. Neura Parse 去重后 record_type 分布", "未包含 neura_parse 专项统计")
    else:
        neura_rt.sort(key=lambda t: t[1], reverse=True)
        top_n = list(reversed(neura_rt[:10]))
        yn = np.arange(len(top_n))
        tot_n = sum(t[1] for t in neura_rt) or 1.0
        n_vals = [100.0 * t[1] / tot_n for t in top_n]
        ax_neura.barh(yn, n_vals, height=0.62, color=OKABE_ITO["bluish_green"], alpha=0.9, zorder=3)
        xmax = max(n_vals, default=1.0) or 1.0
        ax_neura.set_xlim(0, xmax * 1.32)
        for yi, (_, tok, cnt) in enumerate(top_n):
            pct = 100.0 * tok / tot_n
            cnt_s = f" | {int(round(cnt)):,} docs" if cnt is not None and cnt > 0 else ""
            ax_neura.text(pct + xmax * 0.02, yi, f"{pct:.1f}%{cnt_s}", va="center", fontsize=7.6)
        ax_neura.set_yticks(yn)
        ax_neura.set_yticklabels([_short_label(t[0], 22) for t in top_n], fontsize=8.3)
        ax_neura.set_xlabel("占 Neura Parse 比例 (%)")
        ax_neura.set_title("C. Neura Parse 去重后内容类型 (record_type) 结构", loc="left", color="#0F172A")
        _style_axis(ax_neura, grid_axis="x")

    # Panel D: arXiv per-paper License Split (exposing commercial CC-BY-4.0) + Eval Anti-forgetting
    arxiv = adapters.get("arxiv") or {}
    arxiv_lic = _extract_token_or_count_dict(
        arxiv.get("by_license_records") or arxiv.get("by_license") or arxiv.get("by_paper_license") or {}
    )
    anti = adapters.get("general_antiforgetting_eval_suite") or {}
    anti_sub = _extract_token_or_count_dict(
        anti.get("by_sub_benchmark") or anti.get("by_benchmark") or anti.get("sub_benchmarks") or {}
    )
    if not arxiv_lic and not anti_sub:
        _draw_empty_panel(ax_adp, "D. arXiv 许可细分 & 通用防遗忘子基准分布")
    else:
        # Combine cleanly into labeled horizontal bars (with group prefix)
        combined: List[Tuple[str, float, str, str]] = []
        tot_arx = sum(t[1] for t in arxiv_lic) or 1.0
        for lbl, tok, cnt in sorted(arxiv_lic, key=lambda t: t[1], reverse=True)[:5]:
            c_txt = f"{int(round(cnt)):,} recs" if cnt else ""
            combined.append(
                (f"[arXiv] {_short_label(lbl, 18)}", 100.0 * tok / tot_arx, OKABE_ITO["reddish_purple"], f"{_fmt_tokens(tok)} ({100.0 * tok / tot_arx:.1f}%) {c_txt}")
            )
        tot_anti = sum(t[1] for t in anti_sub) or 1.0
        for lbl, tok, cnt in sorted(anti_sub, key=lambda t: t[1], reverse=True)[:5]:
            c_txt = f"{int(round(cnt)):,} recs" if cnt else ""
            combined.append(
                (f"[Eval] {_short_label(lbl, 18)}", 100.0 * tok / tot_anti, OKABE_ITO["sky_blue"], f"{_fmt_tokens(tok)} ({100.0 * tok / tot_anti:.1f}%) {c_txt}")
            )
        combined = list(reversed(combined))
        ya = np.arange(len(combined))
        ax_adp.barh(ya, [c[1] for c in combined], height=0.62, color=[c[2] for c in combined], zorder=3)
        ax_adp.set_xlim(0, 140)
        for yi, (_, pct, _, note) in enumerate(combined):
            ax_adp.text(pct + 1.8, yi, note.strip(), va="center", fontsize=7.5)
        ax_adp.set_yticks(ya)
        ax_adp.set_yticklabels([c[0] for c in combined], fontsize=8.1)
        ax_adp.set_xlabel("各子集内部 Token 占比 (%)")
        ax_adp.set_title("D. arXiv 单篇许可细分 (可商用 CC-BY) & 通用防遗忘子基准", loc="left", color="#0F172A")
        _style_axis(ax_adp, grid_axis="x")

        uniq_p = arxiv.get("unique_papers") or arxiv.get("unique_arxiv_ids")
        if uniq_p:
            ax_adp.text(
                0.98,
                0.95,
                f"arXiv 唯一论文数: {int(uniq_p):,}",
                transform=ax_adp.transAxes,
                va="top",
                ha="right",
                fontsize=7.9,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FDF4FF", "edgecolor": "#CC79A7"},
            )

    fig.suptitle(
        "语言真实密度、代码构成与核心 Adapter 专项解包 (Language, Code Quality & Adapters)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    return _save_figure(fig, charts_dir, "06_language_quality_adapter")


# ---------------------------------------------------------------------------
# Chart 07: Train-vs-Eval 7-Dim Alignment, Algorithm Coverage & Tokenizer Calib
# ---------------------------------------------------------------------------
def _render_07_train_eval_alignment_dashboard(report: Dict[str, Any], charts_dir: Path) -> List[Path]:
    align = report.get("train_eval_alignment") or {}
    summary_rows = align.get("summary_table") or []
    alg_cmp = (report.get("qasm_deep_dive") or {}).get("algorithm_family_comparison") or []
    tok_cal = report.get("tokenizer_calibration") or {}
    signals = report.get("mixing_signals") or []

    fig = plt.figure(figsize=(16.6, 10.0))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.28)
    ax_jsd = fig.add_subplot(gs[0, 0])
    ax_alg = fig.add_subplot(gs[0, 1])
    ax_tok = fig.add_subplot(gs[1, 0])
    ax_sig = fig.add_subplot(gs[1, 1])

    # Panel A: 7-Dim JSD & TVD (All-Train vs Eval and Tier-1 vs Eval)
    if not summary_rows:
        _draw_empty_panel(ax_jsd, "A. 7 维 Train vs Eval 分布偏移 (JSD / TVD)")
    else:
        rows_ord = list(reversed(summary_rows))
        yd = np.arange(len(rows_ord))
        dims = [ALIGNMENT_DIM_LABELS.get(str(r.get("dimension")), str(r.get("dimension"))) for r in rows_ord]
        all_jsd = [_safe_float(r.get("all_train_jsd")) for r in rows_ord]
        t1_jsd = [_safe_float(r.get("tier1_jsd")) for r in rows_ord]
        all_tvd = [_safe_float(r.get("all_train_tvd")) for r in rows_ord]

        h = 0.36
        ax_jsd.barh(yd + h / 2, all_jsd, height=h, color=OKABE_ITO["blue"], label="All-Train vs Eval JSD", zorder=3)
        ax_jsd.barh(yd - h / 2, t1_jsd, height=h, color=OKABE_ITO["orange"], label="Tier-1 vs Eval JSD", zorder=3)
        ax_jsd.scatter(all_tvd, yd + h / 2, marker="o", s=28, color=OKABE_ITO["vermillion"], zorder=5, label="All-Train TVD")

        ax_jsd.set_xlim(0, 1.38)
        for yi, (r, jv, tv) in enumerate(zip(rows_ord, all_jsd, all_tvd)):
            gap_k = _short_label(r.get("top_gap_key") or "", 14)
            x_txt = max(jv, tv, t1_jsd[yi]) + 0.025
            ax_jsd.text(x_txt, yi, f"JSD={jv:.2f} | {gap_k}", va="center", fontsize=7.5, color="#334155")

        ax_jsd.set_yticks(yd)
        ax_jsd.set_yticklabels(dims, fontsize=8.4)
        ax_jsd.set_xlabel("散度 / 距离 (0 = 完全一致, 1 = 完全错位)")
        ax_jsd.set_title("A. 7 维 Train vs Eval 分布偏移总览 (JSD & TVD)", loc="left", color="#0F172A")
        _style_axis(ax_jsd, grid_axis="x")
        ax_jsd.legend(loc="lower right", fontsize=7.8, framealpha=0.94)

    # Panel B: Canonical Algorithm Family Coverage (Train vs Eval)
    if not alg_cmp:
        _draw_empty_panel(ax_alg, "B. 规范算法族 Train vs Eval 覆盖对比", "无跨源算法族数据")
    else:
        parsed_alg = []
        for row in alg_cmp:
            fam = str(_extract_value(row, ("algorithm_family", "family"), "other"))
            tr_p = _safe_float(_extract_value(row, ("train_share_pct", "train_pct"), 0.0))
            ev_p = _safe_float(_extract_value(row, ("eval_share_pct", "eval_pct"), 0.0))
            parsed_alg.append((fam, tr_p, ev_p))
        parsed_alg.sort(key=lambda t: max(t[1], t[2]), reverse=True)
        top_alg = list(reversed(parsed_alg[:12]))
        ya = np.arange(len(top_alg))
        h = 0.36
        tr_vals = [t[1] for t in top_alg]
        ev_vals = [t[2] for t in top_alg]
        ax_alg.barh(ya + h / 2, tr_vals, height=h, color=OKABE_ITO["blue"], label="Train 线路占比%", zorder=3)
        ax_alg.barh(ya - h / 2, ev_vals, height=h, color=OKABE_ITO["vermillion"], label="Eval 线路占比%", zorder=3)
        xmax = max(max(tr_vals, default=1.0), max(ev_vals, default=1.0), 1.0)
        ax_alg.set_xlim(0, xmax * 1.25)
        for yi, (_, tv, ev) in enumerate(top_alg):
            ax_alg.text(max(tv, ev) + xmax * 0.015, yi, f"T:{tv:.1f}% / E:{ev:.1f}%", va="center", fontsize=7.4)
        ax_alg.set_yticks(ya)
        ax_alg.set_yticklabels([t[0] for t in top_alg], fontsize=8.4)
        ax_alg.set_xlabel("占各划分 QASM 线路数比例 (%)")
        ax_alg.set_title("B. 规范量子算法族覆盖对比 (Train vs Eval)", loc="left", color="#0F172A")
        _style_axis(ax_alg, grid_axis="x")
        ax_alg.legend(loc="lower right", framealpha=0.94)

    # Panel C: Real Tokenizer Calibration Multipliers (real_tokens / est_tokens) by Modality
    tok_dict = (tok_cal.get("tokenizers") or {}) if tok_cal.get("available") else {}
    ok_toks = [
        (name, info)
        for name, info in tok_dict.items()
        if isinstance(info, dict) and info.get("status") == "ok" and _safe_float(info.get("real_to_est_ratio")) > 0
    ]
    if not ok_toks:
        _draw_empty_panel(
            ax_tok,
            "C. 真实 LLM Tokenizer 校准倍率 (real / est)",
            "未运行真实词表校准 (--exact-tokenizer / --calib-tokenizer)",
        )
    else:
        mod_set: set[str] = set()
        for _, info in ok_toks:
            for m in (info.get("by_modality") or {}).keys():
                mod_set.add(str(m))
        mods_c = _ordered_modalities(mod_set)
        if not mods_c:
            # Fallback: plot overall ratio per tokenizer
            xt = np.arange(len(ok_toks))
            ratios = [_safe_float(info.get("real_to_est_ratio")) for _, info in ok_toks]
            ax_tok.bar(xt, ratios, width=0.5, color=OKABE_ITO["bluish_green"], zorder=3)
            ax_tok.axhline(1.0, linestyle="--", color="#64748B", linewidth=1.2)
            ax_tok.set_xticks(xt)
            ax_tok.set_xticklabels([name for name, _ in ok_toks])
            ax_tok.set_ylabel("real_tokens / est_tokens")
            ax_tok.set_title("C. 真实 BPE Tokenizer 校准倍率总览", loc="left", color="#0F172A")
            _style_axis(ax_tok, grid_axis="y")
        else:
            xm = np.arange(len(mods_c))
            n_t = len(ok_toks)
            bw = min(0.76 / max(1, n_t), 0.28)
            palette = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"], OKABE_ITO["reddish_purple"]]
            max_r = 1.2
            for idx_t, (tname, info) in enumerate(ok_toks):
                bm = info.get("by_modality") or {}
                vals = []
                for m in mods_c:
                    entry = bm.get(m) or {}
                    r_val = _safe_float(entry.get("real_to_est_ratio"))
                    vals.append(r_val)
                    max_r = max(max_r, r_val)
                offset = (idx_t - (n_t - 1) / 2.0) * bw
                ov_r = _safe_float(info.get("real_to_est_ratio"))
                cpt = _safe_float(info.get("chars_per_real_token"))
                mode_tag = "Exact" if info.get("mode") == "exact" else "Calib"
                bars = ax_tok.bar(
                    xm + offset,
                    vals,
                    width=bw,
                    color=palette[idx_t % len(palette)],
                    label=f"{tname} [{mode_tag}] (总={ov_r:.2f}×, {cpt:.2f} ch/tok)",
                    zorder=3,
                )
                for b_item, v in zip(bars, vals):
                    if v > 0:
                        ax_tok.text(
                            b_item.get_x() + b_item.get_width() / 2,
                            v + 0.025,
                            f"{v:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=6.9,
                            rotation=0 if n_t <= 2 else 45,
                        )
            ax_tok.axhline(1.0, linestyle="--", color="#475569", linewidth=1.2, zorder=2)
            ax_tok.set_ylim(0, max_r * 1.48)
            ax_tok.set_xticks(xm)
            ax_tok.set_xticklabels([MODALITY_LABELS.get(m, m) for m in mods_c], rotation=22, ha="right", fontsize=8.2)
            ax_tok.set_ylabel("真实/估算倍率 (real_tokens / est_tokens)")
            ax_tok.set_title("C. 真实 LLM 词表校准倍率 (分模态 real / est)", loc="left", color="#0F172A")
            _style_axis(ax_tok, grid_axis="y")
            ax_tok.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 0.99),
                ncol=1,
                fontsize=7.6,
                framealpha=0.95,
            )

    # Panel D: Actionable Mixing Signals Summary Card Panel
    ax_sig.set_title("D. 自动化高危配比诊断信号 (Actionable Mixing Signals)", loc="left", color="#0F172A")
    ax_sig.set_xticks([])
    ax_sig.set_yticks([])
    for sp in ax_sig.spines.values():
        sp.set_visible(False)

    if not signals:
        ax_sig.text(
            0.5,
            0.5,
            "未触发高危配比诊断信号",
            ha="center",
            va="center",
            fontsize=10.5,
            color="#009E73",
            transform=ax_sig.transAxes,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#ECFDF5", "edgecolor": "#009E73"},
        )
    else:
        sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        ordered_sig = sorted(signals, key=lambda s: sev_rank.get(str(s.get("severity", "info")).lower(), 5))[:6]
        y_top = 0.94
        step = 0.155
        for idx_s, sig in enumerate(ordered_sig):
            sev = str(sig.get("severity") or "info").lower()
            col = SEVERITY_COLORS.get(sev, "#64748B")
            title_s = _short_label(sig.get("title") or sig.get("id") or "Signal", 48)
            rec_s = _short_label(sig.get("recommendation") or sig.get("detail") or "", 64)
            mval = sig.get("metric_value")
            munit = str(sig.get("metric_unit") or "")
            metric_str = _format_signal_metric(mval, munit)
            yc = y_top - idx_s * step
            # Severity badge
            ax_sig.text(
                0.01,
                yc,
                f" {sev.upper()} ",
                transform=ax_sig.transAxes,
                va="top",
                ha="left",
                fontsize=7.3,
                fontweight="bold",
                color="#FFFFFF",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": col, "edgecolor": col},
            )
            ax_sig.text(
                0.15,
                yc + 0.006,
                f"{title_s}{metric_str}",
                transform=ax_sig.transAxes,
                va="top",
                ha="left",
                fontsize=8.4,
                fontweight="bold",
                color="#0F172A",
            )
            if rec_s:
                ax_sig.text(
                    0.15,
                    yc - 0.055,
                    f"→ {rec_s}",
                    transform=ax_sig.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7.6,
                    color="#475569",
                )

    fig.suptitle(
        "Train-Eval 分布对齐、算法族覆盖与真实 BPE 词表校准总览 (Alignment & Calibration Dashboard)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    return _save_figure(fig, charts_dir, "07_train_eval_alignment_dashboard")


# ---------------------------------------------------------------------------
# Public rendering entry point
# ---------------------------------------------------------------------------
def render_charts(report: Dict[str, Any], output_dir: Path) -> List[Path]:
    """Render all 7 publication-grade charts (300 DPI PNG + SVG) from a distribution report.

    Args:
        report: Parsed ``distribution_report.json`` dictionary.
        output_dir: Root analytics output directory; charts are written into
            ``Path(output_dir) / "charts"``.

    Returns:
        List of generated file paths (14 files: 7 PNG + 7 SVG), or ``[]`` if
        ``matplotlib`` is unavailable.
    """
    if not HAS_MATPLOTLIB:
        sys.stderr.write(
            "[charts] matplotlib/numpy unavailable in current Python interpreter; "
            "skipping static PNG/SVG chart rendering.\n"
        )
        return []

    _configure_matplotlib_style()
    charts_dir = Path(output_dir) / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    outputs: List[Path] = []
    renderers = (
        _render_01_source_concentration_lorenz,
        _render_02_context_window_length,
        _render_03_tier_stage_modality_heatmaps,
        _render_04_qasm_structural_profile,
        _render_05_pipeline_funnel_decontam,
        _render_06_language_quality_adapter,
        _render_07_train_eval_alignment_dashboard,
    )
    for fn in renderers:
        outputs.extend(fn(report, charts_dir))
    return outputs
