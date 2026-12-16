"""Single-file 100% offline interactive HTML dashboard renderer (Plotly) for AI4S corpus analytics.

Strictly decoupled from corpus computation: reads only ``distribution_report.json``
and writes ``<output_dir>/dashboard.html`` with ``plotly.min.js`` embedded once
inline (``include_plotlyjs=True`` equivalent via ``plotly.offline.get_plotlyjs()``)
so the dashboard works offline in any desktop browser with zero external CDN requests.

Features:
- KPI overview strip + Light/Dark theme toggle
- 7 interactive analytical tabs matching the 7 static chart lenses, including
  interactive Tier-1 / Tier-2 / All-Train / Eval view switching
- Full searchable, tier-filterable, column-sortable Per-Source Explorer table
- Actionable mixing-signals diagnostic cards + Top-100 long-tail inspector
- Graceful fallback (warns to ``sys.stderr`` and returns ``None``) when ``plotly``
  is unavailable.
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pipeline.analytics.schema import (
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
from pipeline.common import atomic_write_text

try:
    import plotly.graph_objects as go
    import plotly.offline as po

    HAS_PLOTLY = True
except Exception:  # pragma: no cover - optional dependency
    go = None  # type: ignore[assignment]
    po = None  # type: ignore[assignment]
    HAS_PLOTLY = False


# ---------------------------------------------------------------------------
# Colorblind-safe Okabe-Ito visual vocabulary (aligned with charts.py)
# ---------------------------------------------------------------------------
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "bluish_green": "#009E73",
    "sky_blue": "#56B4E9",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "yellow_ochre": "#B89300",
    "slate": "#64748B",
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


# ---------------------------------------------------------------------------
# Formatting & defensive value helpers
# ---------------------------------------------------------------------------
def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _fmt_tokens(val: Optional[float]) -> str:
    if val is None:
        return "—"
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
        return "—"
    return f"{int(round(float(val))):,}"


def _extract_value(d: Dict[str, Any], keys: Sequence[str], default: Any = 0.0) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _ordered_modalities(present: Iterable[str]) -> List[str]:
    pset = set(present)
    ordered = [m for m in MODALITY_ORDER if m in pset]
    return ordered + sorted(pset - set(ordered))


def _modality_color(mod: str, idx: int = 0) -> str:
    if mod in MODALITY_COLORS:
        return MODALITY_COLORS[mod]
    vals = list(OKABE_ITO.values())
    return vals[idx % len(vals)]


def _base_layout(title: str, *, height: int = 440, **extra: Any) -> Dict[str, Any]:
    layout: Dict[str, Any] = {
        "title": {"text": title, "font": {"size": 15, "color": "#0F172A"}, "x": 0.01},
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(248,250,252,0.7)",
        "font": {
            "family": '-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif',
            "size": 12,
            "color": "#1E293B",
        },
        "margin": {"l": 65, "r": 28, "t": 58, "b": 55},
        "hovermode": "closest",
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(255,255,255,0.8)",
        },
    }
    layout.update(extra)
    return layout


def _fig_to_div(fig: Any) -> str:
    return str(
        fig.to_html(
            full_html=False,
            include_plotlyjs=False,
            config={"responsive": True, "displaylogo": False},
        )
    )


def _empty_fig(title: str, msg: str = "无可用数据 / No data available", height: int = 320) -> Any:
    fig = go.Figure()
    fig.add_annotation(
        text=msg,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#64748B"},
    )
    fig.update_layout(
        **_base_layout(title, height=height),
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def _bucket_pct(raw: Dict[str, Any], ordered_keys: Sequence[str]) -> List[float]:
    counts: List[float] = []
    for k in ordered_keys:
        v = raw.get(k)
        if isinstance(v, dict):
            counts.append(_safe_float(_extract_value(v, ("gate_count", "record_count", "circuit_count", "count", "gates"), 0.0)))
        else:
            counts.append(_safe_float(v))
    tot = sum(counts)
    return [(100.0 * c / tot) if tot > 0 else 0.0 for c in counts]


def _extract_token_or_count(raw: Any) -> List[Tuple[str, float, float]]:
    out: List[Tuple[str, float, float]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                tok = _safe_float(_extract_value(v, ("est_tokens", "tokens", "count", "record_count", "papers"), 0.0))
                cnt = _safe_float(_extract_value(v, ("record_count", "count", "papers"), 0.0))
                out.append((str(k), tok, cnt))
            else:
                out.append((str(k), _safe_float(v), _safe_float(v)))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                lbl = str(_extract_value(item, ("key", "name", "license", "record_type", "benchmark", "source_id"), "unknown"))
                tok = _safe_float(_extract_value(item, ("est_tokens", "tokens", "record_count", "count"), 0.0))
                cnt = _safe_float(_extract_value(item, ("record_count", "count"), 0.0))
                out.append((lbl, tok, cnt))
    return out


# ---------------------------------------------------------------------------
# Tab 1: Overview & Source Concentration (with Tier-1 / Tier-2 / All-Train / Eval switcher)
# ---------------------------------------------------------------------------
def _build_source_comparison_fig(report: Dict[str, Any]) -> Any:
    train_src: Dict[str, Dict[str, Any]] = (report.get("train") or {}).get("by_source") or {}
    eval_src: Dict[str, Dict[str, Any]] = (report.get("eval_isolated") or {}).get("by_source") or {}
    if not train_src and not eval_src:
        return _empty_fig("数据源 Token 占比 vs 文档占比 (多视图切换)")

    views: List[Tuple[str, Dict[str, Dict[str, Any]]]] = [
        ("All-Train (全训练集)", train_src),
        (
            "Tier-1 Permissive",
            {k: v for k, v in train_src.items() if "tier1" in str(v.get("tier_bucket", "")).lower()},
        ),
        (
            "Tier-2 Research",
            {k: v for k, v in train_src.items() if "tier2" in str(v.get("tier_bucket", "")).lower()},
        ),
        ("Eval Isolated (隔离评测)", eval_src),
    ]

    fig = go.Figure()
    buttons = []
    traces_per_view = 2
    total_traces = len(views) * traces_per_view

    for v_idx, (v_label, v_dict) in enumerate(views):
        items = sorted(v_dict.items(), key=lambda kv: _safe_float(kv[1].get("est_tokens")), reverse=True)[:22]
        items = list(reversed(items))
        tot_tok = sum(_safe_float(info.get("est_tokens")) for _, info in v_dict.items()) or 1.0
        tot_doc = sum(_safe_float(info.get("record_count")) for _, info in v_dict.items()) or 1.0

        sids = [k for k, _ in items]
        tok_pct = [100.0 * _safe_float(info.get("est_tokens")) / tot_tok for _, info in items]
        doc_pct = [100.0 * _safe_float(info.get("record_count")) / tot_doc for _, info in items]
        custom = [
            [
                info.get("source_name") or k,
                _fmt_tokens(info.get("est_tokens")),
                _fmt_tokens(info.get("exact_tokens")),
                _fmt_int(info.get("record_count")),
                info.get("dominant_modality") or "—",
                info.get("dominant_license") or "—",
            ]
            for k, info in items
        ]

        visible = v_idx == 0
        fig.add_trace(
            go.Bar(
                y=sids,
                x=tok_pct,
                name="Token 占比 (%)",
                orientation="h",
                marker_color=OKABE_ITO["blue"],
                visible=visible,
                customdata=custom,
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[0]})<br>"
                    "视图 Token 占比: <b>%{x:.2f}%</b><br>"
                    "Est Tokens: %{customdata[1]} | Exact: %{customdata[2]}<br>"
                    "Docs: %{customdata[3]} | Modality: %{customdata[4]} | License: %{customdata[5]}"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                y=sids,
                x=doc_pct,
                name="文档数占比 (%)",
                orientation="h",
                marker_color=OKABE_ITO["orange"],
                visible=visible,
                customdata=custom,
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[0]})<br>"
                    "视图文档占比: <b>%{x:.2f}%</b><br>"
                    "Docs: %{customdata[3]} | Est Tokens: %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
        )

        vis_mask = [False] * total_traces
        vis_mask[v_idx * traces_per_view] = True
        vis_mask[v_idx * traces_per_view + 1] = True
        buttons.append(
            {
                "label": v_label,
                "method": "update",
                "args": [
                    {"visible": vis_mask},
                    {"title": f"Top 数据源 Token 占比 vs 文档占比 — {v_label}"},
                ],
            }
        )

    fig.update_layout(
        **_base_layout(
            "Top 数据源 Token 占比 vs 文档占比 — All-Train (全训练集)",
            height=560,
            barmode="group",
            margin={"l": 185, "r": 28, "t": 90, "b": 48},
            xaxis={"title": "占所选视图总量的百分比 (%)"},
            yaxis={"automargin": True},
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "right",
                    "x": 0.0,
                    "y": 1.13,
                    "xanchor": "left",
                    "buttons": buttons,
                    "bgcolor": "#F1F5F9",
                    "bordercolor": "#CBD5E1",
                    "font": {"size": 11},
                }
            ],
        )
    )
    return fig


def _build_lorenz_fig(report: Dict[str, Any]) -> Any:
    conc = report.get("concentration_and_chunking") or {}
    src = conc.get("train_source_concentration") or {}
    doc = conc.get("train_doc_concentration") or {}
    ex = conc.get("train_source_concentration_exact") or {}
    if not src.get("lorenz_curve") and not doc.get("lorenz_curve"):
        return _empty_fig("Lorenz 集中度曲线")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="完全均匀线 (y=x)",
            line={"color": "#94A3B8", "dash": "dash", "width": 1.5},
        )
    )
    if src.get("lorenz_curve"):
        pts = src["lorenz_curve"]
        fig.add_trace(
            go.Scatter(
                x=[_safe_float(p.get("pop_share")) for p in pts],
                y=[_safe_float(p.get("val_share")) for p in pts],
                mode="lines+markers",
                name=f"源级 Token (Gini={_safe_float(src.get('gini')):.3f}, N_eff={_safe_float(src.get('n_eff')):.1f})",
                line={"color": OKABE_ITO["blue"], "width": 2.6},
                fill="tonexty",
                fillcolor="rgba(0,114,178,0.08)",
            )
        )
    if ex.get("lorenz_curve"):
        pts = ex["lorenz_curve"]
        tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
        fig.add_trace(
            go.Scatter(
                x=[_safe_float(p.get("pop_share")) for p in pts],
                y=[_safe_float(p.get("val_share")) for p in pts],
                mode="lines",
                name=f"源级 {tok_name} (Gini={_safe_float(ex.get('gini')):.3f})",
                line={"color": OKABE_ITO["bluish_green"], "dash": "dot", "width": 2.3},
            )
        )
    if doc.get("lorenz_curve"):
        pts = doc["lorenz_curve"]
        fig.add_trace(
            go.Scatter(
                x=[_safe_float(p.get("pop_share")) for p in pts],
                y=[_safe_float(p.get("val_share")) for p in pts],
                mode="lines",
                name=f"文档级 Token (Gini={_safe_float(doc.get('gini')):.3f})",
                line={"color": OKABE_ITO["vermillion"], "dash": "dashdot", "width": 2.4},
            )
        )

    fig.update_layout(
        **_base_layout(
            "训练集 Lorenz 集中度曲线 (源级 vs 文档级)",
            height=560,
            xaxis={"title": "累计实体占比", "range": [0, 1]},
            yaxis={"title": "累计 Token 质量占比", "range": [0, 1]},
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 2: Context Window & Truncation Simulation
# ---------------------------------------------------------------------------
def _build_length_bucket_fig(report: Dict[str, Any], *, metric: str) -> Any:
    train = report.get("train") or {}
    lb = train.get("length_buckets") or {}
    exact_lb = train.get("exact_length_buckets") or {}
    bins = list((report.get("meta") or {}).get("length_bucket_labels") or LENGTH_BUCKET_LABELS)
    if not lb:
        return _empty_fig(f"上下文长度分桶 ({metric})")

    present_mods: set[str] = set()
    for b in bins:
        for m in ((lb.get(b) or {}).get("by_modality") or {}).keys():
            present_mods.add(str(m))
    mods = _ordered_modalities(present_mods)

    denom = max(
        1.0,
        _safe_float((train.get("summary") or {}).get("record_count" if metric == "doc" else "est_tokens")),
    )
    fig = go.Figure()
    for idx_m, mod in enumerate(mods):
        vals = [
            100.0
            * _safe_float(
                (((lb.get(b) or {}).get("by_modality") or {}).get(mod) or {}).get(
                    "record_count" if metric == "doc" else "est_tokens"
                )
            )
            / denom
            for b in bins
        ]
        fig.add_trace(
            go.Bar(
                x=bins,
                y=vals,
                name=MODALITY_LABELS.get(mod, mod),
                marker_color=_modality_color(mod, idx_m),
                hovertemplate=f"<b>{MODALITY_LABELS.get(mod, mod)}</b><br>分桶: %{{x}}<br>占比: %{{y:.2f}}%<extra></extra>",
            )
        )

    if metric == "token" and isinstance(exact_lb, dict) and exact_lb:
        tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
        fig.add_trace(
            go.Scatter(
                x=bins,
                y=[_safe_float((exact_lb.get(b) or {}).get("token_share_pct")) for b in bins],
                mode="lines+markers",
                name=f"{tok_name} 真实 Token 占比%",
                line={"color": "#0F172A", "dash": "dash", "width": 2.2},
                marker={"symbol": "diamond", "size": 7},
            )
        )

    title = "9 档上下文长度分桶: 文档数占比 (%)" if metric == "doc" else "9 档上下文长度分桶: Token 质量占比 (%)"
    fig.update_layout(
        **_base_layout(
            title,
            height=430,
            barmode="stack",
            xaxis={"title": "上下文长度分桶"},
            yaxis={"title": "占比 (%)"},
        )
    )
    return fig


def _build_window_sim_fig(report: Dict[str, Any]) -> Any:
    sim_root = (report.get("concentration_and_chunking") or {}).get("context_window_simulation") or {}
    sim_est = sim_root.get("train_est") or {}
    sim_ex = sim_root.get("train_exact") or {}
    win_keys = [str(w) for w in ((report.get("meta") or {}).get("context_window_targets") or CONTEXT_WINDOW_TARGETS)]
    present = [wk for wk in win_keys if wk in sim_est]
    if not present:
        return _empty_fig("4K / 8K / 32K / 128K 窗口留存率模拟")

    labels = [str((sim_est[wk] or {}).get("window_label") or CONTEXT_WINDOW_LABELS.get(int(wk), wk)) for wk in present]
    drop_vals = [_safe_float(((sim_est[wk] or {}).get("drop_overlong") or {}).get("token_retention_pct")) for wk in present]
    trunc_vals = [_safe_float(((sim_est[wk] or {}).get("truncate") or {}).get("token_retention_pct")) for wk in present]
    over_docs = [_safe_float((sim_est[wk] or {}).get("overlong_doc_pct")) for wk in present]
    exp_ratio = [_safe_float(((sim_est[wk] or {}).get("sliding_chunk") or {}).get("chunk_expansion_ratio"), 1.0) for wk in present]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=drop_vals,
            name="丢弃超长 (Drop) 留存%",
            marker_color=OKABE_ITO["vermillion"],
            text=[f"{v:.1f}%" for v in drop_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=trunc_vals,
            name="截断至窗口 (Truncate) 留存%",
            marker_color=OKABE_ITO["blue"],
            text=[f"{v:.1f}%" for v in trunc_vals],
            textposition="outside",
            customdata=list(zip(over_docs, exp_ratio)),
            hovertemplate=(
                "窗口: <b>%{x}</b><br>"
                "截断留存: <b>%{y:.2f}%</b><br>"
                "超长文档占比: %{customdata[0]:.2f}%<br>"
                "滑动切分扩张比: %{customdata[1]:.3f}×<extra></extra>"
            ),
        )
    )
    if isinstance(sim_ex, dict) and all(wk in sim_ex for wk in present):
        tok_name = (report.get("meta") or {}).get("primary_exact_tokenizer") or "Exact"
        ex_trunc = [_safe_float(((sim_ex[wk] or {}).get("truncate") or {}).get("token_retention_pct")) for wk in present]
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=ex_trunc,
                mode="lines+markers",
                name=f"{tok_name} 真实截断留存%",
                line={"color": "#0F172A", "dash": "dash", "width": 2.2},
                marker={"symbol": "diamond", "size": 8},
            )
        )

    fig.update_layout(
        **_base_layout(
            "4K / 8K / 32K / 128K 上下文窗口 Token 留存率模拟",
            height=410,
            barmode="group",
            yaxis={"title": "Token 留存率 (%)", "range": [0, 112]},
            xaxis={"title": "训练上下文窗口大小"},
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 3: Cross-Tabs & Semantic Slices
# ---------------------------------------------------------------------------
def _build_heatmap_fig(
    rows: List[Dict[str, Any]],
    *,
    row_fn: Any,
    col_key: str,
    title: str,
    colorscale: str = "YlGnBu",
) -> Any:
    if not rows:
        return _empty_fig(title)
    row_totals: Dict[str, float] = {}
    cols_set: set[str] = set()
    cells: Dict[Tuple[str, str], float] = {}
    for r in rows:
        rk = str(row_fn(r))
        ck = str(r.get(col_key) or "unknown")
        val = _safe_float(r.get("est_tokens"))
        row_totals[rk] = row_totals.get(rk, 0.0) + val
        cols_set.add(ck)
        cells[(rk, ck)] = cells.get((rk, ck), 0.0) + val

    r_labels = [k for k, _ in sorted(row_totals.items(), key=lambda kv: kv[1], reverse=True)]
    c_keys = _ordered_modalities(cols_set) if col_key == "modality" else sorted(cols_set)
    c_labels = [MODALITY_LABELS.get(c, c) if col_key == "modality" else c for c in c_keys]
    total = sum(row_totals.values()) or 1.0

    z = [[cells.get((rk, ck), 0.0) / 1e6 for ck in c_keys] for rk in r_labels]
    text = [
        [
            f"{_fmt_tokens(cells.get((rk, ck), 0.0))}<br>({100.0 * cells.get((rk, ck), 0.0) / total:.1f}%)"
            if cells.get((rk, ck), 0.0) > 0
            else "—"
            for ck in c_keys
        ]
        for rk in r_labels
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=c_labels,
            y=r_labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 10},
            colorscale=colorscale,
            hovertemplate="行: <b>%{y}</b><br>列: <b>%{x}</b><br>Est Tokens: %{z:.2f}M<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            title,
            height=max(380, 52 * len(r_labels) + 120),
            margin={"l": 190, "r": 28, "t": 58, "b": 60},
            yaxis={"autorange": "reversed", "automargin": True},
        )
    )
    return fig


def _build_semantic_slices_fig(report: Dict[str, Any]) -> Any:
    sst = (report.get("cross_tabs") or {}).get("semantic_slice_x_tier") or []
    tier_map: Dict[Tuple[str, str], float] = {}
    slices_seen: set[str] = set()
    for r in sst:
        sl = str(_extract_value(r, ("semantic_slice", "slice"), "unknown"))
        tb = str(_extract_value(r, ("tier_bucket", "tier"), "unknown"))
        slices_seen.add(sl)
        tier_map[(sl, tb)] = tier_map.get((sl, tb), 0.0) + _safe_float(r.get("est_tokens"))
    if not slices_seen:
        return _empty_fig("7 维真实语义切片分层分布")

    ordered = [s for s in SEMANTIC_SLICE_ORDER if s in slices_seen] + sorted(slices_seen - set(SEMANTIC_SLICE_ORDER))
    ordered = list(reversed(ordered))
    y_labels = [SEMANTIC_SLICE_LABELS.get(s, s) for s in ordered]
    tiers = [
        ("train_tier1_permissive", "Train Tier-1 Permissive", OKABE_ITO["blue"]),
        ("train_tier2_research", "Train Tier-2 Research", OKABE_ITO["orange"]),
        ("eval_isolated", "Eval Isolated", OKABE_ITO["reddish_purple"]),
    ]

    fig = go.Figure()
    for tb, lbl, col in tiers:
        vals = [tier_map.get((s, tb), 0.0) / 1e6 for s in ordered]
        if any(v > 0 for v in vals):
            fig.add_trace(
                go.Bar(
                    y=y_labels,
                    x=vals,
                    name=lbl,
                    orientation="h",
                    marker_color=col,
                    hovertemplate="<b>%{y}</b><br>" + lbl + ": %{x:.2f}M tokens<extra></extra>",
                )
            )
    fig.update_layout(
        **_base_layout(
            "7 维真实语义切片 Token 分布 (剥离 F3/Stage-3 附带通用 QASM 线路)",
            height=420,
            barmode="stack",
            margin={"l": 230, "r": 28, "t": 58, "b": 48},
            xaxis={"title": "估算 Token 总量 (Millions, M)"},
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Tab 4: QASM Structural Profile
# ---------------------------------------------------------------------------
def _build_qasm_figs(report: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    qasm = report.get("qasm_deep_dive") or {}
    q_tr = qasm.get("train") or {}
    q_ev = qasm.get("eval_isolated") or {}
    contrasts = qasm.get("key_contrasts") or {}
    gate_cmp = qasm.get("gate_inventory_comparison") or []

    # 1. Qubit buckets
    q_bins = list((report.get("meta") or {}).get("qubit_bucket_labels") or QUBIT_BUCKET_LABELS)
    if not q_tr.get("circuit_count") and not q_ev.get("circuit_count"):
        f_q = _empty_fig("QASM 量子比特数分布 (Train vs Eval)")
    else:
        f_q = go.Figure()
        f_q.add_trace(go.Bar(x=q_bins, y=_bucket_pct(q_tr.get("qubit_buckets") or {}, q_bins), name="Train", marker_color=OKABE_ITO["blue"]))
        f_q.add_trace(go.Bar(x=q_bins, y=_bucket_pct(q_ev.get("qubit_buckets") or {}, q_bins), name="Eval", marker_color=OKABE_ITO["vermillion"]))
        f_q.update_layout(**_base_layout("QASM 量子比特数分桶占比 (Train vs Eval)", height=390, barmode="group", yaxis={"title": "线路占比 (%)"}))

    # 2. 2Q Gate Ratio Histogram
    r_bins = [lbl for lbl, _, _ in TWO_QUBIT_RATIO_BINS]
    if not q_tr.get("two_qubit_ratio_hist") and not q_ev.get("two_qubit_ratio_hist"):
        f_2q = _empty_fig("双比特门比例分布 (Train vs Eval)")
    else:
        f_2q = go.Figure()
        f_2q.add_trace(go.Bar(x=r_bins, y=_bucket_pct(q_tr.get("two_qubit_ratio_hist") or {}, r_bins), name="Train", marker_color=OKABE_ITO["blue"]))
        f_2q.add_trace(go.Bar(x=r_bins, y=_bucket_pct(q_ev.get("two_qubit_ratio_hist") or {}, r_bins), name="Eval", marker_color=OKABE_ITO["vermillion"]))
        f_2q.update_layout(**_base_layout("双比特门比例 (2Q Gate Ratio) 分布", height=390, barmode="group", yaxis={"title": "线路占比 (%)"}))

    # 3. Gate families + QASM 2.0 vs 3.0 title note
    fams = list((report.get("meta") or {}).get("gate_family_order") or GATE_FAMILY_ORDER)
    if not q_tr.get("gate_families") and not q_ev.get("gate_families"):
        f_fam = _empty_fig("5 大量子门族占比 (Train vs Eval)")
    else:
        tr_q2 = _safe_float(contrasts.get("train_qasm2_pct"))
        ev_q3 = _safe_float(contrasts.get("eval_qasm3_pct"))
        f_fam = go.Figure()
        flbls = [GATE_FAMILY_LABELS.get(f, f) for f in fams]
        f_fam.add_trace(go.Bar(y=flbls, x=_bucket_pct(q_tr.get("gate_families") or {}, fams), name="Train", orientation="h", marker_color=OKABE_ITO["blue"]))
        f_fam.add_trace(go.Bar(y=flbls, x=_bucket_pct(q_ev.get("gate_families") or {}, fams), name="Eval", orientation="h", marker_color=OKABE_ITO["vermillion"]))
        f_fam.update_layout(
            **_base_layout(
                f"5 大量子门族占比 (Train QASM2={tr_q2:.1f}% vs Eval QASM3={ev_q3:.1f}%)",
                height=400,
                barmode="group",
                margin={"l": 155, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "占总门数百分比 (%)"},
            )
        )

    # 4. Top Gates (cx vs cz contrast)
    if not gate_cmp:
        f_gate = _empty_fig("Top 量子门 Train vs Eval 占比对照 (cx vs cz)")
    else:
        parsed = [
            (
                str(_extract_value(r, ("gate", "gate_name"), "")),
                _safe_float(_extract_value(r, ("train_share_pct", "train_pct"), 0.0)),
                _safe_float(_extract_value(r, ("eval_share_pct", "eval_pct"), 0.0)),
            )
            for r in gate_cmp
            if _extract_value(r, ("gate", "gate_name"), "")
        ]
        parsed.sort(key=lambda t: max(t[1], t[2]), reverse=True)
        top_g = parsed[:12]
        seen_g = {t[0] for t in top_g}
        for must in ("cz", "cx", "ccx"):
            if must not in seen_g:
                for p in parsed:
                    if p[0] == must:
                        top_g.append(p)
                        break
        top_g = list(reversed(top_g[:13]))
        cz_ratio = _safe_float(
            _extract_value(
                contrasts,
                ("cz_2q_share_ratio_eval_vs_train", "cz_all_gate_share_ratio_eval_vs_train"),
                0.0,
            )
        )
        f_gate = go.Figure()
        f_gate.add_trace(go.Bar(y=[t[0] for t in top_g], x=[t[1] for t in top_g], name="Train 占比%", orientation="h", marker_color=OKABE_ITO["blue"]))
        f_gate.add_trace(go.Bar(y=[t[0] for t in top_g], x=[t[2] for t in top_g], name="Eval 占比%", orientation="h", marker_color=OKABE_ITO["vermillion"]))
        suffix = f" — Eval/Train cz 密度 {cz_ratio:.1f}×" if cz_ratio > 0 else ""
        f_gate.update_layout(
            **_base_layout(
                f"Top 量子门 Train vs Eval 对照{suffix}",
                height=400,
                barmode="group",
                margin={"l": 95, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "占全门次数百分比 (%)"},
            )
        )

    return f_q, f_2q, f_fam, f_gate


# ---------------------------------------------------------------------------
# Tab 5: Pipeline Funnel & Decontamination
# ---------------------------------------------------------------------------
def _build_funnel_figs(report: Dict[str, Any]) -> Tuple[Any, Any]:
    funnel = report.get("funnel") or {}
    rows = funnel.get("by_source") or []
    decontam = funnel.get("decontamination_matrix") or {}

    if not rows:
        f_fun = _empty_fig("管线清洗 → 去重 → 去污染留存漏斗", "未提供 manifests 漏斗报告")
    else:
        valid = [r for r in rows if _safe_float(r.get("cleaned_records")) > 0 or _safe_float(r.get("final_records")) > 0]
        valid.sort(key=lambda r: _safe_float(r.get("clean_to_final_retention_pct"), 100.0))
        chosen = list(reversed(valid[:25]))
        sids = [str(r.get("source_id") or "unknown") for r in chosen]
        p_fin, p_ex, p_nr, p_ct = [], [], [], []
        for r in chosen:
            c = max(1.0, _safe_float(r.get("cleaned_records"), _safe_float(r.get("final_records"))))
            fin = _safe_float(r.get("final_records"))
            ex = _safe_float(r.get("exact_dedup_removed"))
            nr = _safe_float(r.get("near_dedup_removed"))
            ct = _safe_float(r.get("contaminated_removed"))
            tot = max(c, fin + ex + nr + ct, 1.0)
            p_fin.append(100.0 * fin / tot)
            p_ex.append(100.0 * ex / tot)
            p_nr.append(100.0 * nr / tot)
            p_ct.append(100.0 * ct / tot)

        f_fun = go.Figure()
        f_fun.add_trace(go.Bar(y=sids, x=p_fin, name="最终保留 (Final)", orientation="h", marker_color=OKABE_ITO["bluish_green"]))
        f_fun.add_trace(go.Bar(y=sids, x=p_ex, name="精确去重 (Exact)", orientation="h", marker_color=OKABE_ITO["sky_blue"]))
        f_fun.add_trace(go.Bar(y=sids, x=p_nr, name="近重去重 (Near)", orientation="h", marker_color=OKABE_ITO["orange"]))
        f_fun.add_trace(go.Bar(y=sids, x=p_ct, name="评测去污染 (Contam)", orientation="h", marker_color=OKABE_ITO["vermillion"]))
        f_fun.update_layout(
            **_base_layout(
                "各源清洗 → 去重 → 去污染留存比例 (低留存优先)",
                height=max(460, 24 * len(chosen) + 120),
                barmode="stack",
                margin={"l": 195, "r": 28, "t": 58, "b": 48},
                xaxis={"title": "占清洗后记录比例 (%)", "range": [0, 102]},
            )
        )

    cells = decontam.get("cells") or []
    if not cells:
        f_dec = _empty_fig("去污染命中矩阵 (Train × Eval)", "无去污染命中或缺少清单")
    else:
        tr_tot: Dict[str, int] = {}
        ev_tot: Dict[str, int] = {}
        cmap: Dict[Tuple[str, str], int] = {}
        for c in cells:
            ts = str(_extract_value(c, ("train_source", "train_source_id", "source_id"), "unknown"))
            es = str(_extract_value(c, ("eval_source", "eval_source_id"), "unknown"))
            cnt = int(_safe_float(_extract_value(c, ("match_count", "count", "matches", "record_count"), 0)))
            if cnt > 0:
                tr_tot[ts] = tr_tot.get(ts, 0) + cnt
                ev_tot[es] = ev_tot.get(es, 0) + cnt
                cmap[(ts, es)] = cmap.get((ts, es), 0) + cnt
        top_tr = [k for k, _ in sorted(tr_tot.items(), key=lambda kv: kv[1], reverse=True)[:12]]
        top_ev = [k for k, _ in sorted(ev_tot.items(), key=lambda kv: kv[1], reverse=True)]
        z = [[cmap.get((ts, es), 0) for es in top_ev] for ts in top_tr]
        txt = [[str(v) if v > 0 else "—" for v in row] for row in z]
        sub_m = int(_safe_float(decontam.get("substantive_matches")))
        num_m = int(_safe_float(decontam.get("numeric_matrix_heuristic_matches")))
        f_dec = go.Figure(
            data=go.Heatmap(
                z=z,
                x=top_ev,
                y=top_tr,
                text=txt,
                texttemplate="%{text}",
                colorscale="OrRd",
                hovertemplate="Train: <b>%{y}</b><br>Eval: <b>%{x}</b><br>命中数: %{z}<extra></extra>",
            )
        )
        f_dec.update_layout(
            **_base_layout(
                f"去污染来源矩阵 (实质命中={sub_m:,} | 矩阵启发命中={num_m:,})",
                height=460,
                margin={"l": 190, "r": 25, "t": 58, "b": 70},
                yaxis={"autorange": "reversed", "automargin": True},
            )
        )
    return f_fun, f_dec


# ---------------------------------------------------------------------------
# Tab 6: Language, Code Profile & Adapter Breakdowns
# ---------------------------------------------------------------------------
def _build_lang_adapter_figs(report: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    ql = report.get("quality_and_language") or {}
    lang_tr = (ql.get("language") or {}).get("train") or {}
    code_tr = (ql.get("code_profile") or {}).get("train") or {}
    adapters = report.get("adapter_breakdowns") or {}

    # 1. True CJK density per source
    cjk_rows: List[Tuple[str, float, int]] = []
    by_src_cjk = lang_tr.get("by_source_cjk") or []
    if isinstance(by_src_cjk, list):
        for r in by_src_cjk:
            if isinstance(r, dict):
                ratio = _safe_float(r.get("cjk_char_ratio")) * 100.0
                d5 = int(_safe_float(r.get("docs_with_cjk_gt5pct") or r.get("cjk_docs_gt5pct")))
                if ratio > 0 or d5 > 0:
                    cjk_rows.append((str(r.get("source_id") or "unknown"), ratio, d5))
    elif isinstance(by_src_cjk, dict):
        for sid, info in by_src_cjk.items():
            ratio = _safe_float(info.get("cjk_char_ratio") if isinstance(info, dict) else info) * 100.0
            d5 = int(_safe_float(info.get("docs_with_cjk_gt5pct") or info.get("cjk_docs_gt5pct"))) if isinstance(info, dict) else 0
            if ratio > 0 or d5 > 0:
                cjk_rows.append((str(sid), ratio, d5))
    if not cjk_rows:
        for sid, info in ((report.get("train") or {}).get("by_source") or {}).items():
            ratio = _safe_float(info.get("cjk_char_ratio")) * 100.0
            d5 = int(_safe_float(info.get("cjk_docs_gt5pct")))
            if ratio > 0 or d5 > 0:
                cjk_rows.append((sid, ratio, d5))

    if not cjk_rows:
        f_cjk = _empty_fig("真实中文 (CJK) 字符密度 Top 数据源", "未检测到 CJK 字符")
    else:
        cjk_rows.sort(key=lambda t: t[1], reverse=True)
        top_cjk = list(reversed(cjk_rows[:14]))
        f_cjk = go.Figure(
            go.Bar(
                y=[t[0] for t in top_cjk],
                x=[t[1] for t in top_cjk],
                orientation="h",
                marker_color=OKABE_ITO["vermillion"],
                customdata=[t[2] for t in top_cjk],
                hovertemplate="<b>%{y}</b><br>真实 CJK 占比: %{x:.2f}%<br>CJK>5% 文档数: %{customdata:,}<extra></extra>",
            )
        )
        decl = _safe_float(lang_tr.get("declared_zh_token_share_pct"))
        real_pct = _safe_float(lang_tr.get("token_share_cjk_gt5pct_pct"))
        f_cjk.update_layout(
            **_base_layout(
                f"真实 CJK 字符密度 Top 数据源 (声明 zh*={decl:.2f}% vs 真实 CJK>5%={real_pct:.2f}%)",
                height=400,
                margin={"l": 185, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "真实 CJK 字符占比 (%)"},
            )
        )

    # 2. Prog language + prod/test split
    prog = [t for t in _extract_token_or_count(lang_tr.get("by_prog_lang") or {}) if t[0] not in ("none", "", "unknown") and t[1] > 0]
    if not prog:
        f_prog = _empty_fig("编程语言 Token 分布")
    else:
        prog.sort(key=lambda t: t[1], reverse=True)
        top_p = list(reversed(prog[:12]))
        test_pct = _safe_float(code_tr.get("test_token_share_pct"))
        f_prog = go.Figure(
            go.Bar(
                y=[t[0] for t in top_p],
                x=[t[1] / 1e6 for t in top_p],
                orientation="h",
                marker_color=OKABE_ITO["blue"],
                hovertemplate="<b>%{y}</b><br>Est Tokens: %{x:.2f}M<extra></extra>",
            )
        )
        f_prog.update_layout(
            **_base_layout(
                f"训练集编程语言分布 (Code 模态测试代码占比={test_pct:.1f}%)",
                height=400,
                margin={"l": 130, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "Est Tokens (Millions, M)"},
            )
        )

    # 3. neura_parse record_type
    neura = adapters.get("neura_parse") or {}
    neura_rt = _extract_token_or_count(neura.get("by_record_type") or neura.get("by_category") or {})
    if not neura_rt:
        f_neura = _empty_fig("Neura Parse 去重后 record_type 分布", "未包含 neura_parse 统计")
    else:
        neura_rt.sort(key=lambda t: t[1], reverse=True)
        top_n = list(reversed(neura_rt[:12]))
        f_neura = go.Figure(
            go.Bar(
                y=[t[0] for t in top_n],
                x=[t[1] / 1e6 for t in top_n],
                orientation="h",
                marker_color=OKABE_ITO["bluish_green"],
                customdata=[int(round(t[2])) for t in top_n],
                hovertemplate="<b>%{y}</b><br>Est Tokens: %{x:.2f}M<br>文档数: %{customdata:,}<extra></extra>",
            )
        )
        f_neura.update_layout(
            **_base_layout(
                "Neura Parse 去重后 record_type 分布",
                height=390,
                margin={"l": 165, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "Est Tokens (Millions, M)"},
            )
        )

    # 4. arXiv license split & anti-forgetting eval sub-benchmarks
    arxiv = adapters.get("arxiv") or {}
    arx_lic = _extract_token_or_count(
        arxiv.get("by_license_records") or arxiv.get("by_license") or arxiv.get("by_paper_license") or {}
    )
    anti = adapters.get("general_antiforgetting_eval_suite") or {}
    anti_sub = _extract_token_or_count(anti.get("by_sub_benchmark") or anti.get("by_benchmark") or anti.get("sub_benchmarks") or {})
    if not arx_lic and not anti_sub:
        f_adp = _empty_fig("arXiv 许可细分 & 通用防遗忘评测子基准")
    else:
        rows_c: List[Tuple[str, float, str, str]] = []
        tot_a = sum(t[1] for t in arx_lic) or 1.0
        for lbl, tok, cnt in sorted(arx_lic, key=lambda t: t[1], reverse=True)[:5]:
            rows_c.append((f"[arXiv] {lbl}", 100.0 * tok / tot_a, OKABE_ITO["reddish_purple"], f"{_fmt_tokens(tok)} ({int(round(cnt)):,} recs)"))
        tot_b = sum(t[1] for t in anti_sub) or 1.0
        for lbl, tok, cnt in sorted(anti_sub, key=lambda t: t[1], reverse=True)[:5]:
            rows_c.append((f"[Eval] {lbl}", 100.0 * tok / tot_b, OKABE_ITO["sky_blue"], f"{_fmt_tokens(tok)} ({int(round(cnt)):,} recs)"))
        rows_c = list(reversed(rows_c))
        f_adp = go.Figure(
            go.Bar(
                y=[r[0] for r in rows_c],
                x=[r[1] for r in rows_c],
                orientation="h",
                marker_color=[r[2] for r in rows_c],
                customdata=[r[3] for r in rows_c],
                hovertemplate="<b>%{y}</b><br>内部占比: %{x:.1f}%<br>详情: %{customdata}<extra></extra>",
            )
        )
        f_adp.update_layout(
            **_base_layout(
                "arXiv 单篇许可细分 (可商用 CC-BY) & 通用防遗忘子基准",
                height=390,
                margin={"l": 195, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "各子集内部占比 (%)", "range": [0, 108]},
            )
        )

    return f_cjk, f_prog, f_neura, f_adp


# ---------------------------------------------------------------------------
# Tab 7: Train-Eval Alignment, Algorithm Family & Real Tokenizer Calibration
# ---------------------------------------------------------------------------
def _build_alignment_calib_figs(report: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    align = (report.get("train_eval_alignment") or {}).get("summary_table") or []
    alg_cmp = (report.get("qasm_deep_dive") or {}).get("algorithm_family_comparison") or []
    tok_cal = report.get("tokenizer_calibration") or {}

    # 1. 7-dim JSD/TVD
    if not align:
        f_jsd = _empty_fig("7 维 Train vs Eval 分布偏移 (JSD / TVD)")
    else:
        ord_rows = list(reversed(align))
        dims = [ALIGNMENT_DIM_LABELS.get(str(r.get("dimension")), str(r.get("dimension"))) for r in ord_rows]
        f_jsd = go.Figure()
        f_jsd.add_trace(
            go.Bar(
                y=dims,
                x=[_safe_float(r.get("all_train_jsd")) for r in ord_rows],
                name="All-Train vs Eval JSD",
                orientation="h",
                marker_color=OKABE_ITO["blue"],
                customdata=[[r.get("top_gap_key"), _safe_float(r.get("all_train_tvd"))] for r in ord_rows],
                hovertemplate="<b>%{y}</b><br>All-Train JSD: %{x:.3f}<br>TVD: %{customdata[1]:.3f}<br>最大落差项: %{customdata[0]}<extra></extra>",
            )
        )
        f_jsd.add_trace(
            go.Bar(
                y=dims,
                x=[_safe_float(r.get("tier1_jsd")) for r in ord_rows],
                name="Tier-1 vs Eval JSD",
                orientation="h",
                marker_color=OKABE_ITO["orange"],
            )
        )
        f_jsd.update_layout(
            **_base_layout(
                "7 维 Train vs Eval 分布偏移 (JSD: 0=一致, 1=完全错位)",
                height=410,
                barmode="group",
                margin={"l": 180, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "Jensen-Shannon Divergence", "range": [0, 1.05]},
            )
        )

    # 2. Algorithm family coverage
    if not alg_cmp:
        f_alg = _empty_fig("规范算法族 Train vs Eval 覆盖对比")
    else:
        parsed = [
            (
                str(_extract_value(r, ("algorithm_family", "family"), "other")),
                _safe_float(_extract_value(r, ("train_share_pct", "train_pct"), 0.0)),
                _safe_float(_extract_value(r, ("eval_share_pct", "eval_pct"), 0.0)),
            )
            for r in alg_cmp
        ]
        parsed.sort(key=lambda t: max(t[1], t[2]), reverse=True)
        top_a = list(reversed(parsed[:14]))
        f_alg = go.Figure()
        f_alg.add_trace(go.Bar(y=[t[0] for t in top_a], x=[t[1] for t in top_a], name="Train 占比%", orientation="h", marker_color=OKABE_ITO["blue"]))
        f_alg.add_trace(go.Bar(y=[t[0] for t in top_a], x=[t[2] for t in top_a], name="Eval 占比%", orientation="h", marker_color=OKABE_ITO["vermillion"]))
        f_alg.update_layout(
            **_base_layout(
                "规范算法族覆盖对比 (Train vs Eval)",
                height=410,
                barmode="group",
                margin={"l": 140, "r": 25, "t": 58, "b": 48},
                xaxis={"title": "占 QASM 线路数比例 (%)"},
            )
        )

    # 3. Tokenizer calibration multipliers
    tok_dict = (tok_cal.get("tokenizers") or {}) if tok_cal.get("available") else {}
    ok_toks = [
        (name, info)
        for name, info in tok_dict.items()
        if isinstance(info, dict) and info.get("status") == "ok" and _safe_float(info.get("real_to_est_ratio")) > 0
    ]
    if not ok_toks:
        f_tok = _empty_fig("真实 BPE Tokenizer 校准倍率 (real / est)", "未运行真实词表校准")
    else:
        mod_set: set[str] = set()
        for _, info in ok_toks:
            for m in (info.get("by_modality") or {}).keys():
                mod_set.add(str(m))
        mods = _ordered_modalities(mod_set)
        palette = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"], OKABE_ITO["reddish_purple"]]
        f_tok = go.Figure()
        for idx_t, (tname, info) in enumerate(ok_toks):
            bm = info.get("by_modality") or {}
            mode_tag = "Exact" if info.get("mode") == "exact" else "Calib"
            ov = _safe_float(info.get("real_to_est_ratio"))
            cpt = _safe_float(info.get("chars_per_real_token"))
            f_tok.add_trace(
                go.Bar(
                    x=[MODALITY_LABELS.get(m, m) for m in mods],
                    y=[_safe_float((bm.get(m) or {}).get("real_to_est_ratio")) for m in mods],
                    name=f"{tname} [{mode_tag}] (总={ov:.2f}×, {cpt:.2f} ch/tok)",
                    marker_color=palette[idx_t % len(palette)],
                    hovertemplate=f"<b>{tname}</b><br>模态: %{{x}}<br>real/est: %{{y:.3f}}×<extra></extra>",
                )
            )
        f_tok.add_hline(y=1.0, line_dash="dash", line_color="#475569")
        f_tok.update_layout(
            **_base_layout(
                "真实 LLM 词表校准倍率 (分模态 real_tokens / est_tokens)",
                height=400,
                barmode="group",
                yaxis={"title": "real_tokens / est_tokens"},
            )
        )

    return f_jsd, f_alg, f_tok


# ---------------------------------------------------------------------------
# HTML components: KPI cards, Mixing Signals, Top-100 table, Source Explorer
# ---------------------------------------------------------------------------
def _build_kpi_cards_html(report: Dict[str, Any]) -> str:
    ov = report.get("overall") or {}
    meta = report.get("meta") or {}
    conc = (report.get("concentration_and_chunking") or {}).get("train_source_concentration") or {}
    funnel_tr = (report.get("funnel") or {}).get("overall_train") or {}
    signals = report.get("mixing_signals") or []
    hi_sigs = sum(1 for s in signals if str(s.get("severity", "")).lower() in ("critical", "high"))

    exact_name = meta.get("primary_exact_tokenizer") or "Exact BPE"
    exact_tot = ov.get("total_exact_tokens")
    tok_sub = (
        f"{html.escape(str(exact_name))} 实测: {_fmt_tokens(exact_tot)}"
        if exact_tot
        else f"Train {_fmt_tokens(ov.get('train_est_tokens'))} | Eval {_fmt_tokens(ov.get('eval_isolated_est_tokens'))}"
    )

    cards = [
        (
            "全库文档总数",
            _fmt_int(ov.get("total_records")),
            f"Train {_fmt_int(ov.get('train_records'))} ({ov.get('train_source_count', 0)} 源) · Eval {_fmt_int(ov.get('eval_isolated_records'))} ({ov.get('eval_source_count', 0)} 源)",
        ),
        (
            "全库估算 Tokens",
            _fmt_tokens(ov.get("total_est_tokens")),
            tok_sub,
        ),
        (
            "Train Tier-1 / Tier-2",
            f"{_fmt_tokens(ov.get('train_tier1_est_tokens'))} / {_fmt_tokens(ov.get('train_tier2_est_tokens'))}",
            f"T1 {_fmt_int(ov.get('train_tier1_records'))} 条 · T2 {_fmt_int(ov.get('train_tier2_records'))} 条",
        ),
        (
            "源级集中度 Gini / N_eff",
            f"{_safe_float(conc.get('gini')):.3f} / {_safe_float(conc.get('n_eff')):.1f}",
            f"Top-3 占 {_safe_float(conc.get('top3_token_share_pct')):.1f}% Token (仅 {_safe_float(conc.get('top3_doc_share_pct')):.2f}% 文档)",
        ),
        (
            "管线清洗→终盘留存",
            f"{_safe_float(_extract_value(funnel_tr, ('overall_retention_pct', 'clean_to_final_retention_pct'), 0.0)):.1f}%" if funnel_tr else "—",
            f"{_fmt_int(funnel_tr.get('cleaned_records'))} → {_fmt_int(funnel_tr.get('final_records'))}" if funnel_tr else "未加载 manifests",
        ),
        (
            "高危配比诊断信号",
            f"{hi_sigs} / {len(signals)}",
            "Critical / High 级结构失衡告警",
        ),
    ]
    out = []
    for label, val, sub in cards:
        out.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(val)}</div>'
            f'<div class="kpi-sub">{html.escape(sub)}</div>'
            f"</div>"
        )
    return "".join(out)


def _build_mixing_signals_html(report: Dict[str, Any]) -> str:
    signals = report.get("mixing_signals") or []
    if not signals:
        return '<div class="empty-box">未触发配比诊断信号。</div>'
    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    ordered = sorted(signals, key=lambda s: sev_rank.get(str(s.get("severity", "info")).lower(), 5))
    cards = []
    for sig in ordered:
        sev = str(sig.get("severity") or "info").lower()
        badge_cls = f"badge-{sev}" if sev in ("critical", "high", "medium", "low") else "badge-info"
        mval = sig.get("metric_value")
        munit = str(sig.get("metric_unit") or "")
        metric_badge = f'<span class="metric-pill">{html.escape(str(mval))}{html.escape(munit)}</span>' if mval is not None else ""
        cards.append(
            f'<div class="signal-card">'
            f'<div class="signal-head">'
            f'<span class="badge {badge_cls}">{html.escape(sev.upper())}</span>'
            f'<span class="signal-cat">{html.escape(str(sig.get("category") or ""))}</span>'
            f"{metric_badge}"
            f"</div>"
            f'<div class="signal-title">{html.escape(str(sig.get("title") or sig.get("id") or ""))}</div>'
            f'<div class="signal-detail">{html.escape(str(sig.get("detail") or ""))}</div>'
            f'<div class="signal-rec"><b>配比建议：</b>{html.escape(str(sig.get("recommendation") or ""))}</div>'
            f"</div>"
        )
    return '<div class="signals-grid">' + "".join(cards) + "</div>"


def _build_long_tail_table_html(report: Dict[str, Any]) -> str:
    rows = (report.get("concentration_and_chunking") or {}).get("long_tail_top100") or []
    if not rows:
        return '<div class="empty-box">无 Top-100 长尾文档清单。</div>'
    trs = []
    for r in rows[:30]:
        trs.append(
            "<tr>"
            f"<td>{int(_safe_float(r.get('rank')))}</td>"
            f"<td>{html.escape(str(r.get('source_id') or ''))}</td>"
            f"<td>{html.escape(str(r.get('modality') or ''))}</td>"
            f"<td>{html.escape(str(r.get('semantic_slice') or ''))}</td>"
            f"<td class=\"num\">{_fmt_int(r.get('est_tokens'))}</td>"
            f"<td class=\"num\">{_fmt_int(r.get('exact_tokens'))}</td>"
            f"<td class=\"num\">{_fmt_int(r.get('qasm_qubits')) if r.get('qasm_qubits') else '—'}</td>"
            f"<td class=\"path-cell\">{html.escape(str(r.get('source_path') or ''))}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr><th>#</th><th>Source</th><th>Modality</th><th>Semantic Slice</th>"
        "<th>Est Tokens</th><th>Exact Tokens</th><th>Qubits</th><th>Source Path</th></tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )


def _collect_source_table_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for split_name in ("train", "eval_isolated"):
        by_src = (report.get(split_name) or {}).get("by_source") or {}
        for sid, info in by_src.items():
            est_stats = info.get("est_token_stats") or {}
            rows.append(
                {
                    "split": split_name,
                    "source_id": sid,
                    "source_name": str(info.get("source_name") or sid),
                    "tier_bucket": str(info.get("tier_bucket") or split_name),
                    "functional_category": str(info.get("functional_category") or "UNCLASSIFIED"),
                    "stage_tag": str(info.get("stage_tag") or ""),
                    "dominant_modality": str(info.get("dominant_modality") or ""),
                    "dominant_license": str(info.get("dominant_license") or ""),
                    "record_count": int(_safe_float(info.get("record_count"))),
                    "est_tokens": int(_safe_float(info.get("est_tokens"))),
                    "token_share_pct": round(_safe_float(info.get("token_share_pct")), 3),
                    "exact_tokens": int(_safe_float(info.get("exact_tokens"))) if info.get("exact_tokens") is not None else None,
                    "real_to_est_ratio": round(_safe_float(info.get("real_to_est_ratio")), 3) if info.get("real_to_est_ratio") is not None else None,
                    "p50": int(_safe_float(est_stats.get("p50"))),
                    "p95": int(_safe_float(est_stats.get("p95"))),
                    "max": int(_safe_float(est_stats.get("max"))),
                    "cjk_pct": round(_safe_float(info.get("cjk_char_ratio")) * 100.0, 2),
                }
            )
    rows.sort(key=lambda r: r["est_tokens"], reverse=True)
    return rows


# ---------------------------------------------------------------------------
# Full HTML Page Assembly
# ---------------------------------------------------------------------------
def _assemble_dashboard_html(report: Dict[str, Any]) -> str:
    plotly_js = po.get_plotlyjs()
    meta = report.get("meta") or {}
    generated_at = str(meta.get("generated_at") or "")
    shards = int(_safe_float(meta.get("shards_scanned")))

    # Build all Plotly figure HTML snippets (sharing single embedded plotly.js)
    div_src_cmp = _fig_to_div(_build_source_comparison_fig(report))
    div_lorenz = _fig_to_div(_build_lorenz_fig(report))
    div_lb_doc = _fig_to_div(_build_length_bucket_fig(report, metric="doc"))
    div_lb_tok = _fig_to_div(_build_length_bucket_fig(report, metric="token"))
    div_win_sim = _fig_to_div(_build_window_sim_fig(report))

    cross = report.get("cross_tabs") or {}
    div_hm_tsm = _fig_to_div(
        _build_heatmap_fig(
            cross.get("tier_x_stage_x_modality") or [],
            row_fn=lambda r: f"{_extract_value(r, ('tier_bucket', 'tier'), 'unknown')} | {_extract_value(r, ('stage_tag', 'stage'), 'unknown')}",
            col_key="modality",
            title="Tier × Stage × Modality Token 分布热力图 (M Tokens)",
            colorscale="YlGnBu",
        )
    )
    div_hm_fcm = _fig_to_div(
        _build_heatmap_fig(
            cross.get("functional_category_x_modality") or [],
            row_fn=lambda r: FUNCTIONAL_CATEGORY_LABELS.get(
                str(_extract_value(r, ("functional_category", "category"), "UNCLASSIFIED")),
                str(_extract_value(r, ("functional_category", "category"), "UNCLASSIFIED")),
            ),
            col_key="modality",
            title="功能分类 (F1-F6) × Modality Token 分布热力图 (M Tokens)",
            colorscale="PuBuGn",
        )
    )
    div_sem = _fig_to_div(_build_semantic_slices_fig(report))

    f_q, f_2q, f_fam, f_gate = _build_qasm_figs(report)
    div_q, div_2q, div_fam, div_gate = (_fig_to_div(f_q), _fig_to_div(f_2q), _fig_to_div(f_fam), _fig_to_div(f_gate))

    f_fun, f_dec = _build_funnel_figs(report)
    div_fun, div_dec = _fig_to_div(f_fun), _fig_to_div(f_dec)

    f_cjk, f_prog, f_neura, f_adp = _build_lang_adapter_figs(report)
    div_cjk, div_prog, div_neura, div_adp = (_fig_to_div(f_cjk), _fig_to_div(f_prog), _fig_to_div(f_neura), _fig_to_div(f_adp))

    f_jsd, f_alg, f_tok = _build_alignment_calib_figs(report)
    div_jsd, div_alg, div_tok = _fig_to_div(f_jsd), _fig_to_div(f_alg), _fig_to_div(f_tok)

    kpi_html = _build_kpi_cards_html(report)
    signals_html = _build_mixing_signals_html(report)
    long_tail_html = _build_long_tail_table_html(report)
    source_rows_json = json.dumps(_collect_source_table_rows(report), ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI4S 语料库全量细粒度分布分析看板</title>
<script type="text/javascript">{plotly_js}</script>
<style>
:root {{
  --bg: #F8FAFC;
  --surface: #FFFFFF;
  --surface-alt: #F1F5F9;
  --text: #0F172A;
  --muted: #475569;
  --border: #E2E8F0;
  --accent: #0072B2;
  --accent-soft: #E0F2FE;
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.07);
}}
body.dark {{
  --bg: #0B1120;
  --surface: #111827;
  --surface-alt: #1E293B;
  --text: #F1F5F9;
  --muted: #94A3B8;
  --border: #334155;
  --accent: #56B4E9;
  --accent-soft: #1E3A5F;
  --shadow: 0 1px 4px rgba(0, 0, 0, 0.35);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
  line-height: 1.5;
}}
.header {{
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 18px 28px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
}}
.header h1 {{ margin: 0; font-size: 20px; font-weight: 700; }}
.header-meta {{ font-size: 12.5px; color: var(--muted); margin-top: 2px; }}
.theme-btn {{
  background: var(--surface-alt);
  color: var(--text);
  border: 1px solid var(--border);
  padding: 7px 14px;
  border-radius: 8px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
}}
.container {{ max-width: 1520px; margin: 0 auto; padding: 20px 24px 48px; }}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}}
.kpi-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  box-shadow: var(--shadow);
}}
.kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.02em; }}
.kpi-value {{ font-size: 22px; font-weight: 700; color: var(--accent); margin: 4px 0; }}
.kpi-sub {{ font-size: 12px; color: var(--muted); }}
.tab-bar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 18px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
}}
.tab-btn {{
  background: var(--surface);
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 14px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
  transition: all 0.15s ease;
}}
.tab-btn:hover {{ color: var(--text); border-color: var(--accent); }}
.tab-btn.active {{
  background: var(--accent);
  color: #FFFFFF;
  border-color: var(--accent);
}}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(560px, 1fr));
  gap: 16px;
  margin-bottom: 16px;
}}
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}}
.card h3 {{ margin: 0 0 10px; font-size: 15px; color: var(--text); }}
.signals-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 12px;
}}
.signal-card {{
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}}
.signal-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }}
.badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #FFF; }}
.badge-critical {{ background: #B91C1C; }}
.badge-high {{ background: #D55E00; }}
.badge-medium {{ background: #B89300; }}
.badge-low {{ background: #0072B2; }}
.badge-info {{ background: #64748B; }}
.signal-cat {{ font-size: 11.5px; color: var(--muted); font-weight: 600; }}
.metric-pill {{
  margin-left: auto;
  font-size: 11.5px;
  font-weight: 700;
  background: var(--accent-soft);
  color: var(--accent);
  padding: 2px 8px;
  border-radius: 6px;
}}
.signal-title {{ font-weight: 700; font-size: 14px; margin-bottom: 4px; }}
.signal-detail {{ font-size: 12.5px; color: var(--muted); margin-bottom: 6px; }}
.signal-rec {{ font-size: 12.5px; color: var(--text); }}
.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin-bottom: 12px;
}}
.controls input, .controls select {{
  background: var(--surface-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 7px 12px;
  font-size: 13px;
}}
.table-wrap {{ overflow-x: auto; }}
.data-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}}
.data-table th, .data-table td {{
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  white-space: nowrap;
}}
.data-table th {{
  background: var(--surface-alt);
  font-weight: 700;
  cursor: pointer;
  user-select: none;
  position: sticky;
  top: 0;
}}
.data-table tr:hover td {{ background: var(--surface-alt); }}
.data-table td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.path-cell {{ max-width: 320px; overflow: hidden; text-overflow: ellipsis; }}
.empty-box {{ padding: 24px; text-align: center; color: var(--muted); }}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>AI4S 语料库全量细粒度分布分析看板</h1>
    <div class="header-meta">100% 离线交互式诊断面板 · 分片数: {shards} · 生成时间: {html.escape(generated_at)}</div>
  </div>
  <button class="theme-btn" id="themeToggle" onclick="toggleTheme()">切换深色 / 浅色主题</button>
</div>

<div class="container">
  <div class="kpi-grid">{kpi_html}</div>

  <div class="tab-bar" role="tablist">
    <button class="tab-btn active" data-tab="tab-overview" onclick="openTab('tab-overview', this)">1. 总览与源集中度</button>
    <button class="tab-btn" data-tab="tab-context" onclick="openTab('tab-context', this)">2. 上下文与截断</button>
    <button class="tab-btn" data-tab="tab-cross" onclick="openTab('tab-cross', this)">3. 交叉矩阵与语义切片</button>
    <button class="tab-btn" data-tab="tab-qasm" onclick="openTab('tab-qasm', this)">4. QASM 结构剖析</button>
    <button class="tab-btn" data-tab="tab-funnel" onclick="openTab('tab-funnel', this)">5. 管线漏斗与去污染</button>
    <button class="tab-btn" data-tab="tab-lang" onclick="openTab('tab-lang', this)">6. 语言质量与专项解包</button>
    <button class="tab-btn" data-tab="tab-align" onclick="openTab('tab-align', this)">7. 对齐、词表校准与配比信号</button>
    <button class="tab-btn" data-tab="tab-sources" onclick="openTab('tab-sources', this)">8. 全源检索表 (Source Explorer)</button>
  </div>

  <section id="tab-overview" class="tab-panel active">
    <div class="grid-2">
      <div class="card">{div_src_cmp}</div>
      <div class="card">{div_lorenz}</div>
    </div>
  </section>

  <section id="tab-context" class="tab-panel">
    <div class="grid-2">
      <div class="card">{div_lb_doc}</div>
      <div class="card">{div_lb_tok}</div>
    </div>
    <div class="card">{div_win_sim}</div>
    <div class="card">
      <h3>全库最长文档 Top-30 (摘自 long_tail_top100)</h3>
      {long_tail_html}
    </div>
  </section>

  <section id="tab-cross" class="tab-panel">
    <div class="grid-2">
      <div class="card">{div_hm_tsm}</div>
      <div class="card">{div_hm_fcm}</div>
    </div>
    <div class="card">{div_sem}</div>
  </section>

  <section id="tab-qasm" class="tab-panel">
    <div class="grid-2">
      <div class="card">{div_q}</div>
      <div class="card">{div_2q}</div>
    </div>
    <div class="grid-2">
      <div class="card">{div_fam}</div>
      <div class="card">{div_gate}</div>
    </div>
  </section>

  <section id="tab-funnel" class="tab-panel">
    <div class="grid-2">
      <div class="card">{div_fun}</div>
      <div class="card">{div_dec}</div>
    </div>
  </section>

  <section id="tab-lang" class="tab-panel">
    <div class="grid-2">
      <div class="card">{div_cjk}</div>
      <div class="card">{div_prog}</div>
    </div>
    <div class="grid-2">
      <div class="card">{div_neura}</div>
      <div class="card">{div_adp}</div>
    </div>
  </section>

  <section id="tab-align" class="tab-panel">
    <div class="grid-2">
      <div class="card">{div_jsd}</div>
      <div class="card">{div_alg}</div>
    </div>
    <div class="card">{div_tok}</div>
    <div class="card">
      <h3>自动化配比诊断信号 (Actionable Mixing Signals)</h3>
      {signals_html}
    </div>
  </section>

  <section id="tab-sources" class="tab-panel">
    <div class="card">
      <h3>全数据源明细表 (支持搜索、分层筛选与列排序)</h3>
      <div class="controls">
        <input id="srcSearch" type="text" placeholder="搜索 source_id / 名称 / 模态 / 许可..." oninput="renderSourceTable()" style="min-width: 280px;" />
        <select id="tierFilter" onchange="renderSourceTable()">
          <option value="all">全部视图 (All)</option>
          <option value="train">全部训练集 (All-Train)</option>
          <option value="train_tier1_permissive">Train Tier-1 Permissive</option>
          <option value="train_tier2_research">Train Tier-2 Research</option>
          <option value="eval_isolated">Eval Isolated</option>
        </select>
        <span id="srcCountInfo" style="font-size:12.5px; color: var(--muted);"></span>
      </div>
      <div class="table-wrap">
        <table class="data-table" id="sourceTable">
          <thead>
            <tr>
              <th onclick="sortSources('source_id')">Source ID ⇅</th>
              <th onclick="sortSources('tier_bucket')">Tier ⇅</th>
              <th onclick="sortSources('functional_category')">F-Cat ⇅</th>
              <th onclick="sortSources('stage_tag')">Stage ⇅</th>
              <th onclick="sortSources('dominant_modality')">主模态 ⇅</th>
              <th onclick="sortSources('dominant_license')">主许可 ⇅</th>
              <th onclick="sortSources('record_count')">Docs ⇅</th>
              <th onclick="sortSources('est_tokens')">Est Tokens ⇅</th>
              <th onclick="sortSources('token_share_pct')">Tok% ⇅</th>
              <th onclick="sortSources('exact_tokens')">Exact Tokens ⇅</th>
              <th onclick="sortSources('real_to_est_ratio')">Real/Est ⇅</th>
              <th onclick="sortSources('p50')">P50 ⇅</th>
              <th onclick="sortSources('p95')">P95 ⇅</th>
              <th onclick="sortSources('max')">Max ⇅</th>
              <th onclick="sortSources('cjk_pct')">CJK% ⇅</th>
            </tr>
          </thead>
          <tbody id="sourceTableBody"></tbody>
        </table>
      </div>
    </div>
  </section>
</div>

<script type="text/javascript">
const SOURCE_ROWS = {source_rows_json};
let sortCol = "est_tokens";
let sortAsc = false;

function applyPlotlyTheme(isDark) {{
  if (!window.Plotly) return;
  const textCol = isDark ? "#E2E8F0" : "#1E293B";
  const titleCol = isDark ? "#F8FAFC" : "#0F172A";
  const plotBg = isDark ? "rgba(30,41,59,0.55)" : "rgba(248,250,252,0.7)";
  const legendBg = isDark ? "rgba(15,23,42,0.85)" : "rgba(255,255,255,0.85)";
  const gridCol = isDark ? "#334155" : "#E2E8F0";
  document.querySelectorAll(".plotly-graph-div").forEach(el => {{
    try {{
      Plotly.relayout(el, {{
        "font.color": textCol,
        "title.font.color": titleCol,
        "plot_bgcolor": plotBg,
        "legend.bgcolor": legendBg,
        "xaxis.gridcolor": gridCol,
        "yaxis.gridcolor": gridCol,
      }});
    }} catch (e) {{}}
  }});
}}

function toggleTheme() {{
  const isDark = document.body.classList.toggle("dark");
  applyPlotlyTheme(isDark);
}}

function openTab(tabId, btn) {{
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  const panel = document.getElementById(tabId);
  if (panel) panel.classList.add("active");
  if (btn) btn.classList.add("active");
  if (window.Plotly && panel) {{
    panel.querySelectorAll(".plotly-graph-div").forEach(el => {{
      try {{ Plotly.Plots.resize(el); }} catch (e) {{}}
    }});
  }}
}}

function fmtNum(v) {{
  if (v === null || v === undefined) return "—";
  return Number(v).toLocaleString();
}}

function escHtml(s) {{
  return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}}[c]));
}}

function sortSources(col) {{
  if (sortCol === col) {{
    sortAsc = !sortAsc;
  }} else {{
    sortCol = col;
    sortAsc = (typeof SOURCE_ROWS[0]?.[col] === "string");
  }}
  renderSourceTable();
}}

function renderSourceTable() {{
  const q = (document.getElementById("srcSearch").value || "").trim().toLowerCase();
  const tier = document.getElementById("tierFilter").value;
  let filtered = SOURCE_ROWS.filter(r => {{
    if (tier === "train" && r.split !== "train") return false;
    if (tier !== "all" && tier !== "train" && r.tier_bucket !== tier) return false;
    if (q) {{
      const hay = (r.source_id + " " + r.source_name + " " + r.dominant_modality + " " + r.dominant_license + " " + r.functional_category + " " + r.stage_tag).toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  filtered.sort((a, b) => {{
    let va = a[sortCol], vb = b[sortCol];
    if (va === null || va === undefined) va = sortAsc ? Infinity : -Infinity;
    if (vb === null || vb === undefined) vb = sortAsc ? Infinity : -Infinity;
    if (typeof va === "string" || typeof vb === "string") {{
      return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
    }}
    return sortAsc ? (va - vb) : (vb - va);
  }});

  document.getElementById("srcCountInfo").textContent = "匹配 " + filtered.length + " / " + SOURCE_ROWS.length + " 个数据源";
  const tbody = document.getElementById("sourceTableBody");
  tbody.innerHTML = filtered.map(r => `
    <tr>
      <td title="${{escHtml(r.source_name)}}"><b>${{escHtml(r.source_id)}}</b></td>
      <td>${{escHtml(r.tier_bucket)}}</td>
      <td>${{escHtml(r.functional_category)}}</td>
      <td>${{escHtml(r.stage_tag)}}</td>
      <td>${{escHtml(r.dominant_modality)}}</td>
      <td>${{escHtml(r.dominant_license)}}</td>
      <td class="num">${{fmtNum(r.record_count)}}</td>
      <td class="num">${{fmtNum(r.est_tokens)}}</td>
      <td class="num">${{r.token_share_pct.toFixed(2)}}%</td>
      <td class="num">${{fmtNum(r.exact_tokens)}}</td>
      <td class="num">${{r.real_to_est_ratio !== null ? r.real_to_est_ratio.toFixed(2) + "×" : "—"}}</td>
      <td class="num">${{fmtNum(r.p50)}}</td>
      <td class="num">${{fmtNum(r.p95)}}</td>
      <td class="num">${{fmtNum(r.max)}}</td>
      <td class="num">${{r.cjk_pct.toFixed(2)}}%</td>
    </tr>
  `).join("");
}}

renderSourceTable();
</script>
</body>
</html>
"""


def render_dashboard(report: Dict[str, Any], output_dir: Path) -> Optional[Path]:
    """Render a single-file 100% offline interactive HTML dashboard from a distribution report.

    Args:
        report: Parsed ``distribution_report.json`` dictionary.
        output_dir: Root analytics output directory; writes ``Path(output_dir) / "dashboard.html"``.

    Returns:
        Path to the generated ``dashboard.html``, or ``None`` if ``plotly`` is unavailable.
    """
    if not HAS_PLOTLY:
        sys.stderr.write(
            "[dashboard] plotly unavailable in current Python interpreter; "
            "skipping interactive HTML dashboard rendering.\n"
        )
        return None

    out_path = Path(output_dir) / "dashboard.html"
    content = _assemble_dashboard_html(report)
    return atomic_write_text(out_path, content)
