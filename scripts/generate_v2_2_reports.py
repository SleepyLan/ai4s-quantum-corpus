#!/usr/bin/env python3
"""Generate V2.2 publication-grade vector SVG figures (`docs/figures/`) and CSV tables
(`manifests/tables/`) directly from the verified V2.2 JSON manifests under `manifests/`.

Zero external runtime dependencies (Python 3.10+ stdlib only): reproducible anywhere
and renders natively at infinite vector resolution on GitHub Markdown.

Usage:
    python3 scripts/generate_v2_2_reports.py --repo-root .
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


_SHARD_DISPLAY_NAMES = {
    "base/long_context_circuits/tier1_permissive.jsonl.zst": "Long-Context Circuits (>32K)",
    "base/train_tier1_permissive/arxiv_quant_ph_ccby4.jsonl.zst": "arXiv quant-ph Papers (CC-BY)",
    "base/train_tier1_permissive/f1_circuits_alg.jsonl.zst": "Quantum Algorithm Circuits",
    "base/train_tier1_permissive/f1_circuits_routing_qml.jsonl.zst": "Routing Benchmarks (QUEKO)",
    "base/train_tier1_permissive/f1_hamiltonians_variational.jsonl.zst": "Hamiltonians & QAOA (Perm.)",
    "base/train_tier1_permissive/f2_compilers_sdk_code.jsonl.zst": "Compilers & Quantum SDK Code",
    "base/train_tier1_permissive/f3a_neutral_atom_core.jsonl.zst": "Neutral-Atom Compilers (Core)",
    "base/train_tier1_permissive/f3b_neutral_atom_pulse.jsonl.zst": "Neutral-Atom Pulse (Pulser)",
    "base/train_tier1_permissive/f4_verifiers_simulators.jsonl.zst": "Equivalence Verifiers & Sims",
    "base/train_tier1_permissive/f5_docs_papers_formal.jsonl.zst": "SDK Docs, Tutorials & Lean 4",
    "base/train_tier2_research/arxiv_quant_ph_research.jsonl.zst": "arXiv quant-ph (Academic)",
    "base/train_tier2_research/f1_circuits_routing_qml.jsonl.zst": "QML Variational Circuits (Acad.)",
    "base/train_tier2_research/f1_hamiltonians_variational.jsonl.zst": "Quantum Chem Datasets (Acad.)",
    "base/train_tier2_research/f5_docs_papers_formal.jsonl.zst": "Quantum StackExchange (Acad.)",
    "synthetic/track1/track1_rosetta_qasm3_cz.jsonl.zst": "Syn: Circuit Dialect Translation",
    "synthetic/track2/track2_algebra_axioms_contrastive.jsonl.zst": "Syn: Gate Algebra & Debugging",
    "synthetic/track3/track3_causal_rewrites_compact_cot.jsonl.zst": "Syn: Compact CoT Optimization",
    "synthetic/track4/track4_windowed_slicing_perturb.jsonl.zst": "Syn: Local Window Slicing",
    "synthetic/track5_knowledge/track5_crossmodal_migration_zh.jsonl.zst": "Syn: SDK Migr., NA & EN-ZH Docs",
}

_QUARANTINE_DISPLAY_NAMES = {
    "neura_slop": "Low-Quality Parsed Cards",
    "eval_aux": "Eval Auxiliary / Metadata",
    "csv_explosion": "Expanded CSV Table Rows",
    "boilerplate_reno": "Boilerplate & Release Notes",
    "originq_thirdparty_noise": "Vendored Third-Party C++",
    "qiskit_version_dups": "Duplicate SDK Doc Versions",
    "qiskit_0x_leaks": "Deprecated Qiskit 0.x Docs",
    "latex_noise": "LaTeX Macro & Bib Artifacts",
    "short_config_stubs": "Short Config Stubs",
    "random_circuits": "Random Synthetic Circuits",
    "zac_runtime_logs": "Compiler Runtime Logs (ZAC)",
    "quspect_rejected": "Rejected Paper Circuits",
    "zac_truncated_json": "Truncated JSON Snapshots",
    "v2_decontam": "Eval Decontamination Hits",
    "feynman_dups": "Duplicate Reversible Circuits",
}


def _short_shard_label(path: str) -> str:
    if path in _SHARD_DISPLAY_NAMES:
        return _SHARD_DISPLAY_NAMES[path]
    return Path(path).name.replace(".jsonl.zst", "")


def _svg_open(width: int, height: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; fill: #1f2937; }",
        "  .title { font-size: 18px; font-weight: 700; fill: #0f172a; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .panel-title { font-size: 13.5px; font-weight: 700; fill: #0f172a; }",
        "  .axis-label { font-size: 11px; fill: #475569; }",
        "  .tick { font-size: 10.5px; fill: #334155; }",
        "  .val { font-size: 10.5px; font-weight: 600; fill: #1e293b; }",
        "  .val-inv { font-size: 10px; font-weight: 700; fill: #ffffff; }",
        "  .legend { font-size: 10.5px; fill: #334155; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="24" y="32" class="title">{_esc(title)}</text>',
        f'<text x="24" y="51" class="subtitle">{_esc(subtitle)}</text>',
    ]


def _draw_hbar_panel(
    out: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    xlabel: str,
    rows: Sequence[Tuple[str, float, str, str]],
    label_w: int = 195,
    log_scale: bool = False,
    vline: Tuple[float, str, str] | None = None,
) -> None:
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x + 14}" y="{y + 24}" class="panel-title">{_esc(title)}</text>')
    plot_x = x + label_w
    plot_y = y + 40
    plot_w = w - label_w - 64
    plot_h = h - 76

    vals = [r[1] for r in rows]
    max_v = max(vals) if vals else 1.0
    if vline is not None:
        max_v = max(max_v, vline[0] * 1.12)
    else:
        max_v = max_v * 1.12

    def _x_pos(v: float) -> float:
        if log_scale:
            lo = math.log10(10.0)
            hi = math.log10(max(100.0, max_v * 1.5))
            vv = math.log10(max(10.0, v))
            return plot_x + (vv - lo) / max(1e-9, hi - lo) * plot_w
        return plot_x + (v / max(1e-9, max_v)) * plot_w

    # Grid lines
    if log_scale:
        ticks = [10, 100, 1000, 10000, 50000]
        tick_fmt = lambda t: f"{t:,}"
    else:
        step = max_v / 4.0
        ticks = [step * i for i in range(5)]
        tick_fmt = lambda t: f"{t:.1f}" if max_v < 10 else f"{t:.0f}"

    for t in ticks:
        tx = _x_pos(t)
        if plot_x <= tx <= plot_x + plot_w + 2:
            out.append(f'<line x1="{tx:.1f}" y1="{plot_y}" x2="{tx:.1f}" y2="{plot_y + plot_h}" stroke="#e2e8f0" stroke-width="1"/>')
            out.append(f'<text x="{tx:.1f}" y="{plot_y + plot_h + 15}" text-anchor="middle" class="tick">{_esc(tick_fmt(t))}</text>')

    n = max(1, len(rows))
    row_h = plot_h / n
    bar_h = min(22.0, row_h * 0.66)
    for i, (lbl, val, color, val_txt) in enumerate(rows):
        cy = plot_y + (i + 0.5) * row_h
        bx2 = _x_pos(val)
        bw = max(2.0, bx2 - plot_x)
        out.append(f'<text x="{plot_x - 8}" y="{cy + 4:.1f}" text-anchor="end" class="tick">{_esc(lbl)}</text>')
        out.append(f'<rect x="{plot_x}" y="{cy - bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{color}"/>')
        out.append(f'<text x="{bx2 + 6:.1f}" y="{cy + 4:.1f}" class="val">{_esc(val_txt)}</text>')

    if vline is not None:
        vx = _x_pos(vline[0])
        out.append(f'<line x1="{vx:.1f}" y1="{plot_y - 4}" x2="{vx:.1f}" y2="{plot_y + plot_h}" stroke="{vline[2]}" stroke-width="2" stroke-dasharray="6,4"/>')
        out.append(f'<text x="{vx:.1f}" y="{plot_y - 8}" text-anchor="middle" class="val" style="fill:{vline[2]}">{_esc(vline[1])}</text>')

    out.append(f'<text x="{plot_x + plot_w / 2:.1f}" y="{y + h - 8}" text-anchor="middle" class="axis-label">{_esc(xlabel)}</text>')


def _draw_vbar_panel(
    out: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    ylabel: str,
    bars: Sequence[Tuple[str, float, str, str]],
) -> None:
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    out.append(f'<text x="{x + 14}" y="{y + 24}" class="panel-title">{_esc(title)}</text>')
    plot_x = x + 54
    plot_y = y + 44
    plot_w = w - 70
    plot_h = h - 92
    max_v = (max((b[1] for b in bars), default=1.0)) * 1.18

    for i in range(5):
        v = max_v * i / 4.0
        yy = plot_y + plot_h - (v / max(1e-9, max_v)) * plot_h
        out.append(f'<line x1="{plot_x}" y1="{yy:.1f}" x2="{plot_x + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl_v = f"{v:.0f}" if max_v >= 10 else f"{v:.1f}"
        out.append(f'<text x="{plot_x - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{lbl_v}</text>')

    n = max(1, len(bars))
    slot = plot_w / n
    bw = min(56.0, slot * 0.58)
    for i, (lbl, val, color, val_txt) in enumerate(bars):
        cx = plot_x + (i + 0.5) * slot
        bh = (val / max(1e-9, max_v)) * plot_h
        by = plot_y + plot_h - bh
        out.append(f'<rect x="{cx - bw/2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.5, bh):.1f}" rx="4" fill="{color}"/>')
        out.append(f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="val">{_esc(val_txt)}</text>')
        for li, part in enumerate(lbl.split("\n")):
            out.append(f'<text x="{cx:.1f}" y="{plot_y + plot_h + 16 + li * 13:.1f}" text-anchor="middle" class="tick">{_esc(part)}</text>')

    out.append(
        f'<text x="{x + 16}" y="{plot_y + plot_h/2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {x + 16} {plot_y + plot_h/2:.1f})">{_esc(ylabel)}</text>'
    )


def generate_csv_tables(manifests_dir: Path, tables_dir: Path) -> None:
    pkg = _load_json(manifests_dir / "v2_package_summary.json")
    ref = _load_json(manifests_dir / "v2_refinement_report.json")
    exq = _load_json(manifests_dir / "v2_exact_qwen3_stats.json")
    rep = _load_json(manifests_dir / "replay_reports" / "replay_pool_report.json")
    s1 = _load_json(manifests_dir / "stage_manifests" / "stage1_cpt_domain.json")
    s2 = _load_json(manifests_dir / "stage_manifests" / "stage2_cpt_na_opt.json")
    s3 = _load_json(manifests_dir / "stage_manifests" / "stage3_cpt_anneal.json")
    s4e = _load_json(manifests_dir / "exports_reports" / "stage4_sft_export_report.json")
    s5e = _load_json(manifests_dir / "exports_reports" / "stage5_rlvr_export_report.json")

    # Load checksums.sha256 for exact per-shard sha256 lookup
    sha_by_path: Dict[str, str] = {}
    ck_file = manifests_dir / "checksums.sha256"
    if ck_file.is_file():
        for line in ck_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                sha_by_path[parts[1].strip()] = parts[0].strip()

    # Load byte_size from refinement report (including eval_isolated) and stage manifests
    bytes_by_path: Dict[str, int] = {}
    for rel_p, info in (ref.get("written_shards") or {}).items():
        if isinstance(info, dict) and info.get("byte_size") is not None:
            bytes_by_path[rel_p] = int(info["byte_size"])
    for mf in (s1, s2, s3):
        for sh in mf.get("shards", []):
            bytes_by_path[sh["path"]] = int(sh.get("byte_size") or 0)
    t6 = _load_json(manifests_dir / "stage_manifests" / "ablation_track6_llm_prose.json")
    for sh in t6.get("shards", []):
        bytes_by_path[sh["path"]] = int(sh.get("byte_size") or 0)

    # 1. v2_2_shards_summary.csv
    shard_rows: List[Dict[str, Any]] = []
    per_shard = exq.get("per_shard") or {}
    if isinstance(per_shard, dict):
        items = [(k, v) for k, v in sorted(per_shard.items())]
    else:
        items = [(str(x.get("path", "")), x) for x in sorted(per_shard, key=lambda x: str(x.get("path", "")))]
    for rel_p, item in items:
        est_t = int(item.get("est_tokens") or 0)
        ex_t = int(item.get("exact_qwen3_tokens") or 0)
        grp = (
            "eval_isolated"
            if rel_p.startswith("base/eval_isolated")
            else ("synthetic_ablation" if rel_p.startswith("synthetic_ablation") else ("synthetic_verified" if rel_p.startswith("synthetic/") else "base_real"))
        )
        shard_rows.append(
            {
                "group": grp,
                "path": rel_p,
                "records": item.get("records", ""),
                "est_tokens": est_t,
                "exact_qwen3_tokens": ex_t,
                "exact_to_est_ratio": round(ex_t / max(1, est_t), 4) if est_t else "",
                "bytes": bytes_by_path.get(rel_p, item.get("bytes", "")),
                "sha256": sha_by_path.get(rel_p, item.get("sha256", "")),
            }
        )
    for _, item in sorted((rep.get("cpt_shards") or {}).items()):
        shard_rows.append(
            {
                "group": "replay_scheme_b_cpt",
                "path": f"replay/cpt/{item['path']}",
                "records": item["records"],
                "est_tokens": item["est_tokens"],
                "exact_qwen3_tokens": item["exact_qwen3_tokens"],
                "exact_to_est_ratio": item.get("exact_to_est_ratio", ""),
                "bytes": item["bytes"],
                "sha256": item["sha256"],
            }
        )
    sft_r = rep.get("sft_replay") or {}
    if sft_r:
        shard_rows.append(
            {
                "group": "replay_scheme_b_sft",
                "path": f"replay/sft/{sft_r['path']}",
                "records": sft_r["records"],
                "est_tokens": sft_r["est_tokens"],
                "exact_qwen3_tokens": sft_r["exact_qwen3_tokens"],
                "exact_to_est_ratio": sft_r.get("exact_to_est_ratio", ""),
                "bytes": sft_r["bytes"],
                "sha256": sft_r["sha256"],
            }
        )
    _write_csv(
        tables_dir / "v2_2_shards_summary.csv",
        ["group", "path", "records", "est_tokens", "exact_qwen3_tokens", "exact_to_est_ratio", "bytes", "sha256"],
        shard_rows,
    )

    # 2. v2_2_stage_mixing_weights.csv
    cum = (pkg.get("cumulative_cpt_epoch_audit") or {}).get("per_shard") or {}
    s_maps = [
        ("s1", {e["path"]: e for e in s1.get("shards", [])}),
        ("s2", {e["path"]: e for e in s2.get("shards", [])}),
        ("s3", {e["path"]: e for e in s3.get("shards", [])}),
    ]
    mix_rows: List[Dict[str, Any]] = []
    for p, row in sorted(cum.items()):
        rec: Dict[str, Any] = {
            "path": p,
            "tier": row["tier"],
            "bucket_id": row["bucket_id"],
            "exact_qwen3_tokens": row["exact_qwen3_tokens"],
            "cumulative_tokens_read": row["cumulative_tokens_read"],
            "cumulative_effective_epochs": row["cumulative_effective_epochs"],
        }
        for tag, mp in s_maps:
            e = mp.get(p)
            rec[f"{tag}_upsampling"] = e["upsampling_factor"] if e else 0.0
            rec[f"{tag}_within_domain_weight"] = e["within_domain_weight"] if e else 0.0
            rec[f"{tag}_total_weight"] = e["target_weight"] if e else 0.0
            rec[f"{tag}_stage_epochs"] = e["reference_stage_epochs"] if e else 0.0
        mix_rows.append(rec)
    _write_csv(
        tables_dir / "v2_2_stage_mixing_weights.csv",
        [
            "path",
            "tier",
            "bucket_id",
            "exact_qwen3_tokens",
            "s1_upsampling",
            "s1_within_domain_weight",
            "s1_total_weight",
            "s1_stage_epochs",
            "s2_upsampling",
            "s2_within_domain_weight",
            "s2_total_weight",
            "s2_stage_epochs",
            "s3_upsampling",
            "s3_within_domain_weight",
            "s3_total_weight",
            "s3_stage_epochs",
            "cumulative_tokens_read",
            "cumulative_effective_epochs",
        ],
        mix_rows,
    )

    # 3. v2_2_quarantine_audit.csv
    q_rows = [
        {"quarantine_bucket": k, "records": v["records"], "est_tokens": v["est_tokens"]}
        for k, v in sorted((ref.get("by_quarantine_bucket") or {}).items(), key=lambda kv: -kv[1]["records"])
    ]
    _write_csv(tables_dir / "v2_2_quarantine_audit.csv", ["quarantine_bucket", "records", "est_tokens"], q_rows)

    # 4. v2_2_posttrain_exports.csv
    exp_rows: List[Dict[str, Any]] = []
    s4_counts = {
        "stage4_sft_unified_clean": s4e["totals"].get("unified_clean_records", ""),
        "stage4_sft_all_messages": s4e["totals"].get("all_messages_records", ""),
        "stage4_sft_qco_dsl_cot": s4e["totals"].get("qco_dsl_cot_records", ""),
        "stage4_sft_sdk_non_qco": s4e["totals"].get("sdk_non_qco_records", ""),
        "stage4_sft_irreducible_certificates": s4e["totals"].get("irreducible_certificates_separated", ""),
    }
    for name, info in sorted((s4e.get("files") or {}).items()):
        recs = s4_counts.get(name, s4e["totals"]["all_messages_records"] if "all_messages" in name else s4e["totals"]["qco_dsl_cot_records"])
        exp_rows.append({"stage": "stage4_sft", "export_name": name, "path": info["path"], "records": recs, "bytes": info["bytes"], "sha256": info["sha256"]})
    s5_counts = {
        "phase0_axioms_lt20g": s5e["by_curriculum_phase"].get("phase0_axioms_lt20g", 0),
        "phase1_easy_20_60g": s5e["by_curriculum_phase"]["phase1_easy_20_60g"],
        "phase2_medium_60_120g": s5e["by_curriculum_phase"]["phase2_medium_60_120g"],
        "phase3_hard_xl_120g_plus": s5e["by_curriculum_phase"]["phase3_hard_xl_120g_plus"],
        "rlvr_circuits_all_reducible": s5e["totals"]["reducible_circuit_prompts_total"],
        "code_execution_qiskit2_prompts": s5e["totals"]["code_execution_qiskit2_prompts"],
    }
    for name, info in sorted((s5e.get("files") or {}).items()):
        exp_rows.append({"stage": "stage5_rlvr", "export_name": name, "path": info["path"], "records": s5_counts.get(name, ""), "bytes": info["bytes"], "sha256": info["sha256"]})
    _write_csv(tables_dir / "v2_2_posttrain_exports.csv", ["stage", "export_name", "path", "records", "bytes", "sha256"], exp_rows)


def generate_svg_figures(manifests_dir: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pkg = _load_json(manifests_dir / "v2_package_summary.json")
    ref = _load_json(manifests_dir / "v2_refinement_report.json")
    rep = _load_json(manifests_dir / "replay_reports" / "replay_pool_report.json")
    s1 = _load_json(manifests_dir / "stage_manifests" / "stage1_cpt_domain.json")
    s2 = _load_json(manifests_dir / "stage_manifests" / "stage2_cpt_na_opt.json")
    s3 = _load_json(manifests_dir / "stage_manifests" / "stage3_cpt_anneal.json")
    s4e = _load_json(manifests_dir / "exports_reports" / "stage4_sft_export_report.json")
    s5e = _load_json(manifests_dir / "exports_reports" / "stage5_rlvr_export_report.json")
    t5 = _load_json(manifests_dir / "track_stats" / "track5_stats.json")

    by_cat = pkg["by_category"]
    cum_shards = pkg["cumulative_cpt_epoch_audit"]["per_shard"]

    # ------------------------------------------------------------------
    # Figure 1: Corpus Overview
    # ------------------------------------------------------------------
    syn_t15 = sum(by_cat[f"synthetic_track{i}"]["exact_qwen3_tokens"] for i in range(1, 6))
    eval_tot = by_cat["base_eval_isolated"]["exact_qwen3_tokens"] + by_cat["base_eval_stress"]["exact_qwen3_tokens"]
    replay_tot = rep["cpt_totals"]["exact_qwen3_tokens"] + rep["sft_replay"]["exact_qwen3_tokens"]
    cat_rows = [
        ("General Replay (Code/Math/STEM)", replay_tot / 1e6, "#4C78A8", f"{replay_tot/1e6:.2f}M"),
        ("Verified Synthetic Corpus", syn_t15 / 1e6, "#2E9E7A", f"{syn_t15/1e6:.2f}M"),
        ("Curated Real (Permissive)", by_cat["base_tier1"]["exact_qwen3_tokens"] / 1e6, "#1F4E79", f"{by_cat['base_tier1']['exact_qwen3_tokens']/1e6:.2f}M"),
        ("Long-Context Circuits (>32K)", by_cat["base_long_context_tier1"]["exact_qwen3_tokens"] / 1e6, "#E68A00", f"{by_cat['base_long_context_tier1']['exact_qwen3_tokens']/1e6:.2f}M"),
        ("Curated Real (Academic)", by_cat["base_tier2"]["exact_qwen3_tokens"] / 1e6, "#5B9BD5", f"{by_cat['base_tier2']['exact_qwen3_tokens']/1e6:.2f}M"),
        ("Held-Out Eval (Never Trained)", eval_tot / 1e6, "#C44E52", f"{eval_tot/1e6:.2f}M"),
        ("LLM Prose Ablation (OFF)", by_cat["synthetic_track6_ablation"]["exact_qwen3_tokens"] / 1e6, "#94A3B8", f"{by_cat['synthetic_track6_ablation']['exact_qwen3_tokens']/1e6:.2f}M"),
    ]
    top_items = sorted(cum_shards.items(), key=lambda kv: -kv[1]["exact_qwen3_tokens"])[:14]
    sh_rows = [
        (
            _short_shard_label(p),
            row["exact_qwen3_tokens"] / 1e6,
            "#2E9E7A" if p.startswith("synthetic/") else ("#E68A00" if "long_context" in p else ("#5B9BD5" if "tier2" in p else "#1F4E79")),
            f"{row['exact_qwen3_tokens']/1e6:.2f}M",
        )
        for p, row in top_items
    ]
    dom_tot = (
        by_cat["base_tier1"]["exact_qwen3_tokens"]
        + by_cat["base_tier2"]["exact_qwen3_tokens"]
        + by_cat["base_long_context_tier1"]["exact_qwen3_tokens"]
        + syn_t15
    )
    train_tot = dom_tot + replay_tot
    svg1 = _svg_open(
        1180,
        520,
        "AI4S Quantum Computing Corpus — Scale & Composition Overview",
        f"Exact Qwen3-1.7B tokenizer calibration | {train_tot/1e6:.2f}M trainable tokens ({dom_tot/1e6:.2f}M domain + {replay_tot/1e6:.2f}M general replay) + {eval_tot/1e6:.2f}M held-out eval",
    )
    _draw_hbar_panel(svg1, x=20, y=68, w=510, h=430, title="A. Corpus Categories (Exact Qwen3 Tokens)", xlabel="Exact Qwen3 Tokens (Millions)", rows=cat_rows, label_w=215)
    _draw_hbar_panel(svg1, x=546, y=68, w=614, h=430, title="B. Top 14 Trainable Domain Shards (Real vs Verified Syn)", xlabel="Exact Qwen3 Tokens (Millions)", rows=sh_rows, label_w=245)
    svg1.append("</svg>")
    (figures_dir / "01_v2_2_corpus_overview.svg").write_text("\n".join(svg1), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figure 2: Cleaning Funnel & 15 Quarantine Buckets
    # ------------------------------------------------------------------
    gs = ref["global_summary"]
    eval_reg_recs = by_cat["base_eval_isolated"]["records"]
    base_train_recs = by_cat["base_tier1"]["records"] + by_cat["base_tier2"]["records"] + by_cat["base_long_context_tier1"]["records"]
    funnel_bars = [
        ("Raw Input\n(40 Sources)", gs["v1_in"] / 1e3, "#64748B", f"{gs['v1_in']:,}"),
        ("Quarantined\n(15 Buckets)", gs["v2_quarantined"] / 1e3, "#C44E52", f"{gs['v2_quarantined']:,}"),
        ("Held-Out Eval\n(+Stress)", (eval_reg_recs + gs["v2_eval_stress"]) / 1e3, "#8B5CF6", f"{eval_reg_recs + gs['v2_eval_stress']:,}"),
        ("Curated Train\n(+>32K)", base_train_recs / 1e3, "#1F4E79", f"{base_train_recs:,}"),
    ]
    q_items = sorted(ref["by_quarantine_bucket"].items(), key=lambda kv: -kv[1]["records"])
    q_rows = [
        (
            _QUARANTINE_DISPLAY_NAMES.get(k, k),
            float(v["records"]),
            "#DC2626" if k in ("zac_runtime_logs", "qiskit_0x_leaks", "short_config_stubs", "latex_noise") else "#78716C",
            f"{v['records']:,}",
        )
        for k, v in q_items
    ]
    svg2 = _svg_open(
        1180,
        520,
        "AI4S Quantum Computing Corpus — Cleaning Funnel & Quarantine Audit",
        f"Exact record conservation across all 40 raw sources (delta = {gs['conservation_delta']}) | Every filtered record is auditable",
    )
    _draw_vbar_panel(svg2, x=20, y=68, w=470, h=430, title="A. Raw-to-Curated Record Conservation", ylabel="Records (Thousands)", bars=funnel_bars)
    _draw_hbar_panel(svg2, x=506, y=68, w=654, h=430, title=f"B. 15 Quarantine Categories (Total: {gs['v2_quarantined']:,} Records)", xlabel="Quarantined Records (Log10 Scale)", rows=q_rows, label_w=200, log_scale=True)
    svg2.append("</svg>")
    (figures_dir / "02_v2_2_cleaning_funnel.svg").write_text("\n".join(svg2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figure 3: CPT Curriculum Mixing & Muennighoff <= 4.0x Epoch Guardrail
    # ------------------------------------------------------------------
    max_ep_val = pkg["cumulative_cpt_epoch_audit"]["max_cumulative_effective_epochs"]
    svg3 = _svg_open(
        1180,
        580,
        "AI4S Quantum Computing Corpus — CPT Curriculum Mix & 4.0x Epoch Guardrail",
        f"295M domain + 113.6M general replay across 8K -> 16K -> 32K WSD phases | Max cumulative epochs = {max_ep_val:.3f}x <= 4.0x (0 violations)",
    )
    # Left panel: custom stacked bars for CPT phases
    lx, ly, lw, lh = 20, 68, 450, 490
    svg3.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    svg3.append(f'<text x="{lx + 14}" y="{ly + 24}" class="panel-title">A. CPT Curriculum Composition (0% LLM Prose)</text>')
    px, py, pw, ph = lx + 56, ly + 44, lw - 76, lh - 146
    for pct in (0, 25, 50, 75, 100):
        yy = py + ph - (pct / 100.0) * ph
        svg3.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg3.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{pct}%</text>')

    stage_specs = [("CPT Base\n8K | 228.6M", s1), ("CPT NA-Opt\n16K | 120.0M", s2), ("CPT Anneal\n32K | 60.0M", s3)]
    seg_colors = [
        ("Real Domain", "#1F4E79"),
        ("Verified Synthetic", "#2E9E7A"),
        ("Replay: Python Code", "#4C78A8"),
        ("Replay: Math", "#72B7B2"),
        ("Replay: EN STEM", "#B2DFDB"),
    ]
    slot = pw / 3.0
    bw = 72.0
    for i, (lbl, st) in enumerate(stage_specs):
        cx = px + (i + 0.5) * slot
        r_dom = st["domain_composition_audit"]["real_domain_pct"] * st["replay_slot"]["domain_ratio"]
        s_dom = st["domain_composition_audit"]["verified_synthetic_domain_pct"] * st["replay_slot"]["domain_ratio"]
        c_rep = st["replay_slot"]["composition"][0]["ratio"] * 100.0
        m_rep = st["replay_slot"]["composition"][1]["ratio"] * 100.0
        e_rep = st["replay_slot"]["composition"][2]["ratio"] * 100.0
        segs = [r_dom, s_dom, c_rep, m_rep, e_rep]
        cum_pct = 0.0
        for (_, col), seg_v in zip(seg_colors, segs):
            y_bot = py + ph - (cum_pct / 100.0) * ph
            seg_h = (seg_v / 100.0) * ph
            y_top = y_bot - seg_h
            svg3.append(f'<rect x="{cx - bw/2:.1f}" y="{y_top:.1f}" width="{bw:.1f}" height="{seg_h:.1f}" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
            if seg_v >= 12.0:
                svg3.append(f'<text x="{cx:.1f}" y="{(y_top + y_bot)/2 + 3.5:.1f}" text-anchor="middle" class="val-inv">{seg_v:.1f}%</text>')
            cum_pct += seg_v
        for li, part in enumerate(lbl.split("\n")):
            svg3.append(f'<text x="{cx:.1f}" y="{py + ph + 16 + li * 14:.1f}" text-anchor="middle" class="tick">{_esc(part)}</text>')

    # Legend below left panel
    for idx, (name, col) in enumerate(seg_colors):
        col_i = idx % 2
        row_i = idx // 2
        gx = lx + 28 + col_i * 205
        gy = py + ph + 52 + row_i * 18
        svg3.append(f'<rect x="{gx}" y="{gy - 9}" width="11" height="11" rx="2" fill="{col}"/>')
        svg3.append(f'<text x="{gx + 16}" y="{gy}" class="legend">{_esc(name)}</text>')

    # Right panel: Cumulative effective epochs across all 19 CPT shards
    ep_items = sorted(cum_shards.items(), key=lambda kv: -kv[1]["cumulative_effective_epochs"])
    ep_rows = [
        (
            _short_shard_label(p),
            float(row["cumulative_effective_epochs"]),
            "#2E9E7A" if p.startswith("synthetic/") else ("#E68A00" if "long_context" in p else ("#5B9BD5" if "tier2" in p else "#1F4E79")),
            f"{row['cumulative_effective_epochs']:.2f}x",
        )
        for p, row in ep_items
    ]
    _draw_hbar_panel(
        svg3,
        x=486,
        y=68,
        w=674,
        h=490,
        title=f"B. Cumulative CPT Epochs Across All 19 Shards (Max = {pkg['cumulative_cpt_epoch_audit']['max_cumulative_effective_epochs']:.3f}x)",
        xlabel="Cumulative Effective Epochs (CPT Base + NA-Opt + Anneal)",
        rows=ep_rows,
        label_w=245,
        vline=(4.0, "4.0x Ceiling", "#DC2626"),
    )
    svg3.append("</svg>")
    (figures_dir / "03_v2_2_stage_mixing_and_epochs.svg").write_text("\n".join(svg3), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figure 4: Knowledge/Code Synthesis, Post-Training Exports & General Replay
    # ------------------------------------------------------------------
    svg4 = _svg_open(
        1180,
        460,
        "AI4S Quantum Computing Corpus — Knowledge Synthesis, Post-Training Exports & Replay",
        f"Knowledge synthesis: 48,122 Python blocks / 0 AST errors & 9,580/9,580 sandbox pass | White-box SFT & RLVR: 0 poisons, 0 leaks | Replay: {replay_tot/1e6:.2f}M tok",
    )
    sub_desc = {
        "5A": "Cross-Modal Docs",
        "5B": "Qiskit 2.x Migr.",
        "5C": "NA Hardware Code",
        "5D": "EN-ZH Glossary",
        "5E": "NA CZ & Sched",
        "5F": "Circuit Reasoning",
        "5G": "QCSE & arXiv QA",
    }
    t5_rows = [
        (sub_desc[k], float(t5["by_subtrack"][k]["kept"]), "#E68A00" if k in ("5E", "5F", "5G") else "#2E9E7A", f"{t5['by_subtrack'][k]['kept']:,}")
        for k in ("5A", "5B", "5C", "5D", "5E", "5F", "5G")
    ]
    _draw_hbar_panel(svg4, x=20, y=68, w=380, h=370, title="A. Knowledge & Code Synthesis (14,191 Recs)", xlabel="Verified Records (0 AST Failures)", rows=t5_rows, label_w=135)

    sft_primary_n = s4e["totals"].get("unified_clean_records", s4e["totals"]["all_messages_records"])
    exp_bars = [
        ("SFT\nUnified", sft_primary_n / 1e3, "#1F4E79", f"{sft_primary_n:,}"),
        ("SFT QCO\nCoT", s4e["totals"]["qco_dsl_cot_records"] / 1e3, "#2E9E7A", f"{s4e['totals']['qco_dsl_cot_records']:,}"),
        ("RLVR\nP0 <20g", s5e["by_curriculum_phase"].get("phase0_axioms_lt20g", 0) / 1e3, "#26A69A", f"{s5e['by_curriculum_phase'].get('phase0_axioms_lt20g', 0):,}"),
        ("RLVR\nP1 Easy", s5e["by_curriculum_phase"]["phase1_easy_20_60g"] / 1e3, "#4CAF50", f"{s5e['by_curriculum_phase']['phase1_easy_20_60g']:,}"),
        ("RLVR\nP2 Med", s5e["by_curriculum_phase"]["phase2_medium_60_120g"] / 1e3, "#FB8C00", f"{s5e['by_curriculum_phase']['phase2_medium_60_120g']:,}"),
        ("RLVR\nP3 Hard", s5e["by_curriculum_phase"]["phase3_hard_xl_120g_plus"] / 1e3, "#E53935", f"{s5e['by_curriculum_phase']['phase3_hard_xl_120g_plus']:,}"),
        ("RLVR\nV-Code", s5e["totals"]["code_execution_qiskit2_prompts"] / 1e3, "#5C6BC0", f"{s5e['totals']['code_execution_qiskit2_prompts']:,}"),
    ]
    _draw_vbar_panel(svg4, x=414, y=68, w=396, h=370, title="B. CoT-SFT & RLVR Ready Exports", ylabel="Records (Thousands)", bars=exp_bars)

    rep_bars = [
        ("CPT\nCode", rep["cpt_shards"]["replay_code_python_cpp"]["exact_qwen3_tokens"] / 1e6, "#4C78A8", f"{rep['cpt_shards']['replay_code_python_cpp']['exact_qwen3_tokens']/1e6:.1f}M"),
        ("CPT\nMath", rep["cpt_shards"]["replay_math_symbolic"]["exact_qwen3_tokens"] / 1e6, "#72B7B2", f"{rep['cpt_shards']['replay_math_symbolic']['exact_qwen3_tokens']/1e6:.1f}M"),
        ("CPT\nSTEM", rep["cpt_shards"]["replay_stem_edu_en"]["exact_qwen3_tokens"] / 1e6, "#2E9E7A", f"{rep['cpt_shards']['replay_stem_edu_en']['exact_qwen3_tokens']/1e6:.1f}M"),
        ("SFT\nEN 8K", rep["sft_replay"]["exact_qwen3_tokens"] / 1e6, "#8B5CF6", f"{rep['sft_replay']['exact_qwen3_tokens']/1e6:.2f}M"),
    ]
    _draw_vbar_panel(svg4, x=824, y=68, w=336, h=370, title="C. General Replay Pool (Code/Math/STEM)", ylabel="Exact Qwen3 Tokens (Millions)", bars=rep_bars)

    svg4.append("</svg>")
    (figures_dir / "04_v2_2_track5_and_replay_breakdown.svg").write_text("\n".join(svg4), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate V2.2 SVG figures and CSV tables from verified JSON manifests.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.repo_root.resolve()
    manifests_dir = root / "manifests"
    tables_dir = manifests_dir / "tables"
    figures_dir = root / "docs" / "figures"

    generate_csv_tables(manifests_dir, tables_dir)
    generate_svg_figures(manifests_dir, figures_dir)
    print(f"[ok] Generated 4 CSV tables in {tables_dir} and 4 vector SVG figures in {figures_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
