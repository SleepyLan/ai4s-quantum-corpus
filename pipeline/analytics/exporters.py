"""Atomic JSON and 12-table flat CSV exporters for AI4S corpus distribution analytics."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from ..common import atomic_write_json, atomic_write_text
from .schema import CSV_TABLE_FILENAMES, LENGTH_BUCKET_LABELS


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean_row = {}
        for k in fieldnames:
            v = row.get(k)
            if v is None:
                clean_row[k] = ""
            elif isinstance(v, (list, tuple)):
                clean_row[k] = ";".join(str(x) for x in v)
            else:
                clean_row[k] = v
        writer.writerow(clean_row)
    return atomic_write_text(path, buf.getvalue())


def _build_sources_full_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    funnel_map = {
        row["source_id"]: row
        for row in (report.get("funnel") or {}).get("by_source") or []
        if isinstance(row, dict) and row.get("source_id")
    }
    rows: List[Dict[str, Any]] = []
    for split_name in ("train", "eval_isolated"):
        by_src = (report.get(split_name) or {}).get("by_source") or {}
        for sid, info in by_src.items():
            st = info.get("est_token_stats") or {}
            fn = funnel_map.get(sid) or {}
            rows.append(
                {
                    "split": split_name,
                    "source_id": sid,
                    "source_name": info.get("source_name", ""),
                    "tier_bucket": info.get("tier_bucket", ""),
                    "stage_tag": info.get("stage_tag", ""),
                    "functional_category": info.get("functional_category", ""),
                    "dominant_modality": info.get("dominant_modality", ""),
                    "dominant_license": info.get("dominant_license", ""),
                    "dominant_semantic_slice": info.get("dominant_semantic_slice", ""),
                    "record_count": info.get("record_count", 0),
                    "char_count": info.get("char_count", 0),
                    "utf8_bytes": info.get("utf8_bytes", 0),
                    "file_bytes": info.get("file_bytes", 0),
                    "est_tokens": info.get("est_tokens", 0),
                    "doc_share_pct": info.get("doc_share_pct", 0.0),
                    "token_share_pct": info.get("token_share_pct", 0.0),
                    "exact_tokens": info.get("exact_tokens"),
                    "exact_token_share_pct": info.get("exact_token_share_pct"),
                    "real_to_est_ratio": info.get("real_to_est_ratio"),
                    "mean_tokens": st.get("mean", 0.0),
                    "std_tokens": st.get("std", 0.0),
                    "min_tokens": st.get("min", 0),
                    "p10_tokens": st.get("p10", 0),
                    "p25_tokens": st.get("p25", 0),
                    "p50_tokens": st.get("p50", 0),
                    "p75_tokens": st.get("p75", 0),
                    "p90_tokens": st.get("p90", 0),
                    "p95_tokens": st.get("p95", 0),
                    "p99_tokens": st.get("p99", 0),
                    "p99_9_tokens": st.get("p99_9", 0),
                    "max_tokens": st.get("max", 0),
                    "cjk_char_ratio": info.get("cjk_char_ratio", 0.0),
                    "cjk_docs_gt5pct": info.get("cjk_docs_gt5pct", 0),
                    "clean_to_final_retention_pct": fn.get("clean_to_final_retention_pct"),
                }
            )
    return rows


def _build_length_buckets_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # 1. Context-window 9-bin distributions (overall & by modality, est and optional exact)
    for split_name in ("train", "eval_isolated"):
        sp = report.get(split_name) or {}
        lb_map = sp.get("length_buckets") or {}
        for b in LENGTH_BUCKET_LABELS:
            binfo = lb_map.get(b) or {}
            rows.append(
                {
                    "row_type": "length_bucket_overall",
                    "split": split_name,
                    "token_metric": "est_tokens",
                    "group_key": "ALL",
                    "bucket_or_window": b,
                    "record_count": binfo.get("record_count", 0),
                    "doc_share_or_retention_pct": binfo.get("doc_share_pct", 0.0),
                    "tokens": binfo.get("est_tokens", 0),
                    "token_share_or_drop_ret_pct": binfo.get("token_share_pct", 0.0),
                    "truncate_ret_pct": None,
                    "chunk_count_no_overlap": None,
                    "chunk_count_with_overlap": None,
                }
            )
            for mod, minfo in (binfo.get("by_modality") or {}).items():
                rows.append(
                    {
                        "row_type": "length_bucket_by_modality",
                        "split": split_name,
                        "token_metric": "est_tokens",
                        "group_key": mod,
                        "bucket_or_window": b,
                        "record_count": minfo.get("record_count", 0),
                        "doc_share_or_retention_pct": None,
                        "tokens": minfo.get("est_tokens", 0),
                        "token_share_or_drop_ret_pct": None,
                        "truncate_ret_pct": None,
                        "chunk_count_no_overlap": None,
                        "chunk_count_with_overlap": None,
                    }
                )

        ex_lb_map = sp.get("exact_length_buckets")
        if isinstance(ex_lb_map, dict):
            for b in LENGTH_BUCKET_LABELS:
                binfo = ex_lb_map.get(b) or {}
                rows.append(
                    {
                        "row_type": "length_bucket_overall",
                        "split": split_name,
                        "token_metric": "exact_tokens",
                        "group_key": "ALL",
                        "bucket_or_window": b,
                        "record_count": binfo.get("record_count", 0),
                        "doc_share_or_retention_pct": binfo.get("doc_share_pct", 0.0),
                        "tokens": binfo.get("exact_tokens", 0),
                        "token_share_or_drop_ret_pct": binfo.get("token_share_pct", 0.0),
                        "truncate_ret_pct": None,
                        "chunk_count_no_overlap": None,
                        "chunk_count_with_overlap": None,
                    }
                )

    # 2. 4K / 8K / 32K / 128K window retention simulation (overall + by_modality + by_source)
    sim_root = (report.get("concentration_and_chunking") or {}).get("context_window_simulation") or {}
    for sim_key, split_name, tok_metric in (
        ("train_est", "train", "est_tokens"),
        ("eval_est", "eval_isolated", "est_tokens"),
        ("train_exact", "train", "exact_tokens"),
        ("eval_exact", "eval_isolated", "exact_tokens"),
    ):
        sim_data = sim_root.get(sim_key)
        if not isinstance(sim_data, dict):
            continue
        for w_str, winfo in sim_data.items():
            wlabel = winfo.get("window_label", w_str)
            drop = winfo.get("drop_overlong") or {}
            trunc = winfo.get("truncate") or {}
            slide = winfo.get("sliding_chunk") or {}
            rows.append(
                {
                    "row_type": "window_sim_overall",
                    "split": split_name,
                    "token_metric": tok_metric,
                    "group_key": "ALL",
                    "bucket_or_window": wlabel,
                    "record_count": winfo.get("total_docs", 0),
                    "doc_share_or_retention_pct": drop.get("doc_retention_pct", 0.0),
                    "tokens": winfo.get("total_tokens", 0),
                    "token_share_or_drop_ret_pct": drop.get("token_retention_pct", 0.0),
                    "truncate_ret_pct": trunc.get("token_retention_pct", 0.0),
                    "chunk_count_no_overlap": slide.get("chunk_count_no_overlap", 0),
                    "chunk_count_with_overlap": slide.get("chunk_count_with_overlap", 0),
                }
            )
            for mod, minfo in (winfo.get("by_modality") or {}).items():
                rows.append(
                    {
                        "row_type": "window_sim_by_modality",
                        "split": split_name,
                        "token_metric": tok_metric,
                        "group_key": mod,
                        "bucket_or_window": wlabel,
                        "record_count": minfo.get("total_docs", 0),
                        "doc_share_or_retention_pct": None,
                        "tokens": minfo.get("total_tokens", 0),
                        "token_share_or_drop_ret_pct": minfo.get("drop_token_retention_pct", 0.0),
                        "truncate_ret_pct": minfo.get("truncate_token_retention_pct", 0.0),
                        "chunk_count_no_overlap": minfo.get("chunk_count_no_overlap", 0),
                        "chunk_count_with_overlap": minfo.get("chunk_count_with_overlap", 0),
                    }
                )
            for sid, sinfo in (winfo.get("by_source") or {}).items():
                rows.append(
                    {
                        "row_type": "window_sim_by_source",
                        "split": split_name,
                        "token_metric": tok_metric,
                        "group_key": sid,
                        "bucket_or_window": wlabel,
                        "record_count": sinfo.get("total_docs", 0),
                        "doc_share_or_retention_pct": None,
                        "tokens": sinfo.get("total_tokens", 0),
                        "token_share_or_drop_ret_pct": sinfo.get("drop_token_retention_pct", 0.0),
                        "truncate_ret_pct": sinfo.get("truncate_token_retention_pct", 0.0),
                        "chunk_count_no_overlap": sinfo.get("chunk_count_no_overlap", 0),
                        "chunk_count_with_overlap": sinfo.get("chunk_count_with_overlap", 0),
                    }
                )
    return rows


def export_report_and_tables(
    report: Dict[str, Any],
    output_dir: Path,
    *,
    export_csv: bool = True,
) -> Dict[str, Any]:
    """Atomically write ``distribution_report.json`` and optionally all 12 CSVs under ``tables/``."""
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = atomic_write_json(output_dir / "distribution_report.json", report, indent=2)

    csv_paths: List[Path] = []
    if export_csv:
        tables_dir = output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        ct = report.get("cross_tabs") or {}
        qasm = report.get("qasm_deep_dive") or {}
        funnel = report.get("funnel") or {}
        align = report.get("train_eval_alignment") or {}
        conc = report.get("concentration_and_chunking") or {}

        table_specs: List[tuple[str, Sequence[str], Sequence[Mapping[str, Any]]]] = [
            (
                "sources_full.csv",
                (
                    "split",
                    "source_id",
                    "source_name",
                    "tier_bucket",
                    "stage_tag",
                    "functional_category",
                    "dominant_modality",
                    "dominant_license",
                    "dominant_semantic_slice",
                    "record_count",
                    "char_count",
                    "utf8_bytes",
                    "file_bytes",
                    "est_tokens",
                    "doc_share_pct",
                    "token_share_pct",
                    "exact_tokens",
                    "exact_token_share_pct",
                    "real_to_est_ratio",
                    "mean_tokens",
                    "std_tokens",
                    "min_tokens",
                    "p10_tokens",
                    "p25_tokens",
                    "p50_tokens",
                    "p75_tokens",
                    "p90_tokens",
                    "p95_tokens",
                    "p99_tokens",
                    "p99_9_tokens",
                    "max_tokens",
                    "cjk_char_ratio",
                    "cjk_docs_gt5pct",
                    "clean_to_final_retention_pct",
                ),
                _build_sources_full_rows(report),
            ),
            (
                "source_x_modality.csv",
                (
                    "split",
                    "tier_bucket",
                    "source_id",
                    "modality",
                    "record_count",
                    "est_tokens",
                    "exact_tokens",
                    "source_token_share_pct",
                    "split_token_share_pct",
                ),
                ct.get("source_x_modality") or [],
            ),
            (
                "source_x_license.csv",
                (
                    "split",
                    "tier_bucket",
                    "source_id",
                    "license",
                    "license_tier",
                    "record_count",
                    "est_tokens",
                    "exact_tokens",
                    "source_token_share_pct",
                    "split_token_share_pct",
                ),
                ct.get("source_x_license") or [],
            ),
            (
                "tier_stage_modality.csv",
                (
                    "split",
                    "tier_bucket",
                    "stage_tag",
                    "modality",
                    "record_count",
                    "est_tokens",
                    "exact_tokens",
                    "split_token_share_pct",
                    "stage_token_share_pct",
                ),
                ct.get("tier_x_stage_x_modality") or [],
            ),
            (
                "semantic_slices.csv",
                (
                    "split",
                    "semantic_slice",
                    "semantic_slice_label",
                    "tier_bucket",
                    "record_count",
                    "est_tokens",
                    "exact_tokens",
                    "split_token_share_pct",
                ),
                ct.get("semantic_slice_x_tier") or [],
            ),
            (
                "length_buckets.csv",
                (
                    "row_type",
                    "split",
                    "token_metric",
                    "group_key",
                    "bucket_or_window",
                    "record_count",
                    "doc_share_or_retention_pct",
                    "tokens",
                    "token_share_or_drop_ret_pct",
                    "truncate_ret_pct",
                    "chunk_count_no_overlap",
                    "chunk_count_with_overlap",
                ),
                _build_length_buckets_rows(report),
            ),
            (
                "qasm_by_source.csv",
                (
                    "split",
                    "source_id",
                    "tier_bucket",
                    "circuit_count",
                    "est_tokens",
                    "qasm2_count",
                    "qasm3_count",
                    "qasm3_rate_pct",
                    "avg_qubits",
                    "p50_qubits",
                    "max_qubits",
                    "total_gates",
                    "two_qubit_gates",
                    "multi_qubit_gates",
                    "avg_two_qubit_ratio",
                    "multi_qubit_gate_rate_pct",
                    "idle_qubit_rate_pct",
                    "measurement_rate_pct",
                    "avg_tokens_per_gate",
                    "avg_gates_per_qubit",
                    "na_native_share_pct",
                    "sc_native_share_pct",
                    "clifford_t_share_pct",
                    "multi_qubit_fam_share_pct",
                    "custom_oracle_share_pct",
                    "cx_share_of_2q_pct",
                    "cz_share_of_2q_pct",
                ),
                qasm.get("by_source") or [],
            ),
            (
                "qasm_gate_inventory.csv",
                (
                    "gate",
                    "gate_family",
                    "is_two_qubit",
                    "train_count",
                    "train_share_pct",
                    "eval_count",
                    "eval_share_pct",
                    "train_2q_share_pct",
                    "eval_2q_share_pct",
                    "ratio_eval_to_train_share",
                ),
                qasm.get("gate_inventory_comparison") or [],
            ),
            (
                "algorithm_families.csv",
                (
                    "algorithm_family",
                    "train_circuits",
                    "train_share_pct",
                    "train_est_tokens",
                    "eval_circuits",
                    "eval_share_pct",
                    "eval_est_tokens",
                    "train_sources",
                    "eval_sources",
                ),
                qasm.get("algorithm_family_comparison") or [],
            ),
            (
                "pipeline_funnel.csv",
                (
                    "source_id",
                    "split",
                    "tier_bucket",
                    "scanned_files",
                    "rejected_at_clean",
                    "cleaned_records",
                    "exact_dedup_removed",
                    "near_dedup_removed",
                    "deduped_records",
                    "contaminated_removed",
                    "final_records",
                    "clean_to_final_retention_pct",
                    "dedup_drop_pct",
                    "contam_drop_pct",
                    "conservation_delta",
                ),
                funnel.get("by_source") or [],
            ),
            (
                "train_eval_alignment.csv",
                (
                    "dimension",
                    "weighting",
                    "all_train_jsd",
                    "all_train_tvd",
                    "tier1_jsd",
                    "tier1_tvd",
                    "top_gap_key",
                    "top_gap_train_pct",
                    "top_gap_eval_pct",
                ),
                align.get("summary_table") or [],
            ),
            (
                "long_tail_top100.csv",
                (
                    "rank",
                    "split",
                    "tier_bucket",
                    "source_id",
                    "record_id",
                    "source_path",
                    "modality",
                    "semantic_slice",
                    "license",
                    "est_tokens",
                    "exact_tokens",
                    "char_count",
                    "qasm_qubits",
                    "qasm_total_gates",
                ),
                conc.get("long_tail_top100") or [],
            ),
        ]

        assert tuple(name for name, _, _ in table_specs) == CSV_TABLE_FILENAMES
        for fname, cols, rows in table_specs:
            csv_paths.append(_write_csv_atomic(tables_dir / fname, cols, rows))

    return {
        "report_path": str(report_path),
        "csv_tables": [str(p) for p in csv_paths],
    }
