"""Read-only fine-grained corpus distribution analyzer and decoupled rendering CLI.

Examples:
    # Full read-only streaming analysis + real tokenizer calibration on HPC
    python3 -m pipeline.analyze_distribution \\
      --workspace ~/run/yhj/ai4s_corpus \\
      --catalog ~/run/yhj/ai4s_corpus/code/catalog/notion_catalog.json \\
      --output-dir ~/run/yhj/ai4s_corpus/analysis \\
      --exact-tokenizer qwen3=~/run/yhj/models/Qwen3-1.7B/tokenizer.json \\
      --calib-tokenizer qwen25=/data/public/models/Qwen/Qwen2.5-32B-Instruct/tokenizer.json \\
      --calib-tokenizer llama31=/data/public/models/Meta-Llama-3.1-70B-Instruct/tokenizer.json \\
      --tokenizer-python ~/run/yhj/envs/qco/bin/python

    # Decoupled local rendering from synced distribution_report.json
    python3 -m pipeline.analyze_distribution \\
      --render-from analysis_sczc457/distribution_report.json \\
      --output-dir analysis_sczc457 --charts --dashboard
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .analytics.aggregators import CorpusDistributionAnalyzer
from .analytics.exporters import export_report_and_tables
from .analytics.extractors import extract_record_features, split_language_tags
from .analytics.tokenizer_calib import (
    BaseTokenizerBackend,
    TokenizerCalibrationSuite,
    parse_tokenizer_spec,
)
from .common import find_record_files, iter_jsonl, slugify_source_id
from .dedup_decontam import TRAIN_SPLIT_BUCKETS


def load_catalog_metadata(catalog_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Read optional ``notion_catalog.json`` to map ``source_id -> {functional_category, domain_attr}``."""
    if catalog_path is None:
        return {}
    p = Path(catalog_path).expanduser()
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    entries = raw.get("entries") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    if not isinstance(entries, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("source_id") or "")
        if not sid:
            continue
        sid_slug = slugify_source_id(sid)
        nprops = item.get("notion_properties") if isinstance(item.get("notion_properties"), dict) else {}
        fc = nprops.get("功能分类") or item.get("functional_category") or item.get("category")
        da = nprops.get("领域归属") or item.get("domain_attr")
        meta = {
            "functional_category": str(fc) if fc else None,
            "domain_attr": str(da) if da else None,
            "source_name": item.get("source_name"),
        }
        out[sid] = meta
        out[sid_slug] = meta
    return out


def _flush_record_batch(
    batch: List[Tuple[Dict[str, Any], str]],
    *,
    analyzer: CorpusDistributionAnalyzer,
    catalog_meta: Dict[str, Dict[str, Any]],
    tok_suite: TokenizerCalibrationSuite,
) -> None:
    if not batch:
        return

    prim = tok_suite.primary_exact
    exact_counts: Optional[List[int]] = None

    if prim is not None:
        texts: List[str] = []
        meta_rows: List[Tuple[str, str, str, str, str, str, int, int]] = []
        for rec, tier_bucket in batch:
            txt = rec.get("text")
            if not isinstance(txt, str):
                txt = ""
            split_role = str(rec.get("split_role") or "train_pretrain")
            split = "eval_isolated" if (split_role == "eval_only_isolated" or tier_bucket == "eval_isolated") else "train"
            nl, _, _ = split_language_tags(str(rec.get("language") or ""))
            texts.append(txt)
            meta_rows.append(
                (
                    split,
                    tier_bucket,
                    str(rec.get("stage_tag") or ("eval_isolated" if split == "eval_isolated" else "unknown")),
                    str(rec.get("modality") or "doc_markdown"),
                    nl,
                    str(rec.get("source_id") or "unknown"),
                    int(rec.get("est_tokens") or 0),
                    int(rec.get("char_count") if rec.get("char_count") is not None else len(txt)),
                )
            )
        exact_counts = prim.count_exact_batch(texts, meta_rows)

    secondaries = tok_suite.secondary_calibrators
    for idx, (rec, tier_bucket) in enumerate(batch):
        ex_tok = exact_counts[idx] if (exact_counts is not None and idx < len(exact_counts)) else None
        feat = extract_record_features(
            rec,
            tier_bucket=tier_bucket,
            catalog_meta=catalog_meta,
            exact_tokens=ex_tok,
        )
        analyzer.add_feature(feat)
        if secondaries:
            txt = rec.get("text")
            if not isinstance(txt, str):
                txt = ""
            for cal in secondaries:
                cal.consider_record(
                    record_id=feat.record_id,
                    text=txt,
                    split=feat.split,
                    tier_bucket=feat.tier_bucket,
                    stage_tag=feat.stage_tag,
                    modality=feat.modality,
                    natural_lang=feat.natural_lang,
                    source_id=feat.source_id,
                    est_tokens=feat.est_tokens,
                    char_count=feat.char_count,
                )

    batch.clear()


def _invoke_charts(report: Dict[str, Any], output_dir: Path) -> List[str]:
    try:
        from .analytics.charts import render_charts
    except Exception as exc:
        print(f"[analytics] Warning: charts module unavailable ({exc}); skipping --charts.", file=sys.stderr)
        return []
    paths = render_charts(report, output_dir)
    return [str(p) for p in (paths or [])]


def _invoke_dashboard(report: Dict[str, Any], output_dir: Path) -> Optional[str]:
    try:
        from .analytics.dashboard import render_dashboard
    except Exception as exc:
        print(f"[analytics] Warning: dashboard module unavailable ({exc}); skipping --dashboard.", file=sys.stderr)
        return None
    p = render_dashboard(report, output_dir)
    return str(p) if p is not None else None


def analyze_workspace(
    workspace: Path,
    *,
    catalog_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    stage: str = "final",
    exact_tokenizers: Optional[Sequence[Tuple[str, Path]]] = None,
    calib_tokenizers: Optional[Sequence[Tuple[str, Path]]] = None,
    tokenizer_python: Optional[Path] = None,
    sample_fraction: float = 0.1,
    sample_seed: int = 42,
    export_csv: bool = True,
    render_charts_flag: bool = False,
    render_dashboard_flag: bool = False,
    batch_size: int = 256,
    max_batch_bytes: int = 1 * 1024 * 1024,
    custom_tokenizer_backends: Optional[Mapping[str, Tuple[str, BaseTokenizerBackend]]] = None,
) -> Dict[str, Any]:
    """Run strictly read-only streaming corpus distribution analytics on ``workspace/<stage>``."""
    t0 = time.monotonic()
    workspace = Path(workspace).expanduser().resolve()
    stage_dir = workspace / stage
    manifests_dir = workspace / "manifests"
    out_dir = Path(output_dir).expanduser() if output_dir else (workspace / "analysis")

    catalog_meta = load_catalog_metadata(catalog_path)

    with TokenizerCalibrationSuite(
        exact_specs=exact_tokenizers,
        calib_specs=calib_tokenizers,
        tokenizer_python=tokenizer_python,
        sample_fraction=sample_fraction,
        sample_seed=sample_seed,
        custom_backends=custom_tokenizer_backends,
    ) as tok_suite:
        analyzer = CorpusDistributionAnalyzer(
            workspace=workspace,
            catalog_path=catalog_path,
            stage=stage,
            primary_exact_tokenizer=tok_suite.primary_exact_name,
        )

        scan_buckets: List[Tuple[str, str]] = [("eval_isolated", "eval_isolated")] + [
            (tb, "train") for tb in TRAIN_SPLIT_BUCKETS
        ]

        batch: List[Tuple[Dict[str, Any], str]] = []
        batch_bytes = 0

        for tier_bucket, split_name in scan_buckets:
            bucket_root = stage_dir / tier_bucket
            if not bucket_root.exists():
                continue
            shards = find_record_files(bucket_root)
            for shard in shards:
                shard_bytes = shard.stat().st_size
                shard_sid: Optional[str] = None
                for _, rec in iter_jsonl(shard):
                    if shard_sid is None:
                        shard_sid = str(rec.get("source_id") or shard.parent.name)
                    txt = rec.get("text")
                    tlen = max(1, len(txt)) if isinstance(txt, str) else 1
                    if batch and (len(batch) >= batch_size or batch_bytes + tlen > max_batch_bytes):
                        _flush_record_batch(
                            batch,
                            analyzer=analyzer,
                            catalog_meta=catalog_meta,
                            tok_suite=tok_suite,
                        )
                        batch_bytes = 0
                    batch.append((rec, tier_bucket))
                    batch_bytes += tlen
                    if len(batch) >= batch_size or batch_bytes >= max_batch_bytes:
                        _flush_record_batch(
                            batch,
                            analyzer=analyzer,
                            catalog_meta=catalog_meta,
                            tok_suite=tok_suite,
                        )
                        batch_bytes = 0

                analyzer.register_shard(
                    split=split_name,
                    source_id=shard_sid or shard.parent.name,
                    tier_bucket=tier_bucket,
                    byte_size=shard_bytes,
                )

        if batch:
            _flush_record_batch(
                batch,
                analyzer=analyzer,
                catalog_meta=catalog_meta,
                tok_suite=tok_suite,
            )

        tok_calib = tok_suite.finalize()

    elapsed = time.monotonic() - t0
    report = analyzer.finalize(
        elapsed_seconds=elapsed,
        manifests_dir=manifests_dir if manifests_dir.is_dir() else None,
        tokenizer_calibration=tok_calib,
    )

    artifacts = export_report_and_tables(report, out_dir, export_csv=export_csv)
    if render_charts_flag:
        artifacts["charts"] = _invoke_charts(report, out_dir)
    if render_dashboard_flag:
        artifacts["dashboard"] = _invoke_dashboard(report, out_dir)

    return {
        "report": report,
        "artifacts": artifacts,
    }


def add_analyze_arguments(parser: argparse.ArgumentParser, *, require_workspace: bool = False) -> None:
    """Register CLI flags for ``analyze_distribution`` (reused by ``run_pipeline.py analyze``)."""
    group = parser.add_mutually_exclusive_group(required=not require_workspace)
    group.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Read-only corpus workspace root (e.g., ~/run/yhj/ai4s_corpus).",
    )
    group.add_argument(
        "--render-from",
        type=Path,
        default=None,
        help="Path to an existing distribution_report.json for decoupled local chart/dashboard rendering.",
    )
    parser.add_argument(
        "--stage",
        default="final",
        choices=("cleaned", "deduped", "final"),
        help="Corpus stage directory to analyze (default: final).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional catalog/notion_catalog.json for F1-F6 functional category enrichment.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for distribution_report.json, tables/*.csv, charts/, and dashboard.html.",
    )
    parser.add_argument(
        "--exact-tokenizer",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Full-corpus exact tokenizer spec (e.g., qwen3=~/run/yhj/models/Qwen3-1.7B/tokenizer.json). Repeatable.",
    )
    parser.add_argument(
        "--calib-tokenizer",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Stratified-sample calibration tokenizer spec (e.g., llama31=/path/tokenizer.json). Repeatable.",
    )
    parser.add_argument(
        "--tokenizer-python",
        type=Path,
        default=None,
        help="Optional external Python binary with Rust 'tokenizers' installed (zero-install subprocess worker).",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=0.1,
        help="Stratified sampling fraction for --calib-tokenizer (default: 0.1).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Deterministic seed for stratified tokenizer calibration (default: 42).",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip exporting the 12 flat tables/*.csv files during workspace analysis.",
    )
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="When using --render-from, also (re-)export the 12 tables/*.csv files.",
    )
    parser.add_argument(
        "--charts",
        action="store_true",
        help="Render 7 publication-grade static PNG (300 DPI) + SVG charts via matplotlib.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Render single-file offline interactive Plotly HTML dashboard.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai4s-analyze-distribution",
        description="Read-only fine-grained AI4S corpus distribution analytics & visualization CLI.",
    )
    add_analyze_arguments(parser)
    return parser


def run_from_args(args: argparse.Namespace) -> int:
    if args.render_from is not None:
        rep_path = Path(args.render_from).expanduser().resolve()
        report = json.loads(rep_path.read_text(encoding="utf-8"))
        out_dir = Path(args.output_dir).expanduser() if args.output_dir else rep_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts: Dict[str, Any] = {"report_path": str(rep_path)}
        if args.export_csv:
            exp = export_report_and_tables(report, out_dir, export_csv=True)
            artifacts["csv_tables"] = exp["csv_tables"]
        if args.charts:
            artifacts["charts"] = _invoke_charts(report, out_dir)
        if args.dashboard:
            artifacts["dashboard"] = _invoke_dashboard(report, out_dir)
        print(
            json.dumps(
                {
                    "mode": "render_from",
                    "overall": report.get("overall"),
                    "artifacts": artifacts,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    exact_specs = [parse_tokenizer_spec(s) for s in (args.exact_tokenizer or [])]
    calib_specs = [parse_tokenizer_spec(s) for s in (args.calib_tokenizer or [])]

    res = analyze_workspace(
        args.workspace,
        catalog_path=args.catalog,
        output_dir=args.output_dir,
        stage=args.stage,
        exact_tokenizers=exact_specs,
        calib_tokenizers=calib_specs,
        tokenizer_python=args.tokenizer_python,
        sample_fraction=args.sample_fraction,
        sample_seed=args.sample_seed,
        export_csv=not args.no_csv,
        render_charts_flag=args.charts,
        render_dashboard_flag=args.dashboard,
    )
    rep = res["report"]
    print(
        json.dumps(
            {
                "mode": "analyze",
                "meta": {
                    "shards_scanned": rep["meta"]["shards_scanned"],
                    "elapsed_seconds": rep["meta"]["elapsed_seconds"],
                    "primary_exact_tokenizer": rep["meta"]["primary_exact_tokenizer"],
                },
                "overall": rep["overall"],
                "mixing_signals_count": len(rep["mixing_signals"]),
                "artifacts": res["artifacts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
