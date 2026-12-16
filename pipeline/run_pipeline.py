"""CLI entry point orchestrating clean -> dedup -> decontaminate -> validate -> stats.

Runnable directly on Paracloud Linux login/compute nodes with Python 3.9+ stdlib:
    python3 -m pipeline.run_pipeline all --workspace ~/run/yhj/ai4s_corpus --sources catalog/notion_catalog.json --tier-split --compression zst
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from .common import (
    AtomicJsonlWriter,
    PIPELINE_VERSION,
    SourceConfig,
    atomic_write_json,
    compression_extension,
    load_sources_config,
    sha256_file,
    slugify_source_id,
    utc_now_iso,
    write_provenance_manifest,
)
from .analyze_distribution import add_analyze_arguments, run_from_args as run_analyze_from_args
from .dedup_decontam import run_decontamination_stage, run_dedup_stage
from .source_adapters import clean_source_with_adapter, enforce_eval_isolation, resolve_adapter_name
from .validate import validate_workspace


def init_workspace(workspace: Path) -> Dict[str, str]:
    """Create the canonical AI4S corpus workspace directory tree (including Tier-1/Tier-2 buckets)."""
    workspace = Path(workspace).expanduser()
    dirs = [
        workspace / "raw" / "train",
        workspace / "raw" / "eval_isolated",
        workspace / "cleaned" / "train",
        workspace / "cleaned" / "train_tier1_permissive",
        workspace / "cleaned" / "train_tier2_research",
        workspace / "cleaned" / "eval_isolated",
        workspace / "deduped" / "train",
        workspace / "deduped" / "train_tier1_permissive",
        workspace / "deduped" / "train_tier2_research",
        workspace / "deduped" / "eval_isolated",
        workspace / "final" / "train",
        workspace / "final" / "train_tier1_permissive",
        workspace / "final" / "train_tier2_research",
        workspace / "final" / "eval_isolated",
        workspace / "quarantine" / "rejected",
        workspace / "quarantine" / "duplicates",
        workspace / "quarantine" / "contaminated",
        workspace / "manifests",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return {"workspace": str(workspace), "created_dirs": str(len(dirs))}


def _find_ambiguous_source_ids(sources_path: Optional[Path]) -> List[str]:
    """Inspect a catalog file to list `classification == 'ambiguous'` source_ids for audit logging."""
    if sources_path is None or not Path(sources_path).is_file():
        return []
    try:
        raw_obj = json.loads(Path(sources_path).read_text(encoding="utf-8"))
    except Exception:
        return []
    entries = raw_obj.get("entries") if isinstance(raw_obj, dict) else None
    if not isinstance(entries, list):
        return []
    out: List[str] = []
    for item in entries:
        if isinstance(item, dict) and str(item.get("classification") or "").lower() == "ambiguous":
            sid = str(item.get("source_id") or item.get("name") or "")
            if sid:
                out.append(slugify_source_id(sid))
    return out


def _is_valid_existing_cleaned_source(out_dir: Path) -> Optional[Dict[str, Any]]:
    """Return existing provenance dict if `out_dir/provenance.json` + all shard SHA256s verify cleanly."""
    prov_path = out_dir / "provenance.json"
    if not prov_path.is_file():
        return None
    try:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    files = prov.get("files")
    if not isinstance(files, list) or not files:
        return None
    for fentry in files:
        fname = fentry.get("filename")
        expected_sha = fentry.get("sha256")
        if not fname or not expected_sha:
            return None
        fpath = out_dir / fname
        if not fpath.is_file():
            return None
        if sha256_file(fpath) != expected_sha:
            return None
    return prov


def run_clean_stage(
    workspace: Path,
    *,
    sources_path: Optional[Path] = None,
    compression: str = "none",
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
    tier_split: bool = False,
    include_ambiguous: Optional[bool] = None,
    only_sources: Optional[Sequence[str]] = None,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    """Clean configured/discovered raw sources via domain adapters + F6 eval-isolation guard.

    When `tier_split=True` and `include_ambiguous` is None, defaults `include_ambiguous=True`
    so the 4 Tier-2 research sources land cleanly in `cleaned/train_tier2_research/`.
    Supports `--only` filtering and `--skip-existing` resumability, merging into existing
    `manifests/cleaning_report.json` rather than clobbering prior sources.
    """
    workspace = Path(workspace).expanduser()
    effective_include_ambiguous = tier_split if include_ambiguous is None else bool(include_ambiguous)

    all_ambiguous = _find_ambiguous_source_ids(sources_path)
    skipped_ambiguous = [] if effective_include_ambiguous else all_ambiguous

    sources: List[SourceConfig] = load_sources_config(
        sources_path, workspace, include_ambiguous=effective_include_ambiguous
    )

    only_filter: Optional[Set[str]] = None
    if only_sources:
        only_filter = {slugify_source_id(s.strip()) for s in only_sources if s.strip()}
        sources = [c for c in sources if c.source_id in only_filter]

    ext = compression_extension(compression)
    manifests_dir = workspace / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    report_path = manifests_dir / "cleaning_report.json"

    # Merge into existing report when doing incremental (`--only` / `--skip-existing`) runs
    source_summaries: Dict[str, Any] = {}
    if (only_filter is not None or skip_existing) and report_path.is_file():
        try:
            prev_rep = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(prev_rep.get("sources"), dict):
                source_summaries.update(prev_rep["sources"])
        except Exception:
            pass

    rejection_reasons: Counter[str] = Counter()
    skipped_existing_ids: List[str] = []

    for cfg in sources:
        split_name = cfg.split_dir_name(tier_split=tier_split)
        enforce_eval_isolation(cfg, target_split_dir=split_name)

        out_dir = workspace / "cleaned" / split_name / cfg.source_id
        adapter_name = resolve_adapter_name(cfg)
        lic_tier = cfg.resolved_license_tier()

        if skip_existing:
            existing_prov = _is_valid_existing_cleaned_source(out_dir)
            if existing_prov is not None:
                skipped_existing_ids.append(cfg.source_id)
                if cfg.source_id not in source_summaries:
                    f0 = (existing_prov.get("files") or [{}])[0]
                    cnts = existing_prov.get("counts") or {}
                    source_summaries[cfg.source_id] = {
                        "source_name": cfg.source_name,
                        "split_role": cfg.split_role,
                        "license_tier": lic_tier,
                        "split_dir": split_name,
                        "adapter": adapter_name,
                        "adapter_stats": (existing_prov.get("extra") or {}).get("adapter_stats", {}),
                        "raw_path": str(cfg.resolve_raw_path(workspace)),
                        "output_file": str(out_dir / str(f0.get("filename") or f"records{ext}")),
                        "scanned_files": int(cnts.get("scanned_files", 0)),
                        "record_count": int(cnts.get("record_count", f0.get("record_count", 0))),
                        "rejected_count": int(cnts.get("rejected_count", 0)),
                        "byte_size": int(f0.get("byte_size", 0)),
                        "sha256": str(f0.get("sha256", "")),
                        "skipped_existing": True,
                    }
                continue

        raw_path = cfg.resolve_raw_path(workspace)
        clean_res, adapter_stats = clean_source_with_adapter(
            raw_path,
            cfg,
            scrub_secrets=scrub_secrets,
            strip_qasm_comments=strip_qasm_comments,
            reject_idle_qubits=reject_idle_qubits,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"records{ext}"

        with AtomicJsonlWriter(out_file) as writer:
            for rec in clean_res.records:
                writer.write(rec)
        assert writer.stats is not None

        if clean_res.rejected:
            rej_dir = workspace / "quarantine" / "rejected" / cfg.source_id
            rej_dir.mkdir(parents=True, exist_ok=True)
            with AtomicJsonlWriter(rej_dir / "rejected.jsonl") as rwriter:
                for rej in clean_res.rejected:
                    rwriter.write(rej)
                    rejection_reasons[str(rej.get("reason") or "unknown")] += 1

        write_provenance_manifest(
            out_dir,
            stage="cleaned",
            source_meta={**cfg.to_meta_dict(), "resolved_license_tier": lic_tier, "adapter": adapter_name},
            files=[
                {
                    "filename": out_file.name,
                    "record_count": writer.stats.record_count,
                    "byte_size": writer.stats.byte_size,
                    "sha256": writer.stats.sha256,
                }
            ],
            counts={
                "scanned_files": clean_res.scanned_files,
                "skipped_dirs": clean_res.skipped_dirs,
                "record_count": writer.stats.record_count,
                "rejected_count": len(clean_res.rejected),
                "est_tokens": sum(int(r.get("est_tokens", 0)) for r in clean_res.records),
            },
            extra={"adapter_stats": adapter_stats, "output_bucket": split_name},
        )

        source_summaries[cfg.source_id] = {
            "source_name": cfg.source_name,
            "split_role": cfg.split_role,
            "license_tier": lic_tier,
            "split_dir": split_name,
            "adapter": adapter_name,
            "adapter_stats": adapter_stats,
            "raw_path": str(raw_path),
            "output_file": str(out_file),
            "scanned_files": clean_res.scanned_files,
            "record_count": writer.stats.record_count,
            "rejected_count": len(clean_res.rejected),
            "byte_size": writer.stats.byte_size,
            "sha256": writer.stats.sha256,
        }

    total_records = sum(int(s.get("record_count", 0)) for s in source_summaries.values())
    total_rejected = sum(int(s.get("rejected_count", 0)) for s in source_summaries.values())

    report = {
        "report_type": "ai4s_cleaning_report",
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": utc_now_iso(),
        "config": {
            "tier_split": tier_split,
            "include_ambiguous": effective_include_ambiguous,
            "only_sources": sorted(only_filter) if only_filter is not None else None,
            "skip_existing": skip_existing,
        },
        "summary": {
            "sources_processed": len(source_summaries),
            "sources_skipped_existing": len(skipped_existing_ids),
            "skipped_ambiguous_sources": skipped_ambiguous,
            "total_records": total_records,
            "total_rejected": total_rejected,
            "rejection_reasons": dict(rejection_reasons.most_common()),
        },
        "sources": source_summaries,
    }
    atomic_write_json(report_path, report)
    return report


def run_all_stages(
    workspace: Path,
    *,
    sources_path: Optional[Path] = None,
    compression: str = "none",
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
    tier_split: bool = False,
    include_ambiguous: Optional[bool] = None,
    only_sources: Optional[Sequence[str]] = None,
    skip_existing: bool = False,
    enable_near_dedup: bool = True,
    near_threshold: float = 0.85,
    num_perm: int = 128,
    shingle_size: int = 5,
    verify_exact_jaccard: bool = False,
    max_bucket_size: int = 256,
    ngram_size: int = 13,
    min_ngram_hits: int = 1,
    strict_license: bool = False,
) -> Dict[str, Any]:
    """Orchestrate full pipeline: init -> clean -> dedup -> decontaminate -> validate & stats."""
    workspace = Path(workspace).expanduser()
    init_workspace(workspace)

    clean_rep = run_clean_stage(
        workspace,
        sources_path=sources_path,
        compression=compression,
        scrub_secrets=scrub_secrets,
        strip_qasm_comments=strip_qasm_comments,
        reject_idle_qubits=reject_idle_qubits,
        tier_split=tier_split,
        include_ambiguous=include_ambiguous,
        only_sources=only_sources,
        skip_existing=skip_existing,
    )
    dedup_rep = run_dedup_stage(
        workspace,
        compression=compression,
        enable_near_dedup=enable_near_dedup,
        near_threshold=near_threshold,
        num_perm=num_perm,
        shingle_size=shingle_size,
        verify_exact_jaccard=verify_exact_jaccard,
        max_bucket_size=max_bucket_size,
    )
    decontam_rep = run_decontamination_stage(
        workspace,
        compression=compression,
        ngram_size=ngram_size,
        min_ngram_hits=min_ngram_hits,
    )
    val_rep = validate_workspace(
        workspace,
        stage="final",
        strict_license=strict_license,
        check_contamination=True,
        ngram_size=ngram_size,
        min_ngram_hits=min_ngram_hits,
    )

    return {
        "workspace": str(workspace),
        "cleaning": clean_rep["summary"],
        "dedup": dedup_rep["summary"],
        "decontamination": decontam_rep["train_scan_summary"],
        "validation": {
            "passed": val_rep["passed"],
            "counts": val_rep["counts"],
            "checks": val_rep["checks"],
            "artifacts": val_rep["artifacts"],
        },
    }


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="Corpus workspace root directory (e.g., ~/run/yhj/ai4s_corpus).",
    )


def _add_clean_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sources", type=Path, default=None, help="Path to sources.json or notion_catalog.json.")
    parser.add_argument("--compression", choices=("none", "gz", "zst"), default="none")
    parser.add_argument("--no-scrub-secrets", action="store_true", help="Flag secrets without redacting.")
    parser.add_argument("--keep-qasm-comments", action="store_true", help="Keep comments in OpenQASM files.")
    parser.add_argument("--reject-idle-qubits", action="store_true", help="Reject QASM circuits with idle qubits.")
    parser.add_argument(
        "--tier-split",
        action="store_true",
        help="Route train outputs into train_tier1_permissive/ and train_tier2_research/ (auto-includes Tier-2 ambiguous sources unless --exclude-ambiguous/--tier1-only is set).",
    )
    parser.add_argument(
        "--include-ambiguous",
        action="store_true",
        default=False,
        help="Explicitly include ambiguous Tier-2 catalog entries even without --tier-split.",
    )
    parser.add_argument(
        "--exclude-ambiguous",
        "--tier1-only",
        dest="exclude_ambiguous",
        action="store_true",
        default=False,
        help="Explicitly exclude ambiguous Tier-2 catalog entries even when --tier-split is set.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated list of source_ids to clean (merges into existing cleaning_report.json).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip sources that already have valid cleaned provenance.json + verified shard SHA256.",
    )


def _resolve_include_ambiguous(args: argparse.Namespace) -> Optional[bool]:
    if getattr(args, "exclude_ambiguous", False):
        return False
    if getattr(args, "include_ambiguous", False):
        return True
    return None  # Let run_clean_stage default to `tier_split`


def _parse_only_list(only_arg: Optional[str]) -> Optional[List[str]]:
    if not only_arg:
        return None
    parts = [p.strip() for p in only_arg.split(",") if p.strip()]
    return parts or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai4s-corpus-pipeline",
        description="AI for Science corpus cleaning, dedup, decontamination, and validation CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {PIPELINE_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize standard workspace directories.")
    _add_common_args(p_init)

    p_clean = sub.add_parser("clean", help="Clean raw sources into cleaned/{train*,eval_isolated}/.")
    _add_common_args(p_clean)
    _add_clean_args(p_clean)

    p_dedup = sub.add_parser("dedup", help="Run exact + MinHash/LSH near-deduplication on cleaned/train*/.")
    _add_common_args(p_dedup)
    p_dedup.add_argument("--compression", choices=("none", "gz", "zst"), default="none")
    p_dedup.add_argument("--exact-only", action="store_true", help="Disable MinHash near-dedup.")
    p_dedup.add_argument("--near-threshold", type=float, default=0.85, help="Jaccard threshold (default: 0.85).")
    p_dedup.add_argument("--num-perm", type=int, default=128, help="MinHash permutations (default: 128).")
    p_dedup.add_argument("--shingle-size", type=int, default=5, help="Shingle token n-gram size (default: 5).")
    p_dedup.add_argument("--exact-jaccard", action="store_true", help="Retain shingle sets for exact Jaccard verification (higher RAM).")
    p_dedup.add_argument("--max-bucket-size", type=int, default=256, help="LSH bucket cap per band (default: 256).")

    p_dec = sub.add_parser(
        "decontaminate",
        help="Index cleaned/eval_isolated/ and quarantine matching training records.",
    )
    _add_common_args(p_dec)
    p_dec.add_argument("--compression", choices=("none", "gz", "zst"), default="none")
    p_dec.add_argument("--train-input-dir", type=Path, default=None, help="Override train input dir.")
    p_dec.add_argument("--eval-input-dir", type=Path, default=None, help="Override eval_isolated input dir.")
    p_dec.add_argument("--ngram-size", type=int, default=13, help="Decontamination n-gram length (default: 13).")
    p_dec.add_argument("--min-ngram-hits", type=int, default=1, help="Minimum n-gram matches to quarantine.")

    p_val = sub.add_parser(
        "validate",
        help="Validate schema, checksums, split isolation, qwalk/Tier-1 rules, zero contamination, and emit corpus_stats.json.",
    )
    _add_common_args(p_val)
    p_val.add_argument("--stage", default="final", choices=("cleaned", "deduped", "final"))
    p_val.add_argument("--strict-license", action="store_true", help="Fail if any record has UNKNOWN license.")
    p_val.add_argument("--skip-contamination-check", action="store_true")
    p_val.add_argument("--ngram-size", type=int, default=13)
    p_val.add_argument("--min-ngram-hits", type=int, default=1)

    p_all = sub.add_parser("all", help="Run full pipeline: clean -> dedup -> decontaminate -> validate -> stats.")
    _add_common_args(p_all)
    _add_clean_args(p_all)
    p_all.add_argument("--exact-only", action="store_true")
    p_all.add_argument("--near-threshold", type=float, default=0.85)
    p_all.add_argument("--num-perm", type=int, default=128)
    p_all.add_argument("--shingle-size", type=int, default=5)
    p_all.add_argument("--exact-jaccard", action="store_true")
    p_all.add_argument("--max-bucket-size", type=int, default=256)
    p_all.add_argument("--ngram-size", type=int, default=13)
    p_all.add_argument("--min-ngram-hits", type=int, default=1)
    p_all.add_argument("--strict-license", action="store_true")

    p_analyze = sub.add_parser(
        "analyze",
        help="Run read-only fine-grained corpus distribution analytics, tokenizer calibration, and visualization.",
    )
    add_analyze_arguments(p_analyze)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        return run_analyze_from_args(args)

    workspace = args.workspace.expanduser()

    if args.command == "init":
        res = init_workspace(workspace)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "clean":
        res = run_clean_stage(
            workspace,
            sources_path=args.sources,
            compression=args.compression,
            scrub_secrets=not args.no_scrub_secrets,
            strip_qasm_comments=not args.keep_qasm_comments,
            reject_idle_qubits=args.reject_idle_qubits,
            tier_split=args.tier_split,
            include_ambiguous=_resolve_include_ambiguous(args),
            only_sources=_parse_only_list(args.only),
            skip_existing=args.skip_existing,
        )
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
        return 0

    if args.command == "dedup":
        res = run_dedup_stage(
            workspace,
            compression=args.compression,
            enable_near_dedup=not args.exact_only,
            near_threshold=args.near_threshold,
            num_perm=args.num_perm,
            shingle_size=args.shingle_size,
            verify_exact_jaccard=args.exact_jaccard,
            max_bucket_size=args.max_bucket_size,
        )
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
        return 0

    if args.command == "decontaminate":
        res = run_decontamination_stage(
            workspace,
            compression=args.compression,
            train_input_dir=args.train_input_dir,
            eval_input_dir=args.eval_input_dir,
            ngram_size=args.ngram_size,
            min_ngram_hits=args.min_ngram_hits,
        )
        print(
            json.dumps(
                {
                    "eval_index_summary": res["eval_index_summary"],
                    "train_scan_summary": res["train_scan_summary"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "validate":
        res = validate_workspace(
            workspace,
            stage=args.stage,
            strict_license=args.strict_license,
            check_contamination=not args.skip_contamination_check,
            ngram_size=args.ngram_size,
            min_ngram_hits=args.min_ngram_hits,
        )
        print(
            json.dumps(
                {
                    "passed": res["passed"],
                    "checks": res["checks"],
                    "counts": res["counts"],
                    "errors": res["errors"][:20],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if res["passed"] else 1

    if args.command == "all":
        res = run_all_stages(
            workspace,
            sources_path=args.sources,
            compression=args.compression,
            scrub_secrets=not args.no_scrub_secrets,
            strip_qasm_comments=not args.keep_qasm_comments,
            reject_idle_qubits=args.reject_idle_qubits,
            tier_split=args.tier_split,
            include_ambiguous=_resolve_include_ambiguous(args),
            only_sources=_parse_only_list(args.only),
            skip_existing=args.skip_existing,
            enable_near_dedup=not args.exact_only,
            near_threshold=args.near_threshold,
            num_perm=args.num_perm,
            shingle_size=args.shingle_size,
            verify_exact_jaccard=args.exact_jaccard,
            max_bucket_size=args.max_bucket_size,
            ngram_size=args.ngram_size,
            min_ngram_hits=args.min_ngram_hits,
            strict_license=args.strict_license,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["validation"]["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
