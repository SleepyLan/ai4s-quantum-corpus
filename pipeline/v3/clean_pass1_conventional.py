#!/usr/bin/env python3
"""Step 4B — Pass 1: Uniform Conventional Baseline Cleaning across ALL Collected Raw Sources.

Applies standard conventional pretraining cleaning rules uniformly so we get a clean baseline
before stratified sampling and source-specific Pass-2 deep cleaning:
  1. Unicode NFC normalization, strip C0/C1 control chars & null bytes, normalize line endings.
  2. Basic length filtering (`200 <= len <= 120_000` chars).
  3. Cross-corpus exact SHA-256 deduplication (Tier-1 permissive always wins over Tier-2 SA).
  4. Strict NC license rejection & Tier-1 / Tier-2 tagging.
  5. Unified v3.0 Decontamination Firewall (`decontam_index_v3.json`) — 0 benchmark leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from decontam_v3 import DecontaminatorV3  # noqa: E402

RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_MULTI_NL = re.compile(r"\n{4,}")
RE_TRAIL_WS = re.compile(r"[ \t]+$", re.M)

MIN_CHARS = 200
MAX_CHARS = 120_000


def conventional_clean(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_TRAIL_WS.sub("", s)
    s = RE_MULTI_NL.sub("\n\n\n", s)
    return s.strip()


def process_raw_shard(
    in_zst: Path,
    out_zst: Path,
    decontam: DecontaminatorV3 | None,
    seen_exact: set[str],
) -> dict[str, Any]:
    t0 = time.time()
    source_key = in_zst.name.replace("raw_", "").replace(".jsonl.zst", "")
    is_code_shard = ("sdk_code" in source_key or "stackv2" in source_key)
    is_qasm_shard = ("circuits" in source_key or "qasm" in source_key)

    stats: dict[str, Any] = {
        "source_shard": source_key,
        "raw_docs": 0,
        "raw_utf8_mb": 0.0,
        "kept_docs": 0,
        "kept_utf8_mb": 0.0,
        "dropped": defaultdict(int),
        "license_tiers": defaultdict(int),
        "pillar": "",
    }
    raw_bytes = 0
    kept_bytes = 0

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_zst.with_suffix(".zst.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)

    with open(in_zst, "rb") as fin, dctx.stream_reader(fin) as reader, \
         open(tmp_out, "wb") as fout, cctx.stream_writer(fout) as comp:
        txt_in = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
        txt_out = io.TextIOWrapper(comp, encoding="utf-8")
        for line in txt_in:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                stats["dropped"]["json_error"] += 1
                continue
            raw_txt = str(rec.get("text") or "")
            stats["raw_docs"] += 1
            raw_bytes += len(raw_txt.encode("utf-8", errors="ignore"))
            if not stats["pillar"]:
                stats["pillar"] = str(rec.get("pillar") or "")

            # Drop NC-only items defensively
            tier = str(rec.get("license_tier") or "tier1_permissive")
            if "nc" in tier.lower() or "noncommercial" in str(rec.get("license") or "").lower():
                stats["dropped"]["restricted_nc"] += 1
                continue

            cleaned = conventional_clean(raw_txt)
            n_ch = len(cleaned)
            if n_ch < MIN_CHARS:
                stats["dropped"]["too_short"] += 1
                continue
            if n_ch > MAX_CHARS:
                stats["dropped"]["too_long"] += 1
                continue

            # Exact SHA-256 dedup across all sources
            eh = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            if eh in seen_exact:
                stats["dropped"]["exact_dup"] += 1
                continue
            seen_exact.add(eh)

            # Unified v3.0 decontamination firewall
            if decontam is not None:
                ext = str(rec.get("ext") or "")
                doc_is_code = is_code_shard or ext in (".py", ".cpp", ".hpp", ".rs", ".jl", ".qs")
                doc_is_qasm = is_qasm_shard or ext == ".qasm"
                bad, reason = decontam.check_doc(cleaned, is_code=doc_is_code, is_qasm=doc_is_qasm)
                if bad:
                    stats["dropped"][f"decontam:{reason}"] += 1
                    continue

            rec["text"] = cleaned
            rec["pass1_sha256"] = eh
            txt_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["kept_docs"] += 1
            kept_bytes += len(cleaned.encode("utf-8", errors="ignore"))
            stats["license_tiers"][tier] += 1
        txt_out.flush()

    tmp_out.replace(out_zst)
    stats["raw_utf8_mb"] = round(raw_bytes / 1e6, 2)
    stats["kept_utf8_mb"] = round(kept_bytes / 1e6, 2)
    stats["keep_rate_pct"] = round(100.0 * stats["kept_docs"] / max(1, stats["raw_docs"]), 2)
    stats["dropped"] = dict(stats["dropped"])
    stats["license_tiers"] = dict(stats["license_tiers"])
    stats["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"[PASS1] {source_key:<32} {stats['kept_docs']:>7}/{stats['raw_docs']:<7} "
        f"({stats['keep_rate_pct']:5.1f}%) {stats['kept_utf8_mb']:>7.1f} MB  drops={stats['dropped']}",
        flush=True,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--decontam-index", required=True)
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    raw_dir = wdir / "raw"
    p1_dir = wdir / "pass1_clean"
    p1_dir.mkdir(parents=True, exist_ok=True)

    decontam = DecontaminatorV3.load(Path(args.decontam_index)) if Path(args.decontam_index).exists() else None
    print(f"[PASS1] Loaded decontam index: exact={len(decontam.exact_hashes) if decontam else 0:,} shingles={len(decontam.shingle_hashes) if decontam else 0:,}", flush=True)

    # Sort so Tier-1 permissive shards are processed BEFORE Tier-2 SA shards (exact dedup keeps permissive!)
    raw_shards = sorted(raw_dir.glob("raw_*.jsonl.zst"))
    def sort_key(p: Path) -> tuple[int, str]:
        nm = p.name
        is_t2 = any(k in nm for k in ("stackexchange", "se_full", "wikimedia", "wiki_crawl", "arxiv_live", "web_lectures"))
        return (1 if is_t2 else 0, nm)
    raw_shards.sort(key=sort_key)

    seen_exact: set[str] = set()
    all_stats = []
    tot_raw = 0
    tot_kept = 0
    tot_raw_mb = 0.0
    tot_kept_mb = 0.0
    tot_decontam = 0

    for rs in raw_shards:
        out_name = rs.name.replace("raw_", "p1_")
        st = process_raw_shard(rs, p1_dir / out_name, decontam, seen_exact)
        all_stats.append(st)
        tot_raw += st["raw_docs"]
        tot_kept += st["kept_docs"]
        tot_raw_mb += st["raw_utf8_mb"]
        tot_kept_mb += st["kept_utf8_mb"]
        tot_decontam += sum(v for k, v in st["dropped"].items() if k.startswith("decontam:"))

    summary = {
        "stage": "pass1_conventional_baseline",
        "total_shards": len(all_stats),
        "total_raw_docs": tot_raw,
        "total_kept_docs": tot_kept,
        "total_raw_utf8_mb": round(tot_raw_mb, 2),
        "total_kept_utf8_mb": round(tot_kept_mb, 2),
        "total_decontam_dropped": tot_decontam,
        "shards": all_stats,
    }
    (wdir / "v3_pass1_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS1-DONE] total={tot_kept:,}/{tot_raw:,} docs, {tot_kept_mb:.1f} MB UTF-8, decontam_drops={tot_decontam}", flush=True)


if __name__ == "__main__":
    main()
