#!/usr/bin/env python3
"""Build Unified 5-Level Anti-Isomorphism Decontamination Firewall v4.0 (`decontam_v4_5level.json`).

Combines:
  1. Frozen 50-source `decontam_index_v3_final.json` (exact, 13-gram CRT shingles, Python AST, legacy circuits).
  2. Official NA-CompBench zero-plaintext cryptographic manifest (`na_compbench_decontam_fingerprints.json`):
     22 arXiv IDs, 22 title hashes, 35 repo/file pairs, 33 unique filenames, 2,454 raw_sha256,
     2,373 pyseq1, 4,870 pywin16, 2,303 pywl1, 402 pyskel1, 3,435 repo_cleaner (wl2/spec/heis).
  3. Frozen `heldout_arxiv_2026_bpb.jsonl.zst` (200 papers -> L1 arXiv IDs + title hashes + L2 80-char anchors).
  4. Hard post-cutoff gate (`>= 2026-11-01` / arXiv `>= 2611.*`).
  5. Re-indexed Levels 2–5 (80-char anchors, 16-gate sliding windows, WL-DAG, Eigen-spectrum, Heisenberg lightcone)
     across all local/legacy/v3 benchmarks, `eval_staging/`, `eval_nc_private/`, offline cached `IFEval` + `MMLU`,
     and pre-hashed external v4 benchmarks (`FTCircuitBench`, `QBugLM`, `CMMLU`).

Zero raw benchmark text is ever written to the output index.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterator

import zstandard as zstd

from pipeline.v4.decontam_v4 import (
    DecontaminatorV4,
    extract_candidate_qasm_blocks,
    extract_index_anchors80,
    strip_arxiv_version,
)

_RE_ARXIV_ID_EXTRACT = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
_RE_LATEX_TITLE_EXTRACT = re.compile(r"\\title\s*(?:\[[^\]]*\])?\s*\{([^{}]{15,400})\}", re.DOTALL)


def _qco_dsl_to_qasm2(dsl: str) -> str:
    """Convert QCO legacy DSL (`QUBITS 4\\nh 0; cx 0 1; ...`) to OpenQASM 2.0 for L3/L4/L5 indexing."""
    lines = [ln.strip() for ln in (dsl or "").splitlines() if ln.strip()]
    if not lines or not lines[0].upper().startswith("QUBITS"):
        return ""
    parts = lines[0].split()
    if len(parts) < 2 or not parts[1].isdigit():
        return ""
    nq = int(parts[1])
    body = " ".join(lines[1:])
    q_lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{nq}];"]
    for raw_stmt in body.split(";"):
        toks = raw_stmt.strip().split()
        if len(toks) < 2:
            continue
        g = toks[0].lower()
        qargs = [f"q[{t}]" for t in toks[1:] if t.isdigit()]
        if qargs:
            q_lines.append(f"{g} {', '.join(qargs)};")
    return "\n".join(q_lines) if len(q_lines) > 3 else ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_jsonl_or_zst(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    if path.name.endswith(".zst"):
        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fin, dctx.stream_reader(fin) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                s = line.strip()
                if s:
                    try:
                        yield json.loads(s)
                    except json.JSONDecodeError:
                        continue
    elif path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    try:
                        yield json.loads(s)
                    except json.JSONDecodeError:
                        continue
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    try:
                        yield json.loads(s)
                    except json.JSONDecodeError:
                        continue


def _extract_fields_from_eval_rec(rec: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Extract (prose_texts, code_texts, qasm_texts) from arbitrary benchmark JSONL record schemas."""
    texts: list[str] = []
    codes: list[str] = []
    qasms: list[str] = []

    text_keys = (
        "question", "problem", "prompt", "prompt_en", "prompt_zh", "input", "instruction", "text", "context",
        "stem", "query", "solution", "answer", "reference", "reference_answer",
        "rationale", "explanation", "gold", "target", "description", "task",
    )
    code_keys = (
        "code", "canonical_solution", "complete_prompt", "code_prompt", "solution_code",
        "python_code", "reference_code", "gold_code", "prefix", "suffix", "middle",
        "gold_middle", "test", "entry_point_code", "test_harness",
    )
    qasm_keys = (
        "qasm", "qasm2", "qasm3", "input_qasm", "input_qasm3", "full_qasm3",
        "target_qasm", "reference_qasm", "reference_solution",
        "circuit_qasm", "openqasm", "openqasm2", "openqasm3", "canonical_qasm",
        "highlevel_clean_qasm3", "canonical_local_qasm2",
    )

    for k in text_keys:
        v = rec.get(k)
        if isinstance(v, str) and len(v.strip()) >= 15:
            texts.append(v)
            if "OPENQASM" in v or "qreg " in v or "qubit[" in v:
                qasms.extend(extract_candidate_qasm_blocks(v))
    for k in code_keys:
        v = rec.get(k)
        if isinstance(v, str) and len(v.strip()) >= 20:
            codes.append(v)
            if "OPENQASM" in v or "qreg " in v or "qubit[" in v:
                qasms.extend(extract_candidate_qasm_blocks(v))
    for k in qasm_keys:
        v = rec.get(k)
        if isinstance(v, str) and len(v.strip()) >= 20:
            qasms.append(v)

    # Convert QCO legacy DSL (`QUBITS N\nh 0; cx 0 1; ...`) into OpenQASM 2.0 for L3/L4/L5 indexing
    dsl_raw = rec.get("dsl")
    if isinstance(dsl_raw, str) and "QUBITS" in dsl_raw:
        qasm_from_dsl = _qco_dsl_to_qasm2(dsl_raw)
        if qasm_from_dsl:
            qasms.append(qasm_from_dsl)

    # Also inspect nested `options` / `choices` concatenated with question if present
    q_main = rec.get("question") or rec.get("problem") or rec.get("prompt") or ""
    opts = rec.get("options") or rec.get("choices")
    if isinstance(q_main, str) and isinstance(opts, list) and opts:
        joined = q_main + " " + " ".join(str(x) for x in opts if x)
        if len(joined) >= 30:
            texts.append(joined)

    # Deduplicate while preserving order
    texts = list(dict.fromkeys(texts))
    codes = list(dict.fromkeys(codes))
    qasms = list(dict.fromkeys(qasms))
    return texts, codes, qasms


def absorb_delta_v4_shard(d: DecontaminatorV4, shard_path: Path) -> dict[str, int]:
    """Merge a pre-hashed one-way v4 delta shard (e.g., FTCircuitBench + QBugLM + CMMLU)."""
    other = DecontaminatorV4.load(shard_path)
    d.blocked_arxiv_ids.update(other.blocked_arxiv_ids)
    d.blocked_title_hashes.update(other.blocked_title_hashes)
    d.blocked_repo_files.update(other.blocked_repo_files)
    d.blocked_unique_filenames.update(other.blocked_unique_filenames)
    d.blocked_feynman_stems.update(other.blocked_feynman_stems)
    d.blocked_path_patterns.update(other.blocked_path_patterns)
    d.exact_hashes.update(other.exact_hashes)
    d.raw_sha256_hashes.update(other.raw_sha256_hashes)
    d.anchor80_hashes.update(other.anchor80_hashes)
    d.shingle_hashes.update(other.shingle_hashes)
    d.code_ast_hashes.update(other.code_ast_hashes)
    d.window16_hashes.update(other.window16_hashes)
    d.norm_seq_hashes.update(other.norm_seq_hashes)
    d.wl_dag_hashes.update(other.wl_dag_hashes)
    d.skeleton_hashes.update(other.skeleton_hashes)
    d.circuit_hashes.update(other.circuit_hashes)
    d.repo_cleaner_hashes.update(other.repo_cleaner_hashes)
    d.spectral_hashes.update(other.spectral_hashes)
    d.heisenberg_hashes.update(other.heisenberg_hashes)
    for k, v in other.sources.items():
        for mk, mv in v.items():
            d.sources[k][mk] += int(mv)
    return other.summary_counts()


def index_heldout_bpb(d: DecontaminatorV4, bpb_path: Path) -> int:
    """Index 200 frozen heldout BPB arXiv papers: L1 arXiv IDs & title hashes + L2 anchors/shingles."""
    count = 0
    for rec in iter_jsonl_or_zst(bpb_path):
        count += 1
        txt = str(rec.get("text") or "")
        aid = str(rec.get("arxiv_id") or rec.get("id") or rec.get("doc_id") or "")
        if not aid:
            m = _RE_ARXIV_ID_EXTRACT.search(str(rec.get("source") or "") + " " + txt[:1024])
            if m:
                aid = m.group(1)
        else:
            m = _RE_ARXIV_ID_EXTRACT.search(aid)
            if m:
                aid = m.group(1)
        title = str(rec.get("title") or "")
        if not title and txt:
            mt = _RE_LATEX_TITLE_EXTRACT.search(txt[:8192])
            if mt:
                title = mt.group(1)
            else:
                # Extract first Markdown `# Title` or `[Title: ...]` header if present
                for ln in txt[:1024].splitlines():
                    ln_s = ln.strip()
                    if ln_s.startswith("# ") and len(ln_s) >= 18:
                        title = ln_s[2:].strip()
                        break
        # Odd stride=5 shingles already in v3; add L1 arXiv ID + title hash + L2 80-char anchors (head/mid/tail)
        d.add_eval_item(
            "heldout_arxiv_2026_bpb",
            texts=[txt[:4000], txt[len(txt) // 2 : len(txt) // 2 + 4000]] if len(txt) > 8000 else [txt],
            arxiv_id=strip_arxiv_version(aid) if aid else "",
            title=title,
            shingle_stride=5,
            index_anchors=True,
            index_circuit_levels_3_to_5=False,
        )
    return count


def index_benchmark_dir_levels_2_to_5(d: DecontaminatorV4, benchmarks_dir: Path) -> dict[str, int]:
    """Index all JSONL benchmarks in `benchmarks/` across Levels 2–5 (anchors + 16g windows + WL-DAG + spec/heis)."""
    stats: dict[str, int] = {}
    if not benchmarks_dir.exists():
        return stats
    d.add_legacy_hash_files(benchmarks_dir)
    for jp in sorted(benchmarks_dir.rglob("*.jsonl")):
        if jp.name.endswith("_report.jsonl"):
            continue
        src_name = f"bench_v4:{jp.parent.name}:{jp.stem}"
        n_rows = 0
        for rec in iter_jsonl_or_zst(jp):
            n_rows += 1
            texts, codes, qasms = _extract_fields_from_eval_rec(rec)
            # Only index anchors/circuits/AST (shingles already in v3 or added cleanly with stride=1)
            d.add_eval_item(
                src_name,
                texts=texts,
                code_texts=codes,
                qasm_texts=qasms,
                shingle_stride=1,
                index_anchors=True,
                index_circuit_levels_3_to_5=True,
                index_skeleton=False,
            )
        stats[src_name] = n_rows
    return stats


def index_jsonl_dir_anchors_and_circuits(
    d: DecontaminatorV4,
    target_dir: Path,
    *,
    prefix: str,
    skip_stems: set[str] | None = None,
    add_shingles: bool = False,
) -> dict[str, int]:
    """Add Level-2 80-char anchors (+ Levels 3–5 for any embedded QASM) from staging/private JSONL(.zst) files."""
    stats: dict[str, int] = {}
    if not target_dir.exists():
        return stats
    skip = skip_stems or set()
    files = sorted(list(target_dir.rglob("*.jsonl.zst")) + list(target_dir.rglob("*.jsonl")))
    for fp in files:
        stem = fp.name.replace(".jsonl.zst", "").replace(".jsonl", "")
        if stem in skip or "raw_heldout_arxiv" in stem:
            continue
        src_name = f"{prefix}:{stem}"
        n_rows = 0
        n_anc = 0
        for rec in iter_jsonl_or_zst(fp):
            n_rows += 1
            texts, codes, qasms = _extract_fields_from_eval_rec(rec)
            for t in texts:
                for anc in extract_index_anchors80(t, is_code=False):
                    d.anchor80_hashes.add(anc)
                    n_anc += 1
            for c in codes:
                for anc in extract_index_anchors80(c, is_code=True):
                    d.anchor80_hashes.add(anc)
                    n_anc += 1
            if qasms:
                d.add_eval_item(
                    src_name,
                    qasm_texts=qasms,
                    index_anchors=False,
                    index_circuit_levels_3_to_5=True,
                )
            if add_shingles and (texts or codes):
                d.add_eval_item(
                    src_name,
                    texts=texts,
                    code_texts=codes,
                    shingle_stride=1,
                    index_anchors=False,
                    index_circuit_levels_3_to_5=False,
                )
        d.sources[src_name]["anchor80_added"] += n_anc
        d.sources[src_name]["items_scanned"] += n_rows
        stats[src_name] = n_rows
    return stats


def index_offline_hf_arrow_datasets(d: DecontaminatorV4, hf_cache_dir: Path) -> dict[str, int]:
    """Index cached offline HF eval benchmarks (`google___if_eval`, `cais___mmlu`) via PyArrow (one-way hashes only)."""
    stats: dict[str, int] = {}
    if not hf_cache_dir.exists():
        return stats
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except Exception:
        return stats

    def _iter_arrow_rows(arrow_path: Path) -> Iterator[dict[str, Any]]:
        try:
            with pa.memory_map(str(arrow_path), "r") as source:
                try:
                    reader = ipc.open_stream(source)
                    table = reader.read_all()
                except Exception:
                    reader = ipc.open_file(source)
                    table = reader.read_all()
            cols = table.column_names
            py_cols = {c: table[c].to_pylist() for c in cols}
            n = table.num_rows
            for i in range(n):
                yield {c: py_cols[c][i] for c in cols}
        except Exception:
            return

    # 1. IFEval (`google___if_eval`)
    ifeval_dir = hf_cache_dir / "google___if_eval"
    if ifeval_dir.exists():
        n = 0
        for ap in sorted(ifeval_dir.rglob("*.arrow")):
            for row in _iter_arrow_rows(ap):
                p = str(row.get("prompt") or "").strip()
                if len(p) >= 20:
                    d.add_eval_item(
                        "hf_cached_ifeval",
                        texts=[p],
                        shingle_stride=1,
                        index_anchors=True,
                        index_circuit_levels_3_to_5=False,
                    )
                    n += 1
        stats["hf_cached_ifeval"] = n

    # 2. MMLU (`cais___mmlu`, test split)
    mmlu_dir = hf_cache_dir / "cais___mmlu"
    if mmlu_dir.exists():
        n = 0
        for ap in sorted(mmlu_dir.rglob("*test*.arrow")):
            for row in _iter_arrow_rows(ap):
                q = str(row.get("question") or "").strip()
                choices = row.get("choices") or []
                full = q + " " + " ".join(str(c) for c in choices if c)
                if len(q) >= 20:
                    d.add_eval_item(
                        "hf_cached_mmlu_test",
                        texts=[q, full],
                        shingle_stride=3,  # odd stride coprime to query stride 2, keeps RAM lean
                        index_anchors=True,
                        index_circuit_levels_3_to_5=False,
                    )
                    n += 1
        stats["hf_cached_mmlu_test"] = n

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-Level Decontam Firewall v4.0")
    parser.add_argument("--v3-index", type=Path, required=True)
    parser.add_argument("--na-compbench-fp", type=Path, required=True)
    parser.add_argument("--ext-hash-shard", type=Path, default=None)
    parser.add_argument("--heldout-bpb", type=Path, required=True)
    parser.add_argument("--benchmarks-dir", type=Path, required=True)
    parser.add_argument("--eval-staging-dir", type=Path, default=None)
    parser.add_argument("--eval-nc-private-dir", type=Path, default=None)
    parser.add_argument("--hf-cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--out-gz", type=Path, default=None)
    parser.add_argument("--audit-out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    d = DecontaminatorV4()

    print(f"[BUILD-V4] 1. Absorbing frozen v3 50-source index: {args.v3_index}", flush=True)
    v3_info = d.absorb_v3_index(args.v3_index)
    gc.collect()
    print(f"           v3 absorbed: {v3_info} ({time.time() - t0:.1f}s)", flush=True)

    print(f"[BUILD-V4] 2. Absorbing NA-CompBench cryptographic fingerprints: {args.na_compbench_fp}", flush=True)
    na_info = d.absorb_na_compbench_fingerprints(args.na_compbench_fp)
    print(f"           NA-CompBench absorbed: {na_info} ({time.time() - t0:.1f}s)", flush=True)

    ext_info: dict[str, int] = {}
    if args.ext_hash_shard and args.ext_hash_shard.exists():
        print(f"[BUILD-V4] 3. Merging external one-way hash shard (FTCircuitBench/QBugLM/CMMLU): {args.ext_hash_shard}", flush=True)
        ext_info = absorb_delta_v4_shard(d, args.ext_hash_shard)
        gc.collect()
        print(f"           External shard merged: {ext_info} ({time.time() - t0:.1f}s)", flush=True)

    print(f"[BUILD-V4] 4. Indexing frozen heldout_arxiv_2026_bpb (L1 IDs/titles + L2 anchors): {args.heldout_bpb}", flush=True)
    n_bpb = index_heldout_bpb(d, args.heldout_bpb)
    print(f"           Heldout BPB indexed: {n_bpb} papers ({time.time() - t0:.1f}s)", flush=True)

    print(f"[BUILD-V4] 5. Re-indexing local/legacy/v3 benchmarks (L2 anchors + L3-L5 circuits): {args.benchmarks_dir}", flush=True)
    bench_stats = index_benchmark_dir_levels_2_to_5(d, args.benchmarks_dir)
    gc.collect()
    print(f"           Benchmarks re-indexed: {len(bench_stats)} files ({time.time() - t0:.1f}s)", flush=True)

    staging_stats: dict[str, int] = {}
    if args.eval_staging_dir and args.eval_staging_dir.exists():
        print(f"[BUILD-V4] 6. Adding L2 80-char anchors (+ circuit L3-L5) from eval_staging: {args.eval_staging_dir}", flush=True)
        staging_stats = index_jsonl_dir_anchors_and_circuits(
            d, args.eval_staging_dir, prefix="staging_v4", add_shingles=False
        )
        gc.collect()
        print(f"           eval_staging scanned: {len(staging_stats)} files ({time.time() - t0:.1f}s)", flush=True)

    nc_stats: dict[str, int] = {}
    if args.eval_nc_private_dir and args.eval_nc_private_dir.exists():
        print(f"[BUILD-V4] 7. Adding L2 80-char anchors from eval_nc_private (one-way hashes only): {args.eval_nc_private_dir}", flush=True)
        nc_stats = index_jsonl_dir_anchors_and_circuits(
            d, args.eval_nc_private_dir, prefix="nc_private_v4", add_shingles=False
        )
        gc.collect()
        print(f"           eval_nc_private scanned: {len(nc_stats)} files ({time.time() - t0:.1f}s)", flush=True)

    hf_stats: dict[str, int] = {}
    if args.hf_cache_dir and args.hf_cache_dir.exists():
        print(f"[BUILD-V4] 8. Indexing offline cached HF evals (IFEval + MMLU): {args.hf_cache_dir}", flush=True)
        hf_stats = index_offline_hf_arrow_datasets(d, args.hf_cache_dir)
        gc.collect()
        print(f"           Offline HF cached indexed: {hf_stats} ({time.time() - t0:.1f}s)", flush=True)

    print(f"[BUILD-V4] 9. Saving atomically to {args.out} ...", flush=True)
    counts = d.save(args.out)
    out_sha = sha256_file(args.out)
    out_mb = round(args.out.stat().st_size / 1e6, 2)

    gz_sha = ""
    gz_mb = 0.0
    if args.out_gz:
        d.save(args.out_gz)
        gz_sha = sha256_file(args.out_gz)
        gz_mb = round(args.out_gz.stat().st_size / 1e6, 2)

    summary = {
        "version": "4.0.0",
        "built_at_epoch_s": round(time.time(), 1),
        "elapsed_s": round(time.time() - t0, 1),
        "out_path": str(args.out),
        "out_sha256": out_sha,
        "out_mb": out_mb,
        "out_gz_path": str(args.out_gz) if args.out_gz else "",
        "out_gz_sha256": gz_sha,
        "out_gz_mb": gz_mb,
        "post_cutoff_date": d.post_cutoff_date,
        "post_cutoff_arxiv_yymm": d.post_cutoff_arxiv_yymm,
        "heldout_bpb_papers": n_bpb,
        "counts": counts,
        "stages": {
            "v3_absorbed": v3_info,
            "na_compbench": na_info,
            "ext_hash_shard": ext_info,
            "benchmarks_dir": bench_stats,
            "eval_staging": staging_stats,
            "eval_nc_private": nc_stats,
            "hf_cached": hf_stats,
        },
    }
    if args.audit_out:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_a = args.audit_out.with_name(args.audit_out.name + ".tmp")
        tmp_a.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_a.replace(args.audit_out)

    print(
        f"[BUILD-V4 DONE] {out_mb} MB sha256={out_sha[:16]}... | elapsed={summary['elapsed_s']}s\n"
        f"                counts={json.dumps(counts, ensure_ascii=False)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
