#!/usr/bin/env python3
"""Ultra-fast direct Parquet CDN downloader & domain filter for scw6eep (zero HF /api/tree 429s!).

Downloads resolved parquet shards via `curl -L -C -` from `hf-mirror.com` (fallback `huggingface.co`),
streams rows through pyarrow in batches, applies domain filtering & NC rejection, writes RAW
`.jsonl.zst` shards, and immediately deletes each temporary parquet file after ingestion!
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from collect_v3_common_pile import (  # noqa: E402
    RE_ARXIV_KEEP_CAT,
    RE_LIBRETEXTS_KEEP,
    RE_SE_KEEP_SITE,
    RE_ZH_STEM,
    classify_subtopic,
    detect_license_tier,
    meta_to_str,
)


def curl_download(url: str, dest: Path, mirror: str = "https://hf-mirror.com") -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    m_url = url.replace("https://huggingface.co", mirror)
    for try_url in (m_url, url):
        for attempt in range(3):
            r = subprocess.run(
                [
                    "curl", "-sS", "-L", "-C", "-", "--fail",
                    "--connect-timeout", "15", "--max-time", "600",
                    "-o", str(dest), try_url,
                ],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and dest.exists() and dest.stat().st_size > 1024:
                return True
            time.sleep(2 * (attempt + 1))
    return False


def run_job(
    name: str,
    manifest_key: str,
    pillar: str,
    urls_map: dict[str, list[dict[str, Any]]],
    tmp_dir: Path,
    out_dir: Path,
    filter_fn,
    max_utf8_mb: float,
    max_files: int | None,
    default_license: str,
) -> dict[str, Any]:
    out_zst = out_dir / f"raw_{name}.jsonl.zst"
    man_f = out_zst.with_suffix(".manifest.json")
    if out_zst.exists() and man_f.exists() and out_zst.stat().st_size > 50_000:
        prev = json.loads(man_f.read_text(encoding="utf-8"))
        print(f"[SKIP-DONE] {name:<30} docs={prev.get('kept_docs',0):>7} utf8={prev.get('utf8_mb',0):>7.1f} MB", flush=True)
        return prev

    files = urls_map.get(manifest_key) or []
    if max_files:
        files = files[:max_files]
    if not files:
        print(f"[WARN-EMPTY] No parquet URLs for {name} ({manifest_key})", flush=True)
        return {"source": name, "error": "no_urls"}

    t0 = time.time()
    target_bytes = int(max_utf8_mb * 1_000_000)
    scanned = 0
    kept = 0
    kept_bytes = 0
    dropped_nc = 0
    subtopics: dict[str, int] = {}
    tiers: dict[str, int] = {}
    files_done = 0

    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=4)
    print(f"[PQ-START ] {name:<30} files={len(files):>3} target<={max_utf8_mb:.0f} MB ...", flush=True)

    with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for fi, finfo in enumerate(files):
            if kept_bytes >= target_bytes:
                break
            pq_path = tmp_dir / f"{name}_{fi:04d}.parquet"
            ok = curl_download(finfo["url"], pq_path)
            if not ok:
                print(f"  [PQ-WARN] {name} file {fi} download failed", flush=True)
                continue
            try:
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=2048):
                    cols = batch.to_pydict()
                    n_rows = len(next(iter(cols.values()))) if cols else 0
                    keys = list(cols.keys())
                    for ri in range(n_rows):
                        scanned += 1
                        row = {k: cols[k][ri] for k in keys}
                        res = filter_fn(row)
                        if res is None:
                            continue
                        text, sub, ms, doc_id, extra = res
                        if not text or len(text) < 150:
                            continue
                        tier, lic = detect_license_tier(ms, default_license)
                        if tier == "restricted_nc":
                            dropped_nc += 1
                            continue
                        rec = {
                            "id": f"{name}:{doc_id or scanned}",
                            "pillar": pillar,
                            "source": name,
                            "hf_key": manifest_key,
                            "subtopic": sub,
                            "license_tier": tier,
                            "license": lic,
                            "text": text,
                        }
                        if extra:
                            rec["meta"] = extra
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        kept += 1
                        kept_bytes += len(text.encode("utf-8", errors="ignore"))
                        subtopics[sub] = subtopics.get(sub, 0) + 1
                        tiers[tier] = tiers.get(tier, 0) + 1
                        if kept_bytes >= target_bytes:
                            break
                    if kept_bytes >= target_bytes:
                        break
                files_done += 1
            except Exception as e:
                print(f"  [PQ-ERR ] {name} file {fi}: {e}", flush=True)
            finally:
                pq_path.unlink(missing_ok=True)
            print(f"  [{name}] file {fi+1}/{len(files)} scanned={scanned:>8,} kept={kept:>7,} utf8={kept_bytes/1e6:>7.1f} MB ({time.time()-t0:.0f}s)", flush=True)
        w.flush()

    tmp_zst.replace(out_zst)
    st = {
        "source": name,
        "hf_key": manifest_key,
        "pillar": pillar,
        "files_processed": files_done,
        "scanned_rows": scanned,
        "kept_docs": kept,
        "dropped_nc": dropped_nc,
        "utf8_mb": round(kept_bytes / 1e6, 2),
        "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
        "subtopics": subtopics,
        "license_tiers": tiers,
        "elapsed_s": round(time.time() - t0, 1),
    }
    man_f.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PQ-DONE  ] {name:<30} kept={kept:>7,}/{scanned:<8,} utf8={st['utf8_mb']:>7.1f} MB ({st['elapsed_s']}s)", flush=True)
    return st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tmp-dir", required=True)
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    urls_map = json.loads(Path(args.urls_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    tmp_dir = Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    def filt_arxiv(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        doc_id = str(row.get("id") or "")
        if RE_ARXIV_KEEP_CAT.search(ms) or RE_ARXIV_KEEP_CAT.search(doc_id):
            sub = classify_subtopic(txt, ms) or "physics_math_arxiv"
            return txt, sub, ms, doc_id, {"arxiv_id": doc_id}
        sub = classify_subtopic(txt, ms)
        return (txt, sub, ms, doc_id, {"arxiv_id": doc_id}) if sub else None

    def filt_pes2o(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        if any(k in ms for k in ("Physics", "Mathematics", "Computer Science", "Quantum")):
            sub = classify_subtopic(txt, ms)
            if sub:
                return txt, sub, ms, str(row.get("id") or ""), None
        return None

    def filt_stackexchange(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        if RE_SE_KEEP_SITE.search(ms):
            sub = classify_subtopic(txt, ms)
            if "quantumcomputing.stackexchange" in ms.lower():
                return txt, "quantum", ms, str(row.get("id") or ""), {"se_site": "qcse"}
            if "physics.stackexchange" in ms.lower():
                return txt, sub or "physics_general", ms, str(row.get("id") or ""), {"se_site": "physics"}
            if sub:
                return txt, sub, ms, str(row.get("id") or ""), {"se_site": "math_sci"}
            return None
        sub = classify_subtopic(txt, ms)
        return (txt, sub, ms, str(row.get("id") or ""), None) if sub in ("quantum", "quantum_physics") else None

    def filt_libretexts(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        doc_id = str(row.get("id") or "")
        if RE_LIBRETEXTS_KEEP.search(doc_id) or RE_LIBRETEXTS_KEEP.search(ms):
            sub = classify_subtopic(txt, ms) or "textbook_stem"
            return txt, sub, ms, doc_id, {"url": doc_id[:160]}
        sub = classify_subtopic(txt, ms)
        return (txt, sub, ms, doc_id, {"url": doc_id[:160]}) if sub else None

    def filt_wikimedia(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        sub = classify_subtopic(txt, ms)
        return (txt, sub, ms, str(row.get("id") or ""), {"wiki_src": str(row.get("source") or "")}) if sub else None

    def filt_openbooks(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        sub = classify_subtopic(txt, ms)
        return (txt, sub, ms, str(row.get("id") or ""), None) if sub else None

    def filt_stackv2(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        m = re.search(r"'(?:language|lang)':\s*'([^']+)'", ms, re.I)
        lang = m.group(1).lower() if m else ""
        if lang and lang not in ("python", "c++", "cpp", "c", "rust", "julia", "openqasm", "fortran", "cuda", "shell"):
            return None
        return txt, f"code_{lang or 'mixed'}", ms, str(row.get("id") or ""), {"lang": lang or "mixed"}

    def filt_finemath(row):
        return str(row.get("text") or ""), "replay_finemath", "", str(row.get("url") or ""), None

    def filt_smollm(row):
        return str(row.get("text") or ""), "replay_en_edu", "", str(row.get("id") or ""), None

    def filt_zh_stem(row):
        txt = str(row.get("text") or "")
        if len(RE_ZH_STEM.findall(txt[:4000])) >= 2:
            return txt, "replay_zh_stem", "", str(row.get("id") or ""), None
        return None

    jobs = [
        ("cp_libretexts_phys_math", "common-pile/libretexts_filtered__default", "pillar2_quantum_physics", filt_libretexts, 500.0, None, "cc-by-4.0"),
        ("cp_oercommons_phys_math", "common-pile/oercommons_filtered__default", "pillar2_quantum_physics", filt_openbooks, 200.0, None, "cc-by-4.0"),
        ("cp_pressbooks_phys_math", "common-pile/pressbooks_filtered__default", "pillar2_quantum_physics", filt_openbooks, 400.0, None, "cc-by-4.0"),
        ("cp_arxiv_quantum_phys", "common-pile/arxiv_papers_filtered__default", "pillar2_quantum_physics", filt_arxiv, 3000.0, None, "cc-by-4.0"),
        ("cp_pes2o_quantum_phys", "common-pile/peS2o_filtered__default", "pillar2_quantum_physics", filt_pes2o, 2500.0, None, "cc-by-4.0"),
        ("cp_doab_phys_math", "common-pile/doab_filtered__default", "pillar2_quantum_physics", filt_openbooks, 1500.0, None, "cc-by-4.0"),
        ("cp_wikimedia_phys_math", "common-pile/wikimedia_filtered__default", "pillar2_quantum_physics", filt_wikimedia, 1200.0, None, "cc-by-sa-4.0"),
        ("cp_stackexchange_phys_math", "common-pile/stackexchange_filtered__default", "pillar2_quantum_physics", filt_stackexchange, 1500.0, None, "cc-by-sa-4.0"),
        ("replay_stackv2_edu_code", "common-pile/stackv2_edu_filtered__default", "pillar1_general_replay", filt_stackv2, 900.0, 5, "permissive-code"),
        ("replay_finemath_4plus", "HuggingFaceTB/finemath__finemath-4plus", "pillar1_general_replay", filt_finemath, 500.0, 3, "odc-by"),
        ("replay_infiwebmath_4plus", "HuggingFaceTB/finemath__infiwebmath-4plus", "pillar1_general_replay", filt_finemath, 400.0, 2, "odc-by"),
        ("replay_fineweb_edu_en", "HuggingFaceTB/smollm-corpus__fineweb-edu-dedup", "pillar1_general_replay", filt_smollm, 600.0, 3, "odc-by"),
        ("replay_cosmopedia_en", "HuggingFaceTB/smollm-corpus__cosmopedia-v2", "pillar1_general_replay", filt_smollm, 400.0, 2, "apache-2.0"),
        ("replay_fineweb_edu_zh_stem", "opencsg/Fineweb-Edu-Chinese-V2.1__default", "pillar1_general_replay", filt_zh_stem, 450.0, 3, "apache-2.0"),
    ]

    summary = {}
    for name, mkey, pil, fn, max_mb, max_f, dlic in jobs:
        if only_set and name not in only_set:
            continue
        summary[name] = run_job(name, mkey, pil, urls_map, tmp_dir, out_dir, fn, max_mb, max_f, dlic)

    (out_dir / "parquet_collection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[PQ-ALL-DONE]", flush=True)


if __name__ == "__main__":
    main()
