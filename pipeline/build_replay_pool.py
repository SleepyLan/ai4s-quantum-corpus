"""Build Scheme-B General Replay Pool (0% General ZH; Python/Code + Math + English STEM + Concise SFT).

Streams high-quality, 100% open-licensed (ODC-BY / MIT / Apache-2.0 / BSD) public pretraining
and SFT datasets directly from HuggingFace (or `HF_ENDPOINT`, e.g., `https://hf-mirror.com`),
applies strict length, hygiene, permissive-license, and eval-anti-contamination filtering
against `<v2-root>/base/eval_isolated/`, and writes compressed shards under `<v2-root>/replay/`:

1. `replay/cpt/replay_code_python_cpp.jsonl.zst`      (~75M est tokens: `codeparrot/codeparrot-clean`, permissive licenses)
2. `replay/cpt/replay_math_symbolic.jsonl.zst`        (~60M est tokens: `HuggingFaceTB/finemath` `finemath-4plus`, ODC-BY)
3. `replay/cpt/replay_stem_edu_en.jsonl.zst`          (~45M est tokens: `HuggingFaceFW/fineweb-edu` 30M + `allenai/dolmino-mix-1124` `pes2o` 15M, ODC-BY)
4. `replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst` (~8,000 concise EN code/math/IFEval SFT pairs from `allenai/tulu-3-sft-mixture`, ODC-BY)

Plus:
- `replay/replay_pool_report.json` (exact Qwen3 token counts when `--tokenizer` passed, leak audit, source breakdown)
- `replay/checksums.sha256`

CLI:
    python3 -m pipeline.build_replay_pool \
        --v2-root ~/run/yhj/ai4s_corpus_v2 \
        --tokenizer ~/run/yhj/models/Qwen3-1.7B/tokenizer.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from .aug_verifier import SafeAtomicJsonlWriter, iter_jsonl_safe
from .common import (
    SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_text,
    build_record,
    estimate_tokens,
    sha256_file,
    utc_now_iso,
)

REPLAY_BUILDER_VERSION = "2.1.0"

PERMISSIVE_CODE_LICENSES: Set[str] = {
    "mit",
    "apache-2.0",
    "bsd-3-clause",
    "bsd-2-clause",
    "isc",
    "unlicense",
    "cc0-1.0",
    "zlib",
    "bsl-1.0",
    "0bsd",
}

_RE_WS = re.compile(r"\s+")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_EVAL_BLOCKLIST = re.compile(
    r"(?:from\s+qiskit|import\s+qiskit|OPENQASM\s+[23]\.0|\bqwalk\b|humaneval|mmlu[-_]?pro|livecodebench)",
    re.IGNORECASE,
)


def _norm_fp(text: str) -> str:
    """Normalized 16-char fingerprint for exact / near-exact anti-contamination & dedup."""
    norm = _RE_WS.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]


def _extract_anchor_spans(text: str) -> List[str]:
    """Extract normalized 80-char anchor windows from eval prompts for anti-contamination."""
    norm = _RE_WS.sub(" ", text.strip().lower())
    if len(norm) < 60:
        return []
    anchors = [norm[:80]]
    if len(norm) >= 180:
        mid = len(norm) // 2
        anchors.append(norm[mid - 40 : mid + 40])
    return anchors


class EvalAntiContamIndex:
    """Fast exact-hash + 80-char normalized anchor firewall built from `base/eval_isolated/`."""

    def __init__(self) -> None:
        self.exact_fps: Set[str] = set()
        self.anchor_spans: Set[str] = set()
        self.indexed_records: int = 0

    @classmethod
    def from_v2_root(cls, v2_root: Path) -> "EvalAntiContamIndex":
        idx = cls()
        eval_dir = v2_root / "base" / "eval_isolated"
        if not eval_dir.is_dir():
            return idx
        for fp in sorted(eval_dir.glob("*.jsonl*")):
            for _, rec in iter_jsonl_safe(fp):
                idx.indexed_records += 1
                txt = str(rec.get("text") or "")
                if not txt:
                    continue
                idx.exact_fps.add(_norm_fp(txt))
                for span in _extract_anchor_spans(txt):
                    idx.anchor_spans.add(span)
                st = rec.get("structured")
                if isinstance(st, dict):
                    for k in ("question", "prompt", "instruction", "problem"):
                        v = st.get(k)
                        if isinstance(v, str) and len(v) >= 60:
                            for span in _extract_anchor_spans(v):
                                idx.anchor_spans.add(span)
        return idx

    def is_contaminated(self, text: str) -> bool:
        if not text:
            return True
        if _norm_fp(text) in self.exact_fps:
            return True
        norm = _RE_WS.sub(" ", text.strip().lower())
        if len(norm) >= 80 and norm[:80] in self.anchor_spans:
            return True
        if len(norm) >= 180:
            mid = len(norm) // 2
            if norm[mid - 40 : mid + 40] in self.anchor_spans:
                return True
        return False


def _hf_resolve_url(repo_id: str, rel_path: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    return f"{endpoint}/datasets/{repo_id}/resolve/main/{rel_path.lstrip('/')}"


def _iter_remote_jsonl_gz(
    url: str,
    *,
    timeout: int = 30,
    max_lines: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """HTTP-stream a remote `.json.gz` / `.jsonl.gz` shard without downloading the entire file."""
    req = urllib.request.Request(url, headers={"User-Agent": "ai4s-replay-builder/2.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            wrapper = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
            count = 0
            for line in wrapper:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
                count += 1
                if max_lines is not None and count >= max_lines:
                    break


def _download_file(url: str, dest: Path, *, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ai4s-replay-builder/2.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    return dest


class _RangeHTTPFile(io.RawIOBase):
    """Minimal seekable read-only HTTP range file so `pyarrow.parquet.ParquetFile` reads ONLY needed row groups."""

    def __init__(self, url: str, *, timeout: int = 30, block_size: int = 2 * 1024 * 1024) -> None:
        self.url = url
        self.timeout = timeout
        self.block_size = block_size
        self._pos = 0
        self._buf = b""
        self._buf_start = 0
        # Probe exact size via tiny 1-byte Range GET (works even when HEAD is blocked!)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ai4s-replay-builder/2.1", "Range": "bytes=0-0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cr = resp.headers.get("Content-Range") or ""
            m = re.search(r"/(\d+)$", cr)
            if not m:
                raise OSError(f"Server does not support byte ranges (Content-Range={cr!r})")
            self._size = int(m.group(1))
            self._final_url = resp.geturl()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, min(self._size, offset))
        elif whence == io.SEEK_CUR:
            self._pos = max(0, min(self._size, self._pos + offset))
        elif whence == io.SEEK_END:
            self._pos = max(0, min(self._size, self._size + offset))
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            size = self._size - self._pos
        end = min(self._size, self._pos + size)
        if self._buf and self._buf_start <= self._pos and end <= self._buf_start + len(self._buf):
            rel = self._pos - self._buf_start
            out = self._buf[rel : rel + (end - self._pos)]
            self._pos = end
            return out
        fetch_end = min(self._size, max(end, self._pos + self.block_size))
        req = urllib.request.Request(
            self._final_url,
            headers={
                "User-Agent": "ai4s-replay-builder/2.1",
                "Range": f"bytes={self._pos}-{fetch_end - 1}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            chunk = resp.read()
        self._buf = chunk
        self._buf_start = self._pos
        take = min(len(chunk), end - self._pos)
        out = chunk[:take]
        self._pos += take
        return out


def _iter_remote_parquet_rows(
    url: str,
    columns: Sequence[str],
    *,
    tmp_dir: Path,
    prefer_range_stream: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Yield rows from a remote Parquet file via HTTP byte-range row groups (zero full-file download)."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    if prefer_range_stream:
        try:
            fh = _RangeHTTPFile(url)
            try:
                pf = pq.ParquetFile(fh)
                avail_cols = [c for c in columns if c in pf.schema_arrow.names]
                for rg_idx in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg_idx, columns=avail_cols)
                    for row in tbl.to_pylist():
                        yield row
                return
            finally:
                fh.close()
        except Exception:
            pass

    local_p = tmp_dir / (hashlib.sha256(url.encode("utf-8")).hexdigest()[:12] + ".parquet")
    try:
        _download_file(url, local_p)
        pf = pq.ParquetFile(local_p)
        avail_cols = [c for c in columns if c in pf.schema_arrow.names]
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=avail_cols)
            for row in tbl.to_pylist():
                yield row
    finally:
        if local_p.exists():
            try:
                local_p.unlink()
            except OSError:
                pass


def _load_qwen3_tokenizer(tokenizer_path: Optional[Path]) -> Optional[Any]:
    if tokenizer_path is None or not tokenizer_path.is_file():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        return Tokenizer.from_file(str(tokenizer_path))
    except Exception:
        return None


def _count_exact_tokens(tok: Optional[Any], text: str) -> Optional[int]:
    if tok is None:
        return None
    if len(text) <= 65536:
        return len(tok.encode(text, add_special_tokens=False).ids)
    total = 0
    for i in range(0, len(text), 65536):
        total += len(tok.encode(text[i : i + 65536], add_special_tokens=False).ids)
    return total


def _is_clean_english_text(text: str, *, min_chars: int = 200, max_chars: int = 32000) -> bool:
    n = len(text)
    if n < min_chars or n > max_chars:
        return False
    # Reject CJK-heavy text for Scheme B general English replay
    cjk_hits = len(_RE_CJK.findall(text[:4000]))
    if cjk_hits > 15:
        return False
    if _RE_EVAL_BLOCKLIST.search(text):
        return False
    return True


def _build_code_replay(
    out_path: Path,
    *,
    target_est_tokens: int,
    eval_idx: EvalAntiContamIndex,
    tokenizer: Optional[Any],
    code_urls: Sequence[str],
) -> Dict[str, Any]:
    """Stream clean permissive Python code from `codeparrot/codeparrot-clean`."""
    seen: Set[str] = set()
    kept = 0
    est_toks = 0
    exact_toks = 0
    skipped_lic = 0
    skipped_contam = 0
    skipped_quality = 0
    licenses: Counter[str] = Counter()

    with SafeAtomicJsonlWriter(out_path) as w:
        for shard_idx, url in enumerate(code_urls):
            if est_toks >= target_est_tokens:
                break
            for row_idx, row in enumerate(_iter_remote_jsonl_gz(url)):
                if est_toks >= target_est_tokens:
                    break
                lic_raw = str(row.get("license") or "").strip()
                if lic_raw.lower() not in PERMISSIVE_CODE_LICENSES:
                    skipped_lic += 1
                    continue
                content = str(row.get("content") or row.get("text") or "").strip()
                if not _is_clean_english_text(content, min_chars=240, max_chars=28000):
                    skipped_quality += 1
                    continue
                if bool(row.get("autogenerated")):
                    skipped_quality += 1
                    continue
                fp = _norm_fp(content)
                if fp in seen:
                    continue
                if eval_idx.is_contaminated(content):
                    skipped_contam += 1
                    continue
                seen.add(fp)

                repo_name = str(row.get("repo_name") or "unknown")
                file_path = str(row.get("path") or f"file_{row_idx}.py")
                header = f"# [replay: general_code_python | repo: {repo_name} | file: {file_path}]\n"
                full_text = header + content
                t_est = estimate_tokens(full_text, "code")
                if t_est < 60 or t_est > 7500:
                    skipped_quality += 1
                    continue

                rec = build_record(
                    source_id="replay_codeparrot_clean_python",
                    source_name="Scheme-B General Python Code Replay (codeparrot-clean)",
                    split_role="train_pretrain",
                    domain="general_replay",
                    subdomain="python_code",
                    modality="code",
                    language="python",
                    license_name=lic_raw,
                    stage_tag="replay_cpt_scheme_b",
                    text=full_text,
                    quality_signals={
                        "replay_bucket": "general_code_python_cpp",
                        "replay_scheme": "scheme_b_code_math_stem_en",
                        "line_count": len(full_text.splitlines()),
                    },
                    lineage={
                        "source_url": url,
                        "source_path": f"codeparrot/shard{shard_idx}/{repo_name}/{file_path}",
                        "commit": None,
                        "fetched_at": utc_now_iso(),
                        "is_llm_synthetic": False,
                    },
                )
                w.write(rec)
                kept += 1
                est_toks += t_est
                licenses[lic_raw] += 1
                ex = _count_exact_tokens(tokenizer, full_text)
                if ex is not None:
                    exact_toks += ex

    return {
        "name": "general_code_python_cpp",
        "path": out_path.name,
        "records": kept,
        "est_tokens": est_toks,
        "exact_qwen3_tokens": exact_toks if tokenizer is not None else None,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "skipped_non_permissive_license": skipped_lic,
        "skipped_contaminated": skipped_contam,
        "skipped_quality": skipped_quality,
        "licenses": dict(licenses.most_common(10)),
    }


def _build_math_replay(
    out_path: Path,
    *,
    target_est_tokens: int,
    eval_idx: EvalAntiContamIndex,
    tokenizer: Optional[Any],
    math_urls: Sequence[str],
    tmp_dir: Path,
) -> Dict[str, Any]:
    """Stream `HuggingFaceTB/finemath` (`finemath-4plus`, ODC-BY)."""
    seen: Set[str] = set()
    kept = 0
    est_toks = 0
    exact_toks = 0
    skipped_contam = 0
    skipped_quality = 0

    with SafeAtomicJsonlWriter(out_path) as w:
        for shard_idx, url in enumerate(math_urls):
            if est_toks >= target_est_tokens:
                break
            for row_idx, row in enumerate(
                _iter_remote_parquet_rows(url, ["text", "url", "score", "int_score"], tmp_dir=tmp_dir, prefer_range_stream=True)
            ):
                if est_toks >= target_est_tokens:
                    break
                text = str(row.get("text") or "").strip()
                if not _is_clean_english_text(text, min_chars=240, max_chars=28000):
                    skipped_quality += 1
                    continue
                fp = _norm_fp(text)
                if fp in seen:
                    continue
                if eval_idx.is_contaminated(text):
                    skipped_contam += 1
                    continue
                seen.add(fp)
                t_est = estimate_tokens(text, "doc_markdown")
                if t_est < 60 or t_est > 7500:
                    skipped_quality += 1
                    continue

                rec = build_record(
                    source_id="replay_finemath_4plus",
                    source_name="Scheme-B General Math Replay (HuggingFaceTB/finemath-4plus)",
                    split_role="train_pretrain",
                    domain="general_replay",
                    subdomain="mathematics",
                    modality="doc_markdown",
                    language="en",
                    license_name="ODC-BY-1.0",
                    stage_tag="replay_cpt_scheme_b",
                    text=text,
                    quality_signals={
                        "replay_bucket": "general_math_symbolic",
                        "replay_scheme": "scheme_b_code_math_stem_en",
                        "edu_score": row.get("score"),
                        "line_count": len(text.splitlines()),
                    },
                    lineage={
                        "source_url": str(row.get("url") or url),
                        "source_path": f"finemath-4plus/shard{shard_idx}/row_{row_idx}.md",
                        "commit": None,
                        "fetched_at": utc_now_iso(),
                        "is_llm_synthetic": False,
                    },
                )
                w.write(rec)
                kept += 1
                est_toks += t_est
                ex = _count_exact_tokens(tokenizer, text)
                if ex is not None:
                    exact_toks += ex

    return {
        "name": "general_math_symbolic",
        "path": out_path.name,
        "records": kept,
        "est_tokens": est_toks,
        "exact_qwen3_tokens": exact_toks if tokenizer is not None else None,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "skipped_contaminated": skipped_contam,
        "skipped_quality": skipped_quality,
    }


def _build_stem_edu_replay(
    out_path: Path,
    *,
    target_fineweb_tokens: int,
    target_pes2o_tokens: int,
    eval_idx: EvalAntiContamIndex,
    tokenizer: Optional[Any],
    fineweb_url: str,
    pes2o_url: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    """Blend `HuggingFaceFW/fineweb-edu` (range-streamed) + `allenai/dolmino-mix-1124/pes2o` (.json.gz stream)."""
    seen: Set[str] = set()
    kept = 0
    est_toks = 0
    exact_toks = 0
    skipped_contam = 0
    skipped_quality = 0
    by_sub: Counter[str] = Counter()
    by_sub_toks: Counter[str] = Counter()

    with SafeAtomicJsonlWriter(out_path) as w:
        # Part A: peS2o STEM papers (instant HTTP .json.gz stream!)
        pes2o_toks = 0
        for row_idx, row in enumerate(_iter_remote_jsonl_gz(pes2o_url)):
            if pes2o_toks >= target_pes2o_tokens:
                break
            text = str(row.get("text") or "").strip()
            if not _is_clean_english_text(text, min_chars=300, max_chars=28000):
                skipped_quality += 1
                continue
            fp = _norm_fp(text)
            if fp in seen:
                continue
            if eval_idx.is_contaminated(text):
                skipped_contam += 1
                continue
            seen.add(fp)
            t_est = estimate_tokens(text, "doc_markdown")
            if t_est < 80 or t_est > 7500:
                skipped_quality += 1
                continue
            rec = build_record(
                source_id="replay_dolmino_pes2o",
                source_name="Scheme-B STEM Papers Replay (allenai/dolmino-mix-1124 pes2o)",
                split_role="train_pretrain",
                domain="general_replay",
                subdomain="stem_papers",
                modality="doc_markdown",
                language="en",
                license_name="ODC-BY-1.0",
                stage_tag="replay_cpt_scheme_b",
                text=text,
                quality_signals={
                    "replay_bucket": "general_stem_edu_en",
                    "replay_scheme": "scheme_b_code_math_stem_en",
                    "line_count": len(text.splitlines()),
                },
                lineage={
                    "source_url": pes2o_url,
                    "source_path": f"dolmino/pes2o/row_{row_idx}.md",
                    "commit": None,
                    "fetched_at": utc_now_iso(),
                    "is_llm_synthetic": False,
                },
            )
            w.write(rec)
            kept += 1
            pes2o_toks += t_est
            est_toks += t_est
            by_sub["dolmino_pes2o"] += 1
            by_sub_toks["dolmino_pes2o"] += t_est
            ex = _count_exact_tokens(tokenizer, text)
            if ex is not None:
                exact_toks += ex

        # Part B: FineWeb-Edu educational English web (HTTP range row-group streaming!)
        fw_toks = 0
        for row_idx, row in enumerate(
            _iter_remote_parquet_rows(
                fineweb_url,
                ["text", "url", "score", "int_score"],
                tmp_dir=tmp_dir,
                prefer_range_stream=True,
            )
        ):
            if fw_toks >= target_fineweb_tokens:
                break
            score = row.get("score")
            if score is not None and float(score) < 3.2:
                skipped_quality += 1
                continue
            text = str(row.get("text") or "").strip()
            if not _is_clean_english_text(text, min_chars=240, max_chars=28000):
                skipped_quality += 1
                continue
            fp = _norm_fp(text)
            if fp in seen:
                continue
            if eval_idx.is_contaminated(text):
                skipped_contam += 1
                continue
            seen.add(fp)
            t_est = estimate_tokens(text, "doc_markdown")
            if t_est < 60 or t_est > 7500:
                skipped_quality += 1
                continue
            rec = build_record(
                source_id="replay_fineweb_edu",
                source_name="Scheme-B Educational Web Replay (HuggingFaceFW/fineweb-edu)",
                split_role="train_pretrain",
                domain="general_replay",
                subdomain="stem_edu_web",
                modality="doc_markdown",
                language="en",
                license_name="ODC-BY-1.0",
                stage_tag="replay_cpt_scheme_b",
                text=text,
                quality_signals={
                    "replay_bucket": "general_stem_edu_en",
                    "replay_scheme": "scheme_b_code_math_stem_en",
                    "edu_score": score,
                    "line_count": len(text.splitlines()),
                },
                lineage={
                    "source_url": str(row.get("url") or fineweb_url),
                    "source_path": f"fineweb-edu/row_{row_idx}.md",
                    "commit": None,
                    "fetched_at": utc_now_iso(),
                    "is_llm_synthetic": False,
                },
            )
            w.write(rec)
            kept += 1
            fw_toks += t_est
            est_toks += t_est
            by_sub["fineweb_edu"] += 1
            by_sub_toks["fineweb_edu"] += t_est
            ex = _count_exact_tokens(tokenizer, text)
            if ex is not None:
                exact_toks += ex

    return {
        "name": "general_stem_edu_en",
        "path": out_path.name,
        "records": kept,
        "est_tokens": est_toks,
        "exact_qwen3_tokens": exact_toks if tokenizer is not None else None,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "by_subsource_records": dict(by_sub),
        "by_subsource_est_tokens": dict(by_sub_toks),
        "skipped_contaminated": skipped_contam,
        "skipped_quality": skipped_quality,
    }


def _classify_tulu_bucket(source_name: str, user_txt: str = "", asst_txt: str = "") -> str:
    low = source_name.lower()
    if any(k in low for k in ("wildguard", "wildjailbreak", "coconot", "xstest", "aya", "hard_coded", "safety")):
        return "skip"
    if any(k in low for k in ("ifeval", "precise_if", "ifdata", "if_")):
        return "ifeval_guard"
    if any(k in low for k in ("code", "evol_code", "python", "starcoder", "magicoder")):
        return "code"
    if any(k in low for k in ("math", "numina", "gsm", "orca_math", "metamath", "grade_school", "sciriff")):
        return "math_reasoning"
    return "general_en"


def _iter_tulu_needed_rows(
    tulu_urls: Sequence[str],
    source_wanted_fn: Any,
    has_work_fn: Any,
    *,
    tmp_dir: Path,
) -> Iterator[Dict[str, Any]]:
    """Zero-network-skip Parquet row-group scanner using Parquet footer min/max statistics on `source`."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    for url in tulu_urls:
        if not has_work_fn():
            return
        try:
            fh = _RangeHTTPFile(url, block_size=512 * 1024)
            try:
                pf = pq.ParquetFile(fh)
                src_col_idx: Optional[int] = None
                if pf.num_row_groups > 0:
                    rg0 = pf.metadata.row_group(0)
                    for c in range(rg0.num_columns):
                        if rg0.column(c).path_in_schema == "source":
                            src_col_idx = c
                            break
                cols = [c for c in ("id", "messages", "source") if c in pf.schema_arrow.names]
                for rg_idx in range(pf.num_row_groups):
                    if not has_work_fn():
                        return
                    if src_col_idx is not None:
                        st = pf.metadata.row_group(rg_idx).column(src_col_idx).statistics
                        if st is not None and st.has_min_max:
                            s_min = str(st.min)
                            s_max = str(st.max)
                            if s_min == s_max and not source_wanted_fn(s_min):
                                continue
                            if not source_wanted_fn(s_min) and not source_wanted_fn(s_max):
                                # Only 1 boundary RG per source transition could hold another source; skip if min/max same bucket
                                if _classify_tulu_bucket(s_min) == _classify_tulu_bucket(s_max):
                                    continue
                    tbl = pf.read_row_group(rg_idx, columns=cols)
                    for row in tbl.to_pylist():
                        yield row
            finally:
                fh.close()
        except Exception:
            for row in _iter_remote_parquet_rows(url, ["id", "messages", "source"], tmp_dir=tmp_dir, prefer_range_stream=False):
                if not has_work_fn():
                    return
                yield row


def _build_sft_replay(
    out_path: Path,
    *,
    target_records: int,
    eval_idx: EvalAntiContamIndex,
    tokenizer: Optional[Any],
    tulu_urls: Sequence[str],
    tmp_dir: Path,
) -> Dict[str, Any]:
    """Build concise English SFT replay pool (code + math/science + IFEval guard + general EN) from `tulu-3-sft-mixture`."""
    # Target stratified quotas (sum = target_records): 40% code, 30% math_reasoning, 20% ifeval_guard, 10% general_en
    quotas = {
        "code": int(round(target_records * 0.40)),
        "math_reasoning": int(round(target_records * 0.30)),
        "ifeval_guard": int(round(target_records * 0.20)),
        "general_en": target_records - int(round(target_records * 0.40)) - int(round(target_records * 0.30)) - int(round(target_records * 0.20)),
    }
    # Per-source cap guarantees rich multi-source diversity (e.g. evol_code + personahub_code; numina + sciriff + personahub_math)
    per_source_cap = {
        "code": max(1, (quotas["code"] + 1) // 2),
        "math_reasoning": max(1, (quotas["math_reasoning"] + 2) // 3),
        "ifeval_guard": quotas["ifeval_guard"],  # single dedicated Precise-IF source in Tulu-3
        "general_en": max(1, (quotas["general_en"] + 1) // 2),
    }
    counts: Counter[str] = Counter()
    seen: Set[str] = set()
    kept = 0
    est_toks = 0
    exact_toks = 0
    skipped_contam = 0
    skipped_quality = 0
    by_tulu_src: Counter[str] = Counter()

    def _has_work() -> bool:
        return any(counts[k] < q for k, q in quotas.items())

    def _source_wanted(src_name: str) -> bool:
        bkt = _classify_tulu_bucket(src_name)
        if bkt == "skip" or counts[bkt] >= quotas[bkt]:
            return False
        if by_tulu_src[src_name] >= per_source_cap[bkt]:
            return False
        return True

    with SafeAtomicJsonlWriter(out_path) as w:
        for row_idx, row in enumerate(_iter_tulu_needed_rows(tulu_urls, _source_wanted, _has_work, tmp_dir=tmp_dir)):
            if not _has_work():
                break
            src = str(row.get("source") or "tulu3")
            if not _source_wanted(src):
                continue
            bkt = _classify_tulu_bucket(src)
            msgs = row.get("messages")
            if not isinstance(msgs, list) or len(msgs) != 2:
                continue
            r0 = str(msgs[0].get("role") or "").lower()
            r1 = str(msgs[1].get("role") or "").lower()
            if r0 != "user" or r1 != "assistant":
                continue
            u_txt = str(msgs[0].get("content") or "").strip()
            a_txt = str(msgs[1].get("content") or "").strip()
            combined = f"{u_txt}\n{a_txt}"
            if not _is_clean_english_text(combined, min_chars=80, max_chars=7000):
                skipped_quality += 1
                continue
            t_est = estimate_tokens(combined, "qa_benchmark")
            if t_est < 30 or t_est > 1500:
                skipped_quality += 1
                continue
            fp = _norm_fp(u_txt)
            if fp in seen:
                continue
            if eval_idx.is_contaminated(u_txt) or eval_idx.is_contaminated(a_txt):
                skipped_contam += 1
                continue
            seen.add(fp)

            sft_row = {
                "id": f"replay_sft_{row.get('id') or row_idx}",
                "source_track": "replay_tulu3_sft_en",
                "source_id": src,
                "replay_bucket": bkt,
                "license": "ODC-BY-1.0",
                "language": "en",
                "messages": [
                    {"role": "user", "content": u_txt},
                    {"role": "assistant", "content": a_txt},
                ],
                "prompt": u_txt,
                "completion": a_txt,
                "est_tokens": t_est,
            }
            w.write(sft_row)
            counts[bkt] += 1
            by_tulu_src[src] += 1
            kept += 1
            est_toks += t_est
            ex = _count_exact_tokens(tokenizer, combined)
            if ex is not None:
                exact_toks += ex

    return {
        "name": "replay_sft_code_math_ifeval_en",
        "path": out_path.name,
        "records": kept,
        "est_tokens": est_toks,
        "exact_qwen3_tokens": exact_toks if tokenizer is not None else None,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "by_bucket": dict(counts),
        "top_tulu_sources": dict(by_tulu_src.most_common(15)),
        "skipped_contaminated": skipped_contam,
        "skipped_quality": skipped_quality,
    }


def build_scheme_b_replay_pool(
    v2_root: Path,
    *,
    tokenizer_path: Optional[Path] = None,
    code_target_tokens: int = 75_000_000,
    math_target_tokens: int = 60_000_000,
    fineweb_target_tokens: int = 30_000_000,
    pes2o_target_tokens: int = 15_000_000,
    sft_target_records: int = 8_000,
) -> Dict[str, Any]:
    """Build complete Scheme-B general replay pool under `<v2-root>/replay/`."""
    v2_root = Path(v2_root)
    replay_root = v2_root / "replay"
    cpt_dir = replay_root / "cpt"
    sft_dir = replay_root / "sft"
    tmp_dir = replay_root / "_tmp"
    cpt_dir.mkdir(parents=True, exist_ok=True)
    sft_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    eval_idx = EvalAntiContamIndex.from_v2_root(v2_root)
    tok = _load_qwen3_tokenizer(tokenizer_path)

    code_urls = [
        _hf_resolve_url("codeparrot/codeparrot-clean", f"file-{i:012d}.json.gz")
        for i in range(1, 5)
    ]
    math_urls = [
        _hf_resolve_url("HuggingFaceTB/finemath", f"finemath-4plus/train-{i:05d}-of-00064.parquet")
        for i in range(0, 3)
    ]
    fineweb_url = _hf_resolve_url("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet")
    pes2o_url = _hf_resolve_url("allenai/dolmino-mix-1124", "data/pes2o/pes2o-0000.json.gz")
    tulu_urls = [
        _hf_resolve_url("allenai/tulu-3-sft-mixture", f"data/train-{i:05d}-of-00006.parquet")
        for i in (3, 4, 5, 2, 0)
    ]

    try:
        print(f"[replay] 1/4 Building Python code replay -> {code_target_tokens:,} est tokens...", flush=True)
        code_stats = _build_code_replay(
            cpt_dir / "replay_code_python_cpp.jsonl.zst",
            target_est_tokens=code_target_tokens,
            eval_idx=eval_idx,
            tokenizer=tok,
            code_urls=code_urls,
        )
        print(f"[replay] 1/4 DONE: {code_stats['records']:,} recs, {code_stats['est_tokens']:,} est tok, {code_stats['bytes']/1e6:.1f} MB", flush=True)
        print(f"[replay] 2/4 Building Math replay (finemath-4plus) -> {math_target_tokens:,} est tokens...", flush=True)
        math_stats = _build_math_replay(
            cpt_dir / "replay_math_symbolic.jsonl.zst",
            target_est_tokens=math_target_tokens,
            eval_idx=eval_idx,
            tokenizer=tok,
            math_urls=math_urls,
            tmp_dir=tmp_dir,
        )
        print(f"[replay] 2/4 DONE: {math_stats['records']:,} recs, {math_stats['est_tokens']:,} est tok, {math_stats['bytes']/1e6:.1f} MB", flush=True)
        print(f"[replay] 3/4 Building STEM/Edu EN replay (pes2o {pes2o_target_tokens:,} + fineweb-edu {fineweb_target_tokens:,})...", flush=True)
        stem_stats = _build_stem_edu_replay(
            cpt_dir / "replay_stem_edu_en.jsonl.zst",
            target_fineweb_tokens=fineweb_target_tokens,
            target_pes2o_tokens=pes2o_target_tokens,
            eval_idx=eval_idx,
            tokenizer=tok,
            fineweb_url=fineweb_url,
            pes2o_url=pes2o_url,
            tmp_dir=tmp_dir,
        )
        print(f"[replay] 3/4 DONE: {stem_stats['records']:,} recs, {stem_stats['est_tokens']:,} est tok, {stem_stats['bytes']/1e6:.1f} MB", flush=True)
        print(f"[replay] 4/4 Building SFT EN replay (tulu-3 shards 0..5) -> {sft_target_records:,} pairs...", flush=True)
        sft_stats = _build_sft_replay(
            sft_dir / "replay_sft_code_math_ifeval_en.jsonl.zst",
            target_records=sft_target_records,
            eval_idx=eval_idx,
            tokenizer=tok,
            tulu_urls=tulu_urls,
            tmp_dir=tmp_dir,
        )
        print(f"[replay] 4/4 DONE: {sft_stats['records']:,} recs, {sft_stats['est_tokens']:,} est tok, {sft_stats['bytes']/1e6:.1f} MB", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_shards = [
        ("cpt/replay_code_python_cpp.jsonl.zst", code_stats["sha256"]),
        ("cpt/replay_math_symbolic.jsonl.zst", math_stats["sha256"]),
        ("cpt/replay_stem_edu_en.jsonl.zst", stem_stats["sha256"]),
        ("sft/replay_sft_code_math_ifeval_en.jsonl.zst", sft_stats["sha256"]),
    ]
    atomic_write_text(
        replay_root / "checksums.sha256",
        "\n".join(f"{digest}  {relp}" for relp, digest in all_shards) + "\n",
    )

    cpt_shards = [code_stats, math_stats, stem_stats]
    report: Dict[str, Any] = {
        "report_type": "ai4s_v2_replay_pool_scheme_b",
        "builder_version": REPLAY_BUILDER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "replay_scheme": "scheme_b_code_math_stem_en",
        "chinese_general_replay_ratio": 0.0,
        "eval_anti_contam_indexed_records": eval_idx.indexed_records,
        "exact_qwen3_tokenizer_used": tok is not None,
        "cpt_totals": {
            "records": sum(x["records"] for x in cpt_shards),
            "est_tokens": sum(x["est_tokens"] for x in cpt_shards),
            "exact_qwen3_tokens": sum(x["exact_qwen3_tokens"] or 0 for x in cpt_shards) if tok is not None else None,
            "bytes": sum(x["bytes"] for x in cpt_shards),
            "contaminated_blocked": sum(x["skipped_contaminated"] for x in cpt_shards),
        },
        "cpt_shards": {
            "replay_code_python_cpp": code_stats,
            "replay_math_symbolic": math_stats,
            "replay_stem_edu_en": stem_stats,
        },
        "sft_replay": sft_stats,
    }
    atomic_write_json(replay_root / "replay_pool_report.json", report)
    return report


def _iter_zst_lines_any_env(path: Path) -> Iterator[Dict[str, Any]]:
    """Read `.jsonl.zst` using `iter_jsonl_safe` if zstandard is available, else fall back to `zstd -dc`."""
    try:
        import zstandard  # type: ignore[import-not-found]  # noqa: F401

        for _, rec in iter_jsonl_safe(path):
            yield rec
        return
    except Exception:
        pass
    proc = subprocess.Popen(
        ["zstd", "-dc", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        for raw in io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace"):
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
    finally:
        proc.stdout.close()
        proc.wait()
        if proc.returncode != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"zstd -dc failed for {path} (rc={proc.returncode}): {err}")


def _exact_tokenize_shard_fast(path: Path, tok: Any, *, batch_size: int = 256) -> Tuple[int, int]:
    """Return `(records, exact_qwen3_tokens)` for a materialized replay shard using Rust `encode_batch`."""
    recs = 0
    total_toks = 0
    buf: List[str] = []

    def _flush() -> None:
        nonlocal total_toks
        if not buf:
            return
        for enc in tok.encode_batch(buf, add_special_tokens=False):
            total_toks += len(enc.ids)
        buf.clear()

    for rec in _iter_zst_lines_any_env(path):
        recs += 1
        txt = rec.get("text")
        if txt is None:
            u = str(rec.get("prompt") or "")
            a = str(rec.get("completion") or "")
            txt = f"{u}\n{a}"
        else:
            txt = str(txt)
        if len(txt) <= 65536:
            buf.append(txt)
        else:
            for i in range(0, len(txt), 65536):
                buf.append(txt[i : i + 65536])
        if len(buf) >= batch_size:
            _flush()
    _flush()
    return recs, total_toks


def tokenize_existing_replay_pool(v2_root: Path, tokenizer_path: Path) -> Dict[str, Any]:
    """Compute exact Qwen3 token counts on existing `<v2-root>/replay/` shards and update `replay_pool_report.json`."""
    v2_root = Path(v2_root)
    replay_root = v2_root / "replay"
    rep_path = replay_root / "replay_pool_report.json"
    if not rep_path.is_file():
        raise FileNotFoundError(f"Missing replay report: {rep_path}")
    tok = _load_qwen3_tokenizer(tokenizer_path)
    if tok is None:
        raise RuntimeError(f"Failed to load Qwen3 tokenizer from {tokenizer_path} (check `tokenizers` package)")

    report = json.loads(rep_path.read_text(encoding="utf-8"))
    cpt_exact_total = 0
    for key, item in (report.get("cpt_shards") or {}).items():
        shard_p = replay_root / "cpt" / item["path"]
        recs, exact_t = _exact_tokenize_shard_fast(shard_p, tok)
        if recs != item["records"]:
            raise RuntimeError(f"Record count mismatch on {shard_p}: {recs} vs {item['records']}")
        item["exact_qwen3_tokens"] = exact_t
        item["exact_to_est_ratio"] = round(exact_t / max(1, int(item["est_tokens"])), 4)
        cpt_exact_total += exact_t
        print(f"[replay-tok] {key}: {recs:,} recs, {exact_t:,} exact Qwen3 tok (ratio={item['exact_to_est_ratio']})", flush=True)

    sft_item = report.get("sft_replay")
    if isinstance(sft_item, dict) and sft_item.get("path"):
        sft_p = replay_root / "sft" / sft_item["path"]
        recs, exact_t = _exact_tokenize_shard_fast(sft_p, tok)
        if recs != sft_item["records"]:
            raise RuntimeError(f"Record count mismatch on {sft_p}: {recs} vs {sft_item['records']}")
        sft_item["exact_qwen3_tokens"] = exact_t
        sft_item["exact_to_est_ratio"] = round(exact_t / max(1, int(sft_item["est_tokens"])), 4)
        print(f"[replay-tok] sft_replay: {recs:,} recs, {exact_t:,} exact Qwen3 tok (ratio={sft_item['exact_to_est_ratio']})", flush=True)

    report["exact_qwen3_tokenizer_used"] = True
    report["exact_qwen3_tokenizer_path"] = str(tokenizer_path)
    report["exact_qwen3_calibrated_at"] = utc_now_iso()
    report["cpt_totals"]["exact_qwen3_tokens"] = cpt_exact_total
    atomic_write_json(rep_path, report)
    return report


def rebuild_sft_replay_only(
    v2_root: Path,
    *,
    tokenizer_path: Optional[Path] = None,
    sft_target_records: int = 8_000,
) -> Dict[str, Any]:
    """Rebuild ONLY `replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst` across all 6 Tulu-3 shards, preserving CPT shards."""
    v2_root = Path(v2_root)
    replay_root = v2_root / "replay"
    sft_dir = replay_root / "sft"
    tmp_dir = replay_root / "_tmp"
    rep_path = replay_root / "replay_pool_report.json"
    if not rep_path.is_file():
        raise FileNotFoundError(f"Missing existing replay report: {rep_path}")
    sft_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    report = json.loads(rep_path.read_text(encoding="utf-8"))
    eval_idx = EvalAntiContamIndex.from_v2_root(v2_root)
    tok = _load_qwen3_tokenizer(tokenizer_path)
    tulu_urls = [
        _hf_resolve_url("allenai/tulu-3-sft-mixture", f"data/train-{i:05d}-of-00006.parquet")
        for i in (3, 4, 5, 2, 0)
    ]
    try:
        print(f"[replay] Rebuilding SFT EN replay (tulu-3 shards 0..5) -> {sft_target_records:,} pairs...", flush=True)
        sft_stats = _build_sft_replay(
            sft_dir / "replay_sft_code_math_ifeval_en.jsonl.zst",
            target_records=sft_target_records,
            eval_idx=eval_idx,
            tokenizer=tok,
            tulu_urls=tulu_urls,
            tmp_dir=tmp_dir,
        )
        print(
            f"[replay] SFT DONE: {sft_stats['records']:,} recs, {sft_stats['est_tokens']:,} est tok, "
            f"{sft_stats['bytes']/1e6:.2f} MB, buckets={sft_stats['by_bucket']}",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    report["sft_replay"] = sft_stats
    report["generated_at"] = utc_now_iso()
    cpt = report.get("cpt_shards") or {}
    all_shards = [
        ("cpt/replay_code_python_cpp.jsonl.zst", cpt["replay_code_python_cpp"]["sha256"]),
        ("cpt/replay_math_symbolic.jsonl.zst", cpt["replay_math_symbolic"]["sha256"]),
        ("cpt/replay_stem_edu_en.jsonl.zst", cpt["replay_stem_edu_en"]["sha256"]),
        ("sft/replay_sft_code_math_ifeval_en.jsonl.zst", sft_stats["sha256"]),
    ]
    atomic_write_text(
        replay_root / "checksums.sha256",
        "\n".join(f"{digest}  {relp}" for relp, digest in all_shards) + "\n",
    )
    atomic_write_json(rep_path, report)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Scheme-B general replay pool under `<v2-root>/replay/`.")
    p.add_argument("--v2-root", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional Qwen3 tokenizer.json for exact token counts.")
    p.add_argument("--tokenize-existing", action="store_true", help="Only run exact Qwen3 tokenization on existing replay shards and update replay_pool_report.json.")
    p.add_argument("--sft-only", action="store_true", help="Only rebuild SFT replay shard across all 6 Tulu-3 shards while preserving existing CPT shards.")
    p.add_argument("--code-tokens", type=int, default=75_000_000)
    p.add_argument("--math-tokens", type=int, default=60_000_000)
    p.add_argument("--fineweb-tokens", type=int, default=30_000_000)
    p.add_argument("--pes2o-tokens", type=int, default=15_000_000)
    p.add_argument("--sft-records", type=int, default=8_000)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.tokenize_existing:
        if args.tokenizer is None:
            raise SystemExit("--tokenize-existing requires --tokenizer <path/to/tokenizer.json>")
        report = tokenize_existing_replay_pool(args.v2_root, args.tokenizer)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    if args.sft_only:
        report = rebuild_sft_replay_only(
            args.v2_root,
            tokenizer_path=args.tokenizer,
            sft_target_records=args.sft_records,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    report = build_scheme_b_replay_pool(
        args.v2_root,
        tokenizer_path=args.tokenizer,
        code_target_tokens=args.code_tokens,
        math_target_tokens=args.math_tokens,
        fineweb_target_tokens=args.fineweb_tokens,
        pes2o_target_tokens=args.pes2o_tokens,
        sft_target_records=args.sft_records,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
