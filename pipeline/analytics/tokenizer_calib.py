"""Optional real BPE tokenizer exact counter & multi-tokenizer stratified calibrator.

Supports:
1. In-process Rust HuggingFace ``tokenizers`` (when installed in the active Python).
2. Zero-install subprocess worker via ``--tokenizer-python /path/to/python`` (e.g.
   ``~/run/yhj/envs/qco/bin/python`` on HPC nodes), streaming batches over a
   compact binary length-prefixed stdin/stdout pipe at ~15-30 Mchar/s without
   writing anything to ``~`` or modifying any conda environment.
3. Custom callable backend (for fast deterministic unit testing without external deps).
4. Graceful degradation when ``tokenizers`` or tokenizer files are unavailable.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from tokenizers import Tokenizer as _HFTokenizer  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _HFTokenizer = None

HAS_TOKENIZERS_PY = _HFTokenizer is not None

_WORKER_SCRIPT = r"""
import os, struct, sys

TRIGGER_CHARS = 131072
CHUNK_CHARS = 65536
MAX_MICRO_CHARS = 524288
MAX_MICRO_ITEMS = 256

def _read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

def _split_long_text_safe(text):
    n = len(text)
    if n <= TRIGGER_CHARS:
        return [text]
    parts = []
    start = 0
    while start < n:
        if n - start <= TRIGGER_CHARS:
            parts.append(text[start:])
            break
        target = start + CHUNK_CHARS
        cut = -1
        # Search forward for safe newline followed by non-whitespace char
        pos = target
        limit = min(n - 1, target + CHUNK_CHARS)
        while pos < limit:
            nl = text.find("\n", pos, limit)
            if nl == -1:
                break
            if nl + 1 < n and not text[nl + 1].isspace():
                cut = nl + 1
                break
            pos = nl + 1
        # Fallback: search backward within current window
        if cut == -1:
            min_pos = start + (CHUNK_CHARS // 4)
            hi = target
            while hi > min_pos:
                nl = text.rfind("\n", min_pos, hi)
                if nl == -1:
                    break
                if nl + 1 < n and not text[nl + 1].isspace():
                    cut = nl + 1
                    break
                hi = nl
        if cut == -1:
            parts.append(text[start:])
            break
        parts.append(text[start:cut])
        start = cut
    return parts

def _count_batch_bounded(tok, texts):
    encode_fn = getattr(tok, "encode_batch_fast", tok.encode_batch)
    doc_counts = [0] * len(texts)
    micro_texts = []
    micro_doc_ids = []
    micro_chars = 0

    def _flush_micro():
        nonlocal micro_chars
        if not micro_texts:
            return
        encs = encode_fn(micro_texts, add_special_tokens=False)
        for doc_i, enc in zip(micro_doc_ids, encs):
            doc_counts[doc_i] += len(enc.ids)
        del encs
        micro_texts.clear()
        micro_doc_ids.clear()
        micro_chars = 0

    for doc_i, txt in enumerate(texts):
        if not txt:
            continue
        for chunk in _split_long_text_safe(txt):
            clen = len(chunk)
            if micro_texts and (len(micro_texts) >= MAX_MICRO_ITEMS or micro_chars + clen > MAX_MICRO_CHARS):
                _flush_micro()
            micro_texts.append(chunk)
            micro_doc_ids.append(doc_i)
            micro_chars += clen
            if len(micro_texts) >= MAX_MICRO_ITEMS or micro_chars >= MAX_MICRO_CHARS:
                _flush_micro()
    _flush_micro()
    return doc_counts

def main():
    tok_path = sys.argv[1]
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        tok.no_truncation()
        tok.no_padding()
    except Exception as exc:
        sys.stdout.buffer.write(("ERR:" + str(exc).replace("\n", " ") + "\n").encode("utf-8", errors="replace"))
        sys.stdout.buffer.flush()
        return 1

    sys.stdout.buffer.write(b"OK\n")
    sys.stdout.buffer.flush()

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        hdr = _read_exact(stdin, 4)
        if not hdr or len(hdr) < 4:
            break
        batch_n = struct.unpack("<I", hdr)[0]
        if batch_n == 0:
            break
        texts = []
        for _ in range(batch_n):
            lhdr = _read_exact(stdin, 4)
            if not lhdr or len(lhdr) < 4:
                return 0
            tlen = struct.unpack("<I", lhdr)[0]
            raw = _read_exact(stdin, tlen) if tlen > 0 else b""
            texts.append(raw.decode("utf-8", errors="replace"))
        counts = _count_batch_bounded(tok, texts)
        stdout.write(struct.pack("<I", len(counts)))
        if counts:
            stdout.write(struct.pack(f"<{len(counts)}I", *counts))
        stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


def split_long_text_safe(
    text: str,
    *,
    trigger_chars: int = 131_072,
    chunk_chars: int = 65_536,
) -> List[str]:
    """Split texts larger than ``trigger_chars`` at safe ``\\n`` boundaries before non-whitespace chars.

    Preserves exact BPE token counts (diff == 0 across Qwen3, Qwen2.5, Llama-3.1) because
    byte-level BPE pre-tokenizers never merge across a newline followed by a non-whitespace char.
    Falls back to returning the intact tail if no safe newline exists.
    """
    n = len(text)
    if n <= trigger_chars:
        return [text]
    parts: List[str] = []
    start = 0
    while start < n:
        if n - start <= trigger_chars:
            parts.append(text[start:])
            break
        target = start + chunk_chars
        cut = -1
        pos = target
        limit = min(n - 1, target + chunk_chars)
        while pos < limit:
            nl = text.find("\n", pos, limit)
            if nl == -1:
                break
            if nl + 1 < n and not text[nl + 1].isspace():
                cut = nl + 1
                break
            pos = nl + 1
        if cut == -1:
            min_pos = start + (chunk_chars // 4)
            hi = target
            while hi > min_pos:
                nl = text.rfind("\n", min_pos, hi)
                if nl == -1:
                    break
                if nl + 1 < n and not text[nl + 1].isspace():
                    cut = nl + 1
                    break
                hi = nl
        if cut == -1:
            parts.append(text[start:])
            break
        parts.append(text[start:cut])
        start = cut
    return parts


def parse_tokenizer_spec(spec: str) -> Tuple[str, Path]:
    """Parse ``name=/path/to/tokenizer.json`` CLI argument."""
    if "=" not in spec:
        p = Path(spec).expanduser()
        return p.parent.name or p.stem, p
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Tokenizer spec missing name before '=': {spec!r}")
    return name, Path(raw_path.strip()).expanduser()


class BaseTokenizerBackend:
    """Abstract batch token-counting backend."""

    def count_batch(self, texts: Sequence[str]) -> List[int]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "BaseTokenizerBackend":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class CallableTokenizerBackend(BaseTokenizerBackend):
    """Lightweight backend wrapping a user-supplied Python callable (ideal for tests)."""

    def __init__(self, fn: Callable[[str], int]) -> None:
        self._fn = fn

    def count_batch(self, texts: Sequence[str]) -> List[int]:
        return [max(0, int(self._fn(t))) for t in texts]


class InProcessTokenizerBackend(BaseTokenizerBackend):
    """Direct Rust ``tokenizers.Tokenizer`` backend in the current Python process."""

    def __init__(self, tokenizer_path: Path) -> None:
        if _HFTokenizer is None:
            raise ImportError("Python package 'tokenizers' is not installed in the current environment.")
        p = Path(tokenizer_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        self._tok = _HFTokenizer.from_file(str(p))
        self._tok.no_truncation()
        self._tok.no_padding()

    def count_batch(self, texts: Sequence[str]) -> List[int]:
        if not texts:
            return []
        encode_fn = getattr(self._tok, "encode_batch_fast", self._tok.encode_batch)
        doc_counts = [0] * len(texts)
        micro_texts: List[str] = []
        micro_doc_ids: List[int] = []
        micro_chars = 0
        max_micro_chars = 524_288
        max_micro_items = 256

        def _flush_micro() -> None:
            nonlocal micro_chars
            if not micro_texts:
                return
            encs = encode_fn(micro_texts, add_special_tokens=False)
            for doc_i, enc in zip(micro_doc_ids, encs):
                doc_counts[doc_i] += len(enc.ids)
            micro_texts.clear()
            micro_doc_ids.clear()
            micro_chars = 0

        for doc_i, txt in enumerate(texts):
            if not txt:
                continue
            for chunk in split_long_text_safe(txt):
                clen = len(chunk)
                if micro_texts and (len(micro_texts) >= max_micro_items or micro_chars + clen > max_micro_chars):
                    _flush_micro()
                micro_texts.append(chunk)
                micro_doc_ids.append(doc_i)
                micro_chars += clen
                if len(micro_texts) >= max_micro_items or micro_chars >= max_micro_chars:
                    _flush_micro()
        _flush_micro()
        return doc_counts


class SubprocessTokenizerBackend(BaseTokenizerBackend):
    """Zero-install binary-framed subprocess worker running an external Python with ``tokenizers``."""

    def __init__(
        self,
        tokenizer_path: Path,
        python_executable: Path,
        *,
        rayon_threads: Optional[int] = None,
    ) -> None:
        p = Path(tokenizer_path).expanduser()
        py = Path(python_executable).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        if not py.is_file():
            raise FileNotFoundError(f"Tokenizer Python executable not found: {py}")

        env = dict(os.environ)
        env.setdefault("TOKENIZERS_PARALLELISM", "true")
        if rayon_threads is not None:
            env["RAYON_NUM_THREADS"] = str(max(1, int(rayon_threads)))
        else:
            env.setdefault("RAYON_NUM_THREADS", str(min(4, os.cpu_count() or 4)))

        self._proc = subprocess.Popen(
            [str(py), "-u", "-c", _WORKER_SCRIPT, str(p)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert self._proc.stdout is not None and self._proc.stdin is not None
        ready_line = self._proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if ready_line != "OK":
            stderr_txt = ""
            try:
                _, err_b = self._proc.communicate(timeout=3)
                stderr_txt = err_b.decode("utf-8", errors="replace").strip()
            except Exception:
                self._proc.kill()
            raise RuntimeError(
                f"Tokenizer subprocess failed to initialize ({py} -> {p}): "
                f"handshake={ready_line!r} stderr={stderr_txt!r}"
            )

    @staticmethod
    def _read_exact(stream: Any, n: int) -> bytes:
        chunks: List[bytes] = []
        rem = n
        while rem > 0:
            b = stream.read(rem)
            if not b:
                return b""
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def _format_crash_details(self) -> str:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return "proc=None"
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        rc = proc.poll()
        if rc is None:
            try:
                rc = proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                rc = proc.poll()
        stderr_txt = ""
        if proc.stderr is not None:
            try:
                raw_err = proc.stderr.read()
                stderr_txt = raw_err.decode("utf-8", errors="replace").strip()
                if len(stderr_txt) > 2048:
                    stderr_txt = "..." + stderr_txt[-2048:]
            except Exception:
                pass
        return f"returncode={rc!r} stderr={stderr_txt!r}"

    def count_batch(self, texts: Sequence[str]) -> List[int]:
        if not texts:
            return []
        assert self._proc.stdin is not None and self._proc.stdout is not None
        stdin = self._proc.stdin
        stdout = self._proc.stdout

        try:
            stdin.write(struct.pack("<I", len(texts)))
            for t in texts:
                raw = t.encode("utf-8", errors="replace")
                stdin.write(struct.pack("<I", len(raw)))
                if raw:
                    stdin.write(raw)
            stdin.flush()
        except OSError as exc:
            details = self._format_crash_details()
            raise RuntimeError(
                f"Tokenizer subprocess write failed ({exc}); {details}"
            ) from exc

        hdr = self._read_exact(stdout, 4)
        if len(hdr) < 4:
            details = self._format_crash_details()
            raise RuntimeError(
                f"Tokenizer subprocess terminated unexpectedly while reading response header; {details}"
            )
        n = struct.unpack("<I", hdr)[0]
        if n == 0:
            return []
        payload = self._read_exact(stdout, 4 * n)
        if len(payload) < 4 * n:
            details = self._format_crash_details()
            raise RuntimeError(
                f"Tokenizer subprocess returned truncated token counts ({len(payload)}/{4 * n} bytes); {details}"
            )
        return list(struct.unpack(f"<{n}I", payload))

    def close(self) -> None:
        if getattr(self, "_proc", None) is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(struct.pack("<I", 0))
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
        finally:
            self._proc = None  # type: ignore[assignment]


def open_tokenizer_backend(
    tokenizer_path: Path,
    *,
    tokenizer_python: Optional[Path] = None,
) -> BaseTokenizerBackend:
    """Open an in-process or subprocess Rust tokenizer backend cleanly."""
    if tokenizer_python is not None:
        return SubprocessTokenizerBackend(tokenizer_path, tokenizer_python)
    if HAS_TOKENIZERS_PY:
        return InProcessTokenizerBackend(tokenizer_path)
    raise ImportError(
        "Neither in-process 'tokenizers' nor '--tokenizer-python' is available for tokenizer calibration."
    )


# ---------------------------------------------------------------------------
# Streaming Ratio & 95% CI Accumulator (Cochran ratio estimator in O(1) RAM)
# ---------------------------------------------------------------------------


class _RatioAccumulator:
    __slots__ = ("records", "chars", "sum_e", "sum_r", "sum_ee", "sum_rr", "sum_er")

    def __init__(self) -> None:
        self.records = 0
        self.chars = 0
        self.sum_e = 0.0
        self.sum_r = 0.0
        self.sum_ee = 0.0
        self.sum_rr = 0.0
        self.sum_er = 0.0

    def add(self, est_tokens: int, real_tokens: int, char_count: int) -> None:
        e = float(max(0, est_tokens))
        r = float(max(0, real_tokens))
        self.records += 1
        self.chars += max(0, int(char_count))
        self.sum_e += e
        self.sum_r += r
        self.sum_ee += e * e
        self.sum_rr += r * r
        self.sum_er += e * r

    def finalize(self, *, population_n: Optional[int] = None) -> Dict[str, Any]:
        if self.records == 0 or self.sum_e <= 0.0:
            return {
                "records": self.records,
                "est_tokens": int(round(self.sum_e)),
                "real_tokens": int(round(self.sum_r)),
                "real_to_est_ratio": 0.0,
                "ci95": [0.0, 0.0],
                "chars_per_real_token": 0.0,
            }

        ratio = self.sum_r / self.sum_e
        chars_per_tok = (self.chars / self.sum_r) if self.sum_r > 0.0 else 0.0

        if self.records <= 1 or (population_n is not None and self.records >= population_n):
            ci_lo = ci_hi = ratio
        else:
            fpc = 1.0
            if population_n is not None and population_n > self.records:
                fpc = max(0.0, 1.0 - (self.records / float(population_n)))
            ss_res = max(0.0, self.sum_rr - 2.0 * ratio * self.sum_er + (ratio * ratio) * self.sum_ee)
            var_r = (self.records / float(self.records - 1)) * (ss_res / (self.sum_e * self.sum_e)) * fpc
            se_r = math.sqrt(max(0.0, var_r))
            ci_lo = max(0.0, ratio - 1.96 * se_r)
            ci_hi = ratio + 1.96 * se_r

        return {
            "records": self.records,
            "est_tokens": int(round(self.sum_e)),
            "real_tokens": int(round(self.sum_r)),
            "real_to_est_ratio": round(ratio, 4),
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "chars_per_real_token": round(chars_per_tok, 4),
        }


# ---------------------------------------------------------------------------
# Streaming Calibrator (supports both exact full-corpus and stratified 10% modes)
# ---------------------------------------------------------------------------


def should_sample_record(
    *,
    record_id: str,
    stratum_seen_count: int,
    sample_fraction: float,
    sample_seed: int,
) -> bool:
    """Deterministic streaming stratified inclusion rule (always keeps 1st record per stratum)."""
    if sample_fraction >= 1.0:
        return True
    if sample_fraction <= 0.0:
        return False
    if stratum_seen_count == 1:
        return True
    h = hashlib.sha256(f"{sample_seed}:{record_id}".encode("utf-8")).digest()
    val = int.from_bytes(h[:4], "big") / 4294967295.0
    return val < sample_fraction


class StreamingTokenizerCalibrator:
    """Streams records through one tokenizer backend (exact or stratified_sample) with bounded memory."""

    def __init__(
        self,
        *,
        name: str,
        tokenizer_path: str,
        mode: str,  # "exact" | "stratified_sample"
        backend: Optional[BaseTokenizerBackend] = None,
        status: str = "ok",
        error: Optional[str] = None,
        sample_fraction: float = 0.1,
        sample_seed: int = 42,
        batch_size: int = 256,
        max_batch_bytes: int = 1 * 1024 * 1024,
    ) -> None:
        self.name = name
        self.tokenizer_path = str(tokenizer_path)
        self.mode = mode
        self.backend = backend
        self.status = status
        self.error = error
        self.sample_fraction = 1.0 if mode == "exact" else float(sample_fraction)
        self.sample_seed = int(sample_seed)
        self.batch_size = max(1, int(batch_size))
        self.max_batch_bytes = max(64 * 1024, int(max_batch_bytes))

        self._t0 = time.monotonic()
        self._elapsed = 0.0
        self._stratum_seen: Dict[Tuple[str, str, str, str], int] = defaultdict(int)
        self._pop_total = 0
        self._pop_by_split: Dict[str, int] = defaultdict(int)
        self._pop_est_by_split_mod: Dict[Tuple[str, str], int] = defaultdict(int)
        self._pop_by_modality: Dict[str, int] = defaultdict(int)
        self._pop_by_language: Dict[str, int] = defaultdict(int)
        self._pop_by_mod_lang: Dict[str, int] = defaultdict(int)
        self._pop_by_tier: Dict[str, int] = defaultdict(int)
        self._pop_by_stage: Dict[str, int] = defaultdict(int)
        self._pop_by_source: Dict[str, int] = defaultdict(int)

        self.overall = _RatioAccumulator()
        self.by_split: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_split_mod: Dict[Tuple[str, str], _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_modality: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_language: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_mod_lang: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_tier: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_stage: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)
        self.by_source: Dict[str, _RatioAccumulator] = defaultdict(_RatioAccumulator)

        # Pending batch buffer for calib mode (when not returning per-record exact counts immediately)
        self._pending_texts: List[str] = []
        self._pending_meta: List[Tuple[str, str, str, str, str, str, int, int]] = []
        self._pending_bytes = 0

    def _record_population(
        self,
        *,
        split: str,
        tier_bucket: str,
        stage_tag: str,
        modality: str,
        natural_lang: str,
        source_id: str,
        est_tokens: int,
    ) -> int:
        self._pop_total += 1
        self._pop_by_split[split] += 1
        self._pop_est_by_split_mod[(split, modality)] += est_tokens
        self._pop_by_modality[modality] += 1
        self._pop_by_language[natural_lang] += 1
        self._pop_by_mod_lang[f"{modality}|{natural_lang}"] += 1
        self._pop_by_tier[tier_bucket] += 1
        self._pop_by_stage[stage_tag] += 1
        self._pop_by_source[source_id] += 1
        key = (split, tier_bucket, modality, natural_lang)
        self._stratum_seen[key] += 1
        return self._stratum_seen[key]

    def _accumulate_one(
        self,
        *,
        split: str,
        tier_bucket: str,
        stage_tag: str,
        modality: str,
        natural_lang: str,
        source_id: str,
        est_tokens: int,
        char_count: int,
        real_tokens: int,
    ) -> None:
        self.overall.add(est_tokens, real_tokens, char_count)
        self.by_split[split].add(est_tokens, real_tokens, char_count)
        self.by_split_mod[(split, modality)].add(est_tokens, real_tokens, char_count)
        self.by_modality[modality].add(est_tokens, real_tokens, char_count)
        self.by_language[natural_lang].add(est_tokens, real_tokens, char_count)
        self.by_mod_lang[f"{modality}|{natural_lang}"].add(est_tokens, real_tokens, char_count)
        self.by_tier[tier_bucket].add(est_tokens, real_tokens, char_count)
        self.by_stage[stage_tag].add(est_tokens, real_tokens, char_count)
        self.by_source[source_id].add(est_tokens, real_tokens, char_count)

    def count_exact_batch(
        self,
        texts: Sequence[str],
        meta_rows: Sequence[Tuple[str, str, str, str, str, str, int, int]],
    ) -> Optional[List[int]]:
        """Tokenize a full batch immediately (used by primary exact tokenizer) and record stats.

        ``meta_rows`` elements: ``(split, tier_bucket, stage_tag, modality, natural_lang, source_id, est_tokens, char_count)``.
        """
        if self.status != "ok" or self.backend is None:
            return None
        t_start = time.monotonic()
        try:
            counts = self.backend.count_batch(texts)
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)
            print(
                f"[analytics] Warning: exact tokenizer '{self.name}' failed mid-run; "
                f"nullifying partial exact token stats: {exc}",
                file=sys.stderr,
            )
            return None
        self._elapsed += time.monotonic() - t_start

        for m, real_tok in zip(meta_rows, counts):
            split, tier_bucket, stage_tag, modality, natural_lang, source_id, est_tokens, char_count = m
            self._record_population(
                split=split,
                tier_bucket=tier_bucket,
                stage_tag=stage_tag,
                modality=modality,
                natural_lang=natural_lang,
                source_id=source_id,
                est_tokens=est_tokens,
            )
            self._accumulate_one(
                split=split,
                tier_bucket=tier_bucket,
                stage_tag=stage_tag,
                modality=modality,
                natural_lang=natural_lang,
                source_id=source_id,
                est_tokens=est_tokens,
                char_count=char_count,
                real_tokens=real_tok,
            )
        return counts

    def consider_record(
        self,
        *,
        record_id: str,
        text: str,
        split: str,
        tier_bucket: str,
        stage_tag: str,
        modality: str,
        natural_lang: str,
        source_id: str,
        est_tokens: int,
        char_count: int,
    ) -> None:
        """Feed one record to a non-primary (exact or stratified_sample) calibrator."""
        if self.status != "ok" or self.backend is None:
            return
        seen_in_stratum = self._record_population(
            split=split,
            tier_bucket=tier_bucket,
            stage_tag=stage_tag,
            modality=modality,
            natural_lang=natural_lang,
            source_id=source_id,
            est_tokens=est_tokens,
        )
        if not should_sample_record(
            record_id=record_id,
            stratum_seen_count=seen_in_stratum,
            sample_fraction=self.sample_fraction,
            sample_seed=self.sample_seed,
        ):
            return
        tlen = max(1, len(text))
        if self._pending_texts and (
            len(self._pending_texts) >= self.batch_size
            or self._pending_bytes + tlen > self.max_batch_bytes
        ):
            self.flush()
            if self.status != "ok":
                return
        self._pending_texts.append(text)
        self._pending_meta.append(
            (split, tier_bucket, stage_tag, modality, natural_lang, source_id, est_tokens, char_count)
        )
        self._pending_bytes += tlen
        if len(self._pending_texts) >= self.batch_size or self._pending_bytes >= self.max_batch_bytes:
            self.flush()

    def flush(self) -> None:
        if not self._pending_texts or self.status != "ok" or self.backend is None:
            self._pending_texts.clear()
            self._pending_meta.clear()
            self._pending_bytes = 0
            return
        t_start = time.monotonic()
        try:
            counts = self.backend.count_batch(self._pending_texts)
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)
            print(
                f"[analytics] Warning: calibration tokenizer '{self.name}' failed mid-run: {exc}",
                file=sys.stderr,
            )
            self._pending_texts.clear()
            self._pending_meta.clear()
            self._pending_bytes = 0
            return
        self._elapsed += time.monotonic() - t_start

        for m, real_tok in zip(self._pending_meta, counts):
            split, tier_bucket, stage_tag, modality, natural_lang, source_id, est_tokens, char_count = m
            self._accumulate_one(
                split=split,
                tier_bucket=tier_bucket,
                stage_tag=stage_tag,
                modality=modality,
                natural_lang=natural_lang,
                source_id=source_id,
                est_tokens=est_tokens,
                char_count=char_count,
                real_tokens=real_tok,
            )
        self._pending_texts.clear()
        self._pending_meta.clear()
        self._pending_bytes = 0

    def close(self) -> None:
        self.flush()
        if self.backend is not None:
            self.backend.close()

    def finalize(self) -> Dict[str, Any]:
        self.flush()
        if self.status != "ok":
            return {
                "name": self.name,
                "tokenizer_path": self.tokenizer_path,
                "mode": self.mode,
                "status": self.status,
                "error": self.error,
                "records_tokenized": 0,
                "chars_tokenized": 0,
                "est_tokens_sampled": 0,
                "real_tokens_sampled": 0,
                "projected_total_real_tokens": 0,
                "projected_train_real_tokens": 0,
                "projected_eval_real_tokens": 0,
                "real_to_est_ratio": 0.0,
                "real_to_est_ci95": [0.0, 0.0],
                "chars_per_real_token": 0.0,
                "elapsed_seconds": round(self._elapsed, 3),
                "mchars_per_sec": 0.0,
                "by_split": {},
                "by_modality": {},
                "by_language": {},
                "by_modality_language": {},
                "by_tier_bucket": {},
                "by_stage_tag": {},
                "by_source": {},
            }

        ov = self.overall.finalize(population_n=self._pop_total)

        def _fin_map(
            m: Mapping[str, _RatioAccumulator],
            pop_map: Mapping[str, int],
        ) -> Dict[str, Any]:
            return {
                k: acc.finalize(population_n=pop_map.get(k))
                for k, acc in sorted(m.items(), key=lambda kv: (-kv[1].sum_r, kv[0]))
            }

        # Stratified projection of train/eval total real tokens
        if self.mode == "exact":
            proj_train = int(round(self.by_split["train"].sum_r)) if "train" in self.by_split else 0
            proj_eval = int(round(self.by_split["eval_isolated"].sum_r)) if "eval_isolated" in self.by_split else 0
        else:
            def _project_split(sp: str) -> int:
                fallback_r = (
                    self.by_split[sp].sum_r / self.by_split[sp].sum_e
                    if (sp in self.by_split and self.by_split[sp].sum_e > 0)
                    else ov["real_to_est_ratio"]
                )
                est_total = 0.0
                for (s, mod), pop_est in self._pop_est_by_split_mod.items():
                    if s != sp:
                        continue
                    cell = self.by_split_mod.get((s, mod))
                    r = (cell.sum_r / cell.sum_e) if (cell and cell.sum_e > 0) else fallback_r
                    est_total += pop_est * r
                return int(round(est_total))

            proj_train = _project_split("train")
            proj_eval = _project_split("eval_isolated")

        elapsed = max(0.001, self._elapsed)
        mchars_s = round((self.overall.chars / 1_000_000.0) / elapsed, 3) if self._elapsed > 0 else 0.0

        return {
            "name": self.name,
            "tokenizer_path": self.tokenizer_path,
            "mode": self.mode,
            "status": "ok",
            "error": None,
            "records_tokenized": ov["records"],
            "chars_tokenized": self.overall.chars,
            "est_tokens_sampled": ov["est_tokens"],
            "real_tokens_sampled": ov["real_tokens"],
            "projected_total_real_tokens": proj_train + proj_eval,
            "projected_train_real_tokens": proj_train,
            "projected_eval_real_tokens": proj_eval,
            "real_to_est_ratio": ov["real_to_est_ratio"],
            "real_to_est_ci95": ov["ci95"],
            "chars_per_real_token": ov["chars_per_real_token"],
            "elapsed_seconds": round(self._elapsed, 3),
            "mchars_per_sec": mchars_s,
            "by_split": _fin_map(self.by_split, self._pop_by_split),
            "by_modality": _fin_map(self.by_modality, self._pop_by_modality),
            "by_language": _fin_map(self.by_language, self._pop_by_language),
            "by_modality_language": _fin_map(self.by_mod_lang, self._pop_by_mod_lang),
            "by_tier_bucket": _fin_map(self.by_tier, self._pop_by_tier),
            "by_stage_tag": _fin_map(self.by_stage, self._pop_by_stage),
            "by_source": _fin_map(self.by_source, self._pop_by_source),
        }


class TokenizerCalibrationSuite:
    """Manages 0+ exact and stratified-sample tokenizers with graceful degradation."""

    def __init__(
        self,
        *,
        exact_specs: Optional[Sequence[Tuple[str, Path]]] = None,
        calib_specs: Optional[Sequence[Tuple[str, Path]]] = None,
        tokenizer_python: Optional[Path] = None,
        sample_fraction: float = 0.1,
        sample_seed: int = 42,
        custom_backends: Optional[Mapping[str, Tuple[str, BaseTokenizerBackend]]] = None,
    ) -> None:
        self.sample_fraction = float(sample_fraction)
        self.sample_seed = int(sample_seed)
        self.calibrators: Dict[str, StreamingTokenizerCalibrator] = {}
        self.primary_exact_name: Optional[str] = None

        # Register custom backends first (useful for unit tests)
        if custom_backends:
            for name, (mode, backend) in custom_backends.items():
                cal = StreamingTokenizerCalibrator(
                    name=name,
                    tokenizer_path="<custom>",
                    mode=mode,
                    backend=backend,
                    status="ok",
                    sample_fraction=self.sample_fraction,
                    sample_seed=self.sample_seed,
                )
                self.calibrators[name] = cal
                if mode == "exact" and self.primary_exact_name is None:
                    self.primary_exact_name = name

        for mode, specs in (("exact", exact_specs or ()), ("stratified_sample", calib_specs or ())):
            for name, path in specs:
                if name in self.calibrators:
                    continue
                try:
                    backend = open_tokenizer_backend(path, tokenizer_python=tokenizer_python)
                    cal = StreamingTokenizerCalibrator(
                        name=name,
                        tokenizer_path=str(path),
                        mode=mode,
                        backend=backend,
                        status="ok",
                        sample_fraction=self.sample_fraction,
                        sample_seed=self.sample_seed,
                    )
                    if mode == "exact" and self.primary_exact_name is None:
                        self.primary_exact_name = name
                except Exception as exc:
                    print(
                        f"[analytics] Warning: tokenizer '{name}' ({path}) unavailable, degrading gracefully: {exc}",
                        file=sys.stderr,
                    )
                    cal = StreamingTokenizerCalibrator(
                        name=name,
                        tokenizer_path=str(path),
                        mode=mode,
                        backend=None,
                        status="unavailable",
                        error=str(exc),
                        sample_fraction=self.sample_fraction,
                        sample_seed=self.sample_seed,
                    )
                self.calibrators[name] = cal

    @property
    def primary_exact(self) -> Optional[StreamingTokenizerCalibrator]:
        if self.primary_exact_name is None:
            return None
        cal = self.calibrators.get(self.primary_exact_name)
        return cal if (cal and cal.status == "ok") else None

    @property
    def secondary_calibrators(self) -> List[StreamingTokenizerCalibrator]:
        return [
            cal
            for name, cal in self.calibrators.items()
            if name != self.primary_exact_name and cal.status == "ok"
        ]

    def close(self) -> None:
        for cal in self.calibrators.values():
            cal.close()

    def __enter__(self) -> "TokenizerCalibrationSuite":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def finalize(self) -> Dict[str, Any]:
        toks_out = {name: cal.finalize() for name, cal in self.calibrators.items()}
        any_ok = any(v.get("status") == "ok" for v in toks_out.values())
        prim = self.primary_exact_name if (self.primary_exact_name and toks_out.get(self.primary_exact_name, {}).get("status") == "ok") else None
        return {
            "available": any_ok,
            "primary_exact_tokenizer": prim,
            "sample_fraction": self.sample_fraction,
            "sample_seed": self.sample_seed,
            "tokenizers": toks_out,
        }
