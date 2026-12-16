"""Exact deduplication, high-speed MinHash+LSH near-dedup, and strict benchmark decontamination.

Engineered for 150K–300K+ multi-GB corpora on HPC login/compute nodes:
- Pure Python 3.9+ stdlib-first with automatic vectorized NumPy MinHash acceleration when available
- Memory-compact interned ContaminationIndex + O(1) prefix-indexed short-span matching
- QASM-safe decontamination (exact SHA256 + register-alpha-canonical circuit fingerprint; never
  13-token boilerplate n-gram false positives across unrelated QASM circuits)
- True shard-by-shard streaming execution (never holds the entire training corpus in RAM)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - optional acceleration
    _np = None

from .cleaners import _strip_qasm_comments
from .common import (
    AtomicJsonlWriter,
    PIPELINE_VERSION,
    atomic_write_json,
    compression_extension,
    find_record_files,
    iter_jsonl,
    normalize_for_hash,
    sha256_text,
    utc_now_iso,
    write_provenance_manifest,
)

# ---------------------------------------------------------------------------
# Shared normalization & fingerprinting helpers
# ---------------------------------------------------------------------------

# Strip one or more synthetic headers (`# [...]`, `# File: ...`, `// File: ...`, `# Notebook: ...`, etc.)
_RE_SYNTHETIC_HEADER_LINE = re.compile(
    r"^(?:"
    r"#\s*\[[^\n]+\]"
    r"|(?:(?:#|//|--|%)\s*(?:File|Notebook|Table|Tutorial):\s*[^\n]+)"
    r"|(?:<!--\s*File:\s*[^\n]+-->)"
    r")\n+"
)
_RE_TOKENS = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_RE_CODE_COMMENTS_LINE = re.compile(r"(?m)(?:#|//).*$")
_RE_CODE_COMMENTS_BLOCK = re.compile(r"/\*[\s\S]*?\*/")
_RE_WS_RUN = re.compile(r"\s+")
_RE_QASM_HEADER_SEARCH = re.compile(r"\bOPENQASM\s+\d+(?:\.\d+)?\s*;")
_RE_QASM_REG_DECL = re.compile(
    r"\b(?:(qreg|creg)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]|"
    r"(qubit|bit)\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*))\s*;"
)

# 31-bit Mersenne prime: guarantees `(a * h + b)` fits safely in uint64 (< 2^62) with zero overflow
# and produces bit-for-bit identical MinHash signatures in NumPy and pure Python.
MINHASH_PRIME = (1 << 31) - 1
HAS_NUMPY = _np is not None

# Tier-1 permissive comes before Tier-2 research so cross-tier dedup always keeps the permissive copy!
TRAIN_SPLIT_BUCKETS: Tuple[str, ...] = (
    "train",
    "train_tier1_permissive",
    "train_tier2_research",
)


def strip_synthetic_header(text: str) -> str:
    """Remove leading synthetic adapter prefixes (`# [...]`) and `# File:`/`# Notebook:` headers."""
    out = text
    for _ in range(4):
        updated = _RE_SYNTHETIC_HEADER_LINE.sub("", out, count=1)
        if updated == out:
            break
        out = updated
    return out


def _blake64(data: str) -> int:
    digest = hashlib.blake2b(data.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def tokenize_for_ngrams(text: str) -> List[str]:
    """Extract deterministic lowercase word/code/CJK tokens for n-gram indexing."""
    return _RE_TOKENS.findall(strip_synthetic_header(text).lower())


def normalize_code_for_fingerprint(text: str) -> str:
    """Normalize source code by removing synthetic headers, comments, and excess whitespace."""
    body = strip_synthetic_header(text)
    body = _RE_CODE_COMMENTS_BLOCK.sub(" ", body)
    body = _RE_CODE_COMMENTS_LINE.sub(" ", body)
    body = _RE_WS_RUN.sub(" ", body).strip()
    return body


def extract_code_function_blocks(text: str, min_lines: int = 5) -> List[str]:
    """Extract normalized multi-line Python/C-style function or class blocks for leakage detection."""
    body = strip_synthetic_header(text)
    lines = body.replace("\r\n", "\n").split("\n")
    blocks: List[str] = []
    cur: List[str] = []
    cur_indent: Optional[int] = None

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//")):
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        if re.match(r"^(?:async\s+)?(?:def|class)\s+[A-Za-z_][A-Za-z0-9_]*", stripped):
            if len(cur) >= min_lines:
                blocks.append(_RE_WS_RUN.sub(" ", "\n".join(cur)).strip())
            cur = [stripped]
            cur_indent = indent
        elif cur_indent is not None:
            if indent > cur_indent:
                cur.append(stripped)
            else:
                if len(cur) >= min_lines:
                    blocks.append(_RE_WS_RUN.sub(" ", "\n".join(cur)).strip())
                cur = []
                cur_indent = None

    if len(cur) >= min_lines:
        blocks.append(_RE_WS_RUN.sub(" ", "\n".join(cur)).strip())
    return blocks


def is_pure_qasm_text(text: str) -> bool:
    """Return True if the stripped text is primarily an OpenQASM circuit body."""
    stripped = strip_synthetic_header(text).lstrip()
    if stripped.startswith("OPENQASM "):
        return True
    no_comments, _ = _strip_qasm_comments(stripped[:512])
    return no_comments.lstrip().startswith("OPENQASM ")


def normalize_qasm_for_fingerprint(text: str) -> Optional[str]:
    """Produce a comment-free, whitespace-normalized, register-alpha-canonical OpenQASM fingerprint.

    Renaming registers (e.g., `q` -> `qubits`) or reformatting whitespace produces the exact
    same canonical string so reformatted benchmark circuits are caught by decontamination.
    """
    if not _RE_QASM_HEADER_SEARCH.search(text):
        return None
    no_comments, _ = _strip_qasm_comments(strip_synthetic_header(text))
    # Extract starting at OPENQASM header if wrapped in prose/markdown
    m_hdr = _RE_QASM_HEADER_SEARCH.search(no_comments)
    if m_hdr:
        no_comments = no_comments[m_hdr.start() :]
        # Stop at closing markdown code fence if embedded
        fence_idx = no_comments.find("```")
        if fence_idx != -1:
            no_comments = no_comments[:fence_idx]

    # Remove include directives which differ between QASM 2/3 mirrors
    no_inc = re.sub(r'include\s+"[^"]+"\s*;', "", no_comments)
    # Build deterministic register rename table in declaration order
    q_map: Dict[str, str] = {}
    c_map: Dict[str, str] = {}

    def _collect_reg(m: re.Match[str]) -> str:
        if m.group(1):
            kind, rname, size = m.group(1), m.group(2), m.group(3)
            if kind == "qreg":
                canon = q_map.setdefault(rname, f"_q{len(q_map)}")
                return f"qreg {canon}[{size}];"
            canon = c_map.setdefault(rname, f"_c{len(c_map)}")
            return f"creg {canon}[{size}];"
        kind, size, rname = m.group(4), m.group(5) or "1", m.group(6)
        if kind == "qubit":
            canon = q_map.setdefault(rname, f"_q{len(q_map)}")
            return f"qreg {canon}[{size}];"
        canon = c_map.setdefault(rname, f"_c{len(c_map)}")
        return f"creg {canon}[{size}];"

    rewritten = _RE_QASM_REG_DECL.sub(_collect_reg, no_inc)
    # Replace register references cleanly using word boundaries
    all_renames = {**q_map, **c_map}
    if all_renames:
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in sorted(all_renames, key=len, reverse=True)) + r")\b"
        )
        rewritten = pattern.sub(lambda m: all_renames[m.group(1)], rewritten)

    # Canonicalize spacing around punctuation
    rewritten = _RE_WS_RUN.sub(" ", rewritten).strip()
    rewritten = re.sub(r"\s*([,;()\[\]{}])\s*", r"\1", rewritten)
    # Normalize header version minor differences (OPENQASM 2.0; vs OPENQASM 3.0;)
    rewritten = re.sub(r"^OPENQASM\s+\d+(?:\.\d+)?;", "OPENQASM;", rewritten)
    return rewritten if len(rewritten) >= 16 else None


def extract_candidate_texts(record: Dict[str, Any]) -> List[str]:
    """Extract deduplicated main text + structured prompt/code/circuit/answer strings from a record."""
    texts: List[str] = []
    seen_hashes: Set[str] = set()

    def _add(val: Any) -> None:
        if not isinstance(val, str):
            return
        s = val.strip()
        if len(s) < 15:
            return
        h = sha256_text(s)
        if h not in seen_hashes:
            seen_hashes.add(h)
            texts.append(val)

    _add(record.get("text"))

    structured = record.get("structured")
    if isinstance(structured, dict):
        for key in (
            "prompt",
            "question",
            "question_title",
            "question_content",
            "starter_code",
            "canonical_solution",
            "problem",
            "instruction",
            "input",
            "context",
            "code",
            "qasm",
            "openqasm2",
            "circuit",
            "reference",
            "reference_answer",
            "answer",
            "solution",
            "output",
            "completion",
            "response",
        ):
            _add(structured.get(key))
        msgs = structured.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if isinstance(msg, dict):
                    _add(msg.get("content"))
    return texts


# ---------------------------------------------------------------------------
# 1. Exact Deduplication (Streaming-capable)
# ---------------------------------------------------------------------------


@dataclass
class ExactDedupResult:
    kept_records: List[Dict[str, Any]] = field(default_factory=list)
    duplicates: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_audit: List[Dict[str, Any]] = field(default_factory=list)
    within_source_count: int = 0
    cross_source_count: int = 0


class ExactDeduplicator:
    """Stateful streaming exact deduplicator by normalized content SHA256."""

    def __init__(self) -> None:
        self._seen: Dict[str, Tuple[str, str]] = {}  # hash -> (kept_id, kept_source_id)
        self.within_source_count: int = 0
        self.cross_source_count: int = 0

    def check_and_insert(self, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return duplicate audit dict if already seen, else register and return None."""
        norm_text = normalize_for_hash(strip_synthetic_header(rec["text"]))
        content_hash = sha256_text(norm_text)
        rid = str(rec["id"])
        sid = str(rec["source_id"])

        prev = self._seen.get(content_hash)
        if prev is not None:
            kept_id, kept_sid = prev
            match_type = "within_source" if kept_sid == sid else "cross_source"
            if match_type == "within_source":
                self.within_source_count += 1
            else:
                self.cross_source_count += 1
            return {
                "dedup_type": "exact",
                "match_type": match_type,
                "duplicate_id": rid,
                "duplicate_source_id": sid,
                "duplicate_source_path": (rec.get("lineage") or {}).get("source_path"),
                "kept_id": kept_id,
                "kept_source_id": kept_sid,
                "content_hash": content_hash,
            }
        self._seen[content_hash] = (rid, sid)
        return None


def deduplicate_exact(records: Iterable[Dict[str, Any]]) -> ExactDedupResult:
    """Exact deduplication by normalized content SHA256 (within-source and cross-source)."""
    deduper = ExactDeduplicator()
    res = ExactDedupResult()
    for rec in records:
        audit = deduper.check_and_insert(rec)
        if audit is not None:
            res.duplicate_audit.append(audit)
            dup_copy = dict(rec)
            dup_copy["_dedup"] = audit
            res.duplicates.append(dup_copy)
        else:
            res.kept_records.append(rec)
    res.within_source_count = deduper.within_source_count
    res.cross_source_count = deduper.cross_source_count
    return res


# ---------------------------------------------------------------------------
# 2. High-Speed MinHash + Banded LSH Near-Deduplication
# ---------------------------------------------------------------------------


def _choose_lsh_bands(num_perm: int, threshold: float) -> Tuple[int, int]:
    """Choose (bands, rows_per_band) with b*r <= num_perm ensuring high recall at threshold."""
    best: Tuple[int, int] = (1, num_perm)
    best_score = float("inf")
    for r in range(1, num_perm + 1):
        b = num_perm // r
        if b < 1:
            continue
        recall = 1.0 - (1.0 - (threshold ** r)) ** b
        if recall >= 0.92:
            fp_rate = 1.0 - (1.0 - ((threshold * 0.5) ** r)) ** b
            if fp_rate < best_score:
                best_score = fp_rate
                best = (b, r)
    if best_score < float("inf"):
        return best
    return (num_perm, 1)


def extract_shingle_hashes(text: str, shingle_size: int = 5) -> Set[int]:
    """Extract deterministic 31-bit hashed token/char shingles for MinHash."""
    tokens = tokenize_for_ngrams(text)
    hashes: Set[int] = set()
    p = MINHASH_PRIME
    if len(tokens) >= shingle_size:
        for i in range(len(tokens) - shingle_size + 1):
            shingle = " ".join(tokens[i : i + shingle_size])
            hashes.add(_blake64(shingle) % p)
    else:
        compact = _RE_WS_RUN.sub(" ", strip_synthetic_header(text).lower()).strip()
        if len(compact) >= shingle_size:
            for i in range(len(compact) - shingle_size + 1):
                hashes.add(_blake64(compact[i : i + shingle_size]) % p)
    return hashes


class MinHashLSH:
    """Fast MinHash + Banded LSH index with optional NumPy acceleration and bounded bucket fan-out.

    Defaults to `verify_exact_jaccard=False` (compact ~1 KB/doc signature Jaccard instead of
    holding full shingle sets in RAM) and `max_bucket_size=256` to prevent O(K^2) boilerplate stalls.
    """

    def __init__(
        self,
        *,
        num_perm: int = 128,
        threshold: float = 0.85,
        shingle_size: int = 5,
        seed: int = 42,
        verify_exact_jaccard: bool = False,
        max_bucket_size: int = 256,
    ) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.num_perm = num_perm
        self.threshold = threshold
        self.shingle_size = shingle_size
        self.verify_exact_jaccard = verify_exact_jaccard
        self.max_bucket_size = max(1, int(max_bucket_size))
        self.bands, self.rows = _choose_lsh_bands(num_perm, threshold)

        rng = random.Random(seed)
        self._a: Tuple[int, ...] = tuple(rng.randrange(1, MINHASH_PRIME) for _ in range(num_perm))
        self._b: Tuple[int, ...] = tuple(rng.randrange(0, MINHASH_PRIME) for _ in range(num_perm))
        if _np is not None:
            self._a_np = _np.array(self._a, dtype=_np.uint64).reshape(-1, 1)
            self._b_np = _np.array(self._b, dtype=_np.uint64).reshape(-1, 1)
        else:
            self._a_np = None
            self._b_np = None

        self._buckets: List[Dict[Tuple[int, ...], List[int]]] = [
            defaultdict(list) for _ in range(self.bands)
        ]
        self._signatures: List[Any] = []  # np.ndarray(uint32) or Tuple[int, ...]
        self._shingle_sets: List[Optional[Set[int]]] = []
        self._doc_meta: List[Tuple[str, str]] = []  # (record_id, source_id)

    def compute_signature(self, shingle_hashes: Set[int]) -> Tuple[int, ...]:
        """Compute MinHash signature vector of length num_perm (vectorized NumPy when installed)."""
        if not shingle_hashes:
            return tuple(MINHASH_PRIME for _ in range(self.num_perm))

        p = MINHASH_PRIME
        if self._a_np is not None:
            arr = _np.fromiter(shingle_hashes, dtype=_np.uint64, count=len(shingle_hashes))
            min_vals = _np.full(self.num_perm, p, dtype=_np.uint64)
            # Chunk over shingles so peak temporary array stays < 512 KB even for huge docs
            step = 512
            for start in range(0, arr.size, step):
                chunk = arr[start : start + step].reshape(1, -1)
                vals = (self._a_np * chunk + self._b_np) % _np.uint64(p)
                _np.minimum(min_vals, vals.min(axis=1), out=min_vals)
            return tuple(int(x) for x in min_vals.tolist())

        a_list = self._a
        b_list = self._b
        sig: List[int] = [p] * self.num_perm
        for i in range(self.num_perm):
            ai = a_list[i]
            bi = b_list[i]
            min_v = p
            for h in shingle_hashes:
                v = (ai * h + bi) % p
                if v < min_v:
                    min_v = v
            sig[i] = min_v
        return tuple(sig)

    @staticmethod
    def signature_jaccard(sig1: Sequence[int], sig2: Sequence[int]) -> float:
        if _np is not None and isinstance(sig1, _np.ndarray) and isinstance(sig2, _np.ndarray):
            return float(_np.count_nonzero(sig1 == sig2)) / float(sig1.size)
        matches = sum(1 for x, y in zip(sig1, sig2) if x == y)
        return matches / len(sig1)

    @staticmethod
    def exact_jaccard(s1: Set[int], s2: Set[int]) -> float:
        if not s1 and not s2:
            return 1.0
        inter = len(s1 & s2)
        union = len(s1) + len(s2) - inter
        if union == 0:
            return 0.0
        return inter / union

    def query_and_insert(
        self,
        record_id: str,
        source_id: str,
        shingle_hashes: Set[int],
    ) -> Optional[Tuple[str, str, float]]:
        """Check if a near-duplicate exists; if not, insert into LSH index.

        Returns `(kept_record_id, kept_source_id, similarity)` if duplicate, else `None`.
        """
        sig = self.compute_signature(shingle_hashes)
        candidates: Set[int] = set()
        r = self.rows
        for band_idx in range(self.bands):
            band_key = sig[band_idx * r : (band_idx + 1) * r]
            bucket = self._buckets[band_idx].get(band_key)
            if bucket:
                candidates.update(bucket)

        sig_cmp = _np.array(sig, dtype=_np.uint32) if _np is not None else sig
        best_match: Optional[Tuple[int, float]] = None
        for cand_idx in candidates:
            if self.verify_exact_jaccard and self._shingle_sets[cand_idx] is not None:
                sim = self.exact_jaccard(shingle_hashes, self._shingle_sets[cand_idx])  # type: ignore[arg-type]
            else:
                sim = self.signature_jaccard(sig_cmp, self._signatures[cand_idx])
            if sim >= self.threshold:
                if best_match is None or sim > best_match[1]:
                    best_match = (cand_idx, sim)

        if best_match is not None:
            kept_id, kept_sid = self._doc_meta[best_match[0]]
            return kept_id, kept_sid, round(best_match[1], 4)

        doc_idx = len(self._doc_meta)
        self._doc_meta.append((record_id, source_id))
        self._signatures.append(sig_cmp)
        self._shingle_sets.append(shingle_hashes if self.verify_exact_jaccard else None)
        for band_idx in range(self.bands):
            band_key = sig[band_idx * r : (band_idx + 1) * r]
            bkt = self._buckets[band_idx][band_key]
            if len(bkt) < self.max_bucket_size:
                bkt.append(doc_idx)
        return None


@dataclass
class NearDedupResult:
    kept_records: List[Dict[str, Any]] = field(default_factory=list)
    duplicates: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_audit: List[Dict[str, Any]] = field(default_factory=list)
    within_source_count: int = 0
    cross_source_count: int = 0
    bands: int = 0
    rows_per_band: int = 0


def deduplicate_near(
    records: Iterable[Dict[str, Any]],
    *,
    threshold: float = 0.85,
    num_perm: int = 128,
    shingle_size: int = 5,
    min_shingles: int = 5,
    verify_exact_jaccard: bool = False,
    max_bucket_size: int = 256,
) -> NearDedupResult:
    """Near-deduplicate records using MinHash + Banded LSH."""
    lsh = MinHashLSH(
        num_perm=num_perm,
        threshold=threshold,
        shingle_size=shingle_size,
        verify_exact_jaccard=verify_exact_jaccard,
        max_bucket_size=max_bucket_size,
    )
    res = NearDedupResult(bands=lsh.bands, rows_per_band=lsh.rows)

    for rec in records:
        shingles = extract_shingle_hashes(rec["text"], shingle_size=shingle_size)
        if len(shingles) < min_shingles:
            res.kept_records.append(rec)
            continue

        match = lsh.query_and_insert(rec["id"], rec["source_id"], shingles)
        if match is not None:
            kept_id, kept_sid, sim = match
            match_type = "within_source" if kept_sid == rec["source_id"] else "cross_source"
            if match_type == "within_source":
                res.within_source_count += 1
            else:
                res.cross_source_count += 1

            audit = {
                "dedup_type": "near_minhash_lsh",
                "match_type": match_type,
                "duplicate_id": rec["id"],
                "duplicate_source_id": rec["source_id"],
                "duplicate_source_path": (rec.get("lineage") or {}).get("source_path"),
                "kept_id": kept_id,
                "kept_source_id": kept_sid,
                "jaccard_similarity": sim,
                "threshold": threshold,
            }
            res.duplicate_audit.append(audit)
            dup_copy = dict(rec)
            dup_copy["_dedup"] = audit
            res.duplicates.append(dup_copy)
        else:
            res.kept_records.append(rec)

    return res


# ---------------------------------------------------------------------------
# 3. Memory-Compact, QASM-Safe Strict Benchmark Decontamination
# ---------------------------------------------------------------------------


@dataclass
class ContaminationMatch:
    train_record_id: str
    train_source_id: str
    train_source_path: str
    matched_eval_sources: List[str]
    matched_eval_ids: List[str]
    match_types: List[str]
    matched_ngram_count: int = 0
    evidence: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_record_id": self.train_record_id,
            "train_source_id": self.train_source_id,
            "train_source_path": self.train_source_path,
            "matched_eval_sources": self.matched_eval_sources,
            "matched_eval_ids": self.matched_eval_ids,
            "match_types": self.match_types,
            "matched_ngram_count": self.matched_ngram_count,
            "evidence": self.evidence,
        }


_PostingVal = Union[int, List[int]]


def _add_posting(table: Dict[Any, _PostingVal], key: Any, ref_idx: int, max_refs: int = 8) -> None:
    """Memory-compact posting list: stores a bare int until collision, then a capped list[int]."""
    cur = table.get(key)
    if cur is None:
        table[key] = ref_idx
    elif isinstance(cur, int):
        if cur != ref_idx:
            table[key] = [cur, ref_idx]
    else:
        if len(cur) < max_refs and ref_idx not in cur:
            cur.append(ref_idx)


def _iter_posting(val: _PostingVal) -> Tuple[int, ...]:
    if isinstance(val, int):
        return (val,)
    return tuple(val)


class ContaminationIndex:
    """Multi-layer, memory-compact benchmark contamination index built from `eval_isolated/`.

    Layers:
    1. Exact normalized text SHA256
    2. Token 13-gram index (skipped on pure QASM circuits to avoid `OPENQASM 2.0; include ...`
       false positives across distinct algorithms!) + O(1) 2-token-prefix short-span index
    3. Normalized source-code fingerprints (full normalized code, function/class blocks,
       13-token code n-grams — non-QASM code only)
    4. Register-alpha-canonical OpenQASM circuit fingerprints (catches exact & renamed-register
       reformatted benchmark circuits with zero false positives across distinct algorithms!)
    """

    def __init__(
        self,
        *,
        ngram_size: int = 13,
        min_ngram_hits: int = 1,
        min_short_tokens: int = 6,
    ) -> None:
        self.ngram_size = ngram_size
        self.min_ngram_hits = min_ngram_hits
        self.min_short_tokens = min_short_tokens

        self.eval_sources: Set[str] = set()
        self.eval_record_count: int = 0

        # Intern `(eval_source_id, eval_record_id)` once as an integer index to cut RAM ~8-10x
        self._eval_refs: List[Tuple[str, str]] = []
        self._exact_hashes: Dict[str, _PostingVal] = {}
        # Keyed by `(tok0, tok1)` for O(1) skip during train scanning (zero O(7*N*L) SHA256 passes!)
        self._short_by_prefix: Dict[Tuple[str, str], List[Tuple[Tuple[str, ...], int]]] = defaultdict(list)
        self._short_count: int = 0
        self._ngram_index: Dict[int, _PostingVal] = {}
        self._code_hashes: Dict[str, _PostingVal] = {}
        self._code_ngram_index: Dict[int, _PostingVal] = {}
        self._qasm_hashes: Dict[str, _PostingVal] = {}

    def add_eval_record(self, record: Dict[str, Any]) -> None:
        esid = str(record["source_id"])
        erid = str(record["id"])
        ref_idx = len(self._eval_refs)
        self._eval_refs.append((esid, erid))
        self.eval_sources.add(esid)
        self.eval_record_count += 1

        modality = str(record.get("modality") or "")
        for seg in extract_candidate_texts(record):
            stripped = strip_synthetic_header(seg)
            norm = normalize_for_hash(stripped)
            if len(norm) >= 20:
                _add_posting(self._exact_hashes, sha256_text(norm), ref_idx)

            seg_is_qasm = modality == "circuit_qasm" or is_pure_qasm_text(stripped)

            # Layer 4: Canonical OpenQASM circuit fingerprint (always index if QASM present)
            if seg_is_qasm or _RE_QASM_HEADER_SEARCH.search(stripped):
                qasm_canon = normalize_qasm_for_fingerprint(stripped)
                if qasm_canon:
                    _add_posting(self._qasm_hashes, sha256_text(qasm_canon), ref_idx)

            # IMPORTANT: Pure QASM circuits share huge boilerplate headers (`OPENQASM 2.0; include ... qreg q[n]; h q[0];`)
            # Indexing generic 13-token n-grams on QASM causes massive false positives across unrelated circuits.
            # Exact SHA256 (Layer 1) + Canonical Register-Alpha QASM Fingerprint (Layer 4) handle QASM cleanly.
            if seg_is_qasm:
                continue

            # Layer 2: 13-gram word/token index & 2-token-prefixed short-span index
            tokens = tokenize_for_ngrams(stripped)
            if len(tokens) >= self.ngram_size:
                n = self.ngram_size
                for i in range(len(tokens) - n + 1):
                    key = _blake64(" ".join(tokens[i : i + n]))
                    _add_posting(self._ngram_index, key, ref_idx)
            elif len(tokens) >= self.min_short_tokens:
                tok_tuple = tuple(tokens)
                self._short_by_prefix[(tok_tuple[0], tok_tuple[1])].append((tok_tuple, ref_idx))
                self._short_count += 1

            # Layer 3: Normalized code fingerprints (non-QASM code only)
            if modality in ("code", "notebook", "qa_benchmark") or "def " in stripped or "class " in stripped:
                norm_code = normalize_code_for_fingerprint(stripped)
                if len(norm_code) >= 40:
                    _add_posting(self._code_hashes, sha256_text(norm_code), ref_idx)
                code_tokens = _RE_TOKENS.findall(norm_code.lower())
                if len(code_tokens) >= self.ngram_size:
                    n = self.ngram_size
                    for i in range(len(code_tokens) - n + 1):
                        ckey = _blake64(" ".join(code_tokens[i : i + n]))
                        _add_posting(self._code_ngram_index, ckey, ref_idx)
                for block in extract_code_function_blocks(stripped):
                    if len(block) >= 40:
                        _add_posting(self._code_hashes, sha256_text(block), ref_idx)

    def check_train_record(self, record: Dict[str, Any]) -> Optional[ContaminationMatch]:
        """Scan a training record against all benchmark contamination layers."""
        if self.eval_record_count == 0:
            return None

        matched_ref_idxs: Set[int] = set()
        match_types: Set[str] = set()
        evidence: List[str] = []
        ngram_hits_by_ref: Dict[int, int] = defaultdict(int)
        code_ngram_hits_by_ref: Dict[int, int] = defaultdict(int)

        modality = str(record.get("modality") or "")
        for seg in extract_candidate_texts(record):
            stripped = strip_synthetic_header(seg)
            norm = normalize_for_hash(stripped)
            seg_is_qasm = modality == "circuit_qasm" or is_pure_qasm_text(stripped)

            # Layer 1: Exact normalized text match
            if len(norm) >= 20:
                eh = sha256_text(norm)
                pval = self._exact_hashes.get(eh)
                if pval is not None:
                    matched_ref_idxs.update(_iter_posting(pval))
                    match_types.add("exact_sha256")
                    evidence.append(f"exact_sha256:{eh[:16]}")

            # Layer 4: Canonical OpenQASM circuit fingerprint
            if self._qasm_hashes and (seg_is_qasm or _RE_QASM_HEADER_SEARCH.search(stripped)):
                qasm_canon = normalize_qasm_for_fingerprint(stripped)
                if qasm_canon:
                    qh = sha256_text(qasm_canon)
                    pval = self._qasm_hashes.get(qh)
                    if pval is not None:
                        matched_ref_idxs.update(_iter_posting(pval))
                        match_types.add("canonical_qasm_fingerprint")
                        evidence.append(f"qasm_sha256:{qh[:16]}")

            # Skip prose/code 13-gram scans on pure QASM circuits (prevents header/init false positives)
            if seg_is_qasm:
                continue

            # Layer 2: 13-gram & O(1) prefix-triggered short-sequence match
            tokens = tokenize_for_ngrams(stripped)
            tok_len = len(tokens)
            if tok_len >= self.ngram_size and self._ngram_index:
                n = self.ngram_size
                seen_keys: Set[int] = set()
                ng_idx = self._ngram_index
                for i in range(tok_len - n + 1):
                    key = _blake64(" ".join(tokens[i : i + n]))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    pval = ng_idx.get(key)
                    if pval is not None:
                        for r_idx in _iter_posting(pval):
                            ngram_hits_by_ref[r_idx] += 1
                        if len(evidence) < 5:
                            snippet = " ".join(tokens[i : i + n])
                            evidence.append(f"ngram_{n}:{snippet[:96]}")

            # O(1) prefix-indexed short eval span check (triggers ONLY when first 2 tokens match!)
            if self._short_by_prefix and tok_len >= self.min_short_tokens:
                short_map = self._short_by_prefix
                for i in range(tok_len - self.min_short_tokens + 1):
                    cands = short_map.get((tokens[i], tokens[i + 1]))
                    if not cands:
                        continue
                    for tok_tuple, r_idx in cands:
                        w = len(tok_tuple)
                        if i + w <= tok_len and tuple(tokens[i : i + w]) == tok_tuple:
                            matched_ref_idxs.add(r_idx)
                            match_types.add("short_exact_tokens" if w == tok_len else "short_substring_tokens")
                            if len(evidence) < 5:
                                evidence.append(f"short_tokens:{' '.join(tok_tuple)[:96]}")

            # Layer 3: Normalized code fingerprint
            if (self._code_hashes or self._code_ngram_index) and (
                modality in ("code", "notebook", "qa_benchmark") or "def " in stripped or "class " in stripped
            ):
                norm_code = normalize_code_for_fingerprint(stripped)
                if len(norm_code) >= 40:
                    ch = sha256_text(norm_code)
                    pval = self._code_hashes.get(ch)
                    if pval is not None:
                        matched_ref_idxs.update(_iter_posting(pval))
                        match_types.add("normalized_code_sha256")
                        evidence.append(f"code_sha256:{ch[:16]}")
                for block in extract_code_function_blocks(stripped):
                    bh = sha256_text(block)
                    pval = self._code_hashes.get(bh)
                    if pval is not None:
                        matched_ref_idxs.update(_iter_posting(pval))
                        match_types.add("code_function_block")
                        evidence.append(f"code_block:{block[:80]}")
                code_tokens = _RE_TOKENS.findall(norm_code.lower())
                if len(code_tokens) >= self.ngram_size and self._code_ngram_index:
                    n = self.ngram_size
                    seen_ckeys: Set[int] = set()
                    cng_idx = self._code_ngram_index
                    for i in range(len(code_tokens) - n + 1):
                        ckey = _blake64(" ".join(code_tokens[i : i + n]))
                        if ckey in seen_ckeys:
                            continue
                        seen_ckeys.add(ckey)
                        pval = cng_idx.get(ckey)
                        if pval is not None:
                            for r_idx in _iter_posting(pval):
                                code_ngram_hits_by_ref[r_idx] += 1

        max_ng_hits = 0
        for r_idx, cnt in ngram_hits_by_ref.items():
            if cnt >= self.min_ngram_hits:
                matched_ref_idxs.add(r_idx)
                match_types.add(f"ngram_{self.ngram_size}")
                max_ng_hits = max(max_ng_hits, cnt)

        for r_idx, cnt in code_ngram_hits_by_ref.items():
            if cnt >= self.min_ngram_hits:
                matched_ref_idxs.add(r_idx)
                match_types.add(f"normalized_code_ngram_{self.ngram_size}")
                max_ng_hits = max(max_ng_hits, cnt)

        if not matched_ref_idxs:
            return None

        resolved = [self._eval_refs[i] for i in matched_ref_idxs]
        eval_sources = sorted({r[0] for r in resolved})
        eval_ids = sorted({r[1] for r in resolved})
        return ContaminationMatch(
            train_record_id=str(record["id"]),
            train_source_id=str(record["source_id"]),
            train_source_path=str((record.get("lineage") or {}).get("source_path") or ""),
            matched_eval_sources=eval_sources,
            matched_eval_ids=eval_ids,
            match_types=sorted(match_types),
            matched_ngram_count=max_ng_hits,
            evidence=evidence[:10],
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "eval_sources": sorted(self.eval_sources),
            "eval_record_count": self.eval_record_count,
            "indexed_exact_hashes": len(self._exact_hashes),
            "indexed_short_token_spans": self._short_count,
            "indexed_ngram_keys": len(self._ngram_index),
            "indexed_code_hashes": len(self._code_hashes),
            "indexed_code_ngram_keys": len(self._code_ngram_index),
            "indexed_qasm_fingerprints": len(self._qasm_hashes),
        }


# ---------------------------------------------------------------------------
# Streaming Workspace-Level Stage Runners (Dedup & Decontamination)
# ---------------------------------------------------------------------------


def _read_source_meta(source_dir: Path) -> Dict[str, Any]:
    prov_path = source_dir / "provenance.json"
    if prov_path.is_file():
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            src = prov.get("source")
            if isinstance(src, dict) and src.get("source_id"):
                return src
        except Exception:
            pass
    return {"source_id": source_dir.name, "source_name": source_dir.name}


def _discover_bucket_sources(
    stage_root: Path,
    *,
    explicit_train_dir: Optional[Path] = None,
) -> List[Tuple[str, str, Path, List[Path]]]:
    """Return deterministic list of `(bucket_name, source_id, source_dir, shard_files)`."""
    discovered: List[Tuple[str, str, Path, List[Path]]] = []
    if explicit_train_dir is not None:
        bucket = explicit_train_dir.name if explicit_train_dir.name in TRAIN_SPLIT_BUCKETS else "train"
        if explicit_train_dir.is_dir():
            for sdir in sorted(d for d in explicit_train_dir.iterdir() if d.is_dir() and not d.name.startswith(".")):
                shards = find_record_files(sdir)
                discovered.append((bucket, sdir.name, sdir, shards))
        return discovered

    for bucket in TRAIN_SPLIT_BUCKETS:
        bdir = stage_root / bucket
        if not bdir.is_dir():
            continue
        for sdir in sorted(d for d in bdir.iterdir() if d.is_dir() and not d.name.startswith(".")):
            shards = find_record_files(sdir)
            discovered.append((bucket, sdir.name, sdir, shards))
    return discovered


def _passthrough_eval_streaming(
    eval_in_dir: Path,
    eval_out_dir: Path,
    *,
    stage: str,
    compression: str,
) -> Tuple[int, Dict[str, Dict[str, Any]]]:
    """Stream-mirror eval_isolated shards cleanly without modifying or cross-deduping them."""
    ext = compression_extension(compression)
    total_eval = 0
    written: Dict[str, Dict[str, Any]] = {}
    if not eval_in_dir.is_dir():
        return 0, written

    for sdir in sorted(d for d in eval_in_dir.iterdir() if d.is_dir() and not d.name.startswith(".")):
        sid = sdir.name
        smeta = _read_source_meta(sdir)
        shards = find_record_files(sdir)
        out_sdir = eval_out_dir / sid
        out_sdir.mkdir(parents=True, exist_ok=True)
        out_file = out_sdir / f"records{ext}"
        est_toks = 0
        with AtomicJsonlWriter(out_file) as writer:
            for shard in shards:
                for _, rec in iter_jsonl(shard):
                    writer.write(rec)
                    est_toks += int(rec.get("est_tokens", 0))
        assert writer.stats is not None
        total_eval += writer.stats.record_count
        write_provenance_manifest(
            out_sdir,
            stage=stage,
            source_meta=smeta,
            files=[
                {
                    "filename": out_file.name,
                    "record_count": writer.stats.record_count,
                    "byte_size": writer.stats.byte_size,
                    "sha256": writer.stats.sha256,
                }
            ],
            counts={"record_count": writer.stats.record_count, "est_tokens": est_toks},
        )
        written[sid] = {
            "record_count": writer.stats.record_count,
            "byte_size": writer.stats.byte_size,
            "sha256": writer.stats.sha256,
            "file": str(out_file),
            "bucket": "eval_isolated",
        }
    return total_eval, written


def _stage_has_train_shards(stage_root: Path) -> bool:
    return any(find_record_files(stage_root / b) for b in TRAIN_SPLIT_BUCKETS)


def run_dedup_stage(
    workspace: Path,
    *,
    compression: str = "none",
    enable_near_dedup: bool = True,
    near_threshold: float = 0.85,
    num_perm: int = 128,
    shingle_size: int = 5,
    min_shingles: int = 5,
    verify_exact_jaccard: bool = False,
    max_bucket_size: int = 256,
    max_audit_entries: int = 5000,
) -> Dict[str, Any]:
    """Stream exact + MinHash/LSH near-dedup shard-by-shard across training buckets.

    Processes `train` / `train_tier1_permissive` BEFORE `train_tier2_research` so cross-tier
    dedup always retains the Tier-1 permissive copy.
    """
    workspace = Path(workspace)
    cleaned_root = workspace / "cleaned"
    eval_in = cleaned_root / "eval_isolated"
    deduped_root = workspace / "deduped"
    eval_out = deduped_root / "eval_isolated"
    dup_quarantine_dir = workspace / "quarantine" / "duplicates"
    manifests_dir = workspace / "manifests"

    ext = compression_extension(compression)
    sources = _discover_bucket_sources(cleaned_root)

    exact = ExactDeduplicator()
    lsh = (
        MinHashLSH(
            num_perm=num_perm,
            threshold=near_threshold,
            shingle_size=shingle_size,
            verify_exact_jaccard=verify_exact_jaccard,
            max_bucket_size=max_bucket_size,
        )
        if enable_near_dedup
        else None
    )

    input_count = 0
    output_count = 0
    exact_dup_count = 0
    near_dup_count = 0
    near_within = 0
    near_cross = 0
    exact_audit: List[Dict[str, Any]] = []
    near_audit: List[Dict[str, Any]] = []
    train_written: Dict[str, Dict[str, Any]] = {}

    dup_quarantine_dir.mkdir(parents=True, exist_ok=True)
    dup_path = dup_quarantine_dir / "duplicates.jsonl"
    wrote_dups = 0

    with AtomicJsonlWriter(dup_path) as dup_writer:
        for bucket, sid, sdir, shards in sources:
            smeta = _read_source_meta(sdir)
            out_sdir = deduped_root / bucket / sid
            out_sdir.mkdir(parents=True, exist_ok=True)
            out_file = out_sdir / f"records{ext}"
            est_toks = 0

            with AtomicJsonlWriter(out_file) as writer:
                for shard in shards:
                    for _, rec in iter_jsonl(shard):
                        input_count += 1
                        ex_hit = exact.check_and_insert(rec)
                        if ex_hit is not None:
                            exact_dup_count += 1
                            if len(exact_audit) < max_audit_entries:
                                exact_audit.append(ex_hit)
                            dup_rec = dict(rec)
                            dup_rec["_dedup"] = ex_hit
                            dup_writer.write(dup_rec)
                            wrote_dups += 1
                            continue

                        if lsh is not None:
                            shingles = extract_shingle_hashes(rec["text"], shingle_size=shingle_size)
                            if len(shingles) >= min_shingles:
                                near_hit = lsh.query_and_insert(str(rec["id"]), str(rec["source_id"]), shingles)
                                if near_hit is not None:
                                    kept_id, kept_sid, sim = near_hit
                                    mtype = "within_source" if kept_sid == rec["source_id"] else "cross_source"
                                    if mtype == "within_source":
                                        near_within += 1
                                    else:
                                        near_cross += 1
                                    near_dup_count += 1
                                    naudit = {
                                        "dedup_type": "near_minhash_lsh",
                                        "match_type": mtype,
                                        "duplicate_id": rec["id"],
                                        "duplicate_source_id": rec["source_id"],
                                        "duplicate_source_path": (rec.get("lineage") or {}).get("source_path"),
                                        "kept_id": kept_id,
                                        "kept_source_id": kept_sid,
                                        "jaccard_similarity": sim,
                                        "threshold": near_threshold,
                                    }
                                    if len(near_audit) < max_audit_entries:
                                        near_audit.append(naudit)
                                    dup_rec = dict(rec)
                                    dup_rec["_dedup"] = naudit
                                    dup_writer.write(dup_rec)
                                    wrote_dups += 1
                                    continue

                        writer.write(rec)
                        est_toks += int(rec.get("est_tokens", 0))
                        output_count += 1

            assert writer.stats is not None
            write_provenance_manifest(
                out_sdir,
                stage="deduped",
                source_meta=smeta,
                files=[
                    {
                        "filename": out_file.name,
                        "record_count": writer.stats.record_count,
                        "byte_size": writer.stats.byte_size,
                        "sha256": writer.stats.sha256,
                    }
                ],
                counts={"record_count": writer.stats.record_count, "est_tokens": est_toks},
            )
            train_written[sid] = {
                "record_count": writer.stats.record_count,
                "byte_size": writer.stats.byte_size,
                "sha256": writer.stats.sha256,
                "file": str(out_file),
                "bucket": bucket,
            }

    if wrote_dups == 0 and dup_path.exists():
        dup_path.unlink()

    eval_count, _ = _passthrough_eval_streaming(
        eval_in, eval_out, stage="deduped_eval_passthrough", compression=compression
    )

    report = {
        "report_type": "ai4s_dedup_report",
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": utc_now_iso(),
        "config": {
            "enable_near_dedup": enable_near_dedup,
            "near_threshold": near_threshold,
            "num_perm": num_perm,
            "shingle_size": shingle_size,
            "lsh_bands": lsh.bands if lsh else 0,
            "lsh_rows_per_band": lsh.rows if lsh else 0,
            "verify_exact_jaccard": verify_exact_jaccard,
            "max_bucket_size": max_bucket_size,
            "numpy_accelerated": HAS_NUMPY,
        },
        "summary": {
            "input_train_records": input_count,
            "exact_duplicates_removed": exact_dup_count,
            "exact_within_source": exact.within_source_count,
            "exact_cross_source": exact.cross_source_count,
            "near_duplicates_removed": near_dup_count,
            "near_within_source": near_within,
            "near_cross_source": near_cross,
            "output_train_records": output_count,
            "eval_isolated_records_preserved": eval_count,
        },
        "sources": train_written,
        "exact_duplicate_audit": exact_audit,
        "near_duplicate_audit": near_audit,
    }
    atomic_write_json(manifests_dir / "dedup_report.json", report)
    return report


def run_decontamination_stage(
    workspace: Path,
    *,
    compression: str = "none",
    train_input_dir: Optional[Path] = None,
    eval_input_dir: Optional[Path] = None,
    ngram_size: int = 13,
    min_ngram_hits: int = 1,
    max_matches_in_report: int = 5000,
) -> Dict[str, Any]:
    """Stream-index `cleaned/eval_isolated/`, stream-scan train shards, quarantine matches."""
    workspace = Path(workspace)
    eval_dir = Path(eval_input_dir) if eval_input_dir else (workspace / "cleaned" / "eval_isolated")
    if train_input_dir is not None:
        sources = _discover_bucket_sources(workspace, explicit_train_dir=Path(train_input_dir))
        train_dir_label = str(train_input_dir)
    elif _stage_has_train_shards(workspace / "deduped"):
        sources = _discover_bucket_sources(workspace / "deduped")
        train_dir_label = str(workspace / "deduped")
    else:
        sources = _discover_bucket_sources(workspace / "cleaned")
        train_dir_label = str(workspace / "cleaned")

    final_root = workspace / "final"
    final_eval_dir = final_root / "eval_isolated"
    quarantine_dir = workspace / "quarantine" / "contaminated"
    manifests_dir = workspace / "manifests"
    ext = compression_extension(compression)

    # Stream-build contamination index from eval_isolated without storing full eval docs in RAM
    index = ContaminationIndex(ngram_size=ngram_size, min_ngram_hits=min_ngram_hits)
    if eval_dir.is_dir():
        for shard in find_record_files(eval_dir):
            for _, er in iter_jsonl(shard):
                index.add_eval_record(er)

    # Stream-mirror eval_isolated to final/eval_isolated
    _, eval_written = _passthrough_eval_streaming(
        eval_dir, final_eval_dir, stage="final_eval_isolated", compression=compression
    )

    scanned_n = 0
    clean_n = 0
    contam_n = 0
    matches: List[Dict[str, Any]] = []
    by_train_source: Dict[str, Dict[str, int]] = {}
    by_eval_source: Dict[str, int] = defaultdict(int)
    quarantined_files: Dict[str, str] = {}
    train_written: Dict[str, Dict[str, Any]] = {}

    for bucket, sid, sdir, shards in sources:
        smeta = _read_source_meta(sdir)
        out_sdir = final_root / bucket / sid
        out_sdir.mkdir(parents=True, exist_ok=True)
        out_file = out_sdir / f"records{ext}"

        q_sdir = quarantine_dir / sid
        q_path = q_sdir / "contaminated.jsonl"
        src_scanned = 0
        src_clean = 0
        src_contam = 0
        est_toks = 0

        q_writer: Optional[AtomicJsonlWriter] = None
        exc_occurred = False
        try:
            with AtomicJsonlWriter(out_file) as writer:
                for shard in shards:
                    for _, tr in iter_jsonl(shard):
                        scanned_n += 1
                        src_scanned += 1
                        hit = index.check_train_record(tr)
                        if hit is not None:
                            contam_n += 1
                            src_contam += 1
                            for es in hit.matched_eval_sources:
                                by_eval_source[es] += 1
                            hit_dict = hit.to_dict()
                            if len(matches) < max_matches_in_report:
                                matches.append(hit_dict)
                            if q_writer is None:
                                q_sdir.mkdir(parents=True, exist_ok=True)
                                q_writer = AtomicJsonlWriter(q_path)
                                q_writer.__enter__()
                            q_rec = dict(tr)
                            q_rec["_contamination"] = hit_dict
                            q_writer.write(q_rec)
                        else:
                            clean_n += 1
                            src_clean += 1
                            writer.write(tr)
                            est_toks += int(tr.get("est_tokens", 0))
            assert writer.stats is not None
        except Exception:
            exc_occurred = True
            if q_writer is not None:
                q_writer.__exit__(*sys.exc_info())
                q_writer = None
            raise
        finally:
            if q_writer is not None and not exc_occurred:
                q_writer.__exit__(None, None, None)
                quarantined_files[sid] = str(q_path)

        by_train_source[sid] = {"scanned": src_scanned, "clean": src_clean, "contaminated": src_contam}
        write_provenance_manifest(
            out_sdir,
            stage="final",
            source_meta=smeta,
            files=[
                {
                    "filename": out_file.name,
                    "record_count": writer.stats.record_count,
                    "byte_size": writer.stats.byte_size,
                    "sha256": writer.stats.sha256,
                }
            ],
            counts={"record_count": writer.stats.record_count, "est_tokens": est_toks},
        )
        train_written[sid] = {
            "record_count": writer.stats.record_count,
            "byte_size": writer.stats.byte_size,
            "sha256": writer.stats.sha256,
            "file": str(out_file),
            "bucket": bucket,
        }

    report: Dict[str, Any] = {
        "report_type": "ai4s_decontamination_report",
        "pipeline_version": PIPELINE_VERSION,
        "generated_at": utc_now_iso(),
        "config": {
            "train_input_dir": train_dir_label,
            "eval_input_dir": str(eval_dir),
            "ngram_size": ngram_size,
            "min_ngram_hits": min_ngram_hits,
        },
        "eval_index_summary": index.summary(),
        "train_scan_summary": {
            "scanned_records": scanned_n,
            "clean_records": clean_n,
            "contaminated_records": contam_n,
            "contamination_rate": round(contam_n / max(1, scanned_n), 6),
        },
        "by_train_source": dict(sorted(by_train_source.items())),
        "matched_by_eval_source": dict(sorted(by_eval_source.items())),
        "quarantined_files": quarantined_files,
        "output_train_sources": train_written,
        "output_eval_sources": eval_written,
        "matches": matches,
    }
    if index.eval_record_count == 0:
        report["warning"] = "No eval_isolated records were indexed; decontamination index was empty."

    atomic_write_json(manifests_dir / "decontamination_report.json", report)
    return report
