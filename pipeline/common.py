"""Shared I/O, atomic writers, hashing, provenance manifests, and token estimation utilities.

Stdlib-first for Python 3.9+ on HPC login/compute nodes, with optional acceleration via
``zstandard`` (or system ``zstd`` binary) and ``pyarrow``.
"""

from __future__ import annotations

import dataclasses
import datetime
import gzip
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

try:
    import zstandard as _zstd  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _zstd = None

try:
    import pyarrow as _pa  # type: ignore
    import pyarrow.parquet as _pq  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _pa = None
    _pq = None


PIPELINE_VERSION = "0.1.0"
SCHEMA_VERSION = "1.0.0"

SPLIT_ROLES: Tuple[str, ...] = (
    "train_pretrain",
    "train_sft",
    "eval_only_isolated",
)

MODALITIES: Tuple[str, ...] = (
    "code",
    "circuit_qasm",
    "doc_markdown",
    "paper_latex",
    "notebook",
    "structured_data",
    "qa_benchmark",
)

HAS_ZSTD_PY = _zstd is not None


def _find_zstd_cli() -> Optional[str]:
    """Dynamically locate a `zstd` binary (ZSTD_BIN env, PATH, or Paracloud ai4s-data env)."""
    env_bin = os.environ.get("ZSTD_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("zstd")
    if found:
        return found
    for cand in (
        Path.home() / "run" / "yhj" / "envs" / "ai4s-data" / "bin" / "zstd",
        Path("/usr/bin/zstd"),
        Path("/usr/local/bin/zstd"),
    ):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    return None


HAS_ZSTD_CLI = _find_zstd_cli() is not None
HAS_PYARROW = _pa is not None and _pq is not None

_RE_CJK = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
)
_RE_CODE_TOKENS = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[^\sA-Za-z0-9_]"
)
_RE_WORD_TOKENS = re.compile(
    r"[A-Za-z0-9]+(?:['_-][A-Za-z0-9]+)*|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[^\sA-Za-z0-9]"
)
_RE_SOURCE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_RE_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_RE_MULTI_BLANK = re.compile(r"\n{3,}")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hex SHA256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Compute lowercase hex SHA256 of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hex SHA256 of a file on disk without loading it into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_for_hash(text: str) -> str:
    """Canonical text normalization for exact deduplication and fingerprinting."""
    norm = unicodedata.normalize("NFC", text)
    norm = norm.replace("\r\n", "\n").replace("\r", "\n")
    norm = _RE_TRAILING_WS.sub("", norm)
    norm = _RE_MULTI_BLANK.sub("\n\n", norm)
    return norm.strip()


def slugify_source_id(name: str) -> str:
    """Convert an arbitrary dataset name into a schema-valid source_id slug."""
    slug = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = slug.lower()
    slug = re.sub(r"[^a-z0-9._-]+", "-", slug)
    slug = re.sub(r"-{2,}", "-", slug).strip(".-_")
    if not slug:
        slug = "source-" + sha256_text(name)[:8]
    if not slug[0].isalnum():
        slug = "s-" + slug
    return slug[:128]


def make_record_id(
    source_id: str,
    source_path: str,
    chunk_index: int,
    content_sha256: str,
) -> str:
    """Build a globally unique, deterministic record identifier."""
    clean_source = source_id if _RE_SOURCE_ID.match(source_id) else slugify_source_id(source_id)
    payload = f"{clean_source}\x00{source_path}\x00{chunk_index}\x00{content_sha256}"
    digest = sha256_text(payload)[:24]
    return f"{clean_source}:{digest}"


def estimate_tokens(text: str, modality: str = "doc_markdown") -> int:
    """Code/QASM/CJK/prose-aware heuristic token count estimate (zero external tokenizer deps).

    Calibrated roughly to modern BPE tokenizers (Qwen/Llama/GPT-4 class):
    - English prose: ~3.8-4.2 chars/token (~1.25x word count)
    - Code / OpenQASM / JSON: punctuation, operators, brackets, and camelCase/snake_case
      identifiers split more finely (~2.6-3.4 chars/token)
    - CJK characters: ~1.0 token per character
    """
    if not text or not text.strip():
        return 0

    cjk_count = len(_RE_CJK.findall(text))
    non_cjk_chars = len(text) - cjk_count

    if modality in ("code", "circuit_qasm", "notebook", "structured_data"):
        raw_units = _RE_CODE_TOKENS.findall(text)
        unit_est = 0.0
        for tok in raw_units:
            if len(tok) == 1:
                unit_est += 1.0 if _RE_CJK.match(tok) else 0.75
            else:
                # Long snake_case or camelCase identifiers split into multiple BPE subwords
                sub_parts = max(1, tok.count("_") + 1)
                if len(tok) > 12:
                    sub_parts = max(sub_parts, int(round(len(tok) / 5.5)))
                unit_est += float(sub_parts)
        char_est = cjk_count * 1.0 + (non_cjk_chars / 3.2)
        est = int(round(0.65 * unit_est + 0.35 * char_est))
    elif modality == "paper_latex":
        raw_units = _RE_CODE_TOKENS.findall(text)
        char_est = cjk_count * 1.0 + (non_cjk_chars / 3.4)
        est = int(round(0.5 * (len(raw_units) * 0.95) + 0.5 * char_est))
    else:
        words = _RE_WORD_TOKENS.findall(text)
        word_est = 0.0
        for tok in words:
            if len(tok) == 1:
                word_est += 1.0 if _RE_CJK.match(tok) else 0.65
            elif len(tok) > 10:
                word_est += len(tok) / 5.0
            else:
                word_est += 1.1
        char_est = cjk_count * 1.0 + (non_cjk_chars / 4.0)
        est = int(round(0.6 * word_est + 0.4 * char_est))

    return max(1, est)


def _temp_path_for(target: Path) -> Path:
    suffix = f".tmp.{os.getpid()}.{secrets.token_hex(6)}"
    return target.parent / (target.name + suffix)


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> Path:
    """Atomically write a UTF-8 text file via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path_for(path)
    try:
        with open(tmp, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> Path:
    """Atomically write formatted JSON with UTF-8 encoding."""
    serialized = json.dumps(data, ensure_ascii=False, indent=indent, sort_keys=False) + "\n"
    return atomic_write_text(path, serialized)


@dataclass
class WriteStats:
    """Statistics returned by AtomicJsonlWriter upon closing."""

    path: Path
    record_count: int
    byte_size: int
    sha256: str


def compression_extension(compression: str) -> str:
    """Map compression setting ('none', 'gz', 'zst') to file extension."""
    comp = (compression or "none").lower().strip(".")
    if comp in ("none", "raw", "jsonl", ""):
        return ".jsonl"
    if comp in ("gz", "gzip"):
        return ".jsonl.gz"
    if comp in ("zst", "zstd"):
        return ".jsonl.zst"
    raise ValueError(f"Unsupported compression format: {compression!r}. Use 'none', 'gz', or 'zst'.")


class AtomicJsonlWriter:
    """Context-managed atomic JSONL writer supporting .jsonl, .jsonl.gz, and .jsonl.zst.

    Writes into a sibling temp file, fsyncs, computes output SHA256, and atomically
    replaces the destination path so interrupted HPC jobs never leave corrupt shards.
    """

    def __init__(self, path: Path, zstd_level: int = 3) -> None:
        self.path = Path(path)
        self.zstd_level = zstd_level
        self.record_count = 0
        self.stats: Optional[WriteStats] = None
        self._tmp_path: Optional[Path] = None
        self._raw_file: Optional[Any] = None
        self._text_stream: Optional[Any] = None
        self._zstd_stream: Optional[Any] = None
        self._zstd_proc: Optional[subprocess.Popen[bytes]] = None
        self._closed = False

    def __enter__(self) -> "AtomicJsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = _temp_path_for(self.path)
        name_lower = self.path.name.lower()

        if name_lower.endswith(".zst"):
            if _zstd is not None:
                self._raw_file = open(self._tmp_path, "wb")
                cctx = _zstd.ZstdCompressor(level=self.zstd_level)
                self._zstd_stream = cctx.stream_writer(self._raw_file, closefd=False)
                self._text_stream = io.TextIOWrapper(
                    self._zstd_stream, encoding="utf-8", newline="\n"
                )
            else:
                zstd_bin = _find_zstd_cli()
                if not zstd_bin:
                    raise RuntimeError(
                        f"Cannot write {self.path}: neither Python 'zstandard' nor system 'zstd' CLI "
                        "is available. Use '.jsonl.gz' or install zstandard."
                    )
                self._raw_file = open(self._tmp_path, "wb")
                self._zstd_proc = subprocess.Popen(
                    [zstd_bin, "-q", f"-{self.zstd_level}", "-c"],
                    stdin=subprocess.PIPE,
                    stdout=self._raw_file,
                    stderr=subprocess.PIPE,
                )
                assert self._zstd_proc.stdin is not None
                self._text_stream = io.TextIOWrapper(
                    self._zstd_proc.stdin, encoding="utf-8", newline="\n"
                )
        elif name_lower.endswith(".gz"):
            self._raw_file = open(self._tmp_path, "wb")
            self._zstd_stream = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw_file)
            self._text_stream = io.TextIOWrapper(
                self._zstd_stream, encoding="utf-8", newline="\n"
            )
        else:
            self._raw_file = open(self._tmp_path, "wb")
            self._text_stream = io.TextIOWrapper(self._raw_file, encoding="utf-8", newline="\n")

        return self

    def write(self, record: Dict[str, Any]) -> None:
        if self._closed or self._text_stream is None:
            raise RuntimeError("AtomicJsonlWriter is not open")
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        self._text_stream.write(line)
        self._text_stream.write("\n")
        self.record_count += 1

    def _cleanup_tmp(self) -> None:
        if self._tmp_path and self._tmp_path.exists():
            try:
                self._tmp_path.unlink()
            except OSError:
                pass

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._text_stream is not None:
                try:
                    self._text_stream.flush()
                finally:
                    if self._zstd_proc is not None:
                        self._text_stream.close()
                    elif self._zstd_stream is not None:
                        self._text_stream.detach()
                    else:
                        self._text_stream.detach()

            if self._zstd_stream is not None:
                self._zstd_stream.close()

            if self._zstd_proc is not None:
                stderr = b""
                if self._zstd_proc.stderr is not None:
                    stderr = self._zstd_proc.stderr.read()
                    self._zstd_proc.stderr.close()
                rc = self._zstd_proc.wait()
                if exc_type is None and rc != 0:
                    raise RuntimeError(
                        f"zstd compression failed (rc={rc}): "
                        f"{stderr.decode('utf-8', errors='replace')}"
                    )

            if self._raw_file is not None:
                self._raw_file.flush()
                if exc_type is None:
                    os.fsync(self._raw_file.fileno())
                self._raw_file.close()

            if exc_type is None and self._tmp_path is not None:
                file_size = self._tmp_path.stat().st_size
                digest = sha256_file(self._tmp_path)
                os.replace(self._tmp_path, self.path)
                self.stats = WriteStats(
                    path=self.path,
                    record_count=self.record_count,
                    byte_size=file_size,
                    sha256=digest,
                )
            else:
                self._cleanup_tmp()
        except Exception:
            self._cleanup_tmp()
            raise


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Stream-parse records from .jsonl, .jsonl.gz, or .jsonl.zst files."""
    path = Path(path)
    name_lower = path.name.lower()

    if name_lower.endswith(".zst"):
        if _zstd is not None:
            with open(path, "rb") as raw:
                dctx = _zstd.ZstdDecompressor()
                with dctx.stream_reader(raw) as reader:
                    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="strict")
                    for line_no, line in enumerate(text_stream, start=1):
                        stripped = line.strip()
                        if not stripped:
                            continue
                        yield line_no, json.loads(stripped)
            return
        zstd_bin = _find_zstd_cli()
        if zstd_bin:
            proc = subprocess.Popen(
                [zstd_bin, "-q", "-d", "-c", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None
            text_stream: Optional[io.TextIOWrapper] = None
            try:
                text_stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="strict")
                for line_no, line in enumerate(text_stream, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    yield line_no, json.loads(stripped)
            finally:
                if text_stream is not None:
                    try:
                        text_stream.close()
                    except Exception:
                        pass
                try:
                    proc.stdout.close()
                except Exception:
                    pass
                stderr = b""
                if proc.stderr is not None:
                    stderr = proc.stderr.read()
                    proc.stderr.close()
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(
                        f"zstd decompression failed for {path} (rc={rc}): "
                        f"{stderr.decode('utf-8', errors='replace')}"
                    )
            return
        raise RuntimeError(
            f"Cannot read {path}: neither Python 'zstandard' nor system 'zstd' CLI is available."
        )

    if name_lower.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                yield line_no, json.loads(stripped)
        return

    with open(path, "r", encoding="utf-8", errors="strict") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            yield line_no, json.loads(stripped)


def export_jsonl_to_parquet(jsonl_path: Path, parquet_path: Path, batch_size: int = 10000) -> Path:
    """Optionally export a JSONL corpus shard to Parquet when pyarrow is installed."""
    if not HAS_PYARROW:
        raise RuntimeError("pyarrow is not installed; Parquet export is optional.")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path_for(parquet_path)
    writer = None
    rows: List[Dict[str, Any]] = []
    try:
        for _, rec in iter_jsonl(jsonl_path):
            flat = dict(rec)
            # Serialize nested dicts cleanly as JSON strings for uniform Parquet schema
            for nested_key in ("structured", "quality_signals", "lineage"):
                if nested_key in flat and flat[nested_key] is not None:
                    flat[nested_key] = json.dumps(flat[nested_key], ensure_ascii=False)
            rows.append(flat)
            if len(rows) >= batch_size:
                table = _pa.Table.from_pylist(rows)
                if writer is None:
                    writer = _pq.ParquetWriter(tmp, table.schema, compression="zstd")
                writer.write_table(table)
                rows.clear()
        if rows:
            table = _pa.Table.from_pylist(rows)
            if writer is None:
                writer = _pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
        if writer is not None:
            writer.close()
            os.replace(tmp, parquet_path)
        else:
            # Empty dataset: create empty parquet file
            empty_table = _pa.Table.from_pydict({"id": _pa.array([], type=_pa.string())})
            _pq.write_table(empty_table, tmp)
            os.replace(tmp, parquet_path)
    except Exception:
        if writer is not None:
            writer.close()
        if tmp.exists():
            tmp.unlink()
        raise
    return parquet_path


def detect_git_commit(repo_dir: Path) -> Optional[str]:
    """Read HEAD commit hash from a git checkout safely without modifying the repo."""
    git_dir = repo_dir / ".git"
    if not git_dir.exists():
        return None
    if git_dir.is_file():
        # Worktree or submodule .git pointer file: "gitdir: <path>"
        try:
            first_line = git_dir.read_text(encoding="utf-8", errors="ignore").strip()
            if first_line.startswith("gitdir:"):
                rel = first_line.split(":", 1)[1].strip()
                git_dir = (repo_dir / rel).resolve()
        except OSError:
            return None

    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head_content = head_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None

    if head_content.startswith("ref:"):
        ref_name = head_content.split(":", 1)[1].strip()
        ref_file = git_dir / ref_name
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8", errors="ignore").strip() or None
        packed_refs = git_dir / "packed-refs"
        if packed_refs.is_file():
            try:
                for line in packed_refs.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_name:
                        return parts[0]
            except OSError:
                return None
        return None

    if re.fullmatch(r"[0-9a-fA-F]{7,40}", head_content):
        return head_content.lower()
    return None


def load_raw_provenance_commits(raw_dir: Path) -> Dict[str, str]:
    """Read optional `raw/<sid>/provenance.json` written by collectors to map repo_name -> commit_sha."""
    commits: Dict[str, str] = {}
    prov_path = raw_dir / "provenance.json"
    if not prov_path.is_file():
        return commits
    try:
        data = json.loads(prov_path.read_text(encoding="utf-8"))
    except Exception:
        return commits
    if isinstance(data, dict):
        top_commit = data.get("commit_sha") or data.get("commit")
        if isinstance(top_commit, str) and top_commit.strip():
            commits[""] = top_commit.strip()
        repos = data.get("repos")
        if isinstance(repos, list):
            for entry in repos:
                if not isinstance(entry, dict):
                    continue
                sha = entry.get("commit_sha") or entry.get("commit")
                rname = entry.get("repo_name") or entry.get("name") or ""
                if isinstance(sha, str) and sha.strip():
                    if rname:
                        commits[str(rname)] = sha.strip()
                    if "" not in commits:
                        commits[""] = sha.strip()
    return commits


def detect_git_commit_for_path(
    raw_dir: Path,
    file_path: Optional[Path] = None,
    *,
    cache: Optional[Dict[Path, Optional[str]]] = None,
    prov_commits: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Resolve git commit from `file_path`'s enclosing subrepo `.git`, `raw_dir/.git`, or `provenance.json`."""
    raw_dir = Path(raw_dir)
    if cache is None:
        cache = {}
    if prov_commits is None:
        prov_commits = load_raw_provenance_commits(raw_dir)

    if file_path is not None:
        cur = file_path.parent if file_path.is_file() or not file_path.exists() else file_path
        try:
            raw_resolved = raw_dir.resolve()
            cur_resolved = cur.resolve()
        except OSError:
            raw_resolved = raw_dir
            cur_resolved = cur

        probe = cur_resolved
        while True:
            if probe in cache:
                c = cache[probe]
                if c:
                    return c
            else:
                c = detect_git_commit(probe)
                cache[probe] = c
                if c:
                    return c
            if probe == raw_resolved or probe.parent == probe:
                break
            try:
                probe.relative_to(raw_resolved)
            except ValueError:
                break
            probe = probe.parent

        # Check subrepo name inside provenance.json
        try:
            rel_parts = file_path.resolve().relative_to(raw_resolved).parts
            if rel_parts and rel_parts[0] in prov_commits:
                return prov_commits[rel_parts[0]]
        except Exception:
            pass

    if raw_dir in cache:
        if cache[raw_dir]:
            return cache[raw_dir]
    else:
        c = detect_git_commit(raw_dir)
        cache[raw_dir] = c
        if c:
            return c

    # Check direct child subrepos if only 1 exists
    if raw_dir.is_dir():
        sub_commits: List[str] = []
        for child in sorted(raw_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                c = cache.get(child) if child in cache else detect_git_commit(child)
                cache[child] = c
                if c:
                    sub_commits.append(c)
        if len(sub_commits) == 1:
            return sub_commits[0]

    return prov_commits.get("")


def build_record(
    *,
    source_id: str,
    source_name: str,
    split_role: str,
    domain: str,
    subdomain: str,
    modality: str,
    language: str,
    license_name: str,
    stage_tag: str,
    text: str,
    quality_signals: Dict[str, Any],
    lineage: Dict[str, Any],
    structured: Optional[Dict[str, Any]] = None,
    chunk_index: int = 0,
    chunk_total: int = 1,
    parent_id: Optional[str] = None,
    record_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a schema-compliant unified AI4S corpus record."""
    if split_role not in SPLIT_ROLES:
        raise ValueError(f"Invalid split_role: {split_role!r}")
    if modality not in MODALITIES:
        raise ValueError(f"Invalid modality: {modality!r}")

    clean_source_id = source_id if _RE_SOURCE_ID.match(source_id) else slugify_source_id(source_id)
    digest = sha256_text(text)
    source_path = str(lineage.get("source_path") or "unknown")
    rid = record_id or make_record_id(clean_source_id, source_path, chunk_index, digest)

    full_lineage = {
        "source_url": str(lineage.get("source_url") or "local"),
        "source_path": source_path,
        "commit": lineage.get("commit"),
        "fetched_at": str(lineage.get("fetched_at") or utc_now_iso()),
        "raw_sha256": lineage.get("raw_sha256"),
        "cleaner_version": f"ai4s-corpus-pipeline/{PIPELINE_VERSION}",
        "chunk_index": int(chunk_index),
        "chunk_total": int(chunk_total),
        "parent_id": parent_id,
    }
    for k, v in lineage.items():
        if k not in full_lineage:
            full_lineage[k] = v

    return {
        "schema_version": SCHEMA_VERSION,
        "id": rid,
        "source_id": clean_source_id,
        "source_name": source_name,
        "split_role": split_role,
        "domain": domain,
        "subdomain": subdomain,
        "modality": modality,
        "language": language,
        "license": license_name or "UNKNOWN",
        "stage_tag": stage_tag,
        "text": text,
        "structured": structured,
        "char_count": len(text),
        "est_tokens": estimate_tokens(text, modality=modality),
        "sha256": digest,
        "quality_signals": quality_signals,
        "lineage": full_lineage,
    }


def write_provenance_manifest(
    output_dir: Path,
    *,
    stage: str,
    source_meta: Dict[str, Any],
    files: Sequence[Dict[str, Any]],
    counts: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write an atomic provenance.json manifest alongside cleaned/deduped/final shards."""
    manifest: Dict[str, Any] = {
        "manifest_type": "ai4s_provenance",
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "stage": stage,
        "generated_at": utc_now_iso(),
        "source": source_meta,
        "counts": counts,
        "files": list(files),
    }
    if extra:
        manifest["extra"] = extra
    return atomic_write_json(Path(output_dir) / "provenance.json", manifest)


def find_record_files(root_dir: Path) -> List[Path]:
    """Deterministically discover JSONL shard files beneath a stage split directory."""
    root_dir = Path(root_dir)
    if not root_dir.exists():
        return []
    found: List[Path] = []
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        name = p.name.lower()
        if name.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst")):
            found.append(p)
    return found


@dataclass
class SourceConfig:
    """Configuration describing one upstream corpus/dataset source to ingest."""

    source_id: str
    source_name: str
    split_role: str = "train_pretrain"
    domain: str = "quantum_computing"
    subdomain: str = "general"
    modality: str = "code"
    language: str = "python"
    license: str = "UNKNOWN"
    stage_tag: str = "stage_a_pretrain"
    source_url: str = "local"
    commit: Optional[str] = None
    fetched_at: str = field(default_factory=utc_now_iso)
    raw_path: Optional[str] = None
    ingestion_type: str = "auto"  # auto | repo | qasm | docs | notebook | structured
    license_tier: Optional[str] = None  # tier1_permissive | tier2_research | eval_isolated
    extra_options: Dict[str, Any] = field(default_factory=dict)

    def resolved_license_tier(self) -> str:
        if self.split_role == "eval_only_isolated":
            return "eval_isolated"
        return classify_license_tier(self.license, self.license_tier)

    def split_dir_name(self, *, tier_split: bool = False) -> str:
        if self.split_role == "eval_only_isolated":
            return "eval_isolated"
        if tier_split:
            tier = self.resolved_license_tier()
            return "train_tier1_permissive" if tier == "tier1_permissive" else "train_tier2_research"
        return "train"

    def resolve_raw_path(self, workspace: Path) -> Path:
        workspace = Path(workspace)
        if self.split_role == "eval_only_isolated":
            # STRICT: eval_only_isolated sources ONLY resolve under eval_isolated/ (never flat raw/<sid>!)
            candidates: List[Path] = []
            if self.raw_path:
                p = Path(self.raw_path)
                cand = p if p.is_absolute() else (workspace / p)
                if "eval_isolated" in cand.parts:
                    candidates.append(cand)
            candidates.append(workspace / "raw" / "eval_isolated" / self.source_id)
            for c in candidates:
                if c.exists():
                    return c
            return candidates[-1]

        # Training sources: check explicit raw_path first, then flat raw/<sid>, then nested buckets
        tier_bucket = self.split_dir_name(tier_split=True)
        train_candidates: List[Path] = []
        if self.raw_path:
            p = Path(self.raw_path)
            train_candidates.append(p if p.is_absolute() else (workspace / p))
        for rel_cand in (
            workspace / "raw" / self.source_id,
            workspace / "raw" / "train" / self.source_id,
            workspace / "raw" / tier_bucket / self.source_id,
            workspace / "raw" / "train_tier1_permissive" / self.source_id,
            workspace / "raw" / "train_tier2_research" / self.source_id,
            workspace / "raw" / "pending_review" / self.source_id,
        ):
            if rel_cand not in train_candidates:
                train_candidates.append(rel_cand)

        for c in train_candidates:
            if c.exists():
                return c
        return workspace / "raw" / self.source_id

    def to_meta_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


_TIER1_PERMISSIVE_RE = re.compile(
    r"^(?:mit|apache-2\.0(?:\s+with\s+llvm-exception)?|bsd-[23]-clause(?:-[a-z0-9]+)?|"
    r"cc-by-4\.0|cc0-1\.0|isc|unlicense|zlib|community-spec-1\.0|psfl)$",
    re.IGNORECASE,
)
_TIER2_RESTRICTED_RE = re.compile(
    r"(?:by-sa|sharealike|gpl|agpl|lgpl|mpl-2\.0|arxiv|per-paper|research|noncommercial|\bnc\b|\bnd\b|unknown|proprietary|all[_ -]rights[_ -]reserved|unspecified)",
    re.IGNORECASE,
)
_RE_PARENS = re.compile(r"\([^)]*\)")


def classify_license_tier(license_name: str, license_tier_hint: Optional[str] = None) -> str:
    """Classify a training source into `tier1_permissive` vs `tier2_research`.

    Strips parenthetical scope notes like `(Battelle Memorial Institute)`, `(data)`, `(tools)`,
    `(OpenQASM)`, `(QIR)` before checking permissive tokens while strictly gating copyleft,
    NC/ND, arXiv-default, proprietary, and UNKNOWN licenses into `tier2_research`.
    """
    if license_tier_hint:
        low_hint = license_tier_hint.lower()
        if "tier_1" in low_hint or "tier1" in low_hint or "permissive" in low_hint:
            return "tier1_permissive"
        if "tier_2" in low_hint or "tier2" in low_hint or "copyleft" in low_hint or "research" in low_hint:
            return "tier2_research"
    lic = (license_name or "UNKNOWN").strip()
    if not lic or _TIER2_RESTRICTED_RE.search(lic):
        return "tier2_research"
    # Strip parenthetical notes like `(data)`, `(Battelle Memorial Institute)`, `(OpenQASM)`
    stripped = _RE_PARENS.sub("", lic)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    # Split composite permissive expressions on `/`, `,`, `;`, `+`, `and`
    parts = [p.strip() for p in re.split(r"[/,;+]+|\band\b", stripped) if p.strip()]
    if parts and all(_TIER1_PERMISSIVE_RE.match(p) for p in parts):
        return "tier1_permissive"
    return "tier2_research"


def _normalize_modality(raw_modality: Optional[str], ingestion_type: str = "auto") -> str:
    if not raw_modality:
        if ingestion_type == "qasm":
            return "circuit_qasm"
        if ingestion_type == "docs":
            return "doc_markdown"
        if ingestion_type == "notebook":
            return "notebook"
        if ingestion_type == "structured":
            return "structured_data"
        return "code"
    val = raw_modality.lower().strip()
    if val in MODALITIES:
        return val
    if "qasm" in val or "circuit" in val:
        return "circuit_qasm"
    if "latex" in val or "paper" in val or "arxiv" in val or "pdf" in val:
        return "paper_latex"
    if "notebook" in val or "ipynb" in val:
        return "notebook"
    if "bench" in val or "qa" in val or "eval" in val:
        return "qa_benchmark"
    if "doc" in val or "markdown" in val or "rst" in val or "html" in val:
        return "doc_markdown"
    if "table" in val or "csv" in val or "json" in val or "struct" in val or "param" in val:
        return "structured_data"
    return "code"


def load_sources_config(
    sources_path: Optional[Path],
    workspace: Path,
    *,
    include_ambiguous: bool = False,
) -> List[SourceConfig]:
    """Load source definitions from a sources.json, notion_catalog.json, or raw/ auto-discovery."""
    sources: List[SourceConfig] = []

    if sources_path is not None:
        raw_obj = json.loads(Path(sources_path).read_text(encoding="utf-8"))
        entries: List[Dict[str, Any]] = []

        if isinstance(raw_obj, list):
            entries = raw_obj
        elif isinstance(raw_obj, dict):
            if "sources" in raw_obj and isinstance(raw_obj["sources"], list):
                entries = raw_obj["sources"]
            elif "entries" in raw_obj and isinstance(raw_obj["entries"], list):
                # Support catalog/notion_catalog.json format directly while excluding existing project data!
                for item in raw_obj["entries"]:
                    cls = str(item.get("classification") or "").lower()
                    if cls in ("excluded_existing_project", "excluded"):
                        continue
                    if cls == "ambiguous" and not include_ambiguous:
                        continue
                    entries.append(item)
            elif "included_train" in raw_obj or "included_eval_isolated" in raw_obj:
                for item in raw_obj.get("included_train", []):
                    item_copy = dict(item)
                    item_copy.setdefault("split_role", "train_pretrain")
                    entries.append(item_copy)
                for item in raw_obj.get("included_eval_isolated", []):
                    item_copy = dict(item)
                    item_copy["split_role"] = "eval_only_isolated"
                    entries.append(item_copy)

        for item in entries:
            cls = str(item.get("classification") or "").lower()
            if cls in ("excluded_existing_project", "excluded"):
                continue

            split_role = item.get("split_role")
            if not split_role:
                if cls == "included_eval_isolated" or item.get("never_mix_into_training"):
                    split_role = "eval_only_isolated"
                else:
                    split_role = "train_pretrain"

            name = str(item.get("source_name") or item.get("name") or item.get("title") or "unknown")
            sid = str(item.get("source_id") or slugify_source_id(name))
            ing_type = str(item.get("ingestion_type") or "auto").lower()
            modality = _normalize_modality(
                item.get("modality") or item.get("format") or item.get("data_format"),
                ingestion_type=ing_type,
            )
            default_stage = "eval_isolated" if split_role == "eval_only_isolated" else "stage_a_pretrain"

            extra_opts = dict(item.get("extra_options") or {})
            nprops = item.get("notion_properties")
            if isinstance(nprops, dict) and nprops.get("功能分类"):
                extra_opts.setdefault("functional_category", str(nprops["功能分类"]))
            if item.get("never_mix_into_training") is not None:
                extra_opts.setdefault("never_mix_into_training", bool(item["never_mix_into_training"]))

            raw_path = item.get("raw_path") or item.get("target_subdir")
            sources.append(
                SourceConfig(
                    source_id=slugify_source_id(sid),
                    source_name=name,
                    split_role=split_role,
                    domain=str(item.get("domain") or "quantum_computing"),
                    subdomain=str(item.get("subdomain") or "general"),
                    modality=modality,
                    language=str(item.get("language") or "python"),
                    license=str(item.get("license") or "UNKNOWN"),
                    stage_tag=str(item.get("stage_tag") or default_stage),
                    source_url=str(
                        item.get("source_url")
                        or item.get("download_url")
                        or item.get("url")
                        or "local"
                    ),
                    commit=item.get("commit"),
                    fetched_at=str(item.get("fetched_at") or utc_now_iso()),
                    raw_path=raw_path,
                    ingestion_type=ing_type,
                    license_tier=item.get("license_tier"),
                    extra_options=extra_opts,
                )
            )
        return sources

    # Auto-discover under workspace/raw/{<sid>,train/<sid>,train_tier1_permissive/<sid>,train_tier2_research/<sid>,eval_isolated/<sid>}
    reserved_raw_subdirs = {
        "train",
        "train_tier1_permissive",
        "train_tier2_research",
        "eval_isolated",
        "pending_review",
    }
    discovered_ids: Set[str] = set()

    def _register_dir(child: Path, default_role: str, default_tier: Optional[str], force_eval: bool) -> None:
        meta_file = child / "source_meta.json"
        prov_file = child / "provenance.json"
        meta: Dict[str, Any] = {}
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        elif prov_file.is_file():
            try:
                prov = json.loads(prov_file.read_text(encoding="utf-8"))
                if isinstance(prov, dict):
                    meta = prov
            except Exception:
                meta = {}
        sid = slugify_source_id(str(meta.get("source_id") or child.name))
        if sid in discovered_ids:
            return
        discovered_ids.add(sid)
        split_role = "eval_only_isolated" if force_eval else str(meta.get("split_role") or default_role)
        sources.append(
            SourceConfig(
                source_id=sid,
                source_name=str(meta.get("source_name") or child.name),
                split_role=split_role,
                domain=str(meta.get("domain") or "quantum_computing"),
                subdomain=str(meta.get("subdomain") or "general"),
                modality=_normalize_modality(meta.get("modality")),
                language=str(meta.get("language") or "python"),
                license=str(meta.get("license") or "UNKNOWN"),
                stage_tag=str(
                    meta.get("stage_tag")
                    or ("eval_isolated" if split_role == "eval_only_isolated" else "stage_a_pretrain")
                ),
                source_url=str(meta.get("source_url") or "local"),
                commit=meta.get("commit") or meta.get("commit_sha"),
                fetched_at=str(meta.get("fetched_at") or utc_now_iso()),
                raw_path=str(child),
                ingestion_type=str(meta.get("ingestion_type") or "auto"),
                license_tier=meta.get("license_tier") or default_tier,
                extra_options=dict(meta.get("extra_options") or {}),
            )
        )

    for split_dir, default_role, default_tier in (
        ("eval_isolated", "eval_only_isolated", "eval_isolated"),
        ("train", "train_pretrain", None),
        ("train_tier1_permissive", "train_pretrain", "tier1_permissive"),
        ("train_tier2_research", "train_pretrain", "tier2_research"),
        ("pending_review", "train_pretrain", "tier2_research"),
    ):
        base = workspace / "raw" / split_dir
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            _register_dir(child, default_role, default_tier, force_eval=(split_dir == "eval_isolated"))

    # Also support flat `raw/<source_id>/` layout used by Wave 2 collectors
    raw_root = workspace / "raw"
    if raw_root.is_dir():
        for child in sorted(raw_root.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name in reserved_raw_subdirs:
                continue
            _register_dir(child, "train_pretrain", None, force_eval=False)

    return sources
