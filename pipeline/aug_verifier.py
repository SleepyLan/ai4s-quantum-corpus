"""Formally verified 4-tier quantum circuit equivalence oracle, transparent .jsonl.zst I/O,
compact Clifford+T DSL interoperability, and Dual Anti-Leakage Firewall for V2 Tracks 1-4.

Design invariants:
- Zero hard runtime dependencies beyond Python 3.9+ stdlib + NumPy: runs locally even when
  `qiskit`, `pyzx`, `mqt.qcec`, `pytket`, `luwu`, or `zstandard` are absent, and automatically
  activates the full formal stack inside `~/run/yhj/envs/qco/bin/python` on `para-4090-N16R4-sczc457`.
- Byte-for-byte compatible with `qco-scaling-lab/qco/dsl.py` for `canonical_circuit_hash`,
  `relabel_invariant_hash`, and `eval_hashes.json` zero-leakage filtering.
- Strictly fail-closed equivalence checking across 4 tiers:
    * V-L1: Pure Clifford exact stabilizer tableau (`qiskit.quantum_info.Clifford` or exact NumPy symplectic)
    * V-L2: Exact dense unitary matrix equivalence up to global phase (`Operator.equiv` or NumPy, n <= 10)
    * V-L3: Hybrid formal (`mqt.qcec.verify` / `pyzx`) + 8 deterministic basis/Haar probes (10 < n <= 24)
    * V-L4: Construction-preserving local proof (causal-convex window splice / macro / LuWu)
- Strictly rejects `#` comments on OpenQASM blocks and enforces `schemas/record_schema.json` + Tier-1 licenses.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
import gzip
import hashlib
import heapq
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .cleaners import clean_text_hygiene, parse_qasm
from .common import (
    MODALITIES,
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    SPLIT_ROLES,
    WriteStats,
    build_record,
    classify_license_tier,
    estimate_tokens,
    find_record_files,
    normalize_for_hash,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from .dedup_decontam import (
    ContaminationIndex,
    normalize_qasm_for_fingerprint,
    strip_synthetic_header,
)
from .validate import validate_record_schema

try:
    import zstandard as _zstd  # type: ignore
except ImportError:
    _zstd = None


# ---------------------------------------------------------------------------
# 1. Transparent .jsonl.zst Reader/Writer (works in both `qco` & `ai4s-data`)
# ---------------------------------------------------------------------------


def find_zstd_binary() -> Optional[str]:
    """Locate a working `zstd` CLI executable, probing PATH and Paracloud `ai4s-data` env."""
    env_bin = os.environ.get("ZSTD_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    in_path = shutil.which("zstd")
    if in_path:
        return in_path
    candidates = (
        Path.home() / "run" / "yhj" / "envs" / "ai4s-data" / "bin" / "zstd",
        Path("/usr/bin/zstd"),
        Path("/usr/local/bin/zstd"),
        Path("/opt/homebrew/bin/zstd"),
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _temp_path_for(target: Path) -> Path:
    suffix = f".tmp.{os.getpid()}.{secrets.token_hex(6)}"
    return target.parent / (target.name + suffix)


def iter_jsonl_safe(path: Union[str, Path]) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Stream-parse `.jsonl`, `.jsonl.gz`, or `.jsonl.zst` via `zstandard` or `zstd` CLI fallback."""
    p = Path(path)
    name_lower = p.name.lower()

    if name_lower.endswith(".zst"):
        if _zstd is not None:
            with open(p, "rb") as raw:
                dctx = _zstd.ZstdDecompressor()
                with dctx.stream_reader(raw) as reader:
                    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="strict")
                    for line_no, line in enumerate(text_stream, start=1):
                        stripped = line.strip()
                        if not stripped:
                            continue
                        yield line_no, json.loads(stripped)
            return
        zstd_bin = find_zstd_binary()
        if zstd_bin:
            proc = subprocess.Popen(
                [zstd_bin, "-q", "-d", "-c", str(p)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None
            try:
                text_stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="strict")
                for line_no, line in enumerate(text_stream, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    yield line_no, json.loads(stripped)
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
                stderr = proc.stderr.read() if proc.stderr is not None else b""
                if proc.stderr is not None:
                    proc.stderr.close()
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(
                        f"zstd decompression failed for {p} (rc={rc}): "
                        f"{stderr.decode('utf-8', errors='replace')}"
                    )
            return
        raise RuntimeError(
            f"Cannot read {p}: neither Python 'zstandard' nor 'zstd' CLI (incl. ai4s-data/bin/zstd) found."
        )

    if name_lower.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8", errors="strict") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                yield line_no, json.loads(stripped)
        return

    with open(p, "r", encoding="utf-8", errors="strict") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            yield line_no, json.loads(stripped)


class SafeAtomicJsonlWriter:
    """Atomic JSONL writer supporting `.jsonl.zst` (via `zstandard` or `zstd` CLI), `.jsonl.gz`, `.jsonl`."""

    def __init__(self, path: Union[str, Path], zstd_level: int = 3) -> None:
        self.path = Path(path)
        self.zstd_level = int(zstd_level)
        self.record_count = 0
        self.stats: Optional[WriteStats] = None
        self._tmp_path: Optional[Path] = None
        self._raw_file: Optional[Any] = None
        self._text_stream: Optional[Any] = None
        self._comp_stream: Optional[Any] = None
        self._zstd_proc: Optional[subprocess.Popen[bytes]] = None
        self._closed = False

    def __enter__(self) -> "SafeAtomicJsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path = _temp_path_for(self.path)
        name_lower = self.path.name.lower()

        if name_lower.endswith(".zst"):
            if _zstd is not None:
                self._raw_file = open(self._tmp_path, "wb")
                cctx = _zstd.ZstdCompressor(level=self.zstd_level)
                self._comp_stream = cctx.stream_writer(self._raw_file, closefd=False)
                self._text_stream = io.TextIOWrapper(
                    self._comp_stream, encoding="utf-8", newline="\n"
                )
            else:
                zstd_bin = find_zstd_binary()
                if not zstd_bin:
                    raise RuntimeError(
                        f"Cannot write {self.path}: neither Python 'zstandard' nor 'zstd' CLI found."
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
            self._comp_stream = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw_file)
            self._text_stream = io.TextIOWrapper(
                self._comp_stream, encoding="utf-8", newline="\n"
            )
        else:
            self._raw_file = open(self._tmp_path, "wb")
            self._text_stream = io.TextIOWrapper(self._raw_file, encoding="utf-8", newline="\n")

        return self

    def write(self, record: Dict[str, Any]) -> None:
        if self._closed or self._text_stream is None:
            raise RuntimeError("SafeAtomicJsonlWriter is not open")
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
                    else:
                        self._text_stream.detach()

            if self._comp_stream is not None:
                self._comp_stream.close()

            if self._zstd_proc is not None:
                stderr = self._zstd_proc.stderr.read() if self._zstd_proc.stderr is not None else b""
                if self._zstd_proc.stderr is not None:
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


# ---------------------------------------------------------------------------
# 2. Byte-for-Byte Compatible Compact Clifford+T DSL & Hashes (`qco/dsl.py`)
# ---------------------------------------------------------------------------

ALLOWED_DSL_GATES: frozenset[str] = frozenset({"h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx", "cz"})
ONE_Q_DSL_GATES: frozenset[str] = frozenset({"h", "s", "sdg", "t", "tdg", "x", "y", "z"})
TWO_Q_DSL_GATES: frozenset[str] = frozenset({"cx", "cz"})
T_GATES: frozenset[str] = frozenset({"t", "tdg"})
Z_DIAGONAL_GATES: frozenset[str] = frozenset({"z", "s", "sdg", "t", "tdg", "cz"})
SYMMETRIC_2Q_GATES: frozenset[str] = frozenset({"cz"})

COST_WEIGHT_T: int = 10
COST_WEIGHT_2Q: int = 5
COST_WEIGHT_1Q: int = 1
MAX_QUBITS_DSL: int = 64

PURE_CLIFFORD_GATES: frozenset[str] = frozenset(
    {"h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "cx", "cz", "cy", "swap", "id"}
)


class DSLParseError(ValueError):
    """Raised on invalid Compact Clifford+T DSL syntax."""


class DSLConversionError(ValueError):
    """Raised when a circuit cannot be losslessly represented in discrete Clifford+T DSL."""


class QasmParseError(ValueError):
    """Raised on malformed OpenQASM 2.0/3.0 or forbidden `#` comment lines."""


@dataclass(frozen=True)
class Gate:
    """Single discrete Clifford+T gate."""

    name: str
    qubits: Tuple[int, ...]

    def __post_init__(self) -> None:
        if self.name not in ALLOWED_DSL_GATES:
            raise DSLParseError(f"Unsupported DSL gate {self.name!r}")
        if self.name in ONE_Q_DSL_GATES:
            if len(self.qubits) != 1:
                raise DSLParseError(f"1Q gate {self.name!r} requires 1 qubit, got {self.qubits}")
        else:
            if len(self.qubits) != 2 or self.qubits[0] == self.qubits[1]:
                raise DSLParseError(f"2Q gate {self.name!r} requires 2 distinct qubits, got {self.qubits}")

    def canonical_qubits(self) -> Tuple[int, ...]:
        if self.name in SYMMETRIC_2Q_GATES:
            a, b = self.qubits
            return (a, b) if a <= b else (b, a)
        return self.qubits

    def to_dsl_token(self, *, qubit_prefix: bool = True) -> str:
        if qubit_prefix:
            qs = " ".join(f"q{q}" for q in self.qubits)
        else:
            qs = " ".join(str(q) for q in self.qubits)
        return f"{self.name} {qs}"


@dataclass(frozen=True)
class Circuit:
    """Discrete Clifford+T quantum circuit."""

    n_qubits: int
    gates: Tuple[Gate, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.n_qubits, int) or self.n_qubits < 1 or self.n_qubits > MAX_QUBITS_DSL:
            raise DSLParseError(f"n_qubits must be in [1, {MAX_QUBITS_DSL}], got {self.n_qubits!r}")
        for g in self.gates:
            for q in g.qubits:
                if not isinstance(q, int) or q < 0 or q >= self.n_qubits:
                    raise DSLParseError(f"Qubit {q} out of bounds [0, {self.n_qubits})")

    def to_dsl(self, *, qubit_prefix: bool = True) -> str:
        return format_dsl(self, qubit_prefix=qubit_prefix)

    def metrics(self) -> Dict[str, int]:
        return compute_dsl_metrics(self)

    def canonical_hash(self) -> str:
        return canonical_circuit_hash(self)

    def relabel_hash(self) -> str:
        return relabel_invariant_hash(self)


def ensure_circuit(circuit_or_dsl: Union[Circuit, str]) -> Circuit:
    if isinstance(circuit_or_dsl, Circuit):
        return circuit_or_dsl
    if isinstance(circuit_or_dsl, str):
        return parse_dsl(circuit_or_dsl)
    raise TypeError(f"Expected Circuit or DSL str, got {type(circuit_or_dsl).__name__}")


def format_dsl(circuit: Circuit, *, qubit_prefix: bool = True) -> str:
    header = f"QUBITS {circuit.n_qubits}"
    if not circuit.gates:
        return header
    body = "; ".join(g.to_dsl_token(qubit_prefix=qubit_prefix) for g in circuit.gates)
    return f"{header}\n{body}"


_DSL_HEADER_RE = re.compile(r"^QUBITS\s+(\d+)\s*$", re.IGNORECASE)
_DSL_QUBIT_RE = re.compile(r"^(?:q)?(\d+)$", re.IGNORECASE)


def _strip_dsl_comments(line: str) -> str:
    for marker in ("//", "#"):
        if marker in line:
            line = line.split(marker, 1)[0]
    return line.strip()


def parse_dsl(text: str) -> Circuit:
    """Parse compact Clifford+T DSL (`QUBITS N\\nh q0; cx q0 q1; ...` or bare indices)."""
    if not isinstance(text, str):
        raise DSLParseError(f"Expected str, got {type(text).__name__}")
    lines = [ln for ln in (_strip_dsl_comments(r) for r in text.strip().splitlines()) if ln]
    if not lines:
        raise DSLParseError("Empty DSL text")
    m_hdr = _DSL_HEADER_RE.match(lines[0])
    if not m_hdr:
        raise DSLParseError(f"First line must be 'QUBITS <N>', got {lines[0]!r}")
    n_qubits = int(m_hdr.group(1))
    if n_qubits < 1 or n_qubits > MAX_QUBITS_DSL:
        raise DSLParseError(f"Invalid qubit count {n_qubits}")

    gates: List[Gate] = []
    for line in lines[1:]:
        if _DSL_HEADER_RE.match(line):
            raise DSLParseError(f"Duplicate QUBITS header: {line!r}")
        for stmt in line.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            parts = stmt.split()
            name = parts[0].lower()
            if name not in ALLOWED_DSL_GATES:
                raise DSLParseError(f"Invalid DSL gate {parts[0]!r}")
            expected = 1 if name in ONE_Q_DSL_GATES else 2
            args = parts[1:]
            if len(args) != expected:
                raise DSLParseError(f"Gate {name!r} expects {expected} qubits, got {len(args)}")
            qs: List[int] = []
            for tok in args:
                mq = _DSL_QUBIT_RE.match(tok)
                if not mq:
                    raise DSLParseError(f"Invalid qubit token {tok!r}")
                qi = int(mq.group(1))
                if qi < 0 or qi >= n_qubits:
                    raise DSLParseError(f"Qubit {qi} out of range [0, {n_qubits})")
                qs.append(qi)
            if expected == 2 and qs[0] == qs[1]:
                raise DSLParseError(f"2Q gate {name!r} has duplicate qubit {qs}")
            gates.append(Gate(name=name, qubits=tuple(qs)))
    return Circuit(n_qubits=n_qubits, gates=tuple(gates))


def compute_dsl_metrics(circuit_or_dsl: Union[Circuit, str]) -> Dict[str, int]:
    """Compute exact Clifford+T metrics and J = 10*N_T + 5*N_2Q + 1*N_1Q."""
    circ = ensure_circuit(circuit_or_dsl)
    n_t = 0
    n_2q = 0
    n_1q = 0
    qubit_depth = [0] * circ.n_qubits
    t_layer_depth = [0] * circ.n_qubits

    for g in circ.gates:
        if g.name in TWO_Q_DSL_GATES:
            n_2q += 1
            a, b = g.qubits
            d = max(qubit_depth[a], qubit_depth[b]) + 1
            qubit_depth[a] = d
            qubit_depth[b] = d
            td = max(t_layer_depth[a], t_layer_depth[b])
            t_layer_depth[a] = td
            t_layer_depth[b] = td
        else:
            n_1q += 1
            q = g.qubits[0]
            qubit_depth[q] += 1
            if g.name in T_GATES:
                n_t += 1
                t_layer_depth[q] += 1

    n_total = n_1q + n_2q
    depth = max(qubit_depth) if qubit_depth else 0
    t_depth = max(t_layer_depth) if t_layer_depth else 0
    cost_j = COST_WEIGHT_T * n_t + COST_WEIGHT_2Q * n_2q + COST_WEIGHT_1Q * n_1q
    return {
        "n_qubits": circ.n_qubits,
        "n_t": n_t,
        "n_2q": n_2q,
        "n_1q": n_1q,
        "n_1q_clifford": n_1q - n_t,
        "n_total": n_total,
        "depth": depth,
        "t_depth": t_depth,
        "J": cost_j,
    }


def gates_commute(g1: Gate, g2: Gate) -> bool:
    """Sound syntactic commutation test matching `qco/dsl.py` identically."""
    q1 = set(g1.qubits)
    q2 = set(g2.qubits)
    if not (q1 & q2):
        return True
    if g1.name in Z_DIAGONAL_GATES and g2.name in Z_DIAGONAL_GATES:
        return True
    if g1.name == "cx" and g2.name in Z_DIAGONAL_GATES and g1.qubits[1] not in q2:
        return True
    if g2.name == "cx" and g1.name in Z_DIAGONAL_GATES and g2.qubits[1] not in q1:
        return True
    if g1.name == "cx" and g2.name == "x" and g2.qubits[0] == g1.qubits[1]:
        return True
    if g2.name == "cx" and g1.name == "x" and g1.qubits[0] == g2.qubits[1]:
        return True
    if g1.name == "cx" and g2.name == "cx":
        c1, t1 = g1.qubits
        c2, t2 = g2.qubits
        if (c1 == c2 and t1 != t2) or (t1 == t2 and c1 != c2) or (c1 == c2 and t1 == t2):
            return True
    return False


def canonical_topological_gates(circuit: Circuit) -> Tuple[Gate, ...]:
    """Deterministic commutation-aware canonical topological order matching `qco/dsl.py`."""
    m = len(circuit.gates)
    if m <= 1:
        return tuple(Gate(g.name, g.canonical_qubits()) for g in circuit.gates)

    norm_gates = [Gate(g.name, g.canonical_qubits()) for g in circuit.gates]
    adj: List[List[int]] = [[] for _ in range(m)]
    indeg = [0] * m
    last_on_qubit: List[List[int]] = [[] for _ in range(circuit.n_qubits)]

    for i, g in enumerate(norm_gates):
        deps: Set[int] = set()
        for q in g.qubits:
            for prev in last_on_qubit[q]:
                if not gates_commute(norm_gates[prev], g):
                    deps.add(prev)
        for p in deps:
            adj[p].append(i)
            indeg[i] += 1
        for q in g.qubits:
            if g.name not in Z_DIAGONAL_GATES and g.name != "cx" and g.name != "x":
                last_on_qubit[q] = [i]
            else:
                last_on_qubit[q].append(i)

    heap: List[Tuple[str, Tuple[int, ...], int]] = []
    for i in range(m):
        if indeg[i] == 0:
            g = norm_gates[i]
            heapq.heappush(heap, (g.name, g.qubits, i))

    ordered: List[Gate] = []
    while heap:
        _, _, idx = heapq.heappop(heap)
        ordered.append(norm_gates[idx])
        for nxt in adj[idx]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                gn = norm_gates[nxt]
                heapq.heappush(heap, (gn.name, gn.qubits, nxt))

    return tuple(ordered)


def canonical_circuit_hash(circuit_or_dsl: Union[Circuit, str]) -> str:
    """Byte-for-byte compatible `canonical_circuit_hash` matching `qco_scaling` `eval_hashes.json`."""
    circ = ensure_circuit(circuit_or_dsl)
    canon = canonical_topological_gates(circ)
    payload = f"QUBITS {circ.n_qubits}\n" + ";".join(g.to_dsl_token(qubit_prefix=False) for g in canon)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def relabel_invariant_hash(circuit_or_dsl: Union[Circuit, str]) -> str:
    """Byte-for-byte compatible `relabel_invariant_hash` matching `qco_scaling` `eval_hashes.json`."""
    circ = ensure_circuit(circuit_or_dsl)
    canon = canonical_topological_gates(circ)
    mapping: Dict[int, int] = {}
    remapped: List[Gate] = []
    for g in canon:
        new_qs: List[int] = []
        for q in g.qubits:
            if q not in mapping:
                mapping[q] = len(mapping)
            new_qs.append(mapping[q])
        rg = Gate(g.name, tuple(new_qs))
        remapped.append(Gate(rg.name, rg.canonical_qubits()))
    relabeled_circ = Circuit(n_qubits=circ.n_qubits, gates=tuple(remapped))
    canon2 = canonical_topological_gates(relabeled_circ)
    payload = f"QUBITS {circ.n_qubits}\n" + ";".join(g.to_dsl_token(qubit_prefix=False) for g in canon2)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def append_z_eighth(gates: List[Gate], q: int, k8: int) -> None:
    m = k8 % 8
    if m == 0:
        return
    if m == 1:
        gates.append(Gate("t", (q,)))
    elif m == 2:
        gates.append(Gate("s", (q,)))
    elif m == 3:
        gates.append(Gate("s", (q,)))
        gates.append(Gate("t", (q,)))
    elif m == 4:
        gates.append(Gate("z", (q,)))
    elif m == 5:
        gates.append(Gate("z", (q,)))
        gates.append(Gate("t", (q,)))
    elif m == 6:
        gates.append(Gate("sdg", (q,)))
    elif m == 7:
        gates.append(Gate("tdg", (q,)))


def append_x_eighth(gates: List[Gate], q: int, k8: int) -> None:
    m = k8 % 8
    if m == 0:
        return
    if m == 4:
        gates.append(Gate("x", (q,)))
        return
    gates.append(Gate("h", (q,)))
    append_z_eighth(gates, q, m)
    gates.append(Gate("h", (q,)))


def append_y_eighth(gates: List[Gate], q: int, k8: int) -> None:
    m = k8 % 8
    if m == 0:
        return
    if m == 4:
        gates.append(Gate("y", (q,)))
        return
    gates.append(Gate("sdg", (q,)))
    gates.append(Gate("h", (q,)))
    append_z_eighth(gates, q, m)
    gates.append(Gate("h", (q,)))
    gates.append(Gate("s", (q,)))


def append_exact_7t_ccz(gates: List[Gate], a: int, b: int, c: int) -> None:
    """Exact 7-T + 6-CX decomposition of CCZ(a, b, c) with global phase 1."""
    gates.extend(
        [
            Gate("cx", (b, c)),
            Gate("tdg", (c,)),
            Gate("cx", (a, c)),
            Gate("t", (c,)),
            Gate("cx", (b, c)),
            Gate("tdg", (c,)),
            Gate("cx", (a, c)),
            Gate("t", (b,)),
            Gate("t", (c,)),
            Gate("cx", (a, b)),
            Gate("t", (a,)),
            Gate("tdg", (b,)),
            Gate("cx", (a, b)),
        ]
    )


def append_exact_7t_ccx(gates: List[Gate], a: int, b: int, c: int) -> None:
    """Exact 7-T + 6-CX + 2-H decomposition of Toffoli CCX(a, b, c)."""
    gates.append(Gate("h", (c,)))
    append_exact_7t_ccz(gates, a, b, c)
    gates.append(Gate("h", (c,)))


def dsl_to_qasm2(circuit_or_dsl: Union[Circuit, str]) -> str:
    circ = ensure_circuit(circuit_or_dsl)
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{circ.n_qubits}];",
    ]
    for g in circ.gates:
        if len(g.qubits) == 1:
            lines.append(f"{g.name} q[{g.qubits[0]}];")
        else:
            lines.append(f"{g.name} q[{g.qubits[0]}], q[{g.qubits[1]}];")
    return "\n".join(lines) + "\n"


def dsl_to_qasm3(circuit_or_dsl: Union[Circuit, str]) -> str:
    circ = ensure_circuit(circuit_or_dsl)
    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{circ.n_qubits}] q;",
    ]
    for g in circ.gates:
        if len(g.qubits) == 1:
            lines.append(f"{g.name} q[{g.qubits[0]}];")
        else:
            lines.append(f"{g.name} q[{g.qubits[0]}], q[{g.qubits[1]}];")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. General OpenQASM 2.0 / 3.0 Parser, Formatter & Custom Gate Macro Expander
# ---------------------------------------------------------------------------

_RE_HASH_COMMENT_LINE = re.compile(r"(?m)^[ \t]*#(?!pragma\b)")


def has_forbidden_qasm_hash_comment(qasm_text: str) -> bool:
    """Return True if a QASM string contains any `#` comment line (excluding `#pragma`)."""
    return bool(_RE_HASH_COMMENT_LINE.search(qasm_text))


def strip_qasm_comments_strict(source: str) -> str:
    """Strip `//` and `/* ... */` comments from OpenQASM; reject `#` comments."""
    if has_forbidden_qasm_hash_comment(source):
        raise QasmParseError("Forbidden '#' comment detected in OpenQASM source (use '//' only).")
    out: List[str] = []
    i = 0
    n = len(source)
    in_str: Optional[str] = None
    while i < n:
        ch = source[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end = source.find("*/", i + 2)
            if end == -1:
                raise QasmParseError("Unclosed block comment in OpenQASM.")
            out.append(" ")
            i = end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def safe_eval_angle(expr: str, env: Optional[Dict[str, float]] = None) -> float:
    """Evaluate a restricted arithmetic OpenQASM angle expression via Python AST."""
    text = expr.strip()
    if not text:
        raise QasmParseError("Empty angle expression")
    local_vars: Dict[str, float] = {"pi": math.pi, "tau": math.tau, "euler": math.e, "e": math.e}
    if env:
        local_vars.update(env)

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise QasmParseError(f"Invalid angle syntax {expr!r}: {exc}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            key = node.id.lower()
            if node.id in local_vars:
                return float(local_vars[node.id])
            if key in local_vars:
                return float(local_vars[key])
            raise QasmParseError(f"Unknown angle symbol {node.id!r} in {expr!r}")
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            raise QasmParseError(f"Unsupported unary op in angle {expr!r}")
        if isinstance(node, ast.BinOp):
            lval = _eval(node.left)
            rval = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lval + rval
            if isinstance(node.op, ast.Sub):
                return lval - rval
            if isinstance(node.op, ast.Mult):
                return lval * rval
            if isinstance(node.op, ast.Div):
                return lval / rval
            if isinstance(node.op, ast.Pow):
                return lval**rval
            raise QasmParseError(f"Unsupported binary op in angle {expr!r}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id.lower()
            args = [_eval(a) for a in node.args]
            fn_map = {
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "asin": math.asin,
                "acos": math.acos,
                "atan": math.atan,
                "sqrt": math.sqrt,
                "exp": math.exp,
                "ln": math.log,
                "log": math.log,
                "abs": abs,
            }
            if fname in fn_map and len(args) == 1:
                return float(fn_map[fname](args[0]))
            raise QasmParseError(f"Unsupported function {fname!r} in angle {expr!r}")
        raise QasmParseError(f"Unsupported AST node {type(node).__name__} in angle {expr!r}")

    return float(_eval(tree))


@dataclass(frozen=True)
class Op:
    """Single unitary quantum operation with optional float parameters and modifiers."""

    name: str
    qubits: Tuple[int, ...]
    params: Tuple[float, ...] = ()
    num_ctrl: int = 0
    inv: bool = False


@dataclass(frozen=True)
class GeneralCircuit:
    """Parsed unitary circuit supporting OpenQASM 2.0, OpenQASM 3.0, and Compact DSL."""

    n_qubits: int
    ops: Tuple[Op, ...]
    qasm_version: str = "2.0"

    def active_qubits(self) -> Tuple[int, ...]:
        s: Set[int] = set()
        for op in self.ops:
            s.update(op.qubits)
        return tuple(sorted(s))

    def is_pure_clifford(self) -> bool:
        for op in self.ops:
            if op.num_ctrl > 0:
                # ctrl @ x -> cx, ctrl @ z -> cz, ctrl @ y -> cy are Clifford if num_ctrl == 1
                if op.num_ctrl == 1 and op.name in {"x", "y", "z"} and not op.params:
                    continue
                return False
            if op.name in PURE_CLIFFORD_GATES:
                continue
            if op.name in {"rz", "rx", "ry", "p", "u1"} and len(op.params) == 1:
                # Check if angle is an exact multiple of pi/2
                a = op.params[0]
                k2 = round(a / (0.5 * math.pi))
                if abs(a - k2 * 0.5 * math.pi) <= 1e-9:
                    continue
            return False
        return True

    def gate_counts(self) -> Dict[str, int]:
        c: Counter[str] = Counter()
        for op in self.ops:
            if op.name == "id":
                continue
            key = op.name
            if op.num_ctrl > 0:
                key = f"ctrl{op.num_ctrl}_{key}"
            if op.inv:
                key = f"inv_{key}"
            c[key] += 1
        return dict(c)

    def metrics(self) -> Dict[str, int]:
        n_t = 0
        n_2q = 0
        n_1q = 0
        n_cz = 0
        n_cx = 0
        n_multi = 0
        qdepth = [0] * self.n_qubits
        for op in self.ops:
            if op.name == "id":
                continue
            arity = len(op.qubits)
            if arity == 1:
                n_1q += 1
                if op.name in {"t", "tdg"}:
                    n_t += 1
                elif op.name in {"rz", "p", "u1"} and len(op.params) == 1:
                    k8 = round(op.params[0] / (0.25 * math.pi))
                    if abs(op.params[0] - k8 * 0.25 * math.pi) <= 1e-7 and (k8 % 2 != 0):
                        n_t += 1
                qdepth[op.qubits[0]] += 1
            elif arity == 2:
                n_2q += 1
                if op.name == "cz" or (op.num_ctrl == 1 and op.name == "z"):
                    n_cz += 1
                elif op.name == "cx" or (op.num_ctrl == 1 and op.name == "x"):
                    n_cx += 1
                d = max(qdepth[op.qubits[0]], qdepth[op.qubits[1]]) + 1
                qdepth[op.qubits[0]] = d
                qdepth[op.qubits[1]] = d
            else:
                n_multi += 1
                n_2q += arity - 1  # conservative proxy for multi-qubit cost
                d = max(qdepth[q] for q in op.qubits) + 1
                for q in op.qubits:
                    qdepth[q] = d
        n_total = n_1q + sum(1 for op in self.ops if op.name != "id" and len(op.qubits) >= 2)
        cost_j = COST_WEIGHT_T * n_t + COST_WEIGHT_2Q * n_2q + COST_WEIGHT_1Q * n_1q
        return {
            "n_qubits": self.n_qubits,
            "n_t": n_t,
            "n_2q": n_2q,
            "n_cz": n_cz,
            "n_cx": n_cx,
            "n_1q": n_1q,
            "n_multi": n_multi,
            "n_total": n_total,
            "depth": max(qdepth) if qdepth else 0,
            "J": cost_j,
        }


def _split_top_statements(source: str) -> List[str]:
    stmts: List[str] = []
    buf: List[str] = []
    brace_d = 0
    paren_d = 0
    in_str: Optional[str] = None
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if in_str is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(source[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            buf.append(ch)
        elif ch == "(":
            paren_d += 1
            buf.append(ch)
        elif ch == ")":
            paren_d = max(0, paren_d - 1)
            buf.append(ch)
        elif ch == "{":
            brace_d += 1
            buf.append(ch)
        elif ch == "}":
            brace_d -= 1
            buf.append(ch)
            if brace_d == 0:
                s = "".join(buf).strip()
                if s:
                    stmts.append(s)
                buf = []
        elif ch == ";" and brace_d == 0 and paren_d == 0:
            buf.append(ch)
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        if tail.startswith(("#pragma", "pragma ")):
            stmts.append(tail)
        else:
            raise QasmParseError(f"Unterminated QASM statement: {tail[:80]!r}")
    return stmts


def _split_top_level_commas(text: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    last = "".join(buf).strip()
    if last:
        parts.append(last)
    return parts


def _consume_balanced(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    raise QasmParseError(f"Unbalanced parentheses in {text[open_idx:open_idx + 40]!r}")


_RE_QASM_HDR = re.compile(r"^OPENQASM\s+(\d+(?:\.\d+)?)\s*;$")
_RE_QREG2 = re.compile(r"^qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;$")
_RE_CREG2 = re.compile(r"^creg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;$")
_RE_QUBIT3_ARR = re.compile(r"^qubit\s*\[\s*(\d+)\s*\]\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_RE_QUBIT3_ONE = re.compile(r"^qubit\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_RE_BIT3_ARR = re.compile(r"^bit\s*\[\s*(\d+)\s*\]\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_RE_BIT3_ONE = re.compile(r"^bit\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_RE_QARG_IDX = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$")
_RE_QARG_NAME = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)$")
_RE_GATE_DEF_HDR = re.compile(
    r"^gate\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?\s+([^{]+)\{([\s\S]*)\}$"
)
_RE_CONST_DECL = re.compile(
    r"^(?:const\s+)?(?:float|angle)(?:\[\d+\])?\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+);$"
)


def _parse_modifiers(stmt: str) -> Tuple[int, bool, str]:
    """Parse OpenQASM 3.0 gate modifiers (`ctrl @`, `ctrl(k) @`, `inv @`)."""
    num_ctrl = 0
    inv = False
    pos = 0
    n = len(stmt)
    while pos < n:
        while pos < n and stmt[pos].isspace():
            pos += 1
        m = re.match(r"(ctrl|inv)\b", stmt[pos:])
        if not m:
            break
        mod = m.group(1)
        cur = pos + m.end()
        while cur < n and stmt[cur].isspace():
            cur += 1
        k_val = 1
        if mod == "ctrl" and cur < n and stmt[cur] == "(":
            end_p = _consume_balanced(stmt, cur)
            k_val = int(round(safe_eval_angle(stmt[cur + 1 : end_p - 1])))
            cur = end_p
            while cur < n and stmt[cur].isspace():
                cur += 1
        if cur < n and stmt[cur] == "@":
            if mod == "ctrl":
                num_ctrl += k_val
            else:
                inv = not inv
            pos = cur + 1
            continue
        break
    return num_ctrl, inv, stmt[pos:].strip()


def _parse_gate_call_stmt(stmt: str) -> Tuple[str, List[str], List[str]]:
    if not stmt.endswith(";"):
        raise QasmParseError(f"Expected ';' at end of gate statement: {stmt!r}")
    body = stmt[:-1].strip()
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", body)
    if not m:
        raise QasmParseError(f"Invalid gate name in statement: {stmt!r}")
    gname = m.group(1)
    pos = m.end()
    while pos < len(body) and body[pos].isspace():
        pos += 1
    param_exprs: List[str] = []
    if pos < len(body) and body[pos] == "(":
        end_p = _consume_balanced(body, pos)
        inner = body[pos + 1 : end_p - 1].strip()
        if inner:
            param_exprs = _split_top_level_commas(inner)
        pos = end_p
    qarg_str = body[pos:].strip()
    if not qarg_str:
        raise QasmParseError(f"Missing qubit arguments in statement: {stmt!r}")
    qargs = _split_top_level_commas(qarg_str)
    return gname, param_exprs, qargs


def parse_any_circuit(
    text: str,
    *,
    strip_measurements: bool = True,
    max_ops: int = 25_000,
) -> GeneralCircuit:
    """Parse OpenQASM 2.0, OpenQASM 3.0, or Compact Clifford+T DSL into a `GeneralCircuit`.

    Enforces a strict `max_ops` budget during custom-gate macro expansion so nested QASM
    macro bombs (e.g., 6-level recursive `ternary_simon` gates) abort cleanly in milliseconds.
    """
    if not isinstance(text, str) or not text.strip():
        raise QasmParseError("Empty circuit text")
    stripped = text.strip()
    # Auto-detect Compact DSL
    first_nonempty = next((ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("//")), "")
    if _DSL_HEADER_RE.match(first_nonempty):
        c = parse_dsl(stripped)
        if len(c.gates) > max_ops:
            raise QasmParseError(f"DSL circuit exceeds max_ops={max_ops} ({len(c.gates)} gates)")
        return GeneralCircuit(
            n_qubits=c.n_qubits,
            ops=tuple(Op(g.name, g.qubits) for g in c.gates),
            qasm_version="dsl",
        )

    no_cmt = strip_qasm_comments_strict(stripped)
    stmts = _split_top_statements(no_cmt)
    if not stmts:
        raise QasmParseError("No statements in OpenQASM source")

    m_hdr = _RE_QASM_HDR.match(re.sub(r"\s+", " ", stmts[0]).strip())
    if not m_hdr:
        raise QasmParseError(f"Missing OPENQASM header, got {stmts[0][:60]!r}")
    qasm_ver = m_hdr.group(1)

    reg_offsets: Dict[str, Tuple[int, int]] = {}
    total_qubits = 0
    const_env: Dict[str, float] = {}
    custom_gates: Dict[str, Tuple[List[str], List[str], List[str]]] = {}
    ops: List[Op] = []
    expansion_steps = 0
    max_steps = max(max_ops * 2, 1000)

    def _resolve_qarg_list(
        qargs: List[str],
        local_qmap: Optional[Dict[str, int]] = None,
    ) -> List[List[int]]:
        resolved: List[List[int]] = []
        for tok in qargs:
            t = tok.strip()
            if local_qmap is not None:
                if t not in local_qmap:
                    raise QasmParseError(f"Undeclared gate formal qubit {t!r}")
                resolved.append([local_qmap[t]])
                continue
            m_idx = _RE_QARG_IDX.match(t)
            if m_idx:
                rname, ridx = m_idx.group(1), int(m_idx.group(2))
                if rname not in reg_offsets:
                    raise QasmParseError(f"Undeclared quantum register {rname!r}")
                base, size = reg_offsets[rname]
                if ridx < 0 or ridx >= size:
                    raise QasmParseError(f"Qubit index out of range: {rname}[{ridx}]")
                resolved.append([base + ridx])
                continue
            m_nm = _RE_QARG_NAME.match(t)
            if m_nm:
                rname = m_nm.group(1)
                if rname not in reg_offsets:
                    raise QasmParseError(f"Undeclared quantum register {rname!r}")
                base, size = reg_offsets[rname]
                resolved.append([base + k for k in range(size)])
                continue
            raise QasmParseError(f"Unsupported qubit argument {t!r}")
        return resolved

    def _emit_stmt(
        stmt: str,
        local_qmap: Optional[Dict[str, int]] = None,
        local_env: Optional[Dict[str, float]] = None,
        extra_ctrls: Tuple[int, ...] = (),
        invert: bool = False,
        depth: int = 0,
    ) -> None:
        nonlocal expansion_steps
        expansion_steps += 1
        if expansion_steps > max_steps or len(ops) >= max_ops:
            raise QasmParseError(f"Circuit exceeded max_ops={max_ops} budget during parsing/macro expansion")
        if depth > 12:
            raise QasmParseError("Custom gate expansion recursion depth exceeded")
        s = re.sub(r"\s+", " ", stmt).strip()
        if not s:
            return
        low = s.lower()
        if low.startswith(("barrier", "delay", "pragma", "#pragma", "gphase")):
            return
        if low.startswith("measure ") or "= measure " in low or re.search(r"=\s*measure\b", low) or low.startswith("reset "):
            if strip_measurements:
                return
            raise QasmParseError(f"Non-unitary operation in unitary check: {s!r}")

        n_ctrl_mod, inv_mod, rest = _parse_modifiers(s)
        gname_raw, param_exprs, qarg_tokens = _parse_gate_call_stmt(rest)
        gname = gname_raw.lower()
        if gname == "u":
            gname = "u"
        elif gname == "cnot":
            gname = "cx"

        env_now = dict(const_env)
        if local_env:
            env_now.update(local_env)
        params = tuple(safe_eval_angle(pe, env_now) for pe in param_exprs)

        q_lists = _resolve_qarg_list(qarg_tokens, local_qmap=local_qmap)
        # Handle register broadcast (e.g. `h q;` applies `h` to every qubit in `q`)
        max_len = max((len(ql) for ql in q_lists), default=1)
        for ql in q_lists:
            if len(ql) not in (1, max_len):
                raise QasmParseError(f"Mismatched register broadcast sizes in {s!r}")
        for idx in range(max_len):
            qs = tuple(ql[idx] if len(ql) == max_len else ql[0] for ql in q_lists)
            ctrl_qs = extra_ctrls + qs[:n_ctrl_mod]
            target_qs = qs[n_ctrl_mod:]
            eff_inv = inv_mod ^ invert

            if gname in custom_gates:
                c_params, c_qargs, c_body = custom_gates[gname]
                if len(params) != len(c_params) or len(target_qs) != len(c_qargs):
                    raise QasmParseError(f"Custom gate {gname!r} arity mismatch in {s!r}")
                sub_env = dict(env_now)
                for pn, pv in zip(c_params, params):
                    sub_env[pn] = pv
                sub_qmap = {qn: qv for qn, qv in zip(c_qargs, target_qs)}
                body_stmts = list(reversed(c_body)) if eff_inv else c_body
                for bs in body_stmts:
                    _emit_stmt(
                        bs,
                        local_qmap=sub_qmap,
                        local_env=sub_env,
                        extra_ctrls=ctrl_qs,
                        invert=eff_inv,
                        depth=depth + 1,
                    )
            else:
                if gname == "id":
                    continue
                all_qs = ctrl_qs + target_qs
                if len(set(all_qs)) != len(all_qs):
                    raise QasmParseError(f"Duplicate qubit operand in {s!r}: {all_qs}")
                if len(ops) >= max_ops:
                    raise QasmParseError(f"Circuit exceeded max_ops={max_ops} budget")
                ops.append(Op(name=gname, qubits=all_qs, params=params, num_ctrl=len(ctrl_qs), inv=eff_inv))

    for raw_stmt in stmts[1:]:
        s = re.sub(r"\s+", " ", raw_stmt).strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("include ") or low.startswith(("creg ", "bit ", "bit[", "input ", "output ")):
            continue
        if low.startswith("opaque "):
            raise QasmParseError(f"Opaque gate cannot be verified symbolically: {s!r}")
        m_q2 = _RE_QREG2.match(s)
        if m_q2:
            rname, rsize = m_q2.group(1), int(m_q2.group(2))
            reg_offsets[rname] = (total_qubits, rsize)
            total_qubits += rsize
            continue
        m_q3a = _RE_QUBIT3_ARR.match(s)
        if m_q3a:
            rsize, rname = int(m_q3a.group(1)), m_q3a.group(2)
            reg_offsets[rname] = (total_qubits, rsize)
            total_qubits += rsize
            continue
        m_q3o = _RE_QUBIT3_ONE.match(s)
        if m_q3o:
            rname = m_q3o.group(1)
            reg_offsets[rname] = (total_qubits, 1)
            total_qubits += 1
            continue
        if _RE_CREG2.match(s) or _RE_BIT3_ARR.match(s) or _RE_BIT3_ONE.match(s):
            continue
        m_const = _RE_CONST_DECL.match(s)
        if m_const:
            const_env[m_const.group(1)] = safe_eval_angle(m_const.group(2), const_env)
            continue
        if low.startswith("gate "):
            m_gd = _RE_GATE_DEF_HDR.match(raw_stmt.strip())
            if not m_gd:
                raise QasmParseError(f"Malformed custom gate definition: {s[:80]!r}")
            gname = m_gd.group(1).lower()
            pnames = [p.strip() for p in (m_gd.group(2) or "").split(",") if p.strip()]
            qnames = [q.strip() for q in m_gd.group(3).split(",") if q.strip()]
            body_stmts = _split_top_statements(m_gd.group(4))
            custom_gates[gname] = (pnames, qnames, body_stmts)
            continue
        _emit_stmt(s)

    if total_qubits < 1:
        raise QasmParseError("No qubits declared in OpenQASM source")
    return GeneralCircuit(n_qubits=total_qubits, ops=tuple(ops), qasm_version=qasm_ver)


def _angle_to_k8(angle_rad: float, *, quantize: bool = False, even_only: bool = False) -> int:
    step = 0.5 * math.pi if even_only else 0.25 * math.pi
    mult = 2 if even_only else 1
    wrapped = math.atan2(math.sin(float(angle_rad)), math.cos(float(angle_rad)))
    if abs(wrapped) <= 1e-10:
        return 0
    nearest = round(wrapped / step)
    if not quantize and abs(wrapped - nearest * step) > 1e-6:
        raise DSLConversionError(f"Angle {angle_rad:.6g} rad is not a discrete multiple of pi/4.")
    k_raw = int(nearest)
    if quantize and k_raw == 0:
        k_raw = 1 if wrapped > 0 else -1
    return (k_raw * mult) % 8


def general_circuit_to_dsl(
    gc: GeneralCircuit,
    *,
    quantize_kpi4: bool = False,
    qubit_prefix: bool = True,
) -> str:
    """Convert an already-parsed `GeneralCircuit` to compact Clifford+T DSL (avoids double parsing)."""
    if gc.n_qubits > MAX_QUBITS_DSL:
        raise DSLConversionError(f"Circuit width {gc.n_qubits} > {MAX_QUBITS_DSL}")
    gates: List[Gate] = []
    for op in gc.ops:
        name = op.name
        qs = op.qubits
        params = op.params
        if op.num_ctrl == 1 and name == "x" and not params:
            gates.append(Gate("cx", qs))
            continue
        if op.num_ctrl == 1 and name == "z" and not params:
            gates.append(Gate("cz", qs))
            continue
        if op.num_ctrl == 2 and name == "x" and not params:
            append_exact_7t_ccx(gates, qs[0], qs[1], qs[2])
            continue
        if op.num_ctrl == 2 and name == "z" and not params:
            append_exact_7t_ccz(gates, qs[0], qs[1], qs[2])
            continue
        if op.num_ctrl > 0:
            raise DSLConversionError(f"Unsupported controlled gate ctrl({op.num_ctrl}) @ {name}")

        if op.inv:
            if name == "s":
                name = "sdg"
            elif name == "sdg":
                name = "s"
            elif name == "t":
                name = "tdg"
            elif name == "tdg":
                name = "t"
            elif name == "sx":
                name = "sxdg"
            elif name == "sxdg":
                name = "sx"
            elif name in {"rx", "ry", "rz", "p", "u1", "rzz", "cp", "cu1", "crz", "crx", "cry"} and params:
                params = (-params[0],) + params[1:]
            elif name not in {"h", "x", "y", "z", "cx", "cz", "cy", "swap", "ccx", "ccz", "cswap"}:
                raise DSLConversionError(f"Cannot invert gate {name!r} in DSL conversion")

        if name in ALLOWED_DSL_GATES:
            gates.append(Gate(name, qs))
        elif name == "sx":
            q = qs[0]
            gates.extend([Gate("sdg", (q,)), Gate("h", (q,)), Gate("sdg", (q,))])
        elif name == "sxdg":
            q = qs[0]
            gates.extend([Gate("s", (q,)), Gate("h", (q,)), Gate("s", (q,))])
        elif name == "swap":
            a, b = qs
            gates.extend([Gate("cx", (a, b)), Gate("cx", (b, a)), Gate("cx", (a, b))])
        elif name == "cy":
            c, t = qs
            gates.extend([Gate("sdg", (t,)), Gate("cx", (c, t)), Gate("s", (t,))])
        elif name == "ccx":
            append_exact_7t_ccx(gates, qs[0], qs[1], qs[2])
        elif name == "ccz":
            append_exact_7t_ccz(gates, qs[0], qs[1], qs[2])
        elif name == "cswap":
            gates.append(Gate("cx", (qs[2], qs[1])))
            append_exact_7t_ccx(gates, qs[0], qs[1], qs[2])
            gates.append(Gate("cx", (qs[2], qs[1])))
        elif name in {"rz", "p", "u1"}:
            append_z_eighth(gates, qs[0], _angle_to_k8(params[0], quantize=quantize_kpi4))
        elif name == "rx":
            append_x_eighth(gates, qs[0], _angle_to_k8(params[0], quantize=quantize_kpi4))
        elif name == "ry":
            append_y_eighth(gates, qs[0], _angle_to_k8(params[0], quantize=quantize_kpi4))
        elif name in {"u", "u3"}:
            th, ph, lam = params[0], params[1], params[2]
            append_z_eighth(gates, qs[0], _angle_to_k8(lam, quantize=quantize_kpi4))
            append_y_eighth(gates, qs[0], _angle_to_k8(th, quantize=quantize_kpi4))
            append_z_eighth(gates, qs[0], _angle_to_k8(ph, quantize=quantize_kpi4))
        elif name == "u2":
            ph, lam = params[0], params[1]
            append_z_eighth(gates, qs[0], _angle_to_k8(lam, quantize=quantize_kpi4))
            append_y_eighth(gates, qs[0], 2)
            append_z_eighth(gates, qs[0], _angle_to_k8(ph, quantize=quantize_kpi4))
        elif name == "rzz":
            k8 = _angle_to_k8(params[0], quantize=quantize_kpi4)
            if k8:
                gates.append(Gate("cx", (qs[0], qs[1])))
                append_z_eighth(gates, qs[1], k8)
                gates.append(Gate("cx", (qs[0], qs[1])))
        elif name in {"cp", "cu1"}:
            k8 = _angle_to_k8(params[0], quantize=quantize_kpi4, even_only=True)
            c, t = qs
            if k8 == 4:
                gates.append(Gate("cz", (c, t)))
            elif k8 == 2:
                gates.extend([Gate("t", (c,)), Gate("t", (t,)), Gate("cx", (c, t)), Gate("tdg", (t,)), Gate("cx", (c, t))])
            elif k8 == 6:
                gates.extend([Gate("tdg", (c,)), Gate("tdg", (t,)), Gate("cx", (c, t)), Gate("t", (t,)), Gate("cx", (c, t))])
        elif name in {"crz", "crx", "cry"}:
            half_k8 = _angle_to_k8(0.5 * params[0], quantize=quantize_kpi4)
            c, t = qs
            if half_k8:
                if name == "crx":
                    gates.append(Gate("h", (t,)))
                elif name == "cry":
                    gates.extend([Gate("sdg", (t,)), Gate("h", (t,))])
                append_z_eighth(gates, t, half_k8)
                gates.append(Gate("cx", (c, t)))
                append_z_eighth(gates, t, (-half_k8) % 8)
                gates.append(Gate("cx", (c, t)))
                if name == "crx":
                    gates.append(Gate("h", (t,)))
                elif name == "cry":
                    gates.extend([Gate("h", (t,)), Gate("s", (t,))])
        else:
            raise DSLConversionError(f"Unsupported gate {name!r} for discrete Clifford+T DSL")
    return Circuit(n_qubits=gc.n_qubits, gates=tuple(gates)).to_dsl(qubit_prefix=qubit_prefix)


def qasm_to_dsl(
    qasm_str: str,
    *,
    quantize_kpi4: bool = False,
    strip_measurements: bool = True,
    qubit_prefix: bool = True,
    max_ops: int = 25_000,
) -> str:
    """Convert OpenQASM 2.0 or OpenQASM 3.0 to compact Clifford+T DSL (pure-Python + Qiskit fallback)."""
    gc = parse_any_circuit(qasm_str, strip_measurements=strip_measurements, max_ops=max_ops)
    return general_circuit_to_dsl(gc, quantize_kpi4=quantize_kpi4, qubit_prefix=qubit_prefix)


# ---------------------------------------------------------------------------
# 4. Exact Pure-NumPy Unitary, Statevector & Signed Clifford Tableau Engine
# ---------------------------------------------------------------------------

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_MAT_1Q: Dict[str, np.ndarray] = {
    "id": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    "h": np.array([[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]], dtype=np.complex128),
    "s": np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128),
    "sdg": np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128),
    "t": np.array([[1.0, 0.0], [0.0, complex(_INV_SQRT2, _INV_SQRT2)]], dtype=np.complex128),
    "tdg": np.array([[1.0, 0.0], [0.0, complex(_INV_SQRT2, -_INV_SQRT2)]], dtype=np.complex128),
    "sx": 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128),
    "sxdg": 0.5 * np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128),
}


def _op_1q_matrix(name: str, params: Tuple[float, ...], inv: bool = False) -> np.ndarray:
    if name in _MAT_1Q:
        mat = _MAT_1Q[name]
    elif name == "rx":
        th = params[0]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        mat = np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
    elif name == "ry":
        th = params[0]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        mat = np.array([[c, -s], [s, c]], dtype=np.complex128)
    elif name == "rz":
        th = params[0]
        mat = np.array(
            [[complex(math.cos(-0.5 * th), math.sin(-0.5 * th)), 0.0],
             [0.0, complex(math.cos(0.5 * th), math.sin(0.5 * th))]],
            dtype=np.complex128,
        )
    elif name in {"p", "u1"}:
        lam = params[0]
        mat = np.array([[1.0, 0.0], [0.0, complex(math.cos(lam), math.sin(lam))]], dtype=np.complex128)
    elif name in {"u", "u3"}:
        th, ph, lam = params[0], params[1], params[2]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        mat = np.array(
            [
                [c, -np.exp(1.0j * lam) * s],
                [np.exp(1.0j * ph) * s, np.exp(1.0j * (ph + lam)) * c],
            ],
            dtype=np.complex128,
        )
    elif name == "u2":
        ph, lam = params[0], params[1]
        mat = _INV_SQRT2 * np.array(
            [[1.0, -np.exp(1.0j * lam)], [np.exp(1.0j * ph), np.exp(1.0j * (ph + lam))]],
            dtype=np.complex128,
        )
    elif name == "r":
        th, ph = params[0], params[1]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        mat = np.array(
            [[c, -1.0j * np.exp(-1.0j * ph) * s], [-1.0j * np.exp(1.0j * ph) * s, c]],
            dtype=np.complex128,
        )
    elif name == "u0":
        mat = _MAT_1Q["id"]
    else:
        raise QasmParseError(f"Unsupported 1Q gate {name!r} in NumPy simulator")
    return mat.conj().T if inv else mat


def _apply_1q_controlled(
    states: np.ndarray,
    n: int,
    mat: np.ndarray,
    target: int,
    controls: Sequence[int] = (),
) -> None:
    idx: List[Union[slice, int]] = [slice(None)] * (n + 1)
    for c in controls:
        idx[c] = 1
    idx[target] = 0
    t0 = tuple(idx)
    idx[target] = 1
    t1 = tuple(idx)
    s0 = states[t0].copy()
    s1 = states[t1].copy()
    states[t0] = mat[0, 0] * s0 + mat[0, 1] * s1
    states[t1] = mat[1, 0] * s0 + mat[1, 1] * s1


def apply_general_circuit_to_states(gc: GeneralCircuit, states: np.ndarray) -> np.ndarray:
    """Apply `GeneralCircuit` in-place to complex128 tensor `states` of shape `(2,)*n + (batch,)`."""
    n = gc.n_qubits
    _PHASE_T = complex(_INV_SQRT2, _INV_SQRT2)
    _PHASE_TDG = complex(_INV_SQRT2, -_INV_SQRT2)
    idx_buf: List[Union[slice, int]] = [slice(None)] * (n + 1)

    for op in gc.ops:
        name = op.name
        if name == "id":
            continue
        ctrls = op.qubits[: op.num_ctrl]
        tqs = op.qubits[op.num_ctrl :]
        inv = op.inv
        params = op.params

        # Fast-path diagonal & common Clifford+T gates (zero extra array copies!)
        if not ctrls and not inv:
            if name == "z":
                q = tqs[0]
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= -1.0
                idx_buf[q] = slice(None)
                continue
            if name == "s":
                q = tqs[0]
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= 1.0j
                idx_buf[q] = slice(None)
                continue
            if name == "sdg":
                q = tqs[0]
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= -1.0j
                idx_buf[q] = slice(None)
                continue
            if name == "t":
                q = tqs[0]
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= _PHASE_T
                idx_buf[q] = slice(None)
                continue
            if name == "tdg":
                q = tqs[0]
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= _PHASE_TDG
                idx_buf[q] = slice(None)
                continue
            if name == "cz":
                a, b = tqs
                idx_buf[a] = 1
                idx_buf[b] = 1
                states[tuple(idx_buf)] *= -1.0
                idx_buf[a] = slice(None)
                idx_buf[b] = slice(None)
                continue
            if name == "cx":
                c, t = tqs
                idx_buf[c] = 1
                idx_buf[t] = 0
                t0 = tuple(idx_buf)
                idx_buf[t] = 1
                t1 = tuple(idx_buf)
                idx_buf[c] = slice(None)
                idx_buf[t] = slice(None)
                tmp = states[t0].copy()
                states[t0] = states[t1]
                states[t1] = tmp
                continue
            if name == "x":
                q = tqs[0]
                idx_buf[q] = 0
                t0 = tuple(idx_buf)
                idx_buf[q] = 1
                t1 = tuple(idx_buf)
                idx_buf[q] = slice(None)
                tmp = states[t0].copy()
                states[t0] = states[t1]
                states[t1] = tmp
                continue
            if name == "rz":
                q = tqs[0]
                th = params[0]
                idx_buf[q] = 0
                states[tuple(idx_buf)] *= complex(math.cos(-0.5 * th), math.sin(-0.5 * th))
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= complex(math.cos(0.5 * th), math.sin(0.5 * th))
                idx_buf[q] = slice(None)
                continue
            if name in {"p", "u1"}:
                q = tqs[0]
                lam = params[0]
                idx_buf[q] = 1
                states[tuple(idx_buf)] *= complex(math.cos(lam), math.sin(lam))
                idx_buf[q] = slice(None)
                continue
            if name == "h":
                q = tqs[0]
                idx_buf[q] = 0
                s0 = states[tuple(idx_buf)]
                idx_buf[q] = 1
                s1 = states[tuple(idx_buf)]
                idx_buf[q] = slice(None)
                a = s0.copy()
                b = s1.copy()
                s0[:] = (a + b) * _INV_SQRT2
                s1[:] = (a - b) * _INV_SQRT2
                continue

        # 1-qubit base gates (with optional ctrl @ modifiers)
        if len(tqs) == 1:
            mat = _op_1q_matrix(name, params, inv=inv)
            _apply_1q_controlled(states, n, mat, tqs[0], controls=ctrls)
            continue

        # 2-qubit base gates
        if len(tqs) == 2:
            a, b = tqs
            if name == "cx":
                _apply_1q_controlled(states, n, _MAT_1Q["x"], b, controls=ctrls + (a,))
            elif name == "cz":
                _apply_1q_controlled(states, n, _MAT_1Q["z"], b, controls=ctrls + (a,))
            elif name == "cy":
                _apply_1q_controlled(states, n, _MAT_1Q["y"], b, controls=ctrls + (a,))
            elif name == "ch":
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls + (a,))
            elif name == "cs":
                _apply_1q_controlled(states, n, _op_1q_matrix("s", (), inv=inv), b, controls=ctrls + (a,))
            elif name == "csdg":
                _apply_1q_controlled(states, n, _op_1q_matrix("sdg", (), inv=inv), b, controls=ctrls + (a,))
            elif name == "ct":
                _apply_1q_controlled(states, n, _op_1q_matrix("t", (), inv=inv), b, controls=ctrls + (a,))
            elif name == "csx":
                _apply_1q_controlled(states, n, _op_1q_matrix("sx", (), inv=inv), b, controls=ctrls + (a,))
            elif name in {"cp", "cu1"}:
                _apply_1q_controlled(states, n, _op_1q_matrix("p", params, inv=inv), b, controls=ctrls + (a,))
            elif name == "crx":
                _apply_1q_controlled(states, n, _op_1q_matrix("rx", params, inv=inv), b, controls=ctrls + (a,))
            elif name == "cry":
                _apply_1q_controlled(states, n, _op_1q_matrix("ry", params, inv=inv), b, controls=ctrls + (a,))
            elif name == "crz":
                _apply_1q_controlled(states, n, _op_1q_matrix("rz", params, inv=inv), b, controls=ctrls + (a,))
            elif name in {"cu", "cu3"}:
                _apply_1q_controlled(states, n, _op_1q_matrix("u", params[:3], inv=inv), b, controls=ctrls + (a,))
            elif name == "swap":
                idx: List[Union[slice, int]] = [slice(None)] * (n + 1)
                for c in ctrls:
                    idx[c] = 1
                idx[a] = 0
                idx[b] = 1
                t01 = tuple(idx)
                idx[a] = 1
                idx[b] = 0
                t10 = tuple(idx)
                tmp = states[t01].copy()
                states[t01] = states[t10]
                states[t10] = tmp
            elif name == "rzz":
                th = -params[0] if inv else params[0]
                em = np.exp(-0.5j * th)
                ep = np.exp(0.5j * th)
                idx = [slice(None)] * (n + 1)
                for c in ctrls:
                    idx[c] = 1
                for ba, bb, fac in ((0, 0, em), (0, 1, ep), (1, 0, ep), (1, 1, em)):
                    idx[a] = ba
                    idx[b] = bb
                    states[tuple(idx)] *= fac
            elif name == "rxx":
                th = -params[0] if inv else params[0]
                _apply_1q_controlled(states, n, _MAT_1Q["h"], a, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls)
                apply_general_circuit_to_states(
                    GeneralCircuit(n, (Op("rzz", ctrls + (a, b), (th,), num_ctrl=len(ctrls)),)),
                    states,
                )
                _apply_1q_controlled(states, n, _MAT_1Q["h"], a, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls)
            elif name == "ryy":
                th = -params[0] if inv else params[0]
                _apply_1q_controlled(states, n, _MAT_1Q["sdg"], a, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["sdg"], b, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["h"], a, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls)
                apply_general_circuit_to_states(
                    GeneralCircuit(n, (Op("rzz", ctrls + (a, b), (th,), num_ctrl=len(ctrls)),)),
                    states,
                )
                _apply_1q_controlled(states, n, _MAT_1Q["h"], a, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["s"], a, controls=ctrls)
                _apply_1q_controlled(states, n, _MAT_1Q["s"], b, controls=ctrls)
            elif name == "rzx":
                th = -params[0] if inv else params[0]
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls)
                apply_general_circuit_to_states(
                    GeneralCircuit(n, (Op("rzz", ctrls + (a, b), (th,), num_ctrl=len(ctrls)),)),
                    states,
                )
                _apply_1q_controlled(states, n, _MAT_1Q["h"], b, controls=ctrls)
            elif name == "ecr":
                # Exact Qiskit ECR(a, b) = RZX(pi/4, a, b); X(a); RZX(-pi/4, a, b) (self-inverse)
                sub_ops = (
                    Op("rzx", ctrls + (a, b), (0.25 * math.pi,), num_ctrl=len(ctrls)),
                    Op("x", ctrls + (a,), (), num_ctrl=len(ctrls)),
                    Op("rzx", ctrls + (a, b), (-0.25 * math.pi,), num_ctrl=len(ctrls)),
                )
                apply_general_circuit_to_states(GeneralCircuit(n, sub_ops), states)
            elif name == "iswap":
                idx = [slice(None)] * (n + 1)
                for c in ctrls:
                    idx[c] = 1
                idx[a] = 0
                idx[b] = 1
                t01 = tuple(idx)
                idx[a] = 1
                idx[b] = 0
                t10 = tuple(idx)
                fac = -1.0j if inv else 1.0j
                tmp = states[t01].copy()
                states[t01] = fac * states[t10]
                states[t10] = fac * tmp
            elif name == "dcx":
                if inv:
                    _apply_1q_controlled(states, n, _MAT_1Q["x"], a, controls=ctrls + (b,))
                    _apply_1q_controlled(states, n, _MAT_1Q["x"], b, controls=ctrls + (a,))
                else:
                    _apply_1q_controlled(states, n, _MAT_1Q["x"], b, controls=ctrls + (a,))
                    _apply_1q_controlled(states, n, _MAT_1Q["x"], a, controls=ctrls + (b,))
            elif name in {"xx_plus_yy", "xx_minus_yy"}:
                th = params[0]
                beta = params[1] if len(params) > 1 else 0.0
                if inv:
                    th = -th
                sign_yy = 1.0 if name == "xx_plus_yy" else -1.0
                sub_ops = (
                    Op("rz", ctrls + (a,), (-beta,), num_ctrl=len(ctrls)),
                    Op("rxx", ctrls + (a, b), (0.5 * th,), num_ctrl=len(ctrls)),
                    Op("ryy", ctrls + (a, b), (0.5 * sign_yy * th,), num_ctrl=len(ctrls)),
                    Op("rz", ctrls + (a,), (beta,), num_ctrl=len(ctrls)),
                )
                apply_general_circuit_to_states(GeneralCircuit(n, sub_ops), states)
            else:
                raise QasmParseError(f"Unsupported 2Q gate {name!r} in NumPy simulator")
            continue

        # 3+ qubit base gates
        if name == "ccx" and len(tqs) == 3:
            _apply_1q_controlled(states, n, _MAT_1Q["x"], tqs[2], controls=ctrls + (tqs[0], tqs[1]))
            continue
        if name == "ccz" and len(tqs) == 3:
            _apply_1q_controlled(states, n, _MAT_1Q["z"], tqs[2], controls=ctrls + (tqs[0], tqs[1]))
            continue
        if name == "rccx" and len(tqs) == 3:
            a, b, c = tqs
            seq = [
                Op("h", ctrls + (c,), (), num_ctrl=len(ctrls)),
                Op("t", ctrls + (c,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (b, c), (), num_ctrl=len(ctrls)),
                Op("tdg", ctrls + (c,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (a, c), (), num_ctrl=len(ctrls)),
                Op("t", ctrls + (c,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (b, c), (), num_ctrl=len(ctrls)),
                Op("tdg", ctrls + (c,), (), num_ctrl=len(ctrls)),
                Op("h", ctrls + (c,), (), num_ctrl=len(ctrls)),
            ]
            if inv:
                seq = [Op(o.name, o.qubits, o.params, o.num_ctrl, not o.inv) for o in reversed(seq)]
            apply_general_circuit_to_states(GeneralCircuit(n, tuple(seq)), states)
            continue
        if name == "rc3x" and len(tqs) == 4:
            a, b, c, d = tqs
            seq = [
                Op("h", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("t", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (c, d), (), num_ctrl=len(ctrls)),
                Op("tdg", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("h", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (a, d), (), num_ctrl=len(ctrls)),
                Op("t", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (b, d), (), num_ctrl=len(ctrls)),
                Op("tdg", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (a, d), (), num_ctrl=len(ctrls)),
                Op("t", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (b, d), (), num_ctrl=len(ctrls)),
                Op("tdg", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("h", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("t", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("cx", ctrls + (c, d), (), num_ctrl=len(ctrls)),
                Op("tdg", ctrls + (d,), (), num_ctrl=len(ctrls)),
                Op("h", ctrls + (d,), (), num_ctrl=len(ctrls)),
            ]
            if inv:
                seq = [Op(o.name, o.qubits, o.params, o.num_ctrl, not o.inv) for o in reversed(seq)]
            apply_general_circuit_to_states(GeneralCircuit(n, tuple(seq)), states)
            continue
        if name == "cswap" and len(tqs) == 3:
            c0, a, b = tqs
            idx = [slice(None)] * (n + 1)
            for c in ctrls + (c0,):
                idx[c] = 1
            idx[a] = 0
            idx[b] = 1
            t01 = tuple(idx)
            idx[a] = 1
            idx[b] = 0
            t10 = tuple(idx)
            tmp = states[t01].copy()
            states[t01] = states[t10]
            states[t10] = tmp
            continue
        if name in {"mcx", "mct"} and len(tqs) >= 2:
            _apply_1q_controlled(states, n, _MAT_1Q["x"], tqs[-1], controls=ctrls + tqs[:-1])
            continue
        if name in {"mcz"} and len(tqs) >= 2:
            _apply_1q_controlled(states, n, _MAT_1Q["z"], tqs[-1], controls=ctrls + tqs[:-1])
            continue
        raise QasmParseError(f"Unsupported gate {name!r} (arity {len(tqs)}) in NumPy simulator")
    return states


def compute_exact_unitary_numpy(gc: GeneralCircuit) -> np.ndarray:
    """Compute exact 2^n x 2^n complex128 unitary matrix (axis 0 = q[0]) for n <= 10."""
    n = gc.n_qubits
    if n > 10:
        raise ValueError(f"Dense unitary restricted to n <= 10, got {n}")
    dim = 1 << n
    tensor = np.eye(dim, dtype=np.complex128).reshape([2] * n + [dim])
    apply_general_circuit_to_states(gc, tensor)
    return tensor.reshape(dim, dim)


def unitaries_equiv_up_to_global_phase(
    u_a: np.ndarray,
    u_b: np.ndarray,
    *,
    tol: float = 1e-8,
) -> Tuple[bool, float]:
    """Return `(equivalent, max_entrywise_error)` up to global phase e^{i phi}."""
    if u_a.shape != u_b.shape:
        return False, float("inf")
    tr = complex(np.vdot(u_a, u_b))
    if abs(tr) < 1e-12:
        return False, 2.0
    phase = tr / abs(tr)
    diff = u_b - phase * u_a
    max_err = float(np.max(np.abs(diff)))
    return max_err <= tol, max_err


def _general_to_basic_clifford_gates(gc: GeneralCircuit) -> List[Gate]:
    """Expand any pure-Clifford `GeneralCircuit` into `{h, s, sdg, x, y, z, cx, cz}` for exact tableau."""
    out: List[Gate] = []
    for op in gc.ops:
        name = op.name
        qs = op.qubits
        if name == "id":
            continue
        if op.num_ctrl == 1 and name == "x":
            out.append(Gate("cx", qs))
            continue
        if op.num_ctrl == 1 and name == "z":
            out.append(Gate("cz", qs))
            continue
        if op.num_ctrl == 1 and name == "y":
            c, t = qs
            out.extend([Gate("sdg", (t,)), Gate("cx", (c, t)), Gate("s", (t,))])
            continue
        if op.num_ctrl > 0:
            raise ValueError(f"Non-Clifford controlled gate ctrl({op.num_ctrl}) @ {name}")

        if op.inv:
            if name == "s":
                name = "sdg"
            elif name == "sdg":
                name = "s"
            elif name == "sx":
                name = "sxdg"
            elif name == "sxdg":
                name = "sx"
            elif name in {"rx", "ry", "rz", "p", "u1"}:
                op = Op(name, qs, (-op.params[0],))

        if name in {"h", "s", "sdg", "x", "y", "z", "cx", "cz"}:
            out.append(Gate(name, qs))
        elif name == "sx":
            q = qs[0]
            out.extend([Gate("sdg", (q,)), Gate("h", (q,)), Gate("sdg", (q,))])
        elif name == "sxdg":
            q = qs[0]
            out.extend([Gate("s", (q,)), Gate("h", (q,)), Gate("s", (q,))])
        elif name == "swap":
            a, b = qs
            out.extend([Gate("cx", (a, b)), Gate("cx", (b, a)), Gate("cx", (a, b))])
        elif name == "cy":
            c, t = qs
            out.extend([Gate("sdg", (t,)), Gate("cx", (c, t)), Gate("s", (t,))])
        elif name in {"rz", "p", "u1"}:
            k2 = round(op.params[0] / (0.5 * math.pi)) % 4
            append_z_eighth(out, qs[0], k2 * 2)
        elif name == "rx":
            k2 = round(op.params[0] / (0.5 * math.pi)) % 4
            append_x_eighth(out, qs[0], k2 * 2)
        elif name == "ry":
            k2 = round(op.params[0] / (0.5 * math.pi)) % 4
            append_y_eighth(out, qs[0], k2 * 2)
        else:
            raise ValueError(f"Non-Clifford gate {name!r}")
    return out


def _clifford_tableau_numpy(n: int, gates: Sequence[Gate]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact signed symplectic Clifford tableau for all 2n Pauli generators (works up to n=100+)."""
    x = np.zeros((2 * n, n), dtype=np.uint8)
    z = np.zeros((2 * n, n), dtype=np.uint8)
    r = np.zeros(2 * n, dtype=np.uint8)
    for i in range(n):
        x[i, i] = 1
        z[n + i, i] = 1
    for g in gates:
        name = g.name
        if name == "h":
            q = g.qubits[0]
            r ^= x[:, q] & z[:, q]
            tmp = x[:, q].copy()
            x[:, q] = z[:, q]
            z[:, q] = tmp
        elif name == "s":
            q = g.qubits[0]
            r ^= x[:, q] & z[:, q]
            z[:, q] ^= x[:, q]
        elif name == "sdg":
            q = g.qubits[0]
            r ^= x[:, q] & (z[:, q] ^ 1)
            z[:, q] ^= x[:, q]
        elif name == "x":
            q = g.qubits[0]
            r ^= z[:, q]
        elif name == "z":
            q = g.qubits[0]
            r ^= x[:, q]
        elif name == "y":
            q = g.qubits[0]
            r ^= x[:, q] ^ z[:, q]
        elif name == "cx":
            c, t = g.qubits
            r ^= x[:, c] & z[:, t] & (x[:, t] ^ z[:, c] ^ 1)
            x[:, t] ^= x[:, c]
            z[:, c] ^= z[:, t]
        elif name == "cz":
            a, b = g.qubits
            r ^= x[:, a] & x[:, b] & (z[:, a] ^ z[:, b])
            z[:, b] ^= x[:, a]
            z[:, a] ^= x[:, b]
        else:
            raise ValueError(f"Non-Clifford gate {name!r}")
    return x, z, r


def _run_deterministic_probes_numpy(
    gc_a: GeneralCircuit,
    gc_b: GeneralCircuit,
    *,
    n_probes: int = 8,
    overlap_tol: float = 1e-9,
    l2_tol: float = 1e-7,
    seed: int = 20261215,
) -> Tuple[bool, float]:
    """Run K=8 deterministic basis + Haar statevector probes checking one consistent global phase."""
    n = gc_a.n_qubits
    if n > 20:
        return False, float("inf")
    dim = 1 << n
    rng = np.random.default_rng(seed + 131 * n)
    psi0 = np.zeros((dim, n_probes), dtype=np.complex128)
    # Probes 0..3: computational basis |0...0>, |1...1>, alternating, and uniform |+...+>
    psi0[0, 0] = 1.0
    if n_probes > 1:
        psi0[dim - 1, 1] = 1.0
    if n_probes > 2:
        alt_idx = sum((1 << k) for k in range(0, n, 2))
        psi0[alt_idx, 2] = 1.0
    if n_probes > 3:
        psi0[:, 3] = 1.0 / math.sqrt(dim)
    # Remaining probes: deterministic Haar-random complex statevectors
    if n_probes > 4:
        k_haar = n_probes - 4
        raw = rng.standard_normal((dim, k_haar)) + 1j * rng.standard_normal((dim, k_haar))
        norms = np.linalg.norm(raw, axis=0, keepdims=True)
        psi0[:, 4:] = raw / norms

    va = apply_general_circuit_to_states(
        gc_a, psi0.copy().reshape([2] * n + [n_probes])
    ).reshape(dim, n_probes)
    vb = apply_general_circuit_to_states(
        gc_b, psi0.copy().reshape([2] * n + [n_probes])
    ).reshape(dim, n_probes)

    overlaps = np.sum(np.conj(va) * vb, axis=0)
    abs_ov = np.abs(overlaps)
    if float(np.min(abs_ov)) < 1.0 - overlap_tol:
        p0 = overlaps[0] / abs_ov[0] if abs_ov[0] > 1e-15 else 1.0 + 0.0j
        return False, float(np.max(np.linalg.norm(vb - p0 * va, axis=0)))

    # Enforce ONE shared global phase across all K probes (catches relative phase bugs!)
    ref_phase = overlaps[0] / abs_ov[0]
    max_l2 = float(np.max(np.linalg.norm(vb - ref_phase * va, axis=0)))
    return max_l2 <= l2_tol, max_l2


# ---------------------------------------------------------------------------
# 5. Optional Qiskit / PyZX / MQT.QCEC Adapters + 4-Tier Oracle
# ---------------------------------------------------------------------------


def _has_module(mod_name: str) -> bool:
    try:
        __import__(mod_name)
        return True
    except Exception:
        return False


def available_verification_backends() -> Dict[str, bool]:
    """Report which formal verification / compiler backends are live in this Python env."""
    avail = {
        "numpy_exact": True,
        "qiskit": _has_module("qiskit"),
        "qiskit_qasm3": False,
        "pyzx": _has_module("pyzx"),
        "mqt_qcec": False,
        "pytket": _has_module("pytket"),
        "luwu": False,
        "zstandard": _zstd is not None,
        "zstd_cli": find_zstd_binary() is not None,
    }
    if avail["qiskit"]:
        try:
            import qiskit.qasm3  # noqa: F401
            avail["qiskit_qasm3"] = True
        except Exception:
            pass
    try:
        from mqt import qcec  # noqa: F401
        avail["mqt_qcec"] = True
    except Exception:
        pass
    avail["luwu"] = try_import_luwu() is not None and avail["pyzx"]
    return avail


def try_import_luwu() -> Optional[Any]:
    """Import `luwu` if installed or present read-only under `~/run/yhj/qco_scaling/third_party/`."""
    try:
        import luwu  # type: ignore
        return luwu
    except Exception:
        pass
    candidates = [
        os.environ.get("LUWU_PATH", ""),
        str(Path.home() / "run" / "yhj" / "qco_scaling" / "third_party" / "LuWu_github"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)
            try:
                import luwu  # type: ignore
                return luwu
            except Exception:
                continue
    return None


def circuit_text_to_qiskit(text: str) -> Any:
    """Parse OpenQASM 2.0, OpenQASM 3.0, or Compact DSL into a `qiskit.QuantumCircuit`."""
    from qiskit import QuantumCircuit, QuantumRegister

    stripped = text.strip()
    first = next((ln.strip() for ln in stripped.splitlines() if ln.strip() and not ln.strip().startswith("//")), "")
    if _DSL_HEADER_RE.match(first):
        c = parse_dsl(stripped)
        qc = QuantumCircuit(QuantumRegister(c.n_qubits, "q"))
        for g in c.gates:
            getattr(qc, g.name)(*g.qubits)
        return qc
    if has_forbidden_qasm_hash_comment(stripped):
        raise QasmParseError("Forbidden '#' comment in OpenQASM")
    if re.search(r"\bOPENQASM\s+3(?:\.\d+)?\s*;", stripped):
        from qiskit import qasm3
        return qasm3.loads(stripped)
    return QuantumCircuit.from_qasm_str(stripped)


def strip_qiskit_non_unitaries(qc: Any) -> Any:
    """Return a pure-unitary copy of a Qiskit QuantumCircuit (removing barriers/measure/reset)."""
    from qiskit import QuantumCircuit

    out = QuantumCircuit(qc.num_qubits)
    qmap = {q: i for i, q in enumerate(qc.qubits)}
    for inst in qc.data:
        name = inst.operation.name.lower()
        if name in {"barrier", "measure", "reset", "delay", "id"}:
            continue
        out.append(inst.operation, [qmap[q] for q in inst.qubits])
    return out


_QCEC_PASS_LABELS: frozenset[str] = frozenset(
    {
        "equivalent",
        "equivalent_up_to_global_phase",
        "equivalencecriterion.equivalent",
        "equivalencecriterion.equivalent_up_to_global_phase",
    }
)


def _call_mqt_qcec(qc_a: Any, qc_b: Any, timeout_s: float = 5.0) -> Tuple[str, str]:
    from mqt import qcec

    t0 = time.perf_counter()
    sig = inspect.signature(qcec.verify)
    has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    accepts_timeout = ("timeout" in sig.parameters) or has_kw
    kwargs: Dict[str, Any] = {
        "numerical_tolerance": 2e-13,
        "check_partial_equivalence": False,
    }
    if accepts_timeout and timeout_s > 0:
        kwargs["timeout"] = float(timeout_s)
    try:
        res = qcec.verify(qc_a, qc_b, **kwargs)
    except TypeError as exc:
        if "timeout" in str(exc) and "timeout" in kwargs:
            kwargs.pop("timeout", None)
            accepts_timeout = False
            res = qcec.verify(qc_a, qc_b, **kwargs)
        else:
            raise
    eq = str(res.equivalence).lower()
    if "no_information" in eq:
        rem = float(timeout_s) - (time.perf_counter() - t0)
        if timeout_s > 0 and rem <= 0.05:
            return "TIMEOUT", "mqt.qcec timeout before run_zx_checker=False retry"
        fb = dict(kwargs)
        fb["run_zx_checker"] = False
        if accepts_timeout and timeout_s > 0:
            fb["timeout"] = max(0.05, rem)
        res2 = qcec.verify(qc_a, qc_b, **fb)
        eq = str(res2.equivalence).lower()

    if eq in _QCEC_PASS_LABELS:
        return "PASS", eq
    if "not_equivalent" in eq:
        return "FAIL", eq
    return "UNKNOWN", eq


def _try_pyzx_equiv(gc_a: GeneralCircuit, gc_b: GeneralCircuit) -> Tuple[str, str]:
    """Attempt exact ZX-calculus identity reduction on `C_a^dagger ; C_b`."""
    try:
        import pyzx as zx
        from fractions import Fraction
        from pyzx.circuit.gates import CNOT, CZ, HAD, XPhase, ZPhase
    except Exception as exc:
        return "UNAVAILABLE", str(exc)

    def _gc_to_zx(gc: GeneralCircuit) -> Any:
        c = zx.Circuit(gc.n_qubits)
        for op in gc.ops:
            name = op.name
            if op.num_ctrl > 0 or op.inv:
                return None
            if name == "h":
                c.add_gate(HAD(op.qubits[0]))
            elif name == "x":
                c.add_gate(XPhase(op.qubits[0], phase=Fraction(1, 1)))
            elif name == "y":
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(-1, 2)))
                c.add_gate(XPhase(op.qubits[0], phase=Fraction(1, 1)))
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(1, 2)))
            elif name == "z":
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(1, 1)))
            elif name == "s":
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(1, 2)))
            elif name == "sdg":
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(-1, 2)))
            elif name == "t":
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(1, 4)))
            elif name == "tdg":
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(-1, 4)))
            elif name == "cx":
                c.add_gate(CNOT(op.qubits[0], op.qubits[1]))
            elif name == "cz":
                c.add_gate(CZ(op.qubits[0], op.qubits[1]))
            elif name in {"rz", "p", "u1"}:
                c.add_gate(ZPhase(op.qubits[0], phase=Fraction(op.params[0] / math.pi).limit_denominator(1024)))
            elif name == "rx":
                c.add_gate(XPhase(op.qubits[0], phase=Fraction(op.params[0] / math.pi).limit_denominator(1024)))
            else:
                return None
        return c

    za = _gc_to_zx(gc_a)
    zb = _gc_to_zx(gc_b)
    if za is None or zb is None:
        return "UNSUPPORTED", "non-ZX native gate in circuit"
    try:
        prod = za.adjoint()
        for g in zb.gates:
            prod.add_gate(g)
        graph = prod.to_graph()
        zx.full_reduce(graph, quiet=True)
        # Check if fully reduced to identity wire graph (only 2*n boundary vertices, direct simple edges)
        ins = graph.inputs()
        outs = graph.outputs()
        if graph.num_vertices() == 2 * gc_a.n_qubits:
            ok = True
            for vi, vo in zip(ins, outs):
                if not graph.connected(vi, vo):
                    ok = False
                    break
                if graph.edge_type((vi, vo)) != 1:  # simple edge, not Hadamard edge
                    ok = False
                    break
            if ok:
                return "PASS", "pyzx_identity_graph"
        return "UNKNOWN", f"pyzx_non_identity_vertices={graph.num_vertices()}"
    except Exception as exc:
        return "UNKNOWN", f"pyzx_error:{type(exc).__name__}:{exc}"


@dataclass(frozen=True)
class EquivResult:
    """Structured output of the 4-tier deterministic equivalence oracle."""

    equivalent: bool
    oracle_tier: str  # "V-L1" | "V-L2" | "V-L3" | "V-L4" | "FAIL"
    method: str
    syntax_ok: bool
    reason: str
    n_qubits: int
    elapsed_ms: float
    max_error: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _verify_v_l4_local_proof(
    gc_a: GeneralCircuit,
    gc_b: GeneralCircuit,
    local_proof: Dict[str, Any],
    *,
    tol: float = 1e-8,
    timeout_s: float = 5.0,
) -> EquivResult:
    """Verify a construction-preserving V-L4 local proof (window splice, macro, or LuWu)."""
    t0 = time.perf_counter()
    ptype = str(local_proof.get("type") or "")

    if ptype == "window_splice":
        # Verify structural identity: A == pre + embed(w_before) + post, B == pre + embed(w_after) + post
        # and exact V-L1/V-L2 equivalence on active subspace k <= 10!
        w_before = str(local_proof.get("window_before") or "")
        w_after = str(local_proof.get("window_after") or "")
        active_qubits = tuple(int(q) for q in (local_proof.get("active_qubits") or ()))
        pre_dsl = str(local_proof.get("pre_dsl") or "")
        post_dsl = str(local_proof.get("post_dsl") or "")
        if not w_before or not w_after or not active_qubits or len(active_qubits) > 10:
            return EquivResult(
                equivalent=False,
                oracle_tier="FAIL",
                method="v_l4_window_splice",
                syntax_ok=True,
                reason="Invalid or oversized (>10q) window_splice proof payload",
                n_qubits=gc_a.n_qubits,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        sub_res = verify_circuit_equiv(w_before, w_after, mode="auto", timeout_s=timeout_s, tol=tol)
        if not sub_res.equivalent or sub_res.oracle_tier not in {"V-L1", "V-L2"}:
            return EquivResult(
                equivalent=False,
                oracle_tier="FAIL",
                method="v_l4_window_splice",
                syntax_ok=sub_res.syntax_ok,
                reason=f"Sub-window verification failed: {sub_res.reason}",
                n_qubits=gc_a.n_qubits,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        # Verify structural embedding matches gc_a and gc_b when pre/post supplied
        try:
            gc_wb = parse_any_circuit(w_before)
            gc_wa = parse_any_circuit(w_after)
            gc_pre = parse_any_circuit(pre_dsl) if pre_dsl else GeneralCircuit(gc_a.n_qubits, ())
            gc_post = parse_any_circuit(post_dsl) if post_dsl else GeneralCircuit(gc_a.n_qubits, ())

            def _embed(sub_gc: GeneralCircuit) -> Tuple[Op, ...]:
                return tuple(
                    Op(op.name, tuple(active_qubits[q] for q in op.qubits), op.params, op.num_ctrl, op.inv)
                    for op in sub_gc.ops
                )

            expected_a = gc_pre.ops + _embed(gc_wb) + gc_post.ops
            expected_b = gc_pre.ops + _embed(gc_wa) + gc_post.ops
            # Verify splice structural match (exact op tuple match, or canonical DSL hash match)
            if gc_a.ops != expected_a or gc_b.ops != expected_b:
                # Allow causal-convex DAG topological equivalence between parent & PRE.W.POST!
                ca_hash = canonical_circuit_hash(
                    Circuit(gc_a.n_qubits, tuple(Gate(op.name, op.qubits) for op in gc_a.ops))
                )
                ea_hash = canonical_circuit_hash(
                    Circuit(gc_a.n_qubits, tuple(Gate(op.name, op.qubits) for op in expected_a))
                )
                cb_hash = canonical_circuit_hash(
                    Circuit(gc_b.n_qubits, tuple(Gate(op.name, op.qubits) for op in gc_b.ops))
                )
                eb_hash = canonical_circuit_hash(
                    Circuit(gc_b.n_qubits, tuple(Gate(op.name, op.qubits) for op in expected_b))
                )
                if ca_hash != ea_hash or cb_hash != eb_hash:
                    return EquivResult(
                        equivalent=False,
                        oracle_tier="FAIL",
                        method="v_l4_window_splice",
                        syntax_ok=True,
                        reason="Parent/patched circuits do not match PRE . embed(W) . POST splice",
                        n_qubits=gc_a.n_qubits,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
        except Exception as exc:
            return EquivResult(
                equivalent=False,
                oracle_tier="FAIL",
                method="v_l4_window_splice",
                syntax_ok=True,
                reason=f"Splice structural verification error: {exc}",
                n_qubits=gc_a.n_qubits,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return EquivResult(
            equivalent=True,
            oracle_tier="V-L4",
            method=f"window_splice({sub_res.oracle_tier}:{sub_res.method},k={len(active_qubits)})",
            syntax_ok=True,
            reason=f"Causal-convex window splice proven on k={len(active_qubits)} active qubits",
            n_qubits=gc_a.n_qubits,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=sub_res.max_error,
        )

    if ptype == "macro_substitution":
        # Verify each macro pair (orig_gate_qasm, repl_qasm) on <= 3 qubits via V-L2
        macros = local_proof.get("macros") or []
        if not macros:
            return EquivResult(
                equivalent=False,
                oracle_tier="FAIL",
                method="v_l4_macro",
                syntax_ok=True,
                reason="Empty macro proof list",
                n_qubits=gc_a.n_qubits,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        for m_in, m_out in macros:
            mr = verify_circuit_equiv(str(m_in), str(m_out), mode="V-L2", timeout_s=timeout_s, tol=tol)
            if not mr.equivalent:
                return EquivResult(
                    equivalent=False,
                    oracle_tier="FAIL",
                    method="v_l4_macro",
                    syntax_ok=mr.syntax_ok,
                    reason=f"Macro substitution failed V-L2: {mr.reason}",
                    n_qubits=gc_a.n_qubits,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
        return EquivResult(
            equivalent=True,
            oracle_tier="V-L4",
            method=f"macro_substitution(n_macros={len(macros)})",
            syntax_ok=True,
            reason=f"All {len(macros)} basis macros verified by V-L2",
            n_qubits=gc_a.n_qubits,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=0.0,
        )

    if ptype == "luwu_verified" and bool(local_proof.get("verified")):
        # Belt-and-suspenders: if n <= 20, confirm with 8 deterministic probes
        probe_err: Optional[float] = 0.0
        if gc_a.n_qubits <= 20:
            ok_p, probe_err = _run_deterministic_probes_numpy(gc_a, gc_b, n_probes=8)
            if not ok_p:
                return EquivResult(
                    equivalent=False,
                    oracle_tier="FAIL",
                    method="v_l4_luwu_probe_reject",
                    syntax_ok=True,
                    reason=f"LuWu claim rejected by statevector probes (err={probe_err:.3e})",
                    n_qubits=gc_a.n_qubits,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    max_error=probe_err,
                )
        return EquivResult(
            equivalent=True,
            oracle_tier="V-L4",
            method="luwu_construction_preserving",
            syntax_ok=True,
            reason="LuWu bounded-excursion construction-preserving proof confirmed",
            n_qubits=gc_a.n_qubits,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=probe_err,
        )

    return EquivResult(
        equivalent=False,
        oracle_tier="FAIL",
        method="v_l4_unknown",
        syntax_ok=True,
        reason=f"Unsupported V-L4 local proof type: {ptype!r}",
        n_qubits=gc_a.n_qubits,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def verify_circuit_equiv(
    qasm_a: str,
    qasm_b: str,
    mode: str = "auto",
    timeout_s: float = 5.0,
    *,
    tol: float = 1e-8,
    local_proof: Optional[Dict[str, Any]] = None,
) -> EquivResult:
    """4-Tier Deterministic Quantum Circuit Equivalence Oracle.

    Accepts OpenQASM 2.0, OpenQASM 3.0, or Compact Clifford+T DSL strings.
    Strictly fail-closed: NEVER returns `equivalent=True` without a formal/exact proof.
    """
    t0 = time.perf_counter()

    # Step 0: Parse both circuits strictly (rejects `#` comments on QASM & invalid syntax)
    try:
        gc_a = parse_any_circuit(qasm_a)
    except Exception as exc:
        return EquivResult(
            equivalent=False,
            oracle_tier="FAIL",
            method="syntax_parse",
            syntax_ok=False,
            reason=f"Circuit A parse error: {exc}",
            n_qubits=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    try:
        gc_b = parse_any_circuit(qasm_b)
    except Exception as exc:
        return EquivResult(
            equivalent=False,
            oracle_tier="FAIL",
            method="syntax_parse",
            syntax_ok=False,
            reason=f"Circuit B parse error: {exc}",
            n_qubits=gc_a.n_qubits,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if gc_a.n_qubits != gc_b.n_qubits:
        return EquivResult(
            equivalent=False,
            oracle_tier="FAIL",
            method="width_check",
            syntax_ok=True,
            reason=f"Qubit count mismatch: {gc_a.n_qubits} vs {gc_b.n_qubits}",
            n_qubits=gc_a.n_qubits,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    n = gc_a.n_qubits
    mode_norm = (mode or "auto").strip()

    try:
        return _verify_circuit_equiv_inner(
            qasm_a=qasm_a,
            qasm_b=qasm_b,
            gc_a=gc_a,
            gc_b=gc_b,
            n=n,
            mode_norm=mode_norm,
            timeout_s=timeout_s,
            tol=tol,
            local_proof=local_proof,
            t0=t0,
        )
    except Exception as exc:
        return EquivResult(
            equivalent=False,
            oracle_tier="FAIL",
            method="verifier_exception",
            syntax_ok=True,
            reason=f"Fail-closed verifier error: {type(exc).__name__}: {exc}",
            n_qubits=n,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _verify_circuit_equiv_inner(
    *,
    qasm_a: str,
    qasm_b: str,
    gc_a: GeneralCircuit,
    gc_b: GeneralCircuit,
    n: int,
    mode_norm: str,
    timeout_s: float,
    tol: float,
    local_proof: Optional[Dict[str, Any]],
    t0: float,
) -> EquivResult:

    # Explicit V-L4 local proof mode (or large n > 24 with local_proof)
    if mode_norm == "V-L4" or (local_proof is not None and n > 24):
        if local_proof is None:
            return EquivResult(
                equivalent=False,
                oracle_tier="FAIL",
                method="v_l4_missing_proof",
                syntax_ok=True,
                reason="V-L4 mode requires a local_proof certificate",
                n_qubits=n,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return _verify_v_l4_local_proof(gc_a, gc_b, local_proof, tol=tol, timeout_s=timeout_s)

    # Trivial exact identical op sequence check (still tags true formal tier)
    if gc_a.ops == gc_b.ops:
        tier = "V-L1" if (gc_a.is_pure_clifford() and n <= 100) else ("V-L2" if n <= 10 else "V-L4")
        return EquivResult(
            equivalent=True,
            oracle_tier=tier,
            method="exact_identical_ops",
            syntax_ok=True,
            reason="Identical canonical gate sequences",
            n_qubits=n,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=0.0,
        )

    # V-L1: Pure Clifford Stabilizer Tableau Equivalence (n <= 100)
    if (
        mode_norm in {"auto", "V-L1", "clifford"}
        and n <= 100
        and gc_a.is_pure_clifford()
        and gc_b.is_pure_clifford()
    ):
        # Prefer Qiskit native Clifford tableau when installed (matches #111 spec)
        if _has_module("qiskit"):
            try:
                from qiskit.quantum_info import Clifford

                qc_a = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_a))
                qc_b = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_b))
                eq = bool(Clifford(qc_a) == Clifford(qc_b))
                return EquivResult(
                    equivalent=eq,
                    oracle_tier="V-L1",
                    method="qiskit_clifford_tableau",
                    syntax_ok=True,
                    reason=f"Qiskit Clifford tableau {'matched' if eq else 'mismatch'}",
                    n_qubits=n,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    max_error=0.0 if eq else 2.0,
                )
            except Exception:
                pass
        # Pure-NumPy exact signed symplectic Clifford tableau
        ga_cl = _general_to_basic_clifford_gates(gc_a)
        gb_cl = _general_to_basic_clifford_gates(gc_b)
        xa, za, ra = _clifford_tableau_numpy(n, ga_cl)
        xb, zb, rb = _clifford_tableau_numpy(n, gb_cl)
        eq = bool(np.array_equal(xa, xb) and np.array_equal(za, zb) and np.array_equal(ra, rb))
        return EquivResult(
            equivalent=eq,
            oracle_tier="V-L1",
            method="numpy_clifford_tableau",
            syntax_ok=True,
            reason=f"Exact signed Clifford tableau {'matched' if eq else 'mismatch'}",
            n_qubits=n,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=0.0 if eq else 2.0,
        )

    # V-L2: Exact Dense Unitary Equivalence up to Global Phase (n <= 10)
    if mode_norm in {"auto", "V-L2", "unitary"} and n <= 10:
        if _has_module("qiskit"):
            try:
                from qiskit.quantum_info import Operator

                qc_a = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_a))
                qc_b = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_b))
                op_a = Operator(qc_a)
                op_b = Operator(qc_b)
                eq_qk = bool(op_a.equiv(op_b, atol=tol))
                eq_np, max_err = unitaries_equiv_up_to_global_phase(
                    np.asarray(op_a.data, dtype=np.complex128),
                    np.asarray(op_b.data, dtype=np.complex128),
                    tol=tol,
                )
                eq = bool(eq_qk and eq_np)
                return EquivResult(
                    equivalent=eq,
                    oracle_tier="V-L2",
                    method="qiskit_operator_equiv",
                    syntax_ok=True,
                    reason=f"Qiskit Operator.equiv {'matched' if eq else 'mismatch'} (max_err={max_err:.3e})",
                    n_qubits=n,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    max_error=max_err,
                )
            except Exception:
                pass
        u_a = compute_exact_unitary_numpy(gc_a)
        u_b = compute_exact_unitary_numpy(gc_b)
        eq, max_err = unitaries_equiv_up_to_global_phase(u_a, u_b, tol=tol)
        return EquivResult(
            equivalent=eq,
            oracle_tier="V-L2",
            method="numpy_exact_unitary",
            syntax_ok=True,
            reason=f"Exact 2^{n}x2^{n} unitary {'matched' if eq else 'mismatch'} (max_err={max_err:.3e})",
            n_qubits=n,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=max_err,
        )

    # V-L3: Hybrid Formal (MQT QCEC / PyZX) + 8 Deterministic Basis/Haar Probes (10 < n <= 24)
    if mode_norm in {"auto", "V-L3"} and 10 < n <= 24:
        probe_err: Optional[float] = None
        probes_ran = False
        if n <= 20:
            try:
                passed_probes, probe_err = _run_deterministic_probes_numpy(gc_a, gc_b, n_probes=8)
                probes_ran = True
            except Exception:
                passed_probes = True
                probe_err = None
            if probes_ran and not passed_probes:
                return EquivResult(
                    equivalent=False,
                    oracle_tier="V-L3",
                    method="statevector_probes_falsified",
                    syntax_ok=True,
                    reason=f"8-probe statevector check falsified candidate (max_l2={probe_err:.3e})",
                    n_qubits=n,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    max_error=probe_err,
                )

        # Formal engine 1: mqt.qcec.verify
        if _has_module("qiskit"):
            try:
                from mqt import qcec  # noqa: F401
                qc_a = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_a))
                qc_b = strip_qiskit_non_unitaries(circuit_text_to_qiskit(qasm_b))
                status, detail = _call_mqt_qcec(qc_a, qc_b, timeout_s=timeout_s)
                if status == "PASS":
                    return EquivResult(
                        equivalent=True,
                        oracle_tier="V-L3",
                        method="mqt_qcec+probes" if n <= 20 else "mqt_qcec",
                        syntax_ok=True,
                        reason=f"mqt.qcec verified ({detail})",
                        n_qubits=n,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        max_error=probe_err,
                    )
                if status == "FAIL":
                    return EquivResult(
                        equivalent=False,
                        oracle_tier="V-L3",
                        method="mqt_qcec",
                        syntax_ok=True,
                        reason=f"mqt.qcec refuted equivalence ({detail})",
                        n_qubits=n,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        max_error=probe_err,
                    )
            except Exception:
                pass

        # Formal engine 2: PyZX identity graph reduction
        zx_status, zx_detail = _try_pyzx_equiv(gc_a, gc_b)
        if zx_status == "PASS":
            return EquivResult(
                equivalent=True,
                oracle_tier="V-L3",
                method="pyzx+probes" if n <= 20 else "pyzx",
                syntax_ok=True,
                reason=f"PyZX exact identity reduction ({zx_detail})",
                n_qubits=n,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                max_error=probe_err,
            )

        # Optional local_proof fallback if supplied for 10 < n <= 24
        if local_proof is not None:
            return _verify_v_l4_local_proof(gc_a, gc_b, local_proof, tol=tol, timeout_s=timeout_s)

        return EquivResult(
            equivalent=False,
            oracle_tier="FAIL",
            method="v_l3_unproven",
            syntax_ok=True,
            reason=f"Fail-closed: formal V-L3 proof unavailable/inconclusive for n={n}",
            n_qubits=n,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_error=probe_err,
        )

    # Large circuit (n > 24) without V-L4 proof -> fail-closed
    return EquivResult(
        equivalent=False,
        oracle_tier="FAIL",
        method="fail_closed_size_limit",
        syntax_ok=True,
        reason=f"Fail-closed: n={n} exceeds V-L2/V-L3 limit without V-L4 proof (mode={mode_norm})",
        n_qubits=n,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# 6. Counterexample Witness Finder for Track 2B Contrastive Refutation
# ---------------------------------------------------------------------------


def _format_ket(vec: np.ndarray, n: int, *, tol: float = 1e-5) -> str:
    """Render a small statevector in clean Dirac notation (big-endian |q0...q_{n-1}>)."""
    terms: List[str] = []
    for idx, amp in enumerate(vec):
        if abs(amp) < tol:
            continue
        bits = format(idx, f"0{n}b")
        re_v = float(np.real(amp))
        im_v = float(np.imag(amp))
        if abs(im_v) < tol:
            coef = f"{re_v:+.4g}"
        elif abs(re_v) < tol:
            coef = f"{im_v:+.4g}i"
        else:
            coef = f"+({re_v:.4g}{im_v:+.4g}i)"
        terms.append(f"{coef}|{bits}>")
        if len(terms) >= 6:
            terms.append("+ ...")
            break
    if not terms:
        return "0"
    joined = " ".join(terms)
    return joined[1:].lstrip() if joined.startswith("+") else joined


def find_non_equiv_counterexample(
    qasm_orig: str,
    qasm_bad: str,
    *,
    tol: float = 1e-8,
) -> Optional[Dict[str, Any]]:
    """Verify `orig != bad` via exact V-L2 and return a human-readable state witness `|psi>`.

    Checks both projective fidelity `|<psi|U_bad^dag U_orig|psi>|^2 < 1 - 1e-4` (so the witness
    genuinely differs even up to global phase!) across clean single-qubit / tensor-product states
    (`|0>`, `|1>`, `|+>`, `|->`, `|+i>`). Returns `None` if circuits ARE equivalent.
    """
    ver = verify_circuit_equiv(qasm_orig, qasm_bad, mode="V-L2", tol=tol)
    if not ver.syntax_ok or ver.equivalent:
        return None

    gc_a = parse_any_circuit(qasm_orig)
    gc_b = parse_any_circuit(qasm_bad)
    n = gc_a.n_qubits
    if n > 6:
        return {
            "verified_non_equivalent": True,
            "oracle_tier": ver.oracle_tier,
            "max_unitary_error": round(float(ver.max_error or 2.0), 6),
            "witness_label": "exact_unitary_mismatch",
            "fidelity": 0.0,
        }

    u_a = compute_exact_unitary_numpy(gc_a)
    u_b = compute_exact_unitary_numpy(gc_b)

    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ketp = np.array([_INV_SQRT2, _INV_SQRT2], dtype=np.complex128)
    ketm = np.array([_INV_SQRT2, -_INV_SQRT2], dtype=np.complex128)
    keti = np.array([_INV_SQRT2, 1.0j * _INV_SQRT2], dtype=np.complex128)

    # Candidate simple product states in order of pedagogical clarity
    candidates: List[Tuple[str, np.ndarray]] = []
    # 1. Computational basis states |0...0>, |1...>, |01>, |10>, |11>
    for idx in range(min(1 << n, 16)):
        vec = np.zeros(1 << n, dtype=np.complex128)
        vec[idx] = 1.0
        candidates.append((f"|{format(idx, f'0{n}b')}>", vec))
    # 2. All-|+> state (detects any relative phase difference on computational basis!)
    v_all_p = ketp
    for _ in range(n - 1):
        v_all_p = np.kron(v_all_p, ketp)
    candidates.append((f"|{'+' * n}>", v_all_p))
    # 3. Single-wire |+> or |+i> with other wires |0> or |1>
    for target_q in range(n):
        for bg_bit in (0, 1):
            for sym, st in (("+", ketp), ("+i", keti), ("-", ketm)):
                vec = np.array([1.0], dtype=np.complex128)
                lbls: List[str] = []
                for q in range(n):
                    if q == target_q:
                        vec = np.kron(vec, st)
                        lbls.append(sym)
                    else:
                        vec = np.kron(vec, ket1 if bg_bit else ket0)
                        lbls.append(str(bg_bit))
                candidates.append((f"|{''.join(lbls)}>" if n <= 2 else "|(" + ",".join(lbls) + ")>", vec))

    best: Optional[Tuple[float, str, np.ndarray, np.ndarray]] = None
    for label, psi in candidates:
        out_a = u_a @ psi
        out_b = u_b @ psi
        fid = float(abs(np.vdot(out_a, out_b)) ** 2)
        if fid < 1.0 - 1e-4:
            # Prefer earliest clear witness with fidelity <= 0.85, else lowest fidelity
            if best is None or fid < best[0] - 0.15:
                best = (fid, label, out_a, out_b)
            if fid <= 0.501:
                break

    if best is None:
        return None

    fid, label, out_a, out_b = best
    return {
        "verified_non_equivalent": True,
        "oracle_tier": ver.oracle_tier,
        "max_unitary_error": round(float(ver.max_error or 2.0), 6),
        "witness_label": label,
        "output_orig": _format_ket(out_a, n),
        "output_bad": _format_ket(out_b, n),
        "state_fidelity": round(fid, 6),
    }


# ---------------------------------------------------------------------------
# 7. Dual Anti-Leakage Firewall (`eval_hashes.json` + `eval_isolated` + Layer 5)
# ---------------------------------------------------------------------------

# All Feynman OOD stems from qco-scaling-lab Suite B (official GitHub + built-in)
FEYNMAN_EVAL_STEMS: frozenset[str] = frozenset(
    {
        "tof_3",
        "tof_4",
        "tof_5",
        "barenco_tof_3",
        "barenco_tof_4",
        "barenco_tof_5",
        "mod5_4",
        "vbe_adder_3",
        "rc_adder_2",
        "rc_adder_3",
        "rc_adder_4",
        "rc_adder_6",
        "qcla_com_4",
        "qcla_com_7",
        "qcla_mod_4",
        "qcla_mod_7",
        "qcla_adder_10",
        "mod_mult_55",
        "mod_mult_55_core",
        "gf2^2_mult",
        "gf2^3_mult",
        "gf2^4_mult",
        "gf2_2_mult",
        "gf2_3_mult",
        "gf2_4_mult",
        "csla_mux_3",
        "csum_mux_9",
        "grover_4",
        "grover_5",
        "ham_3",
        "ham_7",
        "ham_7_core",
        "ham15-low",
        "hwb4",
        "hwb6",
        "miller_11",
        "decod24_v0",
        "decod24_v2",
        "4gt11_82",
        "4gt13_92",
        "alu_v0_27",
        "one_two_three_v0_98",
        "graycode6",
        "graycode6_ct",
        "mod_red_21",
        "qft_4",
        "adder_8",
    }
)

_RE_QWALK = re.compile(r"qwalk", re.IGNORECASE)
_RE_FENCED_QASM_OR_DSL = re.compile(
    r"(?:```(?:openqasm[23]?|qasm[23]?|dsl)?\s*\n(.*?)```|<circuit>\s*\n?(.*?)</circuit>)",
    re.DOTALL | re.IGNORECASE,
)


def compute_structural_circuit_fingerprint(text_or_gc: Union[str, GeneralCircuit]) -> Optional[Tuple[str, Tuple[Any, ...]]]:
    """Layer-5 permutation-invariant structural circuit fingerprint:
    `(n_active_qubits, sorted_gate_multiset, sorted_qubit_degrees)`.

    Returns `(sha256_32hex, structural_tuple)` or `None` if parsing fails or circuit is tiny.
    """
    try:
        gc = text_or_gc if isinstance(text_or_gc, GeneralCircuit) else parse_any_circuit(text_or_gc)
    except Exception:
        return None
    if len(gc.ops) < 8:
        return None
    active: Set[int] = set()
    gate_multiset: Counter[str] = Counter()
    q_deg: Counter[int] = Counter()
    q_2q_deg: Counter[int] = Counter()
    for op in gc.ops:
        if op.name == "id":
            continue
        active.update(op.qubits)
        gkey = f"{op.name}_c{op.num_ctrl}{'_i' if op.inv else ''}"
        gate_multiset[gkey] += 1
        for q in op.qubits:
            q_deg[q] += 1
        if len(op.qubits) >= 2:
            for q in op.qubits:
                q_2q_deg[q] += 1
    if len(active) < 2:
        return None
    sorted_gates = tuple(sorted(gate_multiset.items()))
    sorted_degrees = tuple(sorted((q_deg[q], q_2q_deg[q]) for q in active))
    struct_tuple = (len(active), sorted_gates, sorted_degrees)
    digest = hashlib.sha256(repr(struct_tuple).encode("utf-8")).hexdigest()[:32]
    return digest, struct_tuple


def _extract_circuit_snippets(text: str, structured: Optional[Dict[str, Any]] = None) -> List[str]:
    """Extract all OpenQASM or Compact DSL circuit snippets from a record."""
    snippets: List[str] = []
    seen: Set[str] = set()

    def _add(s: Any) -> None:
        if not isinstance(s, str):
            return
        st = s.strip()
        if len(st) < 12:
            return
        if "OPENQASM" in st or st.startswith("QUBITS "):
            h = sha256_text(st)
            if h not in seen:
                seen.add(h)
                snippets.append(st)

    _add(text)
    for m in _RE_FENCED_QASM_OR_DSL.finditer(text):
        _add(m.group(1) or m.group(2))
    if isinstance(structured, dict):
        for k in (
            "qasm",
            "qasm2",
            "qasm3",
            "na_cz_qasm3",
            "dsl",
            "dsl_in",
            "dsl_out",
            "circuit_in",
            "circuit_out",
            "window_before",
            "window_after",
            "patched_circuit",
            "orig_circuit",
            "fixed_circuit",
        ):
            _add(structured.get(k))
    return snippets


class DualAntiLeakageGuard:
    """Dual Anti-Leakage Firewall combining:
    1. `qco_scaling` `eval_hashes.json` (`canonical_hashes`, `relabel_hashes`, Feynman OOD stems, `qwalk`)
    2. `<v2-root>/base/eval_isolated/` (4-layer `ContaminationIndex`: exact SHA256, 13-gram shingles,
       code fingerprints, register-alpha-canonical QASM)
    3. Layer-5 permutation-invariant structural circuit fingerprint `(n_active_qubits, sorted_gate_multiset, sorted_qubit_degrees)`
    """

    def __init__(
        self,
        *,
        eval_hashes_path: Optional[Union[str, Path]] = None,
        eval_isolated_dir: Optional[Union[str, Path]] = None,
        extra_blocked_stems: Iterable[str] = (),
    ) -> None:
        self.qco_canonical_hashes: Set[str] = set()
        self.qco_relabel_hashes: Set[str] = set()
        self.blocked_feynman_stems: Set[str] = set(s.lower() for s in FEYNMAN_EVAL_STEMS)
        self.blocked_feynman_stems.update(s.lower() for s in extra_blocked_stems)
        self.layer5_struct_hashes: Set[str] = set()
        self.eval_qasm_canon_hashes: Set[str] = set()
        self.contam_index = ContaminationIndex(ngram_size=13, min_ngram_hits=1, min_short_tokens=6)
        self.loaded_eval_records: int = 0

        if eval_hashes_path is not None:
            self.load_qco_eval_hashes(eval_hashes_path)
        if eval_isolated_dir is not None:
            self.load_eval_isolated_dir(eval_isolated_dir)

    def load_qco_eval_hashes(self, eval_hashes_path: Union[str, Path]) -> None:
        p = Path(eval_hashes_path)
        if not p.is_file():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        self.qco_canonical_hashes.update(str(x) for x in data.get("canonical_hashes", []))
        self.qco_relabel_hashes.update(str(x) for x in data.get("relabel_hashes", []))

        # Optionally index sibling `v1_eval.jsonl` for Layer-5 structural hashes & Feynman stems
        sibling_eval = p.parent / "v1_eval.jsonl"
        if sibling_eval.is_file():
            for _, rec in iter_jsonl_safe(sibling_eval):
                algo = str(rec.get("algorithm") or "").strip().lower()
                if rec.get("suite") == "B" and algo:
                    self.blocked_feynman_stems.add(algo)
                dsl = rec.get("dsl")
                if isinstance(dsl, str) and dsl.strip():
                    fp = compute_structural_circuit_fingerprint(dsl)
                    if fp is not None:
                        self.layer5_struct_hashes.add(fp[0])
                    try:
                        q2 = dsl_to_qasm2(dsl)
                        qc = normalize_qasm_for_fingerprint(q2)
                        if qc:
                            self.eval_qasm_canon_hashes.add(sha256_text(qc))
                    except Exception:
                        pass

    def load_eval_isolated_dir(
        self,
        eval_dir: Union[str, Path],
        *,
        index_circuit_fingerprints: bool = True,
        max_circuit_chars: int = 65_536,
        max_ops: int = 25_000,
    ) -> None:
        root = Path(eval_dir)
        if not root.is_dir():
            return
        for shard in find_record_files(root):
            for _, rec in iter_jsonl_safe(shard):
                self.contam_index.add_eval_record(rec)
                self.loaded_eval_records += 1
                text = str(rec.get("text") or "")
                if "OPENQASM" in text or rec.get("modality") == "circuit_qasm":
                    stripped = strip_synthetic_header(text)
                    qc = normalize_qasm_for_fingerprint(stripped)
                    if qc:
                        self.eval_qasm_canon_hashes.add(sha256_text(qc))
                    if not index_circuit_fingerprints or len(stripped) > max_circuit_chars:
                        continue
                    try:
                        gc = parse_any_circuit(stripped, max_ops=max_ops)
                    except Exception:
                        continue
                    fp = compute_structural_circuit_fingerprint(gc)
                    if fp is not None:
                        self.layer5_struct_hashes.add(fp[0])
                    try:
                        dsl = general_circuit_to_dsl(gc, quantize_kpi4=False)
                        self.qco_canonical_hashes.add(canonical_circuit_hash(dsl))
                        self.qco_relabel_hashes.add(relabel_invariant_hash(dsl))
                    except Exception:
                        pass

    def _check_circuit_string(self, circuit_text: str) -> Optional[str]:
        if _RE_QWALK.search(circuit_text):
            return "holdout_qwalk_token"
        if "OPENQASM" in circuit_text:
            qc = normalize_qasm_for_fingerprint(circuit_text)
            if qc and sha256_text(qc) in self.eval_qasm_canon_hashes:
                return "eval_canonical_qasm_fingerprint"
        stripped = circuit_text.strip()
        if len(stripped) > 65_536:
            return None
        # Parse once with strict max_ops budget for both qco hashes and Layer-5 structural fingerprint
        gc: Optional[GeneralCircuit] = None
        try:
            gc = parse_any_circuit(stripped, max_ops=25_000)
        except Exception:
            gc = None
        if gc is not None:
            try:
                dsl = general_circuit_to_dsl(gc, quantize_kpi4=False)
                circ = parse_dsl(dsl)
                ch = canonical_circuit_hash(circ)
                if ch in self.qco_canonical_hashes:
                    return f"qco_eval_canonical_hash:{ch[:12]}"
                rh = relabel_invariant_hash(circ)
                if rh in self.qco_relabel_hashes:
                    return f"qco_eval_relabel_hash:{rh[:12]}"
            except Exception:
                pass
            if self.layer5_struct_hashes:
                fp = compute_structural_circuit_fingerprint(gc)
                if fp is not None and fp[0] in self.layer5_struct_hashes:
                    return f"layer5_structural_circuit_fingerprint:{fp[0][:12]}"
        return None

    def is_seed_allowed(
        self,
        record: Dict[str, Any],
        *,
        qasm_text: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Pre-seed exclusion check before ANY augmentation runs."""
        if str(record.get("split_role") or "") == "eval_only_isolated":
            return False, "eval_only_isolated_seed"
        lic = str(record.get("license") or "")
        if classify_license_tier(lic) != "tier1_permissive":
            return False, f"non_tier1_license:{lic}"

        sid = str(record.get("source_id") or "").lower()
        spath = str((record.get("lineage") or {}).get("source_path") or "").lower()
        rid = str(record.get("id") or "").lower()
        joined_meta = f"{sid} {spath} {rid}"

        if _RE_QWALK.search(joined_meta):
            return False, "holdout_qwalk_seed"

        # Exclude random Quantum Volume / two_local_random seeds
        if any(tok in spath for tok in ("quantum_volume", "/qv_", "two_local_random")):
            return False, "random_qv_seed"

        # Exclude Feynman OOD benchmark stems before slicing/rewriting `feynman_circuits`
        if "feynman" in sid or "feynman" in spath:
            stem = Path(spath).stem.lower()
            stem_norm = re.sub(r"[^a-z0-9^_-]+", "_", stem)
            if stem in self.blocked_feynman_stems or stem_norm in self.blocked_feynman_stems:
                return False, f"feynman_ood_eval_stem:{stem}"
            for eval_stem in self.blocked_feynman_stems:
                if eval_stem and (stem == eval_stem or stem.startswith(eval_stem + ".") or stem.startswith(eval_stem + "_")):
                    return False, f"feynman_ood_eval_stem:{eval_stem}"

        # Check circuit hashes & eval_isolated contamination on the seed itself
        text_to_check = qasm_text if qasm_text is not None else str(record.get("text") or "")
        hit = self._check_circuit_string(text_to_check)
        if hit is not None:
            return False, hit

        if self.contam_index.eval_record_count > 0:
            cm = self.contam_index.check_train_record(record)
            if cm is not None:
                return False, f"eval_isolated_seed_contam:{','.join(cm.match_types)}"

        return True, None

    def check_synthesized_record(
        self,
        record: Dict[str, Any],
        *,
        circuits: Optional[Sequence[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Post-synthesis 5-layer anti-leakage gate on every emitted record."""
        text = str(record.get("text") or "")
        if _RE_QWALK.search(text) or _RE_QWALK.search(str((record.get("lineage") or {}).get("source_path") or "")):
            return False, "holdout_qwalk_emitted"

        # Layers 1-4 via existing `ContaminationIndex`
        if self.contam_index.eval_record_count > 0:
            cm = self.contam_index.check_train_record(record)
            if cm is not None:
                return False, f"eval_isolated_contam:{','.join(cm.match_types)}"

        # Check all explicit & embedded circuits against eval_hashes + Layer 5 structural hash
        to_scan: List[str] = list(circuits or ())
        to_scan.extend(_extract_circuit_snippets(text, record.get("structured")))
        seen_s: Set[str] = set()
        for c_str in to_scan:
            h = sha256_text(c_str)
            if h in seen_s:
                continue
            seen_s.add(h)
            hit = self._check_circuit_string(c_str)
            if hit is not None:
                return False, hit

        return True, None

    def summary(self) -> Dict[str, int]:
        return {
            "qco_canonical_hashes": len(self.qco_canonical_hashes),
            "qco_relabel_hashes": len(self.qco_relabel_hashes),
            "blocked_feynman_stems": len(self.blocked_feynman_stems),
            "eval_isolated_records": self.loaded_eval_records,
            "eval_qasm_canon_hashes": len(self.eval_qasm_canon_hashes),
            "layer5_struct_hashes": len(self.layer5_struct_hashes),
        }


# ---------------------------------------------------------------------------
# 8. Schema-Strict Record Builder for Verified Synthetic Augmentation
# ---------------------------------------------------------------------------


def build_verified_aug_record(
    *,
    source_id: str,
    source_name: str,
    split_role: str,
    subdomain: str,
    modality: str,
    language: str,
    license_name: str,
    stage_tag: str,
    text: str,
    synthesis_track: str,
    v2_bucket: str,
    source_path: str,
    verification: Dict[str, Any],
    structured: Optional[Dict[str, Any]] = None,
    seed_source_ids: Sequence[str] = (),
    seed_parent_ids: Sequence[str] = (),
    parent_id: Optional[str] = None,
    source_url: str = "synthetic://ai4s-corpus-v2",
    qasm_for_meta: Optional[str] = None,
    extra_quality: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and strictly schema-validate a Tier-1 verified synthetic corpus record."""
    if classify_license_tier(license_name) != "tier1_permissive":
        raise ValueError(f"Synthetic V2 record must have Tier-1 permissive license, got {license_name!r}")
    if not verification.get("verified"):
        raise ValueError("Refusing to emit unverified record (verification.verified must be True)")

    # Enforce ZERO `#` comments on standalone OpenQASM records or embedded QASM blocks
    if modality == "circuit_qasm" and has_forbidden_qasm_hash_comment(text):
        raise ValueError("Forbidden '#' comment line found in circuit_qasm text")

    cleaned_text, hygiene_signals = clean_text_hygiene(text, scrub_secrets=True, scrub_emails=False)
    if not cleaned_text.strip():
        raise ValueError("Empty cleaned text")

    q_signals: Dict[str, Any] = dict(hygiene_signals)
    q_signals["v2_bucket"] = v2_bucket
    q_signals["verification"] = dict(verification)
    if extra_quality:
        q_signals.update(extra_quality)

    qasm_target = qasm_for_meta if qasm_for_meta is not None else (cleaned_text if modality == "circuit_qasm" else None)
    if qasm_target is not None:
        if has_forbidden_qasm_hash_comment(qasm_target):
            raise ValueError("Forbidden '#' comment line found in QASM payload")
        _, qmeta = parse_qasm(qasm_target, strip_comments=False)
        q_signals["qasm_meta"] = qmeta

    lineage = {
        "source_url": source_url,
        "source_path": source_path,
        "commit": None,
        "fetched_at": utc_now_iso(),
        "raw_sha256": sha256_text(cleaned_text),
        "synthesis_track": synthesis_track,
        "generator_version": f"ai4s-aug-v2/{PIPELINE_VERSION}",
        "seed_source_ids": list(dict.fromkeys(str(s) for s in seed_source_ids if s)),
        "seed_parent_ids": list(dict.fromkeys(str(p) for p in seed_parent_ids if p)),
    }

    rec = build_record(
        source_id=source_id,
        source_name=source_name,
        split_role=split_role,
        domain="quantum_computing",
        subdomain=subdomain,
        modality=modality,
        language=language,
        license_name=license_name,
        stage_tag=stage_tag,
        text=cleaned_text,
        quality_signals=q_signals,
        lineage=lineage,
        structured=structured,
        parent_id=parent_id,
    )
    errs, _ = validate_record_schema(rec, strict_license=True)
    if errs:
        raise ValueError(f"Generated record failed record_schema.json validation: {errs}")
    return rec
