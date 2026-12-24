#!/usr/bin/env python3
"""Domain-First Exclusion Index Exporter & L0 Reverse-Scrubbing Filter (Master Spec §5.1, §7.1.4, §7.4.2).

Principle ("先锁 L1–L2 领域池、再对 L0 反向净身"):
  - Freezes all 112 Spec §5.1 flagship quantum repositories, quantum package import signatures,
    curated L1-B/D quantum domains, plus dynamically ingested finalized L1 + L2 shards
    (arXiv IDs, DOIs, normalized title hashes, L2 owner/repo names, exact text SHA-256,
    and 64-perm 16-band MinHash LSH signatures).
  - Provides `DomainExclusionIndex.load(path).check_l0_doc(...)` so `L0` replay buckets
    (Code / FineMath-4plus / peS2o + FineWeb-Edu / Chinese STEM) deterministically strip
    any overlap with L1/L2, preserving L1/L2 curated versions and keeping the 25% L0 quota
    100% pure general anti-forgetting anchor data.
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlparse

import zstandard as zstd

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Master Spec §5.1 — All 112 Verified Flagship Quantum Repositories
# ---------------------------------------------------------------------------

FLAGSHIP_112_QUANTUM_REPOS: tuple[str, ...] = (
    # Cat 2.1: General Full-Stack Compilers, IR / MLIR / QIR / HUGR & Synthesis (27)
    "qiskit/qiskit",
    "qiskit/qiskit-qasm3-import",
    "qiskit/rustworkx",
    "qiskit/qiskit-aer",
    "qiskit/qiskit-ibm-runtime",
    "cqcl/tket",
    "cqcl/tket2",
    "cqcl/hugr",
    "cqcl/pytket-qiskit",
    "cqcl/pytket-cirq",
    "quantumlib/cirq",
    "quantumlib/qsim",
    "bqskit/bqskit",
    "pennylaneai/pennylane",
    "pennylaneai/catalyst",
    "pennylaneai/pennylane-lightning",
    "nvidia/cuda-quantum",
    "openqasm/openqasm",
    "openqasm/oqpy",
    "qir-alliance/pyqir",
    "qir-alliance/qat",
    "projectq-framework/projectq",
    "staq/staq",
    "qutech-delft/openql",
    "qulacs/qulacs",
    "originq/qpanda-2",
    "mindspore-ai/mindquantum",
    # Cat 2.2: Neutral-Atom Physics, Zoned Shuttling & Pulse Scheduling (14)
    "queracomputing/bloqade-python",
    "queracomputing/bloqade",
    "queracomputing/bloqade-circuit",
    "queracomputing/bloqade-lanes",
    "queracomputing/kirin",
    "queracomputing/bloqade.jl",
    "pasqal-io/pulser",
    "pasqal-io/qadence",
    "munich-quantum-toolkit/qmap",
    "ucla-vast/zac",
    "ucla-vast/enola",
    "ucla-vast/olsq2",
    "ucla-vast/fpqa-c",
    "rydiquule/rydiquule",
    # Cat 2.3: Trapped-Ion, Superconducting, Photonic, Spin & Hardware Pulse (20)
    "cqcl/guppylang",
    "cqcl/pytket-quantinuum",
    "munich-quantum-toolkit/ionshuttler",
    "openquantumdesign/oqd-core",
    "duke-artiq/dax",
    "quantum-machines/qua-libs",
    "qiskit-community/qiskit-dynamics",
    "iqm-finland/iqm-pulla",
    "iqm-finland/iqm-client",
    "rigetti/pyquil",
    "rigetti/quilc",
    "qiboteam/qibo",
    "qiboteam/qibolab",
    "aws/amazon-braket-sdk-python",
    "xanaduai/strawberryfields",
    "xanaduai/thewalrus",
    "xanaduai/mrmustard",
    "quandela/perceval",
    "teamgraphix/graphix",
    "dwavesystems/dimod",
    # Cat 2.4: ZX-Calculus, Decision Diagrams, Reversible Logic & Verification (10)
    "zxcalc/pyzx",
    "zxcalc/quizx",
    "munich-quantum-toolkit/core",
    "munich-quantum-toolkit/qcec",
    "munich-quantum-toolkit/ddsim",
    "munich-quantum-toolkit/syrec",
    "boschmitt/tweedledum",
    "lsils/mockturtle",
    "mingkuanxu/quartz",
    "meamy/feynman",
    # Cat 2.5: QEC, Stabilizer Dynamics, Decoders & Lattice Surgery (10)
    "quantumlib/stim",
    "oscarhiggott/pymatching",
    "quantumlib/chromobius",
    "joschka/ldpc",
    "munich-quantum-toolkit/qecc",
    "tqec/tqec",
    "entropicalabs/el-loom",
    "xanaduai/flamingpy",
    "panqec/panqec",
    "qeclab/qecsim",
    # Cat 2.6: Modern Quantum Algorithms, Block-Encoding, Chemistry & Hamiltonians (14)
    "quantumlib/qualtran",
    "quantumlib/recirq",
    "microsoft/qsharp",
    "quantumlib/openfermion",
    "goodchemistryco/tangelo",
    "qiskit-community/qiskit-algorithms",
    "qiskit-community/qiskit-nature",
    "qiskit/qiskit-addon-obp",
    "qiskit/qiskit-addon-mpf",
    "pyscf/pyscf",
    "openquantumcomputing/qaoa",
    "paddlepaddle/quantum",
    "classiq/classiq-library",
    "daniil-a-b/qaoakit",
    # Cat 2.7: Tensor Networks, Open Quantum Systems, Optimal Control & Many-Body (10)
    "qutip/qutip",
    "qutip/qutip-qip",
    "dynamiqs/dynamiqs",
    "qucontrol/krotov",
    "jcmgray/quimb",
    "jcmgray/cotengra",
    "tenpy/tenpy",
    "itensor/itensors.jl",
    "netket/netket",
    "quantumbfs/yao.jl",
    # Cat 2.8: Public Benchmark Generators & Interactive Tutorials (7)
    "munich-quantum-toolkit/bench",
    "pnnl/qasmbench",
    "pnnl/nwqbench",
    "infleqtion/client-superstaq",
    "quspect/arxiv-circuits",
    "microsoft/quantumkatas",
    "eclipse-qrisp/qrisp",
)

# Alternate canonical alias for QAOAKit / common quantum ecosystem repos
EXTRA_KNOWN_QUANTUM_REPOS: tuple[str, ...] = (
    "qaoakit/qaoakit",
    "ectools/eczoo_data",
    "qiskit/textbook",
    "qiskit-community/qiskit-textbook",
    "qiskit/qiskit-terra",
    "qiskit-community/qiskit-machine-learning",
    "qiskit-community/qiskit-optimization",
    "qiskit/qiskit-transpiler-service",
    "qiskit/qiskit-experiments",
    "pennylaneai/qml",
    "pennylaneai/pennylane-qiskit",
    "qutip/qutip-tutorials",
    "quantumlib/cirq-core",
    "microsoft/quantum",
    "rigetti/forest-benchmarking",
    "amazon-braket/amazon-braket-examples",
)

# Unmistakable quantum software package imports (used for L0 Code bucket Domain-First reverse scrubbing)
QUANTUM_PACKAGE_IMPORTS: tuple[str, ...] = (
    "qiskit",
    "qiskit_aer",
    "qiskit_ibm_runtime",
    "qiskit_dynamics",
    "qiskit_algorithms",
    "qiskit_nature",
    "qiskit_qasm3_import",
    "qiskit_addon_obp",
    "qiskit_addon_mpf",
    "pennylane",
    "catalyst",
    "cirq",
    "cirq_google",
    "cirq_ionq",
    "cirq_pasqal",
    "qsimcirq",
    "pytket",
    "tket2",
    "hugr",
    "guppylang",
    "bqskit",
    "bloqade",
    "kirin",
    "pulser",
    "qadence",
    "cudaq",
    "pyqir",
    "projectq",
    "openql",
    "qulacs",
    "pyqpanda",
    "mindquantum",
    "mqt",
    "rydiquule",
    "oqd_core",
    "iqm",
    "pyquil",
    "qibo",
    "qibolab",
    "braket",
    "strawberryfields",
    "thewalrus",
    "mrmustard",
    "perceval",
    "graphix",
    "pyzx",
    "quizx",
    "tweedledum",
    "stim",
    "pymatching",
    "chromobius",
    "tqec",
    "el_loom",
    "flamingpy",
    "panqec",
    "qecsim",
    "qualtran",
    "recirq",
    "openfermion",
    "tangelo",
    "paddle_quantum",
    "classiq",
    "qaoakit",
    "qutip",
    "qutip_qip",
    "dynamiqs",
    "krotov",
    "quimb",
    "tenpy",
    "netket",
    "qrisp",
    "oqpy",
    "general_superstaq",
    "qiskit_superstaq",
    "cirq_superstaq",
)

# Curated L1-B & L1-D quantum domains/URL prefixes (Master Spec §4.2 & §7.1.4)
CURATED_QUANTUM_DOMAINS: tuple[str, ...] = (
    "quantum.ibm.com",
    "learning.quantum.ibm.com",
    "docs.quantum.ibm.com",
    "qiskit.org",
    "docs.qiskit.org",
    "pennylane.ai",
    "docs.pennylane.ai",
    "quantumai.google",
    "quantumcomputing.stackexchange.com",
    "errorcorrectionzoo.org",
    "quantumalgorithmzoo.org",
    "quantiki.org",
    "bloqade.quera.com",
    "quera-computing.github.io",
    "pulser.readthedocs.io",
    "qutip.org",
    "qutip.readthedocs.io",
    "cqcl.github.io",
    "docs.quantinuum.com",
    "tket.quantinuum.com",
    "docs.classiq.io",
    "qrisp.eu",
    "openqasm.com",
    "mqt.readthedocs.io",
    "qualtran.readthedocs.io",
    "pyzx.readthedocs.io",
    "netket.readthedocs.io",
    "tenpy.readthedocs.io",
    "quimb.readthedocs.io",
    "qpanda-2.readthedocs.io",
    "qibo.science",
    "strawberryfields.ai",
    "perceval.quandela.net",
    "graphix.readthedocs.io",
    "bqskit.readthedocs.io",
    "quantum.country",
    "preskill.caltech.edu",
    "theory.caltech.edu/~preskill",
    "cs.uwaterloo.ca/~watrous",
    "gottesman.info",
    "nvidia.github.io/cuda-quantum",
    "mindspore.cn/mindquantum",
    "learn.microsoft.com/en-us/azure/quantum",
    "learn.microsoft.com/azure/quantum",
)

# Regexes
_RE_ARXIV_ID = re.compile(r"(?:arxiv(?:\.org/(?:abs|pdf)/|\s*:\s*))?(\b\d{4}\.\d{4,5})(?:v\d+)?\b", re.I)
_RE_DOI = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
_RE_REPO_HEADER = re.compile(r"\[Repo:\s*([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")
_RE_GH_URL = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.I)
_RE_LATEX_TITLE = re.compile(r"\\title\s*(?:\[[^\]]*\])?\s*\{([^{}]{15,400})\}", re.DOTALL)
_RE_TIER_TITLE = re.compile(r"Title:\s*([^\n\]]{15,300})")
_RE_WS = re.compile(r"\s+")
_RE_WORD_TOK = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")
_RE_QASM_SYNTAX = re.compile(r"\bOPENQASM\s+\d+(?:\.\d+)?\s*;|\binclude\s+\"(?:qelib1|stdgates)\.inc\"", re.I)
_RE_STIM_SYNTAX = re.compile(r"\b(?:DETECTOR\(|OBSERVABLE_INCLUDE\(|DEPOLARIZE[12]\(|X_ERROR\(|Z_ERROR\(|MPP\s)")
_RE_JULIA_Q_IMPORT = re.compile(r"(?m)^\s*(?:using|import)\s+(?:Bloqade|Yao|ITensors|QuantumOptics)\b")

_PES2O_QUANTUM_KEYWORDS = (
    "qubit", "qubits", "quantum circuit", "quantum gate", "quantum computer",
    "quantum error correction", "surface code", "stabilizer code", "clifford",
    "rydberg atom", "neutral atom", "trapped ion", "transmon", "superconducting qubit",
    "quantum compiling", "quantum compiler", "openqasm", "zx-calculus", "trotter",
    "variational quantum", "qaoa", "qsvt", "hamiltonian simulation", "quantum entanglement",
    "density matrix", "lindblad", "kraus operator", "bloch sphere", "bell state",
)

# Fast deterministic 64-perm MinHash parameters (16 bands x 4 rows -> Jaccard >= 0.80 recall > 99.9%)
# Uses 64-bit unsigned multiply-add modulo 2^64 (bit-identical in NumPy uint64 and pure Python & 0xFFFFFFFFFFFFFFFF!)
_MASK64 = 0xFFFFFFFFFFFFFFFF
_MINHASH_NUM_PERM = 64
_MINHASH_BANDS = 16
_MINHASH_ROWS = 4


def _generate_minhash_coeffs() -> tuple[tuple[int, int], ...]:
    """Deterministic 64 odd multiplier + offset pairs for 64-bit universal hashing mod 2^64."""
    out: list[tuple[int, int]] = []
    for i in range(_MINHASH_NUM_PERM):
        h1 = int.from_bytes(hashlib.blake2b(f"mh_a_{i}".encode(), digest_size=8).digest(), "big") | 1
        h2 = int.from_bytes(hashlib.blake2b(f"mh_b_{i}".encode(), digest_size=8).digest(), "big")
        out.append((h1 & _MASK64, h2 & _MASK64))
    return tuple(out)


_MINHASH_COEFFS = _generate_minhash_coeffs()
_NP_MH_A = np.array([a for a, _ in _MINHASH_COEFFS], dtype=np.uint64)[:, None] if np is not None else None
_NP_MH_B = np.array([b for _, b in _MINHASH_COEFFS], dtype=np.uint64)[:, None] if np is not None else None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def normalize_text_for_sha(text: str) -> str:
    return _RE_WS.sub(" ", (text or "").strip().lower())


def normalize_title_hash(title: str) -> str:
    cleaned = re.sub(r"\\[a-zA-Z]+\s*", " ", title or "")
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", cleaned.lower()).strip()
    return "title:" + _sha256(cleaned)[:32]


def strip_arxiv_version(aid: str) -> str:
    return re.sub(r"v\d+$", "", aid.strip().lower())


def compute_minhash_bands(text: str, *, ngram: int = 5, max_shingles: int = 512) -> list[str]:
    """Compute 16 LSH band tokens (`b<0..15>:<10hex>`) from 64-perm MinHash over 5-word shingles.

    Vectorized in NumPy uint64 (~50x faster than Python loop) with bit-identical pure-Python fallback.
    """
    toks = _RE_WORD_TOK.findall((text or "")[:40_000].lower())
    if len(toks) < max(ngram + 15, 25):
        return []
    n_win = len(toks) - ngram + 1
    stride = max(1, n_win // max_shingles)
    blake2b = hashlib.blake2b
    from_bytes = int.from_bytes
    shingle_ints: list[int] = []
    seen_s: set[int] = set()
    for i in range(0, n_win, stride):
        s_bytes = " ".join(toks[i : i + ngram]).encode("utf-8", errors="ignore")
        val = from_bytes(blake2b(s_bytes, digest_size=8).digest(), "big")
        if val not in seen_s:
            seen_s.add(val)
            shingle_ints.append(val)
    if len(shingle_ints) < 12:
        return []

    if np is not None and _NP_MH_A is not None and _NP_MH_B is not None:
        arr = np.fromiter(shingle_ints, dtype=np.uint64, count=len(shingle_ints))[None, :]
        with np.errstate(over="ignore"):
            hashes = (_NP_MH_A * arr) + _NP_MH_B
        sig = hashes.min(axis=1).tolist()
    else:
        sig = []
        mask = _MASK64
        for a, b in _MINHASH_COEFFS:
            sig.append(min(((a * x + b) & mask) for x in shingle_ints))

    bands: list[str] = []
    for band_idx in range(_MINHASH_BANDS):
        chunk = sig[band_idx * _MINHASH_ROWS : (band_idx + 1) * _MINHASH_ROWS]
        raw = f"{band_idx}:" + ",".join(str(x) for x in chunk)
        h = blake2b(raw.encode("ascii"), digest_size=5).hexdigest()
        bands.append(f"{band_idx:x}:{h}")
    return bands


def _build_quantum_import_regex(pkgs: Iterable[str]) -> re.Pattern[str]:
    escaped = "|".join(sorted({re.escape(p.lower()) for p in pkgs if p}, key=len, reverse=True))
    return re.compile(
        rf"(?im)^\s*(?:from\s+(?:{escaped})(?:\.[A-Za-z0-9_]+)*\s+import\b|import\s+(?:{escaped})(?:\.[A-Za-z0-9_]+)*(?:\s+as\b|\s*,|\s*$))"
    )


def _extract_host_and_prefix(url: str) -> tuple[str, str]:
    try:
        u = url.strip()
        if "://" not in u:
            u = "https://" + u
        parsed = urlparse(u)
        host = (parsed.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        path = (parsed.path or "").lower().rstrip("/")
        return host, f"{host}{path}"
    except Exception:
        return "", ""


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


# ---------------------------------------------------------------------------
# Domain-First Exclusion Index
# ---------------------------------------------------------------------------

class DomainExclusionIndex:
    """Domain-First exclusion index exported from L1 + L2 for L0 reverse scrubbing."""

    def __init__(self, *, mode: str = "bootstrap") -> None:
        self.mode: str = mode  # "bootstrap" or "final_v4"
        self.l1_arxiv_ids: set[str] = set()
        self.l1_dois: set[str] = set()
        self.l1_title_hashes: set[str] = set()
        self.quantum_domains: set[str] = set(CURATED_QUANTUM_DOMAINS)
        self.l2_repo_names: set[str] = set(FLAGSHIP_112_QUANTUM_REPOS) | set(EXTRA_KNOWN_QUANTUM_REPOS)
        self.quantum_package_imports: set[str] = set(QUANTUM_PACKAGE_IMPORTS)
        self.exact_text_sha256: set[str] = set()
        self.minhash_band_keys: set[str] = set()
        self.ingested_shards: list[dict[str, Any]] = []
        self._import_re: re.Pattern[str] = _build_quantum_import_regex(self.quantum_package_imports)
        self._domain_hosts: set[str] = set()
        self._domain_prefixes: list[str] = []
        self._rebuild_caches()

    def _rebuild_caches(self) -> None:
        self._import_re = _build_quantum_import_regex(self.quantum_package_imports)
        self._domain_hosts = {d for d in self.quantum_domains if "/" not in d}
        self._domain_prefixes = sorted(d for d in self.quantum_domains if "/" in d)

    def ingest_shard(
        self,
        shard_path: Path,
        *,
        layer: str = "auto",
        include_minhash: bool = True,
        max_minhash_docs_per_shard: int = 50_000,
    ) -> dict[str, Any]:
        """Ingest an L1 or L2 `.jsonl`/`.jsonl.zst` shard and extract Domain-First fingerprints."""
        t0 = time.time()
        name_low = shard_path.name.lower()
        if layer == "auto":
            if any(k in name_low for k in ("l2", "sdk", "code", "repo", "github_quantum_sdk")):
                layer = "L2"
            else:
                layer = "L1"

        docs = 0
        n_arxiv = 0
        n_doi = 0
        n_title = 0
        n_repo = 0
        n_sha = 0
        n_mh_docs = 0

        for rec in iter_jsonl_or_zst(shard_path):
            docs += 1
            txt = str(rec.get("text") or "")
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else (
                rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            )

            # 1. Exact text SHA-256
            norm = normalize_text_for_sha(txt)
            if len(norm) >= 60:
                self.exact_text_sha256.add(_sha256(norm))
                n_sha += 1

            # 2. MinHash LSH bands (capped per shard to keep index compact & fast)
            if include_minhash and n_mh_docs < max_minhash_docs_per_shard and len(norm) >= 250:
                bands = compute_minhash_bands(txt)
                if bands:
                    self.minhash_band_keys.update(bands)
                    n_mh_docs += 1

            # 3. L1 metadata (arXiv ID, DOI, normalized title, domain URL)
            aid_raw = str(
                rec.get("arxiv_id")
                or meta.get("arxiv_id")
                or meta.get("base_id")
                or ""
            )
            if not aid_raw:
                id_cand = str(rec.get("id") or rec.get("doc_id") or "")
                m_a = _RE_ARXIV_ID.search(id_cand + " " + txt[:400])
                if m_a and ("arxiv" in str(rec.get("source") or "").lower() or "arxiv" in (id_cand + txt[:400]).lower()):
                    aid_raw = m_a.group(1)
            if aid_raw:
                m_a = _RE_ARXIV_ID.search(aid_raw)
                if m_a:
                    self.l1_arxiv_ids.add(strip_arxiv_version(m_a.group(1)))
                    n_arxiv += 1

            doi_raw = str(rec.get("doi") or meta.get("doi") or "")
            if not doi_raw and layer == "L1":
                m_d = _RE_DOI.search(txt[:800])
                if m_d:
                    doi_raw = m_d.group(1)
            if doi_raw:
                self.l1_dois.add(doi_raw.strip().lower().rstrip(".,;)"))
                n_doi += 1

            title = str(rec.get("title") or meta.get("title") or "").strip()
            if not title and txt:
                mt = _RE_TIER_TITLE.search(txt[:600]) or _RE_LATEX_TITLE.search(txt[:4096])
                if mt:
                    title = mt.group(1).strip()
                else:
                    first_ln = txt[:300].splitlines()[0].strip() if txt[:300].splitlines() else ""
                    if first_ln.startswith("# ") and len(first_ln) >= 18:
                        title = first_ln[2:].strip()
            if len(title) >= 15:
                self.l1_title_hashes.add(normalize_title_hash(title))
                n_title += 1

            # 4. L2 repo_name (`owner/repo`)
            repo = str(
                rec.get("repo_name")
                or rec.get("repo")
                or meta.get("repo_name")
                or meta.get("repo")
                or ""
            ).strip().lower()
            if "/" not in repo:
                repo = ""
            if not repo:
                m_r = _RE_REPO_HEADER.search(txt[:400])
                if m_r:
                    repo = m_r.group(1).lower()
            if not repo:
                url_str = str(rec.get("url") or meta.get("repo_url") or meta.get("url") or "")
                m_g = _RE_GH_URL.search(url_str)
                if m_g:
                    repo = m_g.group(1).lower().rstrip("/")
                    if repo.endswith(".git"):
                        repo = repo[:-4]
            if repo and "/" in repo:
                self.l2_repo_names.add(repo)
                n_repo += 1

        info = {
            "shard": str(shard_path),
            "layer": layer,
            "docs": docs,
            "arxiv_ids": n_arxiv,
            "dois": n_doi,
            "titles": n_title,
            "repos": n_repo,
            "exact_sha256": n_sha,
            "minhash_docs": n_mh_docs,
            "elapsed_s": round(time.time() - t0, 1),
        }
        self.ingested_shards.append(info)
        return info

    # --- L0 Reverse-Scrubbing Gate ---

    def check_l0_doc(
        self,
        text: str,
        *,
        url: str = "",
        repo_name: str = "",
        arxiv_id: str = "",
        doi: str = "",
        title: str = "",
        categories: str = "",
        bucket: str = "",
        metadata: dict[str, Any] | None = None,
        check_minhash: bool = True,
        min_minhash_band_hits: int = 2,
    ) -> tuple[bool, str]:
        """Return `(should_exclude_from_L0, reason)` applying Domain-First reverse scrubbing."""
        meta = metadata or {}
        b_low = (bucket or "").lower()

        # 1. arXiv ID overlap with L1
        aid = arxiv_id or str(meta.get("arxiv_id") or "")
        if aid:
            m = _RE_ARXIV_ID.search(aid)
            if m and strip_arxiv_version(m.group(1)) in self.l1_arxiv_ids:
                return True, f"domain_first:l1_arxiv_id:{strip_arxiv_version(m.group(1))}"
        if url and "arxiv.org" in url.lower():
            m = _RE_ARXIV_ID.search(url)
            if m and strip_arxiv_version(m.group(1)) in self.l1_arxiv_ids:
                return True, f"domain_first:l1_arxiv_url:{strip_arxiv_version(m.group(1))}"

        # 2. DOI overlap with L1
        d_val = (doi or str(meta.get("doi") or "")).strip().lower().rstrip(".,;)")
        if d_val and d_val in self.l1_dois:
            return True, f"domain_first:l1_doi:{d_val}"

        # 3. `quant-ph` category in peS2o / literature replay bucket
        cats = (categories or str(meta.get("categories") or "") + " " + str(meta.get("fieldsOfStudy") or "")).lower()
        if "quant-ph" in cats:
            return True, "domain_first:quant_ph_category"

        # 4. Paper/book title hash overlap with L1
        t_val = (title or str(meta.get("title") or "")).strip()
        if len(t_val) >= 15 and normalize_title_hash(t_val) in self.l1_title_hashes:
            return True, "domain_first:l1_title_hash"

        # 5. Curated L1-B/D quantum URL domain match
        u_val = url or str(meta.get("url") or meta.get("source_url") or "")
        if u_val:
            host, host_path = _extract_host_and_prefix(u_val)
            if host:
                if host in self._domain_hosts or any(host.endswith("." + h) for h in self._domain_hosts):
                    return True, f"domain_first:quantum_domain_url:{host}"
                for pref in self._domain_prefixes:
                    if host_path.startswith(pref):
                        return True, f"domain_first:quantum_url_prefix:{pref}"
            m_g = _RE_GH_URL.search(u_val)
            if m_g and m_g.group(1).lower() in self.l2_repo_names:
                return True, f"domain_first:l2_repo_url:{m_g.group(1).lower()}"

        # 6. L2 repository name match (`owner/repo`)
        r_val = (
            repo_name
            or str(meta.get("repo_name") or meta.get("max_stars_repo_name") or meta.get("repo") or "")
        ).strip().lower()
        if r_val and r_val in self.l2_repo_names:
            return True, f"domain_first:l2_repo_name:{r_val}"

        if not text:
            return False, ""

        # 7. Quantum SDK import / OpenQASM / Stim code signatures (strips quantum code fragments from L0!)
        if self._import_re.search(text):
            m_imp = self._import_re.search(text)
            tok = (m_imp.group(0).strip()[:48]) if m_imp else "quantum_import"
            return True, f"domain_first:quantum_code_import:{tok}"
        if _RE_QASM_SYNTAX.search(text):
            return True, "domain_first:openqasm_syntax"
        if _RE_STIM_SYNTAX.search(text):
            return True, "domain_first:stim_qec_syntax"
        if _RE_JULIA_Q_IMPORT.search(text):
            return True, "domain_first:julia_quantum_import"

        # 8. peS2o / scientific paper bucket: strip quantum papers even if missing arXiv ID/DOI
        if "pes2o" in b_low or "paper" in b_low or "s2orc" in b_low:
            head_low = (t_val + "\n" + text[:3000]).lower()
            kw_hits = sum(1 for kw in _PES2O_QUANTUM_KEYWORDS if kw in head_low)
            if kw_hits >= 3:
                return True, f"domain_first:pes2o_quantum_paper_kw>={kw_hits}"

        # 9. Exact normalized SHA-256 overlap with L1 ∪ L2
        norm = normalize_text_for_sha(text)
        if len(norm) >= 60 and _sha256(norm) in self.exact_text_sha256:
            return True, "domain_first:exact_sha256_l1_l2"

        # 10. MinHash LSH near-duplicate overlap with L1 ∪ L2 (requires >= 2/16 bands)
        if check_minhash and self.minhash_band_keys and len(norm) >= 250:
            bands = compute_minhash_bands(text)
            if bands:
                hits = sum(1 for b in bands if b in self.minhash_band_keys)
                if hits >= min_minhash_band_hits:
                    return True, f"domain_first:minhash_lsh_hits={hits}"

        return False, ""

    # --- Persistence ---

    def summary_counts(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "flagship_112_count": len(FLAGSHIP_112_QUANTUM_REPOS),
            "l1_arxiv_ids": len(self.l1_arxiv_ids),
            "l1_dois": len(self.l1_dois),
            "l1_title_hashes": len(self.l1_title_hashes),
            "quantum_domains": len(self.quantum_domains),
            "l2_repo_names": len(self.l2_repo_names),
            "quantum_package_imports": len(self.quantum_package_imports),
            "exact_text_sha256": len(self.exact_text_sha256),
            "minhash_band_keys": len(self.minhash_band_keys),
            "ingested_shards": len(self.ingested_shards),
        }

    def save(self, out_path: Path) -> dict[str, Any]:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        counts = self.summary_counts()
        sorted_repos = sorted(self.l2_repo_names)
        sorted_sha = sorted(self.exact_text_sha256)
        payload = {
            "version": "4.0.0",
            "mode": self.mode,
            "counts": counts,
            "ingested_shards": self.ingested_shards,
            "l1_arxiv_ids": sorted(self.l1_arxiv_ids),
            "l1_dois": sorted(self.l1_dois),
            "l1_title_hashes": sorted(self.l1_title_hashes),
            "quantum_domains": sorted(self.quantum_domains),
            "l2_repo_names": sorted_repos,
            "l2_repos": sorted_repos,  # alias for direct JSON consumers (e.g. l0_replay_v4.py)
            "quantum_package_imports": sorted(self.quantum_package_imports),
            "exact_text_sha256": sorted_sha,
            "exact_sha256": sorted_sha,  # alias for direct JSON consumers (e.g. l0_replay_v4.py)
            "minhash_band_keys": sorted(self.minhash_band_keys),
        }
        serialized = json.dumps(payload, ensure_ascii=False)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        if str(out_path).endswith(".gz"):
            with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
                gz.write(serialized)
        else:
            tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(out_path)
        return counts

    @classmethod
    def load(cls, path: Path | str) -> "DomainExclusionIndex":
        p = Path(path)
        if str(p).endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                data = json.load(gz)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
        inst = cls(mode=str(data.get("mode") or "final_v4"))
        inst.l1_arxiv_ids = set(data.get("l1_arxiv_ids", []))
        inst.l1_dois = set(data.get("l1_dois", []))
        inst.l1_title_hashes = set(data.get("l1_title_hashes", []))
        inst.quantum_domains = set(data.get("quantum_domains", CURATED_QUANTUM_DOMAINS))
        inst.l2_repo_names = set(data.get("l2_repo_names") or data.get("l2_repos") or FLAGSHIP_112_QUANTUM_REPOS)
        inst.quantum_package_imports = set(data.get("quantum_package_imports", QUANTUM_PACKAGE_IMPORTS))
        inst.exact_text_sha256 = set(data.get("exact_text_sha256") or data.get("exact_sha256") or [])
        inst.minhash_band_keys = set(data.get("minhash_band_keys", []))
        inst.ingested_shards = list(data.get("ingested_shards", []))
        inst._rebuild_caches()
        return inst


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Domain-First Exclusion Index v4.0 from L1 + L2 shards")
    parser.add_argument("--l1-shards", nargs="*", default=[], help="L1 literature/textbook/theses/SE JSONL(.zst) shards or dirs")
    parser.add_argument("--l2-shards", nargs="*", default=[], help="L2 quantum code/notebook/PR JSONL(.zst) shards or dirs")
    parser.add_argument("--l1-dedup-index", type=Path, default=None, help="Optional L1 l1a_arxiv_dedup_index.json to absorb arXiv IDs/DOIs/titles")
    parser.add_argument("--l2-manifest", type=Path, default=None, help="Optional L2 l2_domain_exclusion_manifest.json to absorb repos/SHAs/imports")
    parser.add_argument("--extra-repos-file", type=Path, default=None, help="Optional JSON/TXT list of extra L2 owner/repo names")
    parser.add_argument("--mode", default="final_v4", choices=["bootstrap", "final_v4"])
    parser.add_argument("--no-minhash", action="store_true", help="Disable MinHash band export for ultra-lightweight index")
    parser.add_argument("--max-minhash-per-shard", type=int, default=35_000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--out-gz", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    idx = DomainExclusionIndex(mode=args.mode)

    def _expand(items: list[str]) -> list[Path]:
        out: list[Path] = []
        for s in items:
            p = Path(s)
            if p.is_dir():
                out.extend(sorted(p.rglob("*.jsonl.zst")))
                out.extend(sorted(p.rglob("*.jsonl")))
            elif p.is_file():
                out.append(p)
        return out

    if args.l1_dedup_index and args.l1_dedup_index.exists():
        dd = json.loads(args.l1_dedup_index.read_text(encoding="utf-8"))
        n_a0, n_d0, n_t0 = len(idx.l1_arxiv_ids), len(idx.l1_dois), len(idx.l1_title_hashes)
        for aid in dd.get("arxiv_ids") or []:
            if isinstance(aid, str) and aid.strip():
                idx.l1_arxiv_ids.add(strip_arxiv_version(aid))
        for p in dd.get("papers") or []:
            if not isinstance(p, dict):
                continue
            aid = str(p.get("arxiv_id") or "").strip()
            if aid:
                idx.l1_arxiv_ids.add(strip_arxiv_version(aid))
            doi = str(p.get("doi") or "").strip().lower().rstrip(".,;)")
            if doi:
                idx.l1_dois.add(doi)
            tit = str(p.get("title") or "").strip()
            if len(tit) >= 15:
                idx.l1_title_hashes.add(normalize_title_hash(tit))
        print(
            f"[DOM-IDX] Absorbed {args.l1_dedup_index.name}: "
            f"+{len(idx.l1_arxiv_ids)-n_a0:,} arxiv_ids, +{len(idx.l1_dois)-n_d0:,} dois, +{len(idx.l1_title_hashes)-n_t0:,} titles",
            flush=True,
        )

    if args.l2_manifest and args.l2_manifest.exists():
        lm = json.loads(args.l2_manifest.read_text(encoding="utf-8"))
        n_r0, n_s0, n_i0 = len(idx.l2_repo_names), len(idx.exact_text_sha256), len(idx.quantum_package_imports)
        for r in lm.get("l2_repos_lower") or lm.get("l2_repos") or lm.get("repos") or []:
            if isinstance(r, str) and "/" in r:
                idx.l2_repo_names.add(r.strip().lower())
        for sh in lm.get("l2_exact_doc_sha256") or lm.get("exact_sha256") or []:
            if isinstance(sh, str) and len(sh) >= 32:
                idx.exact_text_sha256.add(sh.strip().lower())
        # Absorb genuine quantum/chemistry/tensor package imports (skip generic non-quantum names)
        _general_pkg_skip = frozenset({
            "numpy", "scipy", "sympy", "jax", "torch", "networkx", "core", "bench",
            "base", "test", "utils", "common", "lib", "api", "cli", "src", "client",
        })
        for pkg in lm.get("quantum_package_imports_112") or lm.get("quantum_package_imports") or []:
            if isinstance(pkg, str):
                pl = pkg.strip().lower()
                if pl and pl not in _general_pkg_skip and len(pl) >= 3:
                    idx.quantum_package_imports.add(pl)
        print(
            f"[DOM-IDX] Absorbed {args.l2_manifest.name}: "
            f"+{len(idx.l2_repo_names)-n_r0:,} repos, +{len(idx.exact_text_sha256)-n_s0:,} exact_sha256, "
            f"+{len(idx.quantum_package_imports)-n_i0:,} pkg_imports",
            flush=True,
        )

    if args.extra_repos_file and args.extra_repos_file.exists():
        txt = args.extra_repos_file.read_text(encoding="utf-8")
        try:
            raw = json.loads(txt)
            if isinstance(raw, list):
                for r in raw:
                    if isinstance(r, str) and "/" in r:
                        idx.l2_repo_names.add(r.strip().lower())
            elif isinstance(raw, dict):
                for r in raw.get("repos", []) or raw.get("l2_repo_names", []):
                    if isinstance(r, str) and "/" in r:
                        idx.l2_repo_names.add(r.strip().lower())
        except json.JSONDecodeError:
            for ln in txt.splitlines():
                ln = ln.strip().lower()
                if ln and "/" in ln and not ln.startswith("#"):
                    idx.l2_repo_names.add(ln)

    for sp in _expand(args.l1_shards):
        info = idx.ingest_shard(
            sp,
            layer="L1",
            include_minhash=not args.no_minhash,
            max_minhash_docs_per_shard=args.max_minhash_per_shard,
        )
        gc.collect()
        print(
            f"[DOM-L1] {sp.name:<44} docs={info['docs']:>7,} arxiv={info['arxiv_ids']:>6,} "
            f"doi={info['dois']:>5,} title={info['titles']:>6,} mh={info['minhash_docs']:>6,} ({info['elapsed_s']}s)",
            flush=True,
        )

    for sp in _expand(args.l2_shards):
        info = idx.ingest_shard(
            sp,
            layer="L2",
            include_minhash=not args.no_minhash,
            max_minhash_docs_per_shard=args.max_minhash_per_shard,
        )
        gc.collect()
        print(
            f"[DOM-L2] {sp.name:<44} docs={info['docs']:>7,} repos={info['repos']:>6,} "
            f"sha={info['exact_sha256']:>6,} mh={info['minhash_docs']:>6,} ({info['elapsed_s']}s)",
            flush=True,
        )

    idx._rebuild_caches()
    counts = idx.save(args.out)
    out_mb = round(args.out.stat().st_size / 1e6, 2)
    if args.out_gz:
        idx.save(args.out_gz)

    print(
        f"[DOM-DONE] mode={args.mode} out={args.out} ({out_mb} MB, {time.time() - t0:.1f}s)\n"
        f"           counts={json.dumps(counts, ensure_ascii=False)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
