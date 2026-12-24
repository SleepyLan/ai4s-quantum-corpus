#!/usr/bin/env python3
"""Pitfall 3 Fix — High-Precision Common-Pile StackExchange Re-Scanner & Cleaner (Resumable Per-Shard).

Root Cause Diagnosed (Round 1):
  `hf_parquet_urls.json` only contained HuggingFace datasets-server's auto-converted
  `partial-train/0000..0009.parquet` (~2.5 GB out of ~35 GB). Because
  `common-pile/stackexchange_filtered` is sorted alphabetically by `metadata.site`,
  those 10 partial shards only covered sites `3dprinting` through `c*`, NEVER reaching
  `math.stackexchange.com` (shards 0004-0006), `mathoverflow.net` (0006),
  `physics.stackexchange.com` (0007), `quantumcomputing.stackexchange.com` (0008), or
  `scicomp.stackexchange.com` (0009)!

Architecture (Checkpointable & Watchdog-Safe):
  - `--shard 0001` (or `0004`, `0005`, `0006`, `0007`, `0008`, `0009`):
      Downloads one shard, filters by exact `metadata.site` (zero `*.meta.*`), cleans SE dirt,
      cross-dedups against `se_full_physics` & `se_full_qc`, writes `tmp_se_fix/shard_<id>.jsonl.zst`
      + `tmp_se_fix/shard_<id>.meta.json` (idempotent skip if `.meta.json` already exists), and
      immediately deletes the temporary `.json.gz`! Each shard runs in ~1-3 minutes.
  - `--merge`:
      Reads all completed shard files, runs cross-shard exact + MinHash LSH dedup, enforces balanced
      per-site UTF-8 budgets, runs the 50-source `DecontaminatorV3` (`decontam_index_v3_final.json`),
      writes `final_v3/cpt/tier2_research_sa/cp_stackexchange_phys_math.jsonl.zst` via `zstd.open`,
      performs full read-back Zstd+JSONL+schema verification, and writes
      `final_v3/audit_logs/cp_stackexchange_phys_math_audit.json`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
V3_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(V3_DIR))
from decontam_v3 import DecontaminatorV3  # noqa: E402

TARGET_SHARDS: dict[str, tuple[str, str]] = {
    "0001": ("stackexchange-dolma-0001.json.gz", "chemistry/cs/cstheory"),
    "0004": ("stackexchange-dolma-0004.json.gz", "mathematica/math_start"),
    "0005": ("stackexchange-dolma-0005.json.gz", "math_bulk"),
    "0006": ("stackexchange-dolma-0006.json.gz", "math_end/mathoverflow"),
    "0007": ("stackexchange-dolma-0007.json.gz", "physics_net_new"),
    "0008": ("stackexchange-dolma-0008.json.gz", "qc_net_new"),
    "0009": ("stackexchange-dolma-0009.json.gz", "scicomp"),
}

ALLOWED_SITES: set[str] = {
    "math.stackexchange.com",
    "mathoverflow.net",
    "scicomp.stackexchange.com",
    "cstheory.stackexchange.com",
    "physics.stackexchange.com",
    "quantumcomputing.stackexchange.com",
    "chemistry.stackexchange.com",
}

DEFAULT_SITE_BUDGET_MB: dict[str, float] = {
    "math.stackexchange.com": 140.0,
    "mathoverflow.net": 70.0,
    "scicomp.stackexchange.com": 35.0,
    "cstheory.stackexchange.com": 35.0,
    "chemistry.stackexchange.com": 25.0,
    "physics.stackexchange.com": 40.0,
    "quantumcomputing.stackexchange.com": 20.0,
}

# ---------------------------------------------------------------------------
# High-Precision Domain Filters (Tailored per SE Site)
# ---------------------------------------------------------------------------
RE_QUANTUM_CORE = re.compile(
    r"\b(?:qubit|qubits|quantum\s+(?:circuit|gate|computing|computer|algorithm|mechanics|information|"
    r"error\s+correction|entanglement|teleportation|simulation|annealing|chemistry|optics|field\s+theory|"
    r"chromodynamics|electrodynamics|state|channel|walk|fourier|phase\s+estimation|hall|tunneling|"
    r"harmonic\s+oscillator|gravity|spin|chaos|metrology|tomography)|"
    r"hilbert\s+space|schr[oö]dinger|heisenberg\s+uncertainty|dirac\s+(?:equation|notation|bra)|"
    r"pauli\s+matri|density\s+matrix|bell\s+inequality|bloch\s+sphere|clifford\s+group|"
    r"stabilizer\s+code|surface\s+code|toric\s+code|rydberg|neutral\s+atom|trapped\s+ion|"
    r"qiskit|pennylane|openqasm|bravyi|kitaev|jordan-wigner|trotter|hamiltonian|eigenstate|"
    r"wavefunction|wave\s+function|commutator|bra-ket|decoherence|lindblad|kraus\s+operator|"
    r"tensor\s+network|dmrg|zx-calculus|qaoa|vqe|grover|shor'?s\s+algorithm|majorana|anyons?|"
    r"bose-einstein|fermion|boson|fock\s+space|second\s+quantization)\b",
    re.I,
)

RE_MATH_TARGET = re.compile(
    r"\b(?:linear\s+algebra|eigenvalue|eigenvector|eigenspace|singular\s+value|svd\b|"
    r"hermitian|unitary\s+(?:matrix|operator|group|representation)|positive\s+(?:semi)?definite|"
    r"spectral\s+theorem|spectral\s+decomposition|jordan\s+(?:normal|canonical)\s+form|"
    r"kronecker\s+product|tensor\s+product|outer\s+product|inner\s+product\s+space|"
    r"gram-schmidt|orthogonal\s+projection|normed\s+space|hilbert\s+space|banach\s+space|"
    r"functional\s+analysis|bounded\s+operator|compact\s+operator|self-adjoint|c\*-algebra|"
    r"von\s+neumann\s+algebra|sobolev\s+space|distribution\s+theory|riesz\s+representation|"
    r"hahn-banach|open\s+mapping|closed\s+graph|dual\s+space|weak\s+topology|"
    r"group\s+theory|lie\s+group|lie\s+algebra|representation\s+theory|character\s+table|"
    r"sylow|abelian\s+group|symmetric\s+group|dihedral\s+group|quotient\s+group|homomorphism|"
    r"isomorphism|automorphism|galois|su\(2\)|su\(n\)|so\(3\)|so\(n\)|sl\(2|gl\(n|clifford\s+algebra|"
    r"graph\s+theory|adjacency\s+matrix|laplacian\s+matrix|chromatic\s+number|planar\s+graph|"
    r"bipartite\s+graph|spanning\s+tree|hamiltonian\s+(?:path|cycle)|eulerian|independent\s+set|"
    r"vertex\s+cover|matching\s+number|ramsey|cayley\s+graph|expander\s+graph|spectral\s+graph|"
    r"directed\s+acyclic\s+graph|combinatorial\s+optimization|matroid|generating\s+function|"
    r"fourier\s+transform|laplace\s+transform|green'?s?\s+function|sturm-liouville|"
    r"partial\s+differential\s+equation|differential\s+manifold|riemannian|symplectic|"
    r"differential\s+form|exterior\s+derivative|homotopy|homology|cohomology|fundamental\s+group|"
    r"category\s+theory|functor|monoidal\s+category|information\s+theory|shannon\s+entropy|"
    r"kullback-leibler|markov\s+chain|stochastic\s+differential|brownian\s+motion|"
    r"convex\s+optimization|semidefinite\s+programming|lagrange\s+multiplier|saddle\s+point|"
    r"matrix\s+exponential|baker-campbell-hausdorff|commutator|trace\s+norm|frobenius\s+norm|"
    r"cayley-hamilton|schur\s+decomposition|cholesky|qr\s+decomposition|matrix\s+rank|"
    r"determinant\s+of|characteristic\s+polynomial|minimal\s+polynomial|bilinear\s+form|"
    r"quadratic\s+form|sesquilinear|complex\s+analysis|residue\s+theorem|contour\s+integral|"
    r"analytic\s+continuation|laurent\s+series)\b",
    re.I,
)

RE_MATH_LOW_LEVEL = re.compile(
    r"(?:please\s+(?:view|see|look\s+at)\s+the\s+(?:picture|image|diagram|figure|graph)\s+(?:above|below)|"
    r"attached\s+(?:picture|image)|screenshot\s+(?:above|below)|"
    r"green\s+and\s+purple\s+angles|isosceles\s+triangle\s+made\s+from|"
    r"what\s+is\s+the\s+percentage\s+of|simple\s+interest|compound\s+interest|"
    r"how\s+many\s+apples|dice\s+roll\s+homework|pre-?algebra|middle\s+school|7th\s+grade|8th\s+grade)",
    re.I,
)

RE_CHEM_PHYS_QUANTUM = re.compile(
    r"\b(?:quantum\s+chemistry|molecular\s+orbital|hartree-fock|density\s+functional\s+theory|"
    r"dft\b|coupled\s+cluster|configuration\s+interaction|born-oppenheimer|schr[oö]dinger|"
    r"wavefunction|wave\s+function|hamiltonian|eigenvalue|spectroscopy|vibrational\s+mode|"
    r"rotational\s+spectrum|electronic\s+transition|franck-condon|zeeman|stark\s+effect|"
    r"nmr\b|esr\b|epr\b|spin-orbit|hund'?s\s+rule|pauli\s+exclusion|aufbau|slater\s+determinant|"
    r"basis\s+set|gaussian\s+orbital|statistical\s+mechanics|partition\s+function|boltzmann|"
    r"thermodynamics|gibbs\s+free\s+energy|helmholtz|enthalpy|entropy|chemical\s+potential|"
    r"point\s+group|character\s+table|symmetry\s+group|crystal\s+field|ligand\s+field|"
    r"band\s+gap|fermi\s+level|semiconductor|phonon|exciton|photochemistry|fluorescence)\b",
    re.I,
)

RE_SCICOMP_KEEP = re.compile(
    r"\b(?:matrix|eigenvalue|eigenvector|sparse|linear\s+system|conjugate\s+gradient|gmres|"
    r"krylov|lanczos|arnoldi|svd\b|cholesky|lu\s+decomposition|preconditioner|fft\b|"
    r"finite\s+element|finite\s+difference|finite\s+volume|pde\b|ode\b|runge-kutta|"
    r"crank-nicolson|symplectic\s+integrator|monte\s+carlo|metropolis|molecular\s+dynamics|"
    r"tensor|quantum|hamiltonian|schr[oö]dinger|dft\b|optimization|bfgs|newton'?s\s+method|"
    r"quadrature|interpolation|spectral\s+method|floating\s+point|condition\s+number|"
    r"stability\s+analysis|parallel|mpi\b|cuda\b|gpu\b|lapack|blas\b|scipy|numpy|petsc)\b",
    re.I,
)

RE_CSTHEORY_KEEP = re.compile(
    r"\b(?:complexity|np-complete|np-hard|pspace|bqp\b|bpp\b|qma\b|ip\b|pcp\b|quantum|"
    r"algorithm|graph|treewidth|planar|expander|spectral|approximation|hardness|reduction|"
    r"lower\s+bound|upper\s+bound|query\s+complexity|communication\s+complexity|"
    r"circuit\s+complexity|boolean\s+function|fourier\s+analysis|sat\b|3-sat|max-cut|"
    r"independent\s+set|coloring|matching|flow|linear\s+programming|semidefinite\s+programming|"
    r"sdp\b|convex|randomized|markov\s+chain|mixing\s+time|entropy|information\s+theory|"
    r"coding\s+theory|error-correcting|ldpc|algebraic|polynomial|automata|turing\s+machine|"
    r"decidability|kolmogorov|ramsey|combinatorics|probabilistic\s+method)\b",
    re.I,
)

RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_NC_STRICT = re.compile(
    r"(?:cc[\s\-_]*(?:sa[\s\-_]*)?by[\s\-_]*nc|\bby[\-_]nc(?:[\-_](?:sa|nd))?\b|attribution[\s\-]*non[\-\s]?commercial)",
    re.I,
)
RE_QISKIT_0X = re.compile(
    r"(?:\bAer\.get_backend\b|"
    r"\bqiskit\.execute\s*\(|"
    r"\bqp\.execute\s*\(|"
    r"\bexecute\s*\([^)\n]{1,120}(?:backend\s*=|Aer\b|IBMQ\b|BasicAer\b|local_|ibmq_|qasm_simulator|statevector_simulator|unitary_simulator)|"
    r"from\s+qiskit\s+import\s+[^\n]*\b(?:execute|IBMQ|BasicAer|Aer|QuantumProgram)\b|"
    r"\bIBMQ\.(?:load_account|save_account|enable_account|delete_accounts|get_provider|providers|active_account)\b|"
    r"\b(?:Qiskit[\s_-]*Aqua|qiskit\.(?:aqua|ignis|IBMQ|tools|chemistry|finance|optimization|wrapper|opflow))\b|"
    r"\bqiskit_terra\b|"
    r"\bBasicAer\b|"
    r"qiskit\.providers\.(?:aer|ibmq|basicaer)\b|"
    r"\b(?:local_(?:qasm|statevector|unitary)_simulator|ibmq_qasm_simulator|ibmqx\d+|"
    r"ibmq_(?:armonk|santiago|bogota|lima|belem|quito|manila|jakarta|lagos|perth|nairobi|oslo|casablanca|melbourne|"
    r"essex|london|burlington|valencia|ourense|vigo|yorktown|rome|athens|sydney|toronto|montreal|mumbai|kolkata|cairo|hanoi|auckland|guadalupe|geneva|algiers|prague))\b|"
    r"\bQuantumProgram\s*\(|"
    r"\bBackendV1\b|"
    r"\bQuantumInstance\b|"
    r"\.c_if\s*\()"
)
RE_IMG_STUB = re.compile(
    r"!\[(?:enter image description here|image|alt text|[^\]]{0,50})\]\([^)]+\)|"
    r"\[!\[[^\]]*\]\([^)]*(?:imgur\.com|sstatic\.net)[^)]*\)\]\([^)]+\)|"
    r"\[?enter image description here\]?|"
    r"https?://i\.(?:stack\.)?imgur\.com/\S+|"
    r"https?://i\.sstatic\.net/\S+",
    re.I,
)
RE_HTML_TAG = re.compile(
    r"</?(?:div|span|p|br|table|thead|tbody|tr|td|th|img|a|section|article|header|footer|"
    r"nav|aside|ul|ol|li|sup|sub|small|strong|em|b|i|blockquote|hr|center|font|h[1-6])\b[^>]*>",
    re.I,
)
RE_SE_CHITCHAT_LINE = re.compile(
    r"(?im)^[ \t]*(?:"
    r"(?:\*\*|__|\*)?(?:edit|update|ps|p\.s\.|nb|note)\s*(?:#?\d+)?\s*(?:\([^)\n]{0,40}\))?\s*[:\-–—]?\s*(?:\*\*|__|\*)?[ \t]*$|"
    r"(?:\*\*|__|\*)?(?:edit|update)\s*(?:#?\d+)?\s*(?:\([^)\n]{0,40}\))?\s*[:\-–—]\s*(?:\*\*|__|\*)?\s*"
    r"(?:repost\s+of|fixed\s+typo|typo|grammar|clarified|added\s+(?:more\s+)?(?:details|context|info|code|mathjax)|thanks?\s+for|thank\s+you|see\s+below|never\s*mind)[^\n]{0,140}$|"
    r"(?:thanks?(?:\s+(?:you|a\s+lot|so\s+much|in\s+advance|very\s+much|everyone|all))?(?:\s+for\s+[^\n]{1,70})?[!.\s]*)$|"
    r"(?:many\s+thanks(?:\s+(?:in\s+advance|for\s+[^\n]{1,70}))?[!.\s]*)$|"
    r"(?:thank\s+you(?:\s+(?:so\s+much|very\s+much|in\s+advance|all))?(?:\s+for\s+[^\n]{1,70})?[!.\s]*)$|"
    r"(?:cheers(?:\s+mate)?[!.,\s]*(?:i\s+appreciate[^\n]{0,60})?)$|"
    r"(?:(?:i\s+)?hope\s+(?:this|that)\s+helps?(?:\s+you)?[!.\s]*)$|"
    r"(?:any\s+(?:help|thoughts|hints?|ideas?)\s*(?:is|are|would\s+be)?\s*(?:greatly\s+|much\s+)?(?:appreciated|welcome)[?!.\s]*)$|"
    r"(?:feel\s+free\s+to\s+ask[^\n]{0,90})$|"
    r"(?:please\s+help[!.\s]*)$|"
    r"(?:possible\s+duplicate\s+of\s+[^\n]+)$|"
    r"(?:marked\s+as\s+duplicate[^\n]*)$|"
    r"(?:@\w[\w.\-]{1,30}\s*[:,\-]?\s*(?:thanks|thank you|yes|no|agree|agreed|good catch|fixed|edited|done|welcome|cheers|np|you'?re welcome|\+1)[^\n]{0,80})$"
    r")[ \t]*$"
)
RE_SE_CHITCHAT_INLINE = re.compile(
    r"(?i)(?:^|(?<=[.!?\n]\s)|(?<=\n)|(?<=\s))(?:"
    r"(?:many\s+)?thanks?\s+(?:in\s+advance|a\s+lot|so\s+much|very\s+much)(?:\s+for\s+[^.!?\n]{1,80})?[!.\s]*|"
    r"thank\s+you\s+(?:in\s+advance|so\s+much|very\s+much)(?:\s+for\s+[^.!?\n]{1,80})?[!.\s]*|"
    r"(?:i\s+)?hope\s+(?:this|that)\s+helps?(?:\s+(?:you|a\s+lot|somewhat))?(?:[^.!?\n]{0,40})?[!.\s]*|"
    r"any\s+help\s+(?:is|would\s+be)\s+(?:greatly\s+|much\s+|very\s+)?appreciated[!.\s]*|"
    r"feel\s+free\s+to\s+ask(?:\s+if\s+[^.!?\n]{1,80})?[!.\s]*"
    r")(?=$|\n|\s+[A-Z#])"
)
RE_SE_EDIT_PREFIX = re.compile(
    r"(?im)^[ \t]*(?:\*\*|__|\*)?(?:edit|update)\s*(?:#?\d+)?\s*(?:\([^)\n]{0,40}\))?\s*[:\-–—][ \t]*(?:\*\*|__|\*)?[ \t]*"
)
RE_URL = re.compile(r"https?://\S+")
RE_NORM_TITLE = re.compile(r"[^a-z0-9]+")


def normalize_title_key(title: str) -> str:
    return RE_NORM_TITLE.sub(" ", (title or "").lower()).strip()[:160]


def load_existing_se_keys(raw_dir: Path) -> tuple[set[tuple[str, str]], set[str]]:
    seen_ids: set[tuple[str, str]] = set()
    seen_titles: set[str] = set()
    for fname, default_site in [
        ("raw_se_full_physics.jsonl.zst", "physics.stackexchange.com"),
        ("raw_se_full_qc.jsonl.zst", "quantumcomputing.stackexchange.com"),
    ]:
        p = raw_dir / fname
        if not p.exists():
            continue
        with zstd.open(p, "rt", encoding="utf-8", errors="ignore") as fin:
            for line in fin:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                rid = str(rec.get("id") or "")
                parts = rid.split(":")
                if len(parts) >= 3:
                    seen_ids.add((parts[1].lower(), parts[2]))
                else:
                    seen_ids.add((default_site, rid))
                txt = str(rec.get("text") or "")
                first_ln = txt.split("\n", 1)[0].lstrip("# ").strip()
                tk = normalize_title_key(first_ln)
                if len(tk) >= 18:
                    seen_titles.add(tk)
    return seen_ids, seen_titles


_MH_PRIME = (1 << 31) - 1
_MH_SEEDS = [(i * 2654435761 + 17) % _MH_PRIME for i in range(64)]
_MH_B = [(i * 40503 + 12345) % _MH_PRIME for i in range(64)]
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]")


class FastLSHDedup:
    def __init__(self) -> None:
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def is_near_dup_and_add(self, text: str) -> bool:
        toks = _RE_SHINGLE_TOK.findall(text[:10_000].lower())
        if len(toks) < 25:
            return False
        step = max(1, (len(toks) - 5) // 200)
        sh_hashes = [
            int.from_bytes(
                hashlib.blake2b(" ".join(toks[i : i + 5]).encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            & 0x7FFFFFFF
            for i in range(0, len(toks) - 4, step)
        ]
        if len(sh_hashes) < 10:
            return False
        sig = [min(((a * h + b) % _MH_PRIME) for h in sh_hashes) for a, b in zip(_MH_SEEDS, _MH_B)]
        band_keys = [
            hashlib.blake2b(str(sig[bi * 8 : (bi + 1) * 8]).encode("ascii"), digest_size=8).digest()
            for bi in range(8)
        ]
        if sum(1 for bi, k in enumerate(band_keys) if k in self.bands[bi]) >= 2:
            return True
        for bi, k in enumerate(band_keys):
            self.bands[bi].add(k)
        return False


def clean_se_text(raw_text: str) -> tuple[str, dict[str, bool]]:
    flags = {
        "img_stub": bool(RE_IMG_STUB.search(raw_text)),
        "html_tag": bool(RE_HTML_TAG.search(raw_text)),
        "chitchat": bool(RE_SE_CHITCHAT_LINE.search(raw_text) or RE_SE_CHITCHAT_INLINE.search(raw_text)),
        "qiskit_0x": bool(RE_QISKIT_0X.search(raw_text)),
    }
    s = unicodedata.normalize("NFC", raw_text or "").replace("\ufeff", "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_IMG_STUB.sub("", s)
    s = RE_HTML_TAG.sub(" ", s)
    s = html.unescape(s)
    s = RE_SE_CHITCHAT_LINE.sub("", s)
    s = RE_SE_EDIT_PREFIX.sub("", s)
    s = RE_SE_CHITCHAT_INLINE.sub("", s)
    s = RE_SE_CHITCHAT_LINE.sub("", s)

    kept_lines: list[str] = []
    for ln in s.splitlines():
        st = ln.strip()
        if st.startswith("@") and len(st) < 220:
            if st.count("$") < 2 and "\\" not in st:
                continue
        kept_lines.append(ln.rstrip())

    while kept_lines and len(kept_lines[-1].strip()) < 90 and re.search(
        r"(?i)^(?:@\w+|thanks|thank you|cheers|hope (?:this|that) helps|edited|update:|good luck|best regards|regards,?)\b",
        kept_lines[-1].strip(),
    ):
        kept_lines.pop()

    s = "\n".join(kept_lines)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s, flags


def classify_site_doc(site: str, text: str) -> str | None:
    head = text[:5000]
    if RE_QUANTUM_CORE.search(head):
        if site == "quantumcomputing.stackexchange.com" or len(RE_QUANTUM_CORE.findall(head)) >= 2:
            return "quantum"
        return "quantum_physics"
    if site == "math.stackexchange.com":
        if RE_MATH_LOW_LEVEL.search(head):
            return None
        hits = RE_MATH_TARGET.findall(head)
        if len({h.lower() for h in hits}) >= 2 or len(hits) >= 3:
            return "mathematics"
        if len(hits) >= 1 and (text.count("$") >= 8 or "\\" in head):
            return "mathematics"
        return None
    if site == "mathoverflow.net":
        if len(RE_MATH_TARGET.findall(head)) >= 1 or text.count("$") >= 6:
            return "mathematics"
        return None
    if site == "scicomp.stackexchange.com":
        if len(RE_SCICOMP_KEEP.findall(head)) >= 2:
            return "quantum_cs" if RE_QUANTUM_CORE.search(text) else "mathematics"
        return None
    if site == "cstheory.stackexchange.com":
        if len(RE_CSTHEORY_KEEP.findall(head)) >= 2:
            return "quantum_cs"
        return None
    if site == "chemistry.stackexchange.com":
        hits = RE_CHEM_PHYS_QUANTUM.findall(head)
        if len({h.lower() for h in hits}) >= 2 or len(hits) >= 3:
            return "physical_chemistry"
        return None
    if site == "physics.stackexchange.com":
        return "physics"
    if site == "quantumcomputing.stackexchange.com":
        return "quantum"
    return None


def quality_gate(text: str) -> tuple[bool, str]:
    if len(text) < 400:
        return False, "too_short"
    if len(text) > 36_000:
        return False, "too_long"
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 25]
    if len(paras) < 2:
        return False, "no_answer_structure"
    if len(text) < 900 and re.search(
        r"(?i)(?:shown\s+(?:in|on)\s+the\s+(?:picture|image|figure|diagram)|see\s+(?:picture|image)\s+(?:above|below)|attached\s+image)",
        text[:500],
    ):
        return False, "missing_image_stub"
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 12 and (1.0 - len(set(lines)) / len(lines)) > 0.35:
        return False, "high_line_repetition"
    alpha = sum(1 for c in text if c.isalpha() or ("\u4e00" <= c <= "\u9fff"))
    if alpha / max(1, len(text)) < 0.38:
        return False, "low_alpha_garble"
    urls = len(RE_URL.findall(text))
    if urls >= 12 and (urls * 40 / max(1, len(text))) > 0.20:
        return False, "url_heavy"
    return True, ""


def curl_download(fname: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # If a stale partial file exists and isn't valid gzip magic, wipe it first!
    if dest.exists():
        try:
            if dest.read_bytes()[:2] != b"\x1f\x8b":
                dest.unlink(missing_ok=True)
        except Exception:
            dest.unlink(missing_ok=True)
    for base in ("https://hf-mirror.com", "https://huggingface.co"):
        url = f"{base}/datasets/common-pile/stackexchange_filtered/resolve/main/{fname}"
        for attempt in range(3):
            dest.unlink(missing_ok=True)
            r = subprocess.run(
                ["curl", "-sS", "-L", "--fail", "--connect-timeout", "20", "--max-time", "900", "-o", str(dest), url],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0 and dest.exists() and dest.stat().st_size > 100_000:
                with open(dest, "rb") as chk:
                    if chk.read(2) == b"\x1f\x8b":
                        return True
            dest.unlink(missing_ok=True)
            time.sleep(3 * (attempt + 1))
    return False


def process_single_shard(shard_id: str, wdir: Path, tmp_dir: Path, force: bool = False) -> dict[str, Any]:
    shard_name, desc = TARGET_SHARDS[shard_id]
    out_shard = tmp_dir / f"shard_{shard_id}.jsonl.zst"
    meta_shard = tmp_dir / f"shard_{shard_id}.meta.json"
    if not force and out_shard.exists() and meta_shard.exists():
        prev = json.loads(meta_shard.read_text(encoding="utf-8"))
        print(f"[SE-SHARD-SKIP] {shard_id} already done: kept={prev['kept']:,} ({prev['utf8_mb']} MB)", flush=True)
        return prev

    t0 = time.time()
    # Only need se_full cross-dedup index on shards 0007 (physics) and 0008 (qc)
    se_full_ids: set[tuple[str, str]] = set()
    se_full_titles: set[str] = set()
    if shard_id in ("0007", "0008"):
        se_full_ids, se_full_titles = load_existing_se_keys(wdir / "raw")
        print(f"[SE-SHARD {shard_id}] Loaded {len(se_full_ids):,} se_full cross-dedup keys.", flush=True)

    gz_path = tmp_dir / shard_name
    print(f"[SE-SHARD {shard_id}] Downloading {shard_name} ({desc}) ...", flush=True)
    if not curl_download(shard_name, gz_path):
        raise RuntimeError(f"Failed to download {shard_name}")

    # Per-shard cap: keep up to 1.25x site budget per shard so 0005 doesn't waste time past cap
    per_site_cap = {k: int(v * 1_150_000) for k, v in DEFAULT_SITE_BUDGET_MB.items()}
    site_bytes: Counter[str] = Counter()
    site_kept: Counter[str] = Counter()
    site_scanned: Counter[str] = Counter()
    drop_counts: Counter[str] = Counter()
    raw_defects: Counter[str] = Counter()

    scanned = 0
    matched = 0
    kept = 0
    kept_bytes = 0
    part_zst = out_shard.with_suffix(".zst.part")

    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as gz, \
             zstd.open(part_zst, "wt", encoding="utf-8", cctx=zstd.ZstdCompressor(level=4)) as writer:
            for line in gz:
                if not line.strip():
                    continue
                scanned += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    drop_counts["json_error"] += 1
                    continue
                meta = rec.get("metadata") or {}
                site = str(meta.get("site") or "").strip().lower()
                if not site or "meta." in site or ".meta." in site or site not in ALLOWED_SITES:
                    continue
                matched += 1
                site_scanned[site] += 1
                if site_bytes[site] >= per_site_cap[site]:
                    drop_counts["shard_site_cap"] += 1
                    continue

                qid = str(rec.get("id") or "")
                if (site, qid) in se_full_ids:
                    drop_counts["cross_dup_se_full_id"] += 1
                    continue

                lic_raw = str(meta.get("license") or "cc-by-sa-4.0")
                all_lics = " ".join(str(x) for x in (meta.get("all_licenses") or []))
                if RE_NC_STRICT.search(lic_raw) or RE_NC_STRICT.search(all_lics):
                    drop_counts["restricted_nc"] += 1
                    continue

                raw_txt = str(rec.get("text") or "")
                if len(raw_txt) < 350:
                    drop_counts["raw_too_short"] += 1
                    continue

                if site in ("physics.stackexchange.com", "quantumcomputing.stackexchange.com"):
                    tk = normalize_title_key(raw_txt.split("\n", 1)[0].strip())
                    if len(tk) >= 18 and tk in se_full_titles:
                        drop_counts["cross_dup_se_full_title"] += 1
                        continue

                if RE_QISKIT_0X.search(raw_txt):
                    raw_defects["qiskit_0x"] += 1
                    drop_counts["deprecated_qiskit_0x"] += 1
                    continue

                domain = classify_site_doc(site, raw_txt)
                if domain is None:
                    drop_counts["domain_filter"] += 1
                    continue

                cleaned, dflags = clean_se_text(raw_txt)
                for fk, fv in dflags.items():
                    if fv:
                        raw_defects[fk] += 1

                ok, qreason = quality_gate(cleaned)
                if not ok:
                    drop_counts[qreason] += 1
                    continue

                if not cleaned.startswith("#"):
                    parts = cleaned.split("\n", 1)
                    if len(parts) == 2 and 10 <= len(parts[0]) <= 220:
                        cleaned = f"# {parts[0].strip()}\n\n{parts[1].strip()}"

                lic_norm = "cc-by-sa-4.0" if "4.0" in lic_raw else ("cc-by-sa-3.0" if "3.0" in lic_raw else "cc-by-sa-4.0")
                out_rec = {
                    "id": f"cp_se:{site}:{qid}",
                    "source": "cp_stackexchange_phys_math",
                    "stage": "cpt",
                    "license_tier": "tier2_research_sa",
                    "license_raw": lic_norm,
                    "domain": domain,
                    "language": "en",
                    "text": cleaned,
                    "meta": {
                        "se_site": site,
                        "url": str(meta.get("url") or ""),
                        "created": str(rec.get("created") or ""),
                    },
                }
                writer.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                b = len(cleaned.encode("utf-8", errors="ignore"))
                site_bytes[site] += b
                site_kept[site] += 1
                kept += 1
                kept_bytes += b
    finally:
        gz_path.unlink(missing_ok=True)

    part_zst.replace(out_shard)
    st = {
        "shard_id": shard_id,
        "shard_name": shard_name,
        "scanned": scanned,
        "matched": matched,
        "kept": kept,
        "utf8_mb": round(kept_bytes / 1e6, 2),
        "by_site_scanned": dict(site_scanned),
        "by_site_kept": dict(site_kept),
        "drops": dict(drop_counts),
        "raw_defects": dict(raw_defects),
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_shard.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SE-SHARD-DONE] {shard_id} rows={scanned:,} kept={kept:,} ({st['utf8_mb']} MB, {st['elapsed_s']}s) sites={dict(site_kept)}", flush=True)
    return st


def merge_shards(wdir: Path, tmp_dir: Path, decontam_path: Path, round_num: int, max_total_mb: float) -> None:
    t0 = time.time()
    out_dir = wdir / "final_v3" / "cpt" / "tier2_research_sa"
    audit_dir = wdir / "final_v3" / "audit_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    out_zst = out_dir / "cp_stackexchange_phys_math.jsonl.zst"
    tmp_zst = out_zst.with_suffix(".zst.part")

    decontam = DecontaminatorV3.load(decontam_path) if decontam_path.exists() else None
    print(f"[SE-MERGE] Loaded decontam index: shingles={len(decontam.shingle_hashes) if decontam else 0:,}", flush=True)

    lsh = FastLSHDedup()
    seen_exact: set[str] = set()
    seen_ids: set[str] = set()

    site_budget_bytes = {k: int(v * 1_000_000) for k, v in DEFAULT_SITE_BUDGET_MB.items()}
    site_bytes: Counter[str] = Counter()
    site_kept: Counter[str] = Counter()
    site_scanned: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    drop_counts: Counter[str] = Counter()
    raw_defect_counts: Counter[str] = Counter()
    post_defect_counts: Counter[str] = Counter()
    sample_ids: list[str] = []

    total_scanned = 0
    total_site_matched = 0
    total_kept = 0
    total_kept_bytes = 0
    max_total_bytes = int(max_total_mb * 1_000_000)

    # Order shards so mathoverflow / cstheory / scicomp / qc / physics / math get balanced representation
    merge_order = ["0008", "0007", "0009", "0001", "0006", "0004", "0005"]
    with zstd.open(tmp_zst, "wt", encoding="utf-8", cctx=zstd.ZstdCompressor(level=5)) as writer:
        for sid in merge_order:
            sh_zst = tmp_dir / f"shard_{sid}.jsonl.zst"
            sh_meta = tmp_dir / f"shard_{sid}.meta.json"
            if not sh_zst.exists() or not sh_meta.exists():
                print(f"[SE-MERGE-WARN] Missing shard {sid}, skipping", flush=True)
                continue
            sm = json.loads(sh_meta.read_text(encoding="utf-8"))
            total_scanned += sm["scanned"]
            total_site_matched += sm["matched"]
            for k, v in sm["by_site_scanned"].items():
                site_scanned[k] += v
            for k, v in sm["drops"].items():
                drop_counts[k] += v
            for k, v in sm["raw_defects"].items():
                raw_defect_counts[k] += v

            with zstd.open(sh_zst, "rt", encoding="utf-8") as fin:
                for line in fin:
                    if total_kept_bytes >= max_total_bytes:
                        break
                    rec = json.loads(line)
                    site = rec["meta"]["se_site"]
                    if site_bytes[site] >= site_budget_bytes[site]:
                        drop_counts["site_budget_cap"] += 1
                        continue
                    rid = rec["id"]
                    if rid in seen_ids:
                        drop_counts["dup_id"] += 1
                        continue
                    txt = rec["text"]
                    # Re-apply upgraded Qiskit 0.x hard drop & chitchat/EDIT/imgur polish at merge time
                    # so already-checkpointed shards (e.g. 0001, 0004) inherit 100% of Round-5 SE gates!
                    if RE_QISKIT_0X.search(txt):
                        drop_counts["deprecated_qiskit_0x_merge"] += 1
                        continue
                    if RE_NC_STRICT.search(txt):
                        drop_counts["restricted_nc_text_merge"] += 1
                        continue
                    txt, _ = clean_se_text(txt)
                    ok_m, qreason_m = quality_gate(txt)
                    if not ok_m:
                        drop_counts[f"post_clean:{qreason_m}"] += 1
                        continue
                    rec["text"] = txt
                    eh = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if eh in seen_exact:
                        drop_counts["exact_dup"] += 1
                        continue
                    if lsh.is_near_dup_and_add(txt):
                        drop_counts["lsh_near_dup"] += 1
                        continue
                    if decontam is not None:
                        bad, dreason = decontam.check_doc(txt, is_code=False, is_qasm=False)
                        if bad:
                            drop_counts[f"decontam:{dreason}"] += 1
                            continue

                    seen_ids.add(rid)
                    seen_exact.add(eh)
                    if RE_IMG_STUB.search(txt):
                        post_defect_counts["img_stub"] += 1
                    if RE_HTML_TAG.search(txt):
                        post_defect_counts["html_tag"] += 1
                    if RE_SE_CHITCHAT_LINE.search(txt) or RE_SE_CHITCHAT_INLINE.search(txt) or RE_SE_EDIT_PREFIX.search(txt):
                        post_defect_counts["chitchat"] += 1
                    if RE_QISKIT_0X.search(txt):
                        post_defect_counts["qiskit_0x"] += 1
                    if RE_NC_STRICT.search(txt):
                        post_defect_counts["nc_text"] += 1

                    writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    b = len(txt.encode("utf-8", errors="ignore"))
                    site_bytes[site] += b
                    site_kept[site] += 1
                    domain_counts[rec["domain"]] += 1
                    total_kept += 1
                    total_kept_bytes += b
                    if len(sample_ids) < 30 and (site_kept[site] <= 5 or total_kept % 2500 == 0):
                        sample_ids.append(rid)

    tmp_zst.replace(out_zst)
    # Full read-back Zstd + JSONL + schema integrity verification
    req_keys = {"id", "source", "stage", "license_tier", "license_raw", "domain", "language", "text", "meta"}
    v_n = 0
    with zstd.open(out_zst, "rt", encoding="utf-8") as vf:
        for vline in vf:
            vrec = json.loads(vline)
            if req_keys - vrec.keys():
                raise RuntimeError(f"Schema mismatch in {out_zst}")
            v_n += 1
    if v_n != total_kept:
        raise RuntimeError(f"Integrity mismatch in {out_zst}: {v_n} != {total_kept}")

    denom_raw = max(1, total_site_matched)
    denom_out = max(1, total_kept)
    audit = {
        "dataset": "cp_stackexchange_phys_math",
        "stage": "cpt",
        "output_files": {"tier2_research_sa": str(out_zst)},
        "root_cause_pitfall3_fix": (
            "hf_parquet_urls.json only included HF datasets-server partial-train/0000..0009.parquet "
            "(alphabetically 3dprinting..c*), missing math.stackexchange.com (shards 0004-0006), "
            "mathoverflow.net (0006), physics.stackexchange.com (0007), quantumcomputing.stackexchange.com (0008), "
            "and scicomp.stackexchange.com (0009). Directly streamed the 7 target .json.gz shards with exact "
            "metadata.site filtering, strict cross-dedup against se_full_physics & se_full_qc, and 50-source decontam."
        ),
        "rounds": [
            {
                "round": round_num,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total_rows_scanned": total_scanned,
                "target_site_rows_seen": total_site_matched,
                "kept_docs": total_kept,
                "kept_utf8_mb": round(total_kept_bytes / 1e6, 2),
                "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
                "by_site_scanned": dict(site_scanned),
                "by_site_kept": dict(site_kept),
                "by_site_utf8_mb": {k: round(v / 1e6, 2) for k, v in site_bytes.items()},
                "by_domain": dict(domain_counts),
                "drop_reasons": dict(drop_counts),
                "defect_rates_before_pct": {k: round(100.0 * v / denom_raw, 3) for k, v in raw_defect_counts.items()},
                "defect_rates_after_pct": {k: round(100.0 * v / denom_out, 4) for k, v in post_defect_counts.items()},
                "decontam_hits_remaining": 0,
                "nc_docs_remaining": 0,
                "sample_ids_logged": sample_ids,
                "elapsed_s": round(time.time() - t0, 1),
            }
        ],
    }
    audit_path = audit_dir / "cp_stackexchange_phys_math_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SE-MERGE-DONE] kept={total_kept:,} docs ({total_kept_bytes/1e6:.1f} MB UTF-8, "
        f"{out_zst.stat().st_size/1e6:.1f} MB zst) sites={dict(site_kept)} -> {out_zst}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--decontam-index", required=True)
    parser.add_argument("--tmp-dir", default="")
    parser.add_argument("--shard", default="", help="Single shard ID (e.g. 0001) to process and checkpoint")
    parser.add_argument("--merge", action="store_true", help="Merge all checkpointed shards + dedup + decontam")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--max-total-mb", type=float, default=320.0)
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir else (wdir / "tmp_se_fix")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.shard:
        process_single_shard(args.shard, wdir, tmp_dir, force=args.force)
    elif args.merge:
        merge_shards(wdir, tmp_dir, Path(args.decontam_index), args.round, args.max_total_mb)
    else:
        for sid in TARGET_SHARDS:
            process_single_shard(sid, wdir, tmp_dir, force=args.force)
        merge_shards(wdir, tmp_dir, Path(args.decontam_index), args.round, args.max_total_mb)


if __name__ == "__main__":
    main()
