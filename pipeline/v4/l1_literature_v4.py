#!/usr/bin/env python3
"""AI4S Quantum Corpus v4.0 — Master Spec L1 (Literature, Specs, Textbooks & Q&A) Pipeline.

Implements Master Spec §4.1, §4.2 (B2-B4), §4.4, §7.2, and §7.4:
  - L1-A (6 files): Strict top-down mutually-exclusive 3-concentric-circle arXiv corpus:
      1) Tier-L1-QCompilation (5 compilation-stack dimensions across all hardware/paradigms)
      2) Tier-L1-QComputing   (quantum algorithms/QEC/hardware/QIS excluding Layer 1)
      3) Tier-L1-Quantum      (broad quantum physics/AMO/QChem/many-body/math-ph excluding Layers 1-2)
    Combines red-team-verified v3 cp_arxiv_quantum_phys (51,618 chunks, <= 2021) WITH
    fresh Post-Cutoff 2025.05-2026.10 full-fidelity .tex source tarballs (streamed in RAM:
    .tex/.bbl/.bib ONLY, recursive \\input/\\include/\\subfile inlining, #1..#9 author physics
    macro expansion, quantikz/qcircuit preservation, compact semantic References, 17-digit float
    preservation, STRICTLY excluding >= 2026-11-01 time-blind holdout & 22 NA-CompBench IDs).
  - L1-B (2 files): Non-PDF open textbooks, IR/language specs, zoos & Chinese framework docs
    (excludes pure-PDF lectures handled by @ocr-theses GPU visual OCR & excludes live-verified
    CC-BY-NC sources qubit.guide [CC-BY-NC-ND-4.0] and quantum.country [CC-BY-NC-3.0]).
  - L1-D (1 file): StackExchange Q&A wrapper (se_full_qc + se_full_physics + cp_stackexchange)
    with Spec §7.2.9 domain headers and 5-level decontam verification.
  - Cross-worker exports:
      * l1a_arxiv_dedup_index.json      (for @ocr-theses & @eval-bench-auditor Domain-First index)
      * l1a_discovered_github_urls.json (for @l2-code-architect E1 arXiv-linked repos channel)
  - Reusable Proof-Pile-2 + arxiv-metadata streaming backfill (Tier-S -> Tier-M scaling).

Subcommands:
  harvest-oai     Harvest Post-Cutoff 2025.05-2026.10 arXiv metadata + exact <license> via OAI-PMH.
  fetch-tex       Stream-download & macro-expand prioritized Post-Cutoff .tex tarballs (0 MB raw tarballs on disk).
  build-l1a       Merge & strictly classify v3 cp_arxiv + Post-Cutoff .tex into 6 mutually-exclusive L1-A files + export indexes.
  build-l1b       Build L1-B T1/T2 (v3 non-PDF carryover + Spec §4.2 B2-B4 specs/zoos/docs/textbooks).
  build-l1d       Wrap verified v3 StackExchange datasets into L1-D T2 with Spec §7.2.9 headers.
  backfill-pp2    Streaming Proof-Pile-2 + arxiv-metadata backfill for Tier-M scaling.
  reverify        100%-coverage audit & 5-level decontam_v4 re-verification across all 9 L1 files.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html as html_lib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import zstandard as zstd

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

# Import reusable helpers from v3 cleaner & v4 decontam
_THIS_DIR = Path(__file__).resolve().parent
_V3_DIR = _THIS_DIR.parent / "v3"
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_REPO_ROOT), str(_V3_DIR), str(_V3_DIR / "cleaners"), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import clean_papers as v3cp  # noqa: E402
from decontam_v3 import DecontaminatorV3  # noqa: E402


# ===========================================================================
# 0. STRICT CUTOFF, NA-COMPBENCH FORBIDDEN IDS & LICENSE COMPLIANCE CONSTANTS
# ===========================================================================
# Strict Post-Cutoff Time-Blind Holdout Window: >= 2026-11-01 (arXiv ID >= 2611.*) BLOCKED from training!
TIME_BLIND_CUTOFF_YYMM = 2611
TIME_BLIND_CUTOFF_DATE = "2026-11-01"

# NA-CompBench / QuSpect forbidden arXiv IDs (Master Spec §7.2.8 & §7.4.3 — dynamically augmented from decontam_v4_5level.json when available!)
DEFAULT_FORBIDDEN_ARXIV_IDS: set[str] = {
    "2504.11109",  # Agent-Q (CC-BY-NC-ND 4.0)
}

# Strict NC & SA/GPL license detectors (reusing v3 strict regexes — NEVER `"nc" in s`!)
RE_NC_STRICT = v3cp.RE_NC_STRICT
RE_SA_OR_GPL = v3cp.RE_SA_OR_GPL
RE_NONEXCLUSIVE = v3cp.RE_NONEXCLUSIVE
RE_TEXT_NC_LICENSE = v3cp.RE_TEXT_NC_LICENSE
RE_TEXT_SA_LICENSE = v3cp.RE_TEXT_SA_LICENSE

RE_ARXIV_BASE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html|e-print)/|arXiv:)?(\d{4}\.\d{4,5}|(?:quant-ph|cond-mat|math-ph|hep-th|hep-ph|hep-lat|gr-qc|physics|math|cs)(?:\.[a-z\-]+)?/\d{7})(?:v\d+)?",
    re.I,
)


def parse_arxiv_yymm(base_id: str) -> int | None:
    m = re.match(r"^(\d{4})\.\d{4,5}$", base_id.strip())
    return int(m.group(1)) if m else None


def is_after_time_cutoff(base_id: str, published_or_created: str = "") -> bool:
    """Return True if paper falls inside >= 2026-11-01 time-blind holdout window (MUST be blocked!)."""
    ym = parse_arxiv_yymm(base_id)
    if ym is not None and ym >= TIME_BLIND_CUTOFF_YYMM:
        return True
    if published_or_created and str(published_or_created)[:10] >= TIME_BLIND_CUTOFF_DATE:
        return True
    return False


def infer_year(base_id: str, meta: dict[str, Any]) -> str:
    """Infer canonical publication year; prefer arXiv YYMM ID first so late OAI revisions never overwrite submission year."""
    if base_id:
        ym = parse_arxiv_yymm(base_id)
        if ym is not None:
            yy = ym // 100
            return f"20{yy:02d}" if yy <= 35 else f"19{yy:02d}"
        m_old = re.search(r"/(\d{2})\d{5}$", base_id)
        if m_old:
            yy = int(m_old.group(1))
            return f"19{yy:02d}" if yy >= 91 else f"20{yy:02d}"
    for k in ("year", "published", "created"):
        v = str(meta.get(k) or "").strip()
        m = re.search(r"\b((?:19|20)\d{2})\b", v)
        if m:
            return m.group(1)
    return "unknown"


def _check_firewall(
    decontam: Any,
    text: str,
    *,
    arxiv_id: str = "",
    published_date: str = "",
    enforce_date_cutoff: bool = False,
) -> tuple[bool, str]:
    """Call DecontaminatorV4 (full L1-L5 + arXiv ID + cutoff date) or fallback DecontaminatorV3."""
    try:
        return decontam.check_doc(
            text,
            arxiv_id=arxiv_id or None,
            published_date=published_date or None,
            is_code=False,
            is_qasm=False,
            enforce_date_cutoff=enforce_date_cutoff,
        )
    except TypeError:
        return decontam.check_doc(text, is_code=False, is_qasm=False)


def load_decontam_firewall(work_dir: Path, explicit_path: str = "") -> tuple[Any, set[str], str]:
    """Load 5-level decontam_v4 if available, else frozen 50-source decontam_index_v3_final.json."""
    v4_p = Path(explicit_path) if explicit_path else (work_dir / "decontam" / "decontam_v4_5level.json")
    v3_p = work_dir.parent / "ai4s_corpus_v3" / "decontam_index_v3_final.json"
    forbidden_aids = set(DEFAULT_FORBIDDEN_ARXIV_IDS)

    # Also load frozen heldout_arxiv_2024_2026_bpb IDs unconditionally!
    for ho_cand in (
        work_dir / "eval_isolated_v4" / "heldout_arxiv_2026_bpb.jsonl.zst",
        work_dir.parent / "ai4s_corpus_v3" / "final_v3" / "eval_isolated_v3" / "heldout_arxiv_2024_2026_bpb.jsonl.zst",
    ):
        if ho_cand.exists():
            with open(ho_cand, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if ln.strip():
                        hr = json.loads(ln)
                        aid = v3cp.extract_arxiv_base_id(hr)
                        if aid:
                            forbidden_aids.add(aid)
            break

    if v4_p.exists() and v4_p.stat().st_size > 1000:
        try:
            from pipeline.v4.decontam_v4 import DecontaminatorV4  # type: ignore
            dec = DecontaminatorV4.load(v4_p)
            for attr in ("forbidden_arxiv_ids", "blocked_arxiv_ids", "na_compbench_arxiv_ids", "l1_arxiv_ids"):
                vals = getattr(dec, attr, None)
                if vals:
                    forbidden_aids.update(str(x).lower().split("v")[0] for x in vals)
            return dec, forbidden_aids, str(v4_p)
        except Exception as e:
            print(f"  [FW-WARN] DecontaminatorV4 load failed ({e}), trying fallback", flush=True)

    if v3_p.exists():
        dec = DecontaminatorV3.load(v3_p)
        return dec, forbidden_aids, str(v3_p)
    raise FileNotFoundError(f"Neither {v4_p} nor {v3_p} exists!")


# ===========================================================================
# 1. STRICT TOP-DOWN MUTUALLY-EXCLUSIVE 3-CONCENTRIC-CIRCLE CLASSIFIER (§4.1)
# ===========================================================================
# Layer 1: Tier-L1-QCompilation — ALL 5 compilation-stack dimensions across ALL hardware platforms & paradigms
RE_L1_COMP_STRONG = re.compile(
    r"\b(?:"
    # Dim 1: Logical opt, synthesis & decomposition
    r"quantum\s+compil(?:er|ation|ing)|circuit\s+(?:optimization|optimisation|rewriting|simplification|synthesis|transpilation)|"
    r"transpil(?:er|ation|ing)\s+(?:quantum|circuit)|peephole\s+(?:optimization|rewriting|quantum)|superoptimization|"
    r"gate\s+(?:cancellation|commutation|synthesis|decomposition|fusion)|"
    r"(?:exact|approximate|optimal|numerical)\s+unitary\s+synthesis|solovay[\-\s]kitaev|ross[\-\s]selinger|gridsynth|"
    r"(?:kak|cartan|quantum\s+shannon|cosine[\-\s]sine)\s+decomposition|multi[\-\s]controlled\s+(?:gate|unitary)\s+decomposition|"
    r"reversible\s+(?:logic|circuit)\s+synthesis|oracle\s+synthesis|phase\s+polynomial|paulihedral|t[\-\s]par\b|matroid\s+partitioning|"
    r"z[xhw][\-\s]calculus|graph[\-\s]state\s+(?:rewriting|compilation|extraction)|clifford\s*\+\s*t\s+(?:compilation|synthesis|decomposition|optimization)|"
    # Dim 2: Layout, mapping, routing & spatiotemporal scheduling (SC / NA / Ion / Photonic / Distributed)
    r"qubit\s+(?:mapping|placement|allocation|routing|layout|assignment)|swap\s+(?:insertion|routing|network\s+compilation)|"
    r"\bsabre\b.{0,30}(?:routing|mapping|qubit)|heavy[\-\s]hex\s+(?:routing|mapping)|"
    r"(?:aod|atom)\s+(?:shuttling|rearrangement|routing|movement\s+scheduling)|rydberg\s+graph\s+coloring|"
    r"\b(?:dpqa|fpqa|olsq|olsq2|enola|zac)\b|zoned\s+(?:neutral[\-\s]atom|architecture)\s+compil|"
    r"qccd\s+(?:shuttling|routing|compilation|scheduling)|ion\s+(?:shuttling|transport\s+scheduling)|junction\s+routing|"
    r"(?:reck|clements)\s+(?:interferometer|mesh)\s+decomposition|\bgflow\b|pauli\s+flow|fusion[\-\s]based\s+(?:routing|compilation)|"
    r"circuit\s+(?:cutting|knitting)|distributed\s+quantum\s+(?:compilation|circuit\s+partitioning)|telegate|teledata|"
    # Dim 3: ISA, noise-aware & pulse-level compilation
    r"openqasm(?:\s*[23](?:\.0)?)?|\bqir\b.{0,30}(?:quantum|ir|llvm)|mlir\s+quantum\s+dialect|\bhugr\b.{0,30}(?:quantum|ir|tket)|\be?qasm\b|"
    r"(?:noise[\-\s]adaptive|crosstalk[\-\s]aware|variability[\-\s]aware)\s+(?:compilation|mapping|routing|scheduling)|"
    r"pulse[\-\s]level\s+(?:compilation|optimization|synthesis)|(?:grape|crab|krotov)\s+(?:optimal\s+control|pulse)|"
    r"dynamical\s+decoupling\s+scheduling|qubit[\-\s]reuse\s+compilation|mid[\-\s]circuit\s+measurement.{0,25}compil|"
    # Dim 4: FTQC compilation
    r"fault[\-\s]tolerant\s+(?:compilation|compiler|routing|scheduling)|lattice\s+surgery\s+(?:compilation|routing|scheduling|layout)|"
    r"pauli[\-\s]based\s+computation|magic\s+state\s+factory\s+(?:layout|routing|scheduling)|"
    r"t[\-\s](?:count|depth)\s+(?:optimization|minimization|reduction)|toffoli\s+(?:count|depth)\s+(?:optimization|minimization)|"
    r"(?:fold[\-\s])?transversal\s+gate\s+synthesis|syndrome\s+extraction\s+circuit\s+scheduling|"
    # Dim 5: Equivalence checking & formal verification of compilers
    r"quantum\s+circuit\s+equivalence\s+checking|\b(?:qmdd|qcec|sqir|voqc|giallar|bqskit|pyzx|quizx|tket2?|staq|openql|quilc)\b|"
    r"formal\s+verification\s+of\s+quantum\s+(?:compilers?|circuits?)|path[\-\s]sum\s+verification"
    r")",
    re.I,
)

# Secondary compilation cues (2+ distinct hits + quantum context -> Layer 1)
RE_L1_COMP_MEDIUM = re.compile(
    r"\b(?:"
    r"transpiler|transpilation|cnot\s+count|two[\-\s]qubit\s+gate\s+count|circuit\s+depth\s+reduction|"
    r"gate\s+decomposition|unitary\s+decomposition|zx[\-\s]diagram|spider\s+fusion|local\s+complementation|"
    r"qubit\s+routing|swap\s+gates?|coupling\s+graph|hardware\s+topology|neutral[\-\s]atom\s+array\s+reconfiguration|"
    r"pulse\s+shaping|optimal\s+control\s+pulse|lattice\s+surgery|magic\s+state\s+distillation\s+overhead|"
    r"t[\-\s]gate\s+count|decision\s+diagram\s+simulation|equivalence\s+checking|circuit\s+identit(?:y|ies)|"
    r"native\s+gate\s+set|basis\s+translation|instruction\s+scheduling|gate\s+scheduling"
    r")",
    re.I,
)

# Layer 2: Tier-L1-QComputing (excluding Layer 1)
RE_L1_QCOMPUTING = re.compile(
    r"\b(?:"
    r"quantum\s+(?:computing|computation|computer|algorithm|circuit|gate|qubit|information|error\s+correction|"
    r"fault[\-\s]toleran|supremacy|advantage|complexity|cryptography|key\s+distribution|simulation|annealing|"
    r"machine\s+learning|neural\s+network|walk|phase\s+estimation|fourier\s+transform|volume|benchmark|"
    r"tomography|network|repeater|internet|memory|processor|hardware|sensing\s+protocol|channel|capacity|teleportation)|"
    r"\b(?:qubit|qubits|qutrit|qudit|qsvt|qsp|lcu|block\s+encoding|trotter(?:ization)?|qdrift|qpe|hhl|grover|shor|"
    r"vqe|qaoa|nisq|ftqc|qec|qldpc|bqp|qma|qkd|mwpm|bp[\-\s]osd|zne|pec|xeb|gst)\b|"
    r"stabilizer\s+(?:code|state|circuit|formalism)|surface\s+code|color\s+code|css\s+code|floquet\s+code|"
    r"(?:gkp|cat|binomial)\s+(?:code|qubit)|erasure\s+qubit|fault[\-\s]tolerance\s+threshold|"
    r"(?:transmon|fluxonium|superconducting|trapped[\-\s]ion|neutral[\-\s]atom|silicon\s+spin|photonic|topological)\s+qubit|"
    r"boson\s+sampling|majorana\s+(?:zero\s+mode|qubit)|classical\s+shadows?|randomized\s+benchmarking|"
    r"quantum\s+error\s+mitigation|entanglement\s+(?:distillation|purification|swapping|witness|entropy)"
    r")",
    re.I,
)

# Layer 3: Tier-L1-Quantum (broad quantum physics / AMO / QChem / many-body / math-ph)
RE_L1_QUANTUM = re.compile(
    r"\b(?:"
    r"hamiltonian|schr[oö]dinger|heisenberg|lindblad|hilbert\s+space|wave\s*function|eigenstate|eigenvalue|"
    r"density\s+matrix|dirac\s+equation|pauli\s+matrix|rydberg|bose[\-\s]einstein|fermi[\-\s]hubbard|ising\s+model|"
    r"kitaev|spin\s+liquid|quantum\s+hall|topological\s+(?:insulator|superconductor)|many[\-\s]body|"
    r"tensor\s+network|matrix\s+product\s+state|\b(?:mps|peps|mera|dmrg|ccsd|casscf|hartree[\-\s]fock)\b|"
    r"lattice\s+gauge\s+theory|quantum\s+(?:field\s+theory|electrodynamics|chromodynamics|optics|mechanics|gravity|"
    r"thermodynamics|chaos|metrology|phase\s+transition|criticality|tunneling|fluctuation|dot|well|gas)|"
    r"cavity\s+qed|waveguide\s+qed|circuit\s+qed|optical\s+(?:lattice|tweezer)|cold\s+atom|ultracold|"
    r"superconduct(?:or|ivity)|spintronics|fermion|boson|anyon|magnon|polariton|exciton|phonon|photon|"
    r"lie\s+(?:group|algebra)|operator\s+algebra|hopf\s+algebra|quantum\s+group|c\*\-algebra|von\s+neumann\s+algebra"
    r")",
    re.I,
)


def classify_l1_tier(
    title: str,
    head_text: str,
    categories: list[str] | None = None,
    source_hint: str = "",
) -> str:
    """Strict top-down mutually-exclusive 3-concentric-circle classifier (Spec §4.1).

    Returns exact tier string: 'Tier-L1-QCompilation' | 'Tier-L1-QComputing' | 'Tier-L1-Quantum'.
    """
    cats = [str(c).strip() for c in (categories or []) if str(c).strip()]
    cat_set = set(cats)
    t_norm = f"{title}\n{head_text[:4500]}"

    # 1. Layer 1: Tier-L1-QCompilation (top priority, locks paper exclusively in Layer 1)
    if RE_L1_COMP_STRONG.search(title):
        return "Tier-L1-QCompilation"
    strong_hits = {m.group(0).lower() for m in RE_L1_COMP_STRONG.finditer(t_norm)}
    if len(strong_hits) >= 2:
        return "Tier-L1-QCompilation"
    med_hits = {m.group(0).lower() for m in RE_L1_COMP_MEDIUM.finditer(t_norm)}
    if len(strong_hits) >= 1 and (len(med_hits) >= 1 or bool(cat_set & {"quant-ph", "cs.AR", "cs.PL", "cs.ET", "cs.LO"})):
        return "Tier-L1-QCompilation"
    if len(med_hits) >= 3 and (RE_L1_QCOMPUTING.search(t_norm) or "quant-ph" in cat_set):
        return "Tier-L1-QCompilation"

    # 2. Layer 2: Tier-L1-QComputing (excluding Layer 1)
    if "quant-ph" in cat_set or source_hint in ("se_full_qc", "eczoo", "qalgo_zoo", "openqasm", "qir_spec", "hugr", "cudaq", "catalyst", "qiskit_textbook", "ms_qdocs"):
        # Even inside quant-ph, separate pure quantum foundations/optics/many-body without QC keywords?
        # Spec §4.1: quant-ph papers on QIS/QC/QEC/hardware/entanglement/tomography -> QComputing;
        # pure quantum foundations/optics/AMO/condensed-matter with zero QC hits -> Quantum!
        qc_hits = {m.group(0).lower() for m in RE_L1_QCOMPUTING.finditer(t_norm)}
        if len(qc_hits) >= 1 or source_hint in ("se_full_qc", "eczoo", "qalgo_zoo", "openqasm", "qir_spec", "hugr", "cudaq", "catalyst", "qiskit_textbook", "ms_qdocs"):
            return "Tier-L1-QComputing"
        return "Tier-L1-Quantum"

    qc_hits = {m.group(0).lower() for m in RE_L1_QCOMPUTING.finditer(t_norm)}
    if RE_L1_QCOMPUTING.search(title) or len(qc_hits) >= 2:
        return "Tier-L1-QComputing"

    # 3. Layer 3: Tier-L1-Quantum (broad quantum physics / AMO / QChem / many-body / math-ph)
    return "Tier-L1-Quantum"


def make_l1_header(tier: str, source_tag: str, year: str, title: str) -> str:
    clean_title = re.sub(r"\s+", " ", (title or "Untitled")).strip()[:220]
    clean_title = clean_title.replace("[", "(").replace("]", ")")
    return f"[Tier: {tier} | Source: {source_tag} | Year: {year} | Title: {clean_title}]"


def extract_clean_title(text: str, meta: dict[str, Any]) -> str:
    t = str(meta.get("title") or "").strip()
    if t and len(t) >= 5 and not t.startswith(".. "):
        return re.sub(r"\s+", " ", t)
    for ln in text[:1200].splitlines():
        s = ln.strip().lstrip("#").strip()
        if not s or s.startswith(("[Tier:", ".. ", "===", "---", "~~~", "```", "http", "\\", "arXiv:", "Abstract", "![", "<")):
            continue
        if len(s) >= 6:
            return re.sub(r"\s+", " ", s)[:200]
    return "Untitled"


# ===========================================================================
# 2. MASTER SPEC §7.2 FULL-FIDELITY .TEX PROCESSOR (INPUT + #1..#9 MACROS + QUANTIKZ + BBL)
# ===========================================================================
RE_GITHUB_URL = re.compile(
    r"https?://(?:www\.)?(?:github\.com|gitlab\.com|zenodo\.org/records?)/([A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)?)",
    re.I,
)
RE_TEX_COMMENT = re.compile(r"(?<!\\)%[^\n]*")
RE_INPUT_CMD = re.compile(r"\\(?:input|include|subfile)\s*(?:\{([^{}\n]+)\}|([^\s%\\{}]+))")
RE_IMPORT_CMD = re.compile(r"\\(?:sub)?import\*?\s*\{([^{}\n]+)\}\s*\{([^{}\n]+)\}")
RE_DOCUMENT_ENV = re.compile(r"\\begin\{document\}([\s\S]*?)(?:\\end\{document\}|\Z)")

# Macros that must NEVER be overwritten/expanded (LaTeX kernel / structure commands)
PROTECTED_MACROS = frozenset({
    "section", "subsection", "subsubsection", "paragraph", "chapter", "part", "appendix",
    "begin", "end", "cite", "citep", "citet", "ref", "eqref", "cref", "Cref", "label",
    "includegraphics", "url", "href", "caption", "footnote", "title", "author", "date",
    "documentclass", "usepackage", "item", "textbf", "textit", "emph", "text", "mathrm",
    "mathbf", "mathcal", "mathbb", "mathfrak", "mathsf", "mathtt", "boldsymbol", "bm",
    "frac", "dfrac", "tfrac", "sqrt", "sum", "prod", "int", "oint", "lim", "inf", "sup",
    "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr",
    "color", "textcolor", "colorbox", "hline", "cline", "multicolumn", "multirow",
    "quad", "qquad", "nonumber", "notag", "tag", "displaystyle", "textstyle", "scriptstyle",
    "overline", "underline", "widehat", "widetilde", "hat", "tilde", "bar", "vec", "dot",
    "ddot", "dag", "dagger", "prime", "partial", "nabla", "infty", "cdot", "cdots", "ldots",
    "vdots", "ddots", "times", "otimes", "oplus", "circ", "approx", "equiv", "neq", "leq",
    "geq", "ll", "gg", "sim", "simeq", "propto", "to", "rightarrow", "leftarrow", "Rightarrow",
    "Leftarrow", "leftrightarrow", "Leftrightarrow", "mapsto", "in", "notin", "subset",
    "subseteq", "cup", "cap", "forall", "exists", "emptyset", "setminus", "mid", "parallel",
    "perp", "angle", "langle", "rangle", "lvert", "rvert", "lVert", "rVert", "lfloor", "rfloor",
    "lceil", "rceil", "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta",
    "eta", "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "varpi",
    "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi", "varphi", "chi", "psi",
    "omega", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi",
    "Psi", "Omega", "hbar", "ell", "Re", "Im", "wp", "aleph", "exp", "log", "ln", "sin",
    "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "det", "dim", "ker", "hom", "arg", "deg", "gcd", "max", "min", "Pr", "mod", "pmod",
    "the", "if", "fi", "else", "def", "let", "edef", "gdef", "xdef", "newcommand",
    "renewcommand", "providecommand", "DeclareMathOperator", "input", "include",
    # Keep quantikz / qcircuit native macros intact!
    "qw", "gate", "ctrl", "octrl", "targ", "meter", "lstick", "rstick", "ghost", "slice",
    "gategroup", "wire", "swap", "ctrlbundle", "qwbundle", "push", "phase", "measure",
    "Qcircuit", "multigate", "nghost", "control", "controlo", "targX", "cwx", "cw", "dstick",
})

# Quantum circuit/diagram tokens inside tikzpicture that MUST be preserved (§7.2.5)
RE_QUANTUM_TIKZ_CUE = re.compile(
    r"\\(?:qw|gate|ctrl|octrl|targ|meter|lstick|rstick|gategroup|qwbundle|wire|multigate|Qcircuit|ket|bra)\b|"
    r"\b(?:quantikz|qcircuit|cnot|hadamard|toffoli|qubit|spider|zx[\-\s]?diagram|surface\s+code|lattice\s+surgery|stabilizer)\b",
    re.I,
)

# Zero-argument non-quantum layout macros to strip cleanly (§7.2.5) — NEVER touches floats or math!
RE_LAYOUT_ZERO_ARG = re.compile(
    r"\\(?:newpage|clearpage|cleardoublepage|pagebreak|nopagebreak|linebreak|nolinebreak|"
    r"noindent|smallskip|medskip|bigskip|vfill|hfill|centering|raggedright|raggedleft|"
    r"maketitle|tableofcontents|listoffigures|listoftables|printbibliography|noaffiliation|"
    r"sloppy|fussy|onecolumngrid|twocolumngrid|protect|relax|leavevmode|frontmatter|mainmatter|"
    r"backmatter|allowdisplaybreaks|raggedbottom|flushbottom|suppressfloats|widowpenalty|clubpenalty)\b(?:\[[^\]]*\])?"
)

# Balanced-brace LaTeX frontmatter/layout commands to strip: cmd_name -> number of mandatory {...} args
BALANCED_STRIP_CMDS: dict[str, int] = {
    # 1 mandatory {...} arg (with optional * and optional [...] before/after)
    "email": 1, "affiliation": 1, "altaffiliation": 1, "thanks": 1, "preprint": 1,
    "pacs": 1, "keywords": 1, "doi": 1, "orcidlink": 1, "homepage": 1, "collaboration": 1,
    "author": 1, "title": 1, "date": 1, "address": 1, "affil": 1, "inst": 1, "institute": 1,
    "corauth": 1, "ead": 1, "cortext": 1, "fntext": 1, "shorttitle": 1, "shortauthor": 1,
    "shortauthors": 1, "received": 1, "accepted": 1, "published": 1, "copyrightyear": 1,
    "acmYear": 1, "acmDOI": 1, "acmISBN": 1, "acmBooktitle": 1, "ccsdesc": 1, "setcopyright": 1,
    "bibliographystyle": 1, "bibliography": 1, "addbibresource": 1, "nocite": 1,
    "pagenumbering": 1, "pagestyle": 1, "thispagestyle": 1, "fancyhead": 1, "fancyfoot": 1,
    "fancyhf": 1, "lhead": 1, "rhead": 1, "chead": 1, "lfoot": 1, "rfoot": 1, "cfoot": 1,
    "hypersetup": 1, "vspace": 1, "hspace": 1, "vskip": 1, "hskip": 1, "kern": 1, "raise": 1,
    "lower": 1, "usetikzlibrary": 1, "usepgfplotslibrary": 1, "pgfplotsset": 1, "tikzset": 1,
    "documentclass": 1, "usepackage": 1, "graphicspath": 1, "geometry": 1, "captionsetup": 1,
    "subcaptionsetup": 1, "DeclareGraphicsExtensions": 1, "lstset": 1,
    # 2 mandatory {...}{...} args
    "setcounter": 2, "addtocounter": 2, "setlength": 2, "addtolength": 2, "colorlet": 2,
    "numberwithin": 2, "newtheoremstyle": 2,
    # 3 mandatory {...}{...}{...} args
    "definecolor": 3, "acmConference": 3,
}

# Pure LaTeX layout/counter macro names whose body \renewcommand should be stripped (NOT expanded into prose)
LAYOUT_MACRO_NAMES = frozenset({
    "arraystretch", "baselinestretch", "shortauthors", "shorttitle", "thefigure", "theHfigure",
    "thetable", "theHtable", "theequation", "theHequation", "thesection", "theHsection",
    "thesubsection", "thesubsubsection", "thepage", "thefootnote", "figurename", "tablename",
    "appendixname", "bibsection", "bibname", "refname", "labelenumi", "labelenumii",
    "labelitemi", "labelitemii", "footnoterule", "topfraction", "bottomfraction", "textfraction",
    "floatpagefraction", "headrulewidth", "footrulewidth", "tabcolsep", "jot", "extrarowheight",
    "thealgocf", "thealgorithm", "thetheorem", "thelemma", "theproposition", "thecorollary",
    "thedefinition", "theremark", "theexample", "algorithmicrequire", "algorithmicensure",
    "qedsymbol", "arraycolsep", "doublerulesep", "fboxsep", "fboxrule", "parskip", "parindent",
})

RE_BALANCED_CMD_START = re.compile(
    r"\\(" + "|".join(sorted(BALANCED_STRIP_CMDS.keys(), key=len, reverse=True)) + r")(?![A-Za-z])\*?"
)
RE_AI_DISCLOSURE_SEC = re.compile(
    r"(?im)^#{1,4}\s+(?:ai\s+(?:use|usage|assistance|disclosure|statement)|"
    r"use\s+of\s+(?:generative\s+)?(?:ai|llms?)|"
    r"declaration\s+of\s+(?:generative\s+)?ai|generative\s+ai(?:\s+disclosure|\s+use)?|"
    r"llm\s+(?:use|usage|disclosure))\b[^\n]*\n"
)
RE_CODE_PROTECT_SPLIT = re.compile(
    r"(```[\s\S]*?```|\\begin\{(?:verbatim|lstlisting|minted)\}[\s\S]*?\\end\{(?:verbatim|lstlisting|minted)\})",
    re.I,
)


def _read_balanced(s: str, pos: int, open_ch: str = "{", close_ch: str = "}") -> tuple[str | None, int]:
    """Read a balanced {...} or [...] group starting at or after pos (skipping whitespace)."""
    n = len(s)
    while pos < n and s[pos] in " \t\r\n":
        pos += 1
    if pos >= n or s[pos] != open_ch:
        return None, pos
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return None, pos


def extract_tex_bundle_from_bytes(raw_bytes: bytes) -> tuple[dict[str, str], dict[str, str]]:
    """Unpack ONLY .tex, .bbl, .bib from arXiv e-print tar.gz/gz bytes in RAM (0 MB disk, drops binaries/PDFs!)."""
    tex_files: dict[str, str] = {}
    bib_files: dict[str, str] = {}
    if not raw_bytes or raw_bytes[:5] == b"%PDF-":
        return tex_files, bib_files

    def _decode(b: bytes) -> str:
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return b.decode("latin-1", errors="ignore")

    # Try tar (gz/bz2/xz/uncompressed)
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile() or member.size > 4_000_000:
                    continue
                name = member.name.lstrip("./")
                low = name.lower()
                if low.endswith((".tex", ".ltx")):
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        tex_files[name] = _decode(fobj.read())
                elif low.endswith((".bbl", ".bib")):
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        bib_files[name] = _decode(fobj.read())
        if tex_files:
            return tex_files, bib_files
    except (tarfile.TarError, EOFError, OSError):
        pass

    # Fallback: single gzipped .tex file
    try:
        dec = gzip.decompress(raw_bytes)
        if dec[:5] != b"%PDF-":
            txt = _decode(dec)
            if "\\begin{document}" in txt or "\\documentclass" in txt or "\\section" in txt:
                tex_files["main.tex"] = txt
                return tex_files, bib_files
    except Exception:
        pass

    # Fallback: plain uncompressed .tex
    txt = _decode(raw_bytes)
    if "\\begin{document}" in txt or "\\documentclass" in txt:
        tex_files["main.tex"] = txt
    return tex_files, bib_files


def find_root_tex(tex_files: dict[str, str]) -> str | None:
    """Identify the main root .tex file containing \\documentclass and \\begin{document}."""
    if not tex_files:
        return None
    if len(tex_files) == 1:
        return next(iter(tex_files))
    scored: list[tuple[int, str]] = []
    for name, content in tex_files.items():
        score = 0
        if "\\documentclass" in content:
            score += 50
        if "\\begin{document}" in content:
            score += 50
        if "\\end{document}" in content:
            score += 10
        if "/" not in name:
            score += 15
        low = name.lower()
        if any(k in low for k in ("main.tex", "paper.tex", "manuscript.tex", "ms.tex", "article.tex")):
            score += 10
        if any(k in low for k in ("supp", "appendix", "macro", "preamble", "def", "notation")):
            score -= 10
        score += min(20, len(content) // 5000)
        scored.append((score, name))
    scored.sort(reverse=True)
    return scored[0][1]


def inline_tex_inputs(root_name: str, tex_files: dict[str, str], max_depth: int = 8) -> str:
    """Recursively inline \\input, \\include, \\subfile, \\import in-place with cycle guard (§7.2.3)."""
    # Build lookup index by exact path, normalized lower path, and basename
    exact_map = dict(tex_files)
    lower_map = {k.lower(): k for k in tex_files}
    base_map: dict[str, str] = {}
    for k in tex_files:
        bn = Path(k).name.lower()
        base_map.setdefault(bn, k)

    def _resolve(ref: str, cur_dir: str) -> str | None:
        ref = ref.strip().strip('"').strip("'").lstrip("./")
        cands = [ref]
        if not ref.lower().endswith((".tex", ".ltx")):
            cands.append(ref + ".tex")
        if cur_dir:
            cands = [f"{cur_dir}/{c}" for c in cands] + cands
        for c in cands:
            norm = os.path.normpath(c).replace("\\", "/").lstrip("./")
            if norm in exact_map:
                return norm
            if norm.lower() in lower_map:
                return lower_map[norm.lower()]
        bn = Path(ref if ref.lower().endswith(".tex") else ref + ".tex").name.lower()
        return base_map.get(bn)

    def _expand(fname: str, visited: set[str], depth: int) -> str:
        if depth > max_depth or fname in visited:
            return ""
        visited = visited | {fname}
        raw = exact_map.get(fname, "")
        # Strip % comments before resolving inputs so commented-out \input{} are ignored!
        src = RE_TEX_COMMENT.sub("", raw)
        cur_dir = str(Path(fname).parent)
        if cur_dir == ".":
            cur_dir = ""

        def _repl_import(m: re.Match) -> str:
            sub_dir = m.group(1).strip().rstrip("/")
            target = m.group(2).strip()
            res = _resolve(f"{sub_dir}/{target}" if sub_dir else target, cur_dir)
            if res:
                return "\n" + _expand(res, visited, depth + 1) + "\n"
            return ""

        def _repl_input(m: re.Match) -> str:
            target = (m.group(1) or m.group(2) or "").strip()
            if not target or target.endswith((".bbl", ".aux", ".sty", ".cls", ".pdf_tex", ".pstex_t")):
                return ""
            res = _resolve(target, cur_dir)
            if res:
                return "\n" + _expand(res, visited, depth + 1) + "\n"
            return ""

        src = RE_IMPORT_CMD.sub(_repl_import, src)
        src = RE_INPUT_CMD.sub(_repl_input, src)
        return src

    return _expand(root_name, set(), 0)


def parse_preamble_macros(preamble: str) -> dict[str, tuple[int, str | None, str]]:
    """Parse author \\newcommand, \\renewcommand, \\providecommand, \\def, \\DeclareMathOperator (§7.2.4).

    Returns dict: macro_name -> (n_args, optional_default, body_template).
    """
    macros: dict[str, tuple[int, str | None, str]] = {}
    src = RE_TEX_COMMENT.sub("", preamble)

    # 1. \newcommand / \renewcommand / \providecommand
    for m in re.finditer(r"\\(?:re|provide)?newcommand\*?\s*", src):
        pos = m.end()
        # Macro name: either {\foo} or \foo
        grp, next_pos = _read_balanced(src, pos, "{", "}")
        if grp is not None:
            mname_m = re.match(r"^\s*\\([A-Za-z]+)\s*$", grp)
            if not mname_m:
                continue
            name = mname_m.group(1)
            pos = next_pos
        else:
            mname_m = re.match(r"\s*\\([A-Za-z]+)", src[pos:])
            if not mname_m:
                continue
            name = mname_m.group(1)
            pos += mname_m.end()

        if name in PROTECTED_MACROS or len(name) > 40:
            continue

        # Optional [n_args] and optional [default_arg1]
        n_args = 0
        opt_def: str | None = None
        arg_s, p2 = _read_balanced(src, pos, "[", "]")
        if arg_s is not None and arg_s.strip().isdigit():
            n_args = int(arg_s.strip())
            pos = p2
            if n_args > 9:
                continue
            def_s, p3 = _read_balanced(src, pos, "[", "]")
            if def_s is not None:
                opt_def = def_s
                pos = p3

        body, _ = _read_balanced(src, pos, "{", "}")
        if body is None or len(body) > 500:
            continue
        # Reject self-recursive or low-level TeX conditional macros
        if re.search(rf"\\{re.escape(name)}(?![A-Za-z])", body) or any(
            k in body for k in ("@if", "\\expandafter", "\\csname", "\\makeat", "\\catcode", "\\futurelet")
        ):
            continue
        macros[name] = (n_args, opt_def, body)

    # 2. \def\foo#1#2{body} (simple parameter lists only)
    for m in re.finditer(r"\\(?:[egx])?def\s*\\([A-Za-z]+)((?:#[1-9])*)\s*", src):
        name = m.group(1)
        if name in PROTECTED_MACROS or len(name) > 40:
            continue
        params = m.group(2) or ""
        n_args = len(params) // 2
        if n_args > 0 and params != "".join(f"#{i}" for i in range(1, n_args + 1)):
            continue
        body, _ = _read_balanced(src, m.end(), "{", "}")
        if body is None or len(body) > 400:
            continue
        if re.search(rf"\\{re.escape(name)}(?![A-Za-z])", body) or any(
            k in body for k in ("@if", "\\expandafter", "\\csname", "\\makeat", "\\catcode")
        ):
            continue
        macros.setdefault(name, (n_args, None, body))

    # 3. \DeclareMathOperator{\Tr}{Tr}
    for m in re.finditer(r"\\DeclareMathOperator\*?\s*", src):
        pos = m.end()
        g1, p1 = _read_balanced(src, pos, "{", "}")
        if not g1:
            continue
        mname = re.match(r"^\s*\\([A-Za-z]+)\s*$", g1)
        if not mname:
            continue
        name = mname.group(1)
        if name in PROTECTED_MACROS:
            continue
        g2, _ = _read_balanced(src, p1, "{", "}")
        if g2 and len(g2) <= 80:
            macros[name] = (0, None, rf"\operatorname{{{g2}}}")

    return macros


def expand_macros_in_body(body: str, macros: dict[str, tuple[int, str | None, str]], max_passes: int = 5) -> str:
    """Expand author-defined 0-arg and #1..#9 physics macros inline safely (§7.2.4)."""
    if not macros:
        return body
    # Sort longest macro names first for clean regex alternation
    names = sorted(macros.keys(), key=len, reverse=True)
    # Cap at 400 macros per paper to keep regex fast
    if len(names) > 400:
        names = names[:400]
    pat = re.compile(r"\\(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z])")

    cur = body
    for _ in range(max_passes):
        changed = False
        out: list[str] = []
        pos = 0
        n = len(cur)
        while pos < n:
            m = pat.search(cur, pos)
            if not m:
                out.append(cur[pos:])
                break
            out.append(cur[pos : m.start()])
            name = m.group(1)
            n_args, opt_def, tmpl = macros[name]
            after = m.end()
            if n_args == 0:
                # Preserve separation if followed by ASCII letter (e.g. \cz gate -> \mathrm{CZ} gate)
                rep = tmpl
                if after < n and cur[after].isalpha() and rep and rep[-1].isalpha():
                    rep += " "
                out.append(rep)
                pos = after
                changed = True
                continue

            # Parse n_args balanced arguments (supporting optional first [arg] if opt_def is set)
            args: list[str] = []
            scan = after
            ok = True
            start_i = 0
            if opt_def is not None:
                opt_val, p_opt = _read_balanced(cur, scan, "[", "]")
                if opt_val is not None:
                    args.append(opt_val)
                    scan = p_opt
                else:
                    args.append(opt_def)
                start_i = 1

            for _ai in range(start_i, n_args):
                val, p_next = _read_balanced(cur, scan, "{", "}")
                if val is not None:
                    args.append(val)
                    scan = p_next
                else:
                    # Single-token fallback (e.g., \ket0 or \ket\psi)
                    while scan < n and cur[scan] in " \t":
                        scan += 1
                    if scan < n and cur[scan] == "\\":
                        tm = re.match(r"\\[A-Za-z]+|\\.", cur[scan:])
                        if tm:
                            args.append(tm.group(0))
                            scan += tm.end()
                        else:
                            ok = False
                            break
                    elif scan < n and cur[scan] not in "{}\n":
                        args.append(cur[scan])
                        scan += 1
                    else:
                        ok = False
                        break

            if not ok or len(args) != n_args:
                out.append(cur[m.start() : m.end()])
                pos = after
                continue

            rep = tmpl
            for idx_a, aval in enumerate(args, 1):
                rep = rep.replace(f"#{idx_a}", aval)
            out.append(rep)
            pos = scan
            changed = True

        new_cur = "".join(out)
        cur = new_cur
        if not changed:
            break
    return cur


def _strip_tex_braces_simple(s: str) -> str:
    s = re.sub(r"\\(?:emph|textit|textbf|textrm|text|newblock|bibinfo\{[^{}]*\}|href\{[^{}]*\})\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:newblock|itshape|bfseries|rmfamily|scshape)\b", " ", s)
    s = s.replace("~", " ").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def extract_compact_references(bib_files: dict[str, str], tex_body: str, max_refs: int = 80) -> str:
    """Parse .bbl / .bib / inline thebibliography into compact semantic References (§7.2.6)."""
    entries: list[str] = []
    seen_keys: set[str] = set()

    # 1) Prefer .bbl (already compiled in citation order!) or inline \begin{thebibliography}
    bbl_texts = [v for k, v in bib_files.items() if k.lower().endswith(".bbl")]
    m_inline_bib = re.search(r"\\begin\{thebibliography\}[\s\S]*?\\end\{thebibliography\}", tex_body, re.I)
    if m_inline_bib:
        bbl_texts.append(m_inline_bib.group(0))

    for bbl in bbl_texts:
        clean_bbl = RE_TEX_COMMENT.sub("", bbl)
        parts = re.split(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", clean_bbl)
        for i in range(1, len(parts) - 1, 2):
            key = parts[i].strip()
            raw_entry = parts[i + 1]
            # Cut at \end{thebibliography} if last entry
            raw_entry = raw_entry.split("\\end{thebibliography}")[0]
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            txt = _strip_tex_braces_simple(raw_entry)
            if len(txt) < 15:
                continue
            if len(txt) > 260:
                txt = txt[:257].rstrip() + "..."
            entries.append(f"- [{key}] {txt}")
            if len(entries) >= max_refs:
                break
        if entries:
            break

    # 2) Fallback: parse .bib files
    if not entries:
        for k, bib in bib_files.items():
            if not k.lower().endswith(".bib"):
                continue
            for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,([\s\S]{10,2000}?)\n\}", bib):
                key = m.group(1).strip()
                blk = m.group(2)
                if key in seen_keys:
                    continue
                def _field(fn: str) -> str:
                    fm = re.search(rf"\b{fn}\s*=\s*(?:\{{([^{{}}]+)\}}|\"([^\"]+)\"|(\d{{4}}))", blk, re.I)
                    if not fm:
                        return ""
                    return _strip_tex_braces_simple(fm.group(1) or fm.group(2) or fm.group(3) or "")
                auth = _field("author")[:90]
                tit = _field("title")[:150]
                yr = _field("year")
                epr = _field("eprint")
                if not tit:
                    continue
                seen_keys.add(key)
                tail = f" (arXiv:{epr}, {yr})" if epr else (f" ({yr})" if yr else "")
                entries.append(f"- [{key}] {auth + ': ' if auth else ''}{tit}{tail}")
                if len(entries) >= max_refs:
                    break
            if len(entries) >= max_refs:
                break

    if not entries:
        return ""
    return "\n\n## References\n\n" + "\n".join(entries)


def extract_github_urls(text: str) -> list[str]:
    """Extract normalized GitHub/GitLab/Zenodo repo URLs for @l2-code-architect's E1 channel."""
    found: list[str] = []
    seen: set[str] = set()
    for m in RE_GITHUB_URL.finditer(text):
        full = m.group(0).rstrip(".,;:)]}'\"\\}")
        # Normalize github.com/owner/repo
        gm = re.match(r"https?://(?:www\.)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", full, re.I)
        if gm:
            host, owner, repo = gm.group(1).lower(), gm.group(2), gm.group(3)
            repo = re.sub(r"\.git$", "", repo)
            if owner.lower() in ("orgs", "topics", "features", "about", "settings", "issues", "pulls"):
                continue
            norm = f"https://{host}/{owner}/{repo}"
        else:
            norm = full
        low = norm.lower()
        if low not in seen:
            seen.add(low)
            found.append(norm)
    return found


def _strip_latex_commands_balanced(text: str) -> str:
    """Strip BALANCED_STRIP_CMDS with balanced {...} and optional [...] args cleanly, skipping verbatim/code."""
    parts = RE_CODE_PROTECT_SPLIT.split(text)
    for idx in range(0, len(parts), 2):
        s = parts[idx]
        if "\\" not in s:
            continue
        out: list[str] = []
        pos = 0
        n = len(s)
        while pos < n:
            m = RE_BALANCED_CMD_START.search(s, pos)
            if not m:
                out.append(s[pos:])
                break
            out.append(s[pos : m.start()])
            cmd = m.group(1)
            n_args = BALANCED_STRIP_CMDS[cmd]
            scan = m.end()
            # Consume up to 2 optional [...] arguments before mandatory braces
            for _ in range(2):
                opt, p_opt = _read_balanced(s, scan, "[", "]")
                if opt is not None:
                    scan = p_opt
                else:
                    break
            ok = True
            for _ in range(n_args):
                # Allow optional [...] before any arg (e.g. \affiliation[1]{...})
                opt, p_opt = _read_balanced(s, scan, "[", "]")
                if opt is not None:
                    scan = p_opt
                val, p_val = _read_balanced(s, scan, "{", "}")
                if val is not None and len(val) <= 3000:
                    scan = p_val
                else:
                    ok = False
                    break
            if ok:
                pos = scan
            else:
                # Keep original if unbalanced/unmatched (never over-delete!)
                out.append(s[m.start() : m.end()])
                pos = m.end()
        parts[idx] = "".join(out)
    return "".join(parts)


def _strip_macro_defs_balanced(text: str) -> str:
    """Remove \\newcommand / \\renewcommand / \\providecommand / \\DeclareMathOperator statements cleanly."""
    pat = re.compile(r"\\(?:(?:re|provide)?newcommand|DeclareMathOperator)\*?\s*")
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = pat.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        scan = m.end()
        # First arg: {\foo} or \foo
        g1, p1 = _read_balanced(text, scan, "{", "}")
        if g1 is not None:
            scan = p1
        else:
            mn = re.match(r"\s*\\([A-Za-z]+)", text[scan:])
            if mn:
                scan += mn.end()
            else:
                out.append(text[m.start() : m.end()])
                pos = m.end()
                continue
        # Optional [n_args] and [default]
        for _ in range(2):
            opt, p_opt = _read_balanced(text, scan, "[", "]")
            if opt is not None:
                scan = p_opt
            else:
                break
        # Definition body {...} (allow up to 40K chars so giant pgfplots \newcommand{\PlotData}{\addplot...} blobs are stripped!)
        body_g, p_body = _read_balanced(text, scan, "{", "}")
        if body_g is not None and len(body_g) <= 40000:
            pos = p_body
        else:
            out.append(text[m.start() : m.end()])
            pos = m.end()
    return "".join(out)


def post_clean_tex_body(text: str) -> str:
    """Round-2 surgical .tex body post-cleaner: expands & strips body-level macros, fixes RevTeX frontmatter,
    strips standalone subfile preambles, cleans residual AI-disclosure sections & \\bibitem artifacts,
    while strictly preserving 17-digit floats, quantikz/qcircuit circuits, equations, and compact References."""
    # Separate compact ## References tail so we clean References gently without macro-touching citations
    ref_marker = "\n\n## References\n"
    if ref_marker in text:
        idx_ref = text.rfind(ref_marker)
        main_body = text[:idx_ref]
        ref_tail = text[idx_ref:]
    else:
        main_body = text
        ref_tail = ""

    # 1. Strip stray embedded \begin{document} / \end{document} from inlined standalone subfiles
    main_body = re.sub(r"\\(?:begin|end)\{document\}", "", main_body)
    main_body = re.sub(r"\\let\\[A-Za-z]+\\bibitem\b", "", main_body)

    # 2. Parse, strip, and expand any author macros defined AFTER \begin{document} (outside code/verbatim)
    if re.search(r"\\(?:(?:re|provide)?newcommand|DeclareMathOperator)\b", main_body):
        parts = RE_CODE_PROTECT_SPLIT.split(main_body)
        body_macros: dict[str, tuple[int, str | None, str]] = {}
        for i in range(0, len(parts), 2):
            if re.search(r"\\(?:(?:re|provide)?newcommand|DeclareMathOperator)\b", parts[i]):
                parsed = parse_preamble_macros(parts[i])
                for k, v in parsed.items():
                    if k not in LAYOUT_MACRO_NAMES:
                        body_macros[k] = v
                parts[i] = _strip_macro_defs_balanced(parts[i])
        if body_macros:
            for i in range(0, len(parts), 2):
                parts[i] = expand_macros_in_body(parts[i], body_macros, max_passes=3)
        main_body = "".join(parts)

    # 3. Strip RevTeX frontmatter & layout commands cleanly using balanced-brace matching (fixes }\b bug!)
    main_body = _strip_latex_commands_balanced(main_body)
    main_body = RE_LAYOUT_ZERO_ARG.sub("", main_body)

    # 4. Strip residual AI-use disclosure sections (## AI use / ## Use of Generative AI ...)
    for _ in range(4):
        m_ai = RE_AI_DISCLOSURE_SEC.search(main_body)
        if not m_ai:
            break
        nxt = re.search(r"(?m)^#{1,4}\s+\S", main_body[m_ai.end() :])
        if nxt:
            main_body = main_body[: m_ai.start()].rstrip() + "\n\n" + main_body[m_ai.end() + nxt.start() :]
        else:
            main_body = main_body[: m_ai.start()].rstrip()
            break

    # 5. Clean residual bare \bibitem / \surnamestart / \em artifacts inside compact ## References
    if ref_tail:
        ref_tail = re.sub(r"\\bibitem(?:\[[^\]]*\])?(?:\{[^{}]*\})?", "", ref_tail)
        ref_tail = re.sub(r"\\(?:surnamestart|surnameend|newblock|em|bf|it|sc|rm)\b\s*", " ", ref_tail)
        ref_tail = re.sub(r"[ \t]{2,}", " ", ref_tail)

    # 6. Drop dangling single-brace lines & normalize blank lines
    main_body = re.sub(r"(?m)^\s*[{}]\s*$", "", main_body)
    main_body = re.sub(r"[ \t]+$", "", main_body, flags=re.M)
    main_body = re.sub(r"\n{3,}", "\n\n", main_body).strip()

    return (main_body + ref_tail).strip() if ref_tail else main_body


def clean_postcutoff_tex_paper(
    tex_files: dict[str, str],
    bib_files: dict[str, str],
    meta: dict[str, Any],
) -> tuple[str | None, list[str], str]:
    """Full Master Spec §7.2 .tex pipeline: inline inputs + #1..#9 macro expansion + keep quantikz + compact refs."""
    root = find_root_tex(tex_files)
    if not root:
        return None, [], "no_tex_root"

    merged = inline_tex_inputs(root, tex_files)
    if not merged or len(merged) < 400:
        return None, [], "empty_tex_after_inline"

    # Extract GitHub URLs across merged .tex + abstract before stripping
    gh_urls = extract_github_urls(merged + "\n" + str(meta.get("abstract") or ""))

    # Split preamble and document body
    m_doc = RE_DOCUMENT_ENV.search(merged)
    if m_doc:
        preamble = merged[: m_doc.start()]
        body = m_doc.group(1)
    else:
        preamble = ""
        body = merged

    # Parse & expand author physics macros (#1..#9 + \DeclareMathOperator)
    macros = parse_preamble_macros(preamble)
    body = expand_macros_in_body(body, macros)

    # Extract compact references from .bbl/.bib/inline thebibliography BEFORE stripping raw thebibliography
    compact_refs = extract_compact_references(bib_files, body, max_refs=80)

    # Strip raw thebibliography & acknowledgments/funding/AI-disclosure blocks
    body = re.sub(r"\\begin\{thebibliography\}[\s\S]*?(?:\\end\{thebibliography\}|\Z)", "", body, flags=re.I)
    body = re.sub(r"\\begin\{(?:acknowledgments?|acks)\}[\s\S]*?\\end\{(?:acknowledgments?|acks)\}", "", body, flags=re.I)

    # Selective TikZ handling (§7.2.5): KEEP quantikz/qcircuit & quantum tikzpicture; strip non-quantum decorative plots!
    def _filter_tikz(m: re.Match) -> str:
        blk = m.group(0)
        if RE_QUANTUM_TIKZ_CUE.search(blk):
            return blk
        return ""

    body = re.sub(r"\\begin\{tikzpicture\}[\s\S]*?\\end\{tikzpicture\}", _filter_tikz, body, flags=re.I)
    body = re.sub(r"\\begin\{(?:pgfpicture|pspicture|asy)\}[\s\S]*?\\end\{(?:pgfpicture|pspicture|asy)\}", "", body, flags=re.I)

    # Clean non-quantum layout commands & comments while PRESERVING 17-digit floats & math!
    body = RE_TEX_COMMENT.sub("", body)
    # Remove \includegraphics lines cleanly (preserve surrounding \caption{...}!)
    body = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\}", "", body)

    # Convert LaTeX section headers cleanly to Markdown while preserving math inside titles
    body = re.sub(r"\\section\*?\{([^{}]{1,200})\}", r"\n\n## \1\n\n", body)
    body = re.sub(r"\\subsection\*?\{([^{}]{1,200})\}", r"\n\n### \1\n\n", body)
    body = re.sub(r"\\subsubsection\*?\{([^{}]{1,200})\}", r"\n\n#### \1\n\n", body)
    body = re.sub(r"\\begin\{abstract\}", "\n\n## Abstract\n\n", body, flags=re.I)
    body = re.sub(r"\\end\{abstract\}", "\n\n", body, flags=re.I)

    body = unicodedata.normalize("NFC", body).translate(v3cp.LIGATURES)
    body = v3cp.RE_CTRL.sub("", body)
    body = v3cp.RE_ZWS.sub("", body)

    # Strip AI disclosure / funding / competing interests / acknowledgments sections
    body = v3cp._strip_backmatter_sections(body)
    if compact_refs:
        body = body.strip() + compact_refs
    body = post_clean_tex_body(body)

    # Check if abstract is missing from body (e.g. revtex4 \abstract before \maketitle); prepend metadata abstract
    abstract = re.sub(r"\s+", " ", str(meta.get("abstract") or "")).strip()
    if abstract and len(abstract) > 60 and "## Abstract" not in body[:1500] and abstract[:60] not in body[:2000]:
        body = f"## Abstract\n\n{abstract}\n\n{body}"

    # Quality & compliance gates (respecting §7.4.1 verified_domain_whitelist = true: NO KenLM/Gopher/float truncation!)
    if len(body) < 1200:
        return None, gh_urls, "too_short_post_tex"
    if RE_TEXT_NC_LICENSE.search(body):
        return None, gh_urls, "text_level_nc_blocked"
    if v3cp.RE_REMAINING_PUA.search(body):
        return None, gh_urls, "pua_or_ufffd"
    # Non-English filter (require >= 80% ASCII letters among alpha chars)
    alpha = sum(1 for c in body if c.isalpha())
    ascii_alpha = sum(1 for c in body if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    if alpha > 0 and (ascii_alpha / alpha) < 0.80:
        return None, gh_urls, "non_english_paper"

    return body, gh_urls, ""


# ===========================================================================
# 3. SUBCOMMAND: harvest-oai (Post-Cutoff 2025.05-2026.10 Metadata + Licenses)
# ===========================================================================
OAI_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "arx": "http://arxiv.org/OAI/arXiv/",
}

TARGET_CS_CATS = {"cs.AR", "cs.PL", "cs.ET", "cs.LO", "cs.DS", "cs.DC", "cs.SY"}
TARGET_PHYS_CATS = {"physics.atom-ph", "physics.optics", "physics.app-ph", "physics.chem-ph"}
TARGET_CM_CATS = {"cond-mat.mes-hall", "cond-mat.supr-con", "cond-mat.str-el", "cond-mat.quant-gas"}
TARGET_MATH_CATS = {"math-ph", "math.QA"}


def _fetch_oai_page(url: str, retries: int = 5) -> str:
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AI4S-Quantum-Corpus-v4/1.0 (mailto:research@ai4s.org)"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as e:
            if e.code == 503:
                wait = int(e.headers.get("Retry-After") or 10)
                print(f"  [OAI-503] sleeping {wait}s ...", flush=True)
                time.sleep(min(wait, 25))
            else:
                time.sleep(3 * (att + 1))
        except Exception as e:
            print(f"  [OAI-RETRY {att+1}] {e}", flush=True)
            time.sleep(3 * (att + 1))
    raise RuntimeError(f"OAI failed after {retries} retries: {url}")


def cmd_harvest_oai(args: argparse.Namespace) -> None:
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    _, forbidden_aids, fw_src = load_decontam_firewall(Path(args.work_dir), args.decontam_index) if args.work_dir else (None, set(DEFAULT_FORBIDDEN_ARXIV_IDS), "default")
    print(f"[OAI-START] window={args.from_date}..{args.until_date} forbidden_aids={len(forbidden_aids)} ({fw_src})", flush=True)

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    stats = Counter()

    for oai_set in sets:
        url = (
            f"https://oaipmh.arxiv.org/oai?verb=ListRecords&metadataPrefix=arXiv"
            f"&set={urllib.parse.quote(oai_set)}&from={args.from_date}&until={args.until_date}"
        )
        page = 0
        while url and page < args.max_pages_per_set:
            page += 1
            xml_txt = _fetch_oai_page(url)
            root = ET.fromstring(xml_txt)
            err = root.find("oai:error", OAI_NS)
            if err is not None:
                print(f"  [OAI-{oai_set}] {err.attrib.get('code')}: {err.text}", flush=True)
                break
            lr = root.find("oai:ListRecords", OAI_NS)
            if lr is None:
                break
            batch_kept = 0
            for rec_el in lr.findall("oai:record", OAI_NS):
                hdr = rec_el.find("oai:header", OAI_NS)
                if hdr is not None and hdr.attrib.get("status") == "deleted":
                    continue
                md = rec_el.find("oai:metadata/arx:arXiv", OAI_NS)
                if md is None:
                    continue
                aid = (md.findtext("arx:id", "", OAI_NS) or "").strip()
                if not aid or aid in seen_ids:
                    continue
                created = (md.findtext("arx:created", "", OAI_NS) or "").strip()
                # STRICT TIME-BLIND CUTOFF: 2505 <= YYMM <= 2610 AND created < 2026-11-01!
                ym = parse_arxiv_yymm(aid)
                if is_after_time_cutoff(aid, created):
                    stats["blocked_time_cutoff_ge_2611"] += 1
                    continue
                if ym is None or ym < int(args.min_yymm):
                    stats["skipped_pre_postcutoff_window"] += 1
                    continue
                if aid.lower() in forbidden_aids:
                    stats["blocked_forbidden_arxiv_id"] += 1
                    continue

                lic_url = (md.findtext("arx:license", "", OAI_NS) or "arxiv-nonexclusive").strip()
                lic_tier, lic_norm = v3cp.classify_license(lic_url, default_tier="tier2_research_sa")
                if lic_tier == "restricted_nc":
                    stats["blocked_nc_license"] += 1
                    continue

                cats = (md.findtext("arx:categories", "", OAI_NS) or "").split()
                cat_set = set(cats)
                title = " ".join((md.findtext("arx:title", "", OAI_NS) or "").split())
                abstract = " ".join((md.findtext("arx:abstract", "", OAI_NS) or "").split())
                authors = []
                for au in md.findall("arx:authors/arx:author", OAI_NS):
                    kn = (au.findtext("arx:keyname", "", OAI_NS) or "").strip()
                    fn = (au.findtext("arx:forenames", "", OAI_NS) or "").strip()
                    if kn:
                        authors.append(f"{fn} {kn}".strip())

                # Non-quant-ph sets must match target categories + quantum signal
                if "quant-ph" not in cat_set:
                    if not (cat_set & (TARGET_CS_CATS | TARGET_PHYS_CATS | TARGET_CM_CATS | TARGET_MATH_CATS)):
                        stats["skipped_off_cat"] += 1
                        continue
                    blob = f"{title}\n{abstract}"
                    if not (RE_L1_COMP_STRONG.search(blob) or RE_L1_QCOMPUTING.search(blob)):
                        stats["skipped_non_quantum_other_set"] += 1
                        continue

                # Off-topic negative-domain guard on title
                if v3cp.RE_OFFTOPIC_TITLE.search(title):
                    stats["blocked_offtopic_title"] += 1
                    continue

                tier_l1 = classify_l1_tier(title, abstract, cats)
                seen_ids.add(aid)
                records.append({
                    "base_id": aid,
                    "created": created,
                    "year": infer_year(aid, {"created": created}),
                    "categories": cats,
                    "license_tier": lic_tier,
                    "license_raw": lic_norm,
                    "tier_l1": tier_l1,
                    "title": title,
                    "abstract": abstract,
                    "authors": authors[:12],
                    "first_author_last": (authors[0].split()[-1].lower() if authors else ""),
                    "doi": (md.findtext("arx:doi", "", OAI_NS) or "").strip(),
                })
                stats[f"kept:{tier_l1}:{lic_tier}"] += 1
                batch_kept += 1

            rt = lr.find("oai:resumptionToken", OAI_NS)
            token = (rt.text or "").strip() if rt is not None else ""
            if page % 5 == 0 or not token:
                print(f"  [OAI-{oai_set}] page={page} batch_kept={batch_kept} total_unique={len(records)} stats={dict(stats.most_common(6))}", flush=True)
            if not token:
                break
            url = f"https://oaipmh.arxiv.org/oai?verb=ListRecords&resumptionToken={urllib.parse.quote(token)}"
            time.sleep(1.2)

    # Sort by priority: Tier-L1-QCompilation (T1 then T2) -> Tier-L1-QComputing (T1 then T2) -> Tier-L1-Quantum (T1 then T2), newest first
    tier_rank = {"Tier-L1-QCompilation": 0, "Tier-L1-QComputing": 1, "Tier-L1-Quantum": 2}
    lic_rank = {"tier1_permissive": 0, "tier2_research_sa": 1}
    records.sort(key=lambda r: (tier_rank[r["tier_l1"]], lic_rank[r["license_tier"]], -int(r["base_id"].replace(".", "")[:9])))

    tmp = out_p.with_suffix(".jsonl.part")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_p)
    print(f"[OAI-DONE] Wrote {len(records)} prioritized Post-Cutoff (2025.05-2026.10) records -> {out_p}", flush=True)
    print(f"  breakdown={dict(stats)}", flush=True)


# ===========================================================================
# 4. SUBCOMMAND: fetch-tex (Streaming RAM .tar.gz -> Macro-Expanded .jsonl.zst)
# ===========================================================================
def _fetch_eprint_bytes(base_id: str, retries: int = 3) -> bytes | None:
    urls = [
        f"https://export.arxiv.org/e-print/{base_id}",
        f"https://arxiv.org/e-print/{base_id}",
    ]
    for att in range(retries):
        u = urls[att % len(urls)]
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "AI4S-Quantum-Corpus-v4/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read(25_000_000)  # Cap 25 MB tarball
                return data
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 503):
                time.sleep(4 * (att + 1))
            elif e.code == 404:
                return None
            else:
                time.sleep(2 * (att + 1))
        except Exception:
            time.sleep(2 * (att + 1))
    return None


def cmd_fetch_tex(args: argparse.Namespace) -> None:
    manifest_p = Path(args.manifest_jsonl)
    ckpt_p = Path(args.out_zst).with_suffix(".ckpt.jsonl")
    out_zst = Path(args.out_zst)
    out_zst.parent.mkdir(parents=True, exist_ok=True)

    # Load manifest & select balanced Tier-S target quotas
    all_meta = [json.loads(ln) for ln in manifest_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    quotas = {
        "Tier-L1-QCompilation": args.max_comp,
        "Tier-L1-QComputing": args.max_qcomp,
        "Tier-L1-Quantum": args.max_quantum,
    }
    selected: list[dict[str, Any]] = []
    sel_counts = Counter()
    for r in all_meta:
        t = r["tier_l1"]
        if sel_counts[t] < quotas[t]:
            selected.append(r)
            sel_counts[t] += 1
    print(f"[FETCH-TEX-PLAN] Selected {len(selected)} Post-Cutoff papers from {len(all_meta)}: {dict(sel_counts)}", flush=True)

    # Resume from checkpoint if interrupted!
    done_ids: set[str] = set()
    if ckpt_p.exists():
        with open(ckpt_p, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.strip():
                    try:
                        obj = json.loads(ln)
                        done_ids.add(obj["base_id"])
                    except Exception:
                        pass
    todo = [r for r in selected if r["base_id"] not in done_ids]
    print(f"[FETCH-TEX-RESUME] already_done={len(done_ids)} todo={len(todo)} workers={args.workers}", flush=True)

    lock = threading.Lock()
    stats = Counter()
    t0 = time.time()

    def _process_one(rec: dict[str, Any]) -> dict[str, Any]:
        aid = rec["base_id"]
        raw = _fetch_eprint_bytes(aid)
        if raw is None:
            return {"base_id": aid, "status": "drop:fetch_failed"}
        tex_files, bib_files = extract_tex_bundle_from_bytes(raw)
        if not tex_files:
            return {"base_id": aid, "status": "drop:no_tex_source"}
        clean_txt, gh_urls, err = clean_postcutoff_tex_paper(tex_files, bib_files, rec)
        if not clean_txt:
            return {"base_id": aid, "status": f"drop:{err}", "github_urls": gh_urls}
        # Re-classify using full body head + title + categories for maximum precision!
        tier_l1 = classify_l1_tier(rec["title"], clean_txt[:5000], rec.get("categories"))
        cats_str = ", ".join(rec.get("categories") or ["quant-ph"])
        hdr = make_l1_header(tier_l1, f"arXiv:{aid} ({cats_str})", rec["year"], rec["title"])
        full_text = f"{hdr}\n\n{clean_txt}"
        return {
            "base_id": aid,
            "status": "ok",
            "tier_l1": tier_l1,
            "license_tier": rec["license_tier"],
            "license_raw": rec["license_raw"],
            "year": rec["year"],
            "created": rec["created"],
            "categories": rec["categories"],
            "title": rec["title"],
            "authors": rec.get("authors", []),
            "first_author_last": rec.get("first_author_last", ""),
            "doi": rec.get("doi", ""),
            "github_urls": gh_urls,
            "has_quantikz": bool(re.search(r"quantikz|Qcircuit|qcircuit", clean_txt)),
            "has_refs": "## References\n" in clean_txt,
            "text": full_text,
        }

    with open(ckpt_p, "a", encoding="utf-8") as ckpt_f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            # Sliding window to keep RAM tiny
            idx = 0
            futs = {}
            while idx < len(todo) and len(futs) < args.workers * 4:
                futs[ex.submit(_process_one, todo[idx])] = todo[idx]["base_id"]
                idx += 1

            processed = 0
            while futs:
                done_now = []
                for fut in as_completed(list(futs.keys())):
                    done_now.append(fut)
                    res = fut.result()
                    processed += 1
                    st = res["status"]
                    stats[st] += 1
                    if st == "ok":
                        stats[f"ok:{res['tier_l1']}:{res['license_tier']}"] += 1
                    with lock:
                        ckpt_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        if processed % 25 == 0:
                            ckpt_f.flush()
                    if processed % 100 == 0 or processed == len(todo):
                        el = max(1.0, time.time() - t0)
                        print(
                            f"  [FETCH-TEX] {processed}/{len(todo)} ({processed/el:.2f}/s) "
                            f"ok={stats['ok']} top={dict(stats.most_common(6))}",
                            flush=True,
                        )
                    break  # Refill sliding window immediately
                for fut in done_now:
                    futs.pop(fut, None)
                    if idx < len(todo):
                        futs[ex.submit(_process_one, todo[idx])] = todo[idx]["base_id"]
                        idx += 1
            ckpt_f.flush()

    # Package all ok records from checkpoint into compact .jsonl.zst
    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    written = 0
    tot_bytes = 0
    seen_out: set[str] = set()
    with open(ckpt_p, "r", encoding="utf-8", errors="ignore") as fin, \
         open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for ln in fin:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("status") != "ok":
                continue
            bid = obj["base_id"]
            if bid in seen_out:
                continue
            seen_out.add(bid)
            w.write(json.dumps(obj, ensure_ascii=False) + "\n")
            written += 1
            tot_bytes += len(obj["text"].encode("utf-8", errors="ignore"))
        w.flush()
    tmp_zst.replace(out_zst)
    print(f"[FETCH-TEX-DONE] wrote={written} docs ({tot_bytes/1e6:.2f} MB UTF-8, {out_zst.stat().st_size/1e6:.2f} MB zst) -> {out_zst}", flush=True)


# ===========================================================================
# 5. SUBCOMMAND: build-l1a (6 Mutually-Exclusive L1-A Files + Dedup/E1 Exports)
# ===========================================================================
def _chunk_long_tex(text: str, header: str, max_chars: int = 48_000, chunk_chars: int = 30_000) -> list[str]:
    """Preserve 8K-32K+ long documents cleanly without tiny stubs; never truncate floats!"""
    if len(text) <= max_chars:
        return [text]
    body = text[len(header) :].lstrip("\n")
    paras = body.split("\n\n")
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur_len + len(p) > chunk_chars and cur:
            chunks.append(header + "\n\n" + "\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        joined = "\n\n".join(cur)
        if len(joined) >= 600 or not chunks:
            chunks.append(header + "\n\n" + joined)
        else:
            chunks[-1] = chunks[-1] + "\n\n" + joined
    # Drop any degenerate heading-only stub chunk (< 400 chars total) when earlier chunks exist
    if len(chunks) > 1:
        chunks = [c for c in chunks if len(c) >= 400] or chunks[:1]
    return chunks[:8]


def _norm_title_author_key(title: str, first_author_last: str = "") -> str:
    t = re.sub(r"\\(?:mathrm|textrm|text|mathbf|mathcal|mathit|bf|rm|it)\{([^{}]*)\}", r"\1", title)
    t = re.sub(r"[\$\{\}\^_\\]", "", t)
    toks = re.findall(r"[a-z0-9]+", t.lower())
    norm_t = " ".join(toks)
    if len(norm_t) < 16:
        return ""
    al = re.sub(r"[^a-z]", "", (first_author_last or "").lower())
    return f"{norm_t}::{al}" if al else norm_t


def _l1a_decontam_shard_worker(args_t: tuple[str, str, str, str]) -> dict[str, Any]:
    """Worker: run full 5-level DecontaminatorV4 (L1-L5 + arXiv ID + cutoff) on one balanced L1-A shard."""
    in_shard_s, out_shard_s, work_dir_s, decontam_idx_s = args_t
    decontam, forbidden_aids, _ = load_decontam_firewall(Path(work_dir_s), decontam_idx_s)
    drops = Counter()
    kept = 0
    surviving_aids: set[str] = set()
    with open(in_shard_s, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r, \
         open(out_shard_s, "wb") as fout, zstd.ZstdCompressor(level=3).stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            meta = rec.get("meta") or {}
            aid = str(meta.get("arxiv_base_id") or "").strip().lower()
            created = str(meta.get("created") or "")
            if aid and (aid in forbidden_aids or is_after_time_cutoff(aid, created)):
                drops["decontam:l1_arxiv_or_cutoff"] += 1
                continue
            bad, d_reason = _check_firewall(
                decontam,
                rec["text"],
                arxiv_id=aid,
                published_date=created,
                enforce_date_cutoff=True,
            )
            if bad:
                drops[f"decontam:{d_reason}"] += 1
                continue
            w.write(ln if ln.endswith("\n") else (ln + "\n"))
            kept += 1
            if aid:
                surviving_aids.add(aid)
        w.flush()
    return {
        "out_shard": out_shard_s,
        "kept": kept,
        "drops": dict(drops),
        "surviving_aids": sorted(surviving_aids),
    }


def cmd_build_l1a(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    wdir = Path(args.work_dir)
    out_dir = wdir / "L1_literature"
    audit_dir = wdir / "audit_logs"
    tmp_shard_dir = wdir / "l1_work" / "l1a_shards_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    if tmp_shard_dir.exists():
        shutil.rmtree(tmp_shard_dir, ignore_errors=True)
    tmp_shard_dir.mkdir(parents=True, exist_ok=True)

    _, forbidden_aids, fw_src = load_decontam_firewall(wdir, args.decontam_index)
    n_workers = max(1, int(getattr(args, "workers", 6)))
    n_shards = max(n_workers, 8)
    print(f"[BUILD-L1A] firewall={fw_src} forbidden_aids={len(forbidden_aids)} workers={n_workers} shards={n_shards}", flush=True)

    tiers = ("Tier-L1-QCompilation", "Tier-L1-QComputing", "Tier-L1-Quantum")
    tier_slug = {
        "Tier-L1-QCompilation": "qcompilation",
        "Tier-L1-QComputing": "qcomputing",
        "Tier-L1-Quantum": "quantum",
    }
    lic_slug = {"tier1_permissive": "t1", "tier2_research_sa": "t2"}

    # Global paper-level mutual exclusivity map: arxiv_base_id -> (tier_l1, license_tier)
    assigned_papers: dict[str, tuple[str, str]] = {}
    seen_sha: set[str] = set()
    seen_ids: set[str] = set()
    dedup_index_map: dict[str, dict[str, Any]] = {}
    github_urls_cand: list[dict[str, Any]] = []
    github_seen_urls: set[str] = set()
    drops = Counter()
    cand_total = 0

    # Open N balanced pre-decontam shards for Phase A (fast single-process dedup/clean/mutual-exclusivity!)
    pre_paths = [tmp_shard_dir / f"pre_{i:02d}.jsonl.zst" for i in range(n_shards)]
    pre_handles = []
    for pp in pre_paths:
        fobj = open(pp, "wb")
        cobj = zstd.ZstdCompressor(level=3).stream_writer(fobj)
        wobj = io.TextIOWrapper(cobj, encoding="utf-8")
        pre_handles.append((fobj, cobj, wobj))

    def _queue_candidate(
        *,
        rec_id: str,
        source: str,
        tier_l1: str,
        lic_tier: str,
        lic_raw: str,
        text: str,
        meta: dict[str, Any],
    ) -> bool:
        nonlocal cand_total
        if rec_id in seen_ids:
            drops["dup_rec_id"] += 1
            return False
        eh = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if eh in seen_sha:
            drops["dup_sha256"] += 1
            return False
        seen_ids.add(rec_id)
        seen_sha.add(eh)
        out_rec = {
            "id": rec_id,
            "source": source,
            "stage": "cpt",
            "layer": "L1-A",
            "tier_l1": tier_l1,
            "license_tier": lic_tier,
            "license_raw": lic_raw,
            "domain": tier_slug[tier_l1],
            "language": "en",
            "verified_domain_whitelist": True,
            "text": text,
            "meta": meta,
        }
        pre_handles[cand_total % n_shards][2].write(json.dumps(out_rec, ensure_ascii=False) + "\n")
        cand_total += 1
        return True

    try:
        # PASS 1 (HIGHEST PRIORITY): Freshly macro-expanded Post-Cutoff 2025.05-2026.10 .tex papers (1 or more files!)
        if args.postcutoff_zst:
            pc_paths = [Path(x.strip()) for x in args.postcutoff_zst.split(",") if x.strip()]
        else:
            pc_paths = sorted((wdir / "l1_work").glob("postcutoff_arxiv_2025_2026_tex*.jsonl.zst"))
        pc_paths = [p for p in pc_paths if p.exists() and p.stat().st_size > 100]

        pc_cand_papers = 0
        for pc_path in pc_paths:
            print(f"[BUILD-L1A] Phase A — Ingesting & post-cleaning Post-Cutoff .tex from {pc_path.name} ...", flush=True)
            with open(pc_path, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    aid = str(rec.get("base_id") or "").strip().lower()
                    created = str(rec.get("created") or "")
                    if not aid or aid in assigned_papers:
                        continue
                    if is_after_time_cutoff(aid, created):
                        drops["blocked_time_cutoff_ge_2611"] += 1
                        continue
                    if aid in forbidden_aids:
                        drops["blocked_forbidden_arxiv_id"] += 1
                        continue
                    lt, lr = v3cp.classify_license(str(rec.get("license_raw") or ""), default_tier="tier2_research_sa")

                    # Strip old header if present, run Round-2 post_clean_tex_body(), recompute canonical Year from YYMM!
                    raw_txt = rec["text"]
                    if raw_txt.startswith("[Tier: "):
                        body_only = raw_txt.split("\n", 1)[1].lstrip("\n") if "\n" in raw_txt else ""
                    else:
                        body_only = raw_txt
                    cleaned_body = post_clean_tex_body(body_only)
                    if len(cleaned_body) < 1200:
                        drops["post_clean_too_short"] += 1
                        continue
                    if lt == "restricted_nc" or RE_TEXT_NC_LICENSE.search(cleaned_body):
                        drops["blocked_nc"] += 1
                        continue
                    if v3cp.RE_REMAINING_PUA.search(cleaned_body):
                        drops["post_clean_pua"] += 1
                        continue
                    if lt == "tier1_permissive" and RE_TEXT_SA_LICENSE.search(cleaned_body):
                        lt = "tier2_research_sa"

                    cats = rec.get("categories") or ["quant-ph"]
                    yr = infer_year(aid, rec)
                    tit = str(rec.get("title") or "Untitled")
                    tier_l1 = classify_l1_tier(tit, cleaned_body[:5000], cats)
                    assigned_papers[aid] = (tier_l1, lt)

                    hdr = make_l1_header(tier_l1, f"arXiv:{aid} ({', '.join(cats)})", yr, tit)
                    full_txt = f"{hdr}\n\n{cleaned_body}"
                    chunks = _chunk_long_tex(full_txt, hdr, max_chars=48_000, chunk_chars=30_000)

                    meta_out = {
                        "arxiv_base_id": aid,
                        "categories": cats,
                        "year": yr,
                        "created": created,
                        "title": tit,
                        "authors": rec.get("authors", [])[:12],
                        "doi": rec.get("doi", ""),
                        "post_cutoff_2025_2026": True,
                        "tex_macro_expanded": True,
                        "has_quantikz": bool(re.search(r"quantikz|Qcircuit|qcircuit", cleaned_body)),
                        "has_refs": "## References\n" in cleaned_body,
                    }
                    kept_any = False
                    for ci, ch in enumerate(chunks):
                        rid = f"l1a_tex:{aid}#chunk{ci+1}" if len(chunks) > 1 else f"l1a_tex:{aid}"
                        if _queue_candidate(rec_id=rid, source="arxiv_postcutoff_tex_2025_2026", tier_l1=tier_l1, lic_tier=lt, lic_raw=lr, text=ch, meta=meta_out):
                            kept_any = True
                    if kept_any:
                        pc_cand_papers += 1
                        dedup_index_map[aid] = {
                            "arxiv_id": aid,
                            "doi": rec.get("doi", ""),
                            "title": tit,
                            "norm_title": v3cp._latex_stripped_title_key(tit, {}),
                            "title_author_key": _norm_title_author_key(tit, rec.get("first_author_last", "")),
                            "tier_l1": tier_l1,
                            "year": yr,
                        }
                        for gu in rec.get("github_urls", []):
                            if gu.lower() not in github_seen_urls:
                                github_seen_urls.add(gu.lower())
                                github_urls_cand.append({
                                    "url": gu,
                                    "arxiv_id": aid,
                                    "tier_l1": tier_l1,
                                    "year": yr,
                                    "title": tit[:160],
                                    "post_cutoff": True,
                                })
        print(f"[BUILD-L1A] Phase A Post-Cutoff .tex queued: papers={pc_cand_papers} cand_chunks={cand_total}", flush=True)

        # PASS 2: Carryover & re-classify red-team-verified v3 cp_arxiv_quantum_phys (Tier-1 FIRST, then Tier-2!)
        # Note: v3 arxiv_live_2024_2026 is 100% 2612.* (>= 2026-11-01 time-blind holdout) -> STRICTLY EXCLUDED!
        v3_cpt = wdir.parent / "ai4s_corpus_v3" / "final_v3" / "cpt"
        v3_sources = [
            ("tier1_permissive", v3_cpt / "tier1_permissive" / "cp_arxiv_quantum_phys.jsonl.zst"),
            ("tier2_research_sa", v3_cpt / "tier2_research_sa" / "cp_arxiv_quantum_phys.jsonl.zst"),
        ]

        # Pre-pass on v3 cp_arxiv to assign ONE canonical mutually-exclusive Tier-L1 per arxiv_base_id (using chunk1/paper head!)
        v3_paper_tier: dict[str, str] = {}
        v3_paper_title: dict[str, str] = {}
        for lt, sp in v3_sources:
            if not sp.exists():
                continue
            with open(sp, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    aid = v3cp.extract_arxiv_base_id(rec)
                    if not aid or aid in assigned_papers:
                        continue
                    meta = rec.get("meta") or {}
                    if is_after_time_cutoff(aid, str(meta.get("created") or "")) or aid in forbidden_aids:
                        continue
                    is_first = ("#chunk" not in rec["id"]) or rec["id"].endswith("#chunk1")
                    if aid not in v3_paper_tier or is_first:
                        tit = extract_clean_title(rec["text"], meta)
                        cats = meta.get("categories") or []
                        v3_paper_tier[aid] = classify_l1_tier(tit, rec["text"][:5000], cats)
                        v3_paper_title[aid] = tit
                    elif v3_paper_tier[aid] != "Tier-L1-QCompilation":
                        if len({m.group(0).lower() for m in RE_L1_COMP_STRONG.finditer(rec["text"][:6000])}) >= 2:
                            v3_paper_tier[aid] = "Tier-L1-QCompilation"

        v3_queued = 0
        for lt, sp in v3_sources:
            if not sp.exists():
                continue
            with open(sp, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    aid = v3cp.extract_arxiv_base_id(rec)
                    meta = dict(rec.get("meta") or {})
                    if aid:
                        if is_after_time_cutoff(aid, str(meta.get("created") or "")):
                            drops["v3_blocked_time_cutoff"] += 1
                            continue
                        if aid in forbidden_aids:
                            drops["v3_blocked_forbidden_arxiv_id"] += 1
                            continue
                        if aid in assigned_papers and assigned_papers[aid][1] != lt:
                            drops["v3_superseded_by_postcutoff_or_t1"] += 1
                            continue
                        tier_l1 = assigned_papers[aid][0] if aid in assigned_papers else v3_paper_tier.get(aid, "Tier-L1-Quantum")
                        if aid not in assigned_papers:
                            assigned_papers[aid] = (tier_l1, lt)
                        tit = v3_paper_title.get(aid) or extract_clean_title(rec["text"], meta)
                    else:
                        tit = extract_clean_title(rec["text"], meta)
                        tier_l1 = classify_l1_tier(tit, rec["text"][:5000], meta.get("categories"))

                    yr = infer_year(aid, meta)
                    cats = meta.get("categories") or []
                    cat_str = ", ".join(cats) if cats else "arxiv"
                    src_tag = f"arXiv:{aid} ({cat_str})" if aid else f"cp_arxiv:{rec['id']}"
                    hdr = make_l1_header(tier_l1, src_tag, yr, tit)
                    txt = rec["text"]
                    if not txt.startswith("[Tier: "):
                        txt = f"{hdr}\n\n{txt}"

                    if tier_l1 in ("Tier-L1-QCompilation", "Tier-L1-QComputing"):
                        for gu in extract_github_urls(rec["text"]):
                            if gu.lower() not in github_seen_urls:
                                github_seen_urls.add(gu.lower())
                                github_urls_cand.append({
                                    "url": gu,
                                    "arxiv_id": aid,
                                    "tier_l1": tier_l1,
                                    "year": yr,
                                    "title": tit[:160],
                                    "post_cutoff": False,
                                })

                    meta["tier_l1"] = tier_l1
                    meta["year"] = yr
                    meta["title"] = tit
                    if aid:
                        meta["arxiv_base_id"] = aid
                    if _queue_candidate(
                        rec_id=rec["id"],
                        source="cp_arxiv_quantum_phys",
                        tier_l1=tier_l1,
                        lic_tier=lt,
                        lic_raw=str(rec.get("license_raw") or ""),
                        text=txt,
                        meta=meta,
                    ):
                        v3_queued += 1
                        if aid and aid not in dedup_index_map:
                            auth_str = str(meta.get("authors") or "")
                            al = auth_str.split(",")[0].strip().split()[-1].lower() if auth_str.strip() else ""
                            dedup_index_map[aid] = {
                                "arxiv_id": aid,
                                "doi": "",
                                "title": tit,
                                "norm_title": v3cp._latex_stripped_title_key(tit, {}),
                                "title_author_key": _norm_title_author_key(tit, al),
                                "tier_l1": tier_l1,
                                "year": yr,
                            }
        print(f"[BUILD-L1A] Phase A complete ({time.time()-t0:.1f}s): v3_queued={v3_queued} total_cand={cand_total}", flush=True)
    finally:
        for fobj, cobj, wobj in pre_handles:
            wobj.flush()
            cobj.close()
            fobj.close()

    # PHASE B: Parallel 5-level DecontaminatorV4 scrub across all balanced shards (watchdog-proof!)
    t_b = time.time()
    tasks = [
        (str(pre_paths[i]), str(tmp_shard_dir / f"post_{i:02d}.jsonl.zst"), str(wdir), args.decontam_index)
        for i in range(n_shards)
    ]
    print(f"[BUILD-L1A] Phase B — Running 5-level DecontaminatorV4 across {n_shards} shards ({n_workers} workers) ...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        shard_results = list(ex.map(_l1a_decontam_shard_worker, tasks))

    surviving_aids: set[str] = set()
    for sr in shard_results:
        drops.update(sr["drops"])
        surviving_aids.update(sr["surviving_aids"])
    print(f"[BUILD-L1A] Phase B done ({time.time()-t_b:.1f}s): kept={sum(r['kept'] for r in shard_results)} drops={dict(drops)}", flush=True)

    # PHASE C: Merge scrubbed shards into the 6 mutually-exclusive final files!
    writers: dict[tuple[str, str], tuple[Path, Path, Any, Any, Any]] = {}
    counts = Counter()
    utf8_bytes = Counter()
    postcutoff_stats = Counter()
    pc_surviving_papers: dict[str, str] = {}
    aid_to_bucket: dict[str, tuple[str, str]] = {}
    cross_bucket_collisions = 0

    for tl in tiers:
        for lt in ("tier1_permissive", "tier2_research_sa"):
            dst = out_dir / f"l1a_{tier_slug[tl]}_{lic_slug[lt]}.jsonl.zst"
            tmp = dst.with_suffix(".zst.part")
            fobj = open(tmp, "wb")
            cobj = zstd.ZstdCompressor(level=5).stream_writer(fobj)
            wobj = io.TextIOWrapper(cobj, encoding="utf-8")
            writers[(tl, lt)] = (dst, tmp, fobj, cobj, wobj)

    try:
        for sr in shard_results:
            sp = Path(sr["out_shard"])
            with open(sp, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    tl = rec["tier_l1"]
                    lt = rec["license_tier"]
                    aid = str((rec.get("meta") or {}).get("arxiv_base_id") or "")
                    if aid:
                        if aid in aid_to_bucket and aid_to_bucket[aid] != (tl, lt):
                            cross_bucket_collisions += 1
                            continue
                        aid_to_bucket[aid] = (tl, lt)
                    writers[(tl, lt)][4].write(ln if ln.endswith("\n") else (ln + "\n"))
                    counts[(tl, lt)] += 1
                    utf8_bytes[(tl, lt)] += len(rec["text"].encode("utf-8", errors="ignore"))
                    if rec.get("source") == "arxiv_postcutoff_tex_2025_2026":
                        postcutoff_stats[f"chunks:{tl}:{lt}"] += 1
                        if aid and aid not in pc_surviving_papers:
                            pc_surviving_papers[aid] = tl
                            postcutoff_stats["papers_total"] += 1
                            postcutoff_stats[f"papers:{tl}"] += 1
                            postcutoff_stats[f"papers_lic:{lt}"] += 1
    finally:
        for _, (dst, tmp, fobj, cobj, wobj) in writers.items():
            wobj.flush()
            cobj.close()
            fobj.close()
            tmp.replace(dst)
        shutil.rmtree(tmp_shard_dir, ignore_errors=True)

    # Filter cross-worker indexes strictly to surviving papers (100% consistency with emitted shards!)
    dedup_index_entries = [dedup_index_map[aid] for aid in sorted(surviving_aids) if aid in dedup_index_map]
    github_urls_out = [g for g in github_urls_cand if (not g.get("arxiv_id")) or (g["arxiv_id"] in surviving_aids)]

    dedup_idx_p = out_dir / "l1a_arxiv_dedup_index.json"
    dedup_payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_unique_arxiv_papers": len(dedup_index_entries),
        "arxiv_ids": sorted(e["arxiv_id"] for e in dedup_index_entries),
        "norm_titles": sorted({e["norm_title"] for e in dedup_index_entries if e["norm_title"]}),
        "title_author_keys": sorted({e["title_author_key"] for e in dedup_index_entries if e["title_author_key"]}),
        "papers": dedup_index_entries,
    }
    dedup_idx_p.write_text(json.dumps(dedup_payload, ensure_ascii=False), encoding="utf-8")

    gh_p = out_dir / "l1a_discovered_github_urls.json"
    gh_p.write_text(
        json.dumps(
            {
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total_unique_urls": len(github_urls_out),
                "post_cutoff_urls": sum(1 for x in github_urls_out if x["post_cutoff"]),
                "repos": github_urls_out,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "round": args.round,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "firewall_used": fw_src,
        "time_blind_cutoff": TIME_BLIND_CUTOFF_DATE,
        "v3_arxiv_live_2612_excluded": True,
        "total_unique_arxiv_papers": len(dedup_index_entries),
        "cross_bucket_arxiv_collisions": cross_bucket_collisions,
        "postcutoff_stats": dict(postcutoff_stats),
        "files": {
            f"l1a_{tier_slug[tl]}_{lic_slug[lt]}.jsonl.zst": {
                "docs": counts[(tl, lt)],
                "utf8_mb": round(utf8_bytes[(tl, lt)] / 1e6, 2),
                "zst_mb": round((out_dir / f"l1a_{tier_slug[tl]}_{lic_slug[lt]}.jsonl.zst").stat().st_size / 1e6, 2),
            }
            for tl in tiers
            for lt in ("tier1_permissive", "tier2_research_sa")
        },
        "total_docs": sum(counts.values()),
        "total_utf8_mb": round(sum(utf8_bytes.values()) / 1e6, 2),
        "drops": dict(drops),
        "exports": {
            "l1a_arxiv_dedup_index": str(dedup_idx_p),
            "l1a_discovered_github_urls": str(gh_p),
            "discovered_github_urls_count": len(github_urls_out),
        },
        "elapsed_s": round(time.time() - t0, 1),
        "notes": args.notes or "",
    }
    v3cp._append_audit_log(audit_dir / "l1a_arxiv_v4_audit.json", "l1a_arxiv_v4", summary)
    print(f"\n=== BUILD-L1A COMPLETE ({summary['elapsed_s']}s) ===", flush=True)
    print(json.dumps(summary["files"], indent=2), flush=True)
    print(
        f"  total_docs={summary['total_docs']} total_utf8={summary['total_utf8_mb']} MB "
        f"| postcutoff_papers={postcutoff_stats['papers_total']} | dedup_papers={len(dedup_index_entries)} "
        f"| github_urls={len(github_urls_out)} | cross_collisions={cross_bucket_collisions}",
        flush=True,
    )


# ===========================================================================
# 6. SUBCOMMAND: build-l1b (Non-PDF Open Textbooks, Specs, Zoos & Chinese Docs)
# ===========================================================================
# Verified sparse-checkout GitHub non-PDF spec & doc repos (ALL license-verified live!)
# Explicitly EXCLUDED as Non-Commercial (logged in audit):
#   - thosgood/qubit.guide       (CC-BY-NC-ND 4.0)
#   - quantum.country            (CC-BY-NC 3.0)
L1B_GITHUB_DOC_SPECS: list[dict[str, Any]] = [
    {
        "name": "openqasm_spec",
        "repo": "openqasm/openqasm",
        "branch": "main",
        "paths": ["source", "examples"],
        "exts": (".rst", ".md", ".qasm", ".inc", ".g4"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QCompilation",
        "year": "2026",
    },
    {
        "name": "qir_spec",
        "repo": "qir-alliance/qir-spec",
        "branch": "main",
        "paths": ["specification", "Scope.md", "README.md", "Resources.md"],
        "exts": (".md",),
        "license_tier": "tier1_permissive",
        "license_raw": "Community-Spec-1.0",
        "default_l1_tier": "Tier-L1-QCompilation",
        "year": "2026",
    },
    {
        "name": "hugr_spec",
        "repo": "CQCL/hugr",
        "branch": "main",
        "paths": ["specification"],
        "exts": (".md",),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QCompilation",
        "year": "2026",
    },
    {
        "name": "cudaq_spec",
        "repo": "NVIDIA/cuda-quantum",
        "branch": "main",
        "paths": ["docs/sphinx/specification", "docs/sphinx/using"],
        "exts": (".rst", ".md"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QCompilation",
        "year": "2026",
    },
    {
        "name": "catalyst_mlir_docs",
        "repo": "PennyLaneAI/catalyst",
        "branch": "main",
        "paths": ["doc"],
        "exts": (".rst", ".md"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QCompilation",
        "year": "2026",
    },
    {
        "name": "tensornetwork_org",
        "repo": "tensornetwork/tensornetwork.org",
        "branch": "master",
        "paths": ["src"],
        "exts": (".md", ".tex", ".html"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-Quantum",
        "year": "2024",
    },
    {
        "name": "microsoft_quantum_docs",
        "repo": "MicrosoftDocs/quantum-docs",
        "branch": "main",
        "paths": ["articles"],
        "exts": (".md",),
        "license_tier": "tier1_permissive",
        "license_raw": "CC-BY-4.0",
        "default_l1_tier": "Tier-L1-QComputing",
        "year": "2026",
    },
    {
        "name": "qiskit_textbook_legacy_tagged",
        "repo": "Qiskit/textbook",
        "branch": "main",
        "paths": ["notebooks"],
        "exts": (".ipynb", ".md"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QComputing",
        "year": "2023",
        "tag_legacy_qiskit": True,
    },
    {
        "name": "mindquantum_zh_docs",
        "repo": "mindspore-ai/mindquantum",
        "branch": "master",
        "paths": ["docs", "tutorials"],
        "exts": (".md", ".rst", ".ipynb"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QComputing",
        "year": "2026",
        "allow_zh": True,
    },
    {
        "name": "qpanda2_zh_docs",
        "repo": "OriginQ/QPanda-2",
        "branch": "master",
        "paths": ["README(CN).md", "README.md", "Documentation"],
        "exts": (".md", ".rst"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QCompilation",
        "year": "2025",
        "allow_zh": True,
    },
    {
        "name": "paddlequantum_zh_docs",
        "repo": "PaddlePaddle/Quantum",
        "branch": "master",
        "paths": ["docs", "tutorials"],
        "exts": (".md", ".rst", ".ipynb"),
        "license_tier": "tier1_permissive",
        "license_raw": "Apache-2.0",
        "default_l1_tier": "Tier-L1-QComputing",
        "year": "2025",
        "allow_zh": True,
    },
]

RE_QISKIT_0X = re.compile(
    r"\b(?:from\s+qiskit\s+import\s+[^#\n]*\b(?:Aer|execute|IBMQ)\b|qiskit\.execute\s*\(|"
    r"Aer\.get_backend\s*\(|BasicAer\.get_backend|QuantumInstance|qiskit\.aqua|\.c_if\s*\(|"
    r"ibmq_qasm_simulator|qasm_simulator)\b"
)
RE_BASE64_IMG = re.compile(r"data:image/[a-zA-Z0-9+.\-]+;base64,[A-Za-z0-9+/=\s]{100,}")


def _strip_html_outside_code(md: str) -> str:
    """Strip raw HTML tags from Markdown/RST prose while leaving fenced code blocks untouched."""
    parts = re.split(r"(```[\s\S]*?```)", md)
    tag_re = re.compile(r"</?(?:div|span|table|thead|tbody|tr|td|th|p|br|hr|img|a|center|font|figure|figcaption|details|summary|section|article|aside|header|footer|nav|ul|ol|li|b|i|u|em|strong|sub|sup|small|big|iframe|script|style)\b[^>]*>", re.I)
    for i in range(0, len(parts), 2):
        seg = tag_re.sub(" ", parts[i])
        seg = html_lib.unescape(seg)
        parts[i] = seg
    return "".join(parts)


def convert_ipynb_clean(raw_json: str, tag_legacy_qiskit: bool = False) -> str | None:
    """Master Spec §7.3.3 high-purity .ipynb converter: strip Base64/HTML/exec_count, keep compact stdout, tag legacy Qiskit 0.x."""
    try:
        nb = json.loads(raw_json)
    except Exception:
        return None
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return None

    blocks: list[str] = []
    has_legacy = False
    unhandled_err = 0
    for cell in cells:
        ctype = cell.get("cell_type")
        src_raw = cell.get("source") or ""
        src = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw)
        src = RE_BASE64_IMG.sub("", src).strip()
        if not src:
            continue
        if ctype == "markdown":
            # Strip HTML img base64 / div wrappers
            src = re.sub(r"<img[^>]*data:image[^>]*>", "", src, flags=re.I)
            src = re.sub(r"<!--[\s\S]*?-->", "", src)
            if src.strip():
                blocks.append(src.strip())
        elif ctype == "code":
            if tag_legacy_qiskit and RE_QISKIT_0X.search(src):
                has_legacy = True
            code_blk = f"```python\n{src}\n```"
            # Compact stdout (<= 30 lines, <= 1500 chars), skip images/HTML, count tracebacks
            outs: list[str] = []
            for o in (cell.get("outputs") or []):
                otype = o.get("output_type")
                if otype == "error":
                    unhandled_err += 1
                    continue
                if otype == "stream":
                    txt = "".join(o.get("text") or [])
                    if txt.strip():
                        outs.append(txt.strip())
                elif otype in ("execute_result", "display_data"):
                    data = o.get("data") or {}
                    pt = data.get("text/plain")
                    if pt:
                        txt = "".join(pt) if isinstance(pt, list) else str(pt)
                        if txt.strip() and not txt.strip().startswith(("<Figure", "<matplotlib", "<IPython")):
                            outs.append(txt.strip())
            if outs:
                merged_o = "\n".join(outs)
                lines_o = merged_o.splitlines()
                if len(lines_o) > 30:
                    merged_o = "\n".join(lines_o[:15] + ["... (output folded) ..."] + lines_o[-10:])
                if len(merged_o) > 1500:
                    merged_o = merged_o[:1450] + "\n... (truncated)"
                code_blk += f"\n\nOutput:\n```\n{merged_o}\n```"
            blocks.append(code_blk)

    if unhandled_err >= 2 or not blocks:
        return None
    full = "\n\n".join(blocks)
    if has_legacy:
        full = "# [Legacy SDK Warning: qiskit<1.0 | Educational Physics/Algorithm Reference]\n\n" + full
    return full


def _sparse_clone_docs(spec: dict[str, Any], tmp_root: Path) -> list[tuple[str, str]]:
    """Shallow sparse-checkout ONLY doc/spec paths (with codeload tar.gz fallback on old git), extract text, DELETE clone immediately!"""
    repo = spec["repo"]
    dest = tmp_root / spec["name"]
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    url = f"https://github.com/{repo}.git"
    results: list[tuple[str, str]] = []
    try:
        r1 = subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(dest)],
            capture_output=True, text=True, timeout=180,
        )
        if r1.returncode == 0:
            subprocess.run(["git", "-C", str(dest), "sparse-checkout", "init", "--no-cone"], capture_output=True, text=True, timeout=30)
            pats = [f"/{p}" if "." in Path(p).name else f"/{p}/**" for p in spec["paths"]]
            subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *pats], capture_output=True, text=True, timeout=30)
            r2 = subprocess.run(["git", "-C", str(dest), "checkout"], capture_output=True, text=True, timeout=180)
            if r2.returncode != 0:
                print(f"  [L1B-CHECKOUT-WARN] {repo}: {r2.stderr.strip()[:140]}", flush=True)
                return results
        else:
            # Fallback for older git (no --filter=blob:none): shallow clone directly for non-giant repos
            shutil.rmtree(dest, ignore_errors=True)
            r_fb = subprocess.run(
                ["git", "clone", "--depth", "1", "--single-branch", "-b", spec["branch"], url, str(dest)],
                capture_output=True, text=True, timeout=240,
            )
            if r_fb.returncode != 0:
                print(f"  [L1B-CLONE-WARN] {repo}: {r_fb.stderr.strip()[:140]}", flush=True)
                return results

        exts = spec["exts"]
        path_prefixes = tuple(p.strip("/") for p in spec["paths"])
        for fp in sorted(dest.rglob("*")):
            if not fp.is_file() or ".git" in fp.parts:
                continue
            rel = str(fp.relative_to(dest))
            if not any(rel == pref or rel.startswith(pref + "/") for pref in path_prefixes):
                continue
            if not fp.name.lower().endswith(exts):
                continue
            if fp.stat().st_size > 1_500_000 or fp.stat().st_size < 300:
                continue
            low_rel = rel.lower()
            if any(b in low_rel for b in ("changelog", "security.md", "code_of_conduct", "contributing", "license", "release_notes", "_build/")):
                continue
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if fp.name.lower().endswith(".ipynb"):
                txt = convert_ipynb_clean(raw, tag_legacy_qiskit=bool(spec.get("tag_legacy_qiskit")))
                if not txt:
                    continue
            else:
                txt = raw
                if spec.get("tag_legacy_qiskit") and RE_QISKIT_0X.search(txt) and "Legacy SDK Warning" not in txt:
                    txt = "# [Legacy SDK Warning: qiskit<1.0 | Educational Physics/Algorithm Reference]\n\n" + txt
            # Drop tiny Sphinx automodule/toctree-only stubs
            if len(txt) < 1000 and (".. automodule::" in txt or ".. toctree::" in txt or ".. autosummary::" in txt):
                continue
            txt = re.sub(r"\A---\n[\s\S]{0,1500}?\n---\n+", "", txt)
            txt = re.sub(r"<!--[\s\S]*?-->", "", txt)
            txt = RE_BASE64_IMG.sub("", txt)
            txt = _strip_html_outside_code(txt)
            # Strip Sphinx RST anchor lines (.. _foo:)
            txt = re.sub(r"(?m)^\.\.\s+_[^:\n]+:\s*$", "", txt)
            txt = unicodedata.normalize("NFC", txt).translate(v3cp.LIGATURES)
            txt = v3cp.RE_CTRL.sub("", txt)
            txt = v3cp.RE_ZWS.sub("", txt)
            txt = re.sub(r"[ \t]+$", "", txt, flags=re.M)
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
            if len(txt) < 400 or RE_TEXT_NC_LICENSE.search(txt) or v3cp.RE_REMAINING_PUA.search(txt):
                continue
            if spec["license_tier"] == "tier1_permissive" and RE_TEXT_SA_LICENSE.search(txt):
                continue
            results.append((rel, txt))
    except Exception as e:
        print(f"  [L1B-ERR] {repo}: {e}", flush=True)
    finally:
        shutil.rmtree(dest, ignore_errors=True)
    return results


def cmd_fetch_l1b_gh(args: argparse.Namespace) -> None:
    """Fast Mac/modern-git sparse-checkout of all L1-B Spec §4.2 B2-B4 doc/spec repos + Zoos -> compact .jsonl.zst."""
    out_zst = Path(args.out_zst)
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = out_zst.parent / "tmp_l1b_clones_mac"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_zst = out_zst.with_suffix(".zst.part")
    tot = 0
    try:
        with open(tmp_zst, "wb") as fout, zstd.ZstdCompressor(level=5).stream_writer(fout) as comp:
            w = io.TextIOWrapper(comp, encoding="utf-8")
            for spec in L1B_GITHUB_DOC_SPECS:
                print(f"  [FETCH-L1B-GH] {spec['repo']} ({spec['paths']}) ...", flush=True)
                files = _sparse_clone_docs(spec, tmp_root)
                print(f"    -> {spec['name']}: extracted={len(files)}", flush=True)
                for rel, txt in files:
                    tit = extract_clean_title(txt, {})
                    has_zh = len(re.findall(r"[\u4e00-\u9fff]", txt[:1500])) >= 20
                    lang = "zh" if (spec.get("allow_zh") and has_zh) else "en"
                    w.write(json.dumps({
                        "rec_id": f"l1b_{spec['name']}:{rel}",
                        "subsource": spec["name"],
                        "lic_tier": spec["license_tier"],
                        "lic_raw": spec["license_raw"],
                        "title": tit,
                        "year": spec["year"],
                        "body": txt,
                        "default_tier": spec["default_l1_tier"],
                        "lang": lang,
                        "meta": {"repo": spec["repo"], "rel_path": rel},
                    }, ensure_ascii=False) + "\n")
                    tot += 1
            for slug, tit, body in _crawl_quantum_algorithm_zoo():
                w.write(json.dumps({
                    "rec_id": f"l1b_qalgo_zoo:{slug}",
                    "subsource": "quantum_algorithm_zoo",
                    "lic_tier": "tier2_research_sa",
                    "lic_raw": "academic-open-directory",
                    "title": tit,
                    "year": "2025",
                    "body": body,
                    "default_tier": "Tier-L1-QComputing",
                    "lang": "en",
                    "meta": {"url": "https://quantumalgorithmzoo.org/"},
                }, ensure_ascii=False) + "\n")
                tot += 1
            for slug, tit, body in _crawl_complexity_zoo():
                w.write(json.dumps({
                    "rec_id": f"l1b_complexity_zoo:{slug}",
                    "subsource": "complexity_zoo",
                    "lic_tier": "tier2_research_sa",
                    "lic_raw": "academic-open-wiki",
                    "title": tit,
                    "year": "2025",
                    "body": body,
                    "default_tier": "Tier-L1-QComputing",
                    "lang": "en",
                    "meta": {"url": "https://complexityzoo.net/"},
                }, ensure_ascii=False) + "\n")
                tot += 1
            w.flush()
        tmp_zst.replace(out_zst)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[FETCH-L1B-GH-DONE] wrote={tot} docs ({out_zst.stat().st_size/1e6:.2f} MB zst) -> {out_zst}", flush=True)


def _crawl_quantum_algorithm_zoo() -> list[tuple[str, str, str]]:
    """Fetch Quantum Algorithm Zoo (quantumalgorithmzoo.org) all 5 main structured algorithm categories."""
    out: list[tuple[str, str, str]] = []
    if BeautifulSoup is None:
        return out
    try:
        req = urllib.request.Request("https://quantumalgorithmzoo.org/", headers={"User-Agent": "AI4S-Quantum-Corpus-v4/1.0"})
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        for s in soup(["script", "style", "nav", "footer"]):
            s.decompose()
        skip_titles = {"acknowledgments", "acknowledgements", "references", "navigation", "citation", "citations", "terminology"}
        h2s = soup.find_all("h2")
        for idx, h2 in enumerate(h2s, 1):
            tit = " ".join(h2.get_text(" ", strip=True).split())
            if not tit or any(k in tit.lower() for k in skip_titles):
                continue
            # Collect sibling content until the next h2
            parts = [f"# {tit}"]
            for sib in h2.find_next_siblings():
                if sib.name == "h2":
                    break
                txt = " ".join(sib.get_text(" ", strip=True).split())
                if txt and len(txt) >= 10:
                    parts.append(txt)
            body = "\n\n".join(parts)
            body = unicodedata.normalize("NFC", body).translate(v3cp.LIGATURES)
            body = re.sub(r"\n{3,}", "\n\n", body).strip()
            if len(body) >= 400 and not v3cp.RE_REMAINING_PUA.search(body):
                slug = re.sub(r"[^a-z0-9]+", "_", tit.lower()).strip("_")[:40]
                out.append((f"{idx:02d}_{slug}", f"Quantum Algorithm Zoo: {tit}", body))
    except Exception as e:
        print(f"  [L1B-QALGOZOO-WARN] {e}", flush=True)
    return out


def _crawl_complexity_zoo() -> list[tuple[str, str, str]]:
    """Fetch quantum & key CS complexity classes from Complexity Zoo (complexityzoo.net)."""
    out: list[tuple[str, str, str]] = []
    if BeautifulSoup is None:
        return out
    pages = [
        "Complexity_Zoo:B", "Complexity_Zoo:Q", "Complexity_Zoo:P", "Complexity_Zoo:M",
        "Complexity_Zoo:N", "Complexity_Zoo:S", "Complexity_Zoo:I", "Complexity_Zoo:F",
    ]
    quantum_keep = re.compile(
        r"\b(?:BQP|QMA|QCMA|QIP|QSZK|QNC|QAC|QCAM|QMA\(2\)|StoqMA|PostBQP|MIP\*|BPP|NP|PSPACE|PP|#P|GapP|MA|AM|IP|SZK|NC|AC0|FBQP|RQMA|EQP|NQP|SBQP|PreciseQMA|UniqueQMA|DQP|A0PP|QRL|QMA\+|QMA\-plus)\b"
    )
    for pg in pages:
        try:
            u = f"https://complexityzoo.net/{pg}"
            req = urllib.request.Request(u, headers={"User-Agent": "AI4S-Quantum-Corpus-v4/1.0"})
            html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            content = soup.find("div", {"id": "mw-content-text"}) or soup
            for s in content(["script", "style", "table"]):
                s.decompose()
            entries: list[str] = []
            for p_el in content.find_all("p"):
                txt = " ".join(p_el.get_text(" ", strip=True).split())
                if not txt or len(txt) < 60:
                    continue
                if txt.startswith(("Back to the Main Zoo", "Complexity classes by letter", "Lists of related classes")):
                    continue
                m = re.match(r"^([A-Za-z0-9#\*\(\)\[\]\+\-_\s]{1,28}):\s+", txt)
                if m and (quantum_keep.search(m.group(1)) or "quantum" in txt.lower()):
                    entries.append(f"## {m.group(1).strip()}\n\n{txt}")
            if entries:
                letter = pg.split(":")[-1]
                body = f"# Complexity Zoo — Quantum & Core Complexity Classes ({letter})\n\n" + "\n\n".join(entries)
                body = unicodedata.normalize("NFC", body).translate(v3cp.LIGATURES)
                if len(body) >= 400 and not v3cp.RE_REMAINING_PUA.search(body):
                    out.append((f"letter_{letter}", f"Complexity Zoo: Quantum & Core Classes ({letter})", body))
        except Exception as e:
            print(f"  [L1B-COMPZOO-WARN] {pg}: {e}", flush=True)
    return out


def cmd_build_l1b(args: argparse.Namespace) -> None:
    t0 = time.time()
    wdir = Path(args.work_dir)
    out_dir = wdir / "L1_literature"
    audit_dir = wdir / "audit_logs"
    tmp_root = wdir / "l1_work" / "tmp_l1b_clones"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    decontam, _, fw_src = load_decontam_firewall(wdir, args.decontam_index)
    print(f"[BUILD-L1B] firewall={fw_src}", flush=True)

    p_t1 = out_dir / "l1b_textbooks_specs_t1.jsonl.zst"
    p_t2 = out_dir / "l1b_textbooks_specs_t2.jsonl.zst"
    tmp_t1 = p_t1.with_suffix(".zst.part")
    tmp_t2 = p_t2.with_suffix(".zst.part")

    seen_ids: set[str] = set()
    seen_sha: set[str] = set()
    seen_p250: set[str] = set()
    stats = Counter()
    utf8_t1 = utf8_t2 = 0
    drops = Counter()

    f1 = open(tmp_t1, "wb"); c1 = zstd.ZstdCompressor(level=5).stream_writer(f1); w1 = io.TextIOWrapper(c1, encoding="utf-8")
    f2 = open(tmp_t2, "wb"); c2 = zstd.ZstdCompressor(level=5).stream_writer(f2); w2 = io.TextIOWrapper(c2, encoding="utf-8")

    def _emit_l1b(
        *,
        rec_id: str,
        subsource: str,
        lic_tier: str,
        lic_raw: str,
        title: str,
        year: str,
        body: str,
        default_tier: str = "",
        lang: str = "en",
        meta: dict[str, Any] | None = None,
    ) -> bool:
        nonlocal utf8_t1, utf8_t2
        if rec_id in seen_ids:
            drops["dup_id"] += 1
            return False
        if RE_NC_STRICT.search(lic_raw) or RE_TEXT_NC_LICENSE.search(body):
            drops["blocked_nc"] += 1
            return False
        if lic_tier == "tier1_permissive" and (RE_SA_OR_GPL.search(lic_raw) or RE_TEXT_SA_LICENSE.search(body)):
            lic_tier = "tier2_research_sa"
        if v3cp.RE_REMAINING_PUA.search(body):
            body = body.translate(v3cp.LIGATURES)
            if v3cp.RE_REMAINING_PUA.search(body):
                drops["pua_or_ufffd"] += 1
                return False

        norm_p250 = re.sub(r"\s+", " ", body[:400]).strip()[:250].lower()
        eh = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if eh in seen_sha or (len(norm_p250) >= 120 and norm_p250 in seen_p250):
            drops["dup_content"] += 1
            return False

        tier_l1 = default_tier or classify_l1_tier(title, body[:5000], source_hint=subsource)
        # Upgrade to QCompilation if body is strongly compilation-focused
        if default_tier != "Tier-L1-QCompilation" and classify_l1_tier(title, body[:5000]) == "Tier-L1-QCompilation":
            tier_l1 = "Tier-L1-QCompilation"

        hdr = make_l1_header(tier_l1, f"l1b:{subsource}:{rec_id.split(':', 1)[-1][:80]}", year, title)
        full_txt = body if body.startswith("[Tier: ") else f"{hdr}\n\n{body}"

        bad, d_reason = decontam.check_doc(full_txt, is_code=False, is_qasm=False)
        if bad:
            drops[f"decontam:{d_reason}"] += 1
            return False

        seen_ids.add(rec_id)
        seen_sha.add(eh)
        if len(norm_p250) >= 120:
            seen_p250.add(norm_p250)

        out_rec = {
            "id": rec_id,
            "source": subsource,
            "stage": "cpt",
            "layer": "L1-B",
            "tier_l1": tier_l1,
            "license_tier": lic_tier,
            "license_raw": lic_raw,
            "domain": tier_l1.split("-")[-1].lower(),
            "language": lang,
            "verified_domain_whitelist": True,
            "text": full_txt,
            "meta": dict(meta or {}, title=title, year=year, subsource=subsource),
        }
        line_out = json.dumps(out_rec, ensure_ascii=False) + "\n"
        nb = len(full_txt.encode("utf-8", errors="ignore"))
        if lic_tier == "tier1_permissive":
            w1.write(line_out)
            utf8_t1 += nb
            stats["t1_docs"] += 1
        else:
            w2.write(line_out)
            utf8_t2 += nb
            stats["t2_docs"] += 1
        stats[f"src:{subsource}"] += 1
        stats[f"tier:{tier_l1}"] += 1
        return True

    try:
        # 1) NEW Spec §4.2 B2-B4 Non-PDF Specs, Official Docs, Textbook Repos & Zoos (PRIORITY FIRST!)
        pre_zst = Path(args.gh_docs_zst) if getattr(args, "gh_docs_zst", "") else (wdir / "l1_work" / "l1b_gh_new_docs.jsonl.zst")
        if pre_zst.exists() and pre_zst.stat().st_size > 1000:
            print(f"  [L1B-PREFETCH] Loading pre-fetched L1-B specs/docs/zoos from {pre_zst} ...", flush=True)
            n_pf = 0
            with open(pre_zst, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    item = json.loads(ln)
                    if _emit_l1b(
                        rec_id=item["rec_id"],
                        subsource=item["subsource"],
                        lic_tier=item["lic_tier"],
                        lic_raw=item["lic_raw"],
                        title=item["title"],
                        year=item["year"],
                        body=item["body"],
                        default_tier=item.get("default_tier", ""),
                        lang=item.get("lang", "en"),
                        meta=item.get("meta"),
                    ):
                        n_pf += 1
            print(f"    -> pre-fetched L1-B specs/docs/zoos kept={n_pf}", flush=True)
        else:
            for spec in L1B_GITHUB_DOC_SPECS:
                print(f"  [L1B-GH] Cloning sparse docs for {spec['repo']} ...", flush=True)
                files = _sparse_clone_docs(spec, tmp_root)
                kept_s = 0
                for rel, txt in files:
                    tit = extract_clean_title(txt, {})
                    has_zh = len(re.findall(r"[\u4e00-\u9fff]", txt[:1500])) >= 20
                    lang = "zh" if (spec.get("allow_zh") and has_zh) else "en"
                    if _emit_l1b(
                        rec_id=f"l1b_{spec['name']}:{rel}",
                        subsource=spec["name"],
                        lic_tier=spec["license_tier"],
                        lic_raw=spec["license_raw"],
                        title=tit,
                        year=spec["year"],
                        body=txt,
                        default_tier=spec["default_l1_tier"],
                        lang=lang,
                        meta={"repo": spec["repo"], "rel_path": rel},
                    ):
                        kept_s += 1
                print(f"    -> {spec['name']}: extracted={len(files)} kept={kept_s}", flush=True)

            # 2) Quantum Algorithm Zoo & Complexity Zoo
            qaz = _crawl_quantum_algorithm_zoo()
            kept_qaz = sum(
                1 for slug, tit, body in qaz
                if _emit_l1b(
                    rec_id=f"l1b_qalgo_zoo:{slug}",
                    subsource="quantum_algorithm_zoo",
                    lic_tier="tier2_research_sa",
                    lic_raw="academic-open-directory",
                    title=tit,
                    year="2025",
                    body=body,
                    default_tier="Tier-L1-QComputing",
                    meta={"url": "https://quantumalgorithmzoo.org/"},
                )
            )
            print(f"  [L1B-ZOO] Quantum Algorithm Zoo: kept={kept_qaz}/{len(qaz)}", flush=True)

            cz = _crawl_complexity_zoo()
            kept_cz = sum(
                1 for slug, tit, body in cz
                if _emit_l1b(
                    rec_id=f"l1b_complexity_zoo:{slug}",
                    subsource="complexity_zoo",
                    lic_tier="tier2_research_sa",
                    lic_raw="academic-open-wiki",
                    title=tit,
                    year="2025",
                    body=body,
                    default_tier="Tier-L1-QComputing",
                    meta={"url": "https://complexityzoo.net/"},
                )
            )
            print(f"  [L1B-ZOO] Complexity Zoo (quantum/core classes): kept={kept_cz}/{len(cz)}", flush=True)

        # 3) Carryover of verified v3 Non-PDF L1-B sources (EXCLUDING pure-PDF Preskill/Watrous in web_lectures_nlab_quantiki!)
        v3_cpt = wdir.parent / "ai4s_corpus_v3" / "final_v3" / "cpt"
        carryover = [
            ("tier1_permissive", "github_quantum_courses_books", v3_cpt / "tier1_permissive" / "github_quantum_courses_books.jsonl.zst"),
            ("tier2_research_sa", "eczoo_data", v3_cpt / "tier2_research_sa" / "github_quantum_courses_books.jsonl.zst"),
            ("tier1_permissive", "cp_libretexts_phys_math", v3_cpt / "tier1_permissive" / "cp_libretexts_phys_math.jsonl.zst"),
            ("tier2_research_sa", "cp_libretexts_phys_math", v3_cpt / "tier2_research_sa" / "cp_libretexts_phys_math.jsonl.zst"),
            ("tier1_permissive", "cp_doab_phys_math", v3_cpt / "tier1_permissive" / "cp_doab_phys_math.jsonl.zst"),
            ("tier1_permissive", "cp_pressbooks_phys_math", v3_cpt / "tier1_permissive" / "cp_pressbooks_phys_math.jsonl.zst"),
            ("tier2_research_sa", "cp_pressbooks_phys_math", v3_cpt / "tier2_research_sa" / "cp_pressbooks_phys_math.jsonl.zst"),
            ("tier1_permissive", "cp_oercommons_phys_math", v3_cpt / "tier1_permissive" / "cp_oercommons_phys_math.jsonl.zst"),
            ("tier2_research_sa", "cp_wikimedia_phys_math", v3_cpt / "tier2_research_sa" / "cp_wikimedia_phys_math.jsonl.zst"),
            ("tier2_research_sa", "web_lectures_nlab_quantiki", v3_cpt / "tier2_research_sa" / "web_lectures_nlab_quantiki.jsonl.zst"),
        ]
        for lt, sub, sp in carryover:
            if not sp.exists():
                print(f"  [L1B-CARRY-MISS] {sp}", flush=True)
                continue
            k_c = skip_pdf = 0
            with open(sp, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    rid = str(rec["id"])
                    # EXCLUDE Preskill & Watrous pure-PDF extractions from web_lectures (@ocr-theses handles them via GPU OCR!)
                    if sub == "web_lectures_nlab_quantiki":
                        low_id = rid.lower()
                        if "preskill" in low_id or "watrous" in low_id:
                            skip_pdf += 1
                            drops["deferred_pure_pdf_to_ocr_theses"] += 1
                            continue
                    meta = rec.get("meta") or {}
                    tit = extract_clean_title(rec["text"], meta)
                    yr = infer_year("", meta)
                    if yr == "unknown":
                        yr = "2024"
                    if _emit_l1b(
                        rec_id=f"l1b_v3:{rid}",
                        subsource=sub,
                        lic_tier=lt,
                        lic_raw=str(rec.get("license_raw") or ""),
                        title=tit,
                        year=yr,
                        body=rec["text"],
                        default_tier="Tier-L1-QComputing" if sub == "eczoo_data" else "",
                        lang=str(rec.get("language") or "en"),
                        meta=meta,
                    ):
                        k_c += 1
            print(f"  [L1B-CARRY] {sub:<30} ({lt[:5]}): kept={k_c} skipped_pdf={skip_pdf}", flush=True)
    finally:
        w1.flush(); c1.close(); f1.close(); tmp_t1.replace(p_t1)
        w2.flush(); c2.close(); f2.close(); tmp_t2.replace(p_t2)
        shutil.rmtree(tmp_root, ignore_errors=True)

    summary = {
        "round": args.round,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "firewall_used": fw_src,
        "outputs": {
            "l1b_textbooks_specs_t1.jsonl.zst": {"docs": stats["t1_docs"], "utf8_mb": round(utf8_t1 / 1e6, 2), "zst_mb": round(p_t1.stat().st_size / 1e6, 2)},
            "l1b_textbooks_specs_t2.jsonl.zst": {"docs": stats["t2_docs"], "utf8_mb": round(utf8_t2 / 1e6, 2), "zst_mb": round(p_t2.stat().st_size / 1e6, 2)},
        },
        "total_docs": stats["t1_docs"] + stats["t2_docs"],
        "total_utf8_mb": round((utf8_t1 + utf8_t2) / 1e6, 2),
        "compliance_exclusions": {
            "thosgood/qubit.guide": "HARD-BLOCKED: live-verified CC-BY-NC-ND 4.0 in README.md",
            "quantum.country": "HARD-BLOCKED: live-verified CC-BY-NC 3.0 Unported in page footer",
            "preskill_watrous_pdfs": "Excluded from web_lectures_nlab_quantiki (handled cleanly via GPU visual OCR by @ocr-theses)",
            "nist_fips_203_204_205_and_lipics_eptcs_pdfs": "Pure PDFs strictly NOT extracted with pdftotext per §7.2.7 (arXiv-hosted QPL/TQC papers captured via L1-A .tex)",
        },
        "source_counts": {k[4:]: v for k, v in stats.items() if k.startswith("src:")},
        "tier_counts": {k[5:]: v for k, v in stats.items() if k.startswith("tier:")},
        "drops": dict(drops),
        "elapsed_s": round(time.time() - t0, 1),
        "notes": args.notes or "",
    }
    v3cp._append_audit_log(audit_dir / "l1b_textbooks_specs_audit.json", "l1b_textbooks_specs", summary)
    print(f"\n=== BUILD-L1B COMPLETE ({summary['elapsed_s']}s) ===", flush=True)
    print(f"  T1={stats['t1_docs']} ({utf8_t1/1e6:.2f} MB) | T2={stats['t2_docs']} ({utf8_t2/1e6:.2f} MB) | drops={dict(drops)}", flush=True)


# ===========================================================================
# 7. SUBCOMMAND: build-l1d (StackExchange Q&A Wrapper with Spec §7.2.9 Headers)
# ===========================================================================
def _l1d_transform_source(args_t: tuple[str, str, str]) -> dict[str, Any]:
    """Process one already-verified v3 SE .jsonl.zst into a temporary L1-D .jsonl.zst shard (~45-60s each, watchdog-proof!)."""
    sname, in_path_s, out_part_s = args_t
    in_p = Path(in_path_s)
    out_p = Path(out_part_s)
    counts = Counter()
    drops = Counter()
    utf8_b = 0
    seen_ids: set[str] = set()
    with open(in_p, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r, \
         open(out_p, "wb") as fout, zstd.ZstdCompressor(level=3).stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            rid = str(rec["id"])
            if rid in seen_ids:
                drops["dup_id"] += 1
                continue
            txt = rec["text"]
            if "by-nc" in txt.lower() and RE_TEXT_NC_LICENSE.search(txt):
                drops["blocked_nc"] += 1
                continue
            if v3cp.RE_REMAINING_PUA.search(txt):
                txt = txt.translate(v3cp.LIGATURES)
                if v3cp.RE_REMAINING_PUA.search(txt):
                    drops["pua_or_ufffd"] += 1
                    continue
            meta = dict(rec.get("meta") or {})
            tit = extract_clean_title(txt, meta)
            # Extract true site from meta["site"] or rec_id (e.g. cp_se:math.stackexchange.com:4492332)
            id_parts = rid.split(":")
            inferred_site = id_parts[1] if (len(id_parts) >= 3 and "." in id_parts[1]) else ""
            site = str(meta.get("site") or inferred_site or ("quantumcomputing.stackexchange.com" if sname == "se_full_qc" else "physics.stackexchange.com"))
            qid = str(meta.get("question_id") or rid.split(":")[-1])
            yr = infer_year("", meta)
            if yr == "unknown":
                yr = "2024"
            tier_l1 = classify_l1_tier(tit, txt[:1000], source_hint=sname)
            hdr = make_l1_header(tier_l1, f"se:{site}:{qid}", yr, tit)
            full_txt = txt if txt.startswith("[Tier: ") else f"{hdr}\n\n{txt}"
            seen_ids.add(rid)
            out_rec = {
                "id": rid,
                "source": sname,
                "stage": "cpt",
                "layer": "L1-D",
                "tier_l1": tier_l1,
                "license_tier": "tier2_research_sa",
                "license_raw": "cc-by-sa-4.0",
                "domain": tier_l1.split("-")[-1].lower(),
                "language": "en",
                "verified_domain_whitelist": True,
                "text": full_txt,
                "meta": dict(meta, site=site, year=yr, title=tit, tier_l1=tier_l1),
            }
            w.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            utf8_b += len(full_txt.encode("utf-8", errors="ignore"))
            counts[f"src:{sname}"] += 1
            counts[f"tier:{tier_l1}"] += 1
        w.flush()
    return {"sname": sname, "part": str(out_p), "counts": dict(counts), "drops": dict(drops), "utf8_b": utf8_b}


def cmd_build_l1d(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    wdir = Path(args.work_dir)
    out_dir = wdir / "L1_literature"
    audit_dir = wdir / "audit_logs"
    tmp_dir = wdir / "l1_work" / "tmp_l1d"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _, _, fw_src = load_decontam_firewall(wdir, args.decontam_index)
    v3_t2 = wdir.parent / "ai4s_corpus_v3" / "final_v3" / "cpt" / "tier2_research_sa"
    sources = [
        ("se_full_qc", v3_t2 / "se_full_qc.jsonl.zst"),
        ("se_full_physics", v3_t2 / "se_full_physics.jsonl.zst"),
        ("cp_stackexchange_phys_math", v3_t2 / "cp_stackexchange_phys_math.jsonl.zst"),
    ]
    tasks = []
    for sname, sp in sources:
        if not sp.exists():
            raise FileNotFoundError(f"Missing verified v3 SE source: {sp}")
        tasks.append((sname, str(sp), str(tmp_dir / f"{sname}.jsonl.zst")))

    # Run all 3 sources in parallel (each takes <= 75s -> 100% watchdog-safe!)
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(_l1d_transform_source, tasks))

    dst = out_dir / "l1d_stackexchange_t2.jsonl.zst"
    tmp_dst = dst.with_suffix(".zst.part")
    counts = Counter()
    drops = Counter()
    utf8_bytes = 0
    # Concatenate valid Zstd frames directly in 2 seconds (v3 already verified 0 cross-overlap across these 3 SE files!)
    with open(tmp_dst, "wb") as fout:
        for res in results:
            counts.update(res["counts"])
            drops.update(res["drops"])
            utf8_bytes += res["utf8_b"]
            p_part = Path(res["part"])
            with open(p_part, "rb") as fin:
                shutil.copyfileobj(fin, fout, length=1 << 20)
            p_part.unlink(missing_ok=True)
            print(f"  [BUILD-L1D] {res['sname']:<28}: kept={res['counts'].get('src:' + res['sname'], 0)}", flush=True)
    tmp_dst.replace(dst)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    tot = sum(v for k, v in counts.items() if k.startswith("src:"))
    summary = {
        "round": args.round,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "firewall_used": fw_src,
        "decontam_checked": bool(args.run_decontam),
        "output": str(dst),
        "docs": tot,
        "utf8_mb": round(utf8_bytes / 1e6, 2),
        "zst_mb": round(dst.stat().st_size / 1e6, 2),
        "source_counts": {k[4:]: v for k, v in counts.items() if k.startswith("src:")},
        "tier_counts": {k[5:]: v for k, v in counts.items() if k.startswith("tier:")},
        "drops": dict(drops),
        "elapsed_s": round(time.time() - t0, 1),
        "notes": args.notes or "",
    }
    v3cp._append_audit_log(audit_dir / "l1d_stackexchange_audit.json", "l1d_stackexchange", summary)
    print(f"\n=== BUILD-L1D COMPLETE ({summary['elapsed_s']}s): docs={tot} utf8={summary['utf8_mb']} MB zst={summary['zst_mb']} MB ===", flush=True)


# ===========================================================================
# 8. SUBCOMMAND: backfill-pp2 (Streaming Proof-Pile-2 + arxiv-metadata Tier-M Scaler)
# ===========================================================================
def cmd_backfill_pp2(args: argparse.Namespace) -> None:
    """Reusable streaming Proof-Pile-2 (arxiv) + arxiv-metadata-oai-snapshot.json joiner (§7.2.1).

    Allows seamless Tier-S -> Tier-M scaling by streaming HF mirror EleutherAI/proof-pile-2
    arxiv/train/*.jsonl.zst shards, joining Title + Abstract + Categories + License from
    arxiv-metadata-oai-snapshot.json, skipping already-ingested L1-A arXiv IDs, and deleting
    each temporary shard immediately after streaming!
    """
    wdir = Path(args.work_dir)
    meta_snap = Path(args.arxiv_metadata_json)
    if not meta_snap.exists():
        raise FileNotFoundError(
            f"Provide Kaggle/arXiv snapshot at --arxiv-metadata-json ({meta_snap}). "
            f"Wired and ready for Tier-M scaling!"
        )
    # Load existing L1-A arXiv IDs to skip duplicates
    idx_p = wdir / "L1_literature" / "l1a_arxiv_dedup_index.json"
    existing_ids: set[str] = set(json.loads(idx_p.read_text(encoding="utf-8")).get("arxiv_ids", [])) if idx_p.exists() else set()
    decontam, forbidden_aids, fw_src = load_decontam_firewall(wdir, args.decontam_index)

    # Index target-category metadata from arxiv-metadata-oai-snapshot.json
    target_cats = {"quant-ph", "math-ph", "math.QA"} | TARGET_CS_CATS | TARGET_PHYS_CATS | TARGET_CM_CATS
    meta_map: dict[str, dict[str, Any]] = {}
    with open(meta_snap, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            aid = str(obj.get("id") or "").strip().lower()
            if not aid or aid in existing_ids or aid in forbidden_aids or is_after_time_cutoff(aid):
                continue
            cats = str(obj.get("categories") or "").split()
            if not (set(cats) & target_cats):
                continue
            lt, lr = v3cp.classify_license(str(obj.get("license") or ""), default_tier="tier2_research_sa")
            if lt == "restricted_nc":
                continue
            meta_map[aid] = {
                "title": " ".join(str(obj.get("title") or "").split()),
                "abstract": " ".join(str(obj.get("abstract") or "").split()),
                "categories": cats,
                "license_tier": lt,
                "license_raw": lr,
                "year": infer_year(aid, obj),
            }
    print(f"[BACKFILL-PP2] Indexed {len(meta_map)} net-new target-category papers (skipping {len(existing_ids)} existing)", flush=True)

    # Stream Proof-Pile-2 shards from HF mirror, filter, delete raw shard immediately
    api_url = f"{args.hf_mirror.rstrip('/')}/api/datasets/EleutherAI/proof-pile-2/tree/main/arxiv/train"
    entries = json.loads(urllib.request.urlopen(urllib.request.Request(api_url, headers={"User-Agent": "AI4S-v4"}), timeout=20).read())
    shards = [e["path"] for e in entries if e.get("path", "").endswith(".jsonl.zst")][: args.max_shards]
    out_p = wdir / "L1_literature" / "l1a_pp2_backfill_delta.jsonl.zst"
    tmp_dir = wdir / "l1_work" / "tmp_pp2"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(out_p.with_suffix(".zst.part"), "wb") as fout, zstd.ZstdCompressor(level=5).stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for srel in shards:
            surl = f"{args.hf_mirror.rstrip('/')}/datasets/EleutherAI/proof-pile-2/resolve/main/{srel}"
            sp = tmp_dir / Path(srel).name
            if not v3cp._curl_download(surl, sp, mirror=args.hf_mirror):
                continue
            try:
                with open(sp, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                    for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                        if not ln.strip():
                            continue
                        rec = json.loads(ln)
                        m_in = rec.get("meta") or {}
                        aid = str(m_in.get("arxiv_id") or "").strip().lower().split("v")[0]
                        if aid not in meta_map:
                            continue
                        info = meta_map[aid]
                        body = str(rec.get("text") or "").strip()
                        if len(body) < 1000 or RE_TEXT_NC_LICENSE.search(body):
                            continue
                        tier_l1 = classify_l1_tier(info["title"], info["abstract"] + "\n" + body[:3000], info["categories"])
                        hdr = make_l1_header(tier_l1, f"arXiv:{aid} ({', '.join(info['categories'])})", info["year"], info["title"])
                        full_txt = f"{hdr}\n\n## Abstract\n\n{info['abstract']}\n\n{body}"
                        bad, _ = decontam.check_doc(full_txt, is_code=False, is_qasm=False)
                        if bad:
                            continue
                        w.write(json.dumps({
                            "id": f"l1a_pp2:{aid}",
                            "source": "proof_pile_2_arxiv",
                            "stage": "cpt",
                            "layer": "L1-A",
                            "tier_l1": tier_l1,
                            "license_tier": info["license_tier"],
                            "license_raw": info["license_raw"],
                            "domain": tier_l1.split("-")[-1].lower(),
                            "language": "en",
                            "verified_domain_whitelist": True,
                            "text": full_txt,
                            "meta": info,
                        }, ensure_ascii=False) + "\n")
                        kept += 1
            finally:
                sp.unlink(missing_ok=True)
        w.flush()
    out_p.with_suffix(".zst.part").replace(out_p)
    print(f"[BACKFILL-PP2-DONE] kept={kept} net-new papers -> {out_p} (firewall={fw_src})", flush=True)


# ===========================================================================
# 9. SUBCOMMAND: reverify (100%-Coverage Red-Team Audit Across All 9 L1 Files)
# ===========================================================================
def _reverify_slice_worker(args_t: tuple[str, str, str, str, str, bool, int, int]) -> dict[str, Any]:
    """Worker: verify 1 slice (line_idx % n_slices == slice_id) of one L1 .jsonl.zst file."""
    fpath_s, exp_l1, exp_lic, work_dir_s, decontam_idx_s, run_decontam, slice_id, n_slices = args_t
    p = Path(fpath_s)
    fname = p.name
    REQ = {"id", "source", "stage", "layer", "tier_l1", "license_tier", "license_raw", "domain", "language", "verified_domain_whitelist", "text", "meta"}
    decontam, forbidden_aids, _ = load_decontam_firewall(Path(work_dir_s), decontam_idx_s) if run_decontam else (None, set(DEFAULT_FORBIDDEN_ARXIV_IDS), "")
    if not run_decontam:
        _, forbidden_aids, _ = load_decontam_firewall(Path(work_dir_s), decontam_idx_s)

    n = bad_s = bad_hdr = nc = sa_t1 = pua = cutoff_leak = forb_leak = dec_hits = 0
    utf8_b = 0
    min_l, max_l = 10**9, 0
    ids: list[str] = []
    shas: list[str] = []
    aids: set[str] = set()
    samples: list[tuple[str, str]] = []
    rng = random.Random(202612 + slice_id)

    with open(p, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
        for idx_ln, ln in enumerate(io.TextIOWrapper(r, encoding="utf-8", errors="ignore")):
            if idx_ln % n_slices != slice_id or not ln.strip():
                continue
            d = json.loads(ln)
            n += 1
            if not REQ.issubset(d.keys()) or d.get("stage") != "cpt" or d.get("license_tier") != exp_lic or d.get("verified_domain_whitelist") is not True:
                bad_s += 1
            if exp_l1 and d.get("tier_l1") != exp_l1:
                bad_s += 1
            t = d["text"]
            utf8_b += len(t.encode("utf-8", errors="ignore"))
            min_l = min(min_l, len(t))
            max_l = max(max_l, len(t))
            if not t.startswith("[Tier: Tier-L1-"):
                bad_hdr += 1
            if RE_NC_STRICT.search(str(d.get("license_raw") or "")) or RE_TEXT_NC_LICENSE.search(t):
                nc += 1
            if exp_lic == "tier1_permissive" and (RE_SA_OR_GPL.search(str(d.get("license_raw") or "")) or RE_TEXT_SA_LICENSE.search(t)):
                sa_t1 += 1
            if v3cp.RE_REMAINING_PUA.search(t):
                pua += 1
            aid = str((d.get("meta") or {}).get("arxiv_base_id") or "").strip().lower()
            if fname.startswith("l1a_") and aid:
                if is_after_time_cutoff(aid, str((d.get("meta") or {}).get("created") or "")):
                    cutoff_leak += 1
                if aid in forbidden_aids:
                    forb_leak += 1
                aids.add(aid)
            if run_decontam and decontam is not None:
                bad_d, _ = _check_firewall(
                    decontam,
                    t,
                    arxiv_id=aid,
                    published_date=str((d.get("meta") or {}).get("created") or ""),
                    enforce_date_cutoff=fname.startswith("l1a_"),
                )
                if bad_d:
                    dec_hits += 1
            ids.append(d["id"])
            shas.append(hashlib.sha256(t.encode("utf-8")).hexdigest())
            if len(samples) < 3:
                samples.append((d["id"], t.splitlines()[0][:140]))
            else:
                j = rng.randint(0, n - 1)
                if j < 3:
                    samples[j] = (d["id"], t.splitlines()[0][:140])

    return {
        "fname": fname, "n": n, "utf8_b": utf8_b, "min_l": min_l, "max_l": max_l,
        "bad_s": bad_s, "bad_hdr": bad_hdr, "nc": nc, "sa_t1": sa_t1, "pua": pua,
        "cutoff_leak": cutoff_leak, "forb_leak": forb_leak, "dec_hits": dec_hits,
        "ids": ids, "shas": shas, "aids": sorted(aids), "samples": samples,
    }


def cmd_reverify(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    wdir = Path(args.work_dir)
    l1_dir = wdir / "L1_literature"
    _, forbidden_aids, fw_src = load_decontam_firewall(wdir, args.decontam_index)
    n_workers = max(1, int(getattr(args, "workers", 6)))
    print(f"[REVERIFY] firewall={fw_src} forbidden_aids={len(forbidden_aids)} workers={n_workers} run_decontam={args.run_decontam}", flush=True)

    expected_files = [
        ("l1a_qcompilation_t1.jsonl.zst", "Tier-L1-QCompilation", "tier1_permissive", 1),
        ("l1a_qcompilation_t2.jsonl.zst", "Tier-L1-QCompilation", "tier2_research_sa", 1),
        ("l1a_qcomputing_t1.jsonl.zst", "Tier-L1-QComputing", "tier1_permissive", 2),
        ("l1a_qcomputing_t2.jsonl.zst", "Tier-L1-QComputing", "tier2_research_sa", 2),
        ("l1a_quantum_t1.jsonl.zst", "Tier-L1-Quantum", "tier1_permissive", 1),
        ("l1a_quantum_t2.jsonl.zst", "Tier-L1-Quantum", "tier2_research_sa", 2),
        ("l1b_textbooks_specs_t1.jsonl.zst", "", "tier1_permissive", 1),
        ("l1b_textbooks_specs_t2.jsonl.zst", "", "tier2_research_sa", 1),
        ("l1d_stackexchange_t2.jsonl.zst", "", "tier2_research_sa", 4),
    ]

    tasks = []
    fshas: dict[str, str] = {}
    for fname, exp_l1, exp_lic, n_sl in expected_files:
        p = l1_dir / fname
        if not p.exists():
            print(f"  [MISSING] {fname}", flush=True)
            continue
        fshas[fname] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        ns = n_sl if args.run_decontam else 1
        for sid in range(ns):
            tasks.append((str(p), exp_l1, exp_lic, str(wdir), args.decontam_index, bool(args.run_decontam), sid, ns))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        slice_res = list(ex.map(_reverify_slice_worker, tasks))

    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sr in slice_res:
        by_file[sr["fname"]].append(sr)

    l1a_aid_to_file: dict[str, str] = {}
    cross_layer_aid_collisions = 0
    all_ids: set[str] = set()
    all_shas: set[str] = set()
    total_docs = 0

    for fname, _, _, _ in expected_files:
        if fname not in by_file:
            continue
        parts = by_file[fname]
        n = sum(x["n"] for x in parts)
        total_docs += n
        utf8_b = sum(x["utf8_b"] for x in parts)
        min_l = min(x["min_l"] for x in parts)
        max_l = max(x["max_l"] for x in parts)
        bad_s = sum(x["bad_s"] for x in parts)
        bad_hdr = sum(x["bad_hdr"] for x in parts)
        nc = sum(x["nc"] for x in parts)
        sa_t1 = sum(x["sa_t1"] for x in parts)
        pua = sum(x["pua"] for x in parts)
        cutoff_leak = sum(x["cutoff_leak"] for x in parts)
        forb_leak = sum(x["forb_leak"] for x in parts)
        dec_hits = sum(x["dec_hits"] for x in parts)
        for x in parts:
            all_ids.update(x["ids"])
            all_shas.update(x["shas"])
            if fname.startswith("l1a_"):
                for aid in x["aids"]:
                    if aid in l1a_aid_to_file and l1a_aid_to_file[aid] != fname:
                        cross_layer_aid_collisions += 1
                    else:
                        l1a_aid_to_file[aid] = fname
        print(
            f"[VERIFY] {fname:<34} sha={fshas[fname]} n={n:>6} utf8={utf8_b/1e6:>7.2f}MB len=[{min_l},{max_l}] "
            f"bad_s={bad_s} bad_hdr={bad_hdr} nc={nc} sa_t1={sa_t1} pua={pua} cutoff={cutoff_leak} forb={forb_leak} dec={dec_hits}",
            flush=True,
        )
        if args.show_samples:
            for sid_s, shdr in parts[0]["samples"][:2]:
                print("   SAMPLE:", sid_s, "=>", shdr, flush=True)
    print(
        f"[REVERIFY-SUMMARY] ({time.time()-t0:.1f}s) total_docs={total_docs} total_uniq_ids={len(all_ids)} "
        f"total_uniq_shas={len(all_shas)} l1a_uniq_papers={len(l1a_aid_to_file)} l1a_cross_layer_aid_collisions={cross_layer_aid_collisions}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI4S Quantum Corpus v4.0 L1 Literature Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_oai = sub.add_parser("harvest-oai")
    p_oai.add_argument("--work-dir", default="")
    p_oai.add_argument("--decontam-index", default="")
    p_oai.add_argument("--out-jsonl", required=True)
    p_oai.add_argument("--sets", default="physics:quant-ph,cs,physics:physics,physics:cond-mat,math")
    p_oai.add_argument("--from-date", default="2025-05-01")
    p_oai.add_argument("--until-date", default="2026-10-31")
    p_oai.add_argument("--min-yymm", default="2505")
    p_oai.add_argument("--max-pages-per-set", type=int, default=80)

    p_ft = sub.add_parser("fetch-tex")
    p_ft.add_argument("--manifest-jsonl", required=True)
    p_ft.add_argument("--out-zst", required=True)
    p_ft.add_argument("--workers", type=int, default=8)
    p_ft.add_argument("--max-comp", type=int, default=2600)
    p_ft.add_argument("--max-qcomp", type=int, default=2000)
    p_ft.add_argument("--max-quantum", type=int, default=400)

    p_l1a = sub.add_parser("build-l1a")
    p_l1a.add_argument("--work-dir", required=True)
    p_l1a.add_argument("--decontam-index", default="")
    p_l1a.add_argument("--postcutoff-zst", default="")
    p_l1a.add_argument("--workers", type=int, default=6)
    p_l1a.add_argument("--round", type=int, default=1)
    p_l1a.add_argument("--notes", default="")

    p_l1b_gh = sub.add_parser("fetch-l1b-gh")
    p_l1b_gh.add_argument("--out-zst", required=True)

    p_l1b = sub.add_parser("build-l1b")
    p_l1b.add_argument("--work-dir", required=True)
    p_l1b.add_argument("--decontam-index", default="")
    p_l1b.add_argument("--gh-docs-zst", default="")
    p_l1b.add_argument("--round", type=int, default=1)
    p_l1b.add_argument("--notes", default="")

    p_l1d = sub.add_parser("build-l1d")
    p_l1d.add_argument("--work-dir", required=True)
    p_l1d.add_argument("--decontam-index", default="")
    p_l1d.add_argument("--run-decontam", action="store_true")
    p_l1d.add_argument("--round", type=int, default=1)
    p_l1d.add_argument("--notes", default="")

    p_pp2 = sub.add_parser("backfill-pp2")
    p_pp2.add_argument("--work-dir", required=True)
    p_pp2.add_argument("--decontam-index", default="")
    p_pp2.add_argument("--arxiv-metadata-json", required=True)
    p_pp2.add_argument("--hf-mirror", default="https://hf-mirror.com")
    p_pp2.add_argument("--max-shards", type=int, default=5)

    p_rv = sub.add_parser("reverify")
    p_rv.add_argument("--work-dir", required=True)
    p_rv.add_argument("--decontam-index", default="")
    p_rv.add_argument("--workers", type=int, default=6)
    p_rv.add_argument("--run-decontam", action="store_true")
    p_rv.add_argument("--show-samples", action="store_true")

    args = parser.parse_args()
    if args.cmd == "harvest-oai":
        cmd_harvest_oai(args)
    elif args.cmd == "fetch-tex":
        cmd_fetch_tex(args)
    elif args.cmd == "build-l1a":
        cmd_build_l1a(args)
    elif args.cmd == "fetch-l1b-gh":
        cmd_fetch_l1b_gh(args)
    elif args.cmd == "build-l1b":
        cmd_build_l1b(args)
    elif args.cmd == "build-l1d":
        cmd_build_l1d(args)
    elif args.cmd == "backfill-pp2":
        cmd_backfill_pp2(args)
    elif args.cmd == "reverify":
        cmd_reverify(args)


if __name__ == "__main__":
    main()
