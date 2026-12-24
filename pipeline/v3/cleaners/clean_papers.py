#!/usr/bin/env python3
"""Dedicated Academic Paper Corpus Collector, Iterative Cleaner, Cross-Dedup & Auditor (v3.0).

Owns ALL 3 Academic Paper datasets + Frozen 200-paper Held-out BPB Eval:
  1. `cp_arxiv_quantum_phys`  (Common Pile arXiv filtered, 10 parquets -> Tier-1 & Tier-2)
  2. `cp_pes2o_quantum_phys`  (Common Pile PeS2o filtered, 10 parquets -> Tier-1 & Tier-2)
  3. `arxiv_live_2024_2026`   (Fresh 2024-2026 live arXiv HTML+/e-print/ -> Tier-2)
  4. `heldout_arxiv_2024_2026_bpb` (Exact 200 clean 2024-2026 quant-ph papers -> eval_isolated_v3)

Subcommands:
  - `collect`: Clean parallel per-shard parquet re-collection preserving FULL metadata & exact
               per-doc licenses (zero race-condition corruption!).
  - `freeze-heldout`: Clean, inspect, deduplicate & freeze the exact 200-paper Held-out BPB set
                      into `final_v3/eval_isolated_v3/heldout_arxiv_2024_2026_bpb.jsonl.zst`.
  - `clean`: Run iterative Round-N precision topic filtering, paper-specific format cleaning,
             strict license tiering (0 NC, 0 SA/nonexclusive in tier1), cross-dataset dedup
             (arXiv ID + title + exact SHA-256 + MinHash LSH), and zero-leak decontam against
             `decontam_index_v3.json` + frozen 200 heldout papers!
  - `sample`: Draw stratified random + borderline + extreme/noisy real samples for manual review.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import zstandard as zstd

# Import DecontaminatorV3 from parent pipeline/v3 directory
V3_DIR = Path(__file__).resolve().parents[1]
if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))
from decontam_v3 import DecontaminatorV3  # noqa: E402


# ===========================================================================
# 1. STRICT LICENSE PARSING (Pitfall 4 — Hard-block CC-BY-NC, exact Tier-1/2)
# ===========================================================================
RE_NC_STRICT = re.compile(
    r"(?:cc[\s\-_]*by[\s\-_]*nc(?:\b|[\-_]?(?:sa|nd|\d))|\bby[\-_]nc\b|"
    r"non[\-\s]?commercial|creativecommons\.org/licenses/by-nc)",
    re.I,
)
RE_SA_OR_GPL = re.compile(
    r"(?:cc[\s\-_]*by[\s\-_]*sa(?:\b|[\-_]?\d)|\bby[\-_]sa\b|share[\-\s]?alike|"
    r"creativecommons\.org/licenses/by-sa|\b(?:a|l)?gpl(?:v?\d|\b))",
    re.I,
)
RE_NONEXCLUSIVE = re.compile(
    r"(?:arxiv[\-\s_]*nonexclusive|nonexclusive[\-\s_]*distrib|arxiv\.org/licenses/nonexclusive)",
    re.I,
)
RE_PERMISSIVE = re.compile(
    r"(?:creative\s+commons\s*-\s*attribution\b(?!.*share[\-\s]?alike)(?!.*non[\-\s]?commercial)|"
    r"creativecommons\.org/licenses/by/\d|"
    r"creativecommons\.org/publicdomain/zero|"
    r"\bcc[\s\-_]*by(?:[\s\-_]*\d(?:\.\d)?)?\b(?!.*(?:nc|sa))|"
    r"\bccby\b|\bcc0\b|\bpublic[\-\s_]*domain\b|^pd$|\bmit\b|\bapache[\-\s]*2|\bbsd\b|\bodc[\-\s]*by\b)",
    re.I,
)


def classify_license(license_raw: str, default_tier: str = "tier2_research_sa") -> tuple[str, str]:
    """Return (license_tier, normalized_license_raw). Strictly blocks NC and never leaks SA/nonexclusive into tier1."""
    raw = (license_raw or "").strip()
    low = raw.lower()
    if RE_NC_STRICT.search(low):
        return "restricted_nc", raw or "cc-by-nc"
    if RE_NONEXCLUSIVE.search(low):
        return "tier2_research_sa", raw or "arxiv-nonexclusive"
    if RE_SA_OR_GPL.search(low):
        return "tier2_research_sa", raw or "cc-by-sa-4.0"
    if raw and RE_PERMISSIVE.search(low):
        return "tier1_permissive", raw
    # Fail-safe: unknown license NEVER goes into tier1_permissive!
    return default_tier, raw or "unknown-research"


# ===========================================================================
# 2. PRECISION TOPIC PURITY GATES (Pitfall 1 — Target >= 98% Manual Purity)
# ===========================================================================
RE_TIER_A_QUANTUM = re.compile(
    r"\b(?:"
    r"qubits?|qudits?|qutrits?|"
    r"quantum\s+(?:circuit|gate|computing|computer|computation|algorithm|mechanics|information|"
    r"error\s+correction|entanglement|teleportation|supremacy|advantage|simulation|simulator|"
    r"annealing|chemistry|optics|field\s+theory|chromodynamics|electrodynamics|state|channel|"
    r"walk|fourier|phase\s+estimation|hall\s+effect|dot|well|tunneling|harmonic\s+oscillator|"
    r"gravity|spin|many[\-\s]body|criticality|phase\s+transition|chaos|metrology|sensing|"
    r"cryptography|key\s+distribution|complexity|advantage|volume|fidelity|tomography|"
    r"thermodynamics|transport|control|memory|repeater|network|compiling|compiler|advantage|"
    r"register|processor|hardware|supremacy|bit|logic|measurement|nonlocality|steering|"
    r"discord|coherence|decoherence|dynamics|trajectories|jump|master\s+equation|monte\s+carlo)|"
    r"hilbert\s+space|schr[oö]dinger|heisenberg\s+(?:uncertainty|model|chain|picture|group)|"
    r"dirac\s+(?:equation|fermion|operator|cone|spinor)|pauli\s+(?:matri(?:x|ces)|operator|group|string)|"
    r"density\s+matrix|bell\s+(?:inequality|state|pair|test|nonlocality)|chsh\s+inequality|"
    r"bloch\s+(?:sphere|vector|band|theorem)|clifford\s+(?:group|gate|circuit|algebra)|"
    r"stabilizer\s+(?:code|state|formalism|group)|surface\s+code|toric\s+code|color\s+code|"
    r"ldpc\s+code|css\s+code|rydberg\s+(?:atom|blockade|state|interaction)|neutral\s+atom|"
    r"superconducting\s+qubit|transmon|fluxonium|trapped\s+ion|ion\s+trap|"
    r"qiskit|pennylane|openqasm|cirq|pyquil|tket|bravyi|kitaev|jordan[\-\s]wigner|trotter|"
    r"lindblad|kraus\s+operator|choi\s+matrix|povm|cptp|l[uü]ders\s+operation|"
    r"tensor\s+network|dmrg|matrix\s+product\s+state|peps\b|mera\b|zx[\-\s]calculus|"
    r"qaoa\b|vqe\b|qft\b|qpe\b|grover'?s?\s+algorithm|shor'?s?\s+algorithm|hhl\s+algorithm|"
    r"majorana|anyons?|bose[\-\s]einstein|fock\s+space|second\s+quantization|"
    r"wigner\s+function|bra[\-\s]ket|eigenstate|wavefunction|wave\s+function|commutator|"
    r"cnot\b|toffoli|hadamard\s+gate|entanglement\s+entropy|von\s+neumann\s+entropy|"
    r"bqp\b|qma\b|quantum[\-\s]sat|cvqkd|qkd\b|cavity\s+qed|circuit\s+qed|jaynes[\-\s]cummings|"
    r"rab[i]\s+oscillation|ramsey\s+interferometry|bloch[\-\s]redfield|floquet\s+engineering"
    r")\b",
    re.I,
)

RE_TIER_B_PHYSICS = re.compile(
    r"\b(?:"
    r"lagrangian|hamiltonian|maxwell'?s?\s+equations|electrodynamics|statistical\s+mechanics|"
    r"partition\s+function|condensed\s+matter|superconductiv(?:e|ity)|superconductor|"
    r"ferromagnet|antiferromagnet|ising\s+model|hubbard\s+model|potts\s+model|spin\s+chain|"
    r"spin\s+glass|spin\s+liquid|lattice\s+qcd|gauge\s+theory|yang[\-\s]mills|"
    r"conformal\s+field\s+theory|string\s+theory|general\s+relativity|special\s+relativity|"
    r"lorentz\s+(?:invariance|transformation|symmetry)|black\s+hole|spacetime|minkowski|"
    r"renormalization\s+group|feynman\s+(?:diagram|path|integral)|scattering\s+amplitude|"
    r"optical\s+lattice|laser\s+cooling|ultracold\s+atom|bose\s+gas|fermi\s+gas|"
    r"topological\s+(?:insulator|superconductor|order|phase|invariant)|skyrmion|"
    r"phonon|magnon|polariton|exciton|plasmon|fermion|boson|hadron|quark|lepton|muon|"
    r"neutrino|nucleon|deuteron|keldysh|schwinger|green'?s?\s+function|hartree[\-\s]fock|"
    r"density\s+functional\s+theory|kohn[\-\s]sham|tight[\-\s]binding|brillouin\s+zone|"
    r"fermi\s+(?:surface|level|liquid|energy)|bogoliubov|josephson\s+junction|spin[\-\s]orbit|"
    r"berry\s+(?:phase|curvature)|chern\s+number|landau\s+level|hall\s+conductivity|"
    r"pseudogap|mott\s+insulator|many[\-\s]body\s+localiz|kondo\s+effect|casimir\s+effect|"
    r"bose[\-\s]hubbard|fermi[\-\s]hubbard|gapped\s+phase|spontaneous\s+symmetry\s+breaking|"
    r"goldstone\s+boson|higgs\s+mechanism|chiral\s+symmetry|supersymmetry|ads/cft|"
    r"hawking\s+radiation|gravitation(?:al)?\s+wave|cosmol(?:ogical|ogy)\s+constant|"
    r"ho[rř]ava[\-\s]lifshitz|einstein[\-\s]hilbert|kerr\s+metric|schwarzschild|"
    r"atomic\s+physics|molecular\s+physics|nuclear\s+physics|particle\s+physics|"
    r"high[\-\s]energy\s+physics|plasma\s+physics|nonlinear\s+optics|spontaneous\s+parametric"
    r")\b",
    re.I,
)

RE_TIER_C_MATH_PHYS = re.compile(
    r"\b(?:"
    r"lie\s+group|lie\s+algebra|representation\s+theory|su\(2\)|su\(n\)|so\(\d|\bsp\(\d|"
    r"c\*\-?algebra|von\s+neumann\s+algebra|operator\s+algebra|banach\s+space|"
    r"functional\s+analysis|spectral\s+theorem|spectral\s+theory|hermitian\s+(?:matrix|operator)|"
    r"unitary\s+(?:matrix|operator|group|representation)|symplectic\s+(?:manifold|geometry|group|form)|"
    r"riemannian\s+manifold|differential\s+geometry|algebraic\s+topology|homological\s+algebra|"
    r"category\s+theory|hopf\s+algebra|quantum\s+group|monge[\-\s]amp[eè]re|"
    r"partial\s+differential\s+equation|navier[\-\s]stokes|boltzmann\s+equation|"
    r"spectral\s+radius|fourier\s+transform|harmonic\s+analysis|heisenberg\s+group|"
    r"maximum\s+independent\s+set|max[\-\s]cut|hamiltonian\s+(?:cycle|path|system|flow)|"
    r"laplacian\s+matrix|clifford\s+algebra|kac[\-\s]moody|virasoro|yang[\-\s]baxter|"
    r"integrable\s+system|soliton|kdv\s+equation|random\s+matrix\s+theory|wigner\s+semicircle|"
    r"sturm[\-\s]liouville|sobolev\s+space|fredholm\s+operator|compact\s+operator|"
    r"jordan\s+product|noncommutative\s+geometry|cohomology|cohomological|fiber\s+bundle"
    r")\b",
    re.I,
)

# Hard-block off-topic title/abstract signals (biomedical, clinical, agriculture, civil eng, CV/multimedia/social/finance)
RE_OFFTOPIC_TITLE = re.compile(
    r"\b(?:"
    r"patients?|clinical\s+trial|radiotherapy|chemotherapy|carcinoma|tumou?r|oncology|biopsy|"
    r"radiology|mammography|colonoscopy|pathology|histology|murine|mouse\s+(?:model|brain|leg|cells?)|"
    r"in\s+vivo|cell\s+line|cellular\s+system|biologic(?:al)?\s+effectiveness|lipid\s+(?:bilayer|membrane)|"
    r"protein\s+folding|gene\s+expression|rna[\-\s]seq|genomic|covid[\-\s]19|sars[\-\s]cov|"
    r"alzheimer|parkinson|diabetes|cardiovascular|hospital|surgical|surgery|orthopedic|dental|"
    r"pet\s+image|cone\s+beam\s+ct|ct\s+scan|mri\s+scan|ultrasound\s+imag|dosimetry|brachytherapy|"
    r"wedged\s+fields?|f[oö]rster\s+resonance|fluorescence\s+lifetime|biomedical|histone|"
    r"crop\s+yield|pesticide|fertilizer|soil\s+moisture|irrigation|livestock|agronomy|forestry|"
    r"asphalt|pavement|concrete\s+beam|reinforced\s+concrete|bridge\s+pier|wastewater|sewage|sludge|"
    r"image\s+watermarking|dwt[\-\s]svd|object\s+detection|facial\s+expression|action[\-\s]affect|"
    r"action\s+recognition|sentiment\s+analysis|pagerank|social\s+network|twitter|microblog|"
    r"recommender\s+system|click[\-\s]through|stock\s+market|portfolio\s+optimization|option\s+pricing|"
    r"cryptocurrency|blockchain|smart\s+contract|malware|intrusion\s+detection|speech\s+recognition|"
    r"machine\s+translation|named\s+entity|question\s+answering|video\s+coding|image\s+compression|"
    r"super[\-\s]resolution\s+imag|semantic\s+segmentation|pose\s+estimation|pedestrian\s+detection|"
    r"autonomous\s+driving|traffic\s+flow|wireless\s+sensor\s+network|5g\s+network|iot\s+device|"
    r"supply\s+chain|marketing|e[\-\s]commerce|consumer\s+behavior|financial\s+crisis|"
    r"criminality|criminology|law\s+enforcement"
    r")\b",
    re.I,
)

RE_OFFTOPIC_BODY = re.compile(
    r"\b(?:"
    r"patients?|clinical\s+trial|radiotherapy|chemotherapy|carcinoma|tumou?r|oncology|biopsy|"
    r"radiology|mammography|pathology|histology|murine|in\s+vivo|cell\s+line|covid[\-\s]19|sars[\-\s]cov|"
    r"alzheimer|parkinson|diabetes|hospital|surgical|surgery|dosimetry|brachytherapy|treatment\s+planning|"
    r"crop\s+yield|pesticide|soil\s+moisture|asphalt|pavement|concrete\s+beam|wastewater|sludge|"
    r"image\s+watermarking|facial\s+expression|sentiment\s+analysis|pagerank|social\s+network|"
    r"recommender\s+system|stock\s+market|cryptocurrency|blockchain|malware|intrusion\s+detection|"
    r"speech\s+recognition|machine\s+translation|named\s+entity|semantic\s+segmentation|autonomous\s+driving|"
    r"lipid\s+bilayer|lipid\s+membrane|mouse\s+(?:leg|brain|model)|linear\s+accelerator\s+supports"
    r")\b",
    re.I,
)

# Short non-research boilerplate / errata / editorial titles
RE_ERRATUM_TITLE = re.compile(
    r"^(?:#\s*)?(?:correction|corrigendum|erratum|retraction|editorial|book\s+review|obituary|in\s+memoriam|preface\s+to)\b",
    re.I,
)

# PeS2o discipline sets
PES2O_ALLOW_FIELDS = frozenset({"Physics", "Mathematics"})
PES2O_BLOCK_FIELDS = frozenset(
    {
        "Medicine",
        "Biology",
        "Agricultural and Food Sciences",
        "Agricultural And Food Sciences",
        "Environmental Science",
        "Psychology",
        "Sociology",
        "Economics",
        "Business",
        "Political Science",
        "Education",
        "Law",
        "History",
        "Art",
        "Geography",
        "Geology",
        "Linguistics",
        "Philosophy",
    }
)
PES2O_BLOCK_PDF_SRC = frozenset({"PubMedCentral", "BioRxiv", "MedRxiv"})


def _distinct_matches(rx: re.Pattern, text: str) -> set[str]:
    return {m.group(0).lower().strip() for m in rx.finditer(text)}


def check_topic_purity(
    text: str,
    source: str,
    meta: dict[str, Any],
) -> tuple[bool, str, str]:
    """Return (keep, domain_label, drop_reason)."""
    head_lines = [ln.strip() for ln in text[:1800].splitlines() if ln.strip()]
    title_block = " ".join(head_lines[:4])[:600]
    head = text[:8000]

    # 0. Drop short errata / corrigenda / retractions / editorials
    if RE_ERRATUM_TITLE.search(title_block) and len(text) < 12_000:
        return False, "", "erratum_or_editorial"

    # 1. Source-specific metadata discipline gating
    if source == "cp_pes2o_quantum_phys":
        s2_fields = set(meta.get("s2fieldsofstudy") or [])
        ext_fields = set(meta.get("extfieldsofstudy") or [])
        all_fields = s2_fields | ext_fields
        pdf_src = str(meta.get("pdf_src") or "")

        # Hard-block any bio/med/social/agri/geology/philosophy field!
        if all_fields & PES2O_BLOCK_FIELDS:
            return False, "", "pes2o_blocked_field"
        # Hard-block PubMedCentral / BioRxiv / MedRxiv unless pure Physics + strong quantum!
        if pdf_src in PES2O_BLOCK_PDF_SRC:
            if not (all_fields and all_fields.issubset(PES2O_ALLOW_FIELDS)):
                return False, "", "pes2o_blocked_pdf_src"

        # If Computer Science / Engineering / Materials / Chemistry without Physics or Mathematics,
        # require STRONG Core Quantum signals (blocks image watermarking, CV, ML, wireless, civil)!
        has_pm = bool(all_fields & PES2O_ALLOW_FIELDS)
        if not has_pm:
            qa = _distinct_matches(RE_TIER_A_QUANTUM, head)
            if len(qa) < 3:
                return False, "", "pes2o_non_physmath_weak_quantum"

    elif source == "arxiv_live_2024_2026":
        cats = meta.get("categories") or []
        if any(
            str(c).startswith(("q-bio.", "q-fin.", "econ.", "physics.med-ph", "physics.bio-ph", "physics.soc-ph", "cs.CV", "cs.CL", "cs.SI"))
            for c in cats
        ):
            return False, "", "arxiv_live_blocked_cat"

    # 2. Hard-block off-topic title hits
    title_bad = _distinct_matches(RE_OFFTOPIC_TITLE, title_block)
    if title_bad:
        return False, "", "offtopic_title"

    # 3. Evaluate positive quantum / physics / math-phys signals
    qa = _distinct_matches(RE_TIER_A_QUANTUM, head)
    pb = _distinct_matches(RE_TIER_B_PHYSICS, head)
    mc = _distinct_matches(RE_TIER_C_MATH_PHYS, head)
    body_bad = _distinct_matches(RE_OFFTOPIC_BODY, head)

    # Hard-block papers with >= 2 distinct negative-domain terms (or >= 1 if not strongly quantum/physics)
    if len(body_bad) >= 2:
        return False, "", "offtopic_negative_domain"
    if len(body_bad) == 1 and (len(qa) + len(pb)) < 4:
        return False, "", "offtopic_negative_domain_weak_phys"

    # For arxiv_live (already category-selected quant-ph/atom-ph/cond-mat/math-ph), verify minimal sanity
    if source == "arxiv_live_2024_2026":
        prim = str(meta.get("primary_category") or "")
        dom = "quantum" if (prim == "quant-ph" or len(qa) >= 2) else "quantum_physics"
        return True, dom, ""

    # For cp_arxiv and cp_pes2o: require strong multi-term distinct match!
    if len(qa) >= 2:
        return True, "quantum", ""
    if len(qa) >= 1 and len(pb) >= 1:
        return True, "quantum_physics", ""
    if len(pb) >= 2:
        return True, "physics", ""
    if len(mc) >= 3 and len(body_bad) == 0:
        # Ensure genuine mathematical/theoretical depth (equations or theorem/proof structure)
        has_math_depth = (
            head.count("$") >= 6
            or bool(re.search(r"\b(?:Theorem|Lemma|Proposition|Corollary|Proof|Definition)\b", head))
            or bool(re.search(r"\\(?:frac|sum|int|partial|nabla|mathcal|mathbb|begin\{equation)", head))
        )
        if has_math_depth:
            return True, "math_physics", ""
        return False, "", "math_weak_depth"
    if len(pb) == 1 and len(mc) >= 2 and len(body_bad) == 0:
        return True, "physics_math", ""

    return False, "", "insufficient_domain_signal"


# ===========================================================================
# 3. PAPER-SPECIFIC FORMAT CLEANING (Pitfall 2 — Target < 1% Residual Rate)
# ===========================================================================
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_ZWS = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u2212": "-",
        "\u00a0": " ",
        "\u0351": "(",
        "\u0352": ")",
        # Complete official Windows Symbol PUA (U+F020-U+F0FF) -> standard Unicode math/Greek
        "\uf020": " ", "\uf021": "!", "\uf022": "∀", "\uf023": "#", "\uf024": "∃", "\uf025": "%",
        "\uf026": "&", "\uf027": "∋", "\uf028": "(", "\uf029": ")", "\uf02a": "*", "\uf02b": "+",
        "\uf02c": ",", "\uf02d": "-", "\uf02e": ".", "\uf02f": "/", "\uf030": "0", "\uf031": "1",
        "\uf032": "2", "\uf033": "3", "\uf034": "4", "\uf035": "5", "\uf036": "6", "\uf037": "7",
        "\uf038": "8", "\uf039": "9", "\uf03a": ":", "\uf03b": ";", "\uf03c": "<", "\uf03d": "=",
        "\uf03e": ">", "\uf03f": "?", "\uf040": "≅", "\uf041": "Α", "\uf042": "Β", "\uf043": "Χ",
        "\uf044": "Δ", "\uf045": "Ε", "\uf046": "Φ", "\uf047": "Γ", "\uf048": "Η", "\uf049": "Ι",
        "\uf04a": "ϑ", "\uf04b": "Κ", "\uf04c": "Λ", "\uf04d": "Μ", "\uf04e": "Ν", "\uf04f": "Ο",
        "\uf050": "Π", "\uf051": "Θ", "\uf052": "Ρ", "\uf053": "Σ", "\uf054": "Τ", "\uf055": "Υ",
        "\uf056": "ς", "\uf057": "Ω", "\uf058": "Ξ", "\uf059": "Ψ", "\uf05a": "Ζ", "\uf05b": "[",
        "\uf05c": "∴", "\uf05d": "]", "\uf05e": "⊥", "\uf05f": "_", "\uf060": "‾", "\uf061": "α",
        "\uf062": "β", "\uf063": "χ", "\uf064": "δ", "\uf065": "ε", "\uf066": "φ", "\uf067": "γ",
        "\uf068": "η", "\uf069": "ι", "\uf06a": "ϕ", "\uf06b": "κ", "\uf06c": "λ", "\uf06d": "μ",
        "\uf06e": "ν", "\uf06f": "ο", "\uf070": "π", "\uf071": "θ", "\uf072": "ρ", "\uf073": "σ",
        "\uf074": "τ", "\uf075": "υ", "\uf076": "ϖ", "\uf077": "ω", "\uf078": "ξ", "\uf079": "ψ",
        "\uf07a": "ζ", "\uf07b": "{", "\uf07c": "|", "\uf07d": "}", "\uf07e": "~", "\uf0a0": " ",
        "\uf0a1": "ϒ", "\uf0a2": "′", "\uf0a3": "≤", "\uf0a4": "/", "\uf0a5": "∞", "\uf0a6": "ƒ",
        "\uf0a7": "♣", "\uf0a8": "♦", "\uf0a9": "♥", "\uf0aa": "♠", "\uf0ab": "↔", "\uf0ac": "←",
        "\uf0ad": "↑", "\uf0ae": "→", "\uf0af": "↓", "\uf0b0": "°", "\uf0b1": "±", "\uf0b2": "″",
        "\uf0b3": "≥", "\uf0b4": "×", "\uf0b5": "∝", "\uf0b6": "∂", "\uf0b7": "·", "\uf0b8": "÷",
        "\uf0b9": "≠", "\uf0ba": "≡", "\uf0bb": "≈", "\uf0bc": "…", "\uf0bd": "|", "\uf0be": "—",
        "\uf0bf": "↵", "\uf0c0": "ℵ", "\uf0c1": "ℑ", "\uf0c2": "ℜ", "\uf0c3": "℘", "\uf0c4": "⊗",
        "\uf0c5": "⊕", "\uf0c6": "∅", "\uf0c7": "∩", "\uf0c8": "∪", "\uf0c9": "⊃", "\uf0ca": "⊇",
        "\uf0cb": "⊄", "\uf0cc": "⊂", "\uf0cd": "⊆", "\uf0ce": "∈", "\uf0cf": "∉", "\uf0d0": "∠",
        "\uf0d1": "∇", "\uf0d2": "®", "\uf0d3": "©", "\uf0d4": "™", "\uf0d5": "∏", "\uf0d6": "√",
        "\uf0d7": "⋅", "\uf0d8": "¬", "\uf0d9": "∧", "\uf0da": "∨", "\uf0db": "⇔", "\uf0dc": "⇐",
        "\uf0dd": "⇑", "\uf0de": "⇒", "\uf0df": "⇓", "\uf0e0": "◊", "\uf0e1": "⟨", "\uf0e5": "∑",
        "\uf0e6": "(", "\uf0e7": "|", "\uf0e8": "(", "\uf0e9": "[", "\uf0ea": "|", "\uf0eb": "[",
        "\uf0ec": "{", "\uf0ed": "{", "\uf0ee": "{", "\uf0ef": "|", "\uf0f1": "⟩", "\uf0f2": "∫",
        "\uf0f3": "⌠", "\uf0f4": "⎪", "\uf0f5": "⌡", "\uf0f6": ")", "\uf0f7": "|", "\uf0f8": ")",
        "\uf0f9": "]", "\uf0fa": "|", "\uf0fb": "]", "\uf0fc": "}", "\uf0fd": "}", "\uf0fe": "}",
        # Adobe/Apple PUA vertical bracket extenders -> strip cleanly
        "\uf8eb": "", "\uf8ec": "", "\uf8ed": "", "\uf8ee": "", "\uf8ef": "", "\uf8f0": "",
        "\uf8f1": "", "\uf8f2": "", "\uf8f3": "", "\uf8f4": "", "\uf8f5": "", "\uf8f6": "",
        "\uf8f7": "", "\uf8f8": "", "\uf8f9": "", "\uf8fa": "", "\uf8fb": "", "\uf8fc": "",
        "\uf8fd": "", "\uf8fe": "",
    }
)
RE_REMAINING_PUA = re.compile(r"[\ue000-\uf8ff\ufffd]")
RE_ARXIV_MARGIN_STAMP = re.compile(
    r"\barXiv\s*:\s*(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z\-]+)?/\d{7})(?:v\d+)?\s*\[[^\]]{2,40}\](?:\s*\d{1,2}\s+[A-Z][a-z]{2,8}\s+\d{4})?",
    re.I,
)
RE_ARXIV_TEXT_ID = re.compile(
    r"\barXiv\s*:\s*(\d{4}\.\d{4,5}|(?:quant-ph|cond-mat|math-ph|hep-th|hep-ph|hep-lat|gr-qc|physics|math|cs)(?:\.[a-z\-]+)?/\d{7})(?:v\d+)?",
    re.I,
)
RE_SPACED_B64_TAG = re.compile(r"b\s*a\s*s\s*e\s*6\s*4\s*=", re.I)
RE_SPACED_B64_RUN = re.compile(r"(?:[A-Za-z0-9+/=]\s){24,}")
RE_REPEAT_SINGLE_TOK = re.compile(r"(?:\b[A-Za-z]\s+){16,}")
RE_INLINE_MDPI_FUNDING = re.compile(
    r"(?i)\b(?:Funding|Author\s+Contributions|Data\s+Availability\s+Statement|Conflicts?\s+of\s+Interest|"
    r"Institutional\s+Review\s+Board\s+Statement|Informed\s+Consent\s+Statement):\s*"
    r"(?:This\s+research\s+received\s+no\s+external\s+funding|The\s+authors?\s+declare\s+no\s+conflict[^.\n]*|"
    r"Not\s+applicable)[^.\n]*\."
)
RE_XYPIC_MATH_BLOCK = re.compile(
    r"\$\$[^$]{0,120000}?(?:\\ignorespaces\s*\\ignorespaces|\\entry@#!@|\\hbox\{\\kern\s*[\-\d\.]+pt|\\hbox\{\\raise[\-\d\.]+pt|\\offinterlineskip\\halign)[^$]{0,120000}?\$\$|"
    r"\$[^$]{0,80000}?(?:\\ignorespaces\s*\\ignorespaces|\\entry@#!@|\\hbox\{\\kern\s*[\-\d\.]+pt|\\hbox\{\\raise[\-\d\.]+pt|\\offinterlineskip\\halign)[^$]{0,80000}?\$"
)
RE_XYPIC_OR_LATEXML_MARKER = re.compile(
    r"\\ignorespaces\s*\\ignorespaces|\\entry@#!@|\\hbox\{\\kern\s*[\-\d\.]+pt|\\hbox\{\\raise[\-\d\.]+pt|"
    r"\\offinterlineskip\\halign|\\endpgfpicture|\\@add@PDF@RDFa|\\LTX@newpage|\\@@bibref|\\datalist\[entry\]"
)
RE_LATEXML_RDFA_TAIL = re.compile(r"\\@add@PDF@RDFa@triples(?:\\LTX@newpage)?[\}\s\$]*")
RE_EMPTY_PAREN_REF = re.compile(
    r"\(\s*(?:(?:see|cf\.?)\s+)?(?:Eqs?|Figs?|Figures?|Secs?|Sections?|Tables?|Tabs?|Refs?|Appendices|Appendix)\.?"
    r"(?:\s*(?:,|;|and|or)\s*(?:Eqs?|Figs?|Figures?|Secs?|Sections?|Tables?|Tabs?|Refs?)\.?)?\s*(?:and|or)?\s*\)"
)
RE_BROKEN_INLINE_REF = re.compile(
    r"\b(?:Eqs?|Figs?|Figures?|Secs?|Sections?|Tables?|Tabs?|Refs?|Appendices|Appendix)\.\s*[,;:\)]|"
    r"\b(?:Tables?|Figs?|Eqs?|Secs?)\s+(?:and|or)\s*[,;:\)\.]|"
    r"\b(?:from|in|by|of|see)\s+(?:Eqs?|Figs?|Secs?)\.\s+(?:the|a|an|is|are|was|were|we|it|this|that|which|where|as|for|to|with|and|or|also|can|may|gives?|shows?|yields?|replacing)\b"
)

# Springer/BMC inline minimal LaTeX wrapper bug in PeS2o!
RE_SPRINGER_INLINE_TEX = re.compile(
    r"\\documentclass(?:\[[^\]]*\])?\{minimal\}[\s\S]{0,1400}?\\begin\{document\}\s*([\s\S]{0,1000}?)\s*\\end\{document\}",
    re.S,
)
# Full leading document preamble
RE_LEADING_PREAMBLE = re.compile(r"\A[\s\S]{0,40000}?\\begin\{document\}\s*", re.S)
RE_ORPHAN_PREAMBLE_LINE = re.compile(
    r"(?m)^\s*\\(?:documentclass|usepackage|newcommand|renewcommand|providecommand|def\\|"
    r"DeclareMathOperator|newtheorem|setlength|addtolength|bibliographystyle|bibliography|"
    r"hypersetup|definecolor|tikzset|usetikzlibrary|pgfplotsset)\b[^\n]*$"
)
RE_TIKZ_PGF = re.compile(
    r"\\begin\{(?:tikzpicture|pgfpicture|pspicture|asy)\}[\s\S]*?\\end\{(?:tikzpicture|pgfpicture|pspicture|asy)\}",
    re.I,
)
# LaTeXML inline SVG/PGF picture blobs (e.g., $\pgfpicture \lxSVG@begingroup...$) + \lx@* + \tikzbox
RE_LXSVG_MATH_BLOCK = re.compile(
    r"\$\$[^$]{0,120000}?(?:\\lxSVG@|\\pgfpicture|\\lx@inpgf)[^$]{0,120000}?\$\$|"
    r"\$[^$]{0,80000}?(?:\\lxSVG@|\\pgfpicture|\\lx@inpgf)[^$]{0,80000}?\$"
)
RE_PGFPIC_RAW = re.compile(
    r"(?:\\leavevmode)?(?:\\hbox\s+to[\d.]+pt\{\\vbox\s+to[\d.]+pt\{)?\\pgfpicture[\s\S]{0,250000}?\\endpgfpicture(?:\}\})?"
)
RE_LX_SECTION = re.compile(r"\\lx@sectionsign\b")
RE_LX_DEGREE = re.compile(r"\\lx@text@degree\b")
RE_LX_CREF = re.compile(r"\\lx@cref\{[^{}]{0,120}\}\{[^{}]{0,120}\}|\\crefalias\{[^{}]{0,60}\}\{[^{}]{0,60}\}|\\(?:begin|end)\{acks\}")
RE_LX_MISC = re.compile(r"\\lx(?:SVG)?@[A-Za-z@]+(?:\{[^{}]{0,200}\}){0,3}")
RE_BIBREF_AT = re.compile(r"\\cite(?:\[[^\]]{0,40}\])?\{\\@@bibref[\s\S]{0,400}?\}\}")
RE_COLLAB_ORG_BLOB = re.compile(r"(?:org\d+&|^org(?:\d+|[IVXLCDM]+)[A-Z])", re.M)
RE_CP_PLACEHOLDER = re.compile(r"<(?:ref|cit|eq|fig|tab)>|§\.§")
RE_UNIV_DUMP = re.compile(r"\b(?:University|Department\s+of|Institute\s+of|Institute\s+for|Laboratory|College|CERN|Fermilab|DESY|INFN|CNRS)\b")
RE_INPUT_MACRO = re.compile(r"\\input\{[^{}]+\}")
RE_SYMBOL_FONT_MOJIBAKE = re.compile(
    r"(?:ð[^ðÞ\n]{1,30}Þ|[A-Za-z0-9]\s*¼\s*[A-Za-z0-9±\-]|ffiffi|[A-Za-z0-9]\s+þ\s+[A-Za-z0-9])"
)
RE_TEXT_NC_LICENSE = re.compile(
    r"(?i)(?:creativecommons\.org/licenses/by-nc|cc[\s\-_]*by[\s\-_]*nc\b|"
    r"attribution[\s\-]+non[\-\s]?commercial\s+licen[cs]e|"
    r"distributed\s+under[^\n]{0,80}non[\-\s]?commercial|"
    r"in\s+its\s+entirety,\s*for\s+non[\-\s]?commercial\s+purposes)"
)
RE_TEXT_SA_LICENSE = re.compile(r"(?i)creativecommons\.org/licenses/by-sa")
RE_OA_CC_BOILERPLATE = re.compile(
    r"(?im)^(?:open\s+access\s+)?this\s+(?:is\s+an\s+open[\-\s]access\s+article|article\s+is\s+(?:licensed|distributed)|work\s+is\s+licensed)\s+[^\n]*creativecommons[^\n]*$"
)
RE_TIKZBOX_RAISE = re.compile(
    r"\\tikzbox(?:\[[^\]]{0,60}\])?(?:\{(?:[^{}]|\{[^{}]{0,80}\}){0,200}\})?|"
    r"\\raisebox\{[^{}]{0,40}\}(?:\[[^\]]{0,40}\]){0,2}\{(?:[^{}]|\{[^{}]{0,120}\}){0,240}\}"
)
RE_LATEX_COMMENT_LINE = re.compile(r"(?m)^\s*%[^\n]*$")
RE_THEBIB = re.compile(r"\\begin\{thebibliography\}[\s\S]*?(?:\\end\{thebibliography\}|\Z)", re.I)

# References / Bibliography / Backmatter headings (standalone section headings AND bare PRL/APS headers like "Data Availability. —")
_BM_KW = (
    r"(?:acknowledg(?:e)?ments?(?:\s+and\s+(?:ai\s+)?(?:funding|declarations?|disclosures?))?|"
    r"funding(?:\s+(?:information|statement|sources?|acknowledg(?:e)?ments?))?|"
    r"(?:data|code|materials?)\s+(?:and\s+(?:code|data|materials?)\s+)?availability(?:\s+statement)?|"
    r"availability\s+of\s+(?:data|code|materials?)(?:\s+and\s+(?:code|data|materials?))?|"
    r"(?:project\s+timeline\s+and\s+|the\s+)?ai\s+(?:(?:use|usage)\s+)?(?:disclosure|declaration|statement|assistance)(?:\s+statement)?|"
    r"(?:the\s+)?ai\s+usage(?:\s+statement)?|"
    r"disclosure\s+(?:of|on)\s+(?:the\s+)?(?:use\s+of\s+)?(?:generative\s+)?(?:ai|artificial\s+intelligence)[^\n]{0,40}|"
    r"(?:on\s+the\s+)?use\s+of\s+(?:artificial\s+intelligence|generative\s+ai|ai(?:\s+tools?)?)\b|"
    r"generative\s+ai\b|"
    r"consent\s+(?:for|to)\s+(?:publication|participate)|"
    r"author(?:s'?)?\s+contributions?|"
    r"conflicts?\s+of\s+interest(?:\s+statement)?|competing\s+interests?(?:\s+statement)?|"
    r"ethics\s+(?:statement|approval|declarations?)|"
    r"declarations?(?:\s+of\s+(?:competing\s+)?interests?)?|"
    r"statements?\s+and\s+declarations?|"
    r"collaboration\s+institutes|the\s+(?:alice|atlas|cms|lhcb|belle|babar|star|phenix|icecube|ligo|virgo)\s+collaboration|"
    r"publisher'?s\s+note|open\s+access)"
)
RE_BACKMATTER_SECTION_HDR = re.compile(
    rf"(?im)^(?:"
    rf"#{{1,6}}\s*(?:(?:Appendix\s+[A-Z0-9]+|\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s*)?{_BM_KW}\b[^\n]*|"
    rf"\\(?:section|subsection|chapter|paragraph)\*?\{{(?:Acknowledg(?:e)?ments?|Funding|Competing\s+Interests?|Conflicts?\s+of\s+Interest|Data\s+Availability)\}}|"
    rf"(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+)?{_BM_KW}\s*[\.:]?\s*[—–\-]{{0,3}}\s*$"
    rf")"
)
# Inline PRL/Nature/APS/PeS2o backmatter paragraphs
RE_INLINE_BACKMATTER_PARA = re.compile(
    rf"(?im)^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)\.?\s+)?{_BM_KW}"
    rf"(?:\s*[\.:]?\s*[—–\-]{{1,3}}|\s*[:.]\s*|"
    rf"\s+(?:this\s+(?:work|research|study|paper)|we\s+(?:thank|acknowledge|are\s+grateful)|"
    rf"during\s+the\s+preparation|ai\s+tools?\b|"
    rf"the\s+authors?\b|the\s+data\b|[A-Z]\.\s*[A-Z]\.|[A-Z]{{2,3}}\s+(?:is|was|acknowledge)))"
    rf"[^\n]*(?:\n(?!\n|#)[^\n]*)*"
)
RE_REF_ONLY_HDR = re.compile(
    r"(?im)^(?:"
    r"#{1,6}\s*(?:(?:\d+|[IVXLCDM]+)\.?\s*)?(?:references|bibliography|works\s+cited|literature\s+cited|added\s+references)\b[^\n]*|"
    r"\\(?:section|subsection|chapter)\*?\{(?:References|Bibliography)\}|"
    r"(?:(?:\d+|[IVXLCDM]+)\.?\s+)?(?:REFERENCES|References|BIBLIOGRAPHY|Bibliography|ADDED\s+REFERENCES|Added\s+References)\s*[:.]?\s*$"
    r")"
)
RE_NEXT_MAJOR_HDR = re.compile(r"(?m)^#{1,4}\s+\S")

# Trailing bulleted/numbered reference block even if heading was missing
RE_BIB_ENTRY_LINE = re.compile(
    r"^(?:\*\s*(?:\[\d+\]|\(\d+\)|[A-Z][A-Za-z\-]+(?:\s+et\s+al\.|\s+[A-Z]\.|\s+and\s+[A-Z])).*?(?:19\d\d|20[0-2]\d)|"
    r"\[\d+\]\s+[A-Z][A-Za-z\.\-\s,]+.*?(?:19\d\d|20[0-2]\d))"
)

# LaTeXML / Common-Pile metadata & PII noise (both numeric 11institutetext: and alpha aainstitutetext:/bbinstitutetext:)
RE_CP_INSTITUTE_LINE = re.compile(
    r"(?im)^\s*(?:(?:\d{1,2}|[a-z]{2})(?:institutetext|footnotetext|thanks|affiliation)|email\s*:|e-?mail\s*:|corresponding\s+author\b)[^\n]*"
    r"(?:\n(?!\n|#)(?:[^\n]*(?:institutetext|University|Institute|Department|Laboratory|Germany|France|China|USA|Japan|Italy|Poland|Spain|Korea|India|Street|Straße|Road|Campus|Box|Center|Centre)[^\n]*))*"
)
RE_INLINE_INSTITUTE_TAG = re.compile(r"\b(?:[a-z]{2}|\d{2})(?:institutetext|footnotetext):[^\n]*")
RE_EMPTY_BULLET_LINE = re.compile(r"(?m)^\s*\*\s*[•●]?\s*$")
RE_PII_TOKEN = re.compile(r"<(?:EMAIL_ADDRESS|PHONE_NUMBER|IP_ADDRESS|URL|PERSON_NAME)>")
RE_TITLE_THANKS = re.compile(r"(?:†+thanks:|\\star\\star\$\\star\$)[^\n]*(?:\n(?!\n)[^\n]*){0,3}")
RE_ABSTRACT_HDR = re.compile(r"(?im)^#{3,6}\s*abstract\.?\s*$")

# Orphan LaTeX cite/ref/label macros (bounded linear-time, handles 1 level of nested braces like \label{eq:foo_{n}})
RE_ORPHAN_LABEL = re.compile(r"\\label\{(?:[^{}]|\{[^{}]{0,80}\}){0,160}\}")
RE_ORPHAN_CITE = re.compile(r"\s*\\(?:cite|citep|citet|citealt|citealp|citeauthor|citeyear|onlinecite|nocite)\*?(?:\[[^\]]{0,120}\]){0,2}\{(?:[^{}]|\{[^{}]{0,80}\}){0,240}\}")
RE_ORPHAN_REF = re.compile(r"\\(?:eq|page|auto|c|C)?ref\{(?:[^{}]|\{[^{}]{0,80}\}){0,160}\}")
RE_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]")
RE_APS_PREPRINT = re.compile(r"(?im)^\s*(?:Preprint:\s*APS/123-QED|Journal:\s*Journal\s+of\s+L\s*a\s*T\s*e\s*X\s+Templates[^\n]*)\s*$")
RE_TEX_PARAM_LINE = re.compile(r"(?m)^\s*\\(?:(?:left|right)hyphenmin|hyphenpenalty|widowpenalty|clubpenalty|tolerance)\s*=\s*\d+\s*$")
RE_SPLIT_DISPLAY_MATH = re.compile(r"\n+\$\$\n+([^\n]{1,1200})\n+\$\$")
RE_ORPHAN_EQ_NUM = re.compile(r"(?m)^\s*\(\s*(?:[A-Z]{1,2}\.?)?\d{1,3}(?:\.\d{1,3})*[a-z]?\s*\)\s*$")
RE_DANGLING_PUNCT = re.compile(r"\n{1,2}([.,;:)\]])(?=[ \n]|$)")
RE_DANGLING_BULLET = re.compile(r"(?m)^\s*[•●†‡]\s*\n+")
RE_SPACE_BEFORE_PUNCT = re.compile(r"(?<!\\)[ \t]+([,.;:?!\)\]])(?=\s|$|[,.;:?!\)\]])")
RE_PES2O_SPACE_PUNCT_CAP = re.compile(r"(?<!\\)[ \t]+([,.;:?!])([A-Za-z])")
RE_SPACE_BEFORE_CLOSE = re.compile(r"(?<!\\)[ \t]+([\)\]])(?=[A-Za-z0-9\s$\(\[/∕\-]|$)")
RE_SPACE_AFTER_OPEN = re.compile(r"(?<!\\)([\(\[])[ \t]+")
RE_DOUBLE_PERIOD_ANY = re.compile(r"(?<![.\d])\.\.(?![.\d])")
RE_BROKEN_REF_NL = re.compile(r"\b((?:Refs?|Eqs?|Figs?|Secs?|Tabs?|App)\.)[ \t]*\n+[ \t]*")
RE_DANGLING_REF_PUNCT = re.compile(
    r"(?:\(\s*(?:e\.g\.,?\s*|see\s+(?:also\s+)?|cf\.?\s*)?Refs?\.\s*\)|"
    r"\b(?:in|of|from|see(?:\s+also)?|by|per|as\s+in|following|cf\.?|e\.g\.,?)\s+Refs?\.\s*(?=[,;:\)\.]|\s*\())",
    re.I,
)
RE_EPRINT_TOC_LEAK = re.compile(r"(?m)^[^\n]*\\(?:compacttoc|contentskip|tableofcontents)\b[^\n]*$|\\section\*?\[[^\]]{0,120}\]\{([^{}]+)\}")
RE_HTML_COMMENT = re.compile(r"<!--[\s\S]{0,4000}?-->")

# Raw LaTeX layout/macro leakage (especially from /e-print/ TeX fallback)
RE_MAKEAT_BLOCK = re.compile(r"\\makeatletter[\s\S]{0,6000}?\\makeatother")
RE_BIBITEM_LINE = re.compile(r"(?m)^[^\n]*\\(?:bibitem|BibitemShut|printSMreferences|SM@saveitem)\b[^\n]*$")
RE_RAW_LATEX_LAYOUT = re.compile(
    r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge|"
    r"twocolumngrid|onecolumngrid|par|hfill|vfill|hline|toprule|midrule|bottomrule|"
    r"medskip|smallskip|bigskip|noindent|centering|raggedright|raggedleft|"
    r"clearpage|newpage|pagebreak|printSMreferences|makeatletter|makeatother|protect|relax)\b"
)
RE_LATEX_ENV_UNWRAP = re.compile(
    r"\\(?:begin|end)\{(?:proof|verbatim|theorem|lemma|proposition|corollary|definition|remark|example|claim|conjecture|assumption|quote|quotation|flushleft|flushright|adjustbox|subequations)\}(?:\[[^\]]*\])?"
)
RE_EMPTY_BRACE_BLOCK = re.compile(r"\{\s*\}")
RE_DOUBLE_PERIOD_REF = re.compile(r"\b(Refs?|Eqs?|Figs?|Secs?|App|Tabs?|Chs?)\.\s*\.(?=\s|$|[,\);:])")
RE_CODE_COPY_GLYPH = re.compile(r"[⬇📋]")

# Residual XML / HTML tags (strict allowlist of tag names so math `a < b` is untouched!)
RE_HTML_XML_TAG = re.compile(
    r"</?(?:div|span|p|br|hr|table|thead|tbody|tfoot|tr|td|th|img|a|section|sec|article|"
    r"header|footer|nav|aside|ul|ol|li|sup|sub|small|strong|em|b|i|u|font|center|xref|fig|"
    r"italic|bold|monospace|ext-link|inline-formula|disp-formula|tex-math|mml:[a-z]+|svg|path)\b[^>]*>",
    re.I,
)

# PDF / Pandoc hyphenated line wraps & standalone page numbers
RE_HYPHEN_WRAP = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
RE_PAGE_NUM_LINE = re.compile(r"(?m)^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\-\s*\d{1,4}\s*\-)\s*$")
RE_MULTI_SPACE = re.compile(r"[ \t]{2,}")
RE_TRAIL_WS = re.compile(r"[ \t]+$", re.M)
RE_MULTI_NL = re.compile(r"\n{3,}")

# Garbled math / OCR stubs
RE_GARBLE_MARKER = re.compile(r"(?:\ufffd{2,}|\[Math Processing Error\]|Undefined control sequence|ltx_ERROR)")


def _cut_trailing_bib_list(text: str) -> str:
    """Detect and remove unheaded trailing reference lists (e.g. '* [1] Author (2010)...') at end of paper."""
    lines = text.splitlines()
    n = len(lines)
    if n < 20:
        return text
    # Scan backwards from the end, skipping blank lines
    idx = n - 1
    bib_lines = 0
    cut_idx = n
    non_bib_run = 0
    min_cut = int(n * 0.45)
    while idx >= min_cut:
        ln = lines[idx].strip()
        if not ln:
            idx -= 1
            continue
        if len(ln) <= 1200 and RE_BIB_ENTRY_LINE.match(ln):
            bib_lines += 1
            non_bib_run = 0
            cut_idx = idx
        else:
            # Allow wrapped continuation lines (up to 2 lines) inside a reference entry
            non_bib_run += 1
            if non_bib_run > 3:
                break
        idx -= 1
    if bib_lines >= 4:
        return "\n".join(lines[:cut_idx]).rstrip()
    return text


def _strip_backmatter_sections(text: str) -> str:
    """Strip backmatter sections (Acknowledgments, Funding, Conflicts, Data/Code Availability, AI usage)
    both as standalone sections AND inline PRL/APS paragraphs, without truncating Appendices!"""
    s = text
    # 1. Remove inline PRL/Nature/APS backmatter paragraphs anywhere past char 500
    if len(s) > 600:
        head_guard = s[:500]
        tail_body = RE_INLINE_BACKMATTER_PARA.sub("", s[500:])
        s = head_guard + tail_body

    # 2. Remove standalone backmatter sections (up to next major heading or EOF)
    for _ in range(12):
        min_pos = min(500, int(len(s) * 0.05))
        m = None
        for cand in RE_BACKMATTER_SECTION_HDR.finditer(s):
            if cand.start() >= min_pos:
                m = cand
                break
        if m is None:
            break
        next_m = RE_NEXT_MAJOR_HDR.search(s, m.end())
        if next_m is not None:
            s = s[: m.start()].rstrip() + "\n\n" + s[next_m.start() :]
        else:
            s = s[: m.start()].rstrip()
            break

    for _ in range(4):
        min_pos = int(len(s) * 0.25)
        m = None
        for cand in RE_REF_ONLY_HDR.finditer(s):
            if cand.start() >= min_pos:
                m = cand
                break
        if m is None:
            break
        app_m = re.search(r"(?im)^#{1,4}\s+(?:appendix|supplemental|supplementary)\b", s[m.end() :])
        if app_m is not None:
            s = s[: m.start()].rstrip() + "\n\n" + s[m.end() + app_m.start() :]
        else:
            s = s[: m.start()].rstrip()
            break
    return s


def clean_paper_text(raw_text: str, *, chunk_long: bool = True, max_doc_chars: int = 32_000, chunk_chars: int = 22_000) -> tuple[list[str], str]:
    """Apply full paper-specific cleaning pipeline. Returns (list_of_clean_chunks, drop_reason_if_empty)."""
    if not raw_text:
        return [], "empty_raw"
    if len(raw_text) > 1_200_000:
        raw_text = raw_text[:1_200_000]

    # 1. Unicode normalization, control chars, ligatures
    s = unicodedata.normalize("NFC", raw_text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_ZWS.sub("", s)
    s = s.translate(LIGATURES)
    s = RE_CODE_COPY_GLYPH.sub("", s)

    # 2. Springer/PeS2o inline minimal LaTeX math wrapper extraction (BEFORE full preamble strip!)
    if "\\documentclass" in s and "{minimal}" in s:
        s = RE_SPRINGER_INLINE_TEX.sub(lambda m: f" {m.group(1).strip()} ", s)

    # 3. Strip full leading LaTeX preamble if present
    if "\\begin{document}" in s[:42_000]:
        s = RE_LEADING_PREAMBLE.sub("", s)
    s = s.replace("\\end{document}", "")

    # 4. Strip TikZ/PGF/LaTeXML-SVG blocks, thebibliography, \makeatletter blocks, orphan preamble/bibitem macros, comments
    s = RE_TIKZ_PGF.sub("", s)
    if "\\lxSVG@" in s or "\\pgfpicture" in s or "\\lx@" in s or "\\tikzbox" in s or "\\raisebox" in s or "\\crefalias" in s or "{acks}" in s or "\\ignorespaces" in s or "\\entry@#!@" in s or "\\hbox{\\" in s or "\\endpgfpicture" in s or "\\@add@PDF@RDFa" in s:
        s = RE_LXSVG_MATH_BLOCK.sub("", s)
        s = RE_XYPIC_MATH_BLOCK.sub("", s)
        s = RE_PGFPIC_RAW.sub("", s)
        s = s.replace("\\endpgfpicture", "")
        s = RE_LATEXML_RDFA_TAIL.sub("", s)
        s = RE_LX_SECTION.sub("§", s)
        s = RE_LX_DEGREE.sub("°", s)
        s = RE_LX_CREF.sub("", s)
        s = RE_LX_MISC.sub("", s)
        s = RE_TIKZBOX_RAISE.sub("", s)
    s = RE_ARXIV_MARGIN_STAMP.sub(" ", s)
    s = RE_INLINE_MDPI_FUNDING.sub("", s)
    s = RE_OA_CC_BOILERPLATE.sub("", s)
    if "\\@@bibref" in s:
        s = RE_BIBREF_AT.sub("", s)
    s = RE_THEBIB.sub("", s)
    s = RE_MAKEAT_BLOCK.sub("", s)
    s = RE_BIBITEM_LINE.sub("", s)
    s = RE_ORPHAN_PREAMBLE_LINE.sub("", s)
    s = RE_LATEX_COMMENT_LINE.sub("", s)
    s = RE_RAW_LATEX_LAYOUT.sub("", s)
    s = RE_LATEX_ENV_UNWRAP.sub("", s)
    s = RE_EMPTY_BRACE_BLOCK.sub("", s)

    # 5. Strip LaTeXML/Common-Pile institute/footnote/PII header clutter & TeX param lines
    s = RE_HTML_COMMENT.sub("", s)
    s = RE_TEX_PARAM_LINE.sub("", s)
    s = RE_EPRINT_TOC_LEAK.sub(lambda m: f"\n\n## {m.group(1)}\n\n" if m.group(1) else "", s)
    s = RE_CP_INSTITUTE_LINE.sub("", s)
    s = RE_INLINE_INSTITUTE_TAG.sub("", s)
    s = RE_APS_PREPRINT.sub("", s)
    s = RE_TITLE_THANKS.sub("", s)
    s = RE_PII_TOKEN.sub(" ", s)
    s = RE_ABSTRACT_HDR.sub("## Abstract", s)
    s = RE_EMPTY_BULLET_LINE.sub("", s)

    # 6. Rejoin hyphenated line wraps, normalize split display-math & dangling punctuation, drop page/eq numbers
    s = RE_HYPHEN_WRAP.sub(r"\1\2", s)
    s = RE_PAGE_NUM_LINE.sub("", s)
    s = RE_SPLIT_DISPLAY_MATH.sub(r"\n$$ \1 $$\n", s)
    s = RE_ORPHAN_EQ_NUM.sub("", s)
    s = RE_DANGLING_BULLET.sub("- ", s)
    s = RE_DANGLING_PUNCT.sub(r"\1", s)

    # 7. Strip HTML/XML residual tags and orphan \label/\cite/\ref macros; normalize punctuation & broken refs
    s = RE_HTML_XML_TAG.sub(" ", s)
    s = RE_ORPHAN_LABEL.sub("", s)
    s = RE_ORPHAN_CITE.sub("", s)
    s = RE_ORPHAN_REF.sub("", s)
    s = RE_EMPTY_BRACKETS.sub("", s)
    s = RE_BROKEN_REF_NL.sub(r"\1 ", s)
    s = RE_DANGLING_PUNCT.sub(r"\1", s)
    s = RE_PES2O_SPACE_PUNCT_CAP.sub(r"\1 \2", s)
    s = RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = RE_SPACE_BEFORE_CLOSE.sub(r"\1", s)
    s = RE_SPACE_AFTER_OPEN.sub(r"\1", s)
    s = RE_DANGLING_REF_PUNCT.sub("", s)
    s = RE_DOUBLE_PERIOD_REF.sub(r"\1.", s)
    s = RE_DOUBLE_PERIOD_ANY.sub(".", s)
    # One more pass to collapse any spacing left after phrase stripping
    s = RE_PES2O_SPACE_PUNCT_CAP.sub(r"\1 \2", s)
    s = RE_SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = RE_SPACE_BEFORE_CLOSE.sub(r"\1", s)

    # 8. Strip References / Bibliography / Acknowledgements / Funding / Data&Code Availability (preserving Appendices!)
    s = _strip_backmatter_sections(s)

    # Also strip unheaded trailing reference list blocks (`* [1] ...`)
    s = _cut_trailing_bib_list(s)

    # Strip trailing ALICE/ATLAS/CMS collaboration org-directory tail if present
    m_org = RE_COLLAB_ORG_BLOB.search(s)
    if m_org and len(RE_COLLAB_ORG_BLOB.findall(s[m_org.start() :])) >= 8:
        if m_org.start() > len(s) * 0.25:
            s = s[: m_org.start()].rstrip()
        else:
            return [], "collab_author_directory"

    # 9. Final whitespace polish
    s = RE_TRAIL_WS.sub("", s)
    s = RE_MULTI_SPACE.sub(" ", s)
    s = RE_MULTI_NL.sub("\n\n", s).strip()

    # 10. Quality & garble gates
    if len(s) < 600:
        return [], "too_short_post_clean"
    if len(RE_GARBLE_MARKER.findall(s)) >= 3 or s.count("\ufffd") >= 8:
        return [], "garbled_encoding_or_math"
    if len(RE_SYMBOL_FONT_MOJIBAKE.findall(s)) >= 2:
        return [], "symbol_font_mojibake"
    if "\\pgfpicture" in s:
        return [], "residual_pgfpicture"

    # Alpha/prose ratio check (reject pure coordinate/table dumps)
    alpha = sum(1 for c in s if c.isalpha())
    alpha_ratio = alpha / max(1, len(s))
    if alpha_ratio < 0.40:
        return [], "low_alpha_garble"

    # Line repetition gate (evaluate substantive lines >= 20 chars so math delimiters/equation numbers don't false-trigger)
    substantive_lines = [ln.strip() for ln in s.splitlines() if len(ln.strip()) >= 20]
    if len(substantive_lines) >= 15:
        dup_ratio = 1.0 - len(set(substantive_lines)) / len(substantive_lines)
        if dup_ratio > 0.30:
            return [], "high_line_repetition"

    # Non-English filter (papers corpus targets English; allow math symbols/Greek/accented names)
    # Require ASCII letters to be >= 85% of all alpha chars (drops CJK/Cyrillic/Arabic full papers)
    ascii_alpha = sum(1 for c in s if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    if alpha > 0 and (ascii_alpha / alpha) < 0.85:
        return [], "non_english_paper"

    if not chunk_long or len(s) <= max_doc_chars:
        if not chunk_long and len(s) > max_doc_chars:
            return [], "too_long_unsplit"
        return [s], ""

    # Clean paragraph-boundary chunking for ultra-long papers
    chunks: list[str] = []
    paras = s.split("\n\n")
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur_len + len(p) > chunk_chars and cur:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur and cur_len >= 600:
        chunks.append("\n\n".join(cur))
    # Drop any individual chunk that is too short, a collaboration author/institute directory, Symbol-font mojibake, or unresolved <ref>/<cit>
    chunks = [
        c for c in chunks
        if len(c) >= 600
        and len(RE_COLLAB_ORG_BLOB.findall(c)) < 6
        and not RE_SYMBOL_FONT_MOJIBAKE.search(c)
        and not RE_CP_PLACEHOLDER.search(c)
        and not RE_INPUT_MACRO.search(c)
        and not (len(RE_UNIV_DUMP.findall(c)) >= 25 and c.count("$") < 15)
        and not (len(c) > 36000 and len(RE_UNIV_DUMP.findall(c)) >= 10)
        and "\\pgfpicture" not in c
    ]
    return chunks[:8], ("" if chunks else "empty_after_chunk")


# ===========================================================================
# 4. AUTOMATED DEFECT PROBES (for Before -> After Audit Logging)
# ===========================================================================
PROBES: dict[str, tuple[re.Pattern, str]] = {
    "latex_preamble": (re.compile(r"\\(?:documentclass|usepackage|begin\{document\})"), "full"),
    "tikz_pgf": (re.compile(r"(?:\\begin\{(?:tikzpicture|pgfpicture|pspicture)\}|\\lxSVG@|\\lx@|\\pgfpicture|\\tikzbox)"), "full"),
    "thebibliography": (re.compile(r"\\begin\{thebibliography\}"), "full"),
    "bib_heading_tail": (
        re.compile(
            r"(?im)^(?:#{1,6}\s*|\d+\.?\s*)?(?:references|bibliography|acknowledg(?:e)?ments?|works\s+cited|data\s+availability)\s*$"
        ),
        "tail",
    ),
    "bib_list_tail": (re.compile(r"(?m)^(?:\*\s*)?\[\d+\]\s+[A-Z][a-z]+.*?(?:19\d\d|20[0-2]\d)"), "tail"),
    "orphan_cite_ref": (re.compile(r"\\(?:cite|citep|citet|ref|eqref|pageref|label)\{[^}]*\}"), "full"),
    "latex_comment_line": (re.compile(r"(?m)^\s*%[^\n]{4,}"), "full"),
    "html_xml_tags": (re.compile(r"</?(?:div|span|p|table|tr|td|sec|xref|fig|italic|bold)\b[^>]*>", re.I), "full"),
    "pdf_hyphen_wrap": (re.compile(r"[A-Za-z]{2,}-\n[a-z]{2,}"), "full"),
    "unicode_ligatures": (re.compile(r"[\ufb00-\ufb06]"), "full"),
    "pii_or_institute_noise": (re.compile(r"(?:<EMAIL_ADDRESS>|^\s*(?:\d{2}|[a-z]{2})(?:institutetext|footnotetext):|org\d+&)", re.M), "full"),
    "backmatter_section_any": (
        re.compile(
            rf"(?im)^(?:#{{1,6}}\s*|\d+\.?\s*)?{_BM_KW}(?:\s*[\.:]?\s*[—–\-]{{0,3}}\s*$|\s*[\.:]?\s*[—–\-]{{1,3}}|\s*[:.]\s*|\s+(?:this\s+work|we\s+thank|the\s+authors?|the\s+data|[A-Z]\.\s*[A-Z]\.))"
        ),
        "full",
    ),
    "dangling_eq_num": (RE_ORPHAN_EQ_NUM, "full"),
    "raw_latex_layout": (
        re.compile(r"\\(?:bibitem|BibitemShut|footnotesize|normalsize|scriptsize|twocolumngrid|onecolumngrid|printSMreferences|begin\{verbatim\}|end\{proof\}|par\b)"),
        "full",
    ),
    "double_period_or_glyph": (re.compile(r"(?:(?<![.\d])\.\.(?![.\d])|[⬇📋]|Journal of L a T e X|\\lefthyphenmin)"), "full"),
    "broken_ref_cite": (re.compile(r"\bRefs?\.\s*(?:[,;:\)]|\n\n)"), "full"),
    "space_before_punct_prose": (re.compile(r"[A-Za-z0-9\$\)\]] [,\.;:\)](?: |[A-Z])"), "full"),
    "offtopic_title_hint": (RE_OFFTOPIC_TITLE, "title"),
    "garbled_encoding": (RE_GARBLE_MARKER, "full"),
    "symbol_font_mojibake": (RE_SYMBOL_FONT_MOJIBAKE, "full"),
    "text_level_nc": (RE_TEXT_NC_LICENSE, "full"),
    "unresolved_ref_cit_placeholder": (RE_CP_PLACEHOLDER, "full"),
    "raw_latex_input_macro": (RE_INPUT_MACRO, "full"),
    "pua_or_ufffd": (RE_REMAINING_PUA, "full"),
    "arxiv_margin_stamp": (RE_ARXIV_MARGIN_STAMP, "full"),
    "xypic_or_latexml_internal": (RE_XYPIC_OR_LATEXML_MARKER, "full"),
    "broken_inline_ref": (RE_BROKEN_INLINE_REF, "full"),
}


def measure_probes(texts: list[str]) -> dict[str, float]:
    n = max(1, len(texts))
    counts = Counter()
    for t in texts:
        for k, (rx, region) in PROBES.items():
            if region == "tail":
                seg = t[-6000:]
            elif region == "head":
                seg = t[:4000]
            elif region == "title":
                seg = t[:500]
            else:
                seg = t
            if rx.search(seg):
                counts[k] += 1
    return {k: round(100.0 * counts[k] / n, 3) for k in PROBES}


# ===========================================================================
# 5. FAST STREAMING MINHASH LSH + ARXIV-ID + TITLE CROSS-DEDUP
# ===========================================================================
_MH_PRIME = (1 << 31) - 1
_MH_SEEDS = [(i * 2654435761 + 17) % _MH_PRIME for i in range(64)]
_MH_B = [(i * 40503 + 12345) % _MH_PRIME for i in range(64)]
_RE_TOK = re.compile(r"[a-z0-9]{2,}")
RE_ARXIV_ID_EXTRACT = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv:)?(\d{4}\.\d{4,5}|(?:quant-ph|cond-mat|math-ph|hep-th|hep-ph|hep-lat|gr-qc|physics|math|cs)/\d{7})(?:v\d+)?",
    re.I,
)


def extract_arxiv_base_id(rec: dict[str, Any]) -> str:
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    for cand in (
        rec.get("base_id"),
        rec.get("arxiv_id"),
        meta.get("arxiv_id"),
        meta.get("url"),
        meta.get("oa_url"),
        rec.get("id"),
    ):
        if not cand:
            continue
        s = str(cand)
        m = RE_ARXIV_ID_EXTRACT.search(s)
        if m:
            return m.group(1).lower()
    return ""


def normalized_title_key(text: str, meta: dict[str, Any]) -> str:
    title = str(meta.get("title") or "").strip()
    if not title:
        for ln in text[:600].splitlines():
            st = ln.strip().lstrip("#").strip()
            if len(st) >= 20:
                title = st
                break
    norm = " ".join(_RE_TOK.findall(title.lower()))
    if len(norm) < 25:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


class PaperDedupIndex:
    """Multi-level cross-dataset dedup: arXiv base ID + normalized title + exact SHA-256 + 8x8 MinHash LSH."""

    def __init__(self) -> None:
        self.arxiv_ids: set[str] = set()
        self.title_hashes: set[str] = set()
        self.exact_hashes: set[str] = set()
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def _lsh_keys(self, text: str) -> list[bytes] | None:
        toks = _RE_TOK.findall(text[:12_000].lower())
        if len(toks) < 30:
            return None
        step = max(1, (len(toks) - 5) // 250)
        sh_hashes = [
            int.from_bytes(
                hashlib.blake2b(" ".join(toks[i : i + 5]).encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            & 0x7FFFFFFF
            for i in range(0, len(toks) - 4, step)
        ]
        if len(sh_hashes) < 12:
            return None
        sig = [min(((a * h + b) % _MH_PRIME) for h in sh_hashes) for a, b in zip(_MH_SEEDS, _MH_B)]
        return [
            hashlib.blake2b(bytes(str(sig[bi * 8 : (bi + 1) * 8]), "ascii"), digest_size=8).digest()
            for bi in range(8)
        ]

    def check_and_add(self, *, arxiv_id: str, title_key: str, text: str, check_doc_level: bool = True) -> str:
        """Return empty string if unique (and register), else dup reason."""
        if check_doc_level and arxiv_id and arxiv_id in self.arxiv_ids:
            return "dup_arxiv_id"
        if check_doc_level and title_key and title_key in self.title_hashes:
            return "dup_title"
        eh = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if eh in self.exact_hashes:
            return "dup_exact_sha256"
        bkeys = self._lsh_keys(text)
        if bkeys is not None:
            hits = sum(1 for bi, k in enumerate(bkeys) if k in self.bands[bi])
            if hits >= 2:
                return "dup_minhash_lsh"
        # Register
        if check_doc_level and arxiv_id:
            self.arxiv_ids.add(arxiv_id)
        if check_doc_level and title_key:
            self.title_hashes.add(title_key)
        self.exact_hashes.add(eh)
        if bkeys is not None:
            for bi, k in enumerate(bkeys):
                self.bands[bi].add(k)
        return ""

    def check_and_add_precomputed(
        self,
        *,
        arxiv_id: str,
        title_key: str,
        exact_hash: str,
        bkeys: list[bytes] | None,
        check_doc_level: bool = True,
    ) -> str:
        """Fast O(1) dedup check & register using worker-precomputed exact hash and LSH band keys."""
        if check_doc_level and arxiv_id and arxiv_id in self.arxiv_ids:
            return "dup_arxiv_id"
        if check_doc_level and title_key and title_key in self.title_hashes:
            return "dup_title"
        if exact_hash in self.exact_hashes:
            return "dup_exact_sha256"
        if bkeys is not None:
            hits = sum(1 for bi, k in enumerate(bkeys) if k in self.bands[bi])
            if hits >= 2:
                return "dup_minhash_lsh"
        if check_doc_level and arxiv_id:
            self.arxiv_ids.add(arxiv_id)
        if check_doc_level and title_key:
            self.title_hashes.add(title_key)
        self.exact_hashes.add(exact_hash)
        if bkeys is not None:
            for bi, k in enumerate(bkeys):
                self.bands[bi].add(k)
        return ""

    def register_eval_doc(self, arxiv_id: str, title_key: str, text: str) -> None:
        if arxiv_id:
            self.arxiv_ids.add(arxiv_id)
        if title_key:
            self.title_hashes.add(title_key)
        self.exact_hashes.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
        bkeys = self._lsh_keys(text)
        if bkeys is not None:
            for bi, k in enumerate(bkeys):
                self.bands[bi].add(k)


# ===========================================================================
# 6. PARALLEL PER-SHARD PARQUET COLLECTION (ZERO RACE CONDITIONS!)
# ===========================================================================
def _curl_download(url: str, dest: Path, mirror: str = "https://hf-mirror.com") -> bool:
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
                capture_output=True,
                text=True,
            )
            if r.returncode == 0 and dest.exists() and dest.stat().st_size > 100_000:
                return True
            time.sleep(2 * (attempt + 1))
    return False


def _collect_one_shard(
    name: str,
    shard_idx: int,
    url: str,
    shard_out: Path,
    tmp_dir: Path,
    reuse_dir: Path | None = None,
) -> dict[str, Any]:
    if shard_out.exists() and shard_out.stat().st_size > 10_000:
        # Verify integrity before skipping
        n_ok = 0
        try:
            with open(shard_out, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if ln.strip():
                        n_ok += 1
            if n_ok > 0:
                print(f"  [COLLECT-SKIP] {shard_out.name} valid ({n_ok} rows)", flush=True)
                return {"shard": shard_idx, "kept": n_ok, "cached": True}
        except Exception:
            shard_out.unlink(missing_ok=True)

    t0 = time.time()
    pq_path = tmp_dir / f"{name}_{shard_idx:04d}.parquet"
    reused = False
    if reuse_dir and shard_idx == 0:
        cand = reuse_dir / ("arxiv_0000.parquet" if "arxiv" in name else "pes2o_0000.parquet")
        if cand.exists() and cand.stat().st_size > 100_000_000:
            pq_path = cand
            reused = True

    if not reused:
        if not _curl_download(url, pq_path):
            raise RuntimeError(f"Failed downloading {name} shard {shard_idx}: {url}")

    scanned = 0
    kept = 0
    dropped_nc = 0
    part_out = shard_out.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=4)

    try:
        pf = pq.ParquetFile(pq_path)
        with open(part_out, "wb") as fout, cctx.stream_writer(fout) as comp:
            w = io.TextIOWrapper(comp, encoding="utf-8")
            for batch in pf.iter_batches(batch_size=2048):
                cols = batch.to_pydict()
                n_rows = len(cols["text"]) if "text" in cols else 0
                for i in range(n_rows):
                    scanned += 1
                    txt = str(cols["text"][i] or "")
                    if len(txt) < 400:
                        continue
                    raw_meta = cols["metadata"][i] if "metadata" in cols else {}
                    if isinstance(raw_meta, str):
                        try:
                            raw_meta = json.loads(raw_meta)
                        except Exception:
                            raw_meta = {}
                    if not isinstance(raw_meta, dict):
                        raw_meta = {}

                    doc_id = str(cols["id"][i] if "id" in cols else scanned)
                    created = str(cols["created"][i] if "created" in cols else "")

                    if name == "cp_arxiv_quantum_phys":
                        lic_raw = str(raw_meta.get("license") or "")
                        tier, lic_norm = classify_license(lic_raw, default_tier="tier2_research_sa")
                        if tier == "restricted_nc":
                            dropped_nc += 1
                            continue
                        # Generous recall pre-filter (full precision gate runs in `clean`!)
                        head = txt[:6000]
                        if not (
                            RE_TIER_A_QUANTUM.search(head)
                            or RE_TIER_B_PHYSICS.search(head)
                            or len(_distinct_matches(RE_TIER_C_MATH_PHYS, head)) >= 2
                        ):
                            continue
                        meta_out = {
                            "arxiv_id": doc_id,
                            "created": created,
                            "authors": str(raw_meta.get("authors") or "")[:300],
                            "url": str(raw_meta.get("url") or f"https://arxiv.org/abs/{doc_id}"),
                            "provenance": str(raw_meta.get("provenance") or ""),
                        }
                    else:  # cp_pes2o_quantum_phys
                        lic_raw = str(raw_meta.get("oa_license") or raw_meta.get("license") or "")
                        tier, lic_norm = classify_license(lic_raw, default_tier="tier2_research_sa")
                        if tier == "restricted_nc":
                            dropped_nc += 1
                            continue
                        s2f = list(raw_meta.get("s2fieldsofstudy") or [])
                        extf = list(raw_meta.get("extfieldsofstudy") or [])
                        allf = set(s2f) | set(extf)
                        # Require at least Physics, Mathematics, or Computer Science in recall pre-filter
                        if not (allf & {"Physics", "Mathematics", "Computer Science"}):
                            continue
                        head = txt[:6000]
                        if not (
                            RE_TIER_A_QUANTUM.search(head)
                            or RE_TIER_B_PHYSICS.search(head)
                            or len(_distinct_matches(RE_TIER_C_MATH_PHYS, head)) >= 2
                        ):
                            continue
                        meta_out = {
                            "s2fieldsofstudy": s2f,
                            "extfieldsofstudy": extf,
                            "oa_status": str(raw_meta.get("oa_status") or ""),
                            "oa_url": str(raw_meta.get("oa_url") or ""),
                            "pdf_src": str(raw_meta.get("pdf_src") or ""),
                            "year": raw_meta.get("year"),
                            "sha1": str(raw_meta.get("sha1") or ""),
                            "provenance": str(raw_meta.get("provenance") or ""),
                        }

                    rec = {
                        "id": f"{name}:{doc_id}",
                        "source": name,
                        "pillar": "pillar2_quantum_physics",
                        "license_tier": tier,
                        "license_raw": lic_norm,
                        "meta": meta_out,
                        "text": txt,
                    }
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
            w.flush()
        part_out.replace(shard_out)
    finally:
        if not reused:
            pq_path.unlink(missing_ok=True)

    dt = round(time.time() - t0, 1)
    print(f"  [COLLECT] {name} shard {shard_idx:04d}: kept={kept:>5}/{scanned:<6} nc={dropped_nc} ({dt}s)", flush=True)
    return {"shard": shard_idx, "scanned": scanned, "kept": kept, "dropped_nc": dropped_nc, "elapsed_s": dt}


def cmd_collect(args: argparse.Namespace) -> None:
    wdir = Path(args.work_dir)
    urls_map = json.loads((wdir / "hf_parquet_urls.json").read_text(encoding="utf-8"))
    out_base = wdir / "papers_v3_work" / "raw_shards"
    tmp_dir = wdir / "papers_v3_work" / "tmp_pq"
    reuse_dir = wdir / "tmp_papers_inspect"
    out_base.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    targets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    key_map = {
        "cp_arxiv_quantum_phys": "common-pile/arxiv_papers_filtered__default",
        "cp_pes2o_quantum_phys": "common-pile/peS2o_filtered__default",
    }

    tasks = []
    for ds in targets:
        mkey = key_map[ds]
        files = urls_map[mkey]
        for idx, finfo in enumerate(files):
            tasks.append((ds, idx, finfo["url"], out_base / f"{ds}_{idx:04d}.jsonl.zst"))

    print(f"[COLLECT-START] {len(tasks)} parquet shards across {targets} with {args.workers} workers ...", flush=True)
    results = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(_collect_one_shard, ds, idx, url, sout, tmp_dir, reuse_dir): (ds, idx)
            for ds, idx, url, sout in tasks
        }
        for fut in as_completed(futs):
            ds, idx = futs[fut]
            res = fut.result()
            results[ds].append(res)

    summary = {ds: sorted(v, key=lambda x: x["shard"]) for ds, v in results.items()}
    (wdir / "papers_v3_work" / "collect_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[COLLECT-DONE]", {ds: sum(x["kept"] for x in v) for ds, v in summary.items()}, flush=True)


# ===========================================================================
# 7. FREEZE EXACT 200-PAPER HELD-OUT BPB EVAL SET
# ===========================================================================
def cmd_freeze_heldout(args: argparse.Namespace) -> None:
    wdir = Path(args.work_dir)
    in_zst = Path(args.in_zst) if getattr(args, "in_zst", "") else (wdir / "eval_staging" / "raw_heldout_arxiv_2024_2026_bpb.jsonl.zst")
    out_zst = wdir / "final_v3" / "eval_isolated_v3" / "heldout_arxiv_2024_2026_bpb.jsonl.zst"
    audit_p = wdir / "final_v3" / "audit_logs" / "heldout_arxiv_2024_2026_bpb_audit.json"
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    audit_p.parent.mkdir(parents=True, exist_ok=True)

    locked_ids: set[str] | None = None
    if args.lock_ids_from:
        lp = Path(args.lock_ids_from)
        locked_ids = set()
        with open(lp, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if line.strip():
                    hrec = json.loads(line)
                    bid = str((hrec.get("meta") or {}).get("base_id") or "")
                    if bid:
                        locked_ids.add(bid)
        print(f"[HELDOUT-LOCK] Locked exact {len(locked_ids)} base_ids from {lp}", flush=True)

    decontam_p = Path(args.decontam_index)
    # When re-cleaning locked IDs that were ALREADY verified & indexed into decontam_index_v3.json, skip self-match!
    decontam = None if (locked_ids is not None or not decontam_p.exists()) else DecontaminatorV3.load(decontam_p)

    raw_docs: list[dict[str, Any]] = []
    with open(in_zst, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
        for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
            if line.strip():
                raw_docs.append(json.loads(line))

    raw_probes = measure_probes([d.get("text", "") for d in raw_docs])
    dedup = PaperDedupIndex()
    drops = Counter()
    kept: list[dict[str, Any]] = []
    target_n = args.count

    for rec in raw_docs:
        if len(kept) >= target_n:
            break
        if locked_ids is not None and str(rec.get("base_id") or "") not in locked_ids:
            continue
        lic_tier, lic_raw = classify_license(str(rec.get("license_raw") or rec.get("license") or "arxiv-nonexclusive"))
        if lic_tier == "restricted_nc":
            drops["restricted_nc"] += 1
            continue
        meta = {
            "arxiv_id": rec.get("arxiv_id", ""),
            "base_id": rec.get("base_id", ""),
            "primary_category": rec.get("primary_category", "quant-ph"),
            "categories": rec.get("categories", ["quant-ph"]),
            "published": rec.get("published", ""),
            "title": rec.get("title", ""),
            "fetch_method": rec.get("fetch_method", ""),
        }
        ok_top, dom, top_reason = check_topic_purity(rec.get("text", ""), "arxiv_live_2024_2026", meta)
        if not ok_top:
            drops[f"topic:{top_reason}"] += 1
            continue
        chunks, cl_reason = clean_paper_text(rec.get("text", ""), chunk_long=False, max_doc_chars=400_000)
        if not chunks:
            drops[f"clean:{cl_reason}"] += 1
            continue
        clean_txt = chunks[0]
        if len(clean_txt) < 3000:
            drops["heldout_too_short_lt3000"] += 1
            continue
        aid = extract_arxiv_base_id({"base_id": meta["base_id"], "meta": meta})
        tkey = normalized_title_key(clean_txt, meta)
        dup_r = dedup.check_and_add(arxiv_id=aid, title_key=tkey, text=clean_txt)
        if dup_r:
            drops[dup_r] += 1
            continue
        # Ensure heldout BPB does not collide with existing 44 eval benchmarks either
        if decontam is not None:
            bad, d_reason = decontam.check_doc(clean_txt, is_code=False, is_qasm=False)
            if bad:
                drops[f"existing_eval_overlap:{d_reason}"] += 1
                continue

        out_rec = {
            "id": f"heldout_arxiv_2024_2026_bpb:{aid or rec.get('id')}",
            "source": "heldout_arxiv_2024_2026_bpb",
            "stage": "eval_bpb_heldout",
            "split_role": "eval_bpb_heldout",
            "pillar": "eval_isolated_bpb",
            "license_tier": "tier2_research_sa",
            "license_raw": lic_raw,
            "domain": dom or "quantum",
            "subtopic": dom or "quantum",
            "language": "en",
            "text": clean_txt,
            "meta": meta,
        }
        kept.append(out_rec)

    if len(kept) != target_n:
        print(f"[HELDOUT-WARN] Collected {len(kept)} clean docs (target={target_n}); drops={dict(drops)}", flush=True)

    # Write atomically
    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    tot_bytes = 0
    with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for r in kept:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
            tot_bytes += len(r["text"].encode("utf-8", errors="ignore"))
        w.flush()
    tmp_zst.replace(out_zst)

    clean_probes = measure_probes([d["text"] for d in kept])
    methods = Counter(d["meta"].get("fetch_method") for d in kept)
    years = Counter(str(d["meta"].get("published", ""))[:4] for d in kept)

    audit_entry = {
        "round": args.round,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_candidates": len(raw_docs),
        "kept_docs": len(kept),
        "target_docs": target_n,
        "utf8_mb": round(tot_bytes / 1e6, 2),
        "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
        "drop_reasons": dict(drops),
        "fetch_methods": dict(methods),
        "published_years": dict(years),
        "probes_before_pct": raw_probes,
        "probes_after_pct": clean_probes,
        "output_path": str(out_zst),
        "notes": args.notes or "",
    }
    _append_audit_log(audit_p, "heldout_arxiv_2024_2026_bpb", audit_entry)
    print(
        f"[HELDOUT-FROZEN] docs={len(kept)}/{target_n} utf8={audit_entry['utf8_mb']}MB "
        f"methods={dict(methods)} years={dict(years)} drops={dict(drops)}",
        flush=True,
    )
    print(f"  probes_after_pct={clean_probes}", flush=True)


# ===========================================================================
# 8. ITERATIVE CLEANING PIPELINE FOR ALL 3 CPT PAPER DATASETS
# ===========================================================================
def _append_audit_log(audit_path: Path, dataset: str, round_entry: dict[str, Any]) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_path.exists():
        doc = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        doc = {"dataset": dataset, "rounds": []}
    # Replace existing entry for same round number if re-run, else append
    rounds = [r for r in doc.get("rounds", []) if r.get("round") != round_entry["round"]]
    rounds.append(round_entry)
    rounds.sort(key=lambda r: r.get("round", 0))
    doc["rounds"] = rounds
    doc["latest"] = round_entry
    audit_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _iter_source_records(wdir: Path, dataset: str):
    if dataset in ("cp_arxiv_quantum_phys", "cp_pes2o_quantum_phys"):
        shard_dir = wdir / "papers_v3_work" / "raw_shards"
        shards = sorted(shard_dir.glob(f"{dataset}_*.jsonl.zst"))
        if not shards:
            raise FileNotFoundError(f"No collected raw shards found for {dataset} in {shard_dir}")
        for sp in shards:
            with open(sp, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
                for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if line.strip():
                        yield json.loads(line)
    elif dataset == "arxiv_live_2024_2026":
        p = wdir / "raw" / "raw_arxiv_live_2024_2026.jsonl.zst"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        with open(p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if line.strip():
                    yield json.loads(line)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


_WORKER_DECONTAM: DecontaminatorV3 | None = None
_WORKER_LSH = PaperDedupIndex()


def _worker_process_paper(task: tuple[str, dict[str, Any], str, str]) -> dict[str, Any]:
    """Run topic gate, paper cleaning, decontam check, and MinHash band precomputation in a forked worker."""
    ds, rec, lic_tier, lic_raw = task
    raw_txt = str(rec.get("text") or "")
    raw_bytes = len(raw_txt.encode("utf-8", errors="ignore"))
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    if ds == "arxiv_live_2024_2026" and not meta:
        meta = {
            "arxiv_id": rec.get("arxiv_id", ""),
            "base_id": rec.get("base_id", ""),
            "primary_category": rec.get("primary_category", ""),
            "categories": rec.get("categories", []),
            "published": rec.get("published", ""),
            "title": rec.get("title", ""),
            "fetch_method": rec.get("fetch_method", ""),
        }

    raw_sample = raw_txt if len(raw_txt) <= 16000 else (raw_txt[:8000] + "\n" + raw_txt[-8000:])
    ok_top, dom, top_reason = check_topic_purity(raw_txt, ds, meta)
    if not ok_top:
        return {"ok": False, "drop": f"topic:{top_reason}", "raw_bytes": raw_bytes, "raw_sample": raw_sample}

    chunks, cl_reason = clean_paper_text(raw_txt, chunk_long=True)
    if not chunks:
        return {"ok": False, "drop": f"clean:{cl_reason}", "raw_bytes": raw_bytes, "raw_sample": raw_sample}

    aid = extract_arxiv_base_id(rec)
    tkey = normalized_title_key(chunks[0], meta)
    dec = _WORKER_DECONTAM

    kept_chunks = []
    decontam_drops: list[str] = []
    for ci, chunk in enumerate(chunks):
        if dec is not None:
            bad, d_reason = dec.check_doc(chunk, is_code=False, is_qasm=False)
            if bad:
                decontam_drops.append(f"decontam:{d_reason}")
                continue
        eh = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        bkeys = _WORKER_LSH._lsh_keys(chunk)
        kept_chunks.append((ci, chunk, eh, bkeys))

    return {
        "ok": True,
        "raw_bytes": raw_bytes,
        "raw_sample": raw_sample,
        "id": str(rec.get("id") or ""),
        "lic_tier": lic_tier,
        "lic_raw": lic_raw,
        "dom": dom,
        "meta": meta,
        "aid": aid,
        "tkey": tkey,
        "n_orig_chunks": len(chunks),
        "chunks": kept_chunks,
        "decontam_drops": decontam_drops,
    }


def cmd_clean(args: argparse.Namespace) -> None:
    global _WORKER_DECONTAM
    wdir = Path(args.work_dir)
    final_cpt = wdir / "final_v3" / "cpt"
    t1_dir = final_cpt / "tier1_permissive"
    t2_dir = final_cpt / "tier2_research_sa"
    audit_dir = wdir / "final_v3" / "audit_logs"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t2_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load DecontaminatorV3 AND register all 200 frozen heldout BPB papers BEFORE forking workers!
    decontam_p = Path(args.decontam_index)
    print(f"[CLEAN] Loading decontam index from {decontam_p} ...", flush=True)
    decontam = DecontaminatorV3.load(decontam_p)
    dedup = PaperDedupIndex()

    heldout_p = wdir / "final_v3" / "eval_isolated_v3" / "heldout_arxiv_2024_2026_bpb.jsonl.zst"
    heldout_count = 0
    if heldout_p.exists():
        with open(heldout_p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                hrec = json.loads(line)
                htxt = hrec.get("text", "")
                hmeta = hrec.get("meta") or {}
                haid = extract_arxiv_base_id(hrec)
                htkey = normalized_title_key(htxt, hmeta)
                dedup.register_eval_doc(haid, htkey, htxt)
                decontam.add_eval_item("heldout_arxiv_2024_2026_bpb", [htxt], shingle_stride=2)
                heldout_count += 1
        print(f"[CLEAN] Registered {heldout_count} frozen heldout BPB papers into dedup + decontam firewall!", flush=True)
    else:
        print("[CLEAN-WARN] heldout_arxiv_2024_2026_bpb.jsonl.zst not found yet!", flush=True)

    _WORKER_DECONTAM = decontam
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]

    writers_t1: dict[str, tuple[Path, Path, Any, Any, Any]] = {}
    writers_t2: dict[str, tuple[Path, Path, Any, Any, Any]] = {}
    stats: dict[str, dict[str, Any]] = {}
    raw_probe_samples: dict[str, list[str]] = {}
    clean_probe_samples: dict[str, list[str]] = {}

    for ds in datasets:
        stats[ds] = {
            "raw_docs": 0,
            "raw_utf8_bytes": 0,
            "kept_docs_t1": 0,
            "kept_docs_t2": 0,
            "kept_utf8_bytes_t1": 0,
            "kept_utf8_bytes_t2": 0,
            "dropped": Counter(),
            "domains": Counter(),
            "licenses_raw": Counter(),
            "t0": time.time(),
        }
        raw_probe_samples[ds] = []
        clean_probe_samples[ds] = []

        if ds != "arxiv_live_2024_2026":
            p1 = t1_dir / f"{ds}.jsonl.zst"
            tmp1 = p1.with_suffix(".zst.part")
            f1 = open(tmp1, "wb")
            c1 = zstd.ZstdCompressor(level=5).stream_writer(f1)
            w1 = io.TextIOWrapper(c1, encoding="utf-8")
            writers_t1[ds] = (p1, tmp1, f1, c1, w1)

        p2 = t2_dir / f"{ds}.jsonl.zst"
        tmp2 = p2.with_suffix(".zst.part")
        f2 = open(tmp2, "wb")
        c2 = zstd.ZstdCompressor(level=5).stream_writer(f2)
        w2 = io.TextIOWrapper(c2, encoding="utf-8")
        writers_t2[ds] = (p2, tmp2, f2, c2, w2)

    rng = random.Random(2026)

    def _add_reservoir(buf: list[str], txt: str, seen_n: int, cap: int = 800) -> None:
        if len(buf) < cap:
            buf.append(txt)
        else:
            j = rng.randrange(seen_n)
            if j < cap:
                buf[j] = txt

    def _task_gen(ds: str, target_tier: str, st: dict[str, Any]):
        for rec in _iter_source_records(wdir, ds):
            lic_tier, lic_raw = classify_license(
                str(rec.get("license_raw") or rec.get("license") or ""),
                default_tier="tier2_research_sa",
            )
            if lic_tier == "restricted_nc":
                if target_tier == "tier1_permissive" or ds == "arxiv_live_2024_2026":
                    st["raw_docs"] += 1
                    st["dropped"]["restricted_nc"] += 1
                continue
            if lic_tier != target_tier:
                continue
            yield (ds, rec, lic_tier, lic_raw)

    n_workers = max(1, int(args.workers))
    ctx = mp.get_context("fork") if hasattr(mp, "get_context") and sys.platform != "win32" else None
    pool = ctx.Pool(processes=n_workers) if (n_workers > 1 and ctx is not None) else None

    try:
        for target_tier in ("tier1_permissive", "tier2_research_sa"):
            for ds in datasets:
                if target_tier == "tier1_permissive" and ds == "arxiv_live_2024_2026":
                    continue
                st = stats[ds]
                seen_clean_ds = 0
                gen = _task_gen(ds, target_tier, st)
                results_iter = pool.imap(_worker_process_paper, gen, chunksize=24) if pool else map(_worker_process_paper, gen)

                for res in results_iter:
                    st["raw_docs"] += 1
                    st["raw_utf8_bytes"] += res["raw_bytes"]
                    _add_reservoir(raw_probe_samples[ds], res["raw_sample"], st["raw_docs"])

                    if st["raw_docs"] % 2500 == 0:
                        print(
                            f"  [PROG-{target_tier[:5]}] {ds:<24} raw={st['raw_docs']:>6} "
                            f"T1={st['kept_docs_t1']:>6} T2={st['kept_docs_t2']:>5} "
                            f"dt={time.time()-st['t0']:.0f}s",
                            flush=True,
                        )

                    if not res["ok"]:
                        st["dropped"][res["drop"]] += 1
                        continue

                    for dd in res["decontam_drops"]:
                        st["dropped"][dd] += 1

                    aid = res["aid"]
                    tkey = res["tkey"]
                    lic_tier = res["lic_tier"]
                    lic_raw = res["lic_raw"]
                    dom = res["dom"]
                    meta = res["meta"]
                    n_orig = res["n_orig_chunks"]
                    base_rec_id = res["id"] or f"{ds}:{st['raw_docs']}"

                    for ci, chunk, eh, bkeys in res["chunks"]:
                        dup_r = dedup.check_and_add_precomputed(
                            arxiv_id=aid,
                            title_key=tkey,
                            exact_hash=eh,
                            bkeys=bkeys,
                            check_doc_level=(ci == 0),
                        )
                        if dup_r:
                            st["dropped"][dup_r] += 1
                            if ci == 0 and dup_r in ("dup_arxiv_id", "dup_title"):
                                break
                            continue

                        rec_id = f"{base_rec_id}#chunk{ci + 1}" if n_orig > 1 else base_rec_id
                        out_rec = {
                            "id": rec_id,
                            "source": ds,
                            "stage": "cpt",
                            "pillar": "pillar2_quantum_physics",
                            "license_tier": lic_tier,
                            "license_raw": lic_raw,
                            "domain": dom,
                            "subtopic": dom,
                            "language": "en",
                            "text": chunk,
                            "meta": dict(meta, arxiv_base_id=aid) if aid else meta,
                        }
                        line_out = json.dumps(out_rec, ensure_ascii=False) + "\n"
                        nbytes = len(chunk.encode("utf-8", errors="ignore"))
                        if lic_tier == "tier1_permissive":
                            writers_t1[ds][4].write(line_out)
                            st["kept_docs_t1"] += 1
                            st["kept_utf8_bytes_t1"] += nbytes
                        else:
                            writers_t2[ds][4].write(line_out)
                            st["kept_docs_t2"] += 1
                            st["kept_utf8_bytes_t2"] += nbytes
                        st["domains"][dom] += 1
                        st["licenses_raw"][lic_raw] += 1
                        seen_clean_ds += 1
                        _add_reservoir(clean_probe_samples[ds], chunk, seen_clean_ds)

                print(
                    f"[CLEAN-{target_tier:<17}] {ds:<24} raw={st['raw_docs']:>6} "
                    f"T1={st['kept_docs_t1']:>6} T2={st['kept_docs_t2']:>5} "
                    f"drops={dict(st['dropped'].most_common(6))}",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        for wdict in (writers_t1, writers_t2):
            for ds, (dst, tmp, fobj, cobj, wobj) in wdict.items():
                wobj.flush()
                cobj.close()
                fobj.close()
                tmp.replace(dst)

    # Remove empty tier files if any & emit structured audit JSON per dataset
    for ds in datasets:
        st = stats[ds]
        t1_p = t1_dir / f"{ds}.jsonl.zst"
        t2_p = t2_dir / f"{ds}.jsonl.zst"
        if st["kept_docs_t1"] == 0 and t1_p.exists():
            t1_p.unlink()
        if st["kept_docs_t2"] == 0 and t2_p.exists():
            t2_p.unlink()

        probes_before = measure_probes(raw_probe_samples[ds])
        probes_after = measure_probes(clean_probe_samples[ds])
        tot_kept = st["kept_docs_t1"] + st["kept_docs_t2"]
        entry = {
            "round": args.round,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "raw_docs": st["raw_docs"],
            "raw_utf8_mb": round(st["raw_utf8_bytes"] / 1e6, 2),
            "kept_docs_total": tot_kept,
            "kept_docs_tier1": st["kept_docs_t1"],
            "kept_docs_tier2": st["kept_docs_t2"],
            "kept_utf8_mb_tier1": round(st["kept_utf8_bytes_t1"] / 1e6, 2),
            "kept_utf8_mb_tier2": round(st["kept_utf8_bytes_t2"] / 1e6, 2),
            "kept_utf8_mb_total": round((st["kept_utf8_bytes_t1"] + st["kept_utf8_bytes_t2"]) / 1e6, 2),
            "drop_reasons": dict(st["dropped"]),
            "domains": dict(st["domains"]),
            "licenses_raw": dict(st["licenses_raw"]),
            "heldout_eval_indexed": heldout_count,
            "probes_before_pct": probes_before,
            "probes_after_pct": probes_after,
            "outputs": {
                "tier1_permissive": str(t1_p) if t1_p.exists() else None,
                "tier2_research_sa": str(t2_p) if t2_p.exists() else None,
            },
            "elapsed_s": round(time.time() - st["t0"], 1),
            "notes": args.notes or "",
        }
        _append_audit_log(audit_dir / f"{ds}_audit.json", ds, entry)
        print(f"\n=== AUDIT SUMMARY [{ds}] Round {args.round} ===", flush=True)
        print(f"  raw={entry['raw_docs']} ({entry['raw_utf8_mb']} MB) -> kept={tot_kept} (T1={st['kept_docs_t1']}, T2={st['kept_docs_t2']}, {entry['kept_utf8_mb_total']} MB)", flush=True)
        print(f"  drops={entry['drop_reasons']}", flush=True)
        print(f"  probes_before={probes_before}", flush=True)
        print(f"  probes_after ={probes_after}", flush=True)


# ===========================================================================
# 8B. WATCHDOG-PROOF PER-SHARD CLEANER + FAST TIER-1-FIRST MERGE & CROSS-DEDUP
# ===========================================================================
def _get_dataset_input_files(wdir: Path, dataset: str) -> list[Path]:
    if dataset == "cp_arxiv_quantum_phys":
        mini = sorted((wdir / "papers_v3_work" / "raw_mini_shards").glob(f"{dataset}_*.jsonl.zst"))
        if mini:
            return mini
        return sorted((wdir / "papers_v3_work" / "raw_shards").glob(f"{dataset}_*.jsonl.zst"))
    if dataset == "cp_pes2o_quantum_phys":
        return sorted((wdir / "papers_v3_work" / "raw_shards").glob(f"{dataset}_*.jsonl.zst"))
    if dataset == "arxiv_live_2024_2026":
        v5 = wdir / "raw" / "raw_arxiv_live_2024_2026_v5.jsonl.zst"
        return [v5] if v5.exists() else [wdir / "raw" / "raw_arxiv_live_2024_2026.jsonl.zst"]
    raise ValueError(f"Unknown dataset: {dataset}")


def cmd_clean_shard(args: argparse.Namespace) -> None:
    """Clean a single raw shard file (topic gate + format clean + 50-source decontam + LSH keys) atomically."""
    wdir = Path(args.work_dir)
    in_p = Path(args.in_zst)
    ds = args.dataset
    stage_dir = wdir / "papers_v3_work" / f"staged_r{args.round}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_zst = stage_dir / f"{in_p.stem}.jsonl.zst"
    stats_p = stage_dir / f"{in_p.stem}.stats.json"

    if not args.force and out_zst.exists() and stats_p.exists() and out_zst.stat().st_size > 1000:
        print(f"[SHARD-SKIP] {out_zst.name} already staged", flush=True)
        return

    t0 = time.time()
    decontam = DecontaminatorV3.load(Path(args.decontam_index))
    heldout_p = wdir / "final_v3" / "eval_isolated_v3" / "heldout_arxiv_2024_2026_bpb.jsonl.zst"
    if heldout_p.exists():
        with open(heldout_p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if ln.strip():
                    hrec = json.loads(ln)
                    decontam.add_eval_item("heldout_arxiv_2024_2026_bpb", [hrec.get("text", "")], shingle_stride=2)

    lsh = PaperDedupIndex()
    drops = Counter()
    raw_docs = 0
    raw_bytes = 0
    out_chunks = 0
    raw_probe_counts = Counter()
    clean_probe_counts = Counter()
    raw_probe_n = 0
    clean_probe_n = 0

    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=4)
    with open(in_p, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as reader, \
         open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
            if not line.strip():
                continue
            rec = json.loads(line)
            raw_docs += 1
            raw_txt = str(rec.get("text") or "")
            raw_bytes += len(raw_txt.encode("utf-8", errors="ignore"))

            # Probe every 5th raw doc for exact Before stats (fast & unbiased)
            if raw_docs % 5 == 1:
                raw_probe_n += 1
                for k, (rx, region) in PROBES.items():
                    seg = raw_txt[-6000:] if region == "tail" else (raw_txt[:4000] if region == "head" else (raw_txt[:500] if region == "title" else raw_txt[:40000]))
                    if rx.search(seg):
                        raw_probe_counts[k] += 1

            lic_tier, lic_raw = classify_license(
                str(rec.get("license_raw") or rec.get("license") or ""),
                default_tier="tier2_research_sa",
            )
            if lic_tier == "restricted_nc":
                drops["restricted_nc"] += 1
                continue
            if ds == "arxiv_live_2024_2026":
                lic_tier = "tier2_research_sa"

            meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            if ds == "arxiv_live_2024_2026" and not meta:
                meta = {
                    "arxiv_id": rec.get("arxiv_id", ""),
                    "base_id": rec.get("base_id", ""),
                    "primary_category": rec.get("primary_category", ""),
                    "categories": rec.get("categories", []),
                    "published": rec.get("published", ""),
                    "title": rec.get("title", ""),
                    "fetch_method": rec.get("fetch_method", ""),
                }

            ok_top, dom, top_reason = check_topic_purity(raw_txt, ds, meta)
            if not ok_top:
                drops[f"topic:{top_reason}"] += 1
                continue

            chunks, cl_reason = clean_paper_text(raw_txt, chunk_long=True)
            if not chunks:
                drops[f"clean:{cl_reason}"] += 1
                continue

            aid = extract_arxiv_base_id(rec)
            tkey = normalized_title_key(chunks[0], meta)
            base_id_str = str(rec.get("id") or f"{ds}:{raw_docs}")

            for ci, chunk in enumerate(chunks):
                bad, d_reason = decontam.check_doc(chunk, is_code=False, is_qasm=False)
                if bad:
                    drops[f"decontam:{d_reason}"] += 1
                    continue
                eh = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                bkeys = lsh._lsh_keys(chunk)
                bkeys_hex = [b.hex() for b in bkeys] if bkeys is not None else None
                rec_id = f"{base_id_str}#chunk{ci + 1}" if len(chunks) > 1 else base_id_str
                staged = {
                    "id": rec_id,
                    "source": ds,
                    "stage": "cpt",
                    "pillar": "pillar2_quantum_physics",
                    "license_tier": lic_tier,
                    "license_raw": lic_raw,
                    "domain": dom,
                    "subtopic": dom,
                    "language": "en",
                    "text": chunk,
                    "meta": dict(meta, arxiv_base_id=aid) if aid else meta,
                    "_ci": ci,
                    "_aid": aid,
                    "_tkey": tkey,
                    "_eh": eh,
                    "_bkeys": bkeys_hex,
                }
                w.write(json.dumps(staged, ensure_ascii=False) + "\n")
                out_chunks += 1
                if out_chunks % 5 == 1:
                    clean_probe_n += 1
                    for k, (rx, region) in PROBES.items():
                        seg = chunk[-6000:] if region == "tail" else (chunk[:4000] if region == "head" else (chunk[:500] if region == "title" else chunk))
                        if rx.search(seg):
                            clean_probe_counts[k] += 1
        w.flush()
    tmp_zst.replace(out_zst)

    st_doc = {
        "dataset": ds,
        "shard": in_p.name,
        "raw_docs": raw_docs,
        "raw_bytes": raw_bytes,
        "staged_chunks": out_chunks,
        "drops": dict(drops),
        "raw_probe_n": raw_probe_n,
        "raw_probe_counts": dict(raw_probe_counts),
        "clean_probe_n": clean_probe_n,
        "clean_probe_counts": dict(clean_probe_counts),
        "elapsed_s": round(time.time() - t0, 1),
    }
    stats_p.write_text(json.dumps(st_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SHARD-DONE] {in_p.name:<38} raw={raw_docs:>5} -> chunks={out_chunks:>5} drops={dict(drops.most_common(4))} ({st_doc['elapsed_s']}s)", flush=True)


def cmd_merge_clean(args: argparse.Namespace) -> None:
    """Fast O(1) Tier-1-first cross-dedup merge across all staged shards + emit final_v3 outputs & audit logs."""
    wdir = Path(args.work_dir)
    stage_r = getattr(args, "stage_round", 0) or args.round
    stage_dir = wdir / "papers_v3_work" / f"staged_r{stage_r}"
    final_cpt = wdir / "final_v3" / "cpt"
    t1_dir = final_cpt / "tier1_permissive"
    t2_dir = final_cpt / "tier2_research_sa"
    audit_dir = wdir / "final_v3" / "audit_logs"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t2_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    dedup = PaperDedupIndex()
    heldout_p = wdir / "final_v3" / "eval_isolated_v3" / "heldout_arxiv_2024_2026_bpb.jsonl.zst"
    heldout_count = 0
    if heldout_p.exists():
        with open(heldout_p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if ln.strip():
                    hrec = json.loads(ln)
                    htxt = hrec.get("text", "")
                    hmeta = hrec.get("meta") or {}
                    dedup.register_eval_doc(extract_arxiv_base_id(hrec), normalized_title_key(htxt, hmeta), htxt)
                    heldout_count += 1
    print(f"[MERGE] Pre-registered {heldout_count} frozen heldout BPB papers in dedup index", flush=True)

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    writers_t1: dict[str, tuple[Path, Path, Any, Any, Any]] = {}
    writers_t2: dict[str, tuple[Path, Path, Any, Any, Any]] = {}
    stats: dict[str, dict[str, Any]] = {}
    shard_files_by_ds: dict[str, list[Path]] = {}

    for ds in datasets:
        in_files = _get_dataset_input_files(wdir, ds)
        staged_files = [stage_dir / f"{p.stem}.jsonl.zst" for p in in_files]
        missing = [p for p in staged_files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing staged shards for {ds}: {missing}")
        shard_files_by_ds[ds] = staged_files

        st_agg = {
            "raw_docs": 0,
            "raw_utf8_bytes": 0,
            "kept_docs_t1": 0,
            "kept_docs_t2": 0,
            "kept_utf8_bytes_t1": 0,
            "kept_utf8_bytes_t2": 0,
            "dropped": Counter(),
            "domains": Counter(),
            "licenses_raw": Counter(),
            "raw_probe_n": 0,
            "raw_probe_counts": Counter(),
            "clean_probe_n": 0,
            "clean_probe_counts": Counter(),
            "t0": time.time(),
        }
        for p in in_files:
            sp_json = stage_dir / f"{p.stem}.stats.json"
            sd = json.loads(sp_json.read_text(encoding="utf-8"))
            st_agg["raw_docs"] += sd["raw_docs"]
            st_agg["raw_utf8_bytes"] += sd["raw_bytes"]
            st_agg["dropped"].update(sd["drops"])
            st_agg["raw_probe_n"] += sd["raw_probe_n"]
            st_agg["raw_probe_counts"].update(sd["raw_probe_counts"])
        stats[ds] = st_agg

        if ds != "arxiv_live_2024_2026":
            p1 = t1_dir / f"{ds}.jsonl.zst"
            tmp1 = p1.with_suffix(".zst.part")
            f1 = open(tmp1, "wb")
            c1 = zstd.ZstdCompressor(level=5).stream_writer(f1)
            writers_t1[ds] = (p1, tmp1, f1, c1, io.TextIOWrapper(c1, encoding="utf-8"))
        p2 = t2_dir / f"{ds}.jsonl.zst"
        tmp2 = p2.with_suffix(".zst.part")
        f2 = open(tmp2, "wb")
        c2 = zstd.ZstdCompressor(level=5).stream_writer(f2)
        writers_t2[ds] = (p2, tmp2, f2, c2, io.TextIOWrapper(c2, encoding="utf-8"))

    # Pass 0: 2-pass parent-paper text-level NC/SA license audit across all staged shards
    blocked_nc_parents: dict[str, set[str]] = {ds: set() for ds in datasets}
    demote_sa_parents: dict[str, set[str]] = {ds: set() for ds in datasets}
    for ds in datasets:
        for sf in shard_files_by_ds[ds]:
            with open(sf, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as reader:
                for ln in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    pid = rec["id"].split("#chunk", 1)[0]
                    txt = rec.get("text", "")
                    if RE_TEXT_NC_LICENSE.search(txt):
                        blocked_nc_parents[ds].add(pid)
                    elif rec.get("license_tier") == "tier1_permissive" and RE_TEXT_SA_LICENSE.search(txt):
                        demote_sa_parents[ds].add(pid)
        if blocked_nc_parents[ds] or demote_sa_parents[ds]:
            print(
                f"[MERGE-LIC-AUDIT] {ds}: text_nc_blocked_papers={len(blocked_nc_parents[ds])} "
                f"t1_demoted_to_t2_sa={len(demote_sa_parents[ds])}",
                flush=True,
            )

    try:
        # Strict Tier-1-before-Tier-2 cross-dedup pass!
        for target_tier in ("tier1_permissive", "tier2_research_sa"):
            for ds in datasets:
                if target_tier == "tier1_permissive" and ds == "arxiv_live_2024_2026":
                    continue
                st = stats[ds]
                skip_paper_ids: set[str] = set()
                seen_parents_in_ds: set[str] = set()
                for sf in shard_files_by_ds[ds]:
                    with open(sf, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as reader:
                        for ln in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                            if not ln.strip():
                                continue
                            rec = json.loads(ln)
                            parent_id = rec["id"].split("#chunk", 1)[0]
                            if parent_id in blocked_nc_parents[ds]:
                                if rec.get("license_tier") == target_tier:
                                    st["dropped"]["text_level_nc_blocked"] += 1
                                continue
                            if parent_id in demote_sa_parents[ds] and rec.get("license_tier") == "tier1_permissive":
                                rec["license_tier"] = "tier2_research_sa"
                                rec["license_raw"] = f"{rec.get('license_raw', '')} (demoted:text-by-sa)"
                            if rec.get("license_tier") != target_tier:
                                continue
                            txt_chk = rec.get("text", "")
                            if len(txt_chk) < 600:
                                st["dropped"]["chunk_too_short_lt600"] += 1
                                continue
                            if "\\pgfpicture" in txt_chk:
                                st["dropped"]["residual_pgfpicture"] += 1
                                continue
                            if RE_SYMBOL_FONT_MOJIBAKE.search(txt_chk):
                                st["dropped"]["symbol_font_mojibake"] += 1
                                continue
                            if RE_CP_PLACEHOLDER.search(txt_chk):
                                st["dropped"]["cp_unresolved_ref_cit_placeholder"] += 1
                                continue
                            if RE_INPUT_MACRO.search(txt_chk):
                                st["dropped"]["raw_latex_input_macro"] += 1
                                continue
                            if (len(RE_UNIV_DUMP.findall(txt_chk)) >= 25 and txt_chk.count("$") < 15) or (
                                len(txt_chk) > 36000 and len(RE_UNIV_DUMP.findall(txt_chk)) >= 10
                            ):
                                st["dropped"]["collab_author_affiliation_dump"] += 1
                                continue
                            ci = int(rec.pop("_ci", 0))
                            aid = str(rec.pop("_aid", "") or "")
                            tkey = str(rec.pop("_tkey", "") or "")
                            eh = str(rec.pop("_eh", "") or "")
                            bkeys_hex = rec.pop("_bkeys", None)
                            bkeys = [bytes.fromhex(h) for h in bkeys_hex] if bkeys_hex else None

                            if parent_id in skip_paper_ids:
                                st["dropped"]["dup_parent_paper"] += 1
                                continue
                            is_first_chunk = parent_id not in seen_parents_in_ds
                            seen_parents_in_ds.add(parent_id)

                            dup_r = dedup.check_and_add_precomputed(
                                arxiv_id=aid,
                                title_key=tkey,
                                exact_hash=eh,
                                bkeys=bkeys,
                                check_doc_level=is_first_chunk,
                            )
                            if dup_r:
                                st["dropped"][dup_r] += 1
                                if is_first_chunk and dup_r in ("dup_arxiv_id", "dup_title"):
                                    skip_paper_ids.add(parent_id)
                                continue

                            line_out = json.dumps(rec, ensure_ascii=False) + "\n"
                            txt = rec["text"]
                            nbytes = len(txt.encode("utf-8", errors="ignore"))
                            if target_tier == "tier1_permissive":
                                writers_t1[ds][4].write(line_out)
                                st["kept_docs_t1"] += 1
                                st["kept_utf8_bytes_t1"] += nbytes
                            else:
                                writers_t2[ds][4].write(line_out)
                                st["kept_docs_t2"] += 1
                                st["kept_utf8_bytes_t2"] += nbytes
                            st["domains"][rec["domain"]] += 1
                            st["licenses_raw"][rec["license_raw"]] += 1

                            tot_k = st["kept_docs_t1"] + st["kept_docs_t2"]
                            probe_stride = 10 if ds == "cp_arxiv_quantum_phys" else (5 if ds == "cp_pes2o_quantum_phys" else 1)
                            if tot_k % probe_stride == 1 or probe_stride == 1:
                                st["clean_probe_n"] += 1
                                for k, (rx, region) in PROBES.items():
                                    seg = txt[-6000:] if region == "tail" else (txt[:4000] if region == "head" else (txt[:500] if region == "title" else txt))
                                    if rx.search(seg):
                                        st["clean_probe_counts"][k] += 1
                print(
                    f"[MERGE-{target_tier:<17}] {ds:<24} raw={st['raw_docs']:>6} "
                    f"T1={st['kept_docs_t1']:>6} T2={st['kept_docs_t2']:>5} "
                    f"drops={dict(st['dropped'].most_common(6))}",
                    flush=True,
                )
    finally:
        for wdict in (writers_t1, writers_t2):
            for ds, (dst, tmp, fobj, cobj, wobj) in wdict.items():
                wobj.flush()
                cobj.close()
                fobj.close()
                tmp.replace(dst)

    for ds in datasets:
        st = stats[ds]
        t1_p = t1_dir / f"{ds}.jsonl.zst"
        t2_p = t2_dir / f"{ds}.jsonl.zst"
        if st["kept_docs_t1"] == 0 and t1_p.exists():
            t1_p.unlink()
        if st["kept_docs_t2"] == 0 and t2_p.exists():
            t2_p.unlink()

        probes_before = {k: round(100.0 * st["raw_probe_counts"][k] / max(1, st["raw_probe_n"]), 3) for k in PROBES}
        probes_after = {k: round(100.0 * st["clean_probe_counts"][k] / max(1, st["clean_probe_n"]), 3) for k in PROBES}
        tot_kept = st["kept_docs_t1"] + st["kept_docs_t2"]
        entry = {
            "round": args.round,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "raw_docs": st["raw_docs"],
            "raw_utf8_mb": round(st["raw_utf8_bytes"] / 1e6, 2),
            "kept_docs_total": tot_kept,
            "kept_docs_tier1": st["kept_docs_t1"],
            "kept_docs_tier2": st["kept_docs_t2"],
            "kept_utf8_mb_tier1": round(st["kept_utf8_bytes_t1"] / 1e6, 2),
            "kept_utf8_mb_tier2": round(st["kept_utf8_bytes_t2"] / 1e6, 2),
            "kept_utf8_mb_total": round((st["kept_utf8_bytes_t1"] + st["kept_utf8_bytes_t2"]) / 1e6, 2),
            "drop_reasons": dict(st["dropped"]),
            "domains": dict(st["domains"]),
            "licenses_raw": dict(st["licenses_raw"]),
            "heldout_eval_indexed": heldout_count,
            "probes_before_pct": probes_before,
            "probes_after_pct": probes_after,
            "outputs": {
                "tier1_permissive": str(t1_p) if t1_p.exists() else None,
                "tier2_research_sa": str(t2_p) if t2_p.exists() else None,
            },
            "elapsed_s": round(time.time() - st["t0"], 1),
            "notes": args.notes or "",
        }
        _append_audit_log(audit_dir / f"{ds}_audit.json", ds, entry)
        print(f"\n=== AUDIT SUMMARY [{ds}] Round {args.round} ===", flush=True)
        print(f"  raw={entry['raw_docs']} ({entry['raw_utf8_mb']} MB) -> kept={tot_kept} (T1={st['kept_docs_t1']}, T2={st['kept_docs_t2']}, {entry['kept_utf8_mb_total']} MB)", flush=True)
        print(f"  drops={entry['drop_reasons']}", flush=True)
        print(f"  probes_before={probes_before}", flush=True)
        print(f"  probes_after ={probes_after}", flush=True)


# ===========================================================================
# 9. STRATIFIED REAL-SAMPLE INSPECTOR (Random + Borderline + Extreme/Noisy)
# ===========================================================================
def cmd_sample(args: argparse.Namespace) -> None:
    paths = [Path(p) for p in args.files]
    docs: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        with open(p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if line.strip():
                    docs.append(json.loads(line))

    print(f"=== SAMPLE INSPECTION ({len(docs)} total docs across {[p.name for p in paths]}) ===")
    if not docs:
        return

    # Automated verification checks across 100% of docs!
    schema_req = {"id", "source", "stage", "license_tier", "license_raw", "domain", "language", "text", "meta"}
    missing_schema = 0
    nc_hits = 0
    t1_sa_hits = 0
    lengths = []
    noisy_docs = []

    for d in docs:
        if not schema_req.issubset(d.keys()):
            missing_schema += 1
        lraw = str(d.get("license_raw") or "")
        ltier = str(d.get("license_tier") or "")
        if RE_NC_STRICT.search(lraw) or RE_NC_STRICT.search(ltier):
            nc_hits += 1
        if ltier == "tier1_permissive" and (RE_SA_OR_GPL.search(lraw) or RE_NONEXCLUSIVE.search(lraw)):
            t1_sa_hits += 1
        txt = d.get("text", "")
        lengths.append(len(txt))
        flags = []
        for k, (rx, region) in PROBES.items():
            if region == "tail":
                seg = txt[-6000:]
            elif region == "head":
                seg = txt[:4000]
            elif region == "title":
                seg = txt[:500]
            else:
                seg = txt
            if rx.search(seg):
                flags.append(k)
        if flags:
            noisy_docs.append((len(flags), flags, d))

    probes_all = measure_probes([d.get("text", "") for d in docs])
    lengths.sort()
    print(f"  schema_missing={missing_schema} nc_hits={nc_hits} t1_sa_leaks={t1_sa_hits}")
    print(f"  len min={lengths[0]} p50={lengths[len(lengths)//2]} p95={lengths[int(len(lengths)*0.95)]} max={lengths[-1]}")
    print(f"  FULL-DATASET PROBES (%): {probes_all}")

    rng = random.Random(args.seed)
    print(f"\n--- {args.n_random} RANDOM SAMPLES ---")
    for idx, d in enumerate(rng.sample(docs, min(args.n_random, len(docs))), 1):
        t = d["text"]
        head = " | ".join(ln.strip() for ln in t.splitlines()[:5] if ln.strip())[:260]
        tail = " | ".join(ln.strip() for ln in t.splitlines()[-4:] if ln.strip())[:200]
        print(f"  [{idx:02d}] id={d['id']} dom={d.get('domain')} tier={d.get('license_tier')} lic={str(d.get('license_raw'))[:45]} len={len(t)}")
        print(f"       HEAD: {head}")
        print(f"       TAIL: {tail}")

    noisy_docs.sort(key=lambda x: (-x[0], -len(x[2]["text"])))
    print(f"\n--- TOP {args.n_noisy} FLAGGED/EXTREME SAMPLES (total flagged={len(noisy_docs)}/{len(docs)}) ---")
    for idx, (nf, fl, d) in enumerate(noisy_docs[: args.n_noisy], 1):
        t = d["text"]
        head = " | ".join(ln.strip() for ln in t.splitlines()[:4] if ln.strip())[:240]
        tail = " | ".join(ln.strip() for ln in t.splitlines()[-4:] if ln.strip())[:200]
        print(f"  [N{idx:02d}] id={d['id']} flags={fl} dom={d.get('domain')} len={len(t)}")
        print(f"       HEAD: {head}")
        print(f"       TAIL: {tail}")


def _has_spaced_base64_garble(text: str) -> bool:
    if RE_SPACED_B64_TAG.search(text):
        return True
    for m in RE_SPACED_B64_RUN.finditer(text):
        toks = m.group(0).split()
        uniq = set(toks)
        if len(uniq) >= 12 and any(c.isupper() for c in uniq) and any(c.islower() for c in uniq) and any(c.isdigit() for c in uniq):
            return True
    for m in RE_REPEAT_SINGLE_TOK.finditer(text):
        toks = m.group(0).split()
        if len(toks) >= 16 and len(set(toks)) <= 2:
            return True
    return False


def _latex_stripped_title_key(text: str, meta: dict[str, Any]) -> str:
    title = str(meta.get("title") or "").strip()
    if not title:
        for ln in text[:600].splitlines():
            st = ln.strip().lstrip("#").strip()
            if len(st) >= 20:
                title = st
                break
    # Strip LaTeX formatting so CsV$_3$Sb$_5$ == CsV3Sb5
    t = re.sub(r"\\(?:mathrm|textrm|text|mathbf|mathcal|mathit|bf|rm|it)\{([^{}]*)\}", r"\1", title)
    t = re.sub(r"[\$\{\}\^_\\]", "", t)
    norm = " ".join(re.findall(r"[a-z0-9]+", t.lower()))
    if len(norm) < 22:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def cmd_refine_r4(args: argparse.Namespace) -> None:
    """Fast atomic Round-4 post-pass on final_v3/cpt/ addressing all #806 red-team findings."""
    wdir = Path(args.work_dir)
    final_cpt = wdir / "final_v3" / "cpt"
    audit_dir = wdir / "final_v3" / "audit_logs"
    t0 = time.time()

    # 1) Pre-index frozen heldout BPB + cp_arxiv + arxiv_live arXiv IDs & LaTeX-stripped titles for strict cross-dedup
    known_aids: set[str] = set()
    known_tkeys: set[str] = set()
    heldout_p = wdir / "final_v3" / "eval_isolated_v3" / "heldout_arxiv_2024_2026_bpb.jsonl.zst"
    if heldout_p.exists():
        with open(heldout_p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if not ln.strip():
                    continue
                hr = json.loads(ln)
                aid = extract_arxiv_base_id(hr)
                if aid:
                    known_aids.add(aid)
                tk = _latex_stripped_title_key(hr.get("text", ""), hr.get("meta") or {})
                if tk:
                    known_tkeys.add(tk)

    # Helper to apply Round-4 text refinement per dataset
    def _refine_doc(ds: str, rec: dict[str, Any]) -> tuple[str | None, str]:
        txt = rec.get("text", "")
        # Universal: Windows Symbol PUA (U+F020-F0FF) -> Unicode math/Greek + Adobe bracket extenders
        txt = txt.translate(LIGATURES)

        if ds == "cp_pes2o_quantum_phys":
            txt = RE_ARXIV_MARGIN_STAMP.sub(" ", txt)
            txt = RE_INLINE_MDPI_FUNDING.sub("", txt)
            if _has_spaced_base64_garble(txt):
                return None, "pes2o_spaced_b64_or_repeat_garble"
            if RE_REMAINING_PUA.search(txt):
                return None, "pes2o_unmappable_pua_or_ufffd"
            txt = RE_MULTI_SPACE.sub(" ", txt)
            txt = RE_MULTI_NL.sub("\n\n", txt).strip()

        elif ds == "arxiv_live_2024_2026":
            txt = _strip_backmatter_sections(txt)
            txt = RE_EMPTY_PAREN_REF.sub("", txt)
            txt = RE_SPACE_BEFORE_PUNCT.sub(r"\1", txt)
            txt = RE_SPACE_BEFORE_CLOSE.sub(r"\1", txt)
            txt = RE_MULTI_SPACE.sub(" ", txt)
            txt = RE_MULTI_NL.sub("\n\n", txt).strip()
            if RE_BROKEN_INLINE_REF.search(txt):
                return None, "arxiv_live_broken_inline_ref"
            if RE_REMAINING_PUA.search(txt):
                return None, "arxiv_live_pua_or_ufffd"

        elif ds == "cp_arxiv_quantum_phys":
            if RE_XYPIC_OR_LATEXML_MARKER.search(txt):
                txt = RE_XYPIC_MATH_BLOCK.sub("", txt)
                txt = RE_BIBREF_AT.sub("", txt)
                txt = RE_LATEXML_RDFA_TAIL.sub("", txt)
                txt = txt.replace("\\endpgfpicture", "")
                txt = RE_MULTI_SPACE.sub(" ", txt)
                txt = RE_MULTI_NL.sub("\n\n", txt).strip()
                if RE_XYPIC_OR_LATEXML_MARKER.search(txt):
                    return None, "cp_arxiv_xypic_or_latexml_internal"
            if RE_REMAINING_PUA.search(txt):
                return None, "cp_arxiv_pua_or_ufffd"

        if len(txt) < 600:
            return None, "too_short_post_r4"
        return txt, ""

    # Process cp_arxiv & arxiv_live FIRST so all their surviving IDs & LaTeX-stripped titles are indexed before cp_pes2o!
    order = [
        ("cp_arxiv_quantum_phys", [
            ("tier1_permissive", final_cpt / "tier1_permissive" / "cp_arxiv_quantum_phys.jsonl.zst"),
            ("tier2_research_sa", final_cpt / "tier2_research_sa" / "cp_arxiv_quantum_phys.jsonl.zst"),
        ]),
        ("arxiv_live_2024_2026", [
            ("tier2_research_sa", final_cpt / "tier2_research_sa" / "arxiv_live_2024_2026.jsonl.zst"),
        ]),
        ("cp_pes2o_quantum_phys", [
            ("tier1_permissive", final_cpt / "tier1_permissive" / "cp_pes2o_quantum_phys.jsonl.zst"),
            ("tier2_research_sa", final_cpt / "tier2_research_sa" / "cp_pes2o_quantum_phys.jsonl.zst"),
        ]),
    ]

    for ds, tier_files in order:
        ds_t0 = time.time()
        drops = Counter()
        kept_t1 = kept_t2 = 0
        bytes_t1 = bytes_t2 = 0
        in_total = 0
        probes_counts = Counter()
        probes_n = 0

        # For cp_pes2o: Pass 0 identifies entire parent papers whose inline arXiv margin ID or LaTeX-stripped title collides with cp_arxiv/arxiv_live/heldout!
        pes2o_dup_parents: set[str] = set()
        if ds == "cp_pes2o_quantum_phys":
            for _, p in tier_files:
                if not p.exists():
                    continue
                with open(p, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r:
                    for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                        if not ln.strip():
                            continue
                        rec = json.loads(ln)
                        pid = rec["id"].split("#chunk", 1)[0]
                        txt = rec.get("text", "")
                        # Check inline arXiv margin/header IDs
                        for m in RE_ARXIV_MARGIN_STAMP.finditer(txt):
                            m_id = RE_ARXIV_TEXT_ID.search(m.group(0))
                            if m_id and m_id.group(1).lower() in known_aids:
                                pes2o_dup_parents.add(pid)
                        # Check LaTeX-stripped normalized title on chunk1/single-chunk docs
                        if "#chunk" not in rec["id"] or rec["id"].endswith("#chunk1"):
                            tk = _latex_stripped_title_key(txt, rec.get("meta") or {})
                            if tk and tk in known_tkeys:
                                pes2o_dup_parents.add(pid)
            print(f"[R4-PES2O-CROSSDEDUP] Blocked {len(pes2o_dup_parents)} parent papers colliding with cp_arxiv/arxiv_live/heldout: {sorted(pes2o_dup_parents)[:10]}", flush=True)

        seen_sha_ds: set[str] = set()
        for tier, p in tier_files:
            if not p.exists():
                continue
            tmp_p = p.with_suffix(".r4.zst.part")
            cctx = zstd.ZstdCompressor(level=5)
            with open(p, "rb") as fin, zstd.ZstdDecompressor().stream_reader(fin) as r, \
                 open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
                w = io.TextIOWrapper(comp, encoding="utf-8")
                for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    in_total += 1
                    pid = rec["id"].split("#chunk", 1)[0]
                    if ds == "cp_pes2o_quantum_phys" and pid in pes2o_dup_parents:
                        drops["cross_dup_inline_arxiv_or_latex_title"] += 1
                        continue
                    new_txt, d_reason = _refine_doc(ds, rec)
                    if new_txt is None:
                        drops[d_reason] += 1
                        continue
                    eh = hashlib.sha256(new_txt.encode("utf-8")).hexdigest()
                    if eh in seen_sha_ds:
                        drops["dup_sha256_post_r4"] += 1
                        continue
                    seen_sha_ds.add(eh)
                    rec["text"] = new_txt
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    nb = len(new_txt.encode("utf-8", errors="ignore"))
                    if tier == "tier1_permissive":
                        kept_t1 += 1
                        bytes_t1 += nb
                    else:
                        kept_t2 += 1
                        bytes_t2 += nb

                    # Register cp_arxiv & arxiv_live IDs + LaTeX-stripped titles for cp_pes2o cross-dedup
                    if ds in ("cp_arxiv_quantum_phys", "arxiv_live_2024_2026"):
                        aid = extract_arxiv_base_id(rec)
                        if aid:
                            known_aids.add(aid)
                        if "#chunk" not in rec["id"] or rec["id"].endswith("#chunk1"):
                            tk = _latex_stripped_title_key(new_txt, rec.get("meta") or {})
                            if tk:
                                known_tkeys.add(tk)

                    tot_k = kept_t1 + kept_t2
                    stride = 10 if ds == "cp_arxiv_quantum_phys" else 1
                    if tot_k % stride == 1 or stride == 1:
                        probes_n += 1
                        for k, (rx, region) in PROBES.items():
                            seg = new_txt[-6000:] if region == "tail" else (new_txt[:4000] if region == "head" else (new_txt[:500] if region == "title" else new_txt))
                            if rx.search(seg):
                                probes_counts[k] += 1
                w.flush()
            tmp_p.replace(p)

        probes_after = {k: round(100.0 * probes_counts[k] / max(1, probes_n), 3) for k in PROBES}
        entry = {
            "round": 4,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "input_docs_from_r3": in_total,
            "kept_docs_total": kept_t1 + kept_t2,
            "kept_docs_tier1": kept_t1,
            "kept_docs_tier2": kept_t2,
            "kept_utf8_mb_tier1": round(bytes_t1 / 1e6, 2),
            "kept_utf8_mb_tier2": round(bytes_t2 / 1e6, 2),
            "kept_utf8_mb_total": round((bytes_t1 + bytes_t2) / 1e6, 2),
            "drop_reasons_r4": dict(drops),
            "probes_after_pct": probes_after,
            "elapsed_s": round(time.time() - ds_t0, 1),
            "notes": args.notes or "Round-4 surgical red-team pass addressing #806: Windows Symbol PUA->Unicode + remaining PUA/UFFFD purge, inline arXiv margin stamp extract+cross-dedup+strip, spaced base64 & inline MDPI funding cleanup, arxiv_live broken Eq/Fig/Sec refs + all 11 AI disclosures, cp_arxiv Xy-pic/endpgfpicture/RDFa/@@bibref cleanup.",
        }
        _append_audit_log(audit_dir / f"{ds}_audit.json", ds, entry)
        print(f"\n=== R4 SUMMARY [{ds}] ({entry['elapsed_s']}s) ===", flush=True)
        print(f"  in={in_total} -> kept={kept_t1+kept_t2} (T1={kept_t1}, T2={kept_t2}, {entry['kept_utf8_mb_total']} MB)", flush=True)
        print(f"  drops_r4={dict(drops)}", flush=True)
        print(f"  nonzero_probes={ {k: v for k, v in probes_after.items() if v > 0} }", flush=True)
    print(f"\n[R4-COMPLETE] Total elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--work-dir", required=True)
    p_col.add_argument("--datasets", default="cp_arxiv_quantum_phys,cp_pes2o_quantum_phys")
    p_col.add_argument("--workers", type=int, default=4)

    p_ho = sub.add_parser("freeze-heldout")
    p_ho.add_argument("--work-dir", required=True)
    p_ho.add_argument("--decontam-index", required=True)
    p_ho.add_argument("--in-zst", default="", help="Optional override input raw heldout .jsonl.zst")
    p_ho.add_argument("--count", type=int, default=200)
    p_ho.add_argument("--lock-ids-from", default="", help="Lock exact base_ids from an existing frozen heldout file")
    p_ho.add_argument("--round", type=int, default=1)
    p_ho.add_argument("--notes", default="")

    p_cl = sub.add_parser("clean")
    p_cl.add_argument("--work-dir", required=True)
    p_cl.add_argument("--decontam-index", required=True)
    p_cl.add_argument("--datasets", default="cp_arxiv_quantum_phys,cp_pes2o_quantum_phys,arxiv_live_2024_2026")
    p_cl.add_argument("--workers", type=int, default=6)
    p_cl.add_argument("--round", type=int, default=1)
    p_cl.add_argument("--notes", default="")

    p_cs = sub.add_parser("clean-shard")
    p_cs.add_argument("--work-dir", required=True)
    p_cs.add_argument("--decontam-index", required=True)
    p_cs.add_argument("--dataset", required=True)
    p_cs.add_argument("--in-zst", required=True)
    p_cs.add_argument("--round", type=int, default=1)
    p_cs.add_argument("--force", action="store_true")

    p_mg = sub.add_parser("merge-clean")
    p_mg.add_argument("--work-dir", required=True)
    p_mg.add_argument("--datasets", default="cp_arxiv_quantum_phys,cp_pes2o_quantum_phys,arxiv_live_2024_2026")
    p_mg.add_argument("--round", type=int, default=1)
    p_mg.add_argument("--stage-round", type=int, default=0, help="Optional staged_rN directory override")
    p_mg.add_argument("--notes", default="")

    p_r4 = sub.add_parser("refine-r4")
    p_r4.add_argument("--work-dir", required=True)
    p_r4.add_argument("--notes", default="")

    p_sm = sub.add_parser("sample")
    p_sm.add_argument("--files", nargs="+", required=True)
    p_sm.add_argument("--n-random", type=int, default=20)
    p_sm.add_argument("--n-noisy", type=int, default=10)
    p_sm.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    if args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "freeze-heldout":
        cmd_freeze_heldout(args)
    elif args.cmd == "clean":
        cmd_clean(args)
    elif args.cmd == "clean-shard":
        cmd_clean_shard(args)
    elif args.cmd == "merge-clean":
        cmd_merge_clean(args)
    elif args.cmd == "refine-r4":
        cmd_refine_r4(args)
    elif args.cmd == "sample":
        cmd_sample(args)


if __name__ == "__main__":
    main()
