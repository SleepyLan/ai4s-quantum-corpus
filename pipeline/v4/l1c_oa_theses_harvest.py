#!/usr/bin/env python3
"""L1-B Pure-PDF Masterpieces & L1-C Global Top-20 Quantum OA PhD Theses Harvester (Master Spec v4.0).

Implements Master Spec §4.2 (B1), §4.3, and §7.2.7–§7.2.9:
  1. `download-l1b`: Downloads Priority-1 open-access pure-PDF lecture masterpieces (NO commercial
     publisher scans, NO CC-BY-NC in Tier-1/Tier-2), validates PDF headers, writes `l1b_manifest.jsonl`.
  2. `harvest-l1c`: Harvests OA PhD thesis metadata + direct full-text PDF URLs via public APIs &
     OAI-PMH from Spec §4.3 Top-20 quantum compilation/computing institutions + global OA aggregators:
       - HAL Thèses API (Paris-Saclay, Pasqal, Inria, CNRS, Grenoble, Sorbonne)
       - Knowledge@UChicago InvenioRDM API (EPiQC / Chong / Bernien / Schuster / Jiang)
       - OpenAlex OA Dissertations API (Top-20 ROR IDs + Global Quantum Compilation/Computing/Physics)
       - UC eScholarship GraphQL API (UCB BQSKit, UCLA VAST, UCSB)
       - ETH Research Collection OAI-PMH, Harvard DASH OAI-PMH, EliScholar Yale OAI-PMH,
         ULB Innsbruck OAI-PMH, OpenAIRE API
     Enforces:
       - Strict Open Access + ZERO `CC-BY-NC` / `No-Derivatives` / campus-restricted items in Tier-1/2
       - Strict `(normalized_title, author_lastname)` + arXiv-ID deduplication against `L1-A (arXiv)`
       - Spec §4.1 strict top-down mutually-exclusive 3-concentric-circle classification
         (`Tier-L1-QCompilation` > `Tier-L1-QComputing` > `Tier-L1-Quantum`)
       - Priority ranking (`QCompilation` + `2025–2026` Post-Cutoff + Top-20 institutions + `CC-BY`)
       - Checkpointed `l1c_harvest_queue.jsonl` ready to scale seamlessly from `Tier-S` (150–300)
         to `Tier-M` (3,000+ theses).
  3. `fetch-batch`: Streaming batch PDF downloader (`30–50` PDFs, strictly `<= 2.8 GB` per batch),
     strictly respecting anti-bot / access gates (never bypassing challenges; clean skip on HTML/403),
     emitting `batch_manifest.jsonl` for GPU visual OCR (`l1c_gpu_ocr.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import ssl
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

UA = "Mozilla/5.0 (compatible; AI4S-Quantum-Corpus-v4/1.0; open academic OA research; mailto:research@ai4s-quantum.org)"

# ---------------------------------------------------------------------------
# Spec §4.1 Strict Top-Down Mutually-Exclusive 3-Concentric-Circle Classifier
# ---------------------------------------------------------------------------
RE_QCOMPILATION = re.compile(
    r"\b(?:"
    r"quantum\s+compil(?:er|ation|ing)|"
    r"circuit\s+(?:optimiz|optimis|rewrit|simplif|synthes|transpil|mapping|routing|cutting|knitting|equivalence)|"
    r"quantum\s+circuit\s+(?:synthes|optimiz|optimis|design|verif|compil|mapping|routing)|"
    r"qubit\s+(?:mapping|routing|placement|allocation|reus|shuttl)|"
    r"swap\s+(?:insertion|routing|network)|"
    r"(?:sabre|olsq|dpqa|fpqa|enola|zac|qmap|qcec|pyzx|quizx|tket|bqskit|openql|staq|voqc|sqir|giallar|quartz)\b|"
    r"zx[\s\-]calculus|zh[\s\-]calculus|zw[\s\-]calculus|"
    r"phase\s+(?:polynomial|gadget|folding|teleportation)|"
    r"t[\-\s]count|t[\-\s]depth|clifford\s*\+\s*t|solovay[\-\s]kitaev|gridsynth|ross[\-\s]selinger|"
    r"unitary\s+(?:synthesis|decomposition)|kak\s+decomposition|cartan\s+decomposition|shannon\s+decomposition|"
    r"reversible\s+(?:logic|circuit|synthesis)|oracle\s+synthesis|multi[\-\s]controlled\s+gate|"
    r"lattice\s+surgery\s+(?:compil|rout|schedul)|fault[\-\s]tolerant\s+compil|"
    r"pauli[\-\s]based\s+computation|syndrome\s+extraction\s+(?:circuit|schedul)|"
    r"atom\s+(?:rearrangement|shuttling)|aod\s+shuttl|qccd\s+(?:shuttl|rout|compil)|"
    r"pulse[\-\s]level\s+compil|transpil(?:er|ation)|"
    r"openqasm|qir\b|hugr\b|mlir\b.{0,30}quantum|quil\b|eqasm\b|"
    r"equivalence\s+check(?:ing|er)\s+(?:of|for)\s+quantum|quantum\s+decision\s+diagram|qmdd\b|"
    r"formal\s+verification\s+of\s+quantum|quantum\s+programming\s+language|"
    r"mbqc\s+(?:compil|flow)|gflow\b|pauli\s+flow|interferometer\s+decomposition|"
    r"distributed\s+quantum\s+compil|crosstalk[\-\s]aware\s+compil|noise[\-\s]adaptive\s+compil"
    r")",
    re.I,
)

RE_QCOMPUTING = re.compile(
    r"\b(?:"
    r"quantum\s+(?:comput(?:ing|ation|er)|information|algorithm|error\s+correction|circuit|gate|"
    r"processor|hardware|architecture|network|repeater|cryptograph|key\s+distribution|annealing|"
    r"advantage|supremacy|simulation|simulator|walk|fourier\s+transform|phase\s+estimation|"
    r"machine\s+learning|memory|register|tomography|metrology|channel|capacity|complexity|"
    r"supremacy|software|control|advantage|volume|benchmark)|"
    r"qubit|qubits|qudit|qudits|transmon|fluxonium|cat\s+qubit|bosonic\s+code|gkp\s+code|"
    r"surface\s+code|color\s+code|toric\s+code|qldpc|ldpc\s+code|stabilizer\s+(?:code|state|formalism)|"
    r"fault[\-\s]toleran|magic\s+state|mwpm\b|union[\-\s]find\s+decoder|bp[\-\s]osd|erasure\s+(?:qubit|conversion)|"
    r"rydberg\s+(?:atom|array|blockade|gate)|neutral[\-\s]atom\s+(?:quantum|qubit|array|processor)|"
    r"optical\s+tweezer.{0,40}(?:qubit|quantum|rydberg|atom)|"
    r"trapped[\-\s]ion\s+(?:quantum|qubit|processor)|ion[\-\s]trap\s+(?:quantum|qubit)|"
    r"superconducting\s+(?:qubit|circuit|processor|resonator)|circuit\s+qed|cqed\b|"
    r"spin\s+qubit|silicon\s+qubit|nv\s+center|color\s+center.{0,30}qubit|photonic\s+quantum\s+comput|"
    r"boson\s+sampling|majorana\s+(?:qubit|zero\s+mode|fermion)|anyon|"
    r"qaoa\b|vqe\b|qsvt\b|qsp\b|lcu\b|block\s+encoding|trotter|grover|shor'?s\s+algorithm|"
    r"variational\s+quantum|classical\s+shadow|randomized\s+benchmarking|error\s+mitigation|"
    r"entanglement\s+(?:distillation|swapping|purification|witness)|bell\s+(?:state|inequality|test)|"
    r"bqp\b|qma\b|nisq\b|ftqc\b|diamond\s+norm|kraus\s+operator|cptp\b"
    r")",
    re.I,
)

RE_QUANTUM_BROAD = re.compile(
    r"\b(?:"
    r"quantum\s+(?:mechanics|physics|optics|chemistry|field\s+theory|many[\-\s]body|hall|"
    r"electrodynamics|chromodynamics|gravity|thermodynamics|chaos|sensing|dot|well|spin|"
    r"matter|gas|fluid|simulation|phase\s+transition|criticality|dynamics|control|state|"
    r"entanglement|coherence|decoherence|interference|measurement|foundation|walk)|"
    r"schr[oö]dinger|heisenberg\s+(?:model|chain|spin)|hubbard\s+model|ising\s+model|"
    r"tensor\s+network|matrix\s+product\s+state|dmrg\b|peps\b|mera\b|"
    r"cold\s+atom|ultracold\s+atom|bose[\-\s]einstein\s+condensat|optical\s+lattice|"
    r"cavity\s+qed|waveguide\s+qed|lindblad|open\s+quantum\s+system|"
    r"hartree[\-\s]fock|coupled\s+cluster|second\s+quantization|fermion|boson|"
    r"topological\s+(?:order|phase|insulator|superconductor)|spin\s+liquid|kitaev|"
    r"rydberg|alkali\s+atom|rubidium|cesium|strontium|ytterbium|atom\s+optics"
    r")",
    re.I,
)

# Title-anchored quantum/physics stem requirement (prevents abstract-only off-topic bleed!)
RE_TITLE_QUANTUM_STEM = re.compile(
    r"\b(?:"
    r"quantum|qubits?|qudits?|qutrits?|entangle\w*|superconducting|transmon|fluxonium|"
    r"rydberg|neutral[\-\s]atom|optical\s+tweezer|trapped[\-\s]ion|ion\s+trap|"
    r"clifford|pauli|stabilizer|surface\s+code|color\s+code|toric\s+code|qldpc|bosonic\s+code|"
    r"cat\s+qubit|gkp\b|fault[\-\s]toleran\w*|magic\s+state|lattice\s+surgery|"
    r"zx[\-\s]calculus|zh[\-\s]calculus|openqasm|qaoa\b|vqe\b|qsvt\b|toffoli|cnot\b|"
    r"spin[\-\s]qubit|silicon\s+qubit|majorana|anyon|bose[\-\s]einstein|ultracold|cold\s+atom|"
    r"optical\s+lattice|cavity\s+qed|circuit\s+qed|cqed\b|jaynes[\-\s]cummings|"
    r"hamiltonian|hubbard|ising|heisenberg|schr[oö]dinger|dirac|hilbert\s+space|"
    r"tensor\s+network|matrix\s+product\s+state|dmrg\b|lindblad|open\s+quantum|"
    r"photonic\s+(?:graph|cluster|circuit|processor|gate|state)|boson\s+sampling|"
    r"reversible\s+(?:logic|circuit)|povm|bell\s+(?:state|inequality|nonlocality)|"
    r"rubidium|cesium|strontium|ytterbium|dysprosium|alkali\s+atom|nitrogen[\-\s]vacancy|"
    r"silicon\s+carbide.{0,20}spin|color\s+center|cryo[\-\s]cmos.{0,30}qubit"
    r")\b",
    re.I,
)

# Reject non-physics/non-CS off-topic & pseudoscience/crank theses
RE_OFFTOPIC_NEG = re.compile(
    r"\b(?:"
    r"patients?|clinical\s+trial|oncology|carcinoma|tumor|leukemia|cytokine|macrophage|"
    r"nursing|pedagogy|curriculum\s+design|theology|literary\s+criticism|postcolonial|"
    r"feminist\s+theory|sociolog|ethnograph|jurisprudence|accounting|marketing\s+strategy|"
    r"crop\s+yield|soil\s+microbiome|aquaculture|veterinary|dentistry|orthodontic|"
    r"electrophysiol\w*|cytoplasm\w*|stellar\s+activity|exoplanet|astrophysic|plasmoid|"
    r"hydrodynamic|power\s+system|big\s+tech|international\s+system|capitalism|graffiti|"
    r"semiotics|geopolitic|policy\s+analysis|governance|supply\s+chain|cryptocurren|"
    r"consciousness|architecture\s+of\s+mind|human\s+military|human\s+society\s+dominated|"
    r"telepathy|astrology|spirituality|holistic\s+healing|metaphysic\w*\s+consciousness|"
    r"quantum\s+leap\s+in\s+(?:business|management|leadership|education|nursing|law)"
    r")",
    re.I,
)

# Strict License Classification (ZERO NC, ZERO ND in Tier-1/Tier-2!)
RE_LIC_FORBIDDEN = re.compile(
    r"(?:"
    r"by[\-\s_]*nc|non[\-\s]*commercial|noncommercial|"
    r"by[\-\s_]*nd|no[\-\s]*deriv|noderiv|"
    r"all[\-\s]*rights[\-\s]*reserved|restricted|embargo|campus[\-\s]*only|closed|"
    r"copyright\s+protected|proprietary|no\s+reproduction"
    r")",
    re.I,
)

RE_LIC_TIER1 = re.compile(
    r"(?:"
    r"cc[\-\s_]*by(?:[\-\s_]*[1-4]\.0)?(?![\-\s_]*(?:nc|nd|sa))|"
    r"creativecommons\.org/licenses/by/(?:[1-4]\.0)?/?(?:\s|$|\"|')|"
    r"cc0|public[\-\s]*domain|creativecommons\.org/publicdomain|"
    r"\bmit\b|apache[\-\s]*2|bsd[\-\s]*[23]|etalab|odc[\-\s]*by"
    r")",
    re.I,
)

RE_LIC_TIER2_SA = re.compile(
    r"(?:"
    r"cc[\-\s_]*by[\-\s_]*sa|creativecommons\.org/licenses/by-sa|"
    r"hal-authorisation|open[\-\s]*access|other[\-\s]*oa|"
    r"distribution\s+license|academic[\-\s]*open|institutional[\-\s]*oa"
    r")",
    re.I,
)

# Domains known to use Anubis PoW or Cloudflare interactive anti-bot challenges (respect & skip!)
# PLUS non-university self-upload preprint/deposit hosts (prevents Zenodo crank PDFs in L1-C!)
GATED_DOMAINS = (
    "mediatum.ub.tum.de",
    "ora.ox.ac.uk",
    "scholar.colorado.edu",
    "proquest.com",
    "search.proquest.com",
    "ethos.bl.uk",
    "zenodo.org",
    "osf.io",
    "figshare.com",
    "rawdatalibrary.net",
    "researchgate.net",
    "academia.edu",
    "vixra.org",
    "preprints.org",
    "ssrn.com",
)

# Spec §4.3 Top-20 Quantum Universities (OpenAlex Institution IDs + canonical repo tags)
TOP20_INSTITUTIONS: list[tuple[str, str, str]] = [
    ("I98358874", "TU Delft", "tudelft"),
    ("I40347166", "University of Chicago", "uchicago"),
    ("I63966007", "MIT", "mit"),
    ("I136199984", "Harvard University", "harvard"),
    ("I122411786", "Caltech", "caltech"),
    ("I95457486", "UC Berkeley", "ucb"),
    ("I161318765", "UCLA", "ucla"),
    ("I154570441", "UCSB", "ucsb"),
    ("I151746483", "University of Waterloo", "waterloo"),
    ("I35440088", "ETH Zurich", "eth"),
    ("I277688954", "Universite Paris-Saclay", "paris_saclay"),
    ("I32971472", "Yale University", "yale"),
    ("I190249584", "University of Innsbruck", "innsbruck"),
    ("I66946132", "University of Maryland", "umd"),
    ("I170897317", "Duke University", "duke"),
    ("I20089843", "Princeton University", "princeton"),
    ("I135310074", "UW-Madison", "uw_madison"),
    ("I188538660", "CU Boulder", "cu_boulder"),
    ("I241749", "University of Cambridge", "cambridge"),
    ("I79576946", "University of Pennsylvania", "upenn"),
    ("I135117807", "Universite de Sherbrooke", "sherbrooke"),
    ("I129604602", "University of Sydney", "sydney"),
    ("I66862912", "Chalmers University of Technology", "chalmers"),
    ("I62916508", "TU Munich", "tum"),
    ("I8204097", "LMU Munich", "lmu_munich"),
    ("I98677209", "University of Edinburgh", "edinburgh"),
    ("I40120149", "University of Oxford", "oxford"),
    ("I126520041", "USTC", "ustc"),
    ("I99065089", "Tsinghua University", "tsinghua"),
]

# ---------------------------------------------------------------------------
# Priority 1: L1-B Pure-PDF Masterpieces Catalog (Spec §4.2 B1 — Open Access ONLY)
# NO commercial publisher scans (e.g., NO Watrous CUP TQI.pdf, NO Nielsen & Chuang)!
# NO MIT OCW CC-BY-NC-SA in Tier-1/Tier-2!
# ---------------------------------------------------------------------------
L1B_CATALOG: list[dict[str, Any]] = [
    # 1. Daniel Gottesman (UMD / Perimeter) — Brand new 2026 QEC Monograph + FT Principles
    {
        "id": "l1b:gottesman:qeccbook_2026",
        "source_key": "gottesman_qeccbook_2026",
        "author": "Daniel Gottesman",
        "institution": "University of Maryland / Perimeter Institute",
        "title": "Surviving as a Quantum Computer in a Classical World (2026 Edition)",
        "year": 2026,
        "url": "https://www.cs.umd.edu/~dgottesm/QECCbook-2026.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:gottesman:ft_principles",
        "source_key": "gottesman_ft_principles",
        "author": "Daniel Gottesman",
        "institution": "University of Maryland / Perimeter Institute",
        "title": "Principles of Fault-Tolerant Quantum Computation",
        "year": 2024,
        "url": "https://www.cs.umd.edu/~dgottesm/FTPrinciples.pdf",
        "tier": "Tier-L1-QCompilation",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 2. Andrew Childs (UMD CMSC 858Q) — Updated April 2025!
    {
        "id": "l1b:childs:quantum_algorithms_2025",
        "source_key": "childs_qa_2025",
        "author": "Andrew M. Childs",
        "institution": "University of Maryland",
        "title": "Lecture Notes on Quantum Algorithms (CMSC 858Q, 2025)",
        "year": 2025,
        "url": "https://www.cs.umd.edu/~amchilds/qa/qa.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 3. Scott Aaronson (UT Austin) — QIS Lecture Notes 2.0
    {
        "id": "l1b:aaronson:qclec_v2",
        "source_key": "aaronson_qclec",
        "author": "Scott Aaronson",
        "institution": "University of Texas at Austin",
        "title": "Introduction to Quantum Information Science Lecture Notes 2.0",
        "year": 2022,
        "url": "https://www.scottaaronson.com/qclec.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 4. Daniel A. Steck (University of Oregon) — Neutral-Atom & Quantum Optics Goldmine!
    # NOTE: We strictly inspect the license page of Steck PDFs after download; if CC-BY-NC is
    # detected on page 1-3, our OCR post-gate isolates/excludes it from Tier-1/Tier-2 automatically.
    {
        "id": "l1b:steck:quantum_and_atom_optics",
        "source_key": "steck_quantum_optics",
        "author": "Daniel A. Steck",
        "institution": "University of Oregon",
        "title": "Quantum and Atom Optics",
        "year": 2024,
        "url": "https://atomoptics.uoregon.edu/~dsteck/teaching/quantum-optics/quantum-optics-notes.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:steck:rubidium87_data",
        "source_key": "steck_rb87",
        "author": "Daniel A. Steck",
        "institution": "University of Oregon",
        "title": "Rubidium 87 D Line Data",
        "year": 2024,
        "url": "https://steck.us/alkalidata/rubidium87numbers.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:steck:cesium133_data",
        "source_key": "steck_cs133",
        "author": "Daniel A. Steck",
        "institution": "University of Oregon",
        "title": "Cesium D Line Data",
        "year": 2024,
        "url": "https://steck.us/alkalidata/cesiumnumbers.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:steck:rubidium85_data",
        "source_key": "steck_rb85",
        "author": "Daniel A. Steck",
        "institution": "University of Oregon",
        "title": "Rubidium 85 D Line Data",
        "year": 2024,
        "url": "https://steck.us/alkalidata/rubidium85numbers.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:steck:sodium_data",
        "source_key": "steck_na",
        "author": "Daniel A. Steck",
        "institution": "University of Oregon",
        "title": "Sodium D Line Data",
        "year": 2024,
        "url": "https://steck.us/alkalidata/sodiumnumbers.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:tiecke:potassium_data",
        "source_key": "tiecke_potassium",
        "author": "Tobias Tiecke",
        "institution": "University of Amsterdam / Harvard",
        "title": "Properties of Potassium (Alkali Atom Data)",
        "year": 2019,
        "url": "http://www.tobiastiecke.nl/archive/PotassiumProperties.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:gehm:lithium6_data",
        "source_key": "gehm_lithium6",
        "author": "Michael E. Gehm",
        "institution": "North Carolina State University",
        "title": "Properties of 6Li (Alkali Atom Data)",
        "year": 2003,
        "url": "https://jet.physics.ncsu.edu/techdocs/pdf/PropertiesOfLi.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 5. David Tong (Cambridge DAMTP) — All 6 Quantum/Physics Masterpieces
    {
        "id": "l1b:tong:quantum_mechanics",
        "source_key": "tong_qm",
        "author": "David Tong",
        "institution": "University of Cambridge (DAMTP)",
        "title": "Lectures on Quantum Mechanics",
        "year": 2024,
        "url": "https://www.damtp.cam.ac.uk/user/tong/qm/qm.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:tong:applications_of_qm",
        "source_key": "tong_aqm",
        "author": "David Tong",
        "institution": "University of Cambridge (DAMTP)",
        "title": "Lectures on Applications of Quantum Mechanics",
        "year": 2024,
        "url": "https://www.damtp.cam.ac.uk/user/tong/aqm/aqm.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:tong:topics_in_qm",
        "source_key": "tong_topics_qm",
        "author": "David Tong",
        "institution": "University of Cambridge (DAMTP)",
        "title": "Lectures on Topics in Quantum Mechanics",
        "year": 2024,
        "url": "https://davidtong.org/pdfs/teaching/topics-in-quantum-mechanics/topicsinqm.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:tong:quantum_hall_effect",
        "source_key": "tong_qhe",
        "author": "David Tong",
        "institution": "University of Cambridge (DAMTP)",
        "title": "Lectures on the Quantum Hall Effect",
        "year": 2024,
        "url": "https://davidtong.org/pdfs/teaching/quantum-hall-effect/qhe.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:tong:quantum_field_theory",
        "source_key": "tong_qft",
        "author": "David Tong",
        "institution": "University of Cambridge (DAMTP)",
        "title": "Lectures on Quantum Field Theory",
        "year": 2024,
        "url": "https://davidtong.org/pdfs/teaching/quantum-field-theory/qft.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:tong:statistical_physics",
        "source_key": "tong_statphys",
        "author": "David Tong",
        "institution": "University of Cambridge (DAMTP)",
        "title": "Lectures on Statistical Physics",
        "year": 2024,
        "url": "https://www.damtp.cam.ac.uk/user/tong/statphys/sp.pdf",
        "tier": "Tier-L1-Quantum",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 6. John Preskill (Caltech Ph219/CS219 Ch. 1–10 + Special Chapters, incl. 2025 & 2026 updates!)
    {
        "id": "l1b:preskill:ph219_ch1",
        "source_key": "preskill_ch1",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 1: Introduction and Overview",
        "year": 1998,
        "url": "http://www.preskill.caltech.edu/ph229/notes/chap1.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch2",
        "source_key": "preskill_ch2",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 2: Foundations I (States and Ensembles)",
        "year": 2015,
        "url": "http://www.preskill.caltech.edu/ph219/chap2_15.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch3",
        "source_key": "preskill_ch3",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 3: Foundations II (Measurement and Evolution)",
        "year": 2015,
        "url": "http://www.preskill.caltech.edu/ph219/chap3_15.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch4",
        "source_key": "preskill_ch4",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 4: Quantum Entanglement",
        "year": 2001,
        "url": "http://www.preskill.caltech.edu/ph229/notes/chap4_01.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch5",
        "source_key": "preskill_ch5",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 5: Quantum Information Theory",
        "year": 2015,
        "url": "http://www.preskill.caltech.edu/ph219/chap5_15.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch6",
        "source_key": "preskill_ch6",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 6: Quantum Computation (2022)",
        "year": 2022,
        "url": "http://www.preskill.caltech.edu/ph219/chap6_20_6A_2022.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch7",
        "source_key": "preskill_ch7",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 7: Quantum Error Correction (2026)",
        "year": 2026,
        "url": "http://www.preskill.caltech.edu/ph219/chap7_26_6A.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch9_topological",
        "source_key": "preskill_ch9_topological",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 9: Topological Quantum Computation",
        "year": 2004,
        "url": "http://www.preskill.caltech.edu/ph219/topological.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_ch10_2025",
        "source_key": "preskill_ch10_2025",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Quantum Computation Chapter 10: Quantum Shannon Theory (2025)",
        "year": 2025,
        "url": "http://www.preskill.caltech.edu/ph219/chap10_6A_2025.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_fault_tolerance",
        "source_key": "preskill_ft",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on Fault-Tolerant Quantum Computation",
        "year": 2011,
        "url": "http://www.preskill.caltech.edu/ph219/fault-tolerance-2011.pdf",
        "tier": "Tier-L1-QCompilation",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_one_way",
        "source_key": "preskill_one_way",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on Measurement-Based (One-Way) Quantum Computation",
        "year": 2017,
        "url": "http://www.preskill.caltech.edu/ph219/one-way-feb2017.pdf",
        "tier": "Tier-L1-QCompilation",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_majorana",
        "source_key": "preskill_majorana",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on Majorana Fermions and Topological Qubits",
        "year": 2018,
        "url": "http://www.preskill.caltech.edu/ph219/majorana-4jun2018.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_hsp",
        "source_key": "preskill_hsp",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on the Hidden Subgroup Problem",
        "year": 2009,
        "url": "http://www.preskill.caltech.edu/ph219/hidden-subgroup-02feb2009.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_nonabelian_hsp",
        "source_key": "preskill_nonabelian_hsp",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on the Non-Abelian Hidden Subgroup Problem",
        "year": 2009,
        "url": "http://www.preskill.caltech.edu/ph219/nonabelian-HSP-9feb2009.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_searching",
        "source_key": "preskill_searching",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on Quantum Searching",
        "year": 2009,
        "url": "http://www.preskill.caltech.edu/ph219/quantum-searching-11feb2009.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:preskill:ph219_lower_bounds",
        "source_key": "preskill_lower_bounds",
        "author": "John Preskill",
        "institution": "Caltech",
        "title": "Ph219/CS219 Notes on Quantum Query Lower Bounds",
        "year": 2009,
        "url": "http://www.preskill.caltech.edu/ph219/quantum-lower-bounds-18feb2009.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 7. John Watrous (UWaterloo CS 766 / QIC 890) — PUBLIC COURSE LECTURE NOTES ONLY (NOT CUP book!)
    {
        "id": "l1b:watrous:cs766_qit_notes",
        "source_key": "watrous_qit_notes",
        "author": "John Watrous",
        "institution": "University of Waterloo (IQC)",
        "title": "CS 766 / QIC 890 Theory of Quantum Information Lecture Notes",
        "year": 2011,
        "url": "https://cs.uwaterloo.ca/~watrous/QIT-notes/QIT-notes.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    # 8. Umesh Vazirani (UC Berkeley CS 191 / CS 294) — Open Course Notes
    {
        "id": "l1b:vazirani:cs191_notes",
        "source_key": "vazirani_cs191",
        "author": "Umesh Vazirani",
        "institution": "UC Berkeley",
        "title": "CS 191 Quantum Mechanics and Quantum Computation Lecture Notes",
        "year": 2019,
        "url": "https://people.eecs.berkeley.edu/~vazirani/f19quantum/notes/191.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
    {
        "id": "l1b:vazirani_vidick:qcomp_notes",
        "source_key": "vazirani_vidick",
        "author": "Umesh Vazirani and Thomas Vidick",
        "institution": "UC Berkeley / Caltech",
        "title": "Quantum Computation Lecture Notes (CS 191 / 294)",
        "year": 2019,
        "url": "https://people.eecs.berkeley.edu/~vazirani/f19quantum/notes/vidick.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    },
]

# Append Ryan O'Donnell CMU 15-859BB Lectures 01..26
for _lec in range(1, 27):
    L1B_CATALOG.append({
        "id": f"l1b:odonnell:cmu15859bb_lec{_lec:02d}",
        "source_key": f"odonnell_lec{_lec:02d}",
        "author": "Ryan O'Donnell",
        "institution": "Carnegie Mellon University",
        "title": f"CMU 15-859BB Quantum Computation and Quantum Information Lecture {_lec:02d}",
        "year": 2015,
        "url": f"https://www.cs.cmu.edu/~odonnell/quantum15/lecture{_lec:02d}.pdf",
        "tier": "Tier-L1-QComputing",
        "license_raw": "academic-open-lecture-notes",
        "license_tier": "tier2_research_sa",
    })


# ---------------------------------------------------------------------------
# Helpers: Normalization, Classification, License & Dedup
# ---------------------------------------------------------------------------
def normalize_title(title: str) -> str:
    s = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def extract_lastname(author: str) -> str:
    if not author:
        return ""
    a = unicodedata.normalize("NFKD", author).encode("ascii", "ignore").decode("ascii").strip()
    if "," in a:
        part = a.split(",", 1)[0].strip()
    else:
        toks = [t for t in re.split(r"\s+", a) if t]
        part = toks[-1] if toks else ""
    return re.sub(r"[^a-z]", "", part.lower())


def classify_concentric_tier(title: str, abstract: str = "", subjects: str = "") -> str | None:
    """Strict Spec §4.1 top-down mutually-exclusive 3-concentric-circle classifier (title-anchored purity!)."""
    blob = f"{title}\n{subjects}\n{abstract}"
    if RE_OFFTOPIC_NEG.search(title):
        return None
    if not RE_TITLE_QUANTUM_STEM.search(title):
        return None
    if RE_OFFTOPIC_NEG.search(blob) and not RE_QCOMPILATION.search(title) and not RE_QCOMPUTING.search(title):
        return None
    if RE_QCOMPILATION.search(blob):
        return "Tier-L1-QCompilation"
    if RE_QCOMPUTING.search(blob):
        return "Tier-L1-QComputing"
    if RE_QUANTUM_BROAD.search(blob):
        return "Tier-L1-Quantum"
    return None


def classify_license(lic_str: str, repo: str, is_explicit_oa: bool = False) -> tuple[str | None, str]:
    """Return (license_tier, license_raw) or (None, reject_reason) if NC/ND/closed."""
    s = (lic_str or "").strip()
    if s and RE_LIC_FORBIDDEN.search(s):
        return None, f"forbidden_license:{s[:60]}"
    if s and RE_LIC_TIER1.search(s):
        norm = s.lower()
        if "cc0" in norm or "public" in norm:
            return "tier1_permissive", "cc0-1.0"
        if "4.0" in norm:
            return "tier1_permissive", "cc-by-4.0"
        if "3.0" in norm:
            return "tier1_permissive", "cc-by-3.0"
        return "tier1_permissive", "cc-by"
    if s and RE_LIC_TIER2_SA.search(s):
        if "by-sa" in s.lower() or "by_sa" in s.lower():
            return "tier2_research_sa", "cc-by-sa-4.0"
        return "tier2_research_sa", f"oa-thesis:{repo}"
    if is_explicit_oa:
        return "tier2_research_sa", f"oa-thesis:{repo}"
    return None, "missing_oa_license"


def is_gated_url(url: str) -> bool:
    u = (url or "").lower()
    return any(dom in u for dom in GATED_DOMAINS)


def make_ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def http_get_json(url: str, data: bytes | None = None, headers: dict[str, str] | None = None, timeout: int = 20) -> Any:
    hdrs = {"User-Agent": UA, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=make_ssl_ctx()) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


def http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=make_ssl_ctx()) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


def download_pdf_verified(url: str, dest: Path, min_bytes: int = 15_000, max_bytes: int = 120_000_000) -> tuple[bool, str, int]:
    """Download a PDF, strictly verifying `%PDF-` magic header and rejecting HTML/anti-bot gates."""
    if is_gated_url(url):
        return False, "gated_domain_skipped", 0
    if dest.exists() and dest.stat().st_size >= min_bytes:
        with open(dest, "rb") as f:
            hdr = f.read(8)
        if hdr.startswith(b"%PDF-"):
            return True, "cached", dest.stat().st_size
        dest.unlink(missing_ok=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pdf.part")
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=45, context=make_ssl_ctx()) as resp:
            ct = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ct:
                return False, "html_instead_of_pdf", 0
            cl_str = resp.headers.get("Content-Length")
            if cl_str and cl_str.isdigit() and int(cl_str) > max_bytes:
                return False, f"too_large:{int(cl_str)}", 0
            first_chunk = resp.read(65536)
            if not first_chunk.startswith(b"%PDF-"):
                # Could be a bot challenge / login redirect / HTML error page
                return False, "not_pdf_magic", 0
            total = len(first_chunk)
            with open(tmp, "wb") as fout:
                fout.write(first_chunk)
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        tmp.unlink(missing_ok=True)
                        return False, f"exceeded_max_bytes:{total}", 0
                    fout.write(chunk)
        if total < min_bytes:
            tmp.unlink(missing_ok=True)
            return False, f"too_small:{total}", 0
        tmp.replace(dest)
        return True, "ok", total
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return False, f"http_{e.code}", 0
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return False, f"err:{type(e).__name__}", 0


# ---------------------------------------------------------------------------
# L1-A arXiv Dedup Index Loader
# ---------------------------------------------------------------------------
class ArxivDedupIndex:
    def __init__(self, index_paths: list[Path]) -> None:
        self.norm_titles: set[str] = set()
        self.title_lastnames: set[str] = set()
        self.arxiv_ids: set[str] = set()
        for p in index_paths:
            if not p.exists():
                continue
            if p.suffix == ".jsonl":
                with open(p, "r", encoding="utf-8") as f:
                    for ln in f:
                        if not ln.strip():
                            continue
                        rec = json.loads(ln)
                        nt = rec.get("norm_title") or normalize_title(rec.get("title", ""))
                        if len(nt) >= 24:
                            self.norm_titles.add(nt)
                        ln_name = rec.get("author_lastname") or extract_lastname(rec.get("author", ""))
                        if nt and ln_name:
                            self.title_lastnames.add(f"{nt}||{ln_name}")
                        aid = rec.get("arxiv_id")
                        if aid:
                            self.arxiv_ids.add(re.sub(r"v\d+$", "", str(aid).lower()))
            else:
                data = json.loads(p.read_text(encoding="utf-8"))
                for t in data.get("norm_titles", []):
                    if len(t) >= 24:
                        self.norm_titles.add(t)
                for tl in data.get("title_lastnames", []):
                    self.title_lastnames.add(tl)
                for aid in data.get("arxiv_ids", []):
                    self.arxiv_ids.add(re.sub(r"v\d+$", "", str(aid).lower()))

    def is_on_arxiv(self, title: str, author: str = "", arxiv_id: str | None = None) -> bool:
        if arxiv_id:
            clean_id = re.sub(r"v\d+$", "", str(arxiv_id).lower().replace("arxiv:", "").strip())
            if clean_id in self.arxiv_ids or re.match(r"^\d{4}\.\d{4,5}$", clean_id):
                return True
        nt = normalize_title(title)
        if not nt:
            return False
        ln = extract_lastname(author)
        if ln and f"{nt}||{ln}" in self.title_lastnames:
            return True
        if len(nt) >= 32 and nt in self.norm_titles:
            return True
        return False


# ---------------------------------------------------------------------------
# L1-C Harvesters: HAL Thèses, Knowledge@UChicago, OpenAlex (Top-20 + Global),
# UC eScholarship GraphQL, ETH/DASH/Yale/Innsbruck OAI-PMH, OpenAIRE
# ---------------------------------------------------------------------------
def harvest_hal_theses(min_year: int = 2018, max_year: int = 2026, max_rows: int = 1500) -> list[dict[str, Any]]:
    """Harvest OA PhD theses from HAL Thèses (Paris-Saclay, Pasqal, Inria, CNRS, Sorbonne, Grenoble)."""
    queries = [
        'docType_s:THESE AND fileMain_s:* AND ("quantum compilation" OR "quantum compiler" OR "quantum circuit" OR "zx-calculus" OR "qubit routing" OR "qubit mapping" OR "clifford+t" OR "surface code" OR "fault-tolerant quantum")',
        'docType_s:THESE AND fileMain_s:* AND ("quantum computing" OR "quantum computer" OR "quantum error correction" OR "quantum algorithm" OR "superconducting qubit" OR "cat qubit" OR "neutral atom" OR "rydberg" OR "trapped ion" OR "photonic quantum")',
        'docType_s:THESE AND fileMain_s:* AND ("quantum optics" OR "quantum simulation" OR "cold atoms" OR "optical tweezers" OR "spin qubit" OR "tensor network" OR "quantum information" OR "quantum cryptography")',
    ]
    seen_ids: set[str] = set()
    items: list[dict[str, Any]] = []
    for q in queries:
        start = 0
        while start < max_rows:
            params = {
                "q": q,
                "fq": f"producedDateY_i:[{min_year} TO {max_year}]",
                "fl": "halId_s,title_s,en_title_s,abstract_s,en_abstract_s,authFullName_s,producedDateY_i,fileMain_s,licence_s,language_s,arxivId_s,instStructName_s,keyword_s",
                "rows": "100",
                "start": str(start),
                "sort": "producedDateY_i desc",
                "wt": "json",
            }
            url = "https://api.archives-ouvertes.fr/search/?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=25)
            except Exception as e:
                print(f"  [HAL-WARN] start={start}: {e}", flush=True)
                break
            docs = data.get("response", {}).get("docs", [])
            if not docs:
                break
            for d in docs:
                hid = d.get("halId_s")
                if not hid or hid in seen_ids:
                    continue
                seen_ids.add(hid)
                pdf_url = d.get("fileMain_s", "")
                if not pdf_url or not pdf_url.startswith("http"):
                    continue
                langs = d.get("language_s") or []
                lang = "en" if "en" in langs else (langs[0] if langs else "en")
                # Prioritize English theses (and keep French only if high-priority quantum compilation)
                title = (d.get("en_title_s") or d.get("title_s") or [""])[0]
                abstract = (d.get("en_abstract_s") or d.get("abstract_s") or [""])[0]
                kws = " ".join(d.get("keyword_s") or [])
                tier = classify_concentric_tier(title, abstract, kws)
                if not tier:
                    continue
                if lang != "en" and tier != "Tier-L1-QCompilation":
                    continue
                lic_raw_in = d.get("licence_s") or ""
                if isinstance(lic_raw_in, list):
                    lic_raw_in = " ".join(lic_raw_in)
                lic_tier, lic_raw = classify_license(lic_raw_in, "hal_theses", is_explicit_oa=True)
                if not lic_tier:
                    continue
                authors = d.get("authFullName_s") or []
                author = authors[0] if authors else ""
                insts = d.get("instStructName_s") or []
                inst = insts[0] if insts else "HAL Theses France"
                items.append({
                    "id": f"thesis:hal:{hid}",
                    "repo": "hal_theses",
                    "repo_id": hid,
                    "title": title.strip(),
                    "author": author.strip(),
                    "institution": inst.strip(),
                    "year": int(d.get("producedDateY_i") or 0),
                    "language": lang,
                    "tier": tier,
                    "license_tier": lic_tier,
                    "license_raw": lic_raw,
                    "pdf_url": pdf_url,
                    "arxiv_id": d.get("arxivId_s") or None,
                    "is_top20": any(k in inst.lower() for k in ("saclay", "inria", "cnrs", "sorbonne", "optique", "grenoble", "ens", "polytechnique")),
                })
            start += len(docs)
            if start >= data.get("response", {}).get("numFound", 0):
                break
            time.sleep(0.25)
    print(f"[HARVEST-HAL] collected {len(items)} clean OA theses", flush=True)
    return items


def harvest_uchicago(min_year: int = 2018, max_year: int = 2026) -> list[dict[str, Any]]:
    """Harvest OA PhD dissertations from Knowledge@UChicago (EPiQC / Chong / Bernien / Schuster / Jiang)."""
    queries = [
        'quantum AND (compiler OR compilation OR circuit OR qubit OR "error correction" OR rydberg OR superconducting OR fluxonium OR transmon OR bosonic)',
        '"quantum computing" OR "quantum information" OR "quantum optics" OR "neutral atom"',
    ]
    seen_ids: set[str] = set()
    items: list[dict[str, Any]] = []
    for q in queries:
        for page in range(1, 15):
            params = {"q": q, "size": "50", "page": str(page), "sort": "newest"}
            url = "https://knowledge.uchicago.edu/api/records?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=25)
            except Exception as e:
                print(f"  [UCHI-WARN] page={page}: {e}", flush=True)
                break
            hits = data.get("hits", {}).get("hits", [])
            if not hits:
                break
            for h in hits:
                rid = h.get("id")
                if not rid or rid in seen_ids:
                    continue
                seen_ids.add(rid)
                md = h.get("metadata", {})
                rtype = (md.get("resource_type") or {}).get("id", "")
                if "dissertation" not in rtype and "thesis" not in rtype:
                    continue
                pub_date = str(md.get("publication_date") or "")
                m_yr = re.search(r"(19|20)\d{2}", pub_date)
                yr = int(m_yr.group(0)) if m_yr else 0
                if yr and (yr < min_year or yr > max_year):
                    continue
                # Check files (publicly enabled PDF)
                files_info = h.get("files") or {}
                if not files_info.get("enabled"):
                    continue
                entries = files_info.get("entries") or {}
                pdf_key = None
                for fn, finfo in entries.items():
                    if fn.lower().endswith(".pdf"):
                        pdf_key = fn
                        break
                if not pdf_key:
                    continue
                # Check rights strictly (reject any NC/ND!)
                rights = md.get("rights") or []
                lic_texts = []
                for r in rights:
                    lic_texts.append(str(r.get("id") or ""))
                    t = r.get("title")
                    if isinstance(t, dict):
                        lic_texts.append(str(t.get("en") or ""))
                    elif isinstance(t, str):
                        lic_texts.append(t)
                lic_joined = " ; ".join(x for x in lic_texts if x)
                lic_tier, lic_raw = classify_license(lic_joined, "uchicago", is_explicit_oa=True)
                if not lic_tier:
                    continue
                title = (md.get("title") or "").strip()
                desc = (md.get("description") or "").strip()
                tier = classify_concentric_tier(title, desc)
                if not tier:
                    continue
                creators = md.get("creators") or []
                author = ""
                if creators:
                    po = creators[0].get("person_or_org") or {}
                    author = po.get("name") or f"{po.get('given_name','')} {po.get('family_name','')}".strip()
                pdf_url = f"https://knowledge.uchicago.edu/records/{rid}/files/{urllib.parse.quote(pdf_key)}?download=1"
                items.append({
                    "id": f"thesis:uchicago:{rid}",
                    "repo": "uchicago",
                    "repo_id": rid,
                    "title": title,
                    "author": author.strip(),
                    "institution": "University of Chicago",
                    "year": yr,
                    "language": "en",
                    "tier": tier,
                    "license_tier": lic_tier,
                    "license_raw": lic_raw,
                    "pdf_url": pdf_url,
                    "arxiv_id": None,
                    "is_top20": True,
                })
            if len(hits) < 50:
                break
            time.sleep(0.3)
    print(f"[HARVEST-UCHICAGO] collected {len(items)} clean OA dissertations", flush=True)
    return items


def harvest_openalex_theses(min_year: int = 2019, max_year: int = 2026, tier_m_scale: bool = False) -> list[dict[str, Any]]:
    """Harvest OA PhD dissertations from OpenAlex across Spec §4.3 Top-20 institutions + title-anchored global queries."""
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def process_work(w: dict[str, Any], forced_inst: str | None = None, forced_repo: str | None = None, is_top20: bool = False) -> None:
        wid = (w.get("id") or "").split("/")[-1]
        if not wid or wid in seen_ids:
            return
        seen_ids.add(wid)
        title = (w.get("title") or "").strip()
        if not title or len(title) < 15:
            return
        lang = (w.get("language") or "en").lower()
        if lang not in ("en", "zh", ""):
            return
        # Check if work is also on arXiv (via locations or ids) -> skip to obey L1-A priority!
        arxiv_id = None
        for loc in (w.get("locations") or []):
            src = (loc.get("source") or {}).get("display_name") or ""
            lurl = (loc.get("landing_page_url") or "") + " " + (loc.get("pdf_url") or "")
            if "arxiv.org" in lurl.lower() or "arxiv" in src.lower():
                m = re.search(r"(\d{4}\.\d{4,5})", lurl)
                arxiv_id = m.group(1) if m else "arxiv_loc"
                break
        # Find best non-gated direct PDF URL & verify license across OA locations
        pdf_url = None
        best_lic = ""
        best_repo = forced_repo or "openalex_oa"
        candidate_locs = []
        if w.get("best_oa_location"):
            candidate_locs.append(w["best_oa_location"])
        candidate_locs.extend(w.get("locations") or [])
        for loc in candidate_locs:
            if not loc or not loc.get("is_oa"):
                continue
            pu = loc.get("pdf_url") or ""
            if not pu or not pu.startswith("http") or is_gated_url(pu):
                continue
            if "arxiv.org" in pu.lower():
                continue
            lic = loc.get("license") or ""
            if lic and RE_LIC_FORBIDDEN.search(lic):
                # Hard reject NC/ND
                return
            pdf_url = pu
            best_lic = lic
            dom = urllib.parse.urlparse(pu).netloc.lower()
            if "tudelft" in dom: best_repo = "tudelft"
            elif "mit.edu" in dom: best_repo = "mit_dspace"
            elif "harvard.edu" in dom: best_repo = "harvard_dash"
            elif "caltech.edu" in dom: best_repo = "caltechthesis"
            elif "escholarship.org" in dom: best_repo = "uc_escholarship"
            elif "uwaterloo.ca" in dom: best_repo = "uwspace"
            elif "ethz.ch" in dom: best_repo = "eth"
            elif "hal.science" in dom or "archives-ouvertes" in dom: best_repo = "hal_theses"
            elif "yale.edu" in dom: best_repo = "elischolar_yale"
            elif "uibk.ac.at" in dom: best_repo = "innsbruck"
            elif "umd.edu" in dom: best_repo = "drum_umd"
            elif "duke.edu" in dom: best_repo = "dukespace"
            elif "princeton.edu" in dom: best_repo = "princeton"
            elif "wisconsin.edu" in dom: best_repo = "uw_madison"
            elif "cam.ac.uk" in dom: best_repo = "cambridge_apollo"
            elif "upenn.edu" in dom: best_repo = "upenn"
            elif "usherbrooke.ca" in dom: best_repo = "sherbrooke"
            elif "sydney.edu.au" in dom: best_repo = "sydney"
            elif "chalmers.se" in dom: best_repo = "chalmers"
            elif "uni-muenchen.de" in dom: best_repo = "lmu_munich"
            elif "ed.ac.uk" in dom: best_repo = "edinburgh"
            elif "uchicago.edu" in dom: best_repo = "uchicago"
            else:
                best_repo = dom.split(":")[0].replace("www.", "")
            break
        if not pdf_url:
            return
        lic_tier, lic_raw = classify_license(best_lic, best_repo, is_explicit_oa=True)
        if not lic_tier:
            return
        # Reconstruct abstract from OpenAlex inverted index if available
        inv = w.get("abstract_inverted_index") or {}
        abstract = ""
        if inv:
            pos_words = []
            for word, positions in inv.items():
                for pos in positions:
                    pos_words.append((pos, word))
            pos_words.sort()
            abstract = " ".join(wd for _, wd in pos_words[:400])
        concepts = " ".join(c.get("display_name", "") for c in (w.get("concepts") or [])[:8])
        tier = classify_concentric_tier(title, abstract, concepts)
        if not tier:
            return
        auths = w.get("authorships") or []
        author = ""
        inst = forced_inst or ""
        if auths:
            author = (auths[0].get("author") or {}).get("display_name") or ""
            if not inst:
                insts = auths[0].get("institutions") or []
                if insts:
                    inst = insts[0].get("display_name") or ""
        yr = int(w.get("publication_year") or 0)
        items.append({
            "id": f"thesis:{best_repo}:{wid}",
            "repo": best_repo,
            "repo_id": wid,
            "title": title,
            "author": author.strip(),
            "institution": inst.strip() or best_repo,
            "year": yr,
            "language": lang or "en",
            "tier": tier,
            "license_tier": lic_tier,
            "license_raw": lic_raw,
            "pdf_url": pdf_url,
            "arxiv_id": arxiv_id,
            "is_top20": is_top20 or best_repo in {
                "tudelft", "mit_dspace", "harvard_dash", "caltechthesis", "uc_escholarship",
                "uwspace", "eth", "hal_theses", "elischolar_yale", "innsbruck", "drum_umd",
                "dukespace", "princeton", "uw_madison", "cambridge_apollo", "upenn",
                "sherbrooke", "sydney", "chalmers", "lmu_munich", "edinburgh", "uchicago",
            },
        })

    # 1. Global targeted searches across all OA dissertations — high density compilation & QC
    global_searches = [
        "quantum compiler OR quantum compilation OR qubit routing OR qubit mapping OR zx-calculus",
        "quantum circuit synthesis OR quantum circuit optimization OR Clifford+T OR lattice surgery",
        "quantum error correction OR surface code OR qLDPC OR stabilizer code OR fault-tolerant quantum",
        "neutral atom quantum OR Rydberg array OR optical tweezers qubit OR trapped ion quantum",
        "superconducting qubit OR transmon OR fluxonium OR cat qubit OR bosonic quantum",
        "quantum algorithms OR quantum simulation OR QAOA OR VQE OR quantum information theory",
    ]
    max_g_pages = 8 if tier_m_scale else 4
    for sq in global_searches:
        for page in range(1, max_g_pages + 1):
            params = {
                "filter": f"type:dissertation,is_oa:true,publication_year:{min_year}-{max_year}",
                "search": sq,
                "per-page": "100",
                "page": str(page),
                "sort": "publication_year:desc",
            }
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=25)
            except Exception as e:
                print(f"  [OA-GLOBAL-WARN] {sq[:30]} p={page}: {e}", flush=True)
                break
            res = data.get("results") or []
            if not res:
                break
            for w in res:
                process_work(w)
            if len(res) < 100:
                break
            time.sleep(0.18)

    # 1b. Title-anchored OpenAlex OA dissertation sweep (guarantees 100% quantum titles, scales cleanly to 3,000+!)
    if tier_m_scale:
        title_terms = [
            "quantum compiler", "quantum compilation", "quantum circuit", "qubit",
            "quantum error correction", "fault-tolerant quantum", "stabilizer", "surface code",
            "rydberg", "neutral atom", "trapped ion", "superconducting qubit", "transmon",
            "fluxonium", "spin qubit", "quantum computing", "quantum computation",
            "quantum algorithm", "quantum simulation", "quantum information", "quantum optics",
            "tensor network", "optical lattice", "ultracold", "entanglement",
        ]
        for term in title_terms:
            max_tp = 12 if term in ("quantum computing", "quantum computation", "qubit", "quantum circuit", "quantum optics", "entanglement") else 5
            for page in range(1, max_tp + 1):
                params = {
                    "filter": f"type:dissertation,is_oa:true,publication_year:{min_year}-{max_year},title.search:{term}",
                    "per-page": "100",
                    "page": str(page),
                    "sort": "publication_year:desc",
                }
                url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
                try:
                    data = http_get_json(url, timeout=25)
                except Exception as e:
                    print(f"  [OA-TITLE-WARN] {term} p={page}: {e}", flush=True)
                    break
                res = data.get("results") or []
                if not res:
                    break
                for w in res:
                    process_work(w)
                if len(res) < 100:
                    break
                time.sleep(0.15)

    # 2. Institution-targeted queries for Spec §4.3 Top-20 Quantum Universities (batches of 5 institutions)
    for i in range(0, len(TOP20_INSTITUTIONS), 5):
        grp = TOP20_INSTITUTIONS[i : i + 5]
        ror_pipe = "|".join(x[0] for x in grp)
        for page in range(1, 5):
            params = {
                "filter": f"type:dissertation,is_oa:true,publication_year:{min_year}-{max_year},authorships.institutions.id:{ror_pipe}",
                "search": "quantum OR qubit OR rydberg OR superconducting OR transmon OR entanglement",
                "per-page": "100",
                "page": str(page),
                "sort": "publication_year:desc",
            }
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=25)
            except Exception as e:
                print(f"  [OA-TOP20-WARN] grp={i} p={page}: {e}", flush=True)
                break
            res = data.get("results") or []
            if not res:
                break
            for w in res:
                process_work(w, is_top20=True)
            if len(res) < 100:
                break
            time.sleep(0.2)

    print(f"[HARVEST-OPENALEX] collected {len(items)} clean OA dissertations", flush=True)
    return items


def harvest_escholarship_uc(min_year: int = 2019, max_year: int = 2026) -> list[dict[str, Any]]:
    """Harvest UC Berkeley / UCLA / UCSB electronic theses & dissertations via eScholarship GraphQL."""
    items: list[dict[str, Any]] = []
    # Unit IDs for UC ETD collections (UCB, UCLA, UCSB)
    units = [("ucb", "UC Berkeley"), ("ucla", "UCLA"), ("ucsb", "UCSB")]
    for uid, uname in units:
        cursor = None
        fetched_pages = 0
        while fetched_pages < 8:
            after_arg = f', after: "{cursor}"' if cursor else ""
            q = (
                f'{{ unit(id: "{uid}") {{ items(first: 100{after_arg}, genre: "dissertation") {{ '
                f'more cursor nodes {{ id title published pdfLink rights authors {{ nodes {{ name }} }} abstract }} }} }} }}'
            )
            try:
                data = http_get_json(
                    "https://escholarship.org/graphql",
                    data=json.dumps({"query": q}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    timeout=20,
                )
            except Exception as e:
                print(f"  [ESCHOL-WARN] {uid}: {e}", flush=True)
                break
            u_items = ((data.get("data") or {}).get("unit") or {}).get("items") or {}
            nodes = u_items.get("nodes") or []
            if not nodes:
                break
            for n in nodes:
                pub = str(n.get("published") or "")
                m = re.search(r"(19|20)\d{2}", pub)
                yr = int(m.group(0)) if m else 0
                if yr and yr < min_year:
                    fetched_pages = 999
                    break
                if yr and yr > max_year:
                    continue
                pdf_url = n.get("pdfLink") or ""
                if not pdf_url:
                    continue
                lic_tier, lic_raw = classify_license(str(n.get("rights") or ""), "uc_escholarship", is_explicit_oa=True)
                if not lic_tier:
                    continue
                title = (n.get("title") or "").strip()
                abstract = (n.get("abstract") or "").strip()
                tier = classify_concentric_tier(title, abstract)
                if not tier:
                    continue
                anodes = (n.get("authors") or {}).get("nodes") or []
                author = anodes[0].get("name", "") if anodes else ""
                nid = str(n.get("id") or "").split("/")[-1]
                items.append({
                    "id": f"thesis:uc_escholarship:{nid}",
                    "repo": "uc_escholarship",
                    "repo_id": nid,
                    "title": title,
                    "author": author.strip(),
                    "institution": uname,
                    "year": yr,
                    "language": "en",
                    "tier": tier,
                    "license_tier": lic_tier,
                    "license_raw": lic_raw,
                    "pdf_url": pdf_url,
                    "arxiv_id": None,
                    "is_top20": True,
                })
            if not u_items.get("more"):
                break
            cursor = u_items.get("cursor")
            fetched_pages += 1
            time.sleep(0.25)
    print(f"[HARVEST-ESCHOLARSHIP] collected {len(items)} UC OA dissertations", flush=True)
    return items


def harvest_oai_pmh_recent(
    repo_key: str,
    institution: str,
    oai_base: str,
    from_date: str = "2023-01-01",
    max_pages: int = 12,
    set_spec: str | None = None,
) -> list[dict[str, Any]]:
    """Polite OAI-PMH harvester for ETH Research Collection / Harvard DASH / EliScholar Yale / ULB Innsbruck."""
    items: list[dict[str, Any]] = []
    token = None
    ns = {
        "oai": "http://www.openarchives.org/OAI/2.0/",
        "dc": "http://purl.org/dc/elements/1.1/",
    }
    for page in range(max_pages):
        if token:
            url = f"{oai_base}?verb=ListRecords&resumptionToken={urllib.parse.quote(token)}"
        else:
            params = {"verb": "ListRecords", "metadataPrefix": "oai_dc", "from": from_date}
            if set_spec:
                params["set"] = set_spec
            url = f"{oai_base}?{urllib.parse.urlencode(params)}"
        try:
            xml_txt = http_get_text(url, timeout=25)
            root = ET.fromstring(xml_txt)
        except Exception as e:
            print(f"  [OAI-WARN] {repo_key} p={page}: {e}", flush=True)
            break
        records = root.findall(".//oai:record", ns)
        if not records:
            break
        for rec in records:
            hdr = rec.find("oai:header", ns)
            if hdr is None or hdr.attrib.get("status") == "deleted":
                continue
            oai_id = (hdr.findtext("oai:identifier", "", ns) or "").strip()
            dc_titles = [e.text.strip() for e in rec.findall(".//dc:title", ns) if e.text]
            dc_types = [e.text.strip().lower() for e in rec.findall(".//dc:type", ns) if e.text]
            if dc_types and not any(k in " ".join(dc_types) for k in ("thesis", "dissertation", "doctoral", "phd", "hochschulschrift")):
                continue
            title = dc_titles[0] if dc_titles else ""
            if not title:
                continue
            descs = " ".join(e.text.strip() for e in rec.findall(".//dc:description", ns) if e.text)
            subjs = " ".join(e.text.strip() for e in rec.findall(".//dc:subject", ns) if e.text)
            tier = classify_concentric_tier(title, descs, subjs)
            if not tier:
                continue
            rights = " ; ".join(e.text.strip() for e in rec.findall(".//dc:rights", ns) if e.text)
            lic_tier, lic_raw = classify_license(rights, repo_key, is_explicit_oa=True)
            if not lic_tier:
                continue
            idents = [e.text.strip() for e in rec.findall(".//dc:identifier", ns) if e.text]
            pdf_url = None
            for idv in idents:
                if idv.startswith("http") and (".pdf" in idv.lower() or "bitstream" in idv.lower() or "viewcontent.cgi" in idv.lower() or "download" in idv.lower()):
                    pdf_url = idv
                    break
            if not pdf_url or is_gated_url(pdf_url):
                continue
            dates = " ".join(e.text.strip() for e in rec.findall(".//dc:date", ns) if e.text)
            m_yr = re.search(r"(20[12]\d)", dates)
            yr = int(m_yr.group(1)) if m_yr else 0
            creators = [e.text.strip() for e in rec.findall(".//dc:creator", ns) if e.text]
            author = creators[0] if creators else ""
            short_id = hashlib.md5(oai_id.encode("utf-8")).hexdigest()[:12]
            items.append({
                "id": f"thesis:{repo_key}:{short_id}",
                "repo": repo_key,
                "repo_id": oai_id,
                "title": title,
                "author": author,
                "institution": institution,
                "year": yr,
                "language": "en",
                "tier": tier,
                "license_tier": lic_tier,
                "license_raw": lic_raw,
                "pdf_url": pdf_url,
                "arxiv_id": None,
                "is_top20": True,
            })
        rt = root.find(".//oai:resumptionToken", ns)
        token = (rt.text or "").strip() if rt is not None and rt.text else None
        if not token:
            break
        time.sleep(0.3)
    print(f"[HARVEST-OAI:{repo_key}] collected {len(items)} clean OA theses", flush=True)
    return items


def harvest_mit_dspace(min_year: int = 2012, max_year: int = 2026, max_items: int = 1200) -> list[dict[str, Any]]:
    """Harvest OA PhD/SM theses from DSpace@MIT (Vuletic, Oliver, Chuang, Shor, Harrow, Ketterle)."""
    queries = [
        "quantum compiler",
        "quantum compilation",
        "quantum circuit",
        "quantum error correction",
        "qubit",
        "superconducting qubit",
        "rydberg",
        "neutral atom",
        "trapped ion",
        "quantum computing",
        "quantum algorithm",
        "quantum information",
        "quantum optics",
        "ultracold",
        "optical lattice",
        "spin qubit",
    ]
    seen_uuids: set[str] = set()
    items: list[dict[str, Any]] = []
    for q in queries:
        for page in range(0, 15):
            if len(items) >= max_items:
                break
            params = {
                "query": q,
                "f.itemtype": "Thesis,equals",
                "size": "50",
                "page": str(page),
            }
            url = "https://dspace.mit.edu/server/api/discover/search/objects?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=25)
            except Exception as e:
                print(f"  [MIT-WARN] p={page}: {e}", flush=True)
                break
            objs = data.get("_embedded", {}).get("searchResult", {}).get("_embedded", {}).get("objects", [])
            if not objs:
                break
            for o in objs:
                idx = o.get("_embedded", {}).get("indexableObject", {})
                uid = idx.get("uuid")
                if not uid or uid in seen_uuids:
                    continue
                seen_uuids.add(uid)
                md = idx.get("metadata", {})
                title = ((md.get("dc.title") or [{}])[0].get("value") or "").strip()
                if not title:
                    continue
                abstract = " ".join((x.get("value") or "") for x in (md.get("dc.description.abstract") or []))
                subjs = " ".join((x.get("value") or "") for x in (md.get("dc.subject") or []))
                tier = classify_concentric_tier(title, abstract, subjs)
                if not tier:
                    continue
                dt = ((md.get("dc.date.issued") or [{}])[0].get("value") or "")
                m_yr = re.search(r"(19|20)\d{2}", dt)
                yr = int(m_yr.group(0)) if m_yr else 0
                if yr and (yr < min_year or yr > max_year):
                    continue
                rights = " ; ".join((x.get("value") or "") for x in (md.get("dc.rights") or []) + (md.get("dc.rights.uri") or []))
                lic_tier, lic_raw = classify_license(rights, "mit_dspace", is_explicit_oa=True)
                if not lic_tier:
                    continue
                authors = [(x.get("value") or "") for x in (md.get("dc.contributor.author") or [])]
                author = authors[0] if authors else ""
                # MIT DSpace bitstream endpoint is resolved lazily or directly via bundles
                items.append({
                    "id": f"thesis:mit_dspace:{uid}",
                    "repo": "mit_dspace",
                    "repo_id": uid,
                    "title": title,
                    "author": author.strip(),
                    "institution": "MIT",
                    "year": yr,
                    "language": "en",
                    "tier": tier,
                    "license_tier": lic_tier,
                    "license_raw": lic_raw,
                    "pdf_url": f"mit_dspace_item://{uid}",
                    "arxiv_id": None,
                    "is_top20": True,
                })
            if len(objs) < 50:
                break
            time.sleep(0.2)
    print(f"[HARVEST-MIT] collected {len(items)} clean OA theses", flush=True)
    return items


def harvest_openaire_v2(min_year: int = 2012, max_year: int = 2026) -> list[dict[str, Any]]:
    """Harvest OA Doctoral Theses across European & global university repositories via OpenAIRE Graph v2."""
    queries = [
        "quantum compiler", "quantum compilation", "quantum circuit", "qubit",
        "quantum error correction", "fault-tolerant quantum", "surface code", "stabilizer code",
        "rydberg atom", "neutral atom quantum", "trapped ion quantum", "superconducting qubit",
        "transmon", "spin qubit", "quantum computing", "quantum algorithm",
        "quantum simulation", "quantum information", "quantum optics", "tensor network",
        "ultracold atom", "optical lattice", "bosonic qubit", "photonic quantum",
    ]
    seen_ids: set[str] = set()
    items: list[dict[str, Any]] = []
    for sq in queries:
        for page in range(1, 7):
            params = {
                "search": sq,
                "type": "publication",
                "instanceType": "Doctoral thesis",
                "bestOpenAccessRightLabel": "OPEN",
                "fromPublicationDate": f"{min_year}-01-01",
                "toPublicationDate": f"{max_year}-12-31",
                "pageSize": "100",
                "page": str(page),
            }
            url = "https://api.openaire.eu/graph/v2/researchProducts?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url, timeout=25)
            except Exception as e:
                print(f"  [OAIRE-WARN] {sq} p={page}: {e}", flush=True)
                break
            results = data.get("results") or []
            if not results:
                break
            for r in results:
                rid = str(r.get("id") or "")
                if not rid or rid in seen_ids:
                    continue
                seen_ids.add(rid)
                title = (r.get("mainTitle") or "").strip()
                if not title or len(title) < 15:
                    continue
                lang = ((r.get("language") or {}).get("code") or "eng").lower()
                if lang not in ("eng", "en", "und", ""):
                    continue
                descs = " ".join(r.get("descriptions") or [])[:1500]
                tier = classify_concentric_tier(title, descs)
                if not tier:
                    continue
                # Extract direct non-gated PDF/repository URL + license
                pdf_url = None
                lic_str = ""
                repo_dom = "openaire_oa"
                is_arxiv = False
                for ins in (r.get("instances") or []):
                    lic_cand = str(ins.get("license") or "")
                    if lic_cand and RE_LIC_FORBIDDEN.search(lic_cand):
                        pdf_url = None
                        lic_str = lic_cand
                        break
                    for u in (ins.get("urls") or []):
                        ul = u.lower()
                        if "arxiv.org" in ul:
                            is_arxiv = True
                            break
                        if not u.startswith("http") or is_gated_url(u):
                            continue
                        if ".pdf" in ul or "/download" in ul or "/bitstream" in ul or "/file/" in ul or "hal.science" in ul:
                            pdf_url = u
                            lic_str = lic_cand or lic_str
                            repo_dom = urllib.parse.urlparse(u).netloc.lower().replace("www.", "")
                            break
                    if is_arxiv or pdf_url:
                        break
                if is_arxiv or not pdf_url:
                    continue
                lic_tier, lic_raw = classify_license(lic_str, repo_dom, is_explicit_oa=True)
                if not lic_tier:
                    continue
                pub_date = str(r.get("publicationDate") or "")
                m_yr = re.search(r"(19|20)\d{2}", pub_date)
                yr = int(m_yr.group(0)) if m_yr else 0
                authors = r.get("authors") or []
                author = (authors[0].get("fullName") or "") if authors else ""
                short_id = hashlib.md5(rid.encode("utf-8")).hexdigest()[:12]
                items.append({
                    "id": f"thesis:{repo_dom}:{short_id}",
                    "repo": repo_dom,
                    "repo_id": short_id,
                    "title": title,
                    "author": author.strip(),
                    "institution": repo_dom,
                    "year": yr,
                    "language": "en",
                    "tier": tier,
                    "license_tier": lic_tier,
                    "license_raw": lic_raw,
                    "pdf_url": pdf_url,
                    "arxiv_id": None,
                    "is_top20": any(k in repo_dom for k in ("tudelft", "ethz", "hal.science", "cam.ac.uk", "ed.ac.uk", "chalmers", "uni-muenchen", "uibk", "harvard", "mit.edu", "uchicago", "uwaterloo", "caltech", "escholarship", "yale", "umd.edu", "duke", "princeton", "sydney", "usherbrooke")),
                })
            if len(results) < 100:
                break
            time.sleep(0.2)
    print(f"[HARVEST-OPENAIRE-V2] collected {len(items)} clean OA doctoral theses", flush=True)
    return items


def compute_priority(item: dict[str, Any]) -> float:
    score = 0.0
    if item["tier"] == "Tier-L1-QCompilation":
        score += 4.0
    elif item["tier"] == "Tier-L1-QComputing":
        score += 2.5
    else:
        score += 1.0
    yr = int(item.get("year") or 0)
    if yr >= 2025:
        score += 2.5
    elif yr >= 2023:
        score += 1.5
    elif yr >= 2020:
        score += 0.8
    if item.get("is_top20"):
        score += 1.5
    if item.get("license_tier") == "tier1_permissive":
        score += 1.0
    if item.get("language") == "en":
        score += 0.5
    return round(score, 2)


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------
def cmd_download_l1b(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "l1b_manifest.jsonl"
    results: list[dict[str, Any]] = []
    ok_cnt = 0
    total_bytes = 0

    def _dl(entry: dict[str, Any]) -> dict[str, Any]:
        dest = out_dir / f"{entry['source_key']}.pdf"
        ok, status, nbytes = download_pdf_verified(entry["url"], dest, min_bytes=10_000, max_bytes=100_000_000)
        rec = dict(entry)
        rec["pdf_file"] = dest.name
        rec["download_ok"] = ok
        rec["download_status"] = status
        rec["pdf_bytes"] = nbytes
        return rec

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_dl, e) for e in L1B_CATALOG]
        for f in as_completed(futs):
            rec = f.result()
            results.append(rec)
            if rec["download_ok"]:
                ok_cnt += 1
                total_bytes += rec["pdf_bytes"]
                print(f"  [L1-B OK] {rec['source_key']:26s} {rec['pdf_bytes']/1e6:6.2f} MB ({rec['download_status']})", flush=True)
            else:
                print(f"  [L1-B FAIL] {rec['source_key']:26s} {rec['download_status']} -> {rec['url']}", flush=True)

    # Preserve canonical catalog ordering
    order = {e["id"]: idx for idx, e in enumerate(L1B_CATALOG)}
    results.sort(key=lambda r: order.get(r["id"], 9999))
    with open(manifest_path, "w", encoding="utf-8") as fout:
        for r in results:
            if r["download_ok"]:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[L1-B DONE] {ok_cnt}/{len(L1B_CATALOG)} PDFs downloaded ({total_bytes/1e6:.2f} MB) -> {manifest_path}", flush=True)


def cmd_harvest_l1c(args: argparse.Namespace) -> None:
    arxiv_idx = ArxivDedupIndex([Path(p) for p in (args.arxiv_index or [])])
    print(
        f"[ARXIV-INDEX] loaded norm_titles={len(arxiv_idx.norm_titles):,} "
        f"title_lastnames={len(arxiv_idx.title_lastnames):,} arxiv_ids={len(arxiv_idx.arxiv_ids):,}",
        flush=True,
    )

    raw_all: list[dict[str, Any]] = []
    # Preserve any previously harvested queue items when expanding
    if args.merge_existing and Path(args.merge_existing).exists():
        for ln in Path(args.merge_existing).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                raw_all.append(json.loads(ln))
    raw_all.extend(harvest_hal_theses(min_year=args.min_year, max_year=2026, max_rows=2500 if args.tier_m_scale else 1500))
    raw_all.extend(harvest_uchicago(min_year=args.min_year, max_year=2026))
    if not args.skip_mit:
        raw_all.extend(harvest_mit_dspace(min_year=args.min_year, max_year=2026))
    if not args.skip_openaire:
        raw_all.extend(harvest_openaire_v2(min_year=args.min_year, max_year=2026))
    if not args.skip_openalex:
        raw_all.extend(harvest_openalex_theses(min_year=args.min_year, max_year=2026, tier_m_scale=args.tier_m_scale))
    raw_all.extend(harvest_escholarship_uc(min_year=args.min_year, max_year=2026))

    if not args.skip_oai:
        raw_all.extend(harvest_oai_pmh_recent("elischolar_yale", "Yale University", "https://elischolar.library.yale.edu/do/oai/", from_date="2022-01-01", max_pages=6, set_spec="publication:gsas_dissertations"))
        raw_all.extend(harvest_oai_pmh_recent("innsbruck", "University of Innsbruck", "https://diglib.uibk.ac.at/oai/", from_date="2023-01-01", max_pages=5))

    # Deduplicate against L1-A (arXiv) AND cross-repo by (normalized_title + author_lastname) & URL
    kept: list[dict[str, Any]] = []
    seen_title_author: set[str] = set()
    seen_titles: set[str] = set()
    seen_urls: set[str] = set()
    stats: Counter[str] = Counter()

    # Sort raw candidates so CC-BY & higher-metadata records win dedup ties
    raw_all.sort(key=lambda x: (x["license_tier"] == "tier1_permissive", x.get("is_top20", False), x.get("year", 0)), reverse=True)

    for item in raw_all:
        stats["raw_candidates"] += 1
        if arxiv_idx.is_on_arxiv(item["title"], item.get("author", ""), item.get("arxiv_id")):
            stats["skipped_on_arxiv"] += 1
            continue
        nt = normalize_title(item["title"])
        ln = extract_lastname(item.get("author", ""))
        key_ta = f"{nt}||{ln}" if ln else nt
        u_norm = item["pdf_url"].strip()
        if key_ta in seen_title_author or (len(nt) >= 32 and nt in seen_titles) or u_norm in seen_urls:
            stats["skipped_cross_repo_dup"] += 1
            continue
        seen_title_author.add(key_ta)
        if len(nt) >= 32:
            seen_titles.add(nt)
        seen_urls.add(u_norm)
        item["priority"] = compute_priority(item)
        item["norm_title"] = nt
        item["author_lastname"] = ln
        kept.append(item)

    kept.sort(key=lambda x: (x["priority"], x.get("year", 0)), reverse=True)

    out_queue = Path(args.out_queue)
    out_queue.parent.mkdir(parents=True, exist_ok=True)
    with open(out_queue, "w", encoding="utf-8") as fout:
        for rec in kept:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_tier = Counter(x["tier"] for x in kept)
    by_lic = Counter(x["license_tier"] for x in kept)
    by_repo = Counter(x["repo"] for x in kept)
    by_yr = Counter(x["year"] for x in kept)
    post_cutoff = sum(1 for x in kept if x.get("year", 0) >= 2025)
    summary = {
        "total_queue": len(kept),
        "post_cutoff_2025_2026": post_cutoff,
        "stats": dict(stats),
        "by_tier": dict(by_tier),
        "by_license_tier": dict(by_lic),
        "top_repos": dict(by_repo.most_common(20)),
        "by_year": dict(sorted(by_yr.items(), reverse=True)),
    }
    summary_path = out_queue.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[L1-C HARVEST DONE] {json.dumps(summary, indent=2)}", flush=True)


def cmd_fetch_batch(args: argparse.Namespace) -> None:
    queue_path = Path(args.queue)
    state_path = Path(args.state)
    batch_dir = Path(args.batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)

    state: dict[str, str] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    candidates: list[dict[str, Any]] = []
    with open(queue_path, "r", encoding="utf-8") as fin:
        for ln in fin:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec["id"] in state:
                continue
            if args.min_year and rec.get("year", 0) < args.min_year:
                continue
            candidates.append(rec)

    max_pdfs = args.batch_size
    max_batch_bytes = int(args.max_gb * 1e9)
    downloaded: list[dict[str, Any]] = []
    batch_bytes = 0
    tried = 0

    print(f"[FETCH-BATCH] {len(candidates)} pending in queue; target={max_pdfs} PDFs (cap={args.max_gb} GB)", flush=True)
    # Download in small parallel waves of 8 so we never overshoot the disk budget
    idx = 0
    while idx < len(candidates) and len(downloaded) < max_pdfs and batch_bytes < max_batch_bytes:
        wave_size = min(8, max_pdfs - len(downloaded) + 4, len(candidates) - idx)
        wave = candidates[idx : idx + wave_size]
        idx += wave_size

        def _fetch_one(rec: dict[str, Any]) -> tuple[dict[str, Any], bool, str, int, str]:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["id"])[:80]
            fname = f"{safe_id}.pdf"
            dest = batch_dir / fname
            url = rec["pdf_url"]
            # Resolve lazy DSpace@MIT bitstream URL on demand
            if url.startswith("mit_dspace_item://"):
                uid = url.split("://", 1)[1]
                resolved = None
                try:
                    b = http_get_json(f"https://dspace.mit.edu/server/api/core/items/{uid}/bundles", timeout=15)
                    for bun in b.get("_embedded", {}).get("bundles", []):
                        if bun.get("name") == "ORIGINAL":
                            bs = http_get_json(bun["_links"]["bitstreams"]["href"], timeout=15)
                            for bit in bs.get("_embedded", {}).get("bitstreams", []):
                                nm = (bit.get("name") or "").lower()
                                sz = int(bit.get("sizeBytes") or 0)
                                if nm.endswith(".pdf") and sz >= 350_000:
                                    resolved = bit["_links"]["content"]["href"]
                                    break
                            if resolved:
                                break
                except Exception:
                    return rec, False, "mit_bundle_resolve_err", 0, fname
                if not resolved:
                    return rec, False, "mit_no_pdf_bitstream", 0, fname
                url = resolved
                rec = dict(rec)
                rec["pdf_url"] = url
            ok, st, nb = download_pdf_verified(url, dest, min_bytes=350_000, max_bytes=60_000_000)
            return rec, ok, st, nb, fname

        with ThreadPoolExecutor(max_workers=6) as ex:
            for rec, ok, st, nb, fname in ex.map(_fetch_one, wave):
                tried += 1
                if ok:
                    if len(downloaded) >= max_pdfs or (batch_bytes + nb > max_batch_bytes and downloaded):
                        # Put back for next batch
                        (batch_dir / fname).unlink(missing_ok=True)
                        continue
                    out_rec = dict(rec)
                    out_rec["pdf_file"] = fname
                    out_rec["pdf_bytes"] = nb
                    downloaded.append(out_rec)
                    batch_bytes += nb
                    state[rec["id"]] = "downloaded"
                    print(f"  [OK {len(downloaded):3d}/{max_pdfs}] {rec['year']} {rec['tier']:20s} {nb/1e6:5.2f}MB {rec['repo']:16s} {rec['title'][:55]}", flush=True)
                else:
                    state[rec["id"]] = f"skip:{st}"

        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    manifest_path = batch_dir / "batch_manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as fout:
        for r in downloaded:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[FETCH-BATCH DONE] downloaded={len(downloaded)} tried={tried} size={batch_bytes/1e6:.1f} MB -> {manifest_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="L1-B & L1-C OA Quantum PDF/Thesis Harvester v4.0")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_l1b = sub.add_parser("download-l1b", help="Download Priority-1 L1-B pure-PDF lecture masterpieces")
    p_l1b.add_argument("--out-dir", required=True)

    p_harv = sub.add_parser("harvest-l1c", help="Harvest L1-C OA PhD theses metadata into checkpointed queue")
    p_harv.add_argument("--out-queue", required=True)
    p_harv.add_argument("--arxiv-index", nargs="*", default=[])
    p_harv.add_argument("--min-year", type=int, default=2018)
    p_harv.add_argument("--skip-oai", action="store_true")
    p_harv.add_argument("--tier-m-scale", action="store_true")
    p_harv.add_argument("--merge-existing", default="")
    p_harv.add_argument("--skip-openalex", action="store_true")
    p_harv.add_argument("--skip-mit", action="store_true")
    p_harv.add_argument("--skip-openaire", action="store_true")

    p_batch = sub.add_parser("fetch-batch", help="Download next streaming batch of L1-C PDFs (<= 2.8 GB)")
    p_batch.add_argument("--queue", required=True)
    p_batch.add_argument("--state", required=True)
    p_batch.add_argument("--batch-dir", required=True)
    p_batch.add_argument("--batch-size", type=int, default=45)
    p_batch.add_argument("--max-gb", type=float, default=2.6)
    p_batch.add_argument("--min-year", type=int, default=2020)

    args = ap.parse_args()
    if args.cmd == "download-l1b":
        cmd_download_l1b(args)
    elif args.cmd == "harvest-l1c":
        cmd_harvest_l1c(args)
    elif args.cmd == "fetch-batch":
        cmd_fetch_batch(args)


if __name__ == "__main__":
    main()
