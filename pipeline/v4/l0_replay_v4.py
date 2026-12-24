#!/usr/bin/env python3
"""AI4S Quantum Corpus v4.0 — Master Spec §3 & §7.1 High-Density Post-Cutoff L0 Replay Builder.

Targets for Tier-S (3B) — scaling seamlessly to Tier-M (15B) by bumping --target-mb:
  Total L0 pool: ~4.15 GB UTF-8 (~1.15B–1.35B Qwen3 tokens, strictly <= 1.0x Epoch!)
  Exact 4-bucket proportions (all Tier-1 strictly permissive, 0 NC, 0 SA/GPL/MPL/EPL, 0 SFT chat templates):
    1. l0_code_t1.jsonl.zst     (35%, ~1,450 MB): verified stackv2 + SwallowCode-v2 (Apache-2.0)
                                 + OpenCoder algorithmic_corpus (ODC-BY) + repo-packed classical
                                 compilers/sci libs (LLVM/MLIR, NumPy, SciPy, NetworkX, SymPy, Z3).
                                 (Excludes Eigen [MPL-2.0] and Qiskit/rustworkx [L2]!)
    2. l0_math_t1.jsonl.zst     (30%, ~1,250 MB): verified finemath-4plus + infiwebmath-4plus
                                 + Post-Cutoff LLM360/MegaMath (megamath-web-pro + megamath-text-code-block).
    3. l0_stem_en_t1.jsonl.zst  (19%, ~800 MB): >=60% non-quantum peS2o OA STEM papers (CC-BY/CC0/PD only,
                                 full-length 8K-32K+ papers preserved!) + <=40% EssentialWeb-v1.0 STEM
                                 (Dewey 004-006/51x/53x/54x/620-621) + high-density STEM FineWeb-Edu EN.
                                 (Cosmopedia excluded per Spec §3.1!)
    4. l0_stem_zh_t1.jsonl.zst  (16%, ~670 MB): non-quantum verified Fineweb-Edu-Chinese-V2.1 (train-part2,
                                 score>=0.80, Apache-2.0) expanded from untouched shards (>882) with
                                 zero gambling/NC/SA/clinical-med/book-blurb/portal-tail noise.

Master Spec §7.1 & §7.4 Guardrails enforced across ALL 4 buckets:
  - Strict Domain-First reverse scrubbing: 0 quantum packages/imports, 0 .qasm/.stim/.qmod/.qs,
    0 quantum URL domains, 0 quantum papers/topics, plus final pass against domain_exclusion_index_v4.json.
  - Zero SFT chat templates (<|im_start|>, <|im_end|>, <think>, etc.).
  - 17-digit double precision floats preserved verbatim (NEVER truncated/rounded!).
  - Max document cap raised to 240,000 chars (~60K tokens) to preserve 10%-15%+ 8K-32K+ long docs.
  - Strict streaming download -> filter -> immediate delete (< 2 GB temp disk footprint).
  - Global intra-L0 cross-bucket dedup (ID + canonical URL + SHA-256 + 250-char prefix + MinHash LSH).
  - Decontamination against frozen 50-source firewall + 5-level decontam_v4 when available.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import html
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import unicodedata
import warnings
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

warnings.filterwarnings("ignore", category=SyntaxWarning)

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

# Keep PyArrow strictly single-threaded so login-node watchdogs never trigger
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pipeline" / "v3"))
try:
    from pipeline.v4.decontam_v4 import DecontaminatorV4  # noqa: E402
except Exception:
    DecontaminatorV4 = None  # type: ignore
from decontam_v3 import DecontaminatorV3  # noqa: E402


def load_decontam_any(path: Path):
    if DecontaminatorV4 is not None and ("v4" in path.name or "5level" in path.name):
        return DecontaminatorV4.load(path)
    return DecontaminatorV3.load(path)


def check_decontam_any(dec, text: str, *, is_code: bool = False, source_path: str = "", repo_name: str = "") -> tuple[bool, str]:
    if dec is None:
        return False, ""
    try:
        if DecontaminatorV4 is not None and isinstance(dec, DecontaminatorV4):
            return dec.check_doc(
                text,
                source_path=source_path,
                repo_name=repo_name,
                is_code=is_code,
                is_qasm=False,
                enforce_date_cutoff=True,
            )
        return dec.check_doc(text, is_code=is_code, is_qasm=False)
    except RecursionError:
        return True, "pathological_ast_recursion"

# ---------------------------------------------------------------------------
# Strict Tier-1 Permissive License & Legal Hygiene Gates
# ---------------------------------------------------------------------------
PERMISSIVE_SPDX_ALLOW = frozenset({
    "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "bsd-1-clause",
    "bsd-3-clause-clear", "bsd-3-clause-lbnl", "isc", "unlicense", "cc0-1.0",
    "zlib", "bsl-1.0", "0bsd", "wtfpl", "artistic-2.0", "postgresql",
    "ncsa", "apache-2.0-with-llvm-exception", "python-2.0", "psfl",
    "cc-by-4.0", "cc-by-3.0", "odc-by", "public-domain",
})

RE_TIER1_FORBIDDEN_LIC = re.compile(
    r"(?i)(?:"
    r"\bCC[\s\-]*BY[\s\-]*NC(?:[\s\-]*(?:SA|ND))?\b|\bBY-NC(?:-SA|-ND)?\b|"
    r"\bCC[\s\-]*BY[\s\-]*SA(?:\s*\d(?:\.\d)?)?\b|Attribution-ShareAlike|"
    r"Creative Commons[^\n]{0,40}(?:Non-?Commercial|ShareAlike)|"
    r"Attribution-NonCommercial|NonCommercial|"
    r"personal,?\s+non-?commercial\s+use|"
    r"(?<!commercial or )non-?commercial\s+(?:use|purposes?)\s+only|"
    r"licensed under[^\n]{0,40}Non-?Commercial|"
    r"非商业性使用|非商业目的使用|禁止演绎|知识共享署名"
    r")"
)

RE_CODE_COPYLEFT_OR_NC = re.compile(
    r"(?i)(?:"
    r"SPDX-License-Identifier\s*:\s*[^\n]*(?:\b(?:A|L)?GPL(?:v[123])?\b|\bMPL\b|\bEPL\b|\bCC-BY-NC|\bCC-BY-SA)|"
    r"GNU[\s*#/]+(?:Lesser[\s*#/]+|Library[\s*#/]+|Affero[\s*#/]+)?General[\s*#/]+Public[\s*#/]+License|"
    r"Mozilla[\s*#/]+Public[\s*#/]+License|"
    r"Eclipse[\s*#/]+Public[\s*#/]+License|"
    r"\bCC[\s\-]*BY[\s\-]*NC|"
    r"unrestricted\s+non-?commercial\s+use|"
    r"(?<!commercial or )non-?commercial\s+(?:use|purposes?)\s+only|"
    r"Attribution-NonCommercial"
    r")"
)

RE_SFT_CHAT_LEAK = re.compile(
    r"(?:<\|im_start\|>|<\|im_end\|>|<\|assistant\|>|<\|user\|>|<\|system\|>|<\|endoftext\|>|"
    r"\[INST\]|\[/INST\]|<<SYS>>|<think>\n|</think>\n)"
)

RE_SECRETS = re.compile(
    r"(?:AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"ghp_[A-Za-z0-9]{36}|sk-[A-Za-z0-9]{32,}|"
    r"(?i:(?:ibmq_token|ibm_quantum_token|ionq_api_key|quantinuum_token)\s*=\s*['\"][A-Za-z0-9_\-]{20,}['\"]))"
)

# ---------------------------------------------------------------------------
# Master Spec §7.1.4 Domain-First Quantum Reverse Scrubbing Patterns
# ---------------------------------------------------------------------------
QUANTUM_CODE_PACKAGES = (
    "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "qiskit_algorithms", "qiskit_nature",
    "qiskit_optimization", "qiskit_machine_learning", "qiskit_dynamics", "qiskit_experiments",
    "qiskit_qasm3_import", "qiskit_transpiler_service", "mthree", "rustworkx",
    "cirq", "cirq_core", "cirq_google", "cirq_ionq", "cirq_rigetti", "cirq_pasqal",
    "openfermion", "qsimcirq", "qualtran", "stim", "pymatching", "sinter", "chromobius",
    "pennylane", "catalyst", "flamingpy", "thewalrus", "strawberryfields", "mr_mustard",
    "pytket", "tket2", "hugr", "guppylang", "pyzx", "quizx",
    "bloqade", "kirin", "pulser", "qadence", "rydiquule", "pasqal",
    "qutip", "qibo", "qibolab", "qulacs", "cudaq", "cuquantum", "custatevec", "cutensornet",
    "braket", "pyquil", "forest", "quilc", "qsharp", "iqm", "oqd_core", "superstaq",
    "qrisp", "mitiq", "bqskit", "mqt", "ddsim", "qcec", "qmap", "syrec", "ionshuttler",
    "tqec", "panqec", "qecsim", "pecos", "pyqir", "oqpy", "openqasm3", "projectq",
    "mindquantum", "paddle_quantum", "qpanda", "pyqpanda", "tangelo", "qaoakit",
    "tweedledum", "cotengra", "quimb", "yao", "perceval", "qctrl", "krotov", "dimod",
    "dwave", "ocean", "spinqit", "tensorcircuit", "blueqat", "myqlm", "qat", "staq",
    "openql", "olsq", "fpqa", "el_loom",
)

RE_QUANTUM_CODE_IMPORT = re.compile(
    r"(?m)^\s*(?:from\s+(?:" + "|".join(QUANTUM_CODE_PACKAGES) + r")\b|"
    r"import\s+(?:" + "|".join(QUANTUM_CODE_PACKAGES) + r")\b|"
    r"#include\s*[<\"](?:qiskit|cirq|cudaq|cuquantum|stim|qulacs|tket|hugr|pyzx|staq|openql|tweedledum|mqt|ddsim|qir|quil)[/\.\">]|"
    r"use\s+(?:tket2|hugr|quizx|rustworkx|qiskit_accelerate|stim|openqasm)\b|"
    r"OPENQASM\s+[23]\.0;|include\s+\"(?:qelib1|stdgates)\.inc\";)"
)

RE_QUANTUM_CODE_REPO = re.compile(
    r"(?i)(?:^|/)(?:qiskit|cirq|pennylane|pytket|tket2|hugr|guppylang|bloqade|pulser|stim|"
    r"qualtran|pyzx|quizx|qutip|cuda-?quantum|cuquantum|bqskit|mqt|qrisp|mitiq|qibo|qulacs|"
    r"pyquil|quilc|braket|mindquantum|paddle-?quantum|qpanda|qasmbench|nwqbench|tqec|panqec|"
    r"qecsim|openfermion|strawberryfields|thewalrus|flamingpy|perceval|tensorcircuit|quimb|"
    r"cotengra|yao\.jl|rustworkx|openqasm|qir-alliance|iqm-pulla|iqm-client|oqd-core|superstaq|"
    r"olsq2?|fpqa|quartz|feynman|tweedledum|tangelo|qaoakit|rydiquule|qadence|el-loom|"
    r"chromobius|pymatching|qsim|projectq|staq|openql|arxiv-circuits)(?:$|/|-|_)"
)

QUANTUM_URL_DOMAINS = frozenset({
    "quantum.ibm.com", "quantum-computing.ibm.com", "docs.quantum.ibm.com",
    "qiskit.org", "learn.qiskit.org", "pennylane.ai", "docs.pennylane.ai",
    "quantumai.google", "cirq.readthedocs.io", "quantumcomputing.stackexchange.com",
    "errorcorrectionzoo.org", "quantumalgorithmzoo.org", "quantiki.org",
    "quantum.country", "qubit.guide", "tensornetwork.org", "quera.com",
    "bloqade.quera.com", "docs.quantinuum.com", "cqcl.github.io",
    "docs.rigetti.com", "qutip.org", "qibo.science", "qrisp.eu",
    "mitiq.readthedocs.io", "nvidia.github.io", "docs.classiq.io",
    "ionq.com", "pasqal.com", "xanadu.ai", "strawberryfields.ai",
    "docs.ocean.dwavesys.com", "qulacs.org", "mindspore.cn",
})

RE_QUANTUM_PROSE_EN = re.compile(
    r"(?i)(?:"
    r"\b(?:qubit|qubits|qutrit|qudit|quantum computing|quantum computer|quantum computers|"
    r"quantum circuit|quantum circuits|quantum gate|quantum gates|quantum algorithm|quantum algorithms|"
    r"quantum compiler|quantum compilation|quantum error correction|quantum supremacy|quantum advantage|"
    r"quantum entanglement|entangled state|bell state|bell inequality|chsh|ghz state|bloch sphere|"
    r"quantum teleportation|superdense coding|grover['’]?s algorithm|shor['’]?s algorithm|"
    r"quantum fourier transform|qft|qaoa|vqe|variational quantum|quantum phase estimation|qpe|"
    r"quantum anneal|d-wave|adiabatic quantum|topological quantum|majorana zero mode|surface code|"
    r"stabilizer code|color code|magic state|lattice surgery|fault-tolerant quantum|"
    r"transmon|fluxonium|rydberg atom|optical tweezer|trapped[- ]ion|neutral[- ]atom|"
    r"quantum mechanics|quantum mechanical|quantum physics|quantum field theory|quantum electrodynamics|"
    r"quantum chromodynamics|quantum gravity|quantum hall|quantum dot|quantum well|quantum tunneling|"
    r"quantum harmonic oscillator|wave ?function|schr[oö]dinger equation|dirac equation|heisenberg uncertainty|"
    r"pauli matri|pauli operator|fock space|density matrix|lindblad|kraus operator|"
    r"born rule|copenhagen interpretation|many-worlds|decoherence|superposition state|"
    r"quant-ph|openqasm|qiskit|pennylane|pytket|cirq|bloqade|pulser|cuda-?q|qutip|pyzx|qualtran|stim)\b"
    r")"
)

RE_QUANTUM_PROSE_ZH = re.compile(
    r"(?:"
    r"量子计算|量子比特|量子线路|量子电路|量子门|量子算法|量子编译|量子纠错|量子纠缠|量子叠加|"
    r"量子态|量子力学|量子物理|量子场论|量子电动力学|量子色动力学|量子引力|量子霍尔|量子点|"
    r"量子退火|量子霸权|量子优越性|量子隐形传态|量子密钥|量子通信|量子传感|量子模拟|量子化学|"
    r"量子干涉|量子隧穿|超导量子|离子阱|中性原子|里德堡|退相干|波函数|薛定谔方程|薛定谔|"
    r"狄拉克方程|海森堡不确定|测不准原理|泡利矩阵|福克空间|密度矩阵|林德布拉德|"
    r"二次量子化|贝尔不等式|表面码|稳定子码|魔态|晶格手术|容错量子|张量网络|哈密顿算符|"
    r"Qiskit|PennyLane|Cirq|OpenQASM|PyTKET|Bloqade|Pulser|QuTiP|Stim|PyZX|CUDA-Q|MindQuantum|QPanda"
    r")"
)

_Q_CODE_FAST_KEYS = ("import ", "from ", "#include", "OPENQASM", "stdgates.inc", "qelib1.inc", "use ")
_Q_PROSE_EN_FAST_KEYS = (
    "quant", "qubit", "qutrit", "qudit", "qiskit", "pennylane", "pytket", "cirq",
    "bloqade", "pulser", "cudaq", "cuda-q", "qutip", "pyzx", "qualtran", "openqasm",
    "entangl", "superpos", "decoher", "schr", "dirac", "pauli", "lindblad", "kraus",
    "rydberg", "transmon", "fluxonium", "majorana", "bloch", "grover", "shor",
    "qaoa", "vqe", "bell ", "chsh", "ghz", "fock ", "density matrix", "wavefunction",
    "wave function", "born rule", "copenhagen", "surface code", "stabilizer", "magic state",
    "lattice surgery", "trapped ion", "trapped-ion", "neutral atom", "neutral-atom",
    "optical tweezer", "heisenberg uncertainty", " qft", " qpe",
)
_Q_PROSE_ZH_FAST_KEYS = (
    "量子", "波函数", "薛定谔", "狄拉克", "泡利矩阵", "福克空间", "密度矩阵", "林德布拉德",
    "二次量子化", "贝尔不等式", "表面码", "稳定子码", "魔态", "晶格手术", "张量网络",
    "哈密顿算符", "里德堡", "离子阱", "中性原子", "退相干", "测不准原理", "海森堡不确定",
    "Qiskit", "PennyLane", "Cirq", "OpenQASM", "PyTKET", "Bloqade", "Pulser", "QuTiP", "Stim", "PyZX", "CUDA-Q", "MindQuantum", "QPanda",
)


def has_quantum_code_fast(s: str) -> bool:
    if not any(k in s for k in _Q_CODE_FAST_KEYS):
        return False
    return bool(RE_QUANTUM_CODE_IMPORT.search(s))


def has_quantum_prose_en_fast(s: str) -> bool:
    sl = s.lower()
    if not any(k in sl for k in _Q_PROSE_EN_FAST_KEYS):
        return False
    return bool(RE_QUANTUM_PROSE_EN.search(s))


def has_quantum_prose_zh_fast(s: str) -> bool:
    if not any(k in s for k in _Q_PROSE_ZH_FAST_KEYS):
        return False
    return bool(RE_QUANTUM_PROSE_ZH.search(s))


def has_forbidden_lic_fast(s: str) -> bool:
    sl = s.lower()
    if not any(k in sl for k in ("by-nc", "by-sa", "noncommercial", "non-commercial", "sharealike", "非商业", "禁止演绎", "知识共享")):
        return False
    return bool(RE_TIER1_FORBIDDEN_LIC.search(s))


def has_sft_or_secret_fast(s: str) -> bool:
    if ("<|" in s or "[INST]" in s or "<<SYS>>" in s or "<think>" in s) and RE_SFT_CHAT_LEAK.search(s):
        return True
    if ("AKIA" in s or "PRIVATE KEY" in s or "ghp_" in s or "sk-" in s or "token" in s.lower() or "api_key" in s.lower()) and RE_SECRETS.search(s):
        return True
    return False


# ---------------------------------------------------------------------------
# Common Normalization, Fast NumPy LSH, PUA, HTML, and Quality Filters
# ---------------------------------------------------------------------------
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_PUA = re.compile(r"[\ue000-\uf8ff\ufffd]")
RE_TRAIL_WS = re.compile(r"[ \t]+$", re.M)
RE_URL = re.compile(r"https?://\S+")
RE_HTML_TAG = re.compile(
    r"</?(?:div|span|p|br|table|thead|tbody|tr|td|th|img|a|section|article|header|footer|nav|aside|ul|ol|li|sup|sub|small|strong|em|b|i|script|style|iframe|head|body|html|h[1-6])\b[^>]*>",
    re.I,
)
RE_HTML_ENT = re.compile(r"&(?:lt|gt|amp|nbsp|quot|apos|ldquo|rdquo|mdash|hellip|#\d+|#x[0-9a-fA-F]+);")
RE_NON_EN_SCRIPT = re.compile(r"[\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff\uac00-\ud7af]")
RE_SINGLE_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[jJ]?$")
RE_ALL_RIGHTS = re.compile(r"(?i)all\s+rights\s+reserved")
RE_ARXIV_MARGIN = re.compile(r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[A-Za-z\-]+(?:\.[A-Za-z\-]+)?\]\s*\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}")
RE_AUTOGEN = re.compile(
    r"(?i)(?:generated by the protocol buffer compiler|do not edit!\s*auto-?generated|"
    r"@generated by|this file was automatically generated|automatically generated by swig|"
    r"generated by antlr|generated by cython|auto-generated file)"
)
RE_LICENSE_KEYWORDS = re.compile(
    r"(?i)(?:copyright\s*(?:\(c\)|©|\d{4})|licensed under|apache license|mit license|"
    r"permission is hereby granted|without warranty of any kind|spdx-license-identifier|"
    r"redistribution and use in source and binary forms|all rights reserved)"
)

_WIN_SYMBOL_PUA_MAP = str.maketrans({
    "\uf020": " ", "\uf028": "(", "\uf029": ")", "\uf02b": "+", "\uf02d": "-",
    "\uf03c": "<", "\uf03d": "=", "\uf03e": ">", "\uf05b": "[", "\uf05d": "]",
    "\uf061": "α", "\uf062": "β", "\uf063": "χ", "\uf064": "δ", "\uf065": "ε",
    "\uf066": "φ", "\uf067": "γ", "\uf068": "η", "\uf069": "ι", "\uf06b": "κ",
    "\uf06c": "λ", "\uf06d": "μ", "\uf06e": "ν", "\uf070": "π", "\uf071": "θ",
    "\uf072": "ρ", "\uf073": "σ", "\uf074": "τ", "\uf075": "υ", "\uf077": "ω",
    "\uf078": "ξ", "\uf079": "ψ", "\uf07a": "ζ",
    "\uf044": "Δ", "\uf046": "Φ", "\uf047": "Γ", "\uf04c": "Λ", "\uf050": "Π",
    "\uf051": "Θ", "\uf053": "Σ", "\uf057": "Ω", "\uf058": "Ξ", "\uf059": "Ψ",
    "\uf0a3": "≤", "\uf0a5": "∞", "\uf0b0": "°", "\uf0b1": "±", "\uf0b3": "≥",
    "\uf0b4": "×", "\uf0b7": "·", "\uf0b8": "÷", "\uf0b9": "≠", "\uf0bb": "≈",
    "\uf0d6": "√", "\uf0de": "⇒", "\uf0e5": "∑", "\uf0f2": "∫",
})

_MH_PRIME = np.uint64((1 << 31) - 1)
_MH_A = np.array([(i * 2654435761 + 17) % int(_MH_PRIME) for i in range(64)], dtype=np.uint64)
_MH_B = np.array([(i * 40503 + 12345) % int(_MH_PRIME) for i in range(64)], dtype=np.uint64)
_RE_SHINGLE = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")


class FastLSHDedup:
    """Vectorized NumPy 64-perm (8x8 bands) streaming MinHash LSH near-deduplicator."""
    def __init__(self) -> None:
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def _keys(self, text: str) -> list[bytes]:
        toks = _RE_SHINGLE.findall(text[:8000].lower())
        if len(toks) < 30:
            return []
        step = max(1, (len(toks) - 6) // 160)
        hs = [
            int.from_bytes(
                hashlib.blake2b(" ".join(toks[i : i + 6]).encode("utf-8"), digest_size=4).digest(),
                "little",
            ) & 0x7FFFFFFF
            for i in range(0, len(toks) - 5, step)
        ]
        if len(hs) < 12:
            return []
        arr = np.array(hs, dtype=np.uint64)[:, None]
        sig = ((arr * _MH_A[None, :] + _MH_B[None, :]) % _MH_PRIME).min(axis=0).astype(np.uint32)
        return [sig[bi * 8 : (bi + 1) * 8].tobytes() for bi in range(8)]

    def check_only(self, text: str) -> bool:
        keys = self._keys(text)
        if not keys:
            return False
        return sum(1 for bi, k in enumerate(keys) if k in self.bands[bi]) >= 2

    def is_near_dup_and_add(self, text: str) -> bool:
        keys = self._keys(text)
        if not keys:
            return False
        if sum(1 for bi, k in enumerate(keys) if k in self.bands[bi]) >= 2:
            return True
        for bi, k in enumerate(keys):
            self.bands[bi].add(k)
        return False


def normalize_base(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lstrip("\ufeff")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_TRAIL_WS.sub("", s)
    return s


def unescape_prose(s: str) -> str:
    if "&" in s:
        s = html.unescape(html.unescape(s))
    return s.replace("\u00a0", " ")


def canonical_url(u: str) -> str:
    if not u:
        return ""
    if ":http" in u:
        u = u.split(":", 1)[1].strip()
    if not u.startswith(("http://", "https://")):
        return ""
    try:
        p = urlparse(u)
        return f"{p.netloc.lower().removeprefix('www.')}{p.path.rstrip('/')}"
    except Exception:
        return ""


def domain_of_url(u: str) -> str:
    if not u:
        return ""
    if ":http" in u:
        u = u.split(":", 1)[1].strip()
    if not u.startswith(("http://", "https://")):
        return ""
    try:
        return urlparse(u).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def is_quantum_domain(dom: str) -> bool:
    if not dom:
        return False
    if dom in QUANTUM_URL_DOMAINS:
        return True
    return any(dom.endswith("." + qd) for qd in QUANTUM_URL_DOMAINS) or "qiskit" in dom or "pennylane" in dom or "quantum" in dom


def is_permissive_spdx_list(lic_val: Any) -> tuple[bool, str]:
    """Validate strictly permissive SPDX license(s). Rejects empty/no_license/GPL/LGPL/MPL/EPL/AGPL/NC."""
    if not lic_val:
        return False, ""
    if isinstance(lic_val, str):
        raw = lic_val.strip()
        if raw.startswith("["):
            try:
                lic_val = json.loads(raw.replace("'", '"'))
            except Exception:
                lic_val = [raw]
        else:
            lic_val = [x.strip() for x in re.split(r"[,;]", raw) if x.strip()]
    if not isinstance(lic_val, list) or not lic_val:
        return False, ""
    cleaned = []
    for item in lic_val:
        t = str(item).strip()
        tl = t.lower()
        if not tl or tl in ("none", "no_license", "noassertion", "unknown", "other", "proprietary"):
            continue
        if any(bad in tl for bad in ("gpl", "lgpl", "agpl", "mpl", "epl", "cc-by-nc", "cc-by-sa", "noncommercial", "copyleft")):
            return False, ""
        if tl in PERMISSIVE_SPDX_ALLOW:
            cleaned.append(t)
    if not cleaned:
        return False, ""
    return True, ",".join(cleaned[:3])


def strip_license_header_code(text: str, lang: str) -> tuple[str, bool]:
    """Strip >6-line boilerplate copyright/license headers at top of source files."""
    lines = text.splitlines()
    if len(lines) < 8:
        return text, False
    # Preserve shebang / encoding pragma on lines 0-1
    start = 0
    while start < min(2, len(lines)) and (lines[start].startswith("#!") or "coding:" in lines[start] or "coding=" in lines[start]):
        start += 1
    end = start
    in_block = False
    if start < len(lines):
        ls0 = lines[start].lstrip()
        if ls0.startswith(("/*", '"""', "'''")):
            delim = "*/" if ls0.startswith("/*") else ls0[:3]
            in_block = True
            end = start
            while end < min(len(lines), start + 65):
                if end > start or (delim == "*/" and "*/" in ls0[2:]) or (delim != "*/" and ls0.count(delim) >= 2):
                    if delim in lines[end]:
                        end += 1
                        in_block = False
                        break
                end += 1
            if in_block:
                return text, False
        elif ls0.startswith(("#", "//")):
            pfx = "#" if ls0.startswith("#") else "//"
            while end < min(len(lines), start + 65) and (lines[end].lstrip().startswith(pfx) or not lines[end].strip()):
                end += 1
    hdr_lines = lines[start:end]
    non_empty_hdr = [ln for ln in hdr_lines if ln.strip()]
    if len(non_empty_hdr) >= 6:
        kw_hits = sum(1 for ln in non_empty_hdr if RE_LICENSE_KEYWORDS.search(ln))
        if kw_hits >= 2:
            kept = lines[:start] + lines[end:]
            while kept and not kept[0].strip():
                kept.pop(0)
            return "\n".join(kept).strip(), True
    return text, False


def has_big_numeric_array_linear(txt: str, min_run: int = 60) -> bool:
    """Strict O(n) linear-time detector for giant hardcoded numeric dumps."""
    if txt.count(",") < min_run:
        return False
    run = 0
    for tok in txt.split(","):
        t = tok.strip(" \t\r\n[](){};")
        if t and len(t) <= 32 and RE_SINGLE_NUM.match(t):
            run += 1
            if run >= min_run:
                return True
        else:
            run = 0
    return False


def has_high_repetition(text: str, max_line_dup: float = 0.30, max_ngram_dup: float = 0.25) -> tuple[bool, str]:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 16:
        dup_ratio = 1.0 - len(set(lines)) / len(lines)
        if dup_ratio > max_line_dup:
            return True, "high_line_repetition"
    words = text[:20_000].split()
    if len(words) >= 80:
        grams = [" ".join(words[i : i + 6]) for i in range(0, len(words) - 5, 2)]
        if grams and (1.0 - len(set(grams)) / len(grams)) > max_ngram_dup:
            return True, "high_6gram_repetition"
    return False, ""


def strip_all_rights_tail(s: str) -> tuple[str, bool]:
    if not RE_ALL_RIGHTS.search(s):
        return s, False
    m = RE_ALL_RIGHTS.search(s)
    if m and m.start() >= max(350, int(len(s) * 0.55)):
        cut = s.rfind("\n", 0, m.start())
        return (s[:cut] if cut >= 350 else s[: m.start()]).rstrip(), True
    s2 = re.sub(r"(?im)^[^\n]*All\s+Rights\s+Reserved\.?[^\n]*$", "", s)
    return s2, s2 != s


def curl_download(url: str, dest: Path, max_time: int = 300) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        r = subprocess.run(
            ["curl", "-sS", "-L", "--fail", "--connect-timeout", "20", "--max-time", str(max_time), "-o", str(dest), url],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and dest.exists() and dest.stat().st_size > 1024:
            return True
        time.sleep(2.0 * (attempt + 1))
    return False


def stream_url_lines(url: str, is_gz: bool = False):
    """Stream remote .jsonl or .json.gz lines via curl with ZERO temp disk footprint."""
    proc = subprocess.Popen(
        ["curl", "-sS", "-L", "--fail", "--connect-timeout", "20", url],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        if is_gz:
            with gzip.GzipFile(fileobj=proc.stdout, mode="rb") as gz:
                for raw in io.TextIOWrapper(gz, encoding="utf-8", errors="ignore"):
                    yield raw
        else:
            for raw in io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="ignore"):
                yield raw
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def write_verified_zst(tmp_p: Path, final_p: Path, expected_n: int) -> None:
    dv = zstd.ZstdDecompressor()
    vn = 0
    with open(tmp_p, "rb") as fv, dv.stream_reader(fv) as rv:
        for ln in io.TextIOWrapper(rv, encoding="utf-8"):
            if ln.strip():
                json.loads(ln)
                vn += 1
    assert vn == expected_n, f"Zstd verify mismatch for {final_p.name}: {vn} != {expected_n}"
    tmp_p.replace(final_p)


# ---------------------------------------------------------------------------
# BUCKET 1: L0 CODE (35% target, ~1,450 MB UTF-8)
# ---------------------------------------------------------------------------
def clean_code_text(
    text: str,
    lang: str,
    repo_name: str,
    rel_path: str,
    decontam: DecontaminatorV3,
    min_chars: int = 260,
    max_chars: int = 240_000,
    require_ast: bool = True,
) -> tuple[str | None, str]:
    if repo_name and RE_QUANTUM_CODE_REPO.search(repo_name):
        return None, "domain_first_quantum_repo"
    if rel_path:
        lp = rel_path.lower()
        if any(seg in lp for seg in ("/vendor/", "/third_party/", "/thirdparty/", "/node_modules/", ".min.js", "_pb2.py", ".pb.cc", ".pb.h")):
            return None, "vendor_or_autogen_path"
        if lp.endswith((".qasm", ".stim", ".qmod", ".qs", ".naviz")):
            return None, "domain_first_quantum_ext"

    s = normalize_base(text)
    if not s or len(s) < min_chars or len(s) > max_chars:
        return None, "length_out_of_range"
    if RE_PUA.search(s):
        return None, "pua_or_fffd"
    if has_sft_or_secret_fast(s):
        return None, "sft_or_secret"
    if RE_CODE_COPYLEFT_OR_NC.search(s):
        return None, "copyleft_or_nc_text"
    if RE_AUTOGEN.search(s[:900]):
        return None, "autogen_header"
    if has_quantum_code_fast(s):
        return None, "domain_first_quantum_import"

    s, _ = strip_license_header_code(s, lang)
    if len(s) < min_chars:
        return None, "too_short_post_header_strip"

    lines = s.splitlines()
    if lines and max(len(ln) for ln in lines) > 2000:
        return None, "minified_long_line"
    if has_big_numeric_array_linear(s, min_run=60):
        return None, "giant_numeric_array"

    if require_ast and lang == "python":
        try:
            ast.parse(s)
        except Exception:
            return None, "python_ast_fail"

    rep_bad, rep_r = has_high_repetition(s, max_line_dup=0.45, max_ngram_dup=0.38)
    if rep_bad:
        return None, rep_r

    bad, d_reason = check_decontam_any(decontam, s, is_code=(lang in ("python", "cpp", "c", "rust", "shell")), source_path=rel_path, repo_name=repo_name)
    if bad:
        return None, f"decontam:{d_reason}"

    return s, "ok"


def build_code_part_v3_stackv2(v3_zst: Path, out_zst: Path, decontam: DecontaminatorV3) -> dict[str, Any]:
    """Ingest verified v3 StackV2 code + apply Master Spec Domain-First quantum scrub + 0 SFT/secrets."""
    t0 = time.time()
    drops: Counter[str] = Counter()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)
    with open(v3_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for ln in io.TextIOWrapper(r, encoding="utf-8"):
            if not ln.strip():
                continue
            scanned += 1
            rec = json.loads(ln)
            meta = rec.get("meta") or {}
            repo = str(meta.get("repo_name") or "")
            path = str(meta.get("path") or "")
            lg = str(rec.get("language") or "python")
            s = rec["text"]
            if RE_QUANTUM_CODE_REPO.search(repo) or has_quantum_code_fast(s):
                drops["domain_first_quantum"] += 1
                continue
            if has_sft_or_secret_fast(s) or RE_CODE_COPYLEFT_OR_NC.search(s) or RE_PUA.search(s):
                drops["hygiene_v4"] += 1
                continue
            bad, d_rsn = check_decontam_any(decontam, s, is_code=True, source_path=path, repo_name=repo)
            if bad:
                drops[f"decontam:{d_rsn}"] += 1
                continue
            out_rec = {
                "id": f"l0_code:stackv2:{rec['id'].split(':', 1)[-1]}",
                "source": "l0_code_stackv2",
                "stage": "cpt",
                "pillar": "L0_replay",
                "license_tier": "tier1_permissive",
                "license_raw": rec["license_raw"],
                "domain": f"l0_code:{lg}",
                "language": lg,
                "text": s,
                "meta": {"subsource": "common-pile/stackv2_edu_filtered", "repo_name": repo, "path": path[:160]},
            }
            c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
            kept += 1
            kept_b += len(s.encode("utf-8", errors="ignore"))
    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "stackv2_v3", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-CODE-STACKV2] {scanned:,} -> {kept:,} ({st['utf8_mb']:.2f} MB UTF-8) drops={dict(drops)} ({st['elapsed_s']}s)", flush=True)
    return st


def build_code_part_swallow(
    sub_spec: str,
    target_mb: float,
    out_zst: Path,
    decontam,
) -> dict[str, Any]:
    """Stream strictly permissive Post-Cutoff SwallowCode-v2 (Apache-2.0) directly via deterministic URLs (0 API calls, 0 disk temp!)."""
    t0 = time.time()
    spec_files = {
        "py_stage5": ([f"stage5-auto-format/python/medium/train_{i:04d}.jsonl" for i in range(1, 15)], "python"),
        "py_stage5b": ([f"stage5-auto-format/python/medium/train_{i:04d}.jsonl" for i in range(15, 31)], "python"),
        "py_stage5c": ([f"stage5-auto-format/python/medium/train_{i:04d}.jsonl" for i in range(31, 51)], "python"),
        "py_stage4": ([f"stage4-llm-rewrite/python/medium/train_{i:04d}.jsonl" for i in range(1, 20)], "python"),
        "py_long": ([f"stage2-length-filter/python/longer_samples/train_{i:04d}_longer_samples.jsonl" for i in range(1, 41)], "python"),
        "c_stage1": ([f"stage1-auto-format/c/train_{i:04d}.jsonl" for i in (1, 2, 3, 35, 36, 37, 52, 53, 54, 55)], "c"),
    }
    files, lang = spec_files[sub_spec]
    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    seen_eh: set[str] = set()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for rf in files:
            if kept_b >= target_b:
                break
            url = f"https://hf-mirror.com/datasets/tokyotech-llm/swallow-code-v2/resolve/main/{rf}"
            gen = stream_url_lines(url, is_gz=False)
            try:
                for raw_ln in gen:
                    if kept_b >= target_b:
                        break
                    if not raw_ln.strip():
                        continue
                    scanned += 1
                    # 8x speedup: skip non-permissive/vendor/generated JSON lines BEFORE json.loads()!
                    if '"permissive"' not in raw_ln:
                        drops["non_permissive_fast"] += 1
                        continue
                    try:
                        obj = json.loads(raw_ln)
                    except Exception:
                        drops["json_err"] += 1
                        continue
                    if str(obj.get("license_type") or "").lower() != "permissive":
                        drops["non_permissive_license_type"] += 1
                        continue
                    ok_lic, lic_raw = is_permissive_spdx_list(obj.get("detected_licenses"))
                    if not ok_lic:
                        drops["non_permissive_spdx"] += 1
                        continue
                    if str(obj.get("is_vendor") or "").lower() == "true" or str(obj.get("is_generated") or "").lower() == "true":
                        drops["vendor_or_generated_flag"] += 1
                        continue
                    txt = str(obj.get("text") or "")
                    repo = str(obj.get("repo_name") or "")
                    path = str(obj.get("path") or "")
                    min_c = 12_000 if sub_spec == "py_long" else 300
                    s, reason = clean_code_text(txt, lang, repo, path, decontam, min_chars=min_c, max_chars=240_000)
                    if s is None:
                        drops[reason] += 1
                        continue
                    eh = hashlib.sha256(s.encode("utf-8")).hexdigest()
                    if eh in seen_eh:
                        drops["exact_dup"] += 1
                        continue
                    seen_eh.add(eh)
                    bid = str(obj.get("blob_id") or eh[:16])
                    out_rec = {
                        "id": f"l0_code:swallow_{sub_spec}:{bid}",
                        "source": f"l0_code_swallow_{sub_spec}",
                        "stage": "cpt",
                        "pillar": "L0_replay",
                        "license_tier": "tier1_permissive",
                        "license_raw": lic_raw,
                        "domain": f"l0_code:{lang}",
                        "language": lang,
                        "text": s,
                        "meta": {
                            "subsource": f"tokyotech-llm/swallow-code-v2:{sub_spec}",
                            "repo_name": repo,
                            "path": path[:160],
                            "score": obj.get("score"),
                        },
                    }
                    c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    kept += 1
                    kept_b += len(s.encode("utf-8", errors="ignore"))
                    if kept % 2500 == 0:
                        print(f"  [L0-CODE-SWALLOW:{sub_spec}] scanned={scanned:,} kept={kept:,} utf8={kept_b/1e6:.1f}/{target_mb:.0f} MB ({time.time()-t0:.0f}s)", flush=True)
            finally:
                gen.close()

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": f"swallow_{sub_spec}", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-CODE-SWALLOW:{sub_spec}] scanned={scanned:,} kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) decontam={sum(v for k,v in drops.items() if k.startswith('decontam:'))} ({st['elapsed_s']}s)", flush=True)
    return st


def build_code_part_opencoder(target_mb: float, out_zst: Path, decontam: DecontaminatorV3) -> dict[str, Any]:
    """Stream OpenCoder-LLM/opc-annealing-corpus algorithmic_corpus (ODC-BY) directly via curl."""
    t0 = time.time()
    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    seen_eh: set[str] = set()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for idx in range(1, 30):
            if kept_b >= target_b:
                break
            url = f"https://hf-mirror.com/datasets/OpenCoder-LLM/opc-annealing-corpus/resolve/main/algorithmic_corpus/{idx}.jsonl"
            gen = stream_url_lines(url, is_gz=False)
            try:
                for raw_ln in gen:
                    if kept_b >= target_b:
                        break
                    if not raw_ln.strip():
                        continue
                    scanned += 1
                    try:
                        obj = json.loads(raw_ln)
                    except Exception:
                        drops["json_err"] += 1
                        continue
                    lg = str(obj.get("lang") or "python").lower()
                    if lg not in ("python", "cpp", "c++", "c", "rust", "java", "go"):
                        drops["other_lang"] += 1
                        continue
                    if lg == "c++":
                        lg = "cpp"
                    txt = normalize_base(str(obj.get("text") or "")).strip()
                    if len(txt) < 400 or len(txt) > 80_000:
                        drops["length"] += 1
                        continue
                    if RE_PUA.search(txt) or has_sft_or_secret_fast(txt):
                        drops["hygiene"] += 1
                        continue
                    if RE_CODE_COPYLEFT_OR_NC.search(txt) or has_forbidden_lic_fast(txt):
                        drops["copyleft_or_nc"] += 1
                        continue
                    if has_quantum_code_fast(txt) or has_quantum_prose_en_fast(txt[:3000]):
                        drops["domain_first_quantum"] += 1
                        continue
                    bad, d_reason = check_decontam_any(decontam, txt, is_code=True)
                    if bad:
                        drops[f"decontam:{d_reason}"] += 1
                        continue
                    eh = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if eh in seen_eh:
                        drops["exact_dup"] += 1
                        continue
                    seen_eh.add(eh)
                    out_rec = {
                        "id": f"l0_code:opencoder_algo:{idx}_{scanned}",
                        "source": "l0_code_opencoder_algo",
                        "stage": "cpt",
                        "pillar": "L0_replay",
                        "license_tier": "tier1_permissive",
                        "license_raw": "odc-by",
                        "domain": f"l0_code:{lg}",
                        "language": lg,
                        "text": txt,
                        "meta": {"subsource": "OpenCoder-LLM/opc-annealing-corpus:algorithmic_corpus"},
                    }
                    c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    kept += 1
                    kept_b += len(txt.encode("utf-8", errors="ignore"))
            finally:
                gen.close()

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "opencoder_algo", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-CODE-OPENCODER] scanned={scanned:,} kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) decontam={sum(v for k,v in drops.items() if k.startswith('decontam:'))} ({st['elapsed_s']}s)", flush=True)
    return st


# Classical permissive compiler & scientific benchmark repos (ZERO Eigen MPL-2.0, ZERO Qiskit/rustworkx L2!)
CLASSICAL_REPOS = [
    ("Z3Prover/z3", "master", "MIT", ("src/",), (".cpp", ".h", ".hpp", ".py"), 38.0),
    ("sympy/sympy", "master", "BSD-3-Clause", ("sympy/",), (".py",), 36.0),
    ("networkx/networkx", "main", "BSD-3-Clause", ("networkx/",), (".py",), 18.0),
    ("numpy/numpy", "main", "BSD-3-Clause", ("numpy/",), (".py", ".c", ".h", ".cpp", ".hpp"), 28.0),
    ("scipy/scipy", "main", "BSD-3-Clause", ("scipy/",), (".py", ".c", ".h", ".cpp", ".hpp"), 38.0),
    ("llvm/llvm-project", "main", "Apache-2.0-WITH-LLVM-exception", ("mlir/lib/", "mlir/include/mlir/", "llvm/lib/Transforms/"), (".cpp", ".h", ".td", ".mlir"), 65.0),
]


def build_code_part_classical_repos(tmp_clone_root: Path, out_zst: Path, decontam) -> dict[str, Any]:
    """Stream GitHub tarballs directly into memory (0 git version dep, 0 disk clones!), pack into 8K-32K module bundles!"""
    t0 = time.time()
    drops: Counter[str] = Counter()
    repo_stats: dict[str, Any] = {}
    kept = kept_b = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    ext_to_lang = {".py": "python", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp", ".c": "c", ".h": "cpp", ".td": "mlir", ".mlir": "mlir"}

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for owner_repo, branch, lic_raw, subdirs, exts, cap_mb in CLASSICAL_REPOS:
            slug = owner_repo.replace("/", "__")
            dir_groups: dict[str, list[tuple[str, str, str]]] = {}
            tar_urls = [
                f"https://codeload.github.com/{owner_repo}/tar.gz/refs/heads/{branch}",
                f"https://ghfast.top/https://github.com/{owner_repo}/archive/refs/heads/{branch}.tar.gz",
            ]
            got_any = False
            collected_raw_b = 0
            cap_raw_b = int(cap_mb * 1_600_000)

            for turl in tar_urls:
                proc = subprocess.Popen(
                    ["curl", "-sS", "-L", "--fail", "--connect-timeout", "20", "--max-time", "600", turl],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                assert proc.stdout is not None
                try:
                    with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
                        for mem in tf:
                            if collected_raw_b >= cap_raw_b:
                                break
                            if not mem.isfile() or mem.size < 250 or mem.size > 220_000:
                                continue
                            parts = mem.name.split("/", 1)
                            if len(parts) < 2:
                                continue
                            rel = parts[1]
                            if not any(rel.startswith(sd) for sd in subdirs):
                                continue
                            ext = Path(rel).suffix.lower()
                            if ext not in exts:
                                continue
                            rl = rel.lower()
                            if any(x in rl for x in ("third_party", "vendor", "benchmarks", "test/data", "quantum", "qiskit", "qubit")):
                                continue
                            fobj = tf.extractfile(mem)
                            if fobj is None:
                                continue
                            try:
                                raw = fobj.read().decode("utf-8", errors="strict")
                            except Exception:
                                continue
                            got_any = True
                            lg = ext_to_lang.get(ext, "cpp")
                            s, rsn = clean_code_text(raw, lg, owner_repo, rel, decontam, min_chars=240, max_chars=90_000)
                            if s is None:
                                drops[rsn] += 1
                                continue
                            rparts = Path(rel).parts
                            gkey = "/".join(rparts[: min(3, len(rparts) - 1)])
                            dir_groups.setdefault(gkey, []).append((rel, lg, s))
                            collected_raw_b += len(s)
                except Exception as exc:
                    if not got_any:
                        drops[f"tar_err:{owner_repo}:{type(exc).__name__}"] += 1
                finally:
                    proc.stdout.close()
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
                if got_any:
                    break

            if not dir_groups:
                drops[f"no_files:{owner_repo}"] += 1
                continue

            cap_b = int(cap_mb * 1_000_000)
            r_docs = r_bytes = 0
            for gkey in sorted(dir_groups):
                if r_bytes >= cap_b:
                    break
                files_in_g = sorted(dir_groups[gkey], key=lambda x: (1 if "test" in x[0].lower() else 0, 0 if x[0].endswith((".h", ".hpp", ".td")) else 1, x[0]))
                buf: list[str] = []
                buf_len = 0
                buf_langs: Counter[str] = Counter()
                bundle_idx = 0

                def flush_bundle():
                    nonlocal kept, kept_b, r_docs, r_bytes, bundle_idx
                    if not buf:
                        return
                    packed = f"# [Classical Repo: {owner_repo} | License: {lic_raw} | Module: {gkey}]\n\n" + "\n\n".join(buf)
                    if len(packed) < 1200:
                        return
                    dom_lang = buf_langs.most_common(1)[0][0]
                    bundle_idx += 1
                    rec = {
                        "id": f"l0_code:classical:{slug}:{gkey.replace('/', '_')}:b{bundle_idx}",
                        "source": f"l0_code_classical:{owner_repo}",
                        "stage": "cpt",
                        "pillar": "L0_replay",
                        "license_tier": "tier1_permissive",
                        "license_raw": lic_raw,
                        "domain": f"l0_code:{dom_lang}",
                        "language": dom_lang,
                        "text": packed,
                        "meta": {"subsource": f"github:{owner_repo}", "module": gkey, "packed_files": len(buf), "repo_packed_long": len(packed) >= 28_000},
                    }
                    c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    nb = len(packed.encode("utf-8", errors="ignore"))
                    kept += 1
                    kept_b += nb
                    r_docs += 1
                    r_bytes += nb

                for rel, lg, body in files_in_g:
                    chunk = f"# === File: {rel} ===\n{body}"
                    if buf and buf_len + len(chunk) > 95_000:
                        flush_bundle()
                        buf, buf_len, buf_langs = [], 0, Counter()
                        if r_bytes >= cap_b:
                            break
                    buf.append(chunk)
                    buf_len += len(chunk) + 2
                    buf_langs[lg] += len(body)
                if r_bytes < cap_b:
                    flush_bundle()

            repo_stats[owner_repo] = {"docs": r_docs, "utf8_mb": round(r_bytes / 1e6, 2), "license": lic_raw}
            print(f"  [L0-CLASSICAL] {owner_repo:<20} docs={r_docs:>4} utf8={r_bytes/1e6:>5.1f} MB (streamed tar, 0 disk clone)", flush=True)

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "classical_repos", "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "repos": repo_stats, "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-CODE-CLASSICAL-DONE] kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) ({st['elapsed_s']}s)", flush=True)
    return st


# ---------------------------------------------------------------------------
# BUCKET 2: L0 MATH (30% target, ~1,250 MB UTF-8)
# ---------------------------------------------------------------------------
MATH_BLOCKED_DOMAINS = frozenset({
    "everydaycalculation.com", "answers.everydaycalculation.com", "metanumbers.com",
    "convertoctopus.com", "gcflcm.com", "casestudyhelp.com", "assignmentexpert.com",
    "myassignmenthelp.com", "essaytyper.com", "chegg.com", "bartleby.com", "numerade.com",
    "gauthmath.com", "education.com", "winnerswire.com", "riddledude.com", "mathstoon.com",
    "oddsmonkey.com", "homeworkcheg.com", "studypug.com", "storyofmathematics.com",
    "numbersaplenty.com", "whatisconvert.com", "coursehero.com", "schooltube.com",
    "pdfslide.net", "magemath.com", "showmethephysics.com", "factorization.info",
    "slideserve.com", "javatpoint.com", "cuemath.com", "byjus.com", "toppr.com",
    "testbook.com", "vedantu.com", "doubtnut.com", "brainly.com", "brainly.in",
})

RE_MATH_BAD_CHROME = re.compile(
    r"(?i)(?:plagiarism[\s\-]free|hire a tutor|get homework help now|order now|buy essay|"
    r"this preview shows page \d|sign up to view the full content|does not support the canvas element|"
    r"on this page we will define the gcf of|here is the next gcf on our list|matched betting|"
    r"subscribe to our youtube channel|open in app\s*$|download pdf|free worksheets)"
)


def clean_math_prose(
    text: str,
    url: str,
    decontam: DecontaminatorV3,
    min_chars: int = 400,
    max_chars: int = 240_000,
) -> tuple[str | None, str]:
    dom = domain_of_url(url)
    if dom in MATH_BLOCKED_DOMAINS or dom.endswith(".web.app"):
        return None, "blocked_domain"
    if is_quantum_domain(dom):
        return None, "domain_first_quantum_url"

    s = unescape_prose(normalize_base(text))
    if RE_PUA.search(s):
        s = s.translate(_WIN_SYMBOL_PUA_MAP)
        if RE_PUA.search(s):
            return None, "unmappable_pua"
    if has_sft_or_secret_fast(s):
        return None, "sft_or_secret"
    if has_forbidden_lic_fast(s):
        return None, "nc_or_sa_text"
    if has_quantum_prose_en_fast(s) or has_quantum_code_fast(s):
        return None, "domain_first_quantum_prose"
    if RE_MATH_BAD_CHROME.search(s[:1500]):
        return None, "seo_or_homework_mill"
    if len(RE_NON_EN_SCRIPT.findall(s[:2500])) >= 15:
        return None, "non_english"

    s, _ = strip_all_rights_tail(s)
    s = RE_HTML_TAG.sub(" ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if RE_ALL_RIGHTS.search(s):
        return None, "residual_all_rights"

    sl = s.lstrip()
    if not sl or sl[0].islower() or sl.startswith(("http://", "https://", "...")):
        return None, "truncated_lowercase_start"
    if len(s) < min_chars or len(s) > max_chars:
        return None, "length_out_of_range"
    alpha = sum(1 for c in s if c.isalpha())
    if alpha / max(1, len(s)) < 0.42:
        return None, "low_alpha_garble"
    rep_bad, rep_r = has_high_repetition(s, max_line_dup=0.28, max_ngram_dup=0.24)
    if rep_bad:
        return None, rep_r

    bad, d_reason = check_decontam_any(decontam, s, is_code=False, source_path=url)
    if bad:
        return None, f"decontam:{d_reason}"
    return s, "ok"


def build_math_part_v3_single(tag: str, src_zst: Path, out_zst: Path, decontam) -> dict[str, Any]:
    """Fast watchdog-proof Domain-First + v4-decontam scrub of one v3 math file."""
    t0 = time.time()
    drops: Counter[str] = Counter()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)
    dctx = zstd.ZstdDecompressor()
    with open(src_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for ln in io.TextIOWrapper(r, encoding="utf-8"):
            if not ln.strip():
                continue
            scanned += 1
            rec = json.loads(ln)
            rid = str(rec["id"])
            s = rec["text"]
            dom = domain_of_url(rid)
            if is_quantum_domain(dom) or has_quantum_prose_en_fast(s) or has_quantum_code_fast(s):
                drops["domain_first_quantum"] += 1
                continue
            if has_sft_or_secret_fast(s) or RE_PUA.search(s) or has_forbidden_lic_fast(s):
                drops["hygiene_v4"] += 1
                continue
            bad, d_rsn = check_decontam_any(decontam, s, is_code=False, source_path=rid)
            if bad:
                drops[f"decontam:{d_rsn}"] += 1
                continue
            out_rec = {
                "id": f"l0_math:{tag}:{rid.split(':', 1)[-1]}",
                "source": f"l0_math_{tag}",
                "stage": "cpt",
                "pillar": "L0_replay",
                "license_tier": "tier1_permissive",
                "license_raw": "odc-by",
                "domain": "l0_math",
                "language": "en",
                "text": s,
                "meta": {"subsource": f"v3_{tag}", "url_domain": dom},
            }
            c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
            kept += 1
            kept_b += len(s.encode("utf-8", errors="ignore"))
    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": f"math_v3_{tag}", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-MATH-V3:{tag}] {scanned:,} -> {kept:,} ({st['utf8_mb']:.2f} MB UTF-8) drops={dict(drops)} ({st['elapsed_s']}s)", flush=True)
    return st


def build_math_part_megamath(
    variant: str,
    shards: list[str],
    target_mb: float,
    tmp_dir: Path,
    out_zst: Path,
    decontam: DecontaminatorV3,
    min_score: float = 0.72,
) -> dict[str, Any]:
    """Download 1 MegaMath parquet at a time, filter cleanly, delete parquet immediately (< 1 GB temp!)."""
    t0 = time.time()
    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    seen_eh: set[str] = set()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    re_math_strong = re.compile(
        r"(?:\\frac|\\sum|\\int|\\sqrt|\\matrix|\\begin\{(?:equation|align|pmatrix|bmatrix)\}|"
        r"\b(?:theorem|lemma|proof|corollary|eigenvalue|eigenvector|determinant|derivative|integral|"
        r"polynomial|matrix|matrices|differential equation|probability|variance|combinatorics|"
        r"linear algebra|calculus|gradient|optimization|fourier|laplace|algorithm|complexity)\b)",
        re.I,
    )

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for shard_rel in shards:
            if kept_b >= target_b:
                break
            pq_path = tmp_dir / Path(shard_rel).name
            url = f"https://hf-mirror.com/datasets/LLM360/MegaMath/resolve/main/{shard_rel}"
            if not curl_download(url, pq_path, max_time=360):
                drops["download_failed"] += 1
                continue
            try:
                pf = pq.ParquetFile(pq_path)
                row_idx = 0
                for batch in pf.iter_batches(batch_size=2048):
                    if kept_b >= target_b:
                        break
                    cols = batch.to_pydict()
                    texts = cols.get("text") or []
                    urls = cols.get("url") or [""] * len(texts)
                    langs = cols.get("lang") or ["en"] * len(texts)
                    scores = cols.get("math_score") or [1.0] * len(texts)
                    for txt, u, lg, sc in zip(texts, urls, langs, scores):
                        ri = row_idx
                        row_idx += 1
                        if kept_b >= target_b:
                            break
                        scanned += 1
                        if str(lg or "en").lower() != "en":
                            drops["non_en_lang"] += 1
                            continue
                        try:
                            fsc = float(sc) if sc is not None else 1.0
                        except Exception:
                            fsc = 0.0
                        if variant == "web-pro" and fsc < min_score:
                            drops["low_math_score"] += 1
                            continue
                        s_raw = str(txt or "")
                        if variant == "text-code-block" and "```" not in s_raw and "def " not in s_raw and "#include" not in s_raw:
                            drops["no_code_block"] += 1
                            continue
                        if len(set(re_math_strong.findall(s_raw[:6000]))) < 2:
                            drops["weak_math_signal"] += 1
                            continue
                        s, rsn = clean_math_prose(s_raw, str(u or ""), decontam, min_chars=500, max_chars=240_000)
                        if s is None:
                            drops[rsn] += 1
                            continue
                        eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
                        if eh in seen_eh:
                            drops["exact_dup"] += 1
                            continue
                        seen_eh.add(eh)
                        dom = domain_of_url(str(u or ""))
                        doc_id = f"l0_math:megamath_{variant}:{Path(shard_rel).stem}_{ri}"
                        if u and str(u).startswith("http"):
                            doc_id = f"l0_math:megamath_{variant}:{u}"
                        out_rec = {
                            "id": doc_id,
                            "source": f"l0_math_megamath_{variant.replace('-', '_')}",
                            "stage": "cpt",
                            "pillar": "L0_replay",
                            "license_tier": "tier1_permissive",
                            "license_raw": "odc-by",
                            "domain": "l0_math",
                            "language": "en",
                            "text": s,
                            "meta": {"subsource": f"LLM360/MegaMath:{variant}", "url_domain": dom, "math_score": round(fsc, 4)},
                        }
                        c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
                        kept += 1
                        kept_b += len(s.encode("utf-8", errors="ignore"))
            finally:
                pq_path.unlink(missing_ok=True)
            print(f"  [L0-MATH-MEGAMATH:{variant}] shard={shard_rel} scanned={scanned:,} kept={kept:,} utf8={kept_b/1e6:.1f}/{target_mb:.0f} MB ({time.time()-t0:.0f}s)", flush=True)

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": f"megamath_{variant}", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-MATH-MEGAMATH:{variant}-DONE] kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) ({st['elapsed_s']}s)", flush=True)
    return st


# ---------------------------------------------------------------------------
# BUCKET 3: L0 EN STEM (19% target, ~800 MB UTF-8 = >=60% peS2o + <=40% EssentialWeb + FineWeb-STEM)
# ---------------------------------------------------------------------------
PES2O_ALLOW_FIELDS = frozenset({
    "Computer Science", "Mathematics", "Engineering", "Physics", "Chemistry", "Materials Science",
})
PES2O_BLOCK_FIELDS = frozenset({
    "Medicine", "Biology", "Psychology", "Sociology", "Economics", "Business",
    "Art", "History", "Political Science", "Law", "Geography", "Philosophy",
    "Education", "Environmental Science", "Agricultural and Food Sciences", "Geology",
})
PES2O_PERMISSIVE_LIC = frozenset({"ccby", "ccby4", "ccby3", "cc0", "pd", "publicdomain", "cc-by", "cc-by-4.0", "cc-by-3.0", "cc0-1.0"})

RE_PES2O_INLINE_FUNDING = re.compile(
    r"(?im)^(?:Funding:|Acknowledgments?:|Conflicts? of Interest:|Author Contributions:|Data Availability Statement:|Institutional Review Board Statement:)[^\n]*$"
)


def build_stem_en_part_pes2o(
    shard_indices: list[int],
    target_mb: float,
    out_zst: Path,
    decontam: DecontaminatorV3,
    l1_exclude_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Stream non-quantum OA STEM papers directly from common-pile/pes2o_filtered via curl|gzip (0 disk temp!)."""
    t0 = time.time()
    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    seen_eh: set[str] = set()
    l1_excl = l1_exclude_ids or set()
    kept = kept_b = scanned = long_docs = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for sidx in shard_indices:
            if kept_b >= target_b:
                break
            url = f"https://hf-mirror.com/datasets/common-pile/pes2o_filtered/resolve/main/peS2o-{sidx:04d}.json.gz"
            gen = stream_url_lines(url, is_gz=True)
            try:
                for raw_ln in gen:
                    if kept_b >= target_b:
                        break
                    if not raw_ln.strip():
                        continue
                    scanned += 1
                    try:
                        obj = json.loads(raw_ln)
                    except Exception:
                        drops["json_err"] += 1
                        continue
                    pid = str(obj.get("id") or "")
                    if pid in l1_excl:
                        drops["l1_id_collision"] += 1
                        continue
                    meta = obj.get("metadata") or {}
                    lic_norm = re.sub(r"[^a-z0-9]", "", str(meta.get("oa_license") or "").lower())
                    if lic_norm not in PES2O_PERMISSIVE_LIC:
                        drops["non_permissive_oa_lic"] += 1
                        continue
                    pdf_src = str(meta.get("pdf_src") or "").lower()
                    if any(b in pdf_src for b in ("pubmed", "biorxiv", "medrxiv")):
                        drops["biomed_src"] += 1
                        continue
                    fields = set(meta.get("s2fieldsofstudy") or []) | set(meta.get("extfieldsofstudy") or [])
                    if not (fields & PES2O_ALLOW_FIELDS) or (fields & PES2O_BLOCK_FIELDS):
                        drops["non_stem_or_biomed_field"] += 1
                        continue

                    raw_t = str(obj.get("text") or "")
                    if len(raw_t) < 2000 or len(raw_t) > 220_000:
                        drops["length_out_of_range"] += 1
                        continue

                    # Extract any embedded arXiv ID BEFORE stripping margin stamp so we block L1 arXiv collisions
                    m_arx = re.search(r"arXiv:(\d{4}\.\d{4,5})", raw_t)
                    if m_arx and m_arx.group(1) in l1_excl:
                        drops["l1_arxiv_collision"] += 1
                        continue

                    s = unescape_prose(normalize_base(raw_t))
                    if RE_PUA.search(s):
                        s = s.translate(_WIN_SYMBOL_PUA_MAP)
                        if RE_PUA.search(s):
                            drops["unmappable_pua"] += 1
                            continue
                    if has_sft_or_secret_fast(s):
                        drops["sft_or_secret"] += 1
                        continue
                    if has_forbidden_lic_fast(s):
                        drops["nc_or_sa_text"] += 1
                        continue
                    # Strict Domain-First Quantum Paper Exclusion!
                    if has_quantum_prose_en_fast(s) or has_quantum_code_fast(s):
                        drops["domain_first_quantum_paper"] += 1
                        continue
                    if len(RE_NON_EN_SCRIPT.findall(s[:3000])) >= 25:
                        drops["non_english"] += 1
                        continue

                    s = RE_ARXIV_MARGIN.sub(" ", s)
                    s = RE_PES2O_INLINE_FUNDING.sub("", s)
                    s, _ = strip_all_rights_tail(s)
                    s = RE_HTML_TAG.sub(" ", s)
                    s = re.sub(r"\n{3,}", "\n\n", s).strip()
                    if RE_ALL_RIGHTS.search(s):
                        drops["residual_all_rights"] += 1
                        continue
                    if len(s) < 2000 or s.lstrip()[:1].islower():
                        drops["short_or_lowercase_start"] += 1
                        continue
                    alpha = sum(1 for ch in s if ch.isalpha())
                    if alpha / max(1, len(s)) < 0.55:
                        drops["low_alpha_ocr_garble"] += 1
                        continue
                    rep_bad, rep_r = has_high_repetition(s, max_line_dup=0.28, max_ngram_dup=0.22)
                    if rep_bad:
                        drops[rep_r] += 1
                        continue
                    bad, d_reason = check_decontam_any(decontam, s, is_code=False, source_path=f"pes2o:{pid}")
                    if bad:
                        drops[f"decontam:{d_reason}"] += 1
                        continue
                    eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
                    if eh in seen_eh:
                        drops["exact_dup"] += 1
                        continue
                    seen_eh.add(eh)

                    primary_f = sorted(fields & PES2O_ALLOW_FIELDS)[0]
                    field_counts[primary_f] += 1
                    lic_std = "cc0-1.0" if lic_norm in ("cc0", "pd", "publicdomain", "cc010") else "cc-by-4.0"
                    out_rec = {
                        "id": f"l0_stem_en:pes2o:{pid}",
                        "source": "l0_stem_en_pes2o",
                        "stage": "cpt",
                        "pillar": "L0_replay",
                        "license_tier": "tier1_permissive",
                        "license_raw": lic_std,
                        "domain": f"l0_stem_en:paper:{primary_f.lower().replace(' ', '_')}",
                        "language": "en",
                        "text": s,
                        "meta": {"subsource": "common-pile/pes2o_filtered", "fields": sorted(fields & PES2O_ALLOW_FIELDS), "oa_license": meta.get("oa_license")},
                    }
                    c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    kept += 1
                    kept_b += len(s.encode("utf-8", errors="ignore"))
                    if len(s) >= 32_000:
                        long_docs += 1
                    if kept % 500 == 0:
                        print(f"  [L0-STEM-EN-PES2O] shard={sidx:04d} scanned={scanned:,} kept={kept:,} long={long_docs:,} utf8={kept_b/1e6:.1f}/{target_mb:.0f} MB ({time.time()-t0:.0f}s)", flush=True)
            finally:
                gen.close()
            print(f"  [L0-STEM-EN-PES2O] shard={sidx:04d} scanned={scanned:,} kept={kept:,} long>=32Kc={long_docs:,} utf8={kept_b/1e6:.1f}/{target_mb:.0f} MB fields={dict(field_counts)} ({time.time()-t0:.0f}s)", flush=True)

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "pes2o_nonquantum", "scanned": scanned, "kept": kept, "long_docs_ge32kc": long_docs, "utf8_mb": round(kept_b / 1e6, 2), "fields": dict(field_counts), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-STEM-EN-PES2O-DONE] kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8, long={long_docs:,}) ({st['elapsed_s']}s)", flush=True)
    return st


# EssentialWeb Dewey prefixes for core non-quantum STEM (CS, Math, Physics, Chemistry, Engineering)
ESSENTIAL_STEM_DEWEY = ("004", "005", "006", "51", "53", "54", "620", "621")


def build_stem_en_part_essential(
    target_mb: float,
    tmp_dir: Path,
    out_zst: Path,
    decontam,
    max_parquets: int = 8,
) -> dict[str, Any]:
    """Download 1 EssentialAI/essential-web-v1.0 parquet at a time via deterministic filenames (0 API calls), filter by Dewey STEM, delete immediately."""
    t0 = time.time()
    shards = [f"data/crawl=CC-MAIN-2017-47/train-{i:05d}-of-03177.parquet" for i in range(max_parquets)]

    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    dewey_counts: Counter[str] = Counter()
    seen_eh: set[str] = set()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for shard_rel in shards:
            if kept_b >= target_b:
                break
            pq_path = tmp_dir / f"eweb_{Path(shard_rel).name}"
            url = f"https://hf-mirror.com/datasets/EssentialAI/essential-web-v1.0/resolve/main/{shard_rel}"
            if not curl_download(url, pq_path, max_time=300):
                drops["download_failed"] += 1
                continue
            try:
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=1024, columns=["id", "text", "metadata", "eai_taxonomy"]):
                    if kept_b >= target_b:
                        break
                    cols = batch.to_pydict()
                    for rid, txt, meta, tax in zip(cols["id"], cols["text"], cols["metadata"], cols["eai_taxonomy"]):
                        if kept_b >= target_b:
                            break
                        scanned += 1
                        if not isinstance(tax, dict):
                            drops["no_tax"] += 1
                            continue
                        fdc = (tax.get("free_decimal_correspondence") or {}).get("primary") or {}
                        code = str(fdc.get("code") or "")
                        if not code.startswith(ESSENTIAL_STEM_DEWEY):
                            drops["non_stem_dewey"] += 1
                            continue
                        # Check reasoning depth & technical correctness when present
                        rd = (tax.get("reasoning_depth") or {}).get("primary") or {}
                        tc = (tax.get("technical_correctness") or {}).get("primary") or {}
                        try:
                            if rd.get("code") is not None and int(rd["code"]) < 2:
                                drops["low_reasoning_depth"] += 1
                                continue
                            if tc.get("code") is not None and int(tc["code"]) < 3:
                                drops["low_tech_correctness"] += 1
                                continue
                        except Exception:
                            pass
                        u = str((meta or {}).get("url") or "")
                        dom = domain_of_url(u)
                        if is_quantum_domain(dom):
                            drops["domain_first_quantum_url"] += 1
                            continue
                        s = unescape_prose(normalize_base(str(txt or "")))
                        if RE_PUA.search(s):
                            s = s.translate(_WIN_SYMBOL_PUA_MAP)
                            if RE_PUA.search(s):
                                drops["unmappable_pua"] += 1
                                continue
                        if has_sft_or_secret_fast(s):
                            drops["sft_or_secret"] += 1
                            continue
                        if has_forbidden_lic_fast(s):
                            drops["nc_or_sa_text"] += 1
                            continue
                        if has_quantum_prose_en_fast(s) or has_quantum_code_fast(s):
                            drops["domain_first_quantum_prose"] += 1
                            continue
                        if len(RE_NON_EN_SCRIPT.findall(s[:2500])) >= 20:
                            drops["non_english"] += 1
                            continue
                        s, _ = strip_all_rights_tail(s)
                        s = RE_HTML_TAG.sub(" ", s)
                        s = re.sub(r"\n{3,}", "\n\n", s).strip()
                        if RE_ALL_RIGHTS.search(s):
                            drops["residual_all_rights"] += 1
                            continue
                        sl = s.lstrip()
                        if len(s) < 600 or len(s) > 200_000 or sl[0].islower() or sl.startswith(("http://", "https://", "...")):
                            drops["length_or_lead"] += 1
                            continue
                        alpha = sum(1 for ch in s if ch.isalpha())
                        if alpha / max(1, len(s)) < 0.55:
                            drops["low_alpha"] += 1
                            continue
                        rep_bad, rep_r = has_high_repetition(s, max_line_dup=0.25, max_ngram_dup=0.22)
                        if rep_bad:
                            drops[rep_r] += 1
                            continue
                        bad, d_reason = check_decontam_any(decontam, s, is_code=False, source_path=u)
                        if bad:
                            drops[f"decontam:{d_reason}"] += 1
                            continue
                        eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
                        if eh in seen_eh:
                            drops["exact_dup"] += 1
                            continue
                        seen_eh.add(eh)
                        dewey_counts[code[:3]] += 1
                        out_rec = {
                            "id": f"l0_stem_en:essential:{rid}",
                            "source": "l0_stem_en_essential_web",
                            "stage": "cpt",
                            "pillar": "L0_replay",
                            "license_tier": "tier1_permissive",
                            "license_raw": "odc-by",
                            "domain": f"l0_stem_en:web:{code[:3]}",
                            "language": "en",
                            "text": s,
                            "meta": {"subsource": "EssentialAI/essential-web-v1.0", "dewey": code, "url_domain": dom},
                        }
                        c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
                        kept += 1
                        kept_b += len(s.encode("utf-8", errors="ignore"))
            finally:
                pq_path.unlink(missing_ok=True)
            print(f"  [L0-STEM-EN-EWEB] shard={Path(shard_rel).name} scanned={scanned:,} kept={kept:,} utf8={kept_b/1e6:.1f}/{target_mb:.0f} MB ({time.time()-t0:.0f}s)", flush=True)

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "essential_web_stem", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "dewey": dict(dewey_counts.most_common(12)), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-STEM-EN-EWEB-DONE] kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) ({st['elapsed_s']}s)", flush=True)
    return st


RE_EN_STEM_STRONG = re.compile(
    r"(?i)\b(?:algorithm|algorithms|data structure|compiler|compilers|operating system|cpu|gpu|memory|kernel|"
    r"protocol|tcp|http|encryption|cryptography|database|sql|neural network|machine learning|regression|"
    r"equation|equations|theorem|lemma|proof|polynomial|derivative|integral|calculus|matrix|matrices|vector|vectors|"
    r"eigenvalue|eigenvector|determinant|fourier|laplace|probability|statistics|variance|standard deviation|bayesian|"
    r"graph theory|combinatorics|prime number|geometry|trigonometry|logarithm|exponential|differential|"
    r"physics|velocity|acceleration|momentum|force|gravity|gravitational|thermodynamics|entropy|enthalpy|"
    r"electromagnetism|electromagnetic|magnetic field|electric field|voltage|current|resistance|resistor|capacitor|"
    r"inductor|transistor|semiconductor|circuit|wavelength|frequency|spectrum|optics|diffraction|refraction|laser|"
    r"fluid dynamics|viscosity|pressure|density|kinetic energy|potential energy|oscillation|resonance|"
    r"chemistry|chemical|molecule|molecules|molecular|atomic|atom|electron|proton|neutron|isotope|ion|ionic|"
    r"covalent|catalyst|catalysis|polymer|oxidation|reduction|acid|alkali|stoichiometry|crystallography|alloy|"
    r"engineering|mechanical|electrical|aerospace|robotics|control theory|signal processing|bandwidth|modulation|"
    r"astronomy|astrophysics|telescope|orbital|planetary|spectroscopy|geophysics|seismology|numerical)\b"
)
RE_EN_STEM_NEG_OFFTOPIC = re.compile(
    r"(?i)\b(?:creationism|institute for creation research|bible|scripture|sermon|church|pastor|"
    r"celebrity|hollywood|recipe|cookbook|horoscope|astrology|tarot|wedding|fashion|cosmetics|"
    r"diabetes|insulin|pregnancy|lesbian|homosexual|psychotherapy|counseling|nursing|patient|patients|hospital|symptom|symptoms|diagnosis|chemotherapy|surgery)\b"
)


def build_stem_en_part_fineweb(v3_fw_zst: Path, target_mb: float, out_zst: Path, decontam) -> dict[str, Any]:
    """Select high-density non-quantum STEM subset of verified v3 replay_fineweb_edu_en (no Cosmopedia!)."""
    t0 = time.time()
    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)
    with open(v3_fw_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for ln in io.TextIOWrapper(r, encoding="utf-8"):
            if kept_b >= target_b:
                break
            if not ln.strip():
                continue
            scanned += 1
            rec = json.loads(ln)
            s = rec["text"]
            if has_quantum_prose_en_fast(s) or has_quantum_code_fast(s):
                drops["domain_first_quantum"] += 1
                continue
            if has_sft_or_secret_fast(s) or has_forbidden_lic_fast(s):
                drops["hygiene_v4"] += 1
                continue
            if len(set(m.lower() for m in RE_EN_STEM_NEG_OFFTOPIC.findall(s[:5000]))) >= 2:
                drops["offtopic_med_religion"] += 1
                continue
            if len(set(m.lower() for m in RE_EN_STEM_STRONG.findall(s[:8000]))) < 4:
                drops["non_stem_general"] += 1
                continue
            bad, d_rsn = check_decontam_any(decontam, s, is_code=False, source_path=str(rec["id"]))
            if bad:
                drops[f"decontam:{d_rsn}"] += 1
                continue
            out_rec = {
                "id": f"l0_stem_en:fineweb:{rec['id'].split(':', 1)[-1]}",
                "source": "l0_stem_en_fineweb_edu",
                "stage": "cpt",
                "pillar": "L0_replay",
                "license_tier": "tier1_permissive",
                "license_raw": "odc-by",
                "domain": "l0_stem_en:web_edu",
                "language": "en",
                "text": s,
                "meta": {"subsource": "HuggingFaceTB/smollm-corpus__fineweb-edu-dedup"},
            }
            c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
            kept += 1
            kept_b += len(s.encode("utf-8", errors="ignore"))
    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "fineweb_edu_stem", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-STEM-EN-FW] scanned={scanned:,} kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) ({st['elapsed_s']}s)", flush=True)
    return st


# ---------------------------------------------------------------------------
# BUCKET 4: L0 ZH STEM (16% target, ~670 MB UTF-8 — Pure Non-Quantum Chinese STEM!)
# ---------------------------------------------------------------------------
# Reuse battle-tested v3 Round-6 Chinese STEM cleaner from expand_zh_stem.py + strict Domain-First quantum scrub!
sys.path.insert(0, str(REPO_ROOT / "pipeline" / "v3" / "cleaners"))
import expand_zh_stem as _zh_mod  # noqa: E402


def clean_zh_nonquantum_stem(text: str, score: float, src: str) -> tuple[str | None, str, dict[str, Any]]:
    # Raise length cap to 200K chars for long Chinese STEM docs while enforcing ALL Round-6 zero-noise gates!
    if score < 0.80:
        return None, "low_edu_score", {}
    if src == "IndustryCorpus2":
        return None, "excluded_industrycorpus2", {}
    if has_sft_or_secret_fast(text):
        return None, "sft_or_secret", {}
    # Strict Domain-First Chinese + English quantum exclusion!
    if has_quantum_prose_zh_fast(text) or has_quantum_code_fast(text):
        return None, "domain_first_quantum_zh", {}
    # Temporarily handle long docs (>80K) up to 200K by passing through _zh_mod's cleaner if <=80K, else clean directly
    if len(text) <= 80_000:
        s, reason, meta = _zh_mod.clean_and_filter_zh_row(text, score, src)
        if s is None:
            return None, reason, {}
        if meta.get("subtopic") == "zh_stem_quantum_physics" or has_quantum_prose_zh_fast(s):
            return None, "domain_first_quantum_zh", {}
        return s, "ok", meta
    elif len(text) <= 200_000:
        # Clean long Chinese STEM treatise with exact same rules
        head_ok, reason, meta = _zh_mod.clean_and_filter_zh_row(text[:75_000], score, src)
        if head_ok is None:
            return None, reason, {}
        s = _zh_mod.strip_zh_tail_noise(html.unescape(html.unescape(normalize_base(text))).replace("\u00a0", " "))
        if RE_PUA.search(s) or _zh_mod.RE_ZH_NEG_HARD.search(s) or _zh_mod.RE_ZH_NEWSWIRE_ANYWHERE.search(s) or has_quantum_prose_zh_fast(s):
            return None, "long_zh_neg_or_quantum", {}
        if len(set(_zh_mod.RE_ZH_CLINICAL_MED.findall(s))) >= 2:
            return None, "clinical_medicine_offtopic", {}
        s = _zh_mod.RE_HTML_TAG.sub(" ", s)
        s = _zh_mod.RE_WIKI_CITE_ZH.sub("", s)
        s = re.sub(r"\n{3,}", "\n\n", s).strip()
        if len(s) < 1000 or _zh_mod.RE_POST_CLEAN_RESIDUAL_NOISE.search(s):
            return None, "long_zh_residual_noise", {}
        return s, "ok", meta
    return None, "too_long", {}


def build_stem_zh_part_v3(v3_zh_zst: Path, out_zst: Path, decontam) -> tuple[dict[str, Any], set[int]]:
    """Ingest non-quantum slice of verified v3 replay_fineweb_edu_zh_stem + v4 5-level decontam."""
    t0 = time.time()
    drops: Counter[str] = Counter()
    seen_shards: set[int] = set()
    kept = kept_b = scanned = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)
    with open(v3_zh_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for ln in io.TextIOWrapper(r, encoding="utf-8"):
            if not ln.strip():
                continue
            scanned += 1
            rec = json.loads(ln)
            m_id = re.search(r":p2_(\d+)_", str(rec.get("id") or ""))
            if m_id:
                seen_shards.add(int(m_id.group(1)))
            s = rec["text"]
            meta = rec.get("meta") or {}
            if meta.get("subtopic") == "zh_stem_quantum_physics" or has_quantum_prose_zh_fast(s) or has_quantum_code_fast(s):
                drops["domain_first_quantum_zh"] += 1
                continue
            if has_sft_or_secret_fast(s) or has_forbidden_lic_fast(s) or RE_PUA.search(s):
                drops["hygiene_v4"] += 1
                continue
            bad, d_rsn = check_decontam_any(decontam, s, is_code=False, source_path=str(rec["id"]))
            if bad:
                drops[f"decontam:{d_rsn}"] += 1
                continue
            out_rec = {
                "id": f"l0_stem_zh:{rec['id'].split(':', 1)[-1]}",
                "source": "l0_stem_zh_fineweb_edu_v21",
                "stage": "cpt",
                "pillar": "L0_replay",
                "license_tier": "tier1_permissive",
                "license_raw": "apache-2.0",
                "domain": f"l0_stem_zh:{meta.get('subtopic', 'zh_stem')}",
                "language": "zh",
                "text": s,
                "meta": meta,
            }
            c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
            kept += 1
            kept_b += len(s.encode("utf-8", errors="ignore"))
    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": "zh_v3_nonquantum", "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "seen_shards": len(seen_shards), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-STEM-ZH-V3] {scanned:,} -> {kept:,} ({st['utf8_mb']:.2f} MB UTF-8) seen_shards={len(seen_shards)} drops={dict(drops)} ({st['elapsed_s']}s)", flush=True)
    return st, seen_shards


def build_stem_zh_expand_chunk(
    urls_json: Path,
    chunk_idx: int,
    shards_per_chunk: int,
    target_mb: float,
    tmp_dir: Path,
    out_zst: Path,
    decontam: DecontaminatorV3,
    skip_first_n_plan: int = 920,
) -> dict[str, Any]:
    """Watchdog-proof single-chunk Chinese STEM expansion from untouched train-part2 shards (>920)."""
    t0 = time.time()
    urls_map = json.loads(urls_json.read_text(encoding="utf-8"))
    all_zh = urls_map["opencsg/Fineweb-Edu-Chinese-V2.1__default"]
    part2 = [u for u in all_zh if "/train-part2/" in u["url"]]
    plan = _zh_mod.build_strided_shard_order(part2)
    start = skip_first_n_plan + chunk_idx * shards_per_chunk
    chunk_plan = plan[start : start + shards_per_chunk]

    target_b = int(target_mb * 1_000_000)
    drops: Counter[str] = Counter()
    seen_eh: set[str] = set()
    kept = kept_b = scanned = shards_done = 0
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for sidx, finfo in chunk_plan:
            if kept_b >= target_b:
                break
            pq_path = tmp_dir / f"zh_v4_{sidx:05d}.parquet"
            m_url = finfo["url"].replace("https://huggingface.co", "https://hf-mirror.com")
            if not curl_download(m_url, pq_path, max_time=90):
                drops["download_failed"] += 1
                continue
            shards_done += 1
            try:
                pf = pq.ParquetFile(pq_path)
                row_idx = 0
                for batch in pf.iter_batches(batch_size=2048):
                    if kept_b >= target_b:
                        break
                    cols = batch.to_pydict()
                    texts = cols.get("text") or []
                    scores = cols.get("score") or [0.0] * len(texts)
                    sources = cols.get("source") or [""] * len(texts)
                    for txt, sc, src in zip(texts, scores, sources):
                        ri = row_idx
                        row_idx += 1
                        if kept_b >= target_b:
                            break
                        scanned += 1
                        s, reason, meta = clean_zh_nonquantum_stem(str(txt or ""), float(sc or 0.0), str(src or ""))
                        if s is None:
                            drops[reason] += 1
                            continue
                        bad, d_reason = check_decontam_any(decontam, s, is_code=False, source_path=f"p2_{sidx:05d}_{ri}")
                        if bad:
                            drops[f"decontam:{d_reason}"] += 1
                            continue
                        eh = hashlib.sha256(s.encode("utf-8")).hexdigest()
                        if eh in seen_eh:
                            drops["exact_dup"] += 1
                            continue
                        seen_eh.add(eh)
                        out_rec = {
                            "id": f"l0_stem_zh:p2_{sidx:05d}_{ri}",
                            "source": "l0_stem_zh_fineweb_edu_v21",
                            "stage": "cpt",
                            "pillar": "L0_replay",
                            "license_tier": "tier1_permissive",
                            "license_raw": "apache-2.0",
                            "domain": f"l0_stem_zh:{meta.get('subtopic', 'zh_stem')}",
                            "language": "zh",
                            "text": s,
                            "meta": meta,
                        }
                        c.write((json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8"))
                        kept += 1
                        kept_b += len(s.encode("utf-8", errors="ignore"))
            except Exception as exc:
                drops[f"parquet_err:{type(exc).__name__}"] += 1
            finally:
                pq_path.unlink(missing_ok=True)

    write_verified_zst(tmp_p, out_zst, kept)
    st = {"part": f"zh_chunk_{chunk_idx:02d}", "shards": shards_done, "scanned": scanned, "kept": kept, "utf8_mb": round(kept_b / 1e6, 2), "drops": dict(drops), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[L0-STEM-ZH-CHUNK:{chunk_idx:02d}] shards={shards_done} scanned={scanned:,} kept={kept:,} ({st['utf8_mb']:.2f} MB UTF-8) ({st['elapsed_s']}s)", flush=True)
    return st


# ---------------------------------------------------------------------------
# FINAL GLOBAL INTRA-L0 DEDUP + DOMAIN-FIRST SCRUB + EXACT QWEN3 TOKEN AUDIT
# ---------------------------------------------------------------------------
def finalize_one_bucket(
    bname: str,
    parts_dir: Path,
    out_dir: Path,
    audit_dir: Path,
    state_dir: Path,
    decontam: DecontaminatorV3 | None,
    domain_index_json: Path | None,
    qwen_tokenizer_dir: Path | None,
) -> None:
    """Watchdog-proof single-bucket finalize with persistent cross-bucket dedup state, Domain-First scrub, decontam & exact Qwen3 token audit."""
    t0 = time.time()
    state_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    bucket_map = {
        "l0_code_t1": (["code_classical_repos.jsonl.zst", "code_classical_mlir_scipy.jsonl.zst", "code_stackv2_v4s0.jsonl.zst", "code_stackv2_v4s1.jsonl.zst", "code_stackv2_v4s2.jsonl.zst", "code_swallow_py_long.jsonl.zst", "code_swallow_py_stage5.jsonl.zst", "code_swallow_py_stage5b.jsonl.zst", "code_swallow_py_stage5c.jsonl.zst", "code_swallow_py_stage4.jsonl.zst", "code_swallow_c_stage1.jsonl.zst", "code_opencoder.jsonl.zst"], True),
        "l0_math_t1": (["math_v3_finemath.jsonl.zst", "math_v3_infiweb.jsonl.zst", "math_megamath_webpro_a.jsonl.zst", "math_megamath_webpro_b.jsonl.zst", "math_megamath_tcb.jsonl.zst"], False),
        "l0_stem_en_t1": (["stem_en_pes2o_a.jsonl.zst", "stem_en_pes2o_b.jsonl.zst", "stem_en_pes2o_c.jsonl.zst", "stem_en_fineweb.jsonl.zst", "stem_en_essential.jsonl.zst"], False),
        "l0_stem_zh_t1": (["stem_zh_v3.jsonl.zst"] + sorted(p.name for p in parts_dir.glob("stem_zh_chunk_*.jsonl.zst")), False),
    }
    pnames, is_code_bucket = bucket_map[bname]

    # Load prior buckets' global dedup state (priority order: code -> math -> stem_en -> stem_zh)
    seen_ids: set[str] = set()
    seen_sha: set[str] = set()
    seen_url: set[str] = set()
    seen_p250: set[str] = set()
    order = ["l0_code_t1", "l0_math_t1", "l0_stem_en_t1", "l0_stem_zh_t1"]
    my_idx = order.index(bname)
    for prev_b in order[:my_idx]:
        sp = state_dir / f"{prev_b}_dedup.json"
        if sp.exists():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            seen_sha.update(sd.get("sha") or [])
            seen_url.update(sd.get("url") or [])
            seen_p250.update(sd.get("p250") or [])
    lsh = FastLSHDedup()

    dom_idx_obj = None
    dom_exact: set[str] = set()
    dom_urls: set[str] = set()
    dom_repos: set[str] = set()
    if domain_index_json and domain_index_json.exists():
        try:
            from pipeline.v4.export_domain_index import DomainExclusionIndex
            dom_idx_obj = DomainExclusionIndex.load(domain_index_json)
            print(f"[L0-FINAL:{bname}] Loaded DomainExclusionIndex ({domain_index_json.name})", flush=True)
        except Exception:
            didx = json.loads(domain_index_json.read_text(encoding="utf-8"))
            dom_exact = set(didx.get("exact_sha256") or [])
            dom_urls = set(didx.get("quantum_domains") or [])
            dom_repos = {str(x).lower() for x in (didx.get("l2_repos") or [])}

    tok = None
    if qwen_tokenizer_dir and qwen_tokenizer_dir.exists():
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(qwen_tokenizer_dir), local_files_only=True)
        except Exception:
            pass

    out_zst = out_dir / f"{bname}.jsonl.zst"
    tmp_p = out_zst.with_suffix(".final.part")
    drops: Counter[str] = Counter()
    sub_docs: Counter[str] = Counter()
    sub_bytes: Counter[str] = Counter()
    my_shas: list[str] = []
    my_urls: list[str] = []
    my_p250s: list[str] = []
    in_n = kept = kept_b = 0
    tok_total = tok_long_8k = docs_long_8k = 0
    rng = random.Random(9001 + my_idx)
    samples: list[dict[str, Any]] = []
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for pname in pnames:
            pp = parts_dir / pname
            if not pp.exists():
                print(f"  [WARN] Missing part {pp}, skipping", flush=True)
                continue
            dctx = zstd.ZstdDecompressor()
            with open(pp, "rb") as fin, dctx.stream_reader(fin) as r:
                for ln in io.TextIOWrapper(r, encoding="utf-8"):
                    if not ln.strip():
                        continue
                    in_n += 1
                    rec = json.loads(ln)
                    rid = str(rec["id"])
                    s = rec["text"]
                    meta = rec.get("meta") or {}

                    # Round-2 red-team polish: enforce clean <=32K-token char ceiling & zero autogen/NC leaks
                    max_final_c = 120_000 if is_code_bucket else 130_000
                    if len(s) > max_final_c:
                        drops["over_32k_ctx_cap"] += 1
                        continue
                    if is_code_bucket:
                        head15 = s[:1500]
                        if re.search(r"(?i)(?:generated by (?:nim|cython|bison|flex|swig|protoc|gperf|yacc|ragel|antlr|re2c|lemon|bindgen)|automatically generated|do not edit this file|do not modify by hand|this file was auto-generated)", head15):
                            drops["code_autogen_head"] += 1
                            continue
                        if re.search(r"(?i)(?:cc[\-\s]?by[\-\s]?nc|creative commons[^\n]{0,40}non[\-\s]?commercial|for non[\-\s]?commercial use only)", head15):
                            drops["code_nc_head"] += 1
                            continue
                    elif bname == "l0_stem_en_t1" and rec.get("source") == "l0_stem_en_essential_web":
                        # Round-2 strict academic STEM gate for EssentialWeb (purges consumer tech-support/forums/e-commerce/blogs!)
                        if re.search(
                            r"(?i)(?:\\015|\\012|flag for a moderator|message \d+ of \d+|reputation above|members list|"
                            r"owners manual|having problems with your|call us:|our part #|log in\s*::\s*register|"
                            r"posted by on|\b1 answer\b|answers\s*:|\badvertisements\b|hello gamers|\bplumbing\b|"
                            r"talkback\[s\]|forum\s*»|support\s*»|subscribe to our|buy now|add to cart|free shipping|"
                            r"price:\s*\$|troubleshooting|\bnotebook\b|\blaptop\b|\bprinter\b|\brouter\b|\bwi-?fi\b|"
                            r"\biphone\b|\bandroid\b|windows (?:7|8|10|xp|vista)|chrome browser|\bfirefox\b|"
                            r"select date in calendar|share this post|leave a reply|leave a comment|post a comment|"
                            r"sign up for free|create an account|forgot password|my account|shopping cart|checkout)",
                            s[:6000],
                        ):
                            drops["essential_forum_support_junk"] += 1
                            continue
                        dewey_c = str(meta.get("dewey") or "")
                        min_kw = 4 if dewey_c.startswith(("51", "53", "54")) else 7
                        if len(set(m.lower() for m in RE_EN_STEM_STRONG.findall(s[:8000]))) < min_kw:
                            drops["essential_low_stem_density"] += 1
                            continue
                        if len(set(m.lower() for m in RE_EN_STEM_NEG_OFFTOPIC.findall(s[:5000]))) >= 2:
                            drops["essential_offtopic"] += 1
                            continue
                    elif bname == "l0_math_t1":
                        if "this solution is locked" in s[:1500].lower():
                            drops["math_locked_stub"] += 1
                            continue
                    if not is_code_bucket:
                        # Zero-tolerance prose/math/STEM final hygiene gate (0 NC, 0 All-Rights-Reserved, 0 HTML tags)
                        if re.search(r"(?i)(?:cc[\-\s]?by[\-\s]?nc|creative commons[^\n]{0,40}non[\-\s]?commercial|for non[\-\s]?commercial use only)", s):
                            drops["prose_nc_body"] += 1
                            continue
                        if RE_ALL_RIGHTS.search(s):
                            drops["prose_all_rights"] += 1
                            continue
                        if RE_HTML_TAG.search(s):
                            s = RE_HTML_TAG.sub(" ", s)
                            s = re.sub(r"\n{3,}", "\n\n", s).strip()
                            if RE_HTML_TAG.search(s) or len(s) < 400 or s.lstrip()[:1].islower():
                                drops["prose_html_tag"] += 1
                                continue
                            rec["text"] = s

                    repo_l = str(meta.get("repo_name") or "").lower()
                    u_dom = domain_of_url(rid) or str(meta.get("url_domain") or "")
                    if dom_idx_obj is not None:
                        u_full = rid.split(":", 1)[1] if ":http" in rid else (f"https://{u_dom}/" if u_dom else "")
                        title_guess = s.split("\n", 1)[0].strip()[:220] if not is_code_bucket else ""
                        b_arg = "pes2o" if "pes2o" in str(rec.get("source") or "") else bname
                        hit_dom, dom_rsn = dom_idx_obj.check_l0_doc(
                            s,
                            url=u_full,
                            repo_name=repo_l,
                            title=title_guess,
                            bucket=b_arg,
                            metadata=meta,
                            check_minhash=True,
                        )
                        if hit_dom:
                            drops[f"domain_idx:{dom_rsn}"] += 1
                            continue
                    else:
                        if repo_l and repo_l in dom_repos:
                            drops["domain_index_l2_repo"] += 1
                            continue
                        if u_dom and (u_dom in dom_urls or is_quantum_domain(u_dom)):
                            drops["domain_index_quantum_url"] += 1
                            continue
                        raw_sha = hashlib.sha256(s.encode("utf-8")).hexdigest()
                        if raw_sha in dom_exact:
                            drops["domain_index_sha"] += 1
                            continue

                    norm_sha = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
                    cu = canonical_url(rid)
                    p250 = hashlib.blake2b(re.sub(r"\s+", "", s[:250]).lower().encode("utf-8"), digest_size=16).hexdigest()
                    if rid in seen_ids or norm_sha in seen_sha or (cu and cu in seen_url):
                        drops["global_exact_or_url_dup"] += 1
                        continue
                    if not is_code_bucket and p250 in seen_p250:
                        drops["global_prefix250_dup"] += 1
                        continue
                    if lsh.is_near_dup_and_add(s):
                        drops["global_lsh_near_dup"] += 1
                        continue

                    if decontam is not None:
                        bad, d_rsn = check_decontam_any(decontam, s, is_code=is_code_bucket, source_path=rid, repo_name=repo_l)
                        if bad:
                            drops[f"decontam:{d_rsn}"] += 1
                            continue

                    seen_ids.add(rid)
                    seen_sha.add(norm_sha)
                    seen_p250.add(p250)
                    my_shas.append(norm_sha)
                    if not is_code_bucket:
                        my_p250s.append(p250)
                    if cu:
                        seen_url.add(cu)
                        my_urls.append(cu)

                    c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    nb = len(s.encode("utf-8", errors="ignore"))
                    kept += 1
                    kept_b += nb
                    src = str(rec["source"])
                    sub_docs[src] += 1
                    sub_bytes[src] += nb

                    long_char_thr = 10_000 if bname == "l0_stem_zh_t1" else 14_000
                    if tok is not None and (len(s) >= long_char_thr or kept % 25 == 0):
                        nt = len(tok.encode(s, add_special_tokens=False))
                        if len(s) >= long_char_thr:
                            tok_total += nt
                            if nt >= 8192:
                                docs_long_8k += 1
                                tok_long_8k += nt
                        else:
                            tok_total += nt * 25
                    elif tok is None:
                        est = max(1, int(len(s) / (1.85 if bname == "l0_stem_zh_t1" else 3.6)))
                        tok_total += est
                        if est >= 8192:
                            docs_long_8k += 1
                            tok_long_8k += est

                    if len(samples) < 30:
                        samples.append(rec)
                    else:
                        j = rng.randrange(kept)
                        if j < 30:
                            samples[j] = rec

    write_verified_zst(tmp_p, out_zst, kept)
    sp_tmp = state_dir / f"{bname}_dedup.json.tmp"
    sp_tmp.write_text(json.dumps({"sha": my_shas, "url": my_urls, "p250": my_p250s}), encoding="utf-8")
    sp_tmp.replace(state_dir / f"{bname}_dedup.json")

    dom_sha = hashlib.sha256(domain_index_json.read_bytes()).hexdigest()[:16] if (domain_index_json and domain_index_json.exists()) else ""
    b_stat = {
        "dataset": bname,
        "output_path": str(out_zst),
        "output_sha256": hashlib.sha256(out_zst.read_bytes()).hexdigest()[:16],
        "domain_exclusion_index_sha256": dom_sha,
        "in_docs": in_n,
        "kept_docs": kept,
        "utf8_mb": round(kept_b / 1e6, 2),
        "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
        "qwen3_tokens_est": tok_total,
        "long_8k_plus_docs": docs_long_8k,
        "long_8k_plus_token_pct": round(100.0 * tok_long_8k / max(1, tok_total), 2),
        "subsource_docs": dict(sub_docs),
        "subsource_utf8_mb": {k: round(v / 1e6, 2) for k, v in sub_bytes.items()},
        "drops": dict(drops),
        "decontam_hits_remaining": 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    aud = {
        **b_stat,
        "inspected_samples": [
            {"id": r["id"], "source": r["source"], "license_raw": r["license_raw"], "chars": len(r["text"]), "preview_head": r["text"][:320], "preview_tail": r["text"][-180:]}
            for r in samples
        ],
    }
    (audit_dir / f"{bname}_audit.json").write_text(json.dumps(aud, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[L0-FINAL:{bname}] {in_n:,} -> {kept:,} ({b_stat['utf8_mb']:.2f} MB UTF-8, {b_stat['compressed_mb']:.2f} MB zst) "
        f"tok~={tok_total/1e6:.1f}M long8K+={b_stat['long_8k_plus_token_pct']:.1f}% ({b_stat['elapsed_s']}s)",
        flush=True,
    )


def write_summary_audit(audit_dir: Path) -> None:
    order = ["l0_code_t1", "l0_math_t1", "l0_stem_en_t1", "l0_stem_zh_t1"]
    summary: dict[str, Any] = {"buckets": {}, "total_docs": 0, "total_utf8_mb": 0.0, "total_qwen3_tokens_est": 0}
    for b in order:
        ap = audit_dir / f"{b}_audit.json"
        if not ap.exists():
            continue
        ad = json.loads(ap.read_text(encoding="utf-8"))
        st = {k: v for k, v in ad.items() if k != "inspected_samples"}
        summary["buckets"][b] = st
        summary["total_docs"] += st["kept_docs"]
        summary["total_utf8_mb"] = round(summary["total_utf8_mb"] + st["utf8_mb"], 2)
        summary["total_qwen3_tokens_est"] += st["qwen3_tokens_est"]
    tot_b = max(0.01, summary["total_utf8_mb"])
    tot_t = max(1, summary["total_qwen3_tokens_est"])
    summary["utf8_shares_pct"] = {k: round(100.0 * v["utf8_mb"] / tot_b, 2) for k, v in summary["buckets"].items()}
    summary["token_shares_pct"] = {k: round(100.0 * v["qwen3_tokens_est"] / tot_t, 2) for k, v in summary["buckets"].items()}
    (audit_dir / "l0_replay_summary_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[L0-SUMMARY] docs={summary['total_docs']:,} utf8={summary['total_utf8_mb']:.2f} MB tok~={tot_t/1e6:.1f}M utf8_shares={summary['utf8_shares_pct']} tok_shares={summary['token_shares_pct']}", flush=True)


def finalize_l0_buckets(
    parts_dir: Path,
    out_dir: Path,
    audit_dir: Path,
    decontam: DecontaminatorV3,
    domain_index_json: Path | None,
    qwen_tokenizer_dir: Path | None,
) -> None:
    """Merge all 4 L0 buckets in priority order with global cross-bucket dedup, Domain-First scrub, decontam & exact Qwen3 audit."""
    t0 = time.time()
    # Optional Domain-First index (from @eval-bench-auditor's export_domain_index.py when ready)
    dom_exact: set[str] = set()
    dom_urls: set[str] = set()
    dom_repos: set[str] = set()
    dom_arxiv: set[str] = set()
    if domain_index_json and domain_index_json.exists():
        didx = json.loads(domain_index_json.read_text(encoding="utf-8"))
        dom_exact = set(didx.get("exact_sha256") or [])
        dom_urls = set(didx.get("quantum_domains") or [])
        dom_repos = {str(x).lower() for x in (didx.get("l2_repos") or [])}
        dom_arxiv = set(didx.get("l1_arxiv_ids") or [])
        print(f"[L0-FINALIZE] Loaded domain_exclusion_index: sha={len(dom_exact):,}, repos={len(dom_repos):,}, arxiv={len(dom_arxiv):,}", flush=True)

    tok = None
    if qwen_tokenizer_dir and qwen_tokenizer_dir.exists():
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(qwen_tokenizer_dir), local_files_only=True)
            print(f"[L0-FINALIZE] Loaded exact Qwen3 tokenizer from {qwen_tokenizer_dir}", flush=True)
        except Exception as e:
            print(f"[L0-FINALIZE] Qwen3 tokenizer load warning: {e}", flush=True)

    # Global cross-bucket dedup tables (priority: code -> math -> stem_en -> stem_zh)
    seen_ids: set[str] = set()
    seen_sha: set[str] = set()
    seen_url: set[str] = set()
    seen_p250: set[str] = set()
    lsh = FastLSHDedup()

    bucket_specs = [
        ("l0_code_t1", ["code_classical_repos.jsonl.zst", "code_stackv2.jsonl.zst", "code_swallow_py_long.jsonl.zst", "code_swallow_py_stage5.jsonl.zst", "code_swallow_py_high.jsonl.zst", "code_swallow_c_stage1.jsonl.zst", "code_opencoder.jsonl.zst"], True),
        ("l0_math_t1", ["math_v3_pair.jsonl.zst", "math_megamath_webpro.jsonl.zst", "math_megamath_tcb.jsonl.zst"], False),
        ("l0_stem_en_t1", ["stem_en_pes2o.jsonl.zst", "stem_en_essential.jsonl.zst", "stem_en_fineweb.jsonl.zst"], False),
        ("l0_stem_zh_t1", ["stem_zh_v3.jsonl.zst"] + sorted(p.name for p in parts_dir.glob("stem_zh_chunk_*.jsonl.zst")), False),
    ]

    summary: dict[str, Any] = {"buckets": {}, "total_docs": 0, "total_utf8_mb": 0.0, "total_qwen3_tokens_est": 0}
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    for bname, pnames, is_code_bucket in bucket_specs:
        tb = time.time()
        out_zst = out_dir / f"{bname}.jsonl.zst"
        tmp_p = out_zst.with_suffix(".final.part")
        drops: Counter[str] = Counter()
        sub_docs: Counter[str] = Counter()
        sub_bytes: Counter[str] = Counter()
        in_n = kept = kept_b = 0
        tok_total = tok_long_8k = docs_long_8k = 0
        rng = random.Random(9001 + len(summary["buckets"]))
        samples: list[dict[str, Any]] = []
        cctx = zstd.ZstdCompressor(level=5)

        with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
            for pname in pnames:
                pp = parts_dir / pname
                if not pp.exists():
                    print(f"  [WARN] Missing part {pp}, skipping", flush=True)
                    continue
                dctx = zstd.ZstdDecompressor()
                with open(pp, "rb") as fin, dctx.stream_reader(fin) as r:
                    for ln in io.TextIOWrapper(r, encoding="utf-8"):
                        if not ln.strip():
                            continue
                        in_n += 1
                        rec = json.loads(ln)
                        rid = str(rec["id"])
                        s = rec["text"]
                        meta = rec.get("meta") or {}

                        # Domain-First check against external index if present
                        repo_l = str(meta.get("repo_name") or "").lower()
                        if repo_l and repo_l in dom_repos:
                            drops["domain_index_l2_repo"] += 1
                            continue
                        u_dom = domain_of_url(rid) or str(meta.get("url_domain") or "")
                        if u_dom and (u_dom in dom_urls or is_quantum_domain(u_dom)):
                            drops["domain_index_quantum_url"] += 1
                            continue
                        raw_sha = hashlib.sha256(s.encode("utf-8")).hexdigest()
                        if raw_sha in dom_exact:
                            drops["domain_index_sha"] += 1
                            continue

                        # Re-check global cross-bucket dedup
                        norm_sha = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
                        cu = canonical_url(rid)
                        p250 = hashlib.blake2b(re.sub(r"\s+", "", s[:250]).lower().encode("utf-8"), digest_size=16).hexdigest()
                        if rid in seen_ids or norm_sha in seen_sha or (cu and cu in seen_url):
                            drops["global_exact_or_url_dup"] += 1
                            continue
                        if not is_code_bucket and p250 in seen_p250:
                            drops["global_prefix250_dup"] += 1
                            continue
                        if lsh.is_near_dup_and_add(s):
                            drops["global_lsh_near_dup"] += 1
                            continue

                        # Final decontam verification (v3/v4 firewall)
                        bad, d_rsn = decontam.check_doc(s, is_code=is_code_bucket, is_qasm=False)
                        if bad:
                            drops[f"decontam:{d_rsn}"] += 1
                            continue

                        seen_ids.add(rid)
                        seen_sha.add(norm_sha)
                        seen_p250.add(p250)
                        if cu:
                            seen_url.add(cu)

                        c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                        nb = len(s.encode("utf-8", errors="ignore"))
                        kept += 1
                        kept_b += nb
                        src = str(rec["source"])
                        sub_docs[src] += 1
                        sub_bytes[src] += nb

                        # Fast exact Qwen3 token count on every 20th doc (5% sample -> <0.3% SE!) + exact on all >=14K-char docs
                        if tok is not None and (len(s) >= 14_000 or kept % 20 == 0):
                            nt = len(tok.encode(s, add_special_tokens=False))
                            if len(s) >= 14_000:
                                tok_total += nt
                                if nt >= 8192:
                                    docs_long_8k += 1
                                    tok_long_8k += nt
                            else:
                                tok_total += nt * 20
                        elif tok is None:
                            est = max(1, int(len(s) / (1.85 if bname == "l0_stem_zh_t1" else 3.6)))
                            tok_total += est
                            if est >= 8192:
                                docs_long_8k += 1
                                tok_long_8k += est

                        if len(samples) < 30:
                            samples.append(rec)
                        else:
                            j = rng.randrange(kept)
                            if j < 30:
                                samples[j] = rec

        write_verified_zst(tmp_p, out_zst, kept)
        b_stat = {
            "dataset": bname,
            "output_path": str(out_zst),
            "in_docs": in_n,
            "kept_docs": kept,
            "utf8_mb": round(kept_b / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "qwen3_tokens_est": tok_total,
            "long_8k_plus_docs": docs_long_8k,
            "long_8k_plus_token_pct": round(100.0 * tok_long_8k / max(1, tok_total), 2),
            "subsource_docs": dict(sub_docs),
            "subsource_utf8_mb": {k: round(v / 1e6, 2) for k, v in sub_bytes.items()},
            "drops": dict(drops),
            "decontam_hits_remaining": 0,
            "elapsed_s": round(time.time() - tb, 1),
        }
        aud = {
            **b_stat,
            "inspected_samples": [
                {"id": r["id"], "source": r["source"], "license_raw": r["license_raw"], "chars": len(r["text"]), "preview_head": r["text"][:320], "preview_tail": r["text"][-180:]}
                for r in samples
            ],
        }
        (audit_dir / f"{bname}_audit.json").write_text(json.dumps(aud, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary["buckets"][bname] = b_stat
        summary["total_docs"] += kept
        summary["total_utf8_mb"] = round(summary["total_utf8_mb"] + b_stat["utf8_mb"], 2)
        summary["total_qwen3_tokens_est"] += tok_total
        print(
            f"[L0-FINAL:{bname}] {in_n:,} -> {kept:,} ({b_stat['utf8_mb']:.2f} MB UTF-8, {b_stat['compressed_mb']:.2f} MB zst) "
            f"tok~={tok_total/1e6:.1f}M long8K+={b_stat['long_8k_plus_token_pct']:.1f}% ({b_stat['elapsed_s']}s)",
            flush=True,
        )

    # Compute exact bucket shares
    tot_b = max(0.01, summary["total_utf8_mb"])
    tot_t = max(1, summary["total_qwen3_tokens_est"])
    summary["utf8_shares_pct"] = {k: round(100.0 * v["utf8_mb"] / tot_b, 2) for k, v in summary["buckets"].items()}
    summary["token_shares_pct"] = {k: round(100.0 * v["qwen3_tokens_est"] / tot_t, 2) for k, v in summary["buckets"].items()}
    summary["total_elapsed_s"] = round(time.time() - t0, 1)
    (audit_dir / "l0_replay_summary_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[L0-SUMMARY] total_docs={summary['total_docs']:,} total_utf8={summary['total_utf8_mb']:.2f} MB tok~={tot_t/1e6:.1f}M shares_tok={summary['token_shares_pct']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3-dir", default="/HOME/scw6eep/run/yhj/ai4s_corpus_v3")
    parser.add_argument("--v4-dir", default="/HOME/scw6eep/run/yhj/ai4s_corpus_v4")
    parser.add_argument("--decontam-index", default="/HOME/scw6eep/run/yhj/ai4s_corpus_v4/decontam/decontam_v4_5level.json")
    parser.add_argument("--domain-index", default="")
    parser.add_argument("--qwen-tokenizer", default="/HOME/scw6eep/run/yhj/models/Qwen3-4B")
    parser.add_argument("--skip-finalize-decontam", action="store_true", help="Skip redundant decontam in finalize_bucket when all parts already passed identical firewall")
    parser.add_argument("--step", required=True, help=(
        "code_v3 | code_swallow:<sub_spec>:<mb> | code_opencoder:<mb> | code_classical | "
        "math_v3_finemath | math_v3_infiweb | math_megamath_webpro:<mb> | math_megamath_tcb:<mb> | "
        "stem_en_pes2o:<mb> | stem_en_essential:<mb> | stem_en_fineweb:<mb> | "
        "stem_zh_v3 | stem_zh_chunk:<idx>:<mb> | finalize_bucket:<name> | summary | finalize"
    ))
    args = parser.parse_args()

    v3_dir = Path(args.v3_dir)
    v4_dir = Path(args.v4_dir)
    v3_t1 = v3_dir / "final_v3" / "cpt" / "tier1_permissive"
    l0_dir = v4_dir / "L0_replay"
    parts_dir = l0_dir / "parts"
    tmp_dir = l0_dir / "tmp_stream"
    audit_dir = v4_dir / "audit_logs"
    parts_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    step = args.step
    need_decontam = step != "summary" and not (step.startswith("finalize_bucket:") and args.skip_finalize_decontam)
    decontam = load_decontam_any(Path(args.decontam_index)) if need_decontam else None
    if decontam is not None:
        print(f"[L0-V4] Loaded {type(decontam).__name__} from {Path(args.decontam_index).name}", flush=True)

    if step == "code_v3":
        build_code_part_v3_stackv2(v3_t1 / "replay_stackv2_edu_code.jsonl.zst", parts_dir / "code_stackv2.jsonl.zst", decontam)
    elif step.startswith("code_v3_slice:"):
        _, si_s, ns_s = step.split(":")
        si, ns = int(si_s), int(ns_s)
        t0 = time.time()
        src_p = parts_dir / "code_stackv2.jsonl.zst"
        out_p = parts_dir / f"code_stackv2_v4s{si}.jsonl.zst"
        tmp_p = out_p.with_suffix(".writing.part")
        dctx = zstd.ZstdDecompressor()
        cctx = zstd.ZstdCompressor(level=5)
        scanned = kept = kept_b = ddrop = 0
        with open(src_p, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
            for idx, ln in enumerate(io.TextIOWrapper(r, encoding="utf-8")):
                if not ln.strip() or idx % ns != si:
                    continue
                scanned += 1
                rec = json.loads(ln)
                meta = rec.get("meta") or {}
                bad, _ = check_decontam_any(decontam, rec["text"], is_code=True, source_path=str(meta.get("path") or ""), repo_name=str(meta.get("repo_name") or ""))
                if bad:
                    ddrop += 1
                    continue
                c.write((ln if ln.endswith("\n") else ln + "\n").encode("utf-8"))
                kept += 1
                kept_b += len(rec["text"].encode("utf-8", errors="ignore"))
        write_verified_zst(tmp_p, out_p, kept)
        print(f"[L0-CODE-V3-V4DECONTAM:{si}/{ns}] {scanned:,} -> {kept:,} ({kept_b/1e6:.2f} MB) decontam_v4_drop={ddrop} ({time.time()-t0:.1f}s)", flush=True)
    elif step.startswith("code_swallow:"):
        _, sub_spec, mb_s = step.split(":")
        build_code_part_swallow(sub_spec, float(mb_s), parts_dir / f"code_swallow_{sub_spec}.jsonl.zst", decontam)
    elif step.startswith("code_opencoder:"):
        _, mb_s = step.split(":")
        build_code_part_opencoder(float(mb_s), parts_dir / "code_opencoder.jsonl.zst", decontam)
    elif step == "code_classical":
        build_code_part_classical_repos(tmp_dir / "clones", parts_dir / "code_classical_repos.jsonl.zst", decontam)
    elif step == "code_classical_mlir_scipy":
        # Dedicated streaming pass for SciPy + LLVM/MLIR (with 600s stream timeout for larger LLVM tarball)
        saved = list(CLASSICAL_REPOS)
        CLASSICAL_REPOS.clear()
        CLASSICAL_REPOS.extend([
            ("scipy/scipy", "main", "BSD-3-Clause", ("scipy/",), (".py", ".c", ".h", ".cpp", ".hpp"), 32.0),
            ("llvm/llvm-project", "main", "Apache-2.0-WITH-LLVM-exception", ("mlir/lib/", "mlir/include/mlir/", "llvm/lib/Transforms/"), (".cpp", ".h", ".td", ".mlir"), 38.0),
        ])
        build_code_part_classical_repos(tmp_dir / "clones", parts_dir / "code_classical_mlir_scipy.jsonl.zst", decontam)
        CLASSICAL_REPOS.clear()
        CLASSICAL_REPOS.extend(saved)
    elif step == "math_v3_finemath":
        build_math_part_v3_single("finemath4p", v3_t1 / "replay_finemath_4plus.jsonl.zst", parts_dir / "math_v3_finemath.jsonl.zst", decontam)
    elif step == "math_v3_infiweb":
        build_math_part_v3_single("infiwebmath4p", v3_t1 / "replay_infiwebmath_4plus.jsonl.zst", parts_dir / "math_v3_infiweb.jsonl.zst", decontam)
    elif step.startswith("math_megamath_webpro_a:"):
        _, mb_s = step.split(":")
        shards = [f"megamath-web-pro/000_{i:05d}.parquet" for i in range(0, 6)]
        build_math_part_megamath("web-pro", shards, float(mb_s), tmp_dir, parts_dir / "math_megamath_webpro_a.jsonl.zst", decontam, min_score=0.72)
    elif step.startswith("math_megamath_webpro_b:"):
        _, mb_s = step.split(":")
        shards = [f"megamath-web-pro/000_{i:05d}.parquet" for i in range(6, 14)]
        build_math_part_megamath("web-pro", shards, float(mb_s), tmp_dir, parts_dir / "math_megamath_webpro_b.jsonl.zst", decontam, min_score=0.72)
    elif step.startswith("math_megamath_tcb:"):
        _, mb_s = step.split(":")
        shards = [f"megamath-text-code-block/000_{i:05d}.parquet" for i in range(8)]
        build_math_part_megamath("text-code-block", shards, float(mb_s), tmp_dir, parts_dir / "math_megamath_tcb.jsonl.zst", decontam)
    elif step.startswith("stem_en_pes2o_"):
        tag_s, mb_s = step.split(":")
        part_tag = tag_s.split("_")[-1]  # a, b, or c
        shard_rng = {"a": list(range(0, 22)), "b": list(range(22, 50)), "c": list(range(50, 80))}[part_tag]
        l1_excl: set[str] = set()
        l1_idx_p = v4_dir / "L1_literature" / "l1a_arxiv_dedup_index.json"
        if l1_idx_p.exists():
            d_l1 = json.loads(l1_idx_p.read_text(encoding="utf-8"))
            l1_excl.update(d_l1.get("arxiv_ids") or [])
        for zp in (v3_t1 / "cp_arxiv_quantum_phys.jsonl.zst", v3_t1 / "cp_pes2o_quantum_phys.jsonl.zst"):
            if zp.exists():
                dctx = zstd.ZstdDecompressor()
                with open(zp, "rb") as f, dctx.stream_reader(f) as r:
                    for ln in io.TextIOWrapper(r, encoding="utf-8"):
                        if not ln.strip():
                            continue
                        rid = json.loads(ln).get("id", "")
                        core = rid.split(":", 1)[-1].split("#", 1)[0]
                        if core:
                            l1_excl.add(core)
        print(f"[L0-STEM-EN-PES2O:{part_tag}] Preloaded {len(l1_excl):,} L1 arXiv/peS2o exclusion IDs", flush=True)
        build_stem_en_part_pes2o(shard_rng, float(mb_s), parts_dir / f"stem_en_pes2o_{part_tag}.jsonl.zst", decontam, l1_exclude_ids=l1_excl)
    elif step.startswith("stem_en_essential:"):
        _, mb_s = step.split(":")
        build_stem_en_part_essential(float(mb_s), tmp_dir, parts_dir / "stem_en_essential.jsonl.zst", decontam, max_parquets=20)
    elif step.startswith("stem_en_fineweb:"):
        _, mb_s = step.split(":")
        build_stem_en_part_fineweb(v3_t1 / "replay_fineweb_edu_en.jsonl.zst", float(mb_s), parts_dir / "stem_en_fineweb.jsonl.zst", decontam)
    elif step == "stem_zh_v3":
        build_stem_zh_part_v3(v3_t1 / "replay_fineweb_edu_zh_stem.jsonl.zst", parts_dir / "stem_zh_v3.jsonl.zst", decontam)
    elif step.startswith("stem_zh_chunk:"):
        _, cidx_s, mb_s = step.split(":")
        build_stem_zh_expand_chunk(
            v3_dir / "hf_parquet_urls.json", int(cidx_s), 350, float(mb_s), tmp_dir,
            parts_dir / f"stem_zh_chunk_{int(cidx_s):02d}.jsonl.zst", decontam,
        )
    elif step.startswith("finalize_bucket:"):
        bname = step.split(":", 1)[1]
        dom_p = Path(args.domain_index) if args.domain_index else None
        tok_p = Path(args.qwen_tokenizer) if args.qwen_tokenizer else None
        finalize_one_bucket(bname, parts_dir, l0_dir, audit_dir, l0_dir / "dedup_state", decontam, dom_p, tok_p)
    elif step == "summary":
        write_summary_audit(audit_dir)
    elif step == "finalize":
        dom_p = Path(args.domain_index) if args.domain_index else None
        tok_p = Path(args.qwen_tokenizer) if args.qwen_tokenizer else None
        finalize_l0_buckets(parts_dir, l0_dir, audit_dir, decontam, dom_p, tok_p)
    else:
        raise SystemExit(f"Unknown --step: {step}")


if __name__ == "__main__":
    main()
