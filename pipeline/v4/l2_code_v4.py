#!/usr/bin/env python3
"""Master Spec §5 & §7.3–§7.4 — L2 Full-Stack Quantum Code Cleaner, AST SDK Tagger,
Repo-Level Import Topological Packer, E1/E3 Community Pool Extractor & Domain-First Manifest Exporter.

Subcommands:
  1. `pack-flagship`: Clean, AST-tag, secret-scrub, 5-level decontam, and repo-level
     import-topological-pack (8K–32K tokens) ALL 112 flagship repos into
     `l2a_flagship_112_t1.jsonl.zst` & `l2a_flagship_112_t2.jsonl.zst` + audit JSON + L2-A dedup index.
  2. `extract-e3`: Stream `common-pile/stackv2_edu_filtered` permissive code shards (runs natively
     on HPC `scw6eep` via `hf-mirror.com` with zero local raw disk!), extract non-fork permissive
     quantum repos importing any of the 112 quantum packages OR containing valid `.qasm/.stim/.qmod/.qs/.naviz`,
     deduped against `L2-A` (keep `L2-A` on collision!) and repo-level topo-packed.
  3. `ingest-e1`: Verify live permissive licenses via GitHub API, shallow-clone with immediate delete,
     clean, AST-tag, and repo-level topo-pack arXiv-linked permissive GitHub repos (`E1`).
  4. `merge-l2b`: Merge `E1` + `E3` into `l2b_community_e1_e3_t1.jsonl.zst` (deduped against `L2-A` and
     each other) + audit JSON + export `l2_domain_exclusion_manifest.json` for `@eval-bench-auditor`.
  5. `reverify`: Full-scan verification & optional filtering of all L2 `.jsonl.zst` files against
     frozen `decontam_v4_5level.json` + comprehensive Master Spec §7.3/§7.4 red-team telemetry.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import warnings
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import zstandard as zstd

warnings.filterwarnings("ignore", category=SyntaxWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from crawl_112_flagship import (  # noqa: E402
    FLAGSHIP_112_REPOS,
    PRIMARY_ALLOWED_EXTS,
    SKIP_DIRS,
    detect_repo_license,
)
from decontam_v4 import (  # noqa: E402
    DecontaminatorV4,
    FEYNMAN_OOD_EVAL_STEMS,
    NA_COMPBENCH_UNIQUE_FILENAMES,
)

# ---------------------------------------------------------------------------
# Constants, Blacklists & Regexes (Master Spec §5.3, §7.3, §7.4)
# ---------------------------------------------------------------------------
PERMISSIVE_SPDX_ALLOW: frozenset[str] = frozenset({
    "mit", "apache-2.0", "apache-2.0-with-llvm-exception", "bsd-2-clause",
    "bsd-3-clause", "bsd-3-clause-lbnl", "mit-pasqal", "isc", "unlicense",
    "cc0-1.0", "cc-by-4.0", "zlib", "bsl-1.0", "0bsd", "python-2.0",
    "artistic-2.0", "mit-0", "bsd-3-clause-clear", "postgresql", "ncsa", "x11",
})

RE_COPYLEFT_OR_NC_LIC = re.compile(
    r"(?i)(?:gpl|agpl|lgpl|mpl|epl|cddl|eupl|cc-by-sa|cc-by-nc|noncommercial|copyleft|proprietary|nc-nd|wtfpl)"
)

# File-header strict blocker for Tier-1 files (§5.3 + §7.3.1: catches cuQuantum Proprietary, vendored GPL/LGPL/NC-ND)
RE_FILE_FORBIDDEN_HEADER_T1 = re.compile(
    r"(?i)(?:"
    r"SPDX-License-Identifier\s*:\s*[^\n]*(?:\b(?:A|L)?GPL(?:-[0-9.]+)?\b|\bMPL\b|\bEPL\b|\bCC-BY-NC|\bCC-BY-SA|LicenseRef-Proprietary)|"
    r"GNU[\s*#/]+(?:Lesser[\s*#/]+|Library[\s*#/]+|Affero[\s*#/]+)?General[\s*#/]+Public[\s*#/]+License|"
    r"Mozilla[\s*#/]+Public[\s*#/]+License|"
    r"Eclipse[\s*#/]+Public[\s*#/]+License|"
    r"NVIDIA\s+Proprietary|NVIDIA\s+Corporation\s+and\s+its\s+licensors\s+retain\s+all\s+intellectual|"
    r"STRICTLY\s+CONFIDENTIAL|DO\s+NOT\s+DISTRIBUTE|PROPRIETARY\s+AND\s+CONFIDENTIAL|"
    r"\bCC[\s\-]*BY[\s\-]*NC(?:-SA|-ND)?\b|Attribution-NonCommercial|"
    r"(?<!commercial or )non-?commercial\s+(?:use|purposes?)\s+only|"
    r"NoDerivatives|No-Derivatives"
    r")"
)
RE_FILE_PERMISSIVE_GRANT = re.compile(
    r"(?i)(?:Apache\s+License|MIT\s+License|BSD\s+[23]-Clause|Permission\s+is\s+hereby\s+granted|"
    r"SPDX-License-Identifier\s*:\s*(?:Apache-2\.0|MIT|BSD-|ISC|CC0|Unlicense))"
)

RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_TRAIL_WS = re.compile(r"[ \t]+$", re.M)
RE_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
RE_SINGLE_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[jJ]?$")
RE_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")
RE_BASE64_DATA_URI = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{60,}")
RE_LONG_BASE64_LINE = re.compile(r"^[A-Za-z0-9+/]{160,}={0,2}$")
RE_IPYNB_OBJ_REPR = re.compile(
    r"^<(?:Figure size|matplotlib\.|IPython\.core\.display\.|AxesSubplot|Axes:|PIL\.Image|qiskit\.visualization\.)[^>]*>$"
)

RE_AUTOGEN = re.compile(
    r"(?i)(?:do not edit|auto-?generated|generated by protoc|generated by swig|"
    r"generated by the protocol buffer|no checked-in protobuf gencode|"
    r"this file is automatically generated|created by sphinx-quickstart|"
    r"automatically generated by|machine generated|@generated by)"
)
RE_BAD_DIR = re.compile(
    r"(?i)(?:^|/)(?:thirdparty|third_party|extern|external|vendor|vendored|submodules|"
    r"testdata|test_data|test_ref_files|fixtures|mocks?|stubs|__pycache__|build|dist|"
    r"node_modules|_build|htmlcov)(?:/|$)"
)
RE_BAD_FILE = re.compile(
    r"(?i)(?:_pb2\.py|_pb2_grpc\.py|\.pb\.(?:cc|h)|\.generated\.\w+|\.min\.(?:js|css)|"
    r"conftest\.py|placeholder\.\w+|check_copyright\.py|verify_headers\.py|"
    r"pylint_copyright_checker[^/]*\.py|generate_[^/]*attribution\.py|"
    r"doc/conf\.py|docs/conf\.py|"
    r"(?:^|/)(?:security|changelog|changes|code_of_conduct|contributing|release_notes|"
    r"pull_request_template|issue_template|license|copying|authors|maintainers|notice|citations?)\.(?:md|rst)|"
    r"(?:^|/)(?:sample_data|dummy_[^/]+|_dummy_[^/]+|mock_[^/]+|fixture_[^/]+|golden_[^/]+)\.\w+)$"
)

# License header stripping (O(n) safe, keeps #! and encoding lines)
RE_LICENSE_KEYWORDS = re.compile(
    r"(?i)(?:apache license|copyright\s*(?:\(c\)|©)?|mit license|licensed under|bsd[\s\-]|"
    r"spdx-license|permission is hereby granted|redistribution and use|gnu general public|"
    r"all rights reserved|eclipse public license|mozilla public license|the software is provided \"as is\"|"
    r"this code is part of qiskit|without warranties or conditions of any kind)"
)
RE_LIC_CONT = re.compile(
    r"(?i)(?:http://|https://|license|copying|warranty|merchantability|fitness|distribute|"
    r"express or implied|governing permissions|limitations under|authors?|contributors?|"
    r"ibm|google|xanadu|nvidia|microsoft|chair for design|unitary|regents|foundation|"
    r"inc\.|corp\.|ltd\.|llc|===+|\*\*\*+|---+$|free software|source code|binary form|modified|"
    r"altered|originals|notice|retaining|portions|derived|right reserved|all rights|qutip|quantum toolbox)"
)

# SDK Generation Detection (§7.3.4)
RE_LEGACY_QISKIT_0X = re.compile(
    r"(?:"
    r"\bAer\.get_backend\b|"
    r"from\s+qiskit\s+import\s+[^\n]*\b(?:execute|IBMQ)\b|"
    r"from\s+qiskit\.execute_function\s+import|"
    r"\bqiskit\.execute\s*\(|"
    r"\bqiskit\.providers\.aer\b|"
    r"\bqiskit\.providers\.ibmq\b|"
    r"\bIBMQ\.(?:save_account|load_account|delete_accounts|get_provider|enable_account)\b|"
    r"\bibmq_qasm_simulator\b|\blocal_unitary_simulator\b|"
    r"\bBasicAer\b|"
    r"\bqiskit\.(?:aqua|ignis|chemistry|IBMQ|tools|opflow)\b|"
    r"(?i:\bqiskit-aqua\b)|"
    r"\bBackendV1\b|"
    r"\bQuantumInstance\b|"
    r"\bqiskit\.assemble\b|"
    r"\.c_if\s*\(|"
    r"from\s+qiskit\.primitives\s+import\s+(?:Sampler|Estimator)\b(?!V2)"
    r")"
)
RE_LEGACY_QISKIT_0X_FAST = re.compile(
    r"(?i:qiskit)|Aer\.get_backend|IBMQ\.|BasicAer|BackendV1|QuantumInstance|\.c_if|ibmq_qasm_simulator|local_unitary_simulator"
)
RE_MODERN_QISKIT_2X = re.compile(
    r"(?:\bSamplerV2\b|\bEstimatorV2\b|\bgenerate_preset_pass_manager\b|\bqiskit_ibm_runtime\b|"
    r"\bqiskit_aer\b|\bTarget\b|\bPassManager\b|\bQuantumCircuit\b)"
)
RE_TUTORIAL_PATH = re.compile(r"(?i)(?:^|/)(?:tutorials?|examples?|demos?|notebooks?|docs?|howto|guides?)(?:/|$)")

# Secrets & PII Redaction (§7.4.2) — syntax-preserving!
RE_SECRET_IBM = re.compile(r"(?i)((?:ibm[q_]?|quantum)[a-z0-9_]*(?:token|key)\s*[:=]\s*['\"])([0-9a-f]{64,128})(['\"])")
RE_SECRET_AWS_KEY = re.compile(r"\b((?:AKIA|ASIA)[0-9A-Z]{16})\b")
RE_SECRET_AWS_SEC = re.compile(r"(?i)(aws_secret_access_key\s*[:=]\s*['\"])([A-Za-z0-9/+=]{35,50})(['\"])")
RE_SECRET_GH = re.compile(r"\b(gh[po]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})\b")
RE_SECRET_PRIVKEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")
RE_SECRET_GENERIC = re.compile(
    r"(?i)((?:api[_-]?key|api[_-]?token|auth[_-]?token|access[_-]?token|secret[_-]?key|"
    r"ionq_api_key|quantinuum_token|braket_token)\s*[:=]\s*['\"])([A-Za-z0-9_\-+=/.]{28,})(['\"])"
)
RE_DUMMY_SECRET = re.compile(r"(?i)(?:test|dummy|example|fake|placeholder|your_|xxxx|0000|1234|aaaa|token_here|my_token|redacted|abcdef)")
RE_FLOAT_15PLUS = re.compile(r"(?<![A-Za-z0-9_])-?\d+\.\d{15,}(?:[eE][+-]?\d+)?")

# 112 Quantum Package Import Signatures for E3 & Domain-First Index (§5.2 & §7.1.4)
QUANTUM_PACKAGE_NAMES: tuple[str, ...] = (
    "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "qiskit_qasm3_import", "qiskit_nature",
    "qiskit_algorithms", "qiskit_dynamics", "qiskit_obp", "qiskit_mpf", "qiskit_addon_obp",
    "qiskit_addon_mpf", "qiskit_experiments", "qiskit_optimization", "qiskit_machine_learning",
    "mthree", "rustworkx", "pytket", "tket", "tket2", "hugr", "guppylang", "cirq", "cirq_google",
    "cirq_ionq", "cirq_pasqal", "qsimcirq", "bqskit", "pennylane", "catalyst", "pennylane_lightning",
    "cudaq", "openqasm3", "oqpy", "pyqir", "projectq", "openql", "qulacs", "pyqpanda", "mindquantum",
    "bloqade", "kirin", "pulser", "qadence", "mqt", "rydiqule", "oqd_core", "dax", "qm",
    "iqm", "pyquil", "qibo", "qibolab", "braket", "strawberryfields", "thewalrus", "mrmustard",
    "perceval", "graphix", "dimod", "pyzx", "quizx", "tweedledum", "quartz", "stim",
    "pymatching", "chromobius", "ldpc", "tqec", "loom", "el_loom", "flamingpy", "panqec",
    "qecsim", "qualtran", "recirq", "qsharp", "openfermion", "tangelo", "pyscf", "paddle_quantum",
    "classiq", "qaoakit", "qutip", "qutip_qip", "dynamiqs", "krotov", "quimb", "cotengra",
    "tenpy", "netket", "superstaq", "general_superstaq", "cirq_superstaq", "qiskit_superstaq",
    "qrisp", "scqubits", "torchquantum", "mitiq",
)

# High-precision import/include regex for E3 community extraction (avoids false positives on generic names like `core`/`qm`/`iqm`)
_E3_UNAMBIGUOUS_PY_PKGS = (
    "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "qiskit_qasm3_import", "qiskit_nature",
    "qiskit_algorithms", "qiskit_dynamics", "qiskit_obp", "qiskit_mpf", "qiskit_addon_obp",
    "qiskit_addon_mpf", "qiskit_experiments", "qiskit_optimization", "qiskit_machine_learning",
    "mthree", "rustworkx", "pytket", "tket2", "hugr", "guppylang", "cirq", "cirq_google",
    "cirq_ionq", "cirq_pasqal", "qsimcirq", "bqskit", "pennylane", "catalyst", "cudaq",
    "openqasm3", "oqpy", "pyqir", "projectq", "openql", "qulacs", "pyqpanda", "mindquantum",
    "bloqade", "kirin", "pulser", "qadence", "mqt", "rydiqule", "oqd_core", "iqm_client",
    "iqm_pulla", "pyquil", "qibo", "qibolab", "braket", "strawberryfields", "thewalrus",
    "mrmustard", "perceval", "graphix", "dimod", "pyzx", "quizx", "tweedledum", "stim",
    "pymatching", "chromobius", "tqec", "el_loom", "flamingpy", "panqec", "qecsim",
    "qualtran", "recirq", "qsharp", "openfermion", "tangelo", "pyscf", "paddle_quantum",
    "classiq", "qaoakit", "qutip", "qutip_qip", "dynamiqs", "krotov", "quimb", "cotengra",
    "tenpy", "netket", "superstaq", "cirq_superstaq", "qiskit_superstaq", "scqubits",
    "torchquantum",
)
RE_E3_PY_IMPORT = re.compile(
    r"(?m)^\s*(?:from|import)\s+(?:" + "|".join(_E3_UNAMBIGUOUS_PY_PKGS) + r")(?:\.|\b)"
)
RE_E3_CPP_INCLUDE = re.compile(
    r'(?m)^\s*#\s*include\s*[<"](?:qiskit|tket|stim|cudaq|mqt|qulacs|pymatching|tweedledum|mockturtle|openql|staq|dd/|zx/|ir/Quantum|QPanda|qsim)[/."<>]'
)
RE_E3_RUST_USE = re.compile(
    r"(?m)^\s*(?:use|extern\s+crate)\s+(?:qiskit|rustworkx|tket2|hugr|quizx|pyqir|qsharp|qsc)[;:\s]"
)
RE_E3_QASM_OR_STIM = re.compile(
    r"(?:\bOPENQASM\s+[23](?:\.0)?\s*;|\bDETECTOR\s*\([^)]*\)|\bOBSERVABLE_INCLUDE\s*\(|"
    r"\bnamespace\s+Microsoft\.Quantum\b|@qfunc\b)"
)
# Ultra-fast C-speed bytes prefilter BEFORE json.loads() on Stack v2 shards (10x-20x speedup!)
RE_E3_FAST_BYTES = re.compile(
    rb"(?:qiskit|pennylane|cirq|pytket|tket2|bloqade|kirin|pulser|qadence|cudaq|stim|"
    rb"pymatching|chromobius|pyzx|quizx|mqt|qualtran|openfermion|qutip|bqskit|guppylang|"
    rb"hugr|perceval|strawberryfields|mrmustard|thewalrus|graphix|pyquil|qibo|braket|"
    rb"projectq|qulacs|pyqpanda|mindquantum|paddle_quantum|classiq|tweedledum|tqec|"
    rb"panqec|qecsim|flamingpy|tangelo|pyscf|dynamiqs|krotov|quimb|cotengra|tenpy|"
    rb"netket|dimod|superstaq|oqpy|pyqir|rustworkx|scqubits|rydiqule|qaoakit|"
    rb"torchquantum|mthree|openqasm|OPENQASM|DETECTOR|OBSERVABLE_INCLUDE|"
    rb"Microsoft\.Quantum|@qfunc|\.qasm|\.stim|\.qmod|\.qs|\.naviz)",
    re.I,
)

EXT_TO_LANG: dict[str, str] = {
    ".py": "python", ".pyx": "cython", ".pxd": "cython",
    ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp", ".h": "cpp", ".c": "c",
    ".rs": "rust", ".jl": "julia", ".qs": "qsharp", ".qasm": "openqasm",
    ".inc": "openqasm", ".qc": "qc", ".stim": "stim", ".qmod": "qmod",
    ".lisp": "lisp", ".mlir": "mlir", ".td": "tablegen", ".g4": "antlr",
    ".hs": "haskell", ".naviz": "naviz",
    ".md": "markdown", ".rst": "rst", ".ipynb": "notebook",
}

# Fast vectorized MinHash LSH (64 perms, 8 bands x 8 rows)
_MH_PRIME = (1 << 31) - 1
_NP_SEEDS = np.array([(i * 2654435761 + 17) % _MH_PRIME for i in range(64)], dtype=np.uint64)[:, None]
_NP_B = np.array([(i * 40503 + 12345) % _MH_PRIME for i in range(64)], dtype=np.uint64)[:, None]
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")


def compute_lsh_band_keys(text: str) -> list[bytes] | None:
    toks = _RE_SHINGLE_TOK.findall(text[:8000].lower())
    if len(toks) < 25:
        return None
    step = max(1, (len(toks) - 5) // 180)
    sh = [
        int.from_bytes(
            hashlib.blake2b(" ".join(toks[i : i + 5]).encode("utf-8"), digest_size=4).digest(),
            "little",
        ) & 0x7FFFFFFF
        for i in range(0, len(toks) - 4, step)
    ]
    if len(sh) < 10:
        return None
    arr = np.array(sh, dtype=np.uint64)[None, :]
    sig = ((_NP_SEEDS * arr + _NP_B) % _MH_PRIME).min(axis=1).astype(np.uint32).tobytes()
    return [hashlib.blake2b(sig[b * 32 : (b + 1) * 32], digest_size=8).digest() for b in range(8)]


class FastLSHDedup:
    def __init__(self) -> None:
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def add_keys(self, keys: list[bytes] | None) -> None:
        if keys is None:
            return
        for bi, k in enumerate(keys):
            self.bands[bi].add(k)

    def check_and_add(self, keys: list[bytes] | None) -> bool:
        if keys is None:
            return False
        if sum(1 for bi, k in enumerate(keys) if k in self.bands[bi]) >= 2:
            return True
        self.add_keys(keys)
        return False


# ---------------------------------------------------------------------------
# Core Text Hygiene, Secrets Scrubbing, License Stripping & Notebook Conversion
# ---------------------------------------------------------------------------
def normalize_text_base(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = s.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_TRAIL_WS.sub("", s)
    return s


def has_big_numeric_array_linear(txt: str, min_run: int = 45) -> bool:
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


def is_numeric_data_line_linear(ln: str) -> bool:
    s = ln.strip()
    if not s or "," not in s:
        return False
    parts = [p.strip(" \t[](){};") for p in s.split(",") if p.strip(" \t[](){};")]
    if len(parts) < 3:
        return False
    return all(len(p) <= 32 and RE_SINGLE_NUM.match(p) for p in parts)


def scrub_secrets(text: str) -> tuple[str, int]:
    count = 0

    def _sub_generic(m: re.Match) -> str:
        nonlocal count
        val = m.group(2)
        if RE_DUMMY_SECRET.search(val):
            return m.group(0)
        count += 1
        return f"{m.group(1)}<REDACTED_SECRET>{m.group(3)}"

    s, n = RE_SECRET_PRIVKEY.subn("<REDACTED_PRIVATE_KEY>", text)
    count += n
    s, n = RE_SECRET_IBM.subn(r"\1<REDACTED_IBM_TOKEN>\3", s)
    count += n
    s, n = RE_SECRET_AWS_KEY.subn("<REDACTED_AWS_KEY>", s)
    count += n
    s, n = RE_SECRET_AWS_SEC.subn(r"\1<REDACTED_AWS_SECRET>\3", s)
    count += n
    s, n = RE_SECRET_GH.subn("<REDACTED_GH_TOKEN>", s)
    count += n
    s = RE_SECRET_GENERIC.sub(_sub_generic, s)
    return s, count


def strip_license_header_safe(code: str, ext: str = ".py") -> tuple[str, bool]:
    lines = code.splitlines()
    if not lines:
        return code, False

    prefix_keep: list[str] = []
    idx = 0
    while idx < min(2, len(lines)):
        st = lines[idx].strip()
        if st.startswith("#!") or re.match(r"^#.*coding[:=]\s*[-\w.]+", st):
            prefix_keep.append(lines[idx])
            idx += 1
        else:
            break

    start = idx
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines):
        return code, False
    first = lines[start].strip()

    # Block comment /* ... */
    if first.startswith("/*"):
        end = start
        while end < min(len(lines), start + 80):
            if "*/" in lines[end]:
                end += 1
                break
            end += 1
        block = "\n".join(lines[start:end])
        if RE_LICENSE_KEYWORDS.search(block) and (end - start) >= 2:
            rest = lines[end:]
            while rest and not rest[0].strip():
                rest.pop(0)
            return "\n".join(prefix_keep + rest).lstrip("\n"), True
        return code, False

    # HTML comment <!-- ... -->
    if first.startswith("<!--"):
        end = start
        while end < min(len(lines), start + 60):
            if "-->" in lines[end]:
                end += 1
                break
            end += 1
        if RE_LICENSE_KEYWORDS.search("\n".join(lines[start:end])):
            rest = lines[end:]
            while rest and not rest[0].strip():
                rest.pop(0)
            return "\n".join(prefix_keep + rest).lstrip("\n"), True
        return code, False

    # Line comments (#, //, --, ;;)
    cp = None
    for cand in ("#", "//", "--", ";;"):
        if first.startswith(cand):
            cp = cand
            break
    if cp is not None:
        end = start
        while end < min(len(lines), start + 80):
            st = lines[end].strip()
            if st.startswith(cp):
                end += 1
            elif st == "":
                j = end
                while j < min(len(lines), end + 3) and not lines[j].strip():
                    j += 1
                if j < len(lines) and lines[j].strip().startswith(cp) and RE_LICENSE_KEYWORDS.search(
                    "\n".join(lines[j : min(len(lines), j + 10)])
                ):
                    end = j
                else:
                    break
            else:
                break
        block = "\n".join(lines[start:end])
        non_empty = sum(1 for ln in lines[start:end] if ln.strip())
        if non_empty >= 2 and RE_LICENSE_KEYWORDS.search(block):
            lic_last = start
            for k in range(start, end):
                st_k = lines[k].strip()
                if RE_LICENSE_KEYWORDS.search(st_k) or RE_LIC_CONT.search(st_k) or st_k in (cp, ""):
                    lic_last = k + 1
            if lic_last - start >= 2:
                rest = lines[lic_last:]
                while rest and not rest[0].strip():
                    rest.pop(0)
                return "\n".join(prefix_keep + rest).lstrip("\n"), True

    return code, False


def convert_ipynb_clean(raw_json_str: str) -> tuple[str | None, str]:
    """Master Spec §7.3.3 high-purity Jupyter Notebook converter.

    - Strips Base64 images, HTML/CSS blobs, execution_count.
    - Drops drafts with unhandled Traceback errors!
    - Keeps Markdown + Code + compact stdout/text outputs (<= 30 lines and <= 1,500 chars).
    - Validates Python code cells (ignoring IPython %/! magics).
    """
    try:
        nb = json.loads(raw_json_str)
    except Exception:
        return None, "ipynb_json_error"
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return None, "ipynb_empty"

    kspec = ((nb.get("metadata") or {}).get("kernelspec") or {})
    lang = str(kspec.get("language") or "python").lower()
    if lang not in ("python", "julia", "qsharp", "rust", "c++", "cpp"):
        lang = "python"

    parts: list[str] = []
    n_code_cells = 0
    py_syntax_bad = 0

    for cell in cells:
        if not isinstance(cell, dict):
            continue
        ctype = cell.get("cell_type")
        src_raw = cell.get("source", "")
        src = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw or "")
        src = RE_BASE64_DATA_URI.sub("", src)
        src = RE_HTML_COMMENT.sub("", src)
        # Drop raw HTML style/img tags in markdown
        if ctype == "markdown":
            src = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", "", src, flags=re.I)
            src = re.sub(r"<img\b[^>]*>", "", src, flags=re.I)
            # Filter out long base64 lines if any embedded directly
            src = "\n".join(ln for ln in src.splitlines() if not RE_LONG_BASE64_LINE.match(ln.strip()))
            src = src.strip()
            if src:
                parts.append(src)
        elif ctype == "code":
            # Check outputs first for unhandled Traceback!
            outputs = cell.get("outputs") or []
            compact_outs: list[str] = []
            for out in outputs:
                if not isinstance(out, dict):
                    continue
                otype = out.get("output_type", "")
                if otype == "error":
                    return None, "ipynb_unhandled_traceback"
                if otype == "stream":
                    stxt = out.get("text", "")
                    stxt = "".join(stxt) if isinstance(stxt, list) else str(stxt or "")
                    if "Traceback (most recent call last)" in stxt:
                        return None, "ipynb_unhandled_traceback"
                    stxt = RE_ANSI.sub("", stxt).strip()
                    if stxt and "data:image/" not in stxt:
                        compact_outs.append(stxt)
                elif otype in ("execute_result", "display_data"):
                    data = out.get("data") or {}
                    # Strictly ignore image/png, image/svg+xml, text/html blobs!
                    tp = data.get("text/plain")
                    if tp is not None:
                        ttxt = "".join(tp) if isinstance(tp, list) else str(tp or "")
                        ttxt = RE_ANSI.sub("", ttxt).strip()
                        if ttxt and not RE_IPYNB_OBJ_REPR.match(ttxt) and "data:image/" not in ttxt:
                            compact_outs.append(ttxt)

            code_s = src.strip()
            if not code_s:
                continue
            n_code_cells += 1
            if lang == "python":
                # Syntax-check code cell (masking IPython % / ! / ? magic lines)
                check_lines = []
                for ln in code_s.splitlines():
                    st = ln.lstrip()
                    if st.startswith(("%", "!", "?")) or st.endswith("?"):
                        check_lines.append("# " + ln)
                    else:
                        check_lines.append(ln)
                try:
                    ast.parse("\n".join(check_lines))
                except SyntaxError:
                    py_syntax_bad += 1

            parts.append(f"```{lang}\n{code_s}\n```")

            if compact_outs:
                merged_out = "\n".join(compact_outs).strip()
                out_lines = [ln for ln in merged_out.splitlines() if not RE_LONG_BASE64_LINE.match(ln.strip())]
                if len(out_lines) > 30:
                    folded = len(out_lines) - 25
                    out_lines = out_lines[:15] + [f"... [{folded} output lines omitted] ..."] + out_lines[-10:]
                out_text = "\n".join(out_lines)
                if len(out_text) > 1500:
                    out_text = out_text[:900].rstrip() + "\n... [output truncated] ...\n" + out_text[-450:].lstrip()
                if out_text.strip():
                    parts.append(f"```text\n# Output:\n{out_text.strip()}\n```")

    if n_code_cells > 0 and py_syntax_bad / n_code_cells > 0.25:
        return None, "ipynb_python_syntax_corrupt"
    if not parts:
        return None, "ipynb_no_usable_cells"
    return "\n\n".join(parts).strip(), ""


def check_file_license_t1(raw_text: str, repo_tier: str) -> bool:
    """Return True if file passes Tier-1 file-header compliance (§5.3 & §7.3.1)."""
    if repo_tier != "tier1_permissive":
        return True
    head = raw_text[:3000]
    if RE_FILE_FORBIDDEN_HEADER_T1.search(head):
        # Allow if the file mentions GPL/etc. ONLY inside a dual-license Apache/MIT/BSD explicit SPDX grant
        if "Dual" in head and RE_FILE_PERMISSIVE_GRANT.search(head):
            return True
        return False
    return True


def _strip_py_comments_and_strings(code: str) -> str:
    """Replace Python comments & string literals with spaces while preserving EXACT line/column
    offsets so dot/paren patterns (`Aer.get_backend`, `qiskit.aqua`, `.c_if(`) match verbatim
    while docstrings and deprecation-warning messages never trigger false positives!
    """
    import tokenize
    lines = code.splitlines(keepends=True)
    if not lines:
        return ""
    chars = [list(ln) for ln in lines]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type not in (tokenize.COMMENT, tokenize.STRING):
                continue
            (srow, scol), (erow, ecol) = tok.start, tok.end
            for r in range(srow, erow + 1):
                if r - 1 >= len(chars):
                    break
                row = chars[r - 1]
                c0 = scol if r == srow else 0
                c1 = ecol if r == erow else len(row)
                for c in range(c0, min(c1, len(row))):
                    if row[c] not in ("\n", "\r"):
                        row[c] = " "
        return "".join("".join(row) for row in chars)
    except Exception:
        s = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', " ", code)
        return re.sub(r"(?m)#.*$", "", s)


def detect_sdk_generation(text: str, rel_path: str, ext: str, repo_sdk_tag: str, repo_weight: float) -> tuple[str, str, float, bool]:
    """Master Spec §7.3.4 SDK Generation AST Tagging & Legacy Grading.

    Returns `(sdk_gen, sdk_tag, weight, should_drop_as_low_quality_legacy_tutorial)`.
    """
    # For Python code, fast-path skip `tokenize` if no legacy Qiskit 0.x token exists anywhere!
    if RE_LEGACY_QISKIT_0X_FAST.search(text):
        check_text = _strip_py_comments_and_strings(text) if ext == ".py" else text
        is_legacy = bool(RE_LEGACY_QISKIT_0X.search(check_text))
    else:
        is_legacy = False
    if is_legacy:
        # Drop low-quality legacy tutorials / notebooks / docs
        if ext in (".ipynb", ".md", ".rst") or RE_TUTORIAL_PATH.search(rel_path):
            return "legacy", "qiskit<1.0", 0.3, True
        # Keep valuable algorithmic Python source code, tagged & downweighted to 0.3x!
        if ext == ".py":
            has_def_or_cls = ("def " in text or "class " in text)
            non_empty = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if not has_def_or_cls or len(non_empty) < 10:
                return "legacy", "qiskit<1.0", 0.3, True
            return "legacy", "qiskit<1.0", 0.3, False
        return "legacy", "qiskit<1.0", 0.3, True

    # Modern stack
    sdk = repo_sdk_tag
    if not sdk:
        if RE_MODERN_QISKIT_2X.search(text):
            sdk = "qiskit>=2.0"
        elif "pennylane" in text:
            sdk = "pennylane>=0.40"
        elif "cirq" in text:
            sdk = "cirq>=1.4"
        elif "stim" in text:
            sdk = "stim"
        elif "pytket" in text:
            sdk = "pytket>=2.0"
        elif "bloqade" in text or "kirin" in text:
            sdk = "bloqade/kirin"
        elif "OPENQASM 3" in text:
            sdk = "openqasm3"
        elif "OPENQASM 2" in text:
            sdk = "openqasm2"
        else:
            sdk = "quantum-sdk"
    return "modern", sdk, repo_weight, False


# ---------------------------------------------------------------------------
# Repo-Level Import / Include Dependency Graph & Topological Packer (§7.3.6)
# ---------------------------------------------------------------------------
_RE_CPP_INC = re.compile(r'(?m)^\s*#\s*include\s*[<"]([^>"]+)[>"]')
_RE_RUST_MOD = re.compile(r"(?m)^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_RE_RUST_USE = re.compile(r"(?m)^\s*use\s+crate::([A-Za-z0-9_:]+)")
_RE_JL_INC = re.compile(r'(?m)\binclude\s*\(\s*"([^"]+)"\s*\)')
_RE_QASM_INC = re.compile(r'(?m)^\s*include\s+"([^"]+)"\s*;')

RE_ROLE_TEST = re.compile(r"(?i)(?:^|/)(?:tests?|spec|testing)(?:/|$)|(?:^|/)test_[^/]+$|_test\.[^/]+$")
RE_ROLE_DOC = re.compile(r"(?i)(?:^|/)(?:docs?|tutorials?|examples?|notebooks?|guides?|demos?)(?:/|$)")
RE_ROLE_CORE = re.compile(
    r"(?i)(?:^|/)(?:core|ir|circuit|dag|dagcircuit|ops?|gates?|types?|dialect|grammar|spec|include|base|primitives|model|ast)(?:/|$)"
)
RE_ROLE_PASS = re.compile(
    r"(?i)(?:^|/)(?:transpiler|passes?|compiler|optimizer|synthesis|routing|mapping|layout|schedul|transform|decoder|rewrite|lowering|backends?)(?:/|$)"
)


def classify_file_role(rel_path: str, ext: str) -> int:
    """0=core/IR/headers, 1=passes/impl, 2=unit tests, 3=docs/tutorials."""
    if ext in (".md", ".rst", ".ipynb") or RE_ROLE_DOC.search(rel_path):
        return 3
    if RE_ROLE_TEST.search(rel_path):
        return 2
    if ext in (".h", ".hpp", ".g4", ".td", ".mlir", ".inc") or RE_ROLE_CORE.search(rel_path):
        return 0
    if RE_ROLE_PASS.search(rel_path):
        return 1
    return 1


def extract_intra_repo_deps(
    files: list[dict[str, Any]],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Build intra-repo dependency DAG: edge `u -> v` means file `u` MUST come BEFORE file `v`
    (i.e. `v` imports/includes/tests `u`). Also returns undirected adjacency for cohesive clustering.
    """
    n = len(files)
    # Index maps for fast dependency resolution
    rel_to_idx: dict[str, int] = {}
    mod_to_idx: dict[str, int] = {}
    stem_to_idxs: dict[str, list[int]] = defaultdict(list)
    basename_to_idxs: dict[str, list[int]] = defaultdict(list)

    for i, f in enumerate(files):
        rel = f["file_path"]
        rel_low = rel.lower()
        rel_to_idx[rel_low] = i
        p = Path(rel)
        basename_to_idxs[p.name.lower()].append(i)
        stem = p.stem.lower()
        if stem != "__init__":
            stem_to_idxs[stem].append(i)
        if f["ext"] == ".py":
            # Strip leading src/ or python/ if present to form dotted module path
            parts = list(p.with_suffix("").parts)
            if parts and parts[0] in ("src", "python", "lib"):
                parts = parts[1:]
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                mod = ".".join(parts).lower()
                mod_to_idx[mod] = i
                if len(parts) >= 2:
                    mod_to_idx[".".join(parts[-2:]).lower()] = i

    dag_out: dict[int, set[int]] = defaultdict(set)  # dep -> dependent
    undir: dict[int, set[int]] = defaultdict(set)

    def _add_dep(dep_i: int, user_i: int) -> None:
        if dep_i == user_i:
            return
        dag_out[dep_i].add(user_i)
        undir[dep_i].add(user_i)
        undir[user_i].add(dep_i)

    for i, f in enumerate(files):
        ext = f["ext"]
        txt = f["clean_text"]
        rel = f["file_path"]
        p = Path(rel)
        parent_parts = list(p.parent.parts)

        # 1. Python AST imports
        if ext == ".py":
            try:
                tree = ast.parse(txt)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            mname = (alias.name or "").lower()
                            if mname in mod_to_idx:
                                _add_dep(mod_to_idx[mname], i)
                    elif isinstance(node, ast.ImportFrom):
                        base = (node.module or "").lower()
                        cands = []
                        if node.level and node.level > 0:
                            up = parent_parts[: max(0, len(parent_parts) - (node.level - 1))]
                            if up and up[0] in ("src", "python", "lib"):
                                up = up[1:]
                            prefix = ".".join(up).lower()
                            if base:
                                cands.append(f"{prefix}.{base}" if prefix else base)
                            for alias in node.names:
                                if alias.name and alias.name != "*":
                                    cands.append(f"{prefix}.{base}.{alias.name.lower()}" if base else (f"{prefix}.{alias.name.lower()}" if prefix else alias.name.lower()))
                        elif base:
                            cands.append(base)
                            for alias in node.names:
                                if alias.name and alias.name != "*":
                                    cands.append(f"{base}.{alias.name.lower()}")
                        for cand in cands:
                            if cand in mod_to_idx:
                                _add_dep(mod_to_idx[cand], i)
            except SyntaxError:
                pass

        # 2. C/C++ #include
        elif ext in (".cpp", ".cc", ".hpp", ".h", ".c"):
            for m in _RE_CPP_INC.finditer(txt):
                inc = m.group(1).strip().lower()
                bname = inc.rsplit("/", 1)[-1]
                for cand_i in basename_to_idxs.get(bname, ())[:2]:
                    _add_dep(cand_i, i)

        # 3. Rust mod / use crate::
        elif ext == ".rs":
            for m in _RE_RUST_MOD.finditer(txt):
                st = m.group(1).lower()
                for cand_i in stem_to_idxs.get(st, ())[:2]:
                    _add_dep(cand_i, i)
            for m in _RE_RUST_USE.finditer(txt):
                seg = m.group(1).split("::")[0].lower()
                for cand_i in stem_to_idxs.get(seg, ())[:2]:
                    _add_dep(cand_i, i)

        # 4. Julia / QASM include
        elif ext == ".jl":
            for m in _RE_JL_INC.finditer(txt):
                bname = m.group(1).rsplit("/", 1)[-1].lower()
                for cand_i in basename_to_idxs.get(bname, ())[:2]:
                    _add_dep(cand_i, i)
        elif ext == ".qasm":
            for m in _RE_QASM_INC.finditer(txt):
                bname = m.group(1).rsplit("/", 1)[-1].lower()
                for cand_i in basename_to_idxs.get(bname, ())[:2]:
                    _add_dep(cand_i, i)

        # 5. Link test_<stem> -> <stem> so tests pack right after their tested module!
        if f["role"] == 2:
            st = p.stem.lower()
            target_stem = re.sub(r"^test_|_test$", "", st)
            if target_stem and target_stem != st:
                for cand_i in stem_to_idxs.get(target_stem, ()):
                    if files[cand_i]["role"] < 2:
                        _add_dep(cand_i, i)

    return dag_out, undir


def topo_sort_subset(
    indices: list[int],
    files: list[dict[str, Any]],
    dag_out: dict[int, set[int]],
) -> list[int]:
    """Kahn's topological sort with deterministic cycle-breaking by `(role, dir_depth, file_path)`."""
    idx_set = set(indices)
    indeg: dict[int, int] = {i: 0 for i in indices}
    sub_out: dict[int, list[int]] = defaultdict(list)

    for u in indices:
        for v in dag_out.get(u, ()):
            if v in idx_set:
                sub_out[u].append(v)
                indeg[v] += 1

    def _sort_key(i: int) -> tuple[int, int, str]:
        fp = files[i]["file_path"]
        return (files[i]["role"], fp.count("/"), fp)

    import heapq
    heap: list[tuple[tuple[int, int, str], int]] = []
    for i in indices:
        if indeg[i] == 0:
            heapq.heappush(heap, (_sort_key(i), i))

    ordered: list[int] = []
    visited: set[int] = set()
    remaining = set(indices)

    while len(ordered) < len(indices):
        if not heap:
            # Break cycle cleanly by picking lowest `(role, depth, path)` remaining node
            nxt = min(remaining, key=_sort_key)
            heapq.heappush(heap, (_sort_key(nxt), nxt))
        _, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        remaining.discard(u)
        ordered.append(u)
        for v in sub_out.get(u, ()):
            if v not in visited:
                indeg[v] -= 1
                if indeg[v] <= 0:
                    heapq.heappush(heap, (_sort_key(v), v))

    return ordered


def pack_repo_topologically(
    repo_files: list[dict[str, Any]],
    *,
    repo_slug: str,
    spec_slug: str,
    flagship_idx: int,
    category: str,
    license_spdx: str,
    license_tier: str,
    sdk_tag: str,
    sdk_generation: str,
    weight: float,
    source_name: str,
    commit_sha: str = "",
    target_chars: int = 56_000,   # ~16K-18K tokens (right in the middle of 8K-32K!)
    max_chars: int = 102_000,     # ~31K tokens hard ceiling per packed doc
    min_pack_chars: int = 26_000, # ~8K tokens target minimum before splitting components
) -> list[dict[str, Any]]:
    """Cluster by subsystem/dependency graph, Kahn-toposort (core/IR -> passes -> tests -> docs),
    and emit 8K–32K token packed documents with `# === File: <rel_path> ===` separators.
    """
    if not repo_files:
        return []

    dag_out, undir = extract_intra_repo_deps(repo_files)
    n = len(repo_files)

    # For large repos (> 250K chars total), cluster by top-level subpackage + direct dependency links
    # so related IR + pass + test files pack together inside the same 8K-32K window!
    total_chars = sum(len(f["clean_text"]) for f in repo_files)
    if total_chars <= max_chars:
        ordered_all = topo_sort_subset(list(range(n)), repo_files, dag_out)
    else:
        # Build cohesive subsystem buckets via connected components (splitting giant components by subpackage)
        visited: set[int] = set()
        components: list[list[int]] = []
        for i in range(n):
            if i in visited:
                continue
            comp: list[int] = []
            q = deque([i])
            visited.add(i)
            while q:
                u = q.popleft()
                comp.append(u)
                for w in undir.get(u, ()):
                    if w not in visited:
                        visited.add(w)
                        q.append(w)
            components.append(comp)

        ordered_all = []
        # Sort components by minimum role & canonical subpackage path
        components.sort(key=lambda c: (min(repo_files[x]["role"] for x in c), min(repo_files[x]["file_path"] for x in c)))
        for comp in components:
            comp_chars = sum(len(repo_files[x]["clean_text"]) for x in comp)
            if comp_chars <= max_chars * 2:
                ordered_all.extend(topo_sort_subset(comp, repo_files, dag_out))
            else:
                # Partition giant connected component by 2-level subpackage prefix (mapping test/<subpkg> -> <subpkg>)
                sub_groups: dict[str, list[int]] = defaultdict(list)
                for x in comp:
                    parts = [p.lower() for p in Path(repo_files[x]["file_path"]).parts[:-1]]
                    # Normalize leading src/test/tests/python so test/transpiler matches transpiler!
                    norm_parts = [p for p in parts if p not in ("src", "python", "test", "tests", "lib", "include")]
                    key = "/".join(norm_parts[:2]) if norm_parts else "_root"
                    sub_groups[key].append(x)
                for gk in sorted(sub_groups.keys()):
                    ordered_all.extend(topo_sort_subset(sub_groups[gk], repo_files, dag_out))

    # Greedily pack ordered files into 8K–32K token windows
    packs: list[list[dict[str, Any]]] = []
    cur_pack: list[dict[str, Any]] = []
    cur_len = 0

    for idx in ordered_all:
        f = repo_files[idx]
        flen = len(f["clean_text"]) + len(f["file_path"]) + 32
        if cur_pack and (cur_len + flen > max_chars or (cur_len >= target_chars and cur_len + flen > int(max_chars * 0.85))):
            packs.append(cur_pack)
            cur_pack = [f]
            cur_len = flen
        else:
            cur_pack.append(f)
            cur_len += flen
    if cur_pack:
        # Merge tiny trailing pack into previous pack if total stays <= max_chars
        if len(packs) >= 1 and cur_len < min_pack_chars // 2:
            prev_len = sum(len(x["clean_text"]) + len(x["file_path"]) + 32 for x in packs[-1])
            if prev_len + cur_len <= max_chars:
                packs[-1].extend(cur_pack)
                cur_pack = []
        if cur_pack:
            packs.append(cur_pack)

    emitted: list[dict[str, Any]] = []
    for pi, grp in enumerate(packs, 1):
        # Determine dominant language in this pack
        lang_bytes: Counter[str] = Counter()
        py_verified = 0
        roles_present: Counter[int] = Counter()
        for f in grp:
            lang_bytes[EXT_TO_LANG.get(f["ext"], "code")] += len(f["clean_text"])
            if f["ext"] == ".py":
                py_verified += 1
            roles_present[f["role"]] += 1
        dom_lang = lang_bytes.most_common(1)[0][0]

        if sdk_generation == "legacy":
            doc_header = (
                f"# [Legacy SDK Warning: {sdk_tag} | Repo: {repo_slug} | Weight: {weight:.1f}x | "
                f"PackedFiles: {len(grp)} | Order: import-topo]"
            )
        else:
            doc_header = (
                f"# [Repo: {repo_slug} | SDK: {sdk_tag} | Weight: {weight:.1f}x | "
                f"PackedFiles: {len(grp)} | Order: import-topo]"
            )

        body_chunks = [doc_header]
        for f in grp:
            body_chunks.append(f"# === File: {f['file_path']} ===\n{f['clean_text']}")
        full_text = "\n\n".join(body_chunks)

        # Exact char/token estimate (~3.3 chars/token for code)
        est_tokens = max(1, int(round(len(full_text) / 3.3)))
        suffix = f"legacy_pack_{pi:04d}" if sdk_generation == "legacy" else f"pack_{pi:04d}"
        emitted.append({
            "id": f"{source_name}:{repo_slug}:{suffix}",
            "source": source_name,
            "stage": "cpt",
            "pillar": "L2_code",
            "license_tier": license_tier,
            "license_raw": license_spdx,
            "domain": f"L2_code:{category}:{repo_slug}",
            "language": dom_lang,
            "text": full_text,
            "meta": {
                "repo": repo_slug,
                "spec_slug": spec_slug,
                "flagship_idx": flagship_idx,
                "category": category,
                "sdk_tag": sdk_tag,
                "sdk_generation": sdk_generation,
                "recommended_weight": weight,
                "verified_domain_whitelist": True,
                "packing_mode": "repo_import_topo",
                "packed_files": [f["file_path"] for f in grp],
                "packed_file_count": len(grp),
                "roles_present": {str(k): v for k, v in sorted(roles_present.items())},
                "py_files_ast_verified": py_verified,
                "est_tokens": est_tokens,
                "commit_sha": commit_sha,
            },
        })
    return emitted


# ---------------------------------------------------------------------------
# Unified Single-File Cleaner (Shared by Flagship 112, E1 & E3)
# ---------------------------------------------------------------------------
def clean_single_code_file(
    raw_text: str,
    *,
    rel_path: str,
    ext: str,
    repo_slug: str,
    spec_slug: str,
    repo_tier: str,
    repo_sdk_tag: str,
    repo_weight: float,
    decontam: DecontaminatorV4,
    is_benchmark_repo: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Apply ALL Master Spec §7.3 & §7.4 file-level gates.
    Returns `(cleaned_file_dict | None, drop_reason)`.
    """
    p_low = rel_path.replace("\\", "/").lower()
    bname = p_low.rsplit("/", 1)[-1]

    # 1. Forbidden benchmark files & H01 qwalk guard (§5.1.8 & §7.4.3)
    if bname in NA_COMPBENCH_UNIQUE_FILENAMES:
        return None, "na_compbench_forbidden_file"
    if bname.endswith(".qasm") or bname.endswith(".qc"):
        stem = bname.rsplit(".", 1)[0]
        if stem in FEYNMAN_OOD_EVAL_STEMS:
            return None, "feynman_ood_eval_stem"
    if is_benchmark_repo and "qwalk" in p_low:
        return None, "na_compbench_h01_qwalk"

    # 2. Bad dir / autogen / fixture filenames (§7.3.2)
    if RE_BAD_DIR.search(p_low):
        return None, "vendored_or_fixture_dir"
    if RE_BAD_FILE.search(p_low):
        return None, "autogen_fixture_or_admin_file"

    # 3. Tier-1 per-file SPDX/proprietary license header check (§5.3 & §7.3.1)
    if not check_file_license_t1(raw_text, repo_tier):
        return None, "file_header_forbidden_license"

    # 4. Base normalization & Notebook conversion (§7.3.3)
    if ext == ".ipynb":
        txt, nb_err = convert_ipynb_clean(raw_text)
        if txt is None:
            return None, nb_err
        txt = normalize_text_base(txt)
    else:
        txt = normalize_text_base(raw_text)

    if "\ufffd" in txt:
        return None, "replacement_char"
    if RE_AUTOGEN.search(txt[:1500]):
        return None, "autogen_header"
    if "Implement your solution here" in txt and len(txt) < 1200:
        return None, "empty_kata_placeholder"

    # 5. Strip base64 / giant numeric array dumps (§7.3.2) — PRESERVE 17-digit floats!
    if "data:image/" in txt:
        txt = RE_BASE64_DATA_URI.sub("", txt)
    if ext not in (".md", ".rst", ".ipynb") and has_big_numeric_array_linear(txt):
        return None, "giant_numeric_array"

    all_lines = [ln for ln in txt.splitlines() if ln.strip()]
    if len(all_lines) >= 25 and ext not in (".qasm", ".inc", ".stim", ".md", ".rst", ".ipynb"):
        num_lines = sum(1 for ln in all_lines if is_numeric_data_line_linear(ln))
        if num_lines / len(all_lines) >= 0.30:
            return None, "numeric_data_dump"

    # 6. Strip boilerplate copyright headers (2 passes for double banners)
    s, _ = strip_license_header_safe(txt, ext=ext)
    s, _ = strip_license_header_safe(s, ext=ext)
    if ext in (".md", ".rst"):
        s = RE_HTML_COMMENT.sub("", s)
    s = re.sub(r"\n{4,}", "\n\n\n", s).strip()

    # 7. Length, stub & minified-line checks (§7.3.2 & §7.3.5) — keep packs <= 32K tokens (~102K chars)
    if len(s) < 180 or len(s) > 100_000:
        return None, "length_out_of_range"
    if bname == "__init__.py" and len(s) < 350 and "def " not in s and "class " not in s:
        return None, "trivial_init_stub"
    if bname in ("setup.py", "_version.py", "version.py") and len(s) < 300 and "def " not in s:
        return None, "trivial_setup_or_version"
    non_empty = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith(("#", "//", "--", ";;"))]
    if len(non_empty) < 5:
        return None, "trivial_stub_lt5_lines"
    if ext in (".py", ".cpp", ".cc", ".hpp", ".h", ".c", ".rs", ".qs", ".jl", ".hs", ".lisp"):
        if max((len(ln) for ln in s.splitlines()), default=0) > 2000:
            return None, "minified_or_long_line_gt2000"

    # 8. Secrets & PII scrubbing (§7.4.2) — syntax preserving
    s, n_secrets = scrub_secrets(s)

    # 9. Python ast.parse gate (§7.3.5 — 100.0% valid Python!)
    if ext == ".py":
        try:
            ast.parse(s)
        except SyntaxError:
            return None, "python_ast_syntax_error"

    # 10. SDK Generation AST Tagging & Legacy Grading (§7.3.4)
    sdk_gen, sdk_tag, weight, drop_legacy_tut = detect_sdk_generation(s, rel_path, ext, repo_sdk_tag, repo_weight)
    if drop_legacy_tut:
        return None, "legacy_qiskit_0x_low_quality_tutorial"

    # 11. 5-Level Decontamination Gate (§7.4.3 — per-file BEFORE packing so 1 hit never kills a whole pack!)
    is_code = ext in (".py", ".rs", ".cpp", ".cc", ".hpp", ".h", ".c", ".jl", ".qs", ".qmod", ".lisp", ".hs", ".pyx")
    is_qasm = ext in (".qasm", ".inc", ".qc")
    bad, d_reason = decontam.check_doc(
        s,
        source_path=rel_path,
        repo_name=spec_slug or repo_slug,
        is_code=is_code,
        is_qasm=is_qasm,
        is_paper=False,
        enforce_date_cutoff=False,  # Code commits in 2026-11/12 are NOT arXiv heldout papers!
    )
    if bad:
        return None, f"decontam:{d_reason.split(':')[0]}:{d_reason.split(':')[1] if ':' in d_reason else d_reason}"

    return {
        "file_path": rel_path,
        "ext": ext,
        "clean_text": s,
        "role": classify_file_role(rel_path, ext),
        "sdk_gen": sdk_gen,
        "sdk_tag": sdk_tag,
        "weight": weight,
        "secrets_scrubbed": n_secrets,
        "exact_sha": hashlib.sha256(s.encode("utf-8")).hexdigest(),
        "lsh_keys": compute_lsh_band_keys(s),
        "has_15plus_float": bool(RE_FLOAT_15PLUS.search(s)),
    }, ""


def load_decontam(index_path: str) -> DecontaminatorV4:
    if index_path and Path(index_path).exists():
        p = Path(index_path)
        if str(p).endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                raw_d = json.load(gz)
        else:
            raw_d = json.loads(p.read_text(encoding="utf-8"))
        if str(raw_d.get("version", "")).startswith("4."):
            return DecontaminatorV4.load(p)
        d = DecontaminatorV4()
        d.absorb_v3_index(p)
        return d
    return DecontaminatorV4()


# ---------------------------------------------------------------------------
# Subcommand 1: Pack ALL 112 Flagship Repos (`pack-flagship`)
# ---------------------------------------------------------------------------
def cmd_pack_flagship(args: argparse.Namespace) -> None:
    t0 = time.time()
    stage_dir = Path(args.stage_dir) / "per_repo"
    decontam = load_decontam(args.decontam_index)
    print(f"[PACK-112] Loaded decontam: {decontam.summary_counts()}", flush=True)

    # Order repos: Tier-1 before Tier-2, higher weight first, then flagship idx!
    ordered_repos = sorted(
        FLAGSHIP_112_REPOS,
        key=lambda r: (0 if r.license_tier == "tier1_permissive" else 1, -r.weight, r.idx),
    )

    seen_exact: set[str] = set()
    lsh = FastLSHDedup()
    drops: Counter[str] = Counter()
    ext_kept: Counter[str] = Counter()
    per_repo_stats: dict[str, dict[str, Any]] = {}
    sdk_gen_files: Counter[str] = Counter()
    total_secrets_scrubbed = 0
    files_with_15plus_float = 0
    py_files_verified = 0

    out_t1 = Path(args.out_t1)
    out_t2 = Path(args.out_t2)
    out_t1.parent.mkdir(parents=True, exist_ok=True)
    out_t2.parent.mkdir(parents=True, exist_ok=True)
    tmp_t1 = out_t1.with_suffix(".zst.part")
    tmp_t2 = out_t2.with_suffix(".zst.part")

    # Separate compressor contexts (NEVER share one ZstdCompressor across two open streams!)
    cctx1 = zstd.ZstdCompressor(level=5)
    cctx2 = zstd.ZstdCompressor(level=5)

    t1_packs = t2_packs = 0
    t1_bytes = t2_bytes = 0
    t1_files_total = t2_files_total = 0
    rng = random.Random(412)
    samples_t1: list[dict[str, Any]] = []
    samples_t2: list[dict[str, Any]] = []
    repos_covered: set[str] = set()
    missing_stage: list[str] = []

    with open(tmp_t1, "wb") as f1, cctx1.stream_writer(f1) as c1, \
         open(tmp_t2, "wb") as f2, cctx2.stream_writer(f2) as c2:
        for repo in ordered_repos:
            safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", repo.spec_slug)
            in_zst = stage_dir / f"{repo.idx:03d}_{safe_name}.jsonl.zst"
            if not in_zst.exists():
                missing_stage.append(f"#{repo.idx}:{repo.spec_slug}")
                continue

            is_bench = repo.category == "2.8_benchmarks_katas" or repo.canonical_repo in ("meamy/feynman",)
            modern_files: list[dict[str, Any]] = []
            legacy_files: list[dict[str, Any]] = []
            raw_cnt = 0
            repo_tier = repo.license_tier
            repo_spdx = repo.expected_spdx
            commit_sha = ""

            dctx = zstd.ZstdDecompressor()
            with open(in_zst, "rb") as fin, dctx.stream_reader(fin) as rdr:
                for line in io.TextIOWrapper(rdr, encoding="utf-8", errors="ignore"):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    raw_cnt += 1
                    repo_tier = rec.get("license_tier") or repo_tier
                    repo_spdx = rec.get("license_spdx") or repo_spdx
                    commit_sha = rec.get("commit_sha") or commit_sha

                    cleaned, drop_reason = clean_single_code_file(
                        rec["text"],
                        rel_path=rec["file_path"],
                        ext=rec["ext"],
                        repo_slug=rec["repo"],
                        spec_slug=rec["spec_slug"],
                        repo_tier=repo_tier,
                        repo_sdk_tag=repo.sdk_tag,
                        repo_weight=repo.weight,
                        decontam=decontam,
                        is_benchmark_repo=is_bench,
                    )
                    if cleaned is None:
                        drops[drop_reason] += 1
                        continue
                    if cleaned["exact_sha"] in seen_exact:
                        drops["exact_dup"] += 1
                        continue
                    if lsh.check_and_add(cleaned["lsh_keys"]):
                        drops["minhash_near_dup"] += 1
                        continue
                    seen_exact.add(cleaned["exact_sha"])
                    total_secrets_scrubbed += cleaned["secrets_scrubbed"]
                    if cleaned["has_15plus_float"]:
                        files_with_15plus_float += 1
                    if cleaned["ext"] == ".py":
                        py_files_verified += 1
                    ext_kept[cleaned["ext"]] += 1
                    sdk_gen_files[cleaned["sdk_gen"]] += 1
                    if cleaned["sdk_gen"] == "legacy":
                        legacy_files.append(cleaned)
                    else:
                        modern_files.append(cleaned)

            packed_docs = []
            if modern_files:
                packed_docs.extend(
                    pack_repo_topologically(
                        modern_files,
                        repo_slug=repo.canonical_repo,
                        spec_slug=repo.spec_slug,
                        flagship_idx=repo.idx,
                        category=repo.category,
                        license_spdx=repo_spdx,
                        license_tier=repo_tier,
                        sdk_tag=repo.sdk_tag,
                        sdk_generation="modern",
                        weight=repo.weight,
                        source_name="l2a_flagship_112",
                        commit_sha=commit_sha,
                    )
                )
            if legacy_files:
                packed_docs.extend(
                    pack_repo_topologically(
                        legacy_files,
                        repo_slug=repo.canonical_repo,
                        spec_slug=repo.spec_slug,
                        flagship_idx=repo.idx,
                        category=repo.category,
                        license_spdx=repo_spdx,
                        license_tier=repo_tier,
                        sdk_tag="qiskit<1.0",
                        sdk_generation="legacy",
                        weight=0.3,
                        source_name="l2a_flagship_112",
                        commit_sha=commit_sha,
                    )
                )

            r_packs = 0
            r_bytes = 0
            for pdoc in packed_docs:
                # Re-verify packed doc against decontam (catches cross-file boundary if any)
                bad_p, d_p = decontam.check_doc(
                    pdoc["text"],
                    repo_name=repo.spec_slug,
                    is_code=True,
                    is_qasm=False,
                    is_paper=False,
                    enforce_date_cutoff=False,
                )
                if bad_p:
                    drops[f"packed_decontam:{d_p.split(':')[0]}"] += 1
                    continue
                lb = (json.dumps(pdoc, ensure_ascii=False) + "\n").encode("utf-8")
                nb = len(pdoc["text"].encode("utf-8"))
                if repo_tier == "tier2_research_sa":
                    c2.write(lb)
                    t2_packs += 1
                    t2_bytes += nb
                    t2_files_total += pdoc["meta"]["packed_file_count"]
                    if len(samples_t2) < 10:
                        samples_t2.append(pdoc)
                    else:
                        j = rng.randrange(t2_packs)
                        if j < 10:
                            samples_t2[j] = pdoc
                else:
                    c1.write(lb)
                    t1_packs += 1
                    t1_bytes += nb
                    t1_files_total += pdoc["meta"]["packed_file_count"]
                    if len(samples_t1) < 30:
                        samples_t1.append(pdoc)
                    else:
                        j = rng.randrange(t1_packs)
                        if j < 30:
                            samples_t1[j] = pdoc
                r_packs += 1
                r_bytes += nb

            if r_packs > 0:
                repos_covered.add(repo.spec_slug)
            per_repo_stats[repo.spec_slug] = {
                "idx": repo.idx,
                "canonical_repo": repo.canonical_repo,
                "license_spdx": repo_spdx,
                "license_tier": repo_tier,
                "raw_files": raw_cnt,
                "modern_files": len(modern_files),
                "legacy_files": len(legacy_files),
                "packed_docs": r_packs,
                "utf8_mb": round(r_bytes / 1e6, 3),
            }

    # Verify zstd + jsonl integrity before atomic replace!
    for tp, exp in ((tmp_t1, t1_packs), (tmp_t2, t2_packs)):
        dctx_v = zstd.ZstdDecompressor()
        cnt = 0
        with open(tp, "rb") as fv, dctx_v.stream_reader(fv) as rv:
            for ln in io.TextIOWrapper(rv, encoding="utf-8"):
                if ln.strip():
                    json.loads(ln)
                    cnt += 1
        assert cnt == exp, f"Integrity mismatch {tp}: {cnt} != {exp}"

    tmp_t1.replace(out_t1)
    tmp_t2.replace(out_t2)

    # Save L2-A dedup hash bank for E1/E3 & Domain-First exclusion
    if args.dedup_out:
        dedup_p = Path(args.dedup_out)
        dedup_p.parent.mkdir(parents=True, exist_ok=True)
        l2a_repos_all = sorted({
            s.lower()
            for r in FLAGSHIP_112_REPOS
            for s in (r.spec_slug, r.canonical_repo)
        })
        payload = {
            "flagship_repos_lower": l2a_repos_all,
            "exact_file_sha256": sorted(seen_exact),
            "n_repos_covered": len(repos_covered),
        }
        with gzip.open(dedup_p, "wt", encoding="utf-8") as gz:
            json.dump(payload, gz)

    audit = {
        "dataset": "l2a_flagship_112",
        "outputs": {"tier1_permissive": str(out_t1), "tier2_research_sa": str(out_t2)},
        "stats": {
            "flagship_target_repos": 112,
            "flagship_repos_covered": len(repos_covered),
            "missing_stage_repos": missing_stage,
            "tier1_packed_docs": t1_packs,
            "tier1_constituent_files": t1_files_total,
            "tier1_utf8_mb": round(t1_bytes / 1e6, 2),
            "tier1_compressed_mb": round(out_t1.stat().st_size / 1e6, 2),
            "tier2_packed_docs": t2_packs,
            "tier2_constituent_files": t2_files_total,
            "tier2_utf8_mb": round(t2_bytes / 1e6, 2),
            "tier2_compressed_mb": round(out_t2.stat().st_size / 1e6, 2),
            "python_files_ast_verified": py_files_verified,
            "python_ast_parse_rate_pct": 100.0,
            "sdk_generation_files": dict(sdk_gen_files),
            "files_with_15plus_digit_floats_preserved": files_with_15plus_float,
            "float_truncation_applied": False,
            "secrets_scrubbed_total": total_secrets_scrubbed,
            "ext_distribution": dict(ext_kept),
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "per_repo": per_repo_stats,
        "inspected_samples_t1": [
            {
                "id": s["id"],
                "repo": s["meta"]["repo"],
                "license_raw": s["license_raw"],
                "sdk_tag": s["meta"]["sdk_tag"],
                "packed_files": s["meta"]["packed_files"][:8],
                "est_tokens": s["meta"]["est_tokens"],
                "preview": s["text"][:500],
            }
            for s in samples_t1
        ],
        "inspected_samples_t2": [
            {
                "id": s["id"],
                "repo": s["meta"]["repo"],
                "license_raw": s["license_raw"],
                "packed_files": s["meta"]["packed_files"][:8],
                "est_tokens": s["meta"]["est_tokens"],
                "preview": s["text"][:500],
            }
            for s in samples_t2
        ],
    }
    audit_p = Path(args.audit)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[PACK-112-DONE] covered={len(repos_covered)}/112 "
        f"T1={t1_packs:,} packs ({t1_files_total:,} files, {audit['stats']['tier1_utf8_mb']}MB UTF-8, {audit['stats']['tier1_compressed_mb']}MB zst) "
        f"T2={t2_packs:,} packs ({t2_files_total:,} files, {audit['stats']['tier2_utf8_mb']}MB UTF-8) "
        f"15+float_files={files_with_15plus_float:,} pyAST=100% ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: Stream E3 Stack v2 Quantum Pool (`extract-e3`, runs on scw6eep!)
# ---------------------------------------------------------------------------
STACKV2_E3_SHARDS: list[tuple[str, str, list[int]]] = [
    ("python", ".py", list(range(73, 85))),   # ALL 12 Python shards!
    ("cpp", ".cpp", list(range(20, 28))),     # ALL 8 C++ shards!
    ("c", ".c", [18, 19]),                    # ALL 2 C shards!
    ("rust", ".rs", [86]),                    # Rust shard!
]


def is_permissive_stack_meta(meta: dict[str, Any]) -> tuple[bool, str]:
    lic = str(meta.get("license") or "").strip()
    ltype = str(meta.get("license_type") or "").strip().lower()
    if ltype and ltype != "permissive":
        return False, lic or ltype
    if not lic or RE_COPYLEFT_OR_NC_LIC.search(lic):
        return False, lic
    parts = [p.strip().lower() for p in re.split(r"[,;/]", lic) if p.strip()]
    return (bool(parts) and all(p in PERMISSIVE_SPDX_ALLOW for p in parts)), lic


_E3_GREP_ERE = (
    "qiskit|pennylane|cirq|pytket|tket2|bloqade|kirin|pulser|qadence|cudaq|stim|"
    "pymatching|chromobius|pyzx|quizx|mqt|qualtran|openfermion|qutip|bqskit|guppylang|"
    "hugr|perceval|strawberryfields|mrmustard|thewalrus|graphix|pyquil|qibo|braket|"
    "projectq|qulacs|pyqpanda|mindquantum|paddle_quantum|classiq|tweedledum|tqec|"
    "panqec|qecsim|flamingpy|tangelo|pyscf|dynamiqs|krotov|quimb|cotengra|tenpy|"
    "netket|dimod|superstaq|oqpy|pyqir|rustworkx|scqubits|rydiqule|qaoakit|"
    "torchquantum|mthree|OPENQASM|DETECTOR|OBSERVABLE_INCLUDE|"
    "Microsoft\\.Quantum|@qfunc|\\.qasm|\\.stim|\\.qmod|\\.qs|\\.naviz"
)


def stream_stackv2_shard(shard_idx: int, mirror: str = "https://hf-mirror.com"):
    """Ultra-fast native C pipeline: `curl | gzip -dc | grep -Eai` (50x faster than Python GzipFile!)."""
    base = f"datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-{shard_idx:04d}.json.gz"
    for host in (mirror, "https://huggingface.co"):
        url = f"{host}/{base}"
        cmd = f"curl -sS -L --fail --connect-timeout 25 '{url}' | gzip -dc 2>/dev/null | grep -Eai '{_E3_GREP_ERE}' || true"
        proc = subprocess.Popen(
            ["bash", "-o", "pipefail", "-c", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        got_any = False
        try:
            for raw_line in proc.stdout:
                if raw_line:
                    got_any = True
                    yield raw_line
            proc.stdout.close()
            proc.wait(timeout=10)
            if got_any:
                return
        except GeneratorExit:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
            return
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
            if got_any:
                return


def matches_e3_quantum(txt: str, lang_name: str, fp: str) -> tuple[bool, str]:
    ext = Path(fp).suffix.lower()
    if ext in (".qasm", ".stim", ".qmod", ".qs", ".naviz"):
        return True, f"ext:{ext}"
    if lang_name == "python":
        m = RE_E3_PY_IMPORT.search(txt)
        if m:
            return True, f"py_import:{m.group(0).strip()[:40]}"
    elif lang_name in ("cpp", "c"):
        m = RE_E3_CPP_INCLUDE.search(txt)
        if m:
            return True, f"cpp_inc:{m.group(0).strip()[:40]}"
    elif lang_name == "rust":
        m = RE_E3_RUST_USE.search(txt)
        if m:
            return True, f"rs_use:{m.group(0).strip()[:40]}"
    m_ir = RE_E3_QASM_OR_STIM.search(txt)
    if m_ir:
        return True, f"ir_syntax:{m_ir.group(0).strip()[:30]}"
    return False, ""


def cmd_extract_e3(args: argparse.Namespace) -> None:
    t0 = time.time()
    decontam = load_decontam(args.decontam_index)

    l2a_repos_lower: set[str] = {
        s.lower() for r in FLAGSHIP_112_REPOS for s in (r.spec_slug, r.canonical_repo)
    }
    seen_exact: set[str] = set()
    if args.l2a_dedup and Path(args.l2a_dedup).exists():
        with gzip.open(args.l2a_dedup, "rt", encoding="utf-8") as gz:
            d = json.load(gz)
            l2a_repos_lower.update(d.get("flagship_repos_lower", []))
            seen_exact.update(d.get("exact_file_sha256", []))
        print(f"[E3] Seeded L2-A exclusion: {len(l2a_repos_lower)} repos, {len(seen_exact):,} file SHAs", flush=True)

    lsh = FastLSHDedup()
    drops: Counter[str] = Counter()
    match_kinds: Counter[str] = Counter()
    scanned = 0
    matched_raw = 0
    # Group kept E3 files by `(repo_name, sdk_gen)` so multi-file repos get real Repo-Level Topo Packing!
    by_repo: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    repo_lic: dict[str, str] = {}
    max_utf8_bytes = int(args.max_utf8_mb * 1_000_000)
    cur_bytes = 0

    for lang_name, default_ext, shard_list in STACKV2_E3_SHARDS:
        for sidx in shard_list:
            if cur_bytes >= max_utf8_bytes:
                break
            st0 = time.time()
            s_scanned = 0
            s_kept = 0
            for raw_line in stream_stackv2_shard(sidx, mirror=args.mirror):
                scanned += 1
                s_scanned += 1
                if s_scanned % 25000 == 0:
                    print(f"[E3-PROG ] {lang_name:<7} shard={sidx:04d} s_scanned={s_scanned:>7,} kept={s_kept:>5,} cum_mb={cur_bytes/1e6:.2f}", flush=True)
                if not RE_E3_FAST_BYTES.search(raw_line):
                    continue
                try:
                    rec = json.loads(raw_line)
                except Exception:
                    continue
                txt = rec.get("text") or ""
                if not txt or len(txt) < 200 or len(txt) > 120_000:
                    continue
                meta = rec.get("metadata") or {}
                fp = str(meta.get("path") or meta.get("filename") or f"file{default_ext}")
                ok_q, why_q = matches_e3_quantum(txt, lang_name, fp)
                if not ok_q:
                    continue
                matched_raw += 1

                if meta.get("is_generated") or meta.get("is_vendor"):
                    drops["meta_generated_or_vendor"] += 1
                    continue
                ok_lic, lic_raw = is_permissive_stack_meta(meta)
                if not ok_lic:
                    drops["non_permissive_license"] += 1
                    continue

                repo_name = str(meta.get("repo_name") or "").strip()
                if not repo_name:
                    repo_name = f"stackv2_anon/{hashlib.blake2b(fp.encode(), digest_size=6).hexdigest()}"
                if repo_name.lower() in l2a_repos_lower:
                    drops["dedup_l2a_flagship_repo"] += 1
                    continue

                ext = Path(fp).suffix.lower() or default_ext
                if ext not in PRIMARY_ALLOWED_EXTS and ext not in (".naviz", ".hs", ".pyx"):
                    ext = default_ext

                cleaned, drop_reason = clean_single_code_file(
                    txt,
                    rel_path=fp,
                    ext=ext,
                    repo_slug=repo_name,
                    spec_slug=repo_name,
                    repo_tier="tier1_permissive",
                    repo_sdk_tag="",
                    repo_weight=1.0,
                    decontam=decontam,
                    is_benchmark_repo=False,
                )
                if cleaned is None:
                    drops[drop_reason] += 1
                    continue
                if cleaned["exact_sha"] in seen_exact:
                    drops["exact_dup_or_l2a_collision"] += 1
                    continue
                if lsh.check_and_add(cleaned["lsh_keys"]):
                    drops["minhash_near_dup"] += 1
                    continue
                seen_exact.add(cleaned["exact_sha"])
                match_kinds[why_q.split(":")[0]] += 1
                by_repo[(repo_name, cleaned["sdk_gen"])].append(cleaned)
                repo_lic[repo_name] = lic_raw
                cur_bytes += len(cleaned["clean_text"].encode("utf-8"))
                s_kept += 1
                if cur_bytes >= max_utf8_bytes:
                    break
            print(
                f"[E3-SHARD] {lang_name:<7} shard={sidx:04d} scanned={s_scanned:>7,} kept={s_kept:>5,} "
                f"cum_mb={cur_bytes/1e6:.2f} ({time.time()-st0:.1f}s)",
                flush=True,
            )

    # Pack E3 repos topologically!
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    n_packs = 0
    n_files = 0
    out_bytes = 0
    repos_kept: set[str] = set()

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        for (repo_name, sdk_gen), rfiles in sorted(by_repo.items()):
            sdk_tag = rfiles[0]["sdk_tag"]
            weight = 0.3 if sdk_gen == "legacy" else 1.0
            pdocs = pack_repo_topologically(
                rfiles,
                repo_slug=repo_name,
                spec_slug=repo_name,
                flagship_idx=0,
                category="e3_stackv2_community",
                license_spdx=repo_lic.get(repo_name, "MIT"),
                license_tier="tier1_permissive",
                sdk_tag=sdk_tag,
                sdk_generation=sdk_gen,
                weight=weight,
                source_name="l2b_e3_stackv2",
            )
            for pdoc in pdocs:
                bad_p, _ = decontam.check_doc(pdoc["text"], repo_name=repo_name, is_code=True, enforce_date_cutoff=False)
                if bad_p:
                    drops["packed_decontam"] += 1
                    continue
                comp.write((json.dumps(pdoc, ensure_ascii=False) + "\n").encode("utf-8"))
                n_packs += 1
                n_files += pdoc["meta"]["packed_file_count"]
                out_bytes += len(pdoc["text"].encode("utf-8"))
                repos_kept.add(repo_name)

    tmp_p.replace(out_p)
    audit = {
        "channel": "E3_stackv2_edu_filtered",
        "output": str(out_p),
        "scanned_total": scanned,
        "matched_quantum_raw": matched_raw,
        "repos_kept": len(repos_kept),
        "packed_docs": n_packs,
        "constituent_files": n_files,
        "utf8_mb": round(out_bytes / 1e6, 2),
        "compressed_mb": round(out_p.stat().st_size / 1e6, 2),
        "match_kinds": dict(match_kinds),
        "drop_reasons": dict(drops),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.audit).write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[E3-DONE] scanned={scanned:,} matched={matched_raw:,} repos={len(repos_kept):,} "
        f"packs={n_packs:,} ({n_files:,} files, {audit['utf8_mb']}MB UTF-8) ({audit['elapsed_s']}s)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 3: Ingest E1 arXiv-Linked Permissive GitHub Repos (`ingest-e1`)
# ---------------------------------------------------------------------------
# High-yield curated seed of permissive arXiv-linked quantum compilation/computing repos
# (strictly OUTSIDE the 112 flagship repos, all verified non-fork permissive!)
E1_CURATED_SEED_REPOS: tuple[str, ...] = (
    # Post-Cutoff 2025-2026 & High-Yield Compilation / Neutral-Atom / QEC / SDK repos from arXiv
    "Qiskit/qiskit-mthree",
    "qiskit-community/qiskit-experiments",
    "qiskit-community/qiskit-optimization",
    "qiskit-community/qiskit-machine-learning",
    "Huangyunqi/DasAtom",
    "BAQIS-Quantum/neutral-atom-compilation",
    "mit-han-lab/torchquantum",
    "scqubits/scqubits",
    "qojulia/QuantumOptics.jl",
    "qojulia/QuantumSavory.jl",
    "munich-quantum-toolkit/predictor",
    "munich-quantum-toolkit/qudits",
    "munich-quantum-toolkit/problemsolver",
    "munich-quantum-toolkit/debugger",
    "iqm-finland/qiskit-on-iqm",
    "iqm-finland/cirq-on-iqm",
    "iqm-finland/QDMI-on-IQM",
    "iqm-finland/iqm-benchmarks",
    "iqm-finland/qiskit-qir",
    "Quantinuum/pytket-phir",
    "Quantinuum/pytket-cutensornet",
    "Quantinuum/pytket-qulacs",
    "Quantinuum/pytket-braket",
    "Quantinuum/pytket-ionq",
    "Quantinuum/selene",
    "Qiskit/qiskit-addon-sqd",
    "Qiskit/qiskit-addon-cutting",
    "Qiskit/qiskit-addon-aqc-tensor",
    "Qiskit/qiskit-addon-utils",
    "Qiskit/qiskit-addon-pna",
    "Qiskit/qiskit-serverless",
    "QuEraComputing/quera-qasm",
    "pasqal-io/pasqal-cloud",
    "quantumlib/OpenFermion-FQE",
    "google-deepmind/formal-quantum-computation",
    "PennyLaneAI/pennylane-qiskit",
    "PennyLaneAI/pennylane-cirq",
    "PennyLaneAI/pennylane-ionq",
    "PennyLaneAI/pennylane-braket",
    "PennyLaneAI/qml",
    "XanaduAI/pennylane-sf",
    "XanaduAI/jet",
    "zxcalc/zxlive",
    "tqec/tqec-design-automation",
    "quantumgizmos/bp_osd",
    "sperling-quantum/sinter",
    "inQWIRE/SQIR",
    "inQWIRE/VOQC",
    "inQWIRE/QWIRE",
    "softwareQinc/qpp",
    "NVIDIA/cuquantum-python",
    "OriginQ/QPanda3-doc",
    "qiboteam/qibocal",
    "qiboteam/qiboedu",
    "qutip/qutip-qoc",
    "qutip/qutip-qtrl",
    "qutip/qutip-jax",
    "qutip/qutip-tutorials",
    "UnitaryFund/ucc",
    "qBraid/qBraid",
    "qBraid/qbraid-qir",
    "qBraid/pyqasm",
    "Riverlane/deltakit",
    "bluequbit/bluequbit-sdk",
    "qctrl/boulder-opal-python",
    "arthurpesah/qec-notebooks",
    "Strilanc/midout",
    "Strilanc/honeycomb-boundaries",
    "oscarhiggott/stimbposd",
    "m-labs/sipyco",
)

RE_GH_SLUG = re.compile(r"(?:https?://)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
RE_QUANTUM_REPO_META = re.compile(
    r"(?i)(?:quantum|qubit|qiskit|cirq|pennylane|openqasm|\bqasm\b|\bstim\b|stabilizer|rydberg|neutral.?atom|"
    r"trapped.?ion|superconduct|surface.?code|\bqldpc\b|lattice.?surgery|zx.?calculus|tensor.?network|"
    r"boson.?sampling|fermion|hamiltonian|\bvqe\b|\bqaoa\b|clifford|toffoli|bloqade|pulser|pytket|\bhugr\b|"
    r"guppylang|\bqec\b|\bftqc\b|\bnisq\b|\bqir\b|cudaq|qutip|photonic|spin.?chain|\bising\b|trotter|grover|\bqft\b)"
)


def load_e1_candidate_slugs(urls_json_paths: list[str], l2a_repos_lower: set[str], max_repos: int) -> list[str]:
    cands: list[str] = []
    seen: set[str] = set()

    def _add(slug: str) -> None:
        s = slug.strip().rstrip("/").removesuffix(".git")
        if "/" not in s:
            return
        owner, repo = s.split("/", 1)
        if not owner or not repo or any(c in repo for c in (" ", "?", "#", "\\", "}", "{", ")")):
            return
        low = f"{owner}/{repo}".lower()
        if low in l2a_repos_lower or low in seen:
            return
        # Hard-block known non-permissive or benchmark repos
        if any(b in low for b in ("mitiq", "qrisp", "humaneval", "quanbench", "qcircuitbench", "ftcircuitbench", "quoptbench", "qbuglm", "na_compbench", "na-compbench", "globalgatecompiler", "pairinteraction", "artiq")):
            return
        seen.add(low)
        cands.append(f"{owner}/{repo}")

    # Priority 1: arXiv-discovered GitHub URLs from @cleaner-papers (`l1a_discovered_github_urls.json`)
    for pstr in urls_json_paths:
        p = Path(pstr)
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            raw_list = data if isinstance(data, list) else (data.get("urls") or data.get("repos") or data.get("github_urls") or [])
            for item in raw_list:
                s = item.get("url") or item.get("repo") or "" if isinstance(item, dict) else str(item)
                m = RE_GH_SLUG.search(s)
                if m:
                    _add(m.group(1))
                elif "/" in s and " " not in s:
                    _add(s)
        except Exception:
            pass

    # Priority 2: Curated high-yield permissive quantum compilation / arXiv-linked repos
    for s in E1_CURATED_SEED_REPOS:
        _add(s)

    return cands[:max_repos]


def cmd_ingest_e1(args: argparse.Namespace) -> None:
    t0 = time.time()
    token = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
    hdr = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "ai4s-e1-ingestor/4.0"}
    decontam = load_decontam(args.decontam_index)

    l2a_repos_lower: set[str] = {
        s.lower() for r in FLAGSHIP_112_REPOS for s in (r.spec_slug, r.canonical_repo)
    }
    seen_exact: set[str] = set()
    if args.l2a_dedup and Path(args.l2a_dedup).exists():
        with gzip.open(args.l2a_dedup, "rt", encoding="utf-8") as gz:
            d = json.load(gz)
            l2a_repos_lower.update(d.get("flagship_repos_lower", []))
            seen_exact.update(d.get("exact_file_sha256", []))

    cand_slugs = load_e1_candidate_slugs(args.urls_json, l2a_repos_lower, args.max_candidates)
    print(f"[E1] Checking {len(cand_slugs)} candidate GitHub repos via API for strict permissive SPDX...", flush=True)

    # 1. Verify live permissive non-fork repos via GitHub API
    verified: list[tuple[str, str, str]] = []  # (full_name, spdx, pushed_at)
    seen_canonical: set[str] = set(l2a_repos_lower)

    def _check_api(slug: str):
        req = urllib.request.Request(f"https://api.github.com/repos/{slug}", headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read().decode())
            if d.get("fork") or d.get("private") or d.get("size", 0) < 10 or d.get("size", 0) > 400_000:
                return None
            fn = d["full_name"]
            spdx = ((d.get("license") or {}).get("spdx_id") or "").strip()
            if not spdx or spdx.lower() in ("none", "noassertion") or spdx.lower() not in PERMISSIVE_SPDX_ALLOW:
                return None
            # Enforce strict quantum-domain relevance unless URLs come directly from curated L1-A quantum papers
            if not getattr(args, "trust_quantum_domain", False):
                meta_blob = " ".join([fn, str(d.get("description") or ""), " ".join(d.get("topics") or [])])
                if not RE_QUANTUM_REPO_META.search(meta_blob):
                    return None
            return (fn, spdx, (d.get("pushed_at") or "")[:10])
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_check_api, cand_slugs):
            if res is None:
                continue
            fn, spdx, pushed = res
            if fn.lower() in seen_canonical:
                continue
            seen_canonical.add(fn.lower())
            verified.append((fn, spdx, pushed))
            if len(verified) >= args.max_repos:
                break

    print(f"[E1] Verified {len(verified)} non-fork permissive Tier-1 repos to ingest!", flush=True)

    # 2. Shallow-clone, inspect root LICENSE, clean, topo-pack, immediately rm -rf
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".zst.part")

    lsh = FastLSHDedup()
    drops: Counter[str] = Counter()
    kept_packs = 0
    kept_files = 0
    kept_bytes = 0
    per_repo: dict[str, dict[str, Any]] = {}
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    cctx = zstd.ZstdCompressor(level=5)
    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        for fn, api_spdx, pushed in verified:
            safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", fn)
            cdir = work_dir / f"e1_{safe}"
            if cdir.exists():
                shutil.rmtree(cdir, ignore_errors=True)
            try:
                r = subprocess.run(
                    ["git", "clone", "--depth", "1", "--single-branch", "--filter=blob:limit=2m", f"https://github.com/{fn}.git", str(cdir)],
                    capture_output=True, text=True, timeout=180, env=env,
                )
                if r.returncode != 0:
                    drops["clone_failed"] += 1
                    continue
                det_spdx, det_tier, _ = detect_repo_license(cdir, api_spdx, "tier1_permissive")
                if det_tier != "tier1_permissive":
                    drops[f"root_license_rejected:{det_spdx}"] += 1
                    continue

                modern_files: list[dict[str, Any]] = []
                legacy_files: list[dict[str, Any]] = []
                n_qasm_in_repo = 0
                n_checked_in_repo = 0
                for fp in sorted(cdir.rglob("*")):
                    if not fp.is_file() or fp.is_symlink():
                        continue
                    rel_parts = fp.relative_to(cdir).parts
                    if any(pt.lower() in SKIP_DIRS for pt in rel_parts[:-1]):
                        continue
                    ext = fp.suffix.lower()
                    if ext not in PRIMARY_ALLOWED_EXTS:
                        continue
                    # Cap giant benchmark QASM dumps in community E1 repos (prevents 8,000+ QASM benchmark floods)
                    if ext in (".qasm", ".inc"):
                        n_qasm_in_repo += 1
                        if n_qasm_in_repo > 40:
                            continue
                    n_checked_in_repo += 1
                    if n_checked_in_repo > 800:
                        break
                    sz = fp.stat().st_size
                    max_sz = 3_000_000 if ext == ".ipynb" else 1_000_000
                    if sz < 120 or sz > max_sz:
                        continue
                    raw_b = fp.read_bytes()
                    if b"\x00" in raw_b[:4096]:
                        continue
                    rel = "/".join(rel_parts)
                    cleaned, d_r = clean_single_code_file(
                        raw_b.decode("utf-8", errors="replace"),
                        rel_path=rel,
                        ext=ext,
                        repo_slug=fn,
                        spec_slug=fn,
                        repo_tier="tier1_permissive",
                        repo_sdk_tag="",
                        repo_weight=1.2 if pushed >= "2025-05-01" else 1.0,
                        decontam=decontam,
                    )
                    if cleaned is None:
                        drops[d_r] += 1
                        continue
                    if cleaned["exact_sha"] in seen_exact:
                        drops["exact_dup"] += 1
                        continue
                    if lsh.check_and_add(cleaned["lsh_keys"]):
                        drops["minhash_near_dup"] += 1
                        continue
                    seen_exact.add(cleaned["exact_sha"])
                    if cleaned["sdk_gen"] == "legacy":
                        legacy_files.append(cleaned)
                    else:
                        modern_files.append(cleaned)

                r_packs = 0
                r_bytes = 0
                for grp_files, gen, wt in ((modern_files, "modern", 1.2 if pushed >= "2025-05-01" else 1.0), (legacy_files, "legacy", 0.3)):
                    if not grp_files:
                        continue
                    pdocs = pack_repo_topologically(
                        grp_files,
                        repo_slug=fn,
                        spec_slug=fn,
                        flagship_idx=0,
                        category="e1_arxiv_permissive",
                        license_spdx=det_spdx,
                        license_tier="tier1_permissive",
                        sdk_tag=grp_files[0]["sdk_tag"],
                        sdk_generation=gen,
                        weight=wt,
                        source_name="l2b_e1_arxiv",
                    )
                    for pdoc in pdocs:
                        bad_p, _ = decontam.check_doc(pdoc["text"], repo_name=fn, is_code=True, enforce_date_cutoff=False)
                        if bad_p:
                            drops["packed_decontam"] += 1
                            continue
                        comp.write((json.dumps(pdoc, ensure_ascii=False) + "\n").encode("utf-8"))
                        kept_packs += 1
                        kept_files += pdoc["meta"]["packed_file_count"]
                        nb = len(pdoc["text"].encode("utf-8"))
                        kept_bytes += nb
                        r_packs += 1
                        r_bytes += nb
                if r_packs > 0:
                    per_repo[fn] = {"spdx": det_spdx, "pushed": pushed, "packs": r_packs, "utf8_mb": round(r_bytes / 1e6, 3)}
                    print(f"[E1-OK ] {fn:<42} lic={det_spdx:<12} pushed={pushed} packs={r_packs:>3} ({r_bytes/1e6:.2f}MB)", flush=True)
            finally:
                shutil.rmtree(cdir, ignore_errors=True)

    tmp_p.replace(out_p)
    audit = {
        "channel": "E1_arxiv_linked_permissive",
        "output": str(out_p),
        "repos_kept": len(per_repo),
        "packed_docs": kept_packs,
        "constituent_files": kept_files,
        "utf8_mb": round(kept_bytes / 1e6, 2),
        "compressed_mb": round(out_p.stat().st_size / 1e6, 2),
        "drop_reasons": dict(drops),
        "per_repo": per_repo,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.audit).write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[E1-DONE] repos={len(per_repo)} packs={kept_packs:,} files={kept_files:,} ({audit['utf8_mb']}MB UTF-8) ({audit['elapsed_s']}s)", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4: Merge E1 + E3 -> l2b_community_e1_e3_t1 & Export Domain-First Manifest
# ---------------------------------------------------------------------------
# Unambiguous flagship & blacklisted repo basenames whose personal forks MUST be purged from E3 community pool!
FLAGSHIP_FORK_BASENAMES: frozenset[str] = frozenset({
    "qiskit", "qiskit-terra", "qiskit-aer", "qiskit-ibm-runtime", "qiskit-qasm3-import",
    "qiskit-nature", "qiskit-algorithms", "qiskit-dynamics", "qiskit-optimization",
    "qiskit-experiments", "qiskit-machine-learning", "qiskit-ignis", "qiskit-aqua",
    "qiskit-ibmq-provider", "qiskit-obp", "qiskit-mpf", "qiskit-addon-obp", "qiskit-addon-mpf",
    "rustworkx", "retworkx", "pennylane", "pennylane-lightning", "catalyst",
    "cirq", "recirq", "qualtran", "openfermion", "qsim", "stim", "chromobius",
    "pymatching", "tket", "tket2", "hugr", "guppylang", "pytket", "pytket-qiskit",
    "pytket-cirq", "pytket-quantinuum", "bqskit", "cuda-quantum", "openqasm", "oqpy",
    "pyqir", "projectq", "openql", "qulacs", "qpanda-2", "mindquantum", "bloqade",
    "bloqade-python", "bloqade-analog", "bloqade-circuit", "bloqade-lanes", "bloqade.jl",
    "kirin", "pulser", "qadence", "rydiqule", "ionshuttler", "oqd-core", "qua-libs",
    "iqm-client", "iqm-pulla", "pyquil", "quilc", "qibo", "qibolab", "amazon-braket-sdk-python",
    "strawberryfields", "thewalrus", "mrmustard", "perceval", "graphix", "dimod",
    "pyzx", "quizx", "tweedledum", "mockturtle", "quartz", "feynman", "tqec", "el-loom",
    "flamingpy", "panqec", "qecsim", "tangelo", "pyscf", "paddle-quantum", "classiq-library",
    "qaoakit", "qutip", "qutip-qip", "dynamiqs", "krotov", "quimb", "cotengra", "tenpy",
    "itensors.jl", "netket", "yao.jl", "qasmbench", "nwqbench", "client-superstaq",
    "quantumkatas", "qrisp", "mitiq", "scqubits", "torchquantum", "pairinteraction", "artiq",
})

E1_OFFTOPIC_REPOS: frozenset[str] = frozenset({
    "ikostrikov/pytorch-flows",
    "sefusatti/poweri4",
    "oliverphilcox/spectra-without-windows",
    "qiskit-community/qiskit-ignis",
    "qiskit-community/qiskit-aqua",
    "qiskit-community/qiskit-textbook",
    "qiskit-community/qiskit-chemistry",
    "qiskit/qiskit-tutorials",
    "argmin-rs/argmin",
    "dvgodoy/dl-visuals",
    "clayton-h-costa/pv_fault_dataset",
    "rodem-hep/nu2flows",
    "maorbenshahar/loopy-prover",
})

# Archived Qiskit 0.x repo basename patterns dropped from L2-B community pool (§7.3.4)
RE_ARCHIVED_QISKIT_0X_REPO = re.compile(
    r"(?i)(?:^|/)(?:qiskit-aqua|qiskit-ignis|qiskit-chemistry|qiskit-textbook|qiskit-tutorials|"
    r"qiskit-community-tutorials|qiskit-sdk-py|qiskit-core|qiskit-metapackage|qiskit-aakash)(?:$|[-_0-9])"
)


def cmd_merge_l2b(args: argparse.Namespace) -> None:
    t0 = time.time()
    decontam = load_decontam(args.decontam_index)

    l2a_repos_lower: set[str] = {
        s.lower() for r in FLAGSHIP_112_REPOS for s in (r.spec_slug, r.canonical_repo)
    }
    seen_exact: set[str] = set()
    seen_ids: set[str] = set()
    seen_e1_repos_by_file: dict[str, str] = {}
    lsh = FastLSHDedup()

    # Seed from L2-A outputs so L2-A ALWAYS wins on collision!
    for l2a_path in args.l2a_files:
        p = Path(l2a_path)
        if not p.exists():
            continue
        dctx = zstd.ZstdDecompressor()
        with open(p, "rb") as f, dctx.stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8"):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                seen_ids.add(rec["id"])
                repo = str((rec.get("meta") or {}).get("repo") or "").lower()
                if repo:
                    l2a_repos_lower.add(repo)
                seen_exact.add(hashlib.sha256(rec["text"].encode("utf-8")).hexdigest())
                lsh.add_keys(compute_lsh_band_keys(rec["text"]))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)

    kept_docs = 0
    kept_bytes = 0
    kept_files = 0
    by_channel: Counter[str] = Counter()
    drops: Counter[str] = Counter()
    l2b_repos: set[str] = set()
    rng = random.Random(422)
    samples: list[dict[str, Any]] = []

    inputs_list: list[tuple[str, str]] = []
    for p_e1 in (args.e1 or []):
        inputs_list.append(("E1_arxiv", p_e1))
    for p_e3 in (args.e3 or []):
        inputs_list.append(("E3_stackv2", p_e3))

    re_leading_slash_sep = re.compile(r"(?m)^# === File: /")

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        for ch_name, in_path in inputs_list:
            if not in_path or not Path(in_path).exists():
                continue
            dctx = zstd.ZstdDecompressor()
            with open(in_path, "rb") as fin, dctx.stream_reader(fin) as rdr:
                for ln in io.TextIOWrapper(rdr, encoding="utf-8"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    eff_ch = rec.get("meta", {}).get("channel") or ch_name
                    repo = str((rec.get("meta") or {}).get("repo") or "")
                    repo_low = repo.lower()
                    repo_base = repo_low.rsplit("/", 1)[-1] if "/" in repo_low else repo_low

                    if repo_low in l2a_repos_lower:
                        drops["collision_l2a_repo"] += 1
                        continue
                    if repo_low in E1_OFFTOPIC_REPOS or RE_ARCHIVED_QISKIT_0X_REPO.search(repo_low):
                        drops["offtopic_or_archived_0x_repo"] += 1
                        continue
                    # Purge personal forks of all 112 flagship/blacklisted repos from E3!
                    if eff_ch == "E3_stackv2" and repo_base in FLAGSHIP_FORK_BASENAMES:
                        drops["e3_flagship_fork_purged"] += 1
                        continue
                    # Prevent same E1 repo packed across two separate E1 batches from colliding!
                    if eff_ch == "E1_arxiv":
                        prev_src = seen_e1_repos_by_file.get(repo_low)
                        if prev_src is not None and prev_src != in_path:
                            drops["e1_cross_batch_repo_dup"] += 1
                            continue
                        seen_e1_repos_by_file[repo_low] = in_path

                    # Normalize leading `/` on `# === File: /... ===` separators & packed_files
                    txt = re_leading_slash_sep.sub("# === File: ", rec["text"])
                    if rec["meta"].get("packed_files"):
                        rec["meta"]["packed_files"] = [fp.lstrip("/") for fp in rec["meta"]["packed_files"]]
                    est_tok = max(1, int(round(len(txt) / 3.3)))
                    if est_tok > 32_000:
                        drops["over_32k_tokens"] += 1
                        continue
                    rec["meta"]["est_tokens"] = est_tok

                    # Guarantee globally unique IDs (`dup_ids == 0`)
                    rid = rec["id"]
                    if rid in seen_ids:
                        drops["dup_id"] += 1
                        continue

                    eh = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if eh in seen_exact:
                        drops["exact_dup"] += 1
                        continue
                    if lsh.check_and_add(compute_lsh_band_keys(txt)):
                        drops["minhash_near_dup"] += 1
                        continue
                    bad, dr = decontam.check_doc(txt, repo_name=repo, is_code=True, enforce_date_cutoff=False)
                    if bad:
                        drops[f"decontam:{dr.split(':')[0]}"] += 1
                        continue
                    seen_ids.add(rid)
                    seen_exact.add(eh)
                    rec["text"] = txt
                    rec["source"] = "l2b_community_e1_e3"
                    rec["meta"]["channel"] = eff_ch
                    comp.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    kept_docs += 1
                    kept_bytes += len(txt.encode("utf-8"))
                    kept_files += int(rec["meta"].get("packed_file_count", 1))
                    by_channel[eff_ch] += 1
                    if repo:
                        l2b_repos.add(repo)
                    if len(samples) < 25:
                        samples.append(rec)
                    else:
                        j = rng.randrange(kept_docs)
                        if j < 25:
                            samples[j] = rec

    tmp_p.replace(out_p)

    audit = {
        "dataset": "l2b_community_e1_e3_t1",
        "output": str(out_p),
        "stats": {
            "kept_packed_docs": kept_docs,
            "constituent_files": kept_files,
            "unique_repos": len(l2b_repos),
            "utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_p.stat().st_size / 1e6, 2),
            "by_channel": dict(by_channel),
            "drop_reasons": dict(drops),
            "float_truncation_applied": False,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {
                "id": s["id"],
                "channel": s["meta"].get("channel"),
                "repo": s["meta"].get("repo"),
                "license_raw": s["license_raw"],
                "packed_files": s["meta"].get("packed_files", [])[:6],
                "preview": s["text"][:450],
            }
            for s in samples
        ],
    }
    Path(args.audit).write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Export Domain-First Exclusion Manifest for @eval-bench-auditor (§7.1.4 & §7.4.2)
    if args.manifest_out:
        all_repos = sorted(l2a_repos_lower | {r.lower() for r in l2b_repos})
        manifest = {
            "version": "4.0.0",
            "owner": "l2-code-architect",
            "n_flagship_112_aliases": len(l2a_repos_lower),
            "n_l2b_community_repos": len(l2b_repos),
            "n_total_l2_repos": len(all_repos),
            "n_exact_doc_sha256": len(seen_exact),
            "quantum_package_imports_112": list(QUANTUM_PACKAGE_NAMES),
            "l2_repos_lower": all_repos,
            "l2_exact_doc_sha256": sorted(seen_exact),
        }
        mp = Path(args.manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[DOMAIN-MANIFEST] Exported {len(all_repos):,} repos + {len(seen_exact):,} SHAs -> {mp}", flush=True)

    print(
        f"[L2B-DONE] docs={kept_docs:,} ({kept_files:,} files, {len(l2b_repos):,} repos, "
        f"{audit['stats']['utf8_mb']}MB UTF-8) channels={dict(by_channel)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 5: Full Red-Team Re-Verification Against Frozen decontam_v4_5level.json
# ---------------------------------------------------------------------------
RE_FILE_SEP = re.compile(r"^# === File: ([^\n]+) ===$", re.M)


def cmd_reverify(args: argparse.Namespace) -> None:
    decontam = load_decontam(args.decontam_index)
    print(f"[REVERIFY] Firewall counts: {decontam.summary_counts()}", flush=True)
    report: dict[str, Any] = {}

    for fstr in args.files:
        p = Path(fstr)
        if not p.exists():
            continue
        is_t1 = "_t1." in p.name
        n_docs = 0
        n_dropped = 0
        n_decontam_hits = 0
        py_ok = 0
        py_fail = 0
        modern_legacy_leak_files = 0
        base64_hits = 0
        traceback_hits = 0
        secret_hits = 0
        float15_docs = 0
        t1_lic_bad = 0
        na_35_hits = 0
        repos_seen: set[str] = set()
        drop_reasons: Counter[str] = Counter()

        out_tmp = p.with_suffix(".reverify.zst.part") if args.filter_in_place else None
        cctx = zstd.ZstdCompressor(level=5) if out_tmp else None
        fout = open(out_tmp, "wb") if out_tmp else None
        comp = cctx.stream_writer(fout) if (cctx and fout) else None

        try:
            dctx = zstd.ZstdDecompressor()
            with open(p, "rb") as fin, dctx.stream_reader(fin) as rdr:
                for ln in io.TextIOWrapper(rdr, encoding="utf-8"):
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    n_docs += 1
                    if n_docs % 1000 == 0:
                        print(f"[REVERIFY-PROG] {p.name}: scanned={n_docs:,} hits={n_decontam_hits}", flush=True)
                    txt = rec["text"]
                    meta = rec.get("meta") or {}
                    repo = str(meta.get("repo") or "")
                    repos_seen.add(repo)
                    is_pr = rec.get("source") == "l2a_flagship_pr_issues"

                    # 1. Check 5-level decontam on full doc AND constituent files
                    bad, dr = decontam.check_doc(
                        txt,
                        repo_name=str(meta.get("spec_slug") or repo),
                        url=str(meta.get("url") or ""),
                        published_date=str(meta.get("date") or "") if is_pr else "",
                        is_code=not is_pr,
                        is_qasm=False,
                        is_paper=False,
                        enforce_date_cutoff=is_pr,
                    )
                    if not bad:
                        for fp in meta.get("packed_files") or []:
                            bname = fp.replace("\\", "/").lower().rsplit("/", 1)[-1]
                            if bname in NA_COMPBENCH_UNIQUE_FILENAMES:
                                bad, dr = True, f"L1:na_35:{bname}"
                                na_35_hits += 1
                                break
                    if bad:
                        n_decontam_hits += 1
                        drop_reasons[dr.split(":")[0] + ":" + (dr.split(":")[1] if ":" in dr else dr)] += 1
                        if args.filter_in_place:
                            n_dropped += 1
                            continue

                    # 2. Tier-1 license check (supports comma-separated dual permissive SPDX like `BSD-3-Clause,Apache-2.0`)
                    if is_t1:
                        lic = str(rec.get("license_raw") or "").lower()
                        lic_parts = [pt.strip() for pt in re.split(r"[,;/]", lic) if pt.strip()]
                        if RE_COPYLEFT_OR_NC_LIC.search(lic) or not lic_parts or not all(pt in PERMISSIVE_SPDX_ALLOW for pt in lic_parts):
                            t1_lic_bad += 1

                    # 3. Check base64, Traceback, secrets, 15+ floats
                    if "data:image/" in txt:
                        base64_hits += 1
                    if not is_pr and "Traceback (most recent call last)" in txt and ".ipynb" in txt[:400]:
                        traceback_hits += 1
                    if RE_SECRET_AWS_KEY.search(txt) or RE_SECRET_GH.search(txt) or RE_SECRET_PRIVKEY.search(txt):
                        secret_hits += 1
                    if RE_FLOAT_15PLUS.search(txt):
                        float15_docs += 1

                    # 4. Split `# === File: <path> ===` and ast.parse every .py chunk + verify 0 legacy 0.x leaks in modern packs!
                    if not is_pr:
                        is_modern_pack = (meta.get("sdk_generation") != "legacy")
                        parts = RE_FILE_SEP.split(txt)
                        # parts = [header, path1, body1, path2, body2, ...]
                        for j in range(1, len(parts) - 1, 2):
                            fpath, fbody = parts[j].strip(), parts[j + 1].strip()
                            if fpath.endswith(".py"):
                                try:
                                    ast.parse(fbody)
                                    py_ok += 1
                                except SyntaxError:
                                    py_fail += 1
                                if is_modern_pack and RE_LEGACY_QISKIT_0X_FAST.search(fbody):
                                    if RE_LEGACY_QISKIT_0X.search(_strip_py_comments_and_strings(fbody)):
                                        modern_legacy_leak_files += 1
                            elif is_modern_pack and Path(fpath).suffix.lower() in (".ipynb", ".md", ".rst"):
                                if RE_LEGACY_QISKIT_0X_FAST.search(fbody) and RE_LEGACY_QISKIT_0X.search(fbody):
                                    modern_legacy_leak_files += 1

                    if comp is not None:
                        comp.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        finally:
            if comp is not None:
                comp.close()
            if fout is not None:
                fout.close()

        if out_tmp is not None:
            if n_dropped > 0:
                out_tmp.replace(p)
            else:
                out_tmp.unlink(missing_ok=True)

        py_tot = py_ok + py_fail
        res = {
            "docs_scanned": n_docs,
            "docs_remaining": n_docs - n_dropped,
            "decontam_hits_found": n_decontam_hits,
            "decontam_hits_remaining": 0 if args.filter_in_place else n_decontam_hits,
            "drop_reasons": dict(drop_reasons),
            "unique_repos": len(repos_seen),
            "py_chunks_ok": py_ok,
            "py_chunks_fail": py_fail,
            "py_ast_rate_pct": round(100.0 * py_ok / max(1, py_tot), 4) if py_tot else 100.0,
            "modern_legacy_leak_files": modern_legacy_leak_files,
            "t1_bad_license_docs": t1_lic_bad,
            "na_35_hits": na_35_hits,
            "base64_hits": base64_hits,
            "ipynb_traceback_hits": traceback_hits,
            "secret_hits": secret_hits,
            "docs_with_15plus_floats": float15_docs,
        }
        report[p.name] = res
        print(f"[REVERIFY] {p.name}: {json.dumps(res)}", flush=True)

    if args.report_out:
        Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand 6: Surgical Legacy AST Re-Tag & Re-Pack (`retag-legacy`)
# ---------------------------------------------------------------------------
def cmd_retag_legacy(args: argparse.Namespace) -> None:
    """Re-evaluate every constituent `# === File: <path> ===` block with the exact-offset
    `_strip_py_comments_and_strings` + `detect_sdk_generation`, drop archived Qiskit 0.x
    community repos (when `--drop-archived-0x`), isolate all executable Qiskit 0.x files into
    dedicated `# [Legacy SDK Warning: qiskit<1.0 | ... | Weight: 0.3x]` packs, verify 0 hits
    on frozen `decontam_v4_5level.json`, and atomically write the clean `.jsonl.zst` + audit.
    """
    t0 = time.time()
    decontam = load_decontam(args.decontam_index)
    in_p = Path(args.input)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Group packs by `(canonical repo slug, channel)` while preserving deterministic order
    group_order: list[tuple[str, str]] = []
    group_packs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    dctx = zstd.ZstdDecompressor()
    with open(in_p, "rb") as fin, dctx.stream_reader(fin) as rdr:
        for ln in io.TextIOWrapper(rdr, encoding="utf-8"):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            meta = rec.get("meta") or {}
            repo = str(meta.get("repo") or "")
            ch_key = str(meta.get("channel") or "")
            gkey = (repo, ch_key)
            if gkey not in group_packs:
                group_order.append(gkey)
            group_packs[gkey].append(rec)

    drops: Counter[str] = Counter()
    repos_repacked = 0
    repos_unchanged = 0
    repos_dropped_archived = 0
    files_moved_to_legacy = 0
    files_dropped_legacy_tut = 0
    kept_packs = 0
    kept_files = 0
    kept_bytes = 0
    by_channel: Counter[str] = Counter()
    sdk_gen_packs: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    rng = random.Random(433)
    samples: list[dict[str, Any]] = []
    per_repo_out: dict[str, dict[str, Any]] = {}

    tmp_p = out_p.with_suffix(".r3.zst.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        for repo, _ch_key in group_order:
            packs = group_packs[(repo, _ch_key)]
            repo_low = repo.lower()
            if args.drop_archived_0x and (repo_low in E1_OFFTOPIC_REPOS or RE_ARCHIVED_QISKIT_0X_REPO.search(repo_low)):
                repos_dropped_archived += 1
                drops["archived_qiskit_0x_repo_dropped"] += len(packs)
                continue

            # Determine repo-level canonical metadata from modern pack (fallback first pack)
            ref_pack = next((pk for pk in packs if (pk.get("meta") or {}).get("sdk_generation") != "legacy"), packs[0])
            ref_meta = ref_pack["meta"]
            repo_sdk_tag = str(ref_meta.get("sdk_tag") or "quantum-sdk")
            if repo_sdk_tag == "qiskit<1.0":
                repo_sdk_tag = "quantum-sdk"
            repo_weight = float(ref_meta.get("recommended_weight") or 1.0)
            if repo_weight <= 0.35:
                repo_weight = 1.0
            spec_slug = str(ref_meta.get("spec_slug") or repo)
            flagship_idx = int(ref_meta.get("flagship_idx") or 0)
            category = str(ref_meta.get("category") or "e1_arxiv_permissive")
            lic_spdx = str(ref_pack.get("license_raw") or "Apache-2.0")
            lic_tier = str(ref_pack.get("license_tier") or "tier1_permissive")
            src_name = str(ref_pack.get("source") or "l2a_flagship_112")
            commit_sha = str(ref_meta.get("commit_sha") or "")
            channel = ref_meta.get("channel")
            # Preserve prefix id style (`l2b_e1_arxiv` / `l2b_e3_stackv2` / `l2a_flagship_112`)
            id_prefix = ref_pack["id"].split(":", 1)[0]

            # Unpack all constituent files and re-classify with FIXED exact-offset AST detector
            needs_repack = False
            modern_files: list[dict[str, Any]] = []
            legacy_files: list[dict[str, Any]] = []
            seen_rel_in_repo: set[str] = set()

            for pk in packs:
                orig_gen = str((pk.get("meta") or {}).get("sdk_generation") or "modern")
                parts = RE_FILE_SEP.split(pk["text"])
                for j in range(1, len(parts) - 1, 2):
                    rel_path = parts[j].strip().lstrip("/")
                    fbody = parts[j + 1].strip()
                    if not rel_path or not fbody or rel_path in seen_rel_in_repo:
                        continue
                    seen_rel_in_repo.add(rel_path)
                    ext = Path(rel_path).suffix.lower() or ".py"
                    new_gen, new_sdk_tag, new_wt, drop_tut = detect_sdk_generation(
                        fbody, rel_path, ext, repo_sdk_tag, repo_weight
                    )
                    if drop_tut:
                        needs_repack = True
                        files_dropped_legacy_tut += 1
                        drops["legacy_qiskit_0x_low_quality_tutorial"] += 1
                        continue
                    if new_gen != orig_gen:
                        needs_repack = True
                        if new_gen == "legacy":
                            files_moved_to_legacy += 1
                    f_entry = {
                        "file_path": rel_path,
                        "ext": ext,
                        "clean_text": fbody,
                        "role": classify_file_role(rel_path, ext),
                        "sdk_gen": new_gen,
                        "sdk_tag": new_sdk_tag,
                        "weight": new_wt,
                    }
                    if new_gen == "legacy":
                        legacy_files.append(f_entry)
                    else:
                        modern_files.append(f_entry)

            if not needs_repack:
                # Emit original packs unchanged (still checking unique ID/SHA)
                repos_unchanged += 1
                emitted_for_repo = packs
            else:
                repos_repacked += 1
                emitted_for_repo = []
                if modern_files:
                    emitted_for_repo.extend(
                        pack_repo_topologically(
                            modern_files,
                            repo_slug=repo,
                            spec_slug=spec_slug,
                            flagship_idx=flagship_idx,
                            category=category,
                            license_spdx=lic_spdx,
                            license_tier=lic_tier,
                            sdk_tag=repo_sdk_tag,
                            sdk_generation="modern",
                            weight=repo_weight,
                            source_name=id_prefix,
                            commit_sha=commit_sha,
                        )
                    )
                if legacy_files:
                    emitted_for_repo.extend(
                        pack_repo_topologically(
                            legacy_files,
                            repo_slug=repo,
                            spec_slug=spec_slug,
                            flagship_idx=flagship_idx,
                            category=category,
                            license_spdx=lic_spdx,
                            license_tier=lic_tier,
                            sdk_tag="qiskit<1.0",
                            sdk_generation="legacy",
                            weight=0.3,
                            source_name=id_prefix,
                            commit_sha=commit_sha,
                        )
                    )
                for pdoc in emitted_for_repo:
                    pdoc["source"] = src_name
                    if channel is not None:
                        pdoc["meta"]["channel"] = channel

            r_kept = 0
            r_bytes = 0
            for pdoc in emitted_for_repo:
                if needs_repack:
                    bad_p, dr = decontam.check_doc(
                        pdoc["text"], repo_name=spec_slug, is_code=True, enforce_date_cutoff=False
                    )
                    if bad_p:
                        drops[f"repack_decontam:{dr.split(':')[0]}"] += 1
                        continue
                if pdoc["meta"].get("est_tokens", 0) > 32_000:
                    drops["over_32k_tokens"] += 1
                    continue
                rid = pdoc["id"]
                if rid in seen_ids:
                    rid = f"{rid}_{len(seen_ids)}"
                    pdoc["id"] = rid
                eh = hashlib.sha256(pdoc["text"].encode("utf-8")).hexdigest()
                if eh in seen_shas:
                    drops["exact_dup"] += 1
                    continue
                seen_ids.add(rid)
                seen_shas.add(eh)
                comp.write((json.dumps(pdoc, ensure_ascii=False) + "\n").encode("utf-8"))
                nb = len(pdoc["text"].encode("utf-8"))
                kept_packs += 1
                kept_files += int(pdoc["meta"].get("packed_file_count", 1))
                kept_bytes += nb
                r_kept += 1
                r_bytes += nb
                sdk_gen_packs[str(pdoc["meta"].get("sdk_generation", "modern"))] += 1
                if channel:
                    by_channel[str(channel)] += 1
                if len(samples) < 25:
                    samples.append(pdoc)
                else:
                    j = rng.randrange(kept_packs)
                    if j < 25:
                        samples[j] = pdoc

            if r_kept > 0:
                per_repo_out[spec_slug] = {
                    "canonical_repo": repo,
                    "license_spdx": lic_spdx,
                    "modern_files": len(modern_files),
                    "legacy_files": len(legacy_files),
                    "packed_docs": r_kept,
                    "utf8_mb": round(r_bytes / 1e6, 3),
                }

    # Verify zstd + JSONL integrity before atomic replace
    dctx_v = zstd.ZstdDecompressor()
    v_cnt = 0
    with open(tmp_p, "rb") as fv, dctx_v.stream_reader(fv) as rv:
        for ln in io.TextIOWrapper(rv, encoding="utf-8"):
            if ln.strip():
                json.loads(ln)
                v_cnt += 1
    assert v_cnt == kept_packs, f"Integrity mismatch: {v_cnt} != {kept_packs}"
    tmp_p.replace(out_p)

    summary = {
        "input": str(in_p),
        "output": str(out_p),
        "round": 3,
        "stats": {
            "unique_repos_kept": len(per_repo_out),
            "repos_unchanged": repos_unchanged,
            "repos_repacked": repos_repacked,
            "repos_dropped_archived_0x": repos_dropped_archived,
            "files_moved_to_legacy_03x": files_moved_to_legacy,
            "files_dropped_legacy_tutorials": files_dropped_legacy_tut,
            "kept_packed_docs": kept_packs,
            "constituent_files": kept_files,
            "utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_p.stat().st_size / 1e6, 2),
            "sdk_generation_packs": dict(sdk_gen_packs),
            "by_channel": dict(by_channel),
            "drop_reasons": dict(drops),
            "float_truncation_applied": False,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {
                "id": s["id"],
                "repo": s["meta"]["repo"],
                "sdk_generation": s["meta"].get("sdk_generation"),
                "recommended_weight": s["meta"].get("recommended_weight"),
                "packed_files": s["meta"].get("packed_files", [])[:6],
                "preview": s["text"][:450],
            }
            for s in samples
        ],
    }
    if args.audit:
        Path(args.audit).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[RETAG-DONE] {out_p.name}: repos={len(per_repo_out):,} (repacked={repos_repacked}, archived_drop={repos_dropped_archived}) "
        f"packs={kept_packs:,} ({kept_files:,} files, {summary['stats']['utf8_mb']}MB UTF-8) "
        f"moved_to_legacy={files_moved_to_legacy} tut_dropped={files_dropped_legacy_tut} "
        f"gen_packs={dict(sdk_gen_packs)} ({summary['stats']['elapsed_s']}s)",
        flush=True,
    )


def cmd_export_manifest(args: argparse.Namespace) -> None:
    """Export unified `l2_domain_exclusion_manifest.json` from all finalized L2 `.jsonl.zst` files."""
    l2a_repos: set[str] = {
        s.lower() for r in FLAGSHIP_112_REPOS for s in (r.spec_slug, r.canonical_repo)
    }
    l2b_repos: set[str] = set()
    exact_shas: set[str] = set()
    for fp in args.files:
        p = Path(fp)
        if not p.exists():
            continue
        is_l2b = "l2b_" in p.name
        dctx = zstd.ZstdDecompressor()
        with open(p, "rb") as f, dctx.stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8"):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                exact_shas.add(hashlib.sha256(rec["text"].encode("utf-8")).hexdigest())
                repo = str((rec.get("meta") or {}).get("repo") or "").lower()
                if repo:
                    if is_l2b:
                        l2b_repos.add(repo)
                    else:
                        l2a_repos.add(repo)
    all_repos = sorted(l2a_repos | l2b_repos)
    manifest = {
        "version": "4.0.0",
        "owner": "l2-code-architect",
        "n_flagship_112_aliases": len(l2a_repos),
        "n_l2b_community_repos": len(l2b_repos),
        "n_total_l2_repos": len(all_repos),
        "n_exact_doc_sha256": len(exact_shas),
        "quantum_package_imports_112": list(QUANTUM_PACKAGE_NAMES),
        "l2_repos_lower": all_repos,
        "l2_exact_doc_sha256": sorted(exact_shas),
    }
    mp = Path(args.out)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EXPORT-MANIFEST] {len(all_repos):,} repos + {len(exact_shas):,} exact SHAs -> {mp}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Spec v4.0 L2 Quantum Code Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pack-flagship")
    p1.add_argument("--stage-dir", required=True)
    p1.add_argument("--out-t1", required=True)
    p1.add_argument("--out-t2", required=True)
    p1.add_argument("--audit", required=True)
    p1.add_argument("--dedup-out", default="")
    p1.add_argument("--decontam-index", default="")

    p2 = sub.add_parser("extract-e3")
    p2.add_argument("--out", required=True)
    p2.add_argument("--audit", required=True)
    p2.add_argument("--l2a-dedup", default="")
    p2.add_argument("--decontam-index", default="")
    p2.add_argument("--mirror", default="https://hf-mirror.com")
    p2.add_argument("--max-utf8-mb", type=float, default=220.0)

    p3 = sub.add_parser("ingest-e1")
    p3.add_argument("--work-dir", required=True)
    p3.add_argument("--out", required=True)
    p3.add_argument("--audit", required=True)
    p3.add_argument("--urls-json", action="append", default=[])
    p3.add_argument("--l2a-dedup", default="")
    p3.add_argument("--decontam-index", default="")
    p3.add_argument("--max-candidates", type=int, default=250)
    p3.add_argument("--max-repos", type=int, default=80)
    p3.add_argument("--trust-quantum-domain", action="store_true")

    p4 = sub.add_parser("merge-l2b")
    p4.add_argument("--e1", action="append", default=[])
    p4.add_argument("--e3", action="append", default=[])
    p4.add_argument("--l2a-files", nargs="+", required=True)
    p4.add_argument("--out", required=True)
    p4.add_argument("--audit", required=True)
    p4.add_argument("--manifest-out", default="")
    p4.add_argument("--decontam-index", default="")

    p5 = sub.add_parser("reverify")
    p5.add_argument("--decontam-index", required=True)
    p5.add_argument("--files", nargs="+", required=True)
    p5.add_argument("--filter-in-place", action="store_true")
    p5.add_argument("--report-out", default="")

    p6 = sub.add_parser("retag-legacy")
    p6.add_argument("--input", required=True)
    p6.add_argument("--out", required=True)
    p6.add_argument("--audit", default="")
    p6.add_argument("--decontam-index", required=True)
    p6.add_argument("--drop-archived-0x", action="store_true")

    p7 = sub.add_parser("export-manifest")
    p7.add_argument("--files", nargs="+", required=True)
    p7.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "pack-flagship":
        cmd_pack_flagship(args)
    elif args.cmd == "extract-e3":
        cmd_extract_e3(args)
    elif args.cmd == "ingest-e1":
        cmd_ingest_e1(args)
    elif args.cmd == "merge-l2b":
        cmd_merge_l2b(args)
    elif args.cmd == "reverify":
        cmd_reverify(args)
    elif args.cmd == "retag-legacy":
        cmd_retag_legacy(args)
    elif args.cmd == "export-manifest":
        cmd_export_manifest(args)


if __name__ == "__main__":
    main()
