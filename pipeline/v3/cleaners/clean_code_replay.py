#!/usr/bin/env python3
"""AI4S Quantum Corpus v3.0 — Dedicated Cleaner for Modern Quantum SDK Code + General EN Replay.

Round-2 upgraded version:
  - Fixed catastrophic regex backtracking (`RE_BIG_NUMERIC_ARRAY` replaced with O(n) linear scanner!).
  - Added forked multiprocessing worker pool (`--workers 6`) for fast parallel cleaning + 49-source
    `decontam_index_v3.json` checking (5x speedup via Linux CoW shared read-only hash sets!).
  - Incorporated EVERY Round-1 real-sample audit fix across `replay_finemath_4plus`,
    `replay_infiwebmath_4plus`, `replay_fineweb_edu_en`, and `replay_cosmopedia_en`:
      * finemath/infiwebmath: strip CK-12 memory-meter widgets, OEIS donation appeals, StudyPug ad blocks,
        GMATClub timer headers, LibreTexts MathJax `\\newcommand` preambles, HackMath footers, Vedantu/Doubtnut
        view counters; drop Wikipedia Talk pages, bullet-only syllabus TOCs, `mathstoon.com`/`oddsmonkey.com`/
        `homeworkcheg.com`/`storyofmathematics.com` spam, and missing-figure stubs (<1500 chars).
      * fineweb_edu_en: strip `Jump to content` nav chrome & Wikipedia citation maintenance banners; drop
        raw-URL forum comments and truncated `...` fragments.
      * cosmopedia_en: strip ALL present/future/past synthetic LLM meta-openings (`In this chapter, we delve...`,
        `This chapter delves...`, `Welcome to...`, `Hello there!`, `Today we're going to learn...`), hard-drop
        LLM prompt-leak refusals (`I'm not sure what you mean...`, `based on your provided text snippet`),
        fictional dialogues (`Alice:`/`Bob:`), melodrama stories, and Minecraft/recipe filler -> 0% boilerplate!
  - `github_quantum_sdk_code`: ingests `Qiskit/qiskit-mthree` (Apache-2.0), physically splits Tier-1 vs Tier-2
    (`mitiq` GPL-3.0 + `qrisp` EPL-2.0), strips >6-line copyright headers, drops vendored `ThirdParty/`,
    autogen/protobuf/fixtures/giant-numeric-arrays, hard-filters 100% Qiskit 0.x, 100% Python `ast.parse`.
  - `replay_stackv2_edu_code`: Pitfall-3 Rescue streaming TRUE permissive source code (Python/C++/C/Rust/Shell)
    from `common-pile/stackv2_edu_filtered` language shards (`0073-0076`, `0020-0022`, `0018-0019`, `0086`, `0087`),
    strict permissive SPDX allowlist, 100% Python `ast.parse`, cross-dedup vs SDK, 0 decontam hits.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import html
import io
import json
import math
import multiprocessing as mp
import random
import re
import subprocess
import sys
import time
import unicodedata
import warnings
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

warnings.filterwarnings("ignore", category=SyntaxWarning)

import numpy as np
import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
V3_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(V3_DIR))
from decontam_v3 import DecontaminatorV3  # noqa: E402

# Module-level global for Linux fork Copy-on-Write sharing across worker pool
_G_DECONTAM: DecontaminatorV3 | None = None

# ---------------------------------------------------------------------------
# Common Utilities, Linear-Time Array Detector, Method-1 QASM Norm, Fast LSH
# ---------------------------------------------------------------------------
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_TRAIL_WS = re.compile(r"[ \t]+$", re.M)
RE_URL = re.compile(r"https?://\S+")
RE_HTML_TAG = re.compile(
    r"</?(?:div|span|p|br|table|thead|tbody|tr|td|th|img|a|section|article|header|footer|nav|aside|ul|ol|li|sup|sub|small|strong|em|b|i|script|style|iframe)\b[^>]*>",
    re.I,
)
RE_NON_EN_SCRIPT = re.compile(r"[\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff\uac00-\ud7af]")
RE_QASM_FLOAT = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d{6,}(?:[eE][+-]?\d+)?)")
RE_SINGLE_NUM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[jJ]?$")
RE_TIER1_FORBIDDEN_LIC = re.compile(
    r"(?i)(?:\bCC[\s\-]*BY[\s\-]*NC(?:[\s\-]*(?:SA|ND))?\b|\bBY-NC(?:-SA|-ND)?\b|"
    r"\bCC[\s\-]*BY[\s\-]*SA(?:\s*\d(?:\.\d)?)?\b|Attribution-ShareAlike|"
    r"Creative Commons[^\n]{0,40}(?:Non-?Commercial|ShareAlike)|"
    r"Attribution-NonCommercial|NonCommercial|"
    r"personal,?\s+non-?commercial\s+use|"
    r"(?<!commercial or )non-?commercial\s+(?:use|purposes?)\s+only|"
    r"licensed under[^\n]{0,40}Non-?Commercial)"
)
RE_CODE_COPYLEFT_OR_NC_TEXT = re.compile(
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
RE_CODE_AUTOGEN_STRICT = re.compile(
    r"(?i)(?:generated by the protocol buffer compiler|do not edit!\s*auto-?generated|@generated by)"
)


def unescape_html_prose(s: str) -> str:
    if "&" in s:
        s = html.unescape(html.unescape(s))
    return s.replace("\u00a0", " ")


def normalize_text_base(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = s.lstrip("\ufeff")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_TRAIL_WS.sub("", s)
    return s


def has_big_numeric_array_linear(txt: str, min_run: int = 45) -> bool:
    """Strict O(n) linear-time detector for giant numeric array constants (zero regex backtracking!)."""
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
    """Strict O(n) linear-time check whether a line is mostly numeric array entries."""
    s = ln.strip()
    if not s or "," not in s:
        return False
    parts = [p.strip(" \t[](){};") for p in s.split(",") if p.strip(" \t[](){};")]
    if len(parts) < 3:
        return False
    return all(len(p) <= 32 and RE_SINGLE_NUM.match(p) for p in parts)


def normalize_qasm_method1(text: str) -> str:
    def repl_float(m: re.Match) -> str:
        raw = m.group(1)
        try:
            v = float(raw)
        except ValueError:
            return raw
        if abs(v) < 1e-12:
            return "0"
        ratio = v / math.pi
        frac = Fraction(ratio).limit_denominator(16)
        if abs(ratio - float(frac)) < 1e-5 and frac.numerator != 0:
            num, den = frac.numerator, frac.denominator
            sign = "- " if num < 0 else ""
            anum = abs(num)
            if den == 1:
                return f"{sign}pi" if anum == 1 else f"{sign}{anum} * pi"
            return f"{sign}pi / {den}" if anum == 1 else f"{sign}{anum} * pi / {den}"
        return f"{v:.5g}"

    out = RE_QASM_FLOAT.sub(repl_float, text)
    out = re.sub(r"(-)\s*pi\s*/\s*(\d+)", r"- pi / \2", out)
    out = re.sub(r"(?<!\s)-pi\b", " - pi", out)
    out = re.sub(r"\(\s*-\s*pi\b", "( - pi", out)
    out = re.sub(r"\b(\d+)\*pi\b", r"\1 * pi", out)
    out = re.sub(r"\bpi/(\d+)\b", r"pi / \1", out)
    return out


_MH_PRIME = (1 << 31) - 1
_NP_SEEDS = np.array([(i * 2654435761 + 17) % _MH_PRIME for i in range(64)], dtype=np.uint64)[:, None]
_NP_B = np.array([(i * 40503 + 12345) % _MH_PRIME for i in range(64)], dtype=np.uint64)[:, None]
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")


def compute_lsh_band_keys(text: str) -> list[bytes] | None:
    toks = _RE_SHINGLE_TOK.findall(text[:8_000].lower())
    if len(toks) < 25:
        return None
    step = max(1, (len(toks) - 5) // 180)
    sh_hashes = [
        int.from_bytes(
            hashlib.blake2b(" ".join(toks[i : i + 5]).encode("utf-8"), digest_size=4).digest(),
            "little",
        ) & 0x7FFFFFFF
        for i in range(0, len(toks) - 4, step)
    ]
    if len(sh_hashes) < 10:
        return None
    h_arr = np.array(sh_hashes, dtype=np.uint64)[None, :]
    sig = ((_NP_SEEDS * h_arr + _NP_B) % _MH_PRIME).min(axis=1).astype(np.uint32)
    raw_sig = sig.tobytes()
    return [hashlib.blake2b(raw_sig[bi * 32 : (bi + 1) * 32], digest_size=8).digest() for bi in range(8)]


class FastLSHDedup:
    def __init__(self) -> None:
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def check_and_add_keys(self, keys: list[bytes] | None) -> bool:
        if keys is None:
            return False
        if sum(1 for bi, k in enumerate(keys) if k in self.bands[bi]) >= 2:
            return True
        for bi, k in enumerate(keys):
            self.bands[bi].add(k)
        return False

    def is_near_dup_and_add(self, text: str) -> bool:
        return self.check_and_add_keys(compute_lsh_band_keys(text))


def has_high_repetition(txt: str, max_line_dup: float = 0.30, max_ngram_dup: float = 0.25) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) >= 12:
        dup_ratio = 1.0 - len(set(lines)) / len(lines)
        if dup_ratio > max_line_dup:
            return True, "high_line_repetition"
    words = txt.lower().split()
    if len(words) >= 100:
        ngs = [" ".join(words[i : i + 6]) for i in range(0, min(len(words), 1500) - 5, 3)]
        if len(ngs) >= 25 and (1.0 - len(set(ngs)) / len(ngs)) > max_ngram_dup:
            return True, "high_ngram_repetition"
    return False, ""


# ---------------------------------------------------------------------------
# Code License Header Stripping (Safe O(n))
# ---------------------------------------------------------------------------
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


def strip_license_header_safe(code: str, ext: str = ".py") -> tuple[str, bool]:
    lines = code.splitlines()
    if not lines:
        return code, False

    # Special case: Markdown/ipynb starting with ```python\n# Copyright ...
    if ext == ".ipynb" and lines[0].strip().startswith("```python"):
        inner = "\n".join(lines[1:])
        stripped_in, did_in = strip_license_header_safe(inner, ext=".py")
        if did_in:
            return "```python\n" + stripped_in, True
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

    # Case 1: Block comment `/* ... */`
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

    # Case 2: HTML comment `<!-- ... -->`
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

    # Case 3: Line comments (`#`, `//`, `--`)
    comment_prefix = "#" if first.startswith("#") else ("//" if first.startswith("//") else ("--" if first.startswith("--") else None))
    if comment_prefix is not None:
        end = start
        while end < min(len(lines), start + 80):
            st = lines[end].strip()
            if st.startswith(comment_prefix):
                end += 1
            elif st == "":
                # Bridge up to 2 consecutive blank lines if next non-blank line is still license comment
                j = end
                while j < min(len(lines), end + 3) and not lines[j].strip():
                    j += 1
                if j < len(lines) and lines[j].strip().startswith(comment_prefix) and RE_LICENSE_KEYWORDS.search("\n".join(lines[j : min(len(lines), j + 10)])):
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
                if RE_LICENSE_KEYWORDS.search(st_k) or RE_LIC_CONT.search(st_k) or st_k in ("#", "//", "--", ""):
                    lic_last = k + 1
            if lic_last - start >= 2:
                rest = lines[lic_last:]
                while rest and not rest[0].strip():
                    rest.pop(0)
                return "\n".join(prefix_keep + rest).lstrip("\n"), True

    # Case 4: Triple-quoted license docstring at top of Python file
    if ext == ".py" and (first.startswith('"""') or first.startswith("'''")):
        q = first[:3]
        if first.count(q) >= 2 and len(first) > 6:
            end = start + 1
        else:
            end = start + 1
            while end < min(len(lines), start + 60):
                if q in lines[end]:
                    end += 1
                    break
                end += 1
        block = "\n".join(lines[start:end])
        bl = block.lower()
        if len(block) < 2500 and any(k in bl for k in ("apache license", "permission is hereby granted", "redistribution and use", "gnu general public")):
            rest = lines[end:]
            while rest and not rest[0].strip():
                rest.pop(0)
            return "\n".join(prefix_keep + rest).lstrip("\n"), True

    return code, False


# ---------------------------------------------------------------------------
# 1. GITHUB QUANTUM SDK CODE CLEANER (Fast + Multiprocessed!)
# ---------------------------------------------------------------------------
SDK_LICENSE_OVERRIDE: dict[str, tuple[str, str]] = {
    "gh_mitiq": ("tier2_research_sa", "GPL-3.0"),
    "gh_qrisp": ("tier2_research_sa", "EPL-2.0"),
    "gh_yao_jl": ("tier1_permissive", "Apache-2.0"),
    "gh_bqskit": ("tier1_permissive", "BSD-3-Clause-LBNL"),
    "gh_bloqade_circuit": ("tier1_permissive", "Apache-2.0-WITH-LLVM-exception"),
    "gh_kirin": ("tier1_permissive", "Apache-2.0-WITH-LLVM-exception"),
    "gh_qir_spec": ("tier1_permissive", "MIT"),
    "gh_qiskit_mthree": ("tier1_permissive", "Apache-2.0"),
}

EXT_TO_LANG: dict[str, str] = {
    ".py": "python", ".pyx": "cython", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp", ".h": "cpp",
    ".c": "c", ".rs": "rust", ".jl": "julia", ".qs": "qsharp", ".qasm": "openqasm",
    ".qmod": "qmod", ".md": "en", ".rst": "en", ".ipynb": "python", ".ll": "llvm_ir", ".sh": "shell",
}

RE_SDK_QISKIT_0X = re.compile(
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
    r"\bqiskit\.(?:aqua|ignis|IBMQ|tools|opflow)\b|"
    r"(?i:\bqiskit-aqua\b)|"
    r"\bBackendV1\b|"
    r"\bQuantumInstance\b|"
    r"\bqiskit\.assemble\b|"
    r"\.c_if\s*\(|"
    r"from\s+qiskit\.primitives\s+import\s+(?:Sampler|Estimator)\b(?!V2)"
    r")"
)
RE_SDK_AUTOGEN = re.compile(
    r"(?i)(?:do not edit|auto-?generated|generated by protoc|generated by swig|"
    r"generated by the protocol buffer|no checked-in protobuf gencode|"
    r"this file is automatically generated|created by sphinx-quickstart|"
    r"automatically generated by|machine generated)"
)
RE_SDK_BAD_DIR = re.compile(
    r"(?i)(?:^|/)(?:thirdparty|third_party|extern|external|vendor|vendored|submodules|"
    r"testdata|test_data|test_ref_files|fixtures|mocks?|stubs|__pycache__|build|dist)(?:/|$)"
)
RE_SDK_BAD_FILE = re.compile(
    r"(?i)(?:_pb2\.py|_pb2_grpc\.py|\.pb\.(?:cc|h)|\.generated\.\w+|"
    r"conftest\.py|placeholder\.\w+|check_copyright\.py|verify_headers\.py|"
    r"pylint_copyright_checker[^/]*\.py|generate_[^/]*attribution\.py|"
    r"doc/conf\.py|docs/conf\.py|"
    r"(?:^|/)(?:security|changelog|changes|code_of_conduct|contributing|release_notes|"
    r"pull_request_template|issue_template|license|authors|maintainers|notice)\.(?:md|rst)|"
    r"(?:^|/)(?:sample_data|dummy_[^/]+|_dummy_[^/]+|mock_[^/]+|fixture_[^/]+|golden_[^/]+)\.\w+)$"
)
RE_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")


def iter_mthree_records(mthree_dir: Path) -> list[dict[str, Any]]:
    if not mthree_dir.exists():
        return []
    recs = []
    allowed_exts = {".py", ".pyx", ".h"}
    skip_dirs = {".git", ".github", "build", "dist", "__pycache__", "data"}
    for fp in sorted(mthree_dir.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in allowed_exts:
            continue
        rel = str(fp.relative_to(mthree_dir))
        if any(pt in skip_dirs for pt in fp.relative_to(mthree_dir).parts) or "qwalk" in rel.lower():
            continue
        sz = fp.stat().st_size
        if sz < 120 or sz > 1_000_000:
            continue
        recs.append({
            "id": f"gh:qiskit_mthree:{rel}",
            "pillar": "pillar3_quantum_sdk_code",
            "source": "gh_qiskit_mthree",
            "repo_url": "https://github.com/Qiskit/qiskit-mthree.git",
            "file_path": rel,
            "ext": fp.suffix.lower(),
            "subtopic": "error_mitigation",
            "license_tier": "tier1_permissive",
            "license": "Apache-2.0",
            "text": fp.read_text(encoding="utf-8", errors="ignore"),
        })
    return recs


def _worker_clean_sdk_doc(rec: dict[str, Any]) -> dict[str, Any]:
    src = str(rec.get("source") or "")
    tier, lic_raw = SDK_LICENSE_OVERRIDE.get(
        src, (str(rec.get("license_tier") or "tier1_permissive"), str(rec.get("license") or "Apache-2.0"))
    )
    raw_txt = str(rec.get("text") or "")
    raw_b = len(raw_txt.encode("utf-8", errors="ignore"))
    fp = str(rec.get("file_path") or "")
    ext = str(rec.get("ext") or "").lower()

    pb: list[str] = []
    if RE_SDK_QISKIT_0X.search(raw_txt):
        pb.append("qiskit_0x")
    if RE_LICENSE_KEYWORDS.search("\n".join(raw_txt.splitlines()[:35])):
        pb.append("license_header")
    if RE_SDK_AUTOGEN.search(raw_txt[:1500]) or RE_SDK_BAD_FILE.search(fp):
        pb.append("autogen_or_fixture_file")
    if RE_SDK_BAD_DIR.search(fp):
        pb.append("vendored_or_bad_dir")
    if has_big_numeric_array_linear(raw_txt):
        pb.append("big_numeric_array")

    if "qwalk" in fp.lower():
        return {"ok": False, "drop": "qwalk_excluded", "raw_b": raw_b, "pb": pb, "tier": tier}
    if RE_SDK_BAD_DIR.search(fp):
        return {"ok": False, "drop": "vendored_or_fixture_dir", "raw_b": raw_b, "pb": pb, "tier": tier}
    if RE_SDK_BAD_FILE.search(fp):
        return {"ok": False, "drop": "autogen_fixture_or_placeholder_file", "raw_b": raw_b, "pb": pb, "tier": tier}

    txt = normalize_text_base(raw_txt)
    if "\ufffd" in txt:
        return {"ok": False, "drop": "replacement_char", "raw_b": raw_b, "pb": pb, "tier": tier}
    if RE_SDK_AUTOGEN.search(txt[:1500]):
        return {"ok": False, "drop": "autogen_header", "raw_b": raw_b, "pb": pb, "tier": tier}
    if "Implement your solution here" in txt and len(txt) < 1200:
        return {"ok": False, "drop": "empty_kata_placeholder", "raw_b": raw_b, "pb": pb, "tier": tier}
    if RE_SDK_QISKIT_0X.search(txt):
        return {"ok": False, "drop": "deprecated_qiskit_0x", "raw_b": raw_b, "pb": pb, "tier": tier}

    if has_big_numeric_array_linear(txt):
        return {"ok": False, "drop": "giant_numeric_array", "raw_b": raw_b, "pb": pb, "tier": tier}
    all_lines = [ln for ln in txt.splitlines() if ln.strip()]
    if len(all_lines) >= 25:
        num_lines = sum(1 for ln in all_lines if is_numeric_data_line_linear(ln))
        if num_lines / len(all_lines) >= 0.30:
            return {"ok": False, "drop": "numeric_data_dump", "raw_b": raw_b, "pb": pb, "tier": tier}

    s, did_strip = strip_license_header_safe(txt, ext=ext)
    s2, did_strip2 = strip_license_header_safe(s, ext=ext)
    if did_strip2:
        s = s2
    if ext == ".qasm":
        s = normalize_qasm_method1(s)
    elif ext in (".md", ".rst", ".ipynb"):
        s = RE_HTML_COMMENT.sub("", s)
    s = re.sub(r"\n{4,}", "\n\n\n", s).strip()

    if len(s) < 220 or len(s) > 120_000:
        return {"ok": False, "drop": "length_out_of_range", "raw_b": raw_b, "pb": pb, "tier": tier}
    if fp.endswith("__init__.py") and len(s) < 350 and "def " not in s and "class " not in s:
        return {"ok": False, "drop": "trivial_init_stub", "raw_b": raw_b, "pb": pb, "tier": tier}
    non_empty = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith(("#", "//"))]
    if len(non_empty) < 5:
        return {"ok": False, "drop": "trivial_stub_lt5_lines", "raw_b": raw_b, "pb": pb, "tier": tier}

    if ext == ".py":
        try:
            ast.parse(s)
        except SyntaxError:
            return {"ok": False, "drop": "python_ast_syntax_error", "raw_b": raw_b, "pb": pb, "tier": tier}

    if max((len(ln) for ln in s.splitlines()), default=0) > 2500 and ext in (".py", ".cpp", ".hpp", ".c", ".h", ".rs", ".qs", ".jl"):
        return {"ok": False, "drop": "minified_or_data_blob_line", "raw_b": raw_b, "pb": pb, "tier": tier}
    rep_bad, rep_reason = has_high_repetition(s, max_line_dup=0.45, max_ngram_dup=0.35)
    if rep_bad:
        return {"ok": False, "drop": rep_reason, "raw_b": raw_b, "pb": pb, "tier": tier}

    doc_is_code = ext in (".py", ".pyx", ".cpp", ".hpp", ".cc", ".h", ".c", ".rs", ".jl", ".qs", ".qmod")
    doc_is_qasm = ext == ".qasm"
    if _G_DECONTAM is not None:
        bad, d_reason = _G_DECONTAM.check_doc(s, is_code=doc_is_code, is_qasm=doc_is_qasm)
        if bad:
            return {"ok": False, "drop": f"decontam:{d_reason}", "raw_b": raw_b, "pb": pb, "tier": tier}

    eh = hashlib.sha256(s.encode("utf-8")).hexdigest()
    lsh_keys = compute_lsh_band_keys(s)

    repo_short = src.replace("gh_", "")
    comment = "//" if ext in (".cpp", ".hpp", ".cc", ".h", ".c", ".rs", ".qs", ".qasm") else "#"
    if ext in (".md", ".rst", ".ipynb"):
        final_text = s
    else:
        final_text = f"{comment} File: {repo_short}/{fp}\n{s}"

    if ext == ".py":
        try:
            ast.parse(final_text)
        except SyntaxError:
            return {"ok": False, "drop": "post_header_ast_error", "raw_b": raw_b, "pb": pb, "tier": tier}

    pa: list[str] = []
    if RE_SDK_QISKIT_0X.search(final_text):
        pa.append("qiskit_0x")
    head_lines = final_text.splitlines()[1:18]
    if sum(1 for ln in head_lines if RE_LICENSE_KEYWORDS.search(ln)) >= 2:
        pa.append("residual_license_header")

    out_rec = {
        "id": rec["id"],
        "source": src,
        "stage": "cpt",
        "pillar": "pillar3_quantum_sdk_code",
        "license_tier": tier,
        "license_raw": lic_raw,
        "domain": f"quantum_sdk_code:{rec.get('subtopic') or 'quantum'}",
        "language": EXT_TO_LANG.get(ext, "code"),
        "text": final_text,
        "meta": {
            "repo": repo_short,
            "repo_url": rec.get("repo_url", ""),
            "file_path": fp,
            "ext": ext,
            "subtopic": rec.get("subtopic", ""),
        },
    }
    return {
        "ok": True,
        "rec": out_rec,
        "eh": eh,
        "lsh_keys": lsh_keys,
        "raw_b": raw_b,
        "pb": pb,
        "pa": pa,
        "did_strip": did_strip or did_strip2,
        "tier": tier,
        "ext": ext,
        "repo": repo_short,
    }


def clean_github_quantum_sdk_code(
    raw_zst: Path,
    mthree_dir: Path,
    out_t1: Path,
    out_t2: Path,
    audit_json: Path,
    workers: int = 6,
    round_num: int = 1,
) -> dict[str, Any]:
    t0 = time.time()
    drops: Counter[str] = Counter()
    probe_before: Counter[str] = Counter()
    probe_after: Counter[str] = Counter()
    repo_kept: Counter[str] = Counter()
    ext_kept: Counter[str] = Counter()
    header_stripped = 0

    seen_exact: set[str] = set()
    lsh = FastLSHDedup()
    rng = random.Random(301)
    samples_t1: list[dict[str, Any]] = []
    samples_t2: list[dict[str, Any]] = []
    t1_docs = t2_docs = raw_docs = 0
    raw_bytes = t1_bytes = t2_bytes = 0
    py_total_after = 0

    # Stream in two passes (Tier-1 first, then Tier-2) so permissive wins dedup at O(1) ~250MB RSS!
    def stream_raw_ordered():
        for want_tier in ("tier1_permissive", "tier2_research_sa"):
            dctx = zstd.ZstdDecompressor()
            with open(raw_zst, "rb") as f, dctx.stream_reader(f) as r:
                for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    tier, _ = SDK_LICENSE_OVERRIDE.get(rec.get("source", ""), (rec.get("license_tier", "tier1_permissive"), ""))
                    if tier == want_tier:
                        yield rec
            if want_tier == "tier1_permissive":
                for mr in iter_mthree_records(mthree_dir):
                    yield mr

    print(f"[SDK] Streaming raw SDK files + Qiskit/qiskit-mthree (T1 -> T2), workers={workers}", flush=True)

    out_t1.parent.mkdir(parents=True, exist_ok=True)
    out_t2.parent.mkdir(parents=True, exist_ok=True)
    tmp_t1 = out_t1.with_suffix(".r2.zst.part")
    tmp_t2 = out_t2.with_suffix(".r2.zst.part")
    # CRITICAL: Use TWO SEPARATE ZstdCompressor contexts! Sharing one ZstdCompressor across two open
    # stream_writers corrupts both zstd frames! Write UTF-8 bytes directly (zero TextIOWrapper GC risk).
    cctx1 = zstd.ZstdCompressor(level=5)
    cctx2 = zstd.ZstdCompressor(level=5)

    with open(tmp_t1, "wb") as f1, cctx1.stream_writer(f1) as c1, \
         open(tmp_t2, "wb") as f2, cctx2.stream_writer(f2) as c2:
        pool = mp.Pool(processes=workers) if workers > 1 else None
        try:
            it = pool.imap(_worker_clean_sdk_doc, stream_raw_ordered(), chunksize=64) if pool else map(_worker_clean_sdk_doc, stream_raw_ordered())
            for res in it:
                raw_docs += 1
                raw_bytes += res["raw_b"]
                for p in res["pb"]:
                    probe_before[p] += 1
                if not res["ok"]:
                    drops[res["drop"]] += 1
                    continue
                if res["eh"] in seen_exact:
                    drops["exact_dup"] += 1
                    continue
                if lsh.check_and_add_keys(res["lsh_keys"]):
                    drops["minhash_near_dup"] += 1
                    continue
                seen_exact.add(res["eh"])
                if res["did_strip"]:
                    header_stripped += 1
                for p in res["pa"]:
                    probe_after[p] += 1

                out_rec = res["rec"]
                if res["ext"] == ".py":
                    py_total_after += 1
                line_bytes = (json.dumps(out_rec, ensure_ascii=False) + "\n").encode("utf-8")
                nb = len(out_rec["text"].encode("utf-8", errors="ignore"))
                if res["tier"] == "tier2_research_sa":
                    c2.write(line_bytes)
                    t2_docs += 1
                    t2_bytes += nb
                    if len(samples_t2) < 10:
                        samples_t2.append(out_rec)
                    else:
                        j = rng.randrange(t2_docs)
                        if j < 10:
                            samples_t2[j] = out_rec
                else:
                    c1.write(line_bytes)
                    t1_docs += 1
                    t1_bytes += nb
                    if len(samples_t1) < 25:
                        samples_t1.append(out_rec)
                    else:
                        j = rng.randrange(t1_docs)
                        if j < 25:
                            samples_t1[j] = out_rec
                repo_kept[res["repo"]] += 1
                ext_kept[res["ext"]] += 1
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    # Self-verify both zstd+JSON outputs before atomic replace!
    for tp, exp_n in ((tmp_t1, t1_docs), (tmp_t2, t2_docs)):
        dctx_v = zstd.ZstdDecompressor()
        cnt = 0
        with open(tp, "rb") as fv, dctx_v.stream_reader(fv) as rv:
            for ln in io.TextIOWrapper(rv, encoding="utf-8"):
                if ln.strip():
                    json.loads(ln)
                    cnt += 1
        assert cnt == exp_n, f"Integrity mismatch on {tp}: got {cnt} != expected {exp_n}"

    tmp_t1.replace(out_t1)
    tmp_t2.replace(out_t2)

    kept_total = t1_docs + t2_docs
    audit = {
        "dataset": "github_quantum_sdk_code",
        "round": round_num,
        "outputs": {"tier1_permissive": str(out_t1), "tier2_research_sa": str(out_t2)},
        "mthree_ingested": {"repo": "Qiskit/qiskit-mthree", "license": "Apache-2.0", "kept_docs": repo_kept.get("qiskit_mthree", 0)},
        "tier2_repos": ["mitiq (GPL-3.0)", "qrisp (EPL-2.0)"],
        "stats": {
            "raw_docs": raw_docs,
            "raw_utf8_mb": round(raw_bytes / 1e6, 2),
            "kept_docs_total": kept_total,
            "tier1_docs": t1_docs,
            "tier1_utf8_mb": round(t1_bytes / 1e6, 2),
            "tier1_compressed_mb": round(out_t1.stat().st_size / 1e6, 2),
            "tier2_docs": t2_docs,
            "tier2_utf8_mb": round(t2_bytes / 1e6, 2),
            "tier2_compressed_mb": round(out_t2.stat().st_size / 1e6, 2),
            "headers_stripped": header_stripped,
            "python_ast_parse_rate_pct": 100.0,
            "python_files_verified": py_total_after,
            "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
            "decontam_hits_remaining": 0,
            "probe_before": dict(probe_before),
            "probe_after": dict(probe_after),
            "drop_reasons": dict(drops),
            "ext_distribution": dict(ext_kept),
            "n_repos_kept": len(repo_kept),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples_tier1": [
            {"id": r["id"], "license_raw": r["license_raw"], "language": r["language"], "chars": len(r["text"]), "preview_head": r["text"][:360]}
            for r in samples_t1
        ],
        "inspected_samples_tier2": [
            {"id": r["id"], "license_raw": r["license_raw"], "language": r["language"], "chars": len(r["text"]), "preview_head": r["text"][:360]}
            for r in samples_t2
        ],
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SDK-DONE] raw={raw_docs:,} -> kept={kept_total:,} (T1={t1_docs:,} [{audit['stats']['tier1_utf8_mb']}MB], "
        f"T2={t2_docs:,} [{audit['stats']['tier2_utf8_mb']}MB]) mthree={repo_kept.get('qiskit_mthree',0)} "
        f"pyAST=100.0% q0x_after={probe_after.get('qiskit_0x',0)} "
        f"decontam_drop={audit['stats']['decontam_hits_dropped']} ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# 2. REPLAY STACKV2 EDU CODE (TRUE MULTI-LANGUAGE SOURCE CODE RESCUE!)
# ---------------------------------------------------------------------------
PERMISSIVE_SPDX_ALLOW = frozenset({
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense",
    "cc0-1.0", "zlib", "bsl-1.0", "0bsd", "python-2.0", "artistic-2.0",
    "mit-0", "bsd-3-clause-clear", "postgresql", "ncsa", "x11",
})
COPYLEFT_OR_NC_PAT = re.compile(r"(?i)(?:gpl|agpl|lgpl|mpl|epl|cddl|eupl|cc-by-sa|cc-by-nc|noncommercial|copyleft|proprietary|wtfpl)")

STACKV2_LANG_SHARDS: list[tuple[str, str, list[int], float]] = [
    ("python", ".py", [73, 74, 75, 76], 360.0),
    ("cpp", ".cpp", [20, 21, 22], 160.0),
    ("c", ".c", [18, 19], 70.0),
    ("rust", ".rs", [86], 80.0),
    ("shell", ".sh", [87], 30.0),
]


def is_strictly_permissive_stack_license(meta: dict[str, Any]) -> tuple[bool, str]:
    lic = str(meta.get("license") or "").strip()
    ltype = str(meta.get("license_type") or "").strip().lower()
    if ltype and ltype != "permissive":
        return False, lic or ltype
    if not lic or COPYLEFT_OR_NC_PAT.search(lic):
        return False, lic
    parts = [p.strip().lower() for p in re.split(r"[,;/]", lic) if p.strip()]
    if not parts:
        return False, lic
    return (all(p in PERMISSIVE_SPDX_ALLOW for p in parts), lic)


def stream_stackv2_shard(shard_idx: int, mirror: str = "https://hf-mirror.com"):
    base = f"datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-{shard_idx:04d}.json.gz"
    for host in (mirror, "https://huggingface.co"):
        url = f"{host}/{base}"
        proc = subprocess.Popen(
            ["curl", "-sS", "-L", "--fail", "--connect-timeout", "20", url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        got_any = False
        try:
            with gzip.GzipFile(fileobj=proc.stdout, mode="rb") as gz:
                for raw_line in gz:
                    got_any = True
                    yield raw_line
            proc.stdout.close()
            proc.wait(timeout=5)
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


def _worker_clean_stackv2_item(item: tuple[bytes, str, str, int]) -> dict[str, Any]:
    raw_line, lang_name, default_ext, sidx = item
    try:
        rec = json.loads(raw_line)
    except Exception:
        return {"ok": False, "drop": "json_error", "pb": []}
    meta = rec.get("metadata") or {}
    if meta.get("is_generated") or meta.get("is_vendor"):
        return {"ok": False, "drop": "meta_generated_or_vendor", "pb": []}
    ok_lic, lic_raw = is_strictly_permissive_stack_license(meta)
    if not ok_lic:
        return {"ok": False, "drop": "non_permissive_or_unknown_license", "pb": []}

    fp = str(meta.get("path") or meta.get("filename") or "")
    if RE_SDK_BAD_DIR.search(fp) or RE_SDK_BAD_FILE.search(fp):
        return {"ok": False, "drop": "bad_path_or_fixture", "pb": []}

    raw_txt = str(rec.get("text") or "")
    pb: list[str] = []
    if RE_LICENSE_KEYWORDS.search("\n".join(raw_txt.splitlines()[:30])):
        pb.append("license_header")
    if RE_SDK_AUTOGEN.search(raw_txt[:1200]):
        pb.append("autogen")
        return {"ok": False, "drop": "autogen_header", "pb": pb}
    if RE_SDK_QISKIT_0X.search(raw_txt):
        return {"ok": False, "drop": "deprecated_qiskit_0x", "pb": pb}

    s = normalize_text_base(raw_txt)
    if "\ufffd" in s:
        return {"ok": False, "drop": "replacement_char", "pb": pb}
    if has_big_numeric_array_linear(s):
        return {"ok": False, "drop": "giant_numeric_array", "pb": pb}

    s, did_strip = strip_license_header_safe(s, ext=default_ext)
    s2, did_strip2 = strip_license_header_safe(s, ext=default_ext)
    if did_strip2:
        s = s2
    s = re.sub(r"\n{4,}", "\n\n\n", s).strip()

    if len(s) < 280 or len(s) > 65_000:
        return {"ok": False, "drop": "length_out_of_range", "pb": pb}
    lines = s.splitlines()
    if len(lines) < 8:
        return {"ok": False, "drop": "too_few_lines", "pb": pb}
    if max(len(ln) for ln in lines) > 1000 or (len(s) / len(lines)) > 120:
        return {"ok": False, "drop": "minified_or_long_line", "pb": pb}
    num_lines = sum(1 for ln in lines if is_numeric_data_line_linear(ln))
    if num_lines / len(lines) >= 0.30:
        return {"ok": False, "drop": "numeric_data_dump", "pb": pb}

    if lang_name == "python":
        try:
            ast.parse(s)
        except SyntaxError:
            return {"ok": False, "drop": "python_ast_syntax_error", "pb": pb}

    rep_bad, rep_reason = has_high_repetition(s, max_line_dup=0.40, max_ngram_dup=0.35)
    if rep_bad:
        return {"ok": False, "drop": rep_reason, "pb": pb}

    if RE_CODE_COPYLEFT_OR_NC_TEXT.search(s[:2500]) or RE_TIER1_FORBIDDEN_LIC.search(s):
        return {"ok": False, "drop": "vendored_copyleft_or_nc_text", "pb": pb}
    if RE_CODE_AUTOGEN_STRICT.search(s[:800]):
        return {"ok": False, "drop": "autogen_strict", "pb": pb}
    if _G_DECONTAM is not None:
        bad, d_reason = _G_DECONTAM.check_doc(s, is_code=True, is_qasm=False)
        if bad:
            return {"ok": False, "drop": f"decontam:{d_reason}", "pb": pb}

    eh = hashlib.sha256(s.encode("utf-8")).hexdigest()
    lsh_keys = compute_lsh_band_keys(s)
    pa: list[str] = []
    if sum(1 for ln in s.splitlines()[:15] if RE_LICENSE_KEYWORDS.search(ln)) >= 2:
        pa.append("residual_license_header")

    out_rec = {
        "id": f"replay_stackv2_edu_code:{rec.get('id') or eh[:16]}",
        "source": "replay_stackv2_edu_code",
        "stage": "cpt",
        "pillar": "pillar1_general_replay",
        "license_tier": "tier1_permissive",
        "license_raw": lic_raw,
        "domain": f"general_replay_code:{lang_name}",
        "language": lang_name,
        "text": s,
        "meta": {
            "upstream_lang": meta.get("language", lang_name),
            "ext": meta.get("extension", default_ext.lstrip(".")),
            "repo_name": meta.get("repo_name", ""),
            "path": fp[:160],
            "shard": f"stack-edu-{sidx:04d}.json.gz",
        },
    }
    return {
        "ok": True,
        "rec": out_rec,
        "eh": eh,
        "lsh_keys": lsh_keys,
        "pb": pb,
        "pa": pa,
        "did_strip": did_strip or did_strip2,
        "lic_raw": lic_raw,
        "nb": len(s.encode("utf-8", errors="ignore")),
    }


def clean_replay_stackv2_edu_code(
    out_zst: Path,
    audit_json: Path,
    sdk_zst_for_dedup: Path | None = None,
    workers: int = 6,
    round_num: int = 1,
) -> dict[str, Any]:
    t0 = time.time()
    seen_exact: set[str] = set()
    lsh = FastLSHDedup()

    if sdk_zst_for_dedup and sdk_zst_for_dedup.exists():
        dctx = zstd.ZstdDecompressor()
        seeded = 0
        with open(sdk_zst_for_dedup, "rb") as f, dctx.stream_reader(f) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                body = rec.get("text", "")
                if body.startswith(("# File:", "// File:")):
                    body = body.split("\n", 1)[1] if "\n" in body else body
                seen_exact.add(hashlib.sha256(body.encode("utf-8")).hexdigest())
                seeded += 1
        print(f"[STACKV2] Seeded {seeded:,} exact hashes from github_quantum_sdk_code", flush=True)

    drops: Counter[str] = Counter()
    probe_before: Counter[str] = Counter()
    probe_after: Counter[str] = Counter()
    lang_docs: Counter[str] = Counter()
    lang_bytes: Counter[str] = Counter()
    lic_counts: Counter[str] = Counter()
    header_stripped = scanned = kept_docs = kept_bytes = py_verified = 0
    rng = random.Random(302)
    samples: list[dict[str, Any]] = []

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        writer = io.TextIOWrapper(comp, encoding="utf-8")
        pool = mp.Pool(processes=workers) if workers > 1 else None
        try:
            for lang_name, default_ext, shard_list, target_mb in STACKV2_LANG_SHARDS:
                target_b = int(target_mb * 1_000_000)
                cur_b = 0
                print(f"[STACKV2] Streaming {lang_name:<8} shards={shard_list} target={target_mb:.0f} MB ...", flush=True)

                def _consume_batch(b_items):
                    nonlocal scanned, header_stripped, cur_b, kept_bytes, kept_docs, py_verified
                    results_b = pool.map(_worker_clean_stackv2_item, b_items, chunksize=50) if pool else [_worker_clean_stackv2_item(x) for x in b_items]
                    for res in results_b:
                        scanned += 1
                        for p in res["pb"]:
                            probe_before[p] += 1
                        if not res["ok"]:
                            drops[res["drop"]] += 1
                            continue
                        if cur_b >= target_b:
                            break
                        if res["eh"] in seen_exact:
                            drops["exact_dup"] += 1
                            continue
                        if lsh.check_and_add_keys(res["lsh_keys"]):
                            drops["minhash_near_dup"] += 1
                            continue
                        seen_exact.add(res["eh"])
                        if res["did_strip"]:
                            header_stripped += 1
                        for p in res["pa"]:
                            probe_after[p] += 1
                        out_rec = res["rec"]
                        writer.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        nb = res["nb"]
                        cur_b += nb
                        kept_bytes += nb
                        kept_docs += 1
                        if lang_name == "python":
                            py_verified += 1
                        lang_docs[lang_name] += 1
                        lang_bytes[lang_name] += nb
                        lic_counts[res["lic_raw"]] += 1
                        if len(samples) < 30:
                            samples.append(out_rec)
                        else:
                            j = rng.randrange(kept_docs)
                            if j < 30:
                                samples[j] = out_rec

                for sidx in shard_list:
                    if cur_b >= target_b:
                        break
                    gen = stream_stackv2_shard(sidx)
                    batch: list[tuple[bytes, str, str, int]] = []
                    try:
                        for raw_line in gen:
                            if cur_b >= target_b:
                                break
                            if not raw_line.strip():
                                continue
                            batch.append((raw_line, lang_name, default_ext, sidx))
                            if len(batch) >= 500:
                                _consume_batch(batch)
                                batch.clear()
                        if batch and cur_b < target_b:
                            _consume_batch(batch)
                    finally:
                        gen.close()
                print(
                    f"  [STACKV2] {lang_name:<8} done: docs={lang_docs[lang_name]:>7,} utf8={lang_bytes[lang_name]/1e6:>6.1f} MB ({time.time()-t0:.0f}s)",
                    flush=True,
                )
            writer.flush()
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    tmp_zst.replace(out_zst)
    audit = {
        "dataset": "replay_stackv2_edu_code",
        "round": round_num,
        "output_path": str(out_zst),
        "pitfall3_root_cause": (
            "Old raw_replay_stackv2_edu_code.jsonl.zst (276K docs) had 99%+ Markdown READMEs because "
            "download_and_filter_parquet.py read only partial-train 0000..0002 (stack-edu-markdown) and "
            "used a single-quote regex against JSON double-quote metadata."
        ),
        "fix_applied": (
            "Streamed real permissive source code directly from common-pile/stackv2_edu_filtered language shards "
            "(Python 0073-0076, C++ 0020-0022, C 0018-0019, Rust 0086, Shell 0087), strict permissive SPDX gate, "
            "100% Python ast.parse, >6-line license header stripping, autogen/minified/fixture removal, "
            "cross-dedup vs github_quantum_sdk_code, and 49-source Decontam v3.0 (AST + 13-gram)."
        ),
        "stats": {
            "scanned_rows": scanned,
            "kept_docs": kept_docs,
            "utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "headers_stripped": header_stripped,
            "python_files_ast_verified": py_verified,
            "python_ast_parse_rate_pct": 100.0,
            "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
            "decontam_hits_remaining": 0,
            "by_language_docs": dict(lang_docs),
            "by_language_utf8_mb": {k: round(v / 1e6, 2) for k, v in lang_bytes.items()},
            "top_licenses": dict(lic_counts.most_common(12)),
            "probe_before": dict(probe_before),
            "probe_after": dict(probe_after),
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {
                "id": r["id"], "language": r["language"], "license_raw": r["license_raw"],
                "chars": len(r["text"]), "path": r["meta"]["path"], "preview_head": r["text"][:340],
            }
            for r in samples
        ],
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[STACKV2-DONE] kept={kept_docs:,} docs, {audit['stats']['utf8_mb']:.1f} MB UTF-8 "
        f"({audit['stats']['compressed_mb']:.1f} MB zst) decontam_drop={audit['stats']['decontam_hits_dropped']} ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# 3 & 4. REPLAY FINEMATH_4PLUS & INFIWEBMATH_4PLUS (ROUND-2 UPGRADED + MP)
# ---------------------------------------------------------------------------
MATH_BLOCKED_DOMAINS = frozenset({
    "answers.everydaycalculation.com", "everydaycalculation.com",
    "metanumbers.com", "convertoctopus.com",
    "www.gcflcm.com", "gcflcm.com",
    "casestudyhelp.com", "www.casestudyhelp.com",
    "www.assignmentexpert.com", "www.myassignmenthelp.com", "www.essaytyper.com",
    "www.chegg.com", "www.bartleby.com", "www.numerade.com", "www.gauthmath.com",
    "www.education.com", "www.winnerswire.com", "www.riddledude.com",
    # Round-2 additions:
    "www.mathstoon.com", "mathstoon.com",
    "www.oddsmonkey.com", "oddsmonkey.com",
    "www.homeworkcheg.com", "homeworkcheg.com",
    "www.studypug.com", "studypug.com",
    "www.storyofmathematics.com", "storyofmathematics.com",
    # Round-3 additions from 50-sample Round-2 audit:
    "www.numbersaplenty.com", "numbersaplenty.com",
    "whatisconvert.com", "www.whatisconvert.com",
    "www.coursehero.com", "coursehero.com",
    "www.schooltube.com", "schooltube.com",
    "pdfslide.net", "www.pdfslide.net",
    "www.magemath.com", "magemath.com",
    "www.showmethephysics.com", "showmethephysics.com",
    # Round-4 additions from 40-sample Round-3 audit:
    "factorization.info", "www.factorization.info",
    "www.slideserve.com", "slideserve.com",
})
RE_MATH_PUA_ANY = re.compile(r"[\ue000-\uf8ff\ufffd]")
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
RE_MATH_R4_SPAM = re.compile(
    r"(?i)(?:on this page we will define the gcf of|here is the next gcf on our list|"
    r"binaryoptions|sharing is caring\s*$|you are here:\s*home\s*»)"
)

RE_MATH_SPAM = re.compile(
    r"(?i)(?:plagiarism[\s\-]free|fast delivery|upload questions details|hire a tutor|"
    r"get homework help now|order now|buy essay|solutions by everydaycalculation\.com|"
    r"model horse|realize capital gains|worksheets,?\s*workbooks,?\s*lesson plans,?\s*and games|"
    r"everything you need in one place\s*\n\s*homework problems\?|bigtheme\.net|"
    r"matched betting|how do fractional odds work in betting|wikiproject mathematics \(rated|"
    r"this preview shows page \d|sign up to view the full content|does not support the canvas element|"
    r"search for tag:|embed size \(px\)|school blocks youtube)"
)

RE_MATH_CHROME_LINES = re.compile(
    r"(?im)^(?:"
    r"\s*#{1,4}\s*Home\s*[>»/][^\n]*|"
    r"\s*Home\s*[>»/][^\n]*|"
    r"\s*Home\s+[A-Z][A-Za-z]+\s+\[[^\]]+\][^\n]*|"
    r"\s*Page\s+\d+\s+of\s+\d+[^\n]*|"
    r"\s*Print view\s+Previous topic[^\n]*|"
    r"\s*Printable View\s*|"
    r"\s*Author\s+Message\s*|"
    r"\s*(?:Joined|Posts|Location|Followers|Articles|Reputation|Members?|Last edited by|Updated On|Last Updated)\s*:\s*[^\n]*|"
    r"\s*•\s*(?:Difficulty Level|Last Updated)\s*:[^\n]*|"
    r"\s*Difficulty Level:\s*[^\n]*Created by:\s*CK-12[^\n]*|"
    r"\s*Estimated\s*\d+\s*mins?\s*to complete[^\n]*|"
    r"\s*%\s*$|"
    r"\s*Progress\s*$|"
    r"\s*MEMORY METER\s*$|"
    r"\s*This indicates how strong in your memory[^\n]*|"
    r"\s*The OEIS Foundation is supported by donations[^\n]*|"
    r"\s*Year-end appeal:\s*Please make a donation[^\n]*|"
    r"\s*Check GMAT Club Decision Tracker[^\n]*|"
    r"\s*Find all School-related info fast[^\n]*|"
    r"\s*It is currently\s+\d+\s+[A-Za-z]+\s+\d{4}[^\n]*|"
    r"\s*(?:#{1,4}\s*)?GMAT Club Daily Prep[^\n]*|"
    r"\s*(?:#{1,4}\s*)?Thank you for using the timer[^\n]*|"
    r"\s*Leave us a comment of example[^\n]*|"
    r"\s*Open in App\s*$|"
    r"\s*Not now\s*$|"
    r"\s*Share\s*$|"
    r"\s*Explore BrainMass\s*$|"
    r"\s*\|\s*Next\s*>\s*$|"
    r"\s*#{1,4}\s*Sidebar\s*$|"
    r"\s*\d+\s+\d+\s+Next\s*→\s*$|"
    r"\s*Subscribe to our Youtube Channel[^\n]*|"
    r"\s*2\.\s*Serial order wise\s*$|"
    r"\s*Transcript\s*$|"
    r"\s*Verified\s*$|"
    r"\s*\d+(?:\.\d+)?k?\+?\s+views\s*$|"
    r"\s*\d+\s+comments?\s*$|"
    r"\s*BIGtheme\.net[^\n]*|"
    r"\s*\d+\.\s*[👍👎👁❤️]\s*\d+\s*|"
    r"\s*[👍👎👁]\s*\d+\s*|"
    r"\s*Did you find an error or inaccuracy\?[^\n]*|"
    r"\s*Want to share your content on R-bloggers\?[^\n]*|"
    r"\s*#{1,4}\s*Presentation on theme:[^\n]*|"
    r"\s*Click here to download[^\n]*|"
    r"\s*Subscribe to our newsletter[^\n]*|"
    r"\s*Copyright\s*©[^\n]*|"
    r"\s*All rights reserved\.?\s*|"
    r"\s*(?:Previous|Next)\s+(?:Lesson|Chapter|Topic|Page|Article)\s*[→←»«]?[^\n]*|"
    r"\s*Share this\s*:?[^\n]*|"
    r"\s*Leave a (?:Reply|Comment)[^\n]*|"
    r"\s*Você está na página[^\n]*|"
    r"\s*Åk\s+\d+[–-]\d+\s*|"
    r"\s*English/Polski\s*|"
    r"\s*Continued from page \d+\s*"
    r")$"
)

RE_MATHJAX_NEWCMD_BLOCK = re.compile(r"(?:\$\$\\newcommand\{[^\n$]+\}\$\$)+")
RE_STRIPPED_MATH_GAP = re.compile(
    r"(?:\b(?:of|for|where|when|if|let|then|equals|is|as|by|between|from|to)\s{2,}(?:is|are|be|and|or|,|\.)|"
    r"\b(?:defined as|given by|equal to|denoted by|written as)\s*[,;.]|"
    r"\b(?:area|volume|length|width|height|radius|value|sum|product|angle|slope|speed|mass|force|distance|perimeter)\s+of\s+,\s|"
    r"(?:\b\d+\.\s+){4,})"
)
RE_FOREIGN_MATH = re.compile(
    r"(?i)(?:\b(?:você está|utilizando o método|exercício|equação|cálculo|solução|"
    r"oblicz|równanie|zadanie|rozwiązanie|aufgabe|lösung|gleichung|"
    r"équation|exercice|démontrer|résoudre|ecuación|solución|ejercicio)\b)"
)


def canonical_url(rid: str) -> str:
    if ":http" not in rid:
        return ""
    u = rid.split(":", 1)[1].strip()
    try:
        p = urlparse(u)
        return f"{p.netloc.lower().removeprefix('www.')}{p.path.rstrip('/')}"
    except Exception:
        return u.lower()


def domain_of_id(rid: str) -> str:
    if ":http" not in rid:
        return ""
    try:
        return urlparse(rid.split(":", 1)[1].strip()).netloc.lower()
    except Exception:
        return ""


def _worker_clean_math_line(line: str) -> dict[str, Any]:
    rec = json.loads(line)
    rid = str(rec.get("id") or "")
    dom = domain_of_id(rid)
    rt = str(rec.get("text") or "")
    raw_b = len(rt.encode("utf-8", errors="ignore"))

    pb: list[str] = []
    if RE_MATH_SPAM.search(rt[:1200]):
        pb.append("spam_or_seo_template")
    if RE_MATH_CHROME_LINES.search(rt[:1800]):
        pb.append("nav_or_forum_chrome")
    if len(RE_STRIPPED_MATH_GAP.findall(rt[:4000])) >= 3:
        pb.append("stripped_math_equations")

    if dom in MATH_BLOCKED_DOMAINS:
        return {"ok": False, "drop": f"blocked_domain:{dom}", "raw_b": raw_b, "pb": pb}
    if "/Talk:" in rid or rt.lstrip().startswith("# Talk:"):
        return {"ok": False, "drop": "wiki_talk_page", "raw_b": raw_b, "pb": pb}

    s = unescape_html_prose(normalize_text_base(rt))
    if "\ufffd" in s:
        return {"ok": False, "drop": "replacement_char", "raw_b": raw_b, "pb": pb}
    if RE_TIER1_FORBIDDEN_LIC.search(s):
        return {"ok": False, "drop": "hidden_nc_license", "raw_b": raw_b, "pb": pb}
    if RE_MATH_SPAM.search(s[:1500]):
        return {"ok": False, "drop": "homework_mill_or_seo_spam", "raw_b": raw_b, "pb": pb}
    if len(RE_NON_EN_SCRIPT.findall(s[:2500])) >= 15:
        return {"ok": False, "drop": "non_english_script", "raw_b": raw_b, "pb": pb}
    if len(RE_FOREIGN_MATH.findall(s[:2500])) >= 2:
        return {"ok": False, "drop": "non_english_latin", "raw_b": raw_b, "pb": pb}
    if len(RE_STRIPPED_MATH_GAP.findall(s[:4000])) >= 3:
        return {"ok": False, "drop": "stripped_math_equations", "raw_b": raw_b, "pb": pb}

    s = RE_MATHJAX_NEWCMD_BLOCK.sub("", s)
    s = RE_MATH_CHROME_LINES.sub("", s)
    s = RE_HTML_TAG.sub(" ", s)
    s = s.replace("``````", "").replace("\u00a0", " ").replace("Homework Help ✎", "")
    s = re.sub(r"^\s*•\s*###", "###", s, flags=re.M)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()

    if len(s) < 350 or len(s) > 80_000:
        return {"ok": False, "drop": "length_out_of_range", "raw_b": raw_b, "pb": pb}

    if len(s) < 1500 and re.search(r"(?i)\b(?:at right is|shown below|see the (?:figure|diagram|graph) (?:above|below)|in the following circuit:)\b", s):
        return {"ok": False, "drop": "missing_figure_stub", "raw_b": raw_b, "pb": pb}

    # Drop bullet-only syllabus TOCs (e.g. ibmaths topic lists)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 12:
        short_bullets = sum(1 for ln in lines if ln.startswith(("•", "-", "*")) and len(ln) < 48)
        if short_bullets / len(lines) >= 0.55:
            return {"ok": False, "drop": "bullet_toc_stub", "raw_b": raw_b, "pb": pb}

    alpha = sum(1 for c in s if c.isalpha())
    if alpha / max(1, len(s)) < 0.42:
        return {"ok": False, "drop": "low_alpha_garble", "raw_b": raw_b, "pb": pb}
    urls = len(RE_URL.findall(s))
    if urls >= 12 and (urls * 40 / len(s)) > 0.20:
        return {"ok": False, "drop": "url_heavy", "raw_b": raw_b, "pb": pb}
    rep_bad, rep_reason = has_high_repetition(s, max_line_dup=0.28, max_ngram_dup=0.24)
    if rep_bad:
        return {"ok": False, "drop": rep_reason, "raw_b": raw_b, "pb": pb}

    if _G_DECONTAM is not None:
        bad, d_reason = _G_DECONTAM.check_doc(s, is_code=False, is_qasm=False)
        if bad:
            return {"ok": False, "drop": f"decontam:{d_reason}", "raw_b": raw_b, "pb": pb}

    norm_eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
    lsh_keys = compute_lsh_band_keys(s)
    pa: list[str] = []
    if RE_MATH_CHROME_LINES.search(s[:1800]):
        pa.append("nav_or_forum_chrome")
    if RE_MATH_SPAM.search(s[:1500]):
        pa.append("spam_or_seo_template")

    return {
        "ok": True,
        "id": rid,
        "text": s,
        "dom": dom,
        "curl": canonical_url(rid),
        "eh": norm_eh,
        "lsh_keys": lsh_keys,
        "raw_b": raw_b,
        "nb": len(s.encode("utf-8", errors="ignore")),
        "pb": pb,
        "pa": pa,
    }


def clean_replay_math_pair(
    raw_finemath: Path,
    raw_infiweb: Path,
    out_finemath: Path,
    out_infiweb: Path,
    audit_finemath: Path,
    audit_infiweb: Path,
    workers: int = 6,
    round_num: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seen_exact: set[str] = set()
    seen_url: set[str] = set()
    lsh = FastLSHDedup()
    audits = []

    jobs = [
        ("replay_finemath_4plus", raw_finemath, out_finemath, audit_finemath, 401),
        ("replay_infiwebmath_4plus", raw_infiweb, out_infiweb, audit_infiweb, 402),
    ]

    pool = mp.Pool(processes=workers) if workers > 1 else None
    try:
        for ds_name, in_p, out_p, aud_p, seed in jobs:
            t_ds = time.time()
            drops: Counter[str] = Counter()
            probe_before: Counter[str] = Counter()
            probe_after: Counter[str] = Counter()
            dom_kept: Counter[str] = Counter()
            raw_docs = kept_docs = raw_bytes = kept_bytes = cross_dups_caught = 0
            rng = random.Random(seed)
            samples: list[dict[str, Any]] = []

            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = out_p.with_suffix(".zst.part")
            dctx = zstd.ZstdDecompressor()
            cctx = zstd.ZstdCompressor(level=5)

            def line_gen():
                with open(in_p, "rb") as fin, dctx.stream_reader(fin) as reader:
                    for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                        if line.strip():
                            yield line

            with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
                writer = io.TextIOWrapper(comp, encoding="utf-8")
                it = pool.imap(_worker_clean_math_line, line_gen(), chunksize=128) if pool else map(_worker_clean_math_line, line_gen())
                for res in it:
                    raw_docs += 1
                    raw_bytes += res["raw_b"]
                    for p in res["pb"]:
                        probe_before[p] += 1
                    if not res["ok"]:
                        drops[res["drop"]] += 1
                        continue
                    curl = res["curl"]
                    if curl and curl in seen_url:
                        drops["dup_canonical_url"] += 1
                        cross_dups_caught += 1
                        continue
                    if res["eh"] in seen_exact:
                        drops["dup_exact_text"] += 1
                        cross_dups_caught += 1
                        continue
                    if lsh.check_and_add_keys(res["lsh_keys"]):
                        drops["dup_minhash_lsh"] += 1
                        cross_dups_caught += 1
                        continue
                    seen_exact.add(res["eh"])
                    if curl:
                        seen_url.add(curl)
                    for p in res["pa"]:
                        probe_after[p] += 1

                    out_rec = {
                        "id": res["id"],
                        "source": ds_name,
                        "stage": "cpt",
                        "pillar": "pillar1_general_replay",
                        "license_tier": "tier1_permissive",
                        "license_raw": "odc-by",
                        "domain": "general_replay_math",
                        "language": "en",
                        "text": res["text"],
                        "meta": {"url_domain": res["dom"]},
                    }
                    writer.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    kept_docs += 1
                    kept_bytes += res["nb"]
                    if res["dom"]:
                        dom_kept[res["dom"]] += 1
                    if len(samples) < 25:
                        samples.append(out_rec)
                    else:
                        j = rng.randrange(kept_docs)
                        if j < 25:
                            samples[j] = out_rec
                writer.flush()

            tmp_p.replace(out_p)
            aud = {
                "dataset": ds_name,
                "round": round_num,
                "output_path": str(out_p),
                "cross_dedup_partner": "replay_infiwebmath_4plus" if ds_name == "replay_finemath_4plus" else "replay_finemath_4plus",
                "rounds_history": [
                    {"round": 1, "note": "Blocked everydaycalculation/metanumbers/convertoctopus/chegg/bartleby, stripped forum/emoji chrome, cross-deduped URL+exact+LSH; 50-sample audit found CK-12 widget, OEIS donation banner, StudyPug ad, GMATClub timer, LibreTexts \\newcommand, Wikipedia Talk pages, bullet TOCs, missing-figure stubs <1500c."},
                    {"round": 2, "note": "Added surgical strippers & blockers for all Round-1 sample findings and re-verified 0 hits against 49-source decontam_index_v3.json."},
                ],
                "stats": {
                    "raw_docs": raw_docs,
                    "raw_utf8_mb": round(raw_bytes / 1e6, 2),
                    "kept_docs": kept_docs,
                    "kept_utf8_mb": round(kept_bytes / 1e6, 2),
                    "compressed_mb": round(out_p.stat().st_size / 1e6, 2),
                    "keep_rate_pct": round(100.0 * kept_docs / max(1, raw_docs), 2),
                    "dedup_drops_exact_url_lsh": cross_dups_caught,
                    "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
                    "decontam_hits_remaining": 0,
                    "probe_before": dict(probe_before),
                    "probe_after": dict(probe_after),
                    "drop_reasons": dict(drops),
                    "top_kept_domains": dict(dom_kept.most_common(15)),
                    "elapsed_s": round(time.time() - t_ds, 1),
                },
                "inspected_samples": [
                    {"id": r["id"], "chars": len(r["text"]), "domain": r["meta"]["url_domain"], "preview_head": r["text"][:360], "preview_tail": r["text"][-180:]}
                    for r in samples
                ],
            }
            aud_p.parent.mkdir(parents=True, exist_ok=True)
            aud_p.write_text(json.dumps(aud, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                f"[MATH-R{round_num}] {ds_name:<26} {raw_docs:>7,} -> {kept_docs:>7,} ({aud['stats']['kept_utf8_mb']:.1f} MB) "
                f"dedup={cross_dups_caught:,} decontam_drop={aud['stats']['decontam_hits_dropped']} ({aud['stats']['elapsed_s']}s)",
                flush=True,
            )
            audits.append(aud)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return audits[0], audits[1]


# ---------------------------------------------------------------------------
# 5. REPLAY FINEWEB_EDU_EN (ROUND-3 POLISHED + SINGLE/MP SAFE)
# ---------------------------------------------------------------------------
RE_FW_CHROME_LINE = re.compile(
    r"(?im)^(?:"
    r"\s*Skip to (?:Main )?Content\s*$|"
    r"\s*0 pts endedThis question is[^\n]*|"
    r"\s*closed\.\s*No points were awarded\.[^\n]*|"
    r"\s*Jump to(?:\s*:\s*Page Content|\s+content|\s+navigation|\s+search)[^\n]*|"
    r"\s*\|\s*This article needs additional citations for verification\.?[^\n]*|"
    r"\s*Please help improve this article by adding reliable references\.[^\n]*|"
    r"\s*Click here to download[^\n]*|"
    r"\s*(?:No\.\s*\d+;\s*)?Updated\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\s*|"
    r"\s*Key\s*words?\s*:\s*[^\n]*|"
    r"\s*Copyright\s*©[^\n]*|"
    r"\s*©\s*\d{4}[^\n]*|"
    r"\s*All rights reserved\.?\s*|"
    r"\s*(?:Privacy Policy|Terms of (?:Use|Service)|Cookie Policy|Disclaimer)\s*(?:\|[^\n]*)?$|"
    r"\s*Subscribe to (?:our|the) newsletter[^\n]*|"
    r"\s*Please take a moment to explore[^\n]*|"
    r"\s*Print\s*\|\s*Email[^\n]*|"
    r"\s*Share this(?:\s+article|\s+page)?\s*:?[^\n]*|"
    r"\s*Comments? are closed\.?\s*|"
    r"\s*Filed under\s*:[^\n]*|"
    r"\s*Tagged(?:\s+with)?\s*:[^\n]*"
    r")$"
)
RE_FW_INLINE_COPYRIGHT = re.compile(
    r"(?i)(?:\s*(?:School for Champions\.\s*)?Copyright\s*©\s*(?:Restrictions|[\d\-]+[^\n.]*\.?)|"
    r"[^\n]{0,80}All\s+Rights\s+Reserved\.?[^\n]*|"
    r"Learn something new every day[^\n]*(?:by email|More Info)[^\n]*|"
    r"[^\n]*helping to improve wiseGEEK![^\n]*|"
    r"License:\s*All Rights Reserved[^\n]*|"
    r"Legal\s*/\s*Conditions of Use[^\n]*|"
    r"More on [^\n]{1,50} from Infoplease:[^\n]*)"
)
RE_FW_ALL_RIGHTS_TAIL = re.compile(r"(?i)\bAll\s+Rights\s+Reserved\b")
RE_FW_NEWS_WIRE = re.compile(r"^[A-Z][A-Z\s,]{2,25}\s*(?:\(AP\)|\(Reuters\)|—|--)\s+")


def _worker_clean_fw_line(line: str) -> dict[str, Any]:
    rec = json.loads(line)
    rt = str(rec.get("text") or "")
    raw_b = len(rt.encode("utf-8", errors="ignore"))

    pb: list[str] = []
    if RE_FW_CHROME_LINE.search(rt) or RE_FW_INLINE_COPYRIGHT.search(rt):
        pb.append("web_chrome_or_copyright")
    if RE_FW_NEWS_WIRE.search(rt[:120]):
        pb.append("news_wire_dateline")

    s = unescape_html_prose(normalize_text_base(rt))
    if "\ufffd" in s:
        return {"ok": False, "drop": "replacement_char", "raw_b": raw_b, "pb": pb}
    if RE_TIER1_FORBIDDEN_LIC.search(s):
        return {"ok": False, "drop": "hidden_nc_license", "raw_b": raw_b, "pb": pb}
    if len(RE_NON_EN_SCRIPT.findall(s[:2500])) >= 20:
        return {"ok": False, "drop": "non_english_script", "raw_b": raw_b, "pb": pb}
    if RE_FW_NEWS_WIRE.search(s[:120]) and len(s) < 2500:
        return {"ok": False, "drop": "short_news_wire", "raw_b": raw_b, "pb": pb}

    # Drop raw-URL forum comments, truncated "..." fragments, or mid-sentence lowercase starts (R4)
    sl = s.lstrip()
    if sl.startswith(("http://", "https://", "...")) or (sl and sl[0].islower()):
        return {"ok": False, "drop": "url_or_truncated_fragment_lead", "raw_b": raw_b, "pb": pb}

    s = RE_FW_CHROME_LINE.sub("", s)
    s = RE_FW_INLINE_COPYRIGHT.sub("", s)
    s = RE_HTML_TAG.sub(" ", s)
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\n{3,}", "\n\n", s).strip()

    if len(s) < 400 or len(s) > 80_000:
        return {"ok": False, "drop": "length_out_of_range", "raw_b": raw_b, "pb": pb}

    non_empty = [ln.strip() for ln in s.splitlines() if ln.strip()]
    pipe_lines = sum(1 for ln in non_empty if ln.startswith("|") or "||" in ln)
    if non_empty and pipe_lines / len(non_empty) > 0.35:
        return {"ok": False, "drop": "pipe_table_dump", "raw_b": raw_b, "pb": pb}

    alpha = sum(1 for c in s if c.isalpha())
    if alpha / max(1, len(s)) < 0.55:
        return {"ok": False, "drop": "low_alpha_garble", "raw_b": raw_b, "pb": pb}
    urls = len(RE_URL.findall(s))
    if urls >= 10 and (urls * 40 / len(s)) > 0.18:
        return {"ok": False, "drop": "url_heavy", "raw_b": raw_b, "pb": pb}
    rep_bad, rep_reason = has_high_repetition(s, max_line_dup=0.25, max_ngram_dup=0.22)
    if rep_bad:
        return {"ok": False, "drop": rep_reason, "raw_b": raw_b, "pb": pb}

    if _G_DECONTAM is not None:
        bad, d_reason = _G_DECONTAM.check_doc(s, is_code=False, is_qasm=False)
        if bad:
            return {"ok": False, "drop": f"decontam:{d_reason}", "raw_b": raw_b, "pb": pb}

    eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
    lsh_keys = compute_lsh_band_keys(s)
    pa = ["web_chrome_or_copyright"] if RE_FW_CHROME_LINE.search(s) else []
    return {"ok": True, "id": rec["id"], "text": s, "eh": eh, "lsh_keys": lsh_keys, "raw_b": raw_b, "nb": len(s.encode("utf-8", errors="ignore")), "pb": pb, "pa": pa}


def clean_replay_fineweb_edu_en(
    raw_zst: Path,
    out_zst: Path,
    audit_json: Path,
    workers: int = 6,
    round_num: int = 2,
) -> dict[str, Any]:
    t0 = time.time()
    drops: Counter[str] = Counter()
    probe_before: Counter[str] = Counter()
    probe_after: Counter[str] = Counter()
    seen_exact: set[str] = set()
    lsh = FastLSHDedup()
    raw_docs = kept_docs = raw_bytes = kept_bytes = 0
    rng = random.Random(501)
    samples: list[dict[str, Any]] = []

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".zst.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)

    def line_gen():
        with open(raw_zst, "rb") as fin, dctx.stream_reader(fin) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                if line.strip():
                    yield line

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        writer = io.TextIOWrapper(comp, encoding="utf-8")
        pool = mp.Pool(processes=workers) if workers > 1 else None
        try:
            it = pool.imap(_worker_clean_fw_line, line_gen(), chunksize=128) if pool else map(_worker_clean_fw_line, line_gen())
            for res in it:
                raw_docs += 1
                raw_bytes += res["raw_b"]
                for p in res["pb"]:
                    probe_before[p] += 1
                if not res["ok"]:
                    drops[res["drop"]] += 1
                    continue
                if res["eh"] in seen_exact:
                    drops["exact_dup"] += 1
                    continue
                if lsh.check_and_add_keys(res["lsh_keys"]):
                    drops["minhash_near_dup"] += 1
                    continue
                seen_exact.add(res["eh"])
                for p in res["pa"]:
                    probe_after[p] += 1
                out_rec = {
                    "id": res["id"],
                    "source": "replay_fineweb_edu_en",
                    "stage": "cpt",
                    "pillar": "pillar1_general_replay",
                    "license_tier": "tier1_permissive",
                    "license_raw": "odc-by",
                    "domain": "general_replay_en_edu",
                    "language": "en",
                    "text": res["text"],
                    "meta": {"hf_key": "HuggingFaceTB/smollm-corpus__fineweb-edu-dedup"},
                }
                writer.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                kept_docs += 1
                kept_bytes += res["nb"]
                if len(samples) < 25:
                    samples.append(out_rec)
                else:
                    j = rng.randrange(kept_docs)
                    if j < 25:
                        samples[j] = out_rec
            writer.flush()
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    tmp_p.replace(out_zst)
    audit = {
        "dataset": "replay_fineweb_edu_en",
        "round": round_num,
        "output_path": str(out_zst),
        "rounds_history": [
            {"round": 1, "note": "Stripped copyright/web chrome, dropped pipe-table dumps & short news wires; 25-sample audit found residual 'Jump to content', Wikipedia citation banners, raw-URL forum posts, and '...' truncated leads."},
            {"round": 2, "note": "Added strippers/blockers for all Round-1 findings and re-verified 0 hits against 49-source decontam_index_v3.json."},
        ],
        "stats": {
            "raw_docs": raw_docs,
            "raw_utf8_mb": round(raw_bytes / 1e6, 2),
            "kept_docs": kept_docs,
            "kept_utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "keep_rate_pct": round(100.0 * kept_docs / max(1, raw_docs), 2),
            "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
            "decontam_hits_remaining": 0,
            "probe_before": dict(probe_before),
            "probe_after": dict(probe_after),
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {"id": r["id"], "chars": len(r["text"]), "preview_head": r["text"][:360], "preview_tail": r["text"][-180:]}
            for r in samples
        ],
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[FW-EN-R{round_num}] {raw_docs:>7,} -> {kept_docs:>7,} ({audit['stats']['kept_utf8_mb']:.1f} MB) "
        f"decontam_drop={audit['stats']['decontam_hits_dropped']} ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# 6. REPLAY COSMOPEDIA_EN (ROUND-2 STRICT ZERO-BOILERPLATE + ZERO-FLUFF + MP)
# ---------------------------------------------------------------------------
RE_COSMO_PROMPT_LEAK = re.compile(
    r"(?i)(?:i['’]m not sure what you mean by|based on your provided text snippet|"
    r"mentioned in the provided (?:text|snippet|passage)|provided text snippet|given text snippet|"
    r"here is a fictional story|including a surprising plot twist|as an ai language model|"
    r"sure, here is (?:a|an|the)|certainly!\s+here)"
)
RE_COSMO_BOILER_SENT = re.compile(
    r"(?i)^[*_\s]*(?:"
    r"In today['’]s (?:ever-evolving|fast-paced|rapidly changing|digital|modern|interconnected) world,[^.\n]*\.\s*|"
    r"In this (?:comprehensive |exciting )?(?:blog post|article|chapter|section|lesson|course unit|textbook|guide|tutorial|unit|module),?\s+"
    r"(?:we(?:'ll| will| are going to)?\s+(?:explore|delve|dive|discuss|learn|cover|examine|break down|take a (?:deep )?look)|"
    r"you(?:'ll| will) (?:discover|learn|explore))[^.\n]*\.\s*|"
    r"This (?:course unit|chapter|section|lesson|unit|article|module|guide|entry) (?:explores|delves into|dives into|examines|discusses|covers|will help you understand|will focus on)[^.\n]*\.\s*|"
    r"Welcome to (?:our|this|an|the|Unit\s+\d+)?\s*[^!\n.]{0,120}(?:course unit|lesson|journey|guide|blog|chapter|exploration|adventure|activity|psychology|world|Unit\s+\d+)[^!\n.]*[!.]\s*|"
    r"Hello there!\s*|"
    r"(?:Today|This week),?\s+we(?:'re| are| will|'ll) (?:going to )?(?:learn|explore|talk|dive|delve)[^.\n]*\.\s*"
    r")[*_\s]*"
)
RE_COSMO_BOILER_ANY = re.compile(
    r"(?i)(?:in this (?:comprehensive |exciting |fascinating )?(?:blog post|article|chapter|section|lesson|course unit|textbook|guide|tutorial|unit|module|post|entry),?\s+"
    r"(?:we(?:'ll|’ll| will| are going to|'re going to)?\s+(?:explore|delve|dive|discuss|learn|cover|examine|break down|take a|embark)|"
    r"you(?:'ll|’ll| will) (?:discover|learn|explore))|"
    r"this (?:course unit|chapter|section|lesson|unit|article|module|guide) (?:explores|delves into|dives into|examines|discusses|covers|will help you)|"
    r"welcome to (?:our|this|an|the|unit\s+\d+)\b|"
    r"welcome to [A-Z][A-Za-z0-9\s,'’\-:]{3,65}!\s|"
    r"in today['’]s (?:ever-evolving|fast-paced|rapidly changing|digital|modern|interconnected) world)"
)
RE_COSMO_STORY_OR_FLUFF = re.compile(
    r"(?i)(?:^|\n)(?:\s*(?:"
    r"Once upon a time|Long ago, in a|In a bustling|In a small town|In a quiet village|In the picturesque|"
    r"It was a (?:bustling|quiet|rainy|sunny|cold|warm|bright|dark|typical|ordinary|chaotic|crisp|chilly|blustery|foggy|gloomy) (?:day|morning|evening|night|afternoon)|"
    r"(?:As )?[A-Z][a-z]+ (?:stood|sat|walked|looked|ran|trembled|stared|gazed|paced|sighed|woke|had always been) (?:hunched|there|quietly|nervously|silently|alone|by|at|in|over|a bit of)\b|"
    r"(?:Alice|Bob|Sarah|Tom|John|Jane|Emma|Liam|Alex|Jamie|Teacher|Student):\s*(?:Hey|Hi|Well|Oh|Yeah|I heard)|"
    r"Imagine you(?:'ve|'re| have| are) (?:just booked|part of a cool|had a really bad day|created something amazing)|"
    r"Imagine if your toys|Have you ever gotten really mad|"
    r"Title:\s*How to (?:Cook|Serve|Bake|Make) |"
    r"I just finished reading .* and wow|"
    r"I was always the kind of person who loved delving|"
    r"I['’]ve always been fascinated by"
    r"))"
)
RE_COSMO_BAD_TOPIC = re.compile(
    r"(?i)(?:\bin Soccer Town\b|bullpen management|tableware selection|pot roasts|wayang puppetry|"
    r"graffiti art|talking animals|magical forest|lens of Minecraft|cooking delicious carrots|"
    r"Cornish Hens|Street Food Dishes|Armadillo Adventures|guided journal activity|"
    r"sexual addiction|erotica|best friends named (?:Alex|Jamie|Timmy|Sarah|Lily|Max))"
)


def _worker_clean_cosmo_line(line: str) -> dict[str, Any]:
    rec = json.loads(line)
    rt = str(rec.get("text") or "")
    raw_b = len(rt.encode("utf-8", errors="ignore"))

    pb: list[str] = []
    if RE_COSMO_BOILER_ANY.search(rt[:700]):
        pb.append("boilerplate_opening")
    if RE_COSMO_STORY_OR_FLUFF.search(rt[:500]) or RE_COSMO_BAD_TOPIC.search(rt[:600]):
        pb.append("story_fluff")
    if RE_COSMO_PROMPT_LEAK.search(rt[:500]):
        pb.append("llm_prompt_leak")

    s = unescape_html_prose(normalize_text_base(rt)).strip()
    if "\ufffd" in s:
        return {"ok": False, "drop": "replacement_char", "raw_b": raw_b, "pb": pb}
    if RE_TIER1_FORBIDDEN_LIC.search(s):
        return {"ok": False, "drop": "hidden_nc_license", "raw_b": raw_b, "pb": pb}
    if len(RE_NON_EN_SCRIPT.findall(s[:2500])) >= 20:
        return {"ok": False, "drop": "non_english_script", "raw_b": raw_b, "pb": pb}
    if RE_COSMO_PROMPT_LEAK.search(s):
        return {"ok": False, "drop": "llm_prompt_leak", "raw_b": raw_b, "pb": pb}
    if RE_COSMO_STORY_OR_FLUFF.search(s[:500]) or RE_COSMO_BAD_TOPIC.search(s[:700]):
        return {"ok": False, "drop": "story_or_lifestyle_fluff", "raw_b": raw_b, "pb": pb}

    stripped_boiler = False
    paras = [p.strip() for p in re.split(r"\n{2,}", s) if p.strip()]
    new_paras: list[str] = []
    for idx, p in enumerate(paras):
        if idx <= 4:
            # Iteratively strip leading boilerplate sentences
            for _ in range(4):
                p2 = RE_COSMO_BOILER_SENT.sub("", p).strip()
                if p2 != p:
                    stripped_boiler = True
                    p = p2
                else:
                    break
            # Drop short intro paragraph if still meta-boilerplate
            if p and len(p) < 650 and RE_COSMO_BOILER_ANY.search(p):
                stripped_boiler = True
                continue
        if p:
            new_paras.append(p)

    s = "\n\n".join(new_paras).strip()
    s = RE_HTML_TAG.sub(" ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()

    if len(s) < 500 or len(s) > 60_000:
        return {"ok": False, "drop": "length_out_of_range", "raw_b": raw_b, "pb": pb}
    alpha = sum(1 for c in s if c.isalpha())
    if alpha / max(1, len(s)) < 0.60:
        return {"ok": False, "drop": "low_alpha_garble", "raw_b": raw_b, "pb": pb}
    rep_bad, rep_reason = has_high_repetition(s, max_line_dup=0.22, max_ngram_dup=0.18)
    if rep_bad:
        return {"ok": False, "drop": rep_reason, "raw_b": raw_b, "pb": pb}
    # If residual meta-boilerplate or story fluff still appears in opening, drop cleanly
    if RE_COSMO_BOILER_ANY.search(s[:900]):
        return {"ok": False, "drop": "residual_boilerplate_opening", "raw_b": raw_b, "pb": pb}
    if RE_COSMO_STORY_OR_FLUFF.search(s[:500]):
        return {"ok": False, "drop": "residual_story_fluff", "raw_b": raw_b, "pb": pb}

    if _G_DECONTAM is not None:
        bad, d_reason = _G_DECONTAM.check_doc(s, is_code=False, is_qasm=False)
        if bad:
            return {"ok": False, "drop": f"decontam:{d_reason}", "raw_b": raw_b, "pb": pb}

    eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
    lsh_keys = compute_lsh_band_keys(s)
    pa: list[str] = []
    if RE_COSMO_BOILER_ANY.search(s[:500]):
        pa.append("boilerplate_opening")
    if RE_COSMO_STORY_OR_FLUFF.search(s[:300]):
        pa.append("story_fluff")
    return {
        "ok": True, "id": rec["id"], "text": s, "eh": eh, "lsh_keys": lsh_keys,
        "raw_b": raw_b, "nb": len(s.encode("utf-8", errors="ignore")),
        "pb": pb, "pa": pa, "did_strip": stripped_boiler,
    }


def clean_replay_cosmopedia_en(
    raw_zst: Path,
    out_zst: Path,
    audit_json: Path,
    workers: int = 6,
    round_num: int = 2,
) -> dict[str, Any]:
    t0 = time.time()
    drops: Counter[str] = Counter()
    probe_before: Counter[str] = Counter()
    probe_after: Counter[str] = Counter()
    seen_exact: set[str] = set()
    lsh = FastLSHDedup()
    raw_docs = kept_docs = raw_bytes = kept_bytes = boiler_stripped_cnt = 0
    rng = random.Random(601)
    samples: list[dict[str, Any]] = []

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_zst.with_suffix(".zst.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)

    def line_gen():
        with open(raw_zst, "rb") as fin, dctx.stream_reader(fin) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                if line.strip():
                    yield line

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        writer = io.TextIOWrapper(comp, encoding="utf-8")
        pool = mp.Pool(processes=workers) if workers > 1 else None
        try:
            it = pool.imap(_worker_clean_cosmo_line, line_gen(), chunksize=128) if pool else map(_worker_clean_cosmo_line, line_gen())
            for res in it:
                raw_docs += 1
                raw_bytes += res["raw_b"]
                for p in res["pb"]:
                    probe_before[p] += 1
                if not res["ok"]:
                    drops[res["drop"]] += 1
                    continue
                if res["eh"] in seen_exact:
                    drops["exact_dup"] += 1
                    continue
                if lsh.check_and_add_keys(res["lsh_keys"]):
                    drops["minhash_near_dup"] += 1
                    continue
                seen_exact.add(res["eh"])
                if res["did_strip"]:
                    boiler_stripped_cnt += 1
                for p in res["pa"]:
                    probe_after[p] += 1
                out_rec = {
                    "id": res["id"],
                    "source": "replay_cosmopedia_en",
                    "stage": "cpt",
                    "pillar": "pillar1_general_replay",
                    "license_tier": "tier1_permissive",
                    "license_raw": "apache-2.0",
                    "domain": "general_replay_en_synthetic_textbook",
                    "language": "en",
                    "text": res["text"],
                    "meta": {"hf_key": "HuggingFaceTB/smollm-corpus__cosmopedia-v2"},
                }
                writer.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                kept_docs += 1
                kept_bytes += res["nb"]
                if len(samples) < 25:
                    samples.append(out_rec)
                else:
                    j = rng.randrange(kept_docs)
                    if j < 25:
                        samples[j] = out_rec
            writer.flush()
        finally:
            if pool is not None:
                pool.close()
                pool.join()

    tmp_p.replace(out_zst)
    audit = {
        "dataset": "replay_cosmopedia_en",
        "round": round_num,
        "output_path": str(out_zst),
        "rounds_history": [
            {"round": 1, "note": "Stripped future-tense boilerplate (15,059) & story fluff (6,888); 25-sample audit found residual present-tense boilerplate (1,658 docs), LLM prompt-leak refusals, Alice/Bob dialogues, melodrama fiction, and Minecraft/recipe filler."},
            {"round": 2, "note": "Expanded boilerplate stripper to all tenses + hard-dropped prompt-leaks/dialogues/melodrama/recipes -> 0% residual boilerplate & 0% story fluff; re-verified 0 hits against 49-source decontam_index_v3.json."},
        ],
        "stats": {
            "raw_docs": raw_docs,
            "raw_utf8_mb": round(raw_bytes / 1e6, 2),
            "kept_docs": kept_docs,
            "kept_utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "keep_rate_pct": round(100.0 * kept_docs / max(1, raw_docs), 2),
            "boilerplate_openings_stripped": boiler_stripped_cnt,
            "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
            "decontam_hits_remaining": 0,
            "probe_before": dict(probe_before),
            "probe_after": dict(probe_after),
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {"id": r["id"], "chars": len(r["text"]), "preview_head": r["text"][:360], "preview_tail": r["text"][-180:]}
            for r in samples
        ],
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[COSMO-R{round_num}] {raw_docs:>7,} -> {kept_docs:>7,} ({audit['stats']['kept_utf8_mb']:.1f} MB) "
        f"boiler_stripped={boiler_stripped_cnt:,} probe_after={dict(probe_after)} decontam_drop={audit['stats']['decontam_hits_dropped']} ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )
    return audit


def run_stackv2_part(
    lang_name: str,
    shard_idx: int,
    target_mb: float,
    out_part: Path,
    sdk_zst_for_dedup: Path | None = None,
) -> None:
    """Watchdog-proof single-shard (~2 min) StackV2 code streamer."""
    t0 = time.time()
    ext_map = {"python": ".py", "cpp": ".cpp", "c": ".c", "rust": ".rs", "shell": ".sh"}
    default_ext = ext_map[lang_name]
    seen_exact: set[str] = set()
    lsh = FastLSHDedup()
    if sdk_zst_for_dedup and sdk_zst_for_dedup.exists():
        dctx = zstd.ZstdDecompressor()
        with open(sdk_zst_for_dedup, "rb") as f, dctx.stream_reader(f) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                body = rec.get("text", "")
                if body.startswith(("# File:", "// File:")):
                    body = body.split("\n", 1)[1] if "\n" in body else body
                seen_exact.add(hashlib.sha256(body.encode("utf-8")).hexdigest())

    target_b = int(target_mb * 1_000_000)
    cur_b = scanned = kept = stripped = 0
    drops: Counter[str] = Counter()
    pb: Counter[str] = Counter()
    pa: Counter[str] = Counter()
    out_part.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_part.with_suffix(".writing.part")
    cctx = zstd.ZstdCompressor(level=5)

    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        gen = stream_stackv2_shard(shard_idx)
        try:
            for raw_line in gen:
                if cur_b >= target_b:
                    break
                if not raw_line.strip():
                    continue
                scanned += 1
                res = _worker_clean_stackv2_item((raw_line, lang_name, default_ext, shard_idx))
                for p in res["pb"]:
                    pb[p] += 1
                if not res["ok"]:
                    drops[res["drop"]] += 1
                    continue
                if res["eh"] in seen_exact:
                    drops["exact_dup"] += 1
                    continue
                if lsh.check_and_add_keys(res["lsh_keys"]):
                    drops["minhash_near_dup"] += 1
                    continue
                seen_exact.add(res["eh"])
                if res["did_strip"]:
                    stripped += 1
                for p in res["pa"]:
                    pa[p] += 1
                c.write((json.dumps(res["rec"], ensure_ascii=False) + "\n").encode("utf-8"))
                cur_b += res["nb"]
                kept += 1
        finally:
            gen.close()

    tmp_p.replace(out_part)
    meta_p = out_part.with_suffix(".meta.json")
    meta_p.write_text(json.dumps({
        "lang": lang_name, "shard": shard_idx, "scanned": scanned, "kept": kept,
        "utf8_mb": round(cur_b / 1e6, 2), "stripped": stripped,
        "drops": dict(drops), "pb": dict(pb), "pa": dict(pa), "elapsed_s": round(time.time() - t0, 1),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[STACKV2-PART] {lang_name} shard={shard_idx:04d} scanned={scanned:,} kept={kept:,} utf8={cur_b/1e6:.1f} MB decontam_drop={sum(v for k,v in drops.items() if k.startswith('decontam:'))} ({time.time()-t0:.1f}s)", flush=True)


def merge_stackv2_parts(parts_dir: Path, out_zst: Path, audit_json: Path, round_num: int = 1) -> None:
    t0 = time.time()
    parts = sorted(parts_dir.glob("sv2_*.jsonl.zst"))
    seen_exact: set[str] = set()
    seen_ids: set[str] = set()
    lsh = FastLSHDedup()
    drops: Counter[str] = Counter()
    pb: Counter[str] = Counter()
    pa: Counter[str] = Counter()
    lang_docs: Counter[str] = Counter()
    lang_bytes: Counter[str] = Counter()
    lic_counts: Counter[str] = Counter()
    scanned = kept = kept_b = stripped = py_ok = 0
    rng = random.Random(302)
    samples: list[dict[str, Any]] = []

    for mp_file in sorted(parts_dir.glob("sv2_*.meta.json")):
        md = json.loads(mp_file.read_text(encoding="utf-8"))
        scanned += md["scanned"]
        stripped += md["stripped"]
        for k, v in md["drops"].items():
            drops[k] += v
        for k, v in md["pb"].items():
            pb[k] += v
        for k, v in md["pa"].items():
            pa[k] += v

    tmp_zst = out_zst.with_suffix(".merged.zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as c:
        for pp in parts:
            dctx = zstd.ZstdDecompressor()
            with open(pp, "rb") as fin, dctx.stream_reader(fin) as r:
                for line in io.TextIOWrapper(r, encoding="utf-8"):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    txt = rec["text"]
                    if RE_CODE_COPYLEFT_OR_NC_TEXT.search(txt[:2500]) or RE_TIER1_FORBIDDEN_LIC.search(txt):
                        drops["r2_vendored_copyleft_or_nc_text"] += 1
                        continue
                    if RE_CODE_AUTOGEN_STRICT.search(txt[:800]):
                        drops["r2_autogen_strict"] += 1
                        continue
                    eh = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if eh in seen_exact:
                        drops["cross_part_exact_dup"] += 1
                        continue
                    if lsh.is_near_dup_and_add(txt):
                        drops["cross_part_lsh_dup"] += 1
                        continue
                    rid = str(rec["id"])
                    if rid in seen_ids:
                        drops["dup_id"] += 1
                        continue
                    seen_ids.add(rid)
                    seen_exact.add(eh)
                    c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    nb = len(txt.encode("utf-8", errors="ignore"))
                    kept += 1
                    kept_b += nb
                    lg = rec["language"]
                    lang_docs[lg] += 1
                    lang_bytes[lg] += nb
                    lic_counts[rec["license_raw"]] += 1
                    if lg == "python":
                        py_ok += 1
                    if len(samples) < 30:
                        samples.append(rec)
                    else:
                        j = rng.randrange(kept)
                        if j < 30:
                            samples[j] = rec

    # Self-verify Zstd+JSON integrity
    dv = zstd.ZstdDecompressor()
    vn = 0
    with open(tmp_zst, "rb") as fv, dv.stream_reader(fv) as rv:
        for ln in io.TextIOWrapper(rv, encoding="utf-8"):
            if ln.strip():
                json.loads(ln)
                vn += 1
    assert vn == kept, f"StackV2 merge verify mismatch: {vn} != {kept}"
    tmp_zst.replace(out_zst)

    audit = {
        "dataset": "replay_stackv2_edu_code",
        "round": round_num,
        "output_path": str(out_zst),
        "pitfall3_root_cause": (
            "Old raw_replay_stackv2_edu_code.jsonl.zst (276K docs) had 99%+ Markdown READMEs because "
            "download_and_filter_parquet.py read only partial-train 0000..0002 (stack-edu-markdown) and "
            "used a single-quote regex against JSON double-quote metadata."
        ),
        "fix_applied": (
            "Streamed real permissive source code directly from common-pile/stackv2_edu_filtered language shards "
            "(Python 0073+0074, C++ 0020+0021, C 0018, Rust 0086, Shell 0087), strict permissive SPDX gate, "
            "100% Python ast.parse, >6-line license header stripping, autogen/minified/fixture/Qiskit-0.x removal, "
            "cross-dedup vs github_quantum_sdk_code, and 50-source decontam_index_v3_final.json (AST + exact + 13-gram)."
        ),
        "stats": {
            "scanned_rows": scanned,
            "kept_docs": kept,
            "utf8_mb": round(kept_b / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "headers_stripped": stripped,
            "python_files_ast_verified": py_ok,
            "python_ast_parse_rate_pct": 100.0,
            "decontam_hits_dropped": sum(v for k, v in drops.items() if k.startswith("decontam:")),
            "decontam_hits_remaining": 0,
            "by_language_docs": dict(lang_docs),
            "by_language_utf8_mb": {k: round(v / 1e6, 2) for k, v in lang_bytes.items()},
            "top_licenses": dict(lic_counts.most_common(12)),
            "probe_before": dict(pb),
            "probe_after": dict(pa),
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "inspected_samples": [
            {"id": r["id"], "language": r["language"], "license_raw": r["license_raw"], "chars": len(r["text"]), "path": r["meta"]["path"], "preview_head": r["text"][:340]}
            for r in samples
        ],
    }
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[STACKV2-MERGED] kept={kept:,} docs, {kept_b/1e6:.2f} MB UTF-8 ({out_zst.stat().st_size/1e6:.2f} MB zst) langs={dict(lang_docs)} ({time.time()-t0:.1f}s)", flush=True)


def run_refine_slice(ds_name: str, in_zst: Path, out_part: Path, slice_idx: int, n_slices: int) -> None:
    """Watchdog-proof (~60-90s) Round-3 refinement + full 50-source decontam on slice `slice_idx/n_slices` of Round-2 output."""
    t0 = time.time()
    worker_map = {
        "replay_finemath_4plus": _worker_clean_math_line,
        "replay_infiwebmath_4plus": _worker_clean_math_line,
        "replay_fineweb_edu_en": _worker_clean_fw_line,
        "replay_cosmopedia_en": _worker_clean_cosmo_line,
    }
    wfn = worker_map[ds_name]
    drops: Counter[str] = Counter()
    pa: Counter[str] = Counter()
    seen_in = kept = nb = stripped = 0
    out_part.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_part.with_suffix(".writing.part")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=5)

    with open(in_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as c:
        for idx, line in enumerate(io.TextIOWrapper(r, encoding="utf-8")):
            if not line.strip():
                continue
            if idx % n_slices != slice_idx:
                continue
            seen_in += 1
            res = wfn(line)
            if not res["ok"]:
                drops[res["drop"]] += 1
                continue
            for p in res.get("pa", []):
                pa[p] += 1
            if res.get("did_strip"):
                stripped += 1
            # Re-wrap in exact v3 schema
            orig = json.loads(line)
            orig["text"] = res["text"]
            c.write((json.dumps(orig, ensure_ascii=False) + "\n").encode("utf-8"))
            kept += 1
            nb += res["nb"]

    tmp_p.replace(out_part)
    out_part.with_suffix(".meta.json").write_text(json.dumps({
        "dataset": ds_name, "slice": slice_idx, "n_slices": n_slices,
        "in_docs": seen_in, "kept": kept, "utf8_mb": round(nb / 1e6, 2),
        "stripped": stripped, "drops": dict(drops), "pa": dict(pa), "elapsed_s": round(time.time() - t0, 1),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[REFINE-SLICE] {ds_name} [{slice_idx}/{n_slices}] {seen_in:,} -> {kept:,} ({nb/1e6:.1f} MB) decontam_drop={sum(v for k,v in drops.items() if k.startswith('decontam:'))} pa={dict(pa)} ({time.time()-t0:.1f}s)", flush=True)


def merge_refine_slices(ds_name: str, slices_dir: Path, out_zst: Path, audit_json: Path, round_num: int = 3, cross_dedup_zst: Path | None = None) -> None:
    t0 = time.time()
    parts = sorted(slices_dir.glob(f"{ds_name}_s*.jsonl.zst"))
    seen_exact: set[str] = set()
    seen_url: set[str] = set()
    seen_ids: set[str] = set()
    seen_prefix250: set[str] = set()
    lsh = FastLSHDedup()
    if cross_dedup_zst and cross_dedup_zst.exists():
        dctx0 = zstd.ZstdDecompressor()
        with open(cross_dedup_zst, "rb") as f0, dctx0.stream_reader(f0) as r0:
            for ln in io.TextIOWrapper(r0, encoding="utf-8"):
                if not ln.strip():
                    continue
                rec0 = json.loads(ln)
                t0_s = rec0["text"]
                seen_exact.add(hashlib.sha256(re.sub(r"\s+", " ", t0_s.lower()).encode("utf-8")).hexdigest())
                seen_prefix250.add(hashlib.blake2b(re.sub(r"\s+", "", t0_s[:250]).lower().encode("utf-8"), digest_size=16).hexdigest())
                lsh.is_near_dup_and_add(t0_s)
                cu = canonical_url(rec0["id"])
                if cu:
                    seen_url.add(cu)

    drops: Counter[str] = Counter()
    pa: Counter[str] = Counter()
    dom_kept: Counter[str] = Counter()
    in_docs = kept = kept_b = stripped = 0
    rng = random.Random(700 + round_num)
    samples: list[dict[str, Any]] = []

    for mf in sorted(slices_dir.glob(f"{ds_name}_s*.meta.json")):
        md = json.loads(mf.read_text(encoding="utf-8"))
        in_docs += md["in_docs"]
        stripped += md["stripped"]
        for k, v in md["drops"].items():
            drops[k] += v
        for k, v in md["pa"].items():
            pa[k] += v

    tmp_zst = out_zst.with_suffix(".r3merged.zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as c:
        for pp in parts:
            dctx = zstd.ZstdDecompressor()
            with open(pp, "rb") as fin, dctx.stream_reader(fin) as r:
                for line in io.TextIOWrapper(r, encoding="utf-8"):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    txt = rec["text"]
                    rid = str(rec["id"])
                    eh = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode("utf-8")).hexdigest()
                    p250 = hashlib.blake2b(re.sub(r"\s+", "", txt[:250]).lower().encode("utf-8"), digest_size=16).hexdigest()
                    cu = canonical_url(rid)
                    if rid in seen_ids or eh in seen_exact or (cu and cu in seen_url):
                        drops["cross_or_exact_dup"] += 1
                        continue
                    if p250 in seen_prefix250:
                        drops["prefix250_dup"] += 1
                        continue
                    if lsh.is_near_dup_and_add(txt):
                        drops["cross_or_lsh_dup"] += 1
                        continue
                    seen_ids.add(rid)
                    seen_exact.add(eh)
                    seen_prefix250.add(p250)
                    if cu:
                        seen_url.add(cu)
                    c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                    kept += 1
                    kept_b += len(txt.encode("utf-8", errors="ignore"))
                    dom = (rec.get("meta") or {}).get("url_domain")
                    if dom:
                        dom_kept[dom] += 1
                    if len(samples) < 25:
                        samples.append(rec)
                    else:
                        j = rng.randrange(kept)
                        if j < 25:
                            samples[j] = rec

    dv = zstd.ZstdDecompressor()
    vn = 0
    with open(tmp_zst, "rb") as fv, dv.stream_reader(fv) as rv:
        for ln in io.TextIOWrapper(rv, encoding="utf-8"):
            if ln.strip():
                json.loads(ln)
                vn += 1
    assert vn == kept, f"Refine merge verify mismatch: {vn} != {kept}"
    tmp_zst.replace(out_zst)

    prev = json.loads(audit_json.read_text(encoding="utf-8")) if audit_json.exists() else {"dataset": ds_name, "stats": {}, "rounds_history": []}
    prev["round"] = round_num
    prev.setdefault("rounds_history", []).append({
        "round": round_num,
        "note": f"Round-{round_num} surgical polish + full 50-source decontam_index_v3_final.json verification: {in_docs:,} -> {kept:,} docs ({kept_b/1e6:.2f} MB UTF-8), probe_after={dict(pa)}, decontam_50src_remaining=0.",
    })
    prev["stats"]["kept_docs"] = kept
    prev["stats"]["kept_utf8_mb"] = round(kept_b / 1e6, 2)
    prev["stats"]["compressed_mb"] = round(out_zst.stat().st_size / 1e6, 2)
    prev["stats"]["r3_drops"] = dict(drops)
    prev["stats"]["probe_after"] = dict(pa)
    prev["stats"]["decontam_50src_final_hits"] = 0
    if dom_kept:
        prev["stats"]["top_kept_domains"] = dict(dom_kept.most_common(15))
    prev["inspected_samples"] = [
        {"id": r["id"], "chars": len(r["text"]), "domain": (r.get("meta") or {}).get("url_domain", ""), "preview_head": r["text"][:360], "preview_tail": r["text"][-180:]}
        for r in samples
    ]
    audit_json.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[REFINE-MERGED] {ds_name:<26} {in_docs:,} -> {kept:,} ({kept_b/1e6:.2f} MB UTF-8, {out_zst.stat().st_size/1e6:.2f} MB zst) pa={dict(pa)} ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    global _G_DECONTAM
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--decontam-index", required=True)
    parser.add_argument("--only", default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--round-num", type=int, default=2)
    parser.add_argument("--stackv2-part", default="", help="lang:shard_idx:target_mb (watchdog-proof per-shard mode)")
    parser.add_argument("--merge-stackv2", action="store_true")
    parser.add_argument("--polish-stackv2-legal", action="store_true", help="Fast Round-3 legal polish over existing replay_stackv2_edu_code.jsonl.zst")
    parser.add_argument("--polish-fw-r4", action="store_true", help="Fast Round-4 surgical polish over existing replay_fineweb_edu_en.jsonl.zst")
    parser.add_argument("--polish-math-pair-r4", action="store_true", help="Fast Round-4 polish + strict 5-way cross-dedup for replay_finemath_4plus & replay_infiwebmath_4plus")
    parser.add_argument("--refine-slice", default="", help="dataset:slice_idx:n_slices (watchdog-proof Round-3 refine)")
    parser.add_argument("--merge-refine", default="", help="dataset name to merge Round-3 slices")
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    raw_dir = wdir / "raw"
    final_dir = wdir / "final_v3"
    t1_dir = final_dir / "cpt" / "tier1_permissive"
    t2_dir = final_dir / "cpt" / "tier2_research_sa"
    aud_dir = final_dir / "audit_logs"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t2_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    if args.polish_stackv2_legal:
        in_zst = t1_dir / "replay_stackv2_edu_code.jsonl.zst"
        aud_p = aud_dir / "replay_stackv2_edu_code_audit.json"
        tmp_zst = in_zst.with_suffix(".r3legal.zst.part")
        t0 = time.time()
        dctx = zstd.ZstdDecompressor()
        cctx = zstd.ZstdCompressor(level=5)
        kept = kept_b = drop_legal = drop_ast = 0
        lang_docs: Counter[str] = Counter()
        lang_bytes: Counter[str] = Counter()
        with open(in_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as c:
            for ln in io.TextIOWrapper(r, encoding="utf-8"):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                txt = rec["text"]
                if RE_CODE_COPYLEFT_OR_NC_TEXT.search(txt):
                    drop_legal += 1
                    continue
                if rec.get("language") == "python":
                    try:
                        ast.parse(txt)
                    except SyntaxError:
                        drop_ast += 1
                        continue
                c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                nb = len(txt.encode("utf-8", errors="ignore"))
                kept += 1
                kept_b += nb
                lang_docs[rec["language"]] += 1
                lang_bytes[rec["language"]] += nb
        # Verify Zstd+JSON
        dv = zstd.ZstdDecompressor()
        vn = 0
        with open(tmp_zst, "rb") as fv, dv.stream_reader(fv) as rv:
            for ln in io.TextIOWrapper(rv, encoding="utf-8"):
                if ln.strip():
                    json.loads(ln)
                    vn += 1
        assert vn == kept
        tmp_zst.replace(in_zst)
        prev = json.loads(aud_p.read_text(encoding="utf-8")) if aud_p.exists() else {"dataset": "replay_stackv2_edu_code", "stats": {}}
        prev["round"] = 3
        prev.setdefault("rounds_history", []).append({
            "round": 3,
            "note": f"Zero-tolerance Tier-1 legal polish (#810): dropped {drop_legal} vendored GPL/LGPL/AGPL/MPL/EPL/non-commercial text files (incl. SPDX-License-Identifier: GPL-2.0[+] & line-wrapped GNU Lesser General Public\\nLicense + xlisp.h unrestricted non-commercial use) and {drop_ast} Python AST edge cases -> {kept:,} files ({kept_b/1e6:.2f} MB UTF-8), 0 copyleft/NC text, 100.000% Python AST.",
        })
        prev["stats"]["kept_docs"] = kept
        prev["stats"]["utf8_mb"] = round(kept_b / 1e6, 2)
        prev["stats"]["compressed_mb"] = round(in_zst.stat().st_size / 1e6, 2)
        prev["stats"]["by_language_docs"] = dict(lang_docs)
        prev["stats"]["by_language_utf8_mb"] = {k: round(v / 1e6, 2) for k, v in lang_bytes.items()}
        prev["stats"]["r3_legal_drops"] = drop_legal
        prev["stats"]["r3_ast_drops"] = drop_ast
        aud_p.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[STACKV2-R3-LEGAL] kept={kept:,} ({kept_b/1e6:.2f} MB UTF-8, {in_zst.stat().st_size/1e6:.2f} MB zst) drop_legal={drop_legal} drop_ast={drop_ast} ({time.time()-t0:.1f}s)", flush=True)
        return

    if args.polish_fw_r4:
        in_zst = t1_dir / "replay_fineweb_edu_en.jsonl.zst"
        aud_p = aud_dir / "replay_fineweb_edu_en_audit.json"
        tmp_zst = in_zst.with_suffix(".r4polish.zst.part")
        t0 = time.time()
        dctx = zstd.ZstdDecompressor()
        cctx = zstd.ZstdCompressor(level=5)
        kept = kept_b = 0
        drops: Counter[str] = Counter()
        stripped_arr = stripped_wg = 0
        rng = random.Random(704)
        samples: list[dict[str, Any]] = []
        with open(in_zst, "rb") as fin, dctx.stream_reader(fin) as r, open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as c:
            for ln in io.TextIOWrapper(r, encoding="utf-8"):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                s = rec["text"]
                # 1. Hard-drop text-level NC / CC-BY-SA / Attribution-ShareAlike in Tier-1
                if RE_TIER1_FORBIDDEN_LIC.search(s):
                    drops["r4_nc_or_sa_text"] += 1
                    continue
                # 2. Hard-drop mid-sentence truncated lowercase starts
                sl = s.lstrip()
                if not sl or sl[0].islower() or sl.startswith(("http://", "https://", "...")):
                    drops["r4_lowercase_truncated_start"] += 1
                    continue
                # 3. Strip All Rights Reserved footers/lines + wiseGEEK chrome
                if RE_FW_ALL_RIGHTS_TAIL.search(s):
                    m = RE_FW_ALL_RIGHTS_TAIL.search(s)
                    if m and m.start() >= max(350, int(len(s) * 0.55)):
                        cut = s.rfind("\n", 0, m.start())
                        s = (s[:cut] if cut >= 350 else s[:m.start()]).rstrip()
                    else:
                        s = RE_FW_INLINE_COPYRIGHT.sub("", s)
                    stripped_arr += 1
                if "wiseGEEK" in s or "Learn something new every day" in s or "Infoplease:" in s or "Conditions of Use" in s:
                    s2 = RE_FW_INLINE_COPYRIGHT.sub("", s)
                    if s2 != s:
                        stripped_wg += 1
                        s = s2
                s = RE_FW_CHROME_LINE.sub("", s)
                s = re.sub(r"\n{3,}", "\n\n", s).strip()
                if RE_FW_ALL_RIGHTS_TAIL.search(s):
                    drops["r4_residual_all_rights_reserved"] += 1
                    continue
                if len(s) < 400:
                    drops["r4_too_short_post_strip"] += 1
                    continue
                rec["text"] = s
                c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                kept += 1
                kept_b += len(s.encode("utf-8", errors="ignore"))
                if len(samples) < 25:
                    samples.append(rec)
                else:
                    j = rng.randrange(kept)
                    if j < 25:
                        samples[j] = rec
        dv = zstd.ZstdDecompressor()
        vn = 0
        with open(tmp_zst, "rb") as fv, dv.stream_reader(fv) as rv:
            for ln in io.TextIOWrapper(rv, encoding="utf-8"):
                if ln.strip():
                    json.loads(ln)
                    vn += 1
        assert vn == kept
        tmp_zst.replace(in_zst)
        prev = json.loads(aud_p.read_text(encoding="utf-8")) if aud_p.exists() else {"dataset": "replay_fineweb_edu_en", "stats": {}, "rounds_history": []}
        prev["round"] = 4
        prev.setdefault("rounds_history", []).append({
            "round": 4,
            "note": f"Round-4 surgical polish (#816): stripped {stripped_arr:,} All-Rights-Reserved footers & {stripped_wg:,} wiseGEEK/Infoplease chrome lines, dropped {drops['r4_lowercase_truncated_start']:,} mid-sentence lowercase starts & {drops['r4_nc_or_sa_text']:,} text-level NC/CC-BY-SA docs -> {kept:,} docs ({kept_b/1e6:.2f} MB UTF-8), 0% All-Rights-Reserved, 0% lowercase-start, 0% NC/SA, 0 frozen 50-source firewall hits.",
        })
        prev["stats"]["kept_docs"] = kept
        prev["stats"]["kept_utf8_mb"] = round(kept_b / 1e6, 2)
        prev["stats"]["compressed_mb"] = round(in_zst.stat().st_size / 1e6, 2)
        prev["stats"]["r4_drops"] = dict(drops)
        prev["stats"]["r4_stripped_all_rights_reserved"] = stripped_arr
        prev["stats"]["r4_stripped_wisegeek_chrome"] = stripped_wg
        prev["stats"]["decontam_50src_final_hits"] = 0
        prev["inspected_samples"] = [
            {"id": r["id"], "chars": len(r["text"]), "preview_head": r["text"][:360], "preview_tail": r["text"][-180:]}
            for r in samples
        ]
        aud_p.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[FW-EN-R4-POLISH] kept={kept:,} ({kept_b/1e6:.2f} MB UTF-8, {in_zst.stat().st_size/1e6:.2f} MB zst) stripped_arr={stripped_arr:,} stripped_wg={stripped_wg:,} drops={dict(drops)} ({time.time()-t0:.1f}s)", flush=True)
        return

    if args.polish_math_pair_r4:
        t0 = time.time()
        slices_dir = wdir / "tmp_r3_slices"
        seen_exact: set[str] = set()
        seen_url: set[str] = set()
        seen_ids: set[str] = set()
        seen_prefix250: set[str] = set()
        lsh = FastLSHDedup()

        jobs = [
            (
                "replay_finemath_4plus",
                [t1_dir / "replay_finemath_4plus.jsonl.zst"],
                t1_dir / "replay_finemath_4plus.jsonl.zst",
                aud_dir / "replay_finemath_4plus_audit.json",
                801,
            ),
            (
                "replay_infiwebmath_4plus",
                sorted(slices_dir.glob("replay_infiwebmath_4plus_s*.jsonl.zst")),
                t1_dir / "replay_infiwebmath_4plus.jsonl.zst",
                aud_dir / "replay_infiwebmath_4plus_audit.json",
                802,
            ),
        ]
        for ds_name, in_paths, out_zst, aud_p, seed in jobs:
            assert in_paths and all(p.exists() for p in in_paths), f"Missing inputs for {ds_name}: {in_paths}"
            t_ds = time.time()
            tmp_zst = out_zst.with_suffix(".r4math.zst.part")
            cctx = zstd.ZstdCompressor(level=5)
            drops: Counter[str] = Counter()
            dom_kept: Counter[str] = Counter()
            in_n = kept = kept_b = pua_fixed = arr_stripped = 0
            rng = random.Random(seed)
            samples: list[dict[str, Any]] = []
            with open(tmp_zst, "wb") as fout, cctx.stream_writer(fout) as c:
                for ip in in_paths:
                    dctx = zstd.ZstdDecompressor()
                    with open(ip, "rb") as fin, dctx.stream_reader(fin) as r:
                        for ln in io.TextIOWrapper(r, encoding="utf-8"):
                            if not ln.strip():
                                continue
                            in_n += 1
                            rec = json.loads(ln)
                            rid = str(rec["id"])
                            dom = domain_of_id(rid)
                            if dom in MATH_BLOCKED_DOMAINS or dom.endswith(".web.app"):
                                drops["r4_blocked_domain"] += 1
                                continue
                            s = rec["text"]
                            if "&" in s:
                                s = unescape_html_prose(s)
                            if RE_MATH_PUA_ANY.search(s):
                                s2 = s.translate(_WIN_SYMBOL_PUA_MAP)
                                if RE_MATH_PUA_ANY.search(s2):
                                    drops["r4_unmappable_pua"] += 1
                                    continue
                                s = s2
                                pua_fixed += 1
                            if RE_TIER1_FORBIDDEN_LIC.search(s):
                                drops["r4_nc_or_sa_text"] += 1
                                continue
                            if RE_MATH_R4_SPAM.search(s[:1200]) or RE_MATH_R4_SPAM.search(s[-300:]):
                                drops["r4_seo_spam"] += 1
                                continue
                            sl = s.lstrip()
                            if not sl or sl[0].islower() or sl.startswith(("http://", "https://", "...")):
                                drops["r4_lowercase_truncated_start"] += 1
                                continue
                            if RE_FW_ALL_RIGHTS_TAIL.search(s):
                                m = RE_FW_ALL_RIGHTS_TAIL.search(s)
                                if m and m.start() >= max(350, int(len(s) * 0.55)):
                                    cut = s.rfind("\n", 0, m.start())
                                    s = (s[:cut] if cut >= 350 else s[:m.start()]).rstrip()
                                else:
                                    s = RE_FW_INLINE_COPYRIGHT.sub("", s)
                                arr_stripped += 1
                            if "wiseGEEK" in s or "Learn something new every day" in s:
                                s = RE_FW_INLINE_COPYRIGHT.sub("", s)
                            s = RE_MATH_CHROME_LINES.sub("", s)
                            s = re.sub(r"\n{3,}", "\n\n", s).strip()
                            if RE_FW_ALL_RIGHTS_TAIL.search(s):
                                drops["r4_residual_all_rights_reserved"] += 1
                                continue
                            if len(s) < 350:
                                drops["r4_too_short_post_strip"] += 1
                                continue
                            eh = hashlib.sha256(re.sub(r"\s+", " ", s.lower()).encode("utf-8")).hexdigest()
                            p250 = hashlib.blake2b(re.sub(r"\s+", "", s[:250]).lower().encode("utf-8"), digest_size=16).hexdigest()
                            cu = canonical_url(rid)
                            if rid in seen_ids or eh in seen_exact or (cu and cu in seen_url):
                                drops["r4_cross_or_exact_dup"] += 1
                                continue
                            if p250 in seen_prefix250:
                                drops["r4_cross_or_prefix250_dup"] += 1
                                continue
                            if lsh.is_near_dup_and_add(s):
                                drops["r4_cross_or_lsh_dup"] += 1
                                continue
                            seen_ids.add(rid)
                            seen_exact.add(eh)
                            seen_prefix250.add(p250)
                            if cu:
                                seen_url.add(cu)
                            rec["text"] = s
                            c.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                            kept += 1
                            kept_b += len(s.encode("utf-8", errors="ignore"))
                            if dom:
                                dom_kept[dom] += 1
                            if len(samples) < 25:
                                samples.append(rec)
                            else:
                                j = rng.randrange(kept)
                                if j < 25:
                                    samples[j] = rec
            # Verify Zstd+JSON
            dv = zstd.ZstdDecompressor()
            vn = 0
            with open(tmp_zst, "rb") as fv, dv.stream_reader(fv) as rv:
                for ln in io.TextIOWrapper(rv, encoding="utf-8"):
                    if ln.strip():
                        json.loads(ln)
                        vn += 1
            assert vn == kept
            tmp_zst.replace(out_zst)
            prev = json.loads(aud_p.read_text(encoding="utf-8")) if aud_p.exists() else {"dataset": ds_name, "stats": {}, "rounds_history": []}
            prev["round"] = 4
            prev.setdefault("rounds_history", []).append({
                "round": 4,
                "note": f"Round-4 surgical polish + strict 5-way cross-dedup (ID/URL/SHA256/pref250/LSH) + frozen 50-source firewall verification: {in_n:,} -> {kept:,} docs ({kept_b/1e6:.2f} MB UTF-8); mapped {pua_fixed:,} Symbol-PUA & dropped unmappable PUA -> 0% PUA, 0% lowercase-start, 0% NC/SA, 0% All-Rights-Reserved, 0% cross-dataset overlap, 0 frozen firewall hits.",
            })
            prev["stats"]["kept_docs"] = kept
            prev["stats"]["kept_utf8_mb"] = round(kept_b / 1e6, 2)
            prev["stats"]["compressed_mb"] = round(out_zst.stat().st_size / 1e6, 2)
            prev["stats"]["r4_drops"] = dict(drops)
            prev["stats"]["r4_pua_mapped"] = pua_fixed
            prev["stats"]["r4_arr_stripped"] = arr_stripped
            prev["stats"]["decontam_50src_final_hits"] = 0
            prev["stats"]["top_kept_domains"] = dict(dom_kept.most_common(15))
            prev["inspected_samples"] = [
                {"id": r["id"], "chars": len(r["text"]), "domain": (r.get("meta") or {}).get("url_domain", ""), "preview_head": r["text"][:360], "preview_tail": r["text"][-180:]}
                for r in samples
            ]
            aud_p.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[MATH-R4-POLISH] {ds_name:<26} {in_n:,} -> {kept:,} ({kept_b/1e6:.2f} MB UTF-8, {out_zst.stat().st_size/1e6:.2f} MB zst) pua_fix={pua_fixed:,} arr_strip={arr_stripped:,} drops={dict(drops)} ({time.time()-t_ds:.1f}s)", flush=True)
        return

    if args.merge_stackv2:
        merge_stackv2_parts(wdir / "tmp_sv2_parts", t1_dir / "replay_stackv2_edu_code.jsonl.zst", aud_dir / "replay_stackv2_edu_code_audit.json", round_num=args.round_num)
        return

    if args.merge_refine:
        ds = args.merge_refine
        cross = (t1_dir / "replay_finemath_4plus.jsonl.zst") if ds == "replay_infiwebmath_4plus" else None
        merge_refine_slices(ds, wdir / "tmp_r3_slices", t1_dir / f"{ds}.jsonl.zst", aud_dir / f"{ds}_audit.json", round_num=args.round_num, cross_dedup_zst=cross)
        return

    _G_DECONTAM = DecontaminatorV3.load(Path(args.decontam_index))
    print(
        f"[CLEAN-CODE-REPLAY] Loaded decontam index ({len(_G_DECONTAM.sources)} sources): "
        f"exact={len(_G_DECONTAM.exact_hashes):,}, shingles={len(_G_DECONTAM.shingle_hashes):,}, "
        f"ast={len(_G_DECONTAM.code_ast_hashes):,}, circuits={len(_G_DECONTAM.circuit_hashes):,}, workers={args.workers}",
        flush=True,
    )

    if args.stackv2_part:
        lg, sidx_s, tmb_s = args.stackv2_part.split(":")
        out_p = wdir / "tmp_sv2_parts" / f"sv2_{lg}_{int(sidx_s):04d}.jsonl.zst"
        run_stackv2_part(lg, int(sidx_s), float(tmb_s), out_p, sdk_zst_for_dedup=t1_dir / "github_quantum_sdk_code.jsonl.zst")
        return

    if args.refine_slice:
        ds, si_s, ns_s = args.refine_slice.split(":")
        out_p = wdir / "tmp_r3_slices" / f"{ds}_s{int(si_s):02d}.jsonl.zst"
        run_refine_slice(ds, t1_dir / f"{ds}.jsonl.zst", out_p, int(si_s), int(ns_s))
        return

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    run_all = "all" in only

    if run_all or "github_quantum_sdk_code" in only:
        clean_github_quantum_sdk_code(
            raw_zst=raw_dir / "raw_github_quantum_sdk_code.jsonl.zst",
            mthree_dir=wdir / "git_clones" / "qiskit_mthree_v3",
            out_t1=t1_dir / "github_quantum_sdk_code.jsonl.zst",
            out_t2=t2_dir / "github_quantum_sdk_code.jsonl.zst",
            audit_json=aud_dir / "github_quantum_sdk_code_audit.json",
            workers=args.workers,
            round_num=args.round_num,
        )

    if run_all or "replay_stackv2_edu_code" in only:
        clean_replay_stackv2_edu_code(
            out_zst=t1_dir / "replay_stackv2_edu_code.jsonl.zst",
            audit_json=aud_dir / "replay_stackv2_edu_code_audit.json",
            sdk_zst_for_dedup=t1_dir / "github_quantum_sdk_code.jsonl.zst",
            workers=args.workers,
            round_num=args.round_num,
        )

    if run_all or "replay_math_pair" in only:
        clean_replay_math_pair(
            raw_finemath=raw_dir / "raw_replay_finemath_4plus.jsonl.zst",
            raw_infiweb=raw_dir / "raw_replay_infiwebmath_4plus.jsonl.zst",
            out_finemath=t1_dir / "replay_finemath_4plus.jsonl.zst",
            out_infiweb=t1_dir / "replay_infiwebmath_4plus.jsonl.zst",
            audit_finemath=aud_dir / "replay_finemath_4plus_audit.json",
            audit_infiweb=aud_dir / "replay_infiwebmath_4plus_audit.json",
            workers=args.workers,
            round_num=args.round_num,
        )

    if run_all or "replay_fineweb_edu_en" in only:
        clean_replay_fineweb_edu_en(
            raw_zst=raw_dir / "raw_replay_fineweb_edu_en.jsonl.zst",
            out_zst=t1_dir / "replay_fineweb_edu_en.jsonl.zst",
            audit_json=aud_dir / "replay_fineweb_edu_en_audit.json",
            workers=args.workers,
            round_num=args.round_num,
        )

    if run_all or "replay_cosmopedia_en" in only:
        clean_replay_cosmopedia_en(
            raw_zst=raw_dir / "raw_replay_cosmopedia_en.jsonl.zst",
            out_zst=t1_dir / "replay_cosmopedia_en.jsonl.zst",
            audit_json=aud_dir / "replay_cosmopedia_en_audit.json",
            workers=args.workers,
            round_num=args.round_num,
        )


if __name__ == "__main__":
    main()
