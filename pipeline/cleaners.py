"""Domain-aware cleaners & parsers for AI4S corpora (code, notebooks, OpenQASM, docs, structured data).

All cleaners are pure Python 3.9+ stdlib-first and return schema-compliant unified records
alongside structured rejection logs for auditability.
"""

from __future__ import annotations

import csv
import html
import io
import json
import os
import pickle
import pickletools
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .common import (
    SourceConfig,
    build_record,
    detect_git_commit,
    detect_git_commit_for_path,
    load_raw_provenance_commits,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)

# ---------------------------------------------------------------------------
# Text / Unicode hygiene, mojibake detection, secret & PII scanning
# ---------------------------------------------------------------------------

# Control chars to strip: C0 except \t (0x09), \n (0x0A), plus DEL (0x7F) and C1 (0x80-0x9F)
_RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")
_RE_VERTICAL_WS = re.compile(r"[\x0b\x0c]")
_RE_MOJIBAKE_PATTERNS = re.compile(
    r"(?:Ã[\x80-\xbf]|â€[™œ\x9d\x93\x94¦¢]|Â[\xa0-\xbf]|Ã—|Ã·|ï»¿|ðŸ[\x80-\xbf])"
)

_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{36,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    (
        "private_key_pem",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----[\s\S]+?"
            r"-----END (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"
        ),
    ),
    (
        "generic_token_assignment",
        re.compile(
            r"(?i)\b(?:ibm_quantum_token|qiskit_ibm_token|api[_-]?key|secret[_-]?key|access[_-]?token)"
            r"\s*[:=]\s*['\"]([A-Za-z0-9_./-]{24,})['\"]"
        ),
    ),
)

_RE_EMAIL = re.compile(
    r"\b[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,24}\b"
)
_BENIGN_EMAIL_DOMAINS = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "test.com",
        "localhost.localdomain",
        "users.noreply.github.com",
    }
)


def is_likely_binary(raw_bytes: bytes) -> bool:
    """Detect binary payloads by NUL byte presence or high non-text byte density."""
    if not raw_bytes:
        return False
    sample = raw_bytes[:8192]
    if b"\x00" in sample:
        return True
    # Check UTF-8 decodability first (valid UTF-8 CJK/math text has many high bytes)
    try:
        decoded = sample.decode("utf-8")
        ctrl = sum(1 for ch in decoded if ord(ch) < 32 and ch not in "\t\n\r\f\v")
        return (ctrl / max(1, len(decoded))) > 0.05
    except UnicodeDecodeError:
        # Count non-printable ASCII bytes if not valid UTF-8
        non_text = sum(
            1 for b in sample if b < 9 or (13 < b < 32) or b == 127 or b >= 128
        )
        return (non_text / len(sample)) > 0.30


def decode_utf8_safe(raw_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
    """Decode bytes as UTF-8 (with BOM handling); reject undecodable binary blobs."""
    if is_likely_binary(raw_bytes):
        return None, "binary_content"
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return raw_bytes.decode(enc), None
        except UnicodeDecodeError:
            continue
    # Fallback decode with replacement only if replacement density stays tiny
    decoded = raw_bytes.decode("utf-8", errors="replace")
    repl_ratio = decoded.count("\ufffd") / max(1, len(decoded))
    if repl_ratio > 0.02:
        return None, "invalid_utf8_encoding"
    return decoded, None


def detect_mojibake(text: str) -> Tuple[bool, float]:
    """Detect Unicode replacement chars and UTF-8-as-Latin1 mojibake sequences."""
    if not text:
        return False, 0.0
    length = len(text)
    repl_count = text.count("\ufffd")
    pattern_hits = len(_RE_MOJIBAKE_PATTERNS.findall(text))
    score = min(1.0, (repl_count * 5.0 + pattern_hits * 3.0) / max(1.0, length))
    has_mojibake = (repl_count >= 3) or (pattern_hits >= 3) or (score >= 0.015)
    return has_mojibake, round(score, 6)


def scan_and_scrub_secrets(
    text: str,
    *,
    scrub_secrets: bool = True,
    scrub_emails: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Scan text for leaked credentials and emails; optionally redact secrets in-place."""
    secret_types: List[str] = []
    scrubbed = False
    out = text

    for stype, pattern in _SECRET_PATTERNS:
        if pattern.search(out):
            secret_types.append(stype)
            if scrub_secrets:
                if stype == "generic_token_assignment":
                    out = pattern.sub(
                        lambda m: m.group(0).replace(m.group(1), f"[REDACTED_{stype.upper()}]"),
                        out,
                    )
                else:
                    out = pattern.sub(f"[REDACTED_{stype.upper()}]", out)
                scrubbed = True

    email_matches = _RE_EMAIL.findall(out)
    real_emails = [
        em for em in email_matches if em.rsplit("@", 1)[-1].lower() not in _BENIGN_EMAIL_DOMAINS
    ]
    if scrub_emails and real_emails:
        for em in set(real_emails):
            out = out.replace(em, "[REDACTED_EMAIL]")
        scrubbed = True

    info = {
        "has_secret_match": bool(secret_types),
        "secret_types": sorted(set(secret_types)),
        "scrubbed_secrets": scrubbed,
        "pii_email_count": len(real_emails),
    }
    return out, info


def clean_text_hygiene(
    text: str,
    *,
    scrub_secrets: bool = True,
    scrub_emails: bool = False,
    collapse_blank_lines: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Apply Unicode NFC, control-char removal, LF normalization, mojibake & secret checks."""
    cleaned = text.lstrip("\ufeff")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _RE_VERTICAL_WS.sub("\n", cleaned)
    cleaned = _RE_CONTROL_CHARS.sub("", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    # Trim trailing spaces on each line while preserving indentation
    cleaned = "\n".join(line.rstrip(" \t") for line in cleaned.split("\n"))
    if collapse_blank_lines:
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip("\n")

    has_mojibake, mojibake_score = detect_mojibake(cleaned)
    cleaned, secret_info = scan_and_scrub_secrets(
        cleaned, scrub_secrets=scrub_secrets, scrub_emails=scrub_emails
    )

    lines = cleaned.split("\n") if cleaned else []
    line_count = max(1, len(lines)) if cleaned else 0
    line_lengths = [len(ln) for ln in lines] if lines else [0]
    total_chars = len(cleaned)
    ws_chars = sum(1 for ch in cleaned if ch.isspace())
    alnum_chars = sum(1 for ch in cleaned if ch.isalnum())

    signals: Dict[str, Any] = {
        "line_count": line_count,
        "avg_line_length": round(sum(line_lengths) / max(1, len(line_lengths)), 2),
        "max_line_length": max(line_lengths) if line_lengths else 0,
        "whitespace_ratio": round(ws_chars / max(1, total_chars), 4),
        "alnum_ratio": round(alnum_chars / max(1, total_chars), 4),
        "has_mojibake": has_mojibake,
        "mojibake_score": mojibake_score,
        **secret_info,
    }
    return cleaned, signals


# ---------------------------------------------------------------------------
# OpenQASM 2.0 / 3.0 circuit parser & cleaner
# ---------------------------------------------------------------------------

_RE_QASM_HEADER = re.compile(r"^OPENQASM\s+(\d+(?:\.\d+)?)\s*;$")
_RE_QASM2_QREG = re.compile(r"^qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;$")
_RE_QASM2_CREG = re.compile(r"^creg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;$")
_RE_QASM3_QUBIT_ARR = re.compile(
    r"^qubit\s*\[\s*(\d+)\s*\]\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$"
)
_RE_QASM3_QUBIT_SINGLE = re.compile(r"^qubit\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_RE_QASM3_BIT_ARR = re.compile(
    r"^bit\s*\[\s*(\d+)\s*\]\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$"
)
_RE_QASM3_BIT_SINGLE = re.compile(r"^bit\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_RE_QASM_INCLUDE = re.compile(r'^include\s+"[^"]+"\s*;$')
_RE_QASM_GATE_DEF = re.compile(r"^gate\s+([A-Za-z_][A-Za-z0-9_]*)")
_RE_QASM_OPAQUE_DEF = re.compile(r"^opaque\s+([A-Za-z_][A-Za-z0-9_]*)")
_RE_QASM_MEASURE2 = re.compile(r"^measure\s+(.+?)\s*->\s*(.+?)\s*;$")
_RE_QASM_MEASURE3 = re.compile(r"^(.+?)\s*=\s*measure\s+(.+?)\s*;$")
_RE_QASM_RESET = re.compile(r"^reset\s+(.+?)\s*;$")
_RE_QASM_BARRIER = re.compile(r"^barrier(?:\s+(.*?))?\s*;$")
_RE_QASM_DELAY = re.compile(r"^delay\s*\[[^\]]+\]\s*(.+?)\s*;$")
_RE_QASM_IDENT_START = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)")
_RE_QASM_QARG_INDEXED = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$")
_RE_QASM_QARG_PHYS = re.compile(r"^\$(\d+)$")
_RE_QASM_QARG_IDENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)$")


def _consume_balanced_parens(text: str, open_idx: int) -> Optional[int]:
    """Return index right after the matching `)` for `text[open_idx] == '('`, or None if unbalanced."""
    if open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def strip_balanced_paren_args(text: str) -> str:
    """Replace every top-level `(...)` (including nested parens like `ry(2*acos(sqrt(1/3)))`) with `()`."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "(":
            end = _consume_balanced_parens(text, i)
            if end is not None:
                out.append("()")
                i = end
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _match_qasm_if(stmt: str) -> Optional[Tuple[str, str]]:
    """Match `if (<balanced cond>) <inner_op>` supporting nested parentheses in condition."""
    m = re.match(r"^if\s*\(", stmt)
    if not m:
        return None
    open_idx = m.end() - 1
    close_after = _consume_balanced_parens(stmt, open_idx)
    if close_after is None:
        return None
    cond = stmt[open_idx + 1 : close_after - 1].strip()
    rest = stmt[close_after:].strip()
    if not cond or not rest:
        return None
    return cond, rest


def _consume_qasm_modifiers(stmt: str) -> Tuple[str, str]:
    """Consume one or more QASM 3.0 gate modifiers (`inv @`, `pow(...) @`, `ctrl(...) @`, `negctrl(...) @`)."""
    mods: List[str] = []
    pos = 0
    n = len(stmt)
    while pos < n:
        while pos < n and stmt[pos].isspace():
            pos += 1
        m = re.match(r"(inv|pow|ctrl|negctrl)\b", stmt[pos:])
        if not m:
            break
        mod_name = m.group(1)
        cursor = pos + m.end()
        while cursor < n and stmt[cursor].isspace():
            cursor += 1
        arg_str = ""
        if cursor < n and stmt[cursor] == "(":
            if mod_name == "inv":
                break
            end_p = _consume_balanced_parens(stmt, cursor)
            if end_p is None:
                break
            arg_str = re.sub(r"\s+", "", stmt[cursor:end_p])
            cursor = end_p
            while cursor < n and stmt[cursor].isspace():
                cursor += 1
        elif mod_name == "pow":
            break
        if cursor < n and stmt[cursor] == "@":
            mods.append(f"{mod_name}{arg_str}@")
            pos = cursor + 1
            continue
        break
    return "".join(mods), stmt[pos:].strip()


def _match_qasm_gate_call(stmt: str) -> Optional[Tuple[str, Optional[str], str]]:
    """Parse `<gate_name>(<balanced params>)? <qargs>;` supporting nested paren expressions."""
    if not stmt.endswith(";"):
        return None
    body = stmt[:-1].rstrip()
    m = _RE_QASM_IDENT_START.match(body)
    if not m:
        return None
    gate_name = m.group(1)
    pos = m.end()
    n = len(body)
    while pos < n and body[pos].isspace():
        pos += 1
    had_space = pos > m.end()
    params: Optional[str] = None
    if pos < n and body[pos] == "(":
        end_p = _consume_balanced_parens(body, pos)
        if end_p is None:
            return None
        params = body[pos + 1 : end_p - 1].strip()
        pos = end_p
    # Require whitespace separator between gate name and qubit operands when unparameterized
    if pos >= n:
        return None
    if params is None and not had_space:
        return None
    qargs_str = body[pos:].strip()
    if not qargs_str:
        return None
    return gate_name, params, qargs_str

_QASM_DECLARATION_PREFIXES = (
    "const ",
    "input ",
    "output ",
    "int",
    "uint",
    "float",
    "angle",
    "bool",
    "complex",
    "array",
    "duration",
    "stretch",
    "extern ",
    "def ",
    "defcal",
    "cal ",
    "cal{",
    "pragma ",
    "#pragma ",
    "let ",
    "box",
    "for ",
    "while ",
    "switch ",
    "return",
    "break;",
    "continue;",
    "end;",
)


def _strip_qasm_comments(source: str) -> Tuple[str, List[str]]:
    """Remove // line comments and /* ... */ block comments while respecting strings."""
    errors: List[str] = []
    out: List[str] = []
    i = 0
    n = len(source)
    in_string: Optional[str] = None

    while i < n:
        ch = source[i]
        if in_string is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue

        if ch in ('"', "'"):
            in_string = ch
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
                errors.append("unclosed_block_comment")
                break
            # Preserve newline count minimally as space
            out.append(" ")
            i = end + 2
            continue

        out.append(ch)
        i += 1

    if in_string is not None:
        errors.append("unclosed_string_literal")

    return "".join(out), errors


def _check_balanced_delimiters(source: str) -> List[str]:
    """Verify balanced {}, [], () outside string literals."""
    errors: List[str] = []
    stack: List[str] = []
    pairs = {"}": "{", "]": "[", ")": "("}
    in_string: Optional[str] = None
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]
        if in_string is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_string = ch
        elif ch in "{[(":
            stack.append(ch)
        elif ch in "}])":
            if not stack or stack[-1] != pairs[ch]:
                errors.append(f"unmatched_delimiter:{ch}")
                return errors
            stack.pop()
        i += 1

    if stack:
        errors.append(f"unclosed_delimiter:{stack[-1]}")
    return errors


def _split_qasm_statements(source: str) -> Tuple[List[str], List[str]]:
    """Split comment-stripped OpenQASM into top-level statements preserving { ... } blocks."""
    stmts: List[str] = []
    errors: List[str] = []
    buf: List[str] = []
    brace_depth = 0
    paren_depth = 0
    in_string: Optional[str] = None
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]
        if in_string is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(source[i + 1])
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue

        if ch in ('"', "'"):
            in_string = ch
            buf.append(ch)
        elif ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth -= 1
            buf.append(ch)
            if brace_depth == 0:
                stmt = "".join(buf).strip()
                if stmt:
                    stmts.append(stmt)
                buf = []
        elif ch == ";" and brace_depth == 0 and paren_depth == 0:
            buf.append(ch)
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1

    trailing = "".join(buf).strip()
    if trailing:
        # Handle pragma lines without trailing semicolon in QASM 3
        if trailing.startswith(("#pragma", "pragma ")):
            stmts.append(trailing)
        else:
            errors.append(f"unterminated_statement:{trailing[:60]}")
    return stmts, errors


def _canonicalize_qasm_stmt(stmt: str) -> str:
    """Normalize internal whitespace in an OpenQASM statement."""
    if "{" in stmt and stmt.endswith("}"):
        header, body = stmt.split("{", 1)
        inner = body[:-1].strip()
        header_norm = re.sub(r"\s+", " ", header).strip()
        inner_stmts, _ = _split_qasm_statements(inner)
        if inner_stmts:
            formatted_inner = "\n".join(
                "  " + re.sub(r"\s+", " ", s).strip() for s in inner_stmts
            )
            return f"{header_norm} {{\n{formatted_inner}\n}}"
        return f"{header_norm} {{}}"
    return re.sub(r"\s+", " ", stmt).strip()


def _resolve_qarg(
    arg_str: str,
    qregs: Dict[str, int],
    phys_qubits: Set[str],
) -> Tuple[List[str], Optional[str]]:
    """Resolve a QASM qubit argument (q[0], q, $2) into concrete qubit names."""
    token = arg_str.strip()
    m_idx = _RE_QASM_QARG_INDEXED.match(token)
    if m_idx:
        reg, idx_s = m_idx.group(1), m_idx.group(2)
        idx = int(idx_s)
        if reg not in qregs:
            return [], f"undeclared_qreg:{reg}"
        if idx >= qregs[reg]:
            return [], f"qreg_index_out_of_bounds:{reg}[{idx}]"
        return [f"{reg}[{idx}]"], None

    m_phys = _RE_QASM_QARG_PHYS.match(token)
    if m_phys:
        name = f"${m_phys.group(1)}"
        phys_qubits.add(name)
        return [name], None

    m_ident = _RE_QASM_QARG_IDENT.match(token)
    if m_ident:
        reg = m_ident.group(1)
        if reg not in qregs:
            return [], f"undeclared_qreg:{reg}"
        size = qregs[reg]
        return [f"{reg}[{i}]" for i in range(size)], None

    return [], f"invalid_qarg:{token}"


def parse_qasm(source: str, *, strip_comments: bool = True) -> Tuple[str, Dict[str, Any]]:
    """Parse, validate, and canonicalize OpenQASM 2.0 / 3.0 circuits.

    Extracts qasm_version, num_qubits, num_clbits, gate_counts, two_qubit_gates,
    multi_qubit_gates, idle_qubits, has_idle_qubits, is_empty_circuit, has_measurements,
    syntax_valid, and syntax_errors.
    """
    cleaned_raw, _ = clean_text_hygiene(source, scrub_secrets=False, scrub_emails=False)
    no_comments, comment_errors = _strip_qasm_comments(cleaned_raw)
    delim_errors = _check_balanced_delimiters(no_comments)
    stmts, split_errors = _split_qasm_statements(no_comments)

    errors: List[str] = list(comment_errors) + list(delim_errors) + list(split_errors)
    qasm_version = "unknown"
    qregs: Dict[str, int] = {}
    cregs: Dict[str, int] = {}
    phys_qubits: Set[str] = set()
    active_qubits: Set[str] = set()
    custom_gates: Set[str] = set()
    gate_counts: Dict[str, int] = {}
    total_gates = 0
    two_qubit_gates = 0
    multi_qubit_gates = 0
    has_measurements = False

    if not stmts:
        errors.append("empty_source")
    else:
        m_hdr = _RE_QASM_HEADER.match(re.sub(r"\s+", " ", stmts[0]).strip())
        if not m_hdr:
            errors.append("missing_or_invalid_openqasm_header")
        else:
            qasm_version = m_hdr.group(1)
            if not (qasm_version.startswith("2") or qasm_version.startswith("3")):
                errors.append(f"unsupported_qasm_version:{qasm_version}")

    def _process_op_stmt(stmt_norm: str) -> None:
        nonlocal total_gates, two_qubit_gates, multi_qubit_gates, has_measurements

        # Unwrap conditional `if (...) <op>;` (supports nested parens)
        m_if = _match_qasm_if(stmt_norm)
        if m_if is not None:
            inner_op = m_if[1].strip()
            if inner_op.startswith("{") and inner_op.endswith("}"):
                inner_stmts, inner_errs = _split_qasm_statements(inner_op[1:-1])
                errors.extend(inner_errs)
                for s in inner_stmts:
                    _process_op_stmt(re.sub(r"\s+", " ", s).strip())
            else:
                _process_op_stmt(inner_op)
            return

        # Measurements (QASM 2.0 & 3.0)
        m_meas2 = _RE_QASM_MEASURE2.match(stmt_norm)
        if m_meas2:
            has_measurements = True
            qlist, err = _resolve_qarg(m_meas2.group(1), qregs, phys_qubits)
            if err:
                errors.append(err)
            else:
                active_qubits.update(qlist)
            return

        m_meas3 = _RE_QASM_MEASURE3.match(stmt_norm)
        if m_meas3:
            has_measurements = True
            qlist, err = _resolve_qarg(m_meas3.group(2), qregs, phys_qubits)
            if err:
                errors.append(err)
            else:
                active_qubits.update(qlist)
            return

        # Reset
        m_reset = _RE_QASM_RESET.match(stmt_norm)
        if m_reset:
            qlist, err = _resolve_qarg(m_reset.group(1), qregs, phys_qubits)
            if err:
                errors.append(err)
            else:
                active_qubits.update(qlist)
            return

        # Barrier (does NOT mark qubits active or count as gate)
        m_bar = _RE_QASM_BARRIER.match(stmt_norm)
        if m_bar:
            arg_part = (m_bar.group(1) or "").strip()
            if arg_part:
                for tok in arg_part.split(","):
                    _, err = _resolve_qarg(tok, qregs, phys_qubits)
                    if err:
                        errors.append(err)
            return

        # Delay
        m_delay = _RE_QASM_DELAY.match(stmt_norm)
        if m_delay:
            for tok in m_delay.group(1).split(","):
                qlist, err = _resolve_qarg(tok, qregs, phys_qubits)
                if err:
                    errors.append(err)
                else:
                    active_qubits.update(qlist)
            return

        # Skip QASM 3.0 classical/control declarations & assignments
        lower = stmt_norm.lower()
        if any(lower.startswith(pref) for pref in _QASM_DECLARATION_PREFIXES):
            # If it's a control loop with a body block, scan ops inside conservatively
            if lower.startswith(("for ", "while ", "box")) and "{" in stmt_norm and stmt_norm.endswith("}"):
                body = stmt_norm.split("{", 1)[1][:-1]
                sub_stmts, _ = _split_qasm_statements(body)
                for s in sub_stmts:
                    _process_op_stmt(re.sub(r"\s+", " ", s).strip())
            return

        # Classical assignment in QASM 3 (e.g. `c[0] = 1;`)
        if "=" in stmt_norm and not stmt_norm.startswith("gate "):
            lhs = stmt_norm.split("=", 1)[0].strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]+\])?$", lhs):
                return

        # Strip optional QASM 3 gate modifiers (ctrl @, inv @, pow(...) @, negctrl @)
        mod_prefix, rest = _consume_qasm_modifiers(stmt_norm)

        m_gate = _match_qasm_gate_call(rest)
        if m_gate is None:
            errors.append(f"unrecognized_statement:{stmt_norm[:60]}")
            return

        gate_name = m_gate[0]
        if mod_prefix:
            gate_name = f"{mod_prefix}{gate_name}"
        raw_qargs = [a.strip() for a in m_gate[2].split(",") if a.strip()]
        if not raw_qargs:
            errors.append(f"missing_gate_operands:{stmt_norm[:60]}")
            return

        resolved_groups: List[List[str]] = []
        for qarg in raw_qargs:
            qlist, err = _resolve_qarg(qarg, qregs, phys_qubits)
            if err:
                errors.append(err)
                return
            resolved_groups.append(qlist)

        # Broadcast register operands cleanly (e.g. `h q;` or `cx q, r;`)
        max_len = max(len(g) for g in resolved_groups)
        for g in resolved_groups:
            if len(g) not in (1, max_len):
                errors.append(f"register_broadcast_mismatch:{stmt_norm[:60]}")
                return

        arity = len(resolved_groups)
        for i in range(max_len):
            step_qubits = [g[0] if len(g) == 1 else g[i] for g in resolved_groups]
            if len(set(step_qubits)) != len(step_qubits):
                errors.append(f"duplicate_qubit_in_gate:{stmt_norm[:60]}")
                return
            active_qubits.update(step_qubits)
            gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1
            total_gates += 1
            if arity == 2:
                two_qubit_gates += 1
            if arity >= 2:
                multi_qubit_gates += 1

    for idx, stmt in enumerate(stmts):
        norm = re.sub(r"\s+", " ", stmt).strip()
        if idx == 0 and _RE_QASM_HEADER.match(norm):
            continue
        if _RE_QASM_INCLUDE.match(norm):
            continue

        # Register declarations
        m_q2 = _RE_QASM2_QREG.match(norm)
        if m_q2:
            rname, rsize = m_q2.group(1), int(m_q2.group(2))
            if rsize <= 0:
                errors.append(f"non_positive_qreg_size:{rname}[{rsize}]")
            else:
                qregs[rname] = rsize
            continue

        m_c2 = _RE_QASM2_CREG.match(norm)
        if m_c2:
            rname, rsize = m_c2.group(1), int(m_c2.group(2))
            if rsize <= 0:
                errors.append(f"non_positive_creg_size:{rname}[{rsize}]")
            else:
                cregs[rname] = rsize
            continue

        m_q3a = _RE_QASM3_QUBIT_ARR.match(norm)
        if m_q3a:
            rsize, rname = int(m_q3a.group(1)), m_q3a.group(2)
            if rsize <= 0:
                errors.append(f"non_positive_qubit_size:{rname}[{rsize}]")
            else:
                qregs[rname] = rsize
            continue

        m_q3s = _RE_QASM3_QUBIT_SINGLE.match(norm)
        if m_q3s:
            qregs[m_q3s.group(1)] = 1
            continue

        m_c3a = _RE_QASM3_BIT_ARR.match(norm)
        if m_c3a:
            rsize, rname = int(m_c3a.group(1)), m_c3a.group(2)
            if rsize <= 0:
                errors.append(f"non_positive_bit_size:{rname}[{rsize}]")
            else:
                cregs[rname] = rsize
            continue

        m_c3s = _RE_QASM3_BIT_SINGLE.match(norm)
        if m_c3s:
            cregs[m_c3s.group(1)] = 1
            continue

        # Reject malformed register declarations explicitly
        if re.match(r"^(?:qreg|creg|qubit|bit)\b", norm):
            errors.append(f"malformed_register_declaration:{norm[:60]}")
            continue

        # Custom gate or opaque definitions
        m_gdef = _RE_QASM_GATE_DEF.match(norm)
        if m_gdef:
            if not norm.endswith("}"):
                errors.append(f"malformed_gate_definition:{norm[:60]}")
            else:
                custom_gates.add(m_gdef.group(1))
            continue

        m_odef = _RE_QASM_OPAQUE_DEF.match(norm)
        if m_odef:
            custom_gates.add(m_odef.group(1))
            continue

        _process_op_stmt(norm)

    all_declared_qubits: List[str] = []
    for rname, rsize in qregs.items():
        for i in range(rsize):
            all_declared_qubits.append(f"{rname}[{i}]")
    for pq in sorted(phys_qubits, key=lambda s: int(s[1:])):
        all_declared_qubits.append(pq)

    num_qubits = len(all_declared_qubits)
    num_clbits = sum(cregs.values())
    idle_qubits = [q for q in all_declared_qubits if q not in active_qubits]
    is_empty = (num_qubits == 0) or (total_gates == 0 and not has_measurements)

    if strip_comments and stmts:
        canonical = "\n".join(_canonicalize_qasm_stmt(s) for s in stmts)
    else:
        canonical = cleaned_raw

    qasm_meta: Dict[str, Any] = {
        "qasm_version": qasm_version,
        "num_qubits": num_qubits,
        "num_clbits": num_clbits,
        "total_gates": total_gates,
        "gate_counts": dict(sorted(gate_counts.items())),
        "two_qubit_gates": two_qubit_gates,
        "multi_qubit_gates": multi_qubit_gates,
        "two_qubit_gate_ratio": round(two_qubit_gates / max(1, total_gates), 4) if total_gates else 0.0,
        "idle_qubits": idle_qubits,
        "idle_qubit_count": len(idle_qubits),
        "has_idle_qubits": bool(idle_qubits),
        "is_empty_circuit": is_empty,
        "has_measurements": has_measurements,
        "custom_gates": sorted(custom_gates),
        "syntax_valid": len(errors) == 0,
        "syntax_errors": errors,
    }
    return canonical, qasm_meta


_RE_HOLDOUT_QWALK = re.compile(r"qwalk", re.IGNORECASE)


def clean_qasm_text(
    source: str,
    *,
    cfg: SourceConfig,
    relative_path: str,
    raw_sha256: Optional[str] = None,
    strip_comments: bool = True,
    reject_syntax_errors: bool = True,
    reject_empty: bool = True,
    reject_idle_qubits: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Clean & validate a single OpenQASM circuit into a unified record or rejection dict."""
    # Universal NA-CompBench H01 (`qwalk`) holdout guard across ALL training QASM sources
    if cfg.split_role != "eval_only_isolated":
        header_preview = "\n".join(source.splitlines()[:30])
        if _RE_HOLDOUT_QWALK.search(relative_path) or _RE_HOLDOUT_QWALK.search(header_preview):
            return None, {
                "source_id": cfg.source_id,
                "source_path": relative_path,
                "reason": "holdout_qwalk_h01",
                "details": {"holdout_family": "H01:qwalk"},
            }

    canonical, qasm_meta = parse_qasm(source, strip_comments=strip_comments)

    if reject_syntax_errors and not qasm_meta["syntax_valid"]:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "qasm_syntax_error",
            "details": qasm_meta["syntax_errors"],
        }
    if reject_empty and qasm_meta["is_empty_circuit"]:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "qasm_empty_circuit",
            "details": {"num_qubits": qasm_meta["num_qubits"], "total_gates": qasm_meta["total_gates"]},
        }
    if reject_idle_qubits and qasm_meta["has_idle_qubits"]:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "qasm_idle_qubits",
            "details": {"idle_qubits": qasm_meta["idle_qubits"]},
        }

    cleaned_text, signals = clean_text_hygiene(canonical, scrub_secrets=True, scrub_emails=False)
    if not cleaned_text.strip():
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "empty_after_cleaning",
        }

    signals["qasm_meta"] = qasm_meta
    lang = "openqasm3" if str(qasm_meta["qasm_version"]).startswith("3") else "openqasm2"
    record = build_record(
        source_id=cfg.source_id,
        source_name=cfg.source_name,
        split_role=cfg.split_role,
        domain=cfg.domain,
        subdomain=cfg.subdomain,
        modality="circuit_qasm",
        language=lang,
        license_name=cfg.license,
        stage_tag=cfg.stage_tag,
        text=cleaned_text,
        structured={"qasm_summary": qasm_meta},
        quality_signals=signals,
        lineage={
            "source_url": cfg.source_url,
            "source_path": relative_path,
            "commit": cfg.commit,
            "fetched_at": cfg.fetched_at,
            "raw_sha256": raw_sha256 or sha256_bytes(source.encode("utf-8")),
        },
    )
    return record, None


# ---------------------------------------------------------------------------
# Jupyter Notebook (.ipynb) cleaner
# ---------------------------------------------------------------------------

_RE_BASE64_DATA_URI = re.compile(
    r"data:(?:image|audio|video|application)/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{64,}"
)
_BINARY_MIME_PREFIXES = (
    "image/",
    "audio/",
    "video/",
    "application/pdf",
    "application/vnd.",
    "application/octet-stream",
)


def _join_nb_source(src: Any) -> str:
    if isinstance(src, list):
        return "".join(str(x) for x in src)
    if isinstance(src, str):
        return src
    return ""


def clean_notebook_text(
    raw_json_text: str,
    *,
    cfg: SourceConfig,
    relative_path: str,
    raw_sha256: Optional[str] = None,
    max_output_chars: int = 2000,
    scrub_secrets: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Extract clean markdown + code + text outputs from a Jupyter notebook, stripping binary base64."""
    try:
        nb = json.loads(raw_json_text)
    except json.JSONDecodeError as exc:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "invalid_ipynb_json",
            "details": str(exc),
        }

    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "invalid_ipynb_structure",
        }

    meta = nb.get("metadata") or {}
    kernel_lang = (
        (meta.get("kernelspec") or {}).get("language")
        or (meta.get("language_info") or {}).get("name")
        or "python"
    )
    kernel_lang = str(kernel_lang).lower().strip() or "python"

    parts: List[str] = [f"# Notebook: {relative_path}"]
    code_cells = 0
    markdown_cells = 0
    stripped_binary_outputs = 0
    non_empty_cells = 0

    for cell in nb["cells"]:
        if not isinstance(cell, dict):
            continue
        ctype = cell.get("cell_type")
        src = _join_nb_source(cell.get("source")).strip()

        if ctype in ("markdown", "raw"):
            if not src:
                continue
            new_src, sub_count = _RE_BASE64_DATA_URI.subn("[IMAGE_BASE64_OMITTED]", src)
            stripped_binary_outputs += sub_count
            if new_src.strip():
                parts.append(new_src.strip())
                markdown_cells += 1
                non_empty_cells += 1

        elif ctype == "code":
            if not src:
                continue
            code_cells += 1
            non_empty_cells += 1
            block = [f"```{kernel_lang}\n{src}\n```"]

            text_outputs: List[str] = []
            for out in cell.get("outputs") or []:
                if not isinstance(out, dict):
                    continue
                otype = out.get("output_type")
                if otype == "stream":
                    txt = _join_nb_source(out.get("text")).strip()
                    if txt:
                        text_outputs.append(txt)
                elif otype in ("execute_result", "display_data"):
                    data = out.get("data") or {}
                    if not isinstance(data, dict):
                        continue
                    has_binary = False
                    for mime in data.keys():
                        mlow = str(mime).lower()
                        if any(mlow.startswith(pref) for pref in _BINARY_MIME_PREFIXES):
                            stripped_binary_outputs += 1
                            has_binary = True
                    # Strip HTML containing base64 data URIs rather than keeping huge base64 blobs
                    if "text/html" in data and _RE_BASE64_DATA_URI.search(_join_nb_source(data["text/html"])):
                        stripped_binary_outputs += 1
                        has_binary = True
                    plain = _join_nb_source(data.get("text/plain")).strip()
                    # Avoid useless matplotlib reprs like `<Figure size 640x480 with 1 Axes>` if image stripped
                    if plain and not (has_binary and plain.startswith("<Figure size")):
                        text_outputs.append(plain)
                elif otype == "error":
                    ename = str(out.get("ename") or "Error")
                    evalue = str(out.get("evalue") or "")
                    text_outputs.append(f"{ename}: {evalue}".strip())

            if text_outputs:
                joined_out = "\n".join(text_outputs)
                joined_out, b64_n = _RE_BASE64_DATA_URI.subn("[BINARY_OUTPUT_OMITTED]", joined_out)
                stripped_binary_outputs += b64_n
                if len(joined_out) > max_output_chars:
                    joined_out = joined_out[:max_output_chars].rstrip() + "\n... [output truncated]"
                block.append(f"```text\n# Output\n{joined_out}\n```")

            parts.append("\n".join(block))

    if non_empty_cells == 0:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "empty_notebook",
        }

    rendered = "\n\n".join(parts)
    cleaned_text, signals = clean_text_hygiene(
        rendered, scrub_secrets=scrub_secrets, collapse_blank_lines=True
    )
    signals["notebook_meta"] = {
        "cell_count": len(nb["cells"]),
        "code_cells": code_cells,
        "markdown_cells": markdown_cells,
        "stripped_binary_outputs": stripped_binary_outputs,
        "kernel_language": kernel_lang,
    }

    record = build_record(
        source_id=cfg.source_id,
        source_name=cfg.source_name,
        split_role=cfg.split_role,
        domain=cfg.domain,
        subdomain=cfg.subdomain,
        modality="notebook",
        language=f"en+{kernel_lang}",
        license_name=cfg.license,
        stage_tag=cfg.stage_tag,
        text=cleaned_text,
        structured=None,
        quality_signals=signals,
        lineage={
            "source_url": cfg.source_url,
            "source_path": relative_path,
            "commit": cfg.commit,
            "fetched_at": cfg.fetched_at,
            "raw_sha256": raw_sha256 or sha256_bytes(raw_json_text.encode("utf-8")),
        },
    )
    return record, None


# ---------------------------------------------------------------------------
# Markdown / RST / LaTeX / HTML document cleaner
# ---------------------------------------------------------------------------

_RE_MD_BADGE_LINE = re.compile(
    r"^\s*(?:\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)\s*|!\[[^\]]*\]\([^)]*(?:shields\.io|badge|travis|codecov|readthedocs)[^)]*\)\s*)+$",
    re.IGNORECASE,
)
_RE_NAV_BOILERPLATE_LINE = re.compile(
    r"^\s*(?:skip to (?:main )?content|edit (?:this page )?on github|table of contents|"
    r"\[?(?:previous|prev)\]?(?:\([^)]*\))?\s*[|·•-]\s*\[?next\]?(?:\([^)]*\))?|"
    r"©\s*\d{4}.*all rights reserved\.?)\s*$",
    re.IGNORECASE,
)
_RE_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")


def _clean_markdown(text: str) -> str:
    """Clean Markdown while strictly preserving fenced code blocks and math blocks."""
    # Strip YAML frontmatter if present at top of file, preserving title if any
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start_idx = 0
    title_from_fm: Optional[str] = None
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 60)):
            if lines[i].strip() in ("---", "..."):
                fm_lines = lines[1:i]
                for fl in fm_lines:
                    m_t = re.match(r"^\s*title\s*:\s*['\"]?(.+?)['\"]?\s*$", fl, re.IGNORECASE)
                    if m_t:
                        title_from_fm = m_t.group(1).strip()
                start_idx = i + 1
                break

    out_lines: List[str] = []
    if title_from_fm:
        out_lines.append(f"# {title_from_fm}")
        out_lines.append("")

    in_fence: Optional[str] = None
    in_math_block = False

    for line in lines[start_idx:]:
        stripped = line.strip()

        # Track fenced code blocks (``` or ~~~) verbatim
        m_fence = re.match(r"^(`{3,}|~{3,})", stripped)
        if m_fence:
            marker = m_fence.group(1)[0]
            if in_fence is None:
                in_fence = marker
            elif in_fence == marker and stripped == m_fence.group(1):
                in_fence = None
            out_lines.append(line)
            continue

        if in_fence is not None:
            out_lines.append(line)
            continue

        # Track display math blocks $$ ... $$ verbatim
        if stripped == "$$":
            in_math_block = not in_math_block
            out_lines.append(line)
            continue
        if in_math_block:
            out_lines.append(line)
            continue

        if _RE_MD_BADGE_LINE.match(line):
            continue
        if _RE_NAV_BOILERPLATE_LINE.match(line):
            continue
        # Strip MDX JSX import/export boilerplate lines outside code fences
        if re.match(r"^\s*(?:import\s+.+\s+from\s+['\"][^'\"]+['\"]|export\s+(?:const|default)\s+)", line):
            continue

        cleaned_line = _RE_HTML_COMMENT.sub("", line)
        cleaned_line = re.sub(r"</?(?:Admonition|Tabs|TabItem|CodeBlock|Figure|Accordion|Details)\b[^>]*>", "", cleaned_line)
        out_lines.append(cleaned_line)

    result = "\n".join(out_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _clean_rst(text: str) -> str:
    """Clean reStructuredText docs, stripping Sphinx nav directives while keeping code & math."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: List[str] = []
    skip_directive_indent: Optional[int] = None

    skip_directives = (
        ".. toctree::",
        ".. index::",
        ".. only::",
        ".. meta::",
        ".. raw:: html",
        ".. contents::",
    )

    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if skip_directive_indent is not None:
            if not stripped:
                continue
            if indent > skip_directive_indent:
                continue
            skip_directive_indent = None

        if stripped == ":orphan:":
            continue
        if any(stripped.startswith(d) for d in skip_directives):
            skip_directive_indent = indent
            continue
        if _RE_NAV_BOILERPLATE_LINE.match(line):
            continue

        out.append(line)

    result = "\n".join(out)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _strip_latex_comments(text: str) -> str:
    """Strip unescaped % LaTeX comments line by line, preserving code verbatim blocks."""
    out: List[str] = []
    in_verbatim = False
    for line in text.split("\n"):
        if re.search(r"\\begin\{(?:verbatim|lstlisting|minted)\}", line):
            in_verbatim = True
        if in_verbatim:
            out.append(line)
            if re.search(r"\\end\{(?:verbatim|lstlisting|minted)\}", line):
                in_verbatim = False
            continue
        # Find first unescaped %
        pos = None
        i = 0
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                pos = i
                break
            i += 1
        if pos is not None:
            prefix = line[:pos].rstrip()
            if prefix:
                out.append(prefix)
            elif pos > 0:
                out.append("")
        else:
            out.append(line)
    return "\n".join(out)


def _clean_latex(text: str) -> str:
    """Clean LaTeX paper/doc source while preserving equations, theorems, and code listings."""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    no_comments = _strip_latex_comments(norm)

    # Extract title/abstract from preamble if \begin{document} exists
    m_begin = re.search(r"\\begin\{document\}", no_comments)
    m_end = re.search(r"\\end\{document\}", no_comments)

    header_parts: List[str] = []
    if m_begin:
        preamble = no_comments[: m_begin.start()]
        m_title = re.search(r"\\title(?:\[[^\]]*\])?\{([\s\S]*?)\}", preamble)
        if m_title:
            header_parts.append(f"\\title{{{m_title.group(1).strip()}}}")
        body_start = m_begin.end()
        body_end = m_end.start() if m_end else len(no_comments)
        body = no_comments[body_start:body_end]
    else:
        body = no_comments

    # Strip pure visual layout macros without touching math or semantic commands
    body = re.sub(
        r"\\(?:vspace|hspace)\*?\{[^}]*\}|\\(?:newpage|clearpage|pagebreak|noindent|maketitle|tableofcontents)\b",
        "",
        body,
    )
    combined = ("\n\n".join(header_parts) + "\n\n" + body).strip() if header_parts else body.strip()
    combined = re.sub(r"\n{3,}", "\n\n", combined)
    return combined.strip()


class _CleanHTMLParser(HTMLParser):
    """Stdlib HTML-to-Markdown extractor stripping nav/script/footer while keeping code & math."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "aside", "noscript", "svg"})
    _BOILERPLATE_HINTS = ("nav", "navbar", "sidebar", "footer", "breadcrumb", "cookie", "banner", "menu", "toc")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_pre = False
        self._in_code = False
        self._code_lang = ""
        self._chunks: List[str] = []

    def _is_boilerplate_attr(self, attrs: List[Tuple[str, Optional[str]]]) -> bool:
        for k, v in attrs:
            if k in ("class", "id", "role") and v:
                low = v.lower()
                if k == "role" and low in ("navigation", "banner", "contentinfo", "complementary"):
                    return True
                tokens = re.split(r"[\s_-]+", low)
                if any(tok in self._BOILERPLATE_HINTS for tok in tokens):
                    return True
        return False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if t in self._SKIP_TAGS or (t in ("div", "section", "ul") and self._is_boilerplate_attr(attrs)):
            self._skip_depth = 1
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(t[1])
            self._chunks.append(f"\n\n{'#' * level} ")
        elif t in ("p", "div", "section", "article", "tr"):
            self._chunks.append("\n\n")
        elif t == "br":
            self._chunks.append("\n")
        elif t == "li":
            self._chunks.append("\n- ")
        elif t in ("td", "th"):
            self._chunks.append(" | ")
        elif t == "pre":
            self._in_pre = True
            self._code_lang = ""
            for k, v in attrs:
                if k == "class" and v:
                    m = re.search(r"(?:language-|lang-)([A-Za-z0-9_+-]+)", v)
                    if m:
                        self._code_lang = m.group(1)
            self._chunks.append(f"\n\n```{self._code_lang}\n")
        elif t == "code":
            self._in_code = True
            if not self._in_pre:
                self._chunks.append("`")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "code":
            if not self._in_pre and self._in_code:
                self._chunks.append("`")
            self._in_code = False
        elif t == "pre" and self._in_pre:
            self._chunks.append("\n```\n\n")
            self._in_pre = False
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._chunks.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_pre:
            self._chunks.append(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            if collapsed:
                self._chunks.append(collapsed)

    def get_markdown(self) -> str:
        raw = "".join(self._chunks)
        raw = html.unescape(raw)
        cleaned = re.sub(r"\n{3,}", "\n\n", raw)
        return _clean_markdown(cleaned)


def clean_document_text(
    text: str,
    *,
    doc_format: str,
    cfg: SourceConfig,
    relative_path: str,
    raw_sha256: Optional[str] = None,
    min_chars: int = 30,
    scrub_secrets: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Clean Markdown, RST, LaTeX, or HTML document into a unified record."""
    fmt = doc_format.lower().lstrip(".")
    if fmt in ("html", "htm"):
        parser = _CleanHTMLParser()
        parser.feed(text)
        parser.close()
        body = parser.get_markdown()
        modality = "doc_markdown"
        lang = cfg.language if cfg.language not in ("python", "html") else "en"
    elif fmt in ("tex", "latex"):
        body = _clean_latex(text)
        modality = "paper_latex"
        lang = "latex"
    elif fmt == "rst":
        body = _clean_rst(text)
        modality = "doc_markdown"
        lang = cfg.language if cfg.language != "python" else "en"
    else:
        body = _clean_markdown(text)
        modality = "doc_markdown"
        lang = cfg.language if cfg.language != "python" else "en"

    cleaned_text, signals = clean_text_hygiene(
        body, scrub_secrets=scrub_secrets, collapse_blank_lines=True
    )
    if len(cleaned_text.strip()) < min_chars:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "too_short_after_cleaning",
            "details": {"char_count": len(cleaned_text.strip()), "min_chars": min_chars},
        }
    if signals["has_mojibake"] and signals["mojibake_score"] > 0.05:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "severe_mojibake",
            "details": {"mojibake_score": signals["mojibake_score"]},
        }

    record = build_record(
        source_id=cfg.source_id,
        source_name=cfg.source_name,
        split_role=cfg.split_role,
        domain=cfg.domain,
        subdomain=cfg.subdomain,
        modality=modality,
        language=lang,
        license_name=cfg.license,
        stage_tag=cfg.stage_tag,
        text=cleaned_text,
        structured=None,
        quality_signals=signals,
        lineage={
            "source_url": cfg.source_url,
            "source_path": relative_path,
            "commit": cfg.commit,
            "fetched_at": cfg.fetched_at,
            "raw_sha256": raw_sha256 or sha256_bytes(text.encode("utf-8")),
        },
    )
    return record, None


# ---------------------------------------------------------------------------
# Git repository / code ingestion cleaner
# ---------------------------------------------------------------------------

SKIP_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "bower_components",
    "vendor",
    "third_party",
    "3rdparty",
    "extern",
    "external",
    "dist",
    "build",
    "target",
    ".eggs",
    ".ipynb_checkpoints",
    ".next",
    "_build",
    "site-packages",
    ".cache",
    "htmlcov",
    "coverage",
    ".devcontainer",
    ".vscode",
    ".idea",
    ".github",
}

SKIP_FILENAMES: Set[str] = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
    "go.sum",
    "uv.lock",
    "conda-lock.yml",
    "flake.lock",
    ".ds_store",
    "thumbs.db",
    "source_meta.json",
    "provenance.json",
}

BINARY_EXTENSIONS: Set[str] = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".tif",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst", ".7z", ".rar", ".whl",
    ".so", ".dylib", ".dll", ".exe", ".o", ".a", ".lib", ".pyc", ".pyo", ".pyd",
    ".class", ".jar", ".war", ".wasm", ".bin", ".dat", ".npy", ".npz", ".pt",
    ".pth", ".ckpt", ".safetensors", ".h5", ".hdf5", ".onnx", ".pb", ".ttf",
    ".otf", ".woff", ".woff2", ".eot", ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".mkv", ".flac", ".ogg", ".ico", ".icns",
}

CODE_EXT_TO_LANG: Dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".pyx": "cython",
    ".pxd": "cython",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".jl": "julia",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "zsh",
    ".f": "fortran",
    ".f90": "fortran",
    ".f95": "fortran",
    ".m": "matlab",
    ".r": "r",
    ".sql": "sql",
    ".cmake": "cmake",
    ".mlir": "mlir",
    ".ll": "llvm",
    ".td": "tablegen",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".xml": "xml",
    ".lean": "lean4",
    ".qs": "qsharp",
}

SPECIAL_CODE_FILENAMES: Dict[str, str] = {
    "makefile": "makefile",
    "cmakelists.txt": "cmake",
    "dockerfile": "dockerfile",
    "meson.build": "meson",
}

DOC_EXTENSIONS: Set[str] = {".md", ".markdown", ".mdx", ".rst", ".tex", ".latex", ".html", ".htm"}
STRUCTURED_EXTENSIONS: Set[str] = {
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".pkl",
    ".pickle",
    ".parquet",
}

_RE_MINIFIED_OR_GENERATED_NAME = re.compile(
    r"(?:\.min\.(?:js|css)|\.bundle\.js|\.map|_pb2\.py|_pb2_grpc\.py|\.generated\.[^.]+|\.g\.dart)$",
    re.IGNORECASE,
)
_RE_GENERATED_BANNER = re.compile(
    r"(?i)(?:do not edit|automatically generated|auto-generated by|code generated by|this file is generated)"
)


def _format_file_header(relative_path: str, language: str) -> str:
    if language in ("c", "cpp", "cuda", "rust", "go", "java", "javascript", "typescript", "mlir"):
        return f"// File: {relative_path}\n"
    if language in ("sql",):
        return f"-- File: {relative_path}\n"
    if language in ("xml", "html"):
        return f"<!-- File: {relative_path} -->\n"
    if language in ("latex", "matlab"):
        return f"% File: {relative_path}\n"
    return f"# File: {relative_path}\n"


def _is_test_path(relative_path: str) -> bool:
    low = relative_path.lower()
    parts = low.split("/")
    return (
        any(p in ("test", "tests", "testing", "__tests__") for p in parts)
        or parts[-1].startswith("test_")
        or parts[-1].endswith("_test.py")
    )


def clean_code_text(
    source: str,
    *,
    cfg: SourceConfig,
    relative_path: str,
    language: str,
    raw_sha256: Optional[str] = None,
    min_chars: int = 20,
    max_line_length: int = 2000,
    max_avg_line_length: float = 400.0,
    skip_generated: bool = True,
    scrub_secrets: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Clean a single source code file, rejecting minified/generated/empty files."""
    cleaned_body, signals = clean_text_hygiene(source, scrub_secrets=scrub_secrets)
    if len(cleaned_body.strip()) < min_chars:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "too_short",
            "details": {"char_count": len(cleaned_body.strip())},
        }

    # Check generated file banner in first 10 lines
    head_lines = "\n".join(cleaned_body.split("\n")[:10])
    if skip_generated and _RE_GENERATED_BANNER.search(head_lines):
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "generated_file_banner",
        }

    if signals["max_line_length"] > max_line_length or signals["avg_line_length"] > max_avg_line_length:
        return None, {
            "source_id": cfg.source_id,
            "source_path": relative_path,
            "reason": "minified_or_single_line_blob",
            "details": {
                "max_line_length": signals["max_line_length"],
                "avg_line_length": signals["avg_line_length"],
            },
        }

    header = _format_file_header(relative_path, language)
    final_text = header + cleaned_body
    # Recompute signals on final text so line_count/ratios match exact record text
    final_text, final_signals = clean_text_hygiene(final_text, scrub_secrets=False)
    final_signals["has_secret_match"] = signals["has_secret_match"]
    final_signals["secret_types"] = signals["secret_types"]
    final_signals["scrubbed_secrets"] = signals["scrubbed_secrets"]
    final_signals["pii_email_count"] = signals["pii_email_count"]
    final_signals["code_meta"] = {
        "file_ext": Path(relative_path).suffix.lower(),
        "relative_path": relative_path,
        "is_test_file": _is_test_path(relative_path),
    }

    record = build_record(
        source_id=cfg.source_id,
        source_name=cfg.source_name,
        split_role=cfg.split_role,
        domain=cfg.domain,
        subdomain=cfg.subdomain,
        modality="code",
        language=language,
        license_name=cfg.license,
        stage_tag=cfg.stage_tag,
        text=final_text,
        structured=None,
        quality_signals=final_signals,
        lineage={
            "source_url": cfg.source_url,
            "source_path": relative_path,
            "commit": cfg.commit,
            "fetched_at": cfg.fetched_at,
            "raw_sha256": raw_sha256 or sha256_bytes(source.encode("utf-8")),
        },
    )
    return record, None


# ---------------------------------------------------------------------------
# Structured JSON / JSONL / CSV / TSV / SQLite / Pickle-safe table ingestor
# ---------------------------------------------------------------------------

_SAFE_PICKLE_BUILTINS: Set[str] = {
    "dict",
    "list",
    "tuple",
    "set",
    "frozenset",
    "str",
    "bytes",
    "bytearray",
    "int",
    "float",
    "bool",
    "complex",
    "slice",
    "range",
}

_SAFE_PICKLE_ALLOWLIST: Dict[str, Set[str]] = {
    "builtins": _SAFE_PICKLE_BUILTINS,
    "__builtin__": _SAFE_PICKLE_BUILTINS,
    "collections": {"OrderedDict", "defaultdict", "Counter"},
    "datetime": {"datetime", "date", "time", "timedelta"},
    "decimal": {"Decimal"},
    "fractions": {"Fraction"},
    "numpy": {"ndarray", "dtype", "float64", "float32", "int64", "int32", "bool_", "complex128"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
}


class UnsafePickleError(ValueError):
    """Raised when a pickle stream references disallowed modules or callables."""


class _SafeUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing ONLY pure data types (never arbitrary code execution)."""

    def find_class(self, module: str, name: str) -> Any:
        allowed = _SAFE_PICKLE_ALLOWLIST.get(module)
        if allowed is None or name not in allowed:
            raise UnsafePickleError(f"Disallowed pickle global: {module}.{name}")
        return super().find_class(module, name)


def safe_load_pickle(raw_bytes: bytes) -> Any:
    """Safely unpickle pure-data structures after static opcode inspection."""
    # Pre-scan opcodes before executing unpickler
    stack_strings: List[str] = []
    try:
        for opcode, arg, _pos in pickletools.genops(raw_bytes):
            opname = opcode.name
            if opname in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "SHORT_BINSTRING"):
                if isinstance(arg, str):
                    stack_strings.append(arg)
            elif opname == "GLOBAL":
                if isinstance(arg, str):
                    parts = arg.split(" ", 1)
                    if len(parts) == 2:
                        mod, cls_name = parts
                        if cls_name not in _SAFE_PICKLE_ALLOWLIST.get(mod, set()):
                            raise UnsafePickleError(f"Disallowed pickle GLOBAL: {mod}.{cls_name}")
            elif opname == "STACK_GLOBAL":
                if len(stack_strings) >= 2:
                    mod, cls_name = stack_strings[-2], stack_strings[-1]
                    if cls_name not in _SAFE_PICKLE_ALLOWLIST.get(mod, set()):
                        raise UnsafePickleError(f"Disallowed pickle STACK_GLOBAL: {mod}.{cls_name}")
            elif opname in ("INST", "OBJ", "PERSID", "BINPERSID"):
                raise UnsafePickleError(f"Disallowed legacy/persistent pickle opcode: {opname}")
    except UnsafePickleError:
        raise
    except Exception as exc:
        raise UnsafePickleError(f"Malformed pickle stream: {exc}") from exc

    return _SafeUnpickler(io.BytesIO(raw_bytes)).load()


def _to_jsonable(obj: Any, max_depth: int = 12) -> Any:
    """Convert safe Python/NumPy data objects into strictly JSON-serializable primitives."""
    if max_depth <= 0:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v, max_depth - 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_jsonable(v, max_depth - 1) for v in obj]
    if hasattr(obj, "tolist"):
        return _to_jsonable(obj.tolist(), max_depth - 1)
    return str(obj)


_OMIT_BLOB_KEYS: Set[str] = {
    "private_test_cases",
    "private_tests",
    "base64_image",
    "image_bytes",
    "image_base64",
}
_RE_HUGE_BASE64_RUN = re.compile(r"[A-Za-z0-9+/=]{4096,}")


def _sanitize_structured_payload(
    obj: Any,
    *,
    max_field_chars: int = 65536,
    max_depth: int = 12,
) -> Tuple[Any, int]:
    """Strip giant base64/private_test_cases blobs & cap oversized fields (>64 KB) before indexing."""
    omitted_count = 0

    def _walk(val: Any, depth: int, key_name: str = "") -> Any:
        nonlocal omitted_count
        if depth <= 0:
            return str(val)[:1024]
        if isinstance(val, dict):
            cleaned_d: Dict[str, Any] = {}
            for k, v in val.items():
                ks = str(k)
                klow = ks.lower()
                if klow in _OMIT_BLOB_KEYS:
                    raw_len = len(v) if isinstance(v, (str, bytes, list, dict)) else len(str(v))
                    if raw_len > 2048 or (isinstance(v, str) and _RE_HUGE_BASE64_RUN.search(v)):
                        omitted_count += 1
                        cleaned_d[ks] = f"[OMITTED_BLOB:{ks}:{raw_len}_chars]"
                        continue
                cleaned_d[ks] = _walk(v, depth - 1, key_name=klow)
            return cleaned_d
        if isinstance(val, list):
            return [_walk(x, depth - 1, key_name=key_name) for x in val]
        if isinstance(val, str):
            s = val
            if len(s) >= 4096 and _RE_HUGE_BASE64_RUN.search(s):
                s, n_sub = _RE_HUGE_BASE64_RUN.subn("[BASE64_BLOB_OMITTED]", s)
                omitted_count += n_sub
            if len(s) > max_field_chars:
                omitted_count += 1
                s = s[:max_field_chars].rstrip() + f"\n... [TRUNCATED:{len(val)}_chars]"
            return s
        return val

    return _walk(obj, max_depth), omitted_count


def _render_structured_to_text(item: Any, *, table_name: Optional[str] = None, max_field_chars: int = 65536) -> str:
    """Render structured QA/SFT/benchmark/tabular objects into clean deterministic text."""
    if isinstance(item, str):
        return item.strip()[:max_field_chars]
    if not isinstance(item, dict):
        return json.dumps(_to_jsonable(item), ensure_ascii=False, sort_keys=True)[:max_field_chars]

    # SFT chat messages format
    if isinstance(item.get("messages"), list):
        lines: List[str] = []
        for msg in item["messages"]:
            if isinstance(msg, dict):
                role = str(msg.get("role") or "user")
                content = str(msg.get("content") or "").strip()
                if content:
                    lines.append(f"[{role}]\n{content}")
        if lines:
            return "\n\n".join(lines)

    # LiveCodeBench / coding benchmark format (keep question_title, question_content, starter_code, public_test_cases)
    if "question_content" in item or ("question_title" in item and "starter_code" in item):
        sections: List[str] = []
        for key in ("question_title", "question_content", "starter_code", "public_test_cases", "solution", "canonical_solution"):
            val = item.get(key)
            if val is None:
                continue
            sval = val if isinstance(val, str) else json.dumps(_to_jsonable(val), ensure_ascii=False, sort_keys=True)
            sval = sval.strip()
            if sval and not sval.startswith("[OMITTED_BLOB:"):
                sections.append(f"### {key}\n{sval[:max_field_chars]}")
        if sections:
            return "\n\n".join(sections)

    # Instruction / QA / Benchmark format
    qa_pairs = [
        ("instruction", "input", "output"),
        ("prompt", "context", "response"),
        ("prompt", "context", "completion"),
        ("question", "context", "answer"),
        ("question", "code", "reference_answer"),
        ("problem", "starter_code", "solution"),
    ]
    for k1, k2, k3 in qa_pairs:
        if k1 in item and (k3 in item or "reference" in item or "solution" in item):
            sections = []
            for key in (k1, k2, k3, "reference", "solution", "qasm", "explanation"):
                val = item.get(key)
                if val is not None and str(val).strip() and not str(val).startswith("[OMITTED_BLOB:"):
                    sections.append(f"### {key}\n{str(val).strip()[:max_field_chars]}")
            if sections:
                return "\n\n".join(sections)

    # General structured record / table row (skip omitted blob placeholders in text)
    prefix = f"# Table: {table_name}\n" if table_name else ""
    parts: List[str] = []
    for k, v in item.items():
        if v is None or v == "":
            continue
        if isinstance(v, str) and v.startswith("[OMITTED_BLOB:"):
            continue
        if isinstance(v, (dict, list)):
            val_str = json.dumps(_to_jsonable(v), ensure_ascii=False, sort_keys=True)
            if len(val_str) > max_field_chars:
                val_str = val_str[:max_field_chars] + f"... [TRUNCATED:{len(val_str)}_chars]"
        else:
            val_str = str(v).strip()
            if len(val_str) > max_field_chars:
                val_str = val_str[:max_field_chars] + f"... [TRUNCATED:{len(val_str)}_chars]"
        parts.append(f"{k}: {val_str}")
    return (prefix + "\n".join(parts)).strip()


def clean_structured_file(
    path: Path,
    *,
    cfg: SourceConfig,
    relative_path: str,
    scrub_secrets: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Ingest JSON, JSONL, CSV, TSV, SQLite (read-only), or safe Pickle datasets."""
    ext = path.suffix.lower()
    records: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    raw_file_sha = sha256_file(path)

    is_benchmark = cfg.split_role == "eval_only_isolated" or cfg.modality == "qa_benchmark"
    out_modality = "qa_benchmark" if is_benchmark else "structured_data"
    out_language = cfg.language if cfg.language != "python" else "json"

    max_field_chars = int(cfg.extra_options.get("max_field_chars", 65536))

    def _emit_item(
        item_obj: Any,
        *,
        row_index: int,
        fmt: str,
        table_name: Optional[str] = None,
        columns: Optional[List[str]] = None,
    ) -> None:
        jsonable = _to_jsonable(item_obj)
        sanitized, omitted_blobs = _sanitize_structured_payload(jsonable, max_field_chars=max_field_chars)
        if isinstance(sanitized, dict):
            structured_payload = sanitized
            cols = columns or list(sanitized.keys())
        else:
            structured_payload = {"value": sanitized}
            cols = columns or ["value"]

        rendered = _render_structured_to_text(sanitized, table_name=table_name, max_field_chars=max_field_chars)
        cleaned_text, signals = clean_text_hygiene(rendered, scrub_secrets=scrub_secrets)
        if not cleaned_text.strip():
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": f"{relative_path}#row={row_index}",
                    "reason": "empty_structured_row",
                }
            )
            return

        signals["table_meta"] = {
            "format": fmt,
            "table_name": table_name,
            "row_index": row_index,
            "columns": [str(c) for c in cols[:100]],
            "omitted_or_truncated_blobs": omitted_blobs,
        }
        rec = build_record(
            source_id=cfg.source_id,
            source_name=cfg.source_name,
            split_role=cfg.split_role,
            domain=cfg.domain,
            subdomain=cfg.subdomain,
            modality=out_modality,
            language=out_language,
            license_name=cfg.license,
            stage_tag=cfg.stage_tag,
            text=cleaned_text,
            structured=structured_payload,
            quality_signals=signals,
            chunk_index=row_index,
            chunk_total=1,
            lineage={
                "source_url": cfg.source_url,
                "source_path": f"{relative_path}" + (f"::{table_name}" if table_name else ""),
                "commit": cfg.commit,
                "fetched_at": cfg.fetched_at,
                "raw_sha256": raw_file_sha,
            },
        )
        records.append(rec)

    if ext == ".jsonl":
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                for idx, line in enumerate(f):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        rejected.append(
                            {
                                "source_id": cfg.source_id,
                                "source_path": f"{relative_path}#line={idx + 1}",
                                "reason": "invalid_jsonl_line",
                                "details": str(exc),
                            }
                        )
                        continue
                    _emit_item(obj, row_index=idx, fmt="jsonl")
        except OSError as exc:
            rejected.append({"source_id": cfg.source_id, "source_path": relative_path, "reason": str(exc)})

    elif ext == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "invalid_json",
                    "details": str(exc),
                }
            )
            return records, rejected

        if isinstance(data, list):
            for idx, item in enumerate(data):
                _emit_item(item, row_index=idx, fmt="json")
        elif isinstance(data, dict):
            # Support wrapped datasets {"data": [...]} or {"items": [...]} or key->record dicts
            list_key = None
            for cand in ("data", "items", "records", "examples", "questions", "benchmarks"):
                if isinstance(data.get(cand), list) and len(data) <= 4:
                    list_key = cand
                    break
            if list_key is not None:
                for idx, item in enumerate(data[list_key]):
                    _emit_item(item, row_index=idx, fmt="json", table_name=list_key)
            else:
                _emit_item(data, row_index=0, fmt="json")
        else:
            _emit_item(data, row_index=0, fmt="json")

    elif ext in (".csv", ".tsv"):
        delimiter = "\t" if ext == ".tsv" else ","
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                cols = list(reader.fieldnames or [])
                for idx, row in enumerate(reader):
                    if not any(str(v or "").strip() for v in row.values()):
                        continue
                    _emit_item(dict(row), row_index=idx, fmt=ext.lstrip("."), columns=cols)
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "invalid_csv_tsv",
                    "details": str(exc),
                }
            )

    elif ext in (".sqlite", ".sqlite3", ".db"):
        conn: Optional[sqlite3.Connection] = None
        try:
            uri = f"file:{path.resolve()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            tables = [
                row[0]
                for row in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            for tbl in tables:
                safe_tbl = tbl.replace('"', '""')
                tcur = conn.execute(f'SELECT * FROM "{safe_tbl}"')
                cols = [desc[0] for desc in (tcur.description or [])]
                for idx, row in enumerate(tcur):
                    row_dict = {col: row[col] for col in cols}
                    _emit_item(row_dict, row_index=idx, fmt="sqlite", table_name=tbl, columns=cols)
        except sqlite3.Error as exc:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "sqlite_read_error",
                    "details": str(exc),
                }
            )
        finally:
            if conn is not None:
                conn.close()

    elif ext in (".pkl", ".pickle"):
        try:
            raw_bytes = path.read_bytes()
            obj = safe_load_pickle(raw_bytes)
        except UnsafePickleError as exc:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "unsafe_pickle_object",
                    "details": str(exc),
                }
            )
            return records, rejected
        except Exception as exc:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "pickle_read_error",
                    "details": str(exc),
                }
            )
            return records, rejected

        if isinstance(obj, list):
            for idx, item in enumerate(obj):
                _emit_item(item, row_index=idx, fmt="pickle")
        elif isinstance(obj, dict):
            # If dict maps sample keys -> dict values (like QAOAKit graph_id -> params), expand nicely
            if obj and all(isinstance(v, dict) for v in obj.values()) and len(obj) > 1:
                for idx, (k, v) in enumerate(obj.items()):
                    merged = {"_key": str(k), **v}
                    _emit_item(merged, row_index=idx, fmt="pickle")
            else:
                _emit_item(obj, row_index=0, fmt="pickle")
        else:
            _emit_item(obj, row_index=0, fmt="pickle")

    elif ext == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "pyarrow_missing_for_parquet",
                }
            )
            return records, rejected

        try:
            pf = pq.ParquetFile(path)
            row_idx = 0
            for batch in pf.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    if isinstance(row, dict):
                        _emit_item(row, row_index=row_idx, fmt="parquet", columns=list(row.keys()))
                        row_idx += 1
        except Exception as exc:
            rejected.append(
                {
                    "source_id": cfg.source_id,
                    "source_path": relative_path,
                    "reason": "parquet_read_error",
                    "details": str(exc),
                }
            )

    else:
        rejected.append(
            {
                "source_id": cfg.source_id,
                "source_path": relative_path,
                "reason": f"unsupported_structured_extension:{ext}",
            }
        )

    return records, rejected


# ---------------------------------------------------------------------------
# Unified source directory / repository cleaner orchestrator
# ---------------------------------------------------------------------------


@dataclass
class CleanResult:
    """Result summary returned by clean_source."""

    source_id: str
    records: List[Dict[str, Any]] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    scanned_files: int = 0
    skipped_dirs: int = 0


def clean_source(
    raw_dir: Path,
    cfg: SourceConfig,
    *,
    max_code_bytes: int = 1_000_000,
    max_doc_bytes: int = 5_000_000,
    max_notebook_bytes: int = 15_000_000,
    scrub_secrets: bool = True,
    strip_qasm_comments: bool = True,
    reject_idle_qubits: bool = False,
) -> CleanResult:
    """Walk a raw source directory (or single file) and route files to domain cleaners."""
    raw_dir = Path(raw_dir)
    result = CleanResult(source_id=cfg.source_id)

    if not raw_dir.exists():
        result.rejected.append(
            {
                "source_id": cfg.source_id,
                "source_path": str(raw_dir),
                "reason": "raw_path_not_found",
            }
        )
        return result

    # Enrich commit SHA from .git / subrepos / raw provenance.json
    effective_cfg = SourceConfig(**cfg.to_meta_dict())
    git_commit_cache: Dict[Path, Optional[str]] = {}
    prov_commits = load_raw_provenance_commits(raw_dir) if raw_dir.is_dir() else {}
    if not effective_cfg.commit and raw_dir.is_dir():
        detected = detect_git_commit_for_path(raw_dir, cache=git_commit_cache, prov_commits=prov_commits)
        if detected:
            effective_cfg.commit = detected

    opts = effective_cfg.extra_options or {}
    strip_qasm_comments = bool(opts.get("strip_qasm_comments", strip_qasm_comments))
    reject_idle_qubits = bool(opts.get("reject_idle_qubits", reject_idle_qubits))
    scrub_secrets = bool(opts.get("scrub_secrets", scrub_secrets))

    file_list: List[Tuple[Path, str]] = []
    if raw_dir.is_file():
        file_list.append((raw_dir, raw_dir.name))
    else:
        for root, dirs, files in os.walk(raw_dir):
            # Prune ignored directories in-place deterministically
            kept_dirs = []
            for d in sorted(dirs):
                dlow = d.lower()
                if dlow in SKIP_DIRS or dlow.endswith(".egg-info"):
                    result.skipped_dirs += 1
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs

            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                if fpath.is_symlink() and not fpath.exists():
                    continue
                rel = fpath.relative_to(raw_dir).as_posix()
                file_list.append((fpath, rel))

    ing_type = effective_cfg.ingestion_type.lower()

    for fpath, rel in file_list:
        result.scanned_files += 1
        fname_lower = fpath.name.lower()
        ext = fpath.suffix.lower()

        if fname_lower in SKIP_FILENAMES:
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": "skipped_lockfile_or_meta"}
            )
            continue

        if ext in BINARY_EXTENSIONS:
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": "binary_extension"}
            )
            continue

        if _RE_MINIFIED_OR_GENERATED_NAME.search(fname_lower):
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": "minified_or_generated_filename"}
            )
            continue

        try:
            fsize = fpath.stat().st_size
        except OSError as exc:
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": f"stat_error:{exc}"}
            )
            continue

        if fsize == 0:
            result.rejected.append(
                {"source_id": cfg.source_id, "source_path": rel, "reason": "empty_file"}
            )
            continue

        # Resolve per-subrepo git commit when multiple repos live under raw/<source_id>/<repo_name>/
        file_commit = cfg.commit or (
            detect_git_commit_for_path(raw_dir, fpath, cache=git_commit_cache, prov_commits=prov_commits)
            if raw_dir.is_dir()
            else effective_cfg.commit
        )
        file_cfg = (
            effective_cfg
            if file_commit == effective_cfg.commit
            else SourceConfig(**{**effective_cfg.to_meta_dict(), "commit": file_commit})
        )

        # Route 1: OpenQASM circuits
        if ext == ".qasm" or ing_type == "qasm":
            if fsize > max_doc_bytes:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": "file_too_large"}
                )
                continue
            raw_bytes = fpath.read_bytes()
            decoded, err = decode_utf8_safe(raw_bytes)
            if err or decoded is None:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"}
                )
                continue
            rec, rej = clean_qasm_text(
                decoded,
                cfg=file_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
                strip_comments=strip_qasm_comments,
                reject_idle_qubits=reject_idle_qubits,
            )
            if rec:
                result.records.append(rec)
            if rej:
                result.rejected.append(rej)
            continue

        # Route 2: Jupyter Notebooks
        if ext == ".ipynb" or ing_type == "notebook":
            if fsize > max_notebook_bytes:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": "notebook_too_large"}
                )
                continue
            raw_bytes = fpath.read_bytes()
            decoded, err = decode_utf8_safe(raw_bytes)
            if err or decoded is None:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"}
                )
                continue
            rec, rej = clean_notebook_text(
                decoded,
                cfg=file_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
                scrub_secrets=scrub_secrets,
            )
            if rec:
                result.records.append(rec)
            if rej:
                result.rejected.append(rej)
            continue

        # Route 3: Structured / QA / Benchmark / Tabular files
        if ext in STRUCTURED_EXTENSIONS and (
            ing_type == "structured"
            or effective_cfg.modality in ("structured_data", "qa_benchmark")
            or effective_cfg.split_role == "eval_only_isolated"
            or ext in (".sqlite", ".sqlite3", ".db", ".pkl", ".pickle", ".csv", ".tsv", ".jsonl", ".parquet")
        ):
            recs, rejs = clean_structured_file(
                fpath, cfg=file_cfg, relative_path=rel, scrub_secrets=scrub_secrets
            )
            result.records.extend(recs)
            result.rejected.extend(rejs)
            continue

        # Route 4: Documents (Markdown, RST, LaTeX, HTML)
        if ext in DOC_EXTENSIONS or ing_type == "docs":
            if fsize > max_doc_bytes:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": "doc_too_large"}
                )
                continue
            raw_bytes = fpath.read_bytes()
            decoded, err = decode_utf8_safe(raw_bytes)
            if err or decoded is None:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"}
                )
                continue
            rec, rej = clean_document_text(
                decoded,
                doc_format=ext or "md",
                cfg=file_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
                scrub_secrets=scrub_secrets,
            )
            if rec:
                result.records.append(rec)
            if rej:
                result.rejected.append(rej)
            continue

        # Route 5: Source Code files (inside repos or code dirs)
        lang = CODE_EXT_TO_LANG.get(ext) or SPECIAL_CODE_FILENAMES.get(fname_lower)
        if lang is None and ext == ".txt" and effective_cfg.modality in ("doc_markdown", "paper_latex"):
            raw_bytes = fpath.read_bytes()
            decoded, err = decode_utf8_safe(raw_bytes)
            if err or decoded is None:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"}
                )
                continue
            rec, rej = clean_document_text(
                decoded,
                doc_format="md",
                cfg=file_cfg,
                relative_path=rel,
                raw_sha256=sha256_bytes(raw_bytes),
                scrub_secrets=scrub_secrets,
            )
            if rec:
                result.records.append(rec)
            if rej:
                result.rejected.append(rej)
            continue

        if lang is not None:
            if fsize > max_code_bytes:
                result.rejected.append(
                    {
                        "source_id": cfg.source_id,
                        "source_path": rel,
                        "reason": "code_file_too_large",
                        "details": {"byte_size": fsize, "limit": max_code_bytes},
                    }
                )
                continue
            raw_bytes = fpath.read_bytes()
            decoded, err = decode_utf8_safe(raw_bytes)
            if err or decoded is None:
                result.rejected.append(
                    {"source_id": cfg.source_id, "source_path": rel, "reason": err or "decode_error"}
                )
                continue
            rec, rej = clean_code_text(
                decoded,
                cfg=file_cfg,
                relative_path=rel,
                language=lang,
                raw_sha256=sha256_bytes(raw_bytes),
                scrub_secrets=scrub_secrets,
            )
            if rec:
                result.records.append(rec)
            if rej:
                result.rejected.append(rej)
            continue

        # Unknown / unhandled file type in repo (e.g. .json config files in code repos)
        result.rejected.append(
            {
                "source_id": cfg.source_id,
                "source_path": rel,
                "reason": f"unsupported_or_ignored_file_type:{ext or fname_lower}",
            }
        )

    return result
