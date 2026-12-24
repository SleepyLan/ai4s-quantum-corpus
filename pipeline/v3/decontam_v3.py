#!/usr/bin/env python3
"""Unified One-Way Hash Decontamination Firewall v3.0 (Step 3 of Pure Data Phase Plan).

Key upgrades over v2.3.1:
  1. Loads ALL 6 legacy circuit/Hamiltonian benchmark hash files (1,036 unique canonical/relabel
     + WL-DAG + skeleton hashes) instead of only V1 (206).
  2. Indexes ALL CPT & SFT/RLVR benchmarks (25+ datasets, including every PDF benchmark,
     CC-BY-NC-SA and HF-gated sets) across BOTH question text AND solution/reference text,
     storing ONLY one-way hashes (zero raw text leakage into Git).
  3. Fixes LaTeX 13-gram false positives by normalizing/stripping standard LaTeX math macros
     before shingling and requiring >= 6 distinct meaningful tokens per 13-gram.
  4. Adds Python AST / normalized function-definition hashing to catch code benchmark leaks
     (HumanEval+, MBPP+, BigCodeBench, LiveCodeBench, Qiskit-HE, QuanBench+, API Drift).
"""

from __future__ import annotations

import ast
import glob
import gzip
import hashlib
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

# Strip standard LaTeX commands & math formatting noise so generic equations don't trigger 13-gram false positives
_RE_LATEX_ENV = re.compile(r"\\(?:begin|end)\{[^}]+\}")
_RE_LATEX_CMD = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|left|right|bigl|bigr|Bigl|Bigr|mathrm|mathbf|mathcal|mathbb|mathfrak|"
    r"text|textbf|textit|operatorname|hat|bar|tilde|vec|dot|ddot|overline|underline|ket|bra|braket|"
    r"rangle|langle|cdot|cdots|ldots|times|otimes|oplus|dagger|hbar|partial|nabla|infty|approx|equiv|"
    r"sim|simeq|leq|geq|neq|pm|mp|sum|prod|int|oint|lim|sin|cos|tan|exp|log|ln|det|tr|Tr|quad|qquad|"
    r"displaystyle|scriptstyle|nonumber|notag|label|ref|eqref|cite|emph|rm|bf|it|cal)\b"
)
_RE_SYNTH_HEADER = re.compile(r"^(?:#\s*\[[^\n]+\]|(?:#|//|--|%)\s*(?:File|Notebook|Source):\s*[^\n]+)\n+", re.M)
_RE_WORD_TOK = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")
_RE_CODE_COMMENTS = re.compile(r"(?m)(?:#|//).*$|/\*[\s\S]*?\*/")
_RE_WS = re.compile(r"\s+")
_RE_QASM_HEADER = re.compile(r"\bOPENQASM\s+\d+(?:\.\d+)?\s*;")
_RE_QASM_COMMENT = re.compile(r"(?m)//.*$|/\*[\s\S]*?\*/")
_RE_QASM_REG = re.compile(
    r"\b(?:qreg|creg)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;|"
    r"\b(?:qubit|bit)\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"
)

# Common boilerplate tokens that shouldn't by themselves make a 13-gram match
_BOILERPLATE_SHINGLE_WORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
    "quantum", "state", "system", "equation", "given", "where", "find", "calculate", "determine",
    "import", "from", "qiskit", "quantumcircuit", "def", "return", "none", "true", "false",
})


def _h64(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def normalize_latex_safe(text: str) -> str:
    """Normalize prose/math text while stripping LaTeX formatting commands to avoid false 13-gram hits."""
    s = _RE_SYNTH_HEADER.sub("", text or "")
    s = _RE_LATEX_ENV.sub(" ", s)
    s = _RE_LATEX_CMD.sub(" ", s)
    s = s.replace("$", " ").replace("{", " ").replace("}", " ").replace("\\", " ")
    s = _RE_WS.sub(" ", s).strip().lower()
    return s


def extract_shingles(text: str, n: int = 13, stride: int = 1) -> list[str]:
    """Return LaTeX-safe one-way 64-bit hashes of informative n-grams."""
    norm = normalize_latex_safe(text)
    toks = _RE_WORD_TOK.findall(norm)
    if len(toks) < n:
        return []
    out: list[str] = []
    for i in range(0, len(toks) - n + 1, stride):
        win = toks[i : i + n]
        uniq = set(win)
        # Require semantic diversity (prevents generic LaTeX / QASM boilerplate false positives)
        if len(uniq) < 6:
            continue
        non_boiler = [w for w in uniq if w not in _BOILERPLATE_SHINGLE_WORDS]
        if len(non_boiler) < 4:
            continue
        out.append(_h64(" ".join(win)))
    return out


def extract_python_ast_hashes(code: str) -> list[str]:
    """Extract normalized hashes of Python function/class bodies (comment- & formatting-invariant)."""
    hashes: list[str] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return hashes
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Skip tiny 1-line trivial helpers (e.g., pass / return x)
            if len(node.body) < 2 and len(ast.dump(node)) < 180:
                continue
            # Strip docstring if first stmt is Constant str
            body_nodes = list(node.body)
            if (
                body_nodes
                and isinstance(body_nodes[0], ast.Expr)
                and isinstance(body_nodes[0].value, ast.Constant)
                and isinstance(body_nodes[0].value.value, str)
            ):
                body_nodes = body_nodes[1:]
            if not body_nodes:
                continue
            sig_dump = f"{node.name}:" + ";".join(ast.dump(b, include_attributes=False) for b in body_nodes)
            if len(sig_dump) >= 160:
                hashes.append(_h64(sig_dump))
    return hashes


def canonicalize_qasm(qasm_text: str) -> tuple[str, str]:
    """Return (canonical_hash, relabel_hash) for an OpenQASM 2/3 block."""
    s = _RE_QASM_COMMENT.sub("", qasm_text or "")
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    canon = "\n".join(lines)
    canon_h = _sha256(canon)

    # Alpha-rename registers in order of appearance for relabel invariance
    reg_map: dict[str, str] = {}
    q_idx = 0
    c_idx = 0
    for m in _RE_QASM_REG.finditer(canon):
        name = m.group(1) or m.group(4)
        if name and name not in reg_map:
            if m.group(1) and "qreg" in m.group(0) or (m.group(4) and "qubit" in m.group(0)):
                reg_map[name] = f"q{q_idx}"
                q_idx += 1
            else:
                reg_map[name] = f"c{c_idx}"
                c_idx += 1
    relabeled = canon
    for old, new in sorted(reg_map.items(), key=lambda kv: -len(kv[0])):
        relabeled = re.sub(rf"\b{re.escape(old)}\b", new, relabeled)
    relabel_h = _sha256(relabeled)
    return canon_h, relabel_h


class DecontaminatorV3:
    """One-way hash decontamination index (safe for Git, zero raw text stored)."""

    def __init__(self) -> None:
        self.exact_hashes: set[str] = set()
        self.shingle_hashes: set[str] = set()
        self.code_ast_hashes: set[str] = set()
        self.circuit_hashes: set[str] = set()
        self.sources: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def add_legacy_hash_files(self, benchmarks_dir: Path) -> int:
        """Load ALL legacy benchmark hash JSON files under benchmarks/."""
        added = 0
        hash_fields = (
            "canonical_hashes",
            "relabel_hashes",
            "net_new_canonical_hashes",
            "net_new_relabel_hashes",
            "dsl_canonical_hashes",
            "dsl_relabel_hashes",
            "qasm_norm_seq_hashes",
            "qasm_wl_dag_hashes",
            "qasm_skeleton_hashes",
            "raw_sha256_hashes",
            "physics_problem_hashes",
            "task_hashes",
        )
        for p in sorted(glob.glob(str(benchmarks_dir / "*" / "*hashes*.json"))):
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            src_name = f"legacy_hash:{Path(p).parent.name}"
            for fld in hash_fields:
                vals = data.get(fld)
                if isinstance(vals, list):
                    for h in vals:
                        if isinstance(h, str) and len(h) >= 12:
                            self.circuit_hashes.add(h)
                            self.sources[src_name]["circuit_hashes"] += 1
                            added += 1
                elif isinstance(vals, dict):
                    for h in vals.values():
                        if isinstance(h, str) and len(h) >= 12:
                            self.circuit_hashes.add(h)
                            self.sources[src_name]["circuit_hashes"] += 1
                            added += 1
                        elif isinstance(h, dict):
                            for sub_h in h.values():
                                if isinstance(sub_h, str) and len(sub_h) >= 12:
                                    self.circuit_hashes.add(sub_h)
                                    self.sources[src_name]["circuit_hashes"] += 1
                                    added += 1
        return added

    def add_eval_item(
        self,
        source_name: str,
        texts: Iterable[str],
        code_texts: Iterable[str] = (),
        qasm_texts: Iterable[str] = (),
        shingle_stride: int = 1,
    ) -> None:
        """Index an evaluation item (question + solution + code + qasm) using one-way hashes only."""
        self.sources[source_name]["items"] += 1
        for txt in texts:
            if not txt:
                continue
            norm = normalize_latex_safe(txt)
            if len(norm) >= 40:
                self.exact_hashes.add(_sha256(norm))
                self.sources[source_name]["exact_hashes"] += 1
            for sh in extract_shingles(txt, n=13, stride=shingle_stride):
                self.shingle_hashes.add(sh)
                self.sources[source_name]["shingles"] += 1
        for code in code_texts:
            if not code:
                continue
            # Also index cleaned code text exact hash
            c_norm = _RE_WS.sub(" ", _RE_CODE_COMMENTS.sub(" ", code)).strip()
            if len(c_norm) >= 60:
                self.exact_hashes.add(_sha256(c_norm))
            for ah in extract_python_ast_hashes(code):
                self.code_ast_hashes.add(ah)
                self.sources[source_name]["code_ast"] += 1
        for qasm in qasm_texts:
            if not qasm:
                continue
            ch, rh = canonicalize_qasm(qasm)
            self.circuit_hashes.add(ch)
            self.circuit_hashes.add(rh)
            self.sources[source_name]["circuit_hashes"] += 2

    def check_doc(
        self,
        text: str,
        *,
        is_code: bool = False,
        is_qasm: bool = False,
        min_shingle_hits: int = 2,
    ) -> tuple[bool, str]:
        """Check whether a training document is contaminated.

        Requires either:
          - Exact normalized hash hit;
          - Circuit canonical/relabel hash hit (for QASM docs);
          - Code AST function-body hash hit (for Python code docs);
          - >= `min_shingle_hits` distinct 13-gram hits (prevents single-sentence coincidence while
            catching full questions or paraphrased problem statements reliably).
        """
        if not text:
            return False, ""

        # 1. Circuit canonical/relabel check
        if is_qasm or _RE_QASM_HEADER.search(text[:500]):
            ch, rh = canonicalize_qasm(text)
            if ch in self.circuit_hashes or rh in self.circuit_hashes:
                return True, "circuit_hash_hit"
            # For pure QASM files, never apply prose 13-gram matching (gate syntax boilerplate)
            if is_qasm:
                return False, ""

        # 2. Exact normalized text hash
        norm = normalize_latex_safe(text)
        if len(norm) >= 40 and _sha256(norm) in self.exact_hashes:
            return True, "exact_hash_hit"

        # 3. Code AST hash
        if is_code:
            c_norm = _RE_WS.sub(" ", _RE_CODE_COMMENTS.sub(" ", text)).strip()
            if len(c_norm) >= 60 and _sha256(c_norm) in self.exact_hashes:
                return True, "code_exact_hit"
            for ah in extract_python_ast_hashes(text):
                if ah in self.code_ast_hashes:
                    return True, "code_ast_hit"

        # 4. LaTeX-safe 13-gram check (fast stride=2 for very long documents >20K chars, stride=1 otherwise)
        stride = 2 if len(text) > 20_000 else 1
        hits = 0
        seen_hits: set[str] = set()
        for sh in extract_shingles(text, n=13, stride=stride):
            if sh in self.shingle_hashes and sh not in seen_hits:
                seen_hits.add(sh)
                hits += 1
                if hits >= min_shingle_hits:
                    return True, f"shingle_13gram_hits>={min_shingle_hits}"

        return False, ""

    def save(self, out_path: Path) -> dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "3.0.0",
            "one_way_hashes_only": True,
            "counts": {
                "exact_hashes": len(self.exact_hashes),
                "shingle_13gram_hashes": len(self.shingle_hashes),
                "code_ast_hashes": len(self.code_ast_hashes),
                "circuit_hashes": len(self.circuit_hashes),
                "n_sources": len(self.sources),
            },
            "sources": {k: dict(v) for k, v in sorted(self.sources.items())},
            "exact_hashes": sorted(self.exact_hashes),
            "shingle_hashes": sorted(self.shingle_hashes),
            "code_ast_hashes": sorted(self.code_ast_hashes),
            "circuit_hashes": sorted(self.circuit_hashes),
        }
        serialized = json.dumps(payload, ensure_ascii=False)
        tmp_path = out_path.with_name(out_path.name + ".tmp")
        if str(out_path).endswith(".gz"):
            with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
                gz.write(serialized)
        else:
            tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(out_path)
        return payload["counts"]

    @classmethod
    def load(cls, path: Path) -> "DecontaminatorV3":
        if str(path).endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as gz:
                data = json.load(gz)
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        inst = cls()
        inst.exact_hashes = set(data.get("exact_hashes", []))
        inst.shingle_hashes = set(data.get("shingle_hashes", []))
        inst.code_ast_hashes = set(data.get("code_ast_hashes", []))
        inst.circuit_hashes = set(data.get("circuit_hashes", []))
        for k, v in (data.get("sources") or {}).items():
            inst.sources[k] = defaultdict(int, v)
        return inst
