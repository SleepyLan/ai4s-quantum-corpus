#!/usr/bin/env python3
"""Step 4C-2 — Pass 2: Source-Specific Tailored Deep Cleaning + MinHash LSH Near-Dedup + Method-1 IR Norm.

Driven directly by the stratified sampling diagnosis (`sample_and_diagnose.py`), every dataset family
receives bespoke cleaning rules tailored to its exact structural defects:
  - `arxiv_scientific`: Strip LaTeX preambles/comments/TikZ/author boilerplate, cut trailing
    References/Bibliography sections, chunk ultra-long papers cleanly at section boundaries.
  - `stackexchange_qa`: Strip HTML/image-stub/edit boilerplate, drop link-only/low-quality answers,
    normalize MathJax formatting.
  - `textbooks_courses`: Strip MDX JSX imports/components/YAML frontmatter, nav/attribution chrome,
    drop deprecated Qiskit 0.x tutorials, format ECZoo YAML cleanly.
  - `pdf_lectures_web`: Rejoin PDF line-break hyphenations, fix Unicode ligatures (`fi/fl/ff`),
    strip page headers/footers & nLab/Quantiki navigation chrome.
  - `encyclopedia_wiki`: Strip `[1]`/`[citation needed]`/`[edit]` markers, cut trailing
    See-also/References/External-links/参考文献/外部链接 sections, drop stub articles.
  - `quantum_sdk_code`: Enforce 100% Python AST parse validity, strip repeated Apache/MIT copyright
    headers, drop auto-generated files & deprecated Qiskit 0.x modules, apply Method-1 normalization
    (rational pi + 5 sig figs + operator spacing) to all `.qasm` files.
  - `general_replay`: Enforce Python AST on Python files, strip copyright headers & auto-gen code,
    apply Gopher/FineWeb line-repetition & alpha-ratio quality filters.
  - Cross-corpus **MinHash + LSH near-dedup** (64 permutations, 8x8 bands, Jaccard >= 0.85),
    strictly prioritizing **Tier-1 permissive** over **Tier-2 research/SA**!
  - Final **Tier-1 / Tier-2 physical separation** + **Decontam v3.0 re-verification**!
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from decontam_v3 import DecontaminatorV3  # noqa: E402

# ---------------------------------------------------------------------------
# Method-1 Physical Normalization for OpenQASM / Quantum IR (Zero BPE change!)
# ---------------------------------------------------------------------------
RE_QASM_FLOAT = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d{6,}(?:[eE][+-]?\d+)?)")
RE_UNSPACED_PI_OP = re.compile(r"(-?)(\d+\s*\*\s*)?pi\s*/\s*(\d+)")
RE_NEG_PI = re.compile(r"\(\s*-pi\b")


def normalize_qasm_method1(text: str) -> str:
    """Rationalize k*pi/2^m & k*pi/3 multiples, clamp remaining floats to 5 sig figs, add operator spacing."""
    def repl_float(m: re.Match) -> str:
        s = m.group(1)
        try:
            v = float(s)
        except ValueError:
            return s
        if abs(v) < 1e-12:
            return "0"
        # Check exact rational multiple of pi (denominators up to 16)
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
    # Fix `-pi/2` -> `- pi / 2` and `(-pi` -> `( - pi` so Qwen3 never splits `-p` + `i`!
    out = re.sub(r"(-)\s*pi\s*/\s*(\d+)", r"- pi / \2", out)
    out = re.sub(r"(?<!\s)-pi\b", " - pi", out)
    out = re.sub(r"\(\s*-\s*pi\b", "( - pi", out)
    out = re.sub(r"\b(\d+)\*pi\b", r"\1 * pi", out)
    out = re.sub(r"\bpi/(\d+)\b", r"pi / \1", out)
    return out


# ---------------------------------------------------------------------------
# Per-Source Tailored Cleaners
# ---------------------------------------------------------------------------
RE_BIB_CUT = re.compile(
    r"(?im)^(?:#{1,4}\s*(?:references|bibliography|acknowledg(?:e)?ments?|works cited)\b|"
    r"\\(?:section|subsection)\*?\{(?:References|Bibliography|Acknowledgments?)\}|"
    r"\\begin\{thebibliography\}|"
    r"(?:References|Bibliography)\s*\n(?:\[\d+\]|1\.))"
)
RE_TIKZ_BLOCK = re.compile(r"\\begin\{(?:tikzpicture|pgfpicture)\}[\s\S]*?\\end\{(?:tikzpicture|pgfpicture)\}")
RE_LATEX_PREAMBLE = re.compile(r"^[\s\S]{0,12000}?\\begin\{document\}", re.S)
RE_LATEX_COMMENT = re.compile(r"(?m)(?<!\\)%[^\n]*$")
RE_MDX_IMPORT = re.compile(r"(?m)^(?:import\s+[^\n]+from\s+['\"][^'\"]+['\"];?|export\s+default\s+[^\n]+)$")
RE_MDX_TAG = re.compile(r"</?(?:Admonition|Tabs|TabItem|CodeTabs|Card|CardGroup|Callout|Details|Note|Warning|Tip|Info|Grid|Column|Row|Image|Figure|Video|Interactive)[^>]*>")
RE_YAML_FM = re.compile(r"\A---\n[\s\S]{1,2500}?\n---\n+")
RE_HTML_TAG = re.compile(r"</?(?:div|span|p|br|table|thead|tbody|tr|td|th|img|a|section|article|header|footer|nav|aside|ul|ol|li|sup|sub|small|strong|em|b|i)\b[^>]*>", re.I)
RE_WIKI_TAIL = re.compile(r"(?im)^(?:==+\s*|#{1,4}\s*)(?:See also|References|External links|Further reading|Notes and references|Bibliography|Notes|Sources|参考文献|参见|外部链接|注释|延伸阅读)\s*(?:==+)?\s*$")
RE_WIKI_CITE = re.compile(r"(?:\[\d{1,3}\]|\[(?:citation needed|edit|clarification needed|dubious|better source needed|来源请求|编辑)\])", re.I)
RE_PDF_HYPHEN = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
RE_PDF_PAGE_LINE = re.compile(r"(?m)^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\d{1,4}\s*|\-\s*\d+\s*\-)\s*$")
RE_SE_IMG_STUB = re.compile(r"!\[enter image description here\]\([^)]+\)", re.I)
RE_QISKIT_0X = re.compile(r"(?:\bAer\.get_backend\b|from\s+qiskit\s+import\s+[^\n]*\bexecute\b|\bqiskit\.(?:aqua|ignis|IBMQ|tools)\b)")
RE_AUTOGEN = re.compile(r"(?i)(?:do not edit|auto-?generated by|generated by protoc|this file is automatically generated)")
RE_URL = re.compile(r"https?://\S+")
LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\u2212": "-"})


def strip_copyright_header(code: str) -> str:
    lines = code.splitlines()
    i = 0
    while i < min(len(lines), 40):
        st = lines[i].strip()
        if st == "" or st.startswith(("#", "//", "/*", "*", "--", '"""', "'''")):
            i += 1
        else:
            break
    head = "\n".join(lines[:i]).lower()
    if any(k in head for k in ("apache license", "copyright", "mit license", "licensed under", "bsd ", "spdx-license")):
        return "\n".join(lines[i:]).lstrip()
    return code


def clean_arxiv_scientific(txt: str) -> list[str]:
    s = RE_LATEX_PREAMBLE.sub("", txt)
    s = RE_TIKZ_BLOCK.sub("", s)
    s = RE_LATEX_COMMENT.sub("", s)
    s = s.replace("\\end{document}", "")
    m = RE_BIB_CUT.search(s)
    if m and m.start() > len(s) * 0.35:
        s = s[: m.start()]
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) < 300:
        return []
    # Chunk long papers (>24K chars) cleanly on paragraph boundaries so 8K/16K models stay coherent
    if len(s) <= 28_000:
        return [s]
    chunks: list[str] = []
    paras = s.split("\n\n")
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur_len + len(p) > 20_000 and cur:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur and cur_len >= 500:
        chunks.append("\n\n".join(cur))
    return chunks[:8]


def clean_stackexchange(txt: str) -> list[str]:
    s = RE_SE_IMG_STUB.sub("", txt)
    s = RE_HTML_TAG.sub(" ", s)
    s = re.sub(r"(?im)^(?:edit\s*\d*:|thanks in advance[^\n]*|possible duplicate of[^\n]*)$", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) < 250:
        return []
    urls = len(RE_URL.findall(s))
    if urls >= 12 and (urls * 40 / max(1, len(s))) > 0.22:
        return []
    return [s]


def clean_textbooks_courses(txt: str, rec: dict[str, Any]) -> list[str]:
    if RE_QISKIT_0X.search(txt):
        return []
    s = RE_YAML_FM.sub("", txt)
    s = RE_MDX_IMPORT.sub("", s)
    s = RE_MDX_TAG.sub("", s)
    s = RE_HTML_TAG.sub(" ", s)
    m = RE_BIB_CUT.search(s)
    if m and m.start() > len(s) * 0.50:
        s = s[: m.start()]
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    if len(s) < 250:
        return []
    return [s]


def clean_pdf_lectures(txt: str) -> list[str]:
    s = txt.translate(LIGATURES)
    s = RE_PDF_HYPHEN.sub(r"\1\2", s)
    s = RE_PDF_PAGE_LINE.sub("", s)
    # Strip nLab/Quantiki nav boilerplate
    s = re.sub(r"(?i)(?:Last revised on [^\n]+|Edit\s*\|\s*History\s*\|\s*Print[^\n]*|Log in\s*\|\s*Create account[^\n]*)", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return [s] if len(s) >= 300 else []


def clean_wiki(txt: str) -> list[str]:
    m = RE_WIKI_TAIL.search(txt)
    if m and m.start() > 250:
        txt = txt[: m.start()]
    s = RE_WIKI_CITE.sub("", txt)
    s = RE_HTML_TAG.sub(" ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    # Drop short disambiguation/stub pages
    if len(s) < 400 or "may refer to:" in s[:250].lower():
        return []
    return [s]


def clean_sdk_code(txt: str, rec: dict[str, Any]) -> list[str]:
    ext = str(rec.get("ext") or "")
    if RE_AUTOGEN.search(txt[:1200]):
        return []
    if RE_QISKIT_0X.search(txt):
        return []
    s = strip_copyright_header(txt)
    if ext == ".qasm":
        s = normalize_qasm_method1(s)
    elif ext == ".py":
        try:
            ast.parse(s)
        except SyntaxError:
            return []
    s = re.sub(r"\n{4,}", "\n\n\n", s).strip()
    if len(s) < 200:
        return []
    # Prepend clean provenance header so model learns library context
    repo = str(rec.get("source") or "").replace("gh_", "")
    fp = str(rec.get("file_path") or "")
    if repo and fp and not s.startswith("# File:"):
        comment = "//" if ext in (".cpp", ".hpp", ".cc", ".h", ".rs", ".qs", ".qasm") else "#"
        s = f"{comment} File: {repo}/{fp}\n{s}"
    return [s]


def clean_general_replay(txt: str, rec: dict[str, Any]) -> list[str]:
    sub = str(rec.get("subtopic") or "")
    if sub.startswith("code_"):
        if RE_AUTOGEN.search(txt[:1200]):
            return []
        s = strip_copyright_header(txt)
        if sub == "code_python":
            try:
                ast.parse(s)
            except SyntaxError:
                return []
    else:
        s = RE_HTML_TAG.sub(" ", txt)
        s = RE_WIKI_CITE.sub("", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return [s] if len(s) >= 250 else []


def quality_gate(txt: str, is_code: bool, is_qasm: bool) -> tuple[bool, str]:
    """Universal Gopher/FineWeb post-clean quality gate."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(lines) >= 12:
        dup_ratio = 1.0 - len(set(lines)) / len(lines)
        if dup_ratio > 0.35:
            return False, "high_line_repetition"
    if not is_code and not is_qasm:
        alpha = sum(1 for c in txt if c.isalpha() or ("\u4e00" <= c <= "\u9fff"))
        if alpha / max(1, len(txt)) < 0.38:
            return False, "low_alpha_garble"
    return True, ""


# ---------------------------------------------------------------------------
# Fast Streaming MinHash + LSH Near-Deduplication (64 perms, 8x8 bands)
# ---------------------------------------------------------------------------
_MH_PRIME = (1 << 31) - 1
_MH_SEEDS = [(i * 2654435761 + 17) % _MH_PRIME for i in range(64)]
_MH_B = [(i * 40503 + 12345) % _MH_PRIME for i in range(64)]
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]")


class FastLSHDedup:
    """Memory-lean 8-band x 8-row MinHash LSH (catches Jaccard >= ~0.85 near-duplicates)."""

    def __init__(self) -> None:
        self.bands: list[set[bytes]] = [set() for _ in range(8)]

    def is_near_dup_and_add(self, text: str) -> bool:
        toks = _RE_SHINGLE_TOK.findall(text[:12_000].lower())
        if len(toks) < 25:
            return False
        # 5-word shingles, sampled up to 250 shingles per doc for O(1) speed
        step = max(1, (len(toks) - 5) // 250)
        sh_hashes = []
        for i in range(0, len(toks) - 4, step):
            h = int.from_bytes(
                hashlib.blake2b(" ".join(toks[i : i + 5]).encode("utf-8"), digest_size=4).digest(),
                "little",
            ) & 0x7FFFFFFF
            sh_hashes.append(h)
        if len(sh_hashes) < 10:
            return False

        sig = [min(((a * h + b) % _MH_PRIME) for h in sh_hashes) for a, b in zip(_MH_SEEDS, _MH_B)]
        # Check bands
        band_keys = [
            hashlib.blake2b(bytes(str(sig[bi * 8 : (bi + 1) * 8]), "ascii"), digest_size=8).digest()
            for bi in range(8)
        ]
        hit_bands = sum(1 for bi, k in enumerate(band_keys) if k in self.bands[bi])
        if hit_bands >= 2:  # >= 2 of 8 bands matching => high-precision near-dup (~Jaccard >= 0.82)
            return True
        for bi, k in enumerate(band_keys):
            self.bands[bi].add(k)
        return False


def clean_circuits_ir(txt: str) -> list[str]:
    s = normalize_qasm_method1(txt)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return [s] if len(s) >= 120 else []


def profile_for_source(source_key: str) -> str:
    if any(k in source_key for k in ("arxiv", "pes2o")):
        return "arxiv_scientific"
    if any(k in source_key for k in ("stackexchange", "se_full")):
        return "stackexchange_qa"
    if any(k in source_key for k in ("libretexts", "pressbooks", "oercommons", "doab", "courses_books")):
        return "textbooks_courses"
    if "web_lectures" in source_key:
        return "pdf_lectures_web"
    if any(k in source_key for k in ("wikimedia", "wiki_crawl")):
        return "encyclopedia_wiki"
    if "sdk_code" in source_key:
        return "quantum_sdk_code"
    if "v2_circuits" in source_key:
        return "v2_circuits_ir"
    if "replay" in source_key:
        return "general_replay"
    return "general_replay"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--decontam-index", required=True)
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    p1_dir = wdir / "pass1_clean"
    p2_dir = wdir / "pass2_clean"
    t1_dir = p2_dir / "tier1_permissive"
    t2_dir = p2_dir / "tier2_research_sa"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t2_dir.mkdir(parents=True, exist_ok=True)

    decontam = DecontaminatorV3.load(Path(args.decontam_index)) if Path(args.decontam_index).exists() else None
    lsh = FastLSHDedup()
    seen_exact: set[str] = set()

    # Process Tier-1 permissive shards FIRST so near-dedup always retains the permissive copy!
    p1_shards = sorted(p1_dir.glob("p1_*.jsonl.zst"))
    def sort_key(p: Path) -> tuple[int, str]:
        nm = p.name
        is_t2 = any(k in nm for k in ("stackexchange", "se_full", "wikimedia", "wiki_crawl", "arxiv_live", "web_lectures"))
        return (1 if is_t2 else 0, nm)
    p1_shards.sort(key=sort_key)

    per_source_stats = []
    for sp in p1_shards:
        t0 = time.time()
        source_key = sp.name.replace("p1_", "").replace(".jsonl.zst", "")
        prof = profile_for_source(source_key)
        is_code_prof = (prof == "quantum_sdk_code")

        out_t1 = t1_dir / f"p2_{source_key}.jsonl.zst"
        out_t2 = t2_dir / f"p2_{source_key}.jsonl.zst"
        cctx = zstd.ZstdCompressor(level=5)
        dctx = zstd.ZstdDecompressor()

        st = {
            "source": source_key,
            "profile": prof,
            "p1_in_docs": 0,
            "p2_out_docs": 0,
            "t1_docs": 0,
            "t2_docs": 0,
            "p1_utf8_mb": 0.0,
            "p2_utf8_mb": 0.0,
            "dropped": defaultdict(int),
        }
        in_bytes = 0
        out_bytes = 0

        with open(sp, "rb") as fin, dctx.stream_reader(fin) as reader, \
             open(out_t1, "wb") as ft1, cctx.stream_writer(ft1) as ct1, \
             open(out_t2, "wb") as ft2, cctx.stream_writer(ft2) as ct2:
            w1 = io.TextIOWrapper(ct1, encoding="utf-8")
            w2 = io.TextIOWrapper(ct2, encoding="utf-8")
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                txt = str(rec.get("text") or "")
                st["p1_in_docs"] += 1
                in_bytes += len(txt.encode("utf-8", errors="ignore"))

                if prof == "arxiv_scientific":
                    pieces = clean_arxiv_scientific(txt)
                elif prof == "stackexchange_qa":
                    pieces = clean_stackexchange(txt)
                elif prof == "textbooks_courses":
                    pieces = clean_textbooks_courses(txt, rec)
                elif prof == "pdf_lectures_web":
                    pieces = clean_pdf_lectures(txt)
                elif prof == "encyclopedia_wiki":
                    pieces = clean_wiki(txt)
                elif prof == "quantum_sdk_code":
                    pieces = clean_sdk_code(txt, rec)
                elif prof == "v2_circuits_ir":
                    pieces = clean_circuits_ir(txt)
                else:
                    pieces = clean_general_replay(txt, rec)

                if not pieces:
                    st["dropped"][f"profile_filter:{prof}"] += 1
                    continue

                ext = str(rec.get("ext") or "")
                doc_is_code = is_code_prof or str(rec.get("subtopic", "")).startswith("code_") or ext in (".py", ".cpp", ".hpp", ".rs", ".jl", ".qs")
                doc_is_qasm = (ext == ".qasm")

                for pi, piece in enumerate(pieces):
                    ok, q_reason = quality_gate(piece, doc_is_code, doc_is_qasm)
                    if not ok:
                        st["dropped"][q_reason] += 1
                        continue
                    eh = hashlib.sha256(piece.encode("utf-8")).hexdigest()
                    if eh in seen_exact:
                        st["dropped"]["p2_exact_dup"] += 1
                        continue
                    if lsh.is_near_dup_and_add(piece):
                        st["dropped"]["minhash_near_dup"] += 1
                        continue
                    seen_exact.add(eh)
                    if decontam is not None:
                        bad, d_reason = decontam.check_doc(piece, is_code=doc_is_code, is_qasm=doc_is_qasm)
                        if bad:
                            st["dropped"][f"decontam:{d_reason}"] += 1
                            continue

                    out_rec = dict(rec)
                    out_rec["text"] = piece
                    out_rec["cleaning_profile"] = prof
                    if len(pieces) > 1:
                        out_rec["id"] = f"{rec.get('id')}#chunk{pi+1}"
                    tier = str(out_rec.get("license_tier") or "tier1_permissive")
                    if tier == "tier2_research_sa":
                        w2.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        st["t2_docs"] += 1
                    else:
                        w1.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        st["t1_docs"] += 1
                    st["p2_out_docs"] += 1
                    out_bytes += len(piece.encode("utf-8", errors="ignore"))
            w1.flush()
            w2.flush()

        # Remove empty tier files cleanly
        if st["t1_docs"] == 0 and out_t1.exists():
            out_t1.unlink()
        if st["t2_docs"] == 0 and out_t2.exists():
            out_t2.unlink()

        st["p1_utf8_mb"] = round(in_bytes / 1e6, 2)
        st["p2_utf8_mb"] = round(out_bytes / 1e6, 2)
        st["dropped"] = dict(st["dropped"])
        st["elapsed_s"] = round(time.time() - t0, 1)
        per_source_stats.append(st)
        print(
            f"[PASS2] {source_key:<30} [{prof:<17}] {st['p1_in_docs']:>7} -> {st['p2_out_docs']:>7} "
            f"(T1={st['t1_docs']}, T2={st['t2_docs']}) {st['p1_utf8_mb']:>6.1f}->{st['p2_utf8_mb']:>6.1f} MB "
            f"drops={st['dropped']}",
            flush=True,
        )

    summary = {
        "stage": "pass2_tailored_deep_clean",
        "total_p1_docs": sum(x["p1_in_docs"] for x in per_source_stats),
        "total_p2_docs": sum(x["p2_out_docs"] for x in per_source_stats),
        "total_t1_docs": sum(x["t1_docs"] for x in per_source_stats),
        "total_t2_docs": sum(x["t2_docs"] for x in per_source_stats),
        "total_p1_utf8_mb": round(sum(x["p1_utf8_mb"] for x in per_source_stats), 2),
        "total_p2_utf8_mb": round(sum(x["p2_utf8_mb"] for x in per_source_stats), 2),
        "shards": per_source_stats,
    }
    (wdir / "v3_pass2_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS2-DONE] total={summary['total_p2_docs']:,} docs (T1={summary['total_t1_docs']:,}, T2={summary['total_t2_docs']:,}), {summary['total_p2_utf8_mb']:.1f} MB UTF-8", flush=True)


if __name__ == "__main__":
    main()
