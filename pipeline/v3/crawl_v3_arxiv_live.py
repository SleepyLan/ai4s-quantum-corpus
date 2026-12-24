#!/usr/bin/env python3
"""Engine 1B (v3.0 Upgraded): Polite Live arXiv 2024-2026 HTML + /e-print/ LaTeX Crawler.

Targets fresh 2024-2026 papers in `quant-ph`, `physics.atom-ph`, `cond-mat.supr-con`,
`cond-mat.mes-hall`, `cond-mat.quant-gas`, and `math-ph`:
  - Uses official `export.arxiv.org/api/query` (rate-limited, polite User-Agent) to discover
    recent 2024-2026 IDs with full category & license metadata.
  - Primary full-text fetch: arXiv native HTML (`https://arxiv.org/html/{id}`), preserving
    LaTeX math from `<math alttext="...">` and stripping nav/scripts/styles.
  - Fallback full-text fetch: arXiv LaTeX source (`https://export.arxiv.org/e-print/{id}`
    then `https://arxiv.org/e-print/{id}`), extracting main `.tex` + local `\\input`/`\\include`
    files from `.tar.gz`/`.gz`/plain `.tex` (with streaming size cap to avoid giant figure tarballs).
  - Incremental JSONL checkpointing & resume so zero progress is ever lost.
  - Early Held-out BPB staging: immediately writes `heldout_staging` once enough clean
    2024-2026 primary `quant-ph` candidates are fetched, strictly separated from training!
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import re
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

import zstandard as zstd
from bs4 import BeautifulSoup

ARXIV_API = "https://export.arxiv.org/api/query"
UA = "AI4S-Quantum-Corpus-Research-Crawler/3.0 (academic open-science corpus; polite)"

# Discovery plan: newest papers first across core quantum/physics categories
CATEGORIES = [
    ("quant-ph", 950),
    ("physics.atom-ph", 250),
    ("cond-mat.supr-con", 220),
    ("cond-mat.mes-hall", 220),
    ("cond-mat.quant-gas", 180),
    ("math-ph", 220),
]

# Exclude cross-lists into non-target domains (medical/bio/finance/CV/social)
BLOCKED_CAT_PREFIXES = (
    "q-bio.",
    "q-fin.",
    "econ.",
    "physics.med-ph",
    "physics.bio-ph",
    "physics.soc-ph",
    "physics.ed-ph",
    "physics.hist-ph",
    "physics.pop-ph",
    "cs.CV",
    "cs.CL",
    "cs.SI",
    "cs.CY",
    "cs.HC",
    "cs.IR",
    "cs.MM",
    "cs.SD",
)

RE_NC_LIC = re.compile(
    r"(?:cc[\s\-_]*by[\s\-_]*nc(?:\b|[\-_]?(?:sa|nd|\d))|\bby[\-_]nc\b|non[\-\s]?commercial|creativecommons\.org/licenses/by-nc)",
    re.I,
)
RE_LATEX_INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
RE_LATEX_BEGIN_DOC = re.compile(r"\\begin\{document\}")
RE_LATEX_END_DOC = re.compile(r"\\end\{document\}")
RE_LATEX_COMMENT = re.compile(r"(?m)(?<!\\)%[^\n]*$")
RE_TIKZ = re.compile(
    r"\\begin\{(?:tikzpicture|pgfpicture|pspicture|asy)\}[\s\S]*?\\end\{(?:tikzpicture|pgfpicture|pspicture|asy)\}",
    re.I,
)
RE_THEBIB = re.compile(r"\\begin\{thebibliography\}[\s\S]*?(?:\\end\{thebibliography\}|\Z)", re.I)

MAX_EPRINT_BYTES = 3_500_000  # 3.5 MB cap prevents hanging on multi-10MB figure archives


class RateLimiter:
    """Thread-safe polite pacing limiter."""

    def __init__(self, min_interval_s: float = 0.28) -> None:
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._next_ts = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                sleep_s = self._next_ts - now
                self._next_ts += self.min_interval_s
            else:
                sleep_s = 0.0
                self._next_ts = now + self.min_interval_s
        if sleep_s > 0:
            time.sleep(sleep_s)

    def backoff(self, seconds: float) -> None:
        with self._lock:
            self._next_ts = max(self._next_ts, time.monotonic() + seconds)


def query_arxiv_ids(cat: str, max_results: int, min_year: int = 2024) -> list[dict[str, Any]]:
    """Query arXiv Atom API for recent papers in `cat` published >= min_year."""
    papers: list[dict[str, Any]] = []
    batch = 200
    ns = {
        "a": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    for start in range(0, max_results, batch):
        cnt = min(batch, max_results - start)
        q = urllib.parse.urlencode(
            {
                "search_query": f"cat:{cat}",
                "start": start,
                "max_results": cnt,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"{ARXIV_API}?{q}"
        xml_bytes = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                        raw = gzip.decompress(raw)
                    xml_bytes = raw
                break
            except Exception as e:
                print(f"[ARXIV-WARN] API {cat} start={start} try={attempt+1}: {e}", flush=True)
                time.sleep(3.0 * (attempt + 1))
        if not xml_bytes:
            continue

        root = ET.fromstring(xml_bytes)
        entries = root.findall("a:entry", ns)
        if not entries:
            break
        for ent in entries:
            raw_id = (ent.findtext("a:id", "", ns) or "").strip()
            aid = raw_id.rsplit("/", 1)[-1]
            if not aid:
                continue
            pub = (ent.findtext("a:published", "", ns) or "")[:10]
            try:
                pub_year = int(pub[:4])
            except ValueError:
                pub_year = 0
            if pub_year < min_year:
                continue
            title = " ".join((ent.findtext("a:title", "", ns) or "").split())
            summary = " ".join((ent.findtext("a:summary", "", ns) or "").split())
            prim_el = ent.find("arxiv:primary_category", ns)
            primary_cat = (prim_el.get("term") if prim_el is not None else cat) or cat
            all_cats = [c.get("term", "") for c in ent.findall("a:category", ns) if c.get("term")]
            authors = [
                " ".join((au.findtext("a:name", "", ns) or "").split())
                for au in ent.findall("a:author", ns)
            ]
            # Check for blocked cross-listed categories
            if any(c.startswith(BLOCKED_CAT_PREFIXES) for c in all_cats):
                continue
            papers.append(
                {
                    "arxiv_id": aid,
                    "base_id": re.sub(r"v\d+$", "", aid),
                    "query_category": cat,
                    "primary_category": primary_cat,
                    "categories": all_cats,
                    "title": title,
                    "abstract": summary,
                    "authors": authors[:15],
                    "published": pub,
                }
            )
        time.sleep(1.8)
    print(f"[ARXIV-DISCOVER] {cat:<22} -> {len(papers)} recent ({min_year}+) papers", flush=True)
    return papers


def _http_get_bytes(
    url: str,
    limiter: RateLimiter,
    timeout: int = 25,
    max_bytes: int | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    """Polite GET with gzip support, streaming byte cap, and 429/503 retry."""
    headers = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
    for attempt in range(3):
        limiter.wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                clen = resp.headers.get("Content-Length")
                if max_bytes and clen and clen.isdigit() and int(clen) > max_bytes:
                    return 413, b"", dict(resp.headers)
                if max_bytes:
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        buf = resp.read(65536)
                        if not buf:
                            break
                        total += len(buf)
                        if total > max_bytes:
                            return 413, b"", dict(resp.headers)
                        chunks.append(buf)
                    data = b"".join(chunks)
                else:
                    data = resp.read()
                ce = (resp.headers.get("Content-Encoding") or "").lower()
                if ce == "gzip" and data[:2] == b"\x1f\x8b":
                    try:
                        data = gzip.decompress(data)
                    except Exception:
                        pass
                return status, data, dict(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                wait_s = 6.0 * (attempt + 1) + random.uniform(0.5, 2.0)
                limiter.backoff(wait_s)
                time.sleep(wait_s)
                continue
            return e.code, b"", {}
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return 0, b"", {}
    return 0, b"", {}


def parse_arxiv_html(raw_html: str) -> tuple[str | None, str]:
    """Parse arXiv LaTeXML HTML into clean Markdown-LaTeX prose + detected license string."""
    if len(raw_html) < 2500:
        return None, ""
    # Extract license URL if embedded in HTML footer/meta
    lic_raw = ""
    m_lic = re.search(r"https?://creativecommons\.org/licenses/[a-z0-9\-/\.]+", raw_html, re.I)
    if m_lic:
        lic_raw = m_lic.group(0)
        if RE_NC_LIC.search(lic_raw):
            return None, lic_raw

    soup = BeautifulSoup(raw_html, "html.parser")
    article = soup.find("article") or soup.find("div", class_="ltx_page_main") or soup.body
    if article is None:
        return None, lic_raw

    # Strip non-content HTML chrome, nav, scripts, bibliography, acknowledgements, author blocks
    for bad in article.find_all(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        bad.decompose()
    drop_classes = (
        "ltx_page_navbar",
        "ltx_page_header",
        "ltx_page_footer",
        "ltx_bibliography",
        "ltx_role_acknowledgements",
        "ltx_acknowledgements",
        "ltx_authors",
        "ltx_dates",
        "ltx_note_content",
        "ltx_ERROR",
        "ltx_toc",
        "package-alerts",
        "ar5iv-footer",
    )
    for cls in drop_classes:
        for el in article.find_all(class_=cls):
            el.decompose()

    # Replace <math alttext="..."> with clean $...$ or $$...$$ LaTeX (drop LaTeXML SVG/PGF picture blobs!)
    for math_el in article.find_all("math"):
        alt = (math_el.get("alttext") or "").strip()
        if alt:
            if "\\lxSVG@" in alt or "\\pgfpicture" in alt or "\\lx@inpgf" in alt:
                math_el.decompose()
                continue
            # Normalize excessive whitespace inside alttext
            alt = re.sub(r"\s+", " ", alt)
            disp = (math_el.get("display") or "").lower() == "block"
            math_el.replace_with(f"\n\n$$ {alt} $$\n\n" if disp else f" ${alt}$ ")
        else:
            txt_m = math_el.get_text(" ", strip=True)
            math_el.replace_with(f" {txt_m} " if txt_m else "")

    # Preserve <cite> inline text cleanly (e.g., "[12]") so prose never breaks into "Ref.," or "et al.."
    for cite_el in article.find_all("cite"):
        ctxt = " ".join(cite_el.get_text("", strip=False).split())
        cite_el.replace_with(f" {ctxt} " if ctxt else "")

    # Strip LaTeXML equation number cells (`ltx_eqn_eqno`) cleanly so standalone `(2.1)` lines never leak
    for eqno in article.find_all(class_="ltx_eqn_eqno"):
        eqno.decompose()

    # Convert section headings to Markdown headings
    for level, tag in ((2, "h2"), (3, "h3"), (4, "h4"), (5, "h5")):
        for h in article.find_all(tag):
            htxt = " ".join(h.get_text(" ", strip=True).split())
            if htxt:
                h.replace_with(f"\n\n{'#' * level} {htxt}\n\n")
            else:
                h.decompose()

    # Drop title h1 (we prepend canonical `# {title}` from metadata to avoid duplication)
    for h1 in article.find_all("h1"):
        h1.decompose()

    # Insert clean paragraph breaks ONLY at block boundaries (never split inline tags onto newlines!)
    for blk in article.find_all(["p", "li", "tr", "blockquote", "pre", "figcaption", "dt", "dd"]):
        blk.insert_before("\n\n")
        blk.insert_after("\n\n")
    for div in article.find_all("div", class_=re.compile(r"ltx_para|ltx_abstract|ltx_theorem|ltx_proof|ltx_equation")):
        div.insert_before("\n\n")
        div.insert_after("\n\n")

    text = article.get_text("", strip=False)
    # Normalize each paragraph cleanly without introducing spaces before punctuation
    raw_paras = re.split(r"\n{2,}", text)
    clean_paras: list[str] = []
    for para in raw_paras:
        p = re.sub(r"[ \t\r\n]+", " ", para).strip()
        if not p:
            continue
        p = re.sub(r"(?<!\\)[ \t]+([,.;:?!\)\]])", r"\1", p)
        p = re.sub(r"(?<!\\)([\(\[])[ \t]+", r"\1", p)
        clean_paras.append(p)

    out = "\n\n".join(clean_paras)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return (out if len(out) >= 1500 else None), lic_raw


def _extract_tex_from_eprint(blob: bytes) -> str | None:
    """Extract main LaTeX document (resolving local \\input/\\include) from tar.gz / gz / raw tex."""
    if not blob or blob[:5] == b"%PDF-":
        return None

    tex_files: dict[str, str] = {}
    # 1. Try tar / tar.gz / tar.bz2
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
            for mem in tf.getmembers():
                if not mem.isfile() or mem.size > 2_000_000:
                    continue
                nm = mem.name.lstrip("./")
                if nm.lower().endswith(".tex"):
                    f = tf.extractfile(mem)
                    if f is not None:
                        tex_files[nm] = f.read().decode("utf-8", errors="ignore")
    except Exception:
        pass

    # 2. Fallback: single gzipped .tex or plain .tex
    if not tex_files:
        raw = blob
        if blob[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(blob)
            except Exception:
                return None
        if raw[:5] == b"%PDF-":
            return None
        txt = raw.decode("utf-8", errors="ignore")
        if "\\begin{document}" in txt or "\\section" in txt:
            tex_files["main.tex"] = txt

    if not tex_files:
        return None

    # Pick main .tex: contains \begin{document} (preferring one with \documentclass or longest)
    candidates = [
        (k, v)
        for k, v in tex_files.items()
        if RE_LATEX_BEGIN_DOC.search(v)
    ]
    if candidates:
        candidates.sort(key=lambda kv: (1 if "\\documentclass" in kv[1] else 0, len(kv[1])), reverse=True)
        main_name, main_tex = candidates[0]
    else:
        main_name, main_tex = max(tex_files.items(), key=lambda kv: len(kv[1]))

    # Resolve local \input{...} / \include{...} recursively (depth <= 3)
    by_norm: dict[str, str] = {}
    for k, v in tex_files.items():
        by_norm[k] = v
        by_norm[k.rsplit(".", 1)[0]] = v
        base = k.rsplit("/", 1)[-1]
        by_norm.setdefault(base, v)
        by_norm.setdefault(base.rsplit(".", 1)[0], v)

    def resolve_inputs(src: str, depth: int = 0, seen: set[str] | None = None) -> str:
        if depth >= 3:
            return src
        seen = seen or {main_name}

        def _rep(m: re.Match) -> str:
            target = m.group(1).strip().lstrip("./")
            if target in seen:
                return ""
            sub = by_norm.get(target) or by_norm.get(f"{target}.tex")
            if sub is None:
                return ""
            return resolve_inputs(sub, depth + 1, seen | {target})

        return RE_LATEX_INPUT.sub(_rep, src)

    full_tex = resolve_inputs(main_tex)
    return tex_to_clean_markdown(full_tex)


def _strip_braced_cmd(s: str, cmd: str) -> str:
    """Remove \\cmd[opt]{...} with balanced brace matching."""
    pat = re.compile(rf"\\{cmd}\*?(?:\[[^\]]*\])?\s*\{{")
    out: list[str] = []
    pos = 0
    while True:
        m = pat.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos : m.start()])
        i = m.end()
        depth = 1
        n = len(s)
        while i < n and depth > 0:
            ch = s[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        pos = i
    return "".join(out)


def tex_to_clean_markdown(tex: str) -> str | None:
    """Convert raw arXiv LaTeX source into clean Markdown+LaTeX prose preserving equations."""
    s = RE_LATEX_COMMENT.sub("", tex)
    m_beg = RE_LATEX_BEGIN_DOC.search(s)
    if m_beg:
        s = s[m_beg.end() :]
    m_end = RE_LATEX_END_DOC.search(s)
    if m_end:
        s = s[: m_end.start()]
    s = RE_TIKZ.sub("", s)
    s = RE_THEBIB.sub("", s)

    # Strip header/metadata commands cleanly
    for cmd in (
        "title",
        "author",
        "affiliation",
        "address",
        "email",
        "thanks",
        "date",
        "pacs",
        "keywords",
        "preprint",
        "homepage",
        "altaffiliation",
        "collaboration",
        "bibliographystyle",
        "bibliography",
        "label",
        "cite",
        "citep",
        "citet",
        "citeauthor",
        "citeyear",
        "onlinecite",
        "nocite",
        "includegraphics",
        "vspace",
        "hspace",
        "phantom",
        "newcommand",
        "renewcommand",
        "DeclareMathOperator",
    ):
        s = _strip_braced_cmd(s, cmd)

    s = re.sub(r"\\(?:maketitle|tableofcontents|newpage|clearpage|pagebreak|noindent|centering|raggedright|smallskip|medskip|bigskip|appendix)\b", "", s)

    # Convert sectioning commands to Markdown headings
    s = re.sub(r"\\section\*?\{([^{}]+)\}", r"\n\n## \1\n\n", s)
    s = re.sub(r"\\subsection\*?\{([^{}]+)\}", r"\n\n### \1\n\n", s)
    s = re.sub(r"\\subsubsection\*?\{([^{}]+)\}", r"\n\n#### \1\n\n", s)
    s = re.sub(r"\\paragraph\*?\{([^{}]+)\}", r"\n\n**\1.** ", s)

    # Abstract env -> Markdown heading
    s = re.sub(r"\\begin\{abstract\}", "\n\n## Abstract\n\n", s)
    s = re.sub(r"\\end\{abstract\}", "\n\n", s)

    # Unwrap simple text formatting commands while preserving math environments
    for fmt in ("textbf", "textit", "emph", "textrm", "texttt", "underline"):
        s = re.sub(rf"\\{fmt}\{{([^{{}}]*)\}}", r"\1", s)

    # Clean figure/table wrappers while dropping raw tabular layout blobs
    s = re.sub(r"\\begin\{(?:figure|figure\*|table|table\*)\}(?:\[[^\]]*\])?", "\n", s)
    s = re.sub(r"\\end\{(?:figure|figure\*|table|table\*)\}", "\n", s)
    s = re.sub(r"\\begin\{tabular\*?\}[\s\S]*?\\end\{tabular\*?\}", "", s)
    s = re.sub(r"\\caption(?:\[[^\]]*\])?\{([^{}]*)\}", r"\nFigure/Table: \1\n", s)

    # Replace \ref / \eqref with clean readable placeholders (no raw macro tokens)
    s = re.sub(r"\\(?:eq)?ref\{[^}]*\}", "", s)
    s = re.sub(r"\\pageref\{[^}]*\}", "", s)

    # Strip remaining layout commands like \item, \begin{itemize}
    s = re.sub(r"\\(?:begin|end)\{(?:itemize|enumerate|description|center|minipage|widetext|acknowledgments?|acknowledgements?)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?", "\n", s)
    s = re.sub(r"\\item(?:\[[^\]]*\])?\s*", "\n- ", s)

    # Unescape common LaTeX punctuation
    s = s.replace("~", " ").replace("\\&", "&").replace("\\%", "%").replace("\\_", "_")
    s = re.sub(r"``|''", '"', s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s if len(s) >= 1500 else None


def fetch_paper(meta: dict[str, Any], limiter: RateLimiter) -> dict[str, Any] | None:
    """Fetch full text via /html/ primary with /e-print/ LaTeX fallback."""
    aid = meta["arxiv_id"]
    base_id = meta["base_id"]

    # 1. Try native arXiv HTML first
    st, data, _ = _http_get_bytes(f"https://arxiv.org/html/{aid}", limiter, timeout=25)
    if st == 200 and len(data) >= 2500:
        html_str = data.decode("utf-8", errors="ignore")
        txt, lic_raw = parse_arxiv_html(html_str)
        if lic_raw and RE_NC_LIC.search(lic_raw):
            return None  # Hard-block CC-BY-NC
        if txt:
            return _build_raw_record(meta, txt, "arxiv_html", lic_raw or "arxiv-nonexclusive")

    # 2. Fallback: /e-print/ LaTeX source (export.arxiv.org then arxiv.org)
    for host in ("https://export.arxiv.org", "https://arxiv.org"):
        st2, blob, _ = _http_get_bytes(
            f"{host}/e-print/{aid}",
            limiter,
            timeout=25,
            max_bytes=MAX_EPRINT_BYTES,
        )
        if st2 == 200 and len(blob) >= 800:
            txt2 = _extract_tex_from_eprint(blob)
            if txt2:
                return _build_raw_record(meta, txt2, "arxiv_eprint_tex", "arxiv-nonexclusive")
        if st2 in (404, 413):
            break

    return None


def _build_raw_record(
    meta: dict[str, Any],
    body_text: str,
    fetch_method: str,
    license_raw: str,
) -> dict[str, Any]:
    prim = meta.get("primary_category") or meta.get("query_category") or "quant-ph"
    domain = "quantum" if prim == "quant-ph" else "quantum_physics"
    return {
        "id": f"arxiv_live:{meta['base_id']}",
        "arxiv_id": meta["arxiv_id"],
        "base_id": meta["base_id"],
        "primary_category": prim,
        "categories": meta.get("categories") or [prim],
        "published": meta.get("published", ""),
        "title": meta["title"],
        "pillar": "pillar2_quantum_physics",
        "source": "arxiv_live_2024_2026",
        "subtopic": domain,
        "domain": domain,
        "license_tier": "tier2_research_sa",
        "license_raw": license_raw,
        "license": license_raw,
        "fetch_method": fetch_method,
        "authors": meta.get("authors") or [],
        "text": f"# {meta['title']}\n\n{body_text}",
    }


def dump_zst(path: Path, docs: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    nbytes = 0
    with open(tmp, "wb") as raw_f, cctx.stream_writer(raw_f) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for d in docs:
            w.write(json.dumps(d, ensure_ascii=False) + "\n")
            nbytes += len(d["text"].encode("utf-8", errors="ignore"))
        w.flush()
    tmp.replace(path)
    return {
        "docs": len(docs),
        "utf8_mb": round(nbytes / 1e6, 2),
        "compressed_mb": round(path.stat().st_size / 1e6, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--max-fulltext", type=int, default=550, help="Target fresh training papers")
    parser.add_argument("--heldout-count", type=int, default=200, help="Exact heldout BPB papers")
    parser.add_argument("--heldout-buffer", type=int, default=225, help="Extra heldout candidates fetched before strict cleaning")
    parser.add_argument("--workers", type=int, default=10, help="Polite concurrent threads")
    parser.add_argument("--min-year", type=int, default=2024)
    parser.add_argument("--refetch-zst", default="", help="Re-fetch HTML docs for exact base_ids in this .jsonl.zst (preserving eprint docs) -> writes --refetch-out")
    parser.add_argument("--refetch-out", default="", help="Output path for --refetch-zst")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    stage_dir = wdir / "papers_v3_work" / "arxiv_live"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Optional surgical re-fetch mode (preserves exact base_ids & eprint docs, re-parses HTML cleanly with inline citations!)
    if args.refetch_zst and args.refetch_out:
        src_p = Path(args.refetch_zst)
        out_p = Path(args.refetch_out)
        ckpt_rf = stage_dir / f"refetch_{out_p.stem}.jsonl"
        orig_docs: list[dict[str, Any]] = []
        with open(src_p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if ln.strip():
                    orig_docs.append(json.loads(ln))
        done_rf: dict[str, dict[str, Any]] = {}
        if ckpt_rf.exists():
            with open(ckpt_rf, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if ln.strip():
                        try:
                            d = json.loads(ln)
                            done_rf[d["base_id"]] = d
                        except Exception:
                            pass
        # Keep non-HTML (eprint) docs as-is from orig_docs if not already done
        to_fetch: list[dict[str, Any]] = []
        for d in orig_docs:
            meta = d.get("meta") if isinstance(d.get("meta"), dict) else d
            bid = str(d.get("base_id") or meta.get("base_id") or "")
            if bid in done_rf:
                continue
            fm = str(d.get("fetch_method") or meta.get("fetch_method") or "")
            if fm == "arxiv_eprint_tex":
                # Preserve exact eprint record cleanly
                rec_keep = dict(d)
                rec_keep["base_id"] = bid
                rec_keep["arxiv_id"] = str(d.get("arxiv_id") or meta.get("arxiv_id") or bid)
                rec_keep["primary_category"] = str(d.get("primary_category") or meta.get("primary_category") or "quant-ph")
                rec_keep["categories"] = d.get("categories") or meta.get("categories") or [rec_keep["primary_category"]]
                rec_keep["published"] = str(d.get("published") or meta.get("published") or "")
                rec_keep["title"] = str(d.get("title") or meta.get("title") or "")
                rec_keep["fetch_method"] = fm
                done_rf[bid] = rec_keep
            else:
                to_fetch.append({
                    "base_id": bid,
                    "arxiv_id": str(d.get("arxiv_id") or meta.get("arxiv_id") or bid),
                    "primary_category": str(d.get("primary_category") or meta.get("primary_category") or "quant-ph"),
                    "categories": d.get("categories") or meta.get("categories") or ["quant-ph"],
                    "published": str(d.get("published") or meta.get("published") or ""),
                    "title": str(d.get("title") or meta.get("title") or ""),
                    "authors": d.get("authors") or meta.get("authors") or [],
                    "orig_doc": d,
                })
        print(f"[REFETCH] total={len(orig_docs)} already_done={len(done_rf)} to_fetch_html={len(to_fetch)}", flush=True)
        limiter = RateLimiter(min_interval_s=0.22)
        lock = threading.Lock()
        t0 = time.time()
        with open(ckpt_rf, "a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch_paper, m, limiter): m for m in to_fetch}
            done_n = 0
            for fut in as_completed(futs):
                m = futs[fut]
                rec = None
                try:
                    rec = fut.result()
                except Exception:
                    rec = None
                if rec is None:
                    # Fallback to original record so zero IDs are ever lost
                    rec = dict(m["orig_doc"])
                    rec["base_id"] = m["base_id"]
                with lock:
                    done_rf[m["base_id"]] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()
                    done_n += 1
                    if done_n % 25 == 0 or done_n == len(to_fetch):
                        print(f"  [REFETCH] {done_n}/{len(to_fetch)} elapsed={time.time()-t0:.0f}s", flush=True)
        ordered = [done_rf[str(d.get("base_id") or (d.get("meta") or {}).get("base_id") or "")] for d in orig_docs]
        st_out = dump_zst(out_p, ordered)
        print(f"[REFETCH-DONE] {st_out} -> {out_p}", flush=True)
        return
    raw_dir = wdir / "raw"
    eval_dir = wdir / "eval_staging"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    disc_cache = stage_dir / "discovered_meta.json"
    ckpt_path = stage_dir / "fetched_ckpt.jsonl"
    heldout_raw_out = eval_dir / "raw_heldout_arxiv_2024_2026_bpb.jsonl.zst"
    train_raw_out = raw_dir / "raw_arxiv_live_2024_2026.jsonl.zst"

    # 1. Discover metadata (or reuse cache)
    if disc_cache.exists() and not args.force:
        all_meta = json.loads(disc_cache.read_text(encoding="utf-8"))
        print(f"[ARXIV-LIVE] Loaded cached discovery metadata: {len(all_meta)} papers", flush=True)
    else:
        all_meta = []
        seen_base: set[str] = set()
        for cat, n in CATEGORIES:
            for p in query_arxiv_ids(cat, n, min_year=args.min_year):
                if p["base_id"] not in seen_base:
                    seen_base.add(p["base_id"])
                    all_meta.append(p)
        disc_cache.write_text(json.dumps(all_meta, ensure_ascii=False), encoding="utf-8")
        print(f"[ARXIV-LIVE] Discovered {len(all_meta)} unique {args.min_year}+ papers", flush=True)

    # 2. Load any checkpointed papers already fetched
    done_records: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    done_records[rec["base_id"]] = rec
                except Exception:
                    pass
    print(f"[ARXIV-LIVE] Resuming with {len(done_records)} already-fetched papers", flush=True)

    heldout_target = max(args.heldout_count, args.heldout_buffer)
    target_total = heldout_target + args.max_fulltext

    # Re-partition already-fetched records deterministically (newest primary quant-ph -> heldout!)
    def split_records(recs_by_id: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ho: list[dict[str, Any]] = []
        tr: list[dict[str, Any]] = []
        for m in all_meta:
            bid = m["base_id"]
            if bid not in recs_by_id:
                continue
            r = dict(recs_by_id[bid])
            if r.get("primary_category") == "quant-ph" and len(ho) < heldout_target:
                r["split_role"] = "eval_bpb_heldout"
                ho.append(r)
            else:
                r["split_role"] = "train_pretrain"
                tr.append(r)
        return ho, tr

    heldout_docs, train_docs = split_records(done_records)
    heldout_staged_written = (stage_dir / "heldout_ready.flag").exists()

    # Build ordered fetch queue: if heldout already staged, immediately interleave all categories for training diversity!
    pending_ho = [m for m in all_meta if m["base_id"] not in done_records and m.get("primary_category") == "quant-ph"]
    pending_other = [m for m in all_meta if m["base_id"] not in done_records and m.get("primary_category") != "quant-ph"]

    need_ho = max(0, heldout_target - len(heldout_docs))
    lead_n = min(len(pending_ho), need_ho + 40) if need_ho > 0 else 0
    queue: list[dict[str, Any]] = pending_ho[:lead_n]
    rem_q = pending_ho[lead_n:]
    # Round-robin interleave rem_q and pending_other so training set has rich diversity across all 6 categories
    qi, oi = 0, 0
    while qi < len(rem_q) or oi < len(pending_other):
        if qi < len(rem_q):
            queue.append(rem_q[qi])
            qi += 1
        if oi < len(pending_other):
            queue.append(pending_other[oi])
            oi += 1

    limiter = RateLimiter(min_interval_s=0.18)
    ckpt_lock = threading.Lock()
    t0 = time.time()
    n_html = sum(1 for r in done_records.values() if r.get("fetch_method") == "arxiv_html")
    n_eprint = sum(1 for r in done_records.values() if r.get("fetch_method") == "arxiv_eprint_tex")
    n_fail = 0

    # Continuous sliding-window executor: zero head-of-line blocking!
    q_iter = iter(queue)
    in_flight: dict[Any, dict[str, Any]] = {}
    with open(ckpt_path, "a", encoding="utf-8") as ckpt_f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for _ in range(args.workers * 2):
            m = next(q_iter, None)
            if m is None:
                break
            in_flight[ex.submit(fetch_paper, m, limiter)] = m

        while in_flight:
            done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                in_flight.pop(fut, None)
                try:
                    rec = fut.result()
                except Exception:
                    rec = None
                if rec is None:
                    n_fail += 1
                else:
                    with ckpt_lock:
                        done_records[rec["base_id"]] = rec
                        ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ckpt_f.flush()
                        if rec["fetch_method"] == "arxiv_html":
                            n_html += 1
                        else:
                            n_eprint += 1
                        tot = len(done_records)
                        if tot % 25 == 0:
                            ho_now, tr_now = split_records(done_records)
                            print(
                                f"  [ARXIV-LIVE] fetched={tot}/{target_total} "
                                f"(heldout={len(ho_now)}/{heldout_target}, train={len(tr_now)}/{args.max_fulltext}, "
                                f"html={n_html}, eprint={n_eprint}, fail={n_fail}) elapsed={time.time()-t0:.0f}s",
                                flush=True,
                            )

            heldout_docs, train_docs = split_records(done_records)
            if not heldout_staged_written and len(heldout_docs) >= heldout_target:
                st_ho = dump_zst(heldout_raw_out, heldout_docs)
                (stage_dir / "heldout_ready.flag").write_text(
                    json.dumps(st_ho, indent=2) + "\n", encoding="utf-8"
                )
                heldout_staged_written = True
                print(
                    f"[ARXIV-LIVE-HELDOUT-STAGED] {st_ho} -> {heldout_raw_out} "
                    f"(html={n_html}, eprint={n_eprint}, elapsed={time.time()-t0:.0f}s)",
                    flush=True,
                )

            if len(heldout_docs) >= heldout_target and len(train_docs) >= args.max_fulltext:
                # Cancel not-yet-started futures and break
                for f_rem in list(in_flight.keys()):
                    f_rem.cancel()
                break

            # Top up sliding window
            while len(in_flight) < args.workers * 2:
                m = next(q_iter, None)
                if m is None:
                    break
                in_flight[ex.submit(fetch_paper, m, limiter)] = m

    heldout_docs, train_docs = split_records(done_records)
    st_eval = dump_zst(heldout_raw_out, heldout_docs)
    st_train = dump_zst(train_raw_out, train_docs)
    manifest = {
        "discovered_total": len(all_meta),
        "fetched_total": len(done_records),
        "fetch_methods": {"arxiv_html": n_html, "arxiv_eprint_tex": n_eprint, "failed_or_skipped": n_fail},
        "heldout_raw_staged": st_eval,
        "train_raw_staged": st_train,
        "heldout_base_ids": [d["base_id"] for d in heldout_docs],
    }
    train_raw_out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[ARXIV-LIVE-DONE] heldout_raw={st_eval} | train_raw={st_train} | methods={manifest['fetch_methods']}", flush=True)


if __name__ == "__main__":
    main()
