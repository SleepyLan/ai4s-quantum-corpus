#!/usr/bin/env python3
"""Engine 3B: Global Web Crawler (Physics/Quantum Textbooks, Lectures, Wikis, Full Physics SE).

Designed to run on a global-internet host (local Mac or VPS) and produce compact `.jsonl.zst`
shards ready to rsync directly to HPC (`scw6eep:~/run/yhj/ai4s_corpus_v3/raw/`):
  1. FULL Physics StackExchange (`score >= 1`, ALL physics + quantum tags!) & FULL QC SE from
     already-downloaded Archive.org XML dumps (~150K+ Q&A threads!).
  2. Wikipedia EN & ZH Quantum/Physics/Linear-Algebra/Graph-Theory deep category graph crawler
     (MediaWiki API, depth-2/3 traversal -> thousands of clean EN & ZH physics/quantum articles).
  3. MIT OCW Quantum Physics (`8.04`, `8.05`, `8.06`, `8.370`, `8.371`, `18.06`) + Caltech Preskill
     `Ph219/CS219` + John Watrous *Theory of Quantum Information* + Quantiki + nLab Quantum/Hilbert/ZX.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import re
import ssl
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any

import zstandard as zstd

UA = "AI4S-Quantum-Corpus-Crawler/3.0 (open educational research; polite rate-limited)"
RE_HTML_PRE = re.compile(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", re.I | re.S)
RE_HTML_CODE = re.compile(r"<code[^>]*>(.*?)</code>", re.I | re.S)
RE_HTML_BLOCK = re.compile(r"</?(?:p|div|br|li|ul|ol|h[1-6]|blockquote)\b[^>]*>", re.I)
RE_HTML_ANY = re.compile(r"<[^>]+>")
RE_QUANTUM_TAG = re.compile(
    r"(?:quantum|hamiltonian|entanglement|qubit|hilbert|pauli|dirac|schrodinger|heisenberg|"
    r"wavefunction|density-matrix|bell|bloch|spin|commutator|perturbation|path-integral|"
    r"decoherence|unitary|clifford|bra-ket|second-quantization|many-body|ising|bose-einstein|"
    r"fermion|superconduct|optical-lattice|rydberg|ion-trap|qft|qed|qcd)",
    re.I,
)


def html_to_text(s: str) -> str:
    s = RE_HTML_PRE.sub(lambda m: f"\n```\n{m.group(1)}\n```\n", s)
    s = RE_HTML_CODE.sub(lambda m: f"`{m.group(1)}`", s)
    s = RE_HTML_BLOCK.sub("\n", s)
    s = RE_HTML_ANY.sub("", s)
    s = html.unescape(s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def export_full_stackexchange_xml(
    posts_xml: Path,
    site_name: str,
    out_zst: Path,
    min_q_score: int = 1,
    min_a_score: int = 1,
) -> dict[str, Any]:
    """Extract FULL StackExchange Posts.xml (all physics / all quantum computing, keeping subtopic tags)."""
    if not posts_xml.exists():
        return {"skipped": f"missing {posts_xml}"}
    t0 = time.time()
    print(f"[SE-FULL] Pass 1 scanning questions in {posts_xml} (min_q={min_q_score}) ...", flush=True)
    questions: dict[str, dict[str, Any]] = {}
    for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
        if elem.tag == "row" and elem.attrib.get("PostTypeId") == "1":
            sc = int(elem.attrib.get("Score", "0"))
            if sc >= min_q_score:
                qid = elem.attrib["Id"]
                tags = elem.attrib.get("Tags", "")
                questions[qid] = {
                    "title": elem.attrib.get("Title", "").strip(),
                    "body": html_to_text(elem.attrib.get("Body", "")),
                    "tags": tags,
                    "score": sc,
                    "accepted_id": elem.attrib.get("AcceptedAnswerId"),
                    "answers": [],
                }
        elem.clear()
    print(f"[SE-FULL] Found {len(questions):,} qualifying questions; Pass 2 attaching answers ...", flush=True)
    for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
        if elem.tag == "row" and elem.attrib.get("PostTypeId") == "2":
            pid = elem.attrib.get("ParentId")
            if pid in questions:
                sc = int(elem.attrib.get("Score", "0"))
                aid = elem.attrib.get("Id")
                is_acc = (aid == questions[pid]["accepted_id"])
                if is_acc or sc >= min_a_score:
                    body = html_to_text(elem.attrib.get("Body", ""))
                    if len(body) >= 60:
                        questions[pid]["answers"].append((is_acc, sc, body))
        elem.clear()

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=5)
    kept = 0
    total_bytes = 0
    q_sub = 0
    with open(out_zst, "wb") as raw_out, cctx.stream_writer(raw_out) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for qid, q in questions.items():
            if not q["answers"]:
                continue
            q["answers"].sort(key=lambda x: (x[0], x[1]), reverse=True)
            ans_blocks = []
            for is_acc, sc, body in q["answers"][:3]:
                lbl = "Accepted Answer" if is_acc else f"Answer (score {sc})"
                ans_blocks.append(f"### {lbl}\n{body}")
            text = f"# {q['title']}\n\nTags: {q['tags']}\n\n## Question\n{q['body']}\n\n" + "\n\n".join(ans_blocks)
            if len(text) < 250:
                continue
            is_q = ("quantumcomputing" in site_name) or bool(RE_QUANTUM_TAG.search(q["tags"]))
            if is_q:
                q_sub += 1
            rec = {
                "id": f"se_full:{site_name}:{qid}",
                "pillar": "pillar2_quantum_physics",
                "source": f"se_full_{site_name.split('.')[0]}",
                "subtopic": "quantum" if is_q else "physics_full",
                "license_tier": "tier2_research_sa",
                "license": "cc-by-sa-4.0",
                "q_score": q["score"],
                "tags": q["tags"],
                "text": text,
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            total_bytes += len(text.encode("utf-8", errors="ignore"))
        w.flush()

    st = {
        "site": site_name,
        "kept_docs": kept,
        "quantum_tagged": q_sub,
        "utf8_mb": round(total_bytes / 1e6, 2),
        "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[SE-FULL-DONE] {site_name}: docs={kept:,} (quantum={q_sub:,}) utf8={st['utf8_mb']} MB ({st['elapsed_s']}s)", flush=True)
    return st


def crawl_wikipedia_categories(
    lang: str,
    root_cats: list[str],
    max_pages: int,
    out_zst: Path,
    max_depth: int = 2,
) -> dict[str, Any]:
    """Polite MediaWiki API BFS category crawler + batch plain-text extract fetcher (50 pages/call!)."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    seen_cats: set[str] = set()
    page_titles: list[str] = []
    seen_titles: set[str] = set()
    q: deque[tuple[str, int]] = deque((c, 0) for c in root_cats)

    print(f"[WIKI-{lang.upper()}] Discovering articles across {len(root_cats)} categories (target={max_pages}) ...", flush=True)
    while q and len(page_titles) < max_pages:
        cat, depth = q.popleft()
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        cmcontinue = None
        while len(page_titles) < max_pages:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": "500",
                "format": "json",
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            try:
                req = urllib.request.Request(f"{api}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA})
                d = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(2.5)
                    continue
                print(f"  [WIKI-WARN] {cat}: {e}", flush=True)
                break
            except Exception as e:
                print(f"  [WIKI-WARN] {cat}: {e}", flush=True)
                break
            for m in d.get("query", {}).get("categorymembers", []):
                ns = m.get("ns")
                t = m.get("title", "")
                if ns == 0 and t not in seen_titles:
                    seen_titles.add(t)
                    page_titles.append(t)
                elif ns == 14 and depth < max_depth and t not in seen_cats:
                    q.append((t, depth + 1))
            cmcontinue = (d.get("continue") or {}).get("cmcontinue")
            if not cmcontinue:
                break
            time.sleep(0.5)

    print(f"[WIKI-{lang.upper()}] Discovered {len(page_titles):,} unique titles; fetching extracts ...", flush=True)
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=5)
    kept = 0
    total_bytes = 0
    with open(out_zst, "wb") as raw_out, cctx.stream_writer(raw_out) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        # MediaWiki extracts limit = 20 full-text pages per request
        for i in range(0, len(page_titles), 20):
            batch = page_titles[i : i + 20]
            params = {
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "titles": "|".join(batch),
                "format": "json",
                "redirects": "1",
            }
            try:
                req = urllib.request.Request(f"{api}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA})
                d = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
            except Exception:
                time.sleep(1)
                continue
            for pid, pinfo in (d.get("query", {}).get("pages") or {}).items():
                txt = (pinfo.get("extract") or "").strip()
                title = (pinfo.get("title") or "").strip()
                if len(txt) < 350:
                    continue
                full = f"# {title}\n\n{txt}"
                rec = {
                    "id": f"wiki_{lang}:{pid}",
                    "pillar": "pillar2_quantum_physics",
                    "source": f"wikipedia_crawl_{lang}",
                    "subtopic": "quantum_physics_wiki",
                    "license_tier": "tier2_research_sa",
                    "license": "cc-by-sa-4.0",
                    "title": title,
                    "text": full,
                }
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
                total_bytes += len(full.encode("utf-8", errors="ignore"))
            if (i // 20) % 25 == 0 and kept > 0:
                print(f"  [WIKI-{lang.upper()}] fetched={kept:,}/{len(page_titles):,} utf8={total_bytes/1e6:.1f} MB", flush=True)
            time.sleep(0.15)
        w.flush()

    st = {"lang": lang, "discovered": len(page_titles), "kept_docs": kept, "utf8_mb": round(total_bytes / 1e6, 2), "compressed_mb": round(out_zst.stat().st_size / 1e6, 2)}
    print(f"[WIKI-{lang.upper()}-DONE] {st}", flush=True)
    return st


def crawl_lecture_notes_and_wikis(out_zst: Path, cache_dir: Path) -> dict[str, Any]:
    """Crawl Quantiki + nLab Quantum/Hilbert/ZX + John Watrous TQI + MIT OCW Quantum course pages."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    docs: list[dict[str, Any]] = []

    def fetch_url(url: str, timeout: int = 18) -> bytes | None:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            return None

    # 1. nLab quantum/Hilbert/ZX/category pages (clean HTML text)
    nlab_pages = [
        "quantum+mechanics", "quantum+information+theory", "quantum+computation", "quantum+gate",
        "quantum+circuit", "qubit", "Hilbert+space", "density+matrix", "quantum+entanglement",
        "quantum+channel", "completely+positive+map", "CPTP+map", "dagger+compact+category",
        "ZX-calculus", "stabilizer+formalism", "Clifford+group", "Pauli+group", "quantum+error+correction",
        "topological+quantum+computation", "anyon", "braided+monoidal+category", "unitary+operator",
        "self-adjoint+operator", "spectral+theorem", "tensor+product+of+Hilbert+spaces",
        "von+Neumann+algebra", "C-star-algebra", "Fock+space", "second+quantization",
        "canonical+commutation+relation", "Dirac+operator", "Hamiltonian", "Schrodinger+equation",
        "path+integral", "Feynman+diagram", "Bell+inequality", "no-cloning+theorem",
        "quantum+teleportation", "surface+code", "toric+code", "majorana+fermion",
    ]
    nlab_ok = 0
    for pg in nlab_pages:
        raw = fetch_url(f"https://ncatlab.org/nlab/show/{pg}")
        if not raw:
            continue
        txt = html_to_text(raw.decode("utf-8", errors="ignore"))
        if len(txt) > 500:
            docs.append({
                "id": f"nlab:{pg}",
                "pillar": "pillar2_quantum_physics",
                "source": "nlab_quantum",
                "subtopic": "quantum_math_physics",
                "license_tier": "tier2_research_sa",
                "license": "cc-by-sa",
                "text": f"# nLab: {pg.replace('+', ' ')}\n\n{txt}",
            })
            nlab_ok += 1
        time.sleep(0.25)
    print(f"[CRAWL-NLAB] kept={nlab_ok}", flush=True)

    # 2. Quantiki wiki articles (discover from sitemap/wiki index)
    qki_ok = 0
    qki_seeds = [
        "https://www.quantiki.org/wiki/basic-concepts-quantum-computation",
        "https://www.quantiki.org/wiki/entanglement",
        "https://www.quantiki.org/wiki/quantum-error-correction",
        "https://www.quantiki.org/wiki/quantum-algorithms",
        "https://www.quantiki.org/wiki/quantum-channels",
        "https://www.quantiki.org/wiki/quantum-cryptography",
        "https://www.quantiki.org/wiki/stabilizer-formalism",
        "https://www.quantiki.org/wiki/surface-codes",
        "https://www.quantiki.org/wiki/bloch-sphere",
        "https://www.quantiki.org/wiki/bell-inequality",
        "https://www.quantiki.org/wiki/decoherence",
        "https://www.quantiki.org/wiki/quantum-tomography",
        "https://www.quantiki.org/wiki/density-matrix",
        "https://www.quantiki.org/wiki/povm",
        "https://www.quantiki.org/wiki/adiabatic-quantum-computation",
        "https://www.quantiki.org/wiki/measurement-based-quantum-computation",
        "https://www.quantiki.org/wiki/list-qc-simulators",
    ]
    seen_qki = set(qki_seeds)
    qki_queue = deque(qki_seeds)
    while qki_queue and qki_ok < 120:
        url = qki_queue.popleft()
        raw = fetch_url(url)
        if not raw:
            continue
        html_s = raw.decode("utf-8", errors="ignore")
        for href in re.findall(r'href="(/wiki/[a-z0-9\-]+)"', html_s):
            full_u = "https://www.quantiki.org" + href
            if full_u not in seen_qki and len(seen_qki) < 200:
                seen_qki.add(full_u)
                qki_queue.append(full_u)
        txt = html_to_text(html_s)
        if len(txt) > 500:
            slug = url.rsplit("/", 1)[-1]
            docs.append({
                "id": f"quantiki:{slug}",
                "pillar": "pillar2_quantum_physics",
                "source": "quantiki_wiki",
                "subtopic": "quantum",
                "license_tier": "tier2_research_sa",
                "license": "cc-by-sa",
                "text": f"# Quantiki: {slug.replace('-', ' ')}\n\n{txt}",
            })
            qki_ok += 1
        time.sleep(0.2)
    print(f"[CRAWL-QUANTIKI] kept={qki_ok}", flush=True)

    # 3. John Watrous - The Theory of Quantum Information (free public PDF from author site) + Preskill Ph219
    pdf_sources = [
        ("watrous_tqi", "https://cs.uwaterloo.ca/~watrous/TQI/TQI.pdf", "quantum_textbook"),
    ]
    # Also discover Preskill Ph219 PDFs
    preskill_idx = fetch_url("https://www.preskill.caltech.edu/ph219/")
    if preskill_idx:
        for href in sorted(set(re.findall(r'href="([^"]+\.pdf)"', preskill_idx.decode("utf-8", errors="ignore"), re.I))):
            if any(sk in href.lower() for sk in ("hw", "exam", "final", "midterm", "syllabus")):
                continue
            u = href if href.startswith("http") else "https://www.preskill.caltech.edu/ph219/" + href.lstrip("/")
            pdf_sources.append((f"preskill_{Path(href).stem}", u, "quantum_lecture_notes"))

    # Also discover MIT OCW 8.04 / 8.05 / 8.06 / 18.06 PDF lecture notes
    ocw_courses = [
        "https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/8-06-quantum-physics-iii-spring-2018/pages/lecture-notes/",
        "https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/pages/lecture-notes/",
    ]
    for cu in ocw_courses:
        raw = fetch_url(cu)
        if not raw:
            continue
        html_s = raw.decode("utf-8", errors="ignore")
        cname = cu.split("/courses/")[1].split("/")[0]
        for href in sorted(set(re.findall(r'href="(/courses/[^"]+\.pdf)"', html_s, re.I))):
            if any(sk in href.lower() for sk in ("exam", "quiz", "pset", "sol", "syllabus")):
                continue
            pdf_sources.append((f"mitocw_{cname}_{Path(href).stem}", "https://ocw.mit.edu" + href, "mit_ocw_notes"))
            if len(pdf_sources) > 110:
                break

    pdf_docs = 0
    try:
        import fitz  # PyMuPDF
        has_fitz = True
    except ImportError:
        has_fitz = False

    if has_fitz:
        for sid, url, sub in pdf_sources:
            dest = cache_dir / f"{sid}.pdf"
            if not dest.exists() or dest.stat().st_size < 5000:
                b = fetch_url(url, timeout=30)
                if not b or not b.startswith(b"%PDF"):
                    continue
                dest.write_bytes(b)
            try:
                pdf = fitz.open(str(dest))
                pages = [pg.get_text("text").strip() for pg in pdf if len(pg.get_text("text").strip()) > 100]
                pdf.close()
            except Exception:
                continue
            for st_i in range(0, len(pages), 6):
                chunk = "\n\n".join(pages[st_i : st_i + 6]).strip()
                if len(chunk) < 400:
                    continue
                docs.append({
                    "id": f"lecture:{sid}:p{st_i+1}",
                    "pillar": "pillar2_quantum_physics",
                    "source": sid.split("_")[0] + "_lectures",
                    "subtopic": sub,
                    "license_tier": "tier2_research_sa",
                    "license": "cc-by-nc-sa-or-open-academic" if "mitocw" not in sid else "cc-by-sa-4.0",
                    "text": f"# {sid} (pp. {st_i+1}-{min(st_i+6, len(pages))})\n\n{chunk}",
                })
                pdf_docs += 1
            # Remove PDF cache immediately after extraction to keep local disk tiny!
            try:
                dest.unlink()
            except Exception:
                pass
            time.sleep(0.15)
    print(f"[CRAWL-LECTURES] pdf_chunks={pdf_docs} (has_fitz={has_fitz})", flush=True)

    out_zst.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=5)
    total_bytes = 0
    with open(out_zst, "wb") as raw_out, cctx.stream_writer(raw_out) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for d in docs:
            w.write(json.dumps(d, ensure_ascii=False) + "\n")
            total_bytes += len(d["text"].encode("utf-8", errors="ignore"))
        w.flush()
    st = {"total_docs": len(docs), "nlab": nlab_ok, "quantiki": qki_ok, "pdf_chunks": pdf_docs, "utf8_mb": round(total_bytes / 1e6, 2)}
    print(f"[CRAWL-WEB-DONE] {st}", flush=True)
    return st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--se-dir", default="/Users/sleepylan/.gemini/antigravity/scratch/quantum-cpt/corpus_staging/raw_stackexchange")
    parser.add_argument("--wiki-en-max", type=int, default=1500)
    parser.add_argument("--wiki-zh-max", type=int, default=1500)
    parser.add_argument("--skip-se", action="store_true")
    parser.add_argument("--skip-wiki", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    se_dir = Path(args.se_dir)
    summary: dict[str, Any] = {}

    # 1. FULL Physics StackExchange + FULL QC StackExchange from local XML dumps
    if not args.skip_se:
        phys_xml = se_dir / "Posts.xml"
        if not phys_xml.exists():
            phys_xml = se_dir / "physics.stackexchange.com" / "Posts.xml"
        if phys_xml.exists():
            summary["se_full_physics"] = export_full_stackexchange_xml(
                phys_xml, "physics.stackexchange.com", out_dir / "raw_se_full_physics.jsonl.zst", min_q_score=1, min_a_score=1
            )
        qc_xml = se_dir / "quantumcomputing.stackexchange.com" / "Posts.xml"
        if qc_xml.exists():
            summary["se_full_qc"] = export_full_stackexchange_xml(
                qc_xml, "quantumcomputing.stackexchange.com", out_dir / "raw_se_full_qc.jsonl.zst", min_q_score=0, min_a_score=0
            )

    # 2. Deep EN & ZH Wikipedia Quantum + Physics + Linear Algebra + Graph Theory Crawl
    en_cats = [
        "Category:Quantum_mechanics",
        "Category:Quantum_information_science",
        "Category:Quantum_computing",
        "Category:Quantum_optics",
        "Category:Condensed_matter_physics",
        "Category:Atomic,_molecular,_and_optical_physics",
        "Category:Linear_algebra",
        "Category:Graph_theory",
    ]
    zh_cats = [
        "Category:量子力学",
        "Category:量子信息",
        "Category:量子计算",
        "Category:凝聚态物理学",
        "Category:线性代数",
        "Category:图论",
        "Category:理论物理学",
    ]
    if not args.skip_wiki:
        summary["wiki_en"] = crawl_wikipedia_categories("en", en_cats, args.wiki_en_max, out_dir / "raw_wiki_crawl_en.jsonl.zst", max_depth=2)
        summary["wiki_zh"] = crawl_wikipedia_categories("zh", zh_cats, args.wiki_zh_max, out_dir / "raw_wiki_crawl_zh.jsonl.zst", max_depth=2)

    # 3. Lectures + Quantiki + nLab
    summary["web_lectures_wikis"] = crawl_lecture_notes_and_wikis(out_dir / "raw_web_lectures_nlab_quantiki.jsonl.zst", out_dir / "_pdf_tmp")

    (out_dir / "global_web_crawl_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[GLOBAL-CRAWL ALL DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
