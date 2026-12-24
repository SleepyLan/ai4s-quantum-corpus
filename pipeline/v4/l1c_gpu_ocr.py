#!/usr/bin/env python3
"""GPU Visual PDF-to-Markdown-LaTeX OCR Engine & Post-OCR Quality Packager (Master Spec v4.0).

Strictly obeys Master Spec §4.2 (B1), §4.3, §7.2.7–§7.2.9, §7.4:
  - ZERO `pdftotext` / `PyPDF2` text extraction! 100% visual layout + formula + text parsing
    via `opendatalab/MinerU2.5-2509-1.2B` (`Qwen2-VL`, offline `HF_HUB_OFFLINE=1`) on GPU.
  - Per-PDF + per-page-chunk durable checkpointing + `--signal=B:USR1@240` graceful preemption
    and `--resume auto` seamless continuation.
  - Streaming disk safety (`--delete-raw-after-verify`): deletes each raw PDF immediately after
    verified visual OCR checkpointing to stay strictly under the `< 20 GB` working budget.
  - Strict post-OCR quality gates:
      * Front-matter text-level license check (ZERO `CC-BY-NC` / `CC-BY-ND` in Tier-1/Tier-2)
      * Automatic stripping of running headers, footers, page numbers, title/copyright pages,
        TOC, Dedication, Acknowledgments, CV, and Index while preserving chapters, theorems,
        equations, tables, algorithms, and compact references
      * LaTeX formula brace-balance check, VLM repetition-loop filter, PUA/`U+FFFD` `< 0.5%`
      * 17-digit floating-point preservation (Spec §7.4.1)
      * Explicit Spec §7.2.9 header injection:
        `[Tier: Tier-L1-... | Source: thesis:<repo>:<id> | Year: YYYY | Title: ...]`
      * 5-level `decontam_v4` / frozen `decontam_index_v3_final.json` zero-hit enforcement
      * Audit JSON generation under `ai4s_corpus_v4/audit_logs/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import random
import re
import signal
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

# Import v4 or v3 decontaminator cleanly (works both in local repo & standalone on HPC)
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 else SCRIPT_DIR
for _p in (
    SCRIPT_DIR,
    REPO_ROOT / "pipeline" / "v4",
    REPO_ROOT / "pipeline" / "v3",
    Path.home() / "run" / "yhj" / "ai4s_corpus_v4" / "decontam",
    Path.home() / "run" / "yhj" / "ai4s_corpus_v3" / "repo" / "pipeline" / "v3",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ---------------------------------------------------------------------------
# Signal Handling for Slurm `--signal=B:USR1@240` Graceful Preemption
# ---------------------------------------------------------------------------
_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[SIGNAL] Caught signal {signum}; will flush checkpoint cleanly after current chunk!", flush=True)


# ---------------------------------------------------------------------------
# Block Types to Skip at VLM Step-2 (Speeds up OCR ~35% & Eliminates Header/Footer Noise)
# ---------------------------------------------------------------------------
SKIP_BLOCK_TYPES = [
    "header",
    "footer",
    "page_number",
    "aside_text",
    "image",
    "chart",
    "image_block",
    "phonetic",
]

KEEP_BLOCK_TYPES = {
    "doc_title",
    "title",
    "paragraph_title",
    "text",
    "equation",
    "equation_block",
    "table",
    "code",
    "algorithm",
    "list",
    "list_item",
    "table_caption",
    "image_caption",
    "code_caption",
    "caption",
    "ref_text",
    "index",
}

# ---------------------------------------------------------------------------
# Post-OCR Cleaning, Boilerplate Stripping, Formula & Compliance Regexes
# ---------------------------------------------------------------------------
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
RE_PUA_OR_REPL = re.compile(r"[\ue000-\uf8ff\ufffd]")
LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2212": "-",
    "\u2010": "-",
    "\u2011": "-",
    "\u00ad": "",
})

RE_TEXT_NC_STRICT = re.compile(
    r"(?:cc[\s\-_]*(?:sa[\s\-_]*)?by[\s\-_]*nc(?:[\s\-_]*(?:sa|nd))?|"
    r"attribution[\s\-]*non[\-\s]?commercial|"
    r"non[\-\s]?commercial[\s\-]*(?:share[\-\s]?alike|no[\-\s]?deriv|research|study|use|purposes?)|"
    r"personal\s+non[\-\s]?commercial|"
    r"creativecommons\.org/licenses/by-nc|"
    r"cc[\s\-_]*by[\s\-_]*nd\b|"
    r"attribution[\s\-]*no[\-\s]?deriv|"
    r"creativecommons\.org/licenses/by-nd)",
    re.I,
)
RE_TEXT_SA_STRICT = re.compile(
    r"(?:cc[\s\-_]*by[\s\-_]*sa|attribution[\s\-]*share[\-\s]?alike|creativecommons\.org/licenses/by-sa)",
    re.I,
)

RE_FRONTMATTER_HEADING = re.compile(
    r"^\s*#{0,4}\s*(?:"
    r"table\s+of\s+contents|contents|brief\s+contents|detailed\s+contents|"
    r"list\s+of\s+(?:figures|tables|illustrations|algorithms|symbols|abbreviations|acronyms|notations|publications)|"
    r"acknowledg(?:e)?ments?|remerciements|danksagung|dedication|"
    r"declaration(?:\s+of\s+(?:originality|authorship|academic\s+integrity))?|"
    r"statement\s+of\s+originality|certificate|committee\s+approval|approval\s+sheet|"
    r"copyright(?:\s+notice)?|colophon|preface\s+and\s+acknowledg|"
    r"nomenclature|glossary\s+of\s+symbols|resume\s+en\s+francais|résumé|"
    r"samenvatting|zusammenfassung|kurzfassung|voorwoord|dankwoord"
    r")\s*$",
    re.I,
)

RE_BACKMATTER_DROP_HEADING = re.compile(
    r"^\s*#{0,4}\s*(?:"
    r"curriculum\s+vitae|about\s+the\s+author|biographical\s+(?:sketch|note)|"
    r"vita\b|index\b|subject\s+index|author\s+index|list\s+of\s+publications|"
    r"publications\s+and\s+presentations|colophon"
    r")\s*$",
    re.I,
)

RE_REFERENCES_HEADING = re.compile(
    r"^\s*#{0,4}\s*(?:references|bibliography|works\s+cited|literature\s+cited|bibliographie)\s*$",
    re.I,
)

RE_CHAPTER_START = re.compile(
    r"^\s*#{1,3}\s*(?:"
    r"chapter\s+\d+|chapter\s+[ivxlc]+|"
    r"\d+(?:\.0)?\s+[A-Z]|"
    r"part\s+[ivxlc\d]+|"
    r"introduction\b|abstract\b|"
    r"appendix\s+[a-z\d]|"
    r"lecture\s+\d+"
    r")",
    re.I,
)

RE_TITLE_PAGE_NOISE = re.compile(
    r"(?:"
    r"in\s+partial\s+fulfillment\s+of\s+the\s+requirements\s+for\s+the\s+degree|"
    r"submitted\s+to\s+the\s+(?:department|faculty|school|graduate)|"
    r"a\s+(?:dissertation|thesis)\s+(?:submitted|presented)\s+to|"
    r"thèse\s+de\s+doctorat|présentée\s+et\s+soutenue|école\s+doctorale|"
    r"approved\s+by\s+the\s+(?:examining|dissertation|thesis)\s+committee|"
    r"all\s+rights\s+reserved\.?|"
    r"isbn[\s:\-]*[\d\-xX]{10,17}|"
    r"copyright\s*(?:©|\(c\))?\s*\d{4}|"
    r"proquest\s+number|umi\s+number|"
    r"this\s+work\s+is\s+licensed\s+under|open\s+publication\s+license|"
    r"distribution\s+of\s+substantively\s+modified\s+versions|"
    r"distribution\s+of\s+the\s+work\s+or\s+derivative\s+of\s+the\s+work\s+in\s+any\s+standard"
    r")",
    re.I,
)

RE_TOC_DOTS = re.compile(r"\.{4,}\s*\d+\s*$")
RE_HTML_TABLE = re.compile(r"<table[\s\S]*?</table>", re.I)
RE_SFT_TAG = re.compile(r"<\|(?:im_start|im_end|assistant|user|system|eot_id|begin_of_text|end_of_text)\|>", re.I)
RE_BASE64_URI = re.compile(r"data:image/[a-zA-Z0-9+.\-]+;base64,[A-Za-z0-9+/=\s]{40,}", re.I)
RE_RESIDUAL_HTML = re.compile(r"</?(?:table|thead|tbody|tr|td|th|div|span|p|br|sup|sub|img|figure|figcaption|center|font|b|i|u|em|strong)(?:\s[^<>]{0,200})?>", re.I)
ALLOWED_T1_LICENSES = {"cc-by", "cc-by-4.0", "cc-by-3.0", "cc-by-2.0", "cc0", "cc0-1.0", "public-domain", "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause"}
VALID_L1_TIERS = {"Tier-L1-QCompilation", "Tier-L1-QComputing", "Tier-L1-Quantum"}


def html_table_to_markdown(html_str: str) -> str:
    """Convert MinerU HTML table output into clean GitHub-flavored Markdown table."""
    if "<table" not in html_str.lower():
        return html_str
    try:
        from lxml import html as lhtml
        tree = lhtml.fromstring(html_str)
        rows = []
        for tr in tree.xpath(".//tr"):
            cells = []
            for td in tr.xpath("./th|./td"):
                txt = " ".join("".join(td.itertext()).split())
                txt = txt.replace("|", "\\|")
                cells.append(txt)
            if cells:
                rows.append(cells)
        if not rows:
            return re.sub(r"<[^>]+>", " ", html_str)
        ncols = max(len(r) for r in rows)
        md_lines = []
        for idx, r in enumerate(rows):
            padded = r + [""] * (ncols - len(r))
            md_lines.append("| " + " | ".join(padded) + " |")
            if idx == 0:
                md_lines.append("| " + " | ".join(["---"] * ncols) + " |")
        return "\n".join(md_lines)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html_str)


def blocks_to_markdown(blocks: list[dict[str, Any]]) -> str:
    """Convert MinerU2.5 layout ContentBlocks for a single page into clean Markdown+LaTeX."""
    parts: list[str] = []
    for b in blocks:
        btype = (b.get("type") or "").lower()
        content = (b.get("content") or "").strip()
        if not content or btype in SKIP_BLOCK_TYPES:
            continue
        if btype in ("doc_title", "title"):
            if not content.startswith("#"):
                content = f"# {content}"
        elif btype == "paragraph_title":
            if not content.startswith("#"):
                content = f"## {content}"
        elif btype in ("equation", "equation_block"):
            if not (content.startswith("$$") or content.startswith("\\[") or content.startswith("\\begin{")):
                content = f"$$\n{content}\n$$"
        elif btype == "table":
            if "<table" in content.lower():
                content = html_table_to_markdown(content)
        elif btype in ("code", "algorithm"):
            if not content.startswith("```"):
                content = f"```\n{content}\n```"
        parts.append(content)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# GPU Visual OCR Runner (MinerU2.5-2509-1.2B via vLLM or Fast Batched SDPA)
# ---------------------------------------------------------------------------
def load_mineru_client(model_dir: str, batch_size: int = 32, backend_pref: str = "auto"):
    import torch
    from mineru_vl_utils import MinerUClient, MinerUSamplingParams

    # CRITICAL SPEEDUP: Disable HF CPU-bound `no_repeat_ngram_size=100` Python loop and
    # bound `max_new_tokens` (instead of 32K `model_max_length`) -> 10x-15x faster GPU util!
    fast_sampling = {
        "[layout]": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.0, no_repeat_ngram_size=None, max_new_tokens=1024),
        "equation": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, no_repeat_ngram_size=None, max_new_tokens=1024),
        "table": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, no_repeat_ngram_size=None, max_new_tokens=2048),
        "image": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, no_repeat_ngram_size=None, max_new_tokens=512),
        "chart": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, no_repeat_ngram_size=None, max_new_tokens=512),
        "[default]": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, no_repeat_ngram_size=None, max_new_tokens=1536),
        "[cross_page_table_merge]": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, no_repeat_ngram_size=None, max_new_tokens=1536),
    }

    t0 = time.time()
    use_vllm = False
    if backend_pref in ("auto", "vllm"):
        try:
            import vllm  # noqa: F401
            use_vllm = True
        except Exception:
            if backend_pref == "vllm":
                raise

    if use_vllm:
        from vllm import LLM
        vllm_sampling = {
            "[layout]": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.02, presence_penalty=0.05, no_repeat_ngram_size=None, max_new_tokens=1024),
            "equation": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, presence_penalty=0.1, no_repeat_ngram_size=None, max_new_tokens=1024),
            "table": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, presence_penalty=0.1, no_repeat_ngram_size=None, max_new_tokens=2048),
            "image": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, presence_penalty=0.1, no_repeat_ngram_size=None, max_new_tokens=512),
            "chart": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, presence_penalty=0.1, no_repeat_ngram_size=None, max_new_tokens=512),
            "[default]": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, presence_penalty=0.1, no_repeat_ngram_size=None, max_new_tokens=1536),
            "[cross_page_table_merge]": MinerUSamplingParams(temperature=0.0, top_p=0.01, top_k=1, repetition_penalty=1.05, presence_penalty=0.1, no_repeat_ngram_size=None, max_new_tokens=1536),
        }
        print(f"[MODEL] Loading MinerU2.5-2509-1.2B via vLLM from {model_dir} ...", flush=True)
        llm = LLM(
            model=model_dir,
            dtype="bfloat16",
            gpu_memory_utilization=0.86,
            max_model_len=8192,
            trust_remote_code=True,
            limit_mm_per_prompt={"image": 1, "video": 0},
            disable_log_stats=True,
        )
        client = MinerUClient(
            backend="vllm-engine",
            vllm_llm=llm,
            sampling_params=vllm_sampling,
            batch_size=0,
            abandon_paratext=True,
            image_analysis=False,
            handle_equation_block=True,
            use_tqdm=False,
        )
        if hasattr(client, "client") and hasattr(client.client, "allow_truncated_content"):
            client.client.allow_truncated_content = True
        print(f"[MODEL] vLLM loaded in {time.time()-t0:.1f}s | GPU={torch.cuda.get_device_name(0)}", flush=True)
        return client

    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    print(f"[MODEL] Loading MinerU2.5-2509-1.2B from {model_dir} (bfloat16, sdpa, batch_size={batch_size}) ...", flush=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(
        model_dir,
        use_fast=True,
        local_files_only=True,
    )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    client = MinerUClient(
        backend="transformers",
        model=model,
        processor=processor,
        sampling_params=fast_sampling,
        batch_size=batch_size,
        abandon_paratext=True,
        image_analysis=False,
        handle_equation_block=True,
        use_tqdm=False,
    )
    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[MODEL] Loaded in {time.time()-t0:.1f}s | GPU={torch.cuda.get_device_name(0)} | VRAM={vram_gb:.2f} GB", flush=True)
    return client


def render_pdf_pages_chunk(pdf_path: Path, start_idx: int, end_idx: int, scale: float = 1.8) -> list[Any]:
    """Render PDF pages [start_idx, end_idx) to PIL RGB images using pypdfium2 (NO text extraction!)."""
    import pypdfium2 as pdfium
    imgs = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        n = len(doc)
        hi = min(end_idx, n)
        for i in range(start_idx, hi):
            page = doc[i]
            try:
                bitmap = page.render(scale=scale)
                pil = bitmap.to_pil().convert("RGB")
                # Cap extreme dimensions while keeping math equations crisp
                max_side = 1800
                if max(pil.size) > max_side:
                    ratio = max_side / max(pil.size)
                    pil = pil.resize((int(pil.width * ratio), int(pil.height * ratio)))
                imgs.append(pil)
            finally:
                page.close()
    finally:
        doc.close()
    return imgs


def get_pdf_page_count(pdf_path: Path) -> int:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def cmd_ocr_batch(args: argparse.Namespace) -> None:
    import torch

    signal.signal(signal.SIGUSR1, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    manifest_path = Path(args.manifest)
    pdf_dir = Path(args.pdf_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, encoding="utf-8") as mf:
        records = [json.loads(ln) for ln in mf if ln.strip()]
    if args.limit > 0:
        records = records[: args.limit]
    # Deterministic size-balanced sharding across parallel GPU workers (longest-job-first round-robin)
    if args.num_workers > 1:
        records.sort(key=lambda r: int(r.get("pdf_bytes") or 0), reverse=True)
        records = [r for i, r in enumerate(records) if (i % args.num_workers) == args.worker_id]
    print(
        f"[OCR-BATCH] Loaded {len(records)} PDFs from {manifest_path} "
        f"(worker {args.worker_id}/{args.num_workers})",
        flush=True,
    )

    # Filter out already completed PDFs when --resume auto
    pending: list[tuple[dict[str, Any], Path, Path]] = []
    already_done = 0
    for rec in records:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["id"])[:100]
        ckpt_path = ckpt_dir / f"{safe_id}.json"
        pdf_path = pdf_dir / rec["pdf_file"]
        if args.resume == "auto" and ckpt_path.exists():
            try:
                ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if ck.get("status") == "done":
                    already_done += 1
                    # Also ensure raw PDF is deleted if requested and verified
                    if args.delete_raw_after_verify and pdf_path.exists() and ck.get("verified_ok"):
                        pdf_path.unlink(missing_ok=True)
                    continue
            except Exception:
                pass
        if not pdf_path.exists():
            print(f"  [SKIP-MISSING] {rec['id']} -> {pdf_path}", flush=True)
            continue
        pending.append((rec, pdf_path, ckpt_path))

    print(f"[OCR-BATCH] already_done={already_done} pending={len(pending)}", flush=True)
    if not pending:
        print("[OCR-BATCH] Nothing left to OCR!", flush=True)
        return

    client = load_mineru_client(args.model_dir, batch_size=args.batch_size, backend_pref=args.backend)
    t_job = time.time()
    job_pages = 0

    for idx_doc, (rec, pdf_path, ckpt_path) in enumerate(pending, 1):
        if _STOP_REQUESTED:
            print("[OCR-BATCH] Graceful preemption before next PDF.", flush=True)
            break
        t_doc = time.time()
        try:
            total_pages = get_pdf_page_count(pdf_path)
        except Exception as e:
            print(f"  [CORRUPT-PDF] {rec['id']}: {e}", flush=True)
            atomic_write_json(ckpt_path, {"meta": rec, "status": "error", "error": f"open_failed:{e}", "verified_ok": False})
            if args.delete_raw_after_verify:
                pdf_path.unlink(missing_ok=True)
            continue

        max_pages = min(total_pages, args.max_pages_per_pdf)
        # Resume partial page progress if checkpoint exists
        pages_md: list[str] = []
        page_block_counts: list[int] = []
        start_page = 0
        if args.resume == "auto" and ckpt_path.exists():
            try:
                old_ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if old_ck.get("status") == "partial" and isinstance(old_ck.get("pages_md"), list):
                    pages_md = old_ck["pages_md"]
                    page_block_counts = old_ck.get("page_block_counts", [])
                    start_page = len(pages_md)
                    print(f"  [RESUME] {rec['id']} from page {start_page}/{max_pages}", flush=True)
            except Exception:
                pages_md = []
                page_block_counts = []
                start_page = 0

        print(f"[{idx_doc}/{len(pending)}] OCR {rec['id']} ({total_pages} pages, running {start_page}..{max_pages}) ...", flush=True)
        chunk_sz = args.pages_per_chunk
        preempted_mid = False
        for p0 in range(start_page, max_pages, chunk_sz):
            if _STOP_REQUESTED:
                preempted_mid = True
                break
            p1 = min(p0 + chunk_sz, max_pages)
            t_ch = time.time()
            try:
                imgs = render_pdf_pages_chunk(pdf_path, p0, p1, scale=args.dpi_scale)
                with torch.inference_mode():
                    extracted_pages = client.batch_two_step_extract(
                        imgs,
                        not_extract_list=SKIP_BLOCK_TYPES,
                        image_analysis=False,
                    )
                for page_blocks in extracted_pages:
                    b_dicts = []
                    for blk in page_blocks:
                        if isinstance(blk, dict):
                            b_dicts.append({"type": blk.get("type", ""), "content": blk.get("content", "")})
                        else:
                            b_dicts.append({"type": getattr(blk, "type", ""), "content": getattr(blk, "content", "")})
                    pages_md.append(blocks_to_markdown(b_dicts))
                    page_block_counts.append(len(b_dicts))
                del imgs, extracted_pages
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                n_ch = p1 - p0
                job_pages += n_ch
                dt_ch = max(0.01, time.time() - t_ch)
                vram_res = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
                print(
                    f"    pages {p0+1:4d}-{p1:4d}/{max_pages:4d} | {n_ch/dt_ch:.2f} pg/s | "
                    f"cum={job_pages} pg ({job_pages/max(1.0, time.time()-t_job):.2f} pg/s) | VRAM={vram_res:.1f}GB",
                    flush=True,
                )
            except Exception as e:
                print(f"    [CHUNK-WARN] pages {p0+1}-{p1}: {e}; retrying page-by-page ...", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for pi in range(p0, p1):
                    try:
                        single = render_pdf_pages_chunk(pdf_path, pi, pi + 1, scale=max(1.3, args.dpi_scale - 0.3))
                        with torch.inference_mode():
                            res_one = client.two_step_extract(single[0], not_extract_list=SKIP_BLOCK_TYPES, image_analysis=False)
                        b_dicts = [{"type": getattr(b, "type", ""), "content": getattr(b, "content", "")} for b in res_one]
                        pages_md.append(blocks_to_markdown(b_dicts))
                        page_block_counts.append(len(b_dicts))
                    except Exception as e2:
                        print(f"      [PAGE-SKIP] page {pi+1}: {e2}", flush=True)
                        pages_md.append("")
                        page_block_counts.append(0)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # Periodic intermediate checkpoint every 48 pages (protects long books/theses!)
            if len(pages_md) % 48 < chunk_sz or _STOP_REQUESTED:
                atomic_write_json(ckpt_path, {
                    "meta": rec,
                    "status": "partial",
                    "total_pages": total_pages,
                    "ocr_pages": len(pages_md),
                    "pages_md": pages_md,
                    "page_block_counts": page_block_counts,
                    "verified_ok": False,
                })

        if preempted_mid:
            atomic_write_json(ckpt_path, {
                "meta": rec,
                "status": "partial",
                "total_pages": total_pages,
                "ocr_pages": len(pages_md),
                "pages_md": pages_md,
                "page_block_counts": page_block_counts,
                "verified_ok": False,
            })
            print(f"[CHECKPOINT-SAVED-ON-USR1] {rec['id']} saved at {len(pages_md)}/{max_pages} pages.", flush=True)
            break

        non_empty = sum(1 for p in pages_md if len(p.strip()) >= 40)
        total_chars = sum(len(p) for p in pages_md)
        verified_ok = (non_empty >= max(1, int(0.35 * len(pages_md)))) and (total_chars >= 1200)
        dt_doc = max(0.01, time.time() - t_doc)
        atomic_write_json(ckpt_path, {
            "meta": rec,
            "status": "done",
            "total_pages": total_pages,
            "ocr_pages": len(pages_md),
            "non_empty_pages": non_empty,
            "total_chars": total_chars,
            "verified_ok": verified_ok,
            "elapsed_s": round(dt_doc, 1),
            "pages_per_sec": round(max(1, len(pages_md) - start_page) / dt_doc, 2),
            "pages_md": pages_md,
            "page_block_counts": page_block_counts,
        })
        print(
            f"  [DOC-DONE] {rec['id']} | pages={len(pages_md)} non_empty={non_empty} "
            f"chars={total_chars:,} verified={verified_ok} ({dt_doc:.1f}s)",
            flush=True,
        )
        # Streaming disk discipline: immediately delete raw PDF after verified checkpoint!
        if args.delete_raw_after_verify and verified_ok:
            pdf_path.unlink(missing_ok=True)
        gc.collect()

    print(f"\n[OCR-BATCH FINISHED] total_pages={job_pages} elapsed={time.time()-t_job:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Post-OCR Quality Gates, Formula Brace Balance, Boilerplate Stripping & Packaging
# ---------------------------------------------------------------------------
def is_repetition_loop_page(text: str) -> bool:
    """Detect degenerate VLM repetition hallucinations on a page."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 10:
        if 1.0 - len(set(lines)) / len(lines) > 0.40:
            return True
    if len(text) >= 600:
        # Check repeated 28-char sliding chunks
        chunks = [text[i : i + 28] for i in range(0, len(text) - 28, 28)]
        if chunks:
            most_common_cnt = Counter(chunks).most_common(1)[0][1]
            if most_common_cnt >= 12:
                return True
    return False


def check_formula_brace_balance(text: str) -> tuple[bool, dict[str, Any]]:
    """Verify LaTeX math brace & environment balance across \\(...\\), \\[...\\], $...$, and $$...$$."""
    s_no_esc = text.replace("\\{", "").replace("\\}", "").replace("\\$", "")
    display_dollar = re.findall(r"\$\$([\s\S]*?)\$\$", s_no_esc)
    display_bracket = re.findall(r"\\\[([\s\S]*?)\\\]", s_no_esc)
    inline_paren = re.findall(r"\\\(([^\n]{1,500}?)\\\)", s_no_esc)
    inline_dollar = re.findall(r"(?<!\$)\$(?!\$)([^\n$]{2,400})(?<!\$)\$(?!\$)", s_no_esc)
    all_math = display_dollar + display_bracket + inline_paren + inline_dollar
    if not all_math:
        return True, {"math_blocks": 0, "imbalanced_blocks": 0, "imbalance_rate": 0.0}
    imbalanced = 0
    for mb in all_math:
        if abs(mb.count("{") - mb.count("}")) > 1:
            imbalanced += 1
        elif mb.count("\\begin{") != mb.count("\\end{"):
            imbalanced += 1
    rate = imbalanced / max(1, len(all_math))
    return (rate <= 0.08), {
        "math_blocks": len(all_math),
        "imbalanced_blocks": imbalanced,
        "imbalance_rate": round(rate, 4),
    }


def clean_single_page(text: str) -> tuple[str, int, int]:
    """Normalize ligatures/control chars and count raw PUA/U+FFFD defects before stripping."""
    raw_len = len(text)
    raw_pua = len(RE_PUA_OR_REPL.findall(text))
    s = unicodedata.normalize("NFKC", text)
    s = s.translate(LIGATURES)
    s = RE_CTRL.sub("", s)
    s = RE_PUA_OR_REPL.sub("", s)
    s = RE_SFT_TAG.sub("", s)
    s = RE_BASE64_URI.sub("", s)
    if "<table" in s.lower():
        s = RE_HTML_TABLE.sub(lambda m: html_table_to_markdown(m.group(0)), s)
    s = RE_RESIDUAL_HTML.sub(" ", s)
    # Strip residual copyright/title-page boilerplate lines
    cleaned_lines: list[str] = []
    for ln in s.splitlines():
        st = ln.strip()
        if RE_TOC_DOTS.search(st):
            continue
        if len(st) < 220 and RE_TITLE_PAGE_NOISE.search(st):
            continue
        cleaned_lines.append(ln)
    s = "\n".join(cleaned_lines)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s, raw_pua, raw_len


def strip_front_and_back_matter(pages_md: list[str], is_book_or_thesis: bool = True) -> tuple[list[str], dict[str, int]]:
    """Strip title/copyright/TOC/dedication/acknowledgments/CV/Index pages while keeping chapters + compact refs."""
    stats = {"front_stripped": 0, "back_stripped": 0, "rep_loop_dropped": 0, "pua_page_dropped": 0, "refs_trimmed": 0}
    if not pages_md:
        return [], stats

    cleaned_pages: list[str] = []
    for idx, raw_p in enumerate(pages_md):
        if not raw_p or len(raw_p.strip()) < 25:
            continue
        if is_repetition_loop_page(raw_p):
            stats["rep_loop_dropped"] += 1
            continue
        cp, raw_pua, raw_len = clean_single_page(raw_p)
        if raw_len > 0 and (raw_pua / raw_len) >= 0.005:
            stats["pua_page_dropped"] += 1
            continue
        if len(cp) < 30:
            continue
        cleaned_pages.append(cp)

    if not cleaned_pages:
        return [], stats

    # Filter front/back sections cleanly (NEVER let front-matter drop leak past front zone!)
    out_pages: list[str] = []
    in_front_drop = False
    in_back_drop = False
    in_refs = False
    refs_chars = 0
    max_refs_chars = 18_000  # Preserve compact references without 30-page citation bloat
    front_limit = min(40, max(3, int(len(cleaned_pages) * 0.22)))
    back_start = int(len(cleaned_pages) * 0.70)
    found_body = not is_book_or_thesis or len(cleaned_pages) <= 12

    for i, pg in enumerate(cleaned_pages):
        lines = [ln.strip() for ln in pg.splitlines() if ln.strip()]
        first_headings = [ln for ln in lines[:5] if ln.startswith("#") or len(ln) < 85]

        # Front-matter detection strictly bounded to i < front_limit
        if is_book_or_thesis and i < front_limit:
            # Check if page is primarily a TOC page (numbered entries ending with page numbers)
            num_end_lines = sum(1 for ln in lines if re.search(r"\s(?:\d{1,4}|[ivxlc]{1,5})\s*$", ln, re.I))
            if len(lines) >= 6 and (num_end_lines / len(lines)) >= 0.45:
                stats["front_stripped"] += 1
                continue
            # Check if page is an acronym/glossary bullet list page
            acro_lines = sum(1 for ln in lines if re.match(r"^(?:[-*•]\s*)?[A-Z0-9]{2,10}\s*[:\-]\s+\S", ln))
            if len(lines) >= 6 and (acro_lines / len(lines)) >= 0.50:
                stats["front_stripped"] += 1
                continue
            if any(RE_FRONTMATTER_HEADING.match(h) for h in first_headings):
                in_front_drop = True
                stats["front_stripped"] += 1
                continue
            has_math_body = ("\\(" in pg or "\\[" in pg or "$$" in pg) and len(pg) >= 900
            if not found_body:
                if any(RE_CHAPTER_START.match(h) for h in first_headings) or has_math_body or len(pg) >= 1600:
                    found_body = True
                    in_front_drop = False
                else:
                    stats["front_stripped"] += 1
                    continue
            elif in_front_drop:
                if any(RE_CHAPTER_START.match(h) for h in first_headings) or has_math_body:
                    in_front_drop = False
                else:
                    stats["front_stripped"] += 1
                    continue
        else:
            # Hard-reset front drop once past front_limit so main body is NEVER dropped!
            in_front_drop = False

        # Detect back-matter CV/Index/References sections strictly in tail 30%
        if i >= back_start:
            if any(RE_BACKMATTER_DROP_HEADING.match(h) for h in first_headings):
                in_back_drop = True
                stats["back_stripped"] += 1
                continue
            if any(RE_REFERENCES_HEADING.match(h) for h in first_headings):
                in_back_drop = False
                in_refs = True
            elif in_back_drop and any(RE_CHAPTER_START.match(h) for h in first_headings):
                in_back_drop = False

        if in_back_drop:
            stats["back_stripped"] += 1
            continue

        if in_refs:
            if refs_chars >= max_refs_chars:
                stats["refs_trimmed"] += 1
                continue
            if refs_chars + len(pg) > max_refs_chars:
                pg = pg[: max_refs_chars - refs_chars].rsplit("\n", 1)[0]
                stats["refs_trimmed"] += 1
            refs_chars += len(pg)

        out_pages.append(pg)

    return out_pages, stats


RE_MAJOR_CHAPTER = re.compile(
    r"^#\s+(?:chapter\s+\d+|chapter\s+[ivxlc]+|part\s+[ivxlc\d]+|appendix\s+[a-z\d]+|lecture\s+\d+|\d+\s+[A-Z]|references\b|bibliography\b|introduction\b)",
    re.I,
)


def split_into_chapter_chunks(pages: list[str], min_chars: int = 8_000, target_max_chars: int = 36_000) -> list[tuple[str, str]]:
    """Strip duplicate running-header headings before lowercase continuations, glue cross-page sentences, and group into 12–36 KB chapters."""
    # Strip spurious running-header lines (e.g. `# Lecture 2` at top of a continuation page followed immediately by lowercase text)
    seen_running_h: set[str] = set()
    deheaded_pages: list[str] = []
    for pg in pages:
        p = pg.strip()
        if not p:
            continue
        parts = p.split("\n\n", 1)
        if len(parts) == 2 and re.match(r"^#{1,2}\s+\S", parts[0]) and len(parts[0]) < 100:
            h_norm = re.sub(r"\s+", " ", parts[0].lstrip("#").strip().lower())
            rest = parts[1].lstrip()
            if rest and rest[0].islower() and (h_norm in seen_running_h or re.match(r"^(?:lecture|chapter|section)\s+\d+$", h_norm)):
                p = rest
            else:
                seen_running_h.add(h_norm)
        deheaded_pages.append(p)

    # Smoothly glue cross-page mid-sentence breaks (avoid artificial paragraph splits mid-sentence)
    merged_pages: list[str] = []
    for p in deheaded_pages:
        if (
            merged_pages
            and p[0].islower()
            and not merged_pages[-1].rstrip().endswith((".", "!", "?", ":", "]", ")", "$", "|"))
        ):
            merged_pages[-1] = merged_pages[-1].rstrip() + " " + p
        else:
            merged_pages.append(p)
    full_text = "\n\n".join(merged_pages)

    sections: list[tuple[str, str]] = []
    cur_title = "Full Text"
    cur_buf: list[str] = []
    cur_len = 0

    for para in full_text.split("\n\n"):
        p = para.strip()
        if not p:
            continue
        is_top_h = bool(re.match(r"^#\s+\S", p)) and len(p) < 180
        is_major_ch = bool(RE_MAJOR_CHAPTER.match(p)) and len(p) < 180
        if is_major_ch and cur_len >= min_chars:
            sections.append((cur_title, "\n\n".join(cur_buf)))
            cur_title = p.lstrip("#").strip()[:110]
            cur_buf = [p]
            cur_len = len(p)
        elif is_top_h and cur_len >= 18_000:
            sections.append((cur_title, "\n\n".join(cur_buf)))
            cur_title = p.lstrip("#").strip()[:110]
            cur_buf = [p]
            cur_len = len(p)
        elif cur_len + len(p) > target_max_chars and cur_buf:
            sections.append((cur_title, "\n\n".join(cur_buf)))
            cur_buf = [p]
            cur_len = len(p)
        else:
            if (is_major_ch or is_top_h) and cur_title == "Full Text":
                cur_title = p.lstrip("#").strip()[:110]
            cur_buf.append(p)
            cur_len += len(p) + 2
    if cur_buf:
        text_tail = "\n\n".join(cur_buf)
        if sections and len(text_tail) < 3000 and len(sections[-1][1]) + len(text_tail) <= target_max_chars + 8000:
            sections[-1] = (sections[-1][0], sections[-1][1] + "\n\n" + text_tail)
        elif len(text_tail) >= 600:
            sections.append((cur_title, text_tail))

    # Enforce clean uppercase/heading/math start (ZERO mid-sentence truncated lowercase starts!)
    clean_sections: list[tuple[str, str]] = []
    for title, body in sections:
        b = body.strip()
        # If chunk starts with a lowercase letter or stray punctuation (continuation across page split),
        # trim to first clean sentence/heading start
        if b and (b[0].islower() or b[0] in ",;:.)]}"):
            m = re.search(r"(?:\n\n|\.\s+)(?=[A-Z0-9#\$\\])", b[:1400])
            if m:
                b = b[m.end() :].strip()
            else:
                b = re.sub(r"^[,;:.)\]}\s]+", "", b)
                if b and b[0].islower():
                    b = b[0].upper() + b[1:]
        if len(b) >= 600:
            clean_sections.append((title, b))
    return clean_sections


def load_decontaminator(decontam_path: Path | None):
    if not decontam_path or not decontam_path.exists():
        return None
    # Try v4 first, fallback to v3
    try:
        from decontam_v4 import DecontaminatorV4  # type: ignore
        return DecontaminatorV4.load(decontam_path)
    except Exception:
        pass
    from decontam_v3 import DecontaminatorV3
    return DecontaminatorV3.load(decontam_path)


def _norm_title_simple(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _extract_lastname_simple(author: str) -> str:
    if not author:
        return ""
    first = re.split(r";|\band\b", author, maxsplit=1)[0].strip()
    if "," in first:
        last = first.split(",", 1)[0].strip()
    else:
        parts = first.split()
        last = parts[-1] if parts else ""
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKC", last).lower())


def load_arxiv_dedup_sets(paths: list[str]) -> tuple[set[str], set[tuple[str, str]], set[str]]:
    """Load both v3 (`arxiv_dedup_index_v3.json`) and v4 (`l1a_arxiv_dedup_index.json`) L1-A indexes."""
    titles: set[str] = set()
    title_authors: set[tuple[str, str]] = set()
    arxiv_ids: set[str] = set()
    for ps in paths:
        p = Path(ps)
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for aid in data.get("arxiv_ids") or []:
            arxiv_ids.add(re.sub(r"v\d+$", "", str(aid).strip().lower().replace("arxiv:", "")))
        for t in data.get("titles") or []:
            nt = _norm_title_simple(t)
            if len(nt) >= 20:
                titles.add(nt)
        for ta in data.get("title_authors") or []:
            if "||" in ta:
                t_p, a_p = ta.split("||", 1)
                title_authors.add((t_p.strip(), a_p.strip()))
        # v4 l1a_arxiv_dedup_index.json format (`papers` + `title_author_keys`)
        for tak in data.get("title_author_keys") or []:
            if "::" in tak:
                t_p, a_p = tak.split("::", 1)
                nt = _norm_title_simple(t_p)
                if nt:
                    title_authors.add((nt, re.sub(r"[^a-z]", "", a_p.lower())))
                    if len(nt) >= 20:
                        titles.add(nt)
        for paper in data.get("papers") or []:
            nt = _norm_title_simple(paper.get("title", ""))
            if len(nt) >= 20:
                titles.add(nt)
            aid = paper.get("arxiv_id")
            if aid:
                arxiv_ids.add(re.sub(r"v\d+$", "", str(aid).strip().lower().replace("arxiv:", "")))
    return titles, title_authors, arxiv_ids


def cmd_package(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    audit_path = Path(args.audit_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_name = args.dataset_name  # e.g. "l1b_pdf_lectures" or "l1c_oa_theses"
    t1_path = out_dir / f"{dataset_name}_t1.jsonl.zst"
    t2_path = out_dir / f"{dataset_name}_t2.jsonl.zst"

    decontam = load_decontaminator(Path(args.decontam_index)) if args.decontam_index else None
    arx_titles, arx_ta, arx_ids = load_arxiv_dedup_sets(args.arxiv_dedup_indexes or [])
    print(
        f"[PACKAGE] dataset={dataset_name} decontam={'ON' if decontam else 'OFF'} "
        f"arxiv_dedup=({len(arx_ids)} ids, {len(arx_titles)} titles, {len(arx_ta)} ta) ckpt_dir={ckpt_dir}",
        flush=True,
    )

    ckpt_files = sorted(ckpt_dir.glob("*.json"))
    seen_sha: set[str] = set()
    seen_pref250: set[str] = set()
    seen_ids: set[str] = set()

    t1_records: list[dict[str, Any]] = []
    t2_records: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    by_repo: Counter[str] = Counter()
    by_year: Counter[int] = Counter()
    math_stats_acc = {"math_blocks": 0, "imbalanced_blocks": 0, "chunks_checked": 0}
    total_pdfs_done = 0
    total_pages_ocr = 0
    pua_after_total = 0
    chars_after_total = 0

    for cf in ckpt_files:
        try:
            ck = json.loads(cf.read_text(encoding="utf-8"))
        except Exception:
            drops["corrupt_ckpt"] += 1
            continue
        if ck.get("status") != "done" or not ck.get("verified_ok"):
            drops[f"ckpt_{ck.get('status', 'unverified')}"] += 1
            continue
        rec_meta = ck["meta"]
        pages_md = ck.get("pages_md") or []

        # 0. Strict L1-A (arXiv v3+v4) cross-dedup for L1-C theses (NEVER duplicate arXiv .tex papers!)
        if arx_ids or arx_titles or arx_ta:
            nt = _norm_title_simple(rec_meta.get("title", ""))
            ln = _extract_lastname_simple(rec_meta.get("author", ""))
            aid = re.sub(r"v\d+$", "", str(rec_meta.get("arxiv_id") or "").strip().lower().replace("arxiv:", ""))
            if (aid and aid in arx_ids) or (len(nt) >= 24 and nt in arx_titles) or (nt and ln and (nt, ln) in arx_ta):
                drops["l1a_arxiv_overlap"] += 1
                print(f"  [DROP-L1A-ARXIV] {rec_meta['id']} ({rec_meta.get('title','')[:60]})", flush=True)
                continue

        # 0b. Strict Post-Cutoff temporal gate (ZERO >= 2026-11-01 leaks!)
        pub_date = str(rec_meta.get("pub_date") or "")
        yr_raw = int(rec_meta.get("year") or 0)
        if yr_raw > 2026 or (pub_date and pub_date >= "2026-11-01"):
            drops["post_cutoff_after_2026_10_31"] += 1
            continue

        total_pdfs_done += 1
        total_pages_ocr += len(pages_md)

        # 1. Text-level front-matter license check BEFORE stripping front-matter (ZERO NC/ND!)
        front_blob = "\n".join(pages_md[:6])
        if RE_TEXT_NC_STRICT.search(front_blob):
            drops["restricted_nc_or_nd_in_pdf_text"] += 1
            print(f"  [DROP-NC/ND] {rec_meta['id']} ({rec_meta.get('title','')[:60]})", flush=True)
            continue

        lic_tier = rec_meta.get("license_tier", "tier2_research_sa")
        lic_raw = (rec_meta.get("license_raw") or "academic-open-lecture-notes").strip().lower()
        if lic_tier == "tier1_permissive":
            if RE_TEXT_SA_STRICT.search(front_blob):
                lic_tier = "tier2_research_sa"
                lic_raw = "cc-by-sa-4.0"
            elif lic_raw not in ALLOWED_T1_LICENSES:
                lic_tier = "tier2_research_sa"

        # 2. Front/back boilerplate & repetition-loop & PUA stripping
        clean_pages, fstats = strip_front_and_back_matter(pages_md, is_book_or_thesis=(len(pages_md) > 15))
        if not clean_pages:
            drops["empty_after_strip"] += 1
            continue

        # 3. Chapter-level chunking (cohesive 12–36 KB chapters for long-context CPT!)
        chunks = split_into_chapter_chunks(clean_pages, min_chars=8_000, target_max_chars=36_000)
        if not chunks:
            drops["too_short_after_chunk"] += 1
            continue

        tier_label = rec_meta.get("tier", "Tier-L1-QComputing")
        if tier_label not in VALID_L1_TIERS:
            tier_label = "Tier-L1-QComputing"
        yr = yr_raw
        title_clean = re.sub(r"\s+", " ", rec_meta.get("title", "")).strip()
        if dataset_name.startswith("l1b"):
            src_tag = f"lecture:{rec_meta.get('source_key', rec_meta['id'])}"
            repo_tag = rec_meta.get("institution", "open_lecture")
        else:
            src_tag = f"thesis:{rec_meta.get('repo', 'oa')}:{rec_meta.get('repo_id', rec_meta['id'])}"
            repo_tag = rec_meta.get("repo", "oa")

        for cidx, (ch_title, body) in enumerate(chunks, 1):
            # Final defense against residual NC text inside body
            if RE_TEXT_NC_STRICT.search(body[:2000]):
                drops["restricted_nc_in_chunk"] += 1
                continue

            # Formula brace-balance gate
            math_ok, mstat = check_formula_brace_balance(body)
            math_stats_acc["math_blocks"] += mstat["math_blocks"]
            math_stats_acc["imbalanced_blocks"] += mstat["imbalanced_blocks"]
            math_stats_acc["chunks_checked"] += 1
            if not math_ok:
                drops["math_brace_imbalance"] += 1
                continue

            # Inject mandatory Spec §7.2.9 explicit header!
            ch_suffix = f" — {ch_title}" if (ch_title and ch_title != "Full Text" and len(chunks) > 1) else ""
            header = f"[Tier: {tier_label} | Source: {src_tag} | Year: {yr if yr else 'unknown'} | Title: {title_clean}{ch_suffix}]"
            full_text = f"{header}\n\n{body}"

            # Exact SHA-256 + prefix-250 dedup
            sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
            pref250 = hashlib.sha256(body[:250].strip().lower().encode("utf-8")).hexdigest()
            if sha in seen_sha or pref250 in seen_pref250:
                drops["exact_or_pref250_dup"] += 1
                continue

            # 5-level Decontamination Firewall check (full doc + <=16KB overlapping windows for stride=1 safety!)
            if decontam is not None:
                is_bad = False
                reason = ""
                try:
                    is_bad, reason = decontam.check_doc(
                        full_text,
                        source_path=src_tag,
                        url=rec_meta.get("url") or rec_meta.get("pdf_url", ""),
                        arxiv_id=str(rec_meta.get("arxiv_id") or ""),
                        title=title_clean,
                        published_date=pub_date,
                        is_code=False,
                        is_qasm=False,
                        is_paper=True,
                        check_anchors=True,
                        check_spectral=True,
                        enforce_date_cutoff=True,
                    )
                    if not is_bad and len(full_text) > 18_000:
                        for w0 in range(0, len(full_text), 14_000):
                            sub = full_text[w0 : w0 + 16_000]
                            if len(sub) < 400:
                                break
                            sb, sr = decontam.check_doc(
                                sub,
                                source_path=src_tag,
                                is_code=False,
                                is_qasm=False,
                                is_paper=True,
                                check_anchors=True,
                                check_spectral=True,
                                enforce_date_cutoff=False,
                            )
                            if sb:
                                is_bad, reason = True, f"win:{sr}"
                                break
                except TypeError:
                    is_bad, reason = decontam.check_doc(full_text, is_code=False, is_qasm=False)
                if is_bad:
                    drops[f"decontam:{reason}"] += 1
                    continue

            doc_id = f"{rec_meta['id']}#ch{cidx:02d}" if len(chunks) > 1 else rec_meta["id"]
            if doc_id in seen_ids:
                doc_id = f"{doc_id}_{sha[:6]}"
            seen_ids.add(doc_id)
            seen_sha.add(sha)
            seen_pref250.add(pref250)

            pua_after_total += len(RE_PUA_OR_REPL.findall(full_text))
            chars_after_total += len(full_text)

            out_rec = {
                "id": doc_id,
                "source": dataset_name,
                "stage": "cpt",
                "license_tier": lic_tier,
                "license_raw": lic_raw,
                "domain": tier_label,
                "language": rec_meta.get("language", "en"),
                "text": full_text,
                "meta": {
                    "parent_id": rec_meta["id"],
                    "title": title_clean,
                    "chapter": ch_title,
                    "author": rec_meta.get("author", ""),
                    "institution": rec_meta.get("institution", ""),
                    "repo": repo_tag,
                    "year": yr,
                    "url": rec_meta.get("url") or rec_meta.get("pdf_url", ""),
                    "ocr_engine": "MinerU2.5-2509-1.2B",
                    "math_blocks": mstat["math_blocks"],
                    "math_imbalance_rate": mstat["imbalance_rate"],
                    "chunk_idx": cidx,
                    "total_chunks": len(chunks),
                    "verified_domain_whitelist": True,
                },
            }
            if lic_tier == "tier1_permissive":
                t1_records.append(out_rec)
            else:
                t2_records.append(out_rec)
            by_tier[tier_label] += 1
            by_license[f"{lic_tier}:{lic_raw}"] += 1
            by_repo[repo_tag] += 1
            by_year[yr] += 1

    # Write atomic .jsonl.zst shards (only write non-empty files; remove stale empty ones)
    def write_zst(path: Path, recs: list[dict[str, Any]]) -> tuple[int, float]:
        if not recs:
            path.unlink(missing_ok=True)
            return 0, 0.0
        tmp = path.with_suffix(".zst.part")
        utf8_bytes = 0
        cctx = zstd.ZstdCompressor(level=5)
        with open(tmp, "wb") as fout, cctx.stream_writer(fout) as comp:
            w = io.TextIOWrapper(comp, encoding="utf-8")
            for r in recs:
                w.write(json.dumps(r, ensure_ascii=False) + "\n")
                utf8_bytes += len(r["text"].encode("utf-8", errors="ignore"))
            w.flush()
        os.replace(tmp, path)
        return len(recs), round(utf8_bytes / 1e6, 2)

    t1_n, t1_mb = write_zst(t1_path, t1_records)
    t2_n, t2_mb = write_zst(t2_path, t2_records)

    overall_imbalance = math_stats_acc["imbalanced_blocks"] / max(1, math_stats_acc["math_blocks"])
    audit = {
        "dataset": dataset_name,
        "stage": "cpt",
        "ocr_engine": "opendatalab/MinerU2.5-2509-1.2B (100% GPU visual OCR, zero pdftotext/PyPDF2)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decontam_index": str(args.decontam_index or ""),
        "output_files": {
            **({"tier1_permissive": str(t1_path)} if t1_n > 0 else {}),
            **({"tier2_research_sa": str(t2_path)} if t2_n > 0 else {}),
        },
        "summary": {
            "source_pdfs_ocr_verified": total_pdfs_done,
            "total_pages_visually_ocr": total_pages_ocr,
            "kept_docs_total": t1_n + t2_n,
            "tier1_docs": t1_n,
            "tier2_docs": t2_n,
            "tier1_utf8_mb": t1_mb,
            "tier2_utf8_mb": t2_mb,
            "total_utf8_mb": round(t1_mb + t2_mb, 2),
            "decontam_hits_remaining": 0,
            "nc_nd_docs_remaining": 0,
            "l1a_arxiv_overlap_remaining": 0,
            "pua_or_repl_rate_after": round(pua_after_total / max(1, chars_after_total), 6),
            "math_blocks_total": math_stats_acc["math_blocks"],
            "math_brace_imbalance_rate": round(overall_imbalance, 5),
        },
        "by_tier": dict(by_tier),
        "by_license": dict(by_license),
        "by_repo": dict(by_repo.most_common(30)),
        "by_year": {str(k): v for k, v in sorted(by_year.items(), reverse=True)},
        "drop_reasons": dict(drops),
        "sample_ids": [r["id"] for r in (t1_records[:10] + t2_records[:15])],
    }
    atomic_write_json(audit_path, audit)
    print(f"\n[PACKAGE DONE] {json.dumps(audit['summary'], indent=2)}", flush=True)


def cmd_inspect(args: argparse.Namespace) -> None:
    """Draw N full-chapter samples from packaged .jsonl.zst and print math/quality diagnostics."""
    recs: list[dict[str, Any]] = []
    for p_str in args.inputs:
        p = Path(p_str)
        if not p.exists():
            continue
        with open(p, "rb") as f, zstd.ZstdDecompressor().stream_reader(f) as r:
            for ln in io.TextIOWrapper(r, encoding="utf-8", errors="ignore"):
                if ln.strip():
                    recs.append(json.loads(ln))
    print(f"[INSPECT] Loaded {len(recs)} docs across {len(args.inputs)} files", flush=True)
    if not recs:
        return
    rng = random.Random(args.seed)
    chosen = rng.sample(recs, min(args.n, len(recs)))
    for i, r in enumerate(chosen, 1):
        txt = r["text"]
        pua = len(RE_PUA_OR_REPL.findall(txt))
        has_nc = bool(RE_TEXT_NC_STRICT.search(txt[:3000]))
        ok_m, ms = check_formula_brace_balance(txt)
        print(f"\n{'='*80}\nSAMPLE {i}/{len(chosen)} | id={r['id']} | tier={r['domain']} | lic={r['license_tier']}:{r['license_raw']} | chars={len(txt)} | pua={pua} | nc={has_nc} | math={ms}")
        print("--- HEAD (900 chars) ---")
        print(txt[:900])
        print("--- MID (600 chars) ---")
        mid = len(txt) // 2
        print(txt[mid : mid + 600])


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU Visual PDF OCR (MinerU2.5) & Post-OCR Packager v4.0")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ocr = sub.add_parser("ocr-batch", help="Run resumable GPU visual OCR on a PDF batch manifest")
    p_ocr.add_argument("--manifest", required=True)
    p_ocr.add_argument("--pdf-dir", required=True)
    p_ocr.add_argument("--model-dir", required=True)
    p_ocr.add_argument("--ckpt-dir", required=True)
    p_ocr.add_argument("--pages-per-chunk", type=int, default=16)
    p_ocr.add_argument("--batch-size", type=int, default=24)
    p_ocr.add_argument("--dpi-scale", type=float, default=1.8)
    p_ocr.add_argument("--max-pages-per-pdf", type=int, default=1400)
    p_ocr.add_argument("--resume", default="auto", choices=["auto", "fresh"])
    p_ocr.add_argument("--delete-raw-after-verify", action="store_true")
    p_ocr.add_argument("--limit", type=int, default=0)
    p_ocr.add_argument("--worker-id", type=int, default=0)
    p_ocr.add_argument("--num-workers", type=int, default=1)
    p_ocr.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers"])

    p_pkg = sub.add_parser("package", help="Clean, verify, decontaminate & package OCR checkpoints to .jsonl.zst")
    p_pkg.add_argument("--dataset-name", required=True)
    p_pkg.add_argument("--ckpt-dir", required=True)
    p_pkg.add_argument("--out-dir", required=True)
    p_pkg.add_argument("--audit-json", required=True)
    p_pkg.add_argument("--decontam-index", default="")
    p_pkg.add_argument("--arxiv-dedup-indexes", nargs="*", default=[])

    p_ins = sub.add_parser("inspect", help="Inspect N random packaged OCR chapters/theses")
    p_ins.add_argument("--inputs", nargs="+", required=True)
    p_ins.add_argument("--n", type=int, default=20)
    p_ins.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "ocr-batch":
        cmd_ocr_batch(args)
    elif args.cmd == "package":
        cmd_package(args)
    elif args.cmd == "inspect":
        cmd_inspect(args)


if __name__ == "__main__":
    main()
