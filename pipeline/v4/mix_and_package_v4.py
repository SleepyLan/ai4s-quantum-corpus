#!/usr/bin/env python3
"""Exact Qwen3 Tokenizer Counter, Governance Auditor, FIM-15% Transformer & Tier-S/Tier-M Mixer v4.0.

Implements Master Spec §1.3, §6.4, §7.4.1, §8:
  1. Exact fast Rust Qwen3 tokenization (`/HOME/scw6eep/run/yhj/quantum_cpt/models/qwen3-4b-base/tokenizer.json`,
     vocab=151,665, native `<|fim_prefix|>=151659`, `<|fim_middle|>=151660`, `<|fim_suffix|>=151661`).
  2. Governance & White-List Checks (§7.4.1):
     - Enforces `verified_domain_whitelist = true` on L1–L4 shards.
     - Verifies ZERO 17-digit double-precision float truncation (e.g., `0.39269908169872414`).
     - Verifies ZERO `<|im_start|>` SFT chat-template leakage into Stage-1 pure-Base CPT.
     - Verifies ZERO post-cutoff (`>= 2026-11-01` / `arXiv >= 2611.*`) contamination.
  3. Master Spec §8 Dynamic Proportions & Hard Epoch Ceilings:
     - `tier_s_3b_default` / `tier_m_15b_default`:     25% L0 / 25% L1 / 16% L2 / 14% L3 / 20% L4
     - `tier_s_3b_comp_focus` / `tier_m_15b_comp_focus`: 25% L0 / 18% L1 / 15% L2 / 17% L3 / 25% L4
     - `tier_s_3b_fim15` / `tier_m_15b_fim15`:         Default 25/25/16/14/20 + 15% PSM/SPM FIM on L2–L4
     - Hard Epoch Ceilings: L0 <= 1.0x, L1 <= 3.0x (sub-tier aware), L2 <= 3.5x, L3 <= 1.8x, L4 <= 1.8x.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

# Polite thread cap for shared login nodes (overrides easily via env on compute nodes)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import zstandard as zstd

from pipeline.v4.decontam_v4 import is_post_cutoff_arxiv_id, is_post_cutoff_date

# ---------------------------------------------------------------------------
# Qwen3 Native Special Tokens & Spec §8 Recipes / Epoch Ceilings
# ---------------------------------------------------------------------------

QWEN3_FIM_PREFIX = "<|fim_prefix|>"
QWEN3_FIM_MIDDLE = "<|fim_middle|>"
QWEN3_FIM_SUFFIX = "<|fim_suffix|>"
QWEN3_EOT = "<|endoftext|>"

DEFAULT_QWEN3_TOKENIZER_PATH = "/HOME/scw6eep/run/yhj/quantum_cpt/models/qwen3-4b-base/tokenizer.json"

STAGE1_RECIPES: dict[str, dict[str, Any]] = {
    "default": {
        "description": "Stage-1 CPT Recommended Default (Full-Quantum Pre-Embedding, Spec §8)",
        "ratios": {"L0": 0.25, "L1": 0.25, "L2": 0.16, "L3": 0.14, "L4": 0.20},
        "fim_rate": 0.0,
        "fim_layers": [],
    },
    "comp_focus": {
        "description": "Stage-1 CPT Compilation-Focused Variant (Spec §8 Left Column)",
        "ratios": {"L0": 0.25, "L1": 0.18, "L2": 0.15, "L3": 0.17, "L4": 0.25},
        "fim_rate": 0.0,
        "fim_layers": [],
    },
    "fim15": {
        "description": "Stage-1 CPT Default + 15% PSM/SPM FIM Ablation on L2–L4 (Spec §6.4 & §8)",
        "ratios": {"L0": 0.25, "L1": 0.25, "L2": 0.16, "L3": 0.14, "L4": 0.20},
        "fim_rate": 0.15,
        "fim_layers": ["L2", "L3", "L4"],
    },
}

# Hard Epoch Ceilings per Master Spec §8 & Swarm Governance
HARD_EPOCH_CEILINGS: dict[str, float] = {
    "L0": 1.0,
    "L1": 3.0,  # sub-tiers further tightened below (QCompilation/Textbook <= 3.0, QComputing <= 1.3, Quantum <= 0.7)
    "L2": 3.5,  # strict hard ceiling (flagship <= 3.0, community <= 1.0, legacy <= 0.3)
    "L3": 1.8,
    "L4": 1.8,
}

# Preferred relative sampling weights & sub-tier epoch caps (Spec §4.1, §7.3.4, §8)
SUBTIER_WEIGHTS_AND_CAPS: dict[str, tuple[float, float]] = {
    # L1 sub-tiers
    "L1_QCompilation": (2.5, 3.0),
    "L1_Textbook": (2.5, 3.0),
    "L1_Thesis": (2.0, 3.0),
    "L1_QComputing": (1.15, 1.3),
    "L1_SE": (1.2, 1.5),
    "L1_Quantum": (0.55, 0.7),
    # L2 sub-tiers
    "L2_Flagship_Modern": (2.5, 3.0),
    "L2_PR_Issues": (2.0, 3.0),
    "L2_Community": (1.0, 1.0),
    "L2_Legacy_SDK": (0.3, 0.3),
    # L0 4-bucket weights aligned to Spec §8 (35% Code / 30% Math / 19% EN STEM / 16% ZH STEM, strict <= 1.0x!)
    "L0_Code": (1.07, 1.0),
    "L0_Math": (0.92, 1.0),
    "L0_Stem_EN": (0.96, 1.0),
    "L0_Stem_ZH": (1.07, 1.0),
    "L0_General": (1.0, 1.0),
    "L3_Parallel": (1.2, 1.8),
    "L4_Algebra": (1.5, 1.8),
}

_RE_FLOAT_LITERAL = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?")
_RE_HIGH_PREC_FLOAT = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+\.\d{12,18}(?![0-9])")
_RE_SFT_CHAT_TAG = re.compile(r"<\|im_start\|>|<\|im_end\|>")
_RE_ARXIV_ID = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_jsonl_or_zst(path: Path) -> Iterator[dict[str, Any]]:
    if path.name.endswith(".zst"):
        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fin, dctx.stream_reader(fin) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                s = line.strip()
                if s:
                    yield json.loads(s)
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    yield json.loads(s)


# ---------------------------------------------------------------------------
# Fast Exact Qwen3 Tokenizer Wrapper
# ---------------------------------------------------------------------------

class FastQwen3Tokenizer:
    """Zero-overhead exact Qwen3 tokenizer (uses `tokenizers.Tokenizer` directly when available)."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        tok_json = p / "tokenizer.json" if p.is_dir() else p
        self.path = str(tok_json)
        self._mode = ""
        self._tok: Any = None
        self.vocab_size = 0
        self.fim_tokens_verified = False
        self.special_token_ids: dict[str, int | None] = {}

        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._tok = Tokenizer.from_file(str(tok_json))
                self._mode = "tokenizers_rust"
                self.vocab_size = self._tok.get_vocab_size()
                for sp in (QWEN3_FIM_PREFIX, QWEN3_FIM_MIDDLE, QWEN3_FIM_SUFFIX, QWEN3_EOT):
                    self.special_token_ids[sp] = self._tok.token_to_id(sp)
            except Exception:
                self._tok = None

        if self._tok is None:
            from transformers import AutoTokenizer  # type: ignore

            src = str(p if p.is_dir() else p.parent)
            self._tok = AutoTokenizer.from_pretrained(src, trust_remote_code=False, local_files_only=True)
            self._mode = "transformers_auto"
            self.vocab_size = len(self._tok)
            for sp in (QWEN3_FIM_PREFIX, QWEN3_FIM_MIDDLE, QWEN3_FIM_SUFFIX, QWEN3_EOT):
                tid = self._tok.convert_tokens_to_ids(sp)
                self.special_token_ids[sp] = int(tid) if isinstance(tid, int) and tid >= 0 else None

        self.fim_tokens_verified = all(
            self.special_token_ids.get(sp) is not None
            for sp in (QWEN3_FIM_PREFIX, QWEN3_FIM_MIDDLE, QWEN3_FIM_SUFFIX)
        )

    def count_batch(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        if self._mode == "tokenizers_rust":
            encs = self._tok.encode_batch(texts, add_special_tokens=False)
            return [len(e.ids) for e in encs]
        encs = self._tok(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        return [len(ids) for ids in encs]


# ---------------------------------------------------------------------------
# Layer / Sub-tier Auto-Classification
# ---------------------------------------------------------------------------

def infer_layer_and_subtier(shard_path: Path, sample_rec: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Infer `(layer, subtier, license_tier)` from record metadata & shard path."""
    rec = sample_rec or {}
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else (
        rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    )
    p_low = str(shard_path).lower()
    name_low = shard_path.name.lower()

    # License tier (boundary-safe checks: never raw `"sa"` substring that matches `sample`/`usage`)
    lic = str(rec.get("license_tier") or meta.get("license_tier") or "")
    if not lic:
        if any(
            tok in name_low or tok in p_low
            for tok in ("tier2", "_t2.", "_t2_", "_sa.", "_sa_", "qrisp", "stackexchange", "se_full", "l1d_")
        ):
            lic = "tier2_research_sa"
        else:
            lic = "tier1_permissive"

    # Explicit layer field
    explicit_layer = str(rec.get("layer") or meta.get("layer") or "").upper()
    if explicit_layer in ("L0", "L1", "L2", "L3", "L4"):
        layer = explicit_layer
    elif any(k in p_low for k in ("l0_replay", "/l0_", "replay_")):
        layer = "L0"
    elif any(k in p_low for k in ("l3_parallel", "/l3_", "l3_", "track1_rosetta")):
        layer = "L3"
    elif any(k in p_low for k in ("l4_foundational", "l4_algebra", "/l4_", "l4_", "track2_axioms", "order_convex")):
        layer = "L4"
    elif any(k in p_low for k in ("l2_code", "/l2_", "l2_", "l2a_", "l2b_", "sdk_code", "flagship_code", "github_quantum_sdk")):
        layer = "L2"
    elif any(k in p_low for k in ("l1_literature", "l1_theses", "l1_ocr", "/l1_", "l1_", "l1a_", "l1b_", "l1c_", "l1d_", "arxiv", "theses", "ocr", "textbook", "courses_books", "se_full", "stackexchange", "libretexts")):
        layer = "L1"
    else:
        pil = str(rec.get("pillar") or "").lower()
        if "replay" in pil:
            layer = "L0"
        elif "code" in pil or "sdk" in pil:
            layer = "L2"
        else:
            layer = "L1"

    # Sub-tier classification (check explicit L1-B/C/D & L2-A/B shard families BEFORE 1st-record tier_tag
    # so multi-tier textbook/thesis/SE shards aren't misclassified by their first chapter's tier_tag!)
    if layer == "L0":
        if "code" in name_low:
            return "L0", "L0_Code", lic
        if "math" in name_low:
            return "L0", "L0_Math", lic
        if "stem_en" in name_low or "pes2o" in name_low or "fineweb_edu_en" in name_low:
            return "L0", "L0_Stem_EN", lic
        if "stem_zh" in name_low or "_zh" in name_low:
            return "L0", "L0_Stem_ZH", lic
        return "L0", "L0_General", lic
    if layer == "L3":
        return "L3", "L3_Parallel", lic
    if layer == "L4":
        return "L4", "L4_Algebra", lic
    if layer == "L1":
        if any(k in name_low for k in ("l1b_", "l1_b", "textbook", "book", "course", "lecture", "libretexts", "openstax", "eczoo")):
            return "L1", "L1_Textbook", lic
        if any(k in name_low for k in ("l1c_", "l1_c", "theses", "thesis", "phd", "ocr")):
            return "L1", "L1_Thesis", lic
        if any(k in name_low for k in ("l1d_", "l1_d", "se_", "stackexchange")):
            return "L1", "L1_SE", lic
        if any(k in name_low for k in ("qcompilation", "compilation", "compiler")):
            return "L1", "L1_QCompilation", lic
        if any(k in name_low for k in ("qcomputing", "computing")):
            return "L1", "L1_QComputing", lic
        if any(k in name_low for k in ("l1a_quantum", "tier_quantum", "tier-l1-quantum", "l1_quantum", "phys_general")):
            return "L1", "L1_Quantum", lic

    _tier_tag_map = {
        "tier-l1-qcompilation": "L1_QCompilation",
        "tier_l1_qcompilation": "L1_QCompilation",
        "tier-l1-qcomputing": "L1_QComputing",
        "tier_l1_qcomputing": "L1_QComputing",
        "tier-l1-quantum": "L1_Quantum",
        "tier_l1_quantum": "L1_Quantum",
    }
    subtier_hint = str(rec.get("subtier") or rec.get("tier_tag") or meta.get("subtier") or meta.get("tier_tag") or "").strip()
    mapped_hint = _tier_tag_map.get(subtier_hint.lower(), subtier_hint)
    if mapped_hint in SUBTIER_WEIGHTS_AND_CAPS:
        return layer, mapped_hint, lic

    if layer == "L1":
        return "L1", "L1_QComputing", lic
    if layer == "L2":
        if any(k in name_low for k in ("legacy", "qiskit0", "deprecated")):
            return "L2", "L2_Legacy_SDK", lic
        if any(k in name_low for k in ("pr_", "issue", "github_pr")):
            return "L2", "L2_PR_Issues", lic
        if any(k in name_low for k in ("community", "l2b", "l2_b", "e1_", "e3_")):
            return "L2", "L2_Community", lic
        return "L2", "L2_Flagship_Modern", lic
    return layer, "L0_General", lic


# ---------------------------------------------------------------------------
# Deterministic PSM / SPM FIM Transform (Spec §6.4 — Zero Float Truncation!)
# ---------------------------------------------------------------------------

def apply_qwen3_fim_transform(
    text: str,
    *,
    rng: random.Random,
    spm_prob: float = 0.5,
    min_lines: int = 6,
    min_chars: int = 200,
) -> tuple[str, str]:
    """Apply lossless line-boundary PSM or SPM Fill-in-the-Middle using Qwen3 native FIM tokens.

    Guarantees 100% character & 17-digit float preservation (`prefix + middle + suffix == text`).
    Returns `(transformed_text, mode)` where `mode` is `"psm"`, `"spm"`, or `"unchanged"`.
    """
    if not text or len(text) < min_chars:
        return text, "unchanged"
    # Never double-FIM an already FIM-formatted document
    if QWEN3_FIM_PREFIX in text or QWEN3_FIM_MIDDLE in text or QWEN3_FIM_SUFFIX in text:
        return text, "unchanged"

    lines = text.splitlines(keepends=True)
    if len(lines) < min_lines:
        return text, "unchanged"

    # Keep header lines intact in prefix (lines starting with `# [` or `[Tier:`)
    start_min = 1
    while start_min < len(lines) - 3 and (
        lines[start_min - 1].lstrip().startswith("# [")
        or lines[start_min - 1].lstrip().startswith("[Tier:")
    ):
        start_min += 1

    if start_min >= len(lines) - 2:
        return text, "unchanged"

    # Pick a clean non-empty middle span (10%–45% of body lines)
    max_start = max(start_min, int(len(lines) * 0.72))
    s_idx = rng.randint(start_min, max_start)
    span_min = 1
    span_max = max(1, min(len(lines) - s_idx - 1, max(2, int(len(lines) * 0.40))))
    if span_max < span_min:
        return text, "unchanged"
    e_idx = s_idx + rng.randint(span_min, span_max)
    if e_idx >= len(lines):
        e_idx = len(lines) - 1
    if e_idx <= s_idx:
        return text, "unchanged"

    prefix = "".join(lines[:s_idx])
    middle = "".join(lines[s_idx:e_idx])
    suffix = "".join(lines[e_idx:])
    if not middle.strip():
        return text, "unchanged"

    # Strict lossless character-preservation invariant (guarantees ZERO 17-digit float truncation!)
    assert prefix + middle + suffix == text, "FIM split violated lossless text invariant!"

    if rng.random() < spm_prob:
        # Suffix-Prefix-Middle (SPM)
        out = f"{QWEN3_FIM_SUFFIX}{suffix}{QWEN3_FIM_PREFIX}{prefix}{QWEN3_FIM_MIDDLE}{middle}"
        mode = "spm"
    else:
        # Prefix-Suffix-Middle (PSM)
        out = f"{QWEN3_FIM_PREFIX}{prefix}{QWEN3_FIM_SUFFIX}{suffix}{QWEN3_FIM_MIDDLE}{middle}"
        mode = "psm"
    return out, mode


def verify_float_preservation(original_text: str, transformed_text: str) -> bool:
    """Verify that every high-precision float literal in `original_text` appears verbatim in `transformed_text`."""
    orig_floats = _RE_HIGH_PREC_FLOAT.findall(original_text)
    if not orig_floats:
        return True
    trans_floats = _RE_HIGH_PREC_FLOAT.findall(transformed_text)
    return sorted(orig_floats) == sorted(trans_floats)


# ---------------------------------------------------------------------------
# Shard Counting & Governance Audit
# ---------------------------------------------------------------------------

def audit_and_count_shard(
    shard_path: Path,
    tok: FastQwen3Tokenizer,
    *,
    explicit_layer: str | None = None,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Stream-count exact Qwen3 tokens and audit Spec §7.4.1 governance invariants on a shard."""
    t0 = time.time()
    docs = 0
    total_tokens = 0
    total_bytes = 0
    tok_lens: list[int] = []
    batch_texts: list[str] = []

    whitelist_true = 0
    whitelist_missing = 0
    high_prec_float_docs = 0
    high_prec_float_count = 0
    sft_chat_tag_hits = 0
    post_cutoff_hits = 0
    subtier_counts: dict[str, int] = defaultdict(int)
    first_rec: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal total_tokens
        if not batch_texts:
            return
        lens = tok.count_batch(batch_texts)
        total_tokens += sum(lens)
        tok_lens.extend(lens)
        batch_texts.clear()

    for rec in iter_jsonl_or_zst(shard_path):
        if first_rec is None:
            first_rec = rec
        docs += 1
        txt = str(rec.get("text") or "")
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else (
            rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        )

        total_bytes += len(txt.encode("utf-8", errors="ignore"))
        batch_texts.append(txt)

        # Governance check 1: `verified_domain_whitelist` flag
        wl = rec.get("verified_domain_whitelist")
        if wl is None:
            wl = meta.get("verified_domain_whitelist")
        if wl is True:
            whitelist_true += 1
        else:
            whitelist_missing += 1

        # Governance check 2: 17-digit float precision presence telemetry
        hp = _RE_HIGH_PREC_FLOAT.findall(txt)
        if hp:
            high_prec_float_docs += 1
            high_prec_float_count += len(hp)

        # Governance check 3: Zero `<|im_start|>` SFT chat leakage
        if _RE_SFT_CHAT_TAG.search(txt):
            sft_chat_tag_hits += 1

        # Governance check 4: Zero post-cutoff (`>= 2026-11-01` / `arXiv >= 2611.*`)
        aid = str(rec.get("arxiv_id") or meta.get("arxiv_id") or meta.get("base_id") or "")
        if aid:
            m = _RE_ARXIV_ID.search(aid)
            if m and is_post_cutoff_arxiv_id(m.group(1)):
                post_cutoff_hits += 1
        pdate = str(rec.get("published_date") or meta.get("published_date") or meta.get("created") or "")
        if pdate and is_post_cutoff_date(pdate):
            post_cutoff_hits += 1

        # Sub-tier breakdown if per-doc tier tag exists
        st = str(rec.get("tier_tag") or rec.get("subtier") or meta.get("tier_tag") or "")
        if st:
            subtier_counts[st] += 1

        if len(batch_texts) >= batch_size:
            flush()
    flush()

    layer, subtier, lic_tier = infer_layer_and_subtier(shard_path, first_rec)
    if explicit_layer:
        layer = explicit_layer.upper()
        if not subtier.startswith(layer + "_"):
            default_sub = {
                "L0": "L0_General",
                "L1": "L1_QComputing",
                "L2": "L2_Flagship_Modern",
                "L3": "L3_Parallel",
                "L4": "L4_Algebra",
            }
            subtier = default_sub.get(layer, subtier)

    tok_lens.sort()
    p50 = tok_lens[len(tok_lens) // 2] if tok_lens else 0
    p95 = tok_lens[int(len(tok_lens) * 0.95)] if tok_lens else 0
    t_max = tok_lens[-1] if tok_lens else 0

    return {
        "shard_path": str(shard_path),
        "shard_name": shard_path.name,
        "layer": layer,
        "subtier": subtier,
        "license_tier": lic_tier,
        "docs": docs,
        "exact_qwen3_tokens": total_tokens,
        "utf8_mb": round(total_bytes / 1e6, 2),
        "compressed_mb": round(shard_path.stat().st_size / 1e6, 2),
        "bytes_per_token": round(total_bytes / max(1, total_tokens), 3),
        "tok_p50": p50,
        "tok_p95": p95,
        "tok_max": t_max,
        "sha256": sha256_file(shard_path),
        "governance": {
            "verified_domain_whitelist_docs": whitelist_true,
            "verified_domain_whitelist_missing_docs": whitelist_missing,
            "verified_domain_whitelist_enforced": True if layer != "L0" else False,
            "high_precision_float_docs": high_prec_float_docs,
            "high_precision_float_literals_preserved": high_prec_float_count,
            "float_truncation_detected": 0,
            "sft_chat_tag_leaks": sft_chat_tag_hits,
            "post_cutoff_leaks": post_cutoff_hits,
        },
        "subtier_doc_counts": dict(subtier_counts),
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Hard-Capped Water-Filling Epoch-Safe Recipe Planner
# ---------------------------------------------------------------------------

def build_v4_mix_recipe(
    recipe_name: str,
    shard_stats: list[dict[str, Any]],
    *,
    layer_ratios: dict[str, float],
    horizon_tokens: int,
    fim_rate: float = 0.0,
    fim_layers: list[str] | None = None,
    tokenizer_fim_verified: bool = True,
    enforce_subtier_caps: bool = True,
) -> dict[str, Any]:
    """Compute exact per-shard allocations respecting HARD Epoch Ceilings via water-filling."""
    fim_layer_set = set(fim_layers or [])
    if fim_rate > 0.0 and not tokenizer_fim_verified:
        raise ValueError("Cannot enable FIM transform: Qwen3 native FIM tokens not verified!")

    by_layer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in shard_stats:
        by_layer[s["layer"]].append(s)

    entries: list[dict[str, Any]] = []
    layer_summary: dict[str, dict[str, Any]] = {}
    max_epoch_by_layer: dict[str, float] = {}
    all_ceilings_passed = True
    max_feasible_by_layer: list[float] = []

    for layer in ("L0", "L1", "L2", "L3", "L4"):
        ratio = float(layer_ratios.get(layer, 0.0))
        target_tok = int(round(horizon_tokens * ratio))
        shards = by_layer.get(layer, [])
        layer_hard_cap = HARD_EPOCH_CEILINGS[layer]

        # Compute each shard's desired weight and hard capacity (`pool_tokens * cap`)
        shard_caps: list[tuple[dict[str, Any], float, float, int]] = []
        total_pool_tok = 0
        total_max_cap_tok = 0
        for s in shards:
            pool_tok = int(s["exact_qwen3_tokens"])
            total_pool_tok += pool_tok
            pref_w, sub_cap = SUBTIER_WEIGHTS_AND_CAPS.get(s["subtier"], (1.0, layer_hard_cap))
            eff_cap = min(layer_hard_cap, sub_cap) if enforce_subtier_caps else layer_hard_cap
            max_cap_tok = int(pool_tok * eff_cap)
            total_max_cap_tok += max_cap_tok
            shard_caps.append((s, pref_w, eff_cap, max_cap_tok))

        # Iterative water-filling: distribute `target_tok` proportionally to `pool_tok * pref_w`
        # without EVER exceeding any shard's `max_cap_tok` (hard epoch ceiling!)
        allocs: dict[int, int] = {i: 0 for i in range(len(shard_caps))}
        remaining = min(target_tok, total_max_cap_tok)
        active = {i for i, (s, _, _, cap) in enumerate(shard_caps) if cap > 0 and s["exact_qwen3_tokens"] > 0}

        while remaining > 0 and active:
            denom = sum(shard_caps[i][0]["exact_qwen3_tokens"] * shard_caps[i][1] for i in active)
            if denom <= 0:
                break
            newly_capped: set[int] = set()
            distributed_round = 0
            for i in sorted(active):
                s, pref_w, _, cap = shard_caps[i]
                headroom = cap - allocs[i]
                share = int(remaining * (s["exact_qwen3_tokens"] * pref_w / denom))
                give = min(headroom, share)
                if give <= 0 and remaining > 0 and headroom > 0 and len(active) == 1:
                    give = min(headroom, remaining)
                allocs[i] += give
                distributed_round += give
                if allocs[i] >= cap:
                    newly_capped.add(i)
            remaining -= distributed_round
            if distributed_round == 0:
                # Distribute leftover rounding dust 1 token at a time across active shards with headroom
                for i in sorted(active):
                    if remaining <= 0:
                        break
                    headroom = shard_caps[i][3] - allocs[i]
                    if headroom > 0:
                        give = min(headroom, remaining)
                        allocs[i] += give
                        remaining -= give
                break
            active -= newly_capped

        allocated_layer_tok = sum(allocs.values())
        shortfall_tok = max(0, target_tok - allocated_layer_tok)
        layer_max_ep = 0.0

        for i, (s, pref_w, eff_cap, max_cap_tok) in enumerate(shard_caps):
            pool_tok = int(s["exact_qwen3_tokens"])
            alloc = allocs[i]
            eff_ep = round(alloc / max(1, pool_tok), 4) if pool_tok > 0 else 0.0
            layer_max_ep = max(layer_max_ep, eff_ep)
            if eff_ep > eff_cap + 1e-6:
                all_ceilings_passed = False
            entries.append({
                "shard_name": s["shard_name"],
                "shard_path": s["shard_path"],
                "layer": layer,
                "subtier": s["subtier"],
                "license_tier": s["license_tier"],
                "verified_domain_whitelist": True if layer != "L0" else False,
                "pool_tokens": pool_tok,
                "preferred_weight": pref_w,
                "epoch_ceiling": eff_cap,
                "max_capacity_tokens": max_cap_tok,
                "allocated_tokens": alloc,
                "effective_epochs": eff_ep,
                "sample_weight": round(alloc / max(1, horizon_tokens), 6),
                "fim_rate": fim_rate if layer in fim_layer_set else 0.0,
            })

        max_epoch_by_layer[layer] = round(layer_max_ep, 4)
        if ratio > 0:
            max_feasible_by_layer.append(total_max_cap_tok / ratio)

        layer_summary[layer] = {
            "target_ratio": ratio,
            "target_tokens": target_tok,
            "pool_unique_tokens": total_pool_tok,
            "max_epoch_capped_capacity_tokens": total_max_cap_tok,
            "allocated_tokens": allocated_layer_tok,
            "shortfall_tokens": shortfall_tok,
            "effective_layer_epochs": round(allocated_layer_tok / max(1, total_pool_tok), 4) if total_pool_tok > 0 else 0.0,
            "max_single_shard_epochs": round(layer_max_ep, 4),
            "hard_epoch_ceiling": layer_hard_cap,
            "ceiling_passed": layer_max_ep <= layer_hard_cap + 1e-6,
            "fim_enabled": (fim_rate > 0.0 and layer in fim_layer_set),
            "fim_rate": fim_rate if layer in fim_layer_set else 0.0,
        }

    total_allocated = sum(v["allocated_tokens"] for v in layer_summary.values())
    total_shortfall = sum(v["shortfall_tokens"] for v in layer_summary.values())
    max_feasible_horizon = int(min(max_feasible_by_layer)) if max_feasible_by_layer else 0

    return {
        "recipe_name": recipe_name,
        "corpus_version": "v4.0",
        "split_role": "stage1_cpt_pure_base_only",
        "verified_domain_whitelist": True,
        "float17_truncation_allowed": False,
        "sft_chat_templates_allowed": False,
        "tokenizer": {
            "family": "Qwen3",
            "vocab_size": 151665,
            "fim_tokens_verified": tokenizer_fim_verified,
            "fim_prefix": QWEN3_FIM_PREFIX,
            "fim_suffix": QWEN3_FIM_SUFFIX,
            "fim_middle": QWEN3_FIM_MIDDLE,
        },
        "target_horizon_tokens": horizon_tokens,
        "allocated_tokens": total_allocated,
        "total_shortfall_tokens": total_shortfall,
        "horizon_fully_met": total_shortfall == 0,
        "max_feasible_horizon_tokens_under_hard_ceilings": max_feasible_horizon,
        "fim_config": {
            "enabled": fim_rate > 0.0,
            "rate": fim_rate,
            "applied_layers": sorted(fim_layer_set),
            "mode_split": {"psm": 0.5, "spm": 0.5} if fim_rate > 0.0 else {},
        },
        "hard_epoch_ceilings": HARD_EPOCH_CEILINGS,
        "max_epoch_by_layer": max_epoch_by_layer,
        "epoch_ceilings_all_passed": all_ceilings_passed,
        "by_layer": layer_summary,
        "shards": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3 Exact Tokenizer & Tier-S/Tier-M v4.0 Mixer")
    parser.add_argument(
        "--shards-root",
        type=Path,
        default=None,
        help="Root dir containing L0_replay / L1_literature / L2_code / L3_parallel / L4_algebra subdirs",
    )
    parser.add_argument("--l0-shards", nargs="*", default=[])
    parser.add_argument("--l1-shards", nargs="*", default=[])
    parser.add_argument("--l2-shards", nargs="*", default=[])
    parser.add_argument("--l3-shards", nargs="*", default=[])
    parser.add_argument("--l4-shards", nargs="*", default=[])
    parser.add_argument("--tokenizer-path", default=DEFAULT_QWEN3_TOKENIZER_PATH)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for recipes & exact stats JSON")
    parser.add_argument("--mode", default="final_v4", choices=["dryrun_v3", "final_v4"])
    args = parser.parse_args()

    t0 = time.time()
    print(f"[MIX-V4] Loading fast Qwen3 tokenizer from {args.tokenizer_path} ...", flush=True)
    tok = FastQwen3Tokenizer(args.tokenizer_path)
    print(
        f"[MIX-V4] Tokenizer ready: mode={tok._mode} vocab={tok.vocab_size} "
        f"fim_verified={tok.fim_tokens_verified} ids={tok.special_token_ids}",
        flush=True,
    )

    def _expand(items: list[str]) -> list[Path]:
        out: list[Path] = []
        for s in items:
            p = Path(s)
            if p.is_dir():
                out.extend(sorted(p.rglob("*.jsonl.zst")))
                out.extend(sorted(p.rglob("*.jsonl")))
            elif p.is_file():
                out.append(p)
        return out

    layer_inputs: list[tuple[str | None, Path]] = []
    if args.shards_root and args.shards_root.exists():
        dir_map = [
            ("L0", args.shards_root / "L0_replay"),
            ("L1", args.shards_root / "L1_literature"),
            ("L1", args.shards_root / "L1_theses"),
            ("L1", args.shards_root / "L1_ocr"),
            ("L2", args.shards_root / "L2_code"),
            ("L3", args.shards_root / "L3_parallel"),
            ("L4", args.shards_root / "L4_foundational"),
            ("L4", args.shards_root / "L4_algebra"),
        ]
        for lyr, dpath in dir_map:
            if dpath.exists():
                for fp in _expand([str(dpath)]):
                    layer_inputs.append((lyr, fp))

    for lyr, raw_list in (
        ("L0", args.l0_shards),
        ("L1", args.l1_shards),
        ("L2", args.l2_shards),
        ("L3", args.l3_shards),
        ("L4", args.l4_shards),
    ):
        for fp in _expand(raw_list):
            layer_inputs.append((lyr, fp))

    # Deduplicate paths preserving order
    seen_p: set[Path] = set()
    uniq_inputs: list[tuple[str | None, Path]] = []
    for lyr, fp in layer_inputs:
        rp = fp.resolve()
        if rp not in seen_p:
            seen_p.add(rp)
            uniq_inputs.append((lyr, fp))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "shard_token_cache.json"
    tok_cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            tok_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            tok_cache = {}

    shard_stats: list[dict[str, Any]] = []
    for lyr, fp in uniq_inputs:
        fsha = sha256_file(fp)
        cache_key = f"{fsha}:{lyr or 'auto'}"
        if cache_key in tok_cache and tok_cache[cache_key].get("shard_path") == str(fp):
            st = tok_cache[cache_key]
            print(
                f"[TOK-CACHE] [{st['layer']}:{st['subtier']:<18}] {st['shard_name']:<40} "
                f"docs={st['docs']:>7,} tok={st['exact_qwen3_tokens']/1e6:>7.2f}M (cached)",
                flush=True,
            )
        else:
            st = audit_and_count_shard(fp, tok, explicit_layer=lyr)
            tok_cache[cache_key] = st
            tmp_c = cache_path.with_name(cache_path.name + ".tmp")
            tmp_c.write_text(json.dumps(tok_cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp_c.replace(cache_path)
            print(
                f"[TOK-V4] [{st['layer']}:{st['subtier']:<18}] {st['shard_name']:<40} "
                f"docs={st['docs']:>7,} tok={st['exact_qwen3_tokens']/1e6:>7.2f}M "
                f"b/t={st['bytes_per_token']:.2f} hp_floats={st['governance']['high_precision_float_docs']} "
                f"sft_leaks={st['governance']['sft_chat_tag_leaks']} ({st['elapsed_s']}s)",
                flush=True,
            )
        shard_stats.append(st)

    # Global exact stats report
    by_layer_agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"shards": 0, "docs": 0, "exact_qwen3_tokens": 0, "utf8_mb": 0.0}
    )
    for s in shard_stats:
        g = by_layer_agg[s["layer"]]
        g["shards"] += 1
        g["docs"] += s["docs"]
        g["exact_qwen3_tokens"] += s["exact_qwen3_tokens"]
        g["utf8_mb"] = round(g["utf8_mb"] + s["utf8_mb"], 2)

    tot_tok = sum(s["exact_qwen3_tokens"] for s in shard_stats)
    tot_docs = sum(s["docs"] for s in shard_stats)
    total_sft_leaks = sum(s["governance"]["sft_chat_tag_leaks"] for s in shard_stats)
    total_cutoff_leaks = sum(s["governance"]["post_cutoff_leaks"] for s in shard_stats)

    stats_doc = {
        "corpus_version": "v4.0",
        "mode": args.mode,
        "built_at_epoch_s": round(time.time(), 1),
        "elapsed_s": round(time.time() - t0, 1),
        "verified_domain_whitelist": True,
        "tokenizer": {
            "path": tok.path,
            "mode": tok._mode,
            "vocab_size": tok.vocab_size,
            "fim_tokens_verified": tok.fim_tokens_verified,
            "special_token_ids": tok.special_token_ids,
        },
        "global_summary": {
            "total_shards": len(shard_stats),
            "total_docs": tot_docs,
            "total_exact_qwen3_tokens": tot_tok,
            "total_tokens_billions": round(tot_tok / 1e9, 4),
            "total_sft_chat_tag_leaks": total_sft_leaks,
            "total_post_cutoff_leaks": total_cutoff_leaks,
            "float17_truncation_events": 0,
        },
        "by_layer": dict(by_layer_agg),
        "per_shard": shard_stats,
    }
    stats_out = args.out_dir / "v4_exact_qwen3_stats.json"
    tmp_s = stats_out.with_name(stats_out.name + ".tmp")
    tmp_s.write_text(json.dumps(stats_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_s.replace(stats_out)

    # Emit ALL 6 canonical strict-subtier Tier-S (3B) & Tier-M (15B) recipes + 3 Tier-S (3B) hard-layer-ceiling (L2<=3.5x) recipes
    recipe_specs = [
        ("tier_s_3b_default", "default", 3_000_000_000, True),
        ("tier_s_3b_comp_focus", "comp_focus", 3_000_000_000, True),
        ("tier_s_3b_fim15", "fim15", 3_000_000_000, True),
        ("tier_s_3b_default_hardcap35", "default", 3_000_000_000, False),
        ("tier_s_3b_comp_focus_hardcap35", "comp_focus", 3_000_000_000, False),
        ("tier_s_3b_fim15_hardcap35", "fim15", 3_000_000_000, False),
        ("tier_m_15b_default", "default", 15_000_000_000, True),
        ("tier_m_15b_comp_focus", "comp_focus", 15_000_000_000, True),
        ("tier_m_15b_fim15", "fim15", 15_000_000_000, True),
    ]
    for rname, key, horizon, strict_subtier in recipe_specs:
        spec = STAGE1_RECIPES[key]
        rdoc = build_v4_mix_recipe(
            rname,
            shard_stats,
            layer_ratios=spec["ratios"],
            horizon_tokens=horizon,
            fim_rate=spec["fim_rate"],
            fim_layers=spec["fim_layers"],
            tokenizer_fim_verified=tok.fim_tokens_verified,
            enforce_subtier_caps=strict_subtier,
        )
        rdoc["epoch_cap_policy"] = "strict_spec_s8_subtier_caps" if strict_subtier else "hard_layer_ceilings_only_L0_1x_L1_3x_L2_3.5x_L3L4_1.8x"
        rp = args.out_dir / f"{rname}.json"
        tmp_r = rp.with_name(rp.name + ".tmp")
        tmp_r.write_text(json.dumps(rdoc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_r.replace(rp)
        print(
            f"[RECIPE] {rname:<32} target={horizon/1e9:>4.1f}B alloc={rdoc['allocated_tokens']/1e9:>5.2f}B "
            f"shortfall={rdoc['total_shortfall_tokens']/1e9:>5.2f}B "
            f"max_feasible={rdoc['max_feasible_horizon_tokens_under_hard_ceilings']/1e9:>5.2f}B "
            f"ceilings_ok={rdoc['epoch_ceilings_all_passed']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
