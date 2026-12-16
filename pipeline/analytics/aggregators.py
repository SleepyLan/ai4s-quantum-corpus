"""Exact streaming statistical aggregators, cross-tabs, concentration, funnel, and alignment analytics.

Memory footprint stays bounded (<150 MiB even at 200K+ records) by retaining only
compact ``array('q')`` / ``array('d')`` numeric vectors and scalar counters rather
than raw texts or full record dictionaries.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .extractors import QasmFeatures, RecordFeatures
from .schema import (
    ALIGNMENT_DIMENSIONS,
    ANALYTICS_SCHEMA_VERSION,
    CONTEXT_WINDOW_LABELS,
    CONTEXT_WINDOW_TARGETS,
    FUNCTIONAL_CATEGORY_LABELS,
    GATE_FAMILY_ORDER,
    LENGTH_BUCKET_LABELS,
    QUBIT_BUCKET_LABELS,
    SEMANTIC_SLICE_LABELS,
    SEMANTIC_SLICE_ORDER,
    TWO_QUBIT_GATE_NAMES,
    TWO_QUBIT_RATIO_BINS,
    classify_gate_family,
)

_RE_NUMERIC_MATRIX_SPAN = re.compile(r"^[\d\s.+\-,ijkpe]+$", re.IGNORECASE)


def _pct(num: float, denom: float, digits: int = 4) -> float:
    if denom <= 0:
        return 0.0
    return round(100.0 * float(num) / float(denom), digits)


def _ratio(num: float, denom: float, digits: int = 4) -> float:
    if denom <= 0:
        return 0.0
    return round(float(num) / float(denom), digits)


# ---------------------------------------------------------------------------
# Exact metric accumulator & pure mathematical functions
# ---------------------------------------------------------------------------


def _linear_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    k = (n - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo]) * (hi - k) + float(sorted_vals[hi]) * (k - lo)


class ExactMetricAccumulator:
    """Exact streaming accumulator yielding mean, std, min, max, and exact quantiles.

    Retains values in compact C-typed ``array('q')`` (int64) or ``array('d')`` (float64)
    so 155K observations use ~1.2 MiB with zero reservoir-sampling approximation error.
    """

    def __init__(self, *, as_int: bool = True) -> None:
        self.as_int = as_int
        self._values = array("q" if as_int else "d")
        self.count: int = 0
        self.total: float = 0.0
        self._mean: float = 0.0
        self._m2: float = 0.0

    def add(self, value: float) -> None:
        v_num = int(round(value)) if self.as_int else float(value)
        self._values.append(v_num)
        self.count += 1
        fv = float(v_num)
        self.total += fv
        delta = fv - self._mean
        self._mean += delta / self.count
        delta2 = fv - self._mean
        self._m2 += delta * delta2

    def values_list(self) -> List[float]:
        return list(self._values)

    def finalize(self) -> Dict[str, Any]:
        if self.count == 0:
            zero: Any = 0 if self.as_int else 0.0
            return {
                "count": 0,
                "sum": zero,
                "mean": 0.0,
                "std": 0.0,
                "min": zero,
                "p10": zero,
                "p25": zero,
                "p50": zero,
                "p75": zero,
                "p90": zero,
                "p95": zero,
                "p99": zero,
                "p99_9": zero,
                "max": zero,
            }

        sorted_vals = sorted(self._values)
        std_val = math.sqrt(max(0.0, self._m2 / self.count)) if self.count > 1 else 0.0

        def _fmt_q(v: float) -> Any:
            return int(round(v)) if self.as_int else round(v, 4)

        return {
            "count": self.count,
            "sum": int(round(self.total)) if self.as_int else round(self.total, 4),
            "mean": round(self._mean, 2 if self.as_int else 4),
            "std": round(std_val, 2 if self.as_int else 4),
            "min": _fmt_q(sorted_vals[0]),
            "p10": _fmt_q(_linear_percentile(sorted_vals, 10.0)),
            "p25": _fmt_q(_linear_percentile(sorted_vals, 25.0)),
            "p50": _fmt_q(_linear_percentile(sorted_vals, 50.0)),
            "p75": _fmt_q(_linear_percentile(sorted_vals, 75.0)),
            "p90": _fmt_q(_linear_percentile(sorted_vals, 90.0)),
            "p95": _fmt_q(_linear_percentile(sorted_vals, 95.0)),
            "p99": _fmt_q(_linear_percentile(sorted_vals, 99.0)),
            "p99_9": _fmt_q(_linear_percentile(sorted_vals, 99.9)),
            "max": _fmt_q(sorted_vals[-1]),
        }


def compute_gini(values: Sequence[float]) -> float:
    """Compute exact Gini coefficient in [0, 1] over non-negative values."""
    if not values:
        return 0.0
    s = sorted(max(0.0, float(v)) for v in values)
    n = len(s)
    total = sum(s)
    if n == 0 or total <= 0.0:
        return 0.0
    weighted_sum = sum((2 * i - n - 1) * x for i, x in enumerate(s, start=1))
    return round(max(0.0, min(1.0, weighted_sum / (n * total))), 6)


def compute_hhi_and_neff(values: Sequence[float]) -> Tuple[float, float]:
    """Compute Herfindahl-Hirschman Index (HHI) in [1/N, 1] and effective count N_eff = 1/HHI."""
    pos = [float(v) for v in values if float(v) > 0.0]
    total = sum(pos)
    if not pos or total <= 0.0:
        return 0.0, 0.0
    hhi = sum((v / total) ** 2 for v in pos)
    n_eff = (1.0 / hhi) if hhi > 0.0 else 0.0
    return round(hhi, 6), round(n_eff, 4)


def compute_lorenz_curve(values: Sequence[float], num_points: int = 20) -> List[Dict[str, float]]:
    """Compute an exact ``num_points + 1`` point Lorenz curve (default 21 points at 5% steps)."""
    if num_points < 1:
        num_points = 20
    s = sorted(max(0.0, float(v)) for v in values)
    n = len(s)
    total = sum(s)
    if n == 0 or total <= 0.0:
        return [
            {"pop_share": round(k / num_points, 4), "val_share": round(k / num_points, 4)}
            for k in range(num_points + 1)
        ]

    # Build prefix sums of length n + 1
    prefix: List[float] = [0.0] * (n + 1)
    running = 0.0
    for i, val in enumerate(s, start=1):
        running += val
        prefix[i] = running

    curve: List[Dict[str, float]] = []
    for step in range(num_points + 1):
        q = step / num_points
        pos = q * n
        lo = int(math.floor(pos))
        hi = min(n, int(math.ceil(pos)))
        if lo == hi:
            cum_val = prefix[lo]
        else:
            frac = pos - lo
            cum_val = prefix[lo] + frac * (prefix[hi] - prefix[lo])
        curve.append(
            {
                "pop_share": round(q, 4),
                "val_share": round(cum_val / total, 6),
            }
        )
    return curve


def compute_concentration_profile(
    values: Sequence[float],
    doc_counts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute Gini, HHI, N_eff, Top-K shares, and 21-point Lorenz curve."""
    clean_vals = [max(0.0, float(v)) for v in values]
    n = len(clean_vals)
    total = sum(clean_vals)
    gini = compute_gini(clean_vals)
    hhi, n_eff = compute_hhi_and_neff(clean_vals)
    lorenz = compute_lorenz_curve(clean_vals, num_points=20)

    if doc_counts is not None and len(doc_counts) == n:
        paired = sorted(zip(clean_vals, doc_counts), key=lambda kv: -kv[0])
        desc_vals = [p[0] for p in paired]
        total_docs = sum(int(d) for d in doc_counts)
        top3_docs = sum(int(p[1]) for p in paired[:3])
        top3_doc_share = _pct(top3_docs, total_docs, 4)
    else:
        desc_vals = sorted(clean_vals, reverse=True)
        top3_doc_share = _pct(min(3, n), n, 4)

    return {
        "n_items": n,
        "total_tokens": int(round(total)),
        "gini": gini,
        "hhi": hhi,
        "n_eff": n_eff,
        "top1_token_share_pct": _pct(sum(desc_vals[:1]), total, 4),
        "top3_token_share_pct": _pct(sum(desc_vals[:3]), total, 4),
        "top5_token_share_pct": _pct(sum(desc_vals[:5]), total, 4),
        "top10_token_share_pct": _pct(sum(desc_vals[:10]), total, 4),
        "top3_doc_share_pct": top3_doc_share,
        "lorenz_curve": lorenz,
    }


def compute_jsd_and_tvd(
    train_counts: Mapping[str, float],
    eval_counts: Mapping[str, float],
    *,
    weighting: str = "tokens",
) -> Dict[str, Any]:
    """Compute base-2 Jensen-Shannon Divergence (in [0, 1]) and Total Variation Distance (in [0, 1])."""
    t_total = sum(max(0.0, float(v)) for v in train_counts.values())
    e_total = sum(max(0.0, float(v)) for v in eval_counts.values())
    if t_total <= 0.0 or e_total <= 0.0:
        return {
            "comparable": False,
            "jsd": None,
            "tvd": None,
            "weighting": weighting,
            "train_total": int(round(t_total)),
            "eval_total": int(round(e_total)),
            "train_dist": {},
            "eval_dist": {},
            "top_gaps": [],
        }

    all_keys = sorted(set(train_counts.keys()) | set(eval_counts.keys()))
    p_map: Dict[str, float] = {}
    q_map: Dict[str, float] = {}
    jsd_acc = 0.0
    tvd_acc = 0.0
    gaps: List[Dict[str, Any]] = []

    for k in all_keys:
        p = max(0.0, float(train_counts.get(k, 0.0))) / t_total
        q = max(0.0, float(eval_counts.get(k, 0.0))) / e_total
        p_map[k] = round(p, 6)
        q_map[k] = round(q, 6)
        m = 0.5 * (p + q)
        if p > 0.0 and m > 0.0:
            jsd_acc += 0.5 * p * math.log2(p / m)
        if q > 0.0 and m > 0.0:
            jsd_acc += 0.5 * q * math.log2(q / m)
        tvd_acc += 0.5 * abs(p - q)
        ratio_ev_tr: Optional[float] = round(q / p, 4) if p > 0.0 else (None if q == 0.0 else 9999.0)
        gaps.append(
            {
                "key": k,
                "train_pct": round(100.0 * p, 4),
                "eval_pct": round(100.0 * q, 4),
                "diff_pct": round(100.0 * (q - p), 4),
                "ratio_eval_to_train": ratio_ev_tr,
            }
        )

    gaps.sort(key=lambda g: -abs(g["diff_pct"]))
    return {
        "comparable": True,
        "jsd": round(max(0.0, min(1.0, jsd_acc)), 6),
        "tvd": round(max(0.0, min(1.0, tvd_acc)), 6),
        "weighting": weighting,
        "train_total": int(round(t_total)),
        "eval_total": int(round(e_total)),
        "train_dist": p_map,
        "eval_dist": q_map,
        "top_gaps": gaps[:15],
    }


# ---------------------------------------------------------------------------
# Streaming Context-Window Retention Simulator (O(1) RAM per window x key)
# ---------------------------------------------------------------------------


class _WindowCounter:
    __slots__ = (
        "total_docs",
        "total_tokens",
        "overlong_docs",
        "overlong_tokens",
        "drop_docs",
        "drop_tokens",
        "trunc_tokens",
        "chunks_no_ov",
        "chunks_ov",
        "eff_tokens_ov",
    )

    def __init__(self) -> None:
        self.total_docs = 0
        self.total_tokens = 0
        self.overlong_docs = 0
        self.overlong_tokens = 0
        self.drop_docs = 0
        self.drop_tokens = 0
        self.trunc_tokens = 0
        self.chunks_no_ov = 0
        self.chunks_ov = 0
        self.eff_tokens_ov = 0

    def add(self, tokens: int, window: int, overlap: int) -> None:
        t = max(0, int(tokens))
        self.total_docs += 1
        self.total_tokens += t
        if t <= window:
            self.drop_docs += 1
            self.drop_tokens += t
            self.trunc_tokens += t
            self.chunks_no_ov += 1
            self.chunks_ov += 1
            self.eff_tokens_ov += t
        else:
            self.overlong_docs += 1
            self.overlong_tokens += t
            self.trunc_tokens += window
            stride = max(1, window - overlap)
            n_no_ov = (t + window - 1) // window
            n_ov = 1 + ((t - window) + stride - 1) // stride
            self.chunks_no_ov += n_no_ov
            self.chunks_ov += n_ov
            self.eff_tokens_ov += t + (n_ov - 1) * overlap


class ContextWindowSimulator:
    """Streaming simulator for drop / truncate / sliding-chunk retention at 4K/8K/32K/128K."""

    def __init__(self, targets: Sequence[int] = CONTEXT_WINDOW_TARGETS) -> None:
        self.targets = tuple(int(w) for w in targets)
        self.overlaps: Dict[int, int] = {w: min(256, max(1, w // 16)) for w in self.targets}
        self.overall: Dict[int, _WindowCounter] = {w: _WindowCounter() for w in self.targets}
        self.by_modality: Dict[int, Dict[str, _WindowCounter]] = {w: defaultdict(_WindowCounter) for w in self.targets}
        self.by_source: Dict[int, Dict[str, _WindowCounter]] = {w: defaultdict(_WindowCounter) for w in self.targets}

    def add(self, tokens: int, *, modality: str, source_id: str) -> None:
        for w in self.targets:
            ov = self.overlaps[w]
            self.overall[w].add(tokens, w, ov)
            self.by_modality[w][modality].add(tokens, w, ov)
            self.by_source[w][source_id].add(tokens, w, ov)

    def finalize(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for w in self.targets:
            c = self.overall[w]
            ov = self.overlaps[w]
            mod_out = {}
            for mod, mc in sorted(self.by_modality[w].items(), key=lambda kv: -kv[1].total_tokens):
                mod_out[mod] = {
                    "total_docs": mc.total_docs,
                    "total_tokens": mc.total_tokens,
                    "overlong_docs": mc.overlong_docs,
                    "overlong_tokens": mc.overlong_tokens,
                    "drop_token_retention_pct": _pct(mc.drop_tokens, mc.total_tokens, 4),
                    "truncate_token_retention_pct": _pct(mc.trunc_tokens, mc.total_tokens, 4),
                    "chunk_count_no_overlap": mc.chunks_no_ov,
                    "chunk_count_with_overlap": mc.chunks_ov,
                }
            src_out = {}
            for sid, sc in sorted(self.by_source[w].items(), key=lambda kv: -kv[1].total_tokens):
                src_out[sid] = {
                    "total_docs": sc.total_docs,
                    "total_tokens": sc.total_tokens,
                    "overlong_docs": sc.overlong_docs,
                    "overlong_tokens": sc.overlong_tokens,
                    "drop_token_retention_pct": _pct(sc.drop_tokens, sc.total_tokens, 4),
                    "truncate_token_retention_pct": _pct(sc.trunc_tokens, sc.total_tokens, 4),
                    "chunk_count_no_overlap": sc.chunks_no_ov,
                    "chunk_count_with_overlap": sc.chunks_ov,
                }
            out[str(w)] = {
                "window_tokens": w,
                "window_label": CONTEXT_WINDOW_LABELS.get(w, str(w)),
                "overlap_tokens": ov,
                "total_docs": c.total_docs,
                "total_tokens": c.total_tokens,
                "overlong_docs": c.overlong_docs,
                "overlong_doc_pct": _pct(c.overlong_docs, c.total_docs, 4),
                "overlong_tokens": c.overlong_tokens,
                "overlong_token_pct": _pct(c.overlong_tokens, c.total_tokens, 4),
                "drop_overlong": {
                    "retained_docs": c.drop_docs,
                    "doc_retention_pct": _pct(c.drop_docs, c.total_docs, 4),
                    "retained_tokens": c.drop_tokens,
                    "token_retention_pct": _pct(c.drop_tokens, c.total_tokens, 4),
                },
                "truncate": {
                    "retained_docs": c.total_docs,
                    "doc_retention_pct": 100.0 if c.total_docs > 0 else 0.0,
                    "retained_tokens": c.trunc_tokens,
                    "token_retention_pct": _pct(c.trunc_tokens, c.total_tokens, 4),
                    "truncated_tokens": c.total_tokens - c.trunc_tokens,
                },
                "sliding_chunk": {
                    "unique_token_retention_pct": 100.0 if c.total_tokens > 0 else 0.0,
                    "chunk_count_no_overlap": c.chunks_no_ov,
                    "chunk_count_with_overlap": c.chunks_ov,
                    "effective_tokens_with_overlap": c.eff_tokens_ov,
                    "chunk_expansion_ratio": _ratio(c.eff_tokens_ov, c.total_tokens, 4) if c.total_tokens > 0 else 0.0,
                },
                "by_modality": mod_out,
                "by_source": src_out,
            }
        return out


# ---------------------------------------------------------------------------
# Internal per-dimension & per-split aggregators
# ---------------------------------------------------------------------------


class _DimBucket:
    def __init__(self, *, label: Optional[str] = None) -> None:
        self.label = label
        self.record_count = 0
        self.char_count = 0
        self.utf8_bytes = 0
        self.file_bytes = 0
        self.est_tokens = 0
        self.est_acc = ExactMetricAccumulator(as_int=True)
        self.has_exact = False
        self.exact_tokens = 0
        self.exact_acc = ExactMetricAccumulator(as_int=True)

    def add(self, feat: RecordFeatures) -> None:
        self.record_count += 1
        self.char_count += feat.char_count
        self.utf8_bytes += feat.utf8_bytes
        self.est_tokens += feat.est_tokens
        self.est_acc.add(feat.est_tokens)
        if feat.exact_tokens is not None:
            self.has_exact = True
            self.exact_tokens += feat.exact_tokens
            self.exact_acc.add(feat.exact_tokens)

    def finalize(
        self,
        total_records: int,
        total_est_tokens: int,
        total_exact_tokens: Optional[int],
        *,
        allow_exact: bool = True,
    ) -> Dict[str, Any]:
        use_exact = allow_exact and self.has_exact
        out: Dict[str, Any] = {
            "record_count": self.record_count,
            "char_count": self.char_count,
            "utf8_bytes": self.utf8_bytes,
            "file_bytes": self.file_bytes,
            "est_tokens": self.est_tokens,
            "doc_share_pct": _pct(self.record_count, total_records, 4),
            "token_share_pct": _pct(self.est_tokens, total_est_tokens, 4),
            "est_token_stats": self.est_acc.finalize(),
            "exact_tokens": self.exact_tokens if use_exact else None,
            "exact_token_share_pct": (
                _pct(self.exact_tokens, total_exact_tokens, 4)
                if (use_exact and total_exact_tokens is not None and total_exact_tokens > 0)
                else None
            ),
            "exact_token_stats": self.exact_acc.finalize() if use_exact else None,
        }
        if self.label is not None:
            out["label"] = self.label
        return out


class _SourceAccumulator(_DimBucket):
    def __init__(self, feat: RecordFeatures) -> None:
        super().__init__()
        self.source_id = feat.source_id
        self.source_name = feat.source_name
        self.split_role = feat.split_role
        self.tier_bucket = feat.tier_bucket
        self.domain = feat.domain
        self.subdomain = feat.subdomain
        self.functional_category = feat.functional_category
        self.functional_category_label = feat.functional_category_label
        self.stage_tag = feat.stage_tag
        # Per-source modality / license / semantic slice breakdowns
        self.mod_docs: Counter[str] = Counter()
        self.mod_est: Counter[str] = Counter()
        self.mod_exact: Counter[str] = Counter()
        self.lic_docs: Counter[str] = Counter()
        self.lic_est: Counter[str] = Counter()
        self.lic_exact: Counter[str] = Counter()
        self.slice_docs: Counter[str] = Counter()
        self.slice_est: Counter[str] = Counter()
        self.len_docs: Counter[str] = Counter()
        self.len_est: Counter[str] = Counter()
        # CJK & language tracking
        self.cjk_chars = 0
        self.cjk_docs_gt5pct = 0
        self.declared_languages: Set[str] = set()
        # Hygiene tracking
        self.mojibake_records = 0
        self.secret_flagged_records = 0
        self.pii_email_records = 0
        self.whitespace_sum = 0.0
        self.alnum_sum = 0.0

    def add(self, feat: RecordFeatures) -> None:
        super().add(feat)
        self.mod_docs[feat.modality] += 1
        self.mod_est[feat.modality] += feat.est_tokens
        self.lic_docs[feat.license] += 1
        self.lic_est[feat.license] += feat.est_tokens
        if feat.exact_tokens is not None:
            self.mod_exact[feat.modality] += feat.exact_tokens
            self.lic_exact[feat.license] += feat.exact_tokens
        self.slice_docs[feat.semantic_slice] += 1
        self.slice_est[feat.semantic_slice] += feat.est_tokens
        self.len_docs[feat.length_bucket] += 1
        self.len_est[feat.length_bucket] += feat.est_tokens
        self.cjk_chars += feat.cjk_chars
        if feat.cjk_char_ratio > 0.05:
            self.cjk_docs_gt5pct += 1
        self.declared_languages.add(feat.raw_language)
        if feat.has_mojibake:
            self.mojibake_records += 1
        if feat.has_secret_match:
            self.secret_flagged_records += 1
        if feat.pii_email_count > 0:
            self.pii_email_records += 1
        self.whitespace_sum += feat.whitespace_ratio
        self.alnum_sum += feat.alnum_ratio

    def finalize_source(
        self,
        total_records: int,
        total_est_tokens: int,
        total_exact_tokens: Optional[int],
        *,
        allow_exact: bool = True,
    ) -> Dict[str, Any]:
        use_exact = allow_exact and self.has_exact
        base = super().finalize(total_records, total_est_tokens, total_exact_tokens, allow_exact=allow_exact)
        dom_mod = max(self.mod_est.items(), key=lambda kv: (kv[1], kv[0]))[0] if self.mod_est else "unknown"
        dom_lic = max(self.lic_est.items(), key=lambda kv: (kv[1], kv[0]))[0] if self.lic_est else "UNKNOWN"
        dom_slice = max(self.slice_est.items(), key=lambda kv: (kv[1], kv[0]))[0] if self.slice_est else "unknown"

        modalities = {
            m: {
                "record_count": self.mod_docs[m],
                "est_tokens": t,
                "token_share_pct": _pct(t, self.est_tokens, 4),
                "exact_tokens": self.mod_exact[m] if use_exact else None,
            }
            for m, t in sorted(self.mod_est.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        licenses = {
            lic: {
                "record_count": self.lic_docs[lic],
                "est_tokens": t,
                "token_share_pct": _pct(t, self.est_tokens, 4),
                "exact_tokens": self.lic_exact[lic] if use_exact else None,
            }
            for lic, t in sorted(self.lic_est.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        sem_slices = {
            sl: {
                "record_count": self.slice_docs[sl],
                "est_tokens": t,
                "token_share_pct": _pct(t, self.est_tokens, 4),
            }
            for sl, t in sorted(self.slice_est.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        len_buckets = {
            b: {
                "record_count": self.len_docs.get(b, 0),
                "est_tokens": self.len_est.get(b, 0),
            }
            for b in LENGTH_BUCKET_LABELS
        }

        return {
            "source_id": self.source_id,
            "source_name": self.source_name,
            "split_role": self.split_role,
            "tier_bucket": self.tier_bucket,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "functional_category": self.functional_category,
            "functional_category_label": self.functional_category_label,
            "stage_tag": self.stage_tag,
            "dominant_modality": dom_mod,
            "modalities": modalities,
            "dominant_license": dom_lic,
            "licenses": licenses,
            "dominant_semantic_slice": dom_slice,
            "semantic_slices": sem_slices,
            **base,
            "real_to_est_ratio": _ratio(self.exact_tokens, self.est_tokens, 4) if use_exact else None,
            "cjk_char_ratio": _ratio(self.cjk_chars, self.char_count, 6),
            "cjk_docs_gt5pct": self.cjk_docs_gt5pct,
            "length_buckets": len_buckets,
        }


class _QasmSplitAccumulator:
    """Deep QASM telemetry accumulator for one split (train or eval_isolated)."""

    def __init__(self) -> None:
        self.circuit_count = 0
        self.total_est_tokens = 0
        self.has_exact = False
        self.total_exact_tokens = 0
        self.version_docs: Counter[str] = Counter()
        self.version_tokens: Counter[str] = Counter()
        self.qubit_bucket_docs: Counter[str] = Counter()
        self.qubit_bucket_tokens: Counter[str] = Counter()
        self.qubit_acc = ExactMetricAccumulator(as_int=True)
        self.total_gates = 0
        self.two_qubit_gates = 0
        self.multi_qubit_gates = 0
        self.gate_count_acc = ExactMetricAccumulator(as_int=True)
        self.two_q_ratio_acc = ExactMetricAccumulator(as_int=False)
        self.two_q_ratio_hist: Counter[str] = Counter()
        self.tokens_per_gate_acc = ExactMetricAccumulator(as_int=False)
        self.gates_per_qubit_acc = ExactMetricAccumulator(as_int=False)
        self.idle_qubit_circuits = 0
        self.measurement_circuits = 0
        self.gate_family_counts: Counter[str] = Counter()
        self.gate_counts: Counter[str] = Counter()
        self.two_qubit_gate_counts: Counter[str] = Counter()
        self.alg_family_docs: Counter[str] = Counter()
        self.alg_family_tokens: Counter[str] = Counter()
        self.alg_family_sources: Dict[str, Set[str]] = defaultdict(set)

    def add(self, feat: RecordFeatures) -> None:
        q = feat.qasm
        if q is None:
            return
        self.circuit_count += 1
        self.total_est_tokens += feat.est_tokens
        if feat.exact_tokens is not None:
            self.has_exact = True
            self.total_exact_tokens += feat.exact_tokens

        self.version_docs[q.qasm_version] += 1
        self.version_tokens[q.qasm_version] += feat.est_tokens
        self.qubit_bucket_docs[q.qubit_bucket] += 1
        self.qubit_bucket_tokens[q.qubit_bucket] += feat.est_tokens
        self.qubit_acc.add(q.num_qubits)
        self.total_gates += q.total_gates
        self.two_qubit_gates += q.two_qubit_gates
        self.multi_qubit_gates += q.multi_qubit_gates
        self.gate_count_acc.add(q.total_gates)
        self.two_q_ratio_acc.add(q.two_qubit_gate_ratio)
        self.two_q_ratio_hist[q.two_qubit_ratio_bin] += 1
        if q.tokens_per_gate is not None:
            self.tokens_per_gate_acc.add(q.tokens_per_gate)
        if q.gates_per_qubit is not None:
            self.gates_per_qubit_acc.add(q.gates_per_qubit)
        if q.has_idle_qubits:
            self.idle_qubit_circuits += 1
        if q.has_measurements:
            self.measurement_circuits += 1
        for fam, cnt in q.gate_family_counts.items():
            self.gate_family_counts[fam] += cnt
        for gname, cnt in q.gate_counts.items():
            self.gate_counts[gname] += cnt
        for gname, cnt in q.two_qubit_gate_counts.items():
            self.two_qubit_gate_counts[gname] += cnt
        self.alg_family_docs[q.algorithm_family] += 1
        self.alg_family_tokens[q.algorithm_family] += feat.est_tokens
        self.alg_family_sources[q.algorithm_family].add(feat.source_id)

    def finalize(self, *, allow_exact: bool = True) -> Dict[str, Any]:
        use_exact = allow_exact and self.has_exact
        tot_fam_gates = sum(self.gate_family_counts.values())
        tot_2q_named = sum(self.two_qubit_gate_counts.values())
        q_versions = {
            ver: {
                "circuit_count": cnt,
                "share_pct": _pct(cnt, self.circuit_count, 4),
                "est_tokens": self.version_tokens[ver],
            }
            for ver, cnt in sorted(self.version_docs.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        q_buckets = {
            b: {
                "circuit_count": self.qubit_bucket_docs.get(b, 0),
                "share_pct": _pct(self.qubit_bucket_docs.get(b, 0), self.circuit_count, 4),
                "est_tokens": self.qubit_bucket_tokens.get(b, 0),
                "token_share_pct": _pct(self.qubit_bucket_tokens.get(b, 0), self.total_est_tokens, 4),
            }
            for b in QUBIT_BUCKET_LABELS
        }
        if self.qubit_bucket_docs.get("0_or_unknown", 0) > 0:
            q_buckets["0_or_unknown"] = {
                "circuit_count": self.qubit_bucket_docs["0_or_unknown"],
                "share_pct": _pct(self.qubit_bucket_docs["0_or_unknown"], self.circuit_count, 4),
                "est_tokens": self.qubit_bucket_tokens["0_or_unknown"],
                "token_share_pct": _pct(self.qubit_bucket_tokens["0_or_unknown"], self.total_est_tokens, 4),
            }

        gate_fams = {
            fam: {
                "gate_count": self.gate_family_counts.get(fam, 0),
                "share_pct": _pct(self.gate_family_counts.get(fam, 0), tot_fam_gates, 4),
            }
            for fam in GATE_FAMILY_ORDER
        }
        two_q_breakdown = {
            g: {
                "count": cnt,
                "share_of_2q_pct": _pct(cnt, tot_2q_named, 4),
            }
            for g, cnt in self.two_qubit_gate_counts.most_common(30)
        }
        alg_fams = {
            fam: {
                "circuit_count": cnt,
                "share_pct": _pct(cnt, self.circuit_count, 4),
                "est_tokens": self.alg_family_tokens[fam],
            }
            for fam, cnt in sorted(self.alg_family_docs.items(), key=lambda kv: (-kv[1], kv[0]))
        }
        ratio_hist = {label: self.two_q_ratio_hist.get(label, 0) for label, _, _ in TWO_QUBIT_RATIO_BINS}

        return {
            "circuit_count": self.circuit_count,
            "total_est_tokens": self.total_est_tokens,
            "total_exact_tokens": self.total_exact_tokens if use_exact else None,
            "qasm_versions": q_versions,
            "qubit_buckets": q_buckets,
            "qubit_stats": self.qubit_acc.finalize(),
            "total_gates": self.total_gates,
            "two_qubit_gates": self.two_qubit_gates,
            "multi_qubit_gates": self.multi_qubit_gates,
            "gate_count_stats": self.gate_count_acc.finalize(),
            "two_qubit_ratio_stats": self.two_q_ratio_acc.finalize(),
            "two_qubit_ratio_hist": ratio_hist,
            "tokens_per_gate_stats": self.tokens_per_gate_acc.finalize(),
            "gates_per_qubit_stats": self.gates_per_qubit_acc.finalize(),
            "idle_qubit_circuits": self.idle_qubit_circuits,
            "idle_qubit_rate_pct": _pct(self.idle_qubit_circuits, self.circuit_count, 4),
            "measurement_circuits": self.measurement_circuits,
            "measurement_rate_pct": _pct(self.measurement_circuits, self.circuit_count, 4),
            "gate_families": gate_fams,
            "top_gates": dict(self.gate_counts.most_common(40)),
            "two_qubit_gate_breakdown": two_q_breakdown,
            "algorithm_families": alg_fams,
        }


class _SplitAnalyzer:
    """Complete per-split (train or eval_isolated) streaming aggregator."""

    def __init__(self, split_name: str) -> None:
        self.split_name = split_name
        self.overall = _DimBucket()
        self.by_source: Dict[str, _SourceAccumulator] = {}
        self.by_tier_bucket: Dict[str, _DimBucket] = {}
        self.by_stage_tag: Dict[str, _DimBucket] = {}
        self.by_modality: Dict[str, _DimBucket] = {}
        self.by_license: Dict[str, _DimBucket] = {}
        self.by_domain: Dict[str, _DimBucket] = {}
        self.by_subdomain: Dict[str, _DimBucket] = {}
        self.by_language: Dict[str, _DimBucket] = {}
        self.by_functional_category: Dict[str, _DimBucket] = {}
        self.by_semantic_slice: Dict[str, _DimBucket] = {}
        self.file_bytes_by_source: Dict[str, int] = defaultdict(int)
        self.file_bytes_by_tier: Dict[str, int] = defaultdict(int)

        # Length buckets (est and optional exact) with nested modality breakdown
        self.len_docs: Counter[str] = Counter()
        self.len_est: Counter[str] = Counter()
        self.len_mod_docs: Dict[str, Counter[str]] = {b: Counter() for b in LENGTH_BUCKET_LABELS}
        self.len_mod_est: Dict[str, Counter[str]] = {b: Counter() for b in LENGTH_BUCKET_LABELS}
        self.len_mod_exact: Dict[str, Counter[str]] = {b: Counter() for b in LENGTH_BUCKET_LABELS}

        self.has_exact = False
        self.exact_len_docs: Counter[str] = Counter()
        self.exact_len_tokens: Counter[str] = Counter()
        self.exact_len_mod_docs: Dict[str, Counter[str]] = {b: Counter() for b in LENGTH_BUCKET_LABELS}
        self.exact_len_mod_tokens: Dict[str, Counter[str]] = {b: Counter() for b in LENGTH_BUCKET_LABELS}

        # Context window simulators
        self.sim_est = ContextWindowSimulator()
        self.sim_exact = ContextWindowSimulator()

        # QASM deep dive
        self.qasm = _QasmSplitAccumulator()
        self.qasm_by_source: Dict[str, _QasmSplitAccumulator] = {}
        # Tier-1 subset QASM/alignment counters (populated for train)
        self.tier1_modality_tokens: Counter[str] = Counter()
        self.tier1_length_tokens: Counter[str] = Counter()
        self.tier1_domain_tokens: Counter[str] = Counter()
        self.tier1_qasm_versions: Counter[str] = Counter()
        self.tier1_qubit_buckets: Counter[str] = Counter()
        self.tier1_gate_families: Counter[str] = Counter()
        self.tier1_alg_families: Counter[str] = Counter()

        # Language & text quality
        self.by_natural_lang_docs: Counter[str] = Counter()
        self.by_natural_lang_tokens: Counter[str] = Counter()
        self.by_prog_lang_docs: Counter[str] = Counter()
        self.by_prog_lang_tokens: Counter[str] = Counter()
        self.declared_zh_docs = 0
        self.declared_zh_tokens = 0
        self.total_cjk_chars = 0
        self.docs_with_any_cjk = 0
        self.docs_with_cjk_gt5pct = 0
        self.tokens_cjk_gt5pct = 0
        self.latex_density_sum = 0.0
        self.latex_density_count = 0
        self.comment_density_sum = 0.0
        self.comment_density_count = 0

        # Code & notebook profile
        self.code_prod_docs = 0
        self.code_prod_tokens = 0
        self.code_test_docs = 0
        self.code_test_tokens = 0
        self.code_ext_docs: Counter[str] = Counter()
        self.code_ext_tokens: Counter[str] = Counter()
        self.code_src_prod_docs: Counter[str] = Counter()
        self.code_src_prod_tokens: Counter[str] = Counter()
        self.code_src_test_docs: Counter[str] = Counter()
        self.code_src_test_tokens: Counter[str] = Counter()

        self.nb_records = 0
        self.nb_tokens = 0
        self.nb_code_cells = 0
        self.nb_markdown_cells = 0
        self.nb_stripped_binaries = 0
        self.nb_with_stripped = 0
        self.nb_by_source: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"record_count": 0, "code_cells": 0, "markdown_cells": 0, "stripped_binary_outputs": 0}
        )

        # Hygiene
        self.mojibake_records = 0
        self.secret_flagged_records = 0
        self.pii_email_records = 0
        self.total_pii_emails = 0
        self.whitespace_acc = ExactMetricAccumulator(as_int=False)
        self.alnum_acc = ExactMetricAccumulator(as_int=False)
        self.line_count_acc = ExactMetricAccumulator(as_int=True)

        # Cross-tab accumulators: key tuple -> [docs, est_tokens, exact_tokens]
        self.ct_tier_stage_mod: Dict[Tuple[str, str, str], List[int]] = defaultdict(lambda: [0, 0, 0])
        self.ct_fc_mod: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0, 0])
        self.ct_slice_tier: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0, 0])
        self.ct_slice_mod: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0, 0])
        self.ct_stage_slice: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0, 0])
        self.ct_nl_pl: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0, 0])

    def add_file_bytes(self, source_id: str, tier_bucket: str, byte_size: int) -> None:
        self.file_bytes_by_source[source_id] += byte_size
        self.file_bytes_by_tier[tier_bucket] += byte_size

    def _add_dim(self, dim_map: Dict[str, _DimBucket], key: str, feat: RecordFeatures, *, label: Optional[str] = None) -> None:
        b = dim_map.get(key)
        if b is None:
            b = _DimBucket(label=label)
            dim_map[key] = b
        b.add(feat)

    def add(self, feat: RecordFeatures) -> None:
        self.overall.add(feat)
        src = self.by_source.get(feat.source_id)
        if src is None:
            src = _SourceAccumulator(feat)
            self.by_source[feat.source_id] = src
        src.add(feat)

        self._add_dim(self.by_tier_bucket, feat.tier_bucket, feat)
        self._add_dim(self.by_stage_tag, feat.stage_tag, feat)
        self._add_dim(self.by_modality, feat.modality, feat)
        self._add_dim(self.by_license, feat.license, feat)
        self._add_dim(self.by_domain, feat.domain, feat)
        self._add_dim(self.by_subdomain, feat.subdomain, feat)
        self._add_dim(self.by_language, feat.raw_language, feat)
        self._add_dim(
            self.by_functional_category,
            feat.functional_category,
            feat,
            label=feat.functional_category_label,
        )
        self._add_dim(
            self.by_semantic_slice,
            feat.semantic_slice,
            feat,
            label=SEMANTIC_SLICE_LABELS.get(feat.semantic_slice, feat.semantic_slice),
        )

        # Length buckets
        lb = feat.length_bucket
        self.len_docs[lb] += 1
        self.len_est[lb] += feat.est_tokens
        self.len_mod_docs[lb][feat.modality] += 1
        self.len_mod_est[lb][feat.modality] += feat.est_tokens
        self.sim_est.add(feat.est_tokens, modality=feat.modality, source_id=feat.source_id)

        ex = feat.exact_tokens
        if ex is not None:
            self.has_exact = True
            self.len_mod_exact[lb][feat.modality] += ex
            ex_b = feat.exact_length_bucket or lb
            self.exact_len_docs[ex_b] += 1
            self.exact_len_tokens[ex_b] += ex
            self.exact_len_mod_docs[ex_b][feat.modality] += 1
            self.exact_len_mod_tokens[ex_b][feat.modality] += ex
            self.sim_exact.add(ex, modality=feat.modality, source_id=feat.source_id)

        # Cross-tabs
        ex_val = ex or 0
        for ct, key in (
            (self.ct_tier_stage_mod, (feat.tier_bucket, feat.stage_tag, feat.modality)),
            (self.ct_fc_mod, (feat.functional_category, feat.modality)),
            (self.ct_slice_tier, (feat.semantic_slice, feat.tier_bucket)),
            (self.ct_slice_mod, (feat.semantic_slice, feat.modality)),
            (self.ct_stage_slice, (feat.stage_tag, feat.semantic_slice)),
            (self.ct_nl_pl, (feat.natural_lang, feat.prog_lang)),
        ):
            slot = ct[key]
            slot[0] += 1
            slot[1] += feat.est_tokens
            slot[2] += ex_val

        # Tier-1 alignment counters (only apply license fallback on unsplit 'train' workspaces)
        is_tier1 = feat.tier_bucket == "train_tier1_permissive" or (
            feat.tier_bucket == "train" and feat.license_tier == "tier1_permissive"
        )
        if is_tier1:
            self.tier1_modality_tokens[feat.modality] += feat.est_tokens
            self.tier1_length_tokens[feat.length_bucket] += feat.est_tokens
            self.tier1_domain_tokens[feat.domain] += feat.est_tokens

        # QASM deep dive
        if feat.qasm is not None:
            self.qasm.add(feat)
            qsrc = self.qasm_by_source.get(feat.source_id)
            if qsrc is None:
                qsrc = _QasmSplitAccumulator()
                self.qasm_by_source[feat.source_id] = qsrc
            qsrc.add(feat)
            if is_tier1:
                self.tier1_qasm_versions[feat.qasm.qasm_version] += 1
                self.tier1_qubit_buckets[feat.qasm.qubit_bucket] += 1
                for fam, cnt in feat.qasm.gate_family_counts.items():
                    self.tier1_gate_families[fam] += cnt
                self.tier1_alg_families[feat.qasm.algorithm_family] += 1

        # Language & text signals
        self.by_natural_lang_docs[feat.natural_lang] += 1
        self.by_natural_lang_tokens[feat.natural_lang] += feat.est_tokens
        self.by_prog_lang_docs[feat.prog_lang] += 1
        self.by_prog_lang_tokens[feat.prog_lang] += feat.est_tokens
        if feat.natural_lang in ("zh", "bilingual"):
            self.declared_zh_docs += 1
            self.declared_zh_tokens += feat.est_tokens
        self.total_cjk_chars += feat.cjk_chars
        if feat.cjk_chars > 0:
            self.docs_with_any_cjk += 1
        if feat.cjk_char_ratio > 0.05:
            self.docs_with_cjk_gt5pct += 1
            self.tokens_cjk_gt5pct += feat.est_tokens
        if feat.latex_math_density is not None:
            self.latex_density_sum += feat.latex_math_density
            self.latex_density_count += 1
        if feat.code_comment_density is not None:
            self.comment_density_sum += feat.code_comment_density
            self.comment_density_count += 1

        # Code & Notebook profiles
        if feat.modality == "code":
            ext = feat.file_ext or "(no_ext)"
            self.code_ext_docs[ext] += 1
            self.code_ext_tokens[ext] += feat.est_tokens
            if feat.is_test_file:
                self.code_test_docs += 1
                self.code_test_tokens += feat.est_tokens
                self.code_src_test_docs[feat.source_id] += 1
                self.code_src_test_tokens[feat.source_id] += feat.est_tokens
            else:
                self.code_prod_docs += 1
                self.code_prod_tokens += feat.est_tokens
                self.code_src_prod_docs[feat.source_id] += 1
                self.code_src_prod_tokens[feat.source_id] += feat.est_tokens

        if feat.modality == "notebook":
            self.nb_records += 1
            self.nb_tokens += feat.est_tokens
            cc = int(feat.nb_code_cells or 0)
            mc = int(feat.nb_markdown_cells or 0)
            sb = int(feat.nb_stripped_binaries or 0)
            self.nb_code_cells += cc
            self.nb_markdown_cells += mc
            self.nb_stripped_binaries += sb
            if sb > 0:
                self.nb_with_stripped += 1
            s_nb = self.nb_by_source[feat.source_id]
            s_nb["record_count"] += 1
            s_nb["code_cells"] += cc
            s_nb["markdown_cells"] += mc
            s_nb["stripped_binary_outputs"] += sb

        # Hygiene
        if feat.has_mojibake:
            self.mojibake_records += 1
        if feat.has_secret_match:
            self.secret_flagged_records += 1
        if feat.pii_email_count > 0:
            self.pii_email_records += 1
            self.total_pii_emails += feat.pii_email_count
        self.whitespace_acc.add(feat.whitespace_ratio)
        self.alnum_acc.add(feat.alnum_ratio)
        self.line_count_acc.add(feat.line_count)

    def finalize_split(self, *, exact_tokenizer_name: Optional[str], allow_exact: bool = True) -> Dict[str, Any]:
        for sid, src in self.by_source.items():
            src.file_bytes = self.file_bytes_by_source.get(sid, 0)
        for tb, bkt in self.by_tier_bucket.items():
            bkt.file_bytes = self.file_bytes_by_tier.get(tb, 0)
        self.overall.file_bytes = sum(self.file_bytes_by_source.values())

        use_exact = allow_exact and self.has_exact
        tot_rec = self.overall.record_count
        tot_est = self.overall.est_tokens
        tot_ex = self.overall.exact_tokens if use_exact else None

        ov_est_stats = self.overall.est_acc.finalize()
        ov_ex_stats = self.overall.exact_acc.finalize() if use_exact else None

        def _fin_dim(dim_map: Dict[str, _DimBucket]) -> Dict[str, Any]:
            return {
                k: b.finalize(tot_rec, tot_est, tot_ex, allow_exact=use_exact)
                for k, b in sorted(dim_map.items(), key=lambda kv: (-kv[1].est_tokens, kv[0]))
            }

        length_buckets = {}
        for b in LENGTH_BUCKET_LABELS:
            by_mod = {}
            for mod, mtoks in sorted(self.len_mod_est[b].items(), key=lambda kv: (-kv[1], kv[0])):
                by_mod[mod] = {
                    "record_count": self.len_mod_docs[b][mod],
                    "est_tokens": mtoks,
                    "exact_tokens": self.len_mod_exact[b][mod] if use_exact else None,
                }
            length_buckets[b] = {
                "record_count": self.len_docs.get(b, 0),
                "doc_share_pct": _pct(self.len_docs.get(b, 0), tot_rec, 4),
                "est_tokens": self.len_est.get(b, 0),
                "token_share_pct": _pct(self.len_est.get(b, 0), tot_est, 4),
                "by_modality": by_mod,
            }

        exact_length_buckets = None
        if use_exact and tot_ex is not None:
            exact_length_buckets = {}
            for b in LENGTH_BUCKET_LABELS:
                by_mod_ex = {
                    mod: {
                        "record_count": self.exact_len_mod_docs[b][mod],
                        "exact_tokens": mtoks,
                    }
                    for mod, mtoks in sorted(self.exact_len_mod_tokens[b].items(), key=lambda kv: (-kv[1], kv[0]))
                }
                exact_length_buckets[b] = {
                    "record_count": self.exact_len_docs.get(b, 0),
                    "doc_share_pct": _pct(self.exact_len_docs.get(b, 0), tot_rec, 4),
                    "exact_tokens": self.exact_len_tokens.get(b, 0),
                    "token_share_pct": _pct(self.exact_len_tokens.get(b, 0), tot_ex, 4),
                    "by_modality": by_mod_ex,
                }

        by_source_out = {
            sid: acc.finalize_source(tot_rec, tot_est, tot_ex, allow_exact=use_exact)
            for sid, acc in sorted(self.by_source.items(), key=lambda kv: (-kv[1].est_tokens, kv[0]))
        }

        return {
            "summary": {
                "record_count": tot_rec,
                "char_count": self.overall.char_count,
                "utf8_bytes": self.overall.utf8_bytes,
                "file_bytes": self.overall.file_bytes,
                "est_tokens": tot_est,
                "est_token_stats": ov_est_stats,
                "exact_tokens": tot_ex,
                "exact_token_stats": ov_ex_stats,
                "exact_tokenizer_name": exact_tokenizer_name if use_exact else None,
                "chars_per_est_token": _ratio(self.overall.char_count, tot_est, 4),
                "chars_per_exact_token": _ratio(self.overall.char_count, tot_ex, 4) if (tot_ex and tot_ex > 0) else None,
            },
            "length_buckets": length_buckets,
            "exact_length_buckets": exact_length_buckets,
            "by_source": by_source_out,
            "by_tier_bucket": _fin_dim(self.by_tier_bucket),
            "by_stage_tag": _fin_dim(self.by_stage_tag),
            "by_modality": _fin_dim(self.by_modality),
            "by_license": _fin_dim(self.by_license),
            "by_domain": _fin_dim(self.by_domain),
            "by_subdomain": _fin_dim(self.by_subdomain),
            "by_language": _fin_dim(self.by_language),
            "by_functional_category": _fin_dim(self.by_functional_category),
            "by_semantic_slice": _fin_dim(self.by_semantic_slice),
        }


# ---------------------------------------------------------------------------
# Adapter-specific breakdown accumulator
# ---------------------------------------------------------------------------


class _AdapterBreakdownAccumulator:
    def __init__(self) -> None:
        # neura_parse
        self.np_docs = 0
        self.np_tokens = 0
        self.np_dims: Dict[str, Dict[str, List[int]]] = {
            k: defaultdict(lambda: [0, 0])
            for k in ("record_type", "category", "topic", "difficulty", "framework", "code_language")
        }
        # hamlib
        self.hl_docs = 0
        self.hl_tokens = 0
        self.hl_truncated = 0
        self.hl_scan_capped = 0
        self.hl_inc_sum = 0
        self.hl_tot_sum = 0
        self.hl_ratio_sum = 0.0
        self.hl_term_cnt = 0
        self.hl_phys: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        # queko
        self.qk_docs = 0
        self.qk_qasm = 0
        self.qk_code = 0
        self.qk_doc = 0
        self.qk_tokens = 0
        self.qk_sol = 0
        self.qk_suite: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        self.qk_depth_acc = ExactMetricAccumulator(as_int=True)
        self.qk_qubits_acc = ExactMetricAccumulator(as_int=True)
        # qaoakit
        self.qa_docs = 0
        self.qa_tokens = 0
        self.qa_nodes: Counter[str] = Counter()
        self.qa_deg: Counter[str] = Counter()
        self.qa_p: Counter[str] = Counter()
        self.qa_strata: Dict[Tuple[str, str, str], List[int]] = defaultdict(lambda: [0, 0])
        # mnisq
        self.mn_docs = 0
        self.mn_tokens = 0
        self.mn_skeletons: Set[str] = set()
        self.mn_subsets: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        # qc_stackexchange
        self.se_docs = 0
        self.se_tokens = 0
        self.se_qids: Set[str] = set()
        self.se_accepted = 0
        self.se_qscore_acc = ExactMetricAccumulator(as_int=True)
        self.se_ascore_acc = ExactMetricAccumulator(as_int=True)
        self.se_tags: Counter[str] = Counter()
        # arxiv
        self.ax_docs = 0
        self.ax_tokens = 0
        self.ax_papers: Dict[str, str] = {}
        self.ax_lic_recs: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        # qpanda
        self.qp_docs = 0
        self.qp_tokens = 0
        self.qp_vers: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        # general_antiforgetting_eval_suite
        self.af_docs = 0
        self.af_tokens = 0
        self.af_subs: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    def add(self, feat: RecordFeatures) -> None:
        name = feat.adapter_name
        p = feat.adapter_payload
        if not name or not p:
            return

        if name == "neura_parse":
            self.np_docs += 1
            self.np_tokens += feat.est_tokens
            for k in self.np_dims:
                val = str(p.get(k) or "unspecified")
                slot = self.np_dims[k][val]
                slot[0] += 1
                slot[1] += feat.est_tokens

        elif name == "hamlib":
            self.hl_docs += 1
            self.hl_tokens += feat.est_tokens
            if p.get("truncated"):
                self.hl_truncated += 1
            if p.get("scan_capped"):
                self.hl_scan_capped += 1
            inc = p.get("included_terms")
            tot = p.get("total_terms")
            if inc is not None and tot is not None:
                self.hl_inc_sum += int(inc)
                self.hl_tot_sum += int(tot)
                if int(tot) > 0:
                    self.hl_ratio_sum += min(1.0, int(inc) / int(tot))
                self.hl_term_cnt += 1
            cat = str(p.get("physics_category") or "other")
            self.hl_phys[cat][0] += 1
            self.hl_phys[cat][1] += feat.est_tokens

        elif name == "queko":
            self.qk_docs += 1
            self.qk_tokens += feat.est_tokens
            if feat.modality == "circuit_qasm":
                self.qk_qasm += 1
            elif feat.modality == "code":
                self.qk_code += 1
            else:
                self.qk_doc += 1
            if p.get("has_solution_mapping"):
                self.qk_sol += 1
            suite = str(p.get("suite") or "unspecified")
            self.qk_suite[suite][0] += 1
            self.qk_suite[suite][1] += feat.est_tokens
            if p.get("known_opt_depth") is not None:
                self.qk_depth_acc.add(int(p["known_opt_depth"]))
            if p.get("target_qubits") is not None:
                self.qk_qubits_acc.add(int(p["target_qubits"]))

        elif name == "qaoakit":
            self.qa_docs += 1
            self.qa_tokens += feat.est_tokens
            nn = str(p.get("n_nodes") if p.get("n_nodes") is not None else "unknown")
            dg = str(p.get("avg_degree_bin") if p.get("avg_degree_bin") is not None else "unknown")
            pv = str(p.get("p") if p.get("p") is not None else "unknown")
            self.qa_nodes[nn] += 1
            self.qa_deg[dg] += 1
            self.qa_p[pv] += 1
            slot = self.qa_strata[(nn, dg, pv)]
            slot[0] += 1
            slot[1] += feat.est_tokens

        elif name == "mnisq":
            self.mn_docs += 1
            self.mn_tokens += feat.est_tokens
            sh = str(p.get("skeleton_hash") or "")
            if sh:
                self.mn_skeletons.add(sh)
            sub = str(p.get("subset") or "unspecified")
            self.mn_subsets[sub][0] += 1
            self.mn_subsets[sub][1] += feat.est_tokens

        elif name == "qc_stackexchange":
            self.se_docs += 1
            self.se_tokens += feat.est_tokens
            qid = str(p.get("question_id") or "")
            if qid:
                self.se_qids.add(qid)
            if p.get("is_accepted"):
                self.se_accepted += 1
            if p.get("question_score") is not None:
                self.se_qscore_acc.add(int(p["question_score"]))
            if p.get("answer_score") is not None:
                self.se_ascore_acc.add(int(p["answer_score"]))
            for tag in p.get("tags") or []:
                self.se_tags[str(tag)] += 1

        elif name == "arxiv":
            self.ax_docs += 1
            self.ax_tokens += feat.est_tokens
            aid = str(p.get("arxiv_id") or feat.record_id)
            lic = str(p.get("paper_license") or feat.license)
            self.ax_papers.setdefault(aid, lic)
            self.ax_lic_recs[lic][0] += 1
            self.ax_lic_recs[lic][1] += feat.est_tokens

        elif name == "qpanda":
            self.qp_docs += 1
            self.qp_tokens += feat.est_tokens
            ver = str(p.get("sdk_version") or "unknown")
            self.qp_vers[ver][0] += 1
            self.qp_vers[ver][1] += feat.est_tokens

        elif name == "general_antiforgetting_eval_suite":
            self.af_docs += 1
            self.af_tokens += feat.est_tokens
            sub = str(p.get("sub_benchmark") or "other")
            self.af_subs[sub][0] += 1
            self.af_subs[sub][1] += feat.est_tokens

    def finalize(self) -> Dict[str, Any]:
        def _fmt_dim(d: Dict[str, List[int]], tot_docs: int, top_n: int = 30) -> Dict[str, Any]:
            items = sorted(d.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_n]
            return {
                k: {
                    "record_count": v[0],
                    "est_tokens": v[1],
                    "share_pct": _pct(v[0], tot_docs, 4),
                }
                for k, v in items
            }

        ax_paper_lics = Counter(self.ax_papers.values())
        n_papers = len(self.ax_papers)

        return {
            "neura_parse": {
                "record_count": self.np_docs,
                "est_tokens": self.np_tokens,
                "by_record_type": _fmt_dim(self.np_dims["record_type"], self.np_docs),
                "by_category": _fmt_dim(self.np_dims["category"], self.np_docs),
                "by_topic": _fmt_dim(self.np_dims["topic"], self.np_docs),
                "by_difficulty": _fmt_dim(self.np_dims["difficulty"], self.np_docs),
                "by_framework": _fmt_dim(self.np_dims["framework"], self.np_docs),
                "by_code_language": _fmt_dim(self.np_dims["code_language"], self.np_docs),
            },
            "hamlib": {
                "record_count": self.hl_docs,
                "est_tokens": self.hl_tokens,
                "truncated_count": self.hl_truncated,
                "truncated_rate_pct": _pct(self.hl_truncated, self.hl_docs, 4),
                "scan_capped_count": self.hl_scan_capped,
                "scan_capped_rate_pct": _pct(self.hl_scan_capped, self.hl_docs, 4),
                "avg_included_terms": _ratio(self.hl_inc_sum, self.hl_term_cnt, 2),
                "avg_total_terms": _ratio(self.hl_tot_sum, self.hl_term_cnt, 2),
                "avg_term_retention_ratio": _ratio(self.hl_ratio_sum, self.hl_term_cnt, 4),
                "by_physics_category": {
                    k: {"record_count": v[0], "est_tokens": v[1]}
                    for k, v in sorted(self.hl_phys.items(), key=lambda kv: (-kv[1][1], kv[0]))
                },
            },
            "queko": {
                "record_count": self.qk_docs,
                "qasm_count": self.qk_qasm,
                "code_count": self.qk_code,
                "doc_count": self.qk_doc,
                "est_tokens": self.qk_tokens,
                "solution_mapping_attached_count": self.qk_sol,
                "solution_mapping_rate_pct": _pct(self.qk_sol, max(1, self.qk_qasm), 4) if self.qk_qasm else 0.0,
                "by_suite": {
                    k: {"record_count": v[0], "est_tokens": v[1]}
                    for k, v in sorted(self.qk_suite.items(), key=lambda kv: (-kv[1][1], kv[0]))
                },
                "known_opt_depth_stats": self.qk_depth_acc.finalize(),
                "target_qubits_stats": self.qk_qubits_acc.finalize(),
            },
            "qaoakit": {
                "record_count": self.qa_docs,
                "est_tokens": self.qa_tokens,
                "by_n_nodes": dict(sorted(self.qa_nodes.items())),
                "by_avg_degree_bin": dict(sorted(self.qa_deg.items())),
                "by_p": dict(sorted(self.qa_p.items())),
                "strata_top30": [
                    {
                        "n_nodes": k[0],
                        "avg_degree_bin": k[1],
                        "p": k[2],
                        "record_count": v[0],
                        "est_tokens": v[1],
                    }
                    for k, v in sorted(self.qa_strata.items(), key=lambda kv: (-kv[1][0], kv[0]))[:30]
                ],
            },
            "mnisq": {
                "record_count": self.mn_docs,
                "est_tokens": self.mn_tokens,
                "unique_skeletons": len(self.mn_skeletons),
                "avg_records_per_skeleton": _ratio(self.mn_docs, len(self.mn_skeletons), 2),
                "by_subset": {
                    k: {"record_count": v[0], "est_tokens": v[1]}
                    for k, v in sorted(self.mn_subsets.items(), key=lambda kv: (-kv[1][1], kv[0]))
                },
            },
            "qc_stackexchange": {
                "record_count": self.se_docs,
                "est_tokens": self.se_tokens,
                "unique_questions": len(self.se_qids),
                "accepted_count": self.se_accepted,
                "accepted_rate_pct": _pct(self.se_accepted, self.se_docs, 4),
                "question_score_stats": self.se_qscore_acc.finalize(),
                "answer_score_stats": self.se_ascore_acc.finalize(),
                "top_tags": dict(self.se_tags.most_common(30)),
            },
            "arxiv": {
                "record_count": self.ax_docs,
                "est_tokens": self.ax_tokens,
                "unique_papers": n_papers,
                "avg_chunks_per_paper": _ratio(self.ax_docs, n_papers, 2),
                "by_license_records": {
                    lic: {
                        "record_count": v[0],
                        "est_tokens": v[1],
                        "token_share_pct": _pct(v[1], self.ax_tokens, 4),
                    }
                    for lic, v in sorted(self.ax_lic_recs.items(), key=lambda kv: (-kv[1][1], kv[0]))
                },
                "by_license_papers": {
                    lic: {
                        "paper_count": cnt,
                        "paper_share_pct": _pct(cnt, n_papers, 4),
                    }
                    for lic, cnt in sorted(ax_paper_lics.items(), key=lambda kv: (-kv[1], kv[0]))
                },
            },
            "qpanda": {
                "record_count": self.qp_docs,
                "est_tokens": self.qp_tokens,
                "by_sdk_version": {
                    ver: {
                        "record_count": v[0],
                        "est_tokens": v[1],
                        "token_share_pct": _pct(v[1], self.qp_tokens, 4),
                    }
                    for ver, v in sorted(self.qp_vers.items(), key=lambda kv: (-kv[1][1], kv[0]))
                },
            },
            "general_antiforgetting_eval_suite": {
                "record_count": self.af_docs,
                "est_tokens": self.af_tokens,
                "by_sub_benchmark": _fmt_dim(self.af_subs, self.af_docs),
            },
        }


# ---------------------------------------------------------------------------
# Pipeline Funnel & Decontamination Matrix Joiner (Read-Only)
# ---------------------------------------------------------------------------


def _is_numeric_matrix_match(match: Dict[str, Any]) -> bool:
    mtypes = set(match.get("match_types") or [])
    if "exact_hash" in mtypes or "qasm_fingerprint" in mtypes or "normalized_code_hash" in mtypes:
        return False
    evidence = match.get("evidence") or []
    if not evidence:
        return False
    for ev in evidence:
        s = str(ev)
        if ":" in s:
            s = s.split(":", 1)[1]
        s = s.strip()
        if not s or not _RE_NUMERIC_MATRIX_SPAN.match(s):
            return False
    return True


def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def build_funnel_report(
    manifests_dir: Optional[Path],
    *,
    final_train_sources: Mapping[str, Dict[str, Any]],
    final_eval_sources: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Join cleaning, dedup, and decontamination manifests with observed final counts."""
    clean_rep = _safe_load_json(manifests_dir / "cleaning_report.json") if manifests_dir else None
    dedup_rep = _safe_load_json(manifests_dir / "dedup_report.json") if manifests_dir else None
    decon_rep = _safe_load_json(manifests_dir / "decontamination_report.json") if manifests_dir else None

    clean_sources = (clean_rep.get("sources") or {}) if clean_rep else {}
    dedup_sources = (dedup_rep.get("sources") or {}) if dedup_rep else {}
    decon_train = (decon_rep.get("by_train_source") or {}) if decon_rep else {}

    # Exact duplicate counts per source & cross-source overlap pairs
    exact_by_src: Counter[str] = Counter()
    overlap_exact: Counter[Tuple[str, str]] = Counter()
    overlap_near: Counter[Tuple[str, str]] = Counter()

    if dedup_rep:
        for entry in dedup_rep.get("exact_duplicate_audit") or []:
            if not isinstance(entry, dict):
                continue
            dup_sid = str(entry.get("duplicate_source_id") or "")
            kept_sid = str(entry.get("kept_source_id") or "")
            if dup_sid:
                exact_by_src[dup_sid] += 1
            if dup_sid and kept_sid and dup_sid != kept_sid:
                overlap_exact[(dup_sid, kept_sid)] += 1
        for entry in dedup_rep.get("near_duplicate_audit") or []:
            if not isinstance(entry, dict):
                continue
            dup_sid = str(entry.get("duplicate_source_id") or "")
            kept_sid = str(entry.get("kept_source_id") or "")
            if dup_sid and kept_sid and dup_sid != kept_sid:
                overlap_near[(dup_sid, kept_sid)] += 1

    all_sids = sorted(
        set(final_train_sources.keys())
        | set(final_eval_sources.keys())
        | set(clean_sources.keys())
        | set(dedup_sources.keys())
        | set(decon_train.keys())
    )

    by_source_rows: List[Dict[str, Any]] = []
    tot_tr_clean = tot_tr_exact = tot_tr_near = tot_tr_dedup = tot_tr_contam = tot_tr_final = 0
    tot_ev_clean = tot_ev_final = 0

    for sid in all_sids:
        is_eval = sid in final_eval_sources or (
            sid not in final_train_sources
            and str((clean_sources.get(sid) or {}).get("split_role") or "") == "eval_only_isolated"
        )
        split = "eval_isolated" if is_eval else "train"
        fin_info = (final_eval_sources if is_eval else final_train_sources).get(sid) or {}
        final_cnt = int(fin_info.get("record_count", 0))
        tier_bucket = str(
            fin_info.get("tier_bucket")
            or (dedup_sources.get(sid) or {}).get("bucket")
            or (clean_sources.get(sid) or {}).get("split_dir")
            or ("eval_isolated" if is_eval else "train")
        )
        cinfo = clean_sources.get(sid) or {}
        scanned_files = int(cinfo.get("scanned_files", 0))
        rejected_clean = int(cinfo.get("rejected_count", 0))

        if is_eval:
            cleaned_cnt = int(cinfo.get("record_count", final_cnt))
            exact_rm = 0
            near_rm = 0
            deduped_cnt = cleaned_cnt
            contam_rm = 0
            tot_ev_clean += cleaned_cnt
            tot_ev_final += final_cnt
        else:
            dinfo = dedup_sources.get(sid) or {}
            dcinfo = decon_train.get(sid) or {}
            deduped_cnt = int(dinfo.get("record_count", dcinfo.get("scanned", final_cnt)))
            cleaned_cnt = int(cinfo.get("record_count", deduped_cnt))
            total_dedup_rm = max(0, cleaned_cnt - deduped_cnt)
            exact_rm = min(total_dedup_rm, exact_by_src.get(sid, 0))
            near_rm = max(0, total_dedup_rm - exact_rm)
            contam_rm = int(dcinfo.get("contaminated", max(0, deduped_cnt - final_cnt)))
            tot_tr_clean += cleaned_cnt
            tot_tr_exact += exact_rm
            tot_tr_near += near_rm
            tot_tr_dedup += deduped_cnt
            tot_tr_contam += contam_rm
            tot_tr_final += final_cnt

        conservation_delta = (cleaned_cnt - exact_rm - near_rm - contam_rm) - final_cnt
        by_source_rows.append(
            {
                "source_id": sid,
                "split": split,
                "tier_bucket": tier_bucket,
                "scanned_files": scanned_files,
                "rejected_at_clean": rejected_clean,
                "cleaned_records": cleaned_cnt,
                "exact_dedup_removed": exact_rm,
                "near_dedup_removed": near_rm,
                "deduped_records": deduped_cnt,
                "contaminated_removed": contam_rm,
                "final_records": final_cnt,
                "clean_to_final_retention_pct": _pct(final_cnt, cleaned_cnt, 4),
                "dedup_drop_pct": _pct(exact_rm + near_rm, cleaned_cnt, 4),
                "contam_drop_pct": _pct(contam_rm, deduped_cnt, 4),
                "conservation_delta": conservation_delta,
            }
        )

    by_source_rows.sort(key=lambda r: (0 if r["split"] == "train" else 1, -r["cleaned_records"], r["source_id"]))

    # Cross-source overlap top pairs
    all_pairs = set(overlap_exact.keys()) | set(overlap_near.keys())
    overlap_pairs = [
        {
            "duplicate_source_id": pair[0],
            "kept_source_id": pair[1],
            "exact_count": overlap_exact.get(pair, 0),
            "near_count": overlap_near.get(pair, 0),
            "total_count": overlap_exact.get(pair, 0) + overlap_near.get(pair, 0),
        }
        for pair in all_pairs
    ]
    overlap_pairs.sort(key=lambda x: (-x["total_count"], x["duplicate_source_id"], x["kept_source_id"]))

    # Decontamination matrix
    decon_by_eval: Counter[str] = Counter()
    decon_by_mtype: Counter[str] = Counter()
    cell_counts: Dict[Tuple[str, str], Dict[str, Any]] = {}
    numeric_matrix_total = 0
    substantive_total = 0
    total_matches = 0

    if decon_rep:
        matches = decon_rep.get("matches") or []
        total_matches = len(matches)
        for m in matches:
            if not isinstance(m, dict):
                continue
            tsid = str(m.get("train_source_id") or "unknown")
            eval_sids = m.get("matched_eval_sources") or ["unknown"]
            mtypes = m.get("match_types") or ["unknown"]
            is_num = _is_numeric_matrix_match(m)
            if is_num:
                numeric_matrix_total += 1
            else:
                substantive_total += 1
            for mt in mtypes:
                decon_by_mtype[str(mt)] += 1
            for esid in eval_sids:
                esid_s = str(esid)
                decon_by_eval[esid_s] += 1
                key = (tsid, esid_s)
                cell = cell_counts.get(key)
                if cell is None:
                    cell = {
                        "train_source_id": tsid,
                        "eval_source_id": esid_s,
                        "match_count": 0,
                        "numeric_matrix_count": 0,
                        "substantive_count": 0,
                        "match_types": Counter(),
                    }
                    cell_counts[key] = cell
                cell["match_count"] += 1
                if is_num:
                    cell["numeric_matrix_count"] += 1
                else:
                    cell["substantive_count"] += 1
                for mt in mtypes:
                    cell["match_types"][str(mt)] += 1

    cells_out = [
        {
            "train_source_id": c["train_source_id"],
            "eval_source_id": c["eval_source_id"],
            "match_count": c["match_count"],
            "numeric_matrix_count": c["numeric_matrix_count"],
            "substantive_count": c["substantive_count"],
            "match_types": dict(c["match_types"].most_common()),
        }
        for c in sorted(cell_counts.values(), key=lambda x: (-x["match_count"], x["train_source_id"], x["eval_source_id"]))
    ]

    dedup_sum = (dedup_rep.get("summary") or {}) if dedup_rep else {}
    return {
        "manifests_found": {
            "cleaning": clean_rep is not None,
            "dedup": dedup_rep is not None,
            "decontamination": decon_rep is not None,
        },
        "overall_train": {
            "cleaned_records": tot_tr_clean,
            "exact_dedup_removed": int(dedup_sum.get("exact_duplicates_removed", tot_tr_exact)),
            "exact_within_source": int(dedup_sum.get("exact_within_source", 0)),
            "exact_cross_source": int(dedup_sum.get("exact_cross_source", 0)),
            "near_dedup_removed": int(dedup_sum.get("near_duplicates_removed", tot_tr_near)),
            "near_within_source": int(dedup_sum.get("near_within_source", 0)),
            "near_cross_source": int(dedup_sum.get("near_cross_source", 0)),
            "deduped_records": tot_tr_dedup,
            "contaminated_removed": tot_tr_contam,
            "final_records": tot_tr_final,
            "overall_retention_pct": _pct(tot_tr_final, tot_tr_clean, 4),
        },
        "overall_eval": {
            "cleaned_records": tot_ev_clean,
            "final_records": tot_ev_final,
            "overall_retention_pct": _pct(tot_ev_final, tot_ev_clean, 4),
        },
        "by_source": by_source_rows,
        "cross_source_overlap_top_pairs": overlap_pairs[:30],
        "decontamination_matrix": {
            "total_matches": total_matches,
            "by_eval_source": dict(decon_by_eval.most_common()),
            "by_match_type": dict(decon_by_mtype.most_common()),
            "numeric_matrix_heuristic_matches": numeric_matrix_total,
            "substantive_matches": substantive_total,
            "cells": cells_out,
        },
    }


# ---------------------------------------------------------------------------
# Top-level CorpusDistributionAnalyzer
# ---------------------------------------------------------------------------


class CorpusDistributionAnalyzer:
    """Streaming full-corpus fine-grained distribution analyzer producing ``distribution_report.json``."""

    def __init__(
        self,
        *,
        workspace: Optional[Path] = None,
        catalog_path: Optional[Path] = None,
        stage: str = "final",
        primary_exact_tokenizer: Optional[str] = None,
    ) -> None:
        self.workspace = Path(workspace) if workspace else None
        self.catalog_path = Path(catalog_path) if catalog_path else None
        self.stage = stage
        self.primary_exact_tokenizer = primary_exact_tokenizer
        self.train = _SplitAnalyzer("train")
        self.eval_isolated = _SplitAnalyzer("eval_isolated")
        self.adapters = _AdapterBreakdownAccumulator()
        self._top_heap: List[Tuple[int, int, Dict[str, Any]]] = []
        self._heap_seq = 0
        self.train_shards = 0
        self.eval_shards = 0

    def register_shard(self, *, split: str, source_id: str, tier_bucket: str, byte_size: int) -> None:
        if split == "eval_isolated":
            self.eval_shards += 1
            self.eval_isolated.add_file_bytes(source_id, tier_bucket, byte_size)
        else:
            self.train_shards += 1
            self.train.add_file_bytes(source_id, tier_bucket, byte_size)

    def add_feature(self, feat: RecordFeatures) -> None:
        target = self.eval_isolated if feat.split == "eval_isolated" else self.train
        target.add(feat)
        self.adapters.add(feat)

        # Maintain Top-100 longest documents globally
        self._heap_seq += 1
        entry = {
            "split": feat.split,
            "tier_bucket": feat.tier_bucket,
            "source_id": feat.source_id,
            "record_id": feat.record_id,
            "source_path": feat.source_path,
            "modality": feat.modality,
            "semantic_slice": feat.semantic_slice,
            "license": feat.license,
            "est_tokens": feat.est_tokens,
            "exact_tokens": feat.exact_tokens,
            "char_count": feat.char_count,
            "qasm_qubits": feat.qasm.num_qubits if feat.qasm else None,
            "qasm_total_gates": feat.qasm.total_gates if feat.qasm else None,
        }
        item = (feat.est_tokens, self._heap_seq, entry)
        if len(self._top_heap) < 100:
            heapq.heappush(self._top_heap, item)
        elif feat.est_tokens > self._top_heap[0][0]:
            heapq.heapreplace(self._top_heap, item)

    def _build_cross_tabs(self, *, allow_exact: bool = True) -> Dict[str, Any]:
        source_x_modality: List[Dict[str, Any]] = []
        source_x_license: List[Dict[str, Any]] = []
        tier_x_stage_x_modality: List[Dict[str, Any]] = []
        fc_x_mod: List[Dict[str, Any]] = []
        slice_x_tier: List[Dict[str, Any]] = []
        slice_x_mod: List[Dict[str, Any]] = []
        stage_x_slice: List[Dict[str, Any]] = []
        nl_x_pl: List[Dict[str, Any]] = []

        for split_name, sp in (("train", self.train), ("eval_isolated", self.eval_isolated)):
            split_toks = sp.overall.est_tokens
            has_ex = allow_exact and sp.has_exact

            for sid, sacc in sorted(sp.by_source.items(), key=lambda kv: (-kv[1].est_tokens, kv[0])):
                for mod, mtoks in sorted(sacc.mod_est.items(), key=lambda kv: (-kv[1], kv[0])):
                    source_x_modality.append(
                        {
                            "split": split_name,
                            "tier_bucket": sacc.tier_bucket,
                            "source_id": sid,
                            "modality": mod,
                            "record_count": sacc.mod_docs[mod],
                            "est_tokens": mtoks,
                            "exact_tokens": sacc.mod_exact[mod] if has_ex else None,
                            "source_token_share_pct": _pct(mtoks, sacc.est_tokens, 4),
                            "split_token_share_pct": _pct(mtoks, split_toks, 4),
                        }
                    )
                for lic, ltoks in sorted(sacc.lic_est.items(), key=lambda kv: (-kv[1], kv[0])):
                    from ..common import classify_license_tier

                    ltier = "eval_isolated" if split_name == "eval_isolated" else classify_license_tier(lic)
                    source_x_license.append(
                        {
                            "split": split_name,
                            "tier_bucket": sacc.tier_bucket,
                            "source_id": sid,
                            "license": lic,
                            "license_tier": ltier,
                            "record_count": sacc.lic_docs[lic],
                            "est_tokens": ltoks,
                            "exact_tokens": sacc.lic_exact[lic] if has_ex else None,
                            "source_token_share_pct": _pct(ltoks, sacc.est_tokens, 4),
                            "split_token_share_pct": _pct(ltoks, split_toks, 4),
                        }
                    )

            stage_totals = {k: b.est_tokens for k, b in sp.by_stage_tag.items()}
            fc_totals = {k: b.est_tokens for k, b in sp.by_functional_category.items()}

            for (tb, stg, mod), vals in sorted(sp.ct_tier_stage_mod.items(), key=lambda kv: (-kv[1][1], kv[0])):
                tier_x_stage_x_modality.append(
                    {
                        "split": split_name,
                        "tier_bucket": tb,
                        "stage_tag": stg,
                        "modality": mod,
                        "record_count": vals[0],
                        "est_tokens": vals[1],
                        "exact_tokens": vals[2] if has_ex else None,
                        "split_token_share_pct": _pct(vals[1], split_toks, 4),
                        "stage_token_share_pct": _pct(vals[1], stage_totals.get(stg, 0), 4),
                    }
                )

            for (fc, mod), vals in sorted(sp.ct_fc_mod.items(), key=lambda kv: (-kv[1][1], kv[0])):
                fc_x_mod.append(
                    {
                        "split": split_name,
                        "functional_category": fc,
                        "functional_category_label": FUNCTIONAL_CATEGORY_LABELS.get(fc, fc),
                        "modality": mod,
                        "record_count": vals[0],
                        "est_tokens": vals[1],
                        "exact_tokens": vals[2] if has_ex else None,
                        "category_token_share_pct": _pct(vals[1], fc_totals.get(fc, 0), 4),
                        "split_token_share_pct": _pct(vals[1], split_toks, 4),
                    }
                )

            for (sl, tb), vals in sorted(sp.ct_slice_tier.items(), key=lambda kv: (-kv[1][1], kv[0])):
                slice_x_tier.append(
                    {
                        "split": split_name,
                        "semantic_slice": sl,
                        "semantic_slice_label": SEMANTIC_SLICE_LABELS.get(sl, sl),
                        "tier_bucket": tb,
                        "record_count": vals[0],
                        "est_tokens": vals[1],
                        "exact_tokens": vals[2] if has_ex else None,
                        "split_token_share_pct": _pct(vals[1], split_toks, 4),
                    }
                )

            for (sl, mod), vals in sorted(sp.ct_slice_mod.items(), key=lambda kv: (-kv[1][1], kv[0])):
                slice_x_mod.append(
                    {
                        "split": split_name,
                        "semantic_slice": sl,
                        "semantic_slice_label": SEMANTIC_SLICE_LABELS.get(sl, sl),
                        "modality": mod,
                        "record_count": vals[0],
                        "est_tokens": vals[1],
                        "exact_tokens": vals[2] if has_ex else None,
                        "split_token_share_pct": _pct(vals[1], split_toks, 4),
                    }
                )

            for (stg, sl), vals in sorted(sp.ct_stage_slice.items(), key=lambda kv: (-kv[1][1], kv[0])):
                stage_x_slice.append(
                    {
                        "split": split_name,
                        "stage_tag": stg,
                        "semantic_slice": sl,
                        "semantic_slice_label": SEMANTIC_SLICE_LABELS.get(sl, sl),
                        "record_count": vals[0],
                        "est_tokens": vals[1],
                        "exact_tokens": vals[2] if has_ex else None,
                        "stage_token_share_pct": _pct(vals[1], stage_totals.get(stg, 0), 4),
                    }
                )

            for (nl, pl), vals in sorted(sp.ct_nl_pl.items(), key=lambda kv: (-kv[1][1], kv[0])):
                nl_x_pl.append(
                    {
                        "split": split_name,
                        "natural_lang": nl,
                        "prog_lang": pl,
                        "record_count": vals[0],
                        "est_tokens": vals[1],
                        "exact_tokens": vals[2] if has_ex else None,
                        "split_token_share_pct": _pct(vals[1], split_toks, 4),
                    }
                )

        return {
            "source_x_modality": source_x_modality,
            "source_x_license": source_x_license,
            "tier_x_stage_x_modality": tier_x_stage_x_modality,
            "functional_category_x_modality": fc_x_mod,
            "semantic_slice_x_tier": slice_x_tier,
            "semantic_slice_x_modality": slice_x_mod,
            "stage_x_semantic_slice": stage_x_slice,
            "natural_lang_x_prog_lang": nl_x_pl,
        }

    def _build_qasm_deep_dive(self, *, allow_exact: bool = True) -> Dict[str, Any]:
        tr_q = self.train.qasm.finalize(allow_exact=allow_exact)
        ev_q = self.eval_isolated.qasm.finalize(allow_exact=allow_exact)

        by_source_rows: List[Dict[str, Any]] = []
        for split_name, sp in (("train", self.train), ("eval_isolated", self.eval_isolated)):
            for sid, qacc in sorted(sp.qasm_by_source.items(), key=lambda kv: (-kv[1].total_est_tokens, kv[0])):
                fin = qacc.finalize()
                tot_fam = sum(qacc.gate_family_counts.values())
                tot_2q_named = sum(qacc.two_qubit_gate_counts.values())
                cx_cnt = qacc.two_qubit_gate_counts.get("cx", 0) + qacc.two_qubit_gate_counts.get("cnot", 0)
                cz_cnt = qacc.two_qubit_gate_counts.get("cz", 0)
                sacc = sp.by_source.get(sid)
                by_source_rows.append(
                    {
                        "split": split_name,
                        "source_id": sid,
                        "tier_bucket": sacc.tier_bucket if sacc else split_name,
                        "circuit_count": qacc.circuit_count,
                        "est_tokens": qacc.total_est_tokens,
                        "qasm2_count": qacc.version_docs.get("2.0", 0),
                        "qasm3_count": qacc.version_docs.get("3.0", 0),
                        "qasm3_rate_pct": _pct(qacc.version_docs.get("3.0", 0), qacc.circuit_count, 4),
                        "avg_qubits": fin["qubit_stats"]["mean"],
                        "p50_qubits": fin["qubit_stats"]["p50"],
                        "max_qubits": fin["qubit_stats"]["max"],
                        "total_gates": qacc.total_gates,
                        "two_qubit_gates": qacc.two_qubit_gates,
                        "multi_qubit_gates": qacc.multi_qubit_gates,
                        "avg_two_qubit_ratio": fin["two_qubit_ratio_stats"]["mean"],
                        "multi_qubit_gate_rate_pct": _pct(qacc.multi_qubit_gates, qacc.total_gates, 4),
                        "idle_qubit_rate_pct": fin["idle_qubit_rate_pct"],
                        "measurement_rate_pct": fin["measurement_rate_pct"],
                        "avg_tokens_per_gate": fin["tokens_per_gate_stats"]["mean"],
                        "avg_gates_per_qubit": fin["gates_per_qubit_stats"]["mean"],
                        "na_native_share_pct": _pct(qacc.gate_family_counts.get("NA_NATIVE", 0), tot_fam, 4),
                        "sc_native_share_pct": _pct(qacc.gate_family_counts.get("SC_NATIVE", 0), tot_fam, 4),
                        "clifford_t_share_pct": _pct(qacc.gate_family_counts.get("CLIFFORD_T", 0), tot_fam, 4),
                        "multi_qubit_fam_share_pct": _pct(qacc.gate_family_counts.get("MULTI_QUBIT", 0), tot_fam, 4),
                        "custom_oracle_share_pct": _pct(qacc.gate_family_counts.get("CUSTOM_ORACLE", 0), tot_fam, 4),
                        "cx_share_of_2q_pct": _pct(cx_cnt, tot_2q_named, 4),
                        "cz_share_of_2q_pct": _pct(cz_cnt, tot_2q_named, 4),
                    }
                )

        # Gate inventory comparison (Train vs Eval)
        tr_tot_g = sum(self.train.qasm.gate_counts.values())
        ev_tot_g = sum(self.eval_isolated.qasm.gate_counts.values())
        tr_2q_tot = sum(self.train.qasm.two_qubit_gate_counts.values())
        ev_2q_tot = sum(self.eval_isolated.qasm.two_qubit_gate_counts.values())
        all_gates = set(self.train.qasm.gate_counts.keys()) | set(self.eval_isolated.qasm.gate_counts.keys())
        ranked_gates = sorted(
            all_gates,
            key=lambda g: -(self.train.qasm.gate_counts.get(g, 0) + self.eval_isolated.qasm.gate_counts.get(g, 0)),
        )[:60]

        gate_inv: List[Dict[str, Any]] = []
        for g in ranked_gates:
            tc = self.train.qasm.gate_counts.get(g, 0)
            ec = self.eval_isolated.qasm.gate_counts.get(g, 0)
            t_sh = _pct(tc, tr_tot_g, 6)
            e_sh = _pct(ec, ev_tot_g, 6)
            is_2q = g in TWO_QUBIT_GATE_NAMES
            gate_inv.append(
                {
                    "gate": g,
                    "gate_family": classify_gate_family(g),
                    "is_two_qubit": is_2q,
                    "train_count": tc,
                    "train_share_pct": round(t_sh, 4),
                    "eval_count": ec,
                    "eval_share_pct": round(e_sh, 4),
                    "train_2q_share_pct": _pct(self.train.qasm.two_qubit_gate_counts.get(g, 0), tr_2q_tot, 4)
                    if is_2q
                    else None,
                    "eval_2q_share_pct": _pct(self.eval_isolated.qasm.two_qubit_gate_counts.get(g, 0), ev_2q_tot, 4)
                    if is_2q
                    else None,
                    "ratio_eval_to_train_share": round(e_sh / t_sh, 4) if t_sh > 0 else None,
                }
            )

        # Algorithm family comparison
        all_algs = sorted(
            set(self.train.qasm.alg_family_docs.keys()) | set(self.eval_isolated.qasm.alg_family_docs.keys()),
            key=lambda a: -(
                self.train.qasm.alg_family_docs.get(a, 0) + self.eval_isolated.qasm.alg_family_docs.get(a, 0)
            ),
        )
        alg_comp = [
            {
                "algorithm_family": a,
                "train_circuits": self.train.qasm.alg_family_docs.get(a, 0),
                "train_share_pct": _pct(self.train.qasm.alg_family_docs.get(a, 0), self.train.qasm.circuit_count, 4),
                "train_est_tokens": self.train.qasm.alg_family_tokens.get(a, 0),
                "eval_circuits": self.eval_isolated.qasm.alg_family_docs.get(a, 0),
                "eval_share_pct": _pct(
                    self.eval_isolated.qasm.alg_family_docs.get(a, 0), self.eval_isolated.qasm.circuit_count, 4
                ),
                "eval_est_tokens": self.eval_isolated.qasm.alg_family_tokens.get(a, 0),
                "train_sources": sorted(self.train.qasm.alg_family_sources.get(a, set())),
                "eval_sources": sorted(self.eval_isolated.qasm.alg_family_sources.get(a, set())),
            }
            for a in all_algs
        ]

        tr_cx = self.train.qasm.two_qubit_gate_counts.get("cx", 0) + self.train.qasm.two_qubit_gate_counts.get("cnot", 0)
        tr_cz = self.train.qasm.two_qubit_gate_counts.get("cz", 0)
        ev_cx = self.eval_isolated.qasm.two_qubit_gate_counts.get("cx", 0) + self.eval_isolated.qasm.two_qubit_gate_counts.get("cnot", 0)
        ev_cz = self.eval_isolated.qasm.two_qubit_gate_counts.get("cz", 0)
        tr_cz_2q_pct = _pct(tr_cz, tr_2q_tot, 6)
        ev_cz_2q_pct = _pct(ev_cz, ev_2q_tot, 6)
        tr_cz_all_pct = _pct(tr_cz, tr_tot_g, 6)
        ev_cz_all_pct = _pct(ev_cz, ev_tot_g, 6)

        key_contrasts = {
            "train_qasm2_pct": _pct(self.train.qasm.version_docs.get("2.0", 0), self.train.qasm.circuit_count, 4),
            "train_qasm3_pct": _pct(self.train.qasm.version_docs.get("3.0", 0), self.train.qasm.circuit_count, 4),
            "eval_qasm2_pct": _pct(
                self.eval_isolated.qasm.version_docs.get("2.0", 0), self.eval_isolated.qasm.circuit_count, 4
            ),
            "eval_qasm3_pct": _pct(
                self.eval_isolated.qasm.version_docs.get("3.0", 0), self.eval_isolated.qasm.circuit_count, 4
            ),
            "train_cx_share_of_2q_pct": _pct(tr_cx, tr_2q_tot, 4),
            "train_cz_share_of_2q_pct": round(tr_cz_2q_pct, 4),
            "eval_cx_share_of_2q_pct": _pct(ev_cx, ev_2q_tot, 4),
            "eval_cz_share_of_2q_pct": round(ev_cz_2q_pct, 4),
            "cz_2q_share_ratio_eval_vs_train": round(ev_cz_2q_pct / tr_cz_2q_pct, 2) if tr_cz_2q_pct > 0 else None,
            "cz_all_gate_share_ratio_eval_vs_train": round(ev_cz_all_pct / tr_cz_all_pct, 2)
            if tr_cz_all_pct > 0
            else None,
        }

        return {
            "train": tr_q,
            "eval_isolated": ev_q,
            "by_source": by_source_rows,
            "gate_inventory_comparison": gate_inv,
            "algorithm_family_comparison": alg_comp,
            "key_contrasts": key_contrasts,
        }

    def _build_quality_and_language(self) -> Dict[str, Any]:
        lang_out: Dict[str, Any] = {}
        code_out: Dict[str, Any] = {}
        nb_out: Dict[str, Any] = {}
        hyg_out: Dict[str, Any] = {}

        for split_name, sp in (("train", self.train), ("eval_isolated", self.eval_isolated)):
            tot_toks = sp.overall.est_tokens
            tot_chars = sp.overall.char_count
            lang_out[split_name] = {
                "by_natural_lang": {
                    nl: {
                        "record_count": sp.by_natural_lang_docs[nl],
                        "est_tokens": t,
                        "token_share_pct": _pct(t, tot_toks, 4),
                    }
                    for nl, t in sorted(sp.by_natural_lang_tokens.items(), key=lambda kv: (-kv[1], kv[0]))
                },
                "by_prog_lang": {
                    pl: {
                        "record_count": sp.by_prog_lang_docs[pl],
                        "est_tokens": t,
                        "token_share_pct": _pct(t, tot_toks, 4),
                    }
                    for pl, t in sorted(sp.by_prog_lang_tokens.items(), key=lambda kv: (-kv[1], kv[0]))
                },
                "declared_zh_record_count": sp.declared_zh_docs,
                "declared_zh_token_share_pct": _pct(sp.declared_zh_tokens, tot_toks, 4),
                "total_cjk_chars": sp.total_cjk_chars,
                "global_cjk_char_ratio": _ratio(sp.total_cjk_chars, tot_chars, 6),
                "docs_with_any_cjk": sp.docs_with_any_cjk,
                "docs_with_cjk_gt5pct": sp.docs_with_cjk_gt5pct,
                "tokens_in_docs_with_cjk_gt5pct": sp.tokens_cjk_gt5pct,
                "token_share_cjk_gt5pct_pct": _pct(sp.tokens_cjk_gt5pct, tot_toks, 4),
                "avg_latex_math_density": _ratio(sp.latex_density_sum, sp.latex_density_count, 5),
                "avg_code_comment_density": _ratio(sp.comment_density_sum, sp.comment_density_count, 5),
                "by_source_cjk": [
                    {
                        "source_id": sid,
                        "record_count": sacc.record_count,
                        "est_tokens": sacc.est_tokens,
                        "cjk_chars": sacc.cjk_chars,
                        "cjk_char_ratio": _ratio(sacc.cjk_chars, sacc.char_count, 6),
                        "docs_with_cjk_gt5pct": sacc.cjk_docs_gt5pct,
                        "declared_languages": sorted(sacc.declared_languages),
                    }
                    for sid, sacc in sorted(sp.by_source.items(), key=lambda kv: (-kv[1].cjk_chars, kv[0]))
                ],
            }

            tot_code_recs = sp.code_prod_docs + sp.code_test_docs
            tot_code_toks = sp.code_prod_tokens + sp.code_test_tokens
            code_sids = sorted(
                set(sp.code_src_prod_tokens.keys()) | set(sp.code_src_test_tokens.keys()),
                key=lambda s: -(sp.code_src_prod_tokens[s] + sp.code_src_test_tokens[s]),
            )
            code_out[split_name] = {
                "total_code_records": tot_code_recs,
                "total_code_tokens": tot_code_toks,
                "production_records": sp.code_prod_docs,
                "production_tokens": sp.code_prod_tokens,
                "production_token_share_pct": _pct(sp.code_prod_tokens, tot_code_toks, 4),
                "test_records": sp.code_test_docs,
                "test_tokens": sp.code_test_tokens,
                "test_token_share_pct": _pct(sp.code_test_tokens, tot_code_toks, 4),
                "by_file_ext": {
                    ext: {
                        "record_count": sp.code_ext_docs[ext],
                        "est_tokens": t,
                        "token_share_pct": _pct(t, tot_code_toks, 4),
                    }
                    for ext, t in sorted(sp.code_ext_tokens.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
                },
                "by_source_test_vs_prod": [
                    {
                        "source_id": sid,
                        "prod_records": sp.code_src_prod_docs[sid],
                        "prod_tokens": sp.code_src_prod_tokens[sid],
                        "test_records": sp.code_src_test_docs[sid],
                        "test_tokens": sp.code_src_test_tokens[sid],
                        "test_token_share_pct": _pct(
                            sp.code_src_test_tokens[sid],
                            sp.code_src_prod_tokens[sid] + sp.code_src_test_tokens[sid],
                            4,
                        ),
                    }
                    for sid in code_sids
                ],
            }

            nb_out[split_name] = {
                "notebook_records": sp.nb_records,
                "est_tokens": sp.nb_tokens,
                "total_code_cells": sp.nb_code_cells,
                "total_markdown_cells": sp.nb_markdown_cells,
                "code_to_markdown_cell_ratio": _ratio(sp.nb_code_cells, sp.nb_markdown_cells, 4),
                "total_stripped_binary_outputs": sp.nb_stripped_binaries,
                "notebooks_with_stripped_binaries": sp.nb_with_stripped,
                "by_source": dict(sorted(sp.nb_by_source.items(), key=lambda kv: (-kv[1]["record_count"], kv[0]))),
            }

            hyg_out[split_name] = {
                "mojibake_records": sp.mojibake_records,
                "secret_flagged_records": sp.secret_flagged_records,
                "pii_email_records": sp.pii_email_records,
                "total_pii_emails": sp.total_pii_emails,
                "whitespace_ratio_stats": sp.whitespace_acc.finalize(),
                "alnum_ratio_stats": sp.alnum_acc.finalize(),
                "line_count_stats": sp.line_count_acc.finalize(),
                "by_source": [
                    {
                        "source_id": sid,
                        "record_count": sacc.record_count,
                        "mojibake_records": sacc.mojibake_records,
                        "secret_flagged_records": sacc.secret_flagged_records,
                        "pii_email_records": sacc.pii_email_records,
                        "avg_whitespace_ratio": _ratio(sacc.whitespace_sum, sacc.record_count, 4),
                        "avg_alnum_ratio": _ratio(sacc.alnum_sum, sacc.record_count, 4),
                    }
                    for sid, sacc in sorted(sp.by_source.items(), key=lambda kv: (-kv[1].est_tokens, kv[0]))
                ],
            }

        return {
            "language": lang_out,
            "code_profile": code_out,
            "notebook_profile": nb_out,
            "hygiene": hyg_out,
        }

    def _build_train_eval_alignment(self) -> Dict[str, Any]:
        eval_mod = {k: b.est_tokens for k, b in self.eval_isolated.by_modality.items()}
        eval_len = {b: self.eval_isolated.len_est.get(b, 0) for b in LENGTH_BUCKET_LABELS}
        eval_dom = {k: b.est_tokens for k, b in self.eval_isolated.by_domain.items()}

        tr_mod = {k: b.est_tokens for k, b in self.train.by_modality.items()}
        tr_len = {b: self.train.len_est.get(b, 0) for b in LENGTH_BUCKET_LABELS}
        tr_dom = {k: b.est_tokens for k, b in self.train.by_domain.items()}

        all_train_vs_eval = {
            "modality": compute_jsd_and_tvd(tr_mod, eval_mod, weighting="tokens"),
            "length_bin": compute_jsd_and_tvd(tr_len, eval_len, weighting="tokens"),
            "qasm_version": compute_jsd_and_tvd(
                self.train.qasm.version_docs, self.eval_isolated.qasm.version_docs, weighting="circuits"
            ),
            "qubit_bin": compute_jsd_and_tvd(
                self.train.qasm.qubit_bucket_docs, self.eval_isolated.qasm.qubit_bucket_docs, weighting="circuits"
            ),
            "gate_family": compute_jsd_and_tvd(
                self.train.qasm.gate_family_counts, self.eval_isolated.qasm.gate_family_counts, weighting="gates"
            ),
            "algorithm_family": compute_jsd_and_tvd(
                self.train.qasm.alg_family_docs, self.eval_isolated.qasm.alg_family_docs, weighting="circuits"
            ),
            "domain": compute_jsd_and_tvd(tr_dom, eval_dom, weighting="tokens"),
        }

        tier1_vs_eval = {
            "modality": compute_jsd_and_tvd(self.train.tier1_modality_tokens, eval_mod, weighting="tokens"),
            "length_bin": compute_jsd_and_tvd(self.train.tier1_length_tokens, eval_len, weighting="tokens"),
            "qasm_version": compute_jsd_and_tvd(
                self.train.tier1_qasm_versions, self.eval_isolated.qasm.version_docs, weighting="circuits"
            ),
            "qubit_bin": compute_jsd_and_tvd(
                self.train.tier1_qubit_buckets, self.eval_isolated.qasm.qubit_bucket_docs, weighting="circuits"
            ),
            "gate_family": compute_jsd_and_tvd(
                self.train.tier1_gate_families, self.eval_isolated.qasm.gate_family_counts, weighting="gates"
            ),
            "algorithm_family": compute_jsd_and_tvd(
                self.train.tier1_alg_families, self.eval_isolated.qasm.alg_family_docs, weighting="circuits"
            ),
            "domain": compute_jsd_and_tvd(self.train.tier1_domain_tokens, eval_dom, weighting="tokens"),
        }

        summary_table: List[Dict[str, Any]] = []
        for dim in ALIGNMENT_DIMENSIONS:
            a = all_train_vs_eval[dim]
            t1 = tier1_vs_eval[dim]
            top = a["top_gaps"][0] if a["top_gaps"] else {}
            summary_table.append(
                {
                    "dimension": dim,
                    "weighting": a["weighting"],
                    "all_train_jsd": a["jsd"],
                    "all_train_tvd": a["tvd"],
                    "tier1_jsd": t1["jsd"],
                    "tier1_tvd": t1["tvd"],
                    "top_gap_key": top.get("key", ""),
                    "top_gap_train_pct": top.get("train_pct", 0.0),
                    "top_gap_eval_pct": top.get("eval_pct", 0.0),
                }
            )

        return {
            "dimensions": list(ALIGNMENT_DIMENSIONS),
            "all_train_vs_eval": all_train_vs_eval,
            "tier1_vs_eval": tier1_vs_eval,
            "summary_table": summary_table,
        }

    def _build_mixing_signals(
        self,
        *,
        train_out: Dict[str, Any],
        concentration: Dict[str, Any],
        qasm_out: Dict[str, Any],
        quality_lang: Dict[str, Any],
        alignment: Dict[str, Any],
        funnel: Dict[str, Any],
        adapter_out: Dict[str, Any],
        tokenizer_calib: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        signals: List[Dict[str, Any]] = []

        # 1. Source-level concentration
        sc = concentration["train_source_concentration"]
        if sc["n_items"] > 1:
            sev = "critical" if sc["gini"] >= 0.60 else ("high" if sc["gini"] >= 0.45 else "info")
            signals.append(
                {
                    "id": "source_concentration_gini",
                    "severity": sev,
                    "category": "concentration",
                    "title": "训练源级 Token 高度集中（长尾头部效应）",
                    "metric_name": "train_source_gini",
                    "metric_value": sc["gini"],
                    "metric_unit": "gini",
                    "detail": (
                        f"Train {sc['n_items']} 源 Gini={sc['gini']:.3f}, HHI={sc['hhi']:.4f}, "
                        f"N_eff={sc['n_eff']:.2f}; Top-3 源占 {sc['top3_token_share_pct']:.2f}% Token "
                        f"(仅占 {sc['top3_doc_share_pct']:.2f}% 文档)。"
                    ),
                    "recommendation": "配比阶段须按语义切片与源上限（cap）重加权，防止单源巨型线路垄断梯度更新。",
                }
            )

        # 2. 4K / 8K context truncation loss
        sim_tr = concentration["context_window_simulation"]["train_est"]
        if "4096" in sim_tr and sim_tr["4096"]["total_tokens"] > 0:
            drop_ret = sim_tr["4096"]["drop_overlong"]["token_retention_pct"]
            trunc_ret = sim_tr["4096"]["truncate"]["token_retention_pct"]
            overlong_pct = sim_tr["4096"]["overlong_token_pct"]
            sev = "critical" if overlong_pct >= 50.0 else ("high" if overlong_pct >= 25.0 else "medium")
            signals.append(
                {
                    "id": "context_window_4k_overlong",
                    "severity": sev,
                    "category": "chunking",
                    "title": "4K 窗口下超长文档 Token 占比极高",
                    "metric_name": "overlong_4k_token_pct",
                    "metric_value": overlong_pct,
                    "metric_unit": "pct",
                    "detail": (
                        f"4K 窗口若直接丢弃超长样本仅留存 {drop_ret:.2f}% Token，截断仅留存 {trunc_ret:.2f}%；"
                        f"需滑动切分或扩展至 32K/128K（32K 截断留存 {sim_tr['32768']['truncate']['token_retention_pct']:.2f}%）。"
                    ),
                    "recommendation": "对 >32K 巨型 OpenQASM 线路实施分层采样上限 + 结构化切片，避免整篇截断丢失尾部测量/路由结构。",
                }
            )

        # 3. F3 / Neutral-Atom bundled QASM dilution
        by_slice = train_out.get("by_semantic_slice") or {}
        na_bundled_toks = int((by_slice.get("na_bundled_circuits") or {}).get("est_tokens", 0))
        na_sdk_toks = int((by_slice.get("na_compiler_sdk_ir") or {}).get("est_tokens", 0))
        na_pulse_toks = int((by_slice.get("na_pulse_analog") or {}).get("est_tokens", 0))
        na_total = na_bundled_toks + na_sdk_toks + na_pulse_toks
        if na_total > 0:
            bundled_share = _pct(na_bundled_toks, na_total, 2)
            sev = "critical" if bundled_share >= 75.0 else ("high" if bundled_share >= 50.0 else "info")
            signals.append(
                {
                    "id": "f3_na_bundled_qasm_dilution",
                    "severity": sev,
                    "category": "slice_dilution",
                    "title": "F3 中性原子类内附带通用 QASM 线路占比过高",
                    "metric_name": "na_bundled_qasm_share_of_f3_pct",
                    "metric_value": bundled_share,
                    "metric_unit": "pct",
                    "detail": (
                        f"F3 合计 {na_total:,} est_tokens 中，附带通用 QASM 占 {bundled_share:.2f}% "
                        f"({na_bundled_toks:,})，真正中性原子编译器/SDK/IR 仅 {na_sdk_toks:,}、"
                        f"脉冲仿真 {na_pulse_toks:,}。"
                    ),
                    "recommendation": "Stage-2/Stage-3 上采样必须按 semantic_slice 而非按 source_id 粗粒度加权，单独提升 na_compiler_sdk_ir 与 na_pulse_analog 权重。",
                }
            )

        # 4. QASM Train vs Eval OOD gap (OpenQASM 2 vs 3 and cx vs cz)
        kc = qasm_out.get("key_contrasts") or {}
        if qasm_out["train"]["circuit_count"] > 0 and qasm_out["eval_isolated"]["circuit_count"] > 0:
            cz_ratio = kc.get("cz_2q_share_ratio_eval_vs_train")
            ver_jsd = alignment["all_train_vs_eval"]["qasm_version"].get("jsd")
            sev = "critical" if (ver_jsd is not None and ver_jsd >= 0.5) or (cz_ratio and cz_ratio >= 10.0) else "high"
            signals.append(
                {
                    "id": "qasm_train_eval_ood_shift",
                    "severity": sev,
                    "category": "train_eval_ood",
                    "title": "Train vs Eval QASM 版本与原生门集严重 OOD 错位",
                    "metric_name": "qasm_version_jsd",
                    "metric_value": ver_jsd if ver_jsd is not None else 0.0,
                    "metric_unit": "jsd",
                    "detail": (
                        f"Train 为 {kc['train_qasm2_pct']:.2f}% QASM2 / {kc['train_qasm3_pct']:.2f}% QASM3，"
                        f"2Q 门中 cx={kc['train_cx_share_of_2q_pct']:.2f}%, cz={kc['train_cz_share_of_2q_pct']:.2f}%；"
                        f"Eval 为 {kc['eval_qasm3_pct']:.2f}% QASM3，cz 占 2Q 门 {kc['eval_cz_share_of_2q_pct']:.2f}% "
                        f"({cz_ratio}x 倍差)。"
                    ),
                    "recommendation": "在合成增强/配比阶段引入 OpenQASM 2.0→3.0 等价转换与 {CZ, RX, RY, RZ} 中性原子原生门重基化语料。",
                }
            )

        # 5. Chinese / CJK explicit tag vs actual text gap
        tr_lang = quality_lang["language"]["train"]
        decl_zh = tr_lang["declared_zh_token_share_pct"]
        real_zh = tr_lang["token_share_cjk_gt5pct_pct"]
        if decl_zh < 1.0:
            signals.append(
                {
                    "id": "low_chinese_language_share",
                    "severity": "high",
                    "category": "language",
                    "title": "训练集中文显式占比极低且中文内容隐含在多语言代码/文档中",
                    "metric_name": "declared_zh_token_share_pct",
                    "metric_value": decl_zh,
                    "metric_unit": "pct",
                    "detail": (
                        f"显式 zh 标签仅占 {decl_zh:.4f}% Token；正文含 >5% CJK 字符文档占 {real_zh:.4f}% Token "
                        f"(全局 CJK 字符率 {tr_lang['global_cjk_char_ratio']*100:.4f}%)。"
                    ),
                    "recommendation": "若目标包含中文量子编译问答与国内万亿联合预训练，需定向补充高质量中文量子教材/API 文档或双语对齐语料。",
                }
            )

        # 6. Tier-2 arXiv reclaimable CC-BY-4.0 subset
        ax = adapter_out.get("arxiv") or {}
        ccby = (ax.get("by_license_records") or {}).get("CC-BY-4.0")
        if ccby and ccby.get("record_count", 0) > 0:
            signals.append(
                {
                    "id": "tier2_arxiv_ccby4_reclaimable",
                    "severity": "medium",
                    "category": "license_tier",
                    "title": "Tier-2 arXiv 分片内含可商用 CC-BY-4.0 论文子集",
                    "metric_name": "arxiv_ccby4_tokens",
                    "metric_value": ccby["est_tokens"],
                    "metric_unit": "est_tokens",
                    "detail": (
                        f"arxiv_quant_ph_compilation_papers 中有 {ccby['record_count']:,} 条记录 "
                        f"({ccby['est_tokens']:,} est_tokens, {ccby['token_share_pct']:.2f}%) 具备 CC-BY-4.0 许可。"
                    ),
                    "recommendation": "若仅使用商用 Tier-1 配比，可按单条 record.license=='CC-BY-4.0' 无损回捞该批论文语料。",
                }
            )

        # 7. Decontamination numeric matrix false-positive signal
        dm = funnel.get("decontamination_matrix") or {}
        if dm.get("total_matches", 0) > 0 and dm.get("numeric_matrix_heuristic_matches", 0) > 0:
            num_pct = _pct(dm["numeric_matrix_heuristic_matches"], dm["total_matches"], 2)
            signals.append(
                {
                    "id": "decontam_numeric_matrix_matches",
                    "severity": "info",
                    "category": "dedup_decontam",
                    "title": "去污染命中的纯数字矩阵 n-gram 占比统计",
                    "metric_name": "numeric_matrix_match_pct",
                    "metric_value": num_pct,
                    "metric_unit": "pct",
                    "detail": (
                        f"共隔离 {dm['total_matches']:,} 条去污染命中，其中 {dm['numeric_matrix_heuristic_matches']:,} 条 "
                        f"({num_pct:.2f}%) 证据为纯数字矩阵串（保守隔离），{dm['substantive_matches']:,} 条为实质文本/代码/线路命中。"
                    ),
                    "recommendation": "继续保持保守零泄漏原则；如需扩充 SDK 源码，可人工复核纯矩阵常量文件。",
                }
            )

        # 8. Tokenizer calibration drift
        toks_map = tokenizer_calib.get("tokenizers") or {}
        for tname, tinfo in toks_map.items():
            if tinfo.get("status") == "ok" and tinfo.get("real_to_est_ratio"):
                ratio = float(tinfo["real_to_est_ratio"])
                if abs(ratio - 1.0) >= 0.10:
                    signals.append(
                        {
                            "id": f"tokenizer_drift_{tname}",
                            "severity": "medium" if abs(ratio - 1.0) < 0.25 else "high",
                            "category": "tokenizer",
                            "title": f"{tname} 真实词元数与启发式估算存在显著换算倍率",
                            "metric_name": f"{tname}_real_to_est_ratio",
                            "metric_value": ratio,
                            "metric_unit": "ratio",
                            "detail": (
                                f"{tname} ({tinfo['mode']}) 实测 real/est = {ratio:.4f} "
                                f"(chars/token = {tinfo['chars_per_real_token']:.3f})，"
                                f"推算/实测全库真实词元 {tinfo['projected_total_real_tokens']:,}。"
                            ),
                            "recommendation": "训练 Token 预算与 Epoch 配比应直接以真实 BPE 词元（而非 est_tokens）为基准进行换算。",
                        }
                    )

        sev_rank = {"critical": 0, "high": 1, "medium": 2, "info": 3}
        signals.sort(key=lambda s: (sev_rank.get(s["severity"], 9), s["id"]))
        return signals

    def finalize(
        self,
        *,
        elapsed_seconds: float = 0.0,
        manifests_dir: Optional[Path] = None,
        tokenizer_calibration: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from ..common import PIPELINE_VERSION, utc_now_iso

        # Guard against partial/corrupted exact_tokens if primary exact tokenizer failed mid-run
        allow_exact = True
        effective_primary_exact = self.primary_exact_tokenizer
        if tokenizer_calibration is not None and self.primary_exact_tokenizer is not None:
            tok_entry = (tokenizer_calibration.get("tokenizers") or {}).get(self.primary_exact_tokenizer)
            if isinstance(tok_entry, dict) and tok_entry.get("status") != "ok":
                allow_exact = False
                effective_primary_exact = None
            elif tokenizer_calibration.get("primary_exact_tokenizer") is None and tok_entry is not None:
                allow_exact = False
                effective_primary_exact = None

        train_out = self.train.finalize_split(
            exact_tokenizer_name=effective_primary_exact,
            allow_exact=allow_exact,
        )
        eval_out = self.eval_isolated.finalize_split(
            exact_tokenizer_name=effective_primary_exact,
            allow_exact=allow_exact,
        )

        tr_t1 = self.train.by_tier_bucket.get("train_tier1_permissive")
        tr_t2 = self.train.by_tier_bucket.get("train_tier2_research")
        has_exact = allow_exact and (self.train.has_exact or self.eval_isolated.has_exact)

        overall = {
            "total_records": self.train.overall.record_count + self.eval_isolated.overall.record_count,
            "train_records": self.train.overall.record_count,
            "train_tier1_records": tr_t1.record_count if tr_t1 else 0,
            "train_tier2_records": tr_t2.record_count if tr_t2 else 0,
            "eval_isolated_records": self.eval_isolated.overall.record_count,
            "total_est_tokens": self.train.overall.est_tokens + self.eval_isolated.overall.est_tokens,
            "train_est_tokens": self.train.overall.est_tokens,
            "train_tier1_est_tokens": tr_t1.est_tokens if tr_t1 else 0,
            "train_tier2_est_tokens": tr_t2.est_tokens if tr_t2 else 0,
            "eval_isolated_est_tokens": self.eval_isolated.overall.est_tokens,
            "total_exact_tokens": (
                self.train.overall.exact_tokens + self.eval_isolated.overall.exact_tokens if has_exact else None
            ),
            "train_exact_tokens": self.train.overall.exact_tokens if (allow_exact and self.train.has_exact) else None,
            "train_tier1_exact_tokens": (
                tr_t1.exact_tokens if (allow_exact and tr_t1 and tr_t1.has_exact) else (0 if has_exact else None)
            ),
            "train_tier2_exact_tokens": (
                tr_t2.exact_tokens if (allow_exact and tr_t2 and tr_t2.has_exact) else (0 if has_exact else None)
            ),
            "eval_isolated_exact_tokens": (
                self.eval_isolated.overall.exact_tokens if (allow_exact and self.eval_isolated.has_exact) else None
            ),
            "total_chars": self.train.overall.char_count + self.eval_isolated.overall.char_count,
            "total_utf8_bytes": self.train.overall.utf8_bytes + self.eval_isolated.overall.utf8_bytes,
            "total_file_bytes": self.train.overall.file_bytes + self.eval_isolated.overall.file_bytes,
            "train_source_count": len(self.train.by_source),
            "eval_source_count": len(self.eval_isolated.by_source),
            "total_source_count": len(self.train.by_source) + len(self.eval_isolated.by_source),
        }

        # Concentration & context-window chunking simulation
        tr_src_vals = [s.est_tokens for s in self.train.by_source.values()]
        tr_src_docs = [s.record_count for s in self.train.by_source.values()]
        ev_src_vals = [s.est_tokens for s in self.eval_isolated.by_source.values()]
        ev_src_docs = [s.record_count for s in self.eval_isolated.by_source.values()]

        tr_src_conc_exact = None
        if allow_exact and self.train.has_exact:
            tr_src_conc_exact = compute_concentration_profile(
                [s.exact_tokens for s in self.train.by_source.values()],
                tr_src_docs,
            )

        top100_sorted = sorted(self._top_heap, key=lambda x: (-x[0], x[1]))
        long_tail_top100 = [
            {
                "rank": rank,
                **item[2],
                **({} if allow_exact else {"exact_tokens": None}),
            }
            for rank, item in enumerate(top100_sorted, start=1)
        ]

        concentration_and_chunking = {
            "train_source_concentration": compute_concentration_profile(tr_src_vals, tr_src_docs),
            "train_doc_concentration": compute_concentration_profile(self.train.overall.est_acc.values_list()),
            "eval_source_concentration": compute_concentration_profile(ev_src_vals, ev_src_docs),
            "eval_doc_concentration": compute_concentration_profile(self.eval_isolated.overall.est_acc.values_list()),
            "train_source_concentration_exact": tr_src_conc_exact,
            "context_window_simulation": {
                "train_est": self.train.sim_est.finalize(),
                "eval_est": self.eval_isolated.sim_est.finalize(),
                "train_exact": self.train.sim_exact.finalize() if (allow_exact and self.train.has_exact) else None,
                "eval_exact": self.eval_isolated.sim_exact.finalize()
                if (allow_exact and self.eval_isolated.has_exact)
                else None,
            },
            "long_tail_top100": long_tail_top100,
        }

        cross_tabs = self._build_cross_tabs(allow_exact=allow_exact)
        qasm_deep_dive = self._build_qasm_deep_dive(allow_exact=allow_exact)
        adapter_breakdowns = self.adapters.finalize()
        quality_and_language = self._build_quality_and_language()
        train_eval_alignment = self._build_train_eval_alignment()
        funnel = build_funnel_report(
            manifests_dir,
            final_train_sources=train_out["by_source"],
            final_eval_sources=eval_out["by_source"],
        )

        tok_calib = tokenizer_calibration or {
            "available": False,
            "primary_exact_tokenizer": None,
            "sample_fraction": 0.1,
            "sample_seed": 42,
            "tokenizers": {},
        }

        mixing_signals = self._build_mixing_signals(
            train_out=train_out,
            concentration=concentration_and_chunking,
            qasm_out=qasm_deep_dive,
            quality_lang=quality_and_language,
            alignment=train_eval_alignment,
            funnel=funnel,
            adapter_out=adapter_breakdowns,
            tokenizer_calib=tok_calib,
        )

        meta = {
            "report_type": "ai4s_distribution_report",
            "analytics_schema_version": ANALYTICS_SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "stage": self.stage,
            "generated_at": utc_now_iso(),
            "workspace": str(self.workspace) if self.workspace else None,
            "catalog_path": str(self.catalog_path) if self.catalog_path else None,
            "shards_scanned": self.train_shards + self.eval_shards,
            "train_shards": self.train_shards,
            "eval_shards": self.eval_shards,
            "elapsed_seconds": round(float(elapsed_seconds), 3),
            "primary_exact_tokenizer": effective_primary_exact if has_exact else None,
            "length_bucket_labels": list(LENGTH_BUCKET_LABELS),
            "context_window_targets": list(CONTEXT_WINDOW_TARGETS),
            "qubit_bucket_labels": list(QUBIT_BUCKET_LABELS),
            "gate_family_order": list(GATE_FAMILY_ORDER),
            "semantic_slice_order": list(SEMANTIC_SLICE_ORDER),
        }

        return {
            "meta": meta,
            "overall": overall,
            "funnel": funnel,
            "train": train_out,
            "eval_isolated": eval_out,
            "cross_tabs": cross_tabs,
            "qasm_deep_dive": qasm_deep_dive,
            "adapter_breakdowns": adapter_breakdowns,
            "quality_and_language": quality_and_language,
            "concentration_and_chunking": concentration_and_chunking,
            "train_eval_alignment": train_eval_alignment,
            "tokenizer_calibration": tok_calib,
            "mixing_signals": mixing_signals,
        }
