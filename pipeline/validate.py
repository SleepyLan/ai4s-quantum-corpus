"""End-to-end streaming corpus validator and distribution statistics generator for AI4S corpora.

Verifies (streaming shard-by-shard so 200K+ corpora never spike RAM):
- Unified record schema compliance (pure Python stdlib, zero external deps required)
- Non-empty valid UTF-8 text & SHA256 content integrity
- Mandatory license & provenance manifests
- Zero duplicate record IDs across all splits
- Strict split isolation (train buckets vs eval_isolated + F6 benchmark guard on all shards)
- Zero NA-CompBench H01 (`qwalk`) holdout records in any training bucket
- Tier-1 permissive license compliance for `train_tier1_permissive/`
- Zero train <-> eval benchmark contamination
- File-level SHA256 checksums matching provenance.json

Emits:
- manifests/validation_report.json
- manifests/corpus_stats.json (including `by_tier_bucket`, ready for mixing ratios)
- manifests/checksums.sha256
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .common import (
    MODALITIES,
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    SPLIT_ROLES,
    atomic_write_json,
    atomic_write_text,
    classify_license_tier,
    find_record_files,
    iter_jsonl,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from .dedup_decontam import ContaminationIndex, TRAIN_SPLIT_BUCKETS
from .source_adapters import PROTECTED_EVAL_BENCHMARK_TOKENS

_RE_ID = re.compile(r"^[a-zA-Z0-9._:-]{8,160}$")
_RE_SOURCE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RE_SEMVER = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_RE_QWALK = re.compile(r"qwalk", re.IGNORECASE)

REQUIRED_TOP_LEVEL_FIELDS: Tuple[str, ...] = (
    "id",
    "source_id",
    "source_name",
    "split_role",
    "domain",
    "subdomain",
    "modality",
    "language",
    "license",
    "stage_tag",
    "text",
    "structured",
    "char_count",
    "est_tokens",
    "sha256",
    "quality_signals",
    "lineage",
)

ALLOWED_TOP_LEVEL_FIELDS: Set[str] = set(REQUIRED_TOP_LEVEL_FIELDS) | {"schema_version"}

REQUIRED_QUALITY_FIELDS: Tuple[str, ...] = (
    "line_count",
    "whitespace_ratio",
    "alnum_ratio",
    "has_mojibake",
    "has_secret_match",
    "pii_email_count",
)

REQUIRED_LINEAGE_FIELDS: Tuple[str, ...] = (
    "source_url",
    "source_path",
    "commit",
    "fetched_at",
)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_record_schema(
    record: Any,
    *,
    strict_license: bool = False,
) -> Tuple[List[str], List[str]]:
    """Validate a single corpus record against schemas/record_schema.json rules.

    Returns `(errors, warnings)`.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(record, dict):
        return ["record_not_object"], warnings

    for field_name in REQUIRED_TOP_LEVEL_FIELDS:
        if field_name not in record:
            errors.append(f"missing_required_field:{field_name}")
    extra_keys = set(record.keys()) - ALLOWED_TOP_LEVEL_FIELDS
    if extra_keys:
        errors.append(f"unexpected_top_level_fields:{','.join(sorted(extra_keys))}")

    if "schema_version" in record:
        sv = record["schema_version"]
        if not isinstance(sv, str) or not _RE_SEMVER.match(sv):
            errors.append("invalid_schema_version")

    rid = record.get("id")
    if not isinstance(rid, str) or not _RE_ID.match(rid):
        errors.append("invalid_id")

    sid = record.get("source_id")
    if not isinstance(sid, str) or not _RE_SOURCE_ID.match(sid):
        errors.append("invalid_source_id")

    for sfield in ("source_name", "domain", "subdomain", "language", "license", "stage_tag"):
        val = record.get(sfield)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"empty_or_invalid_string:{sfield}")

    lic = record.get("license")
    if isinstance(lic, str) and lic.strip().upper() in ("UNKNOWN", "UNSPECIFIED", "NONE"):
        msg = f"unknown_license:{sid}:{rid}"
        if strict_license:
            errors.append(msg)
        else:
            warnings.append(msg)

    if record.get("split_role") not in SPLIT_ROLES:
        errors.append(f"invalid_split_role:{record.get('split_role')!r}")
    if record.get("modality") not in MODALITIES:
        errors.append(f"invalid_modality:{record.get('modality')!r}")

    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        errors.append("empty_or_non_string_text")
    else:
        if "\x00" in text:
            errors.append("nul_byte_in_text")
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            errors.append("invalid_utf8_text")

        cc = record.get("char_count")
        if not _is_int(cc) or cc < 1 or cc != len(text):
            errors.append(f"char_count_mismatch:expected={len(text)},got={cc!r}")

        digest = record.get("sha256")
        if not isinstance(digest, str) or not _RE_SHA256.match(digest):
            errors.append("invalid_sha256_format")
        else:
            expected_sha = sha256_text(text)
            if digest != expected_sha:
                errors.append("sha256_content_mismatch")

    est_tokens = record.get("est_tokens")
    if not _is_int(est_tokens) or est_tokens < 1:
        errors.append(f"invalid_est_tokens:{est_tokens!r}")

    structured = record.get("structured")
    if structured is not None and not isinstance(structured, dict):
        errors.append("structured_must_be_object_or_null")

    qs = record.get("quality_signals")
    if not isinstance(qs, dict):
        errors.append("quality_signals_not_object")
    else:
        for qf in REQUIRED_QUALITY_FIELDS:
            if qf not in qs:
                errors.append(f"missing_quality_signal:{qf}")
        if "line_count" in qs and (not _is_int(qs["line_count"]) or qs["line_count"] < 1):
            errors.append("invalid_quality_signal:line_count")
        for rfield in ("whitespace_ratio", "alnum_ratio"):
            if rfield in qs:
                rv = qs[rfield]
                if not _is_num(rv) or rv < 0 or rv > 1:
                    errors.append(f"invalid_quality_signal:{rfield}")
        for bfield in ("has_mojibake", "has_secret_match"):
            if bfield in qs and not isinstance(qs[bfield], bool):
                errors.append(f"invalid_quality_signal:{bfield}")
        if "pii_email_count" in qs and (not _is_int(qs["pii_email_count"]) or qs["pii_email_count"] < 0):
            errors.append("invalid_quality_signal:pii_email_count")

    lin = record.get("lineage")
    if not isinstance(lin, dict):
        errors.append("lineage_not_object")
    else:
        for lf in REQUIRED_LINEAGE_FIELDS:
            if lf not in lin:
                errors.append(f"missing_lineage_field:{lf}")
        for req_str in ("source_url", "source_path", "fetched_at"):
            val = lin.get(req_str)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"empty_lineage_field:{req_str}")
        commit = lin.get("commit")
        if commit is not None and not isinstance(commit, str):
            errors.append("invalid_lineage_commit")
        raw_sha = lin.get("raw_sha256")
        if raw_sha is not None and (not isinstance(raw_sha, str) or not _RE_SHA256.match(raw_sha)):
            errors.append("invalid_lineage_raw_sha256")

    return errors, warnings


_QWALK_CHECKED_SOURCES: Set[str] = {
    "mqt_bench",
    "nwqbench",
    "feynman_circuits",
    "mnisq_circuits",
    "quspect_arxiv_circuits",
}


def _is_qwalk_holdout_record(rec: Dict[str, Any]) -> bool:
    """Detect NA-CompBench H01 (`qwalk`) leakage in training circuit corpora without false-triggering compiler code tests."""
    modality = str(rec.get("modality") or "")
    sid = str(rec.get("source_id") or "").lower().replace("-", "_")
    if modality != "circuit_qasm" and sid not in _QWALK_CHECKED_SOURCES:
        return False
    lin = rec.get("lineage") or {}
    if _RE_QWALK.search(str(lin.get("source_path") or "")):
        return True
    qs = rec.get("quality_signals") or {}
    am = qs.get("adapter_meta") or {}
    if _RE_QWALK.search(str(am.get("algorithm_family") or "")):
        return True
    if modality == "circuit_qasm":
        head = "\n".join(str(rec.get("text") or "").splitlines()[:30])
        if _RE_QWALK.search(head):
            return True
    return False


def _percentile(sorted_vals: Sequence[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    if len(sorted_vals) == 1:
        return int(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return int(sorted_vals[int(k)])
    return int(round(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)))


class _BucketAccumulator:
    """Streaming accumulator for counts, bytes, and bounded-memory token percentiles."""

    def __init__(
        self,
        extra_meta: Optional[Dict[str, Any]] = None,
        *,
        max_reservoir: int = 50000,
        seed: int = 42,
    ) -> None:
        self.record_count: int = 0
        self.char_count: int = 0
        self.utf8_bytes: int = 0
        self.file_bytes: int = 0
        self.est_tokens: int = 0
        self.max_tokens: int = 0
        self._max_reservoir = max_reservoir
        self._rng = random.Random(seed)
        self.token_samples: List[int] = []
        self.extra_meta: Dict[str, Any] = dict(extra_meta or {})

    def add(self, rec: Dict[str, Any]) -> None:
        self.record_count += 1
        text = rec.get("text") or ""
        cc = int(rec.get("char_count", len(text)))
        toks = int(rec.get("est_tokens", 0))
        self.char_count += cc
        self.utf8_bytes += len(text.encode("utf-8"))
        self.est_tokens += toks
        if toks > self.max_tokens:
            self.max_tokens = toks
        if len(self.token_samples) < self._max_reservoir:
            self.token_samples.append(toks)
        else:
            j = self._rng.randrange(self.record_count)
            if j < self._max_reservoir:
                self.token_samples[j] = toks

    def finalize(self, total_records: int, total_tokens: int) -> Dict[str, Any]:
        sorted_toks = sorted(self.token_samples)
        out: Dict[str, Any] = dict(self.extra_meta)
        out.update(
            {
                "record_count": self.record_count,
                "char_count": self.char_count,
                "utf8_bytes": self.utf8_bytes,
                "file_bytes": self.file_bytes,
                "est_tokens": self.est_tokens,
                "doc_share_pct": round(100.0 * self.record_count / max(1, total_records), 4),
                "token_share_pct": round(100.0 * self.est_tokens / max(1, total_tokens), 4),
                "avg_tokens_per_doc": round(self.est_tokens / max(1, self.record_count), 2),
                "p50_tokens": _percentile(sorted_toks, 50.0),
                "p95_tokens": _percentile(sorted_toks, 95.0),
                "max_tokens": self.max_tokens,
            }
        )
        return out


class StreamingGroupStats:
    """Incrementally aggregates corpus statistics for one split group without retaining records."""

    def __init__(self) -> None:
        self.overall = _BucketAccumulator()
        self.dims: Dict[str, Dict[str, _BucketAccumulator]] = {
            "by_source": {},
            "by_tier_bucket": {},
            "by_split_role": {},
            "by_domain": {},
            "by_subdomain": {},
            "by_modality": {},
            "by_language": {},
            "by_license": {},
            "by_stage_tag": {},
        }
        self.file_bytes_by_source: Dict[str, int] = defaultdict(int)
        self.file_bytes_by_bucket: Dict[str, int] = defaultdict(int)
        self.source_modality_tokens: Dict[str, Counter[str]] = defaultdict(Counter)
        self.source_license_tokens: Dict[str, Counter[str]] = defaultdict(Counter)
        self.mojibake_count = 0
        self.secret_flagged = 0
        self.pii_email_docs = 0
        self.qasm_circuits = 0
        self.qasm_idle_circuits = 0
        self.qasm_qubits_sum = 0
        self.qasm_max_qubits = 0
        self.qasm_total_gates = 0
        self.qasm_two_qubit_gates = 0
        self.qasm_gate_counter: Counter[str] = Counter()

    def add_file_bytes(self, source_id: str, tier_bucket: str, byte_size: int) -> None:
        self.file_bytes_by_source[source_id] += byte_size
        self.file_bytes_by_bucket[tier_bucket] += byte_size

    def add_record(self, r: Dict[str, Any], *, tier_bucket: str = "train") -> None:
        self.overall.add(r)
        sid = str(r.get("source_id") or "unknown")
        if sid not in self.dims["by_source"]:
            self.dims["by_source"][sid] = _BucketAccumulator(
                extra_meta={
                    "source_name": r.get("source_name"),
                    "split_role": r.get("split_role"),
                    "tier_bucket": tier_bucket,
                    "domain": r.get("domain"),
                    "subdomain": r.get("subdomain"),
                    "modality": r.get("modality"),
                    "license": r.get("license"),
                    "stage_tag": r.get("stage_tag"),
                }
            )
        self.dims["by_source"][sid].add(r)
        rec_tokens = int(r.get("est_tokens", 0))
        self.source_modality_tokens[sid][str(r.get("modality") or "unknown")] += rec_tokens
        self.source_license_tokens[sid][str(r.get("license") or "UNKNOWN")] += rec_tokens

        if tier_bucket not in self.dims["by_tier_bucket"]:
            self.dims["by_tier_bucket"][tier_bucket] = _BucketAccumulator()
        self.dims["by_tier_bucket"][tier_bucket].add(r)

        for dim_key, field_name in (
            ("by_split_role", "split_role"),
            ("by_domain", "domain"),
            ("by_subdomain", "subdomain"),
            ("by_modality", "modality"),
            ("by_language", "language"),
            ("by_license", "license"),
            ("by_stage_tag", "stage_tag"),
        ):
            val = str(r.get(field_name) or "unknown")
            if val not in self.dims[dim_key]:
                self.dims[dim_key][val] = _BucketAccumulator()
            self.dims[dim_key][val].add(r)

        qs = r.get("quality_signals") or {}
        if qs.get("has_mojibake"):
            self.mojibake_count += 1
        if qs.get("has_secret_match"):
            self.secret_flagged += 1
        if int(qs.get("pii_email_count") or 0) > 0:
            self.pii_email_docs += 1

        qm = qs.get("qasm_meta")
        if isinstance(qm, dict):
            self.qasm_circuits += 1
            if qm.get("has_idle_qubits"):
                self.qasm_idle_circuits += 1
            nq = int(qm.get("num_qubits") or 0)
            self.qasm_qubits_sum += nq
            self.qasm_max_qubits = max(self.qasm_max_qubits, nq)
            self.qasm_total_gates += int(qm.get("total_gates") or 0)
            self.qasm_two_qubit_gates += int(qm.get("two_qubit_gates") or 0)
            for gname, gcnt in (qm.get("gate_counts") or {}).items():
                self.qasm_gate_counter[str(gname)] += int(gcnt)

    def finalize(self) -> Dict[str, Any]:
        for sid, acc in self.dims["by_source"].items():
            acc.file_bytes = self.file_bytes_by_source.get(sid, 0)
            mod_counts = self.source_modality_tokens.get(sid)
            if mod_counts:
                sorted_mods = sorted(mod_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                acc.extra_meta["modality"] = sorted_mods[0][0]
                acc.extra_meta["modalities"] = dict(sorted_mods)
            lic_counts = self.source_license_tokens.get(sid)
            if lic_counts:
                sorted_lics = sorted(lic_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                acc.extra_meta["license"] = sorted_lics[0][0]
                acc.extra_meta["licenses"] = dict(sorted_lics)
        for bkt, acc in self.dims["by_tier_bucket"].items():
            acc.file_bytes = self.file_bytes_by_bucket.get(bkt, 0)

        total_rec = self.overall.record_count
        total_toks = self.overall.est_tokens
        total_file_bytes = sum(self.file_bytes_by_source.values())
        self.overall.file_bytes = total_file_bytes

        out_dims: Dict[str, Dict[str, Any]] = {}
        for dim_key, bucket_map in self.dims.items():
            out_dims[dim_key] = {
                k: acc.finalize(total_rec, total_toks)
                for k, acc in sorted(bucket_map.items(), key=lambda kv: (-kv[1].est_tokens, kv[0]))
            }

        ov = self.overall.finalize(total_rec, total_toks)
        return {
            "summary": {
                "record_count": ov["record_count"],
                "char_count": ov["char_count"],
                "utf8_bytes": ov["utf8_bytes"],
                "file_bytes": ov["file_bytes"],
                "est_tokens": ov["est_tokens"],
                "avg_tokens_per_doc": ov["avg_tokens_per_doc"],
                "p50_tokens": ov["p50_tokens"],
                "p95_tokens": ov["p95_tokens"],
                "max_tokens": ov["max_tokens"],
            },
            "distributions": out_dims,
            "quality_telemetry": {
                "mojibake_flagged_records": self.mojibake_count,
                "secret_flagged_records": self.secret_flagged,
                "pii_email_records": self.pii_email_docs,
                "qasm_stats": {
                    "circuit_count": self.qasm_circuits,
                    "idle_qubit_circuits": self.qasm_idle_circuits,
                    "idle_qubit_rate": round(self.qasm_idle_circuits / max(1, self.qasm_circuits), 4)
                    if self.qasm_circuits
                    else 0.0,
                    "avg_qubits": round(self.qasm_qubits_sum / max(1, self.qasm_circuits), 2)
                    if self.qasm_circuits
                    else 0.0,
                    "max_qubits": self.qasm_max_qubits,
                    "total_gates": self.qasm_total_gates,
                    "total_two_qubit_gates": self.qasm_two_qubit_gates,
                    "top_gates": dict(self.qasm_gate_counter.most_common(20)),
                },
            },
        }


def compute_corpus_stats(
    train_records: Sequence[Dict[str, Any]],
    eval_records: Sequence[Dict[str, Any]],
    *,
    file_bytes_by_source: Optional[Dict[str, int]] = None,
    stage: str = "final",
) -> Dict[str, Any]:
    """Produce comprehensive corpus_stats.json from in-memory record sequences."""
    file_bytes_by_source = file_bytes_by_source or {}
    train_agg = StreamingGroupStats()
    eval_agg = StreamingGroupStats()
    for r in train_records:
        train_agg.add_record(r, tier_bucket="train")
    for r in eval_records:
        eval_agg.add_record(r, tier_bucket="eval_isolated")
    for sid, b in file_bytes_by_source.items():
        if sid in train_agg.dims["by_source"]:
            train_agg.add_file_bytes(sid, "train", b)
        elif sid in eval_agg.dims["by_source"]:
            eval_agg.add_file_bytes(sid, "eval_isolated", b)
    return _assemble_stats_report(train_agg, eval_agg, stage=stage)


def _assemble_stats_report(
    train_stats: StreamingGroupStats,
    eval_stats: StreamingGroupStats,
    *,
    stage: str,
) -> Dict[str, Any]:
    t_final = train_stats.finalize()
    e_final = eval_stats.finalize()
    return {
        "report_type": "ai4s_corpus_stats",
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "stage": stage,
        "generated_at": utc_now_iso(),
        "train": t_final,
        "eval_isolated": e_final,
        "overall": {
            "total_records": t_final["summary"]["record_count"] + e_final["summary"]["record_count"],
            "train_records": t_final["summary"]["record_count"],
            "eval_isolated_records": e_final["summary"]["record_count"],
            "train_est_tokens": t_final["summary"]["est_tokens"],
            "eval_isolated_est_tokens": e_final["summary"]["est_tokens"],
            "train_utf8_bytes": t_final["summary"]["utf8_bytes"],
            "eval_isolated_utf8_bytes": e_final["summary"]["utf8_bytes"],
        },
    }


def validate_workspace(
    workspace: Path,
    *,
    stage: str = "final",
    strict_license: bool = False,
    check_contamination: bool = True,
    ngram_size: int = 13,
    min_ngram_hits: int = 1,
    require_non_empty_train: bool = False,
) -> Dict[str, Any]:
    """Run full streaming end-to-end validation and emit validation_report, corpus_stats, checksums."""
    workspace = Path(workspace).expanduser().resolve()
    stage_dir = workspace / stage
    eval_dir = stage_dir / "eval_isolated"
    manifests_dir = workspace / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    errors: List[str] = []
    warnings: List[str] = []
    checksum_lines: List[str] = []
    seen_ids: Set[str] = set()

    train_stats = StreamingGroupStats()
    eval_stats = StreamingGroupStats()
    verified_files = 0
    provenance_manifests_checked = 0
    contamination_hits: List[Dict[str, Any]] = []
    contam_index: Optional[ContaminationIndex] = (
        ContaminationIndex(ngram_size=ngram_size, min_ngram_hits=min_ngram_hits) if check_contamination else None
    )

    def _validate_one_record(
        rec: Dict[str, Any],
        *,
        rel_str: str,
        line_no: int,
        expected_eval: bool,
        tier_bucket: str,
    ) -> None:
        rec_errs, rec_warns = validate_record_schema(rec, strict_license=strict_license)
        for re_err in rec_errs:
            errors.append(f"schema_error:{rel_str}:{line_no}:{re_err}")
        if len(warnings) < 500:
            warnings.extend(rec_warns)

        rid = rec.get("id")
        if isinstance(rid, str):
            if rid in seen_ids:
                errors.append(f"duplicate_record_id:{rid}:{rel_str}:{line_no}")
            else:
                seen_ids.add(rid)

        role = rec.get("split_role")
        if expected_eval and role != "eval_only_isolated":
            errors.append(f"split_isolation_violation:non_eval_in_eval_dir:{rid}:{role}")
        if not expected_eval and role == "eval_only_isolated":
            errors.append(f"split_isolation_violation:eval_in_train_dir:{rid}:{rel_str}")

        if not expected_eval:
            # 1. Protected F6 benchmark check on ALL training shards (including orphan shards!)
            sid_low = str(rec.get("source_id") or "").lower()
            for btok in PROTECTED_EVAL_BENCHMARK_TOKENS:
                if btok in sid_low:
                    errors.append(f"split_isolation_violation:protected_f6_in_train_dir:{sid_low}:{rid}")
                    break

            # 2. Strict NA-CompBench H01 (`qwalk`) holdout check
            if _is_qwalk_holdout_record(rec):
                errors.append(f"holdout_qwalk_violation:{sid_low}:{rid}:{rel_str}")

            # 3. Strict Tier-1 permissive license check inside train_tier1_permissive/
            if tier_bucket == "train_tier1_permissive":
                lic = str(rec.get("license") or "UNKNOWN")
                if classify_license_tier(lic) != "tier1_permissive":
                    errors.append(f"tier1_license_violation:{sid_low}:{rid}:{lic}")

            # 4. Streaming contamination check against indexed eval_isolated
            if contam_index is not None and contam_index.eval_record_count > 0:
                hit = contam_index.check_train_record(rec)
                if hit is not None:
                    hit_d = hit.to_dict()
                    if len(contamination_hits) < 1000:
                        contamination_hits.append(hit_d)
                    errors.append(
                        f"train_eval_contamination:{hit.train_source_id}:{hit.train_record_id}"
                        f"->eval={','.join(hit.matched_eval_sources)}({','.join(hit.match_types)})"
                    )

            train_stats.add_record(rec, tier_bucket=tier_bucket)
        else:
            if contam_index is not None:
                contam_index.add_eval_record(rec)
            eval_stats.add_record(rec, tier_bucket="eval_isolated")

    def _scan_split(split_root: Path, *, expected_eval: bool, tier_bucket: str) -> None:
        nonlocal verified_files, provenance_manifests_checked
        if not split_root.exists():
            return

        source_dirs = [d for d in sorted(split_root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
        shards = find_record_files(split_root)
        shard_set = {s.resolve() for s in shards}
        checked_shards: Set[Path] = set()
        target_stats = eval_stats if expected_eval else train_stats

        for sdir in source_dirs:
            prov_path = sdir / "provenance.json"
            if not prov_path.is_file():
                errors.append(f"missing_provenance_manifest:{prov_path.relative_to(workspace).as_posix()}")
            else:
                provenance_manifests_checked += 1
                try:
                    prov = json.loads(prov_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    errors.append(f"corrupt_provenance_manifest:{prov_path}:{exc}")
                    prov = {}
                for fentry in prov.get("files") or []:
                    fname = fentry.get("filename")
                    expected_sha = fentry.get("sha256")
                    expected_cnt = fentry.get("record_count")
                    if not fname:
                        continue
                    fpath = sdir / fname
                    if not fpath.is_file():
                        errors.append(f"missing_shard_from_provenance:{fpath.relative_to(workspace).as_posix()}")
                        continue
                    actual_sha = sha256_file(fpath)
                    rel_str = fpath.relative_to(workspace).as_posix()
                    checksum_lines.append(f"{actual_sha}  {rel_str}")
                    verified_files += 1
                    checked_shards.add(fpath.resolve())
                    if expected_sha and actual_sha != expected_sha:
                        errors.append(
                            f"checksum_mismatch:{rel_str}:expected={expected_sha},actual={actual_sha}"
                        )
                    target_stats.add_file_bytes(sdir.name, tier_bucket, fpath.stat().st_size)

                    shard_rec_count = 0
                    try:
                        for line_no, rec in iter_jsonl(fpath):
                            shard_rec_count += 1
                            _validate_one_record(
                                rec,
                                rel_str=rel_str,
                                line_no=line_no,
                                expected_eval=expected_eval,
                                tier_bucket=tier_bucket,
                            )
                    except Exception as exc:
                        errors.append(f"jsonl_parse_error:{rel_str}:{exc}")
                        continue

                    if expected_cnt is not None and shard_rec_count != int(expected_cnt):
                        errors.append(
                            f"record_count_mismatch:{rel_str}:expected={expected_cnt},actual={shard_rec_count}"
                        )

        # Validate orphan JSONL shards with ALL identical isolation, qwalk, license & contamination checks!
        for orphan in sorted(shard_set - checked_shards):
            rel_str = orphan.relative_to(workspace).as_posix()
            errors.append(f"untracked_shard_missing_from_provenance:{rel_str}")
            actual_sha = sha256_file(orphan)
            checksum_lines.append(f"{actual_sha}  {rel_str}")
            target_stats.add_file_bytes(orphan.parent.name, tier_bucket, orphan.stat().st_size)
            try:
                for line_no, rec in iter_jsonl(orphan):
                    _validate_one_record(
                        rec,
                        rel_str=rel_str,
                        line_no=line_no,
                        expected_eval=expected_eval,
                        tier_bucket=tier_bucket,
                    )
            except Exception as exc:
                errors.append(f"jsonl_parse_error:{rel_str}:{exc}")

    # Step 1: Scan eval_isolated FIRST so ContaminationIndex is populated before streaming train shards!
    _scan_split(eval_dir, expected_eval=True, tier_bucket="eval_isolated")

    # Fallback: if stage didn't mirror eval_isolated, still index cleaned/eval_isolated for contamination verification
    if contam_index is not None and contam_index.eval_record_count == 0:
        cleaned_eval_dir = workspace / "cleaned" / "eval_isolated"
        if cleaned_eval_dir.exists():
            for shard in find_record_files(cleaned_eval_dir):
                for _, rec in iter_jsonl(shard):
                    contam_index.add_eval_record(rec)

    # Step 2: Stream-validate all training buckets (`train`, `train_tier1_permissive`, `train_tier2_research`)
    for train_bucket in TRAIN_SPLIT_BUCKETS:
        _scan_split(stage_dir / train_bucket, expected_eval=False, tier_bucket=train_bucket)

    if require_non_empty_train and train_stats.overall.record_count == 0:
        errors.append("empty_train_corpus")

    stats = _assemble_stats_report(train_stats, eval_stats, stage=stage)
    stats_path = manifests_dir / "corpus_stats.json"
    atomic_write_json(stats_path, stats)

    checksums_path = manifests_dir / "checksums.sha256"
    atomic_write_text(checksums_path, "\n".join(sorted(checksum_lines)) + ("\n" if checksum_lines else ""))

    passed = len(errors) == 0
    validation_report: Dict[str, Any] = {
        "report_type": "ai4s_validation_report",
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "stage": stage,
        "generated_at": utc_now_iso(),
        "passed": passed,
        "checks": {
            "schema_compliance": not any(e.startswith("schema_error:") for e in errors),
            "utf8_and_non_empty_text": not any(
                "empty_or_non_string_text" in e or "invalid_utf8" in e or "nul_byte" in e for e in errors
            ),
            "license_and_provenance": not any(
                "provenance" in e or "unknown_license" in e or "lineage" in e for e in errors
            ),
            "tier1_license_compliance": not any(e.startswith("tier1_license_violation:") for e in errors),
            "zero_holdout_qwalk": not any(e.startswith("holdout_qwalk_violation:") for e in errors),
            "zero_duplicate_ids": not any(e.startswith("duplicate_record_id:") for e in errors),
            "split_isolation": not any(e.startswith("split_isolation_violation:") for e in errors),
            "zero_train_eval_contamination": not any(e.startswith("train_eval_contamination:") for e in errors),
            "file_sha256_checksums": not any(e.startswith("checksum_mismatch:") for e in errors),
        },
        "counts": {
            "train_records": train_stats.overall.record_count,
            "eval_isolated_records": eval_stats.overall.record_count,
            "unique_ids": len(seen_ids),
            "provenance_manifests_checked": provenance_manifests_checked,
            "verified_files": verified_files,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "contamination_hits": len(contamination_hits),
        },
        "artifacts": {
            "corpus_stats": str(stats_path),
            "checksums_sha256": str(checksums_path),
        },
        "contamination_hits": contamination_hits,
        "errors": errors[:500],
        "warnings": warnings[:200],
    }

    report_path = manifests_dir / "validation_report.json"
    atomic_write_json(report_path, validation_report)
    return validation_report
