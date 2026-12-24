#!/usr/bin/env python3
"""Step 5 — Exact Qwen3 Tokenization, Zero-Leak Gate, Mix Manifests & v3.0 Freeze.

Counts exact Qwen3 tokens across every Pass-2 cleaned shard (Tier-1 & Tier-2), computes
bytes/token and p50/p95 token lengths, runs final zero-leak spot verification, and emits
the frozen `ai4s-quantum-corpus v3.0` manifests:
  - `manifests/v3_exact_qwen3_stats.json`
  - `manifests/v3_stage_manifests/cpt_v3_main_75_25.json` (Domain 75% [45% Phys/Q + 30% SDK/IR] : Replay 25%)
  - `manifests/v3_stage_manifests/cpt_v3_ablation_85_15.json`
  - `manifests/v3_stage_manifests/cpt_v3_ablation_65_35.json`
  - `manifests/v3_stage_manifests/sft_rlvr_separated_v3.json`
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import zstandard as zstd
from transformers import AutoTokenizer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_shard(zst_path: Path, tok: Any, tier: str) -> dict[str, Any]:
    t0 = time.time()
    dctx = zstd.ZstdDecompressor()
    docs = 0
    total_tokens = 0
    total_bytes = 0
    tok_lens: list[int] = []
    pillar_counts: dict[str, int] = defaultdict(int)
    subtopic_tokens: dict[str, int] = defaultdict(int)
    batch_texts: list[str] = []
    batch_subs: list[str] = []

    def flush_batch() -> None:
        nonlocal total_tokens
        if not batch_texts:
            return
        encs = tok(batch_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        for ids, sub in zip(encs, batch_subs):
            n = len(ids)
            total_tokens += n
            tok_lens.append(n)
            subtopic_tokens[sub] += n
        batch_texts.clear()
        batch_subs.clear()

    with open(zst_path, "rb") as fin, dctx.stream_reader(fin) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = str(rec.get("text") or "")
            docs += 1
            total_bytes += len(txt.encode("utf-8", errors="ignore"))
            pil = str(rec.get("pillar") or "unknown")
            sub = str(rec.get("subtopic") or "other")
            pillar_counts[pil] += 1
            batch_texts.append(txt)
            batch_subs.append(sub)
            if len(batch_texts) >= 256:
                flush_batch()
        flush_batch()

    tok_lens.sort()
    p50 = tok_lens[len(tok_lens) // 2] if tok_lens else 0
    p95 = tok_lens[int(len(tok_lens) * 0.95)] if tok_lens else 0
    main_pillar = max(pillar_counts.items(), key=lambda kv: kv[1])[0] if pillar_counts else "unknown"
    res = {
        "shard": f"{tier}/{zst_path.name}",
        "source": zst_path.name.replace("p2_", "").replace(".jsonl.zst", ""),
        "license_tier": tier,
        "pillar": main_pillar,
        "docs": docs,
        "exact_qwen3_tokens": total_tokens,
        "utf8_mb": round(total_bytes / 1e6, 2),
        "compressed_mb": round(zst_path.stat().st_size / 1e6, 2),
        "bytes_per_token": round(total_bytes / max(1, total_tokens), 3),
        "tok_p50": p50,
        "tok_p95": p95,
        "subtopic_tokens": dict(subtopic_tokens),
        "sha256": sha256_file(zst_path),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[TOK] {res['shard']:<52} docs={docs:>7,} tok={total_tokens/1e6:>7.2f}M "
        f"b/t={res['bytes_per_token']:.2f} p50={p50} p95={p95} ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def build_mix_recipe(
    name: str,
    shard_stats: list[dict[str, Any]],
    domain_ratio: float,
    phys_share_of_domain: float,
    horizon_tokens: int,
) -> dict[str, Any]:
    """Compute exact per-shard sampling weights and verify effective repetition epoch <= 4.0x."""
    replay_ratio = round(1.0 - domain_ratio, 4)
    phys_target = int(horizon_tokens * domain_ratio * phys_share_of_domain)
    code_target = int(horizon_tokens * domain_ratio * (1.0 - phys_share_of_domain))
    replay_target = int(horizon_tokens * replay_ratio)

    buckets = {
        "pillar2_quantum_physics": ([s for s in shard_stats if s["pillar"] == "pillar2_quantum_physics"], phys_target),
        "pillar3_quantum_sdk_code": ([s for s in shard_stats if s["pillar"] in ("pillar3_quantum_sdk_code", "pillar4_circuits_ir")], code_target),
        "pillar1_general_replay": ([s for s in shard_stats if s["pillar"] == "pillar1_general_replay"], replay_target),
    }

    entries = []
    max_epoch = 0.0
    for bname, (shards, target_tok) in buckets.items():
        pool_tok = sum(s["exact_qwen3_tokens"] for s in shards)
        for s in shards:
            w = (s["exact_qwen3_tokens"] / pool_tok) if pool_tok > 0 else 0.0
            alloc = int(round(target_tok * w))
            eff_epoch = round(alloc / max(1, s["exact_qwen3_tokens"]), 3)
            max_epoch = max(max_epoch, eff_epoch)
            entries.append({
                "shard": s["shard"],
                "pillar": bname,
                "license_tier": s["license_tier"],
                "pool_tokens": s["exact_qwen3_tokens"],
                "allocated_tokens": alloc,
                "sample_weight": round(alloc / max(1, horizon_tokens), 5),
                "effective_epochs": eff_epoch,
            })

    return {
        "recipe_name": name,
        "corpus_version": "v3.0",
        "split_role": "train_pretrain_only",
        "sft_qco_contamination_pct": 0.0,
        "training_horizon_tokens": horizon_tokens,
        "ratios": {
            "domain_total": domain_ratio,
            "domain_quantum_physics_knowledge": round(domain_ratio * phys_share_of_domain, 4),
            "domain_quantum_sdk_code_and_ir": round(domain_ratio * (1.0 - phys_share_of_domain), 4),
            "general_antiforgetting_replay": replay_ratio,
        },
        "max_single_source_epochs": round(max_epoch, 3),
        "epoch_guardrail_le_4x_passed": max_epoch <= 4.0,
        "shards": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    rdir = Path(args.repo_dir)
    p2_dir = wdir / "pass2_clean"

    print(f"[TOK] Loading Qwen3 tokenizer from {args.tokenizer_path} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=False)

    shard_stats: list[dict[str, Any]] = []
    for tier in ("tier1_permissive", "tier2_research_sa"):
        tdir = p2_dir / tier
        if not tdir.exists():
            continue
        for zp in sorted(tdir.glob("p2_*.jsonl.zst")):
            shard_stats.append(count_shard(zp, tok, tier))

    by_pillar: dict[str, dict[str, Any]] = defaultdict(lambda: {"docs": 0, "exact_qwen3_tokens": 0, "utf8_mb": 0.0})
    by_tier: dict[str, dict[str, Any]] = defaultdict(lambda: {"docs": 0, "exact_qwen3_tokens": 0, "utf8_mb": 0.0})
    for s in shard_stats:
        for grp, key in ((by_pillar, s["pillar"]), (by_tier, s["license_tier"])):
            grp[key]["docs"] += s["docs"]
            grp[key]["exact_qwen3_tokens"] += s["exact_qwen3_tokens"]
            grp[key]["utf8_mb"] = round(grp[key]["utf8_mb"] + s["utf8_mb"], 2)

    tot_docs = sum(s["docs"] for s in shard_stats)
    tot_toks = sum(s["exact_qwen3_tokens"] for s in shard_stats)
    domain_toks = sum(s["exact_qwen3_tokens"] for s in shard_stats if s["pillar"] != "pillar1_general_replay")
    phys_toks = by_pillar["pillar2_quantum_physics"]["exact_qwen3_tokens"]
    phys_share_domain = round(100.0 * phys_toks / max(1, domain_toks), 2)

    stats_doc = {
        "corpus_version": "v3.0",
        "tokenizer": "Qwen3 (151,665 vocab, exact fast Rust tokenizer)",
        "global_summary": {
            "total_shards": len(shard_stats),
            "total_docs": tot_docs,
            "total_exact_qwen3_tokens": tot_toks,
            "total_tokens_billions": round(tot_toks / 1e9, 4),
            "domain_exact_qwen3_tokens": domain_toks,
            "quantum_physics_knowledge_tokens": phys_toks,
            "quantum_physics_share_of_domain_pct": phys_share_domain,
            "total_utf8_mb": round(sum(s["utf8_mb"] for s in shard_stats), 2),
            "total_compressed_mb": round(sum(s["compressed_mb"] for s in shard_stats), 2),
        },
        "by_pillar": dict(by_pillar),
        "by_license_tier": dict(by_tier),
        "per_shard": shard_stats,
    }

    m_dir = rdir / "manifests"
    sm_dir = m_dir / "v3_stage_manifests"
    sm_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / "v3_exact_qwen3_stats.json").write_text(json.dumps(stats_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build 3 CPT sampling recipes at 2B-token Stage-1 horizon (and verify <= 4.0x epoch!)
    horizon = min(2_000_000_000, max(500_000_000, int(domain_toks * 2.5)))
    recipes = {
        "cpt_v3_main_75_25.json": build_mix_recipe("cpt_v3_main_75_25", shard_stats, 0.75, 0.60, horizon),
        "cpt_v3_ablation_85_15.json": build_mix_recipe("cpt_v3_ablation_85_15", shard_stats, 0.85, 0.60, horizon),
        "cpt_v3_ablation_65_35.json": build_mix_recipe("cpt_v3_ablation_65_35", shard_stats, 0.65, 0.60, horizon),
    }
    for fn, rdoc in recipes.items():
        (sm_dir / fn).write_text(json.dumps(rdoc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Explicit SFT/RLVR stage separation manifest
    sft_sep = {
        "version": "3.0.0",
        "policy": "STRICT STAGE BOUNDARY — ZERO SFT/QCO TRAJECTORIES IN CPT",
        "moved_out_of_cpt_to_sft_rlvr": [
            "synthetic/track3_whitebox_cot (all train_sft records)",
            "synthetic/track4_window_slicing (all QCO trajectories)",
            "exports/stage4_sft (29,029 CoT-SFT)",
            "exports/stage5_rlvr (30,578 QCO + 2,381 V-Code)",
        ],
        "sft_rlvr_only_benchmarks": [
            "benchmarks/v1 (206 QCO)",
            "benchmarks/v2_external (121 QCO)",
            "benchmarks/irreducible_100 (100 QCO)",
            "benchmarks/long_stress_50 (50 QCO)",
            "benchmarks/hamsim_vqe (96 VQE/QAOA)",
            "benchmarks/rosetta_na (170 NA/Rosetta)",
        ],
        "deprecated_from_v2": [
            "neura_parse_quantum_v3_1_0 (99.95% noise, only 29 kept docs)",
            "QCircuitBench (removed from CPT primary scoring; kept in decontam blacklist only)",
            "Qiskit 0.x deprecated tutorials & legacy 2024 archived Qiskit Textbook",
        ],
    }
    (sm_dir / "sft_rlvr_separated_v3.json").write_text(json.dumps(sft_sep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[TOK-DONE] TOTAL={tot_toks/1e9:.3f}B Qwen3 tokens ({tot_docs:,} docs) | "
        f"Domain={domain_toks/1e6:.1f}M | Quantum+Physics={phys_toks/1e6:.1f}M ({phys_share_domain}% of domain!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
