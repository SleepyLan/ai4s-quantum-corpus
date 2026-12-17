"""V2.2 Pure-Research Multi-Stage Packaging, Exact Qwen3 Calibration, Checksumming & Manifest Generator.

Scans `<v2-root>/base/`, `<v2-root>/synthetic/`, `<v2-root>/synthetic_ablation/`, and
`<v2-root>/quarantine_v2/` (quarantine for integrity checksumming ONLY — strictly excluded
from all training manifests!), loads exact Qwen3 tokenizer counts from
`<v2-root>/manifests/v2_exact_qwen3_stats.json` when available, enforces literature-grounded
repetition/epoch ceilings (Muennighoff et al., 2023; Scaling Domain Data Repetition, 2026),
anti-collapse real/synthetic floors (COLM 2024; ICLR 2025), late-introduction replay ratios
(D-CPT Law, 2024; CMU Midtraining, 2025; Abbes et al., 2025; NVIDIA Priming, 2026), and
cross-stage snowball replay (Meta LLM Compiler, 2024).

Policy (V2.2): Pure Scientific Research Unified Mode is the default (`include_tier2=True`,
`emit_vendor=False`). Tier-1 and Tier-2 research shards unify cleanly across CPT Stages 1–3,
Stage 4 SFT, and Stage 5 RLVR while keeping every single shard strictly `<= 4.0×` cumulative
effective epochs. Commercial `vendor_trillion_*` manifests are opt-in via `--emit-vendor`.

Emits deterministic, ready-to-train JSON manifests under `<v2-root>/manifests/stage_manifests/`:

1. `stage1_cpt_domain.json`              — CPT Stage 1 DAPT (8K, 70% domain + 30% Scheme-B replay, incl. Track 2)
2. `stage2_cpt_na_opt.json`              — CPT Stage 2 TAPT (16K, 75% domain + 25% Scheme-B replay, F3-A peak + S1 snowball)
3. `stage3_cpt_anneal.json`              — CPT Stage 3 WSD Decay (32K, 75% domain + 25% Scheme-B replay, S1/S2 snowball + capped >32K)
4. `stage4_sft_cot.json`                 — Compact verifiable CoT-SFT (`split_role == "train_sft"` filter + 15% replay, unified Tier-1+2)
5. `stage5_rlvr_prompts.json`            — Unified 3-phase reducible RLVR prompt pool (`r_copy=0.0` Fixed MaxRL)
6. `ablation_track6_llm_prose.json`      — Isolated Track 6 LLM prose A/B toggle (`default_enabled=False`, when Track 6 shard present)
7. [Opt-in `--emit-vendor`] `vendor_trillion_tier1_pure.json` & `vendor_trillion_midtrain_decay.json` (strict Tier-1, 0% replay)

Plus:
- `<v2-root>/manifests/checksums.sha256` covering ALL `.jsonl*` shards under `<v2-root>/{base,synthetic*,quarantine_v2}`
- `<v2-root>/manifests/v2_package_summary.json` (incl. cumulative Stages 1-3 epoch & anti-collapse audit)

CLI:
    python3 -m pipeline.v2_packager --v2-root <path> [--tier1-only] [--emit-vendor] [--include-track6] [--exact-stats-path <json>]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .common import (
    SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_text,
    classify_license_tier,
    find_record_files,
    iter_jsonl,
    sha256_file,
    utc_now_iso,
)

V2_PACKAGER_VERSION = "2.3.1"

VENDOR_MANIFEST_FILENAMES: Tuple[str, ...] = (
    "vendor_trillion_tier1_pure.json",
    "vendor_trillion_midtrain_decay.json",
)

# Fallback modality calibration multipliers (used ONLY when exact Qwen3 stats JSON is absent)
QWEN3_CALIBRATION_MULTIPLIERS: Dict[str, float] = {
    "circuit_qasm": 1.9761,
    "structured_data": 1.9475,
    "qa_benchmark": 1.8971,
    "paper_latex": 1.1200,
    "code": 1.0500,
    "notebook": 1.0488,
    "doc_markdown": 1.0241,
}

# Reference quantum-domain token budgets for self-trained 1.7B-8B CPT (55.9% S1 / 29.4% S2 / 14.7% S3)
# Total: 295M quantum domain + 113.6M general/ZH replay = 408.6M total CPT tokens.
# Every single shard stays <= 4.0x cumulative effective epochs across Stages 1+2+3 (Muennighoff guardrail).
STAGE_REF_DOMAIN_TOKEN_BUDGETS: Dict[str, int] = {
    "stage1_cpt_domain": 160_000_000,
    "stage2_cpt_na_opt": 90_000_000,
    "stage3_cpt_anneal": 45_000_000,
}

# ---------------------------------------------------------------------------
# Literature-grounded exact-token upsampling factors per (tier, bucket_id)
# ---------------------------------------------------------------------------

# Vendor Route 1: Full Tier-1 Non-LLM Joint Pre-training (Real ~49.8% / VerifiedSyn ~50.2%, 0% LLM)
VENDOR_PRETRAIN_UPSAMPLING: Dict[str, float] = {
    "f2_compilers_sdk_code": 1.70,
    "f3a_neutral_atom_core": 3.00,
    "f3b_neutral_atom_pulse": 2.00,
    "f5_docs_papers_formal": 2.00,
    "arxiv_quant_ph_ccby4": 2.00,
    "f4_verifiers_simulators": 1.85,
    "f1_circuits_alg": 1.25,
    "f1_hamiltonians_variational": 0.65,  # Calibrated on exact Qwen3 tokens (~11.1% vs old 25.8%)
    "f1_circuits_routing_qml": 0.20,      # QUEKO strictly <=0.5%
    "long_context_circuits": 0.12,        # >32K QASM strictly <=4.5% (ProLong/Fu 2024)
    "track1_rosetta": 1.15,
    "track2_algebra": 1.80,
    "track3_causal_cot": 1.80,
    "track4_windowed_perturb": 1.15,
    "track5_crossmodal_zh": 2.00,
    "track6_llm_prose": 0.50,             # Only used if caller explicitly passes --include-track6
}
# Backward-compatible alias
VENDOR_UPSAMPLING_FACTORS: Dict[str, float] = VENDOR_PRETRAIN_UPSAMPLING

# Vendor Route 2: High-Density Tier-1 Non-LLM Mid-training / Reasoning Decay Drop
VENDOR_MIDTRAIN_UPSAMPLING: Dict[str, float] = {
    "track3_causal_cot": 2.00,
    "track2_algebra": 1.80,
    "track4_windowed_perturb": 1.20,
    "track5_crossmodal_zh": 2.00,
    "track1_rosetta": 0.70,
    "f2_compilers_sdk_code": 1.10,
    "f3a_neutral_atom_core": 2.80,
    "f5_docs_papers_formal": 2.20,
    "arxiv_quant_ph_ccby4": 2.00,
    "f4_verifiers_simulators": 1.80,
    "f1_circuits_alg": 0.90,
}

# Stage 1 CPT (DAPT Broad Base, 8K, 70% domain + 30% replay)
# Keys support `"tier:bucket_id"` with fallback to `"bucket_id"`.
# V2.2 calibrated for shrunk `f3b` (-17% ZAC timing logs), cleaned arXiv/docs, and expanded Track 5E-5G
# so every shard stays strictly <= 4.0x cumulative epochs in both unified pure-research and --tier1-only modes.
_STAGE1_UPSAMPLING: Dict[str, float] = {
    "tier1_permissive:f2_compilers_sdk_code": 1.65,
    "tier1_permissive:f1_hamiltonians_variational": 0.45,
    "tier1_permissive:f1_circuits_alg": 1.35,
    "tier1_permissive:f1_circuits_routing_qml": 0.25,     # QUEKO ~0.9% domain
    "tier1_permissive:f5_docs_papers_formal": 1.40,
    "tier1_permissive:f3a_neutral_atom_core": 0.85,       # Preserve repetition budget for Stage 2/3 peak (<=3.65x cum)
    "tier1_permissive:f4_verifiers_simulators": 1.40,
    "tier1_permissive:arxiv_quant_ph_ccby4": 1.50,
    "tier1_permissive:f3b_neutral_atom_pulse": 1.20,      # V2.2 safe margin after ZAC timing-log quarantine (~3.0x cum)
    "tier2_research:f5_docs_papers_formal": 1.35,         # QC StackExchange (unified pure-research real backbone)
    "tier2_research:arxiv_quant_ph_research": 1.40,       # arXiv quant-ph research papers
    "tier2_research:f1_hamiltonians_variational": 1.00,   # PennyLane Datasets
    "tier2_research:f1_circuits_routing_qml": 0.022,      # MNISQ (55.25M exact) strictly <=1.1% domain
    "tier1_permissive:track1_rosetta": 1.10,
    "tier1_permissive:track2_algebra": 0.85,              # Early Clifford+T/CZ axioms in Stage 1!
    "tier1_permissive:track5_crossmodal_zh": 1.10,        # Calibrated for 5E/5F/5G growth while keeping real >=41-67%
    "tier1_permissive:track6_llm_prose": 0.60,            # Only if --include-track6; safe <=1.0x epoch
}

# Stage 2 CPT (TAPT Neutral-Atom & Optimization Mid-training, 16K, 75% domain + 25% replay)
# Includes >=20% Stage-1 snowball replay (Meta LLM Compiler 2024; NVIDIA Priming 2026) & Real >=40% domain.
_STAGE2_UPSAMPLING: Dict[str, float] = {
    "tier1_permissive:f3a_neutral_atom_core": 2.60,       # Peak Neutral-Atom focus!
    "tier1_permissive:f3b_neutral_atom_pulse": 1.85,      # V2.2 safe margin after ZAC timing-log quarantine
    "tier1_permissive:f4_verifiers_simulators": 1.45,
    "tier1_permissive:f2_compilers_sdk_code": 0.85,       # Stage-1 snowball replay
    "tier1_permissive:f1_circuits_alg": 0.90,             # Stage-1 snowball replay
    "tier1_permissive:f1_hamiltonians_variational": 0.30,
    "tier1_permissive:f5_docs_papers_formal": 1.10,
    "tier1_permissive:arxiv_quant_ph_ccby4": 0.95,
    "tier2_research:f5_docs_papers_formal": 0.95,         # QC StackExchange (unified pure-research)
    "tier2_research:arxiv_quant_ph_research": 0.90,       # arXiv research papers
    "tier2_research:f1_hamiltonians_variational": 0.70,
    "tier1_permissive:track1_rosetta": 0.75,
    "tier1_permissive:track2_algebra": 1.40,
    "tier1_permissive:track3_causal_cot": 1.35,
    "tier1_permissive:track4_windowed_perturb": 1.00,
    "tier1_permissive:track5_crossmodal_zh": 1.10,        # Absorbs 5E/5F/5G expansion without collapsing real backbone
    "tier1_permissive:track6_llm_prose": 0.50,
}

# Stage 3 CPT (WSD Cosine Annealing / Decay, 32K, 75% domain + 25% replay)
# Concentrates compact CoT + axioms + docs/Lean4 + F3-A + >=17% Stage-1/2 snowball + capped >32K circuits.
_STAGE3_UPSAMPLING: Dict[str, float] = {
    "tier1_permissive:track3_causal_cot": 1.45,           # Primary high-density CoT target (~20% domain)
    "tier1_permissive:track2_algebra": 1.10,
    "tier1_permissive:track4_windowed_perturb": 0.75,
    "tier1_permissive:track5_crossmodal_zh": 0.95,        # Balanced 5A-5G representation in WSD decay
    "tier1_permissive:track1_rosetta": 0.25,              # Snowball replay
    "tier1_permissive:f3a_neutral_atom_core": 1.10,       # Final NA core polish (guarantees <=3.65x cum unified / <=3.93x T1)
    "tier1_permissive:f5_docs_papers_formal": 1.35,       # OpenQASM3 spec / Qiskit 2.x / Lean 4
    "tier1_permissive:arxiv_quant_ph_ccby4": 1.10,
    "tier2_research:f5_docs_papers_formal": 1.05,         # QC StackExchange
    "tier2_research:arxiv_quant_ph_research": 0.95,       # arXiv research papers
    "tier1_permissive:f2_compilers_sdk_code": 0.38,       # Stage-1/2 snowball replay (protects SDK APIs)
    "tier1_permissive:f4_verifiers_simulators": 0.55,     # Stage-1/2 snowball replay
    "tier1_permissive:f1_circuits_alg": 0.40,             # Stage-1/2 snowball replay
    "tier1_permissive:long_context_circuits": 0.055,      # ProLong 32K strictly <=4.5% domain (3.3% total)
    "tier1_permissive:track6_llm_prose": 0.50,
}

# Stage 4 CoT-SFT (domain_ratio = 0.85 + 0.15 general reasoning/IFEval replay; strictly `split_role == "train_sft"`)
_STAGE4_SFT_WEIGHTS: Dict[str, float] = {
    "track3_causal_cot": 0.33,
    "track2_algebra": 0.19,
    "track4_windowed_perturb": 0.20,
    "track5_crossmodal_zh": 0.20,
    "track1_rosetta": 0.08,
}

# Stage 5 RLVR (Fixed MaxRL, r_copy=0.0, irreducible fixed points excluded)
_STAGE5_RLVR_WEIGHTS: Dict[str, float] = {
    "track4_windowed_perturb": 0.45,
    "track3_causal_cot": 0.25,
    "track2_algebra": 0.15,
    "track5_crossmodal_zh": 0.10,
    "f1_circuits_alg": 0.05,
}

# Literature & Notion CPT Handbook grounding references attached to manifests
_LITERATURE_REFERENCES: Dict[str, List[str]] = {
    "replay_and_late_intro": [
        "D-CPT Law (Que et al., NeurIPS 2024, arXiv:2406.01375): finite-domain sweet spot ~73% domain + 27% general",
        "Midtraining Bridges Pretraining and Posttraining Distributions (Liu et al., CMU 2025, arXiv:2510.14865): mature base = extreme late intro, avoid 80-100% pure domain",
        "Revisiting Replay and Gradient Alignment for CPT (Abbes et al., Mila/IBM CoLLAs 2025, arXiv:2508.01908): optimal large-shift replay 15-25%",
        "Priming Base Models for Agentic Post-Training (NVIDIA Nemotron 3.5, 2026, arXiv:2610.22019): 20% pretraining replay holds benchmarks within +-1.2 pts",
        "Qwen2.5-Coder (arXiv:2409.12186) & DeepSeek-Coder-V2 (arXiv:2406.11931): 60-70% domain + 20-30% general + 10% math",
    ],
    "repetition_and_anti_collapse": [
        "Scaling Data-Constrained Language Models (Muennighoff et al., NeurIPS 2023, arXiv:2305.16264): <=4 effective epochs guardrail",
        "Scaling Domain Data Repetition (Tsinghua/ByteDance, 2026, arXiv:2608.14071) & Stanford Repetition Peak (arXiv:2606.24998)",
        "Is Model Collapse Inevitable? Accumulating Real and Synthetic Data (Gerstgrasser et al., COLM 2024, arXiv:2404.01413): keep real backbone >=40-50%",
        "Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification (ICLR 2025, arXiv:2406.07515): deterministic verifier-gated synthesis",
    ],
    "curriculum_snowball_and_decay": [
        "Meta Large Language Model Compiler (arXiv:2407.02524): 85% new stage + 15% snowball prior-stage replay",
        "SmolLM2 (arXiv:2502.02737), OLMo 2 Dolmino (2025), Mosaic 'Does your data spark joy?' (arXiv:2406.03476): save scarce high-value gems for late mid-training/decay",
        "Beyond Random Sampling: Curriculum Learning (Zhang et al., EACL 2026, arXiv:2506.11300): 15% intra-stage easy->hard warmup then 85% random shuffle",
        "ProLong (Princeton, ACL 2025, arXiv:2410.02660) & 128K Context Data Engineering (Fu et al., ICML 2024, arXiv:2402.10171): cap >32K circuits <=5% blended with short text",
        "Perplexity-Aware Data Scaling Law / DOS (Ant Group/ZJU, 2025, arXiv:2512.21515): control format variance on hard QASM/code",
    ],
}

_SATURATION_PLASTICITY_TELEMETRY: Dict[str, Any] = {
    "source": "Notion: 大模型预训练/中训练「饱和度与可塑性」监控指标手册 (arXiv:2503.19206, 2603.27164, 2605.11978)",
    "fast_10min_checkpoint_checks": [
        "gaussian_perturbation_delta_L (1% layer weight noise sharpness probe)",
        "hidden_state_effective_rank_RankMe (representation collapse monitor)",
        "output_softmax_entropy + target_domain_Pass@1_vs_Pass@16 (RLVR exploration headroom)",
    ],
    "stage_transition_checks": [
        "per_domain_generative_eval_curves (avoid PPL-vs-generation rank inversion)",
        "mini_probe_sft_1k_5k (plasticity gain vs general anchor drop)",
    ],
}


def normalize_rlvr_phase(raw_bucket: Optional[str], *, n_gates: Optional[int] = None) -> Optional[str]:
    """Unify heterogeneous gate-count bucket labels into canonical RLVR curriculum phases.

    Phase 0 (`1..19g`) isolates short algebraic axioms so `phase1_easy_20_60g` strictly contains
    20–60g optimization circuits without trivial `<10g` axiom dilution.
    """
    if n_gates is not None and n_gates > 0:
        if n_gates < 20:
            return "phase0_axioms_lt20g"
        if n_gates <= 60:
            return "phase1_easy_20_60g"
        if n_gates <= 120:
            return "phase2_medium_60_120g"
        return "phase3_hard_xl_120g_plus"
    if not raw_bucket:
        return None
    b = raw_bucket.strip().lower()
    if b in ("g1_20", "clifford_t_algebra", "phase0_axioms", "phase0_axioms_lt20g"):
        return "phase0_axioms_lt20g"
    if b in ("easy_20_60g", "g21_60", "phase1_easy", "phase1_easy_20_60g"):
        return "phase1_easy_20_60g"
    if b in ("medium_60_120g", "60-100g", "g61_120", "phase2_medium", "phase2_medium_60_120g"):
        return "phase2_medium_60_120g"
    if b in ("hard_120_240g", "100-160g", "160-240g", "xl_gt240g", "g121_240", "g241_1000", "g1001_plus", "phase3_hard_xl", "phase3_hard_xl_120g_plus"):
        return "phase3_hard_xl_120g_plus"
    if b in ("qiskit_2x_execution", "code_execution"):
        return "code_execution_qiskit2"
    return None


@dataclass
class ShardInfo:
    relative_path: str
    abs_path: Path
    category: str
    bucket_id: str
    tier: str  # tier1_permissive | tier2_research | eval_isolated | quarantine
    record_count: int = 0
    est_tokens: int = 0
    exact_qwen3_est_tokens: int = 0
    exact_qwen3_tokens: Optional[int] = None
    byte_size: int = 0
    sha256: str = ""
    all_tier1_permissive: bool = True
    has_eval_split_role: bool = False
    is_llm_synthetic: bool = False
    irreducible_certificate_count: int = 0
    by_modality: Dict[str, Dict[str, int]] = field(default_factory=dict)
    by_split_role: Dict[str, Dict[str, int]] = field(default_factory=dict)
    by_license: Dict[str, int] = field(default_factory=dict)
    qasm_difficulty: Dict[str, int] = field(default_factory=dict)
    qasm_features: Dict[str, int] = field(default_factory=dict)
    rlvr_difficulty_buckets: Dict[str, int] = field(default_factory=dict)
    rlvr_unified_phases: Dict[str, int] = field(default_factory=dict)

    @property
    def effective_qwen3_tokens(self) -> int:
        if self.exact_qwen3_tokens is not None and self.exact_qwen3_tokens > 0:
            return self.exact_qwen3_tokens
        return max(1, self.exact_qwen3_est_tokens)

    @property
    def is_synthetic_track(self) -> bool:
        return self.category.startswith("synthetic_")

    def to_manifest_entry(
        self,
        *,
        weight: Optional[float] = None,
        upsampling_factor: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "path": self.relative_path,
            "category": self.category,
            "bucket_id": self.bucket_id,
            "tier": self.tier,
            "record_count": self.record_count,
            "est_tokens": self.est_tokens,
            "exact_qwen3_est_tokens": self.exact_qwen3_est_tokens,
            "exact_qwen3_tokens": self.effective_qwen3_tokens,
            "token_calibrated_exact": self.exact_qwen3_tokens is not None,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "all_tier1_permissive": self.all_tier1_permissive,
            "is_llm_synthetic": self.is_llm_synthetic,
            "licenses": dict(sorted(self.by_license.items())),
            "modalities": dict(sorted(self.by_modality.items())),
            "split_roles": dict(sorted(self.by_split_role.items())),
        }
        if weight is not None:
            entry["target_weight"] = round(weight, 6)
        if upsampling_factor is not None:
            entry["upsampling_factor"] = round(upsampling_factor, 4)
        if extra:
            entry.update(extra)
        return entry


def _strip_jsonl_suffix(name: str) -> str:
    low = name.lower()
    for suf in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


def _classify_shard_path(rel_posix: str) -> Tuple[str, str, str, bool]:
    """Classify a shard's relative POSIX path into `(category, bucket_id, tier, is_llm_synthetic)`."""
    parts = rel_posix.split("/")
    low = rel_posix.lower()
    stem = _strip_jsonl_suffix(parts[-1]).lower()

    if parts[0] == "quarantine_v2" or "quarantine" in parts[0].lower():
        return "quarantine", stem, "quarantine", False

    if parts[0] == "base":
        sub = parts[1].lower() if len(parts) > 1 else ""
        if sub == "eval_isolated":
            return "base_eval_isolated", stem, "eval_isolated", False
        if sub == "eval_isolated_stress":
            return "base_eval_stress", stem, "eval_isolated", False
        if sub == "long_context_circuits":
            tier = "tier2_research" if "tier2" in stem else "tier1_permissive"
            cat = "base_long_context_tier2" if tier == "tier2_research" else "base_long_context_tier1"
            return cat, "long_context_circuits", tier, False
        if sub == "train_tier2_research":
            return "base_tier2", stem, "tier2_research", False
        if sub == "train_tier1_permissive":
            return "base_tier1", stem, "tier1_permissive", False
        return "base_other", stem, "tier2_research", False

    if parts[0] == "synthetic_ablation" or "track6" in low or "llm_prose" in low:
        return "synthetic_track6_ablation", "track6_llm_prose", "tier1_permissive", True

    if parts[0] == "synthetic":
        if re.search(r"track[_-]?1\b|rosetta", low):
            return "synthetic_track1", "track1_rosetta", "tier1_permissive", False
        if re.search(r"track[_-]?2\b|algebra|axiom", low):
            return "synthetic_track2", "track2_algebra", "tier1_permissive", False
        if re.search(r"track[_-]?3\b|causal|rewrite|cot", low):
            return "synthetic_track3", "track3_causal_cot", "tier1_permissive", False
        if re.search(r"track[_-]?4\b|window|slic|perturb", low):
            return "synthetic_track4", "track4_windowed_perturb", "tier1_permissive", False
        if re.search(r"track[_-]?5\b|crossmodal|migration|knowledge", low):
            return "synthetic_track5", "track5_crossmodal_zh", "tier1_permissive", False
        return "synthetic_other", stem, "tier1_permissive", False

    return "other", stem, "tier2_research", False


def _load_exact_qwen3_token_map(
    v2_root: Path,
    exact_stats_path: Optional[Path] = None,
) -> Tuple[Dict[str, int], Dict[str, int], Optional[str]]:
    """Load exact Qwen3 tokenizer counts from `v2_exact_qwen3_stats.json` if available."""
    cand = exact_stats_path or (v2_root / "manifests" / "v2_exact_qwen3_stats.json")
    if not cand.is_file():
        return {}, {}, None
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}, None

    by_path: Dict[str, int] = {}
    by_tier_bucket: Dict[str, int] = {}

    per_shard = data.get("per_shard")
    if isinstance(per_shard, list):
        for item in per_shard:
            if isinstance(item, dict) and item.get("path") and item.get("exact_qwen3_tokens") is not None:
                by_path[str(item["path"])] = int(item["exact_qwen3_tokens"])
    elif isinstance(per_shard, dict):
        for relp, item in per_shard.items():
            if isinstance(item, dict) and item.get("exact_qwen3_tokens") is not None:
                by_path[str(relp)] = int(item["exact_qwen3_tokens"])

    by_bucket = data.get("by_bucket")
    if isinstance(by_bucket, dict):
        for k, item in by_bucket.items():
            if isinstance(item, dict) and item.get("exact_qwen3_tokens") is not None:
                by_tier_bucket[str(k)] = int(item["exact_qwen3_tokens"])

    src_label = cand.relative_to(v2_root).as_posix() if cand.is_relative_to(v2_root) else str(cand)
    return by_path, by_tier_bucket, src_label


def inspect_shard(
    v2_root: Path,
    shard_path: Path,
    *,
    exact_by_path: Optional[Dict[str, int]] = None,
    exact_by_tier_bucket: Optional[Dict[str, int]] = None,
) -> ShardInfo:
    """Stream-scan a single `.jsonl.zst`/`.jsonl.gz`/`.jsonl` shard for exact stats & checksum."""
    rel_posix = shard_path.relative_to(v2_root).as_posix()
    category, bucket_id, tier, is_llm_syn = _classify_shard_path(rel_posix)

    info = ShardInfo(
        relative_path=rel_posix,
        abs_path=shard_path,
        category=category,
        bucket_id=bucket_id,
        tier=tier,
        byte_size=shard_path.stat().st_size,
        sha256=sha256_file(shard_path),
        is_llm_synthetic=is_llm_syn,
    )

    by_mod: Dict[str, Dict[str, int]] = {}
    by_role: Dict[str, Dict[str, int]] = {}
    by_lic: Counter[str] = Counter()
    qasm_diff: Counter[str] = Counter()
    qasm_feat: Counter[str] = Counter()
    rlvr_diff: Counter[str] = Counter()
    rlvr_phases: Counter[str] = Counter()
    qwen3_exact_float = 0.0

    for _, rec in iter_jsonl(shard_path):
        info.record_count += 1
        toks = int(rec.get("est_tokens") or 0)
        info.est_tokens += toks

        mod = str(rec.get("modality") or "doc_markdown")
        qwen3_exact_float += toks * QWEN3_CALIBRATION_MULTIPLIERS.get(mod, 1.05)

        m_entry = by_mod.setdefault(mod, {"records": 0, "est_tokens": 0})
        m_entry["records"] += 1
        m_entry["est_tokens"] += toks

        role = str(rec.get("split_role") or "train_pretrain")
        r_entry = by_role.setdefault(role, {"records": 0, "est_tokens": 0})
        r_entry["records"] += 1
        r_entry["est_tokens"] += toks
        if role == "eval_only_isolated":
            info.has_eval_split_role = True

        lic = str(rec.get("license") or "UNKNOWN")
        by_lic[lic] += 1
        if classify_license_tier(lic) != "tier1_permissive":
            info.all_tier1_permissive = False

        lin = rec.get("lineage") or {}
        if lin.get("is_llm_synthetic") is True:
            info.is_llm_synthetic = True

        qs = rec.get("quality_signals") or {}
        st = rec.get("structured") if isinstance(rec.get("structured"), dict) else {}
        ver = qs.get("verification") if isinstance(qs.get("verification"), dict) else {}
        if not ver and isinstance(rec.get("verification"), dict):
            ver = rec.get("verification") or {}

        is_irred = bool(
            ver.get("is_irreducible_certificate") is True
            or st.get("record_kind") == "irreducible"
            or st.get("is_irreducible_certificate") is True
        )
        if is_irred:
            info.irreducible_certificate_count += 1

        # Track QASM difficulty metadata & RLVR curriculum buckets
        qdiff_obj = qs.get("qasm_difficulty") if isinstance(qs.get("qasm_difficulty"), dict) else {}
        gb = qdiff_obj.get("gates_bucket") or qs.get("gates_bucket")
        if isinstance(gb, str) and gb:
            qasm_diff[gb] += 1
        if qdiff_obj.get("is_clifford_t") is True or qs.get("is_clifford_t") is True:
            qasm_feat["clifford_t_count"] += 1
        if qdiff_obj.get("has_cz") is True or qs.get("has_cz") is True:
            qasm_feat["has_cz_count"] += 1
        qver = str(qdiff_obj.get("qasm_version") or qs.get("qasm_version") or "")
        if qver.startswith("3"):
            qasm_feat["qasm3_count"] += 1
        elif qver.startswith("2"):
            qasm_feat["qasm2_count"] += 1

        # Raw & unified curriculum bucket for RLVR
        db = st.get("difficulty_bucket") if isinstance(st, dict) else None
        raw_bkt: Optional[str] = None
        if isinstance(db, str) and db:
            rlvr_diff[db] += 1
            raw_bkt = db
        elif isinstance(gb, str) and gb:
            if gb in ("g1_20", "g21_60"):
                raw_bkt = "easy_20_60g"
            elif gb == "g61_120":
                raw_bkt = "medium_60_120g"
            elif gb == "g121_240":
                raw_bkt = "hard_120_240g"
            elif gb in ("g241_1000", "g1001_plus"):
                raw_bkt = "xl_gt240g"
            if raw_bkt:
                rlvr_diff[raw_bkt] += 1

        if not is_irred:
            n_gates: Optional[int] = None
            mb = ver.get("metrics_before") if isinstance(ver.get("metrics_before"), dict) else {}
            if isinstance(mb.get("n_total"), int):
                n_gates = mb["n_total"]
            elif isinstance(qdiff_obj.get("n_gates"), int):
                n_gates = qdiff_obj["n_gates"]
            phase = normalize_rlvr_phase(raw_bkt, n_gates=n_gates)
            if phase:
                rlvr_phases[phase] += 1

    info.exact_qwen3_est_tokens = int(round(qwen3_exact_float))
    if exact_by_path and rel_posix in exact_by_path:
        info.exact_qwen3_tokens = int(exact_by_path[rel_posix])
    elif exact_by_tier_bucket:
        tb_key = f"{tier}:{bucket_id}"
        if tb_key in exact_by_tier_bucket:
            info.exact_qwen3_tokens = int(exact_by_tier_bucket[tb_key])

    info.by_modality = by_mod
    info.by_split_role = by_role
    info.by_license = dict(by_lic)
    info.qasm_difficulty = dict(sorted(qasm_diff.items()))
    info.qasm_features = dict(sorted(qasm_feat.items()))
    info.rlvr_difficulty_buckets = dict(sorted(rlvr_diff.items()))
    info.rlvr_unified_phases = dict(sorted(rlvr_phases.items()))
    return info


def scan_v2_shards(
    v2_root: Path,
    *,
    exact_by_path: Optional[Dict[str, int]] = None,
    exact_by_tier_bucket: Optional[Dict[str, int]] = None,
) -> List[ShardInfo]:
    """Deterministically discover and inspect ALL JSONL shards under `<v2-root>`."""
    v2_root = Path(v2_root)
    shards: List[ShardInfo] = []
    for sub in ("base", "synthetic", "synthetic_ablation", "quarantine_v2"):
        sdir = v2_root / sub
        if not sdir.is_dir():
            continue
        for fpath in find_record_files(sdir):
            shards.append(
                inspect_shard(
                    v2_root,
                    fpath,
                    exact_by_path=exact_by_path,
                    exact_by_tier_bucket=exact_by_tier_bucket,
                )
            )
    shards.sort(key=lambda s: s.relative_path)
    return shards


def _is_training_eligible(
    shard: ShardInfo,
    *,
    allow_tier2: bool,
    allow_track6: bool,
    require_strict_tier1_records: bool = False,
) -> bool:
    """Hard safety gate preventing eval_isolated, quarantine, Tier-2, or Track 6 leaks."""
    if shard.record_count <= 0:
        return False
    if shard.category in ("base_eval_isolated", "base_eval_stress", "quarantine"):
        return False
    if shard.tier in ("eval_isolated", "quarantine") or shard.has_eval_split_role:
        return False
    if shard.category == "synthetic_track6_ablation" or shard.is_llm_synthetic:
        if not allow_track6:
            return False
    if shard.tier == "tier2_research" and not allow_tier2:
        return False
    if require_strict_tier1_records and not shard.all_tier1_permissive:
        return False
    return True


def _lookup_upsampling(shard: ShardInfo, upsampling_map: Dict[str, float]) -> Optional[float]:
    tb_key = f"{shard.tier}:{shard.bucket_id}"
    if tb_key in upsampling_map:
        return float(upsampling_map[tb_key])
    if shard.bucket_id in upsampling_map:
        return float(upsampling_map[shard.bucket_id])
    return None


def _expected_buckets_from_upsampling(upsampling_map: Dict[str, float]) -> Set[str]:
    out: Set[str] = set()
    for k in upsampling_map.keys():
        out.add(k.split(":", 1)[1] if ":" in k else k)
    return out


def _normalize_token_aware_weights(
    shards: Sequence[ShardInfo],
    upsampling_map: Dict[str, float],
    *,
    domain_ratio: float,
    include_track6: bool = False,
    ref_domain_token_budget: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, float]]:
    """Compute exact Qwen3 token-aware normalized weights: w_i = domain_ratio * (T_i * u_i) / sum(T_j * u_j)."""
    present_buckets = {s.bucket_id for s in shards}
    expected_buckets = _expected_buckets_from_upsampling(upsampling_map)
    missing_expected = sorted(
        b
        for b in expected_buckets
        if b not in present_buckets
        and b.startswith("track")
        and (include_track6 or b != "track6_llm_prose")
    )

    eff_pairs: List[Tuple[ShardInfo, float, float]] = []
    for s in shards:
        up = _lookup_upsampling(s, upsampling_map)
        if up is None or up <= 0.0:
            continue
        eff_tok = float(s.effective_qwen3_tokens) * up
        eff_pairs.append((s, up, eff_tok))

    tot_eff = sum(e for _, _, e in eff_pairs)
    real_eff = sum(e for s, _, e in eff_pairs if not s.is_synthetic_track)
    syn_non_llm_eff = sum(e for s, _, e in eff_pairs if s.is_synthetic_track and not s.is_llm_synthetic)
    llm_eff = sum(e for s, _, e in eff_pairs if s.is_llm_synthetic)

    entries: List[Dict[str, Any]] = []
    for s, up, eff_tok in eff_pairs:
        w_dom = (eff_tok / tot_eff) if tot_eff > 0 else 0.0
        w_tot = w_dom * domain_ratio
        extra: Dict[str, Any] = {
            "within_domain_weight": round(w_dom, 6),
        }
        if ref_domain_token_budget is not None and ref_domain_token_budget > 0:
            read_toks = ref_domain_token_budget * w_dom
            extra["reference_tokens_read"] = int(round(read_toks))
            extra["reference_stage_epochs"] = round(read_toks / float(s.effective_qwen3_tokens), 3)
        entries.append(s.to_manifest_entry(weight=w_tot, upsampling_factor=up, extra=extra))

    replay_ratio = max(0.0, 1.0 - domain_ratio)
    real_dom_pct = (real_eff / tot_eff) if tot_eff > 0 else 0.0
    syn_dom_pct = (syn_non_llm_eff / tot_eff) if tot_eff > 0 else 0.0
    llm_dom_pct = (llm_eff / tot_eff) if tot_eff > 0 else 0.0
    comp_audit = {
        "real_domain_pct": round(real_dom_pct * 100.0, 2),
        "verified_synthetic_domain_pct": round(syn_dom_pct * 100.0, 2),
        "llm_synthetic_domain_pct": round(llm_dom_pct * 100.0, 2),
        "overall_real_incl_replay_pct": round((replay_ratio + domain_ratio * real_dom_pct) * 100.0, 2),
    }
    return entries, missing_expected, comp_audit


def _normalize_fixed_bucket_weights(
    shards: Sequence[ShardInfo],
    raw_bucket_weights: Dict[str, float],
    domain_ratio: float,
    *,
    include_track6: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Compute fixed per-bucket normalized weights (for Stage 4 SFT & Stage 5 RLVR)."""
    by_bkt: Dict[str, List[ShardInfo]] = defaultdict(list)
    for s in shards:
        by_bkt[s.bucket_id].append(s)

    present_buckets = set(by_bkt.keys())
    missing_expected = sorted(
        b
        for b in raw_bucket_weights.keys()
        if b not in present_buckets
        and b.startswith("track")
        and (include_track6 or b != "track6_llm_prose")
    )

    raw_per_shard: List[Tuple[ShardInfo, float]] = []
    for s in shards:
        bkt_w = raw_bucket_weights.get(s.bucket_id, 0.02)
        siblings = by_bkt[s.bucket_id]
        if len(siblings) > 1:
            tot_tok = sum(max(1, x.effective_qwen3_tokens) for x in siblings)
            share = max(1, s.effective_qwen3_tokens) / tot_tok
            raw_per_shard.append((s, bkt_w * share))
        else:
            raw_per_shard.append((s, bkt_w))

    raw_total = sum(w for _, w in raw_per_shard)
    entries: List[Dict[str, Any]] = []
    for s, rw in raw_per_shard:
        w_dom = (rw / raw_total) if raw_total > 0 else 0.0
        w_tot = w_dom * domain_ratio
        entries.append(
            s.to_manifest_entry(
                weight=w_tot,
                upsampling_factor=1.0,
                extra={"within_domain_weight": round(w_dom, 6)},
            )
        )
    return entries, missing_expected


def _assert_no_eval_or_quarantine_in_manifest(manifest: Dict[str, Any], name: str) -> None:
    """Hard invariant check: no eval_isolated or quarantine shard can EVER enter a training manifest."""
    for entry in manifest.get("shards", []):
        p = str(entry.get("path") or "").lower()
        cat = str(entry.get("category") or "").lower()
        tier = str(entry.get("tier") or "").lower()
        if (
            "eval_isolated" in p
            or "quarantine" in p
            or cat in ("base_eval_isolated", "base_eval_stress", "quarantine")
            or tier in ("eval_isolated", "quarantine")
        ):
            raise RuntimeError(f"CRITICAL SAFETY VIOLATION in {name}: forbidden shard {p!r} included!")


def _token_basis_label(shards: Sequence[ShardInfo]) -> str:
    if shards and all(s.exact_qwen3_tokens is not None for s in shards):
        return "exact_qwen3_tokenizer"
    if any(s.exact_qwen3_tokens is not None for s in shards):
        return "mixed_exact_and_estimated"
    return "modality_calibrated_estimate"


def _build_vendor_manifest(
    all_shards: Sequence[ShardInfo],
    *,
    stage_name: str,
    description: str,
    upsampling_map: Dict[str, float],
    include_track6: bool,
    eval_audit: List[Dict[str, Any]],
    exact_stats_source: Optional[str],
) -> Dict[str, Any]:
    """Build a strict Tier-1 commercial-permissive vendor manifest (0% replay)."""
    allowed_buckets = _expected_buckets_from_upsampling(upsampling_map)
    eligible = [
        s
        for s in all_shards
        if _is_training_eligible(
            s,
            allow_tier2=False,
            allow_track6=include_track6,
            require_strict_tier1_records=True,
        )
        and s.bucket_id in allowed_buckets
    ]

    shard_entries, missing_tracks, comp_audit = _normalize_token_aware_weights(
        eligible,
        upsampling_map,
        domain_ratio=1.0,
        include_track6=include_track6,
    )
    for entry in shard_entries:
        entry["opt_in_llm_synthetic"] = bool(entry.get("is_llm_synthetic"))

    recommended_bucket_weights: Dict[str, float] = defaultdict(float)
    recommended_upsampling: Dict[str, float] = {}
    for entry in shard_entries:
        recommended_bucket_weights[entry["bucket_id"]] += float(entry["target_weight"])
        recommended_upsampling[entry["bucket_id"]] = float(entry["upsampling_factor"])

    manifest: Dict[str, Any] = {
        "manifest_type": "ai4s_v2_stage_manifest",
        "stage_name": stage_name,
        "description": description,
        "schema_version": SCHEMA_VERSION,
        "v2_packager_version": V2_PACKAGER_VERSION,
        "generated_at": utc_now_iso(),
        "license_policy": "strict_tier1_commercial_permissive_only",
        "token_basis": _token_basis_label(eligible),
        "exact_qwen3_stats_source": exact_stats_source,
        "include_tier2": False,
        "include_track6": include_track6,
        "replay_slot": {
            "replay_ratio": 0.0,
            "domain_ratio": 1.0,
            "notes": "0% general replay — designed for direct injection into domestic trillion-scale joint pre-training / mid-training mixes.",
        },
        "domain_composition_audit": comp_audit,
        "literature_grounding": _LITERATURE_REFERENCES["repetition_and_anti_collapse"]
        + _LITERATURE_REFERENCES["curriculum_snowball_and_decay"][:2],
        "summary": {
            "shard_count": len(shard_entries),
            "total_records": sum(s.record_count for s in eligible),
            "total_est_tokens": sum(s.est_tokens for s in eligible),
            "total_exact_qwen3_est_tokens": sum(s.exact_qwen3_est_tokens for s in eligible),
            "total_exact_qwen3_tokens": sum(s.effective_qwen3_tokens for s in eligible),
            "domain_weight_sum": round(sum(e["target_weight"] for e in shard_entries), 6),
            "all_shards_strictly_tier1_permissive": all(s.all_tier1_permissive for s in eligible),
            "llm_synthetic_shards_included": sum(1 for s in eligible if s.is_llm_synthetic),
            "missing_optional_synthetic_tracks": missing_tracks,
        },
        "recommended_bucket_weights": {k: round(v, 6) for k, v in sorted(recommended_bucket_weights.items())},
        "recommended_upsampling_factors": dict(sorted(recommended_upsampling.items())),
        "shards": shard_entries,
        "excluded_eval_isolated_audit": eval_audit,
    }
    _assert_no_eval_or_quarantine_in_manifest(manifest, stage_name)
    if not manifest["summary"]["all_shards_strictly_tier1_permissive"]:
        raise RuntimeError(f"{stage_name} failed strict Tier-1 license check!")
    return manifest


def _build_cpt_stage_manifest(
    *,
    stage_name: str,
    description: str,
    all_shards: Sequence[ShardInfo],
    upsampling_map: Dict[str, float],
    replay_ratio: float,
    replay_spec: Dict[str, Any],
    training_regime: Dict[str, Any],
    ref_domain_token_budget: int,
    snowball_replay_note: str,
    include_tier2: bool,
    include_track6: bool,
    eval_audit: List[Dict[str, Any]],
    exact_stats_source: Optional[str],
) -> Dict[str, Any]:
    """Build exact-token calibrated CPT Stage 1/2/3 manifests."""
    domain_ratio = round(1.0 - replay_ratio, 6)
    eligible = [
        s
        for s in all_shards
        if _is_training_eligible(
            s,
            allow_tier2=include_tier2,
            allow_track6=include_track6,
            require_strict_tier1_records=not include_tier2,
        )
        and (_lookup_upsampling(s, upsampling_map) is not None)
    ]
    shard_entries, missing_tracks, comp_audit = _normalize_token_aware_weights(
        eligible,
        upsampling_map,
        domain_ratio=domain_ratio,
        include_track6=include_track6,
        ref_domain_token_budget=ref_domain_token_budget,
    )

    qco_cpt_sources = [
        {
            "name": f"{e['tier']}_{e['bucket_id']}",
            "path": e["path"],
            "weight": e["within_domain_weight"],
        }
        for e in shard_entries
    ]
    qco_cpt_sources_with_replay = [
        {
            "name": f"{e['tier']}_{e['bucket_id']}",
            "path": e["path"],
            "weight": e["target_weight"],
            "role": "domain",
        }
        for e in shard_entries
    ] + [
        {
            "name": f"replay_{comp['name']}",
            "path": comp["path"],
            "weight": round(float(comp["ratio"]), 6),
            "role": "general_replay",
        }
        for comp in replay_spec.get("composition", [])
        if comp.get("path")
    ]

    ref_total_budget = int(round(ref_domain_token_budget / domain_ratio)) if domain_ratio > 0 else ref_domain_token_budget
    max_stage_ep = max((float(e.get("reference_stage_epochs", 0.0)) for e in shard_entries), default=0.0)

    manifest: Dict[str, Any] = {
        "manifest_type": "ai4s_v2_stage_manifest",
        "stage_name": stage_name,
        "description": description,
        "schema_version": SCHEMA_VERSION,
        "v2_packager_version": V2_PACKAGER_VERSION,
        "generated_at": utc_now_iso(),
        "license_policy": (
            "pure_research_unified_tier1_and_tier2" if include_tier2 else "tier1_permissive_only"
        ),
        "token_basis": _token_basis_label(eligible),
        "exact_qwen3_stats_source": exact_stats_source,
        "include_tier2": include_tier2,
        "include_track6": include_track6,
        "training_regime": {
            **training_regime,
            "reference_domain_tokens": ref_domain_token_budget,
            "reference_total_tokens_incl_replay": ref_total_budget,
            "intra_stage_curriculum": "First 15% steps Level 1->2->3 difficulty warmup, remaining 85% full random mix (Zhang et al., EACL 2026)",
            "cross_stage_snowball_policy": snowball_replay_note,
        },
        "replay_slot": {
            "replay_ratio": replay_ratio,
            "domain_ratio": domain_ratio,
            **replay_spec,
        },
        "domain_composition_audit": comp_audit,
        "saturation_plasticity_telemetry": _SATURATION_PLASTICITY_TELEMETRY,
        "literature_grounding": (
            _LITERATURE_REFERENCES["replay_and_late_intro"]
            + _LITERATURE_REFERENCES["repetition_and_anti_collapse"]
            + _LITERATURE_REFERENCES["curriculum_snowball_and_decay"]
        ),
        "summary": {
            "shard_count": len(shard_entries),
            "total_records": sum(s.record_count for s in eligible),
            "total_est_tokens": sum(s.est_tokens for s in eligible),
            "total_exact_qwen3_est_tokens": sum(s.exact_qwen3_est_tokens for s in eligible),
            "total_exact_qwen3_tokens": sum(s.effective_qwen3_tokens for s in eligible),
            "domain_weight_sum": round(sum(e["target_weight"] for e in shard_entries), 6),
            "max_reference_stage_epochs": round(max_stage_ep, 3),
            "missing_optional_synthetic_tracks": missing_tracks,
        },
        "qco_cpt_sources": qco_cpt_sources,
        "qco_cpt_sources_with_replay": qco_cpt_sources_with_replay,
        "shards": shard_entries,
        "excluded_eval_isolated_audit": eval_audit,
    }
    _assert_no_eval_or_quarantine_in_manifest(manifest, stage_name)
    return manifest


def _build_stage4_sft_manifest(
    all_shards: Sequence[ShardInfo],
    *,
    include_tier2: bool = True,
    include_track6: bool,
    eval_audit: List[Dict[str, Any]],
    exact_stats_source: Optional[str],
) -> Dict[str, Any]:
    """Build `stage4_sft_cot.json` (strict `split_role == 'train_sft'` filter + 15% replay; unified Tier-1+2 when `include_tier2=True`)."""
    sft_buckets = set(_STAGE4_SFT_WEIGHTS.keys())
    eligible = [
        s
        for s in all_shards
        if _is_training_eligible(
            s,
            allow_tier2=include_tier2,
            allow_track6=include_track6,
            require_strict_tier1_records=not include_tier2,
        )
        and (s.bucket_id in sft_buckets or "train_sft" in s.by_split_role)
    ]

    replay_ratio = 0.15
    domain_ratio = 0.85
    shard_entries, missing_tracks = _normalize_fixed_bucket_weights(
        eligible,
        _STAGE4_SFT_WEIGHTS,
        domain_ratio=domain_ratio,
        include_track6=include_track6,
    )
    for e, s in zip(shard_entries, eligible):
        e["explicit_train_sft_records"] = int(s.by_split_role.get("train_sft", {}).get("records", 0))
        e["irreducible_certificate_records"] = int(s.irreducible_certificate_count)

    sft_role_records = sum(s.by_split_role.get("train_sft", {}).get("records", 0) for s in eligible)
    manifest: Dict[str, Any] = {
        "manifest_type": "ai4s_v2_stage_manifest",
        "stage_name": "stage4_sft_cot",
        "description": (
            "Compact verifiable CoT-SFT (strictly split_role=='train_sft', 200-1200 tok <think>, 0 wait-loops) "
            "+ Clifford+T bug-fix critique + Track 5A-5G (Qiskit 2.x, Neutral-Atom, Circuit Analysis, EN-ZH & curated Tier-2 scientific Q&A) "
            "+ 15% Scheme-B general/IFEval replay."
        ),
        "schema_version": SCHEMA_VERSION,
        "v2_packager_version": V2_PACKAGER_VERSION,
        "generated_at": utc_now_iso(),
        "license_policy": (
            "pure_research_unified_tier1_and_tier2" if include_tier2 else "tier1_permissive_only"
        ),
        "token_basis": _token_basis_label(eligible),
        "exact_qwen3_stats_source": exact_stats_source,
        "include_tier2": include_tier2,
        "include_track6": include_track6,
        "record_filter_policy": {
            "required_split_role": "train_sft",
            "exclude_train_pretrain": True,
            "allow_tier2_research_sft": include_tier2,
            "recommended_exports_dir": "exports/stage4_sft",
            "recommended_primary_export": "exports/stage4_sft/stage4_sft_unified_clean.jsonl.zst",
            "exports": {
                "unified_clean_zst": "exports/stage4_sft/stage4_sft_unified_clean.jsonl.zst",
                "qco_dsl_cot_jsonl": "exports/stage4_sft/stage4_sft_qco_dsl_cot.jsonl",
                "sdk_non_qco_zst": "exports/stage4_sft/stage4_sft_sdk_non_qco.jsonl.zst",
                "all_messages_zst": "exports/stage4_sft/stage4_sft_all_messages.jsonl.zst",
                "irreducible_certificates_optional_jsonl": "exports/stage4_sft/stage4_sft_irreducible_certificates.jsonl",
            },
        },
        "cot_envelope_policy": {
            "min_think_tokens": 200,
            "max_think_tokens": 1200,
            "zero_wait_loops": True,
            "require_formal_verifier_pass": True,
            "require_whitebox_gate_steps": True,
            "forbid_blackbox_zx_without_state": True,
            "max_norm_lev": 0.55,
            "include_irreducible_certificates_pct": 0,
            "irreducible_certificates_policy": "separated_optional_file",
        },
        "replay_slot": {
            "replay_ratio": replay_ratio,
            "domain_ratio": domain_ratio,
            "replay_scheme": "scheme_b_code_math_stem_en",
            "chinese_general_replay_ratio": 0.0,
            "composition": [
                {
                    "name": "general_code_math_ifeval_en_sft",
                    "ratio": 0.15,
                    "path": "replay/sft/replay_sft_code_math_ifeval_en.jsonl.zst",
                    "source_dataset": "allenai/tulu-3-sft-mixture (40% code / 30% math_reasoning / 20% ifeval_guard / 10% general_en)",
                },
            ],
            "anti_forgetting_targets": ["ifeval", "humaneval_plus", "livecodebench", "mmlu_pro"],
        },
        "summary": {
            "shard_count": len(shard_entries),
            "total_records": sum(s.record_count for s in eligible),
            "explicit_train_sft_records": sft_role_records,
            "total_est_tokens": sum(s.est_tokens for s in eligible),
            "total_exact_qwen3_est_tokens": sum(s.exact_qwen3_est_tokens for s in eligible),
            "total_exact_qwen3_tokens": sum(s.effective_qwen3_tokens for s in eligible),
            "domain_weight_sum": round(sum(e["target_weight"] for e in shard_entries), 6),
            "missing_optional_synthetic_tracks": missing_tracks,
        },
        "shards": shard_entries,
        "excluded_eval_isolated_audit": eval_audit,
    }
    _assert_no_eval_or_quarantine_in_manifest(manifest, "stage4_sft_cot")
    return manifest


def _build_stage5_rlvr_manifest(
    all_shards: Sequence[ShardInfo],
    *,
    v2_root: Path,
    include_tier2: bool = True,
    eval_audit: List[Dict[str, Any]],
    exact_stats_source: Optional[str],
) -> Dict[str, Any]:
    """Build `stage5_rlvr_prompts.json` (unified 3-phase reducible RLVR curriculum, r_copy=0.0)."""
    rlvr_buckets = set(_STAGE5_RLVR_WEIGHTS.keys())
    eligible = [
        s
        for s in all_shards
        if _is_training_eligible(
            s,
            allow_tier2=include_tier2,
            allow_track6=False,
            require_strict_tier1_records=not include_tier2,
        )
        and s.bucket_id in rlvr_buckets
    ]

    shard_entries, missing_tracks = _normalize_fixed_bucket_weights(
        eligible,
        _STAGE5_RLVR_WEIGHTS,
        domain_ratio=1.0,
    )

    curriculum_counts: Counter[str] = Counter()
    unified_phase_counts: Counter[str] = Counter()
    qasm_feature_totals: Counter[str] = Counter()
    irred_excluded_total = 0
    for s in eligible:
        irred_excluded_total += s.irreducible_certificate_count
        for k, v in s.rlvr_difficulty_buckets.items():
            curriculum_counts[k] += v
        for k, v in s.rlvr_unified_phases.items():
            unified_phase_counts[k] += v
        for k, v in s.qasm_features.items():
            qasm_feature_totals[k] += v

    refiner_report_path = v2_root / "manifests" / "v2_refinement_report.json"
    refiner_firewall_meta: Dict[str, Any] = {}
    if refiner_report_path.is_file():
        try:
            rr = json.loads(refiner_report_path.read_text(encoding="utf-8"))
            refiner_firewall_meta = {
                "v2_refinement_report": "manifests/v2_refinement_report.json",
                "qco_eval_hashes_path": (rr.get("inputs") or {}).get("qco_eval_hashes_path"),
                "qco_canonical_hashes_loaded": (rr.get("inputs") or {}).get("qco_canonical_hashes_loaded", 0),
                "qco_relabel_hashes_loaded": (rr.get("inputs") or {}).get("qco_relabel_hashes_loaded", 0),
                "feynman_ood_stems_loaded": (rr.get("inputs") or {}).get("feynman_ood_stems_loaded", 0),
                "v2_decontam_quarantined_records": (rr.get("by_quarantine_bucket") or {})
                .get("v2_decontam", {})
                .get("records", 0),
            }
        except Exception:
            pass

    # Align exported RLVR phase counts when stage5_rlvr_export_report.json is present
    export_report_path = v2_root / "exports" / "stage5_rlvr" / "stage5_rlvr_export_report.json"
    exported_phase_counts: Optional[Dict[str, int]] = None
    exported_totals: Optional[Dict[str, Any]] = None
    if export_report_path.is_file():
        try:
            er = json.loads(export_report_path.read_text(encoding="utf-8"))
            if isinstance(er.get("by_curriculum_phase"), dict):
                exported_phase_counts = {str(k): int(v) for k, v in sorted(er["by_curriculum_phase"].items())}
            if isinstance(er.get("totals"), dict):
                exported_totals = dict(er["totals"])
        except Exception:
            pass

    manifest: Dict[str, Any] = {
        "manifest_type": "ai4s_v2_stage_manifest",
        "stage_name": "stage5_rlvr_prompts",
        "description": "Unified zero-leakage RLVR prompt pool for Fixed MaxRL (r_copy=0.0, fixed-point & irreducible circuits excluded, Phase 0 <20g axioms separated from Phase 1 20-60g) & executable-harness Qiskit 2.6.3 V-Code rewards.",
        "schema_version": SCHEMA_VERSION,
        "v2_packager_version": V2_PACKAGER_VERSION,
        "generated_at": utc_now_iso(),
        "license_policy": (
            "pure_research_unified_tier1_and_tier2" if include_tier2 else "tier1_permissive_only"
        ),
        "include_tier2": include_tier2,
        "token_basis": _token_basis_label(eligible),
        "exact_qwen3_stats_source": exact_stats_source,
        "prompt_filter_policy": {
            "exclude_irreducible_certificates": True,
            "irreducible_certificates_flagged_in_shards": irred_excluded_total,
            "require_reducible_or_executable": True,
            "max_non_clifford_qubits": 16,
            "non_improving_reward": 0.0,
            "recommended_exports_dir": "exports/stage5_rlvr",
            "exports": {
                "phase0_axioms_lt20g_jsonl": "exports/stage5_rlvr/phase0_axioms_lt20g.jsonl",
                "phase1_easy_jsonl": "exports/stage5_rlvr/phase1_easy_20_60g.jsonl",
                "phase2_medium_jsonl": "exports/stage5_rlvr/phase2_medium_60_120g.jsonl",
                "phase3_hard_xl_jsonl": "exports/stage5_rlvr/phase3_hard_xl_120g_plus.jsonl",
                "all_reducible_circuits_jsonl": "exports/stage5_rlvr/rlvr_circuits_all_reducible.jsonl",
                "code_execution_qiskit2_jsonl": "exports/stage5_rlvr/code_execution_qiskit2_prompts.jsonl",
            },
        },
        "progressive_curriculum": {
            "length_stages": [
                {
                    "phase": "phase0_axioms_lt20g",
                    "gate_range": "1-19g",
                    "max_response_tokens": 512,
                    "role": "optional_algebraic_warmup_separated_from_phase1",
                },
                {"phase": "phase1_easy_20_60g", "gate_range": "20-60g", "max_response_tokens": 1024},
                {"phase": "phase2_medium_60_120g", "gate_range": "61-120g", "max_response_tokens": 2048},
                {"phase": "phase3_hard_xl_120g_plus", "gate_range": "121g+", "max_response_tokens": 4096},
            ],
            "unified_phase_counts_reducible": (
                exported_phase_counts
                if exported_phase_counts is not None
                else dict(sorted(unified_phase_counts.items()))
            ),
            "counts_source": (
                "exports/stage5_rlvr/stage5_rlvr_export_report.json"
                if exported_phase_counts is not None
                else "raw_shard_pre_dedup_scan"
            ),
            "raw_shard_phase_counts_pre_export": dict(sorted(unified_phase_counts.items())),
            "exported_totals": exported_totals,
            "difficulty_bucket_counts": dict(sorted(curriculum_counts.items())),
            "qasm_feature_totals": dict(sorted(qasm_feature_totals.items())),
        },
        "verifier_and_reward_spec": {
            "advantage_mode_recommended": "maxrl_hybrid",
            "non_improving_reward": 0.0,
            "circuit_equivalence_tiers": [
                "V-L1_clifford_tableau",
                "V-L2_exact_unitary_n<=10",
                "V-L3_qcec_pyzx_probes",
                "V-L4_local_window_proof",
            ],
            "code_execution_tier": "V-Code_qiskit_2.6.3_sandbox",
            "reward_components": [
                "R_syntax",
                "R_equiv_oracle",
                "R_cost_reduction_delta_J",
                "P_length_budget",
                "P_wait_loop_penalty",
            ],
        },
        "zero_leakage_attestation": {
            "eval_isolated_strictly_excluded": True,
            "eval_isolated_stress_strictly_excluded": True,
            "quarantine_strictly_excluded": True,
            "dual_firewall_refinement": refiner_firewall_meta,
        },
        "summary": {
            "shard_count": len(shard_entries),
            "total_pool_records": sum(s.record_count for s in eligible),
            "total_est_tokens": sum(s.est_tokens for s in eligible),
            "total_exact_qwen3_est_tokens": sum(s.exact_qwen3_est_tokens for s in eligible),
            "total_exact_qwen3_tokens": sum(s.effective_qwen3_tokens for s in eligible),
            "irreducible_certificates_excluded": irred_excluded_total,
            "missing_optional_synthetic_tracks": missing_tracks,
        },
        "shards": shard_entries,
        "excluded_eval_isolated_audit": eval_audit,
    }
    _assert_no_eval_or_quarantine_in_manifest(manifest, "stage5_rlvr_prompts")
    return manifest


def _build_track6_ablation_manifest(
    all_shards: Sequence[ShardInfo],
    *,
    exact_stats_source: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Emit standalone `ablation_track6_llm_prose.json` A/B toggle with Muennighoff epoch caps."""
    t6_shards = [s for s in all_shards if s.category == "synthetic_track6_ablation" or s.is_llm_synthetic]
    if not t6_shards:
        return None
    total_exact = sum(s.effective_qwen3_tokens for s in t6_shards)
    # Cap injection weight so Track 6 never exceeds ~1.5x epochs in Stage 1 or ~0.5x in Stage 3!
    safe_s1_weight = round(min(0.0045, (total_exact * 1.5) / float(STAGE_REF_DOMAIN_TOKEN_BUDGETS["stage1_cpt_domain"])), 6)
    safe_s3_weight = round(min(0.0050, (total_exact * 0.5) / float(STAGE_REF_DOMAIN_TOKEN_BUDGETS["stage3_cpt_anneal"])), 6)
    return {
        "manifest_type": "ai4s_v2_ablation_toggle",
        "stage_name": "ablation_track6_llm_prose",
        "description": "Isolated Track 6 LLM-synthesized prose (Qwen3-8B /no_think WRAP EN/ZH + EntiGraph). Excluded from default CPT & vendor manifests for clean A/B ablation and strict <=2x epoch protection.",
        "schema_version": SCHEMA_VERSION,
        "v2_packager_version": V2_PACKAGER_VERSION,
        "generated_at": utc_now_iso(),
        "default_enabled": False,
        "token_basis": _token_basis_label(t6_shards),
        "exact_qwen3_stats_source": exact_stats_source,
        "safe_ablation_injection_caps": {
            "stage1_max_domain_weight": safe_s1_weight,
            "stage3_max_domain_weight": safe_s3_weight,
            "vendor_opt_in_max_weight": 0.0025,
            "max_cumulative_epochs_target": 2.0,
            "rationale": (
                f"At {total_exact / 1e6:.2f}M exact Qwen3 tokens, a 2.5% weight in a 160M-token stage "
                "would repeat Track 6 well above the Muennighoff <=4x ceiling. Keep <=0.45% for clean A/B ablation."
            ),
        },
        "summary": {
            "shard_count": len(t6_shards),
            "total_records": sum(s.record_count for s in t6_shards),
            "total_est_tokens": sum(s.est_tokens for s in t6_shards),
            "total_exact_qwen3_est_tokens": sum(s.exact_qwen3_est_tokens for s in t6_shards),
            "total_exact_qwen3_tokens": total_exact,
        },
        "shards": [s.to_manifest_entry(weight=1.0, upsampling_factor=1.0, extra={"opt_in_llm_synthetic": True}) for s in t6_shards],
    }


def _compute_cumulative_cpt_audit(
    stage_manifests: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit cumulative read tokens, effective epochs, and real/synthetic ratio across Stages 1-3."""
    per_shard: Dict[str, Dict[str, Any]] = {}
    total_domain_read = 0
    total_real_read = 0
    total_syn_read = 0
    total_llm_read = 0

    for mf in stage_manifests:
        st_name = mf["stage_name"]
        for e in mf.get("shards", []):
            p = e["path"]
            read_tok = int(e.get("reference_tokens_read") or 0)
            exact_tok = max(1, int(e.get("exact_qwen3_tokens") or e.get("exact_qwen3_est_tokens") or 1))
            total_domain_read += read_tok
            if e.get("is_llm_synthetic"):
                total_llm_read += read_tok
            elif str(e.get("category") or "").startswith("synthetic_"):
                total_syn_read += read_tok
            else:
                total_real_read += read_tok

            row = per_shard.setdefault(
                p,
                {
                    "path": p,
                    "tier": e["tier"],
                    "bucket_id": e["bucket_id"],
                    "exact_qwen3_tokens": exact_tok,
                    "cumulative_tokens_read": 0,
                    "stage_epochs": {},
                },
            )
            row["cumulative_tokens_read"] += read_tok
            row["stage_epochs"][st_name] = float(e.get("reference_stage_epochs") or 0.0)

    over_4x: List[str] = []
    max_ep = 0.0
    for row in per_shard.values():
        ep = row["cumulative_tokens_read"] / float(row["exact_qwen3_tokens"])
        row["cumulative_effective_epochs"] = round(ep, 3)
        if ep > max_ep:
            max_ep = ep
        if ep > 4.0:
            over_4x.append(row["path"])

    return {
        "reference_total_domain_tokens": total_domain_read,
        "cumulative_real_domain_pct": round((total_real_read / total_domain_read * 100.0) if total_domain_read else 0.0, 2),
        "cumulative_verified_syn_domain_pct": round((total_syn_read / total_domain_read * 100.0) if total_domain_read else 0.0, 2),
        "cumulative_llm_syn_domain_pct": round((total_llm_read / total_domain_read * 100.0) if total_domain_read else 0.0, 2),
        "max_cumulative_effective_epochs": round(max_ep, 3),
        "muennighoff_4x_guardrail_passed": len(over_4x) == 0,
        "shards_over_4x_epochs": over_4x,
        "per_shard": dict(sorted(per_shard.items())),
    }


def _attach_replay_pool_metadata(
    v2_root: Path,
    manifests_by_filename: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Enrich `replay_slot.composition` entries with live verified stats from `replay/replay_pool_report.json`."""
    rep_path = v2_root / "replay" / "replay_pool_report.json"
    if not rep_path.is_file():
        return None
    try:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    by_rel_path: Dict[str, Dict[str, Any]] = {}
    for item in (rep.get("cpt_shards") or {}).values():
        if isinstance(item, dict) and item.get("path"):
            by_rel_path[f"replay/cpt/{item['path']}"] = item
    sft_item = rep.get("sft_replay")
    if isinstance(sft_item, dict) and sft_item.get("path"):
        by_rel_path[f"replay/sft/{sft_item['path']}"] = sft_item

    for payload in manifests_by_filename.values():
        slot = payload.get("replay_slot")
        if not isinstance(slot, dict):
            continue
        comps = slot.get("composition")
        if not isinstance(comps, list):
            continue
        all_present = True
        for comp in comps:
            p = comp.get("path")
            if p in by_rel_path:
                meta = by_rel_path[p]
                comp["materialized"] = True
                comp["records"] = meta.get("records")
                comp["est_tokens"] = meta.get("est_tokens")
                comp["exact_qwen3_tokens"] = meta.get("exact_qwen3_tokens")
                comp["bytes"] = meta.get("bytes")
                comp["sha256"] = meta.get("sha256")
            else:
                comp["materialized"] = False
                all_present = False
        slot["materialized_on_disk"] = all_present
        slot["replay_pool_report"] = "replay/replay_pool_report.json"

    return {
        "replay_scheme": rep.get("replay_scheme"),
        "chinese_general_replay_ratio": rep.get("chinese_general_replay_ratio"),
        "exact_qwen3_tokenizer_used": rep.get("exact_qwen3_tokenizer_used"),
        "cpt_totals": rep.get("cpt_totals"),
        "sft_replay_records": (sft_item or {}).get("records") if isinstance(sft_item, dict) else None,
        "sft_replay_exact_qwen3_tokens": (sft_item or {}).get("exact_qwen3_tokens") if isinstance(sft_item, dict) else None,
    }


def run_v2_packager(
    v2_root: Path,
    *,
    include_tier2: bool = True,
    include_track6: bool = False,
    emit_vendor: bool = False,
    exact_stats_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan `<v2-root>` shards, emit calibrated pure-research stage manifests + `checksums.sha256` + package summary."""
    v2_root = Path(v2_root)
    if not v2_root.is_dir():
        raise FileNotFoundError(f"V2 root directory does not exist: {v2_root}")

    exact_by_path, exact_by_tier_bucket, exact_src = _load_exact_qwen3_token_map(v2_root, exact_stats_path)
    all_shards = scan_v2_shards(
        v2_root,
        exact_by_path=exact_by_path,
        exact_by_tier_bucket=exact_by_tier_bucket,
    )
    manifests_dir = v2_root / "manifests"
    stage_dir = manifests_dir / "stage_manifests"
    stage_dir.mkdir(parents=True, exist_ok=True)

    eval_audit = [
        {
            "path": s.relative_path,
            "category": s.category,
            "record_count": s.record_count,
            "est_tokens": s.est_tokens,
            "exact_qwen3_tokens": s.effective_qwen3_tokens,
            "sha256": s.sha256,
        }
        for s in all_shards
        if s.category in ("base_eval_isolated", "base_eval_stress")
    ]

    # 1. stage1_cpt_domain.json (DAPT Broad Base: 8K, 70% domain + 30% Scheme-B EN/Code/Math replay, early Track 2 axioms!)
    stage1_manifest = _build_cpt_stage_manifest(
        stage_name="stage1_cpt_domain",
        description="Self closed-loop CPT Stage 1 (DAPT Broad Base): quantum SDK/compilers + Rosetta QASM3/CZ + early Clifford+T/CZ axioms (Track 2) + EN-ZH bridges + capped HamLib/MNISQ/QUEKO + 30% Scheme-B Code/Math/STEM-EN replay (0% general ZH replay; quantum ZH preserved by Track 5).",
        all_shards=all_shards,
        upsampling_map=_STAGE1_UPSAMPLING,
        replay_ratio=0.30,
        replay_spec={
            "replay_scheme": "scheme_b_code_math_stem_en",
            "chinese_general_replay_ratio": 0.0,
            "composition": [
                {
                    "name": "general_code_python_cpp",
                    "ratio": 0.14,
                    "path": "replay/cpt/replay_code_python_cpp.jsonl.zst",
                    "source_dataset": "codeparrot/codeparrot-clean (permissive Python)",
                },
                {
                    "name": "general_math_symbolic",
                    "ratio": 0.09,
                    "path": "replay/cpt/replay_math_symbolic.jsonl.zst",
                    "source_dataset": "HuggingFaceTB/finemath (finemath-4plus)",
                },
                {
                    "name": "general_stem_edu_en",
                    "ratio": 0.07,
                    "path": "replay/cpt/replay_stem_edu_en.jsonl.zst",
                    "source_dataset": "HuggingFaceFW/fineweb-edu (sample/10BT) + allenai/dolmino-mix-1124 (pes2o)",
                },
            ],
            "anti_forgetting_targets": ["mmlu_pro", "humaneval_plus", "livecodebench", "ifeval"],
        },
        training_regime={
            "context_length": 8192,
            "lr_schedule": "warmup_constant_wsd",
            "epochs_recommended": "1-2 (capped <=2.3x per shard)",
        },
        ref_domain_token_budget=STAGE_REF_DOMAIN_TOKEN_BUDGETS["stage1_cpt_domain"],
        snowball_replay_note="Base stage (DAPT); preserves F3-A repetition budget (u=0.85) for Stage 2/3 peak.",
        include_tier2=include_tier2,
        include_track6=include_track6,
        eval_audit=eval_audit,
        exact_stats_source=exact_src,
    )

    # 4. stage2_cpt_na_opt.json (TAPT Neutral-Atom & Optimization Mid-training: 16K, 75% domain + 25% Scheme-B replay)
    stage2_manifest = _build_cpt_stage_manifest(
        stage_name="stage2_cpt_na_opt",
        description="CPT Stage 2 (TAPT Mid-training): Neutral-Atom F3-A peak + causal rewrites/windowing + axioms + CZ/QASM3 + >=20% Stage-1 snowball replay + 25% Scheme-B Code/Math/STEM-EN replay (Abbes 2025 / Meta LLM Compiler 2024 / NVIDIA Priming 2026).",
        all_shards=all_shards,
        upsampling_map=_STAGE2_UPSAMPLING,
        replay_ratio=0.25,
        replay_spec={
            "replay_scheme": "scheme_b_code_math_stem_en",
            "chinese_general_replay_ratio": 0.0,
            "composition": [
                {
                    "name": "general_code_python_cpp",
                    "ratio": 0.12,
                    "path": "replay/cpt/replay_code_python_cpp.jsonl.zst",
                    "source_dataset": "codeparrot/codeparrot-clean (permissive Python)",
                },
                {
                    "name": "general_math_symbolic",
                    "ratio": 0.08,
                    "path": "replay/cpt/replay_math_symbolic.jsonl.zst",
                    "source_dataset": "HuggingFaceTB/finemath (finemath-4plus)",
                },
                {
                    "name": "general_stem_edu_en",
                    "ratio": 0.05,
                    "path": "replay/cpt/replay_stem_edu_en.jsonl.zst",
                    "source_dataset": "HuggingFaceFW/fineweb-edu (sample/10BT) + allenai/dolmino-mix-1124 (pes2o)",
                },
            ],
            "anti_forgetting_targets": ["mmlu_pro", "humaneval_plus", "livecodebench", "ifeval"],
        },
        training_regime={
            "context_length": 16384,
            "lr_schedule": "constant_stable_wsd",
        },
        ref_domain_token_budget=STAGE_REF_DOMAIN_TOKEN_BUDGETS["stage2_cpt_na_opt"],
        snowball_replay_note=">=20% of domain mix replays Stage-1 foundations (F2 compilers, F1 alg, F5 docs, arXiv, F4 verifiers).",
        include_tier2=include_tier2,
        include_track6=include_track6,
        eval_audit=eval_audit,
        exact_stats_source=exact_src,
    )

    # 5. stage3_cpt_anneal.json (WSD Cosine Decay: 32K, 75% domain + 25% Scheme-B replay + snowball + capped >32K)
    stage3_manifest = _build_cpt_stage_manifest(
        stage_name="stage3_cpt_anneal",
        description="CPT Stage 3 (WSD Cosine Annealing / Decay): compact verified CoT + windowed slicing + axioms + F3-A/docs/Lean4/arXiv + >=17% Stage-1/2 snowball replay + capped <=4.5% long-context circuits + 25% Scheme-B Code/Math/STEM-EN replay.",
        all_shards=all_shards,
        upsampling_map=_STAGE3_UPSAMPLING,
        replay_ratio=0.25,
        replay_spec={
            "replay_scheme": "scheme_b_code_math_stem_en",
            "chinese_general_replay_ratio": 0.0,
            "composition": [
                {
                    "name": "general_code_python_cpp",
                    "ratio": 0.10,
                    "path": "replay/cpt/replay_code_python_cpp.jsonl.zst",
                    "source_dataset": "codeparrot/codeparrot-clean (permissive Python)",
                },
                {
                    "name": "general_math_symbolic",
                    "ratio": 0.10,
                    "path": "replay/cpt/replay_math_symbolic.jsonl.zst",
                    "source_dataset": "HuggingFaceTB/finemath (finemath-4plus)",
                },
                {
                    "name": "general_stem_edu_en",
                    "ratio": 0.05,
                    "path": "replay/cpt/replay_stem_edu_en.jsonl.zst",
                    "source_dataset": "HuggingFaceFW/fineweb-edu (sample/10BT) + allenai/dolmino-mix-1124 (pes2o)",
                },
            ],
            "anti_forgetting_targets": ["ifeval", "mmlu_pro", "humaneval_plus", "livecodebench"],
        },
        training_regime={
            "context_length": 32768,
            "lr_schedule": "cosine_decay_to_zero_wsd",
        },
        ref_domain_token_budget=STAGE_REF_DOMAIN_TOKEN_BUDGETS["stage3_cpt_anneal"],
        snowball_replay_note=">=17% of domain mix replays Stage-1/2 core (F2 compilers, F4 verifiers, F1 alg, Track 1 Rosetta) to protect SDK APIs.",
        include_tier2=include_tier2,
        include_track6=include_track6,
        eval_audit=eval_audit,
        exact_stats_source=exact_src,
    )

    # 4. stage4_sft_cot.json
    stage4_manifest = _build_stage4_sft_manifest(
        all_shards,
        include_tier2=include_tier2,
        include_track6=include_track6,
        eval_audit=eval_audit,
        exact_stats_source=exact_src,
    )

    # 5. stage5_rlvr_prompts.json
    stage5_manifest = _build_stage5_rlvr_manifest(
        all_shards,
        v2_root=v2_root,
        include_tier2=include_tier2,
        eval_audit=eval_audit,
        exact_stats_source=exact_src,
    )

    manifests_by_filename: Dict[str, Dict[str, Any]] = {}
    cleaned_stale_vendor: List[str] = []
    if emit_vendor:
        # Opt-in commercial Tier-1 vendor manifests (ALWAYS strict Tier-1 pure, 0% replay)
        manifests_by_filename["vendor_trillion_tier1_pure.json"] = _build_vendor_manifest(
            all_shards,
            stage_name="vendor_trillion_tier1_pure",
            description="100% Tier-1 commercial-permissive joint pre-training drop (exact Qwen3 calibrated, Real ~50% / VerifiedSyn ~50%, 0% replay, Track 6 OFF by default).",
            upsampling_map=VENDOR_PRETRAIN_UPSAMPLING,
            include_track6=include_track6,
            eval_audit=eval_audit,
            exact_stats_source=exact_src,
        )
        manifests_by_filename["vendor_trillion_midtrain_decay.json"] = _build_vendor_manifest(
            all_shards,
            stage_name="vendor_trillion_midtrain_decay",
            description="100% Tier-1 non-LLM high-density Mid-training / Reasoning Decay drop for trillion-scale vendors (Tracks 1-5 + F2 + F3-A + F5/Lean4 + arXiv CC-BY-4 + F4 + F1 Alg; 0% QUEKO/HamLib/>32K noise).",
            upsampling_map=VENDOR_MIDTRAIN_UPSAMPLING,
            include_track6=include_track6,
            eval_audit=eval_audit,
            exact_stats_source=exact_src,
        )
    else:
        # Pure-research default: clean up any stale commercial vendor manifests on disk
        for vfname in VENDOR_MANIFEST_FILENAMES:
            stale_p = stage_dir / vfname
            if stale_p.is_file():
                stale_p.unlink()
                cleaned_stale_vendor.append(stale_p.relative_to(v2_root).as_posix())

    manifests_by_filename.update(
        {
            "stage1_cpt_domain.json": stage1_manifest,
            "stage2_cpt_na_opt.json": stage2_manifest,
            "stage3_cpt_anneal.json": stage3_manifest,
            "stage4_sft_cot.json": stage4_manifest,
            "stage5_rlvr_prompts.json": stage5_manifest,
        }
    )

    # 6. Optional isolated Track 6 A/B ablation toggle manifest (always default_enabled=False)
    track6_ablation = _build_track6_ablation_manifest(all_shards, exact_stats_source=exact_src)
    if track6_ablation is not None:
        manifests_by_filename["ablation_track6_llm_prose.json"] = track6_ablation

    replay_pool_summary = _attach_replay_pool_metadata(v2_root, manifests_by_filename)

    written_manifest_paths: Dict[str, str] = {}
    for fname, payload in manifests_by_filename.items():
        out_p = stage_dir / fname
        atomic_write_json(out_p, payload)
        written_manifest_paths[fname] = out_p.relative_to(v2_root).as_posix()

    # 9. Write `<v2-root>/manifests/checksums.sha256` covering ALL discovered corpus shards
    checksum_lines = [f"{s.sha256}  {s.relative_path}" for s in all_shards]
    checksums_path = manifests_dir / "checksums.sha256"
    atomic_write_text(checksums_path, ("\n".join(checksum_lines) + "\n") if checksum_lines else "")

    # 10. Cumulative CPT epoch & anti-collapse audit across Stages 1-3
    cum_audit = _compute_cumulative_cpt_audit([stage1_manifest, stage2_manifest, stage3_manifest])

    # 11. Write consolidated package summary
    by_category: Dict[str, Dict[str, int]] = {}
    for s in all_shards:
        ce = by_category.setdefault(
            s.category,
            {"shards": 0, "records": 0, "est_tokens": 0, "exact_qwen3_est_tokens": 0, "exact_qwen3_tokens": 0, "bytes": 0},
        )
        ce["shards"] += 1
        ce["records"] += s.record_count
        ce["est_tokens"] += s.est_tokens
        ce["exact_qwen3_est_tokens"] += s.exact_qwen3_est_tokens
        ce["exact_qwen3_tokens"] += s.effective_qwen3_tokens
        ce["bytes"] += s.byte_size

    summary: Dict[str, Any] = {
        "report_type": "ai4s_v2_package_summary",
        "schema_version": SCHEMA_VERSION,
        "v2_packager_version": V2_PACKAGER_VERSION,
        "generated_at": utc_now_iso(),
        "v2_root": str(v2_root),
        "policy_mode": "pure_research_unified" if include_tier2 else "tier1_permissive_only",
        "token_basis": _token_basis_label(all_shards),
        "exact_qwen3_stats_source": exact_src,
        "options": {
            "include_tier2": include_tier2,
            "include_track6": include_track6,
            "emit_vendor": emit_vendor,
        },
        "cleaned_stale_vendor_manifests": cleaned_stale_vendor,
        "total_shards_checksummed": len(all_shards),
        "checksums_file": checksums_path.relative_to(v2_root).as_posix(),
        "by_category": dict(sorted(by_category.items())),
        "cumulative_cpt_epoch_audit": cum_audit,
        "replay_pool_summary": replay_pool_summary,
        "stage_manifests": written_manifest_paths,
        "stage_summaries": {
            name.replace(".json", ""): payload["summary"] for name, payload in manifests_by_filename.items()
        },
    }
    atomic_write_json(manifests_dir / "v2_package_summary.json", summary)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Package V2 base & synthetic shards into calibrated stage manifests + SHA256 checksums."
    )
    p.add_argument(
        "--v2-root",
        type=Path,
        required=True,
        help="Root directory of the V2 corpus containing `base/`, `synthetic/`, `synthetic_ablation/`.",
    )
    tier_group = p.add_mutually_exclusive_group()
    tier_group.add_argument(
        "--tier1-only",
        action="store_true",
        help="Restrict CPT/SFT/RLVR manifests to Tier-1 permissive shards only (default: Pure-Research Unified Tier-1+2).",
    )
    tier_group.add_argument(
        "--include-tier2",
        action="store_true",
        help="Explicitly enable unified Tier-1+Tier-2 pure-research mode (now enabled by default unless --tier1-only is set).",
    )
    p.add_argument(
        "--emit-vendor",
        action="store_true",
        help="Opt-in: emit commercial Tier-1 vendor manifests (`vendor_trillion_*.json`). Default OFF (stale vendor files are cleaned).",
    )
    p.add_argument(
        "--include-track6",
        action="store_true",
        help="Opt-in: include isolated Track 6 LLM prose ablation shard in CPT/SFT/vendor manifests (default OFF).",
    )
    p.add_argument(
        "--exact-stats-path",
        type=Path,
        default=None,
        help="Optional explicit path to `v2_exact_qwen3_stats.json` (auto-detected under `<v2-root>/manifests/` if omitted).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = run_v2_packager(
        args.v2_root,
        include_tier2=not args.tier1_only,
        include_track6=args.include_track6,
        emit_vendor=args.emit_vendor,
        exact_stats_path=args.exact_stats_path,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
