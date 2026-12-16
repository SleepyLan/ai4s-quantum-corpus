"""Track 6 (P1 Isolated Ablation): Strictly Grounded Local-LLM WRAP & EntiGraph Prose Synthesis.

Runs via Slurm on 1x RTX 4090 GPU using `~/run/yhj/envs/qco/bin/python` + locally cached
`~/run/yhj/models/Qwen3-8B` in strict `enable_thinking=False` (`/no_think`) BF16 batched mode.

HARD SAFETY RULES:
  1. STRICTLY restricted to clean Tier-1 commercial-permissive PROSE / PAPERS / DOCS:
     - `arxiv_quant_ph_compilation_papers` (strictly `license == "CC-BY-4.0"`)
     - `openqasm3_and_qir_spec` (spec/docs only)
     - `qiskit_transpiler_migration_docs` (latest docs/guides only)
     - `pennylane_official_demos` (prose/tutorial sections)
     - `f3a_neutral_atom_core` / `f3b_neutral_atom_pulse` docs (`quera_bloqade_kirin`,
       `pasqal_pulser`, `mqt_qmap`, `baqis_zap`, `ucla_vast_enola`, `ucla_vast_zac`)
     NEVER ingests `circuit_qasm`, raw OpenQASM circuits, or Clifford+T algebra!
  2. Two paper-backed styles tagged cleanly in `lineage.synthesis_style` for A/B ablation:
     - Style 6A (`wrap_textbook_en`, `wrap_summary_zh`): WRAP Pedagogical Rephrasing (`arXiv:2401.16380`)
     - Style 6B (`entigraph_crossdoc_en`): EntiGraph Cross-Document Entity Linking (`arXiv:2409.07431`)
  3. Strict post-generation grounding & anti-slop filter (`validate_track6_output`):
     rejects hedging/meta chatter, `<think>` bleed, template slop, legacy Qiskit 0.x symbols,
     broken LaTeX, degenerate n-gram repetition, verbatim copying, or <60% key-anchor grounding,
     followed by 4-layer `eval_isolated` decontamination + exact deduplication.
  4. Checkpointed & resumable (`--resume`), atomic `.jsonl.zst` output (with automatic `zstd` CLI
     fallback when Python `zstandard` is absent in `qco`), 0 bytes written to `~`.

CLI:
  python3 -m pipeline.aug_track6_llm_prose \\
      --v2-base ~/run/yhj/ai4s_corpus_v2/base \\
      --out-dir ~/run/yhj/ai4s_corpus_v2/synthetic_ablation/track6_llm_prose \\
      --model-path ~/run/yhj/models/Qwen3-8B \\
      --max-records 1500 --batch-size 8 --resume
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import itertools
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .aug_track5_knowledge import (
    BILINGUAL_QUANTUM_ONTOLOGY,
    check_ast_valid,
    check_legacy_qiskit_0x_symbols,
)
from .aug_verifier import (
    DualAntiLeakageGuard,
    SafeAtomicJsonlWriter,
    iter_jsonl_safe,
)
from .cleaners import clean_text_hygiene
from .common import (
    atomic_write_json,
    build_record,
    classify_license_tier,
    estimate_tokens,
    find_record_files,
    sha256_text,
    utc_now_iso,
    write_provenance_manifest,
)
from .dedup_decontam import (
    ExactDeduplicator,
    is_pure_qasm_text,
    strip_synthetic_header,
    tokenize_for_ngrams,
)
from .validate import validate_record_schema


TRACK6_GENERATOR_VERSION = "track6-llm-prose/2.0.0"
TRACK6_OUTPUT_FILENAME = "track6_llm_prose_ablation.jsonl.zst"
TRACK6_STATS_FILENAME = "track6_stats.json"
TRACK6_CHECKPOINT_FILENAME = "track6_checkpoint.ndjson"


# ---------------------------------------------------------------------------
# 1. Strict Prose-Only Tier-1 Source Allowlist & Raw-Circuit Guard
# ---------------------------------------------------------------------------

ALLOWED_PROSE_SOURCES: frozenset[str] = frozenset(
    {
        "arxiv_quant_ph_compilation_papers",
        "arxiv_quant_ph_ccby4",
        "openqasm3_and_qir_spec",
        "qiskit_transpiler_migration_docs",
        "pennylane_official_demos",
        "quera_bloqade_kirin",
        "pasqal_pulser",
        "mqt_qmap",
        "baqis_zap",
        "ucla_vast_enola",
        "ucla_vast_zac",
    }
)

ALLOWED_PROSE_MODALITIES: frozenset[str] = frozenset(
    {"doc_markdown", "paper_latex", "notebook"}
)

_RE_QASM_GATE_LINE = re.compile(
    r"^\s*(?:"
    r"OPENQASM\s+\d+(?:\.\d+)?\s*;"
    r"|(?:qreg|creg)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\d+\]\s*;"
    r"|(?:qubit|bit)\s*(?:\[\d+\])?\s+[A-Za-z_][A-Za-z0-9_]*\s*;"
    r"|(?:cx|cz|h|x|y|z|s|sdg|t|tdg|rx|ry|rz|u|u1|u2|u3|ccx|swap)\s*(?:\([^)]*\))?\s+"
    r"(?:[A-Za-z_][A-Za-z0-9_]*\[\d+\]|\$\d+|q\d+)"
    r")",
    re.IGNORECASE,
)
_RE_LATEX_PREAMBLE_NOISE = re.compile(
    r"(?:preamble|macros|defs|packages|tikz|qpics)\.tex$|(?:^|/)qpics/",
    re.IGNORECASE,
)
_RE_OLD_QISKIT_DOC_VERSION = re.compile(r"docs/api/qiskit/2\.[0-5]/", re.IGNORECASE)
_RE_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def is_eligible_track6_seed(rec: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """HARD SAFETY GATE: allow ONLY clean Tier-1 prose/papers/docs; reject all QASM/circuits."""
    if str(rec.get("split_role") or "") == "eval_only_isolated":
        return False, "eval_split_role"
    lic = str(rec.get("license") or "UNKNOWN")
    if classify_license_tier(lic) != "tier1_permissive":
        return False, "non_tier1_license"

    sid = str(rec.get("source_id") or "").lower().replace("-", "_")
    qs = rec.get("quality_signals") or {}
    v2_bucket = str(qs.get("v2_bucket") or "")
    mod = str(rec.get("modality") or "")

    # Never touch raw circuits or structured dumps
    if mod == "circuit_qasm" or mod not in ALLOWED_PROSE_MODALITIES:
        return False, f"disallowed_modality:{mod}"

    if sid not in ALLOWED_PROSE_SOURCES and v2_bucket not in (
        "f3a_neutral_atom_core",
        "f3b_neutral_atom_pulse",
    ):
        return False, f"disallowed_source:{sid}"

    # Strictly enforce CC-BY-4.0 on arXiv papers
    if "arxiv" in sid and lic.strip().upper() != "CC-BY-4.0":
        return False, "arxiv_non_ccby4"

    spath = str((rec.get("lineage") or {}).get("source_path") or "")
    if _RE_OLD_QISKIT_DOC_VERSION.search(spath):
        return False, "old_qiskit_doc_version"
    if _RE_LATEX_PREAMBLE_NOISE.search(spath):
        return False, "latex_preamble_or_tikz"
    if spath.lower().endswith((".qasm", ".qc", ".json", ".csv", ".yaml", ".yml")):
        return False, "non_prose_extension"

    raw_text = strip_synthetic_header(str(rec.get("text") or "")).strip()
    if len(raw_text) < 280:
        return False, "too_short"
    if is_pure_qasm_text(raw_text) or "OPENQASM 2.0;" in raw_text[:200] or "OPENQASM 3.0;" in raw_text[:200]:
        return False, "raw_qasm_body"

    # Reject if majority of lines look like bare QASM/Clifford+T gate lists
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if lines:
        gate_lines = sum(1 for ln in lines[:80] if _RE_QASM_GATE_LINE.match(ln))
        if gate_lines / max(1, min(len(lines), 80)) >= 0.40:
            return False, "circuit_gate_density_too_high"

    return True, None


# ---------------------------------------------------------------------------
# 2. Domain Entity Lexicon & EntiGraph Cross-Document Entity Pairing
# ---------------------------------------------------------------------------

# Canonical entity -> list of surface patterns (case-insensitive boundary matched)
DOMAIN_ENTITY_LEXICON: Dict[str, Tuple[str, ...]] = {
    "OpenQASM 3.0": (r"OpenQASM\s*3(?:\.0)?", r"\bstdgates\.inc\b", r"\bopenqasm3\b"),
    "QIR": (r"\bQIR\b", r"Quantum Intermediate Representation"),
    "CZ gate": (r"\bCZ\s+gate\b", r"\bcontrolled-Z\b", r"\bCZ\b"),
    "CNOT gate": (r"\bCNOT\b", r"\bCX\s+gate\b", r"\bcontrolled-NOT\b"),
    "Clifford+T": (r"Clifford\+T", r"Clifford\s*\+\s*T"),
    "T-count": (r"\bT-count\b", r"\bT\s+count\b", r"\bT-gate\s+count\b"),
    "T-depth": (r"\bT-depth\b", r"\bT\s+depth\b"),
    "ZX-calculus": (r"ZX-calculus", r"ZX\s+calculus", r"\bPyZX\b"),
    "spider fusion": (r"spider\s+fusion", r"\bZ-spider\b", r"\bX-spider\b"),
    "phase polynomial": (r"phase\s+polynomial", r"phase-polynomial"),
    "phase teleportation": (r"phase\s+teleportation",),
    "circuit extraction": (r"circuit\s+extraction", r"\bgFlow\b", r"\bg-flow\b"),
    "Rydberg blockade": (r"Rydberg\s+blockade", r"blockade\s+radius"),
    "AOD shuttling": (r"\bAOD\b", r"atom\s+shuttling", r"acousto-optic\s+deflector", r"\bDPQA\b"),
    "SLM traps": (r"\bSLM\b", r"spatial\s+light\s+modulator", r"optical\s+tweezer"),
    "zoned architecture": (r"zoned\s+architecture", r"entanglement\s+zone", r"storage\s+zone"),
    "Rabi frequency": (r"Rabi\s+frequency", r"\\Omega"),
    "detuning": (r"\bdetuning\b", r"\\delta"),
    "neutral atom": (r"neutral[- ]atom", r"Rydberg\s+atom"),
    "Bloqade": (r"\bBloqade\b", r"\bKirin\b"),
    "Pulser": (r"\bPulser\b", r"Pasqal"),
    "MQT QMAP": (r"\bQMAP\b", r"MQT\s+QMAP"),
    "EstimatorV2": (r"\bEstimatorV2\b", r"\bStatevectorEstimator\b"),
    "SamplerV2": (r"\bSamplerV2\b", r"\bStatevectorSampler\b"),
    "SparsePauliOp": (r"\bSparsePauliOp\b",),
    "PauliEvolutionGate": (r"\bPauliEvolutionGate\b",),
    "Lie-Trotter": (r"Lie-Trotter", r"\bTrotterization\b", r"\bTrotter\b", r"Suzuki-Trotter"),
    "transpiler pass manager": (r"pass\s+manager", r"\bPassManager\b", r"generate_preset_pass_manager", r"\btranspiler\b"),
    "BackendV2 Target": (r"\bBackendV2\b", r"\bTarget\b"),
    "dynamic circuits": (r"dynamic\s+circuit", r"\bif_test\b", r"mid-circuit\s+measurement"),
    "QAOA": (r"\bQAOA\b", r"Quantum Approximate Optimization"),
    "MaxCut": (r"\bMaxCut\b", r"Max-Cut"),
    "VQE": (r"\bVQE\b", r"Variational Quantum Eigensolver"),
    "barren plateau": (r"barren\s+plateau",),
    "parameter-shift rule": (r"parameter-shift", r"parameter\s+shift"),
    "Jordan-Wigner": (r"Jordan-Wigner",),
    "Bravyi-Kitaev": (r"Bravyi-Kitaev",),
    "Hamiltonian simulation": (r"Hamiltonian\s+simulation", r"time\s+evolution"),
    "surface code": (r"surface\s+code", r"lattice\s+surgery"),
    "magic state distillation": (r"magic\s+state", r"magic-state"),
    "stabilizer": (r"\bstabilizer\b", r"Gottesman-Knill", r"\bClifford\s+group\b"),
    "QFT": (r"\bQFT\b", r"Quantum Fourier Transform"),
    "QPE": (r"\bQPE\b", r"Quantum Phase Estimation"),
    "Grover": (r"\bGrover\b", r"amplitude\s+amplification"),
    "QSVT": (r"\bQSVT\b", r"Quantum Singular Value Transformation"),
    "PennyLane": (r"\bPennyLane\b", r"\bqml\.qnode\b"),
    "Qiskit": (r"\bQiskit\b", r"\bQuantumCircuit\b"),
    "equivalence checking": (r"equivalence\s+checking", r"\bQCEC\b", r"unitary\s+equivalence"),
    "qubit routing": (r"qubit\s+routing", r"SWAP\s+insertion", r"\bSABRE\b", r"layout\s+synthesis"),
    "Toffoli": (r"\bToffoli\b", r"\bCCX\b", r"\bCCZ\b"),
}

_COMPILED_ENTITY_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    ent: [re.compile(p, re.IGNORECASE) for p in pats]
    for ent, pats in DOMAIN_ENTITY_LEXICON.items()
}

# EN -> ZH authoritative anchor mapping (derived from Track 5D ontology for ZH grounding checks)
_EN_TO_ZH_ANCHOR_HINTS: Dict[str, Tuple[str, ...]] = {}
for _en_t, _zh_t, _cat, _sym, _ee, _ze in BILINGUAL_QUANTUM_ONTOLOGY:
    _zh_clean = re.sub(r"[（()）]", " ", _zh_t)
    _zh_parts = tuple(p.strip() for p in re.split(r"[\s、/]+", _zh_clean) if len(p.strip()) >= 2)
    _EN_TO_ZH_ANCHOR_HINTS[_en_t.lower()] = _zh_parts

_EXTRA_ZH_HINTS: Dict[str, Tuple[str, ...]] = {
    "openqasm": ("OpenQASM", "量子汇编"),
    "qir": ("QIR", "量子中间表示"),
    "clifford": ("Clifford", "克利福德"),
    "zx-calculus": ("ZX", "蜘蛛"),
    "t-count": ("T 门", "T门", "T-count"),
    "t-depth": ("T 深度", "T深度", "T-depth"),
    "rydberg": ("里德堡", "Rydberg", "阻塞"),
    "blockade": ("阻塞", "blockade"),
    "shuttling": ("穿梭", "搬运", "移动"),
    "aod": ("AOD", "声光偏转器"),
    "slm": ("SLM", "空间光调制器"),
    "neutral atom": ("中性原子", "原子阵列"),
    "trotter": ("Trotter", "乘积公式", "演化"),
    "hamiltonian": ("哈密顿量", "Hamiltonian"),
    "transpiler": ("转译", "编译", "通道"),
    "pass manager": ("通道管理器", "转译器", "PassManager"),
    "qaoa": ("QAOA", "近似优化"),
    "maxcut": ("最大割", "MaxCut"),
    "vqe": ("VQE", "变分量子本征求解"),
    "qft": ("QFT", "量子傅里叶"),
    "grover": ("Grover", "振幅放大", "搜索"),
    "stabilizer": ("稳定子", "stabilizer"),
    "surface code": ("表面码", "容错"),
    "routing": ("路由", "映射", "SWAP"),
    "equivalence": ("等价", "酉等价"),
    "rabi": ("拉比", "Rabi", "Ω"),
    "detuning": ("失谐", "detuning", "δ"),
    "cz": ("CZ", "受控 Z", "受控Z"),
    "cnot": ("CNOT", "CX", "受控非"),
    "pennylane": ("PennyLane", "qml"),
    "qiskit": ("Qiskit", "QuantumCircuit"),
    "bloqade": ("Bloqade", "Kirin"),
    "pulser": ("Pulser", "脉冲"),
    "estimatorv2": ("Estimator", "StatevectorEstimator", "期望值"),
    "samplerv2": ("Sampler", "StatevectorSampler", "采样"),
    "sparsepauliop": ("SparsePauliOp", "泡利算符"),
    "spider": ("蜘蛛", "融合"),
    "phase polynomial": ("相位多项式",),
}


@dataclass
class ProseChunk:
    chunk_id: str
    seed_record_id: str
    source_id: str
    source_path: str
    source_url: str
    commit: Optional[str]
    license_name: str
    modality: str
    text: str
    est_tokens: int
    entities: List[str]


def extract_domain_entities(text: str) -> List[str]:
    """Extract canonical domain entities mentioned in `text`."""
    found: List[str] = []
    for ent, pats in _COMPILED_ENTITY_PATTERNS.items():
        if any(p.search(text) for p in pats):
            found.append(ent)
    return found


def chunk_prose_record(
    rec: Dict[str, Any],
    *,
    min_tokens: int = 120,
    target_tokens: int = 850,
    max_tokens: int = 1300,
    max_chunks_per_doc: int = 6,
) -> List[ProseChunk]:
    """Split a clean Tier-1 prose/LaTeX/notebook record into coherent self-contained chunks."""
    body = strip_synthetic_header(str(rec.get("text") or "")).strip()
    if not body:
        return []
    mod = str(rec.get("modality") or "doc_markdown")
    sid = str(rec.get("source_id") or "unknown")
    lin = rec.get("lineage") or {}
    spath = str(lin.get("source_path") or "unknown")
    surl = str(lin.get("source_url") or "local")
    commit = lin.get("commit")
    lic = str(rec.get("license") or "Apache-2.0")
    rid = str(rec.get("id") or sha256_text(body)[:16])

    # Split along double newlines while keeping LaTeX display equations intact
    raw_blocks = re.split(r"\n{2,}", body)
    merged_blocks: List[str] = []
    in_env = 0
    buf: List[str] = []
    for blk in raw_blocks:
        b = blk.strip()
        if not b:
            continue
        buf.append(b)
        opens = len(re.findall(r"\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}", b))
        closes = len(re.findall(r"\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}", b))
        in_env = max(0, in_env + opens - closes)
        # Also avoid splitting inside an unclosed fenced code block
        fence_parity = "\n\n".join(buf).count("```") % 2
        if in_env == 0 and fence_parity == 0:
            merged_blocks.append("\n\n".join(buf))
            buf = []
    if buf:
        merged_blocks.append("\n\n".join(buf))

    chunks_text: List[str] = []
    cur: List[str] = []
    cur_toks = 0
    for blk in merged_blocks:
        btoks = estimate_tokens(blk, modality=mod)
        if btoks > max_tokens:
            if cur:
                chunks_text.append("\n\n".join(cur))
                cur = []
                cur_toks = 0
            # Soft truncate oversized single paragraph on sentence boundary
            limit_chars = max_tokens * 3
            cut = blk[:limit_chars]
            last_dot = max(cut.rfind(". "), cut.rfind("\n"))
            if last_dot > limit_chars // 2:
                cut = cut[: last_dot + 1]
            chunks_text.append(cut.strip())
            continue
        if cur and (cur_toks + btoks > target_tokens):
            chunks_text.append("\n\n".join(cur))
            cur = [blk]
            cur_toks = btoks
        else:
            cur.append(blk)
            cur_toks += btoks
    if cur:
        chunks_text.append("\n\n".join(cur))

    out: List[ProseChunk] = []
    for cidx, ctext in enumerate(chunks_text):
        if len(out) >= max_chunks_per_doc:
            break
        ctoks = estimate_tokens(ctext, modality=mod)
        if ctoks < min_tokens or ctoks > max_tokens + 250:
            continue
        ents = extract_domain_entities(ctext)
        if not ents:
            continue
        cid = f"{sid}:{sha256_text(f'{rid}:{cidx}:{ctext[:120]}')[:16]}"
        out.append(
            ProseChunk(
                chunk_id=cid,
                seed_record_id=rid,
                source_id=sid,
                source_path=spath,
                source_url=surl,
                commit=commit,
                license_name=lic,
                modality=mod,
                text=ctext,
                est_tokens=ctoks,
                entities=ents,
            )
        )
    return out


@dataclass
class SynthesisTask:
    task_id: str
    style: str  # "wrap_textbook_en" | "wrap_summary_zh" | "entigraph_crossdoc_en"
    system_prompt: str
    user_prompt: str
    seed_chunks: List[ProseChunk]
    linked_entities: List[str] = field(default_factory=list)


def build_entigraph_pairs(
    chunks: Sequence[ProseChunk],
    *,
    max_pairs: int,
    seed: int = 20261215,
) -> List[Tuple[ProseChunk, ProseChunk, Tuple[str, str]]]:
    """Deterministically build cross-document `(chunk_A, chunk_B, (entity_1, entity_2))` EntiGraph pairs.

    Prefers pairs from distinct source documents (and cross-source pairs) sharing 2 domain entities
    (or bridging two distinct entities via a shared anchor entity).
    """
    rng = random.Random(seed + 601)
    by_entity: Dict[str, List[int]] = defaultdict(list)
    for idx, ch in enumerate(chunks):
        for ent in ch.entities:
            by_entity[ent].append(idx)

    # Candidate pairs sharing >= 2 entities OR sharing 1 anchor entity while introducing a complementary entity
    scored_pairs: List[Tuple[int, int, int, Tuple[str, str]]] = []
    seen_doc_pairs: Set[Tuple[str, str]] = set()
    ent_list = sorted(by_entity.keys())
    rng.shuffle(ent_list)

    for ent in ent_list:
        idxs = list(by_entity[ent])
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        idxs = idxs[:40]
        for a_pos in range(len(idxs)):
            i = idxs[a_pos]
            ca = chunks[i]
            for b_pos in range(a_pos + 1, min(len(idxs), a_pos + 12)):
                j = idxs[b_pos]
                cb = chunks[j]
                if ca.seed_record_id == cb.seed_record_id:
                    continue
                dp_key = (min(ca.chunk_id, cb.chunk_id), max(ca.chunk_id, cb.chunk_id))
                if dp_key in seen_doc_pairs:
                    continue
                shared = sorted(set(ca.entities) & set(cb.entities))
                if not shared:
                    continue
                if len(shared) >= 2:
                    epair = (shared[0], shared[1])
                    score = 3
                else:
                    # Anchor entity shared by both + salient partner entity present in either doc
                    other_ents = [e for e in (ca.entities + cb.entities) if e != shared[0]]
                    if not other_ents:
                        continue
                    epair = (shared[0], other_ents[0])
                    score = 2
                if ca.source_id != cb.source_id:
                    score += 2  # strongly reward genuine cross-source EntiGraph synthesis!
                seen_doc_pairs.add(dp_key)
                scored_pairs.append((score, i, j, epair))
                if len(scored_pairs) >= max_pairs * 6:
                    break
            if len(scored_pairs) >= max_pairs * 6:
                break
        if len(scored_pairs) >= max_pairs * 6:
            break

    # Sort highest-value cross-source multi-entity pairs first with deterministic jitter
    scored_pairs.sort(key=lambda t: (-t[0], sha256_text(f"{seed}:{t[1]}:{t[2]}")))
    # Cap per-chunk reuse so EntiGraph remains diverse across documents
    chunk_uses: Counter[int] = Counter()
    max_reuse = 4
    selected: List[Tuple[ProseChunk, ProseChunk, Tuple[str, str]]] = []
    for _score, i, j, epair in scored_pairs:
        if len(selected) >= max_pairs:
            break
        if chunk_uses[i] >= max_reuse or chunk_uses[j] >= max_reuse:
            continue
        chunk_uses[i] += 1
        chunk_uses[j] += 1
        selected.append((chunks[i], chunks[j], epair))
    return selected


def build_track6_tasks(
    chunks: Sequence[ProseChunk],
    *,
    max_records: int = 1500,
    seed: int = 20261215,
    oversample_factor: float = 1.25,
) -> List[SynthesisTask]:
    """Build balanced WRAP (EN textbook + ZH technical summary) and EntiGraph tasks."""
    rng = random.Random(seed + 602)
    if not chunks:
        return []

    total_tasks = max(1, int(math.ceil(max_records * oversample_factor)))
    n_wrap_en = max(1, int(round(total_tasks * 0.40)))
    n_wrap_zh = max(1, int(round(total_tasks * 0.25)))
    n_entigraph = max(1, total_tasks - n_wrap_en - n_wrap_zh)

    ordered = list(chunks)
    rng.shuffle(ordered)
    tasks: List[SynthesisTask] = []

    sys_wrap_en = (
        "You are a quantum computing textbook editor. Rewrite ONLY facts present in the provided "
        "source excerpt into a clear, self-contained technical section followed by 2 concise concept-check "
        "Q&A pairs. Preserve every mathematical equation, LaTeX expression, symbol, and API name verbatim. "
        "Do NOT invent facts, do NOT use legacy Qiskit 0.x APIs (execute, Aer.get_backend, BasicAer, c_if), "
        "and output directly without preamble, meta commentary, or hedging."
    )
    sys_wrap_zh = (
        "你是量子计算与量子编译领域的权威中文技术编辑。严格依据给定的英文原始资料，撰写一篇精炼、严谨的"
        "中文技术解读与 2 道概念自测问答。必须原样保留关键英文术语、API 名称与 LaTeX 数学公式，"
        "严禁编造原文未提及的结论，严禁出现 Qiskit 0.x 废弃接口，严禁输出开场白、寒暄或自我质疑。"
    )
    sys_entigraph = (
        "You are a technical research synthesizer. Given two grounded quantum computing source excerpts "
        "and two target domain concepts, write a concise comparative and connective technical note explaining "
        "how the two excerpts relate through those concepts. Cite ONLY facts, definitions, equations, and APIs "
        "present in Excerpt A and Excerpt B. Do NOT invent unstated facts, do NOT emit legacy Qiskit 0.x APIs, "
        "and output directly with zero preamble or hedging."
    )

    for idx in range(min(n_wrap_en, len(ordered))):
        ch = ordered[idx]
        tid = f"t6_wrap_en:{sha256_text(ch.chunk_id + ':en')[:16]}"
        user_p = (
            f"Source: {ch.source_id} ({ch.source_path})\n"
            f"Key concepts: {', '.join(ch.entities[:8])}\n\n"
            f"--- SOURCE EXCERPT ---\n{ch.text}\n--- END EXCERPT ---\n\n"
            "Write a structured textbook explanation (with Markdown headings) and 2 concept-check Q&A pairs "
            "grounded strictly in the source excerpt above."
        )
        tasks.append(
            SynthesisTask(
                task_id=tid,
                style="wrap_textbook_en",
                system_prompt=sys_wrap_en,
                user_prompt=user_p,
                seed_chunks=[ch],
                linked_entities=list(ch.entities[:6]),
            )
        )

    zh_pool = list(chunks)
    rng.shuffle(zh_pool)
    for idx in range(min(n_wrap_zh, len(zh_pool))):
        ch = zh_pool[idx]
        tid = f"t6_wrap_zh:{sha256_text(ch.chunk_id + ':zh')[:16]}"
        user_p = (
            f"资料来源：{ch.source_id}（{ch.source_path}）\n"
            f"核心概念：{', '.join(ch.entities[:8])}\n\n"
            f"--- SOURCE EXCERPT ---\n{ch.text}\n--- END EXCERPT ---\n\n"
            "请严格基于上述原文撰写结构化中文技术要点总结（保留核心英文专有名词与 LaTeX 公式）并附 2 道中文概念问答。"
        )
        tasks.append(
            SynthesisTask(
                task_id=tid,
                style="wrap_summary_zh",
                system_prompt=sys_wrap_zh,
                user_prompt=user_p,
                seed_chunks=[ch],
                linked_entities=list(ch.entities[:6]),
            )
        )

    pairs = build_entigraph_pairs(chunks, max_pairs=n_entigraph, seed=seed)
    for ca, cb, (e1, e2) in pairs:
        tid = f"t6_entigraph:{sha256_text(f'{ca.chunk_id}:{cb.chunk_id}:{e1}:{e2}')[:16]}"
        user_p = (
            f"Target Entity Pair: ({e1}, {e2})\n\n"
            f"--- EXCERPT A ({ca.source_id} :: {ca.source_path}) ---\n{ca.text[:2200]}\n--- END EXCERPT A ---\n\n"
            f"--- EXCERPT B ({cb.source_id} :: {cb.source_path}) ---\n{cb.text[:2200]}\n--- END EXCERPT B ---\n\n"
            f"Synthesize a grounded technical analysis connecting `{e1}` and `{e2}` using ONLY facts from "
            "Excerpt A and Excerpt B. Explicitly address both concepts and clearly distinguish what comes from each excerpt."
        )
        tasks.append(
            SynthesisTask(
                task_id=tid,
                style="entigraph_crossdoc_en",
                system_prompt=sys_entigraph,
                user_prompt=user_p,
                seed_chunks=[ca, cb],
                linked_entities=[e1, e2],
            )
        )

    # Interleave styles deterministically so even partial/max_records runs maintain balanced A/B mix
    by_style: Dict[str, List[SynthesisTask]] = defaultdict(list)
    for t in tasks:
        by_style[t.style].append(t)
    interleaved: List[SynthesisTask] = []
    style_order = ["wrap_textbook_en", "entigraph_crossdoc_en", "wrap_summary_zh"]
    queues = [by_style[s] for s in style_order if by_style[s]]
    for grp in itertools.zip_longest(*queues):
        for item in grp:
            if item is not None:
                interleaved.append(item)
    return interleaved


# ---------------------------------------------------------------------------
# 3. Strict Post-Generation Grounding & Anti-Slop Filter (`validate_track6_output`)
# ---------------------------------------------------------------------------

_ANTI_SLOP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("think_bleed", re.compile(r"</?think>", re.IGNORECASE)),
    ("ai_self_ref", re.compile(r"\b(?:as an ai|i am an ai|as a language model|i cannot fulfill|i apologize)\b", re.IGNORECASE)),
    ("chat_preamble", re.compile(r"^\s*(?:sure[,!]|certainly[,!]|of course[,!]|here is the rewritten|here's a rewritten|below is the rewritten|好的[，,！!]|当然[，,！!])", re.IGNORECASE)),
    ("hedging_loop", re.compile(r"\b(?:wait,\s*let me|hold on,\s*let me|let me double[- ]check|actually,\s*wait|wait a second)\b", re.IGNORECASE)),
    ("chat_outro", re.compile(r"\b(?:hope this helps|feel free to ask|let me know if you)\b", re.IGNORECASE)),
    ("template_slop", re.compile(r"(?:security reviewer during final release review|build_research_row|source-to-schema mapping|roadmap-vs-demonstration split)", re.IGNORECASE)),
)

_RE_FENCED_PY = re.compile(r"```(?:python|py)\s*\n([\s\S]*?)```", re.IGNORECASE)
_RE_LATEX_BEGIN = re.compile(r"\\begin\{([a-zA-Z*]+)\}")
_RE_LATEX_END = re.compile(r"\\end\{([a-zA-Z*]+)\}")
_RE_MATH_IDENT = re.compile(r"\\(?:frac|sum|prod|sqrt|Omega|delta|theta|phi|pi|sigma|ket|bra|rangle|langle|otimes|dagger|text)\b")
_RE_TECH_TOKEN = re.compile(r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9_]*|[a-z]+_[a-z0-9_]+|[A-Z]{2,}[0-9]*)\b")


def check_latex_integrity(text: str) -> Tuple[bool, Optional[str]]:
    """Verify balanced inline/display `$` delimiters (ignoring fenced code blocks) and LaTeX environments."""
    # Strip fenced code blocks before checking LaTeX delimiters
    prose = re.sub(r"```[\s\S]*?```", "", text)
    # Remove escaped \$
    prose = prose.replace(r"\$", "")
    # Remove display $$ pairs first
    if prose.count("$$") % 2 != 0:
        return False, "unbalanced_display_latex_dollars"
    prose_no_dd = prose.replace("$$", "")
    # Ignore inline code spans `...`
    prose_no_code = re.sub(r"`[^`\n]+`", "", prose_no_dd)
    if prose_no_code.count("$") % 2 != 0:
        return False, "unbalanced_inline_latex_dollars"

    begins = _RE_LATEX_BEGIN.findall(prose_no_code)
    ends = _RE_LATEX_END.findall(prose_no_code)
    if Counter(begins) != Counter(ends):
        return False, "unbalanced_latex_environments"
    return True, None


def extract_seed_key_anchors(
    seed_texts: Sequence[str],
    *,
    linked_entities: Sequence[str] = (),
    max_anchors: int = 12,
) -> List[str]:
    """Extract salient technical anchors (domain entities, API identifiers, LaTeX commands) from seed(s)."""
    combined = "\n\n".join(seed_texts)
    anchors: List[str] = []
    seen_low: Set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip()
        if not t or len(t) < 2:
            return
        low = t.lower()
        if low in seen_low or low in {"http", "https", "true", "false", "none", "utf", "ascii", "todo"}:
            return
        seen_low.add(low)
        anchors.append(t)

    # 1. Explicit linked entities first (highest priority)
    for ent in linked_entities:
        _add(ent)

    # 2. Domain entities found in seed text(s)
    for ent in extract_domain_entities(combined):
        _add(ent)
        if len(anchors) >= max_anchors:
            return anchors[:max_anchors]

    # 3. Frequent CamelCase / snake_case / acronym technical identifiers in seed (bounded so helper vars don't dominate)
    tech_cap = min(max_anchors, len(anchors) + (2 if len(anchors) >= 4 else 5))
    tech_counts = Counter(_RE_TECH_TOKEN.findall(combined))
    for tok, _cnt in tech_counts.most_common(20):
        if len(anchors) >= tech_cap:
            break
        if len(tok) >= 3:
            _add(tok)

    # 4. LaTeX math symbols if present
    math_counts = Counter(_RE_MATH_IDENT.findall(combined))
    for tok, _cnt in math_counts.most_common(4):
        if len(anchors) >= max_anchors:
            break
        _add(tok)

    return anchors[:max_anchors]


def _anchor_present_in_output(anchor: str, output_text: str, output_lower: str, *, allow_zh_equiv: bool) -> bool:
    """Check whether a seed anchor (or its canonical lexicon/ZH equivalent) appears in `output_text`."""
    low = anchor.lower()
    if low in output_lower:
        return True
    # Check entity lexicon surface synonyms
    if anchor in _COMPILED_ENTITY_PATTERNS:
        if any(p.search(output_text) for p in _COMPILED_ENTITY_PATTERNS[anchor]):
            return True
    # Sub-token match for multi-word English entity names (e.g. "transpiler pass manager" -> "pass manager")
    words = [w for w in re.findall(r"[A-Za-z0-9_+-]+", low) if len(w) >= 3]
    if len(words) >= 2 and all(w in output_lower for w in words):
        return True
    if allow_zh_equiv:
        if low in _EN_TO_ZH_ANCHOR_HINTS:
            if any(zh_tok in output_text for zh_tok in _EN_TO_ZH_ANCHOR_HINTS[low]):
                return True
        for key, zh_variants in _EXTRA_ZH_HINTS.items():
            if key in low or low in key:
                if any(v.lower() in output_lower or v in output_text for v in zh_variants):
                    return True
    return False


def _max_ngram_repetition(text: str, n: int = 6) -> int:
    toks = tokenize_for_ngrams(text)
    if len(toks) < n:
        return 0
    counts = Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    return max(counts.values(), default=0)


def _verbatim_copy_ratio(output_text: str, seed_texts: Sequence[str], n: int = 8) -> float:
    out_toks = tokenize_for_ngrams(output_text)
    if len(out_toks) < n:
        return 0.0
    seed_ngrams: Set[Tuple[str, ...]] = set()
    for st in seed_texts:
        stoks = tokenize_for_ngrams(st)
        for i in range(max(0, len(stoks) - n + 1)):
            seed_ngrams.add(tuple(stoks[i : i + n]))
    if not seed_ngrams:
        return 0.0
    total = len(out_toks) - n + 1
    hits = sum(1 for i in range(total) if tuple(out_toks[i : i + n]) in seed_ngrams)
    return round(hits / max(1, total), 4)


def validate_track6_output(
    output_text: str,
    seed_texts: Sequence[str],
    *,
    style: str,
    linked_entities: Sequence[str] = (),
    min_grounding_overlap: float = 0.60,
    max_copy_ratio: float = 0.85,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Strict Post-Generation Grounding & Anti-Slop Filter for Track 6 LLM outputs.

    Returns `(passed, rejection_reasons, quality_metrics)`.
    """
    reasons: List[str] = []
    cleaned, sig = clean_text_hygiene(output_text or "", scrub_secrets=True)
    is_zh = style.endswith("_zh")
    est_toks = estimate_tokens(cleaned, modality="doc_markdown")
    cjk_chars = len(_RE_CJK_CHAR.findall(cleaned))
    cjk_ratio = round(cjk_chars / max(1, len(cleaned)), 4)

    # 1. Length, hygiene, secret, mojibake checks
    if not cleaned or len(cleaned) < (120 if is_zh else 180):
        reasons.append("too_short")
    if est_toks < 45:
        reasons.append("too_few_tokens")
    if est_toks > 3500:
        reasons.append("too_long")
    if sig["alnum_ratio"] < 0.35:
        reasons.append("low_alnum_ratio")
    if sig["has_mojibake"]:
        reasons.append("has_mojibake")
    if sig["has_secret_match"]:
        reasons.append("has_secret_match")
    if is_zh and cjk_ratio < 0.18:
        reasons.append(f"insufficient_cjk_ratio:{cjk_ratio}")

    # 2. Hedging / meta-chatter / think-bleed / template slop check
    for tag, pat in _ANTI_SLOP_PATTERNS:
        if pat.search(cleaned):
            reasons.append(f"anti_slop:{tag}")

    # 2b. HARD PROSE-ONLY OUTPUT GUARD: reject raw OPENQASM / dense gate-list leakage & qwalk holdout
    if re.search(r"\bOPENQASM\s+\d+(?:\.\d+)?\s*;", cleaned):
        reasons.append("raw_qasm_output_forbidden")
    if re.search(r"\bqwalk\b", cleaned, re.IGNORECASE):
        reasons.append("holdout_qwalk_token")
    all_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if all_lines:
        gate_out_lines = sum(1 for ln in all_lines if _RE_QASM_GATE_LINE.match(ln))
        if gate_out_lines >= 4 and (gate_out_lines / len(all_lines)) >= 0.30:
            reasons.append(f"dense_gate_list_output:{gate_out_lines}/{len(all_lines)}")

    # 3. Degenerate repetition check
    max_6gram = _max_ngram_repetition(cleaned, n=6)
    if max_6gram >= 4:
        reasons.append(f"repetitive_6gram:{max_6gram}")
    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if len(ln.strip()) >= 20]
    if non_empty_lines:
        top_line_rep = Counter(non_empty_lines).most_common(1)[0][1]
        if top_line_rep >= 4:
            reasons.append(f"repetitive_line:{top_line_rep}")

    # 4. Legacy Qiskit 0.x symbol & embedded Python AST gate
    legacy_hits = check_legacy_qiskit_0x_symbols(cleaned)
    if legacy_hits:
        reasons.append(f"legacy_qiskit_0x:{legacy_hits[0]}")
    py_blocks = _RE_FENCED_PY.findall(cleaned)
    for py_blk in py_blocks:
        ok_ast, _ = check_ast_valid(py_blk)
        if not ok_ast:
            reasons.append("broken_python_code_block")
            break

    # 5. LaTeX integrity check
    latex_ok, latex_err = check_latex_integrity(cleaned)
    if not latex_ok and latex_err:
        reasons.append(latex_err)

    # 6. Seed technical-term / entity grounding check (>= 60% overlap!)
    anchors = extract_seed_key_anchors(seed_texts, linked_entities=linked_entities, max_anchors=10)
    out_lower = cleaned.lower()
    matched_anchors = [
        a for a in anchors if _anchor_present_in_output(a, cleaned, out_lower, allow_zh_equiv=is_zh)
    ]
    grounding_ratio = round(len(matched_anchors) / max(1, len(anchors)), 4) if anchors else 1.0
    if anchors and grounding_ratio < min_grounding_overlap:
        reasons.append(f"low_grounding_overlap:{grounding_ratio:.2f}<{min_grounding_overlap:.2f}")

    # For EntiGraph cross-document synthesis, BOTH target entities and BOTH excerpts must be grounded!
    if style.startswith("entigraph") and len(linked_entities) >= 2:
        for ent in linked_entities[:2]:
            if not _anchor_present_in_output(ent, cleaned, out_lower, allow_zh_equiv=is_zh):
                reasons.append(f"missing_entigraph_entity:{ent}")
        if len(seed_texts) >= 2:
            for s_idx, st in enumerate(seed_texts[:2]):
                sub_anchors = extract_seed_key_anchors([st], max_anchors=6)
                if sub_anchors:
                    sub_hits = sum(
                        1 for a in sub_anchors if _anchor_present_in_output(a, cleaned, out_lower, allow_zh_equiv=is_zh)
                    )
                    if sub_hits == 0:
                        reasons.append(f"ungrounded_excerpt_{s_idx}")

    # 7. Anti-verbatim-copy check (only for same-language EN styles)
    copy_ratio = 0.0 if is_zh else _verbatim_copy_ratio(cleaned, seed_texts, n=8)
    if not is_zh and copy_ratio > max_copy_ratio:
        reasons.append(f"verbatim_copy_too_high:{copy_ratio:.2f}")

    metrics: Dict[str, Any] = {
        "est_tokens": est_toks,
        "cjk_ratio": cjk_ratio,
        "seed_anchors_total": len(anchors),
        "seed_anchors_matched": len(matched_anchors),
        "grounding_overlap": grounding_ratio,
        "verbatim_8gram_copy_ratio": copy_ratio,
        "max_6gram_repeat": max_6gram,
        "python_blocks_checked": len(py_blocks),
        "latex_ok": latex_ok,
    }
    return len(reasons) == 0, reasons, metrics


# ---------------------------------------------------------------------------
# 4. Local Qwen3-8B `/no_think` Batched BF16 Generator
# ---------------------------------------------------------------------------

def _configure_offline_hf_env() -> None:
    """Enforce strictly offline HF loading and Slurm-safe CUDA allocator env vars."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def _ensure_zstd_in_path() -> None:
    if shutil.which("zstd"):
        return
    for cand in (
        Path.home() / "run" / "yhj" / "envs" / "ai4s-data" / "bin",
        Path("/usr/bin"),
        Path("/usr/local/bin"),
    ):
        if (cand / "zstd").is_file():
            os.environ["PATH"] = f"{cand}:{os.environ.get('PATH', '')}"
            break


class Qwen3NoThinkGenerator:
    """Batched BF16 local `Qwen3-8B` generator strictly locked to `enable_thinking=False`."""

    def __init__(
        self,
        model_path: Path,
        *,
        max_input_tokens: int = 2048,
        max_new_tokens: int = 850,
        temperature: float = 0.35,
        top_p: float = 0.90,
        repetition_penalty: float = 1.08,
    ) -> None:
        _configure_offline_hf_env()
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.torch = torch
        self.model_path = Path(model_path)
        self.max_input_tokens = int(max_input_tokens)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            trust_remote_code=False,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model.eval()

    def _format_chat_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Fallback for older tokenizers without enable_thinking kwarg
            messages_fallback = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{user_prompt}\n/no_think"},
            ]
            return self.tokenizer.apply_chat_template(
                messages_fallback,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_batch(self, tasks: Sequence[SynthesisTask]) -> List[str]:
        if not tasks:
            return []
        prompts = [self._format_chat_prompt(t.system_prompt, t.user_prompt) for t in tasks]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_tokens,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])

        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=(self.temperature > 0.0),
                temperature=self.temperature if self.temperature > 0.0 else None,
                top_p=self.top_p if self.temperature > 0.0 else None,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        gen_tokens = outputs[:, input_len:]
        decoded = self.tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        return [d.strip() for d in decoded]


# ---------------------------------------------------------------------------
# 5. Seed Discovery, Checkpointing, Decontamination & Pipeline Orchestrator
# ---------------------------------------------------------------------------

def discover_track6_prose_chunks(
    v2_base: Path,
    *,
    max_chunks: int = 4000,
    seed: int = 20261215,
) -> Tuple[List[ProseChunk], Counter[str]]:
    """Discover clean Tier-1 prose/papers/docs chunks under `<v2-base>/train_tier1_permissive/`."""
    counts: Counter[str] = Counter()
    chunks: List[ProseChunk] = []
    rng = random.Random(seed + 600)

    t1_dir = Path(v2_base) / "train_tier1_permissive"
    if not t1_dir.is_dir():
        t1_dir = Path(v2_base)
    shards = [
        p
        for p in find_record_files(t1_dir)
        if "eval_isolated" not in p.parts
        and "train_tier2_research" not in p.parts
        and "quarantine" not in p.parts
    ]

    by_source_chunks: Dict[str, List[ProseChunk]] = defaultdict(list)
    for shard in shards:
        for _, rec in iter_jsonl_safe(shard):
            counts["records_scanned"] += 1
            ok, reason = is_eligible_track6_seed(rec)
            if not ok:
                counts[f"skipped_{(reason or 'ineligible').split(':')[0]}"] += 1
                continue
            counts["eligible_docs"] += 1
            doc_chunks = chunk_prose_record(rec)
            sid = str(rec.get("source_id") or "unknown")
            by_source_chunks[sid].extend(doc_chunks)
            counts[f"chunks_{sid}"] += len(doc_chunks)

    # Balanced round-robin draw across allowed prose sources so no single doc repo dominates
    for sid in list(by_source_chunks.keys()):
        rng.shuffle(by_source_chunks[sid])
    sids = sorted(by_source_chunks.keys())
    cursors = {sid: 0 for sid in sids}
    while len(chunks) < max_chunks and sids:
        progressed = False
        for sid in list(sids):
            idx = cursors[sid]
            pool = by_source_chunks[sid]
            if idx < len(pool):
                chunks.append(pool[idx])
                cursors[sid] = idx + 1
                progressed = True
                if len(chunks) >= max_chunks:
                    break
            else:
                sids.remove(sid)
        if not progressed:
            break

    counts["selected_chunks"] = len(chunks)
    return chunks, counts


def _strictest_tier1_license(licenses: Sequence[str]) -> str:
    """Return strictest Tier-1 license among seed excerpts (CC-BY-4.0 > Apache-2.0 > BSD > MIT)."""
    cleaned = [lic.strip() for lic in licenses if lic and lic.strip()]
    if not cleaned:
        return "Apache-2.0"
    if len(set(cleaned)) == 1:
        return cleaned[0]
    for pref in ("CC-BY-4.0", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "MIT"):
        for c in cleaned:
            if pref.lower() in c.lower():
                return pref
    return cleaned[0]


def _build_track6_record(
    task: SynthesisTask,
    generated_text: str,
    val_metrics: Dict[str, Any],
    *,
    model_name: str,
) -> Dict[str, Any]:
    cleaned_text, sig = clean_text_hygiene(generated_text, scrub_secrets=True)
    sig["v2_bucket"] = "synthetic_ablation_track6_llm_prose"
    sig["verification"] = {
        "oracle_tier": "V-Prose-Grounding",
        "verified": True,
        "style": task.style,
        **val_metrics,
    }
    seed_sources = sorted({c.source_id for c in task.seed_chunks})
    seed_parents = [c.seed_record_id for c in task.seed_chunks]
    lic = _strictest_tier1_license([c.license_name for c in task.seed_chunks])
    is_zh = task.style.endswith("_zh")
    lang = "zh+en" if is_zh else "en"
    stage_tag = "stage_3_decay" if is_zh else "stage_1_quantum_base"
    primary = task.seed_chunks[0]

    return build_record(
        source_id="ai4s_v2_track6_llm_prose_ablation",
        source_name="AI4S V2 Track 6 Grounded LLM Prose Ablation (WRAP + EntiGraph)",
        split_role="train_pretrain",
        domain="quantum_computing",
        subdomain="scientific_prose_ablation",
        modality="doc_markdown",
        language=lang,
        license_name=lic,
        stage_tag=stage_tag,
        text=cleaned_text,
        structured={
            "synthesis_style": task.style,
            "linked_entities": list(task.linked_entities),
            "seed_chunk_ids": [c.chunk_id for c in task.seed_chunks],
            "grounding_metrics": val_metrics,
        },
        quality_signals=sig,
        parent_id=primary.seed_record_id,
        lineage={
            "source_url": primary.source_url,
            "source_path": f"track6/{task.style}/{task.task_id}.md",
            "commit": primary.commit,
            "fetched_at": utc_now_iso(),
            "parent_id": primary.seed_record_id,
            "synthesis_track": "track6_llm_prose_ablation",
            "synthesis_style": task.style,
            "generator_version": TRACK6_GENERATOR_VERSION,
            "generator_model": model_name,
            "enable_thinking": False,
            "seed_source_ids": seed_sources,
            "seed_parent_ids": seed_parents,
            "is_llm_synthetic": True,
        },
    )


def run_track6(
    *,
    v2_base: Path,
    out_dir: Path,
    model_path: Path,
    max_records: int = 1500,
    batch_size: int = 8,
    seed: int = 20261215,
    resume: bool = True,
    min_grounding_overlap: float = 0.60,
    qco_eval_hashes: Optional[Path] = None,
    dry_run_prompts: bool = False,
    generate_fn: Optional[Callable[[Sequence[SynthesisTask]], List[str]]] = None,
) -> Dict[str, Any]:
    """End-to-end Track 6 pipeline with checkpointing, strict grounding filter, and atomic .jsonl.zst."""
    t0 = time.monotonic()
    _configure_offline_hf_env()
    _ensure_zstd_in_path()
    v2_base = Path(v2_base)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = Path(model_path).name or "Qwen3-8B"

    # 1. Build 5-layer DualAntiLeakageGuard over eval_isolated (+ eval_isolated_stress & optional qco eval_hashes)
    dual_guard = DualAntiLeakageGuard(eval_hashes_path=qco_eval_hashes)
    for rel in ("eval_isolated", "eval_isolated_stress"):
        edir = v2_base / rel
        if edir.is_dir():
            dual_guard.load_eval_isolated_dir(edir)
    decontam = dual_guard.contam_index

    # 2. Discover strictly prose-only Tier-1 chunks & construct WRAP + EntiGraph tasks
    chunks, chunk_counts = discover_track6_prose_chunks(
        v2_base, max_chunks=max(400, max_records * 3), seed=seed
    )
    tasks = build_track6_tasks(chunks, max_records=max_records, seed=seed)

    if dry_run_prompts:
        preview = {
            "track": "track6_llm_prose_ablation",
            "dry_run": True,
            "chunk_counts": dict(sorted(chunk_counts.items())),
            "total_tasks": len(tasks),
            "by_style": dict(Counter(t.style for t in tasks)),
            "sample_tasks": [
                {
                    "task_id": t.task_id,
                    "style": t.style,
                    "linked_entities": t.linked_entities,
                    "seed_sources": [c.source_id for c in t.seed_chunks],
                    "user_prompt_head": t.user_prompt[:400],
                }
                for t in tasks[:6]
            ],
        }
        atomic_write_json(out_dir / "track6_dry_run_prompts.json", preview)
        return preview

    # 3. Load checkpoint if resuming
    ckpt_path = out_dir / TRACK6_CHECKPOINT_FILENAME
    processed_task_ids: Set[str] = set()
    accepted_records: List[Dict[str, Any]] = []
    exact_dedup = ExactDeduplicator()
    style_attempted: Counter[str] = Counter()
    style_kept: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()

    if resume and ckpt_path.is_file():
        with open(ckpt_path, "r", encoding="utf-8") as cf:
            for line in cf:
                s = line.strip()
                if not s:
                    continue
                try:
                    entry = json.loads(s)
                except json.JSONDecodeError:
                    continue
                tid = str(entry.get("task_id") or "")
                if tid:
                    processed_task_ids.add(tid)
                st = str(entry.get("style") or "unknown")
                style_attempted[st] += 1
                if entry.get("status") == "accepted" and isinstance(entry.get("record"), dict):
                    rec = entry["record"]
                    if exact_dedup.check_and_insert(rec) is None:
                        accepted_records.append(rec)
                        style_kept[st] += 1
                else:
                    for r in entry.get("reasons") or ["checkpoint_rejected"]:
                        rejection_reasons[str(r).split(":")[0]] += 1

    # 4. Initialize generator only if more tasks are needed
    remaining_tasks = [t for t in tasks if t.task_id not in processed_task_ids]
    if len(accepted_records) < max_records and remaining_tasks:
        if generate_fn is None:
            gen = Qwen3NoThinkGenerator(model_path=model_path)
            run_batch_fn: Callable[[Sequence[SynthesisTask]], List[str]] = gen.generate_batch
        else:
            run_batch_fn = generate_fn

        stop_requested = False

        def _handle_sigterm(signum: int, frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        prev_handler = None
        if hasattr(signal, "SIGTERM"):
            try:
                prev_handler = signal.signal(signal.SIGTERM, _handle_sigterm)
            except Exception:
                prev_handler = None

        try:
            with open(ckpt_path, "a", encoding="utf-8", newline="\n") as ckpt_f:
                for b_start in range(0, len(remaining_tasks), max(1, batch_size)):
                    if stop_requested or len(accepted_records) >= max_records:
                        break
                    batch = remaining_tasks[b_start : b_start + max(1, batch_size)]
                    outputs = run_batch_fn(batch)
                    for task, raw_out in zip(batch, outputs):
                        if len(accepted_records) >= max_records:
                            break
                        style_attempted[task.style] += 1
                        seed_texts = [c.text for c in task.seed_chunks]
                        ok, reasons, metrics = validate_track6_output(
                            raw_out,
                            seed_texts,
                            style=task.style,
                            linked_entities=task.linked_entities,
                            min_grounding_overlap=min_grounding_overlap,
                        )
                        if not ok:
                            for r in reasons:
                                rejection_reasons[r.split(":")[0]] += 1
                            ckpt_f.write(
                                json.dumps(
                                    {
                                        "task_id": task.task_id,
                                        "style": task.style,
                                        "status": "rejected",
                                        "reasons": reasons,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            continue

                        rec = _build_track6_record(task, raw_out, metrics, model_name=model_name)
                        errs, _ = validate_record_schema(rec, strict_license=True)
                        if errs:
                            rejection_reasons["schema_error"] += 1
                            ckpt_f.write(
                                json.dumps(
                                    {
                                        "task_id": task.task_id,
                                        "style": task.style,
                                        "status": "rejected",
                                        "reasons": [f"schema:{errs[0]}"],
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            continue

                        ok_dual, dual_reason = dual_guard.check_synthesized_record(rec)
                        if not ok_dual:
                            rejection_reasons["decontam_hit"] += 1
                            ckpt_f.write(
                                json.dumps(
                                    {
                                        "task_id": task.task_id,
                                        "style": task.style,
                                        "status": "rejected",
                                        "reasons": [f"decontam:{dual_reason or 'dual_guard'}"],
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            continue

                        if exact_dedup.check_and_insert(rec) is not None:
                            rejection_reasons["exact_duplicate"] += 1
                            continue

                        accepted_records.append(rec)
                        style_kept[task.style] += 1
                        ckpt_f.write(
                            json.dumps(
                                {
                                    "task_id": task.task_id,
                                    "style": task.style,
                                    "status": "accepted",
                                    "record": rec,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    ckpt_f.flush()
                    os.fsync(ckpt_f.fileno())
        finally:
            if prev_handler is not None and hasattr(signal, "SIGTERM"):
                try:
                    signal.signal(signal.SIGTERM, prev_handler)
                except Exception:
                    pass

    # 5. Atomically materialize verified records into .jsonl.zst (safe under zstd CLI fallback in qco env!)
    out_file = out_dir / TRACK6_OUTPUT_FILENAME
    total_tokens = 0
    grounding_scores: List[float] = []
    with SafeAtomicJsonlWriter(out_file) as writer:
        for rec in accepted_records[:max_records]:
            writer.write(rec)
            total_tokens += int(rec.get("est_tokens") or 0)
            ver = (rec.get("quality_signals") or {}).get("verification") or {}
            if isinstance(ver.get("grounding_overlap"), (int, float)):
                grounding_scores.append(float(ver["grounding_overlap"]))

    assert writer.stats is not None
    elapsed_s = round(time.monotonic() - t0, 2)
    avg_grounding = round(sum(grounding_scores) / max(1, len(grounding_scores)), 4)

    stats: Dict[str, Any] = {
        "track": "track6_llm_prose_ablation",
        "generator_version": TRACK6_GENERATOR_VERSION,
        "generator_model": model_name,
        "enable_thinking": False,
        "is_llm_synthetic": True,
        "generated_at": utc_now_iso(),
        "elapsed_seconds": elapsed_s,
        "output_file": str(out_file),
        "output_sha256": writer.stats.sha256,
        "output_bytes": writer.stats.byte_size,
        "checkpoint_file": str(ckpt_path),
        "eval_index_summary": decontam.summary(),
        "dual_guard_summary": dual_guard.summary(),
        "chunk_discovery_counts": dict(sorted(chunk_counts.items())),
        "totals": {
            "tasks_planned": len(tasks),
            "attempted": sum(style_attempted.values()),
            "kept": writer.stats.record_count,
            "acceptance_rate": round(writer.stats.record_count / max(1, sum(style_attempted.values())), 4),
            "total_est_tokens": total_tokens,
            "avg_grounding_overlap": avg_grounding,
        },
        "by_style": {
            st: {
                "attempted": style_attempted[st],
                "kept": style_kept[st],
                "acceptance_rate": round(style_kept[st] / max(1, style_attempted[st]), 4),
            }
            for st in ("wrap_textbook_en", "wrap_summary_zh", "entigraph_crossdoc_en")
        },
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
    }

    atomic_write_json(out_dir / TRACK6_STATS_FILENAME, stats)
    write_provenance_manifest(
        out_dir,
        stage="synthetic_v2_track6_ablation",
        source_meta={
            "source_id": "ai4s_v2_track6_llm_prose_ablation",
            "source_name": "AI4S V2 Track 6 Grounded LLM Prose Ablation (WRAP + EntiGraph)",
            "license_tier": "tier1_permissive",
            "is_llm_synthetic": True,
            "generator_model": model_name,
            "enable_thinking": False,
        },
        files=[
            {
                "filename": out_file.name,
                "record_count": writer.stats.record_count,
                "byte_size": writer.stats.byte_size,
                "sha256": writer.stats.sha256,
            }
        ],
        counts={"record_count": writer.stats.record_count, "est_tokens": total_tokens},
        extra={"stats_file": TRACK6_STATS_FILENAME, "avg_grounding_overlap": avg_grounding},
    )
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Track 6 (Isolated Ablation): Grounded Local Qwen3-8B (/no_think) WRAP & EntiGraph Prose Synthesis"
    )
    p.add_argument("--v2-base", type=Path, required=True, help="Path to V2 base directory (train_tier1_permissive/ + eval_isolated/)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for isolated Track 6 ablation shard")
    p.add_argument("--model-path", type=Path, default=Path.home() / "run/yhj/models/Qwen3-8B", help="Local HF model directory (default: ~/run/yhj/models/Qwen3-8B)")
    p.add_argument("--max-records", type=int, default=1500, help="Target verified prose records (default: 1500)")
    p.add_argument("--batch-size", type=int, default=8, help="GPU generation batch size (default: 8 for 1x 4090)")
    p.add_argument("--seed", type=int, default=20261215, help="Deterministic random seed")
    p.add_argument("--min-grounding", type=float, default=0.60, help="Minimum seed key-anchor overlap ratio (default: 0.60)")
    p.add_argument("--qco-eval-hashes", type=Path, default=None, help="Optional path to qco_scaling eval_hashes.json for dual anti-leakage guard")
    p.add_argument("--resume", action="store_true", help="Resume from existing track6_checkpoint.ndjson if present")
    p.add_argument("--dry-run-prompts", action="store_true", help="Build chunks, EntiGraph pairs, and prompts without loading GPU model")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stats = run_track6(
        v2_base=args.v2_base,
        out_dir=args.out_dir,
        model_path=args.model_path,
        max_records=args.max_records,
        batch_size=args.batch_size,
        seed=args.seed,
        resume=args.resume,
        min_grounding_overlap=args.min_grounding,
        qco_eval_hashes=args.qco_eval_hashes,
        dry_run_prompts=args.dry_run_prompts,
    )
    print(json.dumps(stats.get("totals") or stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
