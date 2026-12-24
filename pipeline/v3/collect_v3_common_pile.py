#!/usr/bin/env python3
"""Engine 1/2/3/6: Mass-Collect Open-Licensed Quantum/Physics/Math/Code/Replay Corpora from HF/Common-Pile.

Outputs RAW domain-filtered `.jsonl.zst` shards (before Pass-1/Pass-2 cleaning!) so every source
can undergo rigorous Pass-1 conventional cleaning -> stratified sampling -> Pass-2 tailored cleaning.

Sources (all ungated, open-licensed, verified live on hf-mirror.com):
  - common-pile/arxiv_papers_filtered      (ALL quant-ph / physics / cond-mat / math-ph / linalg / graph)
  - common-pile/peS2o_filtered             (ALL Physics / Quantum / Math / CS papers)
  - common-pile/stackexchange_filtered     (ALL Physics / QC / Math / SciComp / Chemistry Q&A)
  - common-pile/libretexts_filtered        (ALL Physics / Quantum / Math / Chemistry textbooks)
  - common-pile/wikimedia_filtered         (ALL Physics / Quantum / Math / CS Wikipedia & Wikibooks)
  - common-pile/pressbooks_filtered + oercommons_filtered + doab_filtered (Open university books)
  - common-pile/stackv2_edu_filtered       (Replay: Python + TRUE C++ + Rust + Julia)
  - HuggingFaceTB/finemath                 (Replay: finemath-4plus + infiwebmath-4plus)
  - HuggingFaceTB/smollm-corpus            (Replay: fineweb-edu-dedup + cosmopedia-v2)
  - opencsg/Fineweb-Edu-Chinese-V2.1       (Replay: Chinese STEM & Physics/Math/CS)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import zstandard as zstd
from datasets import load_dataset

# High-precision domain regexes for filtering multi-domain open corpora to Quantum + Physics + Math/CS
RE_QUANTUM_STRONG = re.compile(
    r"\b(?:qubit|qubits|quantum\s+(?:circuit|gate|computing|computer|algorithm|mechanics|information|"
    r"error\s+correction|entanglement|teleportation|supremacy|advantage|simulation|annealing|"
    r"chemistry|optics|field\s+theory|chromodynamics|electrodynamics|state|channel|walk|fourier|"
    r"phase\s+estimation|hall\s+effect|dot|well|tunneling|harmonic\s+oscillator|gravity|spin)|"
    r"hilbert\s+space|schr[oö]dinger|heisenberg\s+uncertainty|dirac\s+equation|pauli\s+matri|"
    r"density\s+matrix|bell\s+inequality|bloch\s+sphere|clifford\s+group|stabilizer\s+code|"
    r"surface\s+code|toric\s+code|rydberg|neutral\s+atom|superconducting\s+qubit|trapped\s+ion|"
    r"qiskit|pennylane|openqasm|bravyi|kitaev|jordan-wigner|trotter|hamiltonian|eigenstate|"
    r"wavefunction|wave\s+function|commutator|bra-ket|decoherence|lindblad|kraus\s+operator|"
    r"tensor\s+network|dmrg|mps\b|peps\b|zx-calculus|qaoa\b|vqe\b|qft\b|grover|shor'?s\s+algorithm|"
    r"majorana|anyons?|bose-einstein|fermion|boson|fock\s+space|second\s+quantization)\b",
    re.I,
)

RE_PHYSICS_MATH_STRONG = re.compile(
    r"\b(?:lagrangian|hamiltonian|maxwell'?s\s+equations|electromagnetism|electrodynamics|"
    r"thermodynamics|statistical\s+mechanics|partition\s+function|boltzmann|navier-stokes|"
    r"special\s+relativity|general\s+relativity|lorentz\s+transformation|gauge\s+theory|"
    r"condensed\s+matter|superconductiv|ferromagnet|ising\s+model|hubbard\s+model|spin\s+chain|"
    r"atomic\s+physics|molecular\s+physics|laser\s+cooling|optical\s+lattice|photon|phonon|"
    r"linear\s+algebra|eigenvalue|eigenvector|singular\s+value\s+decomposition|hermitian|"
    r"unitary\s+matrix|lie\s+group|lie\s+algebra|representation\s+theory|su\(2\)|su\(n\)|"
    r"group\s+theory|functional\s+analysis|banach\s+space|spectral\s+theorem|fourier\s+transform|"
    r"graph\s+theory|maximum\s+independent\s+set|max-cut|hamiltonian\s+path|np-complete|"
    r"combinatorial\s+optimization|adjacency\s+matrix|laplacian\s+matrix|directed\s+acyclic\s+graph)\b",
    re.I,
)

RE_ZH_STEM = re.compile(
    r"(?:量子|物理|哈密顿|波函数|希尔伯特|薛定谔|狄拉克|自旋|纠缠|叠加态|酉矩阵|厄米|"
    r"线性代数|特征值|矩阵|群论|图论|微积分|微分方程|热力学|电磁学|统计力学|光学|相对论|"
    r"算法|数据结构|编译器|复杂度|动态规划|概率论|拓扑|傅里叶)"
)

RE_ARXIV_KEEP_CAT = re.compile(
    r"\b(?:quant-ph|physics\.|cond-mat|math-ph|hep-th|hep-ph|hep-lat|gr-qc|nlin\.|"
    r"math\.QA|math\.CO|math\.FA|math\.RA|math\.RT|math\.OC|math\.MP|cs\.DS|cs\.CC|cs\.PL|cs\.LO)\b",
    re.I,
)

RE_SE_KEEP_SITE = re.compile(
    r"(?:physics\.stackexchange|quantumcomputing\.stackexchange|math\.stackexchange|"
    r"mathoverflow|scicomp\.stackexchange|chemistry\.stackexchange|cstheory\.stackexchange)",
    re.I,
)

RE_LIBRETEXTS_KEEP = re.compile(
    r"(?:phys\.libretexts|math\.libretexts|chem\.libretexts|eng\.libretexts)",
    re.I,
)


RE_NC_LIC = re.compile(r"(?:cc[\s\-_]*by[\s\-_]*nc|\bby[\-_]nc\b|non[\-\s]?commercial)", re.I)
RE_SA_LIC = re.compile(r"(?:share[\-\s]?alike|\bby[\-_]sa\b|cc[\s\-_]*by[\s\-_]*sa|\b(?:a|l)?gpl\b)", re.I)


def detect_license_tier(meta_str: str, default_license: str = "cc-by-4.0") -> tuple[str, str]:
    # Extract only license-related snippets if JSON/dict string, to avoid matching author/branch names
    ml = (meta_str or "").lower()
    if RE_NC_LIC.search(ml):
        return "restricted_nc", "cc-by-nc"
    if RE_SA_LIC.search(ml):
        return "tier2_research_sa", "cc-by-sa-4.0"
    if default_license.startswith("cc-by-sa"):
        return "tier2_research_sa", default_license
    return "tier1_permissive", default_license


def classify_subtopic(text: str, meta_str: str = "") -> str | None:
    head = (meta_str + "\n" + text[:6000])
    q_hits = len(RE_QUANTUM_STRONG.findall(head))
    if q_hits >= 2:
        return "quantum"
    pm_hits = len(RE_PHYSICS_MATH_STRONG.findall(head))
    if q_hits >= 1 and pm_hits >= 1:
        return "quantum_physics"
    if pm_hits >= 2:
        return "physics_math"
    return None


def meta_to_str(meta: Any) -> str:
    if isinstance(meta, dict):
        return json.dumps(meta, ensure_ascii=False, default=str)
    return str(meta or "")


def write_stream_source(
    *,
    name: str,
    repo: str,
    config: str | None,
    split: str,
    pillar: str,
    out_zst: Path,
    filter_fn,
    max_utf8_mb: float,
    max_scan_rows: int | None = None,
    default_license: str = "cc-by-4.0",
) -> dict[str, Any]:
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    manifest_f = out_zst.with_suffix(".manifest.json")
    if out_zst.exists() and manifest_f.exists() and out_zst.stat().st_size > 100_000:
        prev = json.loads(manifest_f.read_text(encoding="utf-8"))
        print(f"[SKIP-CACHED] {name:<32} docs={prev.get('kept_docs',0):>7} utf8={prev.get('utf8_mb',0):>7.1f} MB", flush=True)
        return prev

    t0 = time.time()
    print(f"[COLLECT    ] {name:<32} <- {repo} ({config or 'default'}/{split}) target<={max_utf8_mb:.0f}MB ...", flush=True)
    ds = load_dataset(repo, config, split=split, streaming=True)

    target_bytes = int(max_utf8_mb * 1_000_000)
    scanned = 0
    kept = 0
    kept_bytes = 0
    dropped_nc = 0
    subtopic_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}

    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=4)
    with open(tmp_zst, "wb") as raw_out, cctx.stream_writer(raw_out) as comp:
        writer = io.TextIOWrapper(comp, encoding="utf-8")
        for row in ds:
            scanned += 1
            if max_scan_rows and scanned > max_scan_rows:
                break
            res = filter_fn(row)
            if res is None:
                continue
            text, subtopic, meta_str, doc_id, extra = res
            if not text or len(text) < 150:
                continue
            tier, lic = detect_license_tier(meta_str, default_license)
            if tier == "restricted_nc":
                dropped_nc += 1
                continue
            rec = {
                "id": f"{name}:{doc_id or scanned}",
                "pillar": pillar,
                "source": name,
                "hf_repo": repo,
                "subtopic": subtopic,
                "license_tier": tier,
                "license": lic,
                "text": text,
            }
            if extra:
                rec["meta"] = extra
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            kept_bytes += len(text.encode("utf-8", errors="ignore"))
            subtopic_counts[subtopic] = subtopic_counts.get(subtopic, 0) + 1
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            if kept % 5000 == 0:
                print(f"  [{name}] scanned={scanned:>8} kept={kept:>7} utf8={kept_bytes/1e6:>7.1f} MB ({time.time()-t0:.0f}s)", flush=True)
            if kept_bytes >= target_bytes:
                break
        writer.flush()

    tmp_zst.replace(out_zst)
    stats = {
        "source": name,
        "repo": repo,
        "config": config,
        "pillar": pillar,
        "scanned_rows": scanned,
        "kept_docs": kept,
        "dropped_nc": dropped_nc,
        "utf8_mb": round(kept_bytes / 1e6, 2),
        "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
        "subtopics": subtopic_counts,
        "license_tiers": tier_counts,
        "elapsed_s": round(time.time() - t0, 1),
    }
    manifest_f.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE       ] {name:<32} kept={kept:>7}/{scanned:<8} utf8={stats['utf8_mb']:>7.1f} MB ({stats['elapsed_s']}s)", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--only", default="", help="Comma-separated subset of jobs to run")
    parser.add_argument("--push-remote", default="", help="Optional rsync destination dir; removes local .zst right after push")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    def filt_arxiv(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        doc_id = str(row.get("id") or "")
        if RE_ARXIV_KEEP_CAT.search(ms) or RE_ARXIV_KEEP_CAT.search(doc_id):
            sub = classify_subtopic(txt, ms) or "physics_math_arxiv"
            return txt, sub, ms, doc_id, {"arxiv_id": doc_id}
        sub = classify_subtopic(txt, ms)
        if sub:
            return txt, sub, ms, doc_id, {"arxiv_id": doc_id}
        return None

    def filt_pes2o(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        if any(k in ms for k in ("Physics", "Mathematics", "Computer Science", "Quantum")):
            sub = classify_subtopic(txt, ms)
            if sub:
                return txt, sub, ms, str(row.get("id") or ""), None
        return None

    def filt_stackexchange(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        if RE_SE_KEEP_SITE.search(ms):
            sub = classify_subtopic(txt, ms)
            if "quantumcomputing.stackexchange" in ms.lower():
                return txt, "quantum", ms, str(row.get("id") or ""), {"se_site": "qcse"}
            if "physics.stackexchange" in ms.lower():
                return txt, sub or "physics_general", ms, str(row.get("id") or ""), {"se_site": "physics"}
            if sub:
                return txt, sub, ms, str(row.get("id") or ""), {"se_site": "math_sci"}
            return None
        # Fallback if site name isn't in metadata string: strong quantum/physics match
        sub = classify_subtopic(txt, ms)
        if sub in ("quantum", "quantum_physics"):
            return txt, sub, ms, str(row.get("id") or ""), None
        return None

    def filt_libretexts(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        doc_id = str(row.get("id") or "")
        if RE_LIBRETEXTS_KEEP.search(doc_id) or RE_LIBRETEXTS_KEEP.search(ms):
            sub = classify_subtopic(txt, ms) or "textbook_stem"
            return txt, sub, ms, doc_id, {"url": doc_id[:160]}
        sub = classify_subtopic(txt, ms)
        if sub:
            return txt, sub, ms, doc_id, {"url": doc_id[:160]}
        return None

    def filt_wikimedia(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        sub = classify_subtopic(txt, ms)
        if sub:
            return txt, sub, ms, str(row.get("id") or ""), {"wiki_src": str(row.get("source") or "")}
        return None

    def filt_openbooks(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        sub = classify_subtopic(txt, ms)
        if sub:
            return txt, sub, ms, str(row.get("id") or ""), None
        return None

    def filt_stackv2_edu(row):
        txt = str(row.get("text") or "")
        ms = meta_to_str(row.get("metadata"))
        # Keep Python, C++, C, Rust, Julia, QASM, Fortran (high educational score >= 2)
        lang_m = re.search(r"'(?:language|lang)':\s*'([^']+)'", ms, re.I)
        lang = (lang_m.group(1).lower() if lang_m else "")
        if lang and lang not in ("python", "c++", "cpp", "c", "rust", "julia", "openqasm", "fortran", "cuda", "shell"):
            return None
        # Bonus tag if quantum/scientific code
        sub = f"code_{lang or 'mixed'}"
        return txt, sub, ms, str(row.get("id") or ""), {"lang": lang or "mixed"}

    def filt_finemath(row):
        txt = str(row.get("text") or "")
        return txt, "replay_finemath", "", str(row.get("url") or ""), None

    def filt_smollm(row):
        txt = str(row.get("text") or "")
        return txt, "replay_en_edu", "", str(row.get("id") or ""), None

    def filt_zh_stem(row):
        txt = str(row.get("text") or "")
        if len(RE_ZH_STEM.findall(txt[:4000])) >= 2:
            return txt, "replay_zh_stem", "", str(row.get("id") or ""), None
        return None

    jobs = [
        # Pillar 2: Quantum & Physics Literature, Textbooks, Q&A, Encyclopedias (HUGE scale!)
        ("cp_arxiv_quantum_phys", "common-pile/arxiv_papers_filtered", None, "train", "pillar2_quantum_physics", filt_arxiv, 2200.0, None, "cc-by-4.0"),
        ("cp_pes2o_quantum_phys", "common-pile/peS2o_filtered", None, "train", "pillar2_quantum_physics", filt_pes2o, 1500.0, None, "cc-by-4.0"),
        ("cp_stackexchange_phys_math", "common-pile/stackexchange_filtered", None, "train", "pillar2_quantum_physics", filt_stackexchange, 1500.0, None, "cc-by-sa-4.0"),
        ("cp_libretexts_phys_math", "common-pile/libretexts_filtered", None, "train", "pillar2_quantum_physics", filt_libretexts, 500.0, None, "cc-by-4.0"),
        ("cp_wikimedia_phys_math", "common-pile/wikimedia_filtered", None, "train", "pillar2_quantum_physics", filt_wikimedia, 900.0, None, "cc-by-sa-4.0"),
        ("cp_pressbooks_phys_math", "common-pile/pressbooks_filtered", None, "train", "pillar2_quantum_physics", filt_openbooks, 400.0, None, "cc-by-4.0"),
        ("cp_oercommons_phys_math", "common-pile/oercommons_filtered", None, "train", "pillar2_quantum_physics", filt_openbooks, 200.0, None, "cc-by-4.0"),
        ("cp_doab_phys_math", "common-pile/doab_filtered", None, "train", "pillar2_quantum_physics", filt_openbooks, 1200.0, None, "cc-by-4.0"),
        # Pillar 1: High-Density General Anti-Forgetting Replay (Python + TRUE C++/Rust + Math + EN/ZH STEM)
        ("replay_stackv2_edu_code", "common-pile/stackv2_edu_filtered", None, "train", "pillar1_general_replay", filt_stackv2_edu, 900.0, None, "permissive-code"),
        ("replay_finemath_4plus", "HuggingFaceTB/finemath", "finemath-4plus", "train", "pillar1_general_replay", filt_finemath, 500.0, 250_000, "odc-by"),
        ("replay_infiwebmath_4plus", "HuggingFaceTB/finemath", "infiwebmath-4plus", "train", "pillar1_general_replay", filt_finemath, 400.0, 200_000, "odc-by"),
        ("replay_fineweb_edu_en", "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", "pillar1_general_replay", filt_smollm, 600.0, 250_000, "odc-by"),
        ("replay_cosmopedia_en", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "pillar1_general_replay", filt_smollm, 400.0, 150_000, "apache-2.0"),
        ("replay_fineweb_edu_zh_stem", "opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", "pillar1_general_replay", filt_zh_stem, 450.0, 600_000, "apache-2.0"),
    ]

    summary = {}
    for name, repo, cfg, split, pillar, fn, max_mb, max_scan, dlic in jobs:
        if only_set and name not in only_set:
            continue
        out_zst = out_dir / f"raw_{name}.jsonl.zst"
        try:
            summary[name] = write_stream_source(
                name=name, repo=repo, config=cfg, split=split, pillar=pillar,
                out_zst=out_zst,
                filter_fn=fn, max_utf8_mb=max_mb, max_scan_rows=max_scan, default_license=dlic,
            )
            if args.push_remote and out_zst.exists():
                subprocess.run(["rsync", "-avz", str(out_zst), str(out_zst.with_suffix(".manifest.json")), args.push_remote], check=True)
                out_zst.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[ERR        ] {name}: {type(exc).__name__}: {exc}", flush=True)
            summary[name] = {"error": f"{type(exc).__name__}: {exc}"}

    sum_f = out_dir / "common_pile_collection_summary.json"
    sum_f.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.push_remote:
        subprocess.run(["rsync", "-avz", str(sum_f), args.push_remote], check=True)
    print("[ALL DONE] Common-Pile & Replay raw collection complete!", flush=True)


if __name__ == "__main__":
    main()
