#!/usr/bin/env python3
"""Engine 4: Mass GitHub Collector for 55+ Quantum SDK, Compiler, Simulator, QEC, Physics & Textbook Repos.

Collects RAW (lightly parsed from repo tree, BEFORE Pass-1/Pass-2 cleaning!) shards onto HPC Lustre:
  - `raw_github_quantum_courses_books.jsonl.zst`:
      Error Correction Zoo (`eczoo_data`), OpenStax (Univ Physics, College Physics, Calculus, Chem),
      IBM Quantum Learning 16 courses (`Qiskit/documentation`), PennyLane QML demos, Microsoft QuantumKatas,
      QuTiP Tutorials, DeepMind Formal Quantum Computation.
  - `raw_github_quantum_sdk_code.jsonl.zst`:
      50+ modern Quantum SDKs, compilers, simulators, QEC decoders, neutral-atom tools, photonics,
      MQT full suite, tensor-network & quantum many-body physics repos (Python, C++, Rust, Julia, QASM, Q#).
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import zstandard as zstd

# (repo_key, github_url, license_spdx, license_tier, allowed_exts, subtopic)
COURSE_BOOK_REPOS: list[tuple[str, str, str, str, tuple[str, ...], str]] = [
    ("eczoo_data", "https://github.com/errorcorrectionzoo/eczoo_data.git", "CC-BY-SA-4.0", "tier2_research_sa", (".yml", ".yaml", ".md"), "qec_encyclopedia"),
    ("openstax_univ_physics", "https://github.com/openstax/osbooks-university-physics-bundle.git", "CC-BY-4.0", "tier1_permissive", (".cnxml",), "physics_textbook"),
    ("openstax_college_physics", "https://github.com/openstax/osbooks-college-physics-bundle.git", "CC-BY-4.0", "tier1_permissive", (".cnxml",), "physics_textbook"),
    ("openstax_calculus", "https://github.com/openstax/osbooks-calculus-bundle.git", "CC-BY-4.0", "tier1_permissive", (".cnxml",), "math_textbook"),
    ("openstax_chemistry", "https://github.com/openstax/osbooks-chemistry-bundle.git", "CC-BY-4.0", "tier1_permissive", (".cnxml",), "chem_textbook"),
    ("qiskit_documentation", "https://github.com/Qiskit/documentation.git", "Apache-2.0", "tier1_permissive", (".md", ".mdx", ".ipynb"), "ibm_quantum_learning"),
    ("pennylane_qml_demos", "https://github.com/PennyLaneAI/qml.git", "Apache-2.0", "tier1_permissive", (".py", ".rst", ".md"), "quantum_tutorials"),
    ("microsoft_quantum_katas", "https://github.com/microsoft/QuantumKatas.git", "MIT", "tier1_permissive", (".ipynb", ".md", ".qs"), "quantum_tutorials"),
    ("qutip_tutorials", "https://github.com/qutip/qutip-tutorials.git", "BSD-3-Clause", "tier1_permissive", (".md", ".ipynb"), "quantum_physics_tutorials"),
    ("deepmind_formal_quantum", "https://github.com/google-deepmind/formal-quantum-computation.git", "Apache-2.0", "tier1_permissive", (".lean", ".md"), "formal_quantum_proofs"),
]

SDK_CODE_REPOS: list[tuple[str, str, str, str, tuple[str, ...], str]] = [
    # Qiskit 2.x ecosystem
    ("qiskit_core", "https://github.com/Qiskit/qiskit.git", "Apache-2.0", "tier1_permissive", (".py", ".rs", ".qasm"), "qiskit_sdk"),
    ("qiskit_aer", "https://github.com/Qiskit/qiskit-aer.git", "Apache-2.0", "tier1_permissive", (".py", ".hpp", ".cpp"), "qiskit_sdk"),
    ("qiskit_ibm_runtime", "https://github.com/Qiskit/qiskit-ibm-runtime.git", "Apache-2.0", "tier1_permissive", (".py", ".md"), "qiskit_sdk"),
    ("qiskit_nature", "https://github.com/qiskit-community/qiskit-nature.git", "Apache-2.0", "tier1_permissive", (".py", ".ipynb"), "quantum_chemistry"),
    ("qiskit_dynamics", "https://github.com/qiskit-community/qiskit-dynamics.git", "Apache-2.0", "tier1_permissive", (".py", ".ipynb"), "quantum_physics_sim"),
    ("qiskit_algorithms", "https://github.com/qiskit-community/qiskit-algorithms.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_algorithms"),
    ("qiskit_optimization", "https://github.com/qiskit-community/qiskit-optimization.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_algorithms"),
    ("qiskit_experiments", "https://github.com/qiskit-community/qiskit-experiments.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_calibration"),
    ("qiskit_ml", "https://github.com/qiskit-community/qiskit-machine-learning.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_ml"),
    ("qiskit_mthree", "https://github.com/Qiskit/mthree.git", "Apache-2.0", "tier1_permissive", (".py", ".pyx"), "error_mitigation"),
    # PennyLane / Xanadu
    ("pennylane_core", "https://github.com/PennyLaneAI/pennylane.git", "Apache-2.0", "tier1_permissive", (".py",), "pennylane_sdk"),
    ("pennylane_catalyst", "https://github.com/PennyLaneAI/catalyst.git", "Apache-2.0", "tier1_permissive", (".py", ".cpp", ".hpp"), "quantum_compiler"),
    ("strawberryfields", "https://github.com/XanaduAI/strawberryfields.git", "Apache-2.0", "tier1_permissive", (".py", ".rst"), "photonic_quantum"),
    ("mrmustard", "https://github.com/XanaduAI/MrMustard.git", "Apache-2.0", "tier1_permissive", (".py",), "photonic_quantum"),
    # Google Quantum AI
    ("cirq_core", "https://github.com/quantumlib/Cirq.git", "Apache-2.0", "tier1_permissive", (".py",), "cirq_sdk"),
    ("recirq", "https://github.com/quantumlib/ReCirq.git", "Apache-2.0", "tier1_permissive", (".py",), "cirq_sdk"),
    ("qualtran", "https://github.com/quantumlib/Qualtran.git", "Apache-2.0", "tier1_permissive", (".py", ".ipynb"), "ftqc_compilation"),
    ("openfermion", "https://github.com/quantumlib/OpenFermion.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_chemistry"),
    ("stim", "https://github.com/quantumlib/Stim.git", "Apache-2.0", "tier1_permissive", (".py", ".cc", ".h", ".md"), "qec_simulator"),
    # Compilers & ZX & OpenQASM/QIR
    ("tket", "https://github.com/CQCL/tket.git", "Apache-2.0", "tier1_permissive", (".py", ".hpp", ".cpp"), "quantum_compiler"),
    ("bqskit", "https://github.com/BQSKit/bqskit.git", "BSD-3-Clause", "tier1_permissive", (".py", ".rs"), "quantum_compiler"),
    ("pyzx", "https://github.com/zxcalc/pyzx.git", "Apache-2.0", "tier1_permissive", (".py",), "zx_calculus"),
    ("quizx", "https://github.com/zxcalc/quizx.git", "Apache-2.0", "tier1_permissive", (".rs", ".py"), "zx_calculus"),
    ("cuda_quantum", "https://github.com/NVIDIA/cuda-quantum.git", "Apache-2.0", "tier1_permissive", (".py", ".cpp", ".h", ".rst"), "cudaq_compiler"),
    ("qrisp", "https://github.com/eclipse-qrisp/Qrisp.git", "EPL-2.0", "tier1_permissive", (".py",), "quantum_compiler"),
    ("qibo", "https://github.com/qiboteam/qibo.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_sdk"),
    ("classiq_library", "https://github.com/Classiq/classiq-library.git", "MIT", "tier1_permissive", (".py", ".qmod", ".ipynb"), "quantum_algorithms"),
    ("qpanda2", "https://github.com/OriginQ/QPanda-2.git", "Apache-2.0", "tier1_permissive", (".py", ".cpp", ".h"), "quantum_sdk"),
    ("qpanda3_doc", "https://github.com/OriginQ/QPanda3-doc.git", "Apache-2.0", "tier1_permissive", (".md", ".rst", ".py"), "quantum_sdk"),
    ("microsoft_qsharp", "https://github.com/microsoft/qsharp.git", "MIT", "tier1_permissive", (".qs", ".rs", ".py"), "quantum_compiler"),
    ("openqasm_spec", "https://github.com/openqasm/openqasm.git", "Apache-2.0", "tier1_permissive", (".rst", ".md", ".qasm"), "ir_spec"),
    ("qir_spec", "https://github.com/qir-alliance/qir-spec.git", "MIT", "tier1_permissive", (".md", ".ll"), "ir_spec"),
    # Full MQT (Munich Quantum Toolkit)
    ("mqt_core", "https://github.com/munich-quantum-toolkit/core.git", "MIT", "tier1_permissive", (".cpp", ".hpp", ".py"), "mqt_compiler"),
    ("mqt_qcec", "https://github.com/munich-quantum-toolkit/qcec.git", "MIT", "tier1_permissive", (".cpp", ".hpp", ".py"), "mqt_verification"),
    ("mqt_qmap", "https://github.com/munich-quantum-toolkit/qmap.git", "MIT", "tier1_permissive", (".cpp", ".hpp", ".py"), "mqt_mapping"),
    ("mqt_qecc", "https://github.com/munich-quantum-toolkit/qecc.git", "MIT", "tier1_permissive", (".cpp", ".hpp", ".py"), "qec_compiler"),
    ("mqt_ddsim", "https://github.com/munich-quantum-toolkit/ddsim.git", "MIT", "tier1_permissive", (".cpp", ".hpp", ".py"), "quantum_simulator"),
    ("mqt_bench", "https://github.com/munich-quantum-toolkit/bench.git", "MIT", "tier1_permissive", (".py",), "quantum_benchmarks_code"),
    # Neutral Atom & Photonics & MBQC
    ("pulser", "https://github.com/pasqal-io/Pulser.git", "Apache-2.0", "tier1_permissive", (".py", ".ipynb"), "neutral_atom"),
    ("bloqade_circuit", "https://github.com/QuEraComputing/bloqade-circuit.git", "Apache-2.0", "tier1_permissive", (".py",), "neutral_atom"),
    ("kirin", "https://github.com/QuEraComputing/kirin.git", "Apache-2.0", "tier1_permissive", (".py",), "neutral_atom"),
    ("dasatom", "https://github.com/Huangyunqi/DasAtom.git", "BSD-3-Clause", "tier1_permissive", (".py",), "neutral_atom"),
    ("baqis_zap", "https://github.com/BAQIS-Quantum/neutral-atom-compilation.git", "MIT", "tier1_permissive", (".py",), "neutral_atom"),
    ("ucla_zac", "https://github.com/UCLA-VAST/ZAC.git", "BSD-3-Clause", "tier1_permissive", (".py",), "neutral_atom"),
    ("ucla_enola", "https://github.com/UCLA-VAST/Enola.git", "BSD-3-Clause", "tier1_permissive", (".py",), "neutral_atom"),
    ("perceval", "https://github.com/Quandela/Perceval.git", "MIT", "tier1_permissive", (".py",), "photonic_quantum"),
    ("graphix", "https://github.com/TeamGraphix/graphix.git", "Apache-2.0", "tier1_permissive", (".py",), "mbqc"),
    # QEC Decoders & Fault-Tolerant
    ("pymatching", "https://github.com/oscarhiggott/PyMatching.git", "Apache-2.0", "tier1_permissive", (".py", ".cc", ".h"), "qec_decoder"),
    ("tqec", "https://github.com/tqec/tqec.git", "Apache-2.0", "tier1_permissive", (".py", ".md"), "qec_compiler"),
    ("ldpc_bposd", "https://github.com/quantumgizmos/ldpc.git", "MIT", "tier1_permissive", (".py", ".hpp", ".pyx"), "qec_decoder"),
    # Quantum Physics, Many-Body, Tensor Networks, Open Quantum Systems & Quantum Chemistry
    ("qutip", "https://github.com/qutip/qutip.git", "BSD-3-Clause", "tier1_permissive", (".py", ".pyx"), "quantum_physics_sim"),
    ("netket", "https://github.com/netket/netket.git", "Apache-2.0", "tier1_permissive", (".py", ".md"), "quantum_many_body"),
    ("itensors_jl", "https://github.com/ITensor/ITensors.jl.git", "Apache-2.0", "tier1_permissive", (".jl", ".md"), "tensor_networks"),
    ("tenpy", "https://github.com/tenpy/tenpy.git", "Apache-2.0", "tier1_permissive", (".py", ".rst"), "tensor_networks"),
    ("quimb", "https://github.com/jcmgray/quimb.git", "Apache-2.0", "tier1_permissive", (".py", ".md"), "tensor_networks"),
    ("dynamiqs", "https://github.com/dynamiqs/dynamiqs.git", "Apache-2.0", "tier1_permissive", (".py", ".md"), "quantum_physics_sim"),
    ("scqubits", "https://github.com/scqubits/scqubits.git", "BSD-3-Clause", "tier1_permissive", (".py",), "superconducting_physics"),
    ("mitiq", "https://github.com/unitaryfund/mitiq.git", "GPL-3.0", "tier2_research_sa", (".py", ".rst"), "error_mitigation"),
    ("yao_jl", "https://github.com/QuantumBFS/Yao.jl.git", "MIT", "tier1_permissive", (".jl", ".md"), "quantum_simulator"),
    ("quantumoptics_jl", "https://github.com/qojulia/QuantumOptics.jl.git", "MIT", "tier1_permissive", (".jl", ".md"), "quantum_optics"),
    ("pyscf", "https://github.com/pyscf/pyscf.git", "Apache-2.0", "tier1_permissive", (".py",), "quantum_chemistry"),
]

SKIP_DIRS = {".git", ".github", "node_modules", "__pycache__", "build", "dist", "third_party", "vendor", "locales", "translations", "i18n", "assets", "images", "img"}


def clone_one(name: str, url: str, clone_root: Path) -> tuple[str, Path | None, str]:
    dest = clone_root / name
    if dest.exists() and (dest / ".git").exists():
        return name, dest, "cached"
    try:
        r = subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", url, str(dest)],
            capture_output=True, text=True, timeout=240,
        )
        if r.returncode != 0:
            return name, None, r.stderr.strip()[:160]
        return name, dest, "cloned"
    except Exception as e:
        return name, None, str(e)[:160]


def parse_cnxml(raw_bytes: bytes) -> str:
    try:
        root = ET.fromstring(raw_bytes)
    except Exception:
        return ""
    parts = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag in ("title", "para", "item", "caption", "entry", "equation"):
            txt = " ".join("".join(el.itertext()).split())
            if len(txt) >= 12:
                parts.append(f"\n## {txt}" if tag == "title" else txt)
    return "\n\n".join(parts).strip()


def parse_ipynb(raw_bytes: bytes) -> str:
    try:
        nb = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
    except Exception:
        return ""
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return ""
    parts = []
    for c in cells:
        src = c.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        src = src.strip()
        if not src or "data:image/" in src:
            continue
        if c.get("cell_type") == "markdown":
            parts.append(src)
        elif c.get("cell_type") == "code":
            parts.append(f"```python\n{src}\n```")
    return "\n\n".join(parts).strip()


def ingest_group(
    group_name: str,
    pillar: str,
    repos: list[tuple[str, str, str, str, tuple[str, ...], str]],
    clone_root: Path,
    out_zst: Path,
    workers: int = 6,
    delete_after_ingest: bool = False,
) -> dict[str, Any]:
    out_zst.parent.mkdir(parents=True, exist_ok=True)
    clone_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    stats: dict[str, Any] = {
        "group": group_name,
        "pillar": pillar,
        "repos_ok": 0,
        "repos_failed": {},
        "per_repo": {},
        "total_docs": 0,
        "utf8_mb": 0.0,
    }

    tmp_zst = out_zst.with_suffix(".zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    total_bytes = 0
    total_docs = 0

    with open(tmp_zst, "wb") as raw_out, cctx.stream_writer(raw_out) as comp:
        writer = io.TextIOWrapper(comp, encoding="utf-8")
        # Process in small batches so `--delete-after-ingest` keeps peak disk < 500 MB!
        batch_sz = max(1, workers)
        for bi in range(0, len(repos), batch_sz):
            batch = repos[bi : bi + batch_sz]
            cloned_map: dict[str, Path] = {}
            with ThreadPoolExecutor(max_workers=batch_sz) as ex:
                futs = {ex.submit(clone_one, r[0], r[1], clone_root): r[0] for r in batch}
                for fut in as_completed(futs):
                    nm, path, status = fut.result()
                    if path is not None:
                        cloned_map[nm] = path
                        stats["repos_ok"] += 1
                        print(f"[REPO-OK  ] {nm:<26} ({status})", flush=True)
                    else:
                        stats["repos_failed"][nm] = status
                        print(f"[REPO-FAIL] {nm:<26} {status}", flush=True)

            for rname, url, lic, tier, exts, subtopic in batch:
                rdir = cloned_map.get(rname)
                if rdir is None:
                    continue
                r_docs = 0
                r_bytes = 0
                for fp in sorted(rdir.rglob("*")):
                    if not fp.is_file():
                        continue
                    if fp.suffix.lower() not in exts:
                        continue
                    if any(part in SKIP_DIRS for part in fp.relative_to(rdir).parts):
                        continue
                    rel = str(fp.relative_to(rdir))
                    if "qwalk" in rel.lower():
                        continue
                    try:
                        sz = fp.stat().st_size
                        if sz < 120 or sz > 2_000_000:
                            continue
                        raw_b = fp.read_bytes()
                    except Exception:
                        continue
                    ext = fp.suffix.lower()
                    if ext == ".cnxml":
                        txt = parse_cnxml(raw_b)
                    elif ext == ".ipynb":
                        txt = parse_ipynb(raw_b)
                    else:
                        txt = raw_b.decode("utf-8", errors="ignore")
                    if len(txt.strip()) < 120:
                        continue
                    rec = {
                        "id": f"gh:{rname}:{rel}",
                        "pillar": pillar,
                        "source": f"gh_{rname}",
                        "repo_url": url,
                        "file_path": rel,
                        "ext": ext,
                        "subtopic": subtopic,
                        "license_tier": tier,
                        "license": lic,
                        "text": txt,
                    }
                    writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    r_docs += 1
                    r_bytes += len(txt.encode("utf-8", errors="ignore"))
                stats["per_repo"][rname] = {"docs": r_docs, "utf8_mb": round(r_bytes / 1e6, 2), "license": lic, "tier": tier}
                total_docs += r_docs
                total_bytes += r_bytes
                if delete_after_ingest:
                    shutil.rmtree(rdir, ignore_errors=True)
        writer.flush()

    tmp_zst.replace(out_zst)
    stats["total_docs"] = total_docs
    stats["utf8_mb"] = round(total_bytes / 1e6, 2)
    stats["compressed_mb"] = round(out_zst.stat().st_size / 1e6, 2)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    out_zst.with_suffix(".manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GROUP-DONE] {group_name:<30} docs={total_docs:>7} utf8={stats['utf8_mb']:>7.1f} MB ({stats['elapsed_s']}s)", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--delete-after-ingest", action="store_true")
    parser.add_argument("--push-remote", default="", help="Optional rsync destination dir; removes local zst after push")
    args = parser.parse_args()

    wdir = Path(args.work_dir)
    clone_root = wdir / "git_clones"
    raw_dir = wdir / "raw"

    z1 = raw_dir / "raw_github_quantum_courses_books.jsonl.zst"
    z2 = raw_dir / "raw_github_quantum_sdk_code.jsonl.zst"
    s1 = ingest_group("github_quantum_courses_books", "pillar2_quantum_physics", COURSE_BOOK_REPOS, clone_root, z1, workers=args.workers, delete_after_ingest=args.delete_after_ingest)
    if args.push_remote:
        subprocess.run(["rsync", "-avz", str(z1), str(z1.with_suffix(".manifest.json")), args.push_remote], check=True)
        z1.unlink(missing_ok=True)
    s2 = ingest_group("github_quantum_sdk_code", "pillar3_quantum_sdk_code", SDK_CODE_REPOS, clone_root, z2, workers=args.workers, delete_after_ingest=args.delete_after_ingest)
    if args.push_remote:
        subprocess.run(["rsync", "-avz", str(z2), str(z2.with_suffix(".manifest.json")), args.push_remote], check=True)
        z2.unlink(missing_ok=True)
    sum_f = raw_dir / "github_repos_summary.json"
    sum_f.write_text(json.dumps({"courses_books": s1, "sdk_code": s2}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.push_remote:
        subprocess.run(["rsync", "-avz", str(sum_f), args.push_remote], check=True)


if __name__ == "__main__":
    main()
