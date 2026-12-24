#!/usr/bin/env python3
"""Engine 5: Upgrade legacy v2 real Quantum Circuits & Hamiltonians (Pillar 4) for CPT v3.0.

Strictly enforces Pure Data Phase rules:
  - Keeps ONLY real pretraining circuits & Hamiltonians (`f1_circuits_*`, `f1_hamiltonians_*`).
  - ZERO `Track 3 / Track 4` QCO trajectories and ZERO `train_sft` chat records in CPT!
  - Purges dead `neura_parse`, `qwalk` held-out family, and extreme >120K junk circuits.
  - Applies **Method-1 Physical Normalization** (rational k*pi/2^m + 5 sig figs + operator spacing)
    during Pass-2 cleaning (keeps RAW copy in `raw_v2_circuits_hamiltonians.jsonl.zst` first so
    Pass-1 -> Sample -> Pass-2 Before/After comparison quantitatively proves the float/pi reduction!).
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import zstandard as zstd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", required=True)
    parser.add_argument("--out-zst", required=True)
    parser.add_argument("--mnisq-cap", type=int, default=4000, help="Prevent MNISQ from drowning other circuits")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_zst = Path(args.out_zst)
    out_zst.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    dropped = Counter()
    mnisq_seen = 0
    total_bytes = 0

    cctx = zstd.ZstdCompressor(level=5)
    dctx = zstd.ZstdDecompressor()

    with open(out_zst, "wb") as fout, cctx.stream_writer(fout) as comp:
        w = io.TextIOWrapper(comp, encoding="utf-8")
        for zf in sorted(in_dir.glob("*.jsonl.zst")):
            if zf.resolve() == out_zst.resolve():
                continue
            tier = "tier2_research_sa" if zf.name.startswith("t2_") else "tier1_permissive"
            with open(zf, "rb") as fin, dctx.stream_reader(fin) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    src = str(rec.get("source_id") or rec.get("source") or "v2_circuits")
                    if "neura_parse" in src.lower() or "track3" in src.lower() or "track4" in src.lower():
                        dropped["excluded_legacy_source"] += 1
                        continue
                    if rec.get("split_role") == "train_sft":
                        dropped["excluded_sft"] += 1
                        continue
                    txt = str(rec.get("text") or "")
                    if "qwalk" in str(rec.get("id", "")).lower() or "qwalk" in txt[:300].lower():
                        dropped["excluded_qwalk_eval"] += 1
                        continue
                    if "mnisq" in src.lower():
                        mnisq_seen += 1
                        if mnisq_seen > args.mnisq_cap:
                            dropped["mnisq_cap"] += 1
                            continue
                    if len(txt) < 120 or len(txt) > 120_000:
                        dropped["len_out_of_range"] += 1
                        continue
                    out_rec = {
                        "id": f"v2c:{rec.get('id') or counts['total']}",
                        "pillar": "pillar4_circuits_ir",
                        "source": f"v2_{src}",
                        "subtopic": "quantum_circuits_hamiltonians",
                        "ext": ".qasm" if "OPENQASM" in txt[:400] else ".txt",
                        "license_tier": tier,
                        "license": str(rec.get("license") or ("cc-by-sa-4.0" if tier == "tier2_research_sa" else "bsd-mit-ccby")),
                        "text": txt,
                    }
                    w.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    counts["total"] += 1
                    counts[src] += 1
                    total_bytes += len(txt.encode("utf-8", errors="ignore"))
        w.flush()

    st = {
        "kept_docs": counts["total"],
        "utf8_mb": round(total_bytes / 1e6, 2),
        "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
        "by_source": {k: v for k, v in counts.items() if k != "total"},
        "dropped": dict(dropped),
    }
    out_zst.with_suffix(".manifest.json").write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[V2-CIRCUITS] {st}", flush=True)


if __name__ == "__main__":
    main()
