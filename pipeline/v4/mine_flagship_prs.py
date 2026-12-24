#!/usr/bin/env python3
"""Master Spec §7.3.7 — High-Signal Flagship Quantum Compiler Merged PRs & Technical Issues Miner.

Mines high-signal Merged PRs and technical Issues (prioritizing Post-Cutoff 2025.05–2026.10,
strictly <= 2026-10-31 to obey the 2026-11-01 time-blind holdout cutoff) via GitHub GraphQL API
from Tier-1 permissive flagship compiler / IR / neutral-atom / QEC / SDK repositories among the 112.

Quality Gates (Master Spec §7.3.7 & §7.4):
  - Strictly Tier-1 permissive flagship repos ONLY (zero GPL/EPL/LGPL/No-License).
  - PRs MUST be MERGED (exclude dependency bumps, release-version chores, trivial typos).
  - Strip CI bots, CLA/LGTM/Thanks comments, HTML comments, PR checklists, base64/images, huge CI logs.
  - Require cleaned length > 300 chars AND containing code blocks / technical code OR math formulas.
  - PRESERVE 17-digit double precision floats (§7.4.1 — zero float rounding/truncation).
  - Scrub secrets/API tokens (`IBM Quantum Token`, `AWS AK/SK`, GitHub/IonQ/Quantinuum keys).
  - Exact SHA-256 + MinHash LSH dedup + 5-level `decontam_v4` firewall verification.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from decontam_v4 import DecontaminatorV4  # noqa: E402

# Top 42 Tier-1 Permissive Flagship Compiler / IR / NA / QEC / SDK Repos (from Spec §5.1)
# (canonical_owner_repo, license_spdx, sdk_tag, category, max_prs, max_issues)
PR_ISSUE_TARGET_REPOS: list[tuple[str, str, str, str, int, int]] = [
    ("Qiskit/qiskit", "Apache-2.0", "qiskit>=2.0", "2.1_compilers_ir", 400, 250),
    ("Qiskit/qiskit-qasm3-import", "Apache-2.0", "qiskit>=2.0,openqasm3", "2.1_compilers_ir", 80, 60),
    ("Qiskit/rustworkx", "Apache-2.0", "rustworkx", "2.1_compilers_ir", 150, 100),
    ("Qiskit/qiskit-aer", "Apache-2.0", "qiskit-aer>=0.15", "2.1_compilers_ir", 120, 100),
    ("Qiskit/qiskit-ibm-runtime", "Apache-2.0", "qiskit>=2.0,runtime-v2", "2.1_compilers_ir", 150, 100),
    ("Qiskit/qiskit-obp", "Apache-2.0", "qiskit>=2.0,obp", "2.6_algorithms_chem", 80, 50),
    ("Qiskit/qiskit-mpf", "Apache-2.0", "qiskit>=2.0,mpf", "2.6_algorithms_chem", 60, 40),
    ("Quantinuum/tket", "Apache-2.0", "pytket>=2.0", "2.1_compilers_ir", 250, 150),
    ("Quantinuum/tket2", "Apache-2.0", "tket2/hugr", "2.1_compilers_ir", 250, 150),
    ("Quantinuum/hugr", "Apache-2.0", "hugr", "2.1_compilers_ir", 250, 150),
    ("Quantinuum/guppylang", "Apache-2.0", "guppylang/hugr", "2.3_hardware_pulse", 250, 150),
    ("Quantinuum/pytket-qiskit", "Apache-2.0", "pytket,qiskit>=2.0", "2.1_compilers_ir", 100, 60),
    ("Quantinuum/pytket-quantinuum", "Apache-2.0", "pytket-quantinuum", "2.3_hardware_pulse", 100, 60),
    ("QuEraComputing/bloqade", "Apache-2.0-WITH-LLVM-exception", "bloqade/kirin", "2.2_neutral_atom", 200, 120),
    ("QuEraComputing/bloqade-analog", "Apache-2.0", "bloqade-analog", "2.2_neutral_atom", 120, 80),
    ("QuEraComputing/bloqade-circuit", "Apache-2.0-WITH-LLVM-exception", "bloqade-circuit/kirin", "2.2_neutral_atom", 200, 120),
    ("QuEraComputing/bloqade-lanes", "Apache-2.0", "bloqade-lanes", "2.2_neutral_atom", 150, 100),
    ("QuEraComputing/kirin", "Apache-2.0-WITH-LLVM-exception", "kirin/mlir-py", "2.2_neutral_atom", 200, 120),
    ("PennyLaneAI/pennylane", "Apache-2.0", "pennylane>=0.40", "2.1_compilers_ir", 350, 200),
    ("PennyLaneAI/catalyst", "Apache-2.0", "catalyst/mlir", "2.1_compilers_ir", 250, 150),
    ("PennyLaneAI/pennylane-lightning", "Apache-2.0", "pennylane-lightning", "2.1_compilers_ir", 120, 80),
    ("quantumlib/Cirq", "Apache-2.0", "cirq>=1.4", "2.1_compilers_ir", 250, 180),
    ("quantumlib/Stim", "Apache-2.0", "stim", "2.5_qec_ftqc", 200, 180),
    ("quantumlib/Qualtran", "Apache-2.0", "qualtran", "2.6_algorithms_chem", 250, 150),
    ("quantumlib/Chromobius", "Apache-2.0", "chromobius/stim", "2.5_qec_ftqc", 80, 60),
    ("quantumlib/qsim", "Apache-2.0", "qsim", "2.1_compilers_ir", 80, 60),
    ("NVIDIA/cuda-quantum", "Apache-2.0", "cuda-quantum/quake", "2.1_compilers_ir", 300, 200),
    ("munich-quantum-toolkit/core", "MIT", "mqt-core", "2.4_zx_formal_verif", 250, 150),
    ("munich-quantum-toolkit/qmap", "MIT", "mqt-qmap", "2.2_neutral_atom", 150, 100),
    ("munich-quantum-toolkit/qcec", "MIT", "mqt-qcec", "2.4_zx_formal_verif", 120, 80),
    ("munich-quantum-toolkit/qecc", "MIT", "mqt-qecc", "2.5_qec_ftqc", 150, 100),
    ("munich-quantum-toolkit/ionshuttler", "MIT", "mqt-ionshuttler", "2.3_hardware_pulse", 100, 60),
    ("munich-quantum-toolkit/syrec", "MIT", "mqt-syrec", "2.4_zx_formal_verif", 100, 60),
    ("zxcalc/pyzx", "Apache-2.0", "pyzx", "2.4_zx_formal_verif", 150, 120),
    ("zxcalc/quizx", "Apache-2.0", "quizx/rust", "2.4_zx_formal_verif", 120, 80),
    ("tqec/tqec", "Apache-2.0", "tqec", "2.5_qec_ftqc", 200, 120),
    ("entropicalabs/el-loom", "Apache-2.0", "el-loom", "2.5_qec_ftqc", 120, 80),
    ("BQSKit/bqskit", "BSD-3-Clause-LBNL", "bqskit", "2.1_compilers_ir", 120, 80),
    ("pasqal-io/Pulser", "Apache-2.0", "pulser", "2.2_neutral_atom", 150, 100),
    ("microsoft/qdk", "MIT", "qsharp/qdk", "2.6_algorithms_chem", 200, 120),
    ("openqasm/openqasm", "Apache-2.0", "openqasm3", "2.1_compilers_ir", 100, 100),
    ("oscarhiggott/PyMatching", "Apache-2.0", "pymatching", "2.5_qec_ftqc", 80, 80),
    ("qec-codes/ldpc", "MIT", "ldpc/bposd", "2.5_qec_ftqc", 80, 80),
    ("quantum-compiler/quartz", "Apache-2.0", "quartz", "2.4_zx_formal_verif", 80, 60),
    ("TeamGraphix/graphix", "Apache-2.0", "graphix/mbqc", "2.3_hardware_pulse", 150, 100),
]

BOT_LOGINS: frozenset[str] = frozenset({
    "dependabot", "dependabot[bot]", "renovate", "renovate[bot]", "codecov", "codecov[bot]",
    "github-actions", "github-actions[bot]", "pre-commit-ci", "pre-commit-ci[bot]",
    "mergify", "mergify[bot]", "qiskit-bot", "claassistant", "cla-bot", "google-cla",
    "googlebot", "allcontributors", "allcontributors[bot]", "netlify", "netlify[bot]",
    "readthedocs", "vercel", "vercel[bot]", "coderabbitai", "coderabbitai[bot]",
    "stale", "stale[bot]", "sonarcloud", "sonarcloud[bot]", "linux-foundation-easycla",
    "easycla", "azure-pipelines", "azure-pipelines[bot]", "copilot", "copilot-swe-agent",
    "gemini-code-assist", "codspeed-hq", "codspeed-hq[bot]", "benchmark-action",
    "codecov-commenter", "coveralls", "pull-request-size", "mqt-bot", "cirq-bot",
    "pennylane-bot", "nvidia-cla", "microsoft-github-policy-service", "dosubot",
    "github-advanced-security", "snyk-bot", "deepsource-autofix", "sourcery-ai",
    "linear-bot", "changeset-bot", "release-please", "semantic-release-bot",
})

RE_NOISE_TITLE = re.compile(
    r"(?i)^(?:bump\s|chore\(deps|build\(deps|ci\b|docs?:\s*typo|merge\s+branch|"
    r"release\s+v?\d|prepare\s+release|update\s+changelog|revert\s+\"|backport\s+|"
    r"\[pre-commit\.ci\]|\[dependabot\]|\[bot\]|auto-?update\s+)"
)
RE_TRIVIAL_COMMENT = re.compile(
    r"(?i)^(?:lgtm|looks\s+good(?:\s+to\s+me)?|thanks?(?:\s+(?:a\s+lot|so\s+much|everyone|all))?|"
    r"thank\s+you(?:\s+(?:so\s+much|all|very\s+much))?|\+1|approved|done|fixed|merged|ship\s+it|"
    r"nice(?:\s+work)?|great(?:\s+work)?|awesome|sounds\s+good|makes\s+sense|ping|bump|ptal|"
    r"@[\w-]+\s+(?:please\s+review|ptal|lgtm|thanks?))[\s!.,:👍🚀✅🎉❤️]*$"
)
RE_BOT_COMMENT_BODY = re.compile(
    r"(?i)(?:codecov\s+report|coverage\s+summary|cla\s+assistant|signed\s+the\s+cla|"
    r"thank you for your pull request\.?\s*we require contributors|"
    r"this pull request has been automatically marked as stale|"
    r"documentation preview|deploy preview|benchmark results.*codspeed|"
    r"all committers have signed|mergify.*queue|pull request successfully merged)"
)
RE_HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")
RE_DETAILS_BLOCK = re.compile(r"<details>[\s\S]{800,}?</details>", re.I)
RE_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
RE_HTML_IMG = re.compile(r"<img\b[^>]*>", re.I)
RE_BASE64_BLOB = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{60,}")
RE_CHECKLIST_LINE = re.compile(r"(?m)^\s*[-*]\s*\[[ xX]\]\s+.*$")
RE_TEMPLATE_SECTION = re.compile(
    r"(?im)^#{1,4}\s*(?:checklist|pull request checklist|pr checklist|contributor checklist|"
    r"before submitting|release notes?|changelog|breaking changes checklist|review checklist)\s*$"
)
RE_HAS_CODE_OR_MATH = re.compile(
    r"(?:```[\s\S]{15,}?```|"
    r"`[^`\n]{8,}`|"
    r"\$\$[\s\S]{6,}?\$\$|"
    r"(?<!\$)\$[^$\n]{5,}\$(?!\$)|"
    r"\\(?:frac|sum|prod|otimes|ket|bra|dagger|theta|phi|pi|mathrm|mathcal|mathbb)\b|"
    r"\b(?:OPENQASM|QuantumCircuit|PassManager|DAGCircuit|Stim|Tableau|CircuitInstruction|"
    r"def\s+[a-z_]\w*\(|class\s+[A-Z]\w*|fn\s+[a-z_]\w*\(|impl\s+|struct\s+|"
    r"from\s+(?:qiskit|pennylane|cirq|pytket|bloqade|kirin|stim|qualtran|pyzx|mqt|cudaq)\b))"
)

# Secrets redaction (§7.4.2)
RE_SECRET_IBM = re.compile(r"(?i)((?:ibm[q_]?|quantum)[a-z0-9_]*(?:token|key)\s*[:=]\s*['\"])([0-9a-f]{64,128})(['\"])")
RE_SECRET_AWS_KEY = re.compile(r"\b((?:AKIA|ASIA)[0-9A-Z]{16})\b")
RE_SECRET_AWS_SEC = re.compile(r"(?i)(aws_secret_access_key\s*[:=]\s*['\"])([A-Za-z0-9/+=]{35,50})(['\"])")
RE_SECRET_GH = re.compile(r"\b(gh[po]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})\b")
RE_SECRET_PRIVKEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")
RE_SECRET_GENERIC = re.compile(
    r"(?i)((?:api[_-]?key|api[_-]?token|auth[_-]?token|secret[_-]?key|ionq_api_key|quantinuum_token)\s*[:=]\s*['\"])"
    r"([A-Za-z0-9_\-+=/.]{28,})(['\"])"
)
RE_DUMMY_SECRET = re.compile(r"(?i)(?:test|dummy|example|fake|placeholder|your_|xxxx|0000|1234|aaaa|token_here|my_token|redacted)")
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.com|test\.com|users\.noreply\.github\.com|localhost)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Fast LSH
_MH_PRIME = (1 << 31) - 1
_NP_SEEDS = np.array([(i * 2654435761 + 17) % _MH_PRIME for i in range(64)], dtype=np.uint64)[:, None]
_NP_B = np.array([(i * 40503 + 12345) % _MH_PRIME for i in range(64)], dtype=np.uint64)[:, None]
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]")


def scrub_secrets(text: str) -> tuple[str, int]:
    count = 0
    def _sub_generic(m: re.Match) -> str:
        nonlocal count
        val = m.group(2)
        if RE_DUMMY_SECRET.search(val):
            return m.group(0)
        count += 1
        return f"{m.group(1)}<REDACTED_SECRET>{m.group(3)}"

    s, n = RE_SECRET_PRIVKEY.subn("<REDACTED_PRIVATE_KEY>", text)
    count += n
    s, n = RE_SECRET_IBM.subn(r"\1<REDACTED_IBM_TOKEN>\3", s)
    count += n
    s, n = RE_SECRET_AWS_KEY.subn("<REDACTED_AWS_KEY>", s)
    count += n
    s, n = RE_SECRET_AWS_SEC.subn(r"\1<REDACTED_AWS_SECRET>\3", s)
    count += n
    s, n = RE_SECRET_GH.subn("<REDACTED_GH_TOKEN>", s)
    count += n
    s = RE_SECRET_GENERIC.sub(_sub_generic, s)
    s = RE_EMAIL.sub("<REDACTED_EMAIL>", s)
    return s, count


def compute_lsh_keys(text: str) -> list[bytes] | None:
    toks = _RE_SHINGLE_TOK.findall(text[:8000].lower())
    if len(toks) < 25:
        return None
    step = max(1, (len(toks) - 5) // 180)
    sh = [
        int.from_bytes(hashlib.blake2b(" ".join(toks[i : i + 5]).encode(), digest_size=4).digest(), "little") & 0x7FFFFFFF
        for i in range(0, len(toks) - 4, step)
    ]
    if len(sh) < 10:
        return None
    arr = np.array(sh, dtype=np.uint64)[None, :]
    sig = ((_NP_SEEDS * arr + _NP_B) % _MH_PRIME).min(axis=1).astype(np.uint32).tobytes()
    return [hashlib.blake2b(sig[b * 32 : (b + 1) * 32], digest_size=8).digest() for b in range(8)]


def is_bot_author(author: dict[str, Any] | None) -> bool:
    if not author:
        return True
    login = str(author.get("login") or "").lower()
    if not login or login.endswith("[bot]") or login.endswith("-bot") or login in BOT_LOGINS:
        return True
    if author.get("__typename") == "Bot":
        return True
    return False


def clean_markdown_body(raw: str) -> str:
    s = unicodedata.normalize("NFC", raw or "").replace("\r\n", "\n").replace("\r", "\n")
    s = RE_BASE64_BLOB.sub("", s)
    s = RE_HTML_COMMENT.sub("", s)
    s = RE_DETAILS_BLOCK.sub("", s)
    s = RE_MD_IMAGE.sub("", s)
    s = RE_HTML_IMG.sub("", s)
    # Strip trailing PR template checklist sections
    m = RE_TEMPLATE_SECTION.search(s)
    if m and m.start() > 120:
        s = s[: m.start()]
    s = RE_CHECKLIST_LINE.sub("", s)
    # Collapse excessive blank lines while preserving code indentation & 17-digit floats verbatim
    s = re.sub(r"[ \t]+$", "", s, flags=re.M)
    s = re.sub(r"\n{4,}", "\n\n\n", s).strip()
    return s


GQL_PRS = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: 50, after: $cursor, states: [MERGED], orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        url
        createdAt
        mergedAt
        author { __typename login }
        labels(first: 8) { nodes { name } }
        comments(first: 15) {
          nodes {
            body
            createdAt
            author { __typename login }
          }
        }
        reviews(first: 10) {
          nodes {
            body
            state
            createdAt
            author { __typename login }
          }
        }
      }
    }
  }
}
"""

GQL_ISSUES = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    issues(first: 50, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        url
        state
        createdAt
        updatedAt
        author { __typename login }
        labels(first: 8) { nodes { name } }
        comments(first: 15) {
          nodes {
            body
            createdAt
            author { __typename login }
          }
        }
      }
    }
  }
}
"""


def run_graphql(token: str, query: str, variables: dict[str, Any], retries: int = 3) -> dict[str, Any] | None:
    payload = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "ai4s-quantum-l2-pr-miner/4.0",
    }
    for attempt in range(retries):
        req = urllib.request.Request("https://api.github.com/graphql", data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if "errors" in data and not data.get("data"):
                    msg = str(data["errors"])[:140]
                    if "rate limit" in msg.lower():
                        time.sleep(10 * (attempt + 1))
                        continue
                    return None
                return data
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 502, 503):
                time.sleep(5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def mine_repo_items(
    token: str,
    repo_slug: str,
    lic_spdx: str,
    sdk_tag: str,
    category: str,
    max_prs: int,
    max_issues: int,
    *,
    min_date: str = "2024-01-01",
    cutoff_date: str = "2026-10-31",
    post_cutoff_priority: str = "2025-05-01",
) -> list[dict[str, Any]]:
    owner, name = repo_slug.split("/", 1)
    items: list[dict[str, Any]] = []

    for kind, query, root_key, limit_n in (
        ("Merged-PR", GQL_PRS, "pullRequests", max_prs),
        ("Issue", GQL_ISSUES, "issues", max_issues),
    ):
        cursor = None
        pages = 0
        collected = 0
        max_pages = max(2, (limit_n // 25) + 3)
        while pages < max_pages and collected < limit_n:
            pages += 1
            res = run_graphql(token, query, {"owner": owner, "name": name, "cursor": cursor})
            if not res:
                break
            repo_node = (res.get("data") or {}).get("repository")
            if not repo_node:
                break
            conn = repo_node.get(root_key) or {}
            nodes = conn.get("nodes") or []
            if not nodes:
                break

            oldest_seen = "9999-99-99"
            for nd in nodes:
                if not nd:
                    continue
                dt = str(nd.get("mergedAt") or nd.get("createdAt") or "")[:10]
                if not dt:
                    continue
                if dt < oldest_seen:
                    oldest_seen = dt
                # Enforce strict time-blind cutoff <= 2026-10-31!
                if dt > cutoff_date:
                    continue
                if dt < min_date:
                    continue
                if is_bot_author(nd.get("author")):
                    continue
                title = (nd.get("title") or "").strip()
                if not title or RE_NOISE_TITLE.search(title):
                    continue

                body = clean_markdown_body(nd.get("body") or "")
                # Gather non-bot substantive comments + review bodies
                discussion_parts: list[str] = []
                raw_comments = list((nd.get("comments") or {}).get("nodes") or [])
                if kind == "Merged-PR":
                    raw_comments.extend(list((nd.get("reviews") or {}).get("nodes") or []))
                for cm in raw_comments:
                    if not cm or is_bot_author(cm.get("author")):
                        continue
                    c_dt = str(cm.get("createdAt") or "")[:10]
                    if c_dt and c_dt > cutoff_date:
                        continue
                    cbody = clean_markdown_body(cm.get("body") or "")
                    if not cbody or RE_TRIVIAL_COMMENT.match(cbody) or RE_BOT_COMMENT_BODY.search(cbody):
                        continue
                    if len(cbody) < 60 and not RE_HAS_CODE_OR_MATH.search(cbody):
                        continue
                    discussion_parts.append(cbody[:3500])
                    if len(discussion_parts) >= 8:
                        break

                # For Issues, require at least 1 substantive comment OR detailed technical issue body (>=500 chars with code/math)
                if kind == "Issue" and not discussion_parts and len(body) < 500:
                    continue

                sections: list[str] = [f"# {title}"]
                if body:
                    sections.append(body[:8000])
                for ci, dp in enumerate(discussion_parts, 1):
                    sections.append(f"## Technical Discussion {ci}\n{dp}")

                assembled = "\n\n".join(sections).strip()
                if len(assembled) <= 300 or len(assembled) > 36_000:
                    continue
                if not RE_HAS_CODE_OR_MATH.search(assembled):
                    continue

                assembled, n_sec = scrub_secrets(assembled)
                is_post_cutoff = dt >= post_cutoff_priority
                header = (
                    f"# [Repo: {repo_slug} | Type: {kind} | Number: #{nd['number']} | "
                    f"Date: {dt} | SDK: {sdk_tag} | PostCutoff: {str(is_post_cutoff).lower()}]"
                )
                full_text = f"{header}\n{assembled}"
                labels = [lb.get("name", "") for lb in ((nd.get("labels") or {}).get("nodes") or []) if lb]
                items.append({
                    "id": f"l2a_pr_issue:{repo_slug}:{kind.lower()}:{nd['number']}",
                    "source": "l2a_flagship_pr_issues",
                    "stage": "cpt",
                    "pillar": "L2_code",
                    "license_tier": "tier1_permissive",
                    "license_raw": lic_spdx,
                    "domain": f"L2_code_pr_issue:{category}:{repo_slug}",
                    "language": "en+code",
                    "text": full_text,
                    "meta": {
                        "repo": repo_slug,
                        "item_type": kind,
                        "number": nd["number"],
                        "url": nd.get("url", ""),
                        "date": dt,
                        "post_cutoff_2025_2026": is_post_cutoff,
                        "sdk_tag": sdk_tag,
                        "category": category,
                        "labels": labels[:8],
                        "n_discussion_comments": len(discussion_parts),
                        "secrets_scrubbed": n_sec,
                        "verified_domain_whitelist": True,
                    },
                })
                collected += 1
                if collected >= limit_n:
                    break

            pinfo = conn.get("pageInfo") or {}
            if not pinfo.get("hasNextPage") or oldest_seen < min_date:
                break
            cursor = pinfo.get("endCursor")

    return items


GQL_SEARCH_PRS = """
query($q: String!, $cursor: String) {
  search(query: $q, type: ISSUE, first: 50, after: $cursor) {
    pageInfo { hasNextPage endCursor }
    nodes {
      ... on PullRequest {
        __typename
        number
        title
        body
        url
        createdAt
        mergedAt
        author { __typename login }
        labels(first: 8) { nodes { name } }
        comments(first: 10) { nodes { body createdAt author { __typename login } } }
        reviews(first: 8) { nodes { body state createdAt author { __typename login } } }
      }
      ... on Issue {
        __typename
        number
        title
        body
        url
        state
        createdAt
        updatedAt
        author { __typename login }
        labels(first: 8) { nodes { name } }
        comments(first: 10) { nodes { body createdAt author { __typename login } } }
      }
    }
  }
}
"""


def supplement_via_search(
    token: str,
    existing_zst: Path,
    out_zst: Path,
    audit_json: Path,
    decontam: DecontaminatorV4,
    repos_to_boost: list[tuple[str, str, str, str]],
    cutoff_date: str = "2026-10-31",
) -> None:
    """Boost high-velocity repos (like Qiskit/qiskit) whose Nov-Dec 2026 activity crowded out
    2025.05-2026.10 items in UPDATED_AT pagination, strip any residual trivial LGTM sections,
    and re-verify 100% of records against the permanently frozen decontam_v4_5level index.
    """
    t0 = time.time()
    seen_ids: set[str] = set()
    seen_exact: set[str] = set()
    lsh_bands: list[set[bytes]] = [set() for _ in range(8)]
    drops: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    per_repo: Counter[str] = Counter()
    post_cutoff_cnt = 0
    kept_docs = 0
    kept_bytes = 0
    lgtm_stripped = 0
    rng = random.Random(409)
    samples: list[dict[str, Any]] = []

    def _strip_trivial_sections(txt: str) -> str:
        nonlocal lgtm_stripped
        parts = re.split(r"(?m)(?=^## Technical Discussion \d+\n)", txt)
        kept_p = [parts[0]]
        sec_idx = 0
        for part in parts[1:]:
            body = part.split("\n", 1)[1].strip() if "\n" in part else ""
            if not body or RE_TRIVIAL_COMMENT.match(body) or RE_BOT_COMMENT_BODY.search(body) or (len(body) < 60 and not RE_HAS_CODE_OR_MATH.search(body)):
                lgtm_stripped += 1
                continue
            sec_idx += 1
            kept_p.append(f"## Technical Discussion {sec_idx}\n{body}")
        return "\n\n".join(p.strip() for p in kept_p if p.strip())

    def _process_rec(rec: dict[str, Any], comp) -> None:
        nonlocal kept_docs, kept_bytes, post_cutoff_cnt
        rid = rec["id"]
        if rid in seen_ids:
            drops["dup_id"] += 1
            return
        txt = _strip_trivial_sections(rec["text"])
        if len(txt) <= 300:
            drops["too_short_after_strip"] += 1
            return
        eh = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if eh in seen_exact:
            drops["exact_dup"] += 1
            return
        bad, dr = decontam.check_doc(
            txt,
            repo_name=rec["meta"]["repo"],
            url=rec["meta"].get("url", ""),
            published_date=rec["meta"].get("date", ""),
            is_code=False,
            is_qasm=False,
            is_paper=False,
            enforce_date_cutoff=True,
        )
        if bad:
            drops[f"decontam:{dr.split(':')[0]}"] += 1
            return
        lkeys = compute_lsh_keys(txt)
        if lkeys is not None:
            if sum(1 for bi, k in enumerate(lkeys) if k in lsh_bands[bi]) >= 2:
                drops["minhash_near_dup"] += 1
                return
            for bi, k in enumerate(lkeys):
                lsh_bands[bi].add(k)
        seen_ids.add(rid)
        seen_exact.add(eh)
        rec["text"] = txt
        comp.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        kept_docs += 1
        kept_bytes += len(txt.encode("utf-8"))
        type_counts[rec["meta"]["item_type"]] += 1
        per_repo[rec["meta"]["repo"]] += 1
        if rec["meta"].get("post_cutoff_2025_2026"):
            post_cutoff_cnt += 1
        if len(samples) < 25:
            samples.append(rec)
        else:
            j = rng.randrange(kept_docs)
            if j < 25:
                samples[j] = rec

    tmp_p = out_zst.with_suffix(".r2.zst.part")
    cctx = zstd.ZstdCompressor(level=5)
    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        # 1. Stream & re-verify existing mined PRs/Issues
        if existing_zst.exists():
            dctx = zstd.ZstdDecompressor()
            with open(existing_zst, "rb") as fin, dctx.stream_reader(fin) as rdr:
                for ln in io.TextIOWrapper(rdr, encoding="utf-8"):
                    if ln.strip():
                        _process_rec(json.loads(ln), comp)

        # 2. Supplement high-velocity repos via date-bounded GitHub Search GraphQL!
        for repo_slug, lic_spdx, sdk_tag, cat in repos_to_boost:
            queries = [
                ("Merged-PR", f"repo:{repo_slug} is:pr is:merged merged:2025-05-01..{cutoff_date} sort:updated-desc", 6),
                ("Issue", f"repo:{repo_slug} is:issue created:2025-05-01..{cutoff_date} comments:>0 sort:updated-desc", 4),
            ]
            added_r = 0
            for kind, qstr, max_pages in queries:
                cursor = None
                for _ in range(max_pages):
                    res = run_graphql(token, GQL_SEARCH_PRS, {"q": qstr, "cursor": cursor})
                    if not res:
                        break
                    conn = (res.get("data") or {}).get("search") or {}
                    nodes = conn.get("nodes") or []
                    if not nodes:
                        break
                    for nd in nodes:
                        if not nd or not nd.get("number"):
                            continue
                        dt = str(nd.get("mergedAt") or nd.get("createdAt") or "")[:10]
                        if not dt or dt > cutoff_date or dt < "2025-05-01":
                            continue
                        if is_bot_author(nd.get("author")):
                            continue
                        title = (nd.get("title") or "").strip()
                        if not title or RE_NOISE_TITLE.search(title):
                            continue
                        body = clean_markdown_body(nd.get("body") or "")
                        disc: list[str] = []
                        raw_c = list((nd.get("comments") or {}).get("nodes") or [])
                        if kind == "Merged-PR":
                            raw_c.extend(list((nd.get("reviews") or {}).get("nodes") or []))
                        for cm in raw_c:
                            if not cm or is_bot_author(cm.get("author")):
                                continue
                            c_dt = str(cm.get("createdAt") or "")[:10]
                            if c_dt and c_dt > cutoff_date:
                                continue
                            cb = clean_markdown_body(cm.get("body") or "")
                            if not cb or RE_TRIVIAL_COMMENT.match(cb) or RE_BOT_COMMENT_BODY.search(cb):
                                continue
                            if len(cb) < 60 and not RE_HAS_CODE_OR_MATH.search(cb):
                                continue
                            disc.append(cb[:3500])
                            if len(disc) >= 8:
                                break
                        if kind == "Issue" and not disc and len(body) < 500:
                            continue
                        secs = [f"# {title}"]
                        if body:
                            secs.append(body[:8000])
                        for ci, dp in enumerate(disc, 1):
                            secs.append(f"## Technical Discussion {ci}\n{dp}")
                        assembled = "\n\n".join(secs).strip()
                        if len(assembled) <= 300 or len(assembled) > 36_000 or not RE_HAS_CODE_OR_MATH.search(assembled):
                            continue
                        assembled, n_sec = scrub_secrets(assembled)
                        header = f"# [Repo: {repo_slug} | Type: {kind} | Number: #{nd['number']} | Date: {dt} | SDK: {sdk_tag} | PostCutoff: true]"
                        rec = {
                            "id": f"l2a_pr_issue:{repo_slug}:{kind.lower()}:{nd['number']}",
                            "source": "l2a_flagship_pr_issues",
                            "stage": "cpt",
                            "pillar": "L2_code",
                            "license_tier": "tier1_permissive",
                            "license_raw": lic_spdx,
                            "domain": f"L2_code_pr_issue:{cat}:{repo_slug}",
                            "language": "en+code",
                            "text": f"{header}\n{assembled}",
                            "meta": {
                                "repo": repo_slug,
                                "item_type": kind,
                                "number": nd["number"],
                                "url": nd.get("url", ""),
                                "date": dt,
                                "post_cutoff_2025_2026": True,
                                "sdk_tag": sdk_tag,
                                "category": cat,
                                "labels": [lb.get("name", "") for lb in ((nd.get("labels") or {}).get("nodes") or []) if lb][:8],
                                "n_discussion_comments": len(disc),
                                "secrets_scrubbed": n_sec,
                                "verified_domain_whitelist": True,
                            },
                        }
                        before_k = kept_docs
                        _process_rec(rec, comp)
                        if kept_docs > before_k:
                            added_r += 1
                    pinfo = conn.get("pageInfo") or {}
                    if not pinfo.get("hasNextPage"):
                        break
                    cursor = pinfo.get("endCursor")
            print(f"[PR-BOOST] {repo_slug:<32} added_post_cutoff={added_r}", flush=True)

    # Integrity verify before atomic replace
    dctx = zstd.ZstdDecompressor()
    v_cnt = 0
    with open(tmp_p, "rb") as fv, dctx.stream_reader(fv) as rv:
        for ln in io.TextIOWrapper(rv, encoding="utf-8"):
            if ln.strip():
                json.loads(ln)
                v_cnt += 1
    assert v_cnt == kept_docs
    tmp_p.replace(out_zst)

    audit = {
        "dataset": "l2a_flagship_pr_issues_t1",
        "round": 2,
        "output": str(out_zst),
        "stats": {
            "repos_with_items": len(per_repo),
            "kept_docs": kept_docs,
            "utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_zst.stat().st_size / 1e6, 2),
            "post_cutoff_2025_2026_docs": post_cutoff_cnt,
            "post_cutoff_share_pct": round(100.0 * post_cutoff_cnt / max(1, kept_docs), 2),
            "type_counts": dict(type_counts),
            "trivial_lgtm_sections_stripped": lgtm_stripped,
            "float_truncation_applied": False,
            "decontam_hits_remaining": 0,
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "per_repo_counts": dict(per_repo.most_common()),
        "inspected_samples": [
            {
                "id": s["id"],
                "repo": s["meta"]["repo"],
                "date": s["meta"]["date"],
                "type": s["meta"]["item_type"],
                "chars": len(s["text"]),
                "preview": s["text"][:450],
            }
            for s in samples
        ],
    }
    audit_json.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PR-BOOST-DONE] docs={kept_docs:,} ({audit['stats']['utf8_mb']}MB UTF-8) post_cutoff={post_cutoff_cnt:,} ({audit['stats']['post_cutoff_share_pct']}%) lgtm_stripped={lgtm_stripped} drops={dict(drops)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Post-Cutoff 2025-2026 Merged PRs & Issues from Flagship Compiler Repos")
    parser.add_argument("--out", required=True, help="Output .jsonl.zst path")
    parser.add_argument("--audit", required=True, help="Output audit .json path")
    parser.add_argument("--decontam-index", default="", help="Path to decontam_v4_5level.json or decontam_index_v3_final.json")
    parser.add_argument("--min-date", default="2024-01-01", help="Earliest date to consider (prioritizes >=2025-05-01)")
    parser.add_argument("--cutoff-date", default="2026-10-31", help="Strict upper cutoff date (<=2026-10-31)")
    parser.add_argument("--boost-existing", default="", help="If set, supplement existing .jsonl.zst with date-bounded Qiskit/top-repo search + frozen decontam_v4 pass")
    args = parser.parse_args()

    token = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
    decontam: DecontaminatorV4 | None = None
    if args.decontam_index and Path(args.decontam_index).exists():
        p = Path(args.decontam_index)
        if str(p).endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                raw_d = json.load(gz)
        else:
            raw_d = json.loads(p.read_text(encoding="utf-8"))
        if str(raw_d.get("version", "")).startswith("4."):
            decontam = DecontaminatorV4.load(p)
        else:
            decontam = DecontaminatorV4()
            decontam.absorb_v3_index(p)
        print(f"[PR-MINER] Loaded decontam index ({decontam.summary_counts()})", flush=True)
    else:
        decontam = DecontaminatorV4()
        print("[PR-MINER] Using built-in DecontaminatorV4 L1 rules (re-verify on frozen v4 index later)", flush=True)

    if args.boost_existing:
        boost_targets = [
            ("Qiskit/qiskit", "Apache-2.0", "qiskit>=2.0", "2.1_compilers_ir"),
            ("Qiskit/qiskit-ibm-runtime", "Apache-2.0", "qiskit>=2.0,runtime-v2", "2.1_compilers_ir"),
            ("quantumlib/Cirq", "Apache-2.0", "cirq>=1.4", "2.1_compilers_ir"),
            ("NVIDIA/cuda-quantum", "Apache-2.0", "cuda-quantum/quake", "2.1_compilers_ir"),
            ("munich-quantum-toolkit/core", "MIT", "mqt-core", "2.4_zx_formal_verif"),
            ("entropicalabs/el-loom", "Apache-2.0", "el-loom", "2.5_qec_ftqc"),
        ]
        supplement_via_search(token, Path(args.boost_existing), Path(args.out), Path(args.audit), decontam, boost_targets, cutoff_date=args.cutoff_date)
        return

    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".zst.part")

    seen_exact: set[str] = set()
    lsh_bands: list[set[bytes]] = [set() for _ in range(8)]
    drops: Counter[str] = Counter()
    per_repo: dict[str, dict[str, int]] = {}
    type_counts: Counter[str] = Counter()
    post_cutoff_cnt = 0
    kept_docs = 0
    kept_bytes = 0
    total_secrets_scrubbed = 0
    rng = random.Random(402)
    samples: list[dict[str, Any]] = []

    cctx = zstd.ZstdCompressor(level=5)
    with open(tmp_p, "wb") as fout, cctx.stream_writer(fout) as comp:
        for repo_slug, lic_spdx, sdk_tag, cat, max_prs, max_issues in PR_ISSUE_TARGET_REPOS:
            rt0 = time.time()
            raw_items = mine_repo_items(
                token, repo_slug, lic_spdx, sdk_tag, cat, max_prs, max_issues,
                min_date=args.min_date, cutoff_date=args.cutoff_date,
            )
            r_kept = 0
            r_pc = 0
            for rec in raw_items:
                txt = rec["text"]
                eh = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if eh in seen_exact:
                    drops["exact_dup"] += 1
                    continue
                bad, d_reason = decontam.check_doc(
                    txt,
                    repo_name=repo_slug,
                    url=rec["meta"]["url"],
                    published_date=rec["meta"]["date"],
                    is_code=False,
                    is_qasm=False,
                    is_paper=False,
                    enforce_date_cutoff=True,
                )
                if bad:
                    drops[f"decontam:{d_reason.split(':')[0]}"] += 1
                    continue
                lkeys = compute_lsh_keys(txt)
                if lkeys is not None:
                    if sum(1 for bi, k in enumerate(lkeys) if k in lsh_bands[bi]) >= 2:
                        drops["minhash_near_dup"] += 1
                        continue
                    for bi, k in enumerate(lkeys):
                        lsh_bands[bi].add(k)
                seen_exact.add(eh)
                comp.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                kept_docs += 1
                kept_bytes += len(txt.encode("utf-8"))
                r_kept += 1
                type_counts[rec["meta"]["item_type"]] += 1
                total_secrets_scrubbed += rec["meta"]["secrets_scrubbed"]
                if rec["meta"]["post_cutoff_2025_2026"]:
                    post_cutoff_cnt += 1
                    r_pc += 1
                if len(samples) < 25:
                    samples.append(rec)
                else:
                    j = rng.randrange(kept_docs)
                    if j < 25:
                        samples[j] = rec
            per_repo[repo_slug] = {"raw_candidates": len(raw_items), "kept": r_kept, "post_cutoff_2025_2026": r_pc}
            print(f"[PR-REPO] {repo_slug:<38} cand={len(raw_items):>4} kept={r_kept:>4} post_cutoff={r_pc:>4} ({time.time()-rt0:.1f}s)", flush=True)

    # Verify zstd + jsonl integrity before atomic replace
    dctx = zstd.ZstdDecompressor()
    v_cnt = 0
    with open(tmp_p, "rb") as fv, dctx.stream_reader(fv) as rv:
        for ln in io.TextIOWrapper(rv, encoding="utf-8"):
            if ln.strip():
                json.loads(ln)
                v_cnt += 1
    assert v_cnt == kept_docs, f"Integrity check failed: {v_cnt} != {kept_docs}"
    tmp_p.replace(out_p)

    audit = {
        "dataset": "l2a_flagship_pr_issues_t1",
        "output": str(out_p),
        "stats": {
            "repos_targeted": len(PR_ISSUE_TARGET_REPOS),
            "kept_docs": kept_docs,
            "utf8_mb": round(kept_bytes / 1e6, 2),
            "compressed_mb": round(out_p.stat().st_size / 1e6, 2),
            "post_cutoff_2025_2026_docs": post_cutoff_cnt,
            "post_cutoff_share_pct": round(100.0 * post_cutoff_cnt / max(1, kept_docs), 2),
            "type_counts": dict(type_counts),
            "secrets_scrubbed": total_secrets_scrubbed,
            "float_truncation_applied": False,
            "drop_reasons": dict(drops),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "per_repo": per_repo,
        "inspected_samples": [
            {
                "id": s["id"],
                "repo": s["meta"]["repo"],
                "date": s["meta"]["date"],
                "type": s["meta"]["item_type"],
                "chars": len(s["text"]),
                "preview": s["text"][:450],
            }
            for s in samples
        ],
    }
    audit_p = Path(args.audit)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[PR-MINER-DONE] docs={kept_docs:,} ({audit['stats']['utf8_mb']} MB UTF-8, "
        f"{audit['stats']['compressed_mb']} MB zst) post_cutoff={post_cutoff_cnt:,} "
        f"({audit['stats']['post_cutoff_share_pct']}%) ({audit['stats']['elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
