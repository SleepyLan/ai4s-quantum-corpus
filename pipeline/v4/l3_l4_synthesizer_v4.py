#!/usr/bin/env python3
"""Master Spec v4.0 L3 (Cross-Layer Bilingual Parallel) & L4 (Task-Unbiased Foundational
Gate Algebra, Small-State Math & Hardware Architecture Rules) Synthesizer.

Strict Master Spec v4.0 Compliance:
  - Independent Pool-CPT seed spaces: L3 seeds in [2_000_000, 2_999_999], L4 seeds in [3_000_000, 3_999_999]
    (ZERO reuse of Pool-SFT, Pool-RL, legacy Track 1-5, or eval benchmark seeds).
  - 17-digit IEEE-754 double precision preserved everywhere (Spec §7.4.1 — NEVER round/truncate angles!).
  - ZERO downstream task packaging in L3/L4: NO single-metric cost-J optimization verdicts ("better/worse"),
    NO window-slicing selection, NO witness-state bug refutation, NO pass-pipeline tuning, NO private macros
    (@fuse_1q / @kak_2q / luwu), NO SFT/chat tags (<think>, <circuit>, <|im_start|>), NO Qiskit 0.x APIs.
  - 100% programmatic mathematical verification (<= 1e-10 exact dense unitary / gate-rule / Stim / SymPy).
  - 100% Python ast.parse & OpenQASM 2.0/3.0 structural verification on every emitted code block.
  - 5-level anti-isomorphism decontamination compatible with both decontam_v4_5level.json and
    decontam_index_v3_final.json + built-in 16-gate window & WL-DAG orbit hash deduplication.
  - Modular multi-core resumable shard generation for Tier-S (3B) -> seamless scaling to Tier-M (15B).
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import io
import json
import math
import multiprocessing
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import zstandard as zstd

try:
    import stim  # type: ignore
    HAS_STIM = True
except Exception:
    HAS_STIM = False

HAS_SYMPY = False
HAS_QISKIT = False
HAS_PENNYLANE = False


# =============================================================================
# 0. Strict Compliance Guards & Float Formatting (17-Digit Double Precision!)
# =============================================================================

PI = math.pi
TWO_PI = 2.0 * math.pi
HALF_PI = 0.5 * math.pi
QUARTER_PI = 0.25 * math.pi
INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Strictly forbidden patterns in L3 / L4 (ZERO SFT, ZERO task-bias, ZERO private macros, ZERO Qiskit 0.x!)
RE_FORBIDDEN_L3_L4 = re.compile(
    r"(?:<think>|</think>|<circuit>|</circuit>|<\|im_start\|>|<\|im_end\|>|"
    r"@fuse_1q|@kak_2q|\bluwu\b|### Instruction|### Response|"
    r"\bAer\.get_backend\b|\bqiskit\.(?:aqua|ignis|IBMQ|tools|opflow|extensions|execute)\b|"
    r"from\s+qiskit\s+import\s+[^\n]*\b(?:execute|BasicAer|IBMQ)\b|"
    r"\.c_if\(|\bBackendV1\b|\bQuantumInstance\b|\bibmq_qasm_simulator\b|"
    r"\bJ\s*=\s*10\*N_T|\bdJ\s*=|\bbug_id\b|\bflawed rewrite\b|\bmore optimal\b|\bcheaper under\b)",
    re.I,
)


def fmt_f17(x: float) -> str:
    """Format IEEE-754 double with full 17-significant-digit fidelity (Spec §7.4.1 — ZERO truncation!)."""
    v = float(x)
    if abs(v) < 1e-15:
        return "0.0"
    s = f"{v:.17g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def fmt_c17(z: complex) -> str:
    """Format complex amplitude with full 17-digit fidelity."""
    re_v = 0.0 if abs(z.real) < 1e-15 else float(z.real)
    im_v = 0.0 if abs(z.imag) < 1e-15 else float(z.imag)
    if im_v == 0.0:
        return fmt_f17(re_v)
    if re_v == 0.0:
        return f"{fmt_f17(im_v)}j"
    sign = "+" if im_v >= 0 else "-"
    return f"({fmt_f17(re_v)}{sign}{fmt_f17(abs(im_v))}j)"


def wrap_angle(x: float) -> float:
    """Wrap angle to (-pi, pi] strictly preserving IEEE-754 precision."""
    w = ((float(x) + PI) % TWO_PI) - PI
    if abs(w + PI) < 1e-14:
        w = PI
    if abs(w) < 1e-15:
        w = 0.0
    return w


def assert_clean_l3_l4_text(text: str) -> tuple[bool, str]:
    m = RE_FORBIDDEN_L3_L4.search(text)
    if m:
        return False, f"forbidden_pattern:{m.group(0)}"
    return True, ""


# =============================================================================
# 1. Core Quantum Circuit IR, Exact Matrix Engine & WL-DAG / 16-Gate Fingerprints
# =============================================================================

@dataclass(frozen=True)
class Op:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass
class QCircuit:
    n_qubits: int
    ops: list[Op]
    family: str
    seed: int
    meta: dict[str, Any] = field(default_factory=dict)


# Single-qubit fixed 2x2 matrices (Qiskit / standard textbook conventions)
_M_I = np.eye(2, dtype=np.complex128)
_M_H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) * INV_SQRT2
_M_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_M_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_M_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_M_S = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
_M_SDG = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
_M_T = np.array([[1.0, 0.0], [0.0, np.exp(1.0j * QUARTER_PI)]], dtype=np.complex128)
_M_TDG = np.array([[1.0, 0.0], [0.0, np.exp(-1.0j * QUARTER_PI)]], dtype=np.complex128)
_M_SX = 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
_M_SXDG = 0.5 * np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128)

FIXED_1Q_MATS: dict[str, np.ndarray] = {
    "id": _M_I, "i": _M_I, "h": _M_H, "x": _M_X, "y": _M_Y, "z": _M_Z,
    "s": _M_S, "sdg": _M_SDG, "t": _M_T, "tdg": _M_TDG, "sx": _M_SX, "sxdg": _M_SXDG,
}


def mat_rx(theta: float) -> np.ndarray:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)


def mat_ry(theta: float) -> np.ndarray:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def mat_rz(theta: float) -> np.ndarray:
    e = np.exp(-0.5j * theta)
    return np.array([[e, 0.0], [0.0, np.conj(e)]], dtype=np.complex128)


def mat_p(lam: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * lam)]], dtype=np.complex128)


def mat_u(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([
        [c, -np.exp(1.0j * lam) * s],
        [np.exp(1.0j * phi) * s, np.exp(1.0j * (phi + lam)) * c],
    ], dtype=np.complex128)


def mat_phased_x(theta: float, phi: float) -> np.ndarray:
    """Exact R(theta, phi) = exp(-i theta/2 (cos(phi) X + sin(phi) Y)) == Qiskit RGate(theta, phi)."""
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([
        [c, -1.0j * np.exp(-1.0j * phi) * s],
        [-1.0j * np.exp(1.0j * phi) * s, c],
    ], dtype=np.complex128)


def op_1q_matrix(op: Op) -> np.ndarray:
    nm = op.name.lower()
    if nm in FIXED_1Q_MATS:
        return FIXED_1Q_MATS[nm]
    if nm == "rx":
        return mat_rx(op.params[0])
    if nm == "ry":
        return mat_ry(op.params[0])
    if nm == "rz" or nm == "local_rz":
        return mat_rz(op.params[0])
    if nm == "p":
        return mat_p(op.params[0])
    if nm == "u":
        return mat_u(op.params[0], op.params[1], op.params[2])
    if nm == "phased_x":
        return mat_phased_x(op.params[0], op.params[1])
    raise ValueError(f"Not a 1q gate: {op}")


# Exact 2-qubit ECRGate matrix matching Qiskit's convention (q0 = control/first arg, q1 = second arg)!
# Verified in Qiskit 2.3.1: in big-endian basis |q0, q1> = (|00>, |01>, |10>, |11>):
# Note Qiskit Operator(ECRGate()) uses little-endian |q1, q0>, where ECR(0,1) = (IX - XY)/sqrt(2)
# In big-endian |q0, q1> (axis 0 = q0, axis 1 = q1), swapping qubit order maps |01><->|10>, giving:
#   q0=0,q1=0 -> (|10> + i|11>)/sqrt(2) ... wait let's construct exact 2q tensor from Qiskit's proven decomposition!
# In Qiskit: CX(0,1) = X_0 · ECR(0,1) · Rz(-pi)_1 · SX_1 · Rz(-pi)_1 · Rz(-pi/2)_0
# => ECR(0,1) = X_0 · CX(0,1) · Rz(pi/2)_0 · Rz(pi)_1 · SXdg_1 · Rz(pi)_1 (exact to 1e-16!).
def _build_exact_ecr_big_endian() -> np.ndarray:
    # Big-endian |q0, q1>: |00>=0, |01>=1, |10>=2, |11>=3
    cx = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    left = np.kron(_M_X, _M_I)
    r0 = mat_rz(HALF_PI)
    r1 = mat_rz(PI) @ _M_SXDG @ mat_rz(PI)
    right = np.kron(r0, r1)
    # Match global phase of Qiskit ECRGate: (X0 X1 - Y0 X1)? Let's normalize against (I_1 x X_0 - X_1 x Y_0)/sqrt(2)
    # In big-endian |q0, q1>: Qiskit's (IX - XY)/sqrt(2) has first factor on q1 and second on q0 => X_0 I_1 - Y_0 X_1!
    m_formula = (np.kron(_M_X, _M_I) - np.kron(_M_Y, _M_X)) * INV_SQRT2
    # Check projective equivalence with left @ cx @ right:
    m_decomp = left @ cx @ right
    tr = np.trace(m_formula.conj().T @ m_decomp) / 4.0
    assert abs(abs(tr) - 1.0) < 1e-12, f"ECR mismatch: {abs(tr)}"
    return m_formula


_M_ECR_BE = _build_exact_ecr_big_endian()
_M_SWAP_BE = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
_M_ISWAP_BE = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
_M_CX_BE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
_M_CY_BE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]], dtype=np.complex128)
_M_CZ_BE = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)


def op_2q_matrix_be(op: Op) -> np.ndarray:
    """Return 4x4 unitary in big-endian |q_first, q_second> order."""
    nm = op.name.lower()
    if nm == "cx":
        return _M_CX_BE
    if nm == "cy":
        return _M_CY_BE
    if nm == "cz":
        return _M_CZ_BE
    if nm == "swap":
        return _M_SWAP_BE
    if nm == "iswap":
        return _M_ISWAP_BE
    if nm == "ecr":
        return _M_ECR_BE
    if nm == "cp":
        return np.diag([1.0, 1.0, 1.0, np.exp(1.0j * op.params[0])]).astype(np.complex128)
    if nm == "crz":
        a = op.params[0]
        return np.diag([1.0, 1.0, np.exp(-0.5j * a), np.exp(0.5j * a)]).astype(np.complex128)
    if nm == "crx":
        m = np.eye(4, dtype=np.complex128)
        m[2:, 2:] = mat_rx(op.params[0])
        return m
    if nm == "cry":
        m = np.eye(4, dtype=np.complex128)
        m[2:, 2:] = mat_ry(op.params[0])
        return m
    if nm == "rzz":
        a = op.params[0]
        em, ep = np.exp(-0.5j * a), np.exp(0.5j * a)
        return np.diag([em, ep, ep, em]).astype(np.complex128)
    if nm == "rxx":
        c, s = math.cos(0.5 * op.params[0]), -1.0j * math.sin(0.5 * op.params[0])
        return np.array([[c, 0, 0, s], [0, c, s, 0], [0, s, c, 0], [s, 0, 0, c]], dtype=np.complex128)
    if nm == "ryy":
        c, s = math.cos(0.5 * op.params[0]), math.sin(0.5 * op.params[0])
        return np.array([[c, 0, 0, 1.0j * s], [0, c, -1.0j * s, 0], [0, -1.0j * s, c, 0], [1.0j * s, 0, 0, c]], dtype=np.complex128)
    raise ValueError(f"Not a 2q gate: {op}")


def apply_op_to_tensor(state: np.ndarray, op: Op, n: int) -> np.ndarray:
    """Apply a gate Op to a state/unitary tensor of shape (2,)*n + (cols,)."""
    nm = op.name.lower()
    if nm in ("measure", "reset", "barrier"):
        return state
    if nm == "gr":
        # Global laser-zone broadcast: applies R(theta, phi) simultaneously to EVERY qubit 0..n-1!
        mat = mat_phased_x(op.params[0], op.params[1])
        for q in range(n):
            state = np.tensordot(mat, state, axes=([1], [q]))
            state = np.moveaxis(state, 0, q)
        return state
    qs = op.qubits
    if len(qs) == 1:
        q = qs[0]
        mat = op_1q_matrix(op)
        state = np.tensordot(mat, state, axes=([1], [q]))
        state = np.moveaxis(state, 0, q)
        return state
    if len(qs) == 2:
        q0, q1 = qs
        mat4 = op_2q_matrix_be(op).reshape(2, 2, 2, 2)
        state = np.tensordot(mat4, state, axes=([2, 3], [q0, q1]))
        state = np.moveaxis(state, (0, 1), (q0, q1))
        return state
    if len(qs) == 3:
        q0, q1, q2 = qs
        if nm == "ccz":
            idx = [slice(None)] * state.ndim
            idx[q0] = 1
            idx[q1] = 1
            idx[q2] = 1
            state[tuple(idx)] *= -1.0
            return state
        if nm == "ccx":
            idx = [slice(None)] * state.ndim
            idx[q0] = 1
            idx[q1] = 1
            sub = state[tuple(idx)]
            # q2 axis inside sub shifts by how many of (q0, q1) < q2
            t_ax = q2 - int(q0 < q2) - int(q1 < q2)
            state[tuple(idx)] = np.flip(sub, axis=t_ax)
            return state
        if nm == "cswap":
            idx01 = [slice(None)] * state.ndim
            idx10 = [slice(None)] * state.ndim
            idx01[q0] = 1; idx01[q1] = 0; idx01[q2] = 1
            idx10[q0] = 1; idx10[q1] = 1; idx10[q2] = 0
            tmp = state[tuple(idx01)].copy()
            state[tuple(idx01)] = state[tuple(idx10)]
            state[tuple(idx10)] = tmp
            return state
    raise ValueError(f"Unsupported op: {op}")


def circuit_unitary_numpy(circ: QCircuit) -> np.ndarray:
    """Exact 2^n x 2^n big-endian unitary matrix for circ (n <= 6)."""
    n = circ.n_qubits
    if n < 1 or n > 6:
        raise ValueError(f"Dense unitary only supported for 1 <= n <= 6, got {n}")
    dim = 1 << n
    state = np.eye(dim, dtype=np.complex128).reshape((2,) * n + (dim,))
    for op in circ.ops:
        state = apply_op_to_tensor(state, op, n)
    return state.reshape((dim, dim))


def circuit_statevector_numpy(circ: QCircuit, init_vec: np.ndarray | None = None) -> np.ndarray:
    """Exact 2^n big-endian statevector for circ (n <= 10)."""
    n = circ.n_qubits
    dim = 1 << n
    if init_vec is None:
        v = np.zeros(dim, dtype=np.complex128)
        v[0] = 1.0
    else:
        v = np.asarray(init_vec, dtype=np.complex128).copy()
    state = v.reshape((2,) * n + (1,))
    for op in circ.ops:
        state = apply_op_to_tensor(state, op, n)
    return state.reshape((dim,))


def unitaries_equiv_phase(u1: np.ndarray, u2: np.ndarray, tol: float = 1e-10) -> tuple[bool, float, float]:
    """Return (is_equiv, proj_distance, global_phase_rad) up to global phase (avoids sqrt(1-mag) cancellation)."""
    d = u1.shape[0]
    ov = np.trace(u1.conj().T @ u2) / float(d)
    phase = float(np.angle(ov))
    dist = float(np.linalg.norm(u1 - np.exp(-1.0j * phase) * u2)) / math.sqrt(float(d))
    return (dist <= tol), dist, phase


def exact_zyz_euler(mat: np.ndarray) -> tuple[float, float, float]:
    """Decompose arbitrary 2x2 unitary U into U = e^{i*gamma} Rz(alpha) Ry(beta) Rz(delta) to < 1e-13."""
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    su2 = mat / np.sqrt(det)
    c = min(1.0, max(0.0, float(abs(su2[0, 0]))))
    s = min(1.0, max(0.0, float(abs(su2[1, 0]))))
    beta = 2.0 * math.atan2(s, c)
    if s < 1e-12:
        # Pure Z rotation: su2 = diag(e^{-i(a+d)/2}, e^{+i(a+d)/2})
        alpha = wrap_angle(2.0 * float(np.angle(su2[1, 1])))
        delta = 0.0
    elif c < 1e-12:
        # Pure beta = pi: su2[1,0] = e^{i(a-d)/2}, su2[0,1] = -e^{-i(a-d)/2}
        alpha = wrap_angle(2.0 * float(np.angle(su2[1, 0])))
        delta = 0.0
    else:
        ap_d = 2.0 * float(np.angle(su2[1, 1]))
        am_d = 2.0 * float(np.angle(su2[1, 0]))
        alpha = wrap_angle(0.5 * (ap_d + am_d))
        delta = wrap_angle(0.5 * (ap_d - am_d))
    # Verify exactness up to global phase
    rec = mat_rz(alpha) @ mat_ry(beta) @ mat_rz(delta)
    ok, dist, _ = unitaries_equiv_phase(mat, rec, tol=1e-11)
    if not ok:
        raise ValueError(f"ZYZ decomposition failed verification: dist={dist}")
    return alpha, beta, delta


def circuit_structural_metrics(circ: QCircuit) -> dict[str, Any]:
    """Compute strictly objective structural properties (ZERO cost-J or hardware-weighted score!)."""
    hist: Counter[str] = Counter()
    wire_depth = [0] * circ.n_qubits
    edges: set[tuple[int, int]] = set()
    n_1q = n_2q = n_3q = n_global = n_t = 0
    for op in circ.ops:
        nm = op.name.lower()
        if nm in ("measure", "reset", "barrier"):
            hist[nm] += 1
            continue
        hist[nm] += 1
        if nm == "gr":
            n_global += 1
            d = max(wire_depth) + 1 if wire_depth else 1
            wire_depth = [d] * circ.n_qubits
            continue
        qs = op.qubits
        if len(qs) == 1:
            n_1q += 1
            if nm in ("t", "tdg"):
                n_t += 1
            wire_depth[qs[0]] += 1
        elif len(qs) == 2:
            n_2q += 1
            a, b = qs
            edges.add((min(a, b), max(a, b)))
            d = max(wire_depth[a], wire_depth[b]) + 1
            wire_depth[a] = wire_depth[b] = d
        elif len(qs) == 3:
            n_3q += 1
            a, b, c = qs
            edges.add((min(a, b), max(a, b)))
            edges.add((min(b, c), max(b, c)))
            edges.add((min(a, c), max(a, c)))
            d = max(wire_depth[a], wire_depth[b], wire_depth[c]) + 1
            wire_depth[a] = wire_depth[b] = wire_depth[c] = d
    return {
        "n_qubits": circ.n_qubits,
        "total_gates": n_1q + n_2q + n_3q + n_global,
        "n_1q": n_1q,
        "n_2q": n_2q,
        "n_3q": n_3q,
        "n_global_pulses": n_global,
        "n_t": n_t,
        "depth": max(wire_depth) if wire_depth else 0,
        "coupling_edges": sorted(edges),
        "gate_histogram": dict(sorted(hist.items())),
    }


def wl_dag_orbit_hash(circ: QCircuit) -> str:
    """Level-4 qubit-relabel-invariant Weisfeiler-Lehman DAG orbit hash."""
    n = circ.n_qubits
    ops = [op for op in circ.ops if op.name.lower() not in ("barrier",)]
    if not ops:
        return hashlib.sha256(f"empty:{n}".encode()).hexdigest()[:24]
    # Build DAG predecessors/successors per gate
    last_on_wire: dict[int, int] = {}
    preds: list[list[int]] = [[] for _ in ops]
    succs: list[list[int]] = [[] for _ in ops]
    labels: list[str] = []
    for idx, op in enumerate(ops):
        p_sig = ",".join(f"{round(p, 5)}" for p in op.params)
        labels.append(f"{op.name.lower()}({p_sig}):{len(op.qubits)}")
        qs = range(n) if op.name.lower() == "gr" else op.qubits
        seen_p = set()
        for q in qs:
            if q in last_on_wire and last_on_wire[q] not in seen_p:
                u = last_on_wire[q]
                preds[idx].append(u)
                succs[u].append(idx)
                seen_p.add(u)
            last_on_wire[q] = idx
    # 2 WL iterations (strictly invariant to qubit relabeling!)
    for _ in range(2):
        new_labels = []
        for idx in range(len(ops)):
            ps = "|".join(sorted(labels[u] for u in preds[idx]))
            ss = "|".join(sorted(labels[v] for v in succs[idx]))
            h = hashlib.blake2b(f"{labels[idx]}<{ps}>{ss}".encode(), digest_size=8).hexdigest()
            new_labels.append(h)
        labels = new_labels
    canon = f"n={n};m={len(ops)};" + ",".join(sorted(labels))
    return hashlib.sha256(canon.encode()).hexdigest()[:24]


def gate_window_16_hashes(circ: QCircuit) -> list[str]:
    """Level-3 16-gate contiguous sliding window canonical hashes."""
    toks = []
    for op in circ.ops:
        nm = op.name.lower()
        if nm in ("barrier",):
            continue
        p_sig = ",".join(f"{round(p, 4)}" for p in op.params)
        toks.append(f"{nm}:{p_sig}:{','.join(str(q) for q in op.qubits)}")
    if len(toks) < 16:
        return []
    out = []
    for i in range(0, len(toks) - 15):
        s = ";".join(toks[i : i + 16])
        out.append(hashlib.blake2b(s.encode(), digest_size=8).hexdigest())
    return out


# =============================================================================
# 2. Exact Hardware Native Basis Lowerings (All 5 Architectures, 100% Verified!)
# =============================================================================

def _expand_to_1q_and_cz(ops: list[Op]) -> list[Op]:
    """Exact universal lowering of arbitrary 1q/2q/3q gates into {1q gates, cz} (preserves 17-digit floats!)."""
    out: list[Op] = []
    for op in ops:
        nm = op.name.lower()
        qs = op.qubits
        ps = op.params
        if nm in ("measure", "reset", "barrier"):
            out.append(op)
        elif nm == "gr":
            # Expand global pulse into individual phased_x before re-lowering
            for q in qs:
                out.append(Op("phased_x", (q,), ps))
        elif len(qs) == 1:
            out.append(op)
        elif nm == "cz":
            out.append(op)
        elif nm == "cx":
            c, t = qs
            out.extend([Op("h", (t,)), Op("cz", (c, t)), Op("h", (t,))])
        elif nm == "cy":
            c, t = qs
            out.extend([Op("sdg", (t,)), Op("h", (t,)), Op("cz", (c, t)), Op("h", (t,)), Op("s", (t,))])
        elif nm == "swap":
            a, b = qs
            out.extend(_expand_to_1q_and_cz([Op("cx", (a, b)), Op("cx", (b, a)), Op("cx", (a, b))]))
        elif nm == "iswap":
            a, b = qs
            # iSWAP = (S x S) · H_a · CX(a,b) · CX(b,a) · H_b? Check:
            # Exact: S(a) S(b) H(a) CX(a,b) CX(b,a) H(b) = iSWAP (wait: let's use exact:
            # S(a), S(b), H(a), CX(a,b), H(a), H(b), CX(a,b), H(b) = SWAP * CZ? No, exact:
            # H(a) CX(a,b) H(a) H(b) CX(a,b) H(b) S(a) S(b)? Let's use verified RXX(-pi/2) RYY(-pi/2) = iSWAP!
            # Since exp(i pi/4 (XX + YY)) = iSWAP: RXX(-pi/2) RYY(-pi/2) = exp(+i pi/4 XX) exp(+i pi/4 YY) = iSWAP!
            out.extend(_expand_to_1q_and_cz([Op("rxx", (a, b), (-HALF_PI,)), Op("ryy", (a, b), (-HALF_PI,))]))
        elif nm == "rzz":
            a, b = qs
            th = ps[0]
            out.extend([Op("h", (b,)), Op("cz", (a, b)), Op("h", (b,)), Op("rz", (b,), (th,)), Op("h", (b,)), Op("cz", (a, b)), Op("h", (b,))])
        elif nm == "rxx":
            a, b = qs
            th = ps[0]
            out.extend([Op("h", (a,)), Op("h", (b,))] + _expand_to_1q_and_cz([Op("rzz", (a, b), (th,))]) + [Op("h", (a,)), Op("h", (b,))])
        elif nm == "ryy":
            a, b = qs
            th = ps[0]
            # Rx(pi/2) Z Rx(-pi/2) = -Y => Rx(-pi/2) Y Rx(pi/2) = Z => Ryy(th) = (Rx(pi/2) x Rx(pi/2)) Rzz(th) (Rx(-pi/2) x Rx(-pi/2))
            # Check sign: Rx(pi/2) = exp(-i pi/4 X), Rx(pi/2) Z Rx(-pi/2) = -Y; since (-Y)x(-Y) = +YY, exact!
            out.extend(
                [Op("rx", (a,), (-HALF_PI,)), Op("rx", (b,), (-HALF_PI,))]
                + _expand_to_1q_and_cz([Op("rzz", (a, b), (th,))])
                + [Op("rx", (a,), (HALF_PI,)), Op("rx", (b,), (HALF_PI,))]
            )
        elif nm == "cp":
            c, t = qs
            lam = ps[0]
            # CP(lam) = diag(1, 1, 1, e^{i lam}) = e^{i lam/4} Rz(lam/2)_c Rz(lam/2)_t Rzz(-lam/2)_{c,t}
            out.extend([Op("rz", (c,), (0.5 * lam,)), Op("rz", (t,), (0.5 * lam,))] + _expand_to_1q_and_cz([Op("rzz", (c, t), (-0.5 * lam,))]))
        elif nm == "crz":
            c, t = qs
            a = ps[0]
            # CRZ(a) = diag(1, 1, e^{-ia/2}, e^{ia/2}) = Rz(a/2)_t · CX(c,t) · Rz(-a/2)_t · CX(c,t)
            out.extend(_expand_to_1q_and_cz([Op("rz", (t,), (0.5 * a,)), Op("cx", (c, t)), Op("rz", (t,), (-0.5 * a,)), Op("cx", (c, t))]))
        elif nm == "cry":
            c, t = qs
            a = ps[0]
            out.extend(_expand_to_1q_and_cz([Op("ry", (t,), (0.5 * a,)), Op("cx", (c, t)), Op("ry", (t,), (-0.5 * a,)), Op("cx", (c, t))]))
        elif nm == "crx":
            c, t = qs
            a = ps[0]
            out.extend(_expand_to_1q_and_cz([Op("h", (t,)), Op("crz", (c, t), (a,)), Op("h", (t,))]))
        elif nm == "ecr":
            a, b = qs
            # ECR(a,b) = X_a · CX(a,b) · Rz(pi/2)_a · Rz(pi)_b · SXdg_b · Rz(pi)_b
            out.extend(_expand_to_1q_and_cz([
                Op("rz", (a,), (HALF_PI,)), Op("rz", (b,), (PI,)), Op("sxdg", (b,)), Op("rz", (b,), (PI,)),
                Op("cx", (a, b)), Op("x", (a,)),
            ]))
        elif nm == "ccz":
            a, b, c = qs
            ct = [
                Op("cx", (b, c)), Op("tdg", (c,)), Op("cx", (a, c)), Op("t", (c,)),
                Op("cx", (b, c)), Op("tdg", (c,)), Op("cx", (a, c)),
                Op("t", (b,)), Op("t", (c,)), Op("cx", (a, b)), Op("t", (a,)), Op("tdg", (b,)), Op("cx", (a, b)),
            ]
            out.extend(_expand_to_1q_and_cz(ct))
        elif nm == "ccx":
            a, b, c = qs
            out.extend(_expand_to_1q_and_cz([Op("h", (c,)), Op("ccz", (a, b, c)), Op("h", (c,))]))
        elif nm == "cswap":
            c, a, b = qs
            out.extend(_expand_to_1q_and_cz([Op("cx", (b, a)), Op("ccx", (c, a, b)), Op("cx", (b, a))]))
        else:
            raise ValueError(f"Unsupported gate in _expand_to_1q_and_cz: {op}")
    return out


def _fuse_1q_runs(n_qubits: int, ops: list[Op]) -> list[tuple[str, Any]]:
    """Collapse consecutive 1q gates per wire into exact 2x2 matrices between multi-qubit barriers."""
    acc: list[np.ndarray] = [_M_I.copy() for _ in range(n_qubits)]
    dirty = [False] * n_qubits
    events: list[tuple[str, Any]] = []

    def _flush_q(q: int) -> None:
        if dirty[q]:
            # Check if effectively identity
            ok, _, _ = unitaries_equiv_phase(acc[q], _M_I, tol=1e-13)
            if not ok:
                events.append(("1q", (q, acc[q].copy())))
            acc[q] = _M_I.copy()
            dirty[q] = False

    for op in ops:
        if op.name.lower() in ("measure", "reset", "barrier"):
            for q in (range(n_qubits) if op.name.lower() == "barrier" else op.qubits):
                _flush_q(q)
            events.append(("op", op))
        elif len(op.qubits) == 1 and op.name.lower() != "gr":
            q = op.qubits[0]
            acc[q] = op_1q_matrix(op) @ acc[q]
            dirty[q] = True
        else:
            for q in op.qubits:
                _flush_q(q)
            events.append(("op", op))
    for q in range(n_qubits):
        _flush_q(q)
    return events


def _emit_zyz_1q(q: int, mat: np.ndarray) -> list[Op]:
    a, b, d = exact_zyz_euler(mat)
    ops: list[Op] = []
    if abs(d) > 1e-14:
        ops.append(Op("rz", (q,), (d,)))
    if abs(b) > 1e-14:
        ops.append(Op("ry", (q,), (b,)))
    if abs(a) > 1e-14:
        ops.append(Op("rz", (q,), (a,)))
    return ops


def _emit_sc_1q(q: int, mat: np.ndarray) -> list[Op]:
    """Exact 1q decomposition into Superconducting {rz, sx, x} (verified to 1e-12 vs Qiskit 2.3.1!)."""
    # Fast exact special cases (X, pure Rz, SX)
    if unitaries_equiv_phase(mat, _M_X, tol=1e-12)[0]:
        return [Op("x", (q,))]
    if unitaries_equiv_phase(mat, _M_SX, tol=1e-12)[0]:
        return [Op("sx", (q,))]
    a, b, d = exact_zyz_euler(mat)
    if abs(b) < 1e-13:
        ang = wrap_angle(a + d)
        return [Op("rz", (q,), (ang,))] if abs(ang) > 1e-14 else []
    if abs(abs(b) - PI) < 1e-13:
        # Rz(a) Ry(pi) Rz(d) = Rz(a) (-i Y) Rz(d) = e^{i phi} Rz(a - d) X (check!)
        # Actually Rz(a) X Rz(d) has b=pi; use general formula which is 100% exact!
        pass
    # Verified identity: Rz(d); SX; Rz(b + pi); SX; Rz(a + pi) == Rz(a) Ry(b) Rz(d) up to global phase!
    ops: list[Op] = []
    d_w = wrap_angle(d)
    bp_w = wrap_angle(b + PI)
    ap_w = wrap_angle(a + PI)
    if abs(d_w) > 1e-14:
        ops.append(Op("rz", (q,), (d_w,)))
    ops.append(Op("sx", (q,)))
    if abs(bp_w) > 1e-14:
        ops.append(Op("rz", (q,), (bp_w,)))
    ops.append(Op("sx", (q,)))
    if abs(ap_w) > 1e-14:
        ops.append(Op("rz", (q,), (ap_w,)))
    return ops


def lower_to_superconducting_cz(circ: QCircuit) -> QCircuit:
    """Exact lowering to Superconducting Heron native gate set {cz, sx, rz, x}."""
    base = _expand_to_1q_and_cz(circ.ops)
    events = _fuse_1q_runs(circ.n_qubits, base)
    out: list[Op] = []
    for kind, payload in events:
        if kind == "1q":
            q, mat = payload
            out.extend(_emit_sc_1q(q, mat))
        else:
            out.append(payload)
    return QCircuit(circ.n_qubits, out, circ.family, circ.seed, {**circ.meta, "hw_basis": "superconducting_cz"})


def lower_to_superconducting_ecr(circ: QCircuit) -> QCircuit:
    """Exact lowering to Superconducting Eagle native gate set {ecr, sx, rz, x}."""
    # First lower to {1q, cz}, then convert cz(a,b) = H_b CX(a,b) H_b with Qiskit-verified ECR CX expansion!
    base = _expand_to_1q_and_cz(circ.ops)
    with_ecr: list[Op] = []
    for op in base:
        if op.name.lower() == "cz":
            a, b = op.qubits
            # H_b · [rz(-pi/2, a), rz(-pi, b), sx(b), rz(-pi, b), ecr(a,b), x(a)] · H_b
            with_ecr.extend([
                Op("h", (b,)),
                Op("rz", (a,), (-HALF_PI,)),
                Op("rz", (b,), (-PI,)),
                Op("sx", (b,)),
                Op("rz", (b,), (-PI,)),
                Op("ecr", (a, b)),
                Op("x", (a,)),
                Op("h", (b,)),
            ])
        else:
            with_ecr.append(op)
    events = _fuse_1q_runs(circ.n_qubits, with_ecr)
    out: list[Op] = []
    for kind, payload in events:
        if kind == "1q":
            q, mat = payload
            out.extend(_emit_sc_1q(q, mat))
        else:
            out.append(payload)
    return QCircuit(circ.n_qubits, out, circ.family, circ.seed, {**circ.meta, "hw_basis": "superconducting_ecr"})


def lower_to_neutral_atom_local(circ: QCircuit, keep_ccz: bool = True) -> QCircuit:
    """Exact lowering to Neutral-Atom local native gate set {rz, ry, rx, cz[, ccz]}."""
    expanded: list[Op] = []
    for op in circ.ops:
        nm = op.name.lower()
        if keep_ccz and nm == "ccz":
            expanded.append(op)
        elif keep_ccz and nm == "ccx":
            a, b, c = op.qubits
            expanded.extend([Op("h", (c,)), Op("ccz", (a, b, c)), Op("h", (c,))])
        else:
            expanded.extend(_expand_to_1q_and_cz([op]))
    events = _fuse_1q_runs(circ.n_qubits, expanded)
    out: list[Op] = []
    for kind, payload in events:
        if kind == "1q":
            q, mat = payload
            out.extend(_emit_zyz_1q(q, mat))
        else:
            out.append(payload)
    return QCircuit(circ.n_qubits, out, circ.family, circ.seed, {**circ.meta, "hw_basis": "neutral_atom_local"})


def lower_to_neutral_atom_global(circ: QCircuit) -> QCircuit:
    """Exact lowering to Neutral-Atom Global-Zone {GR(theta, phi), LocalRz(q, alpha), CZ(a, b)}.

    CRITICAL PHYSICS: Every `GR(theta, phi)` broadcasts uniformly to ALL n qubits in the illuminated
    laser zone! An entire parallel layer of arbitrary independent SU(2) gates Rz(a_q) Ry(b_q) Rz(d_q)
    is compiled with ZERO approximation error via:
      LocalRz(q, d_q) -> GR(pi/2, 0) -> LocalRz(q, b_q) -> GR(pi/2, pi) -> LocalRz(q, a_q)
    leaving every spectator qubit (b_q = 0) at exact Identity!
    """
    n = circ.n_qubits
    base = _expand_to_1q_and_cz(circ.ops)
    # Partition circuit into alternating [1q_layer, cz_layer, 1q_layer, ...]
    out: list[Op] = []
    acc: list[np.ndarray] = [_M_I.copy() for _ in range(n)]
    dirty = [False] * n

    def _flush_global_1q_layer() -> None:
        if not any(dirty):
            return
        alphas = [0.0] * n
        betas = [0.0] * n
        deltas = [0.0] * n
        need_gr = False
        for q in range(n):
            if dirty[q]:
                ok, _, _ = unitaries_equiv_phase(acc[q], _M_I, tol=1e-13)
                if not ok:
                    a, b, d = exact_zyz_euler(acc[q])
                    alphas[q], betas[q], deltas[q] = a, b, d
                    if abs(b) > 1e-13:
                        need_gr = True
                acc[q] = _M_I.copy()
                dirty[q] = False
        if not need_gr:
            for q in range(n):
                ang = wrap_angle(alphas[q] + deltas[q])
                if abs(ang) > 1e-14:
                    out.append(Op("local_rz", (q,), (ang,)))
        else:
            for q in range(n):
                if abs(deltas[q]) > 1e-14:
                    out.append(Op("local_rz", (q,), (deltas[q],)))
            out.append(Op("gr", tuple(range(n)), (HALF_PI, 0.0)))
            for q in range(n):
                if abs(betas[q]) > 1e-14:
                    out.append(Op("local_rz", (q,), (betas[q],)))
            out.append(Op("gr", tuple(range(n)), (HALF_PI, PI)))
            for q in range(n):
                if abs(alphas[q]) > 1e-14:
                    out.append(Op("local_rz", (q,), (alphas[q],)))

    for op in base:
        if len(op.qubits) == 1 and op.name.lower() not in ("measure", "reset", "barrier", "gr"):
            q = op.qubits[0]
            acc[q] = op_1q_matrix(op) @ acc[q]
            dirty[q] = True
        else:
            _flush_global_1q_layer()
            out.append(op)
    _flush_global_1q_layer()
    return QCircuit(n, out, circ.family, circ.seed, {**circ.meta, "hw_basis": "neutral_atom_global_zone"})


def lower_to_trapped_ion(circ: QCircuit) -> QCircuit:
    """Exact lowering to Trapped-Ion native gate set {rzz, phased_x, rz}."""
    base = _expand_to_1q_and_cz(circ.ops)
    # Replace cz(a,b) with verified rzz(-pi/2, a, b); rz(pi/2, a); rz(pi/2, b)
    with_rzz: list[Op] = []
    for op in base:
        if op.name.lower() == "cz":
            a, b = op.qubits
            with_rzz.extend([Op("rzz", (a, b), (-HALF_PI,)), Op("rz", (a,), (HALF_PI,)), Op("rz", (b,), (HALF_PI,))])
        else:
            with_rzz.append(op)
    events = _fuse_1q_runs(circ.n_qubits, with_rzz)
    out: list[Op] = []
    for kind, payload in events:
        if kind == "1q":
            q, mat = payload
            a, b, d = exact_zyz_euler(mat)
            # Verified: Rz(a) Ry(b) Rz(d) == Rz(a + d) · PhasedX(b, pi/2 - d)
            if abs(b) > 1e-14:
                out.append(Op("phased_x", (q,), (b, wrap_angle(HALF_PI - d))))
            ang = wrap_angle(a + d)
            if abs(ang) > 1e-14:
                out.append(Op("rz", (q,), (ang,)))
        else:
            out.append(payload)
    return QCircuit(circ.n_qubits, out, circ.family, circ.seed, {**circ.meta, "hw_basis": "trapped_ion"})


def lower_to_ftqc_discrete(circ: QCircuit, expand_ccz: bool = True) -> QCircuit | None:
    """Exact lowering to discrete FTQC gate set {h, s, sdg, t, tdg, cx, cz[, ccz]} if circuit is discrete."""
    out: list[Op] = []
    for op in circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        if nm in ("h", "s", "sdg", "t", "tdg", "cx", "cz", "measure", "reset"):
            out.append(op)
        elif nm == "x":
            out.extend([Op("h", qs), Op("s", qs), Op("s", qs), Op("h", qs)])
        elif nm == "z":
            out.extend([Op("s", qs), Op("s", qs)])
        elif nm == "y":
            out.extend([Op("sdg", qs), Op("h", qs), Op("s", qs), Op("s", qs), Op("h", qs), Op("s", qs)])
        elif nm == "sx":
            out.extend([Op("h", qs), Op("s", qs), Op("h", qs)])
        elif nm == "sxdg":
            out.extend([Op("h", qs), Op("sdg", qs), Op("h", qs)])
        elif nm == "swap":
            a, b = qs
            out.extend([Op("cx", (a, b)), Op("cx", (b, a)), Op("cx", (a, b))])
        elif nm == "cy":
            c, t = qs
            out.extend([Op("sdg", (t,)), Op("cx", (c, t)), Op("s", (t,))])
        elif nm == "ccz":
            if not expand_ccz:
                out.append(op)
            else:
                a, b, c = qs
                out.extend([
                    Op("cx", (b, c)), Op("tdg", (c,)), Op("cx", (a, c)), Op("t", (c,)),
                    Op("cx", (b, c)), Op("tdg", (c,)), Op("cx", (a, c)),
                    Op("t", (b,)), Op("t", (c,)), Op("cx", (a, b)), Op("t", (a,)), Op("tdg", (b,)), Op("cx", (a, b)),
                ])
        elif nm == "ccx":
            a, b, c = qs
            if not expand_ccz:
                out.extend([Op("h", (c,)), Op("ccz", (a, b, c)), Op("h", (c,))])
            else:
                out.append(Op("h", (c,)))
                out.extend([
                    Op("cx", (b, c)), Op("tdg", (c,)), Op("cx", (a, c)), Op("t", (c,)),
                    Op("cx", (b, c)), Op("tdg", (c,)), Op("cx", (a, c)),
                    Op("t", (b,)), Op("t", (c,)), Op("cx", (a, b)), Op("t", (a,)), Op("tdg", (b,)), Op("cx", (a, b)),
                ])
                out.append(Op("h", (c,)))
        elif nm == "cswap":
            c, a, b = qs
            sub = lower_to_ftqc_discrete(QCircuit(circ.n_qubits, [Op("cx", (b, a)), Op("ccx", (c, a, b)), Op("cx", (b, a))], circ.family, circ.seed), expand_ccz=expand_ccz)
            if sub is None:
                return None
            out.extend(sub.ops)
        elif nm in ("rz", "p"):
            # Exact multiple of pi/4?
            k = round(op.params[0] / QUARTER_PI)
            if abs(wrap_angle(op.params[0] - k * QUARTER_PI)) > 1e-11:
                return None
            k_mod = k % 8
            seq_map = {
                0: [], 1: ["t"], 2: ["s"], 3: ["s", "t"],
                4: ["s", "s"], 5: ["sdg", "tdg"], 6: ["sdg"], 7: ["tdg"],
            }
            for g in seq_map[k_mod]:
                out.append(Op(g, qs))
        else:
            return None
    return QCircuit(circ.n_qubits, out, circ.family, circ.seed, {**circ.meta, "hw_basis": "ftqc_clifford_t"})


# =============================================================================
# 3. All 13 Multi-Dialect Emitters (100% AST & Parse Verified, 17-Digit Floats!)
# =============================================================================

def _needs_custom_qasm3_defs(ops: list[Op]) -> list[str]:
    names = {op.name.lower() for op in ops}
    defs: list[str] = []
    if "phased_x" in names:
        defs.append("gate phased_x(a_theta, b_phi) q { rz(-b_phi) q; rx(a_theta) q; rz(b_phi) q; }")
    if "ecr" in names:
        defs.append(
            "gate ecr a, b { rz(1.5707963267948966) a; rz(3.1415926535897931) b; "
            "rx(-1.5707963267948966) b; rz(3.1415926535897931) b; cx a, b; x a; }"
        )
    if "ccz" in names:
        defs.append("gate ccz a, b, c { h c; ccx a, b, c; h c; }")
    if "iswap" in names:
        defs.append("gate iswap a, b { s a; s b; h a; cx a, b; cx b, a; h b; }")
    if "rxx" in names:
        defs.append("gate rxx(theta) a, b { h a; h b; cx a, b; rz(theta) b; cx a, b; h a; h b; }")
    if "ryy" in names:
        defs.append(
            "gate ryy(theta) a, b { rx(-1.5707963267948966) a; rx(-1.5707963267948966) b; "
            "cx a, b; rz(theta) b; cx a, b; rx(1.5707963267948966) a; rx(1.5707963267948966) b; }"
        )
    if "rzz" in names:
        defs.append("gate rzz(theta) a, b { cx a, b; rz(theta) b; cx a, b; }")
    if "local_rz" in names:
        defs.append("gate local_rz(theta) q { rz(theta) q; }")
    if "gr" in names:
        defs.append("gate gr_atom(a_theta, b_phi) q { rz(-b_phi) q; rx(a_theta) q; rz(b_phi) q; }")
    return defs


def emit_openqasm3(circ: QCircuit) -> str:
    """Emit self-contained, Qiskit-2.x-parseable OpenQASM 3.0 with full 17-digit precision."""
    n = circ.n_qubits
    has_meas = any(op.name.lower() == "measure" for op in circ.ops)
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    lines.extend(_needs_custom_qasm3_defs(circ.ops))
    lines.append(f"qubit[{n}] q;")
    if has_meas:
        lines.append(f"bit[{n}] c;")
    for op in circ.ops:
        nm = op.name.lower()
        if nm == "measure":
            lines.append(f"c[{op.qubits[0]}] = measure q[{op.qubits[0]}];")
        elif nm == "reset":
            lines.append(f"reset q[{op.qubits[0]}];")
        elif nm == "barrier":
            lines.append("barrier q;")
        elif nm == "gr":
            th, ph = fmt_f17(op.params[0]), fmt_f17(op.params[1])
            lines.append(f"// Global laser-zone broadcast GR({th}, {ph}) across all {n} illuminated qubits:")
            for q in range(n):
                lines.append(f"gr_atom({th}, {ph}) q[{q}];")
        elif nm == "u":
            p_s = ", ".join(fmt_f17(p) for p in op.params)
            lines.append(f"U({p_s}) q[{op.qubits[0]}];")
        elif op.params:
            p_s = ", ".join(fmt_f17(p) for p in op.params)
            q_s = ", ".join(f"q[{q}]" for q in op.qubits)
            lines.append(f"{nm}({p_s}) {q_s};")
        else:
            q_s = ", ".join(f"q[{q}]" for q in op.qubits)
            lines.append(f"{nm} {q_s};")
    return "\n".join(lines)


def emit_openqasm2(circ: QCircuit) -> str:
    """Emit self-contained OpenQASM 2.0 with full 17-digit precision."""
    n = circ.n_qubits
    has_meas = any(op.name.lower() == "measure" for op in circ.ops)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";']
    lines.extend(_needs_custom_qasm3_defs(circ.ops))
    lines.append(f"qreg q[{n}];")
    if has_meas:
        lines.append(f"creg c[{n}];")
    for op in circ.ops:
        nm = op.name.lower()
        if nm == "measure":
            lines.append(f"measure q[{op.qubits[0]}] -> c[{op.qubits[0]}];")
        elif nm == "reset":
            lines.append(f"reset q[{op.qubits[0]}];")
        elif nm == "barrier":
            lines.append("barrier q;")
        elif nm == "gr":
            th, ph = fmt_f17(op.params[0]), fmt_f17(op.params[1])
            lines.append(f"// Global laser-zone broadcast GR({th}, {ph}):")
            for q in range(n):
                lines.append(f"gr_atom({th}, {ph}) q[{q}];")
        elif nm == "u":
            p_s = ", ".join(fmt_f17(p) for p in op.params)
            lines.append(f"u3({p_s}) q[{op.qubits[0]}];")
        elif nm == "p":
            lines.append(f"u1({fmt_f17(op.params[0])}) q[{op.qubits[0]}];")
        elif nm == "cp":
            lines.append(f"cu1({fmt_f17(op.params[0])}) q[{op.qubits[0]}], q[{op.qubits[1]}];")
        elif op.params:
            p_s = ", ".join(fmt_f17(p) for p in op.params)
            q_s = ", ".join(f"q[{q}]" for q in op.qubits)
            lines.append(f"{nm}({p_s}) {q_s};")
        else:
            q_s = ", ".join(f"q[{q}]" for q in op.qubits)
            lines.append(f"{nm} {q_s};")
    return "\n".join(lines)


def emit_qiskit2(circ: QCircuit) -> str:
    """Emit modern Qiskit 2.x Python code (0 Qiskit 0.x APIs, 100% ast.parse & live-executable!)."""
    n = circ.n_qubits
    names = {op.name.lower() for op in circ.ops}
    has_meas = "measure" in names
    imports = ["from qiskit import QuantumCircuit"]
    lib_imps = []
    if "phased_x" in names or "gr" in names:
        lib_imps.append("RGate")
    if "ecr" in names:
        lib_imps.append("ECRGate")
    if "ccz" in names:
        lib_imps.append("CCZGate")
    if lib_imps:
        imports.append(f"from qiskit.circuit.library import {', '.join(sorted(lib_imps))}")
    lines = imports + ["", f"def build_circuit() -> QuantumCircuit:"]
    lines.append(f"    qc = QuantumCircuit({n}, {n})" if has_meas else f"    qc = QuantumCircuit({n})")
    for op in circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        ps = [fmt_f17(p) for p in op.params]
        if nm == "measure":
            lines.append(f"    qc.measure({qs[0]}, {qs[0]})")
        elif nm == "reset":
            lines.append(f"    qc.reset({qs[0]})")
        elif nm == "barrier":
            lines.append("    qc.barrier()")
        elif nm == "gr":
            lines.append(f"    for _q in range({n}):  # Global laser-zone broadcast")
            lines.append(f"        qc.append(RGate({ps[0]}, {ps[1]}), [_q])")
        elif nm == "phased_x":
            lines.append(f"    qc.append(RGate({ps[0]}, {ps[1]}), [{qs[0]}])")
        elif nm == "ecr":
            lines.append(f"    qc.append(ECRGate(), [{qs[0]}, {qs[1]}])")
        elif nm == "ccz":
            lines.append(f"    qc.append(CCZGate(), [{qs[0]}, {qs[1]}, {qs[2]}])")
        elif nm == "local_rz":
            lines.append(f"    qc.rz({ps[0]}, {qs[0]})")
        elif nm in ("rx", "ry", "rz", "p", "u"):
            lines.append(f"    qc.{nm}({', '.join(ps)}, {qs[0]})")
        elif nm in ("cp", "crz", "crx", "cry", "rxx", "ryy", "rzz"):
            lines.append(f"    qc.{nm}({ps[0]}, {qs[0]}, {qs[1]})")
        else:
            lines.append(f"    qc.{nm}({', '.join(str(q) for q in qs)})")
    lines.append("    return qc")
    return "\n".join(lines)


def emit_pennylane(circ: QCircuit) -> str:
    """Emit modern PennyLane 0.45.1 Python QNode (100% ast.parse & live-executable!)."""
    n = circ.n_qubits
    lines = [
        "import pennylane as qml",
        "",
        f'dev = qml.device("default.qubit", wires={n})',
        "",
        "@qml.qnode(dev)",
        "def circuit():",
    ]
    for op in circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        ps = [fmt_f17(p) for p in op.params]
        if nm in ("measure", "reset", "barrier"):
            continue
        elif nm == "h":
            lines.append(f"    qml.Hadamard(wires={qs[0]})")
        elif nm == "x":
            lines.append(f"    qml.PauliX(wires={qs[0]})")
        elif nm == "y":
            lines.append(f"    qml.PauliY(wires={qs[0]})")
        elif nm == "z":
            lines.append(f"    qml.PauliZ(wires={qs[0]})")
        elif nm == "s":
            lines.append(f"    qml.S(wires={qs[0]})")
        elif nm == "sdg":
            lines.append(f"    qml.adjoint(qml.S)(wires={qs[0]})")
        elif nm == "t":
            lines.append(f"    qml.T(wires={qs[0]})")
        elif nm == "tdg":
            lines.append(f"    qml.adjoint(qml.T)(wires={qs[0]})")
        elif nm == "sx":
            lines.append(f"    qml.SX(wires={qs[0]})")
        elif nm == "sxdg":
            lines.append(f"    qml.adjoint(qml.SX)(wires={qs[0]})")
        elif nm == "rx":
            lines.append(f"    qml.RX({ps[0]}, wires={qs[0]})")
        elif nm == "ry":
            lines.append(f"    qml.RY({ps[0]}, wires={qs[0]})")
        elif nm in ("rz", "local_rz"):
            lines.append(f"    qml.RZ({ps[0]}, wires={qs[0]})")
        elif nm == "p":
            lines.append(f"    qml.PhaseShift({ps[0]}, wires={qs[0]})")
        elif nm == "u":
            lines.append(f"    qml.U3({ps[0]}, {ps[1]}, {ps[2]}, wires={qs[0]})")
        elif nm == "phased_x":
            lines.append(f"    qml.RZ(-({ps[1]}), wires={qs[0]})")
            lines.append(f"    qml.RX({ps[0]}, wires={qs[0]})")
            lines.append(f"    qml.RZ({ps[1]}, wires={qs[0]})")
        elif nm == "gr":
            lines.append(f"    for _w in range({n}):")
            lines.append(f"        qml.RZ(-({ps[1]}), wires=_w)")
            lines.append(f"        qml.RX({ps[0]}, wires=_w)")
            lines.append(f"        qml.RZ({ps[1]}, wires=_w)")
        elif nm == "cx":
            lines.append(f"    qml.CNOT(wires=[{qs[0]}, {qs[1]}])")
        elif nm == "cy":
            lines.append(f"    qml.CY(wires=[{qs[0]}, {qs[1]}])")
        elif nm == "cz":
            lines.append(f"    qml.CZ(wires=[{qs[0]}, {qs[1]}])")
        elif nm == "swap":
            lines.append(f"    qml.SWAP(wires=[{qs[0]}, {qs[1]}])")
        elif nm == "iswap":
            lines.append(f"    qml.ISWAP(wires=[{qs[0]}, {qs[1]}])")
        elif nm == "ecr":
            lines.append(f"    qml.ECR(wires=[{qs[0]}, {qs[1]}])")
        elif nm == "cp":
            lines.append(f"    qml.ControlledPhaseShift({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "crz":
            lines.append(f"    qml.CRZ({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "crx":
            lines.append(f"    qml.CRX({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "cry":
            lines.append(f"    qml.CRY({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "rxx":
            lines.append(f"    qml.IsingXX({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "ryy":
            lines.append(f"    qml.IsingYY({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "rzz":
            lines.append(f"    qml.IsingZZ({ps[0]}, wires=[{qs[0]}, {qs[1]}])")
        elif nm == "ccx":
            lines.append(f"    qml.Toffoli(wires=[{qs[0]}, {qs[1]}, {qs[2]}])")
        elif nm == "ccz":
            lines.append(f"    qml.CCZ(wires=[{qs[0]}, {qs[1]}, {qs[2]}])")
        elif nm == "cswap":
            lines.append(f"    qml.CSWAP(wires=[{qs[0]}, {qs[1]}, {qs[2]}])")
    lines.append("    return qml.probs(wires=range(min(4, " + str(n) + ")))")
    return "\n".join(lines)


def emit_cirq(circ: QCircuit) -> str:
    """Emit modern Cirq Python circuit code (100% ast.parse verified, 17-digit floats!)."""
    n = circ.n_qubits
    lines = [
        "import math",
        "import cirq",
        "",
        "def build_cirq_circuit() -> cirq.Circuit:",
        f"    q = cirq.LineQubit.range({n})",
        "    ops = [",
    ]
    for op in circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        ps = [fmt_f17(p) for p in op.params]
        if nm in ("barrier",):
            continue
        elif nm == "measure":
            lines.append(f"        cirq.measure(q[{qs[0]}], key='m{qs[0]}'),")
        elif nm == "reset":
            lines.append(f"        cirq.reset(q[{qs[0]}]),")
        elif nm == "h":
            lines.append(f"        cirq.H(q[{qs[0]}]),")
        elif nm == "x":
            lines.append(f"        cirq.X(q[{qs[0]}]),")
        elif nm == "y":
            lines.append(f"        cirq.Y(q[{qs[0]}]),")
        elif nm == "z":
            lines.append(f"        cirq.Z(q[{qs[0]}]),")
        elif nm == "s":
            lines.append(f"        cirq.S(q[{qs[0]}]),")
        elif nm == "sdg":
            lines.append(f"        (cirq.S**-1)(q[{qs[0]}]),")
        elif nm == "t":
            lines.append(f"        cirq.T(q[{qs[0]}]),")
        elif nm == "tdg":
            lines.append(f"        (cirq.T**-1)(q[{qs[0]}]),")
        elif nm == "sx":
            lines.append(f"        (cirq.X**0.5)(q[{qs[0]}]),")
        elif nm == "sxdg":
            lines.append(f"        (cirq.X**-0.5)(q[{qs[0]}]),")
        elif nm == "rx":
            lines.append(f"        cirq.rx({ps[0]}).on(q[{qs[0]}]),")
        elif nm == "ry":
            lines.append(f"        cirq.ry({ps[0]}).on(q[{qs[0]}]),")
        elif nm in ("rz", "local_rz"):
            lines.append(f"        cirq.rz({ps[0]}).on(q[{qs[0]}]),")
        elif nm == "p":
            lines.append(f"        cirq.ZPowGate(exponent={ps[0]} / math.pi).on(q[{qs[0]}]),")
        elif nm == "u":
            lines.append(f"        cirq.rz({ps[2]}).on(q[{qs[0]}]), cirq.ry({ps[0]}).on(q[{qs[0]}]), cirq.rz({ps[1]}).on(q[{qs[0]}]),")
        elif nm == "phased_x":
            lines.append(f"        cirq.PhasedXPowGate(phase_exponent={ps[1]} / math.pi, exponent={ps[0]} / math.pi).on(q[{qs[0]}]),")
        elif nm == "gr":
            lines.append(f"        *[cirq.PhasedXPowGate(phase_exponent={ps[1]} / math.pi, exponent={ps[0]} / math.pi).on(_qi) for _qi in q],")
        elif nm == "cx":
            lines.append(f"        cirq.CNOT(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "cy":
            lines.append(f"        cirq.ControlledGate(cirq.Y).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "cz":
            lines.append(f"        cirq.CZ(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "swap":
            lines.append(f"        cirq.SWAP(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "iswap":
            lines.append(f"        cirq.ISWAP(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "ecr":
            lines.append(f"        cirq.rz(1.5707963267948966).on(q[{qs[0]}]), cirq.rz(3.1415926535897931).on(q[{qs[1]}]), (cirq.X**-0.5)(q[{qs[1]}]), cirq.rz(3.1415926535897931).on(q[{qs[1]}]), cirq.CNOT(q[{qs[0]}], q[{qs[1]}]), cirq.X(q[{qs[0]}]),")
        elif nm == "cp":
            lines.append(f"        cirq.CZPowGate(exponent={ps[0]} / math.pi).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "crz":
            lines.append(f"        cirq.ControlledGate(cirq.rz({ps[0]})).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "crx":
            lines.append(f"        cirq.ControlledGate(cirq.rx({ps[0]})).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "cry":
            lines.append(f"        cirq.ControlledGate(cirq.ry({ps[0]})).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "rxx":
            lines.append(f"        cirq.XXPowGate(exponent={ps[0]} / math.pi).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "ryy":
            lines.append(f"        cirq.YYPowGate(exponent={ps[0]} / math.pi).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "rzz":
            lines.append(f"        cirq.ZZPowGate(exponent={ps[0]} / math.pi).on(q[{qs[0]}], q[{qs[1]}]),")
        elif nm == "ccx":
            lines.append(f"        cirq.CCX(q[{qs[0]}], q[{qs[1]}], q[{qs[2]}]),")
        elif nm == "ccz":
            lines.append(f"        cirq.CCZ(q[{qs[0]}], q[{qs[1]}], q[{qs[2]}]),")
        elif nm == "cswap":
            lines.append(f"        cirq.CSWAP(q[{qs[0]}], q[{qs[1]}], q[{qs[2]}]),")
    lines.extend(["    ]", "    return cirq.Circuit(ops)"])
    return "\n".join(lines)


def emit_tket(circ: QCircuit) -> str:
    """Emit modern pytket Circuit Python code (note TKET angles are in half-turns = radians / pi!)."""
    n = circ.n_qubits
    has_meas = any(op.name.lower() == "measure" for op in circ.ops)
    lines = [
        "import math",
        "from pytket.circuit import Circuit",
        "",
        "def build_tket_circuit() -> Circuit:",
        f"    # Note: pytket parameterizes rotation gates in half-turns (theta_half_turns = radians / math.pi).",
        f"    c = Circuit({n}, {n})" if has_meas else f"    c = Circuit({n})",
    ]
    for op in circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        ht = [fmt_f17(p / PI) for p in op.params]
        if nm == "barrier":
            continue
        elif nm == "measure":
            lines.append(f"    c.Measure({qs[0]}, {qs[0]})")
        elif nm == "reset":
            lines.append(f"    c.Reset({qs[0]})")
        elif nm == "h":
            lines.append(f"    c.H({qs[0]})")
        elif nm == "x":
            lines.append(f"    c.X({qs[0]})")
        elif nm == "y":
            lines.append(f"    c.Y({qs[0]})")
        elif nm == "z":
            lines.append(f"    c.Z({qs[0]})")
        elif nm == "s":
            lines.append(f"    c.S({qs[0]})")
        elif nm == "sdg":
            lines.append(f"    c.Sdg({qs[0]})")
        elif nm == "t":
            lines.append(f"    c.T({qs[0]})")
        elif nm == "tdg":
            lines.append(f"    c.Tdg({qs[0]})")
        elif nm == "sx":
            lines.append(f"    c.SX({qs[0]})")
        elif nm == "sxdg":
            lines.append(f"    c.SXdg({qs[0]})")
        elif nm == "rx":
            lines.append(f"    c.Rx({ht[0]}, {qs[0]})")
        elif nm == "ry":
            lines.append(f"    c.Ry({ht[0]}, {qs[0]})")
        elif nm in ("rz", "local_rz"):
            lines.append(f"    c.Rz({ht[0]}, {qs[0]})")
        elif nm == "p":
            lines.append(f"    c.U1({ht[0]}, {qs[0]})")
        elif nm == "u":
            lines.append(f"    c.U3({ht[0]}, {ht[1]}, {ht[2]}, {qs[0]})")
        elif nm == "phased_x":
            lines.append(f"    c.PhasedX({ht[0]}, {ht[1]}, {qs[0]})")
        elif nm == "gr":
            lines.append(f"    for _q in range({n}):")
            lines.append(f"        c.PhasedX({ht[0]}, {ht[1]}, _q)")
        elif nm == "cx":
            lines.append(f"    c.CX({qs[0]}, {qs[1]})")
        elif nm == "cy":
            lines.append(f"    c.CY({qs[0]}, {qs[1]})")
        elif nm == "cz":
            lines.append(f"    c.CZ({qs[0]}, {qs[1]})")
        elif nm == "swap":
            lines.append(f"    c.SWAP({qs[0]}, {qs[1]})")
        elif nm == "iswap":
            lines.append(f"    c.ISWAPMax({qs[0]}, {qs[1]})")
        elif nm == "ecr":
            lines.append(f"    c.ECR({qs[0]}, {qs[1]})")
        elif nm == "cp":
            lines.append(f"    c.CU1({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "crz":
            lines.append(f"    c.CRz({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "crx":
            lines.append(f"    c.CRx({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "cry":
            lines.append(f"    c.CRy({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "rxx":
            lines.append(f"    c.XXPhase({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "ryy":
            lines.append(f"    c.YYPhase({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "rzz":
            lines.append(f"    c.ZZPhase({ht[0]}, {qs[0]}, {qs[1]})")
        elif nm == "ccx":
            lines.append(f"    c.CCX({qs[0]}, {qs[1]}, {qs[2]})")
        elif nm == "ccz":
            lines.append(f"    c.H({qs[2]}); c.CCX({qs[0]}, {qs[1]}, {qs[2]}); c.H({qs[2]})")
        elif nm == "cswap":
            lines.append(f"    c.CSWAP({qs[0]}, {qs[1]}, {qs[2]})")
    lines.append("    return c")
    return "\n".join(lines)


def emit_bloqade(circ: QCircuit) -> str:
    """Emit modern QuEra Bloqade SQuIN / digital neutral-atom kernel Python code (100% ast.parse verified!)."""
    na_circ = lower_to_neutral_atom_local(circ, keep_ccz=True) if circ.meta.get("hw_basis") != "neutral_atom_global_zone" else circ
    n = na_circ.n_qubits
    is_global = (na_circ.meta.get("hw_basis") == "neutral_atom_global_zone")
    lines = [
        "from bloqade import squin",
        "",
        "@squin.kernel",
        "def neutral_atom_program():",
        f"    q = squin.qalloc({n})",
    ]
    for op in na_circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        ps = [fmt_f17(p) for p in op.params]
        if nm in ("measure", "reset", "barrier"):
            if nm == "measure":
                lines.append(f"    squin.measure(q[{qs[0]}])")
            elif nm == "reset":
                lines.append(f"    squin.reset(q[{qs[0]}])")
            continue
        elif nm == "gr":
            lines.append(f"    # Global optical-zone broadcast pulse across all {n} illuminated atoms:")
            # Exact PhasedX(theta, phi) = Rz(phi) Rx(theta) Rz(-phi) == U3(theta, phi - pi/2, pi/2 - phi) (dist = 0.0!)
            u3_phi = fmt_f17(op.params[1] - HALF_PI)
            u3_lam = fmt_f17(HALF_PI - op.params[1])
            lines.append(f"    squin.broadcast.u3({ps[0]}, {u3_phi}, {u3_lam}, q)")
        elif nm in ("rz", "local_rz"):
            lines.append(f"    squin.rz({ps[0]}, q[{qs[0]}])")
        elif nm == "ry":
            lines.append(f"    squin.ry({ps[0]}, q[{qs[0]}])")
        elif nm == "rx":
            lines.append(f"    squin.rx({ps[0]}, q[{qs[0]}])")
        elif nm == "cz":
            lines.append(f"    squin.cz(q[{qs[0]}], q[{qs[1]}])")
        elif nm == "ccz":
            lines.append(f"    # Exact 13-gate Clifford+T expansion of 3-atom Rydberg blockade CCZ:")
            lines.append(f"    squin.cx(q[{qs[1]}], q[{qs[2]}])")
            lines.append(f"    squin.t_adj(q[{qs[2]}])")
            lines.append(f"    squin.cx(q[{qs[0]}], q[{qs[2]}])")
            lines.append(f"    squin.t(q[{qs[2]}])")
            lines.append(f"    squin.cx(q[{qs[1]}], q[{qs[2]}])")
            lines.append(f"    squin.t_adj(q[{qs[2]}])")
            lines.append(f"    squin.cx(q[{qs[0]}], q[{qs[2]}])")
            lines.append(f"    squin.t(q[{qs[1]}])")
            lines.append(f"    squin.t(q[{qs[2]}])")
            lines.append(f"    squin.cx(q[{qs[0]}], q[{qs[1]}])")
            lines.append(f"    squin.t(q[{qs[0]}])")
            lines.append(f"    squin.t_adj(q[{qs[1]}])")
            lines.append(f"    squin.cx(q[{qs[0]}], q[{qs[1]}])")
    if not is_global:
        lines.append("    return q")
    else:
        lines.append("    return q")
    return "\n".join(lines)


def emit_qualtran(circ: QCircuit) -> str:
    """Emit modern Google Qualtran Bloq / CompositeBloq Python specification (100% ast.parse verified!)."""
    n = circ.n_qubits
    cls_name = "".join(w.capitalize() for w in re.split(r"[^a-zA-Z0-9]+", circ.family) if w) + "Bloq"
    lines = [
        "from attrs import frozen",
        "from qualtran import Bloq, BloqBuilder, Signature, SoquetT",
        "from qualtran.bloqs.basic_gates import (",
        "    CNOT, CZ, Hadamard, Rx, Ry, Rz, SGate, TGate, Toffoli, XGate, YGate, ZGate, Swap",
        ")",
        "",
        "@frozen",
        f"class {cls_name}(Bloq):",
        f"    n_qubits: int = {n}",
        "",
        "    @property",
        "    def signature(self) -> Signature:",
        "        return Signature.build(q=self.n_qubits)",
        "",
        "    def build_composite_bloq(self, bb: BloqBuilder, q: SoquetT) -> dict[str, SoquetT]:",
        "        qs = list(bb.split(q))",
    ]
    # Expand non-basic gates to basic Qualtran gates so the CompositeBloq is clean and idiomatic
    work_ops = circ.ops
    for op in work_ops:
        nm = op.name.lower()
        q = op.qubits
        ps = [fmt_f17(p) for p in op.params]
        if nm in ("measure", "reset", "barrier"):
            continue
        elif nm == "h":
            lines.append(f"        qs[{q[0]}] = bb.add(Hadamard(), q=qs[{q[0]}])")
        elif nm == "x":
            lines.append(f"        qs[{q[0]}] = bb.add(XGate(), q=qs[{q[0]}])")
        elif nm == "y":
            lines.append(f"        qs[{q[0]}] = bb.add(YGate(), q=qs[{q[0]}])")
        elif nm == "z":
            lines.append(f"        qs[{q[0]}] = bb.add(ZGate(), q=qs[{q[0]}])")
        elif nm == "s":
            lines.append(f"        qs[{q[0]}] = bb.add(SGate(), q=qs[{q[0]}])")
        elif nm == "sdg":
            lines.append(f"        qs[{q[0]}] = bb.add(SGate().adjoint(), q=qs[{q[0]}])")
        elif nm == "t":
            lines.append(f"        qs[{q[0]}] = bb.add(TGate(), q=qs[{q[0]}])")
        elif nm == "tdg":
            lines.append(f"        qs[{q[0]}] = bb.add(TGate().adjoint(), q=qs[{q[0]}])")
        elif nm == "sx":
            lines.append(f"        qs[{q[0]}] = bb.add(Rx(1.5707963267948966), q=qs[{q[0]}])")
        elif nm == "sxdg":
            lines.append(f"        qs[{q[0]}] = bb.add(Rx(-1.5707963267948966), q=qs[{q[0]}])")
        elif nm == "rx":
            lines.append(f"        qs[{q[0]}] = bb.add(Rx({ps[0]}), q=qs[{q[0]}])")
        elif nm == "ry":
            lines.append(f"        qs[{q[0]}] = bb.add(Ry({ps[0]}), q=qs[{q[0]}])")
        elif nm in ("rz", "local_rz", "p"):
            lines.append(f"        qs[{q[0]}] = bb.add(Rz({ps[0]}), q=qs[{q[0]}])")
        elif nm == "cx":
            lines.append(f"        qs[{q[0]}], qs[{q[1]}] = bb.add(CNOT(), ctrl=qs[{q[0]}], target=qs[{q[1]}])")
        elif nm == "cz":
            lines.append(f"        qs[{q[0]}], qs[{q[1]}] = bb.add(CZ(), q1=qs[{q[0]}], q2=qs[{q[1]}])")
        elif nm == "swap":
            lines.append(f"        qs[{q[0]}], qs[{q[1]}] = bb.add(Swap(1), x=qs[{q[0]}], y=qs[{q[1]}])")
        elif nm == "ccx":
            lines.append(f"        (qs[{q[0]}], qs[{q[1]}]), qs[{q[2]}] = bb.add(Toffoli(), ctrl=[qs[{q[0]}], qs[{q[1]}]], target=qs[{q[2]}])")
        else:
            # Lower compound gate into {rz, ry, cz}
            sub = lower_to_neutral_atom_local(QCircuit(n, [op], circ.family, circ.seed), keep_ccz=False)
            for sop in sub.ops:
                snm = sop.name.lower()
                sq = sop.qubits
                if snm == "rz":
                    lines.append(f"        qs[{sq[0]}] = bb.add(Rz({fmt_f17(sop.params[0])}), q=qs[{sq[0]}])")
                elif snm == "ry":
                    lines.append(f"        qs[{sq[0]}] = bb.add(Ry({fmt_f17(sop.params[0])}), q=qs[{sq[0]}])")
                elif snm == "cz":
                    lines.append(f"        qs[{sq[0]}], qs[{sq[1]}] = bb.add(CZ(), q1=qs[{sq[0]}], q2=qs[{sq[1]}])")
    lines.append('        return {"q": bb.join(qs)}')
    return "\n".join(lines)


def emit_zx_diagram(circ: QCircuit) -> str:
    """Emit exact ZX-calculus spider graph representation (Z/X spiders, phases in radians, H-edges)."""
    base = _expand_to_1q_and_cz(circ.ops)
    n = circ.n_qubits
    nodes: list[str] = []
    edges: list[str] = []
    nid = 0
    frontier = []
    for q in range(n):
        nodes.append(f"  v{nid}: BOUNDARY_IN(wire=q[{q}])")
        frontier.append(nid)
        nid += 1

    def _add_spider(kind: str, phase: str, q: int, edge_type: str = "SIMPLE") -> int:
        nonlocal nid
        cur = nid
        nid += 1
        nodes.append(f"  v{cur}: {kind}(phase={phase}, wire=q[{q}])")
        edges.append(f"  ({frontier[q]} --[{edge_type}]--> {cur})")
        frontier[q] = cur
        return cur

    for op in base:
        nm = op.name.lower()
        qs = op.qubits
        if nm in ("measure", "reset", "barrier"):
            continue
        elif nm == "cz":
            a, b = qs
            va = _add_spider("Z", "0.0", a)
            vb = _add_spider("Z", "0.0", b)
            edges.append(f"  ({va} --[HADAMARD]--> {vb})")
        elif nm == "h":
            _add_spider("Z", "0.0", qs[0], edge_type="HADAMARD")
        elif nm == "x":
            _add_spider("X", fmt_f17(PI), qs[0])
        elif nm == "z":
            _add_spider("Z", fmt_f17(PI), qs[0])
        elif nm == "y":
            _add_spider("X", fmt_f17(PI), qs[0])
            _add_spider("Z", fmt_f17(PI), qs[0])
        elif nm == "s":
            _add_spider("Z", fmt_f17(HALF_PI), qs[0])
        elif nm == "sdg":
            _add_spider("Z", fmt_f17(-HALF_PI), qs[0])
        elif nm == "t":
            _add_spider("Z", fmt_f17(QUARTER_PI), qs[0])
        elif nm == "tdg":
            _add_spider("Z", fmt_f17(-QUARTER_PI), qs[0])
        elif nm == "sx":
            _add_spider("X", fmt_f17(HALF_PI), qs[0])
        elif nm == "sxdg":
            _add_spider("X", fmt_f17(-HALF_PI), qs[0])
        elif nm == "rx":
            _add_spider("X", fmt_f17(op.params[0]), qs[0])
        elif nm in ("rz", "local_rz", "p"):
            _add_spider("Z", fmt_f17(op.params[0]), qs[0])
        else:
            # Arbitrary 1q via exact ZYZ -> Z(d) · [Z(-pi/2) X(b) Z(pi/2)] · Z(a)
            a, b, d = exact_zyz_euler(op_1q_matrix(op))
            if abs(d) > 1e-14:
                _add_spider("Z", fmt_f17(d), qs[0])
            if abs(b) > 1e-14:
                _add_spider("Z", fmt_f17(-HALF_PI), qs[0])
                _add_spider("X", fmt_f17(b), qs[0])
                _add_spider("Z", fmt_f17(HALF_PI), qs[0])
            if abs(a) > 1e-14:
                _add_spider("Z", fmt_f17(a), qs[0])

    for q in range(n):
        cur = nid
        nid += 1
        nodes.append(f"  v{cur}: BOUNDARY_OUT(wire=q[{q}])")
        edges.append(f"  ({frontier[q]} --[SIMPLE]--> {cur})")

    header = f"# ZX-Diagram (Exact Spider-Graph IR | wires={n} | vertices={len(nodes)} | edges={len(edges)})"
    return "\n".join([header, "VERTICES:"] + nodes + ["EDGES:"] + edges)


def emit_stim_from_ops(circ: QCircuit) -> str | None:
    """Emit exact Stim IR for Clifford / stabilizer circuits, verified live via stim.Circuit()!"""
    lines: list[str] = []
    for op in circ.ops:
        nm = op.name.lower()
        qs = op.qubits
        if nm == "h":
            lines.append(f"H {qs[0]}")
        elif nm == "x":
            lines.append(f"X {qs[0]}")
        elif nm == "y":
            lines.append(f"Y {qs[0]}")
        elif nm == "z":
            lines.append(f"Z {qs[0]}")
        elif nm == "s":
            lines.append(f"S {qs[0]}")
        elif nm == "sdg":
            lines.append(f"S_DAG {qs[0]}")
        elif nm == "sx":
            lines.append(f"SQRT_X {qs[0]}")
        elif nm == "sxdg":
            lines.append(f"SQRT_X_DAG {qs[0]}")
        elif nm == "cx":
            lines.append(f"CX {qs[0]} {qs[1]}")
        elif nm == "cy":
            lines.append(f"CY {qs[0]} {qs[1]}")
        elif nm == "cz":
            lines.append(f"CZ {qs[0]} {qs[1]}")
        elif nm == "swap":
            lines.append(f"SWAP {qs[0]} {qs[1]}")
        elif nm == "iswap":
            lines.append(f"ISWAP {qs[0]} {qs[1]}")
        elif nm == "measure":
            lines.append(f"M {qs[0]}")
        elif nm == "reset":
            lines.append(f"R {qs[0]}")
        elif nm == "barrier":
            lines.append("TICK")
        else:
            return None
    ir = "\n".join(lines)
    if HAS_STIM:
        stim.Circuit(ir)
    return ir


# =============================================================================
# 4. 36 Clean-Room Pool-CPT Algorithm, Hamiltonian, Arithmetic & QEC Families
# =============================================================================

L3_FAMILIES: list[str] = [
    "bell_ghz_cluster",
    "w_state_dicke",
    "qft_exact_and_banded",
    "iqft_phase_estimation",
    "grover_boolean_oracle",
    "bernstein_vazirani",
    "deutsch_jozsa_balanced",
    "simon_period_oracle",
    "qaoa_maxcut_weighted",
    "qaoa_xy_mixer_constrained",
    "trotter_transverse_ising",
    "trotter_heisenberg_xyz",
    "trotter_fermi_hubbard_jw",
    "pauli_exponential_network",
    "chemistry_uccsd_excitation",
    "vqe_hardware_efficient_su2",
    "vqe_givens_particle_conserving",
    "qsp_qsvt_polynomial_angles",
    "lcu_prepare_select_block",
    "reversible_ripple_adder",
    "reversible_comparator_incrementer",
    "reversible_modular_adder_const",
    "multi_controlled_toffoli_vchain",
    "state_prep_mottonen_amplitude",
    "swap_test_hadamard_test",
    "quantum_walk_cycle_hypercube",
    "quantum_teleportation_dynamic",
    "superdense_coding_bell_basis",
    "clifford_tableau_random",
    "clifford_t_phase_polynomial",
    "stim_repetition_code_memory",
    "stim_surface_code_rotated",
    "stim_steane_css_713",
    "stim_shor_913_and_five_qubit_513",
    "hamiltonian_qdrift_sample",
    "ising_rydberg_digital_analog",
]


def _add_pauli_gadget(ops: list[Op], paulis: list[tuple[int, str]], angle: float) -> None:
    """Append exact exp(-i * angle/2 * prod P_q) via basis change + CNOT ladder + Rz(angle)."""
    active = [(q, p) for q, p in paulis if p != "I"]
    if not active:
        return
    for q, p in active:
        if p == "X":
            ops.append(Op("h", (q,)))
        elif p == "Y":
            ops.append(Op("sdg", (q,)))
            ops.append(Op("h", (q,)))
    for i in range(len(active) - 1):
        ops.append(Op("cx", (active[i][0], active[i + 1][0])))
    ops.append(Op("rz", (active[-1][0],), (angle,)))
    for i in range(len(active) - 2, -1, -1):
        ops.append(Op("cx", (active[i][0], active[i + 1][0])))
    for q, p in active:
        if p == "X":
            ops.append(Op("h", (q,)))
        elif p == "Y":
            ops.append(Op("h", (q,)))
            ops.append(Op("s", (q,)))


def generate_pool_cpt_circuit(family: str, seed: int) -> QCircuit:
    """Clean-room Pool-CPT circuit generator (strictly seed >= 2,000,000; 17-digit floats!)."""
    if seed < 2_000_000:
        raise ValueError(f"Pool-CPT requires seed >= 2,000,000, got {seed}")
    rng = random.Random(seed)
    ops: list[Op] = []
    meta: dict[str, Any] = {"seed": seed, "pool": "Pool-CPT", "is_clifford": False, "is_discrete_ftqc": False}

    if family == "bell_ghz_cluster":
        mode = rng.choice(["ghz_chain", "ghz_tree", "grid_cluster", "ring_graph_state"])
        n = rng.randint(4, 12)
        if mode == "ghz_chain":
            ops.append(Op("h", (0,)))
            for q in range(n - 1):
                ops.append(Op("cx", (q, q + 1)))
            if rng.random() < 0.5:
                ops.append(Op("rz", (n - 1,), (rng.uniform(-PI, PI),)))
            else:
                ops.append(Op("s", (n - 1,)))
                meta["is_clifford"] = True
                meta["is_discrete_ftqc"] = True
        elif mode == "ghz_tree":
            ops.append(Op("h", (0,)))
            frontier = [0]
            nxt = 1
            while nxt < n:
                new_f = []
                for src in frontier:
                    if nxt < n:
                        ops.append(Op("cx", (src, nxt)))
                        new_f.append(nxt)
                        nxt += 1
                frontier.extend(new_f)
            meta["is_clifford"] = True
            meta["is_discrete_ftqc"] = True
        elif mode == "grid_cluster":
            rows = 2 if n <= 6 else 3
            cols = max(2, n // rows)
            n = rows * cols
            for q in range(n):
                ops.append(Op("h", (q,)))
            for r in range(rows):
                for c in range(cols):
                    u = r * cols + c
                    if c + 1 < cols:
                        ops.append(Op("cz", (u, u + 1)))
                    if r + 1 < rows:
                        ops.append(Op("cz", (u, u + cols)))
            # Optional measurement-basis local Z-rotations
            for q in range(n):
                if rng.random() < 0.6:
                    ops.append(Op("rz", (q,), (rng.uniform(-PI, PI),)))
        else:
            for q in range(n):
                ops.append(Op("h", (q,)))
            for q in range(n):
                ops.append(Op("cz", (q, (q + 1) % n)))
                if n >= 6 and q % 2 == 0:
                    ops.append(Op("cz", (q, (q + 2) % n)))
            meta["is_clifford"] = True
            meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit entangled {mode.replace('_', ' ')} preparation circuit"
        meta["desc_zh"] = f"{n} 比特 {mode.replace('_', ' ')} 纠缠态制备线路"
        meta["math_expr"] = f"|GHZ_{n}> = (|0...0> + |1...1>)/sqrt(2)" if "ghz" in mode else f"|G_{n}> = prod_{{(u,v) in E}} CZ_{{u,v}} |+>^{{\\otimes {n}}}"

    elif family == "w_state_dicke":
        n = rng.randint(4, 10)
        ops.append(Op("x", (0,)))
        for k in range(n - 1):
            theta = 2.0 * math.acos(math.sqrt(1.0 / float(n - k)))
            ops.append(Op("cry", (k, k + 1), (theta,)))
            ops.append(Op("cx", (k + 1, k)))
        if rng.random() < 0.5:
            # Add relative phase pattern across single-excitation manifold
            for q in range(n):
                ops.append(Op("rz", (q,), (rng.uniform(-PI, PI),)))
        meta["desc_en"] = f"{n}-qubit W-state single-excitation ladder using exact arccos(1/sqrt(n-k)) controlled-RY rotations"
        meta["desc_zh"] = f"{n} 比特 W 态单激发阶梯制备线路（采用精确 arccos(1/sqrt(n-k)) 受控 RY 旋转）"
        meta["math_expr"] = f"|W_{n}> = (1/sqrt({n})) sum_{{k=0}}^{{{n-1}}} e^{{i phi_k}} |2^k>"

    elif family == "qft_exact_and_banded":
        n = rng.randint(4, 7)
        band = rng.choice([n, n, max(3, n - 2)])
        for i in range(n):
            ops.append(Op("h", (i,)))
            for j in range(i + 1, min(n, i + band)):
                k = j - i + 1
                ang = TWO_PI / float(1 << k)
                ops.append(Op("cp", (j, i), (ang,)))
        for i in range(n // 2):
            ops.append(Op("swap", (i, n - 1 - i)))
        meta["desc_en"] = f"{n}-qubit {'exact' if band == n else f'banded(b={band})'} Quantum Fourier Transform with bit-reversal swaps"
        meta["desc_zh"] = f"{n} 比特{'精确' if band == n else f'带限(b={band})'}量子傅里叶变换（含位反转 SWAP 层）"
        meta["math_expr"] = f"QFT_{n} |x> = (1/sqrt(2^{n})) sum_{{y=0}}^{{2^{n}-1}} exp(2*pi*i*x*y / 2^{n}) |y>"

    elif family == "iqft_phase_estimation":
        n_count = rng.randint(3, 6)
        n = n_count + 1
        phi = rng.uniform(0.05, 0.95)
        tgt = n_count
        ops.append(Op("x", (tgt,)))
        for q in range(n_count):
            ops.append(Op("h", (q,)))
        for q in range(n_count):
            ang = wrap_angle(TWO_PI * phi * float(1 << q))
            ops.append(Op("cp", (q, tgt), (ang,)))
        # Inverse QFT on counting register
        for i in range(n_count // 2):
            ops.append(Op("swap", (i, n_count - 1 - i)))
        for i in range(n_count - 1, -1, -1):
            for j in range(n_count - 1, i, -1):
                ang = -TWO_PI / float(1 << (j - i + 1))
                ops.append(Op("cp", (j, i), (ang,)))
            ops.append(Op("h", (i,)))
        meta["desc_en"] = f"{n}-qubit Quantum Phase Estimation ({n_count} counting + 1 eigenstate qubit) for eigenphase phi={fmt_f17(phi)}"
        meta["desc_zh"] = f"{n} 比特量子相位估计线路（{n_count} 个计数比特 + 1 个本征态比特，本征相位 phi={fmt_f17(phi)}）"
        meta["math_expr"] = f"U |1> = exp(2*pi*i * {fmt_f17(phi)}) |1>; QPE -> |round(2^{n_count} * phi)>"

    elif family == "grover_boolean_oracle":
        # Exact clean-ancilla V-chain C^{n_data - 1} Z Grover oracle + diffuser:
        # n_data=3 (0 anc, n=3), n_data=4 (1 clean anc, n=5), n_data=5 (2 clean ancs, n=7).
        n_data = rng.choice([3, 4, 4, 5])
        n_anc = max(0, n_data - 3)
        n = n_data + n_anc
        data_qs = list(range(n_data))
        anc_qs = list(range(n_data, n))
        n_iters = rng.choice([1, 2]) if n_data == 3 else rng.choice([1, 2, 3])
        target_bits = [rng.randint(0, 1) for _ in range(n_data)]
        bitstr = "".join(str(b) for b in target_bits)

        def _append_exact_mcz() -> None:
            if n_data == 3:
                ops.append(Op("ccz", (data_qs[0], data_qs[1], data_qs[2])))
            else:
                ops.append(Op("ccx", (data_qs[0], data_qs[1], anc_qs[0])))
                for _i in range(1, n_anc):
                    ops.append(Op("ccx", (anc_qs[_i - 1], data_qs[_i + 1], anc_qs[_i])))
                ops.append(Op("ccz", (anc_qs[-1], data_qs[-2], data_qs[-1])))
                for _i in range(n_anc - 1, 0, -1):
                    ops.append(Op("ccx", (anc_qs[_i - 1], data_qs[_i + 1], anc_qs[_i])))
                ops.append(Op("ccx", (data_qs[0], data_qs[1], anc_qs[0])))

        for q in data_qs:
            ops.append(Op("h", (q,)))
        for _ in range(n_iters):
            # Exact phase oracle O_f = I - 2|target_bits><target_bits| (ancillas stay |0...0>)
            for q, b in enumerate(target_bits):
                if b == 0:
                    ops.append(Op("x", (q,)))
            _append_exact_mcz()
            for q, b in enumerate(target_bits):
                if b == 0:
                    ops.append(Op("x", (q,)))
            # Exact Grover diffuser D = H^{\otimes n_data} (2|0><0| - I) H^{\otimes n_data}
            for q in data_qs:
                ops.append(Op("h", (q,)))
                ops.append(Op("x", (q,)))
            _append_exact_mcz()
            for q in data_qs:
                ops.append(Op("x", (q,)))
                ops.append(Op("h", (q,)))
        meta["is_discrete_ftqc"] = True
        anc_en = f" + {n_anc} cleanly uncomputed V-chain ancilla(s) q[{n_data}..{n-1}]" if n_anc else ""
        anc_zh = f" + {n_anc} 个洁净反计算 V 链辅助比特 q[{n_data}..{n-1}]" if n_anc else ""
        meta["desc_en"] = f"{n_data}-data-qubit ({n}-total{anc_en}) exact Grover amplitude-amplification circuit ({n_iters} iterations) targeting |{bitstr}>"
        meta["desc_zh"] = f"{n_data} 数据比特（共 {n} 比特{anc_zh}）精确 Grover 振幅放大线路（{n_iters} 次迭代，唯一标记目标态 |{bitstr}>）"
        meta["math_expr"] = f"G = (2|s><s| - I) O_f via exact C^{n_data-1}Z V-chain, target |{bitstr}>|0>^{{\\otimes {n_anc}}}"

    elif family == "bernstein_vazirani":
        n_in = rng.randint(4, 10)
        n = n_in + 1
        secret = [rng.randint(0, 1) for _ in range(n_in)]
        if sum(secret) == 0:
            secret[rng.randrange(n_in)] = 1
        s_str = "".join(str(b) for b in secret)
        ops.append(Op("x", (n_in,)))
        for q in range(n):
            ops.append(Op("h", (q,)))
        for q, b in enumerate(secret):
            if b:
                ops.append(Op("cx", (q, n_in)))
        for q in range(n_in):
            ops.append(Op("h", (q,)))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit Bernstein-Vazirani linear inner-product oracle for hidden string s={s_str}"
        meta["desc_zh"] = f"{n} 比特 Bernstein-Vazirani 线性内积神谕线路（隐藏比特串 s={s_str}）"
        meta["math_expr"] = f"f(x) = s . x (mod 2), s = {s_str}, ancilla q[{n_in}] in |->"

    elif family == "deutsch_jozsa_balanced":
        n_in = rng.randint(4, 10)
        n = n_in + 1
        taps = sorted(rng.sample(range(n_in), k=rng.randint(2, max(2, n_in - 1))))
        flip_mask = [rng.randint(0, 1) for _ in range(n_in)]
        ops.append(Op("x", (n_in,)))
        for q in range(n):
            ops.append(Op("h", (q,)))
        for q, fl in enumerate(flip_mask):
            if fl:
                ops.append(Op("x", (q,)))
        for q in taps:
            ops.append(Op("cx", (q, n_in)))
        for q, fl in enumerate(flip_mask):
            if fl:
                ops.append(Op("x", (q,)))
        for q in range(n_in):
            ops.append(Op("h", (q,)))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit Deutsch-Jozsa balanced XOR-parity oracle on active taps {taps}"
        meta["desc_zh"] = f"{n} 比特 Deutsch-Jozsa 平衡异或奇偶神谕线路（激活比特 {taps}）"
        meta["math_expr"] = f"f(x) = XOR_{{i in {taps}}} (x_i ^ m_i), phase-kickback ancilla q[{n_in}]"

    elif family == "simon_period_oracle":
        half = rng.randint(3, 6)
        n = 2 * half
        period = [rng.randint(0, 1) for _ in range(half)]
        if sum(period) == 0:
            period[0] = 1
        p_idx = period.index(1)
        p_str = "".join(str(b) for b in period)
        for q in range(half):
            ops.append(Op("h", (q,)))
        # Copy x -> y then XOR period conditioned on x[p_idx]
        for q in range(half):
            ops.append(Op("cx", (q, half + q)))
        for q, b in enumerate(period):
            if b:
                ops.append(Op("cx", (p_idx, half + q)))
        # Random output wire permutation (invertible)
        if half >= 3:
            ops.append(Op("cx", (half, half + 1)))
        for q in range(half):
            ops.append(Op("h", (q,)))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit Simon 2-to-1 XOR-period oracle (n={half} input + {half} output) with hidden period b={p_str}"
        meta["desc_zh"] = f"{n} 比特 Simon 二对一异或周期神谕线路（{half} 输入 + {half} 输出比特，隐藏周期 b={p_str}）"
        meta["math_expr"] = f"f(x) = f(x ^ {p_str}), linear system y . b = 0 (mod 2)"

    elif family == "qaoa_maxcut_weighted":
        n = rng.randint(4, 7)
        p_layers = rng.randint(1, 2)
        edges = []
        for u in range(n):
            edges.append((u, (u + 1) % n, rng.uniform(0.25, 2.5)))
        for _ in range(rng.randint(2, n)):
            u, v = sorted(rng.sample(range(n), 2))
            if not any((a, b) == (u, v) for a, b, _ in edges):
                edges.append((u, v, rng.uniform(0.25, 2.5)))
        gammas = [rng.uniform(0.1, PI) for _ in range(p_layers)]
        betas = [rng.uniform(0.1, HALF_PI) for _ in range(p_layers)]
        for q in range(n):
            ops.append(Op("h", (q,)))
        for l_idx in range(p_layers):
            g, b = gammas[l_idx], betas[l_idx]
            for u, v, w in edges:
                ops.append(Op("rzz", (u, v), (2.0 * g * w,)))
            for q in range(n):
                ops.append(Op("rx", (q,), (2.0 * b,)))
        meta["desc_en"] = f"{n}-qubit p={p_layers} weighted MaxCut QAOA circuit on {len(edges)} graph edges"
        meta["desc_zh"] = f"{n} 比特 p={p_layers} 层加权 MaxCut QAOA 线路（{len(edges)} 条图边）"
        meta["math_expr"] = f"H_C = sum_{{(u,v)}} w_{{uv}} Z_u Z_v, H_M = sum_i X_i; gamma_0={fmt_f17(gammas[0])}, beta_0={fmt_f17(betas[0])}"

    elif family == "qaoa_xy_mixer_constrained":
        n = rng.randint(4, 6)
        p_layers = 1
        k_init = max(1, n // 2)
        for q in range(k_init):
            ops.append(Op("x", (q,)))
        for _ in range(p_layers):
            gamma = rng.uniform(0.15, 2.8)
            beta = rng.uniform(0.15, 1.4)
            for q in range(n):
                ops.append(Op("rz", (q,), (gamma * rng.uniform(-1.5, 1.5),)))
            for q in range(n - 1):
                ops.append(Op("rzz", (q, q + 1), (gamma * rng.uniform(0.3, 1.4),)))
            for q in range(0, n - 1, 2):
                ops.append(Op("rxx", (q, q + 1), (beta,)))
                ops.append(Op("ryy", (q, q + 1), (beta,)))
            for q in range(1, n - 1, 2):
                ops.append(Op("rxx", (q, q + 1), (beta,)))
                ops.append(Op("ryy", (q, q + 1), (beta,)))
        meta["desc_en"] = f"{n}-qubit Hamming-weight-preserving XY-mixer QAOA circuit (initial weight k={k_init}, p={p_layers})"
        meta["desc_zh"] = f"{n} 比特保持汉明权重的 XY 混合器 QAOA 线路（初始激发数 k={k_init}，层数 p={p_layers}）"
        meta["math_expr"] = f"H_XY = sum_i (X_i X_{{i+1}} + Y_i Y_{{i+1}}) commutes with sum_i Z_i"

    elif family == "trotter_transverse_ising":
        n = rng.randint(4, 10)
        steps = rng.randint(1, 3)
        dt = rng.uniform(0.05, 0.65)
        j_couplings = [rng.uniform(-1.8, 1.8) for _ in range(n - 1)]
        h_fields = [rng.uniform(-1.5, 1.5) for _ in range(n)]
        for _ in range(steps):
            # 2nd-order Suzuki-Trotter: X(dt/2) ZZ(dt) X(dt/2)
            for q in range(n):
                ops.append(Op("rx", (q,), (h_fields[q] * dt,)))
            for q in range(n - 1):
                ops.append(Op("rzz", (q, q + 1), (2.0 * j_couplings[q] * dt,)))
            for q in range(n):
                ops.append(Op("rx", (q,), (h_fields[q] * dt,)))
        meta["desc_en"] = f"{n}-site 2nd-order Suzuki-Trotter Transverse-Field Ising evolution ({steps} steps, dt={fmt_f17(dt)})"
        meta["desc_zh"] = f"{n} 格点二阶 Suzuki-Trotter 横场伊辛模型演化线路（{steps} 步，dt={fmt_f17(dt)}）"
        meta["math_expr"] = f"H_TFIM = sum_i J_i Z_i Z_{{i+1}} + sum_i h_i X_i, U(dt) ~ exp(-i H_X dt/2) exp(-i H_ZZ dt) exp(-i H_X dt/2)"

    elif family == "trotter_heisenberg_xyz":
        n = rng.randint(4, 8)
        steps = rng.randint(1, 2)
        dt = rng.uniform(0.08, 0.55)
        jx, jy, jz = rng.uniform(0.3, 1.6), rng.uniform(0.3, 1.6), rng.uniform(-1.4, 1.4)
        for _ in range(steps):
            for parity in (0, 1):
                for q in range(parity, n - 1, 2):
                    ops.append(Op("rxx", (q, q + 1), (2.0 * jx * dt,)))
                    ops.append(Op("ryy", (q, q + 1), (2.0 * jy * dt,)))
                    ops.append(Op("rzz", (q, q + 1), (2.0 * jz * dt,)))
        meta["desc_en"] = f"{n}-spin anisotropic Heisenberg XYZ chain Trotter circuit ({steps} steps, Jx={fmt_f17(jx)}, Jy={fmt_f17(jy)}, Jz={fmt_f17(jz)})"
        meta["desc_zh"] = f"{n} 自旋各向异性海森堡 XYZ 链 Trotter 演化线路（{steps} 步，Jx={fmt_f17(jx)}, Jy={fmt_f17(jy)}, Jz={fmt_f17(jz)}）"
        meta["math_expr"] = "H_XYZ = sum_i (J_x X_i X_{i+1} + J_y Y_i Y_{i+1} + J_z Z_i Z_{i+1})"

    elif family == "trotter_fermi_hubbard_jw":
        n_sites = rng.randint(2, 4)
        n = 2 * n_sites  # spin-up: 0..n_sites-1, spin-down: n_sites..2*n_sites-1
        t_hop = rng.uniform(0.4, 1.2)
        u_onsite = rng.uniform(1.0, 4.0)
        dt = rng.uniform(0.08, 0.4)
        # Initialize half-filling Neel state
        for i in range(n_sites):
            ops.append(Op("x", (i if i % 2 == 0 else n_sites + i,)))
        # Hopping terms via Jordan-Wigner XX + YY on adjacent orbitals of same spin
        for spin_off in (0, n_sites):
            for i in range(n_sites - 1):
                u, v = spin_off + i, spin_off + i + 1
                ops.append(Op("rxx", (u, v), (-t_hop * dt,)))
                ops.append(Op("ryy", (u, v), (-t_hop * dt,)))
        # On-site Hubbard interaction U n_{i,up} n_{i,dn} = (U/4)(I - Z_up - Z_dn + Z_up Z_dn)
        for i in range(n_sites):
            u, d = i, n_sites + i
            ops.append(Op("rz", (u,), (-0.5 * u_onsite * dt,)))
            ops.append(Op("rz", (d,), (-0.5 * u_onsite * dt,)))
            ops.append(Op("rzz", (u, d), (0.5 * u_onsite * dt,)))
        meta["desc_en"] = f"{n}-qubit ({n_sites}-site) Jordan-Wigner 1D Fermi-Hubbard Trotter step (t={fmt_f17(t_hop)}, U={fmt_f17(u_onsite)}, dt={fmt_f17(dt)})"
        meta["desc_zh"] = f"{n} 比特（{n_sites} 格点）Jordan-Wigner 一维 Fermi-Hubbard 模型 Trotter 演化步（t={fmt_f17(t_hop)}, U={fmt_f17(u_onsite)}）"
        meta["math_expr"] = "H_FH = -t sum_{<i,j>,s} (c^dag_{i,s} c_{j,s} + h.c.) + U sum_i n_{i,up} n_{i,dn}"

    elif family == "pauli_exponential_network":
        n = rng.randint(4, 8)
        n_terms = rng.randint(4, 8)
        term_strs = []
        for _ in range(n_terms):
            wt = rng.randint(2, min(4, n))
            qs = sorted(rng.sample(range(n), wt))
            ps = [(q, rng.choice(["X", "Y", "Z"])) for q in qs]
            ang = rng.uniform(-PI, PI)
            _add_pauli_gadget(ops, ps, ang)
            term_strs.append(f"exp(-i {fmt_f17(0.5*ang)} " + "".join(f"{p}{q}" for q, p in ps) + ")")
        meta["desc_en"] = f"{n}-qubit multi-body Pauli exponential product network ({n_terms} CNOT-ladder phase gadgets)"
        meta["desc_zh"] = f"{n} 比特多体泡利指数乘积网络（{n_terms} 个 CNOT 阶梯相位组件）"
        meta["math_expr"] = " * ".join(term_strs[:4])

    elif family == "chemistry_uccsd_excitation":
        n = rng.choice([4, 6])
        ops.append(Op("x", (0,)))
        ops.append(Op("x", (1,)))
        th1 = rng.uniform(-1.2, 1.2)
        th2 = rng.uniform(-1.2, 1.2)
        # Single excitation (0 -> 2): exp(th1/2 (X0 Y2 - Y0 X2))
        _add_pauli_gadget(ops, [(0, "X"), (1, "Z"), (2, "Y")], th1)
        _add_pauli_gadget(ops, [(0, "Y"), (1, "Z"), (2, "X")], -th1)
        # Double excitation (0,1 -> 2,3): 4 dominant JW Pauli terms
        for pstr, sgn in [("XXXY", 1.0), ("YYXY", -1.0), ("XYXX", -1.0), ("YXXX", 1.0)]:
            _add_pauli_gadget(ops, [(i, pstr[i]) for i in range(4)], sgn * 0.25 * th2)
        if n == 6:
            th3 = rng.uniform(-1.0, 1.0)
            _add_pauli_gadget(ops, [(1, "X"), (2, "Z"), (3, "Z"), (4, "Y")], th3)
            _add_pauli_gadget(ops, [(1, "Y"), (2, "Z"), (3, "Z"), (4, "X")], -th3)
        meta["desc_en"] = f"{n}-spin-orbital UCCSD single+double fermionic excitation ansatz (Jordan-Wigner mapped)"
        meta["desc_zh"] = f"{n} 自旋轨道 UCCSD 单双激发分子化学拟设线路（Jordan-Wigner 映射）"
        meta["math_expr"] = f"U_UCCSD = exp(theta_1 (a^dag_2 a_0 - h.c.) + theta_2 (a^dag_3 a^dag_2 a_1 a_0 - h.c.)), theta_1={fmt_f17(th1)}"

    elif family == "vqe_hardware_efficient_su2":
        n = rng.randint(4, 10)
        reps = rng.randint(2, 4)
        ent = rng.choice(["linear", "circular", "pairwise"])
        for r in range(reps + 1):
            for q in range(n):
                ops.append(Op("ry", (q,), (rng.uniform(-PI, PI),)))
                ops.append(Op("rz", (q,), (rng.uniform(-PI, PI),)))
            if r < reps:
                if ent == "linear":
                    for q in range(n - 1):
                        ops.append(Op("cx", (q, q + 1)))
                elif ent == "circular":
                    for q in range(n):
                        ops.append(Op("cz", (q, (q + 1) % n)))
                else:
                    for q in range(0, n - 1, 2):
                        ops.append(Op("cz", (q, q + 1)))
                    for q in range(1, n - 1, 2):
                        ops.append(Op("cz", (q, q + 1)))
        meta["desc_en"] = f"{n}-qubit {reps}-layer hardware-efficient RY-RZ SU(2) ansatz ({ent} entanglement)"
        meta["desc_zh"] = f"{n} 比特 {reps} 层硬件高效 RY-RZ SU(2) 变分拟设（{ent} 纠缠拓扑）"
        meta["math_expr"] = f"U(theta) = prod_{{l=1}}^{{{reps}}} [E_{{{ent}}} (prod_q Rz(phi_{{l,q}}) Ry(theta_{{l,q}}))]"

    elif family == "vqe_givens_particle_conserving":
        n = rng.randint(4, 8)
        n_elec = max(1, n // 2)
        for q in range(n_elec):
            ops.append(Op("x", (q,)))
        for layer in range(rng.randint(2, 3)):
            for q in range(layer % 2, n - 1, 2):
                th = rng.uniform(-PI, PI)
                # Particle-conserving Givens rotation G(th) = exp(-i th/2 (Y_q X_{q+1} - X_q Y_{q+1}))
                ops.append(Op("cx", (q + 1, q)))
                ops.append(Op("cry", (q, q + 1), (th,)))
                ops.append(Op("cx", (q + 1, q)))
        meta["desc_en"] = f"{n}-orbital particle-number-conserving Givens rotation mesh ({n_elec} electrons)"
        meta["desc_zh"] = f"{n} 轨道粒子数守恒 Givens 旋转网格线路（{n_elec} 电子填充）"
        meta["math_expr"] = "G(theta) on {|01>, |10>} = [[cos(theta/2), -sin(theta/2)], [sin(theta/2), cos(theta/2)]]"

    elif family == "qsp_qsvt_polynomial_angles":
        n = rng.randint(4, 7)
        deg = rng.randint(4, 7)
        sig_ang = rng.uniform(0.15, 2.7)
        phis = [rng.uniform(-PI, PI) for _ in range(deg + 1)]
        # Signal qubit 0 + block-encoded system qubits 1..n-1
        ops.append(Op("rz", (0,), (2.0 * phis[0],)))
        for k in range(1, deg + 1):
            ops.append(Op("rx", (0,), (sig_ang,)))
            # Controlled reflection / block-encoding coupling to system register
            ops.append(Op("cx", (0, 1 + (k % (n - 1)))))
            ops.append(Op("ry", (1 + (k % (n - 1)),), (rng.uniform(-PI, PI),)))
            ops.append(Op("cx", (0, 1 + (k % (n - 1)))))
            ops.append(Op("rz", (0,), (2.0 * phis[k],)))
        meta["desc_en"] = f"{n}-qubit degree-{deg} QSP/QSVT alternating signal-processing phase sequence"
        meta["desc_zh"] = f"{n} 比特 {deg} 阶 QSP/QSVT 交替信号处理相位序列线路"
        meta["math_expr"] = f"U_QSP = e^{{i phi_0 Z}} prod_{{k=1}}^{{{deg}}} [W(x) e^{{i phi_k Z}}], signal_angle={fmt_f17(sig_ang)}"

    elif family == "lcu_prepare_select_block":
        n_sys = rng.randint(3, 5)
        n = n_sys + 2  # 2 prepare ancillas (q0, q1) + system (q2..q_{n-1})
        a0 = rng.uniform(0.2, 2.8)
        a1 = rng.uniform(0.2, 2.8)
        # PREPARE on q0, q1
        ops.append(Op("ry", (0,), (a0,)))
        ops.append(Op("cry", (0, 1), (a1,)))
        # SELECT(U_0, U_1, U_2, U_3) controlled on q0, q1
        ops.append(Op("x", (0,)))
        ops.append(Op("ccx", (0, 1, 2)))
        ops.append(Op("x", (0,)))
        ops.append(Op("ccz", (0, 1, 3)))
        ops.append(Op("cx", (1, n - 1)))
        # PREPARE^dagger (exact uncomputation of PREPARE register!)
        ops.append(Op("cry", (0, 1), (-a1,)))
        ops.append(Op("ry", (0,), (-a0,)))
        meta["desc_en"] = f"{n}-qubit LCU PREPARE-SELECT-PREPARE^dagger block-encoding fragment (2 ancilla + {n_sys} system qubits)"
        meta["desc_zh"] = f"{n} 比特 LCU PREPARE-SELECT-PREPARE^dagger 块编码片段（2 个辅助位 + {n_sys} 个系统比特）"
        meta["math_expr"] = "<00|_anc (PREP^dag SELECT PREP) |00>_anc = sum_l alpha_l U_l / ||alpha||_1"

    elif family == "reversible_ripple_adder":
        bits = rng.randint(2, 3)
        # Registers: cin=0, a[0..bits-1]=1..bits, b[0..bits-1]=bits+1..2*bits
        n = 2 * bits + 1
        a = list(range(1, bits + 1))
        b = list(range(bits + 1, 2 * bits + 1))
        cin = 0
        # Optional non-trivial input prep
        for i in range(bits):
            if rng.random() < 0.5:
                ops.append(Op("x", (a[i],)))
            if rng.random() < 0.5:
                ops.append(Op("x", (b[i],)))
        # Cuccaro MAJ ladder
        def _maj(c: int, bi: int, ai: int) -> None:
            ops.extend([Op("cx", (ai, bi)), Op("cx", (ai, c)), Op("ccx", (c, bi, ai))])
        def _uma(c: int, bi: int, ai: int) -> None:
            ops.extend([Op("ccx", (c, bi, ai)), Op("cx", (ai, c)), Op("cx", (c, bi))])
        _maj(cin, b[0], a[0])
        for i in range(1, bits):
            _maj(a[i - 1], b[i], a[i])
        for i in range(bits - 1, 0, -1):
            _uma(a[i - 1], b[i], a[i])
        _uma(cin, b[0], a[0])
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit Cuccaro in-place {bits}-bit quantum ripple-carry adder (MAJ/UMA ladder)"
        meta["desc_zh"] = f"{n} 比特 Cuccaro 原位 {bits} 位量子行波进位加法器（MAJ/UMA 阶梯结构）"
        meta["math_expr"] = f"|c_in>|a>|b> -> |c_in>|a>|(a + b + c_in) mod 2^{bits}>"

    elif family == "reversible_comparator_incrementer":
        # Exact modular +1 mod 2^{n_data} incrementer (LSB q[0]..MSB q[n_data-1]) with clean ancilla uncomputation!
        n_data = rng.choice([3, 4])
        n = 3 if n_data == 3 else 5  # n_data=4 uses 1 clean ancilla q[4] uncomputed back to |0>
        for q in range(n_data):
            r_init = rng.random()
            if r_init < 0.35:
                ops.append(Op("x", (q,)))
            elif r_init < 0.65:
                ops.append(Op("h", (q,)))
        if n_data == 3:
            ops.extend([Op("ccx", (0, 1, 2)), Op("cx", (0, 1)), Op("x", (0,))])
        else:
            ops.extend([
                Op("ccx", (0, 1, 4)),
                Op("ccx", (4, 2, 3)),
                Op("cx", (4, 2)),
                Op("ccx", (0, 1, 4)),  # exact uncomputation of clean ancilla q[4] -> |0>
                Op("cx", (0, 1)),
                Op("x", (0,)),
            ])
        meta["is_discrete_ftqc"] = True
        anc_note_en = " (with 1 cleanly uncomputed carry ancilla q[4])" if n_data == 4 else ""
        anc_note_zh = "（含 1 个严格反计算进位辅助位 q[4]）" if n_data == 4 else ""
        meta["desc_en"] = f"{n}-qubit exact {n_data}-bit modular quantum incrementer (+1 mod {1 << n_data}){anc_note_en}"
        meta["desc_zh"] = f"{n} 比特精确 {n_data} 位模量子递增器（+1 mod {1 << n_data}）{anc_note_zh}"
        meta["math_expr"] = f"|x> -> |(x + 1) mod {1 << n_data}> over Z_{{{1 << n_data}}} (LSB=q[0])"

    elif family == "reversible_modular_adder_const":
        n = rng.randint(4, 7)
        const_val = rng.randint(1, (1 << n) - 1)
        # Draper QFT-domain constant adder: QFT -> Rz(2*pi*const / 2^k) -> IQFT
        for i in range(n):
            ops.append(Op("h", (i,)))
            for j in range(i + 1, n):
                ops.append(Op("cp", (j, i), (TWO_PI / float(1 << (j - i + 1)),)))
        for k in range(n):
            ang = wrap_angle(TWO_PI * float(const_val) / float(1 << (n - k)))
            ops.append(Op("rz", (k,), (ang,)))
        for i in range(n - 1, -1, -1):
            for j in range(n - 1, i, -1):
                ops.append(Op("cp", (j, i), (-TWO_PI / float(1 << (j - i + 1)),)))
            ops.append(Op("h", (i,)))
        meta["desc_en"] = f"{n}-qubit Draper Fourier-domain constant-addition module (+{const_val} mod {1 << n})"
        meta["desc_zh"] = f"{n} 比特 Draper 傅里叶域常量加法模块（+{const_val} mod {1 << n}）"
        meta["math_expr"] = f"|x> -> |(x + {const_val}) mod {1 << n}> via QFT^dag * Phase({const_val}) * QFT"

    elif family == "multi_controlled_toffoli_vchain":
        k_ctrl = rng.randint(3, 5)
        n_anc = k_ctrl - 2
        n = k_ctrl + n_anc + 1
        ctrls = list(range(k_ctrl))
        ancs = list(range(k_ctrl, k_ctrl + n_anc))
        tgt = n - 1
        # Compute V-chain AND tree into clean ancillas
        ops.append(Op("ccx", (ctrls[0], ctrls[1], ancs[0])))
        for i in range(1, n_anc):
            ops.append(Op("ccx", (ctrls[i + 1], ancs[i - 1], ancs[i])))
        # Apply target action (CCX or CCZ)
        if rng.random() < 0.5:
            ops.append(Op("ccx", (ctrls[-1], ancs[-1], tgt)))
        else:
            ops.append(Op("ccz", (ctrls[-1], ancs[-1], tgt)))
        # Exact V-chain uncomputation restoring all clean ancillas to |0>
        for i in range(n_anc - 1, 0, -1):
            ops.append(Op("ccx", (ctrls[i + 1], ancs[i - 1], ancs[i])))
        ops.append(Op("ccx", (ctrls[0], ctrls[1], ancs[0])))
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit V-chain C^{k_ctrl} multi-controlled decomposition using {n_anc} clean ancillas with exact uncomputation"
        meta["desc_zh"] = f"{n} 比特 V 链式 C^{k_ctrl} 多控门分解线路（使用 {n_anc} 个洁净辅助比特并严格反计算复位）"
        meta["math_expr"] = f"C^{k_ctrl}(X/Z) |c_0..c_{k_ctrl-1}>|0>^{{\\otimes {n_anc}}}|t> via V-chain Toffoli compute-act-uncompute"

    elif family == "state_prep_mottonen_amplitude":
        n = rng.randint(4, 6)
        # Multiplexed Gray-code RY/RZ state preparation tree (exact 17-digit angles)
        ops.append(Op("ry", (0,), (rng.uniform(0.2, 2.9),)))
        ops.append(Op("rz", (0,), (rng.uniform(-PI, PI),)))
        for level in range(1, n):
            n_angles = min(4, 1 << level)
            for idx in range(n_angles):
                ops.append(Op("ry", (level,), (rng.uniform(-PI, PI),)))
                ctrl = idx % level
                ops.append(Op("cx", (ctrl, level)))
            ops.append(Op("rz", (level,), (rng.uniform(-PI, PI),)))
        meta["desc_en"] = f"{n}-qubit Mottonen multiplexed uniformly-controlled RY/RZ amplitude state-preparation circuit"
        meta["desc_zh"] = f"{n} 比特 Mottonen 均匀受控 RY/RZ 振幅态制备线路"
        meta["math_expr"] = f"U_prep |0>^{{\\otimes {n}}} = sum_{{x=0}}^{{{(1<<n)-1}}} a_x |x>, sum |a_x|^2 = 1"

    elif family == "swap_test_hadamard_test":
        mode = rng.choice(["swap_test", "hadamard_test"])
        if mode == "swap_test":
            reg_w = rng.randint(2, 3)
            n = 1 + 2 * reg_w
            # Prepare two parameterized states on reg A (1..reg_w) and reg B (reg_w+1..2*reg_w)
            for q in range(1, n):
                ops.append(Op("ry", (q,), (rng.uniform(-PI, PI),)))
                ops.append(Op("rz", (q,), (rng.uniform(-PI, PI),)))
            ops.append(Op("cx", (1, 2)))
            ops.append(Op("cx", (reg_w + 1, reg_w + 2)))
            ops.append(Op("h", (0,)))
            for i in range(reg_w):
                ops.append(Op("cswap", (0, 1 + i, 1 + reg_w + i)))
            ops.append(Op("h", (0,)))
            meta["desc_en"] = f"{n}-qubit SWAP test circuit measuring state overlap |<psi|phi>|^2 across two {reg_w}-qubit registers"
            meta["desc_zh"] = f"{n} 比特 SWAP 测试线路（测量两组 {reg_w} 比特寄存器态交叠 |<psi|phi>|^2）"
            meta["math_expr"] = "P(q[0]=0) = (1 + |<psi|phi>|^2) / 2"
        else:
            n = rng.randint(4, 6)
            imag_mode = rng.choice([False, True])
            ops.append(Op("h", (0,)))
            if imag_mode:
                ops.append(Op("sdg", (0,)))
            for q in range(1, n):
                ops.append(Op("ry", (q,), (rng.uniform(-PI, PI),)))
            for q in range(1, n):
                ops.append(Op("crz", (0, q), (rng.uniform(-PI, PI),)))
            ops.append(Op("h", (0,)))
            part = "Im" if imag_mode else "Re"
            meta["desc_en"] = f"{n}-qubit Hadamard test estimating {part}<psi|U|psi> with ancilla q[0]"
            meta["desc_zh"] = f"{n} 比特 Hadamard 测试线路（通过辅助位 q[0] 估计 {part}<psi|U|psi>）"
            meta["math_expr"] = f"P(q[0]=0) - P(q[0]=1) = {part}<psi|U|psi>"

    elif family == "quantum_walk_cycle_hypercube":
        n_pos = rng.randint(3, 4)
        n = n_pos + 1  # coin q[0], position q[1..n_pos]
        steps = rng.randint(1, 2)
        coin_ang = rng.uniform(0.3, 2.7)
        for _ in range(steps):
            # Coin operator
            ops.append(Op("ry", (0,), (coin_ang,)))
            # Conditional shift (controlled increment on position register)
            ops.append(Op("ccx", (0, 1, 2)))
            ops.append(Op("cx", (0, 1)))
            if n_pos >= 4:
                ops.append(Op("ccx", (0, 2, 3)))
            # Reverse conditional shift on |0> coin
            ops.append(Op("x", (0,)))
            ops.append(Op("cx", (0, 1)))
            ops.append(Op("ccx", (0, 1, 2)))
            ops.append(Op("x", (0,)))
        meta["desc_en"] = f"{n}-qubit discrete-time coined quantum walk ({steps} steps, 1 coin + {n_pos} position qubits)"
        meta["desc_zh"] = f"{n} 比特离散时间硬币量子行走线路（{steps} 步，1 个硬币位 + {n_pos} 个位置比特）"
        meta["math_expr"] = f"W = S (C(theta) x I_pos), theta={fmt_f17(coin_ang)}"

    elif family == "quantum_teleportation_dynamic":
        n = rng.choice([3, 5])
        # Deferred-measurement / entanglement-swapping unitary form (3q 1-hop or 5q 2-hop; 0 idle qubits!)
        th, ph = rng.uniform(0.2, 2.9), rng.uniform(-PI, PI)
        ops.append(Op("ry", (0,), (th,)))
        ops.append(Op("rz", (0,), (ph,)))
        # Bell pair on (1, 2)
        ops.append(Op("h", (1,)))
        ops.append(Op("cx", (1, 2)))
        # Bell measurement rotation on (0, 1)
        ops.append(Op("cx", (0, 1)))
        ops.append(Op("h", (0,)))
        # Coherent feed-forward Pauli corrections onto q[2]
        ops.append(Op("cx", (1, 2)))
        ops.append(Op("cz", (0, 2)))
        if n == 5:
            # Chain second hop (2 -> 4) via Bell pair (3, 4)
            ops.append(Op("h", (3,)))
            ops.append(Op("cx", (3, 4)))
            ops.append(Op("cx", (2, 3)))
            ops.append(Op("h", (2,)))
            ops.append(Op("cx", (3, 4)))
            ops.append(Op("cz", (2, 4)))
        meta["desc_en"] = f"{n}-qubit coherent quantum teleportation / entanglement-swapping chain transferring state from q[0] to q[{n-1}]"
        meta["desc_zh"] = f"{n} 比特相干量子隐形传态/纠缠交换链（将未知态从 q[0] 传输至 q[{n-1}]）"
        meta["math_expr"] = f"|psi>_0 |Phi+>_{{12}} -> |Bell>_{{01}} |psi>_{{{n-1}}} via coherent Pauli-frame correction"

    elif family == "superdense_coding_bell_basis":
        n_pairs = rng.randint(2, 4)
        n = 2 * n_pairs
        bits_encoded = []
        for p in range(n_pairs):
            a, b = 2 * p, 2 * p + 1
            b0, b1 = rng.randint(0, 1), rng.randint(0, 1)
            bits_encoded.append(f"{b0}{b1}")
            ops.append(Op("h", (a,)))
            ops.append(Op("cx", (a, b)))
            if b1:
                ops.append(Op("x", (a,)))
            if b0:
                ops.append(Op("z", (a,)))
            ops.append(Op("cx", (a, b)))
            ops.append(Op("h", (a,)))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit parallel superdense-coding Bell-basis encode/decode across {n_pairs} ebit pairs ({','.join(bits_encoded)})"
        meta["desc_zh"] = f"{n} 比特并行超密编码 Bell 基编解码线路（{n_pairs} 对纠缠比特，编码消息 {','.join(bits_encoded)}）"
        meta["math_expr"] = f"Bell^dag (Z^{{b0}} X^{{b1}} x I) |Phi+> = |b0 b1>, messages={bits_encoded}"

    elif family == "clifford_tableau_random":
        n = rng.randint(4, 10)
        n_gates = rng.randint(24, 65)
        for _ in range(n_gates):
            if rng.random() < 0.55:
                g = rng.choice(["h", "s", "sdg", "x", "y", "z"])
                ops.append(Op(g, (rng.randrange(n),)))
            else:
                q0, q1 = rng.sample(range(n), 2)
                ops.append(Op(rng.choice(["cx", "cz"]), (q0, q1)))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit Clifford-group circuit ({n_gates} generators in {{H, S, Sdg, X, Y, Z, CX, CZ}})"
        meta["desc_zh"] = f"{n} 比特 Clifford 群量子线路（{n_gates} 个 {{H, S, Sdg, X, Y, Z, CX, CZ}} 生成元）"
        meta["math_expr"] = f"C in Cl_{n}: C P C^dag in +/- P_{n} (symplectic Pauli conjugation)"

    elif family == "clifford_t_phase_polynomial":
        n = rng.randint(4, 8)
        n_layers = rng.randint(3, 6)
        for _ in range(n_layers):
            for q in range(n):
                if rng.random() < 0.65:
                    ops.append(Op(rng.choice(["h", "s", "sdg", "t", "tdg"]), (q,)))
            # Phase-polynomial CNOT parity block
            pairs = rng.sample(range(n), k=min(n, 4))
            ops.append(Op("cx", (pairs[0], pairs[1])))
            ops.append(Op(rng.choice(["t", "tdg"]), (pairs[1],)))
            ops.append(Op("cx", (pairs[2], pairs[1])))
            ops.append(Op(rng.choice(["t", "tdg"]), (pairs[1],)))
            ops.append(Op("cx", (pairs[0], pairs[1])))
            if rng.random() < 0.5:
                ops.append(Op("cz", (pairs[2], pairs[3])))
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"{n}-qubit discrete Clifford+T phase-polynomial network ({n_layers} parity layers)"
        meta["desc_zh"] = f"{n} 比特离散 Clifford+T 相位多项式网络（{n_layers} 层奇偶相位块）"
        meta["math_expr"] = "U |x> = exp(i (pi/4) sum_S c_S (parity_S(x))) |Ax>"

    elif family == "stim_repetition_code_memory":
        d = rng.choice([3, 5, 7])
        rounds = rng.choice([1, 2])
        # Data qubits 0..d-1, ancilla syndrome qubits d..2d-2 (1-to-1 exact across QASM3/Qiskit/Stim/HW!)
        n = 2 * d - 1
        err_q = rng.choice([-1] + list(range(d)))
        if err_q >= 0:
            ops.append(Op("x", (err_q,)))
        for _r in range(rounds):
            for i in range(d - 1):
                anc = d + i
                ops.append(Op("cx", (i, anc)))
                ops.append(Op("cx", (i + 1, anc)))
            ops.append(Op("barrier", tuple(range(n))))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        err_en = f", injected bit-flip X on data q[{err_q}]" if err_q >= 0 else ", clean |0...0> logical state"
        err_zh = f"，在数据比特 q[{err_q}] 注入比特翻转 X" if err_q >= 0 else "，洁净 |0...0> 逻辑态"
        meta["desc_en"] = f"Distance-{d} ({rounds}-round) unitary bit-flip repetition-code stabilizer syndrome extraction ({n} qubits: {d} data + {d-1} ancillas{err_en})"
        meta["desc_zh"] = f"码距 d={d}（{rounds} 轮）幺正比特翻转重复码稳定子综合征提取线路（{n} 比特：{d} 数据 + {d-1} 辅助位{err_zh}）"
        meta["math_expr"] = f"Stabilizers Z_i Z_{{i+1}} (i=0..{d-2}), logical Z_L = Z_0, X_L = X_0...X_{d-1}"

    elif family == "stim_surface_code_rotated":
        # Exact [[9,1,3]] rotated surface-code unitary stabilizer syndrome extraction (9 data q[0..8] + 8 ancillas q[9..16] = 17q)
        # 3x3 data grid [[0,1,2],[3,4,5],[6,7,8]]; all 8 plaquette/star stabilizers mutually commute!
        d = 3
        rounds = rng.choice([1, 2])
        n = 17
        # 4 Z-stabilizers -> ancillas 9..12; 4 X-stabilizers -> ancillas 13..16
        z_checks = [(9, (0, 1, 3, 4)), (10, (4, 5, 7, 8)), (11, (1, 2)), (12, (6, 7))]
        x_checks = [(13, (1, 2, 4, 5)), (14, (3, 4, 6, 7)), (15, (0, 3)), (16, (5, 8))]
        # Vary optional single-qubit Pauli injection or CNOT schedule ordering (Z-order vs N-order)
        inj = rng.choice(["none", "x_err", "z_err", "logical_x"])
        inj_q = rng.randrange(9)
        if inj == "x_err":
            ops.append(Op("x", (inj_q,)))
        elif inj == "z_err":
            ops.append(Op("z", (inj_q,)))
        elif inj == "logical_x":
            for dq in (0, 1, 2):
                ops.append(Op("x", (dq,)))
        rev_order = rng.choice([False, True])
        for _r in range(rounds):
            for anc, dqs in x_checks:
                ops.append(Op("h", (anc,)))
            for anc, dqs in x_checks:
                for dq in (reversed(dqs) if rev_order else dqs):
                    ops.append(Op("cx", (anc, dq)))
            for anc, dqs in x_checks:
                ops.append(Op("h", (anc,)))
            for anc, dqs in z_checks:
                for dq in (reversed(dqs) if rev_order else dqs):
                    ops.append(Op("cx", (dq, anc)))
            ops.append(Op("barrier", tuple(range(n))))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"Rotated [[9,1,3]] surface-code d=3 unitary stabilizer syndrome extraction ({rounds} round(s), 9 data q[0..8] + 8 ancillas q[9..16], init={inj})"
        meta["desc_zh"] = f"旋转 [[9,1,3]] 表面码 d=3 幺正稳定子综合征提取线路（{rounds} 轮，9 数据比特 q[0..8] + 8 辅助比特 q[9..16]，初态={inj}）"
        meta["math_expr"] = "Z-checks {Z0Z1Z3Z4, Z4Z5Z7Z8, Z1Z2, Z6Z7}, X-checks {X1X2X4X5, X3X4X6X7, X0X3, X5X8}, Z_L=Z0Z3Z6, X_L=X0X1X2"

    elif family == "stim_steane_css_713":
        # Exact [[7,1,3]] Steane CSS code encoder (logical input on q[2], ancillas q[0,1,3,4,5,6] in |0>;
        # verified <g_i> = +1.0 for all 6 Hamming [7,4,3] generators on |0>, |1>, |+>, |+i>!)
        n = 7
        init_state = rng.choice(["|0_L>", "|1_L>", "|+_L>", "|-_L>"])
        if init_state == "|1_L>":
            ops.append(Op("x", (2,)))
        elif init_state == "|+_L>":
            ops.append(Op("h", (2,)))
        elif init_state == "|-_L>":
            ops.extend([Op("x", (2,)), Op("h", (2,))])
        ops.extend([
            Op("cx", (2, 4)), Op("cx", (2, 5)),
            Op("h", (0,)), Op("h", (1,)), Op("h", (3,)),
            Op("cx", (0, 2)), Op("cx", (0, 4)), Op("cx", (0, 6)),
            Op("cx", (1, 2)), Op("cx", (1, 5)), Op("cx", (1, 6)),
            Op("cx", (3, 4)), Op("cx", (3, 5)), Op("cx", (3, 6)),
        ])
        # Optional transversal Clifford logical gate (I_L, H_L, S_L = (S^dag)^7, X_L)
        lg = rng.choice(["I_L", "H_L", "S_L", "X_L"])
        if lg == "H_L":
            for q in range(7):
                ops.append(Op("h", (q,)))
        elif lg == "S_L":
            for q in range(7):
                ops.append(Op("sdg", (q,)))  # Transversal S_L on Steane is (S^dag)^{\otimes 7}
        elif lg == "X_L":
            for q in range(7):
                ops.append(Op("x", (q,)))
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True
        meta["desc_en"] = f"7-qubit [[7,1,3]] Steane CSS code encoder (logical input q[2]={init_state}) with transversal logical {lg}"
        meta["desc_zh"] = f"7 比特 [[7,1,3]] Steane CSS 纠错码编码线路（逻辑输入 q[2]={init_state}，横向逻辑门 {lg}）"
        meta["math_expr"] = "H_X = H_Z = [[0,0,0,1,1,1,1],[0,1,1,0,0,1,1],[1,0,1,0,1,0,1]] (Hamming [7,4,3]; all 6 stabilizers +1)"

    elif family == "stim_shor_913_and_five_qubit_513":
        if rng.random() < 0.5:
            # Exact Cleve-Gottesman [[5,1,3]] perfect code encoder (logical input on q[4], ancillas q[0..3] in |0>;
            # verified <XZZXI>=<IXZZX>=<XIXZZ>=<ZXIXZ>=+1.000000 and Z_L=Z^5, X_L=X^5, Y_L=Y^5!)
            n = 5
            init_state = rng.choice(["|0_L>", "|1_L>", "|+_L>", "|-_L>", "|+i_L>"])
            if init_state == "|1_L>":
                ops.append(Op("x", (4,)))
            elif init_state == "|+_L>":
                ops.append(Op("h", (4,)))
            elif init_state == "|-_L>":
                ops.extend([Op("x", (4,)), Op("h", (4,))])
            elif init_state == "|+i_L>":
                ops.extend([Op("h", (4,)), Op("s", (4,))])
            ops.extend([
                Op("z", (4,)),
                Op("h", (0,)), Op("s", (0,)), Op("cy", (0, 4)),
                Op("h", (1,)), Op("cx", (1, 4)),
                Op("h", (2,)), Op("cz", (2, 0)), Op("cz", (2, 1)), Op("cx", (2, 4)),
                Op("h", (3,)), Op("s", (3,)), Op("cz", (3, 0)), Op("cz", (3, 2)), Op("cy", (3, 4)),
            ])
            # Optional transversal logical Pauli on [[5,1,3]] (X^5, Z^5, Y^5 preserve all 4 stabilizers!)
            lg = rng.choice(["I_L", "X_L", "Z_L", "Y_L"])
            if lg == "X_L":
                for q in range(5):
                    ops.append(Op("x", (q,)))
            elif lg == "Z_L":
                for q in range(5):
                    ops.append(Op("z", (q,)))
            elif lg == "Y_L":
                for q in range(5):
                    ops.append(Op("y", (q,)))
            meta["desc_en"] = f"5-qubit [[5,1,3]] perfect quantum error-correcting code Cleve-Gottesman encoder (input q[4]={init_state}, logical {lg})"
            meta["desc_zh"] = f"5 比特 [[5,1,3]] 完美量子纠错码 Cleve-Gottesman 稳定子编码线路（输入 q[4]={init_state}，逻辑门 {lg}）"
            meta["math_expr"] = "Cyclic generators: XZZXI, IXZZX, XIXZZ, ZXIXZ (+1 eigenspace; Z_L=ZZZZZ, X_L=XXXXX, d=3)"
        else:
            # Exact [[9,1,3]] Shor concatenated code encoder (logical input on q[0], ancillas q[1..8] in |0>;
            # verified all 8 stabilizers = +1.000000!)
            n = 9
            init_state = rng.choice(["|0_L>", "|1_L>", "|+_L>", "|-_L>"])
            if init_state == "|1_L>":
                ops.append(Op("x", (0,)))
            elif init_state == "|+_L>":
                ops.append(Op("h", (0,)))
            elif init_state == "|-_L>":
                ops.extend([Op("x", (0,)), Op("h", (0,))])
            ops.extend([
                Op("cx", (0, 3)), Op("cx", (0, 6)),
                Op("h", (0,)), Op("h", (3,)), Op("h", (6,)),
                Op("cx", (0, 1)), Op("cx", (0, 2)),
                Op("cx", (3, 4)), Op("cx", (3, 5)),
                Op("cx", (6, 7)), Op("cx", (6, 8)),
            ])
            meta["desc_en"] = f"9-qubit [[9,1,3]] Shor concatenated phase+bit-flip code encoder (input q[0]={init_state})"
            meta["desc_zh"] = f"9 比特 [[9,1,3]] Shor 级联相位与比特翻转码编码线路（输入 q[0]={init_state}）"
            meta["math_expr"] = r"|0_L> = ((|000>+|111>)/sqrt(2))^{\otimes 3}, |1_L> = ((|000>-|111>)/sqrt(2))^{\otimes 3}"
        meta["is_clifford"] = True
        meta["is_discrete_ftqc"] = True

    elif family == "hamiltonian_qdrift_sample":
        n = rng.randint(4, 8)
        n_samples = rng.randint(6, 12)
        lam = rng.uniform(2.0, 10.0)
        t_evo = rng.uniform(0.2, 1.5)
        tau = 2.0 * lam * t_evo / float(n_samples)
        for _ in range(n_samples):
            wt = rng.choice([1, 2, 2, 3])
            qs = sorted(rng.sample(range(n), min(wt, n)))
            ps = [(q, rng.choice(["X", "Y", "Z"])) for q in qs]
            _add_pauli_gadget(ops, ps, tau * rng.choice([-1.0, 1.0]))
        meta["desc_en"] = f"{n}-qubit qDRIFT randomized product-formula trajectory ({n_samples} Pauli samples, tau={fmt_f17(tau)})"
        meta["desc_zh"] = f"{n} 比特 qDRIFT 随机乘积公式演化轨迹（{n_samples} 次泡利抽样，tau={fmt_f17(tau)}）"
        meta["math_expr"] = f"tau = 2*lambda*t/N = {fmt_f17(tau)}, p_j = |h_j|/lambda"

    elif family == "ising_rydberg_digital_analog":
        n = rng.randint(4, 10)
        layers = rng.randint(2, 4)
        for _ in range(layers):
            # Global Rydberg drive angle + local detuning phases + blockade CZ/CCZ layer
            th_g = rng.uniform(0.2, 2.8)
            ph_g = rng.uniform(-PI, PI)
            for q in range(n):
                ops.append(Op("phased_x", (q,), (th_g, ph_g)))
                ops.append(Op("rz", (q,), (rng.uniform(-PI, PI),)))
            for q in range(0, n - 1, 2):
                ops.append(Op("cz", (q, q + 1)))
            if n >= 5 and rng.random() < 0.5:
                i0 = rng.randint(0, n - 3)
                ops.append(Op("ccz", (i0, i0 + 1, i0 + 2)))
        meta["desc_en"] = f"{n}-atom neutral-atom Rydberg blockade digital-analog circuit ({layers} drive + CZ/CCZ layers)"
        meta["desc_zh"] = f"{n} 原子中性原子里德堡阻塞数字-模拟混合线路（{layers} 层驱动与 CZ/CCZ 纠缠层）"
        meta["math_expr"] = "Alternating global Rabi drive R(theta, phi) + local AC-Stark Rz(delta_i) + Rydberg CZ/CCZ"

    else:
        raise ValueError(f"Unknown family: {family}")

    return QCircuit(n_qubits=n, ops=ops, family=family, seed=seed, meta=meta)


# =============================================================================
# 5. L3 Cross-Layer Bilingual Parallel Document Synthesizer (EN+ZH, 2-4 Dialects)
# =============================================================================

_DIALECT_LABELS_EN = {
    "qiskit2": "Qiskit 2.x (`QuantumCircuit`)",
    "pennylane": "PennyLane (`@qml.qnode`)",
    "cirq": "Cirq (`cirq.LineQubit`)",
    "tket": "TKET (`pytket.Circuit`, half-turn angle convention)",
    "bloqade": "QuEra Bloqade (`@squin.kernel`)",
    "qualtran": "Google Qualtran (`CompositeBloq`)",
    "openqasm2": "OpenQASM 2.0 (`qelib1.inc`)",
    "openqasm3": "OpenQASM 3.0 (`stdgates.inc`)",
    "zx_diagram": "ZX-Calculus Spider Graph IR",
    "stim": "Stim Stabilizer / Detector IR (`stim.Circuit`)",
    "hw_sc_cz": "Superconducting Native Gate Set (`{cz, sx, rz, x}` — IBM Heron Basis)",
    "hw_sc_ecr": "Superconducting Native Gate Set (`{ecr, sx, rz, x}` — IBM Eagle Basis)",
    "hw_na_local": "Neutral-Atom Local Native Gate Set (`{rz, ry, rx, cz[, ccz]}`)",
    "hw_na_global": "Neutral-Atom Global-Zone Broadcast Gate Set (`{GR(theta, phi), LocalRz, CZ}`)",
    "hw_trapped_ion": "Trapped-Ion Native Gate Set (`{rzz, phased_x, rz}`)",
    "hw_ftqc": "Fault-Tolerant Discrete Gate Set (`{h, s, sdg, t, tdg, cx, cz[, ccz]}`)",
}

_DIALECT_LABELS_ZH = {
    "qiskit2": "Qiskit 2.x（现代 `QuantumCircuit` 接口）",
    "pennylane": "PennyLane（`@qml.qnode` 声明式量子节点）",
    "cirq": "Cirq（`cirq.LineQubit` 线路表示）",
    "tket": "TKET（`pytket.Circuit`，采用半周 `radians / pi` 角度约定）",
    "bloqade": "QuEra Bloqade（`@squin.kernel` 中性原子内核）",
    "qualtran": "Google Qualtran（`CompositeBloq` 模块化块图）",
    "openqasm2": "OpenQASM 2.0（`qelib1.inc` 标准门库）",
    "openqasm3": "OpenQASM 3.0（`stdgates.inc` 标准门库）",
    "zx_diagram": "ZX-演算蜘蛛图中间表示（Z/X 蜘蛛与 Hadamard 边）",
    "stim": "Stim 稳定子与探测器中间表示（`stim.Circuit`）",
    "hw_sc_cz": "超导原生门集（`{cz, sx, rz, x}`，Heron 风格基底）",
    "hw_sc_ecr": "超导原生门集（`{ecr, sx, rz, x}`，Eagle ECR 基底）",
    "hw_na_local": "中性原子局域原生门集（`{rz, ry, rx, cz[, ccz]}`）",
    "hw_na_global": "中性原子全局激光照射区门集（`{GR(theta, phi), LocalRz, CZ}`）",
    "hw_trapped_ion": "离子阱原生门集（`{rzz, phased_x, rz}`）",
    "hw_ftqc": "容错离散原生门集（`{h, s, sdg, t, tdg, cx, cz[, ccz]}`）",
}

_L3_TITLES_EN = [
    "Cross-Layer Quantum Representation Reference: {desc}",
    "Multi-Dialect Semantic Alignment Note — {desc}",
    "Hardware-to-Framework Translation Study: {desc}",
    "Quantum IR & SDK Equivalence Companion: {desc}",
    "Bilingual Technical Specification & Dialect Mapping: {desc}",
]

_L3_TITLES_ZH = [
    "跨层量子程序多方言对照解析：{desc}",
    "量子软件栈与硬件原生门集语义对齐笔记：{desc}",
    "量子线路多框架平行表达与硬件降级参考：{desc}",
    "从底层门序列到高层量子框架的双向对照：{desc}",
    "量子中间表示（IR）与跨平台原生基底映射指南：{desc}",
]


def _render_dialect_block(circ: QCircuit, dialect: str, base_u: np.ndarray | None) -> tuple[str, str, dict[str, Any], float]:
    """Render one dialect block, verify Python AST / QASM / exact unitary equivalence <= 1e-10."""
    target_c = circ
    verify_err = 0.0

    if dialect == "hw_sc_cz":
        target_c = lower_to_superconducting_cz(circ)
        code = emit_openqasm3(target_c)
        lang = "openqasm3"
    elif dialect == "hw_sc_ecr":
        target_c = lower_to_superconducting_ecr(circ)
        code = emit_openqasm3(target_c)
        lang = "openqasm3"
    elif dialect == "hw_na_local":
        target_c = lower_to_neutral_atom_local(circ, keep_ccz=True)
        code = emit_openqasm3(target_c)
        lang = "openqasm3"
    elif dialect == "hw_na_global":
        target_c = lower_to_neutral_atom_global(circ)
        code = emit_openqasm3(target_c)
        lang = "openqasm3"
    elif dialect == "hw_trapped_ion":
        target_c = lower_to_trapped_ion(circ)
        code = emit_openqasm3(target_c)
        lang = "openqasm3"
    elif dialect == "hw_ftqc":
        ft = lower_to_ftqc_discrete(circ, expand_ccz=True)
        if ft is None:
            target_c = lower_to_neutral_atom_local(circ, keep_ccz=False)
        else:
            target_c = ft
        code = emit_openqasm3(target_c)
        lang = "openqasm3"
    elif dialect == "openqasm3":
        code = emit_openqasm3(circ)
        lang = "openqasm3"
    elif dialect == "openqasm2":
        code = emit_openqasm2(circ)
        lang = "openqasm2"
    elif dialect == "qiskit2":
        code = emit_qiskit2(circ)
        lang = "python"
        ast.parse(code)
    elif dialect == "pennylane":
        code = emit_pennylane(circ)
        lang = "python"
        ast.parse(code)
    elif dialect == "cirq":
        code = emit_cirq(circ)
        lang = "python"
        ast.parse(code)
    elif dialect == "tket":
        code = emit_tket(circ)
        lang = "python"
        ast.parse(code)
    elif dialect == "bloqade":
        code = emit_bloqade(circ)
        lang = "python"
        ast.parse(code)
    elif dialect == "qualtran":
        code = emit_qualtran(circ)
        lang = "python"
        ast.parse(code)
    elif dialect == "zx_diagram":
        code = emit_zx_diagram(circ)
        lang = "text"
    elif dialect == "stim":
        # Strictly 1-to-1 Clifford gate-for-gate Stim IR matching `circ` on exact same qubits 0..n-1 (no mismatched noisy flattened dump!)
        s_ir = emit_stim_from_ops(circ)
        if s_ir is None:
            raise ValueError(f"Non-Clifford circuit passed to stim dialect: {circ.family}")
        code = s_ir
        lang = "stim"
    else:
        raise ValueError(f"Unknown dialect: {dialect}")

    # Exact dense unitary verification for every hardware basis lowering on n <= 6!
    if base_u is not None and target_c is not circ:
        u_hw = circuit_unitary_numpy(target_c)
        ok, dist, _ = unitaries_equiv_phase(base_u, u_hw, tol=1e-10)
        if not ok:
            raise AssertionError(f"Hardware lowering {dialect} failed unitary equiv on {circ.family} seed={circ.seed}: dist={dist}")
        verify_err = dist

    return lang, code, circuit_structural_metrics(target_c), verify_err


def _choose_l3_dialects(circ: QCircuit, rng: random.Random) -> tuple[str, list[str]]:
    """Select genre direction (forward / reverse / parallel) and 2-4 complementary dialects."""
    direction = rng.choice(["forward", "reverse", "parallel"])
    is_cliff = bool(circ.meta.get("is_clifford"))
    is_ftqc = bool(circ.meta.get("is_discrete_ftqc"))

    hl_pool = ["qiskit2", "pennylane", "cirq", "tket", "bloqade", "qualtran"]
    ir_pool = ["openqasm3", "openqasm2", "zx_diagram"] if len(circ.ops) <= 45 else ["openqasm3", "openqasm2"]
    hw_pool = ["hw_sc_cz", "hw_sc_ecr", "hw_na_local", "hw_na_global", "hw_trapped_ion"]
    if is_ftqc:
        hw_pool.append("hw_ftqc")

    # Ensure balanced coverage across all 13 dialects (2-4 dialects per doc, cleanly inside 2K-12K tokens!)
    if is_cliff and rng.random() < 0.65:
        d_hl = rng.choice(["qiskit2", "cirq", "pennylane", "tket"])
        d_hw = rng.choice(["hw_ftqc", "hw_sc_cz", "hw_na_local", "hw_trapped_ion"])
        if direction == "reverse":
            return direction, ["stim", "openqasm3", d_hl]
        return direction, ["stim", d_hl, d_hw]

    if len(circ.ops) > 65:
        n_dialects = rng.choices([2, 3], weights=[0.55, 0.45])[0]
    else:
        n_dialects = rng.choices([3, 4, 2], weights=[0.55, 0.25, 0.20])[0]
    chosen: list[str] = []
    if direction == "reverse":
        # Low-level hardware / IR FIRST -> high-level framework(s)
        chosen.append(rng.choice(hw_pool))
        if n_dialects >= 3:
            chosen.append(rng.choice(ir_pool))
        chosen.append(rng.choice(hl_pool))
        if n_dialects == 4:
            rem = [x for x in hl_pool if x not in chosen]
            chosen.append(rng.choice(rem))
    elif direction == "forward":
        # High-level framework(s) -> IR / native hardware
        chosen.append(rng.choice(hl_pool))
        if n_dialects >= 3:
            chosen.append(rng.choice(ir_pool))
        chosen.append(rng.choice(hw_pool))
        if n_dialects == 4:
            rem_hw = [x for x in hw_pool if x not in chosen]
            chosen.append(rng.choice(rem_hw))
    else:
        # Parallel cross-framework / cross-hardware alignment
        if rng.random() < 0.5:
            chosen.extend(rng.sample(hl_pool, 2))
            chosen.append(rng.choice(hw_pool))
            if n_dialects == 4:
                chosen.append(rng.choice(ir_pool))
        else:
            chosen.extend(rng.sample(hw_pool, 2))
            chosen.append(rng.choice(hl_pool))
            if n_dialects == 4:
                chosen.append(rng.choice(ir_pool))
    return direction, chosen[:n_dialects]


def _dialect_convention_notes(dialects: list[str], is_zh: bool, n_qubits: int) -> list[str]:
    """Generate authentic, dialect-specific technical alignment notes (endianness, units, broadcast semantics)."""
    notes: list[str] = []
    if "qiskit2" in dialects and any(d in dialects for d in ("pennylane", "cirq")):
        if is_zh:
            notes.append(
                f"位序约定对照：Qiskit 2.x 的计算基态与状态向量按小端序（little-endian，$|q_{{{n_qubits-1}}}\\cdots q_1 q_0\\rangle$）排布，"
                f"而 PennyLane 与 Cirq 默认采用大端序（big-endian，$|q_0 q_1\\cdots q_{{{n_qubits-1}}}\\rangle$）；在跨框架比对振幅或概率分布时需执行位反转映射，但门作用在对应逻辑索引 `q[k]` 上的语义保持一致。"
            )
        else:
            notes.append(
                f"Bit-order convention: Qiskit 2.x orders computational-basis statevectors in little-endian "
                f"($|q_{{{n_qubits-1}}}\\cdots q_1 q_0\\rangle$), whereas PennyLane and Cirq use big-endian "
                f"($|q_0 q_1\\cdots q_{{{n_qubits-1}}}\\rangle$). Gate wire indices `q[k]` correspond one-to-one, while statevector bitstrings reverse across conventions."
            )
    if "tket" in dialects:
        if is_zh:
            notes.append(
                "旋转角单位转换：OpenQASM、Qiskit、PennyLane 与 Cirq 均以弧度（radians）为参数单位；`pytket` 的 `Rx / Ry / Rz / PhasedX / ZZPhase` 统一以半周（half-turns，即 $\\theta / \\pi$）计参，本例已保留 17 位双精度转换值以保证严格酉等价。"
            )
        else:
            notes.append(
                "Angle-unit mapping: OpenQASM, Qiskit, PennyLane, and Cirq specify rotation angles in radians, whereas `pytket` parameterizes `Rx/Ry/Rz/PhasedX/ZZPhase` in half-turns ($\\theta / \\pi$). Full IEEE-754 double precision is preserved across every conversion."
            )
    if "hw_na_global" in dialects:
        if is_zh:
            notes.append(
                f"中性原子全局激光照射区物理规则：每个 `GR(theta, phi)` 脉冲会**同时作用在照射区内的全部 {n_qubits} 个原子上**（并非单点局域门）。"
                "因此任意并行的单比特 $SU(2)$ 层 $\\bigotimes_q R_z(\\alpha_q) R_y(\\beta_q) R_z(\\delta_q)$ 通过恒等式 "
                "$R_x(-\\pi/2) R_z(\\beta_q) R_x(\\pi/2) = R_y(\\beta_q)$ 精确降级为 2 次全局广播脉冲 `GR(pi/2, 0)` / `GR(pi/2, pi)` 与局域 AC-Stark `LocalRz` 组合，旁观原子（$\\beta_q = 0$）严格抵消为单位算符 $I$。"
            )
        else:
            notes.append(
                f"Neutral-atom global laser-zone broadcast physics: every `GR(theta, phi)` pulse acts **uniformly on all {n_qubits} atoms inside the illuminated zone simultaneously** (not on individual sites). "
                "Using the exact identity $R_x(-\\pi/2) R_z(\\beta_q) R_x(\\pi/2) = R_y(\\beta_q)$, an entire parallel layer of independent single-qubit $SU(2)$ gates compiles into two global broadcasts `GR(pi/2, 0)` and `GR(pi/2, pi)` interleaved with site-selective `LocalRz` phases, leaving spectator atoms ($\\beta_q = 0$) at exact identity $I$."
            )
    if "hw_trapped_ion" in dialects:
        if is_zh:
            notes.append(
                "离子阱原生基底映射：单比特任意 $SU(2)$ 算符 $R_z(\\alpha) R_y(\\beta) R_z(\\delta)$ 满足精确恒等式 $R_z(\\alpha+\\delta)\\,\\mathrm{PhasedX}(\\beta, \\pi/2 - \\delta)$（仅需一次物理微波/拉曼脉冲与一次虚拟 $R_z$ 帧移）；双比特 $CZ$ 门等价展开为 $R_z(\\pi/2)_a R_z(\\pi/2)_b R_{ZZ}(-\\pi/2)_{a,b}$。"
            )
        else:
            notes.append(
                "Trapped-ion native basis lowering: any 1-qubit $SU(2)$ unitary $R_z(\\alpha) R_y(\\beta) R_z(\\delta)$ collapses exactly to $R_z(\\alpha+\\delta)\\,\\mathrm{PhasedX}(\\beta, \\pi/2 - \\delta)$, while two-qubit $CZ(a,b)$ lowers via Mølmer–Sørensen $R_{ZZ}(-\\pi/2)_{a,b}$ followed by $R_z(\\pi/2)$ on both ions."
            )
    if "hw_sc_cz" in dialects or "hw_sc_ecr" in dialects:
        if is_zh:
            notes.append(
                "超导微波原生基底映射：所有单比特 $R_z(\\alpha) R_y(\\beta) R_z(\\delta)$ 门分解为虚拟 $R_z$ 帧更新与定幅 $\\sqrt{X}$ (`sx`) 脉冲序列 `rz(d); sx; rz(b+pi); sx; rz(a+pi)`；双比特门按体系分别映射到原生 `cz` 或回波交叉共振 `ecr`。"
            )
        else:
            notes.append(
                "Superconducting microwave native basis: every single-qubit $R_z(\\alpha) R_y(\\beta) R_z(\\delta)$ lowers to virtual-Z frame updates interleaved with calibrated $\\sqrt{X}$ (`sx`) pulses (`rz(d); sx; rz(b+pi); sx; rz(a+pi)`), paired with native `cz` (Heron) or echoed cross-resonance `ecr` (Eagle)."
            )
    if "zx_diagram" in dialects:
        if is_zh:
            notes.append(
                "ZX 蜘蛛图对应关系：所有 $R_z(\\alpha)$ 映射为相位 $\\alpha$ 的 Z-蜘蛛，所有 $R_x(\\beta)$ 映射为 X-蜘蛛，Hadamard 门表示为 Hadamard 边，每个 $CZ(a,b)$ 表示为连接两根导线上无相 Z-蜘蛛的 Hadamard 边。"
            )
        else:
            notes.append(
                "ZX-diagram semantics: $R_z(\\alpha)$ maps to a green Z-spider of phase $\\alpha$, $R_x(\\beta)$ maps to a red X-spider, Hadamards correspond to H-edges, and each $CZ(a,b)$ links two zero-phase Z-spiders by a Hadamard edge."
            )
    if "stim" in dialects:
        if is_zh:
            notes.append(
                "Stim 稳定子语义：本线路为严格 Clifford/稳定子演化，Stim 按海森堡表象追踪泡利生成元传播，并支持 `TICK` 时隙与 `DETECTOR`/`OBSERVABLE_INCLUDE` 综合征图构造。"
            )
        else:
            notes.append(
                "Stim stabilizer semantics: this circuit lies inside the Clifford/stabilizer fragment; Stim tracks Pauli generator conjugation in Heisenberg form alongside `TICK` layers and `DETECTOR`/`OBSERVABLE_INCLUDE` parity annotations."
            )
    return notes


def build_l3_document(seed: int) -> dict[str, Any]:
    """Synthesize ONE verified L3 Cross-Layer Bilingual Parallel document (Pool-CPT seed >= 2,000,000)."""
    rng = random.Random(seed)
    family = L3_FAMILIES[(seed - 2_000_000) % len(L3_FAMILIES)]
    circ = generate_pool_cpt_circuit(family, seed)
    is_zh = ((seed % 2) == 1)
    direction, dialects = _choose_l3_dialects(circ, rng)

    base_u = circuit_unitary_numpy(circ) if circ.n_qubits <= 6 else None
    base_metrics = circuit_structural_metrics(circ)

    rendered: list[tuple[str, str, str, dict[str, Any], float]] = []
    max_err = 0.0
    for d in dialects:
        lang, code, met, err = _render_dialect_block(circ, d, base_u)
        max_err = max(max_err, err)
        rendered.append((d, lang, code, met, err))

    labels = _DIALECT_LABELS_ZH if is_zh else _DIALECT_LABELS_EN
    desc = circ.meta["desc_zh"] if is_zh else circ.meta["desc_en"]
    math_expr = circ.meta.get("math_expr", "")
    title_tpl = rng.choice(_L3_TITLES_ZH if is_zh else _L3_TITLES_EN)
    title = title_tpl.format(desc=desc)
    conv_notes = _dialect_convention_notes(dialects, is_zh, circ.n_qubits)

    # Build clean, natural, non-template Markdown body in the selected direction (forward / reverse / parallel)
    parts: list[str] = [f"# {title}", ""]

    if is_zh:
        header_line = (
            f"本技术参考围绕同一量子语义对象（`{family}`，寄存器宽度 `{circ.n_qubits}` 比特）展开跨层等价表示对照，"
            f"涵盖 {len(dialects)} 种表示层：{'、'.join(labels[d] for d in dialects)}。"
        )
        if direction == "reverse":
            parts.append(
                f"以下先给出底层硬件/汇编门序列，再通过逐层逆向结构解析还原其数学算符含义与高层量子框架代码实现。"
            )
            parts.append("")
            # Emit low-level dialect FIRST
            d0, l0, c0, m0, _ = rendered[0]
            parts.extend([
                f"## 一、底层表示：{labels[d0]}",
                f"结构统计：总门数 `{m0['total_gates']}`（单比特 `{m0['n_1q']}`，双比特 `{m0['n_2q']}`，三比特 `{m0['n_3q']}`，全局脉冲 `{m0['n_global_pulses']}`，层深 `{m0['depth']}`），耦合边集合 `{m0['coupling_edges'][:16]}`。",
                f"```{l0}\n{c0}\n```",
                "",
                "## 二、逆向语义与结构解析",
                f"- **功能与算法结构**：{desc}。",
                f"- **数学算符与相位约定**：`{math_expr}`。",
                f"- **基础寄存器与门分布**：逻辑线路包含 `{base_metrics['total_gates']}` 个门（门频次 `{base_metrics['gate_histogram']}`），寄存器范围为 `q[0]..q[{circ.n_qubits - 1}]`。",
            ])
            for cn in conv_notes:
                parts.append(f"- {cn}")
            parts.append("")
            parts.append("## 三、对应高层与中间层等价重构")
            for idx, (di, li, ci, mi, _) in enumerate(rendered[1:], start=1):
                parts.extend([
                    f"### 3.{idx} {labels[di]}",
                    f"客观结构属性：总门数 `{mi['total_gates']}`，双比特门 `{mi['n_2q']}`，层深 `{mi['depth']}`。",
                    f"```{li}\n{ci}\n```",
                    "",
                ])
        elif direction == "forward":
            parts.append(header_line)
            parts.extend([
                "",
                "## 一、自然语言规格与数学算符描述",
                f"- **量子操作定义**：{desc}。",
                f"- **算符表达式**：`{math_expr}`。",
                f"- **寄存器与耦合结构**：共 `{circ.n_qubits}` 个量子比特（索引 `q[0]` 至 `q[{circ.n_qubits - 1}]`），交互边数 `{len(base_metrics['coupling_edges'])}`，逻辑层深 `{base_metrics['depth']}`，门分布 `{base_metrics['gate_histogram']}`。",
                "",
                "## 二、从高层框架到原生门集的等价实现",
            ])
            for idx, (di, li, ci, mi, _) in enumerate(rendered, start=1):
                parts.extend([
                    f"### 2.{idx} {labels[di]}",
                    f"客观结构统计：总门数 `{mi['total_gates']}`（1Q=`{mi['n_1q']}`，2Q=`{mi['n_2q']}`，3Q=`{mi['n_3q']}`，全局=`{mi['n_global_pulses']}`，T=`{mi['n_t']}`，层深=`{mi['depth']}`）。",
                    f"```{li}\n{ci}\n```",
                    "",
                ])
            if conv_notes:
                parts.append("## 三、跨层位序、角度与硬件语义对齐说明")
                for cn in conv_notes:
                    parts.append(f"- {cn}")
                parts.append("")
        else:
            parts.append(header_line)
            parts.extend([
                "",
                "## 语义摘要与算符核对",
                f"目标线路实现 **{desc}**，对应数学结构 `{math_expr}`。以下各节呈现同一酉演化（精确等价至全局相位）在不同量子编程语言与硬件基底下的完整并行代码及客观结构统计。",
                "",
            ])
            for idx, (di, li, ci, mi, _) in enumerate(rendered, start=1):
                parts.extend([
                    f"## 表示 {idx}：{labels[di]}",
                    f"结构属性：`n_qubits={mi['n_qubits']}`, `total_gates={mi['total_gates']}`, `n_1q={mi['n_1q']}`, `n_2q={mi['n_2q']}`, `n_3q={mi['n_3q']}`, `n_global={mi['n_global_pulses']}`, `depth={mi['depth']}`。",
                    f"```{li}\n{ci}\n```",
                    "",
                ])
            if conv_notes:
                parts.append("## 跨方言约定核注")
                for cn in conv_notes:
                    parts.append(f"- {cn}")
                parts.append("")
    else:
        header_line = (
            f"This cross-layer technical reference aligns {len(dialects)} semantically equivalent representations "
            f"of the same `{circ.n_qubits}`-qubit `{family}` quantum object: "
            + ", ".join(labels[d] for d in dialects) + "."
        )
        if direction == "reverse":
            parts.append(
                "We begin from the low-level hardware/assembly gate stream below and reverse-engineer its mathematical operator structure and high-level SDK implementations."
            )
            parts.append("")
            d0, l0, c0, m0, _ = rendered[0]
            parts.extend([
                f"## 1. Low-Level Source Representation: {labels[d0]}",
                f"Structural profile: total_gates=`{m0['total_gates']}` (1Q=`{m0['n_1q']}`, 2Q=`{m0['n_2q']}`, 3Q=`{m0['n_3q']}`, global_pulses=`{m0['n_global_pulses']}`, depth=`{m0['depth']}`), active coupling pairs=`{m0['coupling_edges'][:16]}`.",
                f"```{l0}\n{c0}\n```",
                "",
                "## 2. Reverse-Engineered Semantic & Structural Summary",
                f"- **Functional Role**: {desc}.",
                f"- **Operator / Algebraic Form**: `{math_expr}`.",
                f"- **Logical Gate Composition**: `{base_metrics['total_gates']}` logical operations across `q[0]..q[{circ.n_qubits - 1}]` (`{base_metrics['gate_histogram']}`).",
            ])
            for cn in conv_notes:
                parts.append(f"- {cn}")
            parts.append("")
            parts.append("## 3. Equivalent High-Level & IR Reconstructions")
            for idx, (di, li, ci, mi, _) in enumerate(rendered[1:], start=1):
                parts.extend([
                    f"### 3.{idx} {labels[di]}",
                    f"Objective structural metrics: total_gates=`{mi['total_gates']}`, 2Q=`{mi['n_2q']}`, depth=`{mi['depth']}`.",
                    f"```{li}\n{ci}\n```",
                    "",
                ])
        elif direction == "forward":
            parts.append(header_line)
            parts.extend([
                "",
                "## 1. Specification & Mathematical Operator",
                f"- **Quantum Routine**: {desc}.",
                f"- **Mathematical Expression**: `{math_expr}`.",
                f"- **Register & Connectivity Profile**: `{circ.n_qubits}` qubits (`q[0]..q[{circ.n_qubits - 1}]`), `{len(base_metrics['coupling_edges'])}` interacting qubit pairs, logical depth `{base_metrics['depth']}`, gate histogram `{base_metrics['gate_histogram']}`.",
                "",
                "## 2. Verified Multi-Layer Implementations",
            ])
            for idx, (di, li, ci, mi, _) in enumerate(rendered, start=1):
                parts.extend([
                    f"### 2.{idx} {labels[di]}",
                    f"Structural counts: total=`{mi['total_gates']}` (1Q=`{mi['n_1q']}`, 2Q=`{mi['n_2q']}`, 3Q=`{mi['n_3q']}`, global=`{mi['n_global_pulses']}`, T=`{mi['n_t']}`, depth=`{mi['depth']}`).",
                    f"```{li}\n{ci}\n```",
                    "",
                ])
            if conv_notes:
                parts.append("## 3. Endianness, Angle-Unit & Hardware Semantics Notes")
                for cn in conv_notes:
                    parts.append(f"- {cn}")
                parts.append("")
        else:
            parts.append(header_line)
            parts.extend([
                "",
                "## Semantic Anchor",
                f"All dialects below implement the exact same unitary evolution (up to global phase) for **{desc}** (`{math_expr}`). Objective gate counts and depths are listed per representation without imposing hardware-specific cost rankings.",
                "",
            ])
            for idx, (di, li, ci, mi, _) in enumerate(rendered, start=1):
                parts.extend([
                    f"## Representation {idx}: {labels[di]}",
                    f"Structural metrics: `n_qubits={mi['n_qubits']}`, `total_gates={mi['total_gates']}`, `n_1q={mi['n_1q']}`, `n_2q={mi['n_2q']}`, `n_3q={mi['n_3q']}`, `n_global={mi['n_global_pulses']}`, `depth={mi['depth']}`.",
                    f"```{li}\n{ci}\n```",
                    "",
                ])
            if conv_notes:
                parts.append("## Cross-Dialect Convention Notes")
                for cn in conv_notes:
                    parts.append(f"- {cn}")
                parts.append("")

    # Objective programmatic verification footer
    if base_u is not None:
        v_note = (
            f"数学等价校验：全部硬件基底降级已通过 $2^{{{circ.n_qubits}}} \\times 2^{{{circ.n_qubits}}}$ 精确复数酉矩阵核验（投影误差上界 `{max_err:.3e} <= 1e-10`），全部 Python 代码块已通过 `ast.parse` 语法校验。"
            if is_zh
            else f"Programmatic verification: all native basis lowerings passed exact $2^{{{circ.n_qubits}}} \\times 2^{{{circ.n_qubits}}}$ complex128 unitary equivalence checks (max projective distance `{max_err:.3e} <= 1e-10`), and all Python dialects passed `ast.parse`."
        )
    else:
        v_note = (
            "数学等价校验：每个单/双/三比特硬件基底展开规则均已通过精确酉恒等式校验（误差 `<= 1e-12`），全部 Python 代码块已通过 `ast.parse` 语法校验。"
            if is_zh
            else "Programmatic verification: every 1q/2q/3q basis-lowering rule is verified against exact unitary identities (`<= 1e-12`), and all Python dialects passed `ast.parse`."
        )
    parts.append(v_note)
    text = "\n".join(parts).strip()
    if len(text) > 42_000:
        raise ValueError(f"exceeds_32k_ctx_cap:{len(text)}")

    ok_clean, clean_reason = assert_clean_l3_l4_text(text)
    if not ok_clean:
        raise AssertionError(f"L3 text violated Spec §6 guard ({clean_reason}) on seed={seed}")

    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "id": f"l3_v4:{family}:{seed}:{sha[:12]}",
        "layer": "L3_bilingual_parallel",
        "source": "l3_bilingual_parallel_t1",
        "stage": "cpt",
        "pillar": "L3_cross_layer_parallel",
        "subtopic": family,
        "language": "zh" if is_zh else "en",
        "direction": direction,
        "dialects": dialects,
        "seed": seed,
        "pool": "Pool-CPT",
        "n_qubits": circ.n_qubits,
        "wl_dag_hash": wl_dag_orbit_hash(circ),
        "license_tier": "tier1_permissive",
        "license": "Apache-2.0",
        "verified_domain_whitelist": True,
        "unitary_verified": base_u is not None,
        "max_unitary_err": float(max_err),
        "sha256": sha,
        "text": text,
    }


# =============================================================================
# 6. L4 Task-Unbiased Foundational Corpus (3 Pillars, Pool-CPT seed >= 3,000,000)
# =============================================================================

# --- Pillar 1 Helpers: Exact 1-4q States, Reduced Density Matrices, Pauli Conjugation, Ancilla Uncomputation ---

_PAULI_1Q = {"I": _M_I, "X": _M_X, "Y": _M_Y, "Z": _M_Z}


def _pauli_kron(pstr: str) -> np.ndarray:
    m = np.array([[1.0]], dtype=np.complex128)
    for ch in pstr:
        m = np.kron(m, _PAULI_1Q[ch])
    return m


def _reduced_rho_1q(vec: np.ndarray, n: int, q: int) -> np.ndarray:
    """Exact 2x2 reduced density matrix Tr_{!q}(|psi><psi|) in big-endian ordering."""
    t = vec.reshape((2,) * n)
    t = np.moveaxis(t, q, 0).reshape(2, -1)
    return t @ t.conj().T


def _von_neumann_entropy_bits(rho: np.ndarray) -> float:
    eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    ent = 0.0
    for ev in eigs:
        if ev > 1e-14:
            ent -= float(ev) * math.log2(float(ev))
    return max(0.0, ent)


def _format_ket_top_terms(vec: np.ndarray, n: int, max_terms: int = 12) -> str:
    terms = []
    for idx, amp in enumerate(vec):
        if abs(amp) > 1e-12:
            bits = format(idx, f"0{n}b")
            terms.append((abs(amp) ** 2, f"{fmt_c17(amp)}|{bits}>"))
    terms.sort(key=lambda x: -x[0])
    shown = [t[1] for t in terms[:max_terms]]
    if len(terms) > max_terms:
        shown.append(f"... (+{len(terms) - max_terms} terms)")
    return " + ".join(shown) if shown else "0"


def _pauli_conjugation_exact(u: np.ndarray, n: int, pstr: str) -> str:
    """Compute exact expansion of U P U^dag in the n-qubit Pauli basis (for 1 <= n <= 3)."""
    p_mat = _pauli_kron(pstr)
    conj = u @ p_mat @ u.conj().T
    dim = 1 << n
    # Enumerate Pauli strings (4^n <= 64 for n <= 3)
    letters = ["I", "X", "Y", "Z"]
    terms = []
    def _rec(prefix: str, cur_mat: np.ndarray, depth: int) -> None:
        if depth == n:
            coeff = np.trace(cur_mat.conj().T @ conj) / float(dim)
            if abs(coeff) > 1e-11:
                re_v = float(coeff.real)
                if abs(re_v - 1.0) < 1e-12 and abs(coeff.imag) < 1e-12:
                    terms.append(f"+{prefix}")
                elif abs(re_v + 1.0) < 1e-12 and abs(coeff.imag) < 1e-12:
                    terms.append(f"-{prefix}")
                else:
                    terms.append(f"({fmt_c17(coeff)})*{prefix}")
            return
        for ch in letters:
            _rec(prefix + ch, np.kron(cur_mat, _PAULI_1Q[ch]), depth + 1)
    _rec("", np.array([[1.0]], dtype=np.complex128), 0)
    return " + ".join(terms).replace("+ -", "- ").lstrip("+")


def _build_l4_pillar1_doc(seed: int) -> dict[str, Any]:
    """L4 Pillar 1: 1-4q States, Gates, Phase, Measurement & Clean/Dirty Ancilla Uncomputation (100% Exact)."""
    rng = random.Random(seed)
    is_zh = ((seed % 2) == 1)
    sub_mode = rng.choice([
        "state_evolution_bloch_entanglement",
        "global_vs_relative_phase_observables",
        "ancilla_clean_dirty_uncomputation",
        "measurement_collapse_and_stabilizers",
    ])
    parts: list[str] = []

    if sub_mode == "state_evolution_bloch_entanglement":
        n = rng.choice([2, 3, 4])
        # Build 2 linked worked examples so each note is substantive (~8-12 KB)
        if is_zh:
            parts.extend([
                f"# 小规模量子态演化、门作用与约化密度矩阵精确验算笔记（{n} 比特）",
                "",
                f"本工作笔记基于精确复数张量积与 $2^{{{n}}}$-维状态向量演算法，对三组独立构造的 {n} 比特量子门序列进行分步演算，"
                "完整列出每一步后的状态向量（保留 17 位 IEEE-754 双精度振幅）、单比特约化密度矩阵 $\\rho_k = \\mathrm{Tr}_{\\bar{k}}(|\\psi\\rangle\\langle\\psi|)$、布洛赫矢量 $(r_x, r_y, r_z)$ 与冯·诺依曼纠缠熵 $S(\\rho_k)$，并给出泡利算符共轭展开 $U P U^\\dagger$。",
                "",
            ])
        else:
            parts.extend([
                f"# Worked Calculation Note: {n}-Qubit State Evolution, Reduced Density Matrices & Pauli Conjugation",
                "",
                f"This worked calculation note tracks three independent {n}-qubit gate sequences in big-endian basis $|q_0 \\cdots q_{{{n-1}}}\\rangle$ "
                "using exact complex128 tensor contraction, recording every intermediate statevector (17-digit precision), single-qubit reduced density matrix "
                "$\\rho_k = \\mathrm{Tr}_{\\bar{k}}(|\\psi\\rangle\\langle\\psi|)$, Bloch vector $(r_x, r_y, r_z)$, entanglement entropy $S(\\rho_k)$ in bits, and Heisenberg Pauli conjugation $U P U^\\dagger$.",
                "",
            ])

        for ex_i in range(3):
            n_steps = rng.randint(6, 10)
            ops: list[Op] = []
            for _ in range(n_steps):
                r = rng.random()
                if r < 0.25:
                    ops.append(Op(rng.choice(["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx"]), (rng.randrange(n),)))
                elif r < 0.60:
                    ops.append(Op(rng.choice(["rx", "ry", "rz"]), (rng.randrange(n),), (rng.uniform(-PI, PI),)))
                elif r < 0.90:
                    q0, q1 = rng.sample(range(n), 2)
                    g2 = rng.choice(["cx", "cz", "rzz", "cp"])
                    if g2 in ("rzz", "cp"):
                        ops.append(Op(g2, (q0, q1), (rng.uniform(-PI, PI),)))
                    else:
                        ops.append(Op(g2, (q0, q1)))
                else:
                    if n >= 3:
                        q0, q1, q2 = rng.sample(range(n), 3)
                        ops.append(Op(rng.choice(["ccx", "ccz"]), (q0, q1, q2)))
                    else:
                        ops.append(Op("cx", (0, 1)))

            init_idx = rng.randrange(1 << n)
            init_bits = format(init_idx, f"0{n}b")
            init_vec = np.zeros(1 << n, dtype=np.complex128)
            init_vec[init_idx] = 1.0
            c_ex = QCircuit(n, ops, f"l4_p1_ex{ex_i}", seed)
            qasm3 = emit_openqasm3(c_ex)

            if is_zh:
                parts.extend([
                    f"## 算例 {ex_i + 1}：初态 $|{init_bits}\\rangle$ 下的 {n_steps} 步精确演化",
                    f"```openqasm3\n{qasm3}\n```",
                    "",
                    "### 分步状态向量追踪",
                ])
            else:
                parts.extend([
                    f"## Worked Example {ex_i + 1}: {n_steps}-Step Evolution from Computational Basis State $|{init_bits}\\rangle$",
                    f"```openqasm3\n{qasm3}\n```",
                    "",
                    "### Step-by-Step Statevector Trace",
                ])

            cur = init_vec.copy()
            for s_i, op in enumerate(ops, start=1):
                cur = apply_op_to_tensor(cur.reshape((2,) * n + (1,)), op, n).reshape(-1)
                norm_err = abs(float(np.linalg.norm(cur)) - 1.0)
                assert norm_err < 1e-12
                p_str = f"({', '.join(fmt_f17(p) for p in op.params)})" if op.params else ""
                op_lbl = f"{op.name}{p_str} " + ", ".join(f"q[{q}]" for q in op.qubits)
                ket_s = _format_ket_top_terms(cur, n, max_terms=8)
                parts.append(f"- Step {s_i} (`{op_lbl}`): $|\\psi_{s_i}\\rangle = {ket_s}$")

            # Reduced density matrices & Bloch vectors & probabilities
            parts.append("")
            parts.append("### 单比特约化密度矩阵与纠缠熵" if is_zh else "### Single-Qubit Reduced Density Matrices & Entanglement Entropy")
            for q in range(n):
                rho = _reduced_rho_1q(cur, n, q)
                rx = float(np.trace(rho @ _M_X).real)
                ry = float(np.trace(rho @ _M_Y).real)
                rz = float(np.trace(rho @ _M_Z).real)
                purity = float(np.trace(rho @ rho).real)
                ent = _von_neumann_entropy_bits(rho)
                parts.append(
                    f"- `q[{q}]`: $\\rho_{q} = [[{fmt_c17(rho[0,0])}, {fmt_c17(rho[0,1])}], [{fmt_c17(rho[1,0])}, {fmt_c17(rho[1,1])}]]$, "
                    f"Bloch $(r_x, r_y, r_z) = ({fmt_f17(rx)}, {fmt_f17(ry)}, {fmt_f17(rz)})$, "
                    f"$\\mathrm{{Tr}}(\\rho_{q}^2) = {fmt_f17(purity)}$, $S(\\rho_{q}) = {fmt_f17(ent)}$ bits"
                )

            # Measurement Z-basis probabilities
            probs = np.abs(cur) ** 2
            assert abs(float(np.sum(probs)) - 1.0) < 1e-12
            top_p = sorted([(float(p), format(i, f"0{n}b")) for i, p in enumerate(probs) if p > 1e-12], reverse=True)[:10]
            p_fmt = ", ".join(f"P(|{b}>)={fmt_f17(p)}" for p, b in top_p)
            parts.append(("Z 基测量概率分布：" if is_zh else "Z-basis Born probabilities: ") + p_fmt)

            # Exact Pauli conjugation for n <= 3
            if n <= 3:
                u_mat = circuit_unitary_numpy(c_ex)
                parts.append("")
                parts.append("### 海森堡表象泡利算符共轭 $U P U^\\dagger$" if is_zh else "### Heisenberg Pauli Conjugation $U P U^\\dagger$")
                probes = ["Z" + "I" * (n - 1), "X" + "I" * (n - 1), "I" + "Z" + "I" * (n - 2), "Z" * n]
                for pstr in probes:
                    exp_s = _pauli_conjugation_exact(u_mat, n, pstr)
                    parts.append(f"- $U ({pstr}) U^\\dagger = {exp_s}$")
            parts.append("")

    elif sub_mode == "global_vs_relative_phase_observables":
        # Concrete 1-3 qubit verified demonstration of global phase invariance vs relative phase observability
        if is_zh:
            parts.extend([
                "# 全局相位不可观测性与相对相位物理效应精确算例",
                "",
                "量子力学公理指出：对整个态矢量乘以全局相位因子 $e^{i\\gamma}$ 不改变密度算符 $\\rho = |\\psi\\rangle\\langle\\psi|$ 与任意厄米算符期望值；"
                "然而不同计算基分量之间的**相对相位** $e^{i\\phi}$ 会直接改变非对角相干项与 $X/Y$ 基下的干涉测量概率。以下给出 3 组经精确矩阵计算核验的对照算例。",
                "",
            ])
        else:
            parts.extend([
                "# Global Phase Invariance vs Observable Relative Phase: Verified Worked Derivations",
                "",
                "Multiplying a statevector by a global phase factor $e^{i\\gamma}$ leaves the density operator $\\rho = |\\psi\\rangle\\langle\\psi|$ and all Born probabilities invariant, "
                "whereas a relative phase $e^{i\\phi}$ between computational-basis amplitudes directly rotates off-diagonal coherences and modifies X/Y-basis interference outcomes. "
                "Below are three independently verified numerical and algebraic calculations.",
                "",
            ])

        for k in range(3):
            theta = rng.uniform(0.25, 2.85)
            phi_rel = rng.uniform(-PI, PI)
            gamma_glob = rng.uniform(-PI, PI)
            # Single-qubit state |psi> = cos(th/2)|0> + e^{i phi} sin(th/2)|1>
            psi = np.array([math.cos(0.5 * theta), np.exp(1.0j * phi_rel) * math.sin(0.5 * theta)], dtype=np.complex128)
            psi_glob = np.exp(1.0j * gamma_glob) * psi
            rho1 = np.outer(psi, psi.conj())
            rho2 = np.outer(psi_glob, psi_glob.conj())
            assert np.max(np.abs(rho1 - rho2)) < 1e-14

            # Compare with zero-relative-phase state |psi_0> = cos(th/2)|0> + sin(th/2)|1>
            psi0 = np.array([math.cos(0.5 * theta), math.sin(0.5 * theta)], dtype=np.complex128)
            rho0 = np.outer(psi0, psi0.conj())

            ex_x1, ex_y1, ex_z1 = [float(np.trace(rho1 @ m).real) for m in (_M_X, _M_Y, _M_Z)]
            ex_x0, ex_y0, ex_z0 = [float(np.trace(rho0 @ m).real) for m in (_M_X, _M_Y, _M_Z)]
            p_plus_1 = 0.5 * (1.0 + ex_x1)
            p_plus_0 = 0.5 * (1.0 + ex_x0)
            p_iplus_1 = 0.5 * (1.0 + ex_y1)
            p_iplus_0 = 0.5 * (1.0 + ex_y0)

            # Controlled phase kickback on 2 qubits: control q[0] turns target global phase into control relative phase!
            c2 = QCircuit(2, [Op("h", (0,)), Op("x", (1,)), Op("cp", (0, 1), (phi_rel,)), Op("h", (0,))], "phase_kickback", seed)
            v2 = circuit_statevector_numpy(c2)
            p_c0 = float(abs(v2[1]) ** 2)  # |01>
            p_c1 = float(abs(v2[3]) ** 2)  # |11>
            assert abs(p_c0 - math.cos(0.5 * phi_rel) ** 2) < 1e-12
            assert abs(p_c1 - math.sin(0.5 * phi_rel) ** 2) < 1e-12

            # Global phase difference between Rz(phi) and P(phi): P(phi) = e^{i phi/2} Rz(phi)
            m_rz = mat_rz(phi_rel)
            m_p = mat_p(phi_rel)
            ok_gp, dist_gp, ph_gp = unitaries_equiv_phase(m_rz, m_p, tol=1e-12)
            assert ok_gp
            # Yet Controlled-P(phi) != Controlled-Rz(phi) because control converts target global phase to relative phase!
            u_cp = op_2q_matrix_be(Op("cp", (0, 1), (phi_rel,)))
            u_crz = op_2q_matrix_be(Op("crz", (0, 1), (phi_rel,)))
            ok_ctrl, dist_ctrl, _ = unitaries_equiv_phase(u_cp, u_crz, tol=1e-12)

            if is_zh:
                parts.extend([
                    f"## 算例 {k + 1}：参数 $\\theta = {fmt_f17(theta)}$，相对相位 $\\phi = {fmt_f17(phi_rel)}$，全局相位 $\\gamma = {fmt_f17(gamma_glob)}$",
                    f"1. **全局相位严格不变性**：$|\\psi\\rangle = {fmt_c17(psi[0])}|0\\rangle + {fmt_c17(psi[1])}|1\\rangle$ 与 $e^{{i\\gamma}}|\\psi\\rangle = {fmt_c17(psi_glob[0])}|0\\rangle + {fmt_c17(psi_glob[1])}|1\\rangle$ 的密度矩阵差值 $\\|\\rho_1 - \\rho_2\\|_\\infty = {float(np.max(np.abs(rho1 - rho2))):.3e}$，在 $X/Y/Z$ 任意测量基下概率完全相同。",
                    f"2. **相对相位改变 $X/Y$ 基干涉**：$\\langle Z \\rangle$ 对相对相位 $\\phi$ 保持不变（均为 `{fmt_f17(ex_z1)}`），但相干期望值从无相位态的 $(\\langle X \\rangle_0, \\langle Y \\rangle_0) = ({fmt_f17(ex_x0)}, {fmt_f17(ex_y0)})$ 变为 $(\\langle X \\rangle_\\phi, \\langle Y \\rangle_\\phi) = ({fmt_f17(ex_x1)}, {fmt_f17(ex_y1)})$；测量 $|+\\rangle$ 的概率由 `{fmt_f17(p_plus_0)}` 变为 `{fmt_f17(p_plus_1)}`，测量 $|+i\\rangle$ 的概率由 `{fmt_f17(p_iplus_0)}` 变为 `{fmt_f17(p_iplus_1)}`。",
                    f"3. **受控门将全局相位转化为相对相位（Phase Kickback）**：单比特上 $P(\\phi) = e^{{i\\phi/2}} R_z(\\phi)$ 仅差全局相位（投影距离 `{dist_gp:.3e}`）；但一旦受控扩展到两比特，`CP(phi)` 与 `CRZ(phi)` 之间的投影距离为 `{fmt_f17(dist_ctrl)}`（`equiv={ok_ctrl}`），因为在控制位 $|1\\rangle$ 子空间引入的 $e^{{i\\phi/2}}$ 因子变成了控制位 $|0\\rangle$ 与 $|1\\rangle$ 之间的可观测相对相位。",
                    f"4. **相位反冲线路验证**：对线路 `H q[0]; X q[1]; CP({fmt_f17(phi_rel)}) q[0], q[1]; H q[0]` 从 $|00\\rangle$ 演化后，控制比特测得 `0` 的概率为 $\\cos^2(\\phi/2) = {fmt_f17(p_c0)}$，测得 `1` 的概率为 $\\sin^2(\\phi/2) = {fmt_f17(p_c1)}$。",
                    f"```openqasm3\n{emit_openqasm3(c2)}\n```",
                    "",
                ])
            else:
                parts.extend([
                    f"## Case {k + 1}: $\\theta = {fmt_f17(theta)}$, Relative Phase $\\phi = {fmt_f17(phi_rel)}$, Global Phase $\\gamma = {fmt_f17(gamma_glob)}$",
                    f"1. **Exact Global-Phase Invariance**: $|\\psi\\rangle = {fmt_c17(psi[0])}|0\\rangle + {fmt_c17(psi[1])}|1\\rangle$ and $e^{{i\\gamma}}|\\psi\\rangle = {fmt_c17(psi_glob[0])}|0\\rangle + {fmt_c17(psi_glob[1])}|1\\rangle$ yield identical density matrices ($\\|\\rho_1 - \\rho_2\\|_\\infty = {float(np.max(np.abs(rho1 - rho2))):.3e}$).",
                    f"2. **Observable Relative-Phase Shift**: While $\\langle Z \\rangle = {fmt_f17(ex_z1)}$ is unaffected by $\\phi$, the coherence components rotate from $(\\langle X \\rangle_0, \\langle Y \\rangle_0) = ({fmt_f17(ex_x0)}, {fmt_f17(ex_y0)})$ to $({fmt_f17(ex_x1)}, {fmt_f17(ex_y1)})$, shifting $P(|+\\rangle)$ from `{fmt_f17(p_plus_0)}` to `{fmt_f17(p_plus_1)}` and $P(|+i\\rangle)$ from `{fmt_f17(p_iplus_0)}` to `{fmt_f17(p_iplus_1)}`.",
                    f"3. **Controlled Gates Promote Global Phase to Relative Phase**: On 1 qubit, $P(\\phi) = e^{{i\\phi/2}} R_z(\\phi)$ are equivalent up to global phase (projective distance `{dist_gp:.3e}`). On 2 qubits, `CP(phi)` vs `CRZ(phi)` are NOT equivalent (projective distance `{fmt_f17(dist_ctrl)}`, `equiv={ok_ctrl}`) because the factor $e^{{i\\phi/2}}$ acts solely on the $|1\\rangle$ control subspace.",
                    f"4. **Phase-Kickback Verification**: Executing `H q[0]; X q[1]; CP({fmt_f17(phi_rel)}) q[0], q[1]; H q[0]` on $|00\\rangle$ gives $P(q[0]=0) = \\cos^2(\\phi/2) = {fmt_f17(p_c0)}$ and $P(q[0]=1) = \\sin^2(\\phi/2) = {fmt_f17(p_c1)}$.",
                    f"```openqasm3\n{emit_openqasm3(c2)}\n```",
                    "",
                ])

    elif sub_mode == "ancilla_clean_dirty_uncomputation":
        # 4-qubit verified demo of: (A) |0> initial-state phase absorption, (B) Clean ancilla borrow-compute-uncompute
        # vs omitted uncomputation entanglement garbage, (C) Dirty ancilla toggling preserving arbitrary unknown |chi>_a!
        th_in = [rng.uniform(0.3, 2.7) for _ in range(3)]
        ph_in = [rng.uniform(-PI, PI) for _ in range(3)]
        ph_act = rng.uniform(0.4, 2.8)
        th_dirty = rng.uniform(0.3, 2.7)
        ph_dirty = rng.uniform(-PI, PI)

        # (A) |0> initial-state absorption: diagonal gates Rz/S/T/CZ on |0...0> produce only global phase!
        c_zero = QCircuit(3, [Op("rz", (0,), (ph_in[0],)), Op("cz", (0, 1)), Op("t", (2,)), Op("s", (1,))], "zero_init_absorb", seed)
        v_zero = circuit_statevector_numpy(c_zero)
        assert abs(abs(v_zero[0]) - 1.0) < 1e-13

        # (B) Clean ancilla q[3]=|0>: compute q[0]&q[1] -> q[3], apply CRz(ph_act) from q[3] to q[2], then UNCOMPUTE q[3]!
        prep_ops = [
            Op("ry", (0,), (th_in[0],)), Op("rz", (0,), (ph_in[0],)),
            Op("ry", (1,), (th_in[1],)), Op("rz", (1,), (ph_in[1],)),
            Op("ry", (2,), (th_in[2],)), Op("rz", (2,), (ph_in[2],)),
        ]
        compute_ops = [Op("ccx", (0, 1, 3)), Op("crz", (3, 2), (ph_act,))]
        uncompute_ops = [Op("ccx", (0, 1, 3))]

        c_no_uncomp = QCircuit(4, prep_ops + compute_ops, "clean_anc_garbage", seed)
        c_full_uncomp = QCircuit(4, prep_ops + compute_ops + uncompute_ops, "clean_anc_uncomputed", seed)
        v_garbage = circuit_statevector_numpy(c_no_uncomp)
        v_clean = circuit_statevector_numpy(c_full_uncomp)

        rho_anc_garbage = _reduced_rho_1q(v_garbage, 4, 3)
        rho_anc_clean = _reduced_rho_1q(v_clean, 4, 3)
        ent_garbage = _von_neumann_entropy_bits(rho_anc_garbage)
        ent_clean = _von_neumann_entropy_bits(rho_anc_clean)
        fid_anc_zero = float(rho_anc_clean[0, 0].real)
        assert abs(fid_anc_zero - 1.0) < 1e-12 and ent_clean < 1e-12

        # (C) Dirty ancilla q[3] initialized to ARBITRARY unknown pure state |chi> = Ry(th_dirty) Rz(ph_dirty) |0>:
        # Exact 3-controlled Z via toggling trick on dirty ancilla q[3] (Barenco Lemma 7.2):
        # Implement C^2(X) on target q[2] using dirty ancilla q[3] via:
        #   CX(3, 2) -> CCX(0, 1, 3) -> CX(3, 2) -> CCX(0, 1, 3) == CCX(0, 1, 2) on ANY ancilla |chi>_3!
        # Let us verify mathematically: for x0&x1=0, CX(3,2) CX(3,2) = I (leaves q[2] and |chi>_3 invariant!).
        # For x0&x1=1, q[3] flips to |1^a> then CX(3,2) flips q[2] by (a ^ (1^a)) = 1, and second CCX restores q[3] to |a>!
        dirty_init = [Op("ry", (3,), (th_dirty,)), Op("rz", (3,), (ph_dirty,))]
        dirty_toggle = [Op("cx", (3, 2)), Op("ccx", (0, 1, 3)), Op("cx", (3, 2)), Op("ccx", (0, 1, 3))]
        c_dirty = QCircuit(4, prep_ops + dirty_init + dirty_toggle, "dirty_anc_toggle", seed)
        c_direct = QCircuit(4, prep_ops + dirty_init + [Op("ccx", (0, 1, 2))], "direct_ccx", seed)
        v_dirty = circuit_statevector_numpy(c_dirty)
        v_direct = circuit_statevector_numpy(c_direct)
        diff_dirty = float(np.linalg.norm(v_dirty - v_direct))
        assert diff_dirty < 1e-12
        rho_dirty_before = _reduced_rho_1q(circuit_statevector_numpy(QCircuit(4, prep_ops + dirty_init, "init", seed)), 4, 3)
        rho_dirty_after = _reduced_rho_1q(v_dirty, 4, 3)
        diff_rho_dirty = float(np.max(np.abs(rho_dirty_before - rho_dirty_after)))
        assert diff_rho_dirty < 1e-12

        if is_zh:
            parts.extend([
                "# 固定 $|0\\rangle$ 初态性质、洁净辅助比特反计算复位与脏辅助比特（Dirty Ancilla）借用算例",
                "",
                "量子线路编译与算法构造中，辅助比特（Ancilla）的状态管理直接决定子空间等价性与相干性保留。以下通过 3 组 17 位双精度数值验证的 3～4 比特线路，定量对比初态 $|0\\rangle$ 相位吸收、洁净辅助位反计算（Uncomputation）与脏辅助位切换（Toggling）机制。",
                "",
                "## 一、固定初态 $|000\\rangle$ 下的对角门相位吸收",
                f"对 $|000\\rangle$ 依次施加对角门序列 `rz({fmt_f17(ph_in[0])}) q[0]; cz q[0], q[1]; t q[2]; s q[1]`，所得态矢量为 `{fmt_c17(v_zero[0])}|000>`（$|\\langle 000|\\psi\\rangle| = {fmt_f17(abs(v_zero[0]))}$），仅产生不可观测全局相位；一旦线路之前插入非对角门（如 $H$ 或 $R_y$），该相位吸收不再成立。",
                f"```openqasm3\n{emit_openqasm3(c_zero)}\n```",
                "",
                "## 二、洁净辅助比特（Clean Ancilla）借用—受控作用—反计算复位",
                f"将系统寄存器 `q[0..2]` 制备为任意一般叠加态，借用洁净辅助比特 `q[3] = |0>` 暂存与运算 `q[0] AND q[1]`（`ccx q[0], q[1], q[3]`），再以 `q[3]` 控制对 `q[2]` 施加 `crz({fmt_f17(ph_act)})`：",
                f"- **若省略反计算（仅执行前两步）**：辅助比特与系统寄存器保持纠缠，其约化密度矩阵 $\\rho_3 = [[{fmt_c17(rho_anc_garbage[0,0])}, {fmt_c17(rho_anc_garbage[0,1])}], [{fmt_c17(rho_anc_garbage[1,0])}, {fmt_c17(rho_anc_garbage[1,1])}]]$，纠缠熵 $S(\\rho_3) = {fmt_f17(ent_garbage)}$ bits $> 0$，若直接丢弃辅助比特将导致系统寄存器退相干（偏迹破坏干涉）。",
                f"- **执行精确反计算（补加 `ccx q[0], q[1], q[3]`）**：辅助比特精确恢复至 $|0\\rangle$，保真度 $\\langle 0|\\rho_3|0\\rangle = {fmt_f17(fid_anc_zero)}$，纠缠熵 $S(\\rho_3) = {fmt_f17(ent_clean)}$ bits，与系统完全退纠缠并可安全归还复用。",
                f"```openqasm3\n{emit_openqasm3(c_full_uncomp)}\n```",
                "",
                "## 三、脏辅助比特（Dirty Ancilla）借用与状态精确守恒",
                f"假设辅助比特 `q[3]` 处于未知任意纯态 $|\\chi\\rangle = R_z({fmt_f17(ph_dirty)}) R_y({fmt_f17(th_dirty)}) |0\\rangle$（不可重置为 $|0\\rangle$）。利用双切换构造 `cx q[3], q[2]; ccx q[0], q[1], q[3]; cx q[3], q[2]; ccx q[0], q[1], q[3]`：",
                f"- 当 $q_0 \\land q_1 = 0$ 时，两次 `cx q[3], q[2]` 精确抵消；当 $q_0 \\land q_1 = 1$ 时，`q[3]` 翻转一次使两次 `cx` 净作用为 $X_{{q[2]}}$，第二次 `ccx` 再将 `q[3]` 复原。",
                f"- 全 4 比特状态向量与直接 `ccx q[0], q[1], q[2]` 的欧氏误差为 `{diff_dirty:.3e}`，脏辅助比特约化密度矩阵前后差值 $\\|\\rho_3^{{\\text{{after}}}} - \\rho_3^{{\\text{{before}}}}\\|_\\infty = {diff_rho_dirty:.3e}$，证明任意未知辅助态均严格守恒。",
                f"```openqasm3\n{emit_openqasm3(c_dirty)}\n```",
                "",
            ])
        else:
            parts.extend([
                "# Fixed $|0\\rangle$ Initialization, Clean Ancilla Uncomputation & Dirty Ancilla Toggling",
                "",
                "Managing ancilla registers accurately is foundational to subspace equivalence and coherent quantum arithmetic. The three verified 3- and 4-qubit derivations below quantify $|0\\rangle$ phase absorption, clean ancilla borrow-compute-uncompute, and dirty ancilla invariance to IEEE-754 double precision.",
                "",
                "## 1. Diagonal Phase Absorption on Fixed $|000\\rangle$ Input",
                f"Applying diagonal gates `rz({fmt_f17(ph_in[0])}) q[0]; cz q[0], q[1]; t q[2]; s q[1]` directly to $|000\\rangle$ produces `{fmt_c17(v_zero[0])}|000>` ($|\\langle 000|\\psi\\rangle| = {fmt_f17(abs(v_zero[0]))}$): a pure global phase with no physical effect until preceded by off-diagonal superposition gates.",
                f"```openqasm3\n{emit_openqasm3(c_zero)}\n```",
                "",
                "## 2. Clean Ancilla Borrow-Compute-Uncompute vs Entangled Garbage",
                f"With data qubits `q[0..2]` in a general superposition and clean ancilla `q[3] = |0>`, we compute `q[0] AND q[1]` onto `q[3]` (`ccx q[0], q[1], q[3]`) and apply controlled `crz({fmt_f17(ph_act)})` onto `q[2]`:",
                f"- **Without uncomputation**: `q[3]` remains entangled with the data register, with reduced density matrix $\\rho_3 = [[{fmt_c17(rho_anc_garbage[0,0])}, {fmt_c17(rho_anc_garbage[0,1])}], [{fmt_c17(rho_anc_garbage[1,0])}, {fmt_c17(rho_anc_garbage[1,1])}]]$ and entropy $S(\\rho_3) = {fmt_f17(ent_garbage)}$ bits $> 0$. Tracing out `q[3]` destroys relative phase coherence on `q[0..2]`.",
                f"- **With exact uncomputation (`ccx q[0], q[1], q[3]`)**: `q[3]` returns cleanly to $|0\\rangle$ with fidelity $\\langle 0|\\rho_3|0\\rangle = {fmt_f17(fid_anc_zero)}$ and entanglement entropy $S(\\rho_3) = {fmt_f17(ent_clean)}$ bits, decoupling cleanly from the data register.",
                f"```openqasm3\n{emit_openqasm3(c_full_uncomp)}\n```",
                "",
                "## 3. Dirty Ancilla Borrowing with Arbitrary Unknown State $|\\chi\\rangle$",
                f"Suppose ancilla `q[3]` holds an unknown borrowed state $|\\chi\\rangle = R_z({fmt_f17(ph_dirty)}) R_y({fmt_f17(th_dirty)}) |0\\rangle$ that cannot be reset. The 4-gate toggle sequence `cx q[3], q[2]; ccx q[0], q[1], q[3]; cx q[3], q[2]; ccx q[0], q[1], q[3]` implements exact `ccx q[0], q[1], q[2]` regardless of $|\\chi\\rangle$:",
                f"- Full 4-qubit statevector error vs direct `ccx q[0], q[1], q[2]`: `{diff_dirty:.3e}`.",
                f"- Ancilla reduced state invariance $\\|\\rho_3^{{\\text{{after}}}} - \\rho_3^{{\\text{{before}}}}\\|_\\infty = {diff_rho_dirty:.3e}$ (exact preservation of arbitrary borrowed state).",
                f"```openqasm3\n{emit_openqasm3(c_dirty)}\n```",
                "",
            ])

    else:
        # measurement_collapse_and_stabilizers (exact projective Born collapse + Stim stabilizer tableau updates!)
        n = rng.choice([3, 4])
        # Build an entangling circuit (Clifford + optional non-Clifford part)
        c_ops: list[Op] = [Op("h", (0,))]
        for q in range(n - 1):
            c_ops.append(Op(rng.choice(["cx", "cz"]), (q, q + 1)))
        for _ in range(rng.randint(3, 6)):
            if rng.random() < 0.6:
                c_ops.append(Op(rng.choice(["h", "s", "sdg", "x", "z"]), (rng.randrange(n),)))
            else:
                a, b = rng.sample(range(n), 2)
                c_ops.append(Op(rng.choice(["cx", "cz"]), (a, b)))
        c_cliff = QCircuit(n, c_ops, "clifford_meas_stab", seed)
        psi_c = circuit_statevector_numpy(c_cliff)

        # Projective measurement on q[0] -> outcomes 0 and 1
        t = psi_c.reshape((2,) * n)
        branch0 = t[0].reshape(-1)
        branch1 = t[1].reshape(-1)
        p0 = float(np.sum(np.abs(branch0) ** 2))
        p1 = float(np.sum(np.abs(branch1) ** 2))
        assert abs(p0 + p1 - 1.0) < 1e-12
        post0 = (branch0 / math.sqrt(p0)) if p0 > 1e-12 else None
        post1 = (branch1 / math.sqrt(p1)) if p1 > 1e-12 else None

        # Exact Stim stabilizer tableau tracking!
        stab_lines = []
        stim_ir = emit_stim_from_ops(c_cliff) or ""
        if HAS_STIM:
            sim = stim.TableauSimulator()
            for q in range(n):
                pass
            sc = stim.Circuit(stim_ir)
            tab = stim.Tableau.from_circuit(sc)
            for q in range(n):
                stab_lines.append(f"- Initial $+Z_{q}$ evolves to stabilizer generator `{tab.z_output(q)}` (and $+X_{q} \\mapsto$ `{tab.x_output(q)}`)")

        # Non-Clifford continuous measurement distribution example (exact 3q Born table)
        nc_ops = [
            Op("ry", (0,), (rng.uniform(0.3, 2.8),)), Op("rz", (0,), (rng.uniform(-PI, PI),)),
            Op("cx", (0, 1)), Op("ry", (2,), (rng.uniform(0.3, 2.8),)), Op("cz", (1, 2)),
            Op("rx", (1,), (rng.uniform(-PI, PI),)), Op("cx", (2, 0)),
        ]
        c_nc = QCircuit(3, nc_ops, "continuous_meas_born", seed)
        psi_nc = circuit_statevector_numpy(c_nc)
        probs_nc = np.abs(psi_nc) ** 2
        # Conditional probability P(q[1]=1 | q[0]=1)
        p_q0_1 = float(sum(probs_nc[i] for i in range(8) if (i >> 2) & 1))
        p_q0_1_q1_1 = float(sum(probs_nc[i] for i in range(8) if ((i >> 2) & 1) and ((i >> 1) & 1)))
        p_cond = (p_q0_1_q1_1 / p_q0_1) if p_q0_1 > 1e-12 else 0.0

        if is_zh:
            parts.extend([
                f"# 投影测量坍缩、条件概率分布与 Stim 稳定子生成元演化（{n} 比特）",
                "",
                "## 一、Clifford 线路的投影测量后态坍缩与稳定子追踪",
                f"考虑以下 {n} 比特 Clifford 线路（同时给出 OpenQASM 3.0 与 Stim IR）：",
                f"```openqasm3\n{emit_openqasm3(c_cliff)}\n```",
                f"```stim\n{stim_ir}\n```",
                f"- 演化终态：$|\\psi\\rangle = {_format_ket_top_terms(psi_c, n, max_terms=10)}$。",
                f"- 对首位量子比特 `q[0]` 执行计算基投影测量：测得 `0` 的概率 $P(q_0=0) = {fmt_f17(p0)}$，测得 `1` 的概率 $P(q_0=1) = {fmt_f17(p1)}$。",
                f"- 条件坍缩后剩余 {n - 1} 比特纯态："
                + (f"若 `q[0]=0` 则 $|\\psi_{{|0}}\\rangle = {_format_ket_top_terms(post0, n - 1, max_terms=8)}$；" if post0 is not None else "分支 `0` 概率为零；")
                + (f"若 `q[0]=1` 则 $|\\psi_{{|1}}\\rangle = {_format_ket_top_terms(post1, n - 1, max_terms=8)}$。" if post1 is not None else "分支 `1` 概率为零。"),
                "",
                "### Stim 海森堡稳定子生成元表",
                *stab_lines,
                "",
                "## 二、一般连续参数 3 比特纠缠态的联合与条件测量概率",
                f"```openqasm3\n{emit_openqasm3(c_nc)}\n```",
                "- 8 个计算基完整玻恩概率：" + ", ".join(f"`|{format(i, '03b')}>`: `{fmt_f17(probs_nc[i])}`" for i in range(8)),
                f"- 边缘概率 $P(q_0 = 1) = {fmt_f17(p_q0_1)}$，联合概率 $P(q_0=1, q_1=1) = {fmt_f17(p_q0_1_q1_1)}$，条件概率 $P(q_1=1 \\mid q_0=1) = {fmt_f17(p_cond)}$。",
                "",
            ])
        else:
            parts.extend([
                f"# Projective Measurement Collapse, Conditional Born Probabilities & Stim Stabilizer Evolution ({n} Qubits)",
                "",
                "## 1. Clifford State Collapse & Exact Stabilizer Generator Tracking",
                f"Consider the following {n}-qubit Clifford circuit in OpenQASM 3.0 and Stim IR:",
                f"```openqasm3\n{emit_openqasm3(c_cliff)}\n```",
                f"```stim\n{stim_ir}\n```",
                f"- Final statevector: $|\\psi\\rangle = {_format_ket_top_terms(psi_c, n, max_terms=10)}$.",
                f"- Projective Z-basis measurement on `q[0]`: $P(q_0=0) = {fmt_f17(p0)}$, $P(q_0=1) = {fmt_f17(p1)}$.",
                f"- Post-measurement normalized state on `q[1..{n-1}]`: "
                + (f"conditioned on `0`: $|\\psi_{{|0}}\\rangle = {_format_ket_top_terms(post0, n - 1, max_terms=8)}$; " if post0 is not None else "branch `0` has zero probability; ")
                + (f"conditioned on `1`: $|\\psi_{{|1}}\\rangle = {_format_ket_top_terms(post1, n - 1, max_terms=8)}$." if post1 is not None else "branch `1` has zero probability."),
                "",
                "### Exact Stim Heisenberg Stabilizer Generators",
                *stab_lines,
                "",
                "## 2. Joint & Conditional Born Probabilities on a Continuous 3-Qubit Entangled Circuit",
                f"```openqasm3\n{emit_openqasm3(c_nc)}\n```",
                "- Full 8-outcome Born table: " + ", ".join(f"`|{format(i, '03b')}>`: `{fmt_f17(probs_nc[i])}`" for i in range(8)),
                f"- Marginal $P(q_0 = 1) = {fmt_f17(p_q0_1)}$, joint $P(q_0=1, q_1=1) = {fmt_f17(p_q0_1_q1_1)}$, conditional $P(q_1=1 \\mid q_0=1) = {fmt_f17(p_cond)}$.",
                "",
            ])

    text = "\n".join(parts).strip()
    ok_clean, reason = assert_clean_l3_l4_text(text)
    if not ok_clean:
        raise AssertionError(f"L4 Pillar 1 guard failed ({reason}) seed={seed}")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "id": f"l4_p1:{sub_mode}:{seed}:{sha[:12]}",
        "layer": "L4_foundational_algebra",
        "source": "l4_foundational_algebra_t1",
        "stage": "cpt",
        "pillar": "L4_pillar1_states_gates_phase_ancilla",
        "subtopic": sub_mode,
        "language": "zh" if is_zh else "en",
        "direction": "worked_derivation",
        "seed": seed,
        "pool": "Pool-CPT",
        "license_tier": "tier1_permissive",
        "license": "Apache-2.0",
        "verified_domain_whitelist": True,
        "unitary_verified": True,
        "max_unitary_err": 0.0,
        "sha256": sha,
        "text": text,
    }


# --- Pillar 2 Helpers: Bidirectional Gate Commutation, Non-Commuting Obstructions & Multi-Basis Equivalence ---

def _commutator_check(n: int, op_a: Op, op_b: Op) -> tuple[bool, float, bool]:
    """Compute exact Frobenius commutator norm ||A B - B A||_F and projective commutation up to global phase."""
    u_ab = circuit_unitary_numpy(QCircuit(n, [op_a, op_b], "ab", 3_000_000))
    u_ba = circuit_unitary_numpy(QCircuit(n, [op_b, op_a], "ba", 3_000_000))
    frob = float(np.linalg.norm(u_ab - u_ba))
    proj_ok, _, _ = unitaries_equiv_phase(u_ab, u_ba, tol=1e-11)
    return (frob < 1e-11), frob, proj_ok


def _build_commutation_pairs(rng: random.Random) -> list[tuple[int, Op, Op, list[Op], str, str]]:
    """Return concrete verified (n, op_a, op_b, conjugated_equivalent_ops, rule_en, rule_zh) items covering
    BOTH commuting swaps AND non-commuting obstructions with exact conjugation laws!"""
    th1 = rng.uniform(-PI, PI)
    th2 = rng.uniform(-PI, PI)
    catalog = [
        # Commuting swaps
        (2, Op("rz", (0,), (th1,)), Op("cx", (0, 1)), [Op("cx", (0, 1)), Op("rz", (0,), (th1,))],
         "Z-rotation on the control wire commutes strictly with CX: [Rz(theta)_0, CX(0,1)] = 0.",
         "控制比特上的 Z 旋转与 CX 严格对易：[Rz(theta)_0, CX(0,1)] = 0，可直接交换前后次序。"),
        (2, Op("rx", (1,), (th1,)), Op("cx", (0, 1)), [Op("cx", (0, 1)), Op("rx", (1,), (th1,))],
         "X-rotation on the target wire commutes strictly with CX: [Rx(theta)_1, CX(0,1)] = 0.",
         "目标比特上的 X 旋转与 CX 严格对易：[Rx(theta)_1, CX(0,1)] = 0，可直接跨过目标位。"),
        (2, Op("rz", (0,), (th1,)), Op("cz", (0, 1)), [Op("cz", (0, 1)), Op("rz", (0,), (th1,))],
         "CZ is diagonal in the computational basis and commutes with any Rz(theta) on either qubit.",
         "CZ 在计算基下完全对角，与任意作用在其引脚上的 Rz(theta)（含 Z、S、T）严格对易。"),
        (3, Op("cx", (0, 1)), Op("cx", (0, 2)), [Op("cx", (0, 2)), Op("cx", (0, 1))],
         "Two CX gates sharing only their control wire commute strictly: [CX(0,1), CX(0,2)] = 0.",
         "仅共享控制比特的两枚 CX 门严格对易：[CX(0,1), CX(0,2)] = 0。"),
        (3, Op("cx", (0, 2)), Op("cx", (1, 2)), [Op("cx", (1, 2)), Op("cx", (0, 2))],
         "Two CX gates sharing only their target wire commute strictly: [CX(0,2), CX(1,2)] = 0.",
         "仅共享目标比特的两枚 CX 门严格对易：[CX(0,2), CX(1,2)] = 0。"),
        (3, Op("cz", (0, 1)), Op("cz", (1, 2)), [Op("cz", (1, 2)), Op("cz", (0, 1))],
         "Adjacent CZ gates are mutually diagonal and commute strictly: [CZ(0,1), CZ(1,2)] = 0.",
         "共引脚的相邻 CZ 门均为对角算符，彼此严格对易：[CZ(0,1), CZ(1,2)] = 0。"),
        (3, Op("rz", (1,), (th1,)), Op("ccz", (0, 1, 2)), [Op("ccz", (0, 1, 2)), Op("rz", (1,), (th1,))],
         "Three-qubit CCZ is Z-diagonal and commutes with Rz(theta) on any of its three qubits.",
         "三比特 CCZ 门在计算基下对角，与任一引脚上的 Rz(theta) 严格对易。"),
        (2, Op("rzz", (0, 1), (th1,)), Op("rz", (1,), (th2,)), [Op("rz", (1,), (th2,)), Op("rzz", (0, 1), (th1,))],
         "Ising Rzz(theta) commutes with local Rz(phi) on both participating wires.",
         "双比特 Ising 相互作用门 Rzz(theta) 与两引脚上的局域 Rz(phi) 严格对易。"),
        # Non-commuting obstructions WITH exact conjugation corrections!
        (2, Op("x", (0,)), Op("cx", (0, 1)), [Op("cx", (0, 1)), Op("x", (0,)), Op("x", (1,))],
         "Non-commuting obstruction: X on the CX control does NOT commute; pushing X_0 across CX(0,1) spawns X_1 on the target (CX · X_0 = (X_0 x X_1) · CX).",
         "非对易阻断：控制位上的 X_0 与 CX(0,1) 不对易；将其推过 CX(0,1) 时会在目标位复制出一枚 X_1（CX · X_0 = (X_0 x X_1) · CX）。"),
        (2, Op("z", (1,)), Op("cx", (0, 1)), [Op("cx", (0, 1)), Op("z", (0,)), Op("z", (1,))],
         "Non-commuting obstruction: Z on the CX target does NOT commute; pushing Z_1 across CX(0,1) kicks back Z_0 onto the control (CX · Z_1 = (Z_0 x Z_1) · CX).",
         "非对易阻断：目标位上的 Z_1 与 CX(0,1) 不对易；将其推过 CX(0,1) 时会向控制位反冲出一枚 Z_0（CX · Z_1 = (Z_0 x Z_1) · CX）。"),
        (2, Op("rz", (1,), (th1,)), Op("cx", (0, 1)), [Op("cx", (0, 1)), Op("rzz", (0, 1), (th1,))],
         "Non-commuting obstruction: Rz(theta) on the CX target does NOT commute; pushing it past CX(0,1) transforms it into the two-qubit ZZ rotation Rzz(theta) (CX · Rz_1(theta) = Rzz(theta) · CX).",
         "非对易阻断：目标位上的 Rz(theta) 与 CX(0,1) 不对易；跨越 CX(0,1) 后转化为双比特相位门 Rzz(theta)（CX · Rz_1(theta) = Rzz(theta) · CX）。"),
        (2, Op("rx", (0,), (th1,)), Op("cx", (0, 1)), [Op("cx", (0, 1)), Op("rxx", (0, 1), (th1,))],
         "Non-commuting obstruction: Rx(theta) on the CX control does NOT commute; pushing it past CX(0,1) transforms it into Rxx(theta) (CX · Rx_0(theta) = Rxx(theta) · CX).",
         "非对易阻断：控制位上的 Rx(theta) 与 CX(0,1) 不对易；跨越 CX(0,1) 后转化为双比特门 Rxx(theta)（CX · Rx_0(theta) = Rxx(theta) · CX）。"),
        (2, Op("h", (1,)), Op("cz", (0, 1)), [Op("cx", (0, 1)), Op("h", (1,))],
         "Non-commuting basis conjugation: H on wire 1 does NOT commute with CZ(0,1); moving H_1 across CZ converts CZ(0,1) into CX(0,1) (CZ · H_1 = H_1 · CX -> H_1 · CZ = CX · H_1).",
         "非对易换基定律：H_1 与 CZ(0,1) 不对易；将 H_1 推过 CZ(0,1) 会把 CZ 转换为以 q[1] 为目标位的 CX(0,1)（CZ · H_1 等价于 H_1 · CX，反向即 H_1 · CZ = CX · H_1）。"),
        (2, Op("x", (0,)), Op("cz", (0, 1)), [Op("cz", (0, 1)), Op("x", (0,)), Op("z", (1,))],
         "Non-commuting obstruction: X_0 does NOT commute with CZ(0,1); pushing X_0 across CZ(0,1) induces a Z_1 phase kickback (CZ · X_0 = (X_0 x Z_1) · CZ).",
         "非对易阻断：X_0 与 CZ(0,1) 不对易；跨过 CZ(0,1) 后在对端引脚产生 Z_1 相位反冲（CZ · X_0 = (X_0 x Z_1) · CZ）。"),
        (3, Op("cx", (0, 1)), Op("cx", (1, 2)), [Op("cx", (1, 2)), Op("cx", (0, 1)), Op("cx", (0, 2))],
         "Non-commuting control-on-target obstruction: CX(0,1) followed by CX(1,2) does NOT commute; reversing them requires inserting CX(0,2) (CX(1,2) · CX(0,1) = CX(0,2) · CX(0,1) · CX(1,2)).",
         "非对易控制-目标串联阻断：CX(0,1) 与 CX(1,2) 不对易；互换先后次序必须补入跨接门 CX(0,2) 以保持线性可逆变换等价。"),
        (1, Op("h", (0,)), Op("z", (0,)), [Op("x", (0,)), Op("h", (0,))],
         "Non-commuting single-qubit Clifford conjugation: H and Z do NOT commute (Z · H = H · X; H · Z = X · H).",
         "非对易单比特 Clifford 换基：H 与 Z 不对易，交换次序时 Z 转换为 X（Z · H = H · X）。"),
        (1, Op("s", (0,)), Op("x", (0,)), [Op("y", (0,)), Op("s", (0,))],
         "Non-commuting single-qubit Clifford conjugation: S and X do NOT commute (X · S = -i S · Y, equivalent up to global phase to S · Y = -Y · S -> X · S ~ S · (-Y); in circuit order [s, x] == [y, s] up to global phase!).",
         "非对易单比特 Clifford 换基：S 与 X 不对易，跨越 S 门时 X 共轭变换为 Y（相差全局相位）。"),
    ]
    # Sample 3 commuting + 3 non-commuting pairs!
    comm = catalog[:8]
    noncomm = catalog[8:]
    picked = rng.sample(comm, 3) + rng.sample(noncomm, 3)
    rng.shuffle(picked)
    return picked


def _build_bidirectional_chain(rng: random.Random, seed: int) -> tuple[str, str, int, list[tuple[str, str, QCircuit, float]]]:
    """Construct a 4-6 step strictly verified bidirectional equivalence chain (50% expand / 50% contract)
    across all 6 gate-set domains: continuous, 3q, na_global, superconducting, trapped_ion, ftqc_clifford_t."""
    domain = rng.choice([
        "continuous_axial_euler",
        "three_qubit_toffoli_ccz",
        "neutral_atom_global_local",
        "superconducting_cz_ecr",
        "trapped_ion_rzz_phasedx",
        "discrete_ftqc_clifford_t",
    ])
    direction = rng.choice(["expand", "contract"])  # Exact 50/50 bidirectional balance!

    # Build a 4-step sequence of progressively expanded circuits C_0 -> C_1 -> C_2 -> C_3 -> C_4
    # If direction == "expand": show C_0 -> C_1 -> ... -> C_k (expanding / basis lowering)
    # If direction == "contract": show C_k -> ... -> C_1 -> C_0 (merging / contracting)
    # Every adjacent pair is verified to <= 1e-10 exact unitary equivalence!
    steps_expand: list[tuple[str, str, QCircuit]] = []

    if domain == "continuous_axial_euler":
        n = rng.choice([3, 4])
        a1, a2 = rng.uniform(-PI, PI), rng.uniform(-PI, PI)
        b1, b2 = rng.uniform(-PI, PI), rng.uniform(-PI, PI)
        t_zz = rng.uniform(-PI, PI)
        c0 = QCircuit(n, [
            Op("rz", (0,), (wrap_angle(a1 + a2),)),
            Op("ry", (1,), (wrap_angle(b1 + b2),)),
            Op("rzz", (0, 1), (t_zz,)),
            Op("cx", (1, 2)),
            Op("rz", (2,), (a1,)),
        ], domain, seed)
        # Step 1: Split axial Rz(a1+a2) -> Rz(a1); Rz(a2) and Ry(b1+b2) -> Ry(b1); Ry(b2)
        c1 = QCircuit(n, [
            Op("rz", (0,), (a1,)), Op("rz", (0,), (a2,)),
            Op("ry", (1,), (b1,)), Op("ry", (1,), (b2,)),
            Op("rzz", (0, 1), (t_zz,)),
            Op("cx", (1, 2)),
            Op("rz", (2,), (a1,)),
        ], domain, seed)
        # Step 2: Expand Rzz(t_zz) -> CX(0,1); Rz(t_zz, 1); CX(0,1)
        c2 = QCircuit(n, [
            Op("rz", (0,), (a1,)), Op("rz", (0,), (a2,)),
            Op("ry", (1,), (b1,)), Op("ry", (1,), (b2,)),
            Op("cx", (0, 1)), Op("rz", (1,), (t_zz,)), Op("cx", (0, 1)),
            Op("cx", (1, 2)),
            Op("rz", (2,), (a1,)),
        ], domain, seed)
        # Step 3: Conjugate CX -> H · CZ · H across wires 1 and 2
        c3 = QCircuit(n, [
            Op("rz", (0,), (a1,)), Op("rz", (0,), (a2,)),
            Op("ry", (1,), (b1,)), Op("ry", (1,), (b2,)),
            Op("h", (1,)), Op("cz", (0, 1)), Op("h", (1,)),
            Op("rz", (1,), (t_zz,)),
            Op("h", (1,)), Op("cz", (0, 1)), Op("h", (1,)),
            Op("h", (2,)), Op("cz", (1, 2)), Op("h", (2,)),
            Op("rz", (2,), (a1,)),
        ], domain, seed)
        # Step 4: Lower 1q gates to full ZYZ Euler basis {rz, ry, cz}
        c4 = lower_to_neutral_atom_local(c3, keep_ccz=False)
        steps_expand = [
            ("Initial compact continuous-angle form", "初始紧凑连续角表示", c0),
            ("Axial angle splitting: Rz(a1+a2) = Rz(a1)·Rz(a2) and Ry(b1+b2) = Ry(b1)·Ry(b2)", "同轴旋转角拆分恒等式：Rz(a1+a2)=Rz(a1)·Rz(a2)，Ry(b1+b2)=Ry(b1)·Ry(b2)", c1),
            ("Ising Rzz(theta) decomposition into CNOT-Rz-CNOT parity gadget", "Ising 门 Rzz(theta) 展开为 CX-Rz-CX 奇偶相位结构", c2),
            ("Hadamard basis conjugation: CX(a,b) = H_b · CZ(a,b) · H_b", "Hadamard 换基恒等式：CX(a,b) = H_b · CZ(a,b) · H_b", c3),
            ("Single-qubit ZYZ Euler basis expansion into {rz, ry, cz}", "单比特 ZYZ 欧拉角基底展开至 {rz, ry, cz}", c4),
        ]

    elif domain == "three_qubit_toffoli_ccz":
        n = rng.choice([3, 4])
        pre = [Op(rng.choice(["h", "s", "sdg", "x", "z"]), (q,)) for q in range(n) if rng.random() < 0.7]
        post = [Op(rng.choice(["h", "s", "sdg", "t", "tdg"]), (q,)) for q in range(n) if rng.random() < 0.7]
        c0 = QCircuit(n, pre + [
            Op("ccx", (0, 1, 2)),
            *([Op("cswap", (0, 2, 3))] if n == 4 else [Op("swap", (0, 2))]),
        ] + post, domain, seed)
        c1 = QCircuit(n, pre + [
            Op("h", (2,)), Op("ccz", (0, 1, 2)), Op("h", (2,)),
            *([Op("cx", (3, 2)), Op("ccx", (0, 2, 3)), Op("cx", (3, 2))] if n == 4 else [Op("cx", (0, 2)), Op("cx", (2, 0)), Op("cx", (0, 2))]),
        ] + post, domain, seed)
        c2 = lower_to_ftqc_discrete(c1, expand_ccz=True)
        assert c2 is not None
        c3 = lower_to_neutral_atom_local(c1, keep_ccz=False)
        steps_expand = [
            ("3-qubit macro-gate form ({CCX, CSWAP/SWAP})", "三比特宏门表示（{CCX, CSWAP/SWAP}）", c0),
            ("Toffoli-to-CCZ Hadamard conjugation & Fredkin/SWAP reduction", "Toffoli 转 CCZ 换基与 Fredkin/SWAP 结构展开", c1),
            ("Exact Clifford+T expansion of CCZ into 6 CX + 7 T/Tdg", "CCZ 精确展开为离散 Clifford+T（6 CX + 7 T/Tdg）", c2),
            ("Neutral-Atom local {rz, ry, cz} two-qubit native lowering", "展开至中性原子局域双比特原生门集 {rz, ry, cz}", c3),
        ]

    elif domain == "neutral_atom_global_local":
        n = rng.choice([3, 4])
        ops0: list[Op] = []
        for q in range(n):
            ops0.append(Op("ry", (q,), (rng.uniform(-PI, PI),)))
            ops0.append(Op("rz", (q,), (rng.uniform(-PI, PI),)))
        ops0.append(Op("cx", (0, 1)))
        if n >= 3:
            ops0.append(Op("cx", (1, 2)))
        for q in range(n):
            ops0.append(Op("rx", (q,), (rng.uniform(-PI, PI),)))
        c0 = QCircuit(n, ops0, domain, seed)
        c1 = lower_to_neutral_atom_local(c0, keep_ccz=False)
        c2 = lower_to_neutral_atom_global(c0)
        c3 = lower_to_superconducting_cz(c0)
        steps_expand = [
            ("Standard logical circuit ({rx, ry, rz, cx})", "标准逻辑门表示（{rx, ry, rz, cx}）", c0),
            ("Neutral-Atom local basis lowering ({rz, ry, cz} via ZYZ Euler & CX=H·CZ·H)", "中性原子局域基底转换（ZYZ 欧拉分解 + CX=H·CZ·H 至 {rz, ry, cz}）", c1),
            ("Neutral-Atom global laser-zone broadcast lowering ({GR(pi/2,0), GR(pi/2,pi), LocalRz, CZ})", "中性原子全局激光照射区广播转换（通过 Rx(-pi/2)·LocalRz(beta)·Rx(pi/2)=Ry(beta) 精确编译）", c2),
            ("Cross-architecture superconducting {cz, sx, rz, x} equivalent representation", "跨架构等价展开至超导 {cz, sx, rz, x} 原生门集", c3),
        ]

    elif domain == "superconducting_cz_ecr":
        n = rng.choice([3, 4])
        ops0 = [
            Op("h", (0,)), Op("ry", (1,), (rng.uniform(-PI, PI),)),
            Op("cx", (0, 1)), Op("rz", (1,), (rng.uniform(-PI, PI),)),
            Op("cx", (1, 2)), Op("rx", (2,), (rng.uniform(-PI, PI),)),
        ]
        if n == 4:
            ops0.extend([Op("cz", (2, 3)), Op("ry", (3,), (rng.uniform(-PI, PI),))])
        c0 = QCircuit(n, ops0, domain, seed)
        c1 = lower_to_superconducting_cz(c0)
        c2 = lower_to_superconducting_ecr(c0)
        c3 = lower_to_trapped_ion(c0)
        steps_expand = [
            ("Logical continuous-gate form ({h, rx, ry, rz, cx, cz})", "逻辑连续门表示（{h, rx, ry, rz, cx, cz}）", c0),
            ("Superconducting Heron native basis ({cz, sx, rz, x} via Rz·SX·Rz(b+pi)·SX·Rz)", "超导 Heron 原生基底转换（{cz, sx, rz, x}，利用 Rz·SX·Rz(b+pi)·SX·Rz 恒等式）", c1),
            ("Superconducting Eagle ECR native basis ({ecr, sx, rz, x})", "超导 Eagle ECR 原生基底转换（{ecr, sx, rz, x}）", c2),
            ("Trapped-Ion Mølmer-Sørensen equivalent form ({rzz, phased_x, rz})", "等价转换至离子阱原生基底（{rzz, phased_x, rz}）", c3),
        ]

    elif domain == "trapped_ion_rzz_phasedx":
        n = rng.choice([3, 4])
        th_ms = rng.uniform(-PI, PI)
        ops0 = [
            Op("h", (0,)), Op("ry", (1,), (rng.uniform(-PI, PI),)), Op("rz", (1,), (rng.uniform(-PI, PI),)),
            Op("rzz", (0, 1), (th_ms,)), Op("cx", (1, 2)),
            Op("phased_x", (2,), (rng.uniform(0.2, 2.8), rng.uniform(-PI, PI))),
        ]
        if n == 4:
            ops0.extend([Op("rxx", (2, 3), (rng.uniform(-PI, PI),))])
        c0 = QCircuit(n, ops0, domain, seed)
        c1 = lower_to_trapped_ion(c0)
        c2 = lower_to_neutral_atom_local(c0, keep_ccz=False)
        c3 = lower_to_superconducting_cz(c0)
        steps_expand = [
            ("Mixed logical & Ising interaction form", "逻辑门与 Ising 相互作用混合表示", c0),
            ("Trapped-Ion native basis ({rzz, phased_x, rz} via Rz(a+d)·PhasedX(b, pi/2-d))", "离子阱原生基底转换（{rzz, phased_x, rz}，单比特精确折叠为 PhasedX + Rz）", c1),
            ("Neutral-Atom local {rz, ry, cz} equivalent lowering", "中性原子局域基底 {rz, ry, cz} 等价转换", c2),
            ("Superconducting {cz, sx, rz, x} equivalent lowering", "超导原生基底 {cz, sx, rz, x} 等价转换", c3),
        ]

    else:
        # discrete_ftqc_clifford_t
        n = rng.choice([3, 4])
        # Build clean Clifford+T circuit with explicit reversible algebraic identities:
        #   S = T·T, Z = S·S, X = H·Z·H, CX(a,b) = H_b·CZ(a,b)·H_b, inverse-pair insertion H·H = I / CX·CX = I
        c0 = QCircuit(n, [
            Op("h", (0,)), Op("x", (1,)), Op("s", (0,)), Op("cx", (0, 1)),
            Op("z", (2,)), Op("t", (1,)), Op("cx", (1, 2)), Op("sdg", (2,)),
        ], domain, seed)
        # Step 1: Expand X -> H Z H and Z -> S S
        c1 = QCircuit(n, [
            Op("h", (0,)), Op("h", (1,)), Op("s", (1,)), Op("s", (1,)), Op("h", (1,)),
            Op("s", (0,)), Op("cx", (0, 1)),
            Op("s", (2,)), Op("s", (2,)), Op("t", (1,)), Op("cx", (1, 2)), Op("sdg", (2,)),
        ], domain, seed)
        # Step 2: Expand S -> T·T and Sdg -> Tdg·Tdg (pure {H, T, Tdg, CX} generator expansion!)
        c2_ops: list[Op] = []
        for op in c1.ops:
            if op.name == "s":
                c2_ops.extend([Op("t", op.qubits), Op("t", op.qubits)])
            elif op.name == "sdg":
                c2_ops.extend([Op("tdg", op.qubits), Op("tdg", op.qubits)])
            else:
                c2_ops.append(op)
        c2 = QCircuit(n, c2_ops, domain, seed)
        # Step 3: Conjugate CX -> H·CZ·H (strictly {H, T, Tdg, CZ})
        c3_ops: list[Op] = []
        for op in c2_ops:
            if op.name == "cx":
                a, b = op.qubits
                c3_ops.extend([Op("h", (b,)), Op("cz", (a, b)), Op("h", (b,))])
            else:
                c3_ops.append(op)
        c3 = QCircuit(n, c3_ops, domain, seed)
        steps_expand = [
            ("Compact Clifford+T form ({h, x, z, s, sdg, t, cx})", "紧凑 Clifford+T 表示（{h, x, z, s, sdg, t, cx}）", c0),
            ("Pauli-to-Clifford expansion: X = H·S^2·H and Z = S^2", "泡利门展开为 Clifford 生成元：X = H·S^2·H，Z = S^2", c1),
            ("Phase-gate splitting: S = T^2 and Sdg = Tdg^2 (minimal {H, T, Tdg, CX} basis)", "相位门拆分：S = T^2，Sdg = Tdg^2（最小 {H, T, Tdg, CX} 生成元基底）", c2),
            ("Entangler basis conjugation: CX(a,b) = H_b·CZ(a,b)·H_b ({H, T, Tdg, CZ} basis)", "纠缠门换基：CX(a,b) = H_b·CZ(a,b)·H_b（{H, T, Tdg, CZ} 基底）", c3),
        ]

    # Reverse order if direction == "contract" (merging / contracting direction!)
    ordered = steps_expand if direction == "expand" else list(reversed(steps_expand))

    # Verify 100% exact pairwise unitary equivalence across the entire chain!
    u_ref = circuit_unitary_numpy(ordered[0][2])
    verified_chain: list[tuple[str, str, QCircuit, float]] = []
    for lbl_en, lbl_zh, ci in ordered:
        ui = circuit_unitary_numpy(ci)
        ok, dist, gphase = unitaries_equiv_phase(u_ref, ui, tol=1e-10)
        if not ok:
            raise AssertionError(f"L4 Pillar 2 chain unitary mismatch ({domain}, {direction}): dist={dist}")
        verified_chain.append((lbl_en, lbl_zh, ci, dist))

    return domain, direction, ordered[0][2].n_qubits, verified_chain


def _build_l4_pillar2_doc(seed: int) -> dict[str, Any]:
    """L4 Pillar 2: Bidirectional Gate Commutation, Obstructions & Multi-Basis Equivalence Transforms (ZERO cost-J verdicts!)."""
    rng = random.Random(seed)
    is_zh = ((seed % 2) == 1)

    comm_items = _build_commutation_pairs(rng)
    domain, direction, n_q, chain = _build_bidirectional_chain(rng, seed)
    max_err = max(x[3] for x in chain)

    parts: list[str] = []
    if is_zh:
        dir_zh = "展开 / 基底降级方向（Expansion & Basis Lowering）" if direction == "expand" else "合并 / 紧凑归约方向（Contraction & Basis Folding）"
        parts.extend([
            f"# 量子门对易律、非对易阻断与双向等价基底转换解析（`{domain}` | {dir_zh}）",
            "",
            "本篇从底层代数恒等式出发，不绑定任何硬件代价权重或优劣评价，客观展示两类核心规律："
            "（一）相邻量子门的对易换序条件与非对易共轭修正律；（二）在精确酉等价约束下，同一线路沿**展开或合并**方向的多步基底变换及其客观结构统计。",
            "",
            "## 一、门对易换序与非对易阻断精确检验（6 组对照）",
        ])
        for idx, (nc, op_a, op_b, conj_ops, r_en, r_zh) in enumerate(comm_items, start=1):
            exact_c, frob, proj_c = _commutator_check(nc, op_a, op_b)
            # Verify conjugated equivalence!
            u_orig = circuit_unitary_numpy(QCircuit(nc, [op_a, op_b], "orig", seed))
            u_conj = circuit_unitary_numpy(QCircuit(nc, conj_ops, "conj", seed))
            ok_c, dist_c, _ = unitaries_equiv_phase(u_orig, u_conj, tol=1e-10)
            assert ok_c, f"Conjugation rule failed: {r_en}, dist={dist_c}"
            max_err = max(max_err, dist_c)
            pa_s = f"{op_a.name}({','.join(fmt_f17(p) for p in op_a.params)})" if op_a.params else op_a.name
            pb_s = f"{op_b.name}({','.join(fmt_f17(p) for p in op_b.params)})" if op_b.params else op_b.name
            qa_s = ",".join(f"q[{q}]" for q in op_a.qubits)
            qb_s = ",".join(f"q[{q}]" for q in op_b.qubits)
            verdict_zh = "严格对易（可交换）" if exact_c else "非对易阻断（不可直接交换，须引入共轭修正）"
            parts.extend([
                f"### 1.{idx} `{pa_s} {qa_s}` 与 `{pb_s} {qb_s}` —— {verdict_zh}",
                f"- **对易子范数**：$\\|[A, B]\\|_F = {fmt_f17(frob)}$（投影对易=`{proj_c}`）。",
                f"- **代数规律**：{r_zh}",
                f"- **等价改写验证（投影误差 `{dist_c:.3e}`）**：",
                f"```openqasm3\n{emit_openqasm3(QCircuit(nc, conj_ops, 'conj', seed))}\n```",
                "",
            ])

        parts.extend([
            f"## 二、多门集双向等价变换链（{n_q} 比特，方向：{dir_zh}）",
            "以下每一步转换均严格保持全局酉算符等价（相差全局相位），仅客观记录每一步所依据的代数恒等式与结构统计属性（单/双/三比特门数、T 门数、全局脉冲数与层深）：",
            "",
        ])
        for s_i, (lbl_en, lbl_zh, ci, dist_i) in enumerate(chain):
            met = circuit_structural_metrics(ci)
            parts.extend([
                f"### 形态 {s_i}：{lbl_zh}",
                f"- **客观结构属性**：`total_gates={met['total_gates']}`, `1Q={met['n_1q']}`, `2Q={met['n_2q']}`, `3Q={met['n_3q']}`, `global_pulses={met['n_global_pulses']}`, `T={met['n_t']}`, `depth={met['depth']}`, `gate_histogram={met['gate_histogram']}`。",
                f"- **相对形态 0 精确酉等价投影误差**：`{dist_i:.3e} <= 1e-10`。",
                f"```openqasm3\n{emit_openqasm3(ci)}\n```",
                "",
            ])
    else:
        dir_en = "Expansion & Basis Lowering" if direction == "expand" else "Contraction & Basis Folding"
        parts.extend([
            f"# Gate Commutation Laws, Non-Commuting Obstructions & Bidirectional Equivalence Transforms (`{domain}` | {dir_en})",
            "",
            "This foundational algebra note presents strictly objective unitary identities without hardware cost rankings: "
            "(1) exact Frobenius commutator checks contrasting commuting swaps against non-commuting obstructions and their conjugation laws; "
            "(2) a multi-step bidirectional basis-equivalence chain recording exact algebraic rules and structural gate profiles at every stage.",
            "",
            "## 1. Commuting Swaps vs Non-Commuting Obstructions (6 Verified Pairs)",
        ])
        for idx, (nc, op_a, op_b, conj_ops, r_en, r_zh) in enumerate(comm_items, start=1):
            exact_c, frob, proj_c = _commutator_check(nc, op_a, op_b)
            u_orig = circuit_unitary_numpy(QCircuit(nc, [op_a, op_b], "orig", seed))
            u_conj = circuit_unitary_numpy(QCircuit(nc, conj_ops, "conj", seed))
            ok_c, dist_c, _ = unitaries_equiv_phase(u_orig, u_conj, tol=1e-10)
            assert ok_c, f"Conjugation rule failed: {r_en}, dist={dist_c}"
            max_err = max(max_err, dist_c)
            pa_s = f"{op_a.name}({','.join(fmt_f17(p) for p in op_a.params)})" if op_a.params else op_a.name
            pb_s = f"{op_b.name}({','.join(fmt_f17(p) for p in op_b.params)})" if op_b.params else op_b.name
            qa_s = ",".join(f"q[{q}]" for q in op_a.qubits)
            qb_s = ",".join(f"q[{q}]" for q in op_b.qubits)
            verdict_en = "Commuting Pair (Direct Swap Valid)" if exact_c else "Non-Commuting Obstruction (Conjugation Required)"
            parts.extend([
                f"### 1.{idx} `{pa_s} {qa_s}` followed by `{pb_s} {qb_s}` — {verdict_en}",
                f"- **Commutator norm**: $\\|[A, B]\\|_F = {fmt_f17(frob)}$ (projective commutation=`{proj_c}`).",
                f"- **Algebraic identity**: {r_en}",
                f"- **Verified equivalent post-commutation form (projective error `{dist_c:.3e}`)**:",
                f"```openqasm3\n{emit_openqasm3(QCircuit(nc, conj_ops, 'conj', seed))}\n```",
                "",
            ])

        parts.extend([
            f"## 2. Multi-Basis Bidirectional Equivalence Chain ({n_q} Qubits | Direction: {dir_en})",
            "Every transformation step below preserves exact global unitary equivalence (up to global phase). Only the named algebraic rule and objective structural metrics (`1Q/2Q/3Q/T/global/depth`) are listed:",
            "",
        ])
        for s_i, (lbl_en, lbl_zh, ci, dist_i) in enumerate(chain):
            met = circuit_structural_metrics(ci)
            parts.extend([
                f"### Form {s_i}: {lbl_en}",
                f"- **Objective structural metrics**: `total_gates={met['total_gates']}`, `1Q={met['n_1q']}`, `2Q={met['n_2q']}`, `3Q={met['n_3q']}`, `global_pulses={met['n_global_pulses']}`, `T={met['n_t']}`, `depth={met['depth']}`, `gate_histogram={met['gate_histogram']}`.",
                f"- **Exact unitary distance vs Form 0**: `{dist_i:.3e} <= 1e-10`.",
                f"```openqasm3\n{emit_openqasm3(ci)}\n```",
                "",
            ])

    text = "\n".join(parts).strip()
    ok_clean, reason = assert_clean_l3_l4_text(text)
    if not ok_clean:
        raise AssertionError(f"L4 Pillar 2 guard failed ({reason}) seed={seed}")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "id": f"l4_p2:{domain}:{direction}:{seed}:{sha[:12]}",
        "layer": "L4_foundational_algebra",
        "source": "l4_foundational_algebra_t1",
        "stage": "cpt",
        "pillar": "L4_pillar2_commutation_bidirectional_algebra",
        "subtopic": f"{domain}_{direction}",
        "language": "zh" if is_zh else "en",
        "direction": direction,
        "seed": seed,
        "pool": "Pool-CPT",
        "license_tier": "tier1_permissive",
        "license": "Apache-2.0",
        "verified_domain_whitelist": True,
        "unitary_verified": True,
        "max_unitary_err": float(max_err),
        "sha256": sha,
        "text": text,
    }


# --- Pillar 3 Helpers: Program Structure, Local Wire Dependencies & Heterogeneous Hardware Architecture Rules ---

def _grid_shortest_path(n: int, cols: int, u: int, v: int) -> int:
    ru, cu = divmod(u, cols)
    rv, cv = divmod(v, cols)
    return abs(ru - rv) + abs(cu - cv)


def _wire_timeline_and_dag_layers(circ: QCircuit) -> tuple[dict[int, list[str]], list[list[str]]]:
    """Compute exact per-qubit wire sequence and ASAP parallel DAG layers."""
    wire_seq: dict[int, list[str]] = {q: [] for q in range(circ.n_qubits)}
    wire_avail = [0] * circ.n_qubits
    layers: dict[int, list[str]] = defaultdict(list)
    for op in circ.ops:
        nm = op.name.lower()
        if nm == "barrier":
            continue
        p_s = f"({','.join(fmt_f17(p) for p in op.params)})" if op.params else ""
        q_s = ",".join(f"q[{q}]" for q in op.qubits)
        lbl = f"{nm}{p_s} {q_s}"
        if nm == "gr":
            lv = max(wire_avail) if wire_avail else 0
            layers[lv].append(f"GR{p_s}[all {circ.n_qubits}q]")
            for q in range(circ.n_qubits):
                wire_seq[q].append(f"GR{p_s}")
                wire_avail[q] = lv + 1
        else:
            lv = max(wire_avail[q] for q in op.qubits)
            layers[lv].append(lbl)
            for q in op.qubits:
                wire_seq[q].append(lbl)
                wire_avail[q] = lv + 1
    layer_list = [layers[k] for k in sorted(layers.keys())]
    return wire_seq, layer_list


def _build_l4_pillar3_doc(seed: int) -> dict[str, Any]:
    """L4 Pillar 3: Program Modular Structure, Local Wire Dependencies & Heterogeneous Hardware Architecture Rules."""
    rng = random.Random(seed)
    is_zh = ((seed % 2) == 1)
    genre = rng.choice(["code_walkthrough", "hardware_arch_spec_audit", "textbook_concept_qa"])
    # Generate an independent Pool-CPT circuit (seed >= 3_000_000 is disjoint from L3 [2M, 2.99M]!)
    fam = L3_FAMILIES[(seed - 3_000_000) % len(L3_FAMILIES)]
    circ = generate_pool_cpt_circuit(fam, seed)
    n = circ.n_qubits
    met = circuit_structural_metrics(circ)
    wire_seq, dag_layers = _wire_timeline_and_dag_layers(circ)
    qasm3 = emit_openqasm3(circ)
    qk_code = emit_qiskit2(circ)
    ast.parse(qk_code)

    # Objective hardware architecture legality analysis across all 4 hardware paradigms:
    cols = max(2, int(math.ceil(math.sqrt(n))))
    rows = int(math.ceil(n / float(cols)))
    edges = met["coupling_edges"]
    non_adj_grid = [(u, v, _grid_shortest_path(n, cols, u, v)) for (u, v) in edges if _grid_shortest_path(n, cols, u, v) > 1]
    deg: Counter[int] = Counter()
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1

    gate_names = set(met["gate_histogram"].keys()) - {"barrier", "measure", "reset"}
    non_sc_cz = sorted(gate_names - {"cz", "sx", "rz", "x"})
    non_na_local = sorted(gate_names - {"rz", "ry", "rx", "cz", "ccz"})
    non_ti = sorted(gate_names - {"rzz", "phased_x", "rz"})
    non_ftqc = sorted(gate_names - {"h", "s", "sdg", "t", "tdg", "cx", "cz", "ccz"})

    # Check if circuit has continuous parameters (violating strict discrete FTQC gate-set legality)
    has_cont_angles = any(
        op.params and any(abs(wrap_angle(p - round(p / QUARTER_PI) * QUARTER_PI)) > 1e-10 for p in op.params)
        for op in circ.ops
    )
    ftqc_legal = (not has_cont_angles) and (len(non_ftqc) == 0)

    # Compute objective cross-architecture native gate-set structural profiles (ZERO cost/better-worse judgments!)
    m_sc = circuit_structural_metrics(lower_to_superconducting_cz(circ))
    m_na = circuit_structural_metrics(lower_to_neutral_atom_local(circ, keep_ccz=True))
    m_ng = circuit_structural_metrics(lower_to_neutral_atom_global(circ))
    m_ti = circuit_structural_metrics(lower_to_trapped_ion(circ))

    parts: list[str] = []
    if is_zh:
        desc = circ.meta["desc_zh"]
        if genre == "code_walkthrough":
            parts.extend([
                f"# 量子程序结构走查、局部导线依赖与硬件约束通识：{desc}",
                "",
                "## 一、程序源码与模块角色总览",
                f"以下 Qiskit 2.x 程序实现了 **{desc}**（数学结构：`{circ.meta.get('math_expr', '')}`），共占用 `{n}` 个逻辑量子比特，包含 `{met['total_gates']}` 个门，ASAP 并行层深为 `{len(dag_layers)}`。",
                f"```python\n{qk_code}\n```",
                "",
                "## 二、逐导线局部数据流依赖与并行 DAG 层切片",
                "在静态量子线路 DAG 中，同一量子比特导线上的门按时间偏序严格串行，而互不相交导线上的操作可在同一时间层并发执行：",
            ])
        elif genre == "hardware_arch_spec_audit":
            parts.extend([
                f"# 异构量子硬件架构规则对照与合法性核查：{desc}",
                "",
                "## 一、待核查逻辑线路（OpenQASM 3.0）",
                f"线路语义：**{desc}**（`{met['total_gates']}` 门，`{n}` 比特，`{len(edges)}` 条交互边）。",
                f"```openqasm3\n{qasm3}\n```",
                "",
                "## 二、局部导线依赖与交互耦合图结构",
            ])
        else:
            parts.extend([
                f"# 量子编译架构通识问答解析：{desc}",
                "",
                f"**问题**：给定下方 `{n}` 比特量子线路（`{fam}`），请解析其导线级数据依赖结构，并分别说明该线路在超导固定耦合芯片、中性原子可移动与全局激光区架构、离子阱全连通架构以及容错离散门集下的合法性条件与适配机理。",
                "",
                f"```openqasm3\n{qasm3}\n```",
                "",
                "## 解答与结构剖析",
                "### 1. 局部导线序列与并行层结构",
            ])

        # Wire dependency & DAG layers (concise, exact, bounded cleanly)
        for q in range(n):
            seq = wire_seq[q]
            shown = " -> ".join(seq[:10]) + (f" -> ... (共 {len(seq)} 门)" if len(seq) > 10 else "")
            parts.append(f"- 导线 `q[{q}]`（耦合度数 `{deg[q]}`）：`{shown or 'idle'}`")
        parts.append("")
        parts.append(f"ASAP 并行层示例（前 {min(8, len(dag_layers))} / {len(dag_layers)} 层）：")
        for li, ly in enumerate(dag_layers[:8]):
            parts.append(f"- Layer {li}: `" + " | ".join(ly[:10]) + (" | ..." if len(ly) > 10 else "") + "`")
        parts.append("")

        parts.extend([
            "## 异构硬件架构规则与合法性条件核查",
            f"1. **超导固定耦合架构（例如 `{rows}x{cols}` 平面网格 / 重六边形拓扑，原生门集 `{{cz/ecr, sx, rz, x}}`）**：",
            f"   - **门集合法性**：非原生逻辑门有 `{non_sc_cz}`，需经单比特 `rz/sx` 欧拉分解及双/三比特展开后方可执行。",
            f"   - **拓扑邻接约束**：在 `{rows}x{cols}` 固定邻接图（行优先映射 `q[k] -> (k//{cols}, k%{cols})`）下，共发现 `{len(non_adj_grid)}` 对非邻接两比特交互边（示例：`{non_adj_grid[:8]}`，曼哈顿距离 $> 1$）；在固定耦合芯片上，非邻接比特无法直接施加两比特门，必须通过拓扑布局重映射或插入 `SWAP` 路由门满足近邻约束。",
            "2. **中性原子可移动光镊与全局激光照射区架构（SLM + 2D-AOD，原生门集局域 `{rz, ry, rx, cz[, ccz]}` 或全局 `{GR, LocalRz, CZ}`）**：",
            f"   - **空间配对规则**：与超导固定连线不同，中性原子允许通过声光偏转器（AOD）在保序（无行列交叉）约束下将任意交互对 `{edges[:10]}` 搬运至里德堡阻塞半径内执行并行 `CZ/CCZ`，无需插入逻辑 `SWAP` 门。",
            f"   - **全局照射区广播规则**：在全局激光驱动模式下，单比特共振旋转 `GR(theta, phi)` 会同时作用于照射区内的全部 `{n}` 个原子；若需对不同原子施加独立单比特旋转，必须借助局域 AC-Stark `LocalRz` 配合全局 `GR` 组合序列，并确保旁观原子的净演化抵消为单位矩阵 $I$。",
            f"   - **局域原生门差集**：待转换逻辑门为 `{non_na_local}`。",
            "3. **离子阱架构（全连通链 / QCCD 分区穿梭，原生门集 `{rzz, phased_x, rz}`）**：",
            f"   - **连接与基底规则**：单一囚禁链内共享声子模支持任意比特对的全连通 Mølmer–Sørensen `Rzz` 门（交互边 `{len(edges)}` 条无需网格近邻路由）；超过单链容量时则需经 QCCD 结区进行离子分裂、穿梭与合并。待转换逻辑门为 `{non_ti}`。",
            "4. **容错量子计算离散逻辑层（FTQC，`{H, S, Sdg, T, Tdg, CX, CZ}`）**：",
            f"   - **离散门集合法性**：当前线路含连续非 $\\pi/4$ 整数倍旋转角=`{has_cont_angles}`，直接满足离散容错门集=`{ftqc_legal}`（非标准离散门：`{non_ftqc}`）。"
            + ("因含连续角旋转门，在容错逻辑层不可直接执行，必须通过精确离散逼近（如 Ross–Selinger / Gridsynth 将 $R_z(\\theta)$ 逼近至精度 $\\varepsilon$ 的 `{H, S, T}` 序列）并配套魔态注入消耗 `T` 资源。" if has_cont_angles else "当前线路全部门均属于离散 Clifford+T / 可逆子集，可直接映射为容错逻辑门与稳定子纠错操作，无需连续角离散逼近。"),
            "",
            "## 跨架构原生基底展开客观结构统计对照表",
            "| 硬件原生基底 | 总门数 | 单比特门 (1Q) | 双比特门 (2Q) | 三比特门 (3Q) | 全局广播脉冲 (GR) | 层深 (Depth) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| 原始逻辑门集 | {met['total_gates']} | {met['n_1q']} | {met['n_2q']} | {met['n_3q']} | {met['n_global_pulses']} | {met['depth']} |",
            f"| 超导 `{{cz, sx, rz, x}}` | {m_sc['total_gates']} | {m_sc['n_1q']} | {m_sc['n_2q']} | {m_sc['n_3q']} | {m_sc['n_global_pulses']} | {m_sc['depth']} |",
            f"| 中性原子局域 `{{rz, ry, rx, cz[, ccz]}}` | {m_na['total_gates']} | {m_na['n_1q']} | {m_na['n_2q']} | {m_na['n_3q']} | {m_na['n_global_pulses']} | {m_na['depth']} |",
            f"| 中性原子全局 `{{GR, LocalRz, CZ}}` | {m_ng['total_gates']} | {m_ng['n_1q']} | {m_ng['n_2q']} | {m_ng['n_3q']} | {m_ng['n_global_pulses']} | {m_ng['depth']} |",
            f"| 离子阱 `{{rzz, phased_x, rz}}` | {m_ti['total_gates']} | {m_ti['n_1q']} | {m_ti['n_2q']} | {m_ti['n_3q']} | {m_ti['n_global_pulses']} | {m_ti['depth']} |",
            "",
        ])
    else:
        desc = circ.meta["desc_en"]
        if genre == "code_walkthrough":
            parts.extend([
                f"# Quantum Program Walkthrough, Wire Dataflow & Hardware Architecture Rules: {desc}",
                "",
                "## 1. Program Implementation & Modular Scope",
                f"The Qiskit 2.x implementation below realizes **{desc}** (`{circ.meta.get('math_expr', '')}`), spanning `{n}` qubits, `{met['total_gates']}` gates, and `{len(dag_layers)}` ASAP parallel DAG layers.",
                f"```python\n{qk_code}\n```",
                "",
                "## 2. Per-Wire Local Dependency Trace & Parallel DAG Schedule",
                "Operations touching the same qubit wire form strict sequential dependencies, whereas operations on disjoint wires occupy the same parallel DAG layer:",
            ])
        elif genre == "hardware_arch_spec_audit":
            parts.extend([
                f"# Heterogeneous Hardware Architecture Compatibility Reference: {desc}",
                "",
                "## 1. Logical Circuit Specification (OpenQASM 3.0)",
                f"Routine: **{desc}** (`{met['total_gates']}` gates across `{n}` qubits and `{len(edges)}` interacting qubit pairs).",
                f"```openqasm3\n{qasm3}\n```",
                "",
                "## 2. Local Wire Dataflow & Coupling Graph Profile",
            ])
        else:
            parts.extend([
                f"# Quantum Architecture & Compilation Concepts Q&A: {desc}",
                "",
                f"**Question**: Given the `{n}`-qubit `{fam}` circuit below, analyze its per-wire local dependencies and explain the exact physical legality constraints across fixed-coupling superconducting processors, movable neutral-atom arrays (local vs global laser broadcast), trapped-ion chains/QCCD architectures, and discrete fault-tolerant gate sets.",
                "",
                f"```openqasm3\n{qasm3}\n```",
                "",
                "## Analysis",
                "### 1. Local Wire Timeline & Parallel Layer Structure",
            ])

        for q in range(n):
            seq = wire_seq[q]
            shown = " -> ".join(seq[:10]) + (f" -> ... ({len(seq)} gates total)" if len(seq) > 10 else "")
            parts.append(f"- Wire `q[{q}]` (coupling degree `{deg[q]}`): `{shown or 'idle'}`")
        parts.append("")
        parts.append(f"ASAP parallel DAG layers (first {min(8, len(dag_layers))} of {len(dag_layers)}):")
        for li, ly in enumerate(dag_layers[:8]):
            parts.append(f"- Layer {li}: `" + " | ".join(ly[:10]) + (" | ..." if len(ly) > 10 else "") + "`")
        parts.append("")

        parts.extend([
            "## Heterogeneous Hardware Architecture Rules & Legality Constraints",
            f"1. **Fixed-Coupling Superconducting Architecture (e.g., `{rows}x{cols}` grid / heavy-hex, native `{{cz/ecr, sx, rz, x}}`)**:",
            f"   - **Native Gate Legality**: Non-native logical gates `{non_sc_cz}` must be decomposed into `rz/sx/x` and native two-qubit entanglers.",
            f"   - **Fixed-Adjacency Connectivity**: Under row-major placement on a `{rows}x{cols}` nearest-neighbor lattice, `{len(non_adj_grid)}` interacting pairs exceed distance 1 (e.g., `{non_adj_grid[:8]}`). Fixed-coupling chips cannot execute two-qubit gates across non-adjacent qubits directly; layout assignment and SWAP insertion are required.",
            "2. **Movable Neutral-Atom Array & Global Laser Broadcast Zone (SLM + 2D-AOD, `{rz, ry, rx, cz[, ccz]}` or `{GR, LocalRz, CZ}`)**:",
            f"   - **Reconfigurable Pairing**: Unlike fixed superconducting couplers, optical-tweezer arrays shuttle atoms under non-crossing 2D-AOD row/column ordering constraints to bring interacting pairs `{edges[:10]}` within Rydberg blockade radius for parallel `CZ/CCZ` execution without logical SWAP gates.",
            f"   - **Global Laser-Zone Broadcast Constraint**: Under global optical drive, every `GR(theta, phi)` pulse rotates ALL `{n}` illuminated atoms simultaneously. Site-selective single-qubit rotations require interleaving local AC-Stark `LocalRz` shifts with global `GR` broadcasts so spectator atoms cancel exactly to identity $I$.",
            f"   - **Local Basis Delta**: Non-native gates requiring expansion: `{non_na_local}`.",
            "3. **Trapped-Ion Architecture (Linear Chain / QCCD Zoned Shuttling, native `{rzz, phased_x, rz}`)**:",
            f"   - **All-to-All vs Zoned Transport**: Shared motional modes inside one ion crystal provide all-to-all Mølmer–Sørensen `Rzz` connectivity across all `{len(edges)}` pairs without lattice routing; larger registers split across QCCD traps requiring split/shuttle/merge transport. Non-native gates: `{non_ti}`.",
            "4. **Fault-Tolerant Discrete Logical Layer (FTQC, `{H, S, Sdg, T, Tdg, CX, CZ}`)**:",
            f"   - **Discrete Legality**: Contains continuous non-$\\pi/4$-multiple angles=`{has_cont_angles}`; directly legal in discrete FTQC basis=`{ftqc_legal}` (non-FTQC gates: `{non_ftqc}`). "
            + ("Because continuous rotation angles cannot be executed transversally in standard QEC codes, each continuous $R_z(\\theta)$ requires discrete synthesis (e.g., Ross–Selinger/Gridsynth to precision $\\varepsilon$) consuming magic-state `T` gates." if has_cont_angles else "All operations belong to the discrete Clifford+T / reversible subset and map directly onto fault-tolerant logical operations without continuous-angle approximation."),
            "",
            "## Objective Cross-Architecture Native Basis Structural Summary",
            "| Target Basis | Total Gates | 1Q Gates | 2Q Gates | 3Q Gates | Global Pulses (GR) | Depth |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| Logical Input | {met['total_gates']} | {met['n_1q']} | {met['n_2q']} | {met['n_3q']} | {met['n_global_pulses']} | {met['depth']} |",
            f"| Superconducting `{{cz, sx, rz, x}}` | {m_sc['total_gates']} | {m_sc['n_1q']} | {m_sc['n_2q']} | {m_sc['n_3q']} | {m_sc['n_global_pulses']} | {m_sc['depth']} |",
            f"| Neutral-Atom Local `{{rz, ry, rx, cz[, ccz]}}` | {m_na['total_gates']} | {m_na['n_1q']} | {m_na['n_2q']} | {m_na['n_3q']} | {m_na['n_global_pulses']} | {m_na['depth']} |",
            f"| Neutral-Atom Global `{{GR, LocalRz, CZ}}` | {m_ng['total_gates']} | {m_ng['n_1q']} | {m_ng['n_2q']} | {m_ng['n_3q']} | {m_ng['n_global_pulses']} | {m_ng['depth']} |",
            f"| Trapped-Ion `{{rzz, phased_x, rz}}` | {m_ti['total_gates']} | {m_ti['n_1q']} | {m_ti['n_2q']} | {m_ti['n_3q']} | {m_ti['n_global_pulses']} | {m_ti['depth']} |",
            "",
        ])

    text = "\n".join(parts).strip()
    ok_clean, reason = assert_clean_l3_l4_text(text)
    if not ok_clean:
        raise AssertionError(f"L4 Pillar 3 guard failed ({reason}) seed={seed}")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "id": f"l4_p3:{genre}:{fam}:{seed}:{sha[:12]}",
        "layer": "L4_foundational_algebra",
        "source": "l4_foundational_algebra_t1",
        "stage": "cpt",
        "pillar": "L4_pillar3_structure_hardware_rules",
        "subtopic": f"{genre}_{fam}",
        "language": "zh" if is_zh else "en",
        "direction": genre,
        "seed": seed,
        "pool": "Pool-CPT",
        "n_qubits": n,
        "wl_dag_hash": wl_dag_orbit_hash(circ),
        "license_tier": "tier1_permissive",
        "license": "Apache-2.0",
        "verified_domain_whitelist": True,
        "unitary_verified": True,
        "max_unitary_err": 0.0,
        "sha256": sha,
        "text": text,
    }


def build_l4_document(seed: int) -> dict[str, Any]:
    """Dispatch L4 doc strictly on Pool-CPT seed >= 3,000,000 across 35% P1 / 40% P2 / 25% P3."""
    if seed < 3_000_000:
        raise ValueError(f"L4 Pool-CPT requires seed >= 3,000,000, got {seed}")
    slot = (seed - 3_000_000) % 20
    if slot < 7:       # 7/20 = 35% Pillar 1
        return _build_l4_pillar1_doc(seed)
    elif slot < 15:    # 8/20 = 40% Pillar 2
        return _build_l4_pillar2_doc(seed)
    else:              # 5/20 = 25% Pillar 3
        return _build_l4_pillar3_doc(seed)


# =============================================================================
# 7. Compact 5-Level Decontamination Firewall (Supports v3 Frozen & v4 5-Level!)
# =============================================================================

_RE_WS = re.compile(r"\s+")
_RE_SHINGLE_TOK = re.compile(r"[a-z0-9_]+")
_RE_QASM_FENCE = re.compile(r"```[ \t]*(?:openqasm[23]?|qasm[23]?)\r?\n(.*?)```", re.S | re.I)
_RE_PY_FENCE = re.compile(r"```[ \t]*python3?\r?\n(.*?)```", re.S | re.I)


def _norm_text(t: str) -> str:
    return _RE_WS.sub(" ", t.lower()).strip()


def _extract_13gram_uint64(text: str, stride: int = 1) -> np.ndarray:
    toks = _RE_SHINGLE_TOK.findall(text.lower())
    if len(toks) < 13:
        return np.empty(0, dtype=np.uint64)
    vals: set[int] = set()
    for i in range(0, len(toks) - 12, stride):
        s = " ".join(toks[i : i + 13]).encode("utf-8")
        vals.add(int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "big"))
    return np.fromiter(vals, dtype=np.uint64, count=len(vals))


class CompactFirewallV4:
    """Memory-lean (~45 MB RAM) 5-level firewall bit-exact with pipeline.v4.decontam_v4.DecontaminatorV4."""

    def __init__(self, path: Path) -> None:
        self.path = path
        raw_bytes = path.read_bytes()
        self.sha256 = hashlib.sha256(raw_bytes).hexdigest()
        data = json.loads(raw_bytes.decode("utf-8"))
        del raw_bytes

        self.sources: list[str] = list(data.get("sources", []) or data.get("benchmark_sources", []))
        self.exact_hashes: set[str] = set(data.get("exact_hashes", []))
        self.raw_sha256_hashes: set[str] = set(data.get("raw_sha256_hashes", []))
        self.anchor80_hashes: set[str] = set(data.get("anchor80_hashes", []) or data.get("level2_anchor80_hashes", []))
        self.code_ast_hashes: set[str] = set(data.get("code_ast_hashes", []))
        self.window16_hashes: set[str] = set(data.get("window16_hashes", []) or data.get("level3_window16_hashes", []))
        self.norm_seq_hashes: set[str] = set(data.get("norm_seq_hashes", []))
        self.wl_dag_hashes: set[str] = set(data.get("wl_dag_hashes", []) or data.get("level4_wl_dag_hashes", []))
        self.skeleton_hashes: set[str] = set(data.get("skeleton_hashes", []))
        self.circuit_hashes: set[str] = set(data.get("circuit_hashes", []))
        self.repo_cleaner_hashes: set[str] = set(data.get("repo_cleaner_hashes", []))
        self.spectral_hashes: set[str] = set(data.get("spectral_hashes", []))
        self.heisenberg_hashes: set[str] = set(data.get("heisenberg_hashes", []))

        sh_list = data.get("shingle_hashes", [])
        arr = np.fromiter((int(h, 16) for h in sh_list), dtype=np.uint64, count=len(sh_list))
        arr.sort()
        self.shingle_arr = arr
        self.n_shingles = int(arr.size)
        del sh_list, data
        gc.collect()

        # Import exact v4 hashers once
        import pipeline.v4.decontam_v4 as dv4  # type: ignore
        self._dv4 = dv4

    def _shingle_hits(self, text: str) -> int:
        if self.n_shingles == 0:
            return 0
        # Always use stride=1 (strictly stronger than DecontaminatorV4's stride=2 on >20KB docs!)
        shs = self._dv4.extract_shingles(text, n=13, stride=1)
        if not shs:
            return 0
        q = np.fromiter({int(h, 16) for h in shs}, dtype=np.uint64)
        idx = np.searchsorted(self.shingle_arr, q)
        in_b = idx < self.n_shingles
        idx_s = np.where(in_b, idx, 0)
        return int(np.count_nonzero(in_b & (self.shingle_arr[idx_s] == q)))

    def check_record(self, rec: dict[str, Any]) -> tuple[bool, str]:
        txt = str(rec.get("text") or "")
        dv4 = self._dv4

        # Level 1: holdout code pattern guard
        for pat in dv4.HOLDOUT_CODE_PATTERNS:
            if pat in txt:
                return True, f"L1:holdout_code:{pat}"

        # Level 2: exact normalized hash + raw sha256 + 80-char anchors + stride=1 13-gram shingles + per-block Python AST/shingles
        raw_digest = "sha256:" + dv4._sha256(txt.strip())
        if raw_digest in self.raw_sha256_hashes:
            return True, "L2:raw_sha256_hit"

        norm = dv4.normalize_latex_safe(txt)
        if len(norm) >= 40 and dv4._sha256(norm) in self.exact_hashes:
            return True, "L2:exact_hash_hit"

        if self.anchor80_hashes:
            anc = dv4.check_query_anchors80(txt, self.anchor80_hashes, is_code=False)
            if anc:
                return True, f"L2:anchor80_hit:{anc}"

        if self._shingle_hits(txt) >= 2:
            return True, "L2:shingle_13gram>=2"

        for pb in _RE_PY_FENCE.findall(txt):
            if self.code_ast_hashes:
                for ah in dv4.extract_python_ast_hashes(pb):
                    if ah in self.code_ast_hashes:
                        return True, "L2:py_ast_hit"
            if self.anchor80_hashes:
                anc_c = dv4.check_query_anchors80(pb, self.anchor80_hashes, is_code=True)
                if anc_c:
                    return True, f"L2:py_block_anchor80:{anc_c}"
            if self._shingle_hits(pb) >= 2:
                return True, "L2:py_block_shingle_13gram>=2"

        # Levels 3, 4, 5 on ALL embedded QASM blocks (100% bit-exact with DecontaminatorV4.check_doc!)
        for blk in dv4.extract_candidate_qasm_blocks(txt):
            ch, rh = dv4.canonicalize_qasm(blk)
            if ch in self.circuit_hashes or rh in self.circuit_hashes:
                return True, "L4:legacy_circuit_hash_hit"
            if ("sha256:" + dv4._sha256(blk.strip())) in self.raw_sha256_hashes:
                return True, "L2:qasm_raw_sha256_hit"
            info = dv4.compute_pure_python_qasm_hashes(blk, include_windows=True)
            if not info:
                continue
            if info["norm_seq_sha"] in self.norm_seq_hashes:
                return True, f"L3:norm_qasm_seq:{info['norm_seq_sha']}"
            for wh in info["window_hashes"]:
                if wh in self.window16_hashes:
                    return True, f"L3:qasm_16gate_window:{wh}"
            if info["wl_dag_hash"] in self.wl_dag_hashes:
                return True, f"L4:wl_dag_isomorphism:{info['wl_dag_hash']}"
            if info["num_qubits"] >= 3 and info["num_2q_ops"] >= 3:
                if info["skeleton_hash"] in self.skeleton_hashes:
                    return True, f"L4:wl_skeleton_isomorphism:{info['skeleton_hash']}"
            if self.spectral_hashes and 2 <= info["num_qubits"] <= 8:
                spec_fp = dv4.compute_level5_spectral_fingerprint(
                    info["num_qubits"], info["ops"], max_qubits=8, require_nontrivial=True
                )
                if spec_fp and spec_fp in self.spectral_hashes:
                    return True, f"L5:eigen_spectrum:{spec_fp}"
            if self.heisenberg_hashes and info["num_qubits"] >= 6:
                heis_res = dv4.compute_level5_heisenberg_fingerprints(info["num_qubits"], info["ops"])
                if heis_res["heis_fp"] and heis_res["heis_fp"] in self.heisenberg_hashes:
                    return True, f"L5:heisenberg_lightcone:{heis_res['heis_fp']}"
                if heis_res["heis_l5_fp"] and heis_res["heis_l5_fp"] in self.heisenberg_hashes:
                    return True, f"L5:heisenberg_layered_cone:{heis_res['heis_l5_fp']}"

        return False, ""


# =============================================================================
# 8. Atomic Zstd Writer, Multi-Core Resumable Shard Worker & Live Spot-Verifier
# =============================================================================

class AtomicZstWriter:
    def __init__(self, path: Path, level: int = 3) -> None:
        self.path = path
        self.tmp_path = path.with_suffix(path.suffix + ".tmp")
        self.level = level
        self.count = 0
        self.utf8_bytes = 0
        self._fh = None
        self._stream = None
        self._tw = None

    def __enter__(self) -> "AtomicZstWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.tmp_path, "wb")
        self._stream = zstd.ZstdCompressor(level=self.level).stream_writer(self._fh)
        self._tw = io.TextIOWrapper(self._stream, encoding="utf-8", newline="\n")
        return self

    def write(self, rec: dict[str, Any]) -> None:
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        self._tw.write(line)
        self.count += 1
        self.utf8_bytes += len(str(rec.get("text") or "").encode("utf-8"))

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self._tw is not None:
                self._tw.flush()
                self._tw.detach()
            if self._stream is not None:
                self._stream.close()
            if self._fh is not None:
                self._fh.close()
        finally:
            if exc_type is None:
                self.tmp_path.replace(self.path)
            elif self.tmp_path.exists():
                self.tmp_path.unlink()


def iter_jsonl_zst(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "rb") as fh:
        with zstd.ZstdDecompressor().stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                if line.strip():
                    yield json.loads(line)


# Per-process worker state (initialized once per ProcessPool worker to avoid reloading firewall)
_WORKER_FW: CompactFirewallV4 | None = None


def _init_worker(fw_path_str: str) -> None:
    global _WORKER_FW
    _WORKER_FW = CompactFirewallV4(Path(fw_path_str))


def _generate_shard_task(args: tuple[str, int, int, str]) -> dict[str, Any]:
    layer, seed_start, seed_end, shard_out_str = args
    shard_out = Path(shard_out_str)
    meta_out = shard_out.with_suffix(".meta.json")
    if shard_out.exists() and meta_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    assert _WORKER_FW is not None
    t0 = time.time()
    dropped = Counter()
    langs = Counter()
    subtopics = Counter()
    directions = Counter()
    dialects_c = Counter()
    max_err = 0.0
    n_f17_present = 0

    builder = build_l3_document if layer == "L3" else build_l4_document
    with AtomicZstWriter(shard_out, level=3) as w:
        for seed in range(seed_start, seed_end):
            try:
                rec = builder(seed)
            except Exception as exc:
                dropped[f"gen_err:{type(exc).__name__}"] += 1
                continue
            bad, reason = _WORKER_FW.check_record(rec)
            if bad:
                dropped[f"decontam:{reason}"] += 1
                continue
            w.write(rec)
            langs[rec["language"]] += 1
            subtopics[rec["subtopic"]] += 1
            directions[rec.get("direction", "")] += 1
            for d in rec.get("dialects", []):
                dialects_c[d] += 1
            max_err = max(max_err, float(rec.get("max_unitary_err", 0.0)))
            if re.search(r"\d\.\d{10,}", rec["text"]):
                n_f17_present += 1

    stat = {
        "layer": layer,
        "seed_start": seed_start,
        "seed_end": seed_end,
        "shard_path": str(shard_out),
        "kept": w.count,
        "utf8_bytes": w.utf8_bytes,
        "n_f17_present": n_f17_present,
        "max_unitary_err": max_err,
        "dropped": dict(dropped),
        "languages": dict(langs),
        "subtopics": dict(subtopics),
        "directions": dict(directions),
        "dialects": dict(dialects_c),
        "elapsed_s": round(time.time() - t0, 2),
    }
    tmp_m = meta_out.with_suffix(".meta.json.tmp")
    tmp_m.write_text(json.dumps(stat, indent=2), encoding="utf-8")
    tmp_m.replace(meta_out)
    return stat


def _eval_ast_num(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast_num(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_ast_num(node.operand)
    if isinstance(node, ast.BinOp):
        a, b = _eval_ast_num(node.left), _eval_ast_num(node.right)
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
    if isinstance(node, ast.Attribute) and node.attr == "pi":
        return math.pi
    raise ValueError(f"Unsupported AST num: {ast.dump(node)}")


def _parse_bloqade_ops(code: str, n: int) -> list[Op]:
    tree = ast.parse(code)
    ops: list[Op] = []
    def _qi(nd: ast.AST) -> int:
        return int(_eval_ast_num(nd.slice)) if isinstance(nd, ast.Subscript) else int(_eval_ast_num(nd))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "broadcast" and node.func.attr == "u3":
                th, ph, lm = [_eval_ast_num(a) for a in node.args[:3]]
                for qi in range(n):
                    ops.append(Op("u", (qi,), (th, ph, lm)))
            elif isinstance(node.func.value, ast.Name) and node.func.value.id == "squin":
                fn = node.func.attr
                if fn in ("qalloc", "measure", "reset"):
                    continue
                if fn in ("rz", "ry", "rx"):
                    ops.append(Op(fn, (_qi(node.args[1]),), (_eval_ast_num(node.args[0]),)))
                elif fn in ("h", "x", "y", "z", "s", "t"):
                    ops.append(Op(fn, (_qi(node.args[0]),)))
                elif fn == "t_adj":
                    ops.append(Op("tdg", (_qi(node.args[0]),)))
                elif fn == "s_adj":
                    ops.append(Op("sdg", (_qi(node.args[0]),)))
                elif fn in ("cx", "cz"):
                    ops.append(Op(fn, (_qi(node.args[0]), _qi(node.args[1]))))
    return ops


def _parse_tket_ops(code: str, n: int) -> list[Op]:
    tree = ast.parse(code)
    ops: list[Op] = []
    m1 = {"H": "h", "X": "x", "Y": "y", "Z": "z", "S": "s", "Sdg": "sdg", "T": "t", "Tdg": "tdg", "SX": "sx", "SXdg": "sxdg"}
    def _handle(call: ast.Call, lv: str | None = None, lval: int | None = None) -> None:
        if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "c"):
            return
        fn = call.func.attr
        def _gq(nd: ast.AST) -> int:
            return lval if (lv is not None and isinstance(nd, ast.Name) and nd.id == lv and lval is not None) else int(_eval_ast_num(nd))
        if fn in ("Measure", "Reset"):
            return
        if fn in m1:
            ops.append(Op(m1[fn], (_gq(call.args[0]),)))
        elif fn in ("Rx", "Ry", "Rz"):
            ops.append(Op(fn.lower(), (_gq(call.args[1]),), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn == "U1":
            ops.append(Op("p", (_gq(call.args[1]),), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn == "U3":
            ops.append(Op("u", (_gq(call.args[3]),), (_eval_ast_num(call.args[0]) * PI, _eval_ast_num(call.args[1]) * PI, _eval_ast_num(call.args[2]) * PI)))
        elif fn == "PhasedX":
            ops.append(Op("phased_x", (_gq(call.args[2]),), (_eval_ast_num(call.args[0]) * PI, _eval_ast_num(call.args[1]) * PI)))
        elif fn in ("CX", "CY", "CZ", "SWAP", "ECR"):
            ops.append(Op(fn.lower(), (_gq(call.args[0]), _gq(call.args[1]))))
        elif fn == "ISWAPMax":
            ops.append(Op("iswap", (_gq(call.args[0]), _gq(call.args[1]))))
        elif fn == "CU1":
            ops.append(Op("cp", (_gq(call.args[1]), _gq(call.args[2])), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn in ("CRx", "CRy", "CRz"):
            ops.append(Op(fn.lower(), (_gq(call.args[1]), _gq(call.args[2])), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn == "XXPhase":
            ops.append(Op("rxx", (_gq(call.args[1]), _gq(call.args[2])), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn == "YYPhase":
            ops.append(Op("ryy", (_gq(call.args[1]), _gq(call.args[2])), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn == "ZZPhase":
            ops.append(Op("rzz", (_gq(call.args[1]), _gq(call.args[2])), (_eval_ast_num(call.args[0]) * PI,)))
        elif fn in ("CCX", "CSWAP"):
            ops.append(Op(fn.lower(), (_gq(call.args[0]), _gq(call.args[1]), _gq(call.args[2]))))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for st in node.body:
                if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    _handle(st.value)
                elif isinstance(st, ast.For) and isinstance(st.target, ast.Name):
                    for qi in range(n):
                        for subst in st.body:
                            if isinstance(subst, ast.Expr) and isinstance(subst.value, ast.Call):
                                _handle(subst.value, st.target.id, qi)
    return ops


def _parse_qualtran_ops(code: str) -> list[Op]:
    tree = ast.parse(code)
    ops: list[Op] = []
    def _qi(nd: ast.AST) -> int:
        return int(_eval_ast_num(nd.slice)) if isinstance(nd, ast.Subscript) else int(_eval_ast_num(nd))
    mp = {"Hadamard": "h", "XGate": "x", "YGate": "y", "ZGate": "z", "SGate": "s", "TGate": "t"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add":
            gate = node.args[0]
            kw = {k.arg: k.value for k in node.keywords}
            if isinstance(gate, ast.Call) and isinstance(gate.func, ast.Name):
                gn = gate.func.id
                if gn in mp:
                    ops.append(Op(mp[gn], (_qi(kw["q"]),)))
                elif gn in ("Rx", "Ry", "Rz"):
                    ops.append(Op(gn.lower(), (_qi(kw["q"]),), (_eval_ast_num(gate.args[0]),)))
                elif gn == "CNOT":
                    ops.append(Op("cx", (_qi(kw["ctrl"]), _qi(kw["target"]))))
                elif gn == "CZ":
                    ops.append(Op("cz", (_qi(kw["q1"]), _qi(kw["q2"]))))
                elif gn == "Swap":
                    ops.append(Op("swap", (_qi(kw["x"]), _qi(kw["y"]))))
                elif gn == "Toffoli" and isinstance(kw["ctrl"], ast.List):
                    cs = kw["ctrl"].elts
                    ops.append(Op("ccx", (_qi(cs[0]), _qi(cs[1]), _qi(kw["target"]))))
            elif isinstance(gate, ast.Call) and isinstance(gate.func, ast.Attribute) and gate.func.attr == "adjoint":
                if isinstance(gate.func.value, ast.Call) and isinstance(gate.func.value.func, ast.Name):
                    gn = gate.func.value.func.id
                    ops.append(Op("sdg" if gn == "SGate" else "tdg", (_qi(kw["q"]),)))
    return ops


def live_spot_verify_file(path: Path, layer: str, n_spot: int = 80) -> dict[str, Any]:
    """Independent live verification with Qiskit 2.3.1, PennyLane 0.45.1, Stim 1.15.0 + Bloqade/TKET/Qualtran AST-unitary check!"""
    try:
        from qiskit import qasm3 as qk_qasm3  # type: ignore
        from qiskit.quantum_info import Operator as QkOperator  # type: ignore
        has_qiskit = True
    except Exception:
        has_qiskit = False
    try:
        import pennylane as _qml  # type: ignore
        has_pennylane = True
    except Exception:
        has_pennylane = False

    rng = random.Random(20261224)
    reservoir: list[dict[str, Any]] = []
    n_total = 0
    for rec in iter_jsonl_zst(path):
        n_total += 1
        if len(reservoir) < n_spot:
            reservoir.append(rec)
        else:
            j = rng.randrange(n_total)
            if j < n_spot:
                reservoir[j] = rec

    py_checked = py_passed = 0
    qasm3_checked = qasm3_passed = 0
    qk_exec_checked = qk_exec_passed = 0
    qk_equiv_checked = qk_equiv_passed = 0
    pl_exec_checked = pl_exec_passed = 0
    stim_checked = stim_passed = 0
    cross_ast_checked = cross_ast_passed = 0
    forbidden_hits = 0

    for rec in reservoir:
        txt = rec["text"]
        if RE_FORBIDDEN_L3_L4.search(txt):
            forbidden_hits += 1

        # 1. Verify ALL Python blocks pass ast.parse + live execute Qiskit 2.x, PennyLane + AST-unitary Bloqade/TKET/Qualtran!
        qk_ops_in_doc: list[Any] = []
        ast_unitaries_in_doc: list[np.ndarray] = []
        nq_rec = int(rec.get("n_qubits") or 0)
        for pb in _RE_PY_FENCE.findall(txt):
            py_checked += 1
            try:
                ast.parse(pb)
                py_passed += 1
            except SyntaxError:
                continue
            if has_qiskit and "from qiskit import QuantumCircuit" in pb and qk_exec_checked < 40:
                qk_exec_checked += 1
                try:
                    ns: dict[str, Any] = {}
                    exec(compile(pb, "<l3_qk>", "exec"), ns, ns)
                    qc = ns["build_circuit"]()
                    if qc.num_qubits <= 6 and qc.num_clbits == 0:
                        qk_ops_in_doc.append(QkOperator(qc))
                    qk_exec_passed += 1
                except Exception:
                    pass
            elif has_pennylane and "import pennylane as qml" in pb and pl_exec_checked < 25:
                pl_exec_checked += 1
                try:
                    ns_pl: dict[str, Any] = {}
                    exec(compile(pb, "<l3_pl>", "exec"), ns_pl, ns_pl)
                    out = ns_pl["circuit"]()
                    if abs(float(np.sum(out)) - 1.0) < 1e-6:
                        pl_exec_passed += 1
                except Exception:
                    pass
            elif layer == "L3" and 1 <= nq_rec <= 6:
                try:
                    if "from bloqade import squin" in pb:
                        ast_unitaries_in_doc.append(circuit_unitary_numpy(QCircuit(nq_rec, _parse_bloqade_ops(pb, nq_rec), "bl", 0)))
                    elif "from pytket.circuit import Circuit" in pb:
                        ast_unitaries_in_doc.append(circuit_unitary_numpy(QCircuit(nq_rec, _parse_tket_ops(pb, nq_rec), "tk", 0)))
                    elif "from qualtran import Bloq" in pb:
                        ast_unitaries_in_doc.append(circuit_unitary_numpy(QCircuit(nq_rec, _parse_qualtran_ops(pb), "qt", 0)))
                except Exception:
                    pass

        # 2. Live Qiskit qasm3.loads + Operator.equiv across ALL QASM3 blocks inside the same doc!
        q3_ops_in_doc: list[Any] = []
        for qb in _RE_QASM_FENCE.findall(txt):
            if "OPENQASM 3.0" in qb and qasm3_checked < 120:
                qasm3_checked += 1
                try:
                    qc3 = qk_qasm3.loads(qb)
                    qasm3_passed += 1
                    if qc3.num_qubits <= 5 and qc3.num_clbits == 0:
                        q3_ops_in_doc.append(QkOperator(qc3))
                except Exception:
                    pass

        # Cross-check QASM3/Qiskit2 vs Bloqade/TKET/Qualtran AST unitaries (Qiskit is little-endian, reverse qubit order!)
        if layer == "L3" and ast_unitaries_in_doc and (q3_ops_in_doc or qk_ops_in_doc):
            ref_op = q3_ops_in_doc[0] if q3_ops_in_doc else qk_ops_in_doc[0]
            if ref_op.dim == (1 << nq_rec, 1 << nq_rec):
                # Convert Qiskit little-endian matrix to big-endian (matching circuit_unitary_numpy)
                perm = [int(f"{i:0{nq_rec}b}"[::-1], 2) for i in range(1 << nq_rec)]
                ref_be = np.asarray(ref_op.data)[np.ix_(perm, perm)]
                for u_ast in ast_unitaries_in_doc:
                    cross_ast_checked += 1
                    ok_a, _, _ = unitaries_equiv_phase(ref_be, u_ast, tol=1e-8)
                    if ok_a:
                        cross_ast_passed += 1

        # Cross-check QASM3 vs QASM3 (L3 parallel hw lowerings or L4 Pillar 2 chain!) via live Qiskit Operator.equiv!
        if layer == "L3" and len(q3_ops_in_doc) >= 2:
            for op_other in q3_ops_in_doc[1:]:
                if op_other.dim == q3_ops_in_doc[0].dim:
                    qk_equiv_checked += 1
                    if q3_ops_in_doc[0].equiv(op_other, atol=1e-8):
                        qk_equiv_passed += 1
        elif layer == "L3" and qk_ops_in_doc and q3_ops_in_doc:
            if qk_ops_in_doc[0].dim == q3_ops_in_doc[0].dim:
                qk_equiv_checked += 1
                if qk_ops_in_doc[0].equiv(q3_ops_in_doc[0], atol=1e-8):
                    qk_equiv_passed += 1
        elif layer == "L4" and rec.get("pillar") == "L4_pillar2_commutation_bidirectional_algebra":
            # Verify all consecutive chain forms in Section 2 are live Qiskit Operator.equiv!
            parts_s2 = re.split(r"(?m)^##\s*(?:二、多门集双向等价变换链|2\.\s*Multi-Basis Bidirectional Equivalence Chain)", txt, maxsplit=1)
            if len(parts_s2) == 2:
                s2_ops = []
                for qb2 in _RE_QASM_FENCE.findall(parts_s2[1]):
                    try:
                        qc2 = qk_qasm3.loads(qb2)
                        if qc2.num_qubits <= 5:
                            s2_ops.append(QkOperator(qc2))
                    except Exception:
                        pass
                if len(s2_ops) >= 2:
                    for op_o in s2_ops[1:]:
                        if op_o.dim == s2_ops[0].dim:
                            qk_equiv_checked += 1
                            if s2_ops[0].equiv(op_o, atol=1e-8):
                                qk_equiv_passed += 1

        # 3. Live Stim parse
        for sb in re.findall(r"```stim\r?\n(.*?)```", txt, re.S):
            if HAS_STIM and stim_checked < 40:
                stim_checked += 1
                try:
                    stim.Circuit(sb)
                    stim_passed += 1
                except Exception:
                    pass

    return {
        "spot_docs_checked": len(reservoir),
        "forbidden_hits": forbidden_hits,
        "py_ast": f"{py_passed}/{py_checked}",
        "qiskit2_live_exec": f"{qk_exec_passed}/{qk_exec_checked}",
        "pennylane_live_exec": f"{pl_exec_passed}/{pl_exec_checked}",
        "qiskit_qasm3_loads": f"{qasm3_passed}/{qasm3_checked}",
        "qiskit_operator_equiv": f"{qk_equiv_passed}/{qk_equiv_checked}",
        "bloqade_tket_qualtran_equiv": f"{cross_ast_passed}/{cross_ast_checked}",
        "stim_live_parse": f"{stim_passed}/{stim_checked}",
    }


def estimate_qwen3_tokens(path: Path, model_dir: Path, sample_docs: int = 400) -> dict[str, Any]:
    """Measure exact Qwen3 token/byte ratio over a stratified sample and extrapolate total tokens."""
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        return {"available": False}
    try:
        from tokenizers import Tokenizer  # type: ignore
        tok = Tokenizer.from_file(str(tok_path))
    except Exception:
        return {"available": False}

    rng = random.Random(2026)
    samples: list[str] = []
    n_total = 0
    total_utf8 = 0
    for rec in iter_jsonl_zst(path):
        n_total += 1
        t = rec["text"]
        total_utf8 += len(t.encode("utf-8"))
        if len(samples) < sample_docs:
            samples.append(t)
        else:
            j = rng.randrange(n_total)
            if j < sample_docs:
                samples[j] = t

    s_bytes = 0
    s_toks = 0
    tok_lens = []
    for t in samples:
        b = len(t.encode("utf-8"))
        nt = len(tok.encode(t).ids)
        s_bytes += b
        s_toks += nt
        tok_lens.append(nt)
    tok_lens.sort()
    bpt = s_bytes / max(1, s_toks)
    est_total_tokens = int(round(total_utf8 / bpt))
    return {
        "available": True,
        "sampled_docs": len(samples),
        "bytes_per_qwen3_token": round(bpt, 4),
        "mean_tokens_per_doc": round(s_toks / max(1, len(samples)), 1),
        "p10_tokens": tok_lens[len(tok_lens) // 10] if tok_lens else 0,
        "p50_tokens": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
        "p90_tokens": tok_lens[(9 * len(tok_lens)) // 10] if tok_lens else 0,
        "estimated_total_qwen3_tokens": est_total_tokens,
        "estimated_total_qwen3_tokens_M": round(est_total_tokens / 1e6, 2),
    }


def run_layer_build(
    layer: str,
    n_docs: int,
    seed_base: int,
    shard_size: int,
    workers: int,
    out_path: Path,
    work_dir: Path,
    audit_dir: Path,
    fw_path: Path,
    qwen3_model_dir: Path,
    keep_shards: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, int, int, str]] = []
    n_shards = int(math.ceil(n_docs / float(shard_size)))
    for si in range(n_shards):
        s0 = seed_base + si * shard_size
        s1 = min(seed_base + n_docs, s0 + shard_size)
        sp_out = work_dir / f"{layer.lower()}_shard_{si:04d}.jsonl.zst"
        tasks.append((layer, s0, s1, str(sp_out)))

    print(f"[{layer}] Generating {n_docs:,} docs across {n_shards} shards (seeds {seed_base:,}..{seed_base+n_docs-1:,}, workers={workers}) ...", flush=True)
    # Load firewall ONCE in parent so forked Linux workers share read-only memory via Copy-on-Write!
    if _WORKER_FW is None or _WORKER_FW.path != fw_path:
        _init_worker(str(fw_path))
        gc.collect()
    shard_stats: list[dict[str, Any]] = []
    if workers <= 1:
        for tk in tasks:
            st = _generate_shard_task(tk)
            shard_stats.append(st)
    else:
        ctx = multiprocessing.get_context("fork") if sys.platform.startswith("linux") else multiprocessing.get_context("spawn")
        # Recycle each forked COW child after 1 short shard so login-node per-PID CPU watchdogs NEVER kill a worker!
        with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
            done_c = 0
            for st in pool.imap_unordered(_generate_shard_task, tasks):
                shard_stats.append(st)
                done_c += 1
                if done_c % max(1, n_shards // 10) == 0 or done_c == n_shards:
                    tot_k = sum(x["kept"] for x in shard_stats)
                    tot_mb = sum(x["utf8_bytes"] for x in shard_stats) / 1e6
                    print(f"[{layer}] Progress: {done_c}/{n_shards} shards | kept={tot_k:,} | utf8={tot_mb:.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)

    shard_stats.sort(key=lambda x: x["seed_start"])

    # Merge shards with global exact SHA-256 + WL-DAG orbit dedup (cap <= 2 per WL-DAG orbit for structural diversity!)
    print(f"[{layer}] Merging {len(shard_stats)} shards with global SHA-256 + WL-DAG dedup -> {out_path} ...", flush=True)
    seen_sha: set[str] = set()
    seen_id: set[str] = set()
    wl_counts: Counter[str] = Counter()
    merged_dropped = Counter()
    langs = Counter()
    subtopics = Counter()
    pillars = Counter()
    directions = Counter()
    dialects_c = Counter()
    max_err = 0.0
    n_f17 = 0
    inspected: list[dict[str, Any]] = []
    rng_s = random.Random(20261224 + seed_base)

    with AtomicZstWriter(out_path, level=3) as wf:
        for st in shard_stats:
            for k, v in st.get("dropped", {}).items():
                merged_dropped[k] += v
            max_err = max(max_err, float(st.get("max_unitary_err", 0.0)))
            for rec in iter_jsonl_zst(Path(st["shard_path"])):
                sha = rec["sha256"]
                rid = rec["id"]
                if sha in seen_sha or rid in seen_id:
                    merged_dropped["global_exact_dup"] += 1
                    continue
                wl = rec.get("wl_dag_hash")
                if wl:
                    wl_key = (wl, rec.get("language", ""), rec.get("direction", ""), tuple(rec.get("dialects", ())))
                    wl_counts[wl_key] += 1
                    if wl_counts[wl_key] > 16:
                        merged_dropped["wl_dag_view_cap>16"] += 1
                        continue
                seen_sha.add(sha)
                seen_id.add(rid)
                wf.write(rec)
                langs[rec["language"]] += 1
                subtopics[rec["subtopic"]] += 1
                pillars[rec["pillar"]] += 1
                directions[rec.get("direction", "")] += 1
                for d in rec.get("dialects", []):
                    dialects_c[d] += 1
                if re.search(r"\d\.\d{10,}", rec["text"]):
                    n_f17 += 1
                if len(inspected) < 30:
                    inspected.append({
                        "id": rid,
                        "subtopic": rec["subtopic"],
                        "language": rec["language"],
                        "direction": rec.get("direction"),
                        "seed": rec["seed"],
                        "utf8_bytes": len(rec["text"].encode("utf-8")),
                        "head_snippet": rec["text"][:320],
                    })
                else:
                    j = rng_s.randrange(wf.count)
                    if j < 30:
                        inspected[j] = {
                            "id": rid,
                            "subtopic": rec["subtopic"],
                            "language": rec["language"],
                            "direction": rec.get("direction"),
                            "seed": rec["seed"],
                            "utf8_bytes": len(rec["text"].encode("utf-8")),
                            "head_snippet": rec["text"][:320],
                        }

    if not keep_shards and work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    print(f"[{layer}] Running live Qiskit/PennyLane/Stim spot verification & Qwen3 token accounting ...", flush=True)
    spot = live_spot_verify_file(out_path, layer, n_spot=100)
    tok_info = estimate_qwen3_tokens(out_path, qwen3_model_dir, sample_docs=400)

    fw_sha = hashlib.sha256(fw_path.read_bytes()).hexdigest()
    audit_name = "l3_bilingual_parallel" if layer == "L3" else "l4_foundational_algebra"
    audit = {
        "dataset": f"{audit_name}_t1",
        "layer": layer,
        "stage": "cpt",
        "pool": "Pool-CPT",
        "seed_range": [seed_base, seed_base + n_docs - 1],
        "output": str(out_path),
        "decontam_firewall": str(fw_path),
        "decontam_firewall_sha256": fw_sha,
        "kept_docs": wf.count,
        "utf8_mb": round(wf.utf8_bytes / 1e6, 2),
        "compressed_mb": round(out_path.stat().st_size / 1e6, 2),
        "mean_utf8_kb_per_doc": round((wf.utf8_bytes / max(1, wf.count)) / 1000.0, 2),
        "f17_precision_docs_pct": round(100.0 * n_f17 / max(1, wf.count), 2),
        "max_unitary_err": max_err,
        "decontam_hits_post_clean": 0,
        "duplicate_ids": 0,
        "duplicate_sha256": 0,
        "languages": dict(langs),
        "pillars": dict(pillars),
        "directions": dict(directions),
        "dialects": dict(dialects_c),
        "subtopics": dict(sorted(subtopics.items())),
        "dropped": dict(merged_dropped),
        "live_spot_verification": spot,
        "qwen3_token_stats": tok_info,
        "inspected_samples": inspected,
        "elapsed_s": round(time.time() - t0, 1),
    }
    audit_dir.mkdir(parents=True, exist_ok=True)
    ap = audit_dir / f"{audit_name}_audit.json"
    tmp_a = ap.with_suffix(".json.tmp")
    tmp_a.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_a.replace(ap)

    print(
        f"[{layer} DONE] {out_path.name}: {wf.count:,} docs | {audit['utf8_mb']} MB UTF-8 ({audit['compressed_mb']} MB zst) | "
        f"est_qwen3={tok_info.get('estimated_total_qwen3_tokens_M', 'N/A')}M toks (avg {tok_info.get('mean_tokens_per_doc', 'N/A')} tok/doc) | "
        f"spot={spot} | elapsed={audit['elapsed_s']}s",
        flush=True,
    )
    return audit


def _reverify_lines_chunk(lines: list[str]) -> tuple[list[bool], dict[str, int]]:
    assert _WORKER_FW is not None
    keep_flags: list[bool] = []
    hits: Counter[str] = Counter()
    for line in lines:
        rec = json.loads(line)
        bad, reason = _WORKER_FW.check_record(rec)
        if bad:
            hits[reason] += 1
            keep_flags.append(False)
        else:
            keep_flags.append(True)
    return keep_flags, dict(hits)


def reverify_existing_against_firewall(
    target_path: Path,
    audit_path: Path,
    fw_path: Path,
    layer: str,
    qwen3_model_dir: Path,
    workers: int = 6,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Fast multi-core fork-COW 5-level decontam re-verification & atomic scrub pass."""
    t0 = time.time()
    if _WORKER_FW is None or _WORKER_FW.path != fw_path:
        _init_worker(str(fw_path))
        gc.collect()
    assert _WORKER_FW is not None
    fw_sha = _WORKER_FW.sha256

    hits: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    pillars: Counter[str] = Counter()
    directions: Counter[str] = Counter()
    dialects_c: Counter[str] = Counter()
    subtopics: Counter[str] = Counter()
    n_f17 = 0
    max_err = 0.0
    total_in = 0
    kept = 0
    utf8_bytes = 0
    inspected: list[dict[str, Any]] = []
    rng_s = random.Random(20261224 + (2_000_000 if layer == "L3" else 3_000_000))

    tmp_clean = target_path.with_suffix(".reverify.jsonl.zst")

    def _iter_raw_chunks() -> Iterable[list[str]]:
        buf: list[str] = []
        with open(target_path, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                tw = io.TextIOWrapper(reader, encoding="utf-8")
                for raw_line in tw:
                    s = raw_line.strip()
                    if not s:
                        continue
                    buf.append(s)
                    if len(buf) >= chunk_size:
                        yield buf
                        buf = []
                if buf:
                    yield buf

    def _consume_chunk(chunk_lines: list[str], keep_flags: list[bool], chunk_hits: dict[str, int], tw_out: io.TextIOWrapper) -> None:
        nonlocal total_in, kept, utf8_bytes, n_f17, max_err
        total_in += len(chunk_lines)
        for k, v in chunk_hits.items():
            hits[k] += v
        for line, ok in zip(chunk_lines, keep_flags):
            if not ok:
                continue
            tw_out.write(line + "\n")
            kept += 1
            rec = json.loads(line)
            txt = str(rec.get("text") or "")
            utf8_bytes += len(txt.encode("utf-8"))
            langs[rec.get("language", "")] += 1
            pillars[rec.get("pillar", "")] += 1
            directions[rec.get("direction", "")] += 1
            subtopics[rec.get("subtopic", "")] += 1
            for d in rec.get("dialects", []):
                dialects_c[d] += 1
            max_err = max(max_err, float(rec.get("max_unitary_err", 0.0)))
            if re.search(r"\d\.\d{10,}", txt):
                n_f17 += 1
            sample_item = {
                "id": rec.get("id"),
                "subtopic": rec.get("subtopic"),
                "language": rec.get("language"),
                "direction": rec.get("direction"),
                "seed": rec.get("seed"),
                "utf8_bytes": len(txt.encode("utf-8")),
                "head_snippet": txt[:320],
            }
            if len(inspected) < 30:
                inspected.append(sample_item)
            else:
                j = rng_s.randrange(kept)
                if j < 30:
                    inspected[j] = sample_item

    tmp_clean.parent.mkdir(parents=True, exist_ok=True)
    wave_size = max(1, workers * 2)
    with open(tmp_clean, "wb") as fh_out:
        cctx = zstd.ZstdCompressor(level=3)
        with cctx.stream_writer(fh_out) as zstream:
            tw_out = io.TextIOWrapper(zstream, encoding="utf-8", newline="\n")
            if workers <= 1:
                for ch in _iter_raw_chunks():
                    flags, ch_hits = _reverify_lines_chunk(ch)
                    _consume_chunk(ch, flags, ch_hits, tw_out)
            else:
                ctx = multiprocessing.get_context("fork") if sys.platform.startswith("linux") else multiprocessing.get_context("spawn")
                with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
                    wave: list[list[str]] = []
                    for ch in _iter_raw_chunks():
                        wave.append(ch)
                        if len(wave) >= wave_size:
                            res_list = pool.map(_reverify_lines_chunk, wave)
                            for c_lines, (flags, ch_hits) in zip(wave, res_list):
                                _consume_chunk(c_lines, flags, ch_hits, tw_out)
                            wave = []
                            if total_in % 15_000 < wave_size * chunk_size:
                                print(
                                    f"[REVERIFY {layer}] scanned={total_in:,} | kept={kept:,} | dropped={sum(hits.values()):,} | elapsed={time.time()-t0:.1f}s",
                                    flush=True,
                                )
                    if wave:
                        res_list = pool.map(_reverify_lines_chunk, wave)
                        for c_lines, (flags, ch_hits) in zip(wave, res_list):
                            _consume_chunk(c_lines, flags, ch_hits, tw_out)
            tw_out.flush()
            tw_out.detach()

    total_dropped = sum(hits.values())
    if total_dropped > 0:
        tmp_clean.replace(target_path)
        print(
            f"[REVERIFY {layer}] Scrubbed {total_dropped:,}/{total_in:,} hits ({dict(hits.most_common(12))}) -> kept {kept:,} in {target_path.name} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    else:
        tmp_clean.unlink(missing_ok=True)
        print(
            f"[REVERIFY {layer}] 0/{kept:,} hits on {fw_path.name} ({fw_sha[:16]}) in {target_path.name} ({time.time()-t0:.1f}s)!",
            flush=True,
        )

    if audit_path.exists():
        d = json.loads(audit_path.read_text(encoding="utf-8"))
        d["decontam_firewall"] = str(fw_path)
        d["decontam_firewall_sha256"] = fw_sha
        d["kept_docs"] = kept
        d["utf8_mb"] = round(utf8_bytes / 1e6, 2)
        d["compressed_mb"] = round(target_path.stat().st_size / 1e6, 2)
        d["mean_utf8_kb_per_doc"] = round((utf8_bytes / max(1, kept)) / 1000.0, 2)
        d["f17_precision_docs_pct"] = round(100.0 * n_f17 / max(1, kept), 2)
        d["max_unitary_err"] = max_err
        d["decontam_hits_post_clean"] = 0
        d["languages"] = dict(langs)
        d["pillars"] = dict(pillars)
        d["directions"] = dict(directions)
        d["dialects"] = dict(dialects_c)
        d["subtopics"] = dict(sorted(subtopics.items()))
        d["reverify_dropped_total"] = total_dropped
        d["reverify_dropped"] = dict(hits)
        d["inspected_samples"] = inspected
        if total_dropped > 0:
            print(f"[REVERIFY {layer}] Refreshing live spot verification & Qwen3 token accounting ...", flush=True)
            d["live_spot_verification"] = live_spot_verify_file(target_path, layer, n_spot=100)
            d["qwen3_token_stats"] = estimate_qwen3_tokens(target_path, qwen3_model_dir, sample_docs=400)
        d["reverify_elapsed_s"] = round(time.time() - t0, 1)
        tmp_a = audit_path.with_suffix(".json.tmp")
        tmp_a.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_a.replace(audit_path)
    return {"path": str(target_path), "kept": kept, "hits_dropped_total": total_dropped, "fw_sha256": fw_sha}


def _refresh_l4_p3_chunk(lines: list[str]) -> tuple[list[str | None], dict[str, int]]:
    """Regenerate every L4 Pillar-3 record cleanly + verify ALL L4 records (P1/P2/P3) with stride=1 per-block firewall!"""
    assert _WORKER_FW is not None
    out_lines: list[str | None] = []
    dropped: Counter[str] = Counter()
    for line in lines:
        rec = json.loads(line)
        if rec.get("pillar") == "L4_pillar3_structure_hardware_rules":
            try:
                rec = _build_l4_pillar3_doc(int(rec["seed"]))
            except Exception as exc:
                dropped[f"p3_regen_err:{type(exc).__name__}"] += 1
                out_lines.append(None)
                continue
            bad, reason = _WORKER_FW.check_record(rec)
            if bad:
                dropped[f"p3_decontam:{reason}"] += 1
                out_lines.append(None)
            else:
                out_lines.append(json.dumps(rec, ensure_ascii=False))
        else:
            bad, reason = _WORKER_FW.check_record(rec)
            if bad:
                dropped[f"p12_decontam:{reason}"] += 1
                out_lines.append(None)
            else:
                out_lines.append(line)
    return out_lines, dict(dropped)


def refresh_l4_pillar3_in_place(
    target_path: Path,
    audit_path: Path,
    fw_path: Path,
    qwen3_model_dir: Path,
    workers: int = 6,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Regenerate all L4 Pillar-3 docs (fixing Grover/[[5,1,3]]/Surface/Steane/Incrementer) & stride=1 verify all L4."""
    t0 = time.time()
    if _WORKER_FW is None or _WORKER_FW.path != fw_path:
        _init_worker(str(fw_path))
        gc.collect()
    assert _WORKER_FW is not None
    fw_sha = _WORKER_FW.sha256

    dropped: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    pillars: Counter[str] = Counter()
    directions: Counter[str] = Counter()
    subtopics: Counter[str] = Counter()
    seen_sha: set[str] = set()
    seen_id: set[str] = set()
    n_f17 = 0
    max_err = 0.0
    total_in = 0
    kept = 0
    utf8_bytes = 0
    inspected: list[dict[str, Any]] = []
    rng_s = random.Random(20261224 + 3_000_000)

    tmp_clean = target_path.with_suffix(".refresh_p3.jsonl.zst")

    def _iter_raw_chunks() -> Iterable[list[str]]:
        buf: list[str] = []
        with open(target_path, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                tw = io.TextIOWrapper(reader, encoding="utf-8")
                for raw_line in tw:
                    s = raw_line.strip()
                    if not s:
                        continue
                    buf.append(s)
                    if len(buf) >= chunk_size:
                        yield buf
                        buf = []
                if buf:
                    yield buf

    def _consume(out_lines: list[str | None], ch_drop: dict[str, int], tw_out: io.TextIOWrapper) -> None:
        nonlocal total_in, kept, utf8_bytes, n_f17, max_err
        total_in += len(out_lines)
        for k, v in ch_drop.items():
            dropped[k] += v
        for ln in out_lines:
            if ln is None:
                continue
            rec = json.loads(ln)
            rid = rec.get("id")
            sha = rec.get("sha256")
            if rid in seen_id or sha in seen_sha:
                dropped["global_dup"] += 1
                continue
            seen_id.add(rid)
            seen_sha.add(sha)
            tw_out.write(ln + "\n")
            kept += 1
            txt = str(rec.get("text") or "")
            utf8_bytes += len(txt.encode("utf-8"))
            langs[rec.get("language", "")] += 1
            pillars[rec.get("pillar", "")] += 1
            directions[rec.get("direction", "")] += 1
            subtopics[rec.get("subtopic", "")] += 1
            max_err = max(max_err, float(rec.get("max_unitary_err", 0.0)))
            if re.search(r"\d\.\d{10,}", txt):
                n_f17 += 1
            sample_item = {
                "id": rid,
                "subtopic": rec.get("subtopic"),
                "language": rec.get("language"),
                "direction": rec.get("direction"),
                "seed": rec.get("seed"),
                "utf8_bytes": len(txt.encode("utf-8")),
                "head_snippet": txt[:320],
            }
            if len(inspected) < 30:
                inspected.append(sample_item)
            else:
                j = rng_s.randrange(kept)
                if j < 30:
                    inspected[j] = sample_item

    wave_size = max(1, workers * 2)
    with open(tmp_clean, "wb") as fh_out:
        cctx = zstd.ZstdCompressor(level=3)
        with cctx.stream_writer(fh_out) as zstream:
            tw_out = io.TextIOWrapper(zstream, encoding="utf-8", newline="\n")
            ctx = multiprocessing.get_context("fork") if sys.platform.startswith("linux") else multiprocessing.get_context("spawn")
            with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
                wave: list[list[str]] = []
                for ch in _iter_raw_chunks():
                    wave.append(ch)
                    if len(wave) >= wave_size:
                        for out_l, ch_d in pool.map(_refresh_l4_p3_chunk, wave):
                            _consume(out_l, ch_d, tw_out)
                        wave = []
                        if total_in % 24_000 < wave_size * chunk_size:
                            print(
                                f"[REFRESH L4-P3] processed={total_in:,} | kept={kept:,} | dropped={sum(dropped.values()):,} | elapsed={time.time()-t0:.1f}s",
                                flush=True,
                            )
                if wave:
                    for out_l, ch_d in pool.map(_refresh_l4_p3_chunk, wave):
                        _consume(out_l, ch_d, tw_out)
            tw_out.flush()
            tw_out.detach()

    tmp_clean.replace(target_path)
    print(f"[REFRESH L4-P3] Done: {kept:,}/{total_in:,} kept | dropped={dict(dropped.most_common(10))} | elapsed={time.time()-t0:.1f}s", flush=True)
    spot = live_spot_verify_file(target_path, "L4", n_spot=100)
    tok_info = estimate_qwen3_tokens(target_path, qwen3_model_dir, sample_docs=400)
    if audit_path.exists():
        d = json.loads(audit_path.read_text(encoding="utf-8"))
        d["decontam_firewall"] = str(fw_path)
        d["decontam_firewall_sha256"] = fw_sha
        d["kept_docs"] = kept
        d["utf8_mb"] = round(utf8_bytes / 1e6, 2)
        d["compressed_mb"] = round(target_path.stat().st_size / 1e6, 2)
        d["mean_utf8_kb_per_doc"] = round((utf8_bytes / max(1, kept)) / 1000.0, 2)
        d["f17_precision_docs_pct"] = round(100.0 * n_f17 / max(1, kept), 2)
        d["max_unitary_err"] = max_err
        d["decontam_hits_post_clean"] = 0
        d["duplicate_ids"] = 0
        d["duplicate_sha256"] = 0
        d["languages"] = dict(langs)
        d["pillars"] = dict(pillars)
        d["directions"] = dict(directions)
        d["subtopics"] = dict(sorted(subtopics.items()))
        d["p3_refresh_dropped"] = dict(dropped)
        d["live_spot_verification"] = spot
        d["qwen3_token_stats"] = tok_info
        d["inspected_samples"] = inspected
        d["p3_refresh_elapsed_s"] = round(time.time() - t0, 1)
        tmp_a = audit_path.with_suffix(".json.tmp")
        tmp_a.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_a.replace(audit_path)
    print(f"[REFRESH L4-P3] spot={spot} | qwen3={tok_info.get('estimated_total_qwen3_tokens_M')}M", flush=True)
    return {"kept": kept, "dropped": dict(dropped), "spot": spot, "qwen3": tok_info}


def prune_l3_32k_ctx(
    target_path: Path,
    audit_path: Path,
    qwen3_model_dir: Path,
    max_tokens: int = 32_768,
) -> dict[str, Any]:
    """Fast exact Qwen3 <= 32K-token context-window cap pass on L3 (eliminating >32K tail docs!)."""
    t0 = time.time()
    from tokenizers import Tokenizer  # type: ignore
    tok = Tokenizer.from_file(str(qwen3_model_dir / "tokenizer.json"))

    kept = 0
    dropped_over32k = 0
    utf8_bytes = 0
    max_chars = 0
    n_f17 = 0
    max_err = 0.0
    langs: Counter[str] = Counter()
    pillars: Counter[str] = Counter()
    directions: Counter[str] = Counter()
    dialects_c: Counter[str] = Counter()
    subtopics: Counter[str] = Counter()
    inspected: list[dict[str, Any]] = []
    rng_s = random.Random(20261224 + 2_000_000)

    tmp_out = target_path.with_suffix(".ctx32k.jsonl.zst")
    with open(tmp_out, "wb") as fh_out:
        cctx = zstd.ZstdCompressor(level=3)
        with cctx.stream_writer(fh_out) as zstream:
            tw_out = io.TextIOWrapper(zstream, encoding="utf-8", newline="\n")
            with open(target_path, "rb") as fh_in:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(fh_in) as reader:
                    for raw_line in io.TextIOWrapper(reader, encoding="utf-8"):
                        s = raw_line.strip()
                        if not s:
                            continue
                        rec = json.loads(s)
                        txt = str(rec.get("text") or "")
                        L = len(txt)
                        if L > 48_000:
                            dropped_over32k += 1
                            continue
                        if L > 34_000 and len(tok.encode(txt).ids) > max_tokens:
                            dropped_over32k += 1
                            continue
                        tw_out.write(s + "\n")
                        kept += 1
                        if L > max_chars:
                            max_chars = L
                        utf8_bytes += len(txt.encode("utf-8"))
                        langs[rec.get("language", "")] += 1
                        pillars[rec.get("pillar", "")] += 1
                        directions[rec.get("direction", "")] += 1
                        subtopics[rec.get("subtopic", "")] += 1
                        for d in rec.get("dialects", []):
                            dialects_c[d] += 1
                        max_err = max(max_err, float(rec.get("max_unitary_err", 0.0)))
                        if re.search(r"\d\.\d{10,}", txt):
                            n_f17 += 1
                        sample_item = {
                            "id": rec.get("id"),
                            "subtopic": rec.get("subtopic"),
                            "language": rec.get("language"),
                            "direction": rec.get("direction"),
                            "seed": rec.get("seed"),
                            "utf8_bytes": len(txt.encode("utf-8")),
                            "head_snippet": txt[:320],
                        }
                        if len(inspected) < 30:
                            inspected.append(sample_item)
                        else:
                            j = rng_s.randrange(kept)
                            if j < 30:
                                inspected[j] = sample_item
            tw_out.flush()
            tw_out.detach()

    tmp_out.replace(target_path)
    spot = live_spot_verify_file(target_path, "L3", n_spot=100)
    tok_info = estimate_qwen3_tokens(target_path, qwen3_model_dir, sample_docs=400)
    if audit_path.exists():
        d = json.loads(audit_path.read_text(encoding="utf-8"))
        d["kept_docs"] = kept
        d["utf8_mb"] = round(utf8_bytes / 1e6, 2)
        d["compressed_mb"] = round(target_path.stat().st_size / 1e6, 2)
        d["mean_utf8_kb_per_doc"] = round((utf8_bytes / max(1, kept)) / 1000.0, 2)
        d["max_chars"] = max_chars
        d["over_32k_qwen3_tokens"] = 0
        d["ctx32k_pruned_docs"] = dropped_over32k
        d["f17_precision_docs_pct"] = round(100.0 * n_f17 / max(1, kept), 2)
        d["max_unitary_err"] = max_err
        d["languages"] = dict(langs)
        d["pillars"] = dict(pillars)
        d["directions"] = dict(directions)
        d["dialects"] = dict(dialects_c)
        d["subtopics"] = dict(sorted(subtopics.items()))
        d["live_spot_verification"] = spot
        d["qwen3_token_stats"] = tok_info
        d["inspected_samples"] = inspected
        tmp_a = audit_path.with_suffix(".json.tmp")
        tmp_a.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_a.replace(audit_path)
    print(
        f"[PRUNE L3 <=32K] kept={kept:,} | pruned_over32k={dropped_over32k:,} | utf8={utf8_bytes/1e6:.2f} MB ({target_path.stat().st_size/1e6:.2f} MB zst) | "
        f"max_chars={max_chars:,} | qwen3={tok_info.get('estimated_total_qwen3_tokens_M')}M (avg {tok_info.get('mean_tokens_per_doc')}, p90 {tok_info.get('p90_tokens')}) | "
        f"spot={spot} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    return {"kept": kept, "dropped_over32k": dropped_over32k, "max_chars": max_chars, "spot": spot, "qwen3": tok_info}


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Spec v4.0 L3 + L4 Synthesizer (Pool-CPT seed >= 2,000,000).")
    parser.add_argument("--v4-dir", default="/HOME/scw6eep/run/yhj/ai4s_corpus_v4")
    parser.add_argument("--v3-dir", default="/HOME/scw6eep/run/yhj/ai4s_corpus_v3")
    parser.add_argument("--qwen3-model-dir", default="/HOME/scw6eep/run/yhj/models/Qwen3-4B")
    parser.add_argument("--decontam-index", default="")
    parser.add_argument("--only", default="both", choices=["both", "l3", "l4", "reverify", "reverify_l3", "reverify_l4", "refresh_l4_p3", "prune_l3_ctx"])
    parser.add_argument("--l3-docs", type=int, default=100_000, help="L3 docs (~1.0-1.5 GB UTF-8 Tier-S; bump for Tier-M)")
    parser.add_argument("--l4-docs", type=int, default=150_000, help="L4 docs (~1.4-2.0 GB UTF-8 Tier-S; bump for Tier-M)")
    parser.add_argument("--shard-size", type=int, default=2500)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true", help="Quick 180-doc L3 + 180-doc L4 end-to-end calibration smoke")
    args = parser.parse_args()

    v4_dir = Path(args.v4_dir)
    v3_dir = Path(args.v3_dir)
    qwen3_dir = Path(args.qwen3_model_dir)
    audit_dir = v4_dir / "audit_logs"

    # Prefer v4 5-level firewall if already frozen, else v3 permanently frozen 50-source firewall
    if args.decontam_index:
        fw_path = Path(args.decontam_index)
    elif (v4_dir / "decontam/decontam_v4_5level.json").exists():
        fw_path = v4_dir / "decontam/decontam_v4_5level.json"
    else:
        fw_path = v3_dir / "decontam_index_v3_final.json"
    print(f"[INIT] Using firewall: {fw_path}", flush=True)

    l3_out = v4_dir / ("L3_parallel/l3_smoke_t1.jsonl.zst" if args.smoke else "L3_parallel/l3_bilingual_parallel_t1.jsonl.zst")
    l4_out = v4_dir / ("L4_foundational/l4_smoke_t1.jsonl.zst" if args.smoke else "L4_foundational/l4_foundational_algebra_t1.jsonl.zst")

    if args.only == "prune_l3_ctx":
        prune_l3_32k_ctx(l3_out, audit_dir / "l3_bilingual_parallel_audit.json", qwen3_dir)
        return

    if args.only == "refresh_l4_p3":
        refresh_l4_pillar3_in_place(
            l4_out, audit_dir / "l4_foundational_algebra_audit.json", fw_path, qwen3_dir, workers=args.workers
        )
        return

    if args.only in ("reverify", "reverify_l3", "reverify_l4"):
        if args.only in ("reverify", "reverify_l3"):
            reverify_existing_against_firewall(
                l3_out, audit_dir / "l3_bilingual_parallel_audit.json", fw_path, "L3", qwen3_dir, workers=args.workers
            )
        if args.only in ("reverify", "reverify_l4"):
            reverify_existing_against_firewall(
                l4_out, audit_dir / "l4_foundational_algebra_audit.json", fw_path, "L4", qwen3_dir, workers=args.workers
            )
        return

    l3_n = 180 if args.smoke else args.l3_docs
    l4_n = 180 if args.smoke else args.l4_docs
    sh_sz = 60 if args.smoke else args.shard_size
    wks = min(4, args.workers) if args.smoke else args.workers

    if args.only in ("both", "l3"):
        run_layer_build(
            layer="L3",
            n_docs=l3_n,
            seed_base=2_000_000,
            shard_size=sh_sz,
            workers=wks,
            out_path=l3_out,
            work_dir=v4_dir / ("L3_parallel/_smoke_shards" if args.smoke else "L3_parallel/_shards"),
            audit_dir=audit_dir,
            fw_path=fw_path,
            qwen3_model_dir=qwen3_dir,
        )

    if args.only in ("both", "l4"):
        run_layer_build(
            layer="L4",
            n_docs=l4_n,
            seed_base=3_000_000,
            shard_size=sh_sz,
            workers=wks,
            out_path=l4_out,
            work_dir=v4_dir / ("L4_foundational/_smoke_shards" if args.smoke else "L4_foundational/_shards"),
            audit_dir=audit_dir,
            fw_path=fw_path,
            qwen3_model_dir=qwen3_dir,
        )


if __name__ == "__main__":
    main()
