"""Standalone Dykstra projection core for the RS repair baseline.

This module is intentionally independent of L1/L2/L3.  It provides the
mathematical projection primitives and a deterministic block Dykstra loop that
can later be wired into the existing L2 arrangement construction.  No formal
FE is issued here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
import clarabel


@dataclass(frozen=True)
class Halfspace:
    """a @ x <= b."""
    a: tuple[float, ...]
    b: float

    def residual(self, x: Sequence[float]) -> float:
        return float(sum(ai * xi for ai, xi in zip(self.a, x)) - self.b)


@dataclass(frozen=True)
class SecondOrderCone:
    """||A x + b||_2 <= c @ x + d."""
    A: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]
    c: tuple[float, ...]
    d: float

    def residual(self, x: Sequence[float]) -> float:
        rest = [sum(row[j] * x[j] for j in range(len(x))) + bi
                for row, bi in zip(self.A, self.b)]
        scale = sum(ci * xi for ci, xi in zip(self.c, x)) + self.d
        return float(math.sqrt(sum(v * v for v in rest)) - scale)


def _settings(time_limit: float = 10.0):
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.time_limit = min(10.0, float(time_limit))
    settings.max_iter = 200
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-8
    settings.tol_feas = settings.tol_infeas_abs = settings.tol_infeas_rel = 1e-8
    settings.equilibrate_enable = True
    settings.max_threads = 1
    return settings


def project_block(v: Sequence[float], atoms: Iterable[Halfspace | SecondOrderCone],
                  *, time_limit: float = 10.0) -> dict:
    """Euclidean projection of v onto one block's intersection."""
    atoms = list(atoms)
    n = len(v)
    if not atoms:
        return {"status": "LOCAL_SOLVED", "x": list(v), "solver_calls": 0,
                "native": "empty"}
    rows, rhs, cones = [], [], []
    for atom in atoms:
        if isinstance(atom, Halfspace):
            rows.append(list(atom.a))
            rhs.append(float(atom.b))
            cones.append(("nonnegative", 1))
        elif isinstance(atom, SecondOrderCone):
            if len(atom.A) != len(atom.b):
                raise ValueError("SOC row/b length mismatch")
            if any(len(row) != n for row in atom.A) or len(atom.c) != n:
                raise ValueError("SOC dimension mismatch")
            # s = [c.x + d, A.x + b], with A_row x + s = b_row.
            rows.append([-float(ci) for ci in atom.c])
            rhs.append(float(atom.d))
            for row, bi in zip(atom.A, atom.b):
                rows.append([-float(vj) for vj in row])
                rhs.append(float(bi))
            cones.append(("soc", 1 + len(atom.A)))
        else:
            raise TypeError("unknown atom")
    A = sparse.csc_matrix(np.asarray(rows, dtype=np.float64))
    b = np.asarray(rhs, dtype=np.float64)
    q = np.asarray([-2.0 * float(vi) for vi in v], dtype=np.float64)
    P = sparse.diags(np.full(n, 2.0), format="csc")
    cone_objects = [clarabel.NonnegativeConeT(size) if kind == "nonnegative"
                    else clarabel.SecondOrderConeT(size) for kind, size in cones]
    try:
        solver = clarabel.DefaultSolver(P, q, A, b, cone_objects, _settings(time_limit))
        solution = solver.solve()
    except Exception as exc:
        return {"status": "ABNORMAL", "x": None, "solver_calls": 1,
                "native": None, "error": type(exc).__name__ + ": " + str(exc)}
    native = str(solution.status)
    if native == "Solved":
        x = [float(value) for value in solution.x]
        return {"status": "LOCAL_SOLVED", "x": x, "solver_calls": 1,
                "native": native}
    if native == "PrimalInfeasible":
        return {"status": "LOCAL_INFEASIBLE", "x": None, "solver_calls": 1,
                "native": native}
    return {"status": "LOCAL_NO_RESULT", "x": None, "solver_calls": 1,
            "native": native}


def satisfies(x: Sequence[float], atoms: Iterable[Halfspace | SecondOrderCone],
              tol: float = 1e-7) -> bool:
    return all(atom.residual(x) <= tol for atom in atoms)


def dykstra(v0: Sequence[float], blocks: Sequence[Sequence[Halfspace | SecondOrderCone]],
            *, tol: float = 1e-8, max_sweeps: int = 50,
            max_solver_calls: int | None = None,
            on_start=None, budget_check=None,
            time_limit: float = 10.0) -> dict:
    """Dykstra projection onto an intersection of finitely many blocks.

    The correction vector is updated as p_j <- v - z, with v = x + p_j.  The
    loop terminates only after a complete sweep at a point satisfying every
    original atom; an incomplete sweep can be reported but is not silently
    treated as feasible.
    """
    blocks = [list(block) for block in blocks]
    atoms = [atom for block in blocks for atom in block]
    x = np.asarray(v0, dtype=np.float64)
    p = [np.zeros_like(x) for _ in blocks]
    solver_calls = 0
    sweeps = 0
    for sweep in range(max_sweeps):
        sweeps = sweep + 1
        for j, block in enumerate(blocks):
            if not block:
                continue
            if max_solver_calls is not None and solver_calls >= max_solver_calls:
                return {"status": "LOCAL_NO_RESULT", "x": None, "sweeps": sweeps,
                        "solver_calls": solver_calls,
                        "reason": "solver_call_budget"}
            if budget_check is not None and budget_check() is False:
                return {"status": "LOCAL_NO_RESULT", "x": None, "sweeps": sweeps,
                        "solver_calls": solver_calls, "reason": "budget"}
            if on_start is not None:
                on_start()
            v = x + p[j]
            result = project_block(v, block, time_limit=time_limit)
            solver_calls += int(result["solver_calls"])
            if result["status"] == "LOCAL_INFEASIBLE":
                return {"status": "LOCAL_INFEASIBLE", "x": None, "sweeps": sweeps,
                        "solver_calls": solver_calls,
                        "reason": "block_infeasible"}
            if result["status"] != "LOCAL_SOLVED":
                return {"status": result["status"], "x": None, "sweeps": sweeps,
                        "solver_calls": solver_calls,
                        "reason": result.get("native") or result.get("error")}
            z = np.asarray(result["x"], dtype=np.float64)
            p[j] = v - z
            x = z
        if satisfies(x, atoms, tol=tol):
            return {"status": "LOCAL_SOLVED", "x": [float(q) for q in x],
                    "sweeps": sweeps, "solver_calls": solver_calls,
                    "reason": "full_sweep_feasible"}
    return {"status": "LOCAL_NO_RESULT", "x": None, "sweeps": sweeps,
            "solver_calls": solver_calls, "reason": "sweep_budget"}
