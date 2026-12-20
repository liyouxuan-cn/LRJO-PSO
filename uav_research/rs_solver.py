"""RS local-solve adapter for a real L2 problem.

The adapter reuses the frozen L2 assembly and the postcheck, but replaces the
single joint solve with fixed block Dykstra projections.  It does not call L3
and issues no formal FE.
"""
from __future__ import annotations

from copy import deepcopy

from .l2_solver import assemble_problem, postcheck_problem, problem_identity
from .rs_projection import Halfspace, SecondOrderCone, dykstra

POLICY = "rs-dykstra/20261118-v1"


def atoms_and_blocks(assembly, group_size):
    rows = assembly["A"].toarray()
    rhs = assembly["b"]
    nonnegative, socs = [], []
    cursor = 0
    for kind, size in assembly["cones"]:
        if kind == "nonnegative":
            for k in range(size):
                nonnegative.append(Halfspace(tuple(float(v) for v in rows[cursor + k]),
                                             float(rhs[cursor + k])))
        elif kind == "soc":
            assert size == 4
            block = rows[cursor:cursor + size]
            b = rhs[cursor:cursor + size]
            socs.append(SecondOrderCone(
                tuple(tuple(-float(v) for v in block[k]) for k in range(1, size)),
                tuple(float(b[k]) for k in range(1, size)),
                tuple(-float(v) for v in block[0]), float(b[0])))
        else:
            raise ValueError(f"unknown cone kind {kind}")
        cursor += size
    bound_count = 6 * group_size
    bounds = nonnegative[:bound_count]
    linear = nonnegative[bound_count:]
    blocks = [block for block in (bounds, linear) if block]
    blocks.extend([[soc] for soc in socs])
    return nonnegative + socs, blocks


def solve_rs_local(scene, problem, *, max_solver_calls: int = 50,
                   max_sweeps: int = 25, time_limit: float = 10.0,
                   on_start=None, budget_check=None) -> dict:
    """Return an RS result in the same status vocabulary used by L2."""
    assembly = assemble_problem(scene, problem, feasibility_only=False)
    free = assembly["free_slots"]
    raw = problem["raw_positions"]
    x0 = [float(raw[i][axis]) for i in free for axis in range(3)]
    atoms, blocks = atoms_and_blocks(assembly, len(problem["group"]))
    rs = dykstra(x0, blocks, tol=1e-8, max_sweeps=max_sweeps,
                 max_solver_calls=max_solver_calls, on_start=on_start,
                 budget_check=budget_check, time_limit=time_limit)
    result = {
        "policy": POLICY,
        "status": rs["status"],
        "raw_status": rs.get("reason"),
        "positions": None,
        "postcheck": None,
        "solver_calls": int(rs["solver_calls"]),
        "formal_FE": 0,
        "identity": problem_identity(problem),
        "blocks": len(blocks),
        "atoms": len(atoms),
        "sweeps": rs.get("sweeps"),
    }
    if rs["status"] != "LOCAL_SOLVED":
        return result
    positions = deepcopy(assembly["positions"])
    for k, i in enumerate(free):
        positions[i] = rs["x"][3 * k:3 * k + 3]
    check = postcheck_problem(scene, problem, positions, diagnostic=False)
    result["positions"] = positions
    result["postcheck"] = check
    result["status"] = "LOCAL_SOLVED" if check["passed"] else "LOCAL_REJECTED"
    result["raw_status"] = "Postchecked" if check["passed"] else "PostcheckFailed"
    return result
