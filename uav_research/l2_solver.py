"""Clarabel adapter for the frozen L2 convex arrangement (03 sections 14--17).

This module produces local candidates and local infeasibility evidence only.
It never calls L3 or certifies a deployment. Fixed coordinates are substituted
before solving and copied back exactly; no clipping or projection is applied
to free output coordinates. Diagnostic copies cannot become repair candidates.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import math
import time

from .geometry import distance, finite_point, hover_legal
from .ledger import canonical_bytes
from .model import position_order, validate_candidate
from .network import communication
from .resources import ResourceError


POLICY = "l2-clarabel-native/20261115-v0"
_NO_RESULT = {"AlmostSolved", "AlmostPrimalInfeasible", "AlmostDualInfeasible",
              "MaxTime", "MaxIterations", "InsufficientProgress"}
_FAMILY_ORDER = {"face": 0, "sep": 1, "parent": 2, "fixed": 3}


class SolverError(RuntimeError):
    pass


class SolverPause(RuntimeError):
    """Explicit user pause observed by a cooperative callback."""


def problem_identity(problem):
    return hashlib.sha256(canonical_bytes(problem)).hexdigest()


def map_status(native_status, *, infeasibility_trusted=False, callback_reason=None,
               complete_finite=True, identity_ok=True):
    native_status = str(native_status)
    if not identity_ok:
        return "ABNORMAL"
    if native_status == "Solved":
        return "LOCAL_SOLVED" if complete_finite else "ABNORMAL"
    if native_status == "PrimalInfeasible":
        return "LOCAL_INFEASIBLE" if infeasibility_trusted else "LOCAL_NO_RESULT"
    if native_status in _NO_RESULT:
        return "LOCAL_NO_RESULT"
    if native_status == "CallbackTerminated":
        if callback_reason == "budget":
            return "LOCAL_NO_RESULT"
        if callback_reason == "user_pause":
            return "PAUSED"
    return "ABNORMAL"


def _finite(value):
    if type(value) not in (float, int) or not math.isfinite(float(value)):
        raise SolverError("Nonfinite or invalid numerical input")
    return float(value)


def _domain(scene):
    return [[lo-scene.tau_geom, hi+scene.tau_geom]
            for lo, hi in zip(scene.hover_lower, scene.hover_upper)]


def axis_conflict_witness(problem):
    """For a validated problem, intersect selected axis faces for each free slot.

    The operand values already include the model's tolerances and outward
    rounding. Equality leaves a possible point. No feasible assignment is
    inferred from nonempty coordinate intervals.
    """
    fixed = {b["slot"] for b in problem["blocks"] if b["kind"] == "fixed"}
    intervals = {}
    for slot in problem["group"]:
        if slot not in fixed:
            for axis, (lo, hi) in enumerate(problem["bounds"]):
                domain = ["domain", slot, axis]
                intervals[slot, axis] = [lo, hi, domain, domain]
    for block in problem["blocks"]:
        if block["kind"] != "face" or block["slot"] in fixed:
            continue
        slot, axis, value = block["slot"], block["axis"], block["threshold"]
        interval = intervals[slot, axis]
        if block["side"] > 0 and value > interval[0]:
            interval[0], interval[2] = value, block["label"]
        elif block["side"] < 0 and value < interval[1]:
            interval[1], interval[3] = value, block["label"]
        lo, hi, lo_label, hi_label = interval
        if lo > hi:
            return {"slot": slot, "axis": axis, "lower": lo, "upper": hi,
                    "lower_label": list(lo_label), "upper_label": list(hi_label)}
    return None


def _same_point(a, b):
    return tuple(float(v).hex() for v in a) == tuple(float(v).hex() for v in b)


def validate_problem(scene, problem, *, diagnostic=False):
    """Check dimensions, exact frozen thresholds and immutable layout inputs."""
    canonical_bytes(problem)
    return _validate_problem_fields(scene, problem, diagnostic=diagnostic)


def _validate_problem_fields(scene, problem, *, diagnostic, count_coverage=False):
    group = problem["group"]
    if (not group or any(type(i) is not int for i in group)
            or group != sorted(set(group))):
        raise SolverError("Group must contain sorted unique permanent slots")
    u, raw = validate_candidate(scene, problem["u"], problem["raw_positions"])
    _, current = validate_candidate(scene, problem["u"], problem["current_positions"])
    if any(not 0 <= i < scene.m or not u[i] for i in group):
        raise SolverError("Group includes an inactive or invalid slot")
    if problem["bounds"] != _domain(scene):
        raise SolverError("Coordinate domain differs from the frozen acceptance domain")
    protected = problem.get("protected", [])
    if len(set(protected)) != len(protected) or any(type(i) is not int or
            i in group or not 0 <= i < scene.m or not u[i] for i in protected):
        raise SolverError("Invalid protected external node set")
    labels, faces, pairs, fixed = set(), set(), set(), set()
    for block in problem["blocks"]:
        label = canonical_bytes(block["label"])
        if label in labels:
            raise SolverError("Duplicate selectable block label")
        labels.add(label)
        kind = block["kind"]
        if kind == "face":
            slot, axis, side = block["slot"], block["axis"], block["side"]
            if slot not in group or axis not in (0, 1, 2) or side not in (-1, 1):
                raise SolverError("Invalid obstacle face")
            box_id = block["label"][2]
            if type(box_id) is not int or not 0 <= box_id < len(scene.obstacles):
                raise SolverError("Invalid obstacle index")
            box = scene.obstacles[box_id]
            threshold = math.nextafter(box.lower[axis]-scene.tau_geom, -math.inf) if side < 0 else (
                math.nextafter(box.upper[axis]+scene.tau_geom, math.inf))
            if _finite(block["threshold"]) != threshold:
                raise SolverError("Face threshold differs from outward representable boundary")
            faces.add((slot, box_id))
        elif kind == "separation":
            i, j = block["i"], block["j"]
            if (type(i) is not int or type(j) is not int or not 0 <= i < j < scene.m
                    or not u[i] or not u[j] or not ({i, j} & set(group))):
                raise SolverError("Invalid related separation pair")
            direction = finite_point(block["direction"])
            norm = distance(direction, [0., 0., 0.])
            # Unit directions are generated from frozen binary64 division;
            # this validates the representation, not physical feasibility.
            if abs(norm-1.0) > 8*math.ulp(1.0):
                raise SolverError("Separation direction is not a binary64 unit vector")
            if block["minimum"] != scene.d_safe-scene.tau_dist:
                raise SolverError("Separation threshold changed")
            pairs.add((i, j))
        elif kind == "communication":
            i, j = block["child"], block["parent"]
            if (type(i) is not int or type(j) is not int or not 0 <= i < scene.m
                    or not -1 <= j < scene.m or i == j or not u[i]
                    or (j != -1 and not u[j])):
                raise SolverError("Invalid communication edge")
            if block["radius"] != scene.Rc+scene.tau_dist:
                raise SolverError("Communication threshold changed")
        elif kind == "fixed":
            if block["slot"] not in group or block["slot"] in fixed:
                raise SolverError("Invalid or repeated fixed slot")
            finite_point(block["point"])
            fixed.add(block["slot"])
        else:
            raise SolverError("Unrecognized selectable constraint kind")
    if not diagnostic and count_coverage:
        # Every collected pair has already passed i < j, active membership
        # and incidence with the group. The set size therefore proves coverage.
        g = len(group)
        expected_pairs_count = g * (sum(u) - g) + g * (g - 1) // 2
        if len(faces) != g * len(scene.obstacles) or len(pairs) != expected_pairs_count:
            raise SolverError("Arrangement omits a required obstacle or separation constraint")
    elif not diagnostic:
        expected_faces = {(i, b) for i in group for b in range(len(scene.obstacles))}
        active = [i for i, on in enumerate(u) if on]
        expected_pairs = {(i, j) for i in active for j in active if i < j and (i in group or j in group)}
        if faces != expected_faces or pairs != expected_pairs:
            raise SolverError("Arrangement omits a required obstacle or separation constraint")
    return list(u), [list(p) for p in raw], [list(p) for p in current]


def _selected_checks(scene, problem, positions):
    failures = []
    bounds = problem["bounds"]
    for i in problem["group"]:
        for axis, (lo, hi) in enumerate(bounds):
            if not lo <= positions[i][axis] <= hi:
                failures.append({"kind": "domain", "slot": i, "axis": axis})
    for block in problem["blocks"]:
        kind = block["kind"]
        passed = True
        if kind == "face":
            v = positions[block["slot"]][block["axis"]]
            passed = v <= block["threshold"] if block["side"] < 0 else v >= block["threshold"]
        elif kind == "separation":
            diff = [positions[block["i"]][a]-positions[block["j"]][a] for a in range(3)]
            dots = [block["direction"][a]*diff[a] for a in range(3)]
            value = (dots[0]+dots[1])+dots[2]
            passed = value >= block["minimum"]
        elif kind == "communication":
            parent = scene.root if block["parent"] == -1 else positions[block["parent"]]
            passed = distance(positions[block["child"]], parent) <= block["radius"]
        elif kind == "fixed":
            passed = _same_point(positions[block["slot"]], block["point"])
        if not passed:
            failures.append({"kind": kind, "label": deepcopy(block["label"])})
    return failures


def postcheck_problem(scene, problem, positions, *, diagnostic=False):
    """Strict restored-coordinate checks; path and modification policy follow outside."""
    u, _, current = validate_problem(scene, problem, diagnostic=diagnostic)
    return _postcheck_positions(scene, problem, positions, u, current, diagnostic=diagnostic)


def _postcheck_positions(scene, problem, positions, u, current, *, diagnostic):
    _, pos = validate_candidate(scene, u, positions)
    pos = [list(p) for p in pos]
    group = set(problem["group"])
    for i in range(scene.m):
        if i not in group and not _same_point(pos[i], current[i]):
            raise SolverError("Solver changed a fixed external/inactive position")
    failures = _selected_checks(scene, problem, pos)
    if not diagnostic:
        for i in group:
            if not hover_legal(scene, pos[i]):
                failures.append({"kind": "actual_hover", "slot": i})
        active = [i for i, enabled in enumerate(u) if enabled]
        for i in active:
            for j in active:
                if i < j and (i in group or j in group) and distance(pos[i], pos[j]) < scene.d_safe-scene.tau_dist:
                    failures.append({"kind": "actual_separation", "pair": [i, j]})
        report = communication(scene, pos, position_order(scene, u, pos))
        required = sorted(group | set(problem.get("protected", [])))
        for i in required:
            if report.depth[i] is None or report.depth[i] > scene.H:
                failures.append({"kind": "actual_communication", "slot": i, "depth": report.depth[i]})
        depths = {str(i): report.depth[i] for i in required}
    else:
        depths = None
    return {"passed": not failures, "failures": failures, "protected_depths": depths,
            "paths_checked": False, "modification_policy_checked": False,
            "diagnostic_only": diagnostic}


@lru_cache(maxsize=32)
def _objective_template(n, feasibility_only):
    import numpy as np
    import scipy.sparse as sparse
    return sparse.diags(np.zeros(n) if feasibility_only else np.full(n, 2.0), format="csc")


def assemble_problem(scene, problem, *, feasibility_only=False, _reuse_preparation=False):
    """Assemble P,q,A,b with fixed slots substituted; original blocks stay intact."""
    import numpy as np
    import scipy.sparse as sparse
    if _reuse_preparation:
        # This hash also admits the canonical representation. Take it after
        # the caller's initial budget callback, against the assembled input.
        identity = problem_identity(problem)
        u, raw, current = _validate_problem_fields(scene, problem, diagnostic=feasibility_only,
                                                   count_coverage=True)
    else:
        u, raw, current = validate_problem(scene, problem, diagnostic=feasibility_only)
    fixed = {block["slot"]: list(block["point"]) for block in problem["blocks"] if block["kind"] == "fixed"}
    free = [i for i in problem["group"] if i not in fixed]
    index = {(i, axis): 3*k+axis for k, i in enumerate(free) for axis in range(3)}
    positions = deepcopy(current)
    for i, point in fixed.items():
        positions[i] = deepcopy(point)
    n = 3*len(free)
    linear_rows, linear_b, cone_rows, cone_b = [], [], [], []

    def affine(terms):
        row, constant = [0.0]*n, 0.0
        for slot, axis, coefficient in terms:
            if (slot, axis) in index:
                row[index[slot, axis]] += coefficient
            else:
                point = scene.root if slot == -1 else positions[slot]
                constant += coefficient*point[axis]
        if any(not math.isfinite(v) for v in row+[constant]):
            raise SolverError("Nonfinite constraint assembly")
        return row, constant

    def inequality(terms, limit):
        row, constant = affine(terms)
        linear_rows.append(row)
        linear_b.append(limit-constant)

    for i in problem["group"]:
        for axis, (lo, hi) in enumerate(problem["bounds"]):
            inequality([(i, axis, 1.0)], hi)
            inequality([(i, axis, -1.0)], -lo)
    for block in problem["blocks"]:
        kind = block["kind"]
        if kind == "face":
            sign = -1.0 if block["side"] > 0 else 1.0
            inequality([(block["slot"], block["axis"], sign)], sign*block["threshold"])
        elif kind == "separation":
            terms = []
            for axis, value in enumerate(block["direction"]):
                terms.extend([(block["i"], axis, -value), (block["j"], axis, value)])
            inequality(terms, -block["minimum"])
        elif kind == "communication":
            rows, rhs = [[0.0]*n], [block["radius"]]
            for axis in range(3):
                row, constant = affine([(block["child"], axis, 1.0), (block["parent"], axis, -1.0)])
                rows.append([-v for v in row])
                rhs.append(constant)
            cone_rows.extend(rows)
            cone_b.extend(rhs)
    rows, rhs = linear_rows+cone_rows, linear_b+cone_b
    q = np.zeros(n, dtype=np.float64) if feasibility_only else np.asarray(
        [-2.0*raw[i][axis] for i in free for axis in range(3)], dtype=np.float64)
    if _reuse_preparation:
        # Each solver owns its CSC arrays. Only the shape and objective mode
        # enter P; q and the constraint matrices still use this exact layout.
        P = _objective_template(n, feasibility_only).copy()
    else:
        P = sparse.diags(np.zeros(n) if feasibility_only else np.full(n, 2.0), format="csc")
    A = sparse.csc_matrix(np.asarray(rows, dtype=np.float64).reshape((len(rows), n)))
    b = np.asarray(rhs, dtype=np.float64)
    if not all(np.all(np.isfinite(array)) for array in (q, A.data, b)):
        raise SolverError("Nonfinite numerical assembly")
    cones = [("nonnegative", len(linear_rows))] + [("soc", 4)]*(len(cone_b)//4)
    assembly = {"P": P, "q": q, "A": A, "b": b, "cones": cones,
                "free_slots": free, "positions": positions, "fixed_slots": sorted(fixed),
                "identity": identity if _reuse_preparation else problem_identity(problem),
                "conceptual_dimension": 3*len(problem["group"])}
    if _reuse_preparation and not free:
        assembly["checked_input"] = (u, current)
    return assembly


def infeasibility_evidence(assembly, z, *, tol_abs=1e-8, tol_rel=1e-8):
    """Validate the returned Farkas ray against the original unscaled A,b,cones.

    Numerical evidence is measured with the approved backend infeasibility
    tolerances. It is evidence about this arrangement only, never about the
    nonconvex deployment problem. Missing evidence yields no conclusion.
    """
    import numpy as np
    if z is None:
        return {"trusted": False, "reason": "missing_dual_ray"}
    ray = np.asarray(z, dtype=np.float64)
    if ray.shape != assembly["b"].shape:
        return {"trusted": False, "reason": "missing_or_wrong_size_dual_ray"}
    if not np.all(np.isfinite(ray)):
        raise SolverError("Nonfinite dual infeasibility certificate")
    norm = float(np.max(np.abs(ray))) if ray.size else 0.0
    if norm == 0.0:
        return {"trusted": False, "reason": "zero_dual_ray"}
    ray = ray/norm
    atz = assembly["A"].T @ ray
    residual = float(np.max(np.abs(atz))) if atz.size else 0.0
    scalar = float(assembly["b"] @ ray)
    cone_violation, cursor = 0.0, 0
    for kind, size in assembly["cones"]:
        part = ray[cursor:cursor+size]
        if kind == "nonnegative":
            cone_violation = max(cone_violation, max(0.0, -float(np.min(part))))
        else:
            cone_violation = max(cone_violation, max(0.0, float(np.linalg.norm(part[1:]))-float(part[0])))
        cursor += size
    matrix_norm = float(np.max(np.asarray(abs(assembly["A"]).sum(axis=0)))) if assembly["A"].shape[1] else 0.0
    threshold = tol_abs+tol_rel*matrix_norm
    trusted = residual <= threshold and scalar < -tol_abs and cone_violation <= tol_abs
    return {"trusted": bool(trusted), "dual_ray_scale": norm, "A_transpose_ray_inf": residual,
            "normalized_dual_ray": ray.tolist(),
            "b_dot_ray": scalar, "dual_cone_violation": cone_violation,
            "stationarity_threshold": threshold, "certificate_tolerance_abs": tol_abs,
            "certificate_tolerance_rel": tol_rel, "assembly_identity": assembly["identity"]}


def _json_value(value):
    if type(value) in (str, int, bool) or value is None:
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return str(value)


def solver_settings(time_limit=10.0):
    import clarabel
    if clarabel.__version__ != "0.11.1":
        raise SolverError("Frozen Clarabel version is not installed")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.time_limit = min(10.0, float(time_limit))
    settings.max_iter = 200
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-8
    settings.tol_feas = settings.tol_infeas_abs = settings.tol_infeas_rel = 1e-8
    settings.equilibrate_enable = True
    settings.max_threads = 1
    manifest = {name: _json_value(getattr(settings, name)) for name in dir(settings)
                if not name.startswith("_") and not callable(getattr(settings, name))}
    return settings, manifest


def solve_problem(scene, problem, *, time_limit=10.0, on_start=None,
                  budget_check=None, feasibility_only=False, reuse_preparation=False):
    """Perform at most one actual local solve; no formal evaluation is issued."""
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    result = {"policy": POLICY, "status": "ABNORMAL", "raw_status": None,
              "positions": None, "solver_calls": 0, "diagnostic_only": feasibility_only,
              "formal_FE": 0, "postcheck": None, "infeasibility_evidence": None,
              "identity": problem_identity(problem)}
    try:
        if not math.isfinite(float(time_limit)):
            raise SolverError("Invalid local time limit")
        if time_limit <= 0:
            result.update(status="LOCAL_NO_RESULT", raw_status="NotStarted", reason="deadline")
            return result
        if budget_check is not None and budget_check() is False:
            result.update(status="LOCAL_NO_RESULT", raw_status="NotStarted", reason="budget")
            return result
        assembly = assemble_problem(scene, problem, feasibility_only=feasibility_only,
                                    _reuse_preparation=reuse_preparation)
        result.update(conceptual_dimension=assembly["conceptual_dimension"],
                      numerical_dimension=len(assembly["q"]),
                      fixed_slots=assembly["fixed_slots"])
        positions = assembly["positions"]
        if not assembly["free_slots"]:
            if reuse_preparation:
                # No native solve or user callback since assembly validation.
                checks = _postcheck_positions(scene, problem, positions, *assembly["checked_input"],
                                              diagnostic=feasibility_only)
            else:
                checks = postcheck_problem(scene, problem, positions, diagnostic=feasibility_only)
            result.update(status="LOCAL_SOLVED" if checks["passed"] else "LOCAL_REJECTED",
                          raw_status="AllFixedChecked", postcheck=checks,
                          positions=None if feasibility_only else positions,
                          reason="no_free_coordinates")
            return result
        import clarabel
        settings, manifest = solver_settings(time_limit)
        result["settings"] = manifest
        cones = [clarabel.NonnegativeConeT(size) if kind == "nonnegative" else clarabel.SecondOrderConeT(size)
                 for kind, size in assembly["cones"]]
        try:
            solver = clarabel.DefaultSolver(assembly["P"], assembly["q"], assembly["A"], assembly["b"], cones, settings)
        except Exception as exc:
            raise SolverError("Backend construction failed: " + str(exc)) from exc
        callback_reason = {"value": None, "error": None}
        if budget_check is not None:
            def callback(info):
                try:
                    if budget_check() is False:
                        callback_reason["value"] = "budget"
                        return True
                except SolverPause:
                    callback_reason["value"] = "user_pause"
                    return True
                except (TimeoutError, ResourceError):
                    callback_reason["value"] = "budget"
                    return True
                except Exception as exc:
                    if type(exc).__name__ == "ResourceError":
                        callback_reason["value"] = "budget"
                    else:
                        callback_reason["value"] = "error"
                        callback_reason["error"] = type(exc).__name__+": "+str(exc)
                    return True
                return False
            solver.set_termination_callback(callback)
        if on_start is not None:
            on_start()
        result["solver_calls"] = 1
        try:
            solution = solver.solve()
        except Exception as exc:
            raise SolverError("Backend solve failed: " + str(exc)) from exc
        info = solver.get_info()
        native = str(solution.status)
        result.update(raw_status=native, iterations=int(solution.iterations),
                      solver_seconds=float(solution.solve_time), callback_reason=callback_reason["value"],
                      callback_error=callback_reason["error"],
                      backend={name: _json_value(getattr(info.linsolver, name)) for name in
                               ("name", "threads", "direct", "nnzA", "nnzL")},
                      residuals={name: _json_value(getattr(info, name)) for name in
                                 ("res_primal", "res_dual", "res_primal_inf", "res_dual_inf", "gap_abs", "gap_rel")},
                      raw_objectives={"primal": _json_value(solution.obj_val), "dual": _json_value(solution.obj_val_dual)})
        if result["identity"] != problem_identity(problem):
            raise SolverError("Problem changed during solve")
        evidence = infeasibility_evidence(assembly, getattr(solution, "z", None)) if native == "PrimalInfeasible" else None
        result["infeasibility_evidence"] = evidence
        finite_solution = (len(solution.x) == len(assembly["q"]) and
            len(solution.z) == len(assembly["b"]) and len(solution.s) == len(assembly["b"]) and
            all(math.isfinite(float(v)) for v in [*solution.x, *solution.z, *solution.s,
                solution.obj_val, solution.obj_val_dual, solution.r_prim, solution.r_dual])) if native == "Solved" else True
        result["status"] = map_status(native, complete_finite=finite_solution,
                                      infeasibility_trusted=bool(evidence and evidence["trusted"]),
                                      callback_reason=callback_reason["value"])
        if result["status"] == "LOCAL_SOLVED":
            for index, slot in enumerate(assembly["free_slots"]):
                positions[slot] = [float(v) for v in solution.x[3*index:3*index+3]]
            if reuse_preparation:
                # problem_identity above already re-encoded the live input.
                # Recheck fields after callbacks, including the scene thresholds.
                u, _, current = _validate_problem_fields(scene, problem, diagnostic=feasibility_only,
                                                         count_coverage=True)
                checks = _postcheck_positions(scene, problem, positions, u, current,
                                              diagnostic=feasibility_only)
            else:
                checks = postcheck_problem(scene, problem, positions, diagnostic=feasibility_only)
            result["postcheck"] = checks
            result["status"] = "LOCAL_SOLVED" if checks["passed"] else "LOCAL_REJECTED"
            result["positions"] = None if feasibility_only else positions
            result["squared_displacement"] = sum(distance(positions[i], problem["raw_positions"][i])**2
                                                  for i in problem["group"])
        return result
    except SolverPause as exc:
        result.update(status="PAUSED", reason=str(exc))
        return result
    except (TimeoutError, ResourceError) as exc:
        result.update(status="LOCAL_NO_RESULT", reason=str(exc), raw_status="NotStarted")
        return result
    except (SolverError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        result.update(status="ABNORMAL", reason=type(exc).__name__+": "+str(exc))
        return result
    finally:
        result["wall_seconds"] = time.perf_counter()-started_wall
        result["cpu_seconds"] = time.process_time()-started_cpu


solve = solve_problem


def diagnose_problem(scene, problem, original_result, *, remaining_calls,
                     time_limit=10.0, on_start=None, budget_check=None, persist=None):
    """Finite deletion reference; a resumable episode may drive the same steps.

    At least one ordinary solve is left in the caller's provided remaining-call
    allowance. The caller's budget check must also protect retry/check time.
    """
    if original_result.get("status") != "LOCAL_INFEASIBLE" or original_result.get("identity") != problem_identity(problem):
        raise SolverError("Deletion diagnosis requires this exact trusted infeasible assembly")
    if type(remaining_calls) is not int or remaining_calls < 0:
        raise SolverError("Invalid remaining solver-call allowance")
    blocks = deepcopy(problem["blocks"])
    def key(block):
        label = block["label"]
        return (_FAMILY_ORDER[label[0]], tuple(label[1:]))
    ordered = sorted(blocks, key=key)
    state = {"identity": problem_identity(problem), "remaining_labels": [b["label"] for b in blocks],
             "attempts": [], "solver_calls": 0, "status": "complete"}
    for block in ordered:
        if state["solver_calls"] >= max(0, remaining_calls-1):
            state["status"] = "allowance_exhausted"
            break
        if budget_check is not None and budget_check() is False:
            state["status"] = "allowance_exhausted"
            break
        relaxed = deepcopy(problem)
        relaxed["blocks"] = [b for b in blocks if b["label"] != block["label"]]
        outcome = solve_problem(scene, relaxed, time_limit=time_limit, on_start=on_start,
                                budget_check=budget_check, feasibility_only=True)
        state["solver_calls"] += outcome["solver_calls"]
        state["attempts"].append({"deleted_label": block["label"], "outcome": outcome})
        if outcome["status"] in ("ABNORMAL", "PAUSED"):
            state["status"] = outcome["status"]
            if persist:
                persist(deepcopy(state))
            break
        if outcome["status"] == "LOCAL_INFEASIBLE":
            blocks = relaxed["blocks"]
        state["remaining_labels"] = [b["label"] for b in blocks]
        if persist:
            persist(deepcopy(state))
    return state
