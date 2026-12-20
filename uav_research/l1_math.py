"""Deterministic L1 geometry, archives and factor clock (02, sections 2--10).

Records are ordinary JSON dictionaries. The caller must authenticate complete
L3 receipts before admitting records here; these helpers additionally check
their bound identity, defined objectives and integer hop certificate. They do
not evaluate candidates, spend FE, or change the original records.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import heapq
import math
from pathlib import Path
import struct

from .evaluator import kahan
from .model import InputError, numeric_backend_identity, validate_candidate

JV_POLICY = "jv-float-canonical/20261102-v1"


def _zero(x):
    x = float(x)
    if not math.isfinite(x):
        raise ArithmeticError("non-finite canonical key input")
    return 0.0 if x == 0.0 else x


def _q(scene, values):
    quotients = tuple(x / scene.tau_key for x in values)
    if not all(math.isfinite(x) for x in quotients):
        raise ArithmeticError("canonical key division overflow")
    return tuple(round(x) for x in quotients)


def row_key(scene, state, i, *, reference=False):
    values = tuple(_zero(x) for x in state["positions"][i]) + (
        (0.0, 0.0, 0.0) if reference else
        tuple(_zero(x) for x in state.get("velocity", [[0.0]*3]*scene.m)[i]))
    return (state["u"][i], _q(scene, values), values, i)


def _position_key(scene, state, i):
    p = tuple(_zero(x) for x in state["positions"][i])
    return (_q(scene, p), p, i)


def phys_key(scene, state):
    u, positions = validate_candidate(scene, state["u"], state["positions"])
    rows = []
    for i, enabled in enumerate(u):
        if enabled:
            p = tuple(_zero(x) for x in positions[i])
            rows.append((_q(scene, p), p))
    return (sum(u), tuple(sorted(rows)))


def is_formal(record):
    r = record.get("receipt", {})
    v = r.get("values", {})
    mask = r.get("defined_mask", {})
    return (r.get("status") == "feasible_G" and type(v.get("K")) is int
            and v["K"] >= 1 and all(mask.get(k) is True for k in ("K", "E", "h_bar"))
            and all(type(v.get(k)) in (int, float) and math.isfinite(v[k])
                    for k in ("E", "h_bar")))


def _check_record(scene, record):
    if not is_formal(record):
        raise InputError("L1 archive requires a formally feasible K>=1 receipt")
    call_id = record.get("call_id")
    if type(call_id) is not int or call_id < 0:
        raise InputError("record call_id must be a nonnegative integer")
    if record["receipt"].get("envelope") != scene.meta(call_id):
        raise InputError("record and frozen evaluation identity disagree")
    validate_candidate(scene, record["u"], record["positions"])
    v = record["receipt"]["values"]
    if v["E"] < 0 or not 2 <= v["h_bar"] <= scene.H + 1:
        raise InputError("invalid formal objectives")


def record_key(scene, record):
    _check_record(scene, record)
    v = record["receipt"]["values"]
    return (v["E"], v["h_bar"], phys_key(scene, record), record["call_id"])


def squared_distance(scene, p, q):
    dx, dy, dz = (float(p[i]) - float(q[i]) for i in range(3))
    value = ((dx*dx + dy*dy) + dz*dz) / (scene.D_S*scene.D_S)
    if not math.isfinite(value):
        raise ArithmeticError("non-finite L1 matching distance")
    return value


@lru_cache(maxsize=1)
def _jv_backend():
    import scipy
    import scipy.optimize._lsap as backend
    if scipy.__version__ != "1.18.0":
        raise RuntimeError("frozen L1 JV requires SciPy 1.18.0")
    return {**numeric_backend_identity(), "scipy": scipy.__version__,
            "lsap_binary_sha256": hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest()}


def matching_cost(matrix, pairs):
    """Actual chosen costs, ordinary addition in increasing source-row order."""
    total = 0.0
    for row, col in sorted(pairs):
        total = total + float(matrix[row][col])
        if not math.isfinite(total):
            raise ArithmeticError("non-finite MatchingCost")
    return total


def jv_match(scene, source, target, source_slots=None, target_slots=None,
             *, pure_positions=False):
    """Return the fixed backend's actual mapping, never a perturbed tie solution."""
    validate_candidate(scene, source["u"], source["positions"])
    validate_candidate(scene, target["u"], target["positions"])
    if source_slots is None:
        source_slots = [i for i in range(scene.m) if source["u"][i]]
    if target_slots is None:
        target_slots = [i for i in range(scene.m) if target["u"][i]]
    for slots in (source_slots, target_slots):
        if len(set(slots)) != len(slots) or any(type(i) is not int or not 0 <= i < scene.m for i in slots):
            raise InputError("invalid matching slot domain")
    rows = sorted(source_slots, key=lambda i: _position_key(scene, source, i)
                  if pure_positions else row_key(scene, source, i))
    cols = sorted(target_slots, key=lambda i: _position_key(scene, target, i)
                  if pure_positions else row_key(scene, target, i, reference=True))
    matrix = [[squared_distance(scene, source["positions"][i], target["positions"][j])
               for j in cols] for i in rows]
    digest = hashlib.sha256(struct.pack(">QQ", len(rows), len(cols)))
    for row in matrix:
        for value in row:
            digest.update(struct.pack(">d", value))
    backend = _jv_backend()
    pairs = []
    if rows and cols:
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(matrix, maximize=False)
        pairs = sorted((int(i), int(j)) for i, j in zip(ri, ci))
    if (len(pairs) != min(len(rows), len(cols))
            or len({i for i, _ in pairs}) != len(pairs)
            or len({j for _, j in pairs}) != len(pairs)
            or any(not 0 <= i < len(rows) or not 0 <= j < len(cols) for i, j in pairs)):
        raise ArithmeticError("invalid JV matching structure")
    return {"policy": JV_POLICY, "backend": dict(backend),
            "row_order": rows, "column_order": cols,
            "row_indices": [i for i, _ in pairs], "column_indices": [j for _, j in pairs],
            "pairs": [[rows[i], cols[j]] for i, j in pairs],
            "cost": matching_cost(matrix, pairs), "cost_sha256": digest.hexdigest()}


def align_reference(scene, source, reference):
    main = jv_match(scene, source, reference)
    used = {j for _, j in main["pairs"]}
    supplement = jv_match(scene, source, reference,
        [i for i in range(scene.m) if not source["u"][i]],
        [i for i in range(scene.m) if reference["u"][i] and i not in used])
    aligned_u = [0]*scene.m
    positions = [None]*scene.m
    for i, j in main["pairs"] + supplement["pairs"]:
        aligned_u[i] = 1
        positions[i] = list(reference["positions"][j])
    return {"aligned_u": aligned_u, "aligned_positions": positions,
            "main": main, "supplement": supplement}


def velocity_limits(scene):
    return [min(0.15*(b-a), 0.25*scene.Rc)
            for a, b in zip(scene.hover_lower, scene.hover_upper)]


def transport_velocity(scene, source, accepted, vmax=None):
    limits = velocity_limits(scene) if vmax is None else list(vmax)
    if len(limits) != 3 or any(not math.isfinite(x) or x < 0 for x in limits):
        raise InputError("invalid transport velocity limits")
    matching = jv_match(scene, source, accepted, pure_positions=True)
    velocity = [[0.0]*3 for _ in range(scene.m)]
    clipped = []
    for i, j in matching["pairs"]:
        for axis in range(3):
            d = float(accepted["positions"][j][axis]) - float(source["positions"][i][axis])
            if not math.isfinite(d):
                raise ArithmeticError("non-finite transport displacement")
            velocity[j][axis] = max(-limits[axis], min(limits[axis], d))
            if abs(d) > limits[axis]:
                clipped.append([j, axis])
    return {"velocity": velocity, "matching": matching, "clipped": clipped,
            "unmatched_accepted": sorted(set(i for i in range(scene.m) if accepted["u"][i])
                                         - {j for _, j in matching["pairs"]})}


def fallback_velocity(source):
    """Fixed failure damping, independent of the configured PSO inertia."""
    result = [[0.7*float(v) for v in row] if source["u"][i] else [0.0]*3
              for i, row in enumerate(source["velocity"])]
    if any(not math.isfinite(x) for row in result for x in row):
        raise ArithmeticError("non-finite fallback velocity")
    return result


def geometry_g(scene, a, b):
    """Symmetric nearest-neighbor squared difference; undefined if either empty."""
    rows = sorted((i for i in range(scene.m) if a["u"][i]), key=lambda i: _position_key(scene, a, i))
    cols = sorted((i for i in range(scene.m) if b["u"][i]), key=lambda i: _position_key(scene, b, i))
    if not rows or not cols:
        return None
    left = [tuple(float(x) for x in a["positions"][i]) for i in rows]
    right = [tuple(float(x) for x in b["positions"][j]) for j in cols]
    scale = scene.D_S
    scale_squared = scale*scale
    col_min = [math.inf]*len(right)
    row_min = []
    for x, y, z in left:
        best = math.inf
        for k, (qx, qy, qz) in enumerate(right):
            dx, dy, dz = x-qx, y-qy, z-qz
            d = ((dx*dx + dy*dy) + dz*dz) / scale_squared
            if not math.isfinite(d):
                raise ArithmeticError("non-finite L1 matching distance")
            best = min(best, d)
            col_min[k] = min(col_min[k], d)
        row_min.append(best)
    result = (kahan(row_min)/len(rows) + kahan(col_min)/len(cols))*0.5
    if not math.isfinite(result):
        raise ArithmeticError("non-finite geometric difference")
    return result


def factor_sizes(population):
    if type(population) is not int or population < 3:
        raise InputError("L1 population must be an integer >=3")
    factors = set()
    for s in range(1, math.isqrt(population)+1):
        if population % s == 0:
            factors.update((s, population//s))
    return sorted(s for s in factors if s >= 3)


def stage_index(population, budget, init_cost, count, host_policy="factor_scheduled"):
    sizes = factor_sizes(population)
    if any(type(x) is not int for x in (budget, init_cost, count)) or not 0 <= init_cost <= count <= budget:
        raise InputError("invalid integer factor-clock counters")
    if host_policy == "fixed_single_swarm_mixed_pso":
        return len(sizes)-1
    if host_policy != "factor_scheduled":
        raise InputError("unknown L1 host policy")
    if budget == init_cost:
        return None
    return min(len(sizes)-1, len(sizes)*(count-init_cost)//(budget-init_cost))


def partition(permutation, size):
    n = len(permutation)
    factor_sizes(n)
    if sorted(permutation) != list(range(n)) or any(type(x) is not int for x in permutation):
        raise InputError("partition permutation must contain every pid exactly once")
    if type(size) is not int or size < 3 or n % size:
        raise InputError("invalid factor group size")
    return [list(permutation[start:start+size]) for start in range(0, n, size)]


def _values(record):
    return record["receipt"]["values"]


def dominates(a, b):
    a, b = _values(a), _values(b)
    if a["K"] != b["K"]:
        return a["K"] > b["K"]
    if a["K"] < 1 or a["h_bar"] is None or b["h_bar"] is None:
        raise InputError("K=0 has no Pareto objective")
    te = 1e-9*max(1.0, abs(a["E"]), abs(b["E"]))
    return (a["E"] <= b["E"]+te and a["h_bar"] <= b["h_bar"]+1e-9
            and (a["E"] < b["E"]-te or a["h_bar"] < b["h_bar"]-1e-9))


def objectives_close(a, b):
    a, b = _values(a), _values(b)
    if a["K"] != b["K"] or a["K"] < 1:
        return False
    te = 1e-9*max(1.0, abs(a["E"]), abs(b["E"]))
    return abs(a["E"]-b["E"]) <= te and abs(a["h_bar"]-b["h_bar"]) <= 1e-9


def certified_hop_total(record):
    """Derive J from authenticated service pairs and BFS, never round K*h."""
    r = record["receipt"]
    flow, depths = r["certificates"]["flow"], r["certificates"]["bfs_tree"]["depth"]
    pairs = flow["y"]
    if len(pairs) != r["values"]["K"] or len({user for user, _ in pairs}) != len(pairs):
        raise InputError("inconsistent certified service cardinality")
    total = 0
    for _, slot in pairs:
        depth = depths[str(slot)]
        if type(depth) is not int or depth < 1:
            raise InputError("invalid certified BFS depth")
        total += 1+depth
    if r["values"]["h_bar"] != total/r["values"]["K"]:
        raise InputError("hop objective differs from its integer certificate")
    return total


def _records(scene, records, allowed_call_ids=None):
    records = list(records)
    runs = {r["run_id"] for r in records if "run_id" in r}
    if len(runs) > 1:
        raise InputError("mixed-run L1 archive records")
    physical_labels = {}
    for record in records:
        _check_record(scene, record)
        refs = record.get("source_call_ids", [record["call_id"]])
        if any(type(x) is not int or x < 0 for x in refs):
            raise InputError("invalid archive source reference")
        if allowed_call_ids is not None and not set(refs + [record["call_id"]]) <= set(allowed_call_ids):
            raise InputError("record outside allowed L1 source set")
        key = phys_key(scene, record)
        if key in physical_labels and physical_labels[key] != _values(record):
            raise InputError("same physical deployment has conflicting formal objectives")
        physical_labels[key] = _values(record)
    return records


def nondominated(scene, records, *, allowed_call_ids=None):
    records = _records(scene, records, allowed_call_ids)
    if not records:
        return []
    best_k = max(_values(r)["K"] for r in records)
    layer = sorted((r for r in records if _values(r)["K"] == best_k), key=lambda r: record_key(scene, r))
    # Only use the proved integer-hop shortcut in its frozen spacing domain.
    hops = [certified_hop_total(r) for r in layer]
    if scene.m*scene.Q > 960 or scene.H > 10:
        selected = [r for r in layer if not any(dominates(a, r) for a in layer)]
    else:
        groups = {}
        for j, r in zip(hops, layer):
            groups.setdefault(j, []).append(r)
        previous = None
        selected = []
        for j in sorted(groups):
            members = groups[j]
            lowest = min(members, key=lambda r: record_key(scene, r))
            for r in members:
                e = _values(r)["E"]
                e0 = _values(lowest)["E"]
                dominated = e0 < e-1e-9*max(1.0, abs(e0), abs(e))
                if previous is not None:
                    ep = _values(previous)["E"]
                    dominated |= ep <= e+1e-9*max(1.0, abs(ep), abs(e))
                if not dominated:
                    selected.append(r)
            if previous is None or record_key(scene, lowest) < record_key(scene, previous):
                previous = lowest
        selected.sort(key=lambda r: record_key(scene, r))
    if not selected:
        raise ArithmeticError("nonempty highest-K layer yielded an empty archive")
    return selected


def _with_refs(record):
    result = deepcopy(record)
    result["source_call_ids"] = sorted(set(record.get("source_call_ids", []) + [record["call_id"]]))
    return result


def _merge_refs(representative, other):
    representative["source_call_ids"] = sorted(set(representative["source_call_ids"])
        | set(other.get("source_call_ids", [])) | {other["call_id"]})


def crowding_distances(scene, records):
    """Distances in input order; infinity is internal and must not be JSON saved."""
    records = list(records)
    n = len(records)
    if n <= 2:
        return [math.inf]*n
    distances = [0.0]*n
    keys = [record_key(scene, r) for r in records]
    for name in ("E", "h_bar"):
        order = sorted(range(n), key=lambda i: (_values(records[i])[name], keys[i]))
        width = _values(records[order[-1]])[name] - _values(records[order[0]])[name]
        if width == 0:
            continue
        distances[order[0]] = distances[order[-1]] = math.inf
        for p in range(1, n-1):
            i = order[p]
            distances[i] += (_values(records[order[p+1]])[name]
                             - _values(records[order[p-1]])[name])/width
    return distances


def truncate_crowding(scene, records, capacity):
    """Heap/neighbor equivalent of repeated complete crowding recomputation."""
    if type(capacity) is not int or capacity < 1:
        raise InputError("archive capacity must be a positive integer")
    records = sorted(records, key=lambda r: record_key(scene, r))
    n = len(records)
    if n <= capacity:
        return records
    if capacity < 4:
        # Outside the fixed-capacity proof, retain the literal reference rule.
        while len(records) > capacity:
            scores = crowding_distances(scene, records)
            loser = min(range(len(records)), key=lambda i: (scores[i], -i))
            del records[loser]
        return records
    values = [[_values(r)[key] for r in records] for key in ("E", "h_bar")]
    previous, following, widths = [], [], []
    for dim in values:
        order = sorted(range(n), key=lambda i: (dim[i], i))
        before, after = [-1]*n, [-1]*n
        for p, i in enumerate(order):
            before[i] = order[p-1] if p else -1
            after[i] = order[p+1] if p+1 < n else -1
        previous.append(before)
        following.append(after)
        widths.append(dim[order[-1]]-dim[order[0]])
    alive, versions = [True]*n, [0]*n

    def distance(i):
        total = 0.0
        for d in range(2):
            if widths[d] == 0:
                continue
            lo, hi = previous[d][i], following[d][i]
            if lo < 0 or hi < 0:
                return math.inf
            total += (values[d][hi]-values[d][lo])/widths[d]
        return total

    heap = [(distance(i), -i, 0) for i in range(n)]
    heapq.heapify(heap)
    remaining = n
    while remaining > capacity:
        _, negative_i, version = heapq.heappop(heap)
        i = -negative_i
        if not alive[i] or version != versions[i]:
            continue
        alive[i] = False
        remaining -= 1
        changed = set()
        for d in range(2):
            lo, hi = previous[d][i], following[d][i]
            if lo >= 0:
                following[d][lo] = hi
                changed.add(lo)
            if hi >= 0:
                previous[d][hi] = lo
                changed.add(hi)
        for j in sorted(changed):
            versions[j] += 1
            heapq.heappush(heap, (distance(j), -j, versions[j]))
    return [r for i, r in enumerate(records) if alive[i]]


def archive(scene, records, capacity, *, allowed_call_ids=None):
    representatives = {}
    for r in nondominated(scene, records, allowed_call_ids=allowed_call_ids):
        key = phys_key(scene, r)
        if key not in representatives:
            representatives[key] = _with_refs(r)
        else:
            rep = representatives[key]
            if _values(rep) != _values(r):
                raise InputError("same physical deployment has conflicting formal objectives")
            _merge_refs(rep, r)
    return truncate_crowding(scene, list(representatives.values()), capacity)


def final_front(scene, records, *, allowed_call_ids=None):
    result, last_by_j = [], {}
    for r in nondominated(scene, records, allowed_call_ids=allowed_call_ids):
        j = certified_hop_total(r)
        if scene.m*scene.Q <= 960 and scene.H <= 10:
            previous = last_by_j.get(j)
            representative = previous if previous is not None and objectives_close(previous, r) else None
        else:
            representative = next((a for a in result if objectives_close(a, r)), None)
        if representative is not None:
            _merge_refs(representative, r)
        else:
            rep = _with_refs(r)
            result.append(rep)
            last_by_j[j] = rep
    return result
