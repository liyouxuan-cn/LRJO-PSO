"""Choose a small connectivity repair using information already held by L1."""
from __future__ import annotations

from .l2_gap import propose_gap
from .network import maximum_cardinality_flow


def _service_rows(scene, receipt):
    order = receipt["certificates"]["flow"]["enabled_order"]
    threshold = scene.gamma_min - scene.tau_snr
    rows = tuple(tuple(value >= threshold for value in user["SNR_list"])
                 for user in receipt["user_diag"])
    return tuple(row for row in rows if any(row)), order


def fixed_site_service(scene, receipt):
    """Capacity at the given coordinates assuming every aircraft is connected."""
    rows, order = _service_rows(scene, receipt)
    return maximum_cardinality_flow(rows, (0,) * len(order), scene.Q) if rows else 0


def _service_priority(scene, receipt, source_k, check, *, potential=None):
    # Physical legality still comes from a full L3 call.
    if potential is not None and potential <= source_k:
        check()
        return potential, {}
    rows, order = _service_rows(scene, receipt)
    depths = (0,) * len(order)
    check()
    if potential is None:
        potential = maximum_cardinality_flow(rows, depths, scene.Q) if rows else 0
    costs = {}
    if potential <= source_k:
        return potential, costs
    columns = list(zip(*rows))
    for i, slot in enumerate(order):
        if not any(columns[i]):
            continue
        check()
        others = columns[:i] + columns[i + 1:]
        kept = maximum_cardinality_flow(tuple(zip(*others)), depths[1:], scene.Q) if others else 0
        costs[slot] = potential - kept
    return potential, costs


def _previous_points(raw, history, check):
    seen = set()
    envelope = raw["receipt"]["envelope"]
    for record in history:
        check()
        if record["call_id"] >= raw["call_id"] or record["run_id"] != raw["run_id"]:
            continue
        receipt = record["receipt"]
        if receipt["status"] != "feasible_G" or receipt["envelope"]["config_hash"] != envelope["config_hash"]:
            continue
        for active, position in zip(record["u"], record["positions"]):
            if active:
                point = tuple(position)
                if point not in seen:
                    seen.add(point)
                    yield point


def prepare_gap(scene, raw, source, history, *, check_budget=None, path_ok=None):
    """Prepare one physical proposal. Input records must be trusted L1 records."""
    check = check_budget if check_budget is not None else lambda: None
    receipt = raw["receipt"]
    if receipt["status"] != "violation" or source["receipt"]["status"] != "feasible_G":
        return None
    network = receipt["certificates"]["bfs_tree"]
    if not network["disconnected"] and not network["over_hop"]:
        return None
    source_k = source["receipt"]["values"]["K"]
    potential, costs = _service_priority(scene, receipt, source_k, check)
    source_only = potential <= source_k
    points = () if source_only else _previous_points(raw, history, check)
    # The geometry generator needs physical violations and the old tree, not
    # the users, scores, or records from which the priorities were derived.
    raw_physical = {"u": raw["u"], "positions": raw["positions"],
                    "receipt": {"status": receipt["status"],
                                "violation_feedback": receipt["violation_feedback"]}}
    source_physical = {"u": source["u"], "positions": source["positions"],
                       "receipt": {"certificates": {"bfs_tree": source["receipt"]["certificates"]["bfs_tree"]}}}
    return propose_gap(scene, raw_physical, source_physical, known_points=points,
                       slot_costs=costs, check_budget=check, path_ok=path_ok, source_only=source_only)
