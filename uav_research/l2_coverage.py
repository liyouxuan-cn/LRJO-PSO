"""Host-side coverage priorities for one budgeted, first-legal repair."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import combinations
from math import inf, nextafter

from .evaluator import physical_ok
from .l1_gap import _service_priority, _service_rows, fixed_site_service
from .l2_gap import _distance, propose_gap
from .network import maximum_cardinality_flow, snr_eligibility


@dataclass(frozen=True)
class CoverageRepairContext:
    first_attempt: bool
    group_best: int
    round_best: int
    reference_k: int
    incumbent_k: int


def route_coverage_repair(scene, raw, source, context, remaining_fe):
    """Decide before building a repair projection from already certified inputs."""
    if remaining_fe <= 0:
        return {"stop": "resource_not_admitted"}

    receipt = raw["receipt"]
    source_k = source["receipt"]["values"]["K"]
    priority = max(source_k, context.reference_k) >= context.round_best
    hover = {v["subject_id"] for v in receipt["zeta"] if v["class"] == "hover_out_of_S"}
    if len(hover) <= 2 and (priority or context.first_attempt):
        return {}

    potential = fixed_site_service(scene, receipt)
    capacity = sum(raw["u"]) * scene.Q
    if len(hover) > 2:
        if potential <= source_k:
            return {"stop": "short_move_limit_no_backup"}
        joint = (priority and capacity > context.incumbent_k
                 and all(v["class"] == "hover_out_of_S" for v in receipt["zeta"]))
        return {"mode": "joint_hover" if joint else "backup"}

    # With at most two moved slots, users of the stationary slots can
    # already fit in this relaxed flow; the moved slots can add at most 2Q.
    if potential <= source_k and min(capacity, potential + 2 * scene.Q) < context.group_best:
        return {"stop": "repeat_below_group_bound"}
    return {"potential": potential}


def short_repair_cannot_reconnect(scene, raw, source):
    """Rule out connectivity for a certified, rollback-only short repair.

    The caller must know that there is no deep repair or other move type.
    Keep every enabled raw slot and allow any two to use their own enabled
    source locations. Ignore all non-radio restrictions, including which
    slots the ordinary repair is allowed to modify. If any such layout can
    connect within H hops, let the ordinary repair decide its feasibility.
    """
    if raw["receipt"]["status"] != "violation" or source["receipt"]["status"] != "feasible_G":
        return False
    tree = raw["receipt"].get("certificates", {}).get("bfs_tree", {})
    if not (tree.get("disconnected") or tree.get("over_hop")):
        return False

    points = [tuple(scene.root)]
    rollbacks = []
    for slot, active in enumerate(raw["u"]):
        if not active:
            continue
        point = tuple(raw["positions"][slot])
        source_point = tuple(source["positions"][slot])
        if source["u"][slot] and source_point != point:
            rollbacks.append((len(points), source_point))
        points.append(point)

    # Use the same distance arithmetic as L3, with one outward ULP.
    radius = nextafter(scene.Rc + scene.tau_dist, inf)
    active_mask = (1 << len(points)) - 1
    choices = []
    for original, point in rollbacks:
        choices.append((1 << original) | (1 << len(points)))
        points.append(point)

    neighbors = [0] * len(points)
    for i, j in combinations(range(len(points)), 2):
        if _distance(points[i], points[j]) <= radius:
            neighbors[i] |= 1 << j
            neighbors[j] |= 1 << i

    def connected(layout):
        reached = frontier = 1  # The root uses bit zero in every layout.
        for _ in range(scene.H):
            adjacent = 0
            while frontier:
                bit = frontier & -frontier
                adjacent |= neighbors[bit.bit_length() - 1]
                frontier ^= bit
            frontier = adjacent & layout & ~reached
            if not frontier:
                break
            reached |= frontier
            if reached == layout:
                return True
        return reached == layout

    # Each choice toggles exactly one raw location for its alternate. Slots
    # remain active; variants of the same slot never coexist in a proof graph.
    if connected(active_mask) or any(connected(active_mask ^ move) for move in choices):
        return False
    return not any(connected(active_mask ^ left ^ right) for left, right in combinations(choices, 2))


def preflight_short_rollback(scene, raw, source, route, check):
    """Resolve only the existing rollback-only branch before opening an episode."""
    if route.get("stop") or route.get("mode"):
        return route
    check()
    potential = route.get("potential")
    if potential is None:
        potential = fixed_site_service(scene, raw["receipt"])
        check()
    route = {**route, "potential": potential}
    if potential > source["receipt"]["values"]["K"]:
        return route

    # At this potential prepare_coverage uses only each slot's own certified
    # source position. History, a path query and the deep solver play no part.
    short = prepare_coverage(scene, raw, source, (), check_budget=check, potential=potential)
    check()
    candidate = short["candidate"]
    if candidate is None:
        return {**route, "stop": "short_rollback_no_candidate"}
    return {**route, "rollback_slots": candidate["moved_slots"]}


def rollback_instruction(raw, source, slots):
    """Reconstruct a sealed short choice from this update's two original records."""
    positions = list(raw["positions"])
    for slot in slots:
        positions[slot] = source["positions"][slot]
    return {"allow_deep": False, "candidate": {
        "u": list(raw["u"]), "positions": [list(point) for point in positions], "moved_slots": list(slots)}}


class _CoverageScore:
    """Rank complete physical candidates using capacities at their new sites."""

    def __init__(self, scene, raw, source, check):
        self.scene = scene
        self.check = check
        self.threshold = scene.gamma_min - scene.tau_snr
        receipt = raw["receipt"]
        order = receipt["certificates"]["flow"]["enabled_order"]
        self.slot_columns = {slot: idx for idx, slot in enumerate(order)}
        raw_rows = [tuple(x >= self.threshold for x in user["SNR_list"])
                    for user in receipt["user_diag"]]
        self.columns = list(zip(*raw_rows))
        self.point_columns = {tuple(raw["positions"][slot]): self.columns[idx]
                              for idx, slot in enumerate(order)}
        self.new_users = []
        self.source_served = []
        for user, (raw_row, old) in enumerate(zip(raw_rows, source["receipt"]["user_diag"])):
            if any(raw_row) and not any(x >= self.threshold for x in old["SNR_list"]):
                self.new_users.append(user)
            if old["served"]:
                self.source_served.append(user)
        self.scored = 0

    def _rank(self, rows):
        self.check()
        active = tuple(row for row in rows if any(row))
        return maximum_cardinality_flow(active, (0,) * len(self.columns), self.scene.Q) if active else 0

    def __call__(self, moves):
        self.check()
        columns = self.columns.copy()
        for slot, point, _kind in moves:
            if point not in self.point_columns:
                column = snr_eligibility(self.scene, [point], [0], self.threshold)
                self.point_columns[point] = tuple(user[0] for user in column)
            columns[self.slot_columns[slot]] = self.point_columns[point]
        rows = tuple(zip(*columns))
        new = [rows[i] for i in self.new_users]
        protected = new + [rows[i] for i in self.source_served]
        self.scored += 1
        # Capacity-constrained matchable user sets form a transversal matroid
        # (replace each aircraft with Q copies). A largest independent set of
        # new users extends to a largest one on each successive union. These
        # nested ranks therefore describe jointly attainable priorities.
        # Protect the two classes together before resolving a tie in favor of
        # raw's new footprint: gaining one new user cannot excuse losing an
        # arbitrarily larger number from the previous legal assignment.
        return -self._rank(protected), -self._rank(new), -self._rank(rows)


def _previous_repair_points(raw, history, check, by_slot):
    """Supply certified relay sites and retain which aircraft occupied each site."""
    config_hash = raw["receipt"]["envelope"]["config_hash"]
    for record in history:
        check()
        if record["call_id"] >= raw["call_id"] or record["run_id"] != raw["run_id"]:
            continue
        receipt = record["receipt"]
        if receipt["status"] != "feasible_G" or receipt["envelope"]["config_hash"] != config_hash:
            continue
        for slot, (active, position) in enumerate(zip(record["u"], record["positions"])):
            if active:
                point = tuple(position)
                by_slot.setdefault(slot, set()).add(point)
                yield point


def prepare_coverage(scene, raw, source, history, *, check_budget=None, path_ok=None, potential=None):
    """Choose at most one short candidate; the episode owns admission and L3.

    A tie in potential permits one same-slot rollback search only. Higher
    potential enables coverage-ranked gap sites and the episode's old fallback.
    Potential is conditional on these fixed locations becoming connected; a
    later relocation can change it. Inputs are authenticated original records.
    """
    check = check_budget if check_budget is not None else lambda: None
    receipt = raw["receipt"]
    source_receipt = source["receipt"]
    if receipt["status"] != "violation":
        raise ValueError("Coverage repair requires a violated raw input")
    if not physical_ok(source_receipt):
        raise ValueError("Coverage repair requires a physically legal source")
    source_k = source_receipt["values"]["K"]
    potential, costs = _service_priority(scene, receipt, source_k, check, potential=potential)
    promising = potential > source_k
    score = _CoverageScore(scene, raw, source, check) if promising else None
    tree = receipt["certificates"]["bfs_tree"]
    needs_network = bool(tree["disconnected"] or tree["over_hop"])
    by_slot = {}
    short_bound = {}
    points = _previous_repair_points(raw, history, check, by_slot) if promising and needs_network else ()
    # Retain only the geometry generator's input contract. Its optional score
    # callback takes slot/site changes and returns priorities, never receipts.
    raw_view = {"u": raw["u"], "positions": raw["positions"],
                "receipt": {"status": receipt["status"], "violation_feedback": receipt["violation_feedback"]}}
    source_view = {"u": source["u"], "positions": source["positions"],
                   "receipt": {"certificates": {"bfs_tree": source_receipt["certificates"]["bfs_tree"]}}}
    candidate = propose_gap(scene, raw_view, source_view, known_points=points, known_slot_points=by_slot,
                            slot_costs=costs,
                            check_budget=check, path_ok=path_ok, source_only=not promising,
                            score_moves=score, repair_connected=True, short_bound=short_bound)
    return {"potential": potential, "source_k": source_k, "candidate": candidate,
            "scored": score.scored if score is not None else 0, "short_bound": short_bound}


def prepare_coverage_candidates(scene, raw, source, *, check_budget=None, path_ok=None,
                                short_bound=None, stats=None, ledger=None, potential=None):
    """Generate the v3 short physical shortlist using only raw and source."""
    check = check_budget if check_budget is not None else lambda: None
    receipt = raw["receipt"]
    source_receipt = source["receipt"]
    if receipt["status"] != "violation":
        raise ValueError("Coverage repair requires a violated raw input")
    if not physical_ok(source_receipt):
        raise ValueError("Coverage repair requires a physically legal source")
    bound = {} if short_bound is None else short_bound
    counts = {} if stats is None else stats

    def flow(rows, column_count):
        if not rows or not column_count:
            return 0
        if ledger is not None:
            ledger.count("short.slot_costs", "flow_calls")
        return maximum_cardinality_flow(rows, (0,) * column_count, scene.Q)

    with ledger.measure("short.slot_costs") if ledger is not None else nullcontext():
        check()
        rows, order = _service_rows(scene, receipt)
        if potential is None:
            potential = flow(rows, len(order))
        columns = list(zip(*rows))
        costs = {}
        for index, column in enumerate(columns):
            if any(column):
                check()
                kept = list(zip(*(columns[:index] + columns[index + 1:])))
                costs[order[index]] = potential - flow(kept, len(order) - 1)

    raw_view = {"u": raw["u"], "positions": raw["positions"],
                "receipt": {"status": receipt["status"],
                            "violation_feedback": receipt["violation_feedback"]}}
    source_view = {"u": source["u"], "positions": source["positions"],
                   "receipt": {"certificates": {"bfs_tree": source_receipt["certificates"]["bfs_tree"]}}}
    with ledger.measure("short.generator") if ledger is not None else nullcontext():
        try:
            return propose_gap(scene, raw_view, source_view, known_points=(), known_slot_points={},
                               slot_costs=costs, check_budget=check, path_ok=path_ok,
                               source_only=False, repair_connected=True, short_bound=bound,
                               deliver_all=True, stats=counts)
        finally:
            if ledger is not None:
                for name, value in counts.items():
                    if type(value) is int:
                        metric = "cache_hits" if name == "path_cache_hits" else name
                        ledger.count("short.generator", metric, value)
