"""A bounded single-aircraft search around partially loaded, certified service sites."""
from __future__ import annotations

from math import hypot
from time import perf_counter

from .geometry import distance, hover_legal
from .l2_reconnection import _eligible_columns
from .network import communication


def compare_refinement(evaluator, source, incumbent, *, deadline):
    """Spend remaining screening time; only replace a proposal on a higher K bound."""
    fine, stats = refine_service_site(evaluator, source, deadline=deadline)
    take = fine is not None and (incumbent is None or fine["lower_bound"] > incumbent["lower_bound"])
    stats["prior_bound"] = None if incumbent is None else incumbent["lower_bound"]
    stats["refined_bound"] = None if fine is None else fine["lower_bound"]
    stats["selected"] = take
    return (fine if take else incumbent), stats


def _poll(scene, origin, target):
    """Poll three scales on each axis and towards a nearby unassigned user."""
    x, y, z = origin
    dx, dy = target[0] - x, target[1] - y
    span = hypot(dx, dy)
    points = set()
    for divisor in (8, 16, 32):
        horizontal = scene.Rc / divisor
        vertical = min(horizontal, (scene.z_max - scene.z_min) * 2 / divisor)
        points.update(((x + horizontal, y, z), (x - horizontal, y, z),
                       (x, y + horizontal, z), (x, y - horizontal, z),
                       (x, y, z + vertical), (x, y, z - vertical)))
        if span:
            fraction = min(0.5, horizontal / span)
            points.add((x + fraction * dx, y + fraction * dy, z))
    return sorted(p for p in points if p != origin and hover_legal(scene, p))


def refine_service_site(evaluator, source, *, deadline):
    """Screen at most four slots and return at most one proposal, without an L3 call.

    Keep the incumbent assignment at every other slot. For a new position the
    free seats, distinct eligible users and required backhaul are evaluated
    explicitly. Only the host can certify or adopt the returned proposal.
    """
    scene = evaluator.scene
    receipt = source["receipt"]
    if receipt["status"] != "feasible_G":
        raise ValueError("Site refinement requires a feasible source layout")
    stats = dict(slots_screened=0, sites_screened=0, communication_checks=0,
                 navigation_checks=0, ended_by_time_cap=False)

    def result(reason, candidate=None):
        stats["reason"] = reason
        return candidate, stats

    class Deadline(Exception):
        pass

    def check_time():
        if perf_counter() >= deadline:
            raise Deadline

    try:
        check_time()
        order = tuple(i for i, active in enumerate(source["u"]) if active)
        positions = tuple(tuple(p) for p in source["positions"])
        groups = receipt["certificates"]["flow"]["served_users"]
        # A full slot cannot add users with the other assignments fixed.
        # Swaps enabling a different global matching remain possible elsewhere.
        partial = [i for i in order if 0 < len(groups[str(i)]) < scene.Q]
        if not partial:
            return result("no_partially_loaded_slot")
        served = {j for group in groups.values() for j in group}
        unserved = [p for j, p in enumerate(scene.users) if j not in served]
        if not unserved:
            return result("all_users_served")
        served_mask = sum(1 << j for j in served)
        candidates = []
        for slot in partial:
            check_time()
            x, y, _ = positions[slot]
            nearest = min(unserved, key=lambda p: (p[0] - x)**2 + (p[1] - y)**2)
            candidates.append((hypot(nearest[0] - x, nearest[1] - y), slot, nearest))
        # Proximity orders the poll. A distant unserved user is never treated
        # as proof that a slot is permanently useless.
        improving = []
        for _, slot, target in sorted(candidates)[:4]:
            check_time()
            stats["slots_screened"] += 1
            own = sum(1 << j for j in groups[str(slot)])
            held = served_mask & ~own
            fixed_count = len(served) - len(groups[str(slot)])
            points = _poll(scene, positions[slot], target)
            columns = _eligible_columns(scene, points)
            stats["sites_screened"] += len(points)
            for point, eligible in columns.items():
                lower = fixed_count + min(scene.Q, (eligible & ~held).bit_count())
                retained = fixed_count + (eligible & own).bit_count()
                if lower > len(served):
                    improving.append((-lower, -retained, distance(point, positions[slot]), slot, point))
        for minus_lower, minus_retained, _, slot, point in sorted(improving):
            check_time()
            if any(distance(point, positions[j]) < scene.d_safe - scene.tau_dist
                   for j in order if j != slot):
                continue
            trial = list(positions)
            trial[slot] = point
            stats["communication_checks"] += 1
            graph = communication(scene, trial, order)
            if graph.disconnected or graph.over_hop:
                continue
            stats["navigation_checks"] += 1
            if not evaluator.navigation.query(point, check_budget=check_time)["reachable"]:
                continue
            check_time()
            return result("candidate", dict(
                u=list(source["u"]), positions=[list(p) for p in trial], lower_bound=-minus_lower,
                retained_bound=-minus_retained, moved_slot=slot, adjusted_neighbor=None,
                service_site_origin=None, service_site_kind="single_slot_refinement"))
        check_time()
        return result("no_feasible_improving_poll_point")
    except Deadline:
        stats["ended_by_time_cap"] = True
        return result("time_limit")
