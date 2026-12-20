"""Jointly relocate a critical relay and reconnect its downstream aircraft."""
from __future__ import annotations

from math import dist
import time

from .geometry import distance
from .network import ROOT as STATION, communication, snr_eligibility


def _signal_columns(scene, receipt):
    """Read the L3 signal threshold in the flow certificate's slot order."""
    order = receipt["certificates"]["flow"]["enabled_order"]
    masks = [0] * len(order)
    threshold = scene.gamma_min - scene.tau_snr
    for user, row in enumerate(receipt["user_diag"]):
        bit = 1 << user
        for column, signal in enumerate(row["SNR_list"]):
            if signal >= threshold:
                masks[column] |= bit
    return zip(order, masks, strict=True)


def add_legal_sites(scene, sites, record, *, before_call_id, run_id=None):
    """Extend the catalogue with positions from one validated, earlier record.

    Each point holds (eligible user mask, first call ID, first slot). Replaying
    records in any order gives the same origins and scores.
    """
    cid = record["call_id"]
    if not 0 <= cid < before_call_id or (run_id is not None and record["run_id"] != run_id):
        return
    receipt = record["receipt"]
    if receipt["status"] != "feasible_G" or receipt["envelope"] != scene.meta(cid):
        return
    for slot, mask in _signal_columns(scene, receipt):
        point = tuple(record["positions"][slot])
        prior = sites.get(point)
        if prior is not None:
            if prior[0] != mask:
                raise ValueError("L3 signal mask changed at an identical site")
            if prior[1:] <= (cid, slot):
                continue
        sites[point] = (mask, cid, slot)


def _eligible_columns(scene, points):
    if not points:
        return {}
    rows = snr_eligibility(scene, points, range(len(points)), scene.gamma_min - scene.tau_snr)
    return {point: sum(1 << user for user, eligible in enumerate(column) if eligible)
            for point, column in zip(points, zip(*rows), strict=True)}


def _two_aircraft_capacity(left, right, cap):
    """Maximum number of additional distinct users assignable to two aircraft."""
    return min((left | right).bit_count(), min(cap, left.bit_count()) + min(cap, right.bit_count()))


def _fixed_components(network, positions, root):
    """Fixed-site radio components. The hop limit is checked on a complete proposal."""
    remaining = set(network.node_order)
    components = []
    for node in network.node_order:
        if node not in remaining:
            continue
        queue = [node]
        remaining.remove(node)
        for i in queue:
            neighbors = remaining.intersection(network.adjacency[i])
            queue.extend(sorted(neighbors))
            remaining.difference_update(neighbors)
        components.append(tuple(root if i < 0 else positions[i] for i in queue))
    return components


def relay_reconnection(evaluator, source, sites, deadline):
    """Construct at most one candidate from an L3-certified source and earlier sites.

    The service estimate ranks proposals. The host still charges and evaluates
    the returned layout through its normal L3 path.
    """
    return _search_reconnection(evaluator, source, sites, deadline)


def uncovered_reconnection(evaluator, source, sites, *, variant, deadline):
    """Offer one new service site, using only this layout and its live history."""
    if type(variant) is not int or variant < 0:
        raise ValueError("The cluster variant must be a nonnegative round number")
    return _search_reconnection(evaluator, source, sites, deadline, variant=variant)


def _uncovered_sites(scene, base, positions, source_columns, known, variant):
    from .l1_branch import _cluster_points, _legal_points

    missing = (1 << scene.N) - 1
    for mask in source_columns.values():
        missing &= ~mask
    if not missing:
        return missing, []
    users = (p for i, p in enumerate(scene.users) if missing & (1 << i))
    # At most two moving aircraft can occur after the last fixed anchor on
    # the path to a new site. The later complete graph check is decisive.
    anchors = [(tuple(scene.root), min(2, scene.H))]
    anchors.extend((positions[i], min(2, scene.H - base.depth[i]))
                   for i in base.valid_slots if base.depth[i] < scene.H)
    points = set()
    for p in _cluster_points(scene, variant, users):
        spans = [(distance(anchor, p), anchor, hops) for anchor, hops in anchors]
        excess, span, anchor, hops = min(
            (span - hops * scene.Rc, span, anchor, hops) for span, anchor, hops in spans
        )
        if excess <= hops * scene.tau_dist:
            points.add(p)
            continue
        # Give an uncovered cluster just outside the radio frontier a site on
        # the reachable side as well. _legal_points uses the L1 box rules.
        ratio = hops * scene.Rc / span
        shifted = tuple(a + (b - a) * ratio for a, b in zip(anchor, p, strict=True))
        points.update(_legal_points(scene, shifted)[:1])
    return missing, sorted(points - known.keys())


class _SiteDeadline(Exception):
    """The new site's navigation query used the remaining screening time."""


def _search_reconnection(evaluator, source, sites, deadline, *, variant=None):
    from .l1_branch import _legal_points

    if source["receipt"]["status"] != "feasible_G":
        raise ValueError("Relay reconnection requires a feasible source layout")
    new_sites = variant is not None
    stats = {"critical_zero_load_slots": [], "local_pairs_visited": 0, "screened_pairs": 0,
             "communication_checks": 0, "ended_by_time_cap": False}

    def result(candidate=None, reason="no_candidate"):
        if new_sites:
            stats["reason"] = "time_limit" if stats["ended_by_time_cap"] else (
                "candidate" if candidate is not None else reason)
        return candidate, stats

    if time.perf_counter() >= deadline:
        stats["ended_by_time_cap"] = True
        return result()
    if not new_sites and not sites:
        return result()
    scene = evaluator.scene
    order = tuple(i for i, enabled in enumerate(source["u"]) if enabled)
    positions = [tuple(p) for p in source["positions"]]
    base = communication(scene, positions, order)
    groups = source["receipt"]["certificates"]["flow"]["served_users"]
    assigned = {int(i): sum(1 << j for j in users) for i, users in groups.items()}
    served = sum(assigned.values())
    source_k = served.bit_count()
    radius = scene.Rc + scene.tau_dist
    separation = scene.d_safe - scene.tau_dist
    original_slots = {point: i for i, point in enumerate(positions) if source["u"][i]}
    columns = {point: entry[0] for point, entry in sites.items()}
    source_columns = {positions[slot]: mask for slot, mask in _signal_columns(scene, source["receipt"])}
    columns.update(source_columns)
    known_path = {point: True for point in columns}
    metric = distance if new_sites else dist
    if new_sites:
        stats.update(generated_sites=0, service_sites=0, component_rejections=0,
                     communication_passes=0, navigation_rejections=0)
        if all(assigned[i] for i in order):
            return result(reason="no_spare_relay")
        missing, points = _uncovered_sites(scene, base, positions, source_columns, columns, variant)
        if not missing:
            return result(reason="no_uncovered_users")
        stats["generated_sites"] = len(points)
        columns.update(_eligible_columns(scene, points))
        targets = (p for p in points if columns[p] & missing)
    else:
        targets = (p for p, (mask, _, _) in sites.items() if mask & ~served)
    targets = sorted(targets, key=lambda p: (-(columns[p] & ~served).bit_count(), p))
    if new_sites:
        stats["service_sites"] = len(targets)
        if time.perf_counter() >= deadline:
            stats["ended_by_time_cap"] = True
            return result()
    if not targets:
        return result(reason="no_new_service_site")
    best = None
    best_rank = (source_k, source_k, 0, 0.0)

    def check_deadline():
        if time.perf_counter() >= deadline:
            raise _SiteDeadline

    def path_reachable(point):
        if point not in known_path:
            if new_sites:
                try:
                    report = evaluator.navigation.query(point, check_budget=check_deadline)
                except _SiteDeadline:
                    stats["ended_by_time_cap"] = True
                    return False
            else:
                report = evaluator.navigation.query(point)
            known_path[point] = bool(report["reachable"])
        return known_path[point]

    def consider(trial, target, bridge, relay, helper, affected, rank):
        nonlocal best, best_rank
        if rank <= best_rank:
            return
        stats["communication_checks"] += 1
        graph = communication(scene, trial, order)
        if graph.disconnected or graph.over_hop:
            return
        if new_sites:
            stats["communication_passes"] += 1
        if not path_reachable(target) or (bridge is not None and not path_reachable(bridge)):
            if new_sites and not stats["ended_by_time_cap"]:
                stats["navigation_rejections"] += 1
            return
        best_rank = rank
        best = {"u": list(source["u"]), "positions": [list(p) for p in trial],
                "lower_bound": rank[0], "retained_bound": rank[1],
                "released_relay": relay, "adjusted_neighbor": helper,
                "affected_if_only_removed": affected,
                "service_site_origin": None if new_sites else list(sites[target][1:])}
        if new_sites:
            best["service_site_kind"] = "uncovered_cluster"

    for relay in (i for i in order if not assigned[i]):
        if time.perf_counter() >= deadline:
            stats["ended_by_time_cap"] = True
            return result(best)
        kept = tuple(i for i in order if i != relay)
        after_removal = communication(scene, positions, kept)
        affected = sorted(after_removal.disconnected + after_removal.over_hop)
        if not affected:
            if new_sites:
                # A spare with an alternate path for all downstream aircraft
                # can move by itself and retain the entire old assignment.
                for target in targets:
                    if time.perf_counter() >= deadline:
                        stats["ended_by_time_cap"] = True
                        return result(best)
                    gain = min(scene.Q, (columns[target] & ~served).bit_count())
                    rank = (source_k + gain, source_k, -1, -metric(positions[relay], target))
                    if rank <= best_rank or any(metric(target, positions[i]) < separation for i in kept):
                        continue
                    trial = positions.copy()
                    trial[relay] = target
                    consider(trial, target, None, relay, None, affected, rank)
            continue
        stats["critical_zero_load_slots"].append(relay)
        helpers = sorted((i for i in base.adjacency[relay] if i != STATION),
                         key=lambda i: (assigned[i].bit_count(), i))
        for helper in helpers:
            if time.perf_counter() >= deadline:
                stats["ended_by_time_cap"] = True
                return result(best)
            stats["local_pairs_visited"] += 1
            fixed = tuple(i for i in order if i not in (relay, helper))
            fixed_net = communication(scene, positions, fixed)
            upstream = [scene.root] + [positions[i] for i in fixed_net.valid_slots
                                      if fixed_net.depth[i] < scene.H - 1]
            stranded = fixed_net.disconnected + fixed_net.over_hop
            support = set(sites) | {positions[relay], positions[helper]}
            # Midpoints give the neighbor a chance to reattach the isolated
            # branch to a different upstream node, without moving the endpoints.
            for a in upstream:
                for i in stranded:
                    b = positions[i]
                    if metric(a, b) <= 2 * radius:
                        middle = tuple((x + y) / 2 for x, y in zip(a, b, strict=True))
                        support.update(_legal_points(scene, middle))

            def fits(point):
                return (original_slots.get(point) not in fixed
                        and all(metric(point, positions[i]) >= separation for i in fixed))

            components = _fixed_components(fixed_net, positions, scene.root)
            all_connections = (1 << len(components)) - 1

            def connections(point):
                return sum(1 << i for i, group in enumerate(components)
                           if any(metric(point, p) <= radius for p in group))

            support = sorted(p for p in support if metric(p, positions[helper]) <= radius and fits(p))
            possible_targets = [p for p in targets if p != positions[relay] and fits(p)]
            columns.update(_eligible_columns(scene, sorted(set(support) - columns.keys())))
            bridges = [(point, connections(point)) for point in support]
            held = served & ~assigned[helper]  # The released relay had zero assigned users.
            n_held = held.bit_count()
            for target in possible_targets:
                if time.perf_counter() >= deadline:
                    stats["ended_by_time_cap"] = True
                    return result(best)
                target_users = columns[target] & ~held
                target_links = connections(target)
                for bridge, bridge_links in bridges:
                    if (target_links | bridge_links) != all_connections:
                        if new_sites:
                            stats["component_rejections"] += 1
                        continue
                    pair_distance = metric(target, bridge)
                    if pair_distance < separation or (not (target_links & bridge_links) and pair_distance > radius):
                        continue
                    stats["screened_pairs"] += 1
                    bridge_users = columns[bridge] & ~held
                    lower = n_held + _two_aircraft_capacity(target_users, bridge_users, scene.Q)
                    if lower < best_rank[0] or lower <= source_k:
                        continue
                    retained = n_held + _two_aircraft_capacity(target_users & served,
                                                              bridge_users & served, scene.Q)
                    moved = 1 + int(bridge != positions[helper])
                    displacement = metric(positions[relay], target) + metric(positions[helper], bridge)
                    rank = (lower, retained, -moved, -displacement)
                    if rank <= best_rank:
                        continue
                    trial = positions.copy()
                    trial[relay], trial[helper] = target, bridge
                    consider(trial, target, bridge, relay, helper, affected, rank)
                    if stats["ended_by_time_cap"]:
                        return result(best)
    reason = "no_candidate"
    if new_sites:
        if stats["navigation_rejections"]:
            reason = "flight_path_unreachable"
        elif stats["communication_checks"] or (stats["component_rejections"] and not stats["screened_pairs"]):
            reason = "backhaul_failed"
        else:
            reason = "no_service_gain_within_move"
    return result(best, reason)
