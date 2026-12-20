"""Construct a raw L1 proposal by exchanging a certified relay subtree.

Scores below count a concrete partial assignment. Only the host's normal L3
evaluation certifies navigation feasibility and the optimized objectives.
"""
from __future__ import annotations

from math import ceil, cos, dist, floor, pi, sin

from .geometry import distance, hover_legal, point_box_distance
from .l1_initialization import reference_height
from .network import communication, snr_eligibility


def _legal_points(scene, point):
    """Nearest legal face offsets when a straight-line relay lands in a box."""
    if hover_legal(scene, point):
        return [point]
    options = set()
    pad = max(scene.d_safe * .01, 2 * scene.tau_geom)
    for box in scene.obstacles:
        if point_box_distance(point, box) > scene.tau_geom:
            continue
        for axis in range(3):
            for value in (box.lower[axis] - pad, box.upper[axis] + pad):
                shifted = list(point)
                shifted[axis] = value
                if hover_legal(scene, shifted):
                    options.add(tuple(shifted))
    return sorted(options, key=lambda p: (dist(point, p), p))


def _cluster_points(scene, variant, users=None):
    # Scale cells to the backhaul range. Multiple slightly separated endpoints
    # let an overloaded hotspot use more than one service UAV.
    width = scene.Rc / 2
    cells = {}
    shift = .5 * width * (variant % 2)
    origin_x, _, origin_y, _ = scene.bounds
    for x, y, _ in (scene.users if users is None else users):
        key = (floor((x-origin_x+shift)/width), floor((y-origin_y+shift)/width))
        cells.setdefault(key, []).append((x, y))
    if (scene.los_a, scene.los_b, scene.eta_los, scene.eta_nlos) == (9.61, .16, 1., 20.):
        height = reference_height(scene)["height"]
    else:
        height = (scene.z_min + scene.z_max) / 2
    angle = (variant % 8) * pi / 4
    spacing = 1.1 * scene.d_safe
    points = set()
    for cell in sorted(cells, key=lambda c: (-len(cells[c]), c))[:min(48, 2*scene.m)]:
        group = cells[cell]
        x = sum(p[0] for p in group) / len(group)
        y = sum(p[1] for p in group) / len(group)
        for offset in (0, 1, -1):
            p = (x + offset * spacing * cos(angle), y + offset * spacing * sin(angle), height)
            points.update(_legal_points(scene, p)[:1])
    return sorted(points)


def _targets(scene, variant):
    points = _cluster_points(scene, variant)
    masks = {}
    if points:
        eligible = snr_eligibility(scene, points, range(len(points)), scene.gamma_min - scene.tau_snr)
        for i, p in enumerate(points):
            masks[p] = frozenset(j for j, row in enumerate(eligible) if row[i])
    return masks


def _cut_options(ordered, tree, loads):
    descendants = {i: {i} for i in ordered}
    for i in sorted(ordered, key=lambda k: -tree["depth"][str(k)]):
        parent = tree["parent"][str(i)]
        if parent is not None:
            descendants[parent].update(descendants[i])
    # Keep both cheap small cuts and a few larger cuts. Considering only leaves
    # would miss a costly chain ending in fully occupied service UAVs.
    choices = []
    for slots in descendants.values():
        if len(slots) == len(ordered) and len(slots) > 1:
            continue
        lost = sum(loads[str(i)] for i in slots)
        choices.append((lost/len(slots), lost, tuple(sorted(slots))))
    choices.sort()
    return [item[2] for item in choices[:4]]


def _route(scene, start, target, hops, occupied):
    if hops == 1:
        return [target]
    points = []
    last = start
    for remaining in range(hops, 1, -1):
        ideal = tuple(a+(b-a)/remaining for a,b in zip(last, target))
        relay = next((p for p in _legal_points(scene, ideal)
                      if dist(last, p) <= scene.Rc and dist(p, target) <= (remaining-1)*scene.Rc
                      and all(dist(p,q) >= scene.d_safe for q in (*occupied, *points, target))), None)
        if relay is None:
            return None
        points.append(relay)
        last = relay
    return points + [target]


def _grow(scene, source, cut, targets, masks, allow_growth):
    active = list(source["u"])
    positions = [list(p) for p in source["positions"]]
    flow = source["receipt"]["certificates"]["flow"]
    depth = source["receipt"]["certificates"]["bfs_tree"]["depth"]
    kept = [i for i, on in enumerate(active) if on and i not in cut]
    free = list(cut)
    if allow_growth:
        free.extend(i for i, on in enumerate(active) if not on)
    if not free:
        return None
    for i in cut:
        active[i] = 0
    pending = set(range(scene.N)) - {u for u,i in flow["y"] if i not in cut}
    anchors = [(tuple(scene.root), 0)] + [(tuple(positions[i]), depth[str(i)]) for i in kept]
    added = []
    while free and pending:
        ranked = []
        occupied = [p for p,_ in anchors[1:]]
        for target in targets:
            gains = min(scene.Q, len(masks[target] & pending))
            if not gains or any(dist(target,p) < scene.d_safe for p in occupied):
                continue
            possible = []
            for anchor, layer in anchors:
                length = dist(anchor, target)
                hops = max(1, ceil(length/scene.Rc))
                if hops <= len(free) and layer+hops <= scene.H:
                    possible.append((hops, length, layer, anchor))
            # A small set of distinct anchor choices covers alternate straight
            # bridges around obstacles while bounding work for diffuse scenes.
            for hops, length, layer, anchor in sorted(possible)[:2]:
                ranked.append((-gains/hops, -gains, hops, length, layer, anchor, target))
        chosen = None
        for _, _, hops, _, layer, anchor, target in sorted(ranked):
            route = _route(scene, anchor, target, hops, occupied)
            if route is not None:
                chosen = (layer, route)
                break
        if chosen is None:
            break
        layer, route = chosen
        for p in route:
            slot = free.pop(0)
            active[slot] = 1
            positions[slot] = list(p)
            layer += 1
            anchors.append((p, layer))
            added.append(slot)
            if p not in masks:
                reach = snr_eligibility(scene, [p], [0], scene.gamma_min - scene.tau_snr)
                masks[p] = frozenset(j for j,row in enumerate(reach) if row[0])
            pending.difference_update(sorted(pending & masks[p])[:scene.Q])
    lower = scene.N - len(pending)
    if not added or lower <= source["receipt"]["values"]["K"]:
        return None
    velocity = [list(v) for v in source["velocity"]]
    for i in set(cut) | set(added):
        velocity[i] = [0., 0., 0.]
    return {"u": active, "positions": positions, "velocity": velocity,
            "branch": {"source_call_id": source.get("call_id"), "removed_slots": list(cut),
                       "placed_slots": added, "assigned_lower_bound": lower}}


def _redeploy_idle(scene, source, ordered, targets, masks):
    """Keep the current assignment and move one spare aircraft to unserved users."""
    flow = source["receipt"]["certificates"]["flow"]
    served = {user for user, _ in flow["y"]}
    gains = {p: min(scene.Q, len(masks[p] - served)) for p in targets}
    positions = source["positions"]
    best = None
    for slot in ordered:
        if flow["loads"][str(slot)] != 0:
            continue
        kept = [i for i in ordered if i != slot]
        # The selected BFS tree may hide another parent for a downstream aircraft.
        network = communication(scene, positions, kept)
        if network.disconnected or network.over_hop:
            continue
        anchors = [scene.root, *(positions[i] for i in kept if network.depth[i] < scene.H)]
        for point, gain in gains.items():
            if not gain or point == tuple(positions[slot]):
                continue
            if any(distance(point, positions[i]) < scene.d_safe - scene.tau_dist for i in kept):
                continue
            if not any(distance(point, anchor) <= scene.Rc + scene.tau_dist for anchor in anchors):
                continue
            # Each eligible user counted here is absent from the original assignment.
            key = (-gain, distance(positions[slot], point), slot, point)
            if best is None or key < best:
                best = key
    if best is None:
        return None
    negative_gain, _, slot, point = best
    moved = [list(p) for p in positions]
    moved[slot] = list(point)
    velocity = [list(v) for v in source["velocity"]]
    velocity[slot] = [0., 0., 0.]
    return {"u": list(source["u"]), "positions": moved, "velocity": velocity,
            "branch": {"operator": "idle_redeploy", "source_call_id": source.get("call_id"),
                       "removed_slots": [slot], "placed_slots": [slot],
                       "assigned_lower_bound": len(served) - negative_gain}}


def propose_branch(scene, source, *, variant=0, allow_growth=True):
    """Try whole-branch exchange, then a single spare aircraft if no exchange gains.

    allow_growth=False caps the active fleet at the source count. No evidence
    beyond the supplied source and physical scene is read or retained.
    """
    receipt = source["receipt"]
    if receipt["status"] != "feasible_G" or receipt["values"]["K"] >= scene.N:
        return None
    cert = receipt["certificates"]
    ordered = [i for i,on in enumerate(source["u"]) if on]
    cuts = _cut_options(ordered, cert["bfs_tree"], cert["flow"]["loads"])
    masks = _targets(scene, variant)
    targets = tuple(masks)
    modes = [(cut, False) for cut in cuts]
    if allow_growth and len(ordered) < scene.m:
        modes += [((), True)] + [(cut, True) for cut in cuts[:1]]
    best, best_key = None, ()
    for cut, growth in modes:
        proposal = _grow(scene, source, cut, targets, masks, growth)
        if proposal is None:
            continue
        trace = proposal["branch"]
        changed = len(set(trace["removed_slots"]) | set(trace["placed_slots"]))
        key = (trace["assigned_lower_bound"], -changed, -sum(proposal["u"]))
        if key > best_key:
            best, best_key = proposal, key
    if best is not None:
        return best
    return _redeploy_idle(scene, source, ordered, targets, masks)
