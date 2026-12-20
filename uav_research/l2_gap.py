"""Small physical bridge proposals. Only the caller's L3 can certify a result."""
from __future__ import annotations

from functools import lru_cache
from heapq import nsmallest
from itertools import combinations, product
import math

from .geometry import hover_legal
from .l2_arrangements import build_group_plan
from .l2_gap_bound import two_move_impossible


def _distance(p, q):
    # Inputs have already passed scene/candidate validation. Keep the same
    # arithmetic order as geometry.distance at radio and separation boundaries.
    x, y, z = p[0] - q[0], p[1] - q[1], p[2] - q[2]
    return math.sqrt((x*x + y*y) + z*z)


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _reach(rows, start, steps):
    visited = frontier = 1 << start
    for _ in range(steps):
        neighbors = 0
        for node in _bits(frontier):
            neighbors |= rows[node]
        frontier = neighbors & ~visited
        if not frontier:
            break
        visited |= frontier
    return visited


def propose_gap(scene, raw, source, *, known_points=(), slot_costs=None,
                check_budget=None, path_ok=None, source_only=False,
                score_moves=None, repair_connected=False, known_slot_points=None,
                short_bound=None, deliver_all=False, stats=None):
    """Suggest one full, same-mask layout using at most two movable aircraft.

    known_points are path-certified positions from before this raw proposal.
    known_slot_points optionally identifies which of those sites belonged to
    each slot, for a final branch-preserving repair when ordinary pairing fails.
    slot_costs, if supplied, are nonnegative costs of disturbing a raw slot.
    All points that are new to both records may be screened with path_ok.
    deliver_all returns the physical shortlist, in single then double order.
    """
    if deliver_all and score_moves is not None:
        raise ValueError("deliver_all and score_moves are mutually exclusive")
    if stats is not None:
        for metric in ("assess_calls", "path_ok_calls", "single_finalists",
                       "double_finalists", "path_cache_hits"):
            stats[metric] = 0
        stats["short_bound_reason"] = None
    check = check_budget if check_budget is not None else lambda: None
    check()
    plan = build_group_plan(scene, raw, source)
    groups = plan["groups"]
    flags = {i: group["raw_single_flags"][str(i)] for group in groups for i in group["members"]}
    if not flags or (not repair_connected and not any("network" in names for names in flags.values())):
        return [] if deliver_all else None
    mandatory = {i for i, names in flags.items() if "hover" in names or "path" in names}
    edges = [tuple(pair) for group in groups for pair in group["raw_conflict_edges"]]
    if len(mandatory) > 2:
        if short_bound is not None:
            short_bound["reason"] = "mandatory_moves"
        if stats is not None:
            stats["short_bound_reason"] = "mandatory_moves"
        return [] if deliver_all else None
    slots = plan["enabled_slots"]
    root = scene.m
    points = {i: tuple(raw["positions"][i]) for i in slots}
    points[root] = tuple(scene.root)
    radius, spacing = scene.Rc + scene.tau_dist, scene.d_safe - scene.tau_dist
    full = sum(1 << i for i in points)

    @lru_cache(maxsize=None)
    def contacts(p):
        radio = collisions = 0
        for i, q in points.items():
            gap = _distance(p, q)
            if gap <= radius:
                radio |= 1 << i
            if i != root and gap < spacing:
                collisions |= 1 << i
        return radio, collisions

    rows = [0] * (root + 1)
    for i, p in points.items():
        rows[i] = contacts(p)[0] & ~(1 << i)
    reached = _reach(rows, root, scene.H)
    if reached == full and not repair_connected:
        return [] if deliver_all else None
    if short_bound is not None and reached != full and two_move_impossible(
            points, root, flags, mandatory, edges, radius, max_hops=scene.H):
        short_bound["reason"] = "two_move_bound"
        # Only in this case does the proof also cover the ordinary repair scope.
        short_bound["all_moves_excluded"] = len(flags) <= 2
        if stats is not None:
            stats["short_bound_reason"] = "two_move_bound"
        return [] if deliver_all else None
    shallow = _reach(rows, root, scene.H - 1)
    remaining = full & ~reached
    islands = []
    while remaining:
        start = next(_bits(remaining))
        # Components of the failing side only, including over-hop tails.
        component = _reach([row & remaining for row in rows], start, len(slots))
        islands.append(component)
        remaining &= ~component

    historical = () if source_only else tuple(sorted({tuple(p) for p in known_points}))
    suggestions = {}
    def suggest(p, kind):
        suggestions.setdefault(tuple(p), kind)

    for island in (() if source_only else islands):
        check()
        # Two nearest distinct endpoint pairs suffice to try distinct routes
        # without considering every historical point as an independent relay.
        gaps = ((_distance(points[a], points[b]), a, b)
                for a in _bits(shallow) for b in _bits(island))
        for length, a, b in nsmallest(2, gaps):
            if length == 0:
                continue
            pa, pb = points[a], points[b]
            midpoint = tuple((x + y) * .5 for x, y in zip(pa, pb))
            if length <= 2 * radius:
                suggest(midpoint, "midpoint")
            # Moving the island endpoint itself can also close a lone gap.
            t = min(.999 * radius / length, 1.)
            suggest(tuple(x + t*(y-x) for x, y in zip(pa, pb)), "boundary")
            if 2 * radius < length <= 3 * radius:
                for t in (1/3, 2/3):
                    suggest(tuple(x + t*(y-x) for x, y in zip(pa, pb)), "third")
            if historical:
                useful = (p for p in historical if _distance(p, pa) <= radius
                          and _distance(p, pb) <= radius)
                for p in nsmallest(2, useful, key=lambda p: (_distance(p, midpoint), p)):
                    suggestions[p] = "known"

    global_points = [(p, kind) for p, kind in suggestions.items() if hover_legal(scene, p)]
    costs = slot_costs or {}
    def cost(i):
        return costs.get(i, costs.get(str(i), 0.))

    def assess(moves):
        if stats is not None:
            stats["assess_calls"] += 1
        moving = sum(1 << i for i, p, kind in moves)
        new_rows = [row & ~moving for row in rows]
        conflicts = 0
        for i, p, _ in moves:
            links, close = contacts(p)
            links &= ~moving
            conflicts += (close & ~moving).bit_count()
            new_rows[i] = links
            for j in _bits(links):
                new_rows[j] |= 1 << i
        if len(moves) == 2:
            (i, p, _), (j, q, _) = moves
            gap = _distance(p, q)
            if gap <= radius:
                new_rows[i] |= 1 << j
                new_rows[j] |= 1 << i
            conflicts += int(gap < spacing)
        conflicts += sum((moving & (1 << i)) == 0 for i in mandatory)
        conflicts += sum((moving & ((1 << i) | (1 << j))) == 0 for i, j in edges)
        reach = _reach(new_rows, root, scene.H)
        displacement = sum(_distance(points[i], p) for i, p, _ in moves)
        return conflicts, reach, displacement

    @lru_cache(maxsize=None)
    def path_passes(p):
        check()
        if stats is not None and path_ok is not None:
            stats["path_ok_calls"] += 1
        return path_ok is None or bool(path_ok(p))

    def legal_path(p, kind):
        if kind in ("source", "known", "own_history"):
            return True
        if stats is None:
            return path_passes(p)
        hits = path_passes.cache_info().hits
        verdict = path_passes(p)
        stats["path_cache_hits"] += path_passes.cache_info().hits - hits
        return verdict

    def shortlist(finalists, limit):
        result = []
        for physical_key, moves in sorted(finalists):
            if all(legal_path(p, kind) for _, p, kind in moves):
                result.append((physical_key, moves))
                if len(result) == limit:
                    break
        return result

    def layout(moves):
        positions = [list(p) for p in raw["positions"]]
        for i, p, kind in moves:
            positions[i] = list(p)
        return {"u": list(raw["u"]), "positions": positions,
                "moved_slots": [i for i, _, _ in moves],
                "point_kinds": [kind for _, _, kind in moves]}

    singles, retained = [], {}
    for i in sorted(flags):
        check()
        sites = dict(global_points)
        if not source_only:
            # Picking up the current edge aircraft can break its *other* link.
            # Build relay positions between a rooted anchor and an aircraft that
            # will stay on the far side, rather than bridging back to itself.
            far_neighbors = rows[i] & (full & ~reached)
            gaps = ((_distance(points[a], points[b]), a, b)
                    for a in _bits(shallow & ~(1 << i)) for b in _bits(far_neighbors))
            for length, a, b in nsmallest(2, gaps):
                if not 0 < length <= 2 * radius:
                    continue
                pa, pb = points[a], points[b]
                low, high = max(0., 1. - radius / length), min(1., radius / length)
                # Pick the feasible position on this line closest to raw, with
                # tiny inward slack to avoid roundoff on the radio boundary.
                projection = sum((points[i][k] - pa[k]) * (pb[k] - pa[k])
                                 for k in range(3)) / (length*length)
                t = max(low, min(high, projection))
                t = (1. - 1e-9)*t + .5e-9*(low + high)
                point = tuple(x + t*(y-x) for x, y in zip(pa, pb))
                if hover_legal(scene, point):
                    sites.setdefault(point, "two_sided")
        if source["u"][i]:
            sites[tuple(source["positions"][i])] = "source"
        partial = []
        for p, kind in sites.items():
            if points[i] == p:
                continue
            moves = ((i, p, kind),)
            conflicts, reach, dist = assess(moves)
            if not conflicts and reach == full:
                singles.append(((cost(i), dist, i, p), moves))
            partial.append(((conflicts, -reach.bit_count(), dist, p), reach, moves[0]))
        # Keep a source rollback and a few distinct partial reconnections,
        # including different relay positions when their reached sets coincide.
        ranked = sorted(partial)
        distinct = {}
        for _, reach, move in ranked:
            distinct.setdefault(reach, move)
        choices = ([move for _, _, move in ranked if move[2] == "source"]
                   + list(distinct.values())[:2] + [move for _, _, move in ranked[:2]])
        retained[i] = list(dict.fromkeys(choices))
    # With coverage ranking, compare a fixed, small set of valid single and
    # paired repairs. The ordinary policy still stops at the first valid single.
    limit = 4 if deliver_all or score_moves is not None else 1
    feasible = shortlist(singles, limit)
    single_count = len(feasible)
    if stats is not None:
        stats["single_finalists"] = single_count
    if feasible and score_moves is None and not deliver_all:
        return layout(feasible[0][1])

    pairs = []
    for i, j in combinations(sorted(retained), 2):
        if not mandatory.issubset((i, j)) or any(i not in edge and j not in edge for edge in edges):
            continue
        check()
        for moves in product(retained[i], retained[j]):
            conflicts, reach, dist = assess(moves)
            if not conflicts and reach == full:
                pairs.append(((cost(i) + cost(j), dist, i, j, moves), moves))
    feasible.extend(shortlist(pairs, limit))
    if not feasible and mandatory and known_slot_points and islands and not source_only:
        # A mandatory aircraft can be holding a healthy branch while another
        # aircraft needs to bridge the gap. Neither move need help on its own.
        # Try certified sites of the first slot against the actual relay sites
        # before pruning either move on its individual reconnect count.
        joint = []
        for anchor in sorted(mandatory):
            neighbors = rows[anchor] & reached
            if not (reached & (1 << anchor)) or not neighbors:
                continue
            historical_sites = sorted(known_slot_points.get(anchor, ()))
            for relay in sorted(flags):
                if relay == anchor or not ("network" in flags[relay] and mandatory <= {anchor, relay}):
                    continue
                if any(anchor not in edge and relay not in edge for edge in edges):
                    continue
                keep = neighbors & ~(1 << relay)
                if not keep:
                    continue
                for point in historical_sites:
                    check()
                    if point == points[anchor] or contacts(point)[0] & keep != keep:
                        continue
                    for relay_point, kind in global_points:
                        if relay_point == points[relay]:
                            continue
                        moves = tuple(sorted(((anchor, point, "own_history"), (relay, relay_point, kind))))
                        conflicts, reach, dist = assess(moves)
                        if not conflicts and reach == full:
                            joint.append(((cost(anchor) + cost(relay), dist, moves), moves))
        feasible.extend(shortlist(joint, limit))
    if stats is not None:
        stats["double_finalists"] = len(feasible) - single_count
    if deliver_all:
        return [layout(moves) for _, moves in feasible]
    if not feasible:
        return None
    if score_moves is None:
        return layout(feasible[0][1])
    # score_moves returns a minimization key. Preserve the existing physical
    # ordering on ties, preferring one changed slot to two.
    _, moves = min(feasible, key=lambda item: (score_moves(item[1]), len(item[1]), item[0]))
    return layout(moves)
