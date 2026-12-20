"""One bounded joint candidate for connected layouts with invalid hover points."""
from __future__ import annotations

from itertools import product

from .geometry import distance, hover_legal, point_box_distance
from .l2_arrangements import face_candidates
from .network import ROOT, communication, maximum_cardinality_flow, snr_eligibility


SITE_LIMIT = 8
BEAM_WIDTH = 8


def _nearby_sites(scene, origin):
    clamped = tuple(min(hi, max(lo, x)) for x, lo, hi in
                    zip(origin, scene.hover_lower, scene.hover_upper))
    yield clamped
    for box in scene.obstacles:
        if point_box_distance(clamped, box) > scene.tau_geom:
            continue
        for face in face_candidates(scene, clamped, box):
            axis = face["axis"]
            tangents = [j for j in range(3) if j != axis]
            offsets = (-scene.delta, 0.0, scene.delta)
            for x, y in product(offsets, repeat=2):
                p = list(clamped)
                p[axis] = face["threshold"]
                p[tangents[0]] += x
                p[tangents[1]] += y
                yield tuple(p)


def propose_joint_hover(scene, raw, source, history, *, check_budget, path_ok,
                        eligibility_query=snr_eligibility, communication_query=communication,
                        flow_query=maximum_cardinality_flow, root_parent=ROOT):
    """Pre-screen a small set of placements and return one geometry-only proposal."""
    receipt = raw["receipt"]
    order = receipt["certificates"]["flow"]["enabled_order"]
    tree = receipt["certificates"]["bfs_tree"]
    loads = receipt["certificates"]["flow"]["loads"]
    assigned = receipt["certificates"]["flow"]["served_users"]
    required = {row["subject_id"] for row in receipt["zeta"] if row["class"] == "hover_out_of_S"}
    fixed = [i for i in order if i not in required]
    positions = [tuple(p) for p in raw["positions"]]
    radius = scene.Rc + scene.tau_dist
    spacing = scene.d_safe - scene.tau_dist
    threshold = scene.gamma_min - scene.tau_snr
    col_index = {slot: i for i, slot in enumerate(order)}
    raw_columns = list(zip(*(tuple(v >= threshold for v in user["SNR_list"])
                             for user in receipt["user_diag"])))
    fixed_covered = [any(row[col_index[i]] for i in fixed) for row in zip(*raw_columns)]

    known = {i: set() for i in required}
    for record in (source, *history):
        check_budget()
        prior = record["receipt"]
        if (record["call_id"] >= raw["call_id"] or record["run_id"] != raw["run_id"]
                or prior["status"] != "feasible_G"
                or prior["envelope"]["config_hash"] != receipt["envelope"]["config_hash"]):
            continue
        for i in required:
            if record["u"][i]:
                p = tuple(record["positions"][i])
                if record is source or distance(p, positions[i]) <= scene.delta * 3:
                    known[i].add(p)

    slots = sorted(required, key=lambda i: (-len(tree["children"][str(i)]), -loads[str(i)], i))
    menus = {}
    for i in slots:
        check_budget()
        sites = sorted(known[i].union(_nearby_sites(scene, positions[i])))
        sites = [p for p in sites if hover_legal(scene, p)
                 and all(distance(p, positions[j]) >= spacing for j in fixed)]
        if not sites:
            return None
        eligibility = eligibility_query(scene, sites, range(len(sites)), threshold)
        ranked = []
        upstream = tree["parent"][str(i)]
        upstream_point = scene.root if upstream == root_parent else positions[upstream]
        for p, column in zip(sites, zip(*eligibility)):
            kept_users = sum(column[j] for j in assigned[str(i)])
            additional = sum(a and not b for a, b in zip(column, fixed_covered))
            downstream_lost = sum(distance(p, positions[j]) > radius
                                  for j in tree["children"][str(i)] if j in fixed)
            upstream_lost = int(upstream not in required and distance(p, upstream_point) > radius)
            ranked.append(((downstream_lost, upstream_lost, -kept_users,
                            -min(scene.Q, additional), distance(p, positions[i]), p), column))
        menus[i] = []
        for rank, column in sorted(ranked):
            check_budget()
            p = rank[-1]
            if path_ok(p):
                menus[i].append((p, column, rank[:3], rank[-2]))
                if len(menus[i]) == SITE_LIMIT:
                    break
        if not menus[i]:
            return None

    depths = (0,) * len(order)
    beam = [((0, 0, 0, 0, 0.0, ()), raw_columns)]
    for offset, i in enumerate(slots):
        trials = []
        complete = offset + 1 == len(slots)
        for (_, old_down, old_up, old_kept, old_dist, moves), old_columns in beam:
            for p, column, (down, up, kept), move_dist in menus[i]:
                check_budget()
                if any(distance(p, q) < spacing for _, q in moves):
                    continue
                changes = (*moves, (i, p))
                if complete:
                    layout = positions.copy()
                    for j, point in changes:
                        layout[j] = point
                    if len(communication_query(scene, layout, order).valid_slots) != len(order):
                        continue
                columns = old_columns.copy()
                columns[col_index[i]] = column
                eligible = tuple(row for row in zip(*columns) if any(row))
                capacity = flow_query(eligible, depths, scene.Q) if eligible else 0
                score = (-capacity, old_down + down, old_up + up, old_kept + kept,
                         old_dist + move_dist, changes)
                trials.append((score, columns))
        if not trials:
            return None
        beam = sorted(trials, key=lambda item: item[0])[:BEAM_WIDTH]

    for i, point in beam[0][0][-1]:
        positions[i] = point
    return {"u": list(raw["u"]), "positions": [list(p) for p in positions],
            "moved_slots": sorted(required)}
