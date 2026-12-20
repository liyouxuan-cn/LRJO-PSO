"""One fixed-root-side connection attempt for two disconnected singleton groups."""

from .geometry import distance
from .l2_arrangements import build_problem, create_visit


def select_bridge(scene, positions, plan, communication):
    movable = {g["members"][0] for g in plan["groups"] if len(g["members"]) == 1}
    disconnected = movable.intersection(communication["disconnected"])
    anchors = [(-1, 0, scene.root)]
    anchors.extend((int(slot), depth, positions[int(slot)])
                   for slot, depth in communication["depth"].items() if depth is not None)
    best = None
    for entry in sorted(disconnected):
        neighbors = disconnected.intersection(communication["adjacency"][str(entry)])
        if not neighbors:
            continue
        neighbor = min(neighbors, key=lambda node: (distance(positions[node], positions[entry]), node))
        for anchor, depth, point in anchors:
            if depth + 2 > scene.H:
                continue
            gap = max(0.0, distance(point, positions[entry]) - (scene.Rc + scene.tau_dist))
            key = (gap, depth, anchor, entry, neighbor)
            if best is None or key < best:
                best = key
    if best is None:
        return None
    _, _, anchor, entry, neighbor = best
    return {"anchor": anchor, "entry": entry, "neighbor": neighbor}


def bridge_problem(scene, raw, source, choice, communication, run_seed, random_identity, check_budget):
    """Use ordinary obstacle sides and separation directions, and require the two bridge edges."""
    entry, neighbor = choice["entry"], choice["neighbor"]
    # Ordinary plan groups are numbered from zero. Reserve -1 for this
    # one-off pair's deterministic tie stream, independent of ordinary groups.
    group = {"group_id": -1, "members": sorted((entry, neighbor))}
    arrangement = create_visit(scene, raw, source, raw, group, run_seed=run_seed,
                               episode_identity=random_identity, communication_report=communication,
                               budget_check=check_budget, _share_catalogs=True)
    if arrangement["phase"] != "complete":
        return None
    parents = {entry: choice["anchor"], neighbor: entry}
    for item in arrangement["items"]:
        if item["kind"] == "communication" and item["label"][1] in parents:
            child = item["label"][1]
            selected = next(i for i, option in enumerate(item["candidates"])
                            if option["parent"] == parents[child])
            item["selected"] = selected
            arrangement["parents"][str(child)] = parents[child]
    return build_problem(scene, raw, raw, arrangement)
