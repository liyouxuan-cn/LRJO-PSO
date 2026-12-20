"""Necessary communication and physical conditions for a one/two-aircraft repair."""
from itertools import combinations
from math import dist


def _neighbor_mask(nodes, radii_rows):
    neighbors = 0
    while nodes:
        bit = nodes & -nodes
        neighbors |= radii_rows[bit.bit_length() - 1]
        nodes ^= bit
    return neighbors


def _optimistic_reach(root_bit, fixed, reach_rows, max_hops, free_relays):
    # Compress a chain through one or two freely relocated aircraft into a
    # 2R or 3R edge. Charge its full hop count and the number of relays used.
    # Different destinations may use incompatible relay positions: this is
    # intentionally an upper bound on what a single common placement can do.
    previous = [[root_bit] * (free_relays + 1)]
    max_steps = min(max_hops, fixed.bit_count() - 1 + free_relays)
    for hops in range(1, max_steps + 1):
        current = []
        for available in range(free_relays + 1):
            reached = previous[-1][available]
            for inserted in range(min(available, hops - 1) + 1):
                before = previous[hops - inserted - 1][available - inserted]
                reached |= _neighbor_mask(before, reach_rows[inserted])
            current.append(reached & fixed)
        previous.append(current)
        if current[-1] == fixed:
            break
    return previous[-1][-1]


def two_move_impossible(points, root, movable, mandatory, edges, radius, *, max_hops):
    """Prove that no choice of at most two movable slots can fix this raw layout.

    `points` contains all enabled slots and the fixed root; distances use the
    caller's radio radius including its certification tolerance. False simply
    means the cheap test did not rule out the short repair.
    """
    movable = set(movable) - {root}
    must_move = set(mandatory)
    count = min(2, len(movable))
    if len(must_move) > count or not must_move.issubset(movable):
        return True

    root_bit = 1 << root
    nodes = sum(1 << slot for slot in points)
    # Slight outward slack protects proofs at a floating-point triangle bound.
    thresholds = [(n + 1) * radius + 1e-12 * max(1., (n + 1) * radius)
                  for n in range(count + 1)]
    rows = [[0] * (max(points) + 1) for _ in thresholds]
    for left, right in combinations(points, 2):
        distance = dist(points[left], points[right])
        for threshold, neighbors in zip(thresholds, rows):
            if distance <= threshold:
                neighbors[left] |= 1 << right
                neighbors[right] |= 1 << left

    # First allow even the old locations of the movable relays to remain as
    # spare anchors. A slot still unreachable must itself be relocated.
    reachable = _optimistic_reach(root_bit, nodes, rows, max_hops, count)
    must_move.update(slot for slot in points if not reachable & (1 << slot))
    if len(must_move) > count or not must_move.issubset(movable):
        return True
    must_mask = sum(1 << slot for slot in must_move)
    separation = [(1 << left) | (1 << right) for left, right in edges]
    # Choosing an additional slot is harmless for a lower bound: it could
    # stay at its original position in a real repair that moves fewer slots.
    for extra in combinations(sorted(movable - must_move), count - len(must_move)):
        moved = must_mask | sum(1 << slot for slot in extra)
        if any(not pair & moved for pair in separation):
            continue
        fixed = nodes & ~moved
        if _optimistic_reach(root_bit, fixed, rows, max_hops, count) == fixed:
            return False
    return True
