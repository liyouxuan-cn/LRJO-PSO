"""The frozen communication, access and integer-flow parts of evaluator 04.

The caller supplies the canonical enabled-slot order.  Association columns must
already be restricted to the backhaul-valid slots, in that same relative order.
No geometry restriction is added to the radio or association calculation here.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
from typing import Any, Sequence

from .geometry import distance as _shared_distance, finite_point


ROOT = -1
Point = tuple[float, float, float]


class NetworkError(RuntimeError):
    """An unfinished/invalid computation, never a physical violation."""


class NumericalFailure(NetworkError):
    """A required finite numerical quantity could not be computed."""


class FlowFailure(NetworkError):
    """An integer-flow or reduced-cost invariant failed."""


def _point(value: Sequence[float]) -> Point:
    return finite_point(value)


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    """Use the shared explicit binary64 norm order, including in diagnostics."""
    try:
        return _shared_distance(a, b)
    except ArithmeticError as exc:
        raise NumericalFailure("Non-finite communication distance") from exc


def _nodes(scene: Any, positions: Sequence[Sequence[float]],
           enabled_order: Sequence[int]) -> tuple[tuple[int, ...], tuple[Point, ...]]:
    slots = tuple(enabled_order)
    if len(positions) != scene.m:
        raise ValueError("Positions must contain every permanent slot")
    if any(type(i) is not int or not 0 <= i < scene.m for i in slots):
        raise ValueError("Invalid enabled slot")
    if len(set(slots)) != len(slots):
        raise ValueError("Enabled slots must be unique")
    return (ROOT, *slots), (_point(scene.root), *(_point(positions[i]) for i in slots))


@dataclass(frozen=True)
class CommunicationReport:
    node_order: tuple[int, ...]
    node_positions: tuple[Point, ...]
    distances: tuple[tuple[float, ...], ...]
    adjacency: dict[int, tuple[int, ...]]
    depth: dict[int, int | None]
    parent: dict[int, int | None]
    children: dict[int, tuple[int, ...]]
    reachable: dict[int, bool]
    disconnected: tuple[int, ...]
    over_hop: tuple[int, ...]
    valid_slots: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        """Ordinary containers; ROOT=-1 remains a distinct dictionary key."""
        return {
            "node_order": list(self.node_order),
            "node_positions": [list(p) for p in self.node_positions],
            "distances": [list(row) for row in self.distances],
            "adjacency": {i: list(v) for i, v in self.adjacency.items()},
            "depth": dict(self.depth), "parent": dict(self.parent),
            "children": {i: list(v) for i, v in self.children.items()},
            "reachable": dict(self.reachable),
            "disconnected": list(self.disconnected),
            "over_hop": list(self.over_hop),
            "valid_slots": list(self.valid_slots),
        }


def communication(scene: Any, positions: Sequence[Sequence[float]],
                  enabled_order: Sequence[int]) -> CommunicationReport:
    """Full BFS, followed by the separately specified canonical parent tree."""
    return _communication_report(scene, positions, enabled_order)


def _communication_report(scene, positions, enabled_order, *, source_lookup=None):
    nodes, points = _nodes(scene, positions, enabled_order)
    threshold = scene.Rc + scene.tau_dist
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("The communication threshold must be positive and finite")
    if type(scene.H) is not int or scene.H < 1:
        raise ValueError("H must be a positive integer")
    n = len(nodes)
    distances = [[0.0] * n for _ in nodes]
    adjacent: dict[int, list[int]] = {i: [] for i in nodes}
    distance_at = source_lookup(points) if source_lookup is not None else None
    for a in range(n):
        for b in range(a + 1, n):
            d = euclidean(points[a], points[b]) if distance_at is None else distance_at(a, b)
            distances[a][b] = distances[b][a] = d
            if d <= threshold:
                adjacent[nodes[a]].append(nodes[b])
                adjacent[nodes[b]].append(nodes[a])
    ranks = {i: rank for rank, i in enumerate(nodes)}
    adjacency = {i: tuple(sorted(adjacent[i], key=ranks.__getitem__)) for i in nodes}
    depth: dict[int, int | None] = {i: None for i in nodes}
    depth[ROOT] = 0
    queue = deque([ROOT])
    while queue:
        u = queue.popleft()
        du = depth[u]
        if du is None:
            raise NetworkError("BFS dequeued an undiscovered vertex")
        for v in adjacency[u]:
            if depth[v] is None:
                depth[v] = du + 1
                queue.append(v)
    parent: dict[int, int | None] = {ROOT: None}
    child_lists: dict[int, list[int]] = {i: [] for i in nodes}
    for i in nodes[1:]:
        di = depth[i]
        if di is None:
            parent[i] = None
            continue
        possible = [j for j in adjacency[i] if depth[j] == di - 1]
        if not possible:
            raise NetworkError("A reachable vertex has no preceding-layer parent")
        p = min(possible, key=ranks.__getitem__)
        parent[i] = None if p == ROOT else p
        child_lists[p].append(i)
    return CommunicationReport(
        node_order=nodes, node_positions=points,
        distances=tuple(tuple(row) for row in distances), adjacency=adjacency,
        depth=depth, parent=parent,
        children={i: tuple(sorted(child_lists[i])) for i in nodes},
        reachable={i: depth[i] is not None for i in nodes},
        disconnected=tuple(sorted(i for i in nodes[1:] if depth[i] is None)),
        over_hop=tuple(sorted(i for i in nodes[1:]
                             if depth[i] is not None and depth[i] > scene.H)),
        valid_slots=tuple(i for i in nodes[1:]
                          if depth[i] is not None and depth[i] <= scene.H),
    )


def snr(scene: Any, p: Sequence[float], user: Sequence[float]) -> float:
    """Nominal dB access SNR; signed altitude is retained for invalid layouts."""
    p, user = _point(p), _point(user)
    if user[2] != 0.0:
        raise ValueError("This model requires ground users at z=0")
    if type(scene.Q) is not int or scene.Q < 1:
        raise ValueError("Q must be a positive integer")
    dx, dy, dz = p[0] - user[0], p[1] - user[1], p[2] - user[2]
    try:
        r = math.sqrt(dx * dx + dy * dy)
        s = math.sqrt(r * r + dz * dz)
        if not math.isfinite(s) or s <= 0.0:
            raise NumericalFailure("The access slant distance is undefined or non-finite")
        theta = math.atan2(dz, r) * 180.0 / math.pi
        exponent = -scene.los_b * (theta - scene.los_a)
        exponential = math.exp(exponent)
        denominator = 1.0 + scene.los_a * exponential
        if not all(math.isfinite(x) for x in (exponent, exponential, denominator)):
            raise NumericalFailure("Non-finite LoS probability calculation")
        p_los = 1.0 / denominator
        loss = (20.0 * math.log10(4.0 * math.pi * scene.frequency * s / scene.light_speed)
                + p_los * scene.eta_los + (1.0 - p_los) * scene.eta_nlos)
        link_power = 10.0 * math.log10(1000.0 * scene.access_power / scene.Q)
        link_noise = (scene.noise_density
                      + 10.0 * math.log10(scene.access_bandwidth / scene.Q)
                      + scene.noise_figure)
        value = link_power - loss - link_noise
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise NumericalFailure("The access formula is numerically undefined") from exc
    if not all(math.isfinite(x) for x in (theta, p_los, loss, link_power, link_noise, value)):
        raise NumericalFailure("Non-finite access calculation")
    return value


def snr_eligibility(scene: Any, positions: Sequence[Sequence[float]],
                    slots: Sequence[int], threshold: float
                    ) -> tuple[tuple[bool, ...], ...]:
    """Vectorized user/slot SNR threshold; scalar fallback near the boundary.

    The boolean result is the exact comparison supplied to the flow graph.
    Values within 1e-6 dB of the threshold are recomputed with ``snr`` so a
    vectorized rounding difference cannot change an eligibility bit.
    """
    import numpy as np
    users = np.asarray(scene.users, dtype=np.float64)
    selected = [positions[i] for i in slots]
    if users.ndim != 2 or users.shape[1] != 3:
        raise ValueError("users must be an Nx3 array")
    if users.shape[0] and np.any(users[:, 2] != 0.0):
        raise ValueError("This model requires ground users at z=0")
    if type(scene.Q) is not int or scene.Q < 1:
        raise ValueError("Q must be a positive integer")
    if not selected:
        return tuple(tuple() for _ in range(users.shape[0]))
    p = np.asarray(selected, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("positions must be 3D")
    dx = p[:, None, 0] - users[None, :, 0]
    dy = p[:, None, 1] - users[None, :, 1]
    dz = p[:, None, 2] - users[None, :, 2]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = np.sqrt(dx * dx + dy * dy)
        s = np.sqrt(r * r + dz * dz)
        theta = np.arctan2(dz, r) * 180.0 / math.pi
        exponent = -scene.los_b * (theta - scene.los_a)
        exponential = np.exp(exponent)
        denominator = 1.0 + scene.los_a * exponential
        p_los = 1.0 / denominator
        loss = (20.0 * np.log10(4.0 * math.pi * scene.frequency * s / scene.light_speed)
                + p_los * scene.eta_los + (1.0 - p_los) * scene.eta_nlos)
        link_power = 10.0 * math.log10(1000.0 * scene.access_power / scene.Q)
        link_noise = (scene.noise_density
                      + 10.0 * math.log10(scene.access_bandwidth / scene.Q)
                      + scene.noise_figure)
        values = link_power - loss - link_noise
    if not np.all(np.isfinite(values)):
        raise NumericalFailure("Non-finite access calculation")
    close = np.abs(values - float(threshold)) <= 1e-6
    for slot_index, user_index in np.argwhere(close):
        values[slot_index, user_index] = snr(
            scene, positions[slots[slot_index]], scene.users[user_index])
    # NumPy performs the same binary64 comparisons at once. Convert the
    # transposed boolean matrix in bulk, preserving user/slot order.
    return tuple(map(tuple, (values >= threshold).T.tolist()))


def snr_matrix(scene: Any, positions: Sequence[Sequence[float]],
               enabled_order: Sequence[int]) -> tuple[tuple[float, ...], ...]:
    """Rows are users; columns are all enabled slots, including disconnected ones."""
    _nodes(scene, positions, enabled_order)
    return tuple(tuple(snr(scene, positions[i], user) for i in enabled_order)
                 for user in scene.users)


@dataclass(slots=True)
class _Arc:
    to: int
    reverse: int
    capacity: int
    cost: int


class _ResidualNetwork:
    def __init__(self, n: int) -> None:
        self.adjacency: list[list[_Arc]] = [[] for _ in range(n)]

    def add(self, u: int, v: int, capacity: int, cost: int) -> int:
        if u == v:
            raise ValueError("Residual self arcs are not used by this model")
        if any(type(x) is not int for x in (capacity, cost)) or capacity < 0:
            raise ValueError("Residual capacities and costs must be exact integers")
        index = len(self.adjacency[u])
        reverse = len(self.adjacency[v])
        self.adjacency[u].append(_Arc(v, reverse, capacity, cost))
        self.adjacency[v].append(_Arc(u, index, 0, -cost))
        return index

    def augment(self, arcs: tuple[tuple[int, int], ...], amount: int) -> None:
        for u, index in arcs:
            edge = self.adjacency[u][index]
            if edge.capacity < amount:
                raise FlowFailure("Augmenting arc has insufficient residual capacity")
        for u, index in arcs:
            edge = self.adjacency[u][index]
            edge.capacity -= amount
            self.adjacency[edge.to][edge.reverse].capacity += amount


def _build_network(eligibility: tuple[tuple[bool, ...], ...],
                   depths: tuple[int, ...], capacity: int
                   ) -> tuple[_ResidualNetwork, dict[tuple[int, int], tuple[int, int]]]:
    n_users, n_uavs = len(eligibility), len(depths)
    network = _ResidualNetwork(2 + n_users + n_uavs)
    for j in range(n_users):
        network.add(0, 2 + j, 1, 0)
    for i in range(n_uavs):
        network.add(2 + n_users + i, 1, capacity, 0)
    links: dict[tuple[int, int], tuple[int, int]] = {}
    for j, row in enumerate(eligibility):
        for i, qualified in enumerate(row):
            if qualified:
                u = 2 + j
                links[j, i] = u, network.add(u, 2 + n_users + i, 1, 1 + depths[i])
    return network, links


def maximum_cardinality_flow(eligibility: tuple[tuple[bool, ...], ...],
                             depths: tuple[int, ...], capacity: int) -> int:
    """Equivalent maximum-cardinality value via SciPy's integer max-flow.

    The registered Dinic implementation remains the reference; this helper is
    used only after equivalence checks.
    """
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import maximum_flow
    n_users, n_uavs = len(eligibility), len(depths)
    if n_users == 0:
        return 0
    nodes = 2 + n_users + n_uavs
    rows, cols, data = [], [], []
    for j in range(n_users):
        rows.append(0); cols.append(2 + j); data.append(1)
    for i in range(n_uavs):
        rows.append(2 + n_users + i); cols.append(1); data.append(int(capacity))
    for j, row in enumerate(eligibility):
        for i, qualified in enumerate(row):
            if qualified:
                rows.append(2 + j); cols.append(2 + n_users + i); data.append(1)
    graph = sparse.csr_matrix((np.asarray(data, dtype=np.int32),
                               (np.asarray(rows, dtype=np.int32),
                                np.asarray(cols, dtype=np.int32))),
                              shape=(nodes, nodes))
    value = maximum_flow(graph, 0, 1).flow_value
    return int(value)


def _dinic(network: _ResidualNetwork, maximum: int) -> int:
    adjacency = network.adjacency
    flow = 0
    while True:
        level = [-1] * len(adjacency)
        level[0] = 0
        queue = deque([0])
        while queue:
            u = queue.popleft()
            for edge in adjacency[u]:
                if edge.capacity > 0 and level[edge.to] < 0:
                    level[edge.to] = level[u] + 1
                    queue.append(edge.to)
        if level[1] < 0:
            return flow
        current = [0] * len(adjacency)
        while True:
            # Iterative DFS keeps the specified current-arc order without a
            # dependency on Python's recursion limit for larger input variants.
            vertices = [0]
            path: list[tuple[int, int]] = []
            bottlenecks = [maximum - flow]
            amount = 0
            while vertices:
                u = vertices[-1]
                if u == 1:
                    amount = bottlenecks[-1]
                    network.augment(tuple(path), amount)
                    break
                while current[u] < len(adjacency[u]):
                    edge = adjacency[u][current[u]]
                    if edge.capacity > 0 and level[edge.to] == level[u] + 1:
                        break
                    current[u] += 1
                if current[u] == len(adjacency[u]):
                    vertices.pop()
                    bottlenecks.pop()
                    if path:
                        parent, _ = path.pop()
                        current[parent] += 1
                    continue
                edge = adjacency[u][current[u]]
                path.append((u, current[u]))
                vertices.append(edge.to)
                bottlenecks.append(min(bottlenecks[-1], edge.capacity))
            if amount == 0:
                break
            flow += amount
            if flow > maximum:
                raise FlowFailure("Maximum flow exceeded the source-capacity bound")


def _assert_reduced_costs(network: _ResidualNetwork, potential: list[int]) -> set[int]:
    """Only positive arcs with a source-reachable tail are constrained."""
    reachable = {0}
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for edge in network.adjacency[u]:
            if edge.capacity <= 0:
                continue
            if edge.cost + potential[u] - potential[edge.to] < 0:
                raise FlowFailure("A source-reachable residual arc has negative reduced cost")
            if edge.to not in reachable:
                reachable.add(edge.to)
                queue.append(edge.to)
    return reachable


def _shortest_paths(network: _ResidualNetwork, potential: list[int]):
    """Complete simple-path labels; equal-distance lex improvements propagate."""
    reachable = _assert_reduced_costs(network, potential)
    n = len(network.adjacency)
    distances: list[int | None] = [None] * n
    paths: list[tuple[int, ...] | None] = [None] * n
    arc_paths: list[tuple[tuple[int, int], ...] | None] = [None] * n
    distances[0], paths[0], arc_paths[0] = 0, (0,), ()
    heap = [(0, (0,), 0, ())]
    while heap:
        d, path, u, arcs = heapq.heappop(heap)
        if distances[u] != d or paths[u] != path:
            continue
        for index, edge in enumerate(network.adjacency[u]):
            v = edge.to
            if edge.capacity <= 0 or v in path:
                continue
            candidate = d + edge.cost + potential[u] - potential[v]
            sequence = (*path, v)
            old_distance, old_sequence = distances[v], paths[v]
            if (old_distance is None or candidate < old_distance
                    or (candidate == old_distance
                        and old_sequence is not None and sequence < old_sequence)):
                immutable_arcs = (*arcs, (u, index))
                distances[v], paths[v], arc_paths[v] = candidate, sequence, immutable_arcs
                heapq.heappush(heap, (candidate, sequence, v, immutable_arcs))
    if any(distances[v] is None for v in reachable):
        raise FlowFailure("A reachable residual node has no complete shortest-path label")
    return distances, paths, arc_paths


@dataclass(frozen=True)
class AssociationResult:
    K: int
    J: int
    mean_hops: float | None
    assignment: tuple[int | None, ...]
    y: tuple[tuple[int, int], ...]
    loads: dict[int, int]
    served_users: dict[int, tuple[int, ...]]
    valid_slots: tuple[int, ...]
    augmentation_paths: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "K": self.K, "J": self.J, "mean_hops": self.mean_hops,
            "assignment": list(self.assignment), "y": [list(pair) for pair in self.y],
            "loads": dict(self.loads),
            "served_users": {i: list(users) for i, users in self.served_users.items()},
            "valid_slots": list(self.valid_slots),
            "augmentation_paths": [list(path) for path in self.augmentation_paths],
        }


def associate(eligibility: Sequence[Sequence[bool]], depths: Sequence[int], Q: int,
              *, slots: Sequence[int] | None = None) -> AssociationResult:
    """Maximize K with Dinic, then minimize J on a fresh residual network.

    All columns must be backhaul-valid (positive depth <= the caller's H).
    ``slots`` maps those canonical columns back to permanent UAV slot IDs.
    ``augmentation_paths`` is an engineering trace, not a new formal field.
    """
    matrix = tuple(tuple(row) for row in eligibility)
    depths = tuple(depths)
    slot_ids = tuple(range(len(depths))) if slots is None else tuple(slots)
    if type(Q) is not int or Q < 1:
        raise ValueError("Q must be a positive integer")
    if any(type(d) is not int or d < 1 for d in depths):
        raise ValueError("Only positive integer backhaul-valid depths are accepted")
    if (len(slot_ids) != len(depths) or len(set(slot_ids)) != len(slot_ids)
            or any(type(i) is not int or i < 0 for i in slot_ids)):
        raise ValueError("Invalid permanent-slot mapping")
    if any(len(row) != len(depths) for row in matrix):
        raise ValueError("Qualification matrix columns do not match valid slots")
    if any(type(value) is not bool for row in matrix for value in row):
        raise ValueError("Qualification matrix entries must be bool")
    maximum_network, _ = _build_network(matrix, depths, Q)
    K = _dinic(maximum_network, len(matrix))
    network, links = _build_network(matrix, depths, Q)
    potential = [0] * len(network.adjacency)
    augmentations: list[tuple[int, ...]] = []
    for _ in range(K):
        distances, paths, arc_paths = _shortest_paths(network, potential)
        path, arcs = paths[1], arc_paths[1]
        if path is None or arcs is None:
            raise FlowFailure("Fixed-K flow lost a path promised by maximum flow")
        if path[0] != 0 or path[-1] != 1 or len(arcs) + 1 != len(path):
            raise FlowFailure("Invalid immutable augmenting path")
        if len(set(path)) != len(path):
            raise FlowFailure("An augmenting path repeats a vertex")
        for offset, (u, index) in enumerate(arcs):
            if u != path[offset] or network.adjacency[u][index].to != path[offset + 1]:
                raise FlowFailure("Stored vertices and arc sequence disagree")
        network.augment(arcs, 1)
        for v, distance in enumerate(distances):
            if distance is not None:
                potential[v] += distance
        augmentations.append(path)
    _assert_reduced_costs(network, potential)
    assignment: list[int | None] = [None] * len(matrix)
    served: dict[int, list[int]] = {}
    J = 0
    for (j, i), (u, index) in links.items():
        flow = 1 - network.adjacency[u][index].capacity
        if flow not in (0, 1):
            raise FlowFailure("A user-UAV flow is not binary")
        if flow:
            if assignment[j] is not None:
                raise FlowFailure("A user was assigned twice")
            slot = slot_ids[i]
            assignment[j] = slot
            served.setdefault(slot, []).append(j)
            J += 1 + depths[i]
    y = tuple((j, slot) for j, slot in enumerate(assignment) if slot is not None)
    loads = {slot: len(users) for slot, users in served.items()}
    if len(y) != K or any(load > Q for load in loads.values()):
        raise FlowFailure("Final association violates fixed K or UAV capacity")
    try:
        mean_hops = J / K if K else None
    except OverflowError as exc:
        raise NumericalFailure("Mean hop count cannot be represented") from exc
    if mean_hops is not None and not math.isfinite(mean_hops):
        raise NumericalFailure("Non-finite mean hop count")
    return AssociationResult(
        K=K, J=J, mean_hops=mean_hops, assignment=tuple(assignment), y=y,
        loads=loads, served_users={i: tuple(users) for i, users in served.items()},
        valid_slots=slot_ids, augmentation_paths=tuple(augmentations),
    )


@dataclass(frozen=True)
class BottleneckReport:
    labels: dict[int, float]
    values: dict[int, float]
    relaxations: int

    def to_dict(self) -> dict[str, Any]:
        return {"labels": dict(self.labels), "values": dict(self.values),
                "relaxations": self.relaxations}


def bottleneck_feedback(scene: Any, positions: Sequence[Sequence[float]],
                        enabled_order: Sequence[int], *,
                        communication_report: CommunicationReport | None = None
                        ) -> BottleneckReport:
    """At-most-H minimax distances using two independent DP layers."""
    nodes, points = _nodes(scene, positions, enabled_order)
    if type(scene.H) is not int or scene.H < 1:
        raise ValueError("H must be a positive integer")
    threshold = scene.Rc + scene.tau_dist
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("The communication threshold must be positive and finite")
    report = communication_report or communication(scene, positions, enabled_order)
    point_bits = lambda ps: tuple(tuple(x.hex() for x in p) for p in ps)
    if report.node_order != nodes or point_bits(report.node_positions) != point_bits(points):
        raise ValueError("Cannot reuse distances from a different deployment")
    index = {node: i for i, node in enumerate(nodes)}
    ordered = (ROOT, *sorted(nodes[1:]))
    previous = {node: (0.0 if node == ROOT else math.inf) for node in ordered}
    relaxations = 0
    for _ in range(scene.H):
        current: dict[int, float] = {}
        for i in ordered:
            best = previous[i]
            for k in ordered:
                if k != i:
                    relaxations += 1
                    candidate = max(previous[k], report.distances[index[k]][index[i]])
                    best = min(best, candidate)
            current[i] = best
        previous = current
    labels, values = {}, {}
    for i in ordered[1:]:
        label = previous[i]
        value = max(0.0, label - threshold) / threshold
        if not math.isfinite(label) or not math.isfinite(value):
            raise NumericalFailure("Non-finite H-hop bottleneck feedback")
        labels[i], values[i] = label, value
    return BottleneckReport(labels=labels, values=values, relaxations=relaxations)
