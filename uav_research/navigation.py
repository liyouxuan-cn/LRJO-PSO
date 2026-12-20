"""Full frozen navigation graph, endpoint certificates and static backup menu.

This is the CPU first implementation of specification 04.  Graph storage uses
numeric arrays/CSR, not Python objects per vertex or per edge.  It builds every
legal 26-neighbour edge and every clear source edge, without a source radius.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from copy import deepcopy
import heapq
import math
import operator
import sys
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix

from .geometry import (distance, finite_point, hover_legal, segment_cost,
                       segment_cost_trusted, segment_legal,
                       segment_legal_trusted)
from .model import canonical_json


BudgetCheck = Callable[[], None] | None


def _check(callback: BudgetCheck) -> None:
    if callback is not None:
        callback()


class _BoxIndex:
    """Uniform x/y cell index over tolerance-expanded obstacle AABBs.

    It only prefilters obstacles for exact predicates. A returned subset always
    contains every box whose expanded AABB can intersect the queried point or
    segment AABB, so ``hover_legal``/``segment_legal`` keep their exact
    semantics; boxes far from the query are skipped without distance work.
    """

    def __init__(self, scene, cell: float = 1000.0):
        self.scene = scene
        self.cell = float(cell)
        self.tolerance = scene.tau_geom
        self.xmin, _, self.ymin, _ = scene.bounds
        self.boxes = scene.obstacles
        self.cells: dict[tuple[int, int], list[int]] = {}
        for index, box in enumerate(self.boxes):
            low_x = box.lower[0] - self.tolerance
            high_x = box.upper[0] + self.tolerance
            low_y = box.lower[1] - self.tolerance
            high_y = box.upper[1] + self.tolerance
            ix0 = math.floor((low_x - self.xmin) / self.cell)
            ix1 = math.floor((high_x - self.xmin) / self.cell)
            iy0 = math.floor((low_y - self.ymin) / self.cell)
            iy1 = math.floor((high_y - self.ymin) / self.cell)
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    self.cells.setdefault((ix, iy), []).append(index)

    def _range(self, low_x, high_x, low_y, high_y):
        return (
            math.floor((low_x - self.xmin) / self.cell),
            math.floor((high_x - self.xmin) / self.cell),
            math.floor((low_y - self.ymin) / self.cell),
            math.floor((high_y - self.ymin) / self.cell),
        )

    def point_boxes(self, point):
        ix = math.floor((point[0] - self.xmin) / self.cell)
        iy = math.floor((point[1] - self.ymin) / self.cell)
        found: set[int] = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                found.update(self.cells.get((ix + dx, iy + dy), ()))
        return tuple(self.boxes[i] for i in sorted(found))

    def segment_boxes(self, a, b):
        low_x = min(a[0], b[0]) - self.tolerance
        high_x = max(a[0], b[0]) + self.tolerance
        low_y = min(a[1], b[1]) - self.tolerance
        high_y = max(a[1], b[1]) + self.tolerance
        ix0, ix1, iy0, iy1 = self._range(low_x, high_x, low_y, high_y)
        found: set[int] = set()
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                found.update(self.cells.get((ix, iy), ()))
        return tuple(self.boxes[i] for i in sorted(found))


def make_axis(lower: float, upper: float, delta: float) -> np.ndarray:
    """Construct the actual axis including its exact upper-bound value (§5.2)."""
    lower, upper, delta = float(lower), float(upper), float(delta)
    if not all(math.isfinite(v) for v in (lower, upper, delta)) or delta <= 0.0 or upper < lower:
        raise ValueError("invalid navigation axis")
    span = upper - lower
    ratio = span / delta
    if not math.isfinite(span) or not math.isfinite(ratio):
        raise ArithmeticError("non-finite navigation axis ratio")
    nearest_integer = round(ratio)
    if abs(ratio - nearest_integer) <= 1e-12 * max(1.0, abs(ratio)):
        ratio = nearest_integer
    count = max(1, math.floor(ratio) + 1)
    last = lower + (count - 1) * delta
    if not math.isfinite(last):
        raise ArithmeticError("non-finite last navigation coordinate")
    if abs(last - upper) > max(1e-12 * max(abs(last), abs(upper)), 1e-9):
        count += 1
    if count > sys.maxsize // np.dtype(np.float64).itemsize:
        raise OverflowError("navigation axis cannot be represented by this backend")
    result = lower + np.arange(count, dtype=np.float64) * delta
    result[-1] = upper
    if not np.isfinite(result).all():
        raise ArithmeticError("non-finite navigation axis coordinate")
    if count > 1 and not np.all(result[1:] > result[:-1]):
        raise ArithmeticError("navigation axis is not strictly increasing")
    result.setflags(write=False)
    return result


def nearest_axis_index(axis: np.ndarray, coordinate: float) -> int:
    """Use the actual axis, resolving an exact equal distance to the lower ID."""
    coordinate = float(coordinate)
    if not math.isfinite(coordinate) or len(axis) == 0:
        raise ValueError("invalid axis lookup")
    right = bisect_left(axis, coordinate)
    if right == 0:
        return 0
    if right == len(axis):
        return right - 1
    left_distance = coordinate - float(axis[right - 1])
    right_distance = float(axis[right]) - coordinate
    if not math.isfinite(left_distance) or not math.isfinite(right_distance):
        raise ArithmeticError("non-finite axis lookup distance")
    return right - 1 if left_distance <= right_distance else right


def dijkstra_canonical(graph: csr_matrix, *, check_budget: BudgetCheck = None):
    """Full positive-edge Dijkstra with exact label and predecessor-ID ties."""
    if not isinstance(graph, csr_matrix) or graph.shape[0] != graph.shape[1] or graph.shape[0] == 0:
        raise ValueError("navigation graph must be a nonempty square CSR matrix")
    if not np.isfinite(graph.data).all() or np.any(graph.data <= 0.0):
        raise ArithmeticError("navigation graph edges must be finite and strictly positive")
    size = graph.shape[0]
    labels = np.full(size, np.inf, dtype=np.float64)
    predecessor = np.full(size, -1, dtype=np.int64)
    labels[0] = 0.0
    heap = [(0.0, 0)]
    while heap:
        _check(check_budget)
        current, source = heapq.heappop(heap)
        if current != labels[source]:
            continue
        for edge in range(int(graph.indptr[source]), int(graph.indptr[source + 1])):
            if edge % 4096 == 0:
                _check(check_budget)
            target = int(graph.indices[edge])
            new_cost = current + float(graph.data[edge])
            if not math.isfinite(new_cost) or not new_cost > current:
                raise ArithmeticError("positive graph edge lost its strictly increasing finite label")
            if new_cost < labels[target]:
                labels[target] = new_cost
                predecessor[target] = source
                heapq.heappush(heap, (new_cost, target))
            elif new_cost == labels[target] and source < predecessor[target]:
                predecessor[target] = source
    labels.setflags(write=False)
    predecessor.setflags(write=False)
    return labels, predecessor


class Navigation:
    def __init__(self, scene, evaluation_identity=None, *, check_budget: BudgetCheck = None):
        self.scene = scene
        self.evaluation_identity = deepcopy(evaluation_identity)
        xmin, xmax, ymin, ymax = scene.bounds
        self.axes = (
            make_axis(xmin, xmax, scene.delta),
            make_axis(ymin, ymax, scene.delta),
            make_axis(scene.z_min, scene.z_max, scene.delta),
        )
        self._box_index = _BoxIndex(scene)
        shape = tuple(len(axis) for axis in self.axes)
        count = math.prod(shape)
        if count + 1 > min(np.iinfo(np.int64).max, sys.maxsize // (3 * 8)):
            raise OverflowError("navigation node arrays exceed backend index/storage range")
        node_ids = np.full(shape, -1, dtype=np.int64)
        points = np.empty((count + 1, 3), dtype=np.float64)
        points[0] = finite_point(scene.launch)
        next_node = 1
        for index in np.ndindex(shape):
            _check(check_budget)
            point = tuple(float(self.axes[axis][index[axis]]) for axis in range(3))
            if hover_legal(scene, point, self._box_index.point_boxes(point)):
                node_ids[index] = next_node
                points[next_node] = point
                next_node += 1
        self.node_ids = node_ids
        self.points = points[:next_node].copy()
        if 27 * (next_node - 1) > min(np.iinfo(np.int64).max, sys.maxsize // 8):
            raise OverflowError("potential navigation edge buffers exceed backend range")
        self.graph = self._build_graph(check_budget)
        self.distances, self.predecessors = dijkstra_canonical(self.graph, check_budget=check_budget)
        for data in (self.node_ids, self.points, self.graph.data, self.graph.indices, self.graph.indptr):
            data.setflags(write=False)

    def node_point(self, node_id: int) -> tuple[float, float, float]:
        if isinstance(node_id, bool):
            raise ValueError("node ID must be an integer")
        try:
            node_id = operator.index(node_id)
        except TypeError as exc:
            raise ValueError("node ID must be an integer") from exc
        if not 0 <= node_id < len(self.points):
            raise ValueError("node ID outside the frozen graph")
        return tuple(float(v) for v in self.points[node_id])

    def _build_graph(self, check_budget: BudgetCheck) -> csr_matrix:
        # Fixed-width append buffers avoid a Python tuple/list for every edge.
        sources, targets, costs = array("q"), array("q"), array("d")

        def append(source: int, target: int) -> None:
            cost = segment_cost_trusted(self.scene, self.points[source], self.points[target])
            if cost <= 0.0:
                raise ArithmeticError("non-positive navigation edge")
            sources.append(source)
            targets.append(target)
            costs.append(cost)

        shape = self.node_ids.shape
        half_offsets = tuple(
            (dx, dy, dz)
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if dz > 0 or (dz == 0 and dy > 0) or (dz == 0 and dy == 0 and dx > 0)
        )
        for index in np.ndindex(shape):
            _check(check_budget)
            source = int(self.node_ids[index])
            if source < 0:
                continue
            for offset in half_offsets:
                neighbour = tuple(index[axis] + offset[axis] for axis in range(3))
                if any(neighbour[axis] < 0 or neighbour[axis] >= shape[axis] for axis in range(3)):
                    continue
                target = int(self.node_ids[neighbour])
                if target < 0:
                    continue
                boxes = self._box_index.segment_boxes(self.points[source], self.points[target])
                if segment_legal_trusted(self.scene, self.points[source], self.points[target], boxes):
                    append(source, target)
                    append(target, source)
        for target in range(1, len(self.points)):
            _check(check_budget)
            boxes = self._box_index.segment_boxes(self.points[0], self.points[target])
            if segment_legal_trusted(self.scene, self.points[0], self.points[target], boxes):
                append(0, target)

        size, edge_count = len(self.points), len(costs)
        if edge_count > min(np.iinfo(np.int64).max, sys.maxsize // 8):
            raise OverflowError("navigation edges exceed backend index/storage range")
        source_array = np.frombuffer(sources, dtype=np.int64)
        target_array = np.frombuffer(targets, dtype=np.int64)
        cost_array = np.frombuffer(costs, dtype=np.float64)
        counts = np.bincount(source_array, minlength=size)
        indptr = np.empty(size + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        if int(indptr[-1]) != edge_count:
            raise ArithmeticError("CSR edge count overflow")
        indices = np.empty(edge_count, dtype=np.int64)
        data = np.empty(edge_count, dtype=np.float64)
        cursor = indptr[:-1].copy()
        # Preserve the specified construction order inside each CSR row.
        for edge in range(edge_count):
            if edge % 4096 == 0:
                _check(check_budget)
            source = int(source_array[edge])
            destination = int(cursor[source])
            indices[destination] = target_array[edge]
            data[destination] = cost_array[edge]
            cursor[source] += 1
        return csr_matrix((data, indices, indptr), shape=(size, size), copy=False)

    def _identity(self, identity):
        if identity is not None and canonical_json(identity) != canonical_json(self.evaluation_identity):
            raise ValueError("endpoint query identity differs from frozen preprocessing")
        return deepcopy(self.evaluation_identity)

    def _certificate(self, connector: int, point, cost: float) -> dict:
        reverse_path = [connector]
        node = connector
        while node != 0:
            parent = int(self.predecessors[node])
            if parent < 0 or not self.distances[parent] < self.distances[node]:
                raise ArithmeticError("invalid frozen navigation predecessor")
            reverse_path.append(parent)
            node = parent
            if len(reverse_path) > len(self.points):
                raise ArithmeticError("navigation predecessor cycle")
        path = list(reversed(reverse_path))
        return {
            "polyline": path,
            "prefix": [float(self.distances[node]) for node in path],
            "final_segment": [connector, list(point)],
            "total": cost,
            "conn_node": connector,
            "direct_root": connector == 0,
        }

    def query(self, point, evaluation_identity=None, *, check_budget: BudgetCheck = None) -> dict:
        identity = self._identity(evaluation_identity)
        point = finite_point(point)
        _check(check_budget)
        report = {
            "point": list(point), "evaluation_identity": identity,
            "verdict": "hover_invalid", "hover_ok": False,
            "center_index": None, "grid_candidates": [], "direct_source": None,
            "reachable": None, "E_vis": None, "path_cert": None,
            "cost": None, "connector": None, "node_path": None,
        }
        if not hover_legal(self.scene, point, self._box_index.point_boxes(point)):
            return report
        report["hover_ok"] = True
        center = tuple(nearest_axis_index(self.axes[axis], point[axis]) for axis in range(3))
        report["center_index"] = list(center)
        best: tuple[float, int] | None = None
        ranges = tuple(range(max(0, center[axis] - 1), min(len(self.axes[axis]), center[axis] + 2)) for axis in range(3))
        for ix in ranges[0]:
            for iy in ranges[1]:
                for iz in ranges[2]:
                    _check(check_budget)
                    index = (ix, iy, iz)
                    node = int(self.node_ids[index])
                    item = {
                        "index": list(index), "node_id": None if node < 0 else node,
                        "legal": node >= 0, "graph_reachable": None,
                        "prefix_cost": None, "segment_clear": None,
                        "total_cost": None, "skip_reason": None,
                    }
                    report["grid_candidates"].append(item)
                    if node < 0:
                        item["skip_reason"] = "illegal_node"
                        continue
                    prefix = float(self.distances[node])
                    item["graph_reachable"] = math.isfinite(prefix)
                    if not item["graph_reachable"]:
                        item["skip_reason"] = "graph_unreachable"
                        continue
                    item["prefix_cost"] = prefix
                    boxes = self._box_index.segment_boxes(self.points[node], point)
                    clear = segment_legal(self.scene, self.points[node], point, boxes)
                    item["segment_clear"] = clear
                    if not clear:
                        item["skip_reason"] = "blocked_final_segment"
                        continue
                    total = prefix + segment_cost(self.scene, self.points[node], point)
                    if not math.isfinite(total):
                        raise ArithmeticError("non-finite endpoint path cost")
                    item["total_cost"] = total
                    candidate = (total, node)
                    if best is None or candidate < best:
                        best = candidate
        _check(check_budget)
        boxes = self._box_index.segment_boxes(self.points[0], point)
        clear = segment_legal(self.scene, self.points[0], point, boxes)
        direct_cost = segment_cost(self.scene, self.points[0], point) if clear else None
        report["direct_source"] = {
            "node_id": 0, "prefix_cost": 0.0, "segment_clear": clear,
            "total_cost": direct_cost,
        }
        if clear and (best is None or (direct_cost, 0) < best):
            best = (direct_cost, 0)
        if best is None:
            report["verdict"] = "unreachable"
            report["reachable"] = False
            return report
        cost, connector = best
        certificate = self._certificate(connector, point, cost)
        report.update({
            "verdict": "reachable", "reachable": True, "E_vis": cost,
            "path_cert": certificate, "cost": cost, "connector": connector,
            "node_path": list(certificate["polyline"]),
        })
        return report

    query_endpoint = query

    def backup_cursor(self, raw_point, raw_ref=None, slot=None, evaluation_identity=None, *, check_budget: BudgetCheck = None):
        return BackupPointCursor(self, raw_point, raw_ref, slot, evaluation_identity, check_budget=check_budget)


class BackupPointCursor:
    """Finite static raw-first / distance-and-node-ID navigation menu (§13.8)."""

    def __init__(self, navigation: Navigation, raw_point, raw_ref=None, slot=None, evaluation_identity=None, *, check_budget: BudgetCheck = None):
        self.navigation = navigation
        self.raw_point = finite_point(raw_point)
        identity = navigation._identity(evaluation_identity)
        self.sequence_ref = {
            "raw_ref": deepcopy(raw_ref), "slot": slot, "raw_point": list(self.raw_point),
            "evaluation_identity": identity, "sort_rule": "raw-first-3d-distance-node-id-v1",
        }
        raw_report = navigation.query(self.raw_point, evaluation_identity, check_budget=check_budget)
        self._include_raw = raw_report["reachable"] is True
        node_buffer, distance_buffer = array("q"), array("d")
        for node in range(1, len(navigation.points)):
            _check(check_budget)
            if not math.isfinite(float(navigation.distances[node])):
                continue
            point = navigation.node_point(node)
            if self._include_raw and tuple(v.hex() for v in point) == tuple(v.hex() for v in self.raw_point):
                continue
            node_buffer.append(node)
            distance_buffer.append(distance(self.raw_point, point))
        node_ids = np.frombuffer(node_buffer, dtype=np.int64)
        distances = np.frombuffer(distance_buffer, dtype=np.float64)
        _check(check_budget)
        order = np.lexsort((node_ids, distances))
        _check(check_budget)
        self.node_ids = node_ids[order].copy()
        self.node_ids.setflags(write=False)
        self.next_rank = 0

    def __len__(self) -> int:
        return len(self.node_ids) + int(self._include_raw)

    def restore(self, next_rank: int) -> None:
        if isinstance(next_rank, bool):
            raise ValueError("cursor rank must be an integer")
        try:
            next_rank = operator.index(next_rank)
        except TypeError as exc:
            raise ValueError("cursor rank must be an integer") from exc
        if not 0 <= next_rank <= len(self):
            raise ValueError("cursor rank outside the static catalog")
        self.next_rank = next_rank

    def read(self, max_items: int, *, check_budget: BudgetCheck = None) -> dict:
        if isinstance(max_items, bool):
            raise ValueError("page size must be an explicit nonnegative integer")
        try:
            max_items = operator.index(max_items)
        except TypeError as exc:
            raise ValueError("page size must be an explicit nonnegative integer") from exc
        if max_items < 0:
            raise ValueError("page size must be nonnegative")
        start = self.next_rank
        stop = min(len(self), start + max_items)
        items = []
        for rank in range(start, stop):
            _check(check_budget)
            is_raw = self._include_raw and rank == 0
            node = None if is_raw else int(self.node_ids[rank - int(self._include_raw)])
            point = self.raw_point if is_raw else self.navigation.node_point(node)
            path = self.navigation.query(point, check_budget=check_budget)
            if path["reachable"] is not True:
                raise ArithmeticError("static reachable backup point failed its complete endpoint query")
            items.append({
                "rank": rank, "source": "raw" if is_raw else "nav", "node_id": node,
                "point": list(point), "sequence_ref": deepcopy(self.sequence_ref),
                "path_report": path,
            })
        # A cancelled page does not consume an item which was never returned.
        self.next_rank = stop
        return {
            "sequence_ref": deepcopy(self.sequence_ref), "next_rank": start,
            "items": items, "next_cursor": stop, "end_of_catalog": stop == len(self),
        }
