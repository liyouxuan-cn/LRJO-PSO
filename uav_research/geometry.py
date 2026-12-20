"""Shared binary64 geometry predicates from specification 04, sections 4 and 5.

The functions use the frozen scene by attribute and do not depend on the model
module.  Invalid inputs raise ValueError; non-finite derived arithmetic raises
ArithmeticError.  Neither case is a normal physical violation.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Sequence


Point = tuple[float, float, float]


def finite_point(value: Sequence[float]) -> Point:
    """Validate, without clipping or rounding, a three-coordinate point."""
    try:
        if len(value) != 3:
            raise ValueError("a point must have exactly three coordinates")
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in value):
            raise ValueError("point coordinates must be real numbers, not bool")
        point = (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid three-dimensional point") from exc
    if not all(math.isfinite(v) for v in point):
        raise ValueError("point coordinates must be finite")
    return point


def _finite(value: float, operation: str) -> float:
    if not math.isfinite(value):
        raise ArithmeticError(f"non-finite {operation}")
    return value


def _difference(a: Point, b: Point) -> Point:
    return tuple(_finite(a[i] - b[i], "coordinate difference") for i in range(3))


def _norm3(values: Point) -> float:
    # Keep exactly the same binary64 order in all three layers.
    x2 = _finite(values[0] * values[0], "squared distance")
    y2 = _finite(values[1] * values[1], "squared distance")
    z2 = _finite(values[2] * values[2], "squared distance")
    squared = _finite(_finite(x2 + y2, "squared distance") + z2, "squared distance")
    return _finite(math.sqrt(squared), "distance")


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """sqrt((dx*dx + dy*dy) + dz*dz), using no hypot or reassociation."""
    return _norm3(_difference(finite_point(a), finite_point(b)))


def _box_bounds(box) -> tuple[Point, Point]:
    lower, upper = finite_point(box.lower), finite_point(box.upper)
    if any(lower[i] > upper[i] for i in range(3)):
        raise ValueError("box lower bound exceeds upper bound")
    return lower, upper


def _point_box_distance(point: Point, lower: Point, upper: Point) -> float:
    gaps = tuple(
        max(
            _finite(lower[i] - point[i], "point-box difference"),
            0.0,
            _finite(point[i] - upper[i], "point-box difference"),
        )
        for i in range(3)
    )
    return _norm3(gaps)


def point_box_distance(point: Sequence[float], box) -> float:
    """Euclidean distance to a closed box; faces and interior have distance 0."""
    lower, upper = _box_bounds(box)
    return _point_box_distance(finite_point(point), lower, upper)


def segment_box_distance(a: Sequence[float], b: Sequence[float], box) -> float:
    """Exact piecewise-quadratic construction, evaluated in binary64.

    First check the three closed slab intervals.  Otherwise partition the
    segment at every box-face crossing and evaluate each quadratic's endpoints
    and its stationary point.  This is not endpoint-only or sampled collision
    detection.  At candidate parameters the squared distance is evaluated from
    the actual point, avoiding cancellation in A*t*t+B*t+C.
    """
    start, end = finite_point(a), finite_point(b)
    lower, upper = _box_bounds(box)
    direction = _difference(end, start)
    if start == end:
        return _point_box_distance(start, lower, upper)

    enter, leave = 0.0, 1.0
    intersects = True
    breaks = [0.0, 1.0]
    for axis in range(3):
        step = direction[axis]
        if step == 0.0:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                intersects = False
            continue
        first = _finite(
            _finite(lower[axis] - start[axis], "slab difference") / step,
            "slab parameter",
        )
        second = _finite(
            _finite(upper[axis] - start[axis], "slab difference") / step,
            "slab parameter",
        )
        for parameter in (first, second):
            if 0.0 < parameter < 1.0:
                breaks.append(parameter)
        enter = max(enter, min(first, second))
        leave = min(leave, max(first, second))
        if enter > leave:
            intersects = False
    if intersects:
        return 0.0

    def at(parameter: float) -> Point:
        if parameter == 0.0:
            return start
        if parameter == 1.0:
            return end
        return tuple(
            _finite(start[i] + parameter * direction[i], "segment interpolation")
            for i in range(3)
        )

    breaks = sorted(set(breaks))
    best = min(_point_box_distance(at(t), lower, upper) for t in breaks)
    for left, right in zip(breaks, breaks[1:]):
        middle = left + (right - left) / 2.0
        midpoint = at(middle)
        coefficient_a, coefficient_half_b = 0.0, 0.0
        for axis in range(3):
            if midpoint[axis] < lower[axis]:
                shift = _finite(start[axis] - lower[axis], "quadratic offset")
            elif midpoint[axis] > upper[axis]:
                shift = _finite(start[axis] - upper[axis], "quadratic offset")
            else:
                continue
            coefficient_a = _finite(
                coefficient_a + _finite(direction[axis] * direction[axis], "quadratic coefficient"),
                "quadratic coefficient",
            )
            coefficient_half_b = _finite(
                coefficient_half_b + _finite(direction[axis] * shift, "quadratic coefficient"),
                "quadratic coefficient",
            )
        if coefficient_a != 0.0:
            stationary = _finite(-coefficient_half_b / coefficient_a, "stationary parameter")
            if left < stationary < right:
                best = min(best, _point_box_distance(at(stationary), lower, upper))
    return best


def _inside_box(point: Point, lower: Point, upper: Point, tolerance: float) -> bool:
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("geometry tolerance must be finite and nonnegative")
    return all(
        _finite(lower[i] - tolerance, "expanded lower bound") <= point[i]
        <= _finite(upper[i] + tolerance, "expanded upper bound")
        for i in range(3)
    )


def hover_legal(scene, point: Sequence[float], boxes=None) -> bool:
    point = finite_point(point)
    xmin, xmax, ymin, ymax = scene.bounds
    if not _inside_box(
        point, (xmin, ymin, scene.z_min), (xmax, ymax, scene.z_max), scene.tau_geom
    ):
        return False
    obstacles = scene.obstacles if boxes is None else boxes
    return all(point_box_distance(point, box) > scene.tau_geom for box in obstacles)


def segment_legal(scene, a: Sequence[float], b: Sequence[float], boxes=None) -> bool:
    """Clear closed segment in the tolerance-extended full flight box.

    A final endpoint accepted by hover_legal is kept at its actual coordinate;
    no zero-tolerance clipping is introduced for its last segment. ``boxes`` is
    an optional prefiltered subset that must contain every obstacle whose
    tolerance-expanded AABB intersects the segment's AABB; omitting it checks
    the full scene.
    """
    start, end = finite_point(a), finite_point(b)
    xmin, xmax, ymin, ymax = scene.bounds
    lower, upper = (xmin, ymin, 0.0), (xmax, ymax, scene.z_max)
    if not _inside_box(start, lower, upper, scene.tau_geom):
        return False
    if not _inside_box(end, lower, upper, scene.tau_geom):
        return False
    obstacles = scene.obstacles if boxes is None else boxes
    return all(segment_box_distance(start, end, box) > scene.tau_geom for box in obstacles)


def _point_box_distance_trusted(point: Point, lower: Point, upper: Point) -> float:
    gaps = tuple(max(lower[i] - point[i], 0.0, point[i] - upper[i]) for i in range(3))
    x2 = gaps[0] * gaps[0]
    y2 = gaps[1] * gaps[1]
    z2 = gaps[2] * gaps[2]
    return math.sqrt((x2 + y2) + z2)


def segment_box_distance_trusted(a: Sequence[float], b: Sequence[float], box) -> float:
    """Same arithmetic as segment_box_distance for prevalidated finite inputs."""
    start, end = tuple(a), tuple(b)
    lower, upper = tuple(box.lower), tuple(box.upper)
    direction = tuple(end[i] - start[i] for i in range(3))
    if start == end:
        return _point_box_distance_trusted(start, lower, upper)
    enter, leave = 0.0, 1.0
    intersects = True
    breaks = [0.0, 1.0]
    for axis in range(3):
        step = direction[axis]
        if step == 0.0:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                intersects = False
            continue
        first = (lower[axis] - start[axis]) / step
        second = (upper[axis] - start[axis]) / step
        for parameter in (first, second):
            if 0.0 < parameter < 1.0:
                breaks.append(parameter)
        enter = max(enter, min(first, second))
        leave = min(leave, max(first, second))
        if enter > leave:
            intersects = False
    if intersects:
        return 0.0

    def at(parameter: float) -> Point:
        if parameter == 0.0:
            return start
        if parameter == 1.0:
            return end
        return tuple(start[i] + parameter * direction[i] for i in range(3))

    breaks = sorted(set(breaks))
    best = min(_point_box_distance_trusted(at(t), lower, upper) for t in breaks)
    for left, right in zip(breaks, breaks[1:]):
        middle = left + (right - left) / 2.0
        midpoint = at(middle)
        coefficient_a, coefficient_half_b = 0.0, 0.0
        for axis in range(3):
            if midpoint[axis] < lower[axis]:
                shift = start[axis] - lower[axis]
            elif midpoint[axis] > upper[axis]:
                shift = start[axis] - upper[axis]
            else:
                continue
            coefficient_a = coefficient_a + direction[axis] * direction[axis]
            coefficient_half_b = coefficient_half_b + direction[axis] * shift
        if coefficient_a != 0.0:
            stationary = -coefficient_half_b / coefficient_a
            if left < stationary < right:
                best = min(best, _point_box_distance_trusted(at(stationary), lower, upper))
    return best


def segment_legal_trusted(scene, a: Sequence[float], b: Sequence[float], boxes) -> bool:
    """segment_legal for points/boxes already validated by the frozen scene."""
    start, end = tuple(a), tuple(b)
    xmin, xmax, ymin, ymax = scene.bounds
    lower, upper = (xmin, ymin, 0.0), (xmax, ymax, scene.z_max)
    tolerance = scene.tau_geom
    if not all(lower[i] - tolerance <= start[i] <= upper[i] + tolerance for i in range(3)):
        return False
    if not all(lower[i] - tolerance <= end[i] <= upper[i] + tolerance for i in range(3)):
        return False
    return all(segment_box_distance_trusted(start, end, box) > tolerance for box in boxes)


def segment_cost_trusted(scene, a: Sequence[float], b: Sequence[float]) -> float:
    start, end = tuple(a), tuple(b)
    dx, dy, dz = end[0] - start[0], end[1] - start[1], end[2] - start[2]
    horizontal = scene.alpha_h * math.sqrt((dx * dx + dy * dy))
    upward = scene.alpha_up * max(dz, 0.0)
    downward = scene.alpha_down * max(-dz, 0.0)
    return (horizontal + upward) + downward


def segment_cost(scene, a: Sequence[float], b: Sequence[float]) -> float:
    start, end = finite_point(a), finite_point(b)
    dx, dy, dz = _difference(end, start)
    horizontal_squared = _finite(
        _finite(dx * dx, "horizontal squared distance")
        + _finite(dy * dy, "horizontal squared distance"),
        "horizontal squared distance",
    )
    horizontal = _finite(scene.alpha_h * math.sqrt(horizontal_squared), "horizontal cost")
    upward = _finite(scene.alpha_up * max(dz, 0.0), "upward cost")
    downward = _finite(scene.alpha_down * max(-dz, 0.0), "downward cost")
    result = _finite(_finite(horizontal + upward, "segment cost") + downward, "segment cost")
    if result < 0.0:
        raise ArithmeticError("negative segment cost")
    return result
