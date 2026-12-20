"""K-first NSGA-II adaptation for the N2 comparison arm.

This module contains the comparison, nondominated sorting, crowding and
mixed-encoding variation core.  It does not call L3, L2 or the L1 host; the
integration layer must supply certified outcomes and count every formal
evaluation.  The adapted comparator is deliberately not a standard
three-objective NSGA-II: K is the primary key, and E/h are used only when K is
exactly equal.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable, Sequence

FEEDBACK_LENGTH = 526


class InvalidOutcome(ValueError):
    pass


@dataclass(frozen=True)
class Individual:
    u: tuple[int, ...]
    positions: tuple[tuple[float, float, float], ...]
    birth_id: int


@dataclass(frozen=True)
class Outcome:
    status: str
    K: int | None
    E: float | None
    h: float | None
    CV: float | None
    birth_id: int

    @property
    def feasible(self) -> bool:
        return self.status == "feasible_G" and self.K is not None and self.K >= 1


def kahan_sum(values: Iterable[float]) -> float:
    total = 0.0
    carry = 0.0
    for value in values:
        y = float(value) - carry
        t = total + y
        carry = (t - total) - y
        total = t
    return total


def cv_from_feedback(feedback: Sequence[float],
                     expected_length: int = FEEDBACK_LENGTH) -> float:
    if len(feedback) != expected_length:
        raise InvalidOutcome(f"violation feedback must have {expected_length} entries")
    values = []
    for value in feedback:
        v = float(value)
        if not math.isfinite(v):
            raise InvalidOutcome("non-finite violation feedback")
        if v < -1e-12:
            raise InvalidOutcome("negative violation feedback")
        values.append(0.0 if v < 0.0 else v)
    return kahan_sum(values)


def outcome_from_evaluation(evaluation: dict, feedback: Sequence[float] | None,
                            birth_id: int,
                            feedback_length: int = FEEDBACK_LENGTH) -> Outcome:
    status = evaluation.get("status")
    if status == "feasible_G":
        values = evaluation.get("values") or {}
        K = values.get("K")
        E = values.get("E")
        h = values.get("h_bar")
        if type(K) is not int or K < 1:
            raise InvalidOutcome("feasible_G must have K >= 1")
        if E is None or h is None or not math.isfinite(float(E)) or not math.isfinite(float(h)):
            raise InvalidOutcome("feasible_G must have finite E/h")
        return Outcome("feasible_G", K, float(E), float(h), 0.0, birth_id)
    if status == "violation":
        if feedback is None:
            raise InvalidOutcome("violation requires the complete feedback")
        cv = cv_from_feedback(feedback, expected_length=feedback_length)
        K = (evaluation.get("values") or {}).get("K")
        return Outcome("violation", int(K) if type(K) is int else None,
                       None, None, cv, birth_id)
    raise InvalidOutcome(f"outcome is not a normal selection candidate: {status}")


def _tau_e(a: Outcome, b: Outcome) -> float:
    return 1e-9 * max(1.0, abs(float(a.E)), abs(float(b.E)))


def eh_dominates(a: Outcome, b: Outcome) -> bool:
    """Tolerance dominance on (E,h), used only at equal K."""
    tau_e = _tau_e(a, b)
    tau_h = 1e-9
    no_worse = (a.E <= b.E + tau_e) and (a.h <= b.h + tau_h)
    strict = (a.E < b.E - tau_e) or (a.h < b.h - tau_h)
    return bool(no_worse and strict)


def dominates(a: Outcome, b: Outcome) -> bool:
    """K-first comparator with feasibility priority and CV for violations."""
    if a.feasible != b.feasible:
        return a.feasible
    if a.feasible:
        if a.K != b.K:
            return a.K > b.K
        return eh_dominates(a, b)
    if a.CV != b.CV:
        return a.CV < b.CV
    return False


def fast_nondominated_sort(outcomes: Sequence[Outcome]) -> list[list[int]]:
    n = len(outcomes)
    remaining = set(range(n))
    fronts: list[list[int]] = []
    while remaining:
        current = []
        for i in sorted(remaining):
            if not any(j != i and dominates(outcomes[j], outcomes[i])
                       for j in remaining):
                current.append(i)
        if not current:
            raise InvalidOutcome("dominance cycle in N2 front construction")
        fronts.append(current)
        remaining -= set(current)
    return fronts


def crowding_distance(front: Sequence[int], outcomes: Sequence[Outcome]) -> dict[int, float]:
    if not front:
        return {}
    if any(not outcomes[i].feasible for i in front):
        return {i: 0.0 for i in front}
    distances = {i: 0.0 for i in front}
    for key in ("E", "h"):
        ordered = sorted(front, key=lambda i: (float(getattr(outcomes[i], key)), outcomes[i].birth_id))
        if len(ordered) <= 2:
            for i in ordered:
                distances[i] = math.inf
            continue
        low = float(getattr(outcomes[ordered[0]], key))
        high = float(getattr(outcomes[ordered[-1]], key))
        if high == low:
            continue
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf
        for k in range(1, len(ordered) - 1):
            prev = float(getattr(outcomes[ordered[k - 1]], key))
            nxt = float(getattr(outcomes[ordered[k + 1]], key))
            distances[ordered[k]] += (nxt - prev) / (high - low)
    return distances


def select(population: Sequence[Outcome], offspring: Sequence[Outcome],
           n: int) -> list[Outcome]:
    if n <= 0:
        raise ValueError("population size must be positive")
    combined = list(population) + list(offspring)
    if any(not o.feasible and o.status != "violation" for o in combined):
        raise InvalidOutcome("abnormal outcomes cannot enter normal selection")
    fronts = fast_nondominated_sort(combined)
    selected: list[Outcome] = []
    for front in fronts:
        if len(selected) + len(front) <= n:
            selected.extend(combined[i] for i in sorted(front, key=lambda i: combined[i].birth_id))
        else:
            distances = crowding_distance(front, combined)
            order = sorted(front, key=lambda i: (-distances[i], combined[i].birth_id))
            selected.extend(combined[i] for i in order[:n - len(selected)])
            break
    return selected[:n]


def _sbx(x1: float, x2: float, lo: float, hi: float, rng: random.Random,
         eta: float = 20.0) -> tuple[float, float]:
    if hi <= lo:
        return lo, lo
    if rng.random() >= 0.5:
        return x1, x2
    if abs(x1 - x2) <= 1e-15:
        return x1, x2
    u = rng.random()
    beta = (2.0 * u) ** (1.0 / (eta + 1.0)) if u <= 0.5 else \
        (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
    c1 = 0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
    c2 = 0.5 * ((1.0 - beta) * x1 + (1.0 + beta) * x2)
    if rng.random() < 0.5:
        c1, c2 = c2, c1
    return min(hi, max(lo, c1)), min(hi, max(lo, c2))


def _poly_mutate(x: float, lo: float, hi: float, rng: random.Random,
                 eta: float = 20.0) -> float:
    if hi <= lo:
        return lo
    delta1 = (x - lo) / (hi - lo)
    delta2 = (hi - x) / (hi - lo)
    u = rng.random()
    if u < 0.5:
        value = 2.0 * u + (1.0 - 2.0 * u) * (1.0 - delta1) ** (eta + 1.0)
        deltaq = value ** (1.0 / (eta + 1.0)) - 1.0
    else:
        value = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (1.0 - delta2) ** (eta + 1.0)
        deltaq = 1.0 - value ** (1.0 / (eta + 1.0))
    return min(hi, max(lo, x + deltaq * (hi - lo)))


def breed(parent_a: Individual, parent_b: Individual,
          bounds: Sequence[tuple[float, float, float]],
          rng: random.Random, next_birth_id: int) -> tuple[Individual, Individual]:
    """Fixed mixed-encoding variation policy for the N2 arm."""
    m = len(parent_a.u)
    if len(parent_b.u) != m or len(bounds) != m:
        raise ValueError("individual length mismatch")
    u1, u2 = list(parent_a.u), list(parent_b.u)
    p1 = [list(p) for p in parent_a.positions]
    p2 = [list(p) for p in parent_b.positions]
    if rng.random() < 0.9:
        for slot in range(m):
            if rng.random() < 0.5:
                u1[slot], u2[slot] = u2[slot], u1[slot]
            for axis in range(3):
                lo, hi = bounds[slot][axis]
                c1, c2 = _sbx(p1[slot][axis], p2[slot][axis], lo, hi, rng)
                p1[slot][axis], p2[slot][axis] = c1, c2
    children = []
    for bits, positions in ((u1, p1), (u2, p2)):
        for slot in range(m):
            if rng.random() < 1.0 / m:
                bits[slot] = 1 - bits[slot]
            for axis in range(3):
                if rng.random() < 1.0 / (3 * m):
                    lo, hi = bounds[slot][axis]
                    positions[slot][axis] = _poly_mutate(positions[slot][axis], lo, hi, rng)
        children.append(Individual(tuple(bits),
                                   tuple((float(p[0]), float(p[1]), float(p[2])) for p in positions),
                                   next_birth_id))
        next_birth_id += 1
    return children[0], children[1]
