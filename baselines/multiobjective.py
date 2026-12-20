"""Four external metaheuristic baselines: Constrained NSGA-II, Coello-MOPSO, GDE3, and HWWO-HSA.

Deb et al. (10.1109/4235.996017): bounded SBX plus polynomial mutation.
Coello et al. (10.1109/TEVC.2004.826067): draws independent acceleration
coefficients per coordinate and gives sparse occupied cells inverse occupancy
weight. Full archives admit a proposal only into a strictly less occupied cell.
Kukkonen and Lampinen (10.1109/CEC.2005.1554717): binomial DE and sequential
crowding truncation. Boundary reflection follows their 2006 GDE report.
Gupta and Varma (10.1049/cmu2.12112): randomized root-connected initial
AMNs. Each permanent slot chooses a uniform previously connected anchor, then
a uniform point in its radio ball intersected with the hover box. Section 4.6
keeps full-layout connectivity rejection for harmony, breaking, and refraction.
Pitch shifts to an adjacent distinct memory value using Geem et al.'s ordered
neighbor rule (10.1177/003754970107600201). Breaking and refraction use
Zheng (10.1016/j.cor.2014.10.008), equations 10 and 8, with bound clipping.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import count
import math
import random
import time

from uav_research.model import canonical_request
from uav_research.network import euclidean
from uav_research.nsga2 import (
    Outcome, _poly_mutate, cv_from_feedback, dominates, outcome_from_evaluation,
)


@dataclass(frozen=True)
class Candidate:
    genes: tuple[float, ...]
    outcome: Outcome
    feedback: tuple[float, ...] = ()


def _bounds(scene, *, bits=True):
    xyz = tuple(zip(scene.hover_lower, scene.hover_upper))
    return (((0.0, 1.0),) + xyz if bits else xyz) * scene.m


def _draw(bounds, rng):
    return tuple(rng.uniform(lo, hi) for lo, hi in bounds)


def _common_members(records, scene, size, seed, encoding):
    """Map this arm's paid, ordered legal starts to a native genotype."""
    if len(records) != size:
        raise ValueError(f"The common prefix must contain exactly {size} members")
    if encoding not in {"binary", "continuous", "xyz"}:
        raise ValueError(f"Unknown genotype encoding {encoding}")
    members = []
    seen = set()
    for row in records:
        call_id = row["call_id"]
        receipt = row["receipt"]
        if type(call_id) is not int or call_id < 0 or call_id in seen:
            raise ValueError("Invalid or repeated common-start call ID")
        if receipt["status"] != "feasible_G" or receipt["envelope"] != scene.meta(call_id):
            raise ValueError("Common-start receipt is not legal in this arm at the given call")
        request = canonical_request(scene, row["u"], row["positions"])
        if not all(request["u"]):
            raise ValueError("The common-start treatment requires all slots enabled")
        seen.add(call_id)
        # A separate stream preserves the method's search RNG. Nonconstant
        # continuous activations let DE/PSO update this axis from the first move.
        if encoding == "continuous":
            activation = random.Random(f"uav-common-activation-v1/{seed}/{call_id}")
        genes = []
        for xyz in request["positions"]:
            if encoding == "binary":
                genes.append(1)
            elif encoding == "continuous":
                genes.append(0.5 + activation.getrandbits(52) * 2.0**-53)
            genes.extend(xyz)
        members.append((tuple(genes), receipt))
    return members


def _send(genes, scene, evaluate, purpose, *, bits=True):
    if bits:
        u = tuple(int(genes[i] >= 0.5) for i in range(0, len(genes), 4))
        positions = tuple(genes[i + 1:i + 4] for i in range(0, len(genes), 4))
    else:
        u = (1,) * scene.m
        positions = tuple(genes[i:i + 3] for i in range(0, len(genes), 3))
    return evaluate(u, positions, purpose)


def _score(genes, scene, evaluate, purpose, serial):
    receipt = _send(genes, scene, evaluate, purpose)
    return _scored_candidate(genes, receipt, scene, serial)


def _scored_candidate(genes, receipt, scene, serial):
    raw_feedback = (receipt.get("violation_feedback") or {}).get("values")
    expected = 3 * scene.m + scene.m * (scene.m - 1) // 2 + 1
    outcome = outcome_from_evaluation(receipt, raw_feedback, next(serial), expected)
    feedback = tuple(max(0.0, float(x)) for x in raw_feedback) if raw_feedback is not None else ()
    return Candidate(genes, outcome, feedback)


def _pareto(a, b):
    return dominates(a.outcome, b.outcome)


def _gde_dominates(a, b):
    if a.outcome.feasible or b.outcome.feasible:
        return _pareto(a, b)
    return (all(x <= y for x, y in zip(a.feedback, b.feedback))
            and any(x < y for x, y in zip(a.feedback, b.feedback)))


def _fronts(population, better):
    """Deb's domination lists, with preregistered order for exact ties."""
    successors = [[] for _ in population]
    incoming = [0] * len(population)
    for i, a in enumerate(population):
        for j in range(i + 1, len(population)):
            b = population[j]
            if better(a, b):
                successors[i].append(j)
                incoming[j] += 1
            elif better(b, a):
                successors[j].append(i)
                incoming[i] += 1
    front = [i for i, n in enumerate(incoming) if n == 0]
    n_sorted = 0
    while front:
        yield front
        n_sorted += len(front)
        next_front = []
        for i in front:
            for j in successors[i]:
                incoming[j] -= 1
                if incoming[j] == 0:
                    next_front.append(j)
        front = sorted(next_front)
    if n_sorted != len(population):
        raise RuntimeError("The frozen dominance comparator creates a cycle")


def _crowding(population, front, *, constraint_axes=False):
    first = population[front[0]]
    if first.outcome.feasible:
        axes = {i: (population[i].outcome.E, population[i].outcome.h) for i in front}
    elif constraint_axes:
        axes = {i: population[i].feedback for i in front}
    else:
        axes = {i: () for i in front}
    crowding = {i: 0.0 for i in front}
    for axis in range(len(axes[front[0]])):
        ordered = sorted(front, key=lambda i: (axes[i][axis], i))
        extent = axes[ordered[-1]][axis] - axes[ordered[0]][axis]
        if extent <= 0:
            continue
        crowding[ordered[0]] = crowding[ordered[-1]] = math.inf
        for before, middle, after in zip(ordered, ordered[1:], ordered[2:]):
            crowding[middle] += (axes[after][axis] - axes[before][axis]) / extent
    return crowding


def _survivors(population, size, *, gde=False):
    kept = []
    for front in _fronts(population, _gde_dominates if gde else _pareto):
        room = size - len(kept)
        if len(front) > room:
            if gde:
                while len(front) > room:
                    crowd = _crowding(population, front, constraint_axes=True)
                    front.remove(min(front, key=lambda i: (crowd[i], -i)))
            else:
                crowd = _crowding(population, front)
                front = sorted(front, key=lambda i: (-crowd[i], i))[:room]
        kept.extend(population[i] for i in front)
        if len(kept) == size:
            return kept
    return kept


def _tournament_keys(population):
    keys = {}
    for rank, front in enumerate(_fronts(population, _pareto)):
        distances = _crowding(population, front)
        keys.update({i: (rank, -distances[i], i) for i in front})
    return keys


def _sbx_scalar(a, b, lo, hi, rng):
    # Deb's bounded SBX uses a separate bound correction on each side.
    if rng.random() >= 0.5 or abs(a - b) <= 1e-14:
        return a, b
    low, high = sorted((a, b))
    spread = high - low
    u = rng.random()
    exponent = 1.0 / 21.0

    def multiplier(gap):
        alpha = 2.0 - (1.0 + 2.0 * gap / spread) ** -21.0
        if u <= 1.0 / alpha:
            return (u * alpha) ** exponent
        return (1.0 / (2.0 - u * alpha)) ** exponent

    c1 = 0.5 * (low + high - multiplier(low - lo) * spread)
    c2 = 0.5 * (low + high + multiplier(hi - high) * spread)
    children = min(hi, max(lo, c1)), min(hi, max(lo, c2))
    return children[::-1] if rng.random() < 0.5 else children


def _nsga_children(genes_a, genes_b, bounds, rng):
    first, second = list(genes_a), list(genes_b)
    if rng.random() < 0.9:
        for i, (lo, hi) in enumerate(bounds):
            if i % 4:
                first[i], second[i] = _sbx_scalar(first[i], second[i], lo, hi, rng)
            elif rng.random() < 0.5:
                first[i], second[i] = second[i], first[i]
    for child in (first, second):
        for i, (lo, hi) in enumerate(bounds):
            if rng.random() < 1.0 / len(bounds):
                child[i] = (_poly_mutate(child[i], lo, hi, rng, eta=100.0)
                            if i % 4 else 1 - child[i])
    return tuple(first), tuple(second)


def _de_trial(parent_id, population, bounds, rng):
    ids = list(range(parent_id)) + list(range(parent_id + 1, len(population)))
    base, a, b = (population[i].genes for i in rng.sample(ids, 3))
    mandatory = rng.randrange(len(bounds))
    child = list(population[parent_id].genes)
    for i, (lo, hi) in enumerate(bounds):
        if rng.random() < 0.9 or i == mandatory:
            value = base[i] + 0.5 * (a[i] - b[i])
            if value < lo:
                value = 2.0 * lo - value
            elif value > hi:
                value = 2.0 * hi - value
            child[i] = min(hi, max(lo, value))
    return tuple(child)


def _weak_eh(a, b):
    if a.K != b.K:
        return a.K > b.K
    tau = 1e-9 * max(1.0, abs(a.E), abs(b.E))
    return a.E <= b.E + tau and a.h <= b.h + 1e-9


def _gde_compete(parent, trial):
    a, b = parent.outcome, trial.outcome
    if a.feasible != b.feasible:
        return [parent if a.feasible else trial]
    if not a.feasible:
        return [trial if all(x <= y for x, y in zip(trial.feedback, parent.feedback)) else parent]
    if _weak_eh(b, a):
        return [trial]
    return [parent] if _weak_eh(a, b) else [parent, trial]


def _initial_genes(bounds, rng, method):
    genes = _draw(bounds, rng)
    if method == "nsga2":
        return tuple(x if j % 4 else int(x >= 0.5) for j, x in enumerate(genes))
    return genes


def _evolution(method, scene, rng, evaluate, remaining, check, serial, members=None):
    size = 60
    bounds = _bounds(scene)
    if members is None:
        population = []
        for _ in range(min(size, remaining())):
            check()
            genes = _initial_genes(bounds, rng, method)
            population.append(_score(genes, scene, evaluate, "initialization", serial))
    else:
        population = [_scored_candidate(genes, receipt, scene, serial) for genes, receipt in members]
    batches = []
    while remaining():
        planned = min(size, remaining())
        children = []
        if method == "nsga2":
            keys = _tournament_keys(population)
            while len(children) < planned:
                check()
                ia, ib = [min(rng.sample(range(size), 2), key=keys.__getitem__) for _ in range(2)]
                pair = _nsga_children(population[ia].genes, population[ib].genes, bounds, rng)
                for genes in pair[:planned - len(children)]:
                    children.append(_score(genes, scene, evaluate, "search", serial))
            if planned == size:
                population = _survivors(population + children, size)
        else:
            selected = []
            for index in range(planned):
                check()
                genes = _de_trial(index, population, bounds, rng)
                trial = _score(genes, scene, evaluate, "search", serial)
                children.append(trial)
                selected.extend(_gde_compete(population[index], trial))
            if planned == size:
                population = _survivors(selected, size, gde=True)
        batches.append(len(children))
    return _batch_report(batches, size)


def _batch_report(batches, size):
    return {
        "completed_rounds": sum(n == size for n in batches),
        "last_batch_evaluations": batches[-1] if batches else 0,
        "batch_evaluations": batches,
    }


def _grid(population):
    # K is constant on the legal archive. A constant E or h axis uses cell 0.
    axes = [(p.outcome.E, p.outcome.h) for p in population]
    ranges = [(min(values), max(values)) for values in zip(*axes)]
    cells = {}
    for i, coords in enumerate(axes):
        address = tuple(min(19, int(20 * (x - lo) / (hi - lo))) if hi > lo else 0
                        for x, (lo, hi) in zip(coords, ranges))
        cells.setdefault(address, []).append(i)
    return cells


def _archive_insert(archive, candidate, rng):
    if not candidate.outcome.feasible or any(_pareto(p, candidate) for p in archive):
        return archive
    kept = [p for p in archive if not _pareto(candidate, p)]
    if len(kept) < 60:
        return kept + [candidate]
    cells = _grid(kept + [candidate])
    crowded = max(len(ids) - int(len(kept) in ids) for ids in cells.values())
    candidate_cell = next(ids for ids in cells.values() if len(kept) in ids)
    if len(candidate_cell) - 1 >= crowded:
        return kept
    removal_cells = [ids for ids in cells.values() if len(ids) == crowded and len(kept) not in ids]
    del kept[rng.choice(rng.choice(removal_cells))]
    return kept + [candidate]


def _coello_mutate(position, bounds, progress, rng):
    if rng.random() >= 0.5 * (1.0 - progress):
        return position
    dim = rng.randrange(len(bounds))
    lower, upper = bounds[dim]
    # Coello et al., Fig. 5. The application prespecifies a separate hit gate.
    radius = (upper - lower) * (1.0 - progress) ** (5.0 / 0.5)
    values = list(position)
    values[dim] = rng.uniform(max(lower, position[dim] - radius),
                              min(upper, position[dim] + radius))
    return tuple(values)


def _coello_update(particle, velocity, best, leader, bounds, progress, rng):
    inertia = 0.9 - 0.5 * progress
    moved, speed = [], []
    for x, v, p, g, (lo, hi) in zip(particle.genes, velocity, best.genes, leader.genes, bounds):
        v_next = inertia * v + rng.random() * (p - x) + rng.random() * (g - x)
        new_x = x + v_next
        if new_x < lo or new_x > hi:
            new_x = min(hi, max(lo, new_x))
            v_next = -v_next
        moved.append(new_x)
        speed.append(v_next)
    return _coello_mutate(tuple(moved), bounds, progress, rng), tuple(speed)


def _coello(scene, rng, evaluate, remaining, check, serial, members=None):
    size = 60
    bounds = _bounds(scene)
    population = []
    archive = []
    for i in range(min(size, remaining()) if members is None else size):
        if members is None:
            check()
            p = _score(_draw(bounds, rng), scene, evaluate, "initialization", serial)
        else:
            genes, receipt = members[i]
            p = _scored_candidate(genes, receipt, scene, serial)
        population.append(p)
        archive = _archive_insert(archive, p, rng)
    best = population.copy()
    velocities = [(0.0,) * len(bounds)] * len(population)
    batches = []
    progress_steps = 7 if members is None else max(1, math.ceil(remaining() / size) - 1)
    while remaining():
        planned = min(size, remaining())
        progress = len(batches) / progress_steps
        if archive:
            cells = list(_grid(archive).values())
            weights = [1.0 / len(indices) for indices in cells]
        else:
            available = {p.outcome.birth_id: p for p in population + best}
            cv = min(p.outcome.CV for p in available.values())
            leaders = [p for p in available.values() if p.outcome.CV == cv]
        for i in range(planned):
            check()
            if archive:
                leader = archive[rng.choice(rng.choices(cells, weights=weights)[0])]
            else:
                leader = rng.choice(leaders)
            genes, velocities[i] = _coello_update(
                population[i], velocities[i], best[i], leader, bounds, progress, rng)
            population[i] = _score(genes, scene, evaluate, "search", serial)
        for i in range(planned):
            p = population[i]
            archive = _archive_insert(archive, p, rng)
            if _pareto(p, best[i]) or (not _pareto(best[i], p) and rng.random() < 0.5):
                best[i] = p
        batches.append(planned)
    return _batch_report(batches, size)


def _root_connected(genes, scene):
    nodes = [scene.root] + [genes[i:i + 3] for i in range(0, len(genes), 3)]
    remaining = set(range(1, len(nodes)))
    reached = [0]
    threshold = scene.Rc + scene.tau_dist
    while reached and remaining:
        src = nodes[reached.pop()]
        neighbors = {i for i in remaining if euclidean(src, nodes[i]) <= threshold}
        remaining.difference_update(neighbors)
        reached.extend(neighbors)
    return not remaining


def _sample_connected(scene, rng, check):
    """Random root-connected AMN with no evaluator or module-specific repair."""
    bounds = _bounds(scene, bits=False)[:3]
    connected = [scene.root]
    radius = scene.Rc + scene.tau_dist
    for _ in range(scene.m):
        anchor = rng.choice(connected)
        # Uniform samples in the intersection of a radius ball and the box.
        local = tuple((max(lo, x - radius), min(hi, x + radius))
                      for x, (lo, hi) in zip(anchor, bounds))
        if any(lo > hi for lo, hi in local):
            raise ValueError("The connected initialization ball misses the hover box")
        while True:
            check()
            point = _draw(local, rng)
            if euclidean(anchor, point) <= radius:
                connected.append(point)
                break
    return tuple(x for point in connected[1:] for x in point)


def _harmony(population, bounds, rng):
    # Geem et al.'s neighboring-pitch operation, using the observed memory
    # values as the ordered pitches for each continuous coordinate.
    pitches = [sorted({genes[i] for genes, _ in population}) for i in range(len(bounds))]
    candidate = []
    for i, (lo, hi) in enumerate(bounds):
        if rng.random() >= 0.90:
            candidate.append(rng.uniform(lo, hi))
            continue
        chosen = rng.choice(population)[0][i]
        if rng.random() < 0.30 and len(pitches[i]) > 1:
            index = bisect_left(pitches[i], chosen)
            adjacent = pitches[i][max(0, index - 1):index] + pitches[i][index + 1:index + 2]
            chosen = rng.choice(adjacent)
        candidate.append(chosen)
    return tuple(candidate)


def _wave_break(genes, dim, bounds, rng):
    lo, hi = bounds[dim]
    new = list(genes)
    new[dim] = min(hi, max(lo, genes[dim] + rng.gauss(0.0, 1.0) * 0.001 * (hi - lo)))
    return tuple(new)


def _wave_refract(genes, best, bounds, rng):
    return tuple(min(hi, max(lo, rng.gauss(0.5 * (x + g), 0.5 * abs(x - g))))
                 for x, g, (lo, hi) in zip(genes, best, bounds))


def _hwwo(scene, rng, evaluate, remaining, check, metadata, members=None):
    size, wave_height = 40, 5
    bounds = _bounds(scene, bits=False)
    temperature = 1.0
    failures = metadata["prescreen_rejections"]
    prescreen_wall = metadata["prescreen_wall_s"]
    batches = []

    def score(generate, purpose):
        begin = time.monotonic()
        try:
            while True:
                check()
                genes = generate()
                if _root_connected(genes, scene):
                    break
                failures[purpose] = failures.get(purpose, 0) + 1
        finally:
            prescreen_wall[purpose] = prescreen_wall.get(purpose, 0.0) + time.monotonic() - begin
        receipt = _send(genes, scene, evaluate, purpose, bits=False)
        return rated(genes, receipt)

    def rated(genes, receipt):
        if receipt["status"] == "feasible_G":
            k = receipt["values"]["K"]
            if type(k) is not int or not 1 <= k <= scene.N:
                raise ValueError("Invalid certified count")
            return genes, k / scene.N
        if receipt["status"] != "violation":
            raise ValueError("Unexpected formal receipt status")
        values = receipt["violation_feedback"]["values"]
        return genes, -cv_from_feedback(values, 3 * scene.m + scene.m * (scene.m - 1) // 2 + 1)

    if members is None:
        population = [score(lambda: _sample_connected(scene, rng, check), "initialization")
                      for _ in range(min(size, remaining()))]
    else:
        population = [rated(genes, receipt) for genes, receipt in members]
    if not population:
        return {"completed_rounds": 0, "last_batch_evaluations": 0, **metadata}
    best = max(population, key=lambda p: p[1])
    height = [wave_height] * len(population)
    rounds = 0
    while remaining():
        at_start = remaining()
        complete = True
        for i in range(size):
            if not remaining():
                complete = False
                break
            trial = score(lambda: _harmony(population, bounds, rng), "search:hwwo-harmony")
            current = population[i]
            if trial[1] > current[1]:
                if trial[1] > best[1]:
                    base = trial[0]
                    axes = rng.sample(range(len(bounds)), rng.randint(1, min(8, len(bounds))))
                    for axis in axes:
                        if not remaining():
                            complete = False
                            break
                        broken = score(lambda: _wave_break(base, axis, bounds, rng), "search:hwwo-break")
                        if broken[1] > trial[1]:
                            trial = broken
                    best = trial
                population[i] = trial
                height[i] = wave_height
                if not complete:
                    break
                continue
            height[i] -= 1
            if height[i] != 0:
                continue
            if not remaining():
                complete = False
                break
            refracted = score(lambda: _wave_refract(current[0], best[0], bounds, rng),
                              "search:hwwo-refraction")
            delta = refracted[1] - current[1]
            same_status = (current[1] > 0.0) == (refracted[1] > 0.0)
            if delta > 0.0 or (same_status and rng.random() <= math.exp(delta / temperature)):
                population[i] = refracted
            # Section 4.6 updates the global anchor in the harmony branch.
            # Reset after refraction to keep a rejected wave eligible later.
            height[i] = wave_height
        batches.append(at_start - remaining())
        if not complete:
            break
        rounds += 1
        temperature *= 0.95
    return {
        "completed_rounds": rounds,
        "last_batch_evaluations": batches[-1] if batches else 0,
        "batch_evaluations": batches,
        **metadata,
    }


def run(method, scene, seed, evaluate, remaining, check, *, common_start=None):
    """Evaluate strictly through the batch's formal callback."""
    rng = random.Random(seed)
    members = None
    if common_start is not None:
        encoding = {"nsga2": "binary", "gde3": "continuous", "coello-mopso": "continuous",
                    "hwwo-hsa": "xyz"}[method]
        members = _common_members(common_start, scene, 40 if method == "hwwo-hsa" else 60,
                                  seed, encoding)
    if method in {"nsga2", "gde3"}:
        return _evolution(method, scene, rng, evaluate, remaining, check, count(), members)
    if method == "coello-mopso":
        return _coello(scene, rng, evaluate, remaining, check, count(), members)
    if method == "hwwo-hsa":
        metadata = {"prescreen_rejections": {}, "prescreen_wall_s": {}}
        try:
            return _hwwo(scene, rng, evaluate, remaining, check, metadata, members)
        except Exception as error:
            error.adapter_metadata = metadata
            raise
    raise ValueError(f"Unknown external method: {method}")
