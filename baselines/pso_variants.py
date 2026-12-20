"""Four preregistered single-objective PSO adapters for the 500-FE study.

The runner owns the call ledger, receipt publication, and resource cutoffs. All
objectives consumed here come from that runner's original L3 receipts.
"""

from collections import deque
from math import ceil, cos, exp, expm1, log10, pi, sin, sqrt

import numpy as np

from baselines.multiobjective import _common_members
from uav_research.model import canonical_request
from uav_research.nsga2 import outcome_from_evaluation


class Swarm:
    def __init__(self, scene, seed, evaluate, remaining, check, size, init_mode,
                 common_start=None, progress_fn=None):
        self.scene = scene
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.evaluate = evaluate
        self.remaining = remaining
        self.check = check
        self.size = size
        self.progress_fn = progress_fn
        self.search_budget = remaining() if common_start is not None else remaining() - size
        self.lower = np.tile((0.0, *scene.hover_lower), scene.m)
        self.upper = np.tile((1.0, *scene.hover_upper), scene.m)
        self.span = self.upper - self.lower
        self.feedback_length = 3 * scene.m + scene.m * (scene.m - 1) // 2 + 1
        self.user_count = len(scene.users)
        shape = (size, len(self.lower))
        self.start_receipts = None
        if common_start is not None:
            members = _common_members(common_start, scene, size, seed, "continuous")
            self.x = np.array([genes for genes, _ in members], dtype=float)
            self.start_receipts = [receipt for _, receipt in members]
        elif init_mode == "cubic":
            unit = np.empty(shape)
            state = np.maximum(self.rng.random(len(self.lower)), np.finfo(float).tiny)
            for row in unit:
                state = _cubic_step(state)
                row[:] = state
            self.x = self.lower + self.span * unit
        else:
            unit = self.rng.random(shape)
            self.x = self.lower + self.span * unit
        self.v = np.zeros_like(self.x)
        self.score = [(2, float("inf"))] * size
        self.personal_score = self.score.copy()
        self.personal = self.x.copy()
        self.best_score = self.score[0]
        self.best = None
        self.native_counts = {}
        self.move_counts = {}
        self.completed_rounds = 0
        self.final_partial_count = 0
        self.final_partial_batch = None

    def submit(self, position, purpose):
        if self.remaining() <= 0:
            raise RuntimeError("external adapter attempted to exceed the FE budget")
        self.check()
        rows = position.reshape(self.scene.m, 4)
        enabled = [int(value >= 0.5) for value in rows[:, 0]]
        request = canonical_request(self.scene, enabled, rows[:, 1:].tolist())
        receipt = self.evaluate(request["u"], request["positions"], purpose)
        self.native_counts[purpose] = self.native_counts.get(purpose, 0) + 1
        return self.rate(receipt)

    def rate(self, receipt):
        feedback = (receipt.get("violation_feedback") or {}).get("values")
        outcome = outcome_from_evaluation(receipt, feedback, 0, self.feedback_length)
        if outcome.feasible:
            return 0, self.user_count - outcome.K
        return 1, self.user_count + outcome.CV

    def evaluate_initial(self):
        if self.start_receipts is not None:
            for i, receipt in enumerate(self.start_receipts):
                self.score[i] = self.rate(receipt)
                self.refresh_personal(i)
            return True
        for i in range(min(self.size, self.remaining())):
            self.score[i] = self.submit(self.x[i], "initialization")
            self.refresh_personal(i)
        return self.native_counts.get("initialization", 0) == self.size

    def refresh_personal(self, i):
        if self.score[i] < self.personal_score[i]:
            self.personal_score[i] = self.score[i]
            self.personal[i] = self.x[i]
        if self.personal_score[i] < self.best_score:
            self.best_score = self.personal_score[i]
            self.best = self.personal[i].copy()

    def record_partial(self, purpose, count):
        self.final_partial_batch = purpose
        self.final_partial_count = count

    def record_move(self, name):
        self.move_counts[name] = self.move_counts.get(name, 0) + 1

    def record(self, configuration):
        return {
            "configuration": configuration,
            "initial_evaluations": self.native_counts.get("initialization", 0),
            "completed_rounds": self.completed_rounds,
            "final_partial_batch": self.final_partial_batch,
            "final_partial_count": self.final_partial_count,
            "native_evaluations": self.native_counts,
            "native_moves_completed": self.move_counts,
        }


def _cubic_step(values):
    return 2.59 * values * (1.0 - values**2)


def _pso_velocity(x, velocity, personal, best, weight, factors, c1, c2):
    cognitive, social = factors
    return weight * velocity + c1 * cognitive * (personal - x) + c2 * social * (best - x)


def _iw_pso(swarm):
    if not swarm.evaluate_initial():
        return
    n_batches = ceil(swarm.search_budget / swarm.size)
    for batch in range(n_batches):
        if swarm.remaining() <= 0:
            break
        progress = swarm.progress_fn() if swarm.progress_fn is not None else batch / n_batches
        weight = 0.9 - 0.5 * progress
        count = min(swarm.size, swarm.remaining())
        generation_best = swarm.best.copy()
        for i in range(count):
            swarm.v[i] = _pso_velocity(swarm.x[i], swarm.v[i], swarm.personal[i],
                                       generation_best, weight, swarm.rng.random(2), 1.7, 1.7)
            swarm.x[i] = np.clip(swarm.x[i] + swarm.v[i], swarm.lower, swarm.upper)
            swarm.score[i] = swarm.submit(swarm.x[i], "search")
            swarm.refresh_personal(i)
        if count == swarm.size:
            swarm.completed_rounds += 1
        else:
            swarm.record_partial("search", count)


def _sampled_guide(personal, scores, first, second):
    winner = first if scores[first] <= scores[second] else second
    return np.stack([personal[winner] if scores[winner] < score else personal[i]
                     for i, score in enumerate(scores)])


def _liu_mpso(swarm):
    rng = swarm.rng
    logistic_state = rng.random()
    limit = 0.5 * swarm.span
    swarm.v = rng.uniform(-limit, limit, swarm.x.shape)
    if not swarm.evaluate_initial():
        return
    # Author's t=1 is the already evaluated initial population. Each later
    # fully completed generation consumes P ordinary calls plus one replacement.
    total_iterations = 1 + ceil(swarm.search_budget / (swarm.size + 1))
    for iteration in range(2, total_iterations + 1):
        if swarm.remaining() <= 0:
            break
        logistic_state = 4 * logistic_state * (1 - logistic_state)
        progress = swarm.progress_fn() if swarm.progress_fn is not None else iteration / total_iterations
        weight = 0.4 * logistic_state + (0.9 - 0.4) * progress
        first, second = rng.choice(swarm.size, 2, replace=False)
        guides = _sampled_guide(swarm.personal, swarm.personal_score, first, second)
        personal_mean = swarm.personal.mean(axis=0)
        candidate_velocity = (weight * swarm.v
                              + 2 * rng.random(swarm.x.shape) * (guides - swarm.x)
                              + 2 * rng.random(swarm.x.shape) * (personal_mean - swarm.x))
        np.clip(candidate_velocity, -limit, limit, out=candidate_velocity)
        count = min(swarm.size, swarm.remaining())
        generation_best = swarm.best.copy()
        fitness = np.array([score[1] for score in swarm.score])
        # Compare the same exponential ratio in log space so that U-scale
        # objectives do not overflow. Random zero corresponds to log(0)=-inf.
        with np.errstate(divide="ignore"):
            use_weighted_step = fitness[:count] - fitness.mean() > np.log(rng.random(count))
        for i in range(count):
            position = swarm.x[i] + candidate_velocity[i]
            if use_weighted_step[i]:
                position = weight * swarm.x[i] + (1 - weight) * candidate_velocity[i] + generation_best
            swarm.v[i] = candidate_velocity[i]
            swarm.x[i] = np.clip(position, swarm.lower, swarm.upper)
            swarm.score[i] = swarm.submit(swarm.x[i], "search")
        if count < swarm.size or swarm.remaining() == 0:
            swarm.record_partial("liu-mpso-ordinary", count)
            return
        worst = max(range(swarm.size), key=swarm.score.__getitem__)
        other = [i for i in range(swarm.size) if i != worst]
        first, second = rng.choice(other, 2, replace=False)
        replacement = generation_best + rng.random() * (swarm.personal[second] - swarm.personal[first])
        replacement = np.clip(replacement, swarm.lower, swarm.upper)
        rating = swarm.submit(replacement, "liumpso_tail_replacement")
        if rating < swarm.score[worst]:
            swarm.x[worst] = replacement
            swarm.score[worst] = rating
            swarm.record_move("liu-tail-replacement-accepted")
        for i in range(swarm.size):
            swarm.refresh_personal(i)
        swarm.completed_rounds += 1


def _forgetting_guide(memory, position, score):
    """Choose before deleting the oldest row, as in the author's update."""
    if memory:
        old_score, old_position = min(memory, key=lambda row: row[0])
        guide = position if score < old_score else old_position
    else:
        guide = position
    memory.append((score, position.copy()))
    return guide.copy()


def _afmpso(swarm):
    # Author uses uniform velocity +/-1 on the width-200 CEC box. Scale
    # that initial fraction to each registered physical or activation axis.
    swarm.v = swarm.rng.uniform(-1, 1, swarm.x.shape) * swarm.span / 200.0
    if not swarm.evaluate_initial():
        return
    guides = swarm.x.copy()
    memories = [deque(maxlen=25) for _ in range(swarm.size)]
    batch = 0
    while swarm.remaining():
        ranking = sorted(range(swarm.size), key=swarm.score.__getitem__)
        elite_count = max(1, swarm.size // (batch + 1))
        centroid = swarm.x[ranking[:elite_count]].mean(axis=0)
        weight = 2.0 / (batch + 1)
        generation_best = swarm.best.copy()
        count = min(swarm.size, swarm.remaining())
        for i in range(count):
            r1, r2, r3 = swarm.rng.random(3)
            swarm.v[i] = (_pso_velocity(swarm.x[i], swarm.v[i], guides[i],
                                        generation_best, weight, (r1, r2), 2, 2)
                          + r3 * (centroid - swarm.x[i]))
            position = swarm.x[i] + swarm.v[i]
            # The author draws one re-entry value per side. The uniform
            # fraction is mapped to each affected axis's own bounds.
            low_draw, high_draw = swarm.rng.random(2)
            position = np.where(position < swarm.lower, swarm.lower + low_draw * swarm.span, position)
            position = np.where(position > swarm.upper, swarm.lower + high_draw * swarm.span, position)
            swarm.x[i] = position
            swarm.score[i] = swarm.submit(position, "search")
            guides[i] = _forgetting_guide(memories[i], position, swarm.score[i])
            swarm.refresh_personal(i)
        if count == swarm.size:
            swarm.completed_rounds += 1
        else:
            swarm.record_partial("search", count)
        batch += 1


def _sao_factors(progress):
    learning = sin(3 * pi * progress) + cos(3 * pi * progress) + 3
    contraction = 2 / (2 + log10(learning) + abs(1 - sqrt(learning) / 2))
    inertia = 0.3 * sin(2 * pi * progress) + 0.6
    speed_fraction = 1 - log10(1 + 8 * progress)
    melting = (0.35 + 0.25 * expm1(progress) / expm1(1)) * exp(-progress)
    return contraction, inertia, speed_fraction, melting


def _sao_guides(swarm):
    rank = sorted(range(swarm.size), key=swarm.score.__getitem__)
    centroid = swarm.x.mean(axis=0)
    elite = np.stack((swarm.best, swarm.x[rank[1]], swarm.x[rank[2]],
                     swarm.x[rank[:swarm.size // 2]].mean(axis=0)))
    return swarm.best.copy(), centroid, elite


def _sao_snow_step(x, best, centroid, elite, brownian, r2):
    return elite + brownian * (r2 * (best - x) + (1 - r2) * (centroid - x))


def _sao_apply(swarm, members, particle_members, progress, *, melt=False):
    contraction, inertia, speed_fraction, melting = _sao_factors(progress)
    max_speed = 0.5 * swarm.span * speed_fraction
    best, centroid, elites = _sao_guides(swarm)
    rate = melting if melt else contraction
    count = min(len(members), swarm.remaining())
    for i in members[:count]:
        x = swarm.x[i]
        shape = x.shape
        rng = swarm.rng
        attraction = (swarm.personal[i] - x) + (best - x) + (best - swarm.personal[i])
        brownian = rng.standard_normal(shape)
        if melt or i in particle_members:
            inertia_multiplier = 1 if melt else brownian
            velocity = inertia_multiplier * inertia * swarm.v[i] + rate * rng.random() * attraction
            velocity = np.clip(velocity, -max_speed, max_speed)
            position = x + velocity
            if melt and rng.random() < 0.5:
                # Equation 4.10 substitutes the elite/snow position proposal.
                position = _sao_snow_step(x, best, centroid, elites[rng.integers(4)],
                                          brownian, rng.uniform(-1, 1))
                move = "sao-melt-snow"
            else:
                swarm.v[i] = velocity
                move = "sao-melt-velocity" if melt else "sao-particle"
        else:
            position = _sao_snow_step(x, best, centroid, elites[rng.integers(4)],
                                      brownian, rng.uniform(-1, 1))
            move = "sao-snow"
        swarm.x[i] = np.clip(position, swarm.lower, swarm.upper)
        swarm.score[i] = swarm.submit(swarm.x[i], "sao_melt" if melt else "search")
        swarm.record_move(move)
        swarm.refresh_personal(i)
    return count


def _sao_mpso(swarm):
    if not swarm.evaluate_initial():
        return
    particles = swarm.size // 2
    melted_rounds = 0
    while swarm.remaining():
        progress = (
            swarm.progress_fn()
            if swarm.progress_fn is not None
            else (swarm.search_budget - swarm.remaining()) / swarm.search_budget
        )
        order = swarm.rng.permutation(swarm.size)
        particle_ids = order[:particles]
        # Algorithm 2 increments Na and decrements Nb between the two update
        # passes. The migrating member keeps its already scored position.
        if particles < swarm.size:
            particles += 1
        snow_ids = np.sort(order[particles:])
        members = np.concatenate((particle_ids, snow_ids))
        count = _sao_apply(swarm, members, set(particle_ids), progress)
        if count < len(members):
            swarm.record_partial("sao-particle-or-snow", count)
            break
        if particles == swarm.size:
            all_members = np.arange(swarm.size)
            count = _sao_apply(swarm, all_members, set(), progress, melt=True)
            if count < swarm.size:
                swarm.record_partial("sao-melt", count)
                break
            melted_rounds += 1
        swarm.completed_rounds += 1
    return {"melting_batches_completed": melted_rounds}


CONFIGURATIONS = {
    "iw-pso": {"population": 40, "learning": [1.7, 1.7], "initial_velocity": "zero",
               "inertia": "0.9-0.5*t/T, t=0..T-1 including partial batch",
               "bounds": "clip"},
    "liu-mpso": {"population": 50, "learning": [2, 2], "initial_velocity": "uniform ±half-axis-span",
                 "max_velocity_fraction": 0.5, "bounds": "clip",
                 "inertia_endpoints": [0.9, 0.4], "source": "MPSO.m e16c9bc2"},
    "afmpso": {"population": 40, "learning": [2, 2, 1], "initial_velocity_fraction": 1 / 200,
               "bounds": "random re-entry, scalar uniform draw per side", "memory": 25,
               "inertia": "2/(t+1)", "source": "AFMPSO.py 58b2a09a"},
    "sao-mpso": {"population": 30, "cubic": 2.59, "initial_velocity": "zero",
                 "base_max_velocity_fraction": 0.5, "bounds": "clip",
                 "temperature": "exp(-q), inherited from original SAO",
                 "snow_weight": "uniform(-1,1)", "branch_policy": "per-particle",
                 "source": "Hu et al. §3.2, §4 and Algorithm 2"},
}
_KERNELS = {"iw-pso": _iw_pso, "liu-mpso": _liu_mpso, "afmpso": _afmpso, "sao-mpso": _sao_mpso}


def run(method, scene, seed, evaluate, remaining, check, *, common_start=None, progress_fn=None):
    configuration = CONFIGURATIONS[method]
    mode = "cubic" if method == "sao-mpso" else "uniform"
    swarm = Swarm(scene, seed, evaluate, remaining, check, configuration["population"],
                  mode, common_start, progress_fn=progress_fn)
    additional_record = _KERNELS[method](swarm)
    return swarm.record(configuration) | (additional_record or {})
