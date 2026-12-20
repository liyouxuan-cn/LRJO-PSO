"""Entry-local precheck, scoring, and candidate selection for L2 v3.1."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from base64 import b64encode
from hashlib import sha256
from struct import pack
import math
import time

from .auxiliary import exact_token
from .geometry import distance, finite_point, hover_legal
from .ledger import IdentityConflict
from .model import content_key, position_order
from .network import communication, maximum_cardinality_flow, snr_eligibility


class AuxLedger:
    """JSON-safe auxiliary work counters, with a new session on reattachment.

    Section times exclude nested measurements. ``included_scopes`` shows
    which sections were measured inside another section. Summing the section
    times therefore counts each measured interval once. ``calls`` counts
    measured blocks, including repeated visits to a section.
    """

    def __init__(self, state=None):
        self.state = {} if state is None else state
        sessions = self.state.setdefault("sessions", [])
        self._sections = {}
        sessions.append({"session": len(sessions) + 1, "sections": self._sections})
        self._stack = []

    def _section(self, scope):
        return self._sections.setdefault(scope, {
            "candidate_keys": {}, "distinct_candidates": 0, "scoring_submissions": 0, "calls": 0,
            "eligibility_calls": 0, "flow_calls": 0, "cache_hits": 0,
            "cpu_s": 0.0, "wall_s": 0.0, "included_scopes": [],
        })

    def count(self, scope, metric, amount=1):
        section = self._section(scope)
        section[metric] = section.get(metric, 0) + amount

    def observe(self, scope, key):
        section = self._section(scope)
        section["candidate_keys"][key] = True
        section["distinct_candidates"] = len(section["candidate_keys"])

    @contextmanager
    def measure(self, scope, *, key=None):
        section = self._section(scope)
        section["calls"] += 1
        if key is not None:
            self.observe(scope, key)
        if self._stack and scope != self._stack[-1]["scope"]:
            children = self._section(self._stack[-1]["scope"])["included_scopes"]
            if scope not in children:
                children.append(scope)
        frame = {"scope": scope, "cpu_s": 0.0, "wall_s": 0.0}
        self._stack.append(frame)
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        try:
            yield
        finally:
            elapsed = {"cpu_s": time.process_time() - cpu_start,
                       "wall_s": time.perf_counter() - wall_start}
            self._stack.pop()
            for metric, seconds in elapsed.items():
                section[metric] += max(0.0, seconds - frame[metric])
                if self._stack:
                    self._stack[-1][metric] += seconds

    def snapshot(self):
        sessions = deepcopy(self.state["sessions"])
        totals = {}
        distinct = {}
        for session in sessions:
            for scope, section in session["sections"].items():
                distinct.setdefault(scope, set()).update(section.pop("candidate_keys"))
                total = totals.setdefault(scope, {"included_scopes": []})
                for nested in section["included_scopes"]:
                    if nested not in total["included_scopes"]:
                        total["included_scopes"].append(nested)
                for key, value in section.items():
                    if key != "included_scopes" and key != "distinct_candidates":
                        total[key] = total.get(key, 0) + value
        for scope, keys in distinct.items():
            totals[scope]["distinct_candidates"] = len(keys)
        return {"timing": "exclusive per scope", "sessions": sessions, "totals_by_scope": totals}


def _measure(ledger, scope, *, key=None):
    return ledger.measure(scope, key=key) if ledger is not None else nullcontext()


class EntryHoverChecks:
    """Reuse a completed hover predicate for exact coordinates in one v3 entry."""

    def __init__(self, scene):
        self._scene = scene
        self._geometry = self._geometry_inputs(scene)
        self._results = {}

    @staticmethod
    def _geometry_inputs(scene):
        # Scene and the repair projection use immutable bounds and obstacle boxes.
        return scene.bounds, scene.z_min, scene.z_max, scene.tau_geom, scene.obstacles

    def invalid_slots(self, scene, positions, order, ledger, scope):
        reuse = scene is self._scene and self._geometry_inputs(scene) == self._geometry
        invalid = []
        for slot in order:
            point = positions[slot]
            # Use the geometry predicate's own input conversion before lookup.
            # Binary64 bytes distinguish even the two signs of zero.
            key = pack(">3d", *finite_point(point)) if reuse else None
            legal = self._results.get(key) if reuse else None
            if legal is None:
                if ledger is not None:
                    ledger.count(scope, "hover_predicate_calls")
                legal = hover_legal(scene, point)
                if reuse:
                    self._results[key] = legal
            elif ledger is not None:
                ledger.count(scope, "cache_hits")
            if not legal:
                invalid.append(slot)
        return invalid


def common_precheck(scene, u, positions, *, query_path, ledger=None,
                    scope="precheck", check_work=None, key=None, collect_tie_inputs=False,
                    hover_checks=None, communication_query=None):
    """Check physical prerequisites in order, preserving incomplete queries.

    ``query_path`` returns an endpoint payload, optionally paired with a cache
    hit flag. The caller provides the correct entry's navigation and deadline.
    """
    stage, subjects = "hover", []
    check = check_work if check_work is not None else lambda: None

    def result(status, slots=(), *, reason=None, valid=()):
        if ledger is not None:
            ledger.count(scope, status)
        return {"status": status, "step": stage, "slots": list(slots),
                "valid_slots": list(valid), "reason": reason}

    try:
        with _measure(ledger, scope, key=key):
            hover_scope = f"{scope}.hover"
            with _measure(ledger, hover_scope, key=key):
                check()
                order = position_order(scene, u, positions)
                if hover_checks is None:
                    invalid = [slot for slot in order if not hover_legal(scene, positions[slot])]
                else:
                    invalid = hover_checks.invalid_slots(scene, positions, order, ledger, hover_scope)
                if invalid:
                    return result("failed", invalid, reason="hover_out_of_S")

            stage = "separation"
            with _measure(ledger, f"{scope}.separation", key=key):
                check()
                build_network = communication if communication_query is None else communication_query
                comm = build_network(scene, positions, order)
                minimum = scene.d_safe - scene.tau_dist
                for i, slot in enumerate(order, start=1):
                    for j in range(i + 1, len(comm.node_order)):
                        if comm.distances[i][j] < minimum:
                            return result("failed", (slot, comm.node_order[j]),
                                          reason="separation_violation")

            stage = "path"
            path_scope = f"{scope}.path"
            path_costs = []
            with _measure(ledger, path_scope, key=key):
                for slot in order:
                    subjects = [slot]
                    check()
                    if ledger is not None:
                        ledger.count(path_scope, "path_queries")
                    response = query_path(positions[slot])
                    payload, hit = response if isinstance(response, tuple) else (response, False)
                    if hit and ledger is not None:
                        ledger.count(path_scope, "cache_hits")
                    if payload["reachable"] is not True:
                        return result("failed", subjects, reason="path_unreachable")
                    if collect_tie_inputs:
                        path_costs.append(payload["E_vis"])

            stage, subjects = "network", []
            with _measure(ledger, f"{scope}.network", key=key):
                check()
                if comm.disconnected or comm.over_hop:
                    reason = "disconnected" if comm.disconnected else "hop_limit_exceeded"
                    if comm.disconnected and comm.over_hop:
                        reason = "disconnected_and_hop_limit_exceeded"
                    return result("failed", sorted((*comm.disconnected, *comm.over_hop)),
                                  reason=reason)
                passed = result("passed", valid=comm.valid_slots)
                if collect_tie_inputs:
                    # A completed legal precheck has all active slots in the
                    # same position_order used by formal L3's compensated sum.
                    passed["tie_inputs"] = (path_costs, [comm.depth[s] for s in comm.valid_slots])
                return passed
    except TimeoutError as exc:
        return result("incomplete", subjects, reason=str(exc))


class AuxScorer:
    """Trusted host-side scorer bound to one unmodified evaluator identity."""

    def __init__(self, evaluator, evaluation_identity, *, ledger=None, scope="score",
                 reference_k=None, service_graphs=None):
        self.evaluator = evaluator
        self.scene = evaluator.scene
        self.navigation = evaluator.navigation
        self.evaluation_identity = evaluation_identity
        self._token = exact_token(evaluator.identity)
        self.ledger = ledger
        self.scope = scope
        self._cache = {}
        self.reference_k = reference_k
        self._tie_facts = {}
        self._service_graphs = {} if service_graphs is None else service_graphs
        self._check_identity()

    def _check_identity(self):
        if (self.evaluator.scene is not self.scene or self.evaluator.navigation is not self.navigation
                or exact_token(self.evaluator.identity) != self._token
                or exact_token(self.evaluation_identity) != self._token):
            raise IdentityConflict("Auxiliary scoring no longer matches the frozen evaluation identity")

    def eligibility(self, positions, slots, *, scope):
        self._check_identity()
        with _measure(self.ledger, scope):
            if self.ledger is not None:
                self.ledger.count(scope, "eligibility_calls")
            return snr_eligibility(self.scene, positions, slots,
                                   self.scene.gamma_min - self.scene.tau_snr)

    def flow(self, rows, slots, *, scope):
        self._check_identity()
        with _measure(self.ledger, scope):
            kept = tuple(row for row in rows if any(row))
            if self.ledger is not None:
                self.ledger.count(scope, "flow_calls")
            return maximum_cardinality_flow(kept, (0,) * len(slots), self.scene.Q)

    def score(self, u, positions, precheck, *, key=None):
        self._check_identity()
        if precheck["status"] != "passed":
            raise ValueError("Auxiliary scoring requires a completed, passed precheck")
        key = content_key(self.scene, u, positions) if key is None else key
        cache_key = (key, self._token)
        with _measure(self.ledger, self.scope, key=key):
            if self.ledger is not None:
                self.ledger.count(self.scope, "scoring_submissions")
            if cache_key in self._cache:
                if self.ledger is not None:
                    self.ledger.count(self.scope, "cache_hits")
                return self._cache[cache_key]
            slots = tuple(precheck["valid_slots"])
            rows = self.eligibility(positions, slots, scope=self.scope)
            value = self.flow(rows, slots, scope=self.scope)
            if (self.reference_k is not None and value > self.reference_k
                    and "tie_inputs" in precheck):
                with _measure(self.ledger, self.scope + ".tie_facts"):
                    self._tie_facts[key] = self._service_graph_and_cost(
                        slots, rows, *precheck["tie_inputs"])
            self._cache[cache_key] = value
            return value

    def _service_graph_and_cost(self, slots, rows, path_costs, depths):
        import numpy as np
        from .evaluator import kahan

        # Slot IDs, BFS depths and every user eligibility bit define the
        # complete fixed-K hop problem. Keep customer-level data at the host.
        permutation = sorted(range(len(slots)), key=slots.__getitem__)
        header = ",".join(f"{slots[i]}/{depths[i]}" for i in permutation)
        matrix = np.asarray(rows, dtype=np.bool_)[:, permutation]
        packed = header.encode("ascii") + b":" + np.packbits(matrix).tobytes()
        graph_id = sha256(packed).hexdigest()
        encoded = b64encode(packed).decode("ascii")
        if self._service_graphs.setdefault(graph_id, encoded) != encoded:
            raise IdentityConflict("Two distinct service graphs have the same tie identifier")
        energy = kahan(self.scene.start_cost + cost for cost in path_costs)
        return {"graph_id": graph_id, "deployment_cost": energy}

    def inventory_score(self, u, positions, precheck, *, key):
        value = self.score(u, positions, precheck, key=key)
        precheck.pop("tie_inputs", None)
        return value, self._tie_facts.get(key)


class PendingSet:
    """Persisted, deduplicated inventory independent of formal launch."""

    def __init__(self, scene, reference, R, delta_move, *, state=None):
        self.scene = scene
        self.reference = reference
        self.R = R
        self.delta_move = delta_move
        self.state = {} if state is None else state
        if "accepted" not in self.state:
            self.state["equal_service_cost_ties"] = True
        self.cost_ties = self.state.get("equal_service_cost_ties", False)
        self._accepted = self.state.setdefault("accepted", {})
        self._rejected = self.state.setdefault("rejected", {})
        self._discarded = self.state.setdefault("discarded", {})
        self._update_best()

    def _update_best(self):
        self._best = min(self._accepted.values(), key=lambda item: item["rank"], default=None)

    @property
    def best_score(self):
        return -math.inf if self._best is None else self._best["K_hat"]

    @property
    def best_key(self):
        return None if self._best is None else self._best["content_key"]

    def can_expand(self, upper):
        return upper > self.R and upper >= self.best_score

    def has_seen(self, key):
        return key in self._accepted or key in self._rejected or key in self._discarded

    def offer(self, candidate, K_hat, *, key=None, tie_facts=None):
        u, positions = candidate["u"], candidate["positions"]
        if tuple(u) != tuple(self.reference["u"]):
            raise ValueError("Pending candidates must use the entry's enabled slots")
        key = content_key(self.scene, u, positions) if key is None else key
        if self.has_seen(key):
            return "duplicate"
        score = {"content_key": key, "K_hat": K_hat, "R": self.R}
        if K_hat <= self.R:
            self._rejected[key] = {**score, "reason": "score_not_above_reference"}
            return "rejected"
        moves = [distance(self.reference["positions"][slot], positions[slot])
                 for slot, enabled in enumerate(u) if enabled]
        rank = [-K_hat, sum(move > self.delta_move for move in moves), sum(moves), key]
        sealed = {**deepcopy(candidate), **score, "rank": rank}
        if self.cost_ties and tie_facts is not None:
            sealed["tie_facts"] = dict(tie_facts)
        self._accepted[key] = sealed
        if self._best is None or rank < self._best["rank"]:
            self._best = sealed
        return "accepted"

    def best(self):
        leader = self._best
        if leader is None or not self.cost_ties or "tie_facts" not in leader:
            return deepcopy(leader)
        facts = leader["tie_facts"]
        # Only compare with the original full-key winner's own service graph.
        # Within the minimum's Pareto tolerance keep the original movement key.
        cohort = [row for row in self._accepted.values()
                  if row["K_hat"] == leader["K_hat"] and "tie_facts" in row
                  and row["tie_facts"]["graph_id"] == facts["graph_id"]]
        minimum = min(row["tie_facts"]["deployment_cost"] for row in cohort)
        def strictly_lower(a, b):
            return a < b - 1e-9 * max(1.0, abs(a), abs(b))
        if not strictly_lower(minimum, facts["deployment_cost"]):
            return deepcopy(leader)
        selected = min((row for row in cohort
                        if strictly_lower(row["tie_facts"]["deployment_cost"], facts["deployment_cost"])
                        and not strictly_lower(minimum, row["tie_facts"]["deployment_cost"])),
                       key=lambda row: row["rank"])
        return {**deepcopy(selected), "original_rank_winner": leader["content_key"],
                "original_rank_winner_cost": facts["deployment_cost"]}

    def discard(self, key):
        candidate = self._accepted.pop(key, None)
        if candidate is not None:
            self._discarded[key] = candidate
            if candidate is self._best:
                self._update_best()
