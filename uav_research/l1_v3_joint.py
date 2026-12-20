"""The v3.1 joint entry screens legal-layout moves before a single formal call."""
from __future__ import annotations

from math import dist
from struct import pack
from time import perf_counter

from .geometry import distance
from .l1_branch import _legal_points
from .l1_math import is_formal
from .l2_boundary import model_view
from .l2_reconnection import (
    _fixed_components, _signal_columns, _two_aircraft_capacity, _uncovered_sites,
    add_legal_sites,
)
from .l2_v3 import AuxLedger, AuxScorer, EntryHoverChecks, PendingSet, common_precheck
from .ledger import IdentityConflict, PendingWork
from .model import content_key, validate_candidate
from .network import ROOT, _communication_report, communication, euclidean


def _certified_sites(scene, history, run_id, prefix, check_work, aux, scope):
    sites = {}
    for record in history:
        check_work()
        if record["call_id"] >= prefix:
            continue
        aux.count(scope, "records_read")
        if record.get("run_id") == run_id and is_formal(record):
            add_legal_sites(scene, sites, record, before_call_id=prefix, run_id=run_id)
    aux.count(scope, "sites_registered", len(sites))
    return sites


def _point_bounds(fixed_service, fixed_mask, capacity, target_mask, bridge_mask=0):
    capacity_bound = (fixed_service + min(capacity, target_mask.bit_count())
                      + min(capacity, bridge_mask.bit_count()))
    # Each served user needs an eligible edge, even if the assignment changes.
    distinct_users = (fixed_mask | target_mask | bridge_mask).bit_count()
    return capacity_bound, min(capacity_bound, distinct_users)


class _SourceDistances:
    """Distances of one joint source, indexed by exact binary64 endpoints."""

    def __init__(self, source_report):
        self._index = {pack(">3d", *point): i for i, point in enumerate(source_report.node_positions)}
        self._distances = source_report.distances

    def _lookup(self, points):
        # Resolve each current endpoint once, after normal node validation.
        indices = [self._index.get(pack(">3d", *point)) for point in points]

        def distance_at(a, b):
            i, j = indices[a], indices[b]
            if i is not None and j is not None:
                return self._distances[i][j]
            return euclidean(points[a], points[b])

        return distance_at

    def communication(self, scene, positions, order):
        return _communication_report(scene, positions, order, source_lookup=self._lookup)


class _JointSearch:
    """Use the V1 geometric enumeration, ranking its local bridges before v3 gates."""

    def __init__(self, scene, source, sites, scorer, aux, check_work):
        self.scene, self.sites = scene, sites
        self.key_scene = model_view(scene)
        self.scorer, self.aux = scorer, aux
        self.check_work = check_work
        self.u = source["u"]
        self.positions = [tuple(point) for point in source["positions"]]
        self.order = tuple(i for i, enabled in enumerate(self.u) if enabled)
        self.base = communication(scene, self.positions, self.order)
        groups = source["receipt"]["certificates"]["flow"]["served_users"]
        self.assigned = {int(slot): sum(1 << user for user in users) for slot, users in groups.items()}
        self.served = sum(self.assigned.values())
        self.source_columns = dict(_signal_columns(scene, source["receipt"]))
        self.known_columns = {point: entry[0] for point, entry in sites.items()}
        self.known_columns.update({self.positions[i]: mask for i, mask in self.source_columns.items()})
        self.columns = self.known_columns.copy()
        self.fixed_support_cache = {}
        self.radius = scene.Rc + scene.tau_dist
        self.separation = scene.d_safe - scene.tau_dist
        self.original_slots = {self.positions[i]: i for i in self.order}

    def _add_columns(self, points, scope):
        points = sorted(set(points) - self.columns.keys())
        if points:
            self.check_work()
            rows = self.scorer.eligibility(points, tuple(range(len(points))), scope=scope)
            for index, point in enumerate(points):
                self.columns[point] = sum(1 << user for user, row in enumerate(rows) if row[index])

    def fixed_support(self, relay, helper, scope):
        fixed = tuple(i for i in self.order if i not in (relay, helper))
        if fixed in self.fixed_support_cache:
            self.aux.count(scope, "cache_hits")
            return self.fixed_support_cache[fixed]
        self.check_work()
        with self.aux.measure(scope + "/columns"):
            columns = tuple(self.source_columns[i] for i in fixed)
            fixed_mask = 0
            for column in columns:
                fixed_mask |= column
            rows = tuple(tuple(bool(column & (1 << user)) for column in columns)
                         for user in range(self.scene.N))
        support = self.scorer.flow(rows, fixed, scope=scope), fixed_mask
        self.fixed_support_cache[fixed] = support
        return support

    def moves(self, action, variant, scope):
        scene, positions = self.scene, self.positions
        metric = distance if action == "B" else dist
        spare = [i for i in self.order if not self.assigned[i]]
        if not spare:
            return
        if action == "B":
            by_point = {positions[i]: mask for i, mask in self.source_columns.items()}
            missing, points = _uncovered_sites(
                scene, self.base, positions, by_point, self.known_columns, variant)
            self._add_columns(points, scope + "/qualification")
            targets = [point for point in points if self.columns[point] & missing]
        else:
            targets = [point for point, entry in self.sites.items() if entry[0] & ~self.served]
        targets.sort(key=lambda point: (-(self.columns[point] & ~self.served).bit_count(), point))
        if not targets:
            return
        for relay in spare:
            self.check_work()
            kept = tuple(i for i in self.order if i != relay)
            after_removal = communication(scene, positions, kept)
            affected = sorted(after_removal.disconnected + after_removal.over_hop)
            if not affected:
                if action == "B":
                    for target in targets:
                        self.check_work()
                        self.aux.count(scope, "targets_considered")
                        if all(metric(target, positions[i]) >= self.separation for i in kept):
                            gain = min(scene.Q, (self.columns[target] & ~self.served).bit_count())
                            rank = (self.served.bit_count() + gain, self.served.bit_count(),
                                    -1, -metric(positions[relay], target))
                            yield relay, None, target, None, affected, rank
                continue
            self.aux.count(scope, "critical_zero_load_slots")
            helpers = sorted((i for i in self.base.adjacency[relay] if i != ROOT),
                             key=lambda i: (self.assigned[i].bit_count(), i))
            for helper in helpers:
                self.check_work()
                self.aux.count(scope, "local_pairs_visited")
                yield from self._pair_moves(relay, helper, targets, affected, metric, scope)

    def _pair_moves(self, relay, helper, targets, affected, metric, scope):
        scene, positions = self.scene, self.positions
        fixed = tuple(i for i in self.order if i not in (relay, helper))
        fixed_net = communication(scene, positions, fixed)
        upstream = [scene.root] + [positions[i] for i in fixed_net.valid_slots
                                  if fixed_net.depth[i] < scene.H - 1]
        stranded = fixed_net.disconnected + fixed_net.over_hop
        support = set(self.sites) | {positions[relay], positions[helper]}
        for anchor in upstream:
            for i in stranded:
                self.check_work()
                point = positions[i]
                if metric(anchor, point) <= 2 * self.radius:
                    midpoint = tuple((a + b) / 2 for a, b in zip(anchor, point, strict=True))
                    support.update(_legal_points(scene, midpoint))

        def fits(point):
            return (self.original_slots.get(point) not in fixed
                    and all(metric(point, positions[i]) >= self.separation for i in fixed))

        components = _fixed_components(fixed_net, positions, scene.root)
        all_connections = (1 << len(components)) - 1

        def connections(point):
            return sum(1 << i for i, group in enumerate(components)
                       if any(metric(point, anchor) <= self.radius for anchor in group))

        support = sorted(point for point in support
                         if metric(point, positions[helper]) <= self.radius and fits(point))
        self._add_columns(support, scope + "/qualification")
        bridges = [(point, connections(point)) for point in support]
        held = self.served & ~self.assigned[helper]
        n_held = held.bit_count()
        for target in targets:
            self.check_work()
            self.aux.count(scope, "targets_considered")
            if target == positions[relay] or not fits(target):
                continue
            target_users = self.columns[target] & ~held
            target_links = connections(target)
            ranked = []
            for bridge, bridge_links in bridges:
                self.check_work()
                self.aux.count(scope, "bridges_considered")
                if target_links | bridge_links != all_connections:
                    continue
                pair_distance = metric(target, bridge)
                if pair_distance < self.separation or (
                        not target_links & bridge_links and pair_distance > self.radius):
                    continue
                bridge_users = self.columns[bridge] & ~held
                lower = n_held + _two_aircraft_capacity(target_users, bridge_users, scene.Q)
                retained = n_held + _two_aircraft_capacity(
                    target_users & self.served, bridge_users & self.served, scene.Q)
                moved = 1 + int(bridge != positions[helper])
                displacement = metric(positions[relay], target) + metric(positions[helper], bridge)
                ranked.append(((lower, retained, -moved, -displacement), bridge))
            # Bridge lists start in point order. Sorting is stable on equal ranks.
            for rank, bridge in sorted(ranked, key=lambda entry: entry[0], reverse=True):
                yield relay, helper, target, bridge, affected, rank

    def layout(self, action, relay, helper, target, bridge, affected, rank, upper):
        trial = self.positions.copy()
        trial[relay] = target
        if helper is not None:
            trial[helper] = bridge
        return {
            "u": list(self.u), "positions": [list(point) for point in trial],
            "content_key": content_key(self.key_scene, self.u, trial),
            "v3_action": action, "gate_upper": upper, "lower_bound": rank[0], "retained_bound": rank[1],
            "released_relay": relay, "adjusted_neighbor": helper, "affected_if_only_removed": affected,
            "service_site_origin": list(self.sites[target][1:]) if action == "A" else None,
        }


def prepare_joint(run):
    from .l1 import JOINT_FORMAL_RESERVE_S

    job = run._joint_job()
    selection = job.setdefault("v3_selection", {"selected": 0, "launch_requested": 0, "started": 0})
    source = run._joint_source()
    R = job["source_K"]
    if not is_formal(source) or R != source["receipt"]["values"]["K"]:
        raise IdentityConflict("Joint entry does not match its certified source K")
    run._joint_time()
    seconds, fe = run._joint_budget()
    if (fe <= 0 or seconds <= JOINT_FORMAL_RESERVE_S) and "site_prefix_next_call_id" not in job:
        job.update(phase="returned", outcome="budget_not_admitted")
        return
    deadline = perf_counter() + seconds - JOINT_FORMAL_RESERVE_S
    scope = "joint"
    aux = AuxLedger(job.setdefault("v3_aux", {}))
    aux.state["sessions"][-1]["host_session"] = run._session
    classes = job.setdefault("v3_classes", {"A": {"state": "pending"}, "B": {"state": "pending"}})
    pending = PendingSet(run.scene, source, R, run.frozen_config["l2_V0"]["delta_move"],
                         state=job.setdefault("v3_pending", {}))
    if "site_prefix_next_call_id" not in job:
        job["site_prefix_next_call_id"] = run.state["next_call_id"]
        job["v3_evaluation_identity"] = dict(run.evaluator.identity)
        job["v3_enumeration_order"] = (
            "relay slots, helper load and slot, target new users and point, "
            "local bridges by descending V1 lower/retained bounds then movement and point")
        run._save("joint_site_prefix_frozen")

    def check_work():
        if fe <= 0 or perf_counter() >= deadline:
            raise TimeoutError("joint preparation ran out of screening allowance")

    graphs = job.setdefault("v3_tie_service_graphs", {})
    scorer = AuxScorer(run.evaluator, job["v3_evaluation_identity"], ledger=aux, scope=scope + "/score",
                       reference_k=R, service_graphs=graphs)
    path_cache = {}
    hover_checks = EntryHoverChecks(run.scene)

    def query(point):
        check_work()
        key = tuple(point)
        if key in path_cache:
            return path_cache[key], True
        report = run.evaluator.navigation.query(point, check_budget=check_work)
        path_cache[key] = report
        return report, False

    failed_prechecks = job.setdefault("v3_failed_prechecks", {})
    try:
        with aux.measure(scope + "/catalogue"):
            sites = _certified_sites(run.scene, run.state["complete_results"], run.ledger.run_id,
                                     job["site_prefix_next_call_id"], check_work, aux, scope + "/catalogue")
        job["historical_sites"] = len(sites)
        with aux.measure(scope + "/prepare"):
            search = _JointSearch(run.scene, source, sites, scorer, aux, check_work)
            source_distances = _SourceDistances(search.base)
        for action, status in classes.items():
            check_work()
            if status["state"] in ("exhausted", "pruned", "inapplicable"):
                continue
            action_scope = scope + "/" + action
            if action == "B" and status["state"] != "active" and (
                    not job.get("uncovered_eligible") or run.state.get("uncovered_reconnection_attempted")):
                status["state"] = "inapplicable"
                continue
            with aux.measure(action_scope + "/class_bound"):
                aux.count(action_scope + "/class_bound", "checks")
                upper = min(run.scene.N, len(search.order) * run.scene.Q, R + 2 * run.scene.Q)
                status["upper"] = upper
                if not pending.can_expand(upper):
                    status["state"] = "pruned"
                    continue
            if action == "B" and status["state"] != "active":
                status["state"] = "active"
                run.state["uncovered_reconnection_attempted"] = True
                run._joint_time()
                run._save("joint_uncovered_class_opened")
            status["state"] = "active"
            moves = iter(search.moves(action, job["round"], action_scope))
            point_gate_scope = action_scope + "/point_gate"
            aux.count(point_gate_scope, "rejected_by_distinct_users", 0)
            while True:
                check_work()
                with aux.measure(action_scope + "/enumeration"):
                    move = next(moves, None)
                if move is None:
                    break
                check_work()
                relay, helper, target, bridge, affected, rank = move
                with aux.measure(point_gate_scope):
                    aux.count(point_gate_scope, "checks")
                    fixed_service, fixed_mask = search.fixed_support(
                        relay, helper, action_scope + "/fixed_flow")
                    capacity_bound, upper = _point_bounds(
                        fixed_service, fixed_mask, run.scene.Q, search.columns[target],
                        0 if bridge is None else search.columns[bridge])
                    if not pending.can_expand(upper):
                        aux.count(point_gate_scope, "rejected")
                        if pending.can_expand(capacity_bound):
                            aux.count(point_gate_scope, "rejected_by_distinct_users")
                        continue
                candidate = search.layout(action, relay, helper, target, bridge, affected, rank, upper)
                key = candidate["content_key"]
                aux.observe(point_gate_scope, key)
                aux.observe(action_scope, key)
                if pending.has_seen(key) or key in failed_prechecks:
                    aux.count(action_scope, "duplicates")
                    continue
                precheck = common_precheck(
                    run.scene, candidate["u"], candidate["positions"], query_path=query,
                    ledger=aux, scope=action_scope + "/precheck", check_work=check_work, key=key,
                    collect_tie_inputs=pending.cost_ties, hover_checks=hover_checks,
                    communication_query=source_distances.communication)
                if precheck["status"] == "incomplete":
                    raise TimeoutError("joint candidate physical precheck did not finish")
                if precheck["status"] == "failed":
                    failed_prechecks[key] = {k: precheck[k] for k in ("step", "slots", "reason")}
                    continue
                check_work()
                estimate, tie_facts = scorer.inventory_score(candidate["u"], candidate["positions"], precheck, key=key)
                # Finish inventorying this score before checking admission for the next unit.
                candidate["precheck"] = precheck
                pending.offer(candidate, estimate, key=key, tie_facts=tie_facts)
                if not run.config.round_end_snapshots_only:
                    run._joint_time()
                    run._save("joint_candidate_scored")
            status["state"] = "exhausted"
            run._joint_time()
            run._save("joint_candidate_class_completed")
        job["v3_generation_stop"] = "classes_complete"
    except TimeoutError:
        job["v3_generation_stop"] = "time_limit"
    with aux.measure(scope + "/tie_select"):
        candidate = pending.best()
    # Joint entries select once. Completed and sealed decisions only need the
    # graph identifiers and costs, not the host's per-user equality witnesses.
    job.pop("v3_tie_service_graphs")
    if candidate is None:
        job.update(phase="returned", outcome="no_candidate")
        return
    validate_candidate(run.scene, candidate["u"], candidate["positions"])
    job["details"] = {key: value for key, value in candidate.items() if key not in ("u", "positions")}
    candidate = {**candidate, "velocity": [[0.0] * 3 for _ in range(run.scene.m)]}
    job.update(candidate=candidate, candidate_call_id=run.state["next_call_id"], phase="sealed")
    selection["selected"] += 1
    run._save("joint_candidate_sealed")


def mark_launch_requested(job):
    job["v3_selection"]["launch_requested"] += 1


def mark_started(job):
    job["v3_selection"]["started"] += 1


def observe_return(run, call_id, receipt):
    from .l1_v3 import report_score_check

    job = run._joint_job()
    return report_score_check(run, call_id=call_id, entrance="joint_reconnection",
                              pid=job["pid"], candidate=job["candidate"], receipt=receipt)


def drive_formal_call(run):
    try:
        return run._drive_call()
    except PendingWork:
        job = run._joint_job()
        cid = job["started_call_id"]
        if cid is not None:
            try:
                receipt = run.ledger.get_receipt(cid)
            except PendingWork:
                pass
            else:
                if observe_return(run, cid, receipt):
                    run._save("joint_score_check_recorded")
        raise
