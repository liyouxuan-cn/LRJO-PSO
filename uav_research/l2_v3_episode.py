"""Candidate-generating repair controller for the frozen L2 v3.2 design."""

from copy import deepcopy
from struct import pack

from .auxiliary import AuxiliaryService, exact_token
from .geometry import distance, point_box_distance
from .l2_arrangements import build_group_plan, copy_arrangement_progress
from .l2_episode import LocalStop, RepairEpisode, RepairError
from .l2_v3 import EntryHoverChecks, PendingSet, common_precheck
from .ledger import IdentityConflict, PendingWork
from .model import content_key, validate_candidate


METHOD = "v3.1"
DESIGN_VERSION = "v3.2"
CLASSES = ("short", "hover", "deep")


class _DeepSolveLimit(Exception):
    """The current partial pass needs another paid solve to proceed."""


class _RepairGeometryService(AuxiliaryService):
    """Keep exact distances from completed group queries for this live v3 repair."""

    def __init__(self, evaluator, **options):
        super().__init__(evaluator, **options)
        self._distances = {}

    def check_geometry(self, layout, group_slots, evaluation_identity, **query_options):
        measured = {}

        def distance_functions(work):
            def reuse(key, compute, left, right, hit_counter):
                previous = self._distances.get(key)
                if previous is not None:
                    work.add(hit_counter)
                    return previous
                value = compute(left, right)
                measured[key] = value
                return value

            # The input comes from the authenticated binary64 layout. Keys of
            # six coordinates (two points) and nine (point and box) are disjoint.
            def box_distance(point, box):
                key = pack(">9d", *point, *box.lower, *box.upper)
                return reuse(key, point_box_distance, point, box, "point_box_distance_cache_hits")

            def pair_distance(left, right):
                key = pack(">6d", *left, *right)
                return reuse(key, distance, left, right, "separation_distance_cache_hits")

            return box_distance, pair_distance

        result = self._group_geometry_query(layout, group_slots, evaluation_identity,
                                            distance_functions, **query_options)
        if result["query_state"] == "complete":
            self._distances.update(measured)
        return result


class RepairEpisodeV3(RepairEpisode):
    """Keep physical repair state here and evaluate coverage through the host."""

    _auxiliary_type = _RepairGeometryService

    def __init__(self, scene, navigation, source, raw, *, reference_k,
                 class_upper, prepare_short, prepare_hover, score, ledger,
                 state=None, **options):
        self.reference_k = reference_k
        self.class_upper = class_upper
        self.prepare_short = prepare_short
        self.prepare_hover = prepare_hover
        self.score = score
        self.aux_ledger = ledger
        self._hover_checks = EntryHoverChecks(scene)
        self._solver_checked_layout = None
        if state is not None:
            state = deepcopy(state)
            frozen = state["frozen"]
            if (frozen.pop("method", None) != METHOD
                    or frozen.pop("design_version", None) != DESIGN_VERSION
                    or frozen.pop("reference_K", None) != reference_k):
                raise IdentityConflict("Repair checkpoint method, design or reference changed")
        super().__init__(scene, navigation, source, raw, state=state, **options)
        self.state["frozen"].update(method=METHOD, design_version=DESIGN_VERSION, reference_K=reference_k)
        self.v3 = self.state["v3"]
        self.inventory = PendingSet(scene, self.raw, reference_k, self.limits["delta_move"],
                                    state=self.v3["inventory"])

    def _save(self, event):
        if event == "created":
            self.state["frozen"].update(method=METHOD, design_version=DESIGN_VERSION,
                                        reference_K=self.reference_k)
            self.state["v3"] = {
                "classes": {kind: {"status": "unchecked"} for kind in CLASSES},
                "inventory": {}, "seen": {}, "submitted": {},
                "d6_events": [],
                "short": {"delivered_keys": [], "candidates": [], "cursor": 0},
                "transitions": {"selected": 0, "launch_requested": 0, "started": 0},
            }
            self.state["v3"]["classes"]["deep"]["progress_window"] = {
                "limit": self.limits["group_solver_calls"], "last_improvement_solves": 0,
                "last_improvement_pass": None, "last_improvement_key": None, "improvements": 0}
        elif event == "formal_started":
            self.state["v3"]["transitions"]["started"] = self.state["formal_fe"]
        super()._save(event)

    def _path(self, point):
        before = len(self.state["query_log"])
        result = self._query("path", point=point)
        return result, before == len(self.state["query_log"])

    def _generator_path(self, point):
        with self.aux_ledger.measure("repair.generator_path"):
            self.aux_ledger.count("repair.generator_path", "path_queries")
            result, hit = self._path(point)
            if hit:
                self.aux_ledger.count("repair.generator_path", "cache_hits")
            return result["reachable"]

    def _solve(self, visit, problem, *, feasibility_only=False, retry_reserve=False):
        if self._progress_window_spent():
            fixed = {block["slot"] for block in problem["blocks"] if block["kind"] == "fixed"}
            if not fixed.issuperset(problem["group"]):
                raise _DeepSolveLimit("diagnostic_solve" if feasibility_only else "ordinary_solve")
        result = super()._solve(visit, problem, feasibility_only=feasibility_only,
                                retry_reserve=retry_reserve, reuse_preparation=True)
        self._solver_checked_layout = None
        if (feasibility_only and result.get("diagnostic_only") is True
                and result["status"] == "ABNORMAL" and result.get("raw_status") == "NumericalError"
                and result.get("solver_calls") == 1 and not result.get("reason")
                and result.get("callback_reason") is None and result.get("callback_error") is None):
            # An inconclusive deletion test cannot justify removing the constraint.
            return {**result, "status": "LOCAL_NO_RESULT"}
        post = result.get("postcheck") or {}
        if (not feasibility_only and result["status"] == "LOCAL_SOLVED"
                and post.get("passed") is True and post.get("diagnostic_only") is False):
            # postcheck_problem has verified actual hover, separation and BFS on
            # these returned coordinates. Bind the proof to this episode only.
            self._solver_checked_layout = exact_token(
                [problem["group"], problem["protected"], result["positions"]])
        return result

    def _check_layout(self, visit, positions, *, paths=True):
        if visit["stage"] == "ENTRY" and paths and not visit["fixed"] and visit["protected"] is None:
            # A restart creates a fresh visit. Its prior completed entry report
            # is independent of the old arrangement, point cursors and solve cap.
            previous = self.state["last_visits"].get(str(visit["group"]["group_id"]))
            if (previous and "entry_checks" in previous and previous["group"] == visit["group"]
                    and exact_token(previous["entry"]["positions"]) == exact_token(positions)):
                visit["protected"] = previous["protected"].copy()
                visit["entry_communication"] = deepcopy(previous["entry_communication"])
                self._save("protected_set_frozen")
                return deepcopy(previous["entry_checks"])
        if visit["stage"] == "POSTCHECK" and self._solver_checked_layout is not None:
            binding = exact_token([visit["group"]["members"], visit["protected"], positions])
            if binding == self._solver_checked_layout:
                self._check_work(inner=False)
                return self._finish_layout_check(visit, positions, paths, True, True)
        return super()._check_layout(visit, positions, paths=paths)

    def _generation_stop_reason(self):
        if self._balances()["seconds"] <= self.limits["reserve_time_s"]:
            return "reserve_time_reached"
        return "generation_not_admitted"

    def _repair_group(self, visit):
        index = self.state["group_cursor"]
        restart = self.state["restart"]
        if visit["stage"] == "ENTRY" and restart and index < restart["group_index"]:
            prior = self.state["last_visits"].get(str(index))
            if (prior and prior["stage"] == "READY" and not prior["skip"] and not prior["fixed"]
                    and not prior["entry_checks"]["failing_paths"] and visit["protected"] is None
                    and prior["group"] == visit["group"]
                    and exact_token(prior["entry"]) == exact_token(visit["entry"])):
                # No directive changes this earlier group. With the same entry
                # and no pending path choice the ordinary visit would copy its
                # final arrangement and replay its certified group result.
                self._check_work()
                arrangement = (copy_arrangement_progress(prior["arrangement"])
                               if self.axis_conflict_ranges else deepcopy(prior["arrangement"]))
                visit.update(stage="READY", result=deepcopy(prior["result"]),
                             protected=prior["protected"].copy(),
                             entry_checks=deepcopy(prior["entry_checks"]),
                             entry_communication=deepcopy(prior["entry_communication"]),
                             arrangement=arrangement,
                             point_cursors=prior["point_cursors"].copy())
                self.state["counts"]["replays"] += 1
                self._save("successful_group_replayed")
                return True
        return super()._repair_group(visit)

    def _stop_generation(self, reason):
        self.v3["t1_cursor"] = self.state["stage"]
        self.state["stage"] = "V3_SELECT"
        self.v3["t1_reason"] = reason
        self._save("v3_generation_stopped")

    def _evaluate_candidate(self, kind, candidate):
        key = content_key(self.scene, candidate["u"], candidate["positions"])
        self.aux_ledger.observe("repair.candidates", key)
        if key in self.v3["seen"]:
            self.aux_ledger.count("repair.candidates", "cache_hits")
            return
        seen = {"class": kind}
        if kind == "deep":
            seen.update(pass_id=self.state["pass_id"], solves=self.state["counts"]["solves"])
        if any(content_key(self.scene, old["u"], old["positions"]) == key
               for old in self.state["records"]):
            self.v3["seen"][key] = {**seen, "status": "original_receipt_exists"}
            return
        self._check_work()
        precheck = common_precheck(self.scene, candidate["u"], candidate["positions"],
                                  query_path=self._path, ledger=self.aux_ledger,
                                  scope="repair.precheck", check_work=self._check_work, key=key,
                                  collect_tie_inputs=self.inventory.cost_ties, hover_checks=self._hover_checks)
        if precheck["status"] == "incomplete":
            self.v3["seen"][key] = {**seen, "status": "incomplete", "precheck": precheck}
            raise LocalStop(precheck["reason"])
        if precheck["status"] == "failed":
            self.v3["seen"][key] = {**seen, "status": "precheck_failed", "precheck": precheck}
            return
        self._check_work()
        estimate, tie_facts = self.score(candidate, precheck, key)
        entry = {"u": candidate["u"], "positions": candidate["positions"], "precheck": precheck,
                 "action_class": kind}
        result = self.inventory.offer(entry, estimate, key=key, tie_facts=tie_facts)
        if kind == "deep" and result == "accepted" and self.inventory.best_key == key:
            window = self.v3["classes"]["deep"].get("progress_window")
            if window is not None:
                window.update(last_improvement_solves=seen["solves"], last_improvement_pass=seen["pass_id"],
                              last_improvement_key=key, improvements=window["improvements"] + 1)
        self.v3["seen"][key] = {**seen, "status": result, "K_hat": estimate}

    def _in_scope(self, candidate, *, required=None):
        validate_candidate(self.scene, candidate["u"], candidate["positions"])
        moved = [i for i, (before, after) in enumerate(zip(self.raw["positions"], candidate["positions"]))
                 if exact_token(before) != exact_token(after)]
        plan = self.state["plan"]
        mutable = set(plan["enabled_slots"]) - set(plan["fixed_slots"])
        right_size = 1 <= len(moved) <= 2 if required is None else moved == required
        return (candidate["u"] == self.raw["u"] and right_size
                and sorted(candidate["moved_slots"]) == moved
                and set(moved).issubset(mutable)
                and self._candidate_policy(candidate["positions"])["passed"])

    def _next_class(self):
        plan = self.state["plan"]
        active = plan["enabled_slots"]
        projection = self.raw["projection"]
        hover = [i for i in active if projection["hover_by_slot"][str(i)]["value"] > 0]
        only_hover = (not projection["sep_pairs"]
                      and all(not projection["net_by_slot"][str(i)]["value"] for i in active)
                      and all(not projection["path_by_slot"][str(i)]["value"]
                              for i in active if i not in hover))
        applicable = {"short": len(hover) <= 2, "hover": len(hover) > 2 and only_hover, "deep": True}
        for kind in CLASSES:
            action = self.v3["classes"][kind]
            if action["status"] != "unchecked":
                continue
            if not applicable[kind]:
                action["status"] = "inapplicable"
                continue
            if not self._admitted():
                self._stop_generation(self._generation_stop_reason())
                return
            upper = action["upper"] if "upper" in action else self.class_upper(kind, plan, hover)
            action["upper"] = upper
            if upper <= self.reference_k:
                action["status"] = "pruned"
            elif not self.inventory.can_expand(upper):
                action["status"] = "deferred"
            else:
                action["status"] = "active"
                self.state.update(stage={"short": "V3_SHORT", "hover": "V3_HOVER",
                                         "deep": "START_PASS"}[kind], admitted=True)
                self._save("v3_class_started")
                return
        self._stop_generation("classes_processed")

    def _class_done(self, kind, status="exhausted"):
        self.v3["classes"][kind]["status"] = status
        self.state["stage"] = "V3_CLASS"
        self._save("v3_class_finished")

    def _short(self):
        short = self.v3["short"]
        if "generated" not in short:
            bound, stats = {}, {}
            candidates = self.prepare_short(self._check_work, self._generator_path, bound, stats)
            short.update(generated=True, generator_stats=stats, short_bound=bound,
                         candidates=candidates,
                         delivered_keys=[content_key(self.scene, c["u"], c["positions"])
                                         for c in candidates])
            for key in short["delivered_keys"]:
                self.aux_ledger.observe("short.generator", key)
            if bound.get("reason") == "two_move_bound":
                # JSON has no representation of negative infinity.
                self.v3["classes"]["short"].update(upper=None, proof="two_move_bound")
                self._class_done("short", "pruned")
                return
            self._save("v3_short_delivered")
        if short["cursor"] == len(short["candidates"]):
            self._class_done("short")
            return
        candidate = short["candidates"][short["cursor"]]
        if self._in_scope(candidate):
            self._evaluate_candidate("short", candidate)
        else:
            self.aux_ledger.count("repair.short", "outside_scope")
        short["cursor"] += 1
        self._save("v3_short_advanced")

    def _hover(self):
        hover = self.v3.setdefault("hover", {})
        if "candidate" not in hover:
            hover["candidate"] = self.prepare_hover(self._check_work, self._generator_path)
            if hover["candidate"] is not None:
                candidate = hover["candidate"]
                key = content_key(self.scene, candidate["u"], candidate["positions"])
                self.aux_ledger.observe("repair.hover.generator", key)
            self._save("v3_hover_delivered")
        candidate = hover["candidate"]
        if candidate is not None:
            projection = self.raw["projection"]
            required = [i for i in self.state["plan"]["enabled_slots"]
                        if projection["hover_by_slot"][str(i)]["value"] > 0]
            if self._in_scope(candidate, required=required):
                self._evaluate_candidate("hover", candidate)
            else:
                self.aux_ledger.count("repair.hover", "outside_scope")
        self._class_done("hover")

    def _deep(self, stage):
        # RepairEpisode.next_candidate at BASE 1b390d6b31bfce6166351141b3c2cac53b6ecd0e,
        # l2_episode.py:1123-1199. CHECK_COMPLETE inventories the candidate and
        # advances the restart cursor instead of yielding it to formal L3.
        if stage == "START_PASS":
            self.state.update(W={"u": deepcopy(self.raw["u"]), "positions": deepcopy(self.raw["positions"])},
                              visits={}, group_cursor=0, pass_id=self.state["pass_id"] + 1,
                              stage="VISIT_GROUP")
            self._save("pass_started")
        elif stage == "VISIT_GROUP":
            index = self.state["group_cursor"]
            if index == len(self.state["plan"]["groups"]):
                self.state["stage"] = "CHECK_COMPLETE"
                self._save("all_groups_complete")
                return
            visit = self.state["visits"].get(str(index)) or self._new_visit(index)
            try:
                ready = self._repair_group(visit)
            except _DeepSolveLimit as cutoff:
                self._close_work_limited_deep(str(cutoff))
                return
            if ready:
                for i in visit["group"]["members"]:
                    self.state["W"]["positions"][i] = deepcopy(visit["result"][i])
                self.state["group_cursor"] += 1
                self._save("group_committed")
            else:
                self.state.update(stage="SELECT_RESTART", restart_mode="FAILURE",
                                  failure_group=index, stop_reason=visit.get("reason"))
                self._save("group_failed")
        elif stage == "CHECK_COMPLETE":
            current = self.state["W"]
            if self._candidate_policy(current["positions"])["passed"]:
                self._evaluate_candidate("deep", current)
            self.state.update(stage="SELECT_RESTART", restart_mode="COMPLETE_PASS")
            self._save("v3_complete_pass")
        elif self._progress_window_spent():
            self._close_work_limited_deep("restart")
        elif self._deep_restart_limited():
            deep = self.v3["classes"]["deep"]
            deep["restart_cutoff"] = {"pass_id": self.state["pass_id"],
                                      "mode": self.state["restart_mode"],
                                      "solves": self.state["counts"]["solves"]}
            self._class_done("deep", "restart_work_limit")
        elif not self._restart():
            if self._admitted():
                self.v3["classes"]["deep"]["status"] = "exhausted"
                self._stop_generation("restart_catalogue_exhausted")
            else:
                self._stop_generation(self._generation_stop_reason())

    def _progress_window_spent(self):
        window = self.v3["classes"]["deep"].get("progress_window")
        return (window is not None and
                self.state["counts"]["solves"] - window["last_improvement_solves"] >= window["limit"])

    def _close_work_limited_deep(self, boundary):
        deep = self.v3["classes"]["deep"]
        deep["restart_cutoff"] = {"pass_id": self.state["pass_id"],
                                  "mode": self.state["restart_mode"] if boundary == "restart" else boundary,
                                  "boundary": boundary, "group_cursor": self.state["group_cursor"],
                                  "solves": self.state["counts"]["solves"]}
        self._class_done("deep", "progress_work_limit")

    def _deep_restart_limited(self):
        # Reattach a 70e1a05 checkpoint with its original restart-only policy.
        limit = self.v3["classes"]["deep"].get("unproductive_restart_solve_limit")
        if limit is None or self.state["counts"]["solves"] < limit:
            return False  # Older checkpoints retain their original restart policy.
        return not any(row["action_class"] == "deep"
                       for row in self.v3["inventory"]["accepted"].values())

    def mark_launch_requested(self, call_id):
        pending = self.state["pending_candidate"]
        key = str(call_id)
        if key in self.v3["submitted"]:
            if exact_token(pending) != exact_token(self.v3["submitted"][key]):
                raise IdentityConflict("Repair launch intent differs from the original request")
            return
        self.v3["submitted"][key] = deepcopy(pending)
        self.v3["transitions"]["launch_requested"] += 1

    def continue_after_violation(self, *, launch_admitted):
        """Record one admitted continuation and resume this entry's original ordering."""
        if self.state["stage"] != "V3_AFTER_VIOLATION":
            return
        if not launch_admitted:
            self.stop_normal("violation_launch_not_admitted")
            return
        stop_reason = self.v3["t1_reason"]
        classes = self.v3["classes"]
        reopened = {}
        if stop_reason in ("classes_processed", "restart_catalogue_exhausted") and self._admitted():
            reopened = {kind: row["upper"] for kind, row in classes.items()
                        if row["status"] == "deferred" and self.inventory.can_expand(row["upper"])}
        if not reopened and self.inventory.best_key is None:
            self.stop_normal("violation_no_admitted_continuation")
            return
        run_id, call_id = self.raw["run_id"], self.v3["violation_call_id"]
        events = self.v3["d6_events"]
        if not any((row["run_id"], row["call_id"]) == (run_id, call_id) for row in events):
            events.append({"run_id": run_id, "call_id": call_id, "raw_call_id": self.raw["call_id"],
                           "R": self.reference_k, "generation_stop_reason": stop_reason,
                           "inventory_size": len(self.v3["inventory"]["accepted"]),
                           "reopened_classes": reopened})
        for kind in reopened:
            classes[kind]["status"] = "unchecked"
        self.state["stage"] = "V3_CLASS" if reopened else "V3_SELECT"
        self._save("v3_d6_continued")

    def _classify(self):
        # RepairEpisode._classify at BASE 1b390d6b31bfce6166351141b3c2cac53b6ecd0e,
        # l2_episode.py:975-1021. Legal return retains first_legal, while a
        # violation drops the selected item and lets the host check continuation.
        record = self.state["received_record"]
        pending = self.state["pending_candidate"]
        if record is None or pending is None:
            self._abnormal("Missing original sealed repair candidate or returned record")
        projection = record["projection"]
        status = projection["formal_status"]
        if status == "implementation_error":
            self._abnormal("Formal L3 returned implementation_error")
        if status not in ("feasible_G", "violation"):
            self._abnormal("Unexpected formal status for a returned repair")
        policy = self._candidate_policy(pending["positions"])
        if not any(old["call_id"] == record["call_id"] for old in self.state["records"]):
            self.state["records"].append(deepcopy(record))
        if record["call_id"] not in self.state["accepted_calls"]:
            self.state["accepted_calls"].append(record["call_id"])
        self.state.update(pending_candidate=None, received_record=None)
        if status == "feasible_G":
            if not policy["passed"] or not projection["physical_ok"]:
                self._abnormal("Legal repair return contradicts the sealed repair policy")
            from .l1_math import jv_match

            matching = jv_match(self.scene, self.raw, record, pure_positions=True)
            qualified = {"record": deepcopy(record), "content_key": pending["content_key"],
                         "modification": policy, "matching": matching, "cost": matching["cost"]}
            self.state["qualified"].append(qualified)
            self.state["stop_reason"] = self.qualified_return_reason(record["call_id"])
            self._close(qualified)
            return
        self.inventory.discard(pending["content_key"])
        self.v3["violation_call_id"] = record["call_id"]
        self.state["stage"] = "V3_AFTER_VIOLATION"
        self._save("v3_violation_classified")

    def next_candidate(self):
        # RepairEpisode.next_candidate at BASE 1b390d6b31bfce6166351141b3c2cac53b6ecd0e,
        # l2_episode.py:1092-1210. The new class cursor exhausts generation
        # before selecting a single scored candidate, including at cutoff.
        with self._interval():
            while self.state["outcome"] is None:
                stage = self.state["stage"]
                if stage == "AWAIT_FORMAL":
                    pending = self.state["pending_candidate"]
                    if pending["started_call_id"] is None:
                        return deepcopy(pending)
                    raise PendingWork("Original formal repair has started without a trusted receipt")
                if stage == "SAVE_CANDIDATE":
                    self._classify()
                    continue
                if stage == "V3_AFTER_VIOLATION":
                    return None
                if stage == "V3_SELECT":
                    with self.aux_ledger.measure("repair.tie_select"):
                        pending = self.inventory.best()
                    if pending is None:
                        self.stop_normal(self.v3["t1_reason"])
                        continue
                    self.state["candidate_serial"] += 1
                    pending.update(episode_candidate_id=self.state["candidate_serial"],
                                   started_call_id=None,
                                   velocity=[[0.0, 0.0, 0.0] for _ in pending["u"]])
                    self.state.update(stage="AWAIT_FORMAL", pending_candidate=pending)
                    self.v3["transitions"]["selected"] += 1
                    self._save("v3_candidate_sealed")
                    return deepcopy(pending)
                if not self._admitted():
                    self._stop_generation(self._generation_stop_reason())
                    continue
                try:
                    if stage == "BUILD_PLAN":
                        self.state["plan"] = build_group_plan(self.scene, self.raw, self.source,
                                                              k0=self.limits["k0"], rho=self.limits["rho"])
                        self.state["stage"] = "V3_CLASS"
                        self._save("raw_plan_frozen")
                    elif stage == "V3_CLASS":
                        self._next_class()
                    elif stage == "V3_SHORT":
                        self._short()
                    elif stage == "V3_HOVER":
                        self._hover()
                    elif stage in ("START_PASS", "VISIT_GROUP", "CHECK_COMPLETE", "SELECT_RESTART"):
                        self._deep(stage)
                    else:
                        self._abnormal("Unknown v3 repair stage: " + stage)
                except LocalStop as exc:
                    self._stop_generation("local_stop: " + str(exc))
            if self.state["outcome"]["status"] == "ABNORMAL":
                raise RepairError(self.state["outcome"]["reason"])
            return None
