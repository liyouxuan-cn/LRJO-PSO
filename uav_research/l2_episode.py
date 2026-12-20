"""Resumable fixed-group position repair (specification 03).

This controller never starts a formal evaluation itself. It yields a sealed
candidate to the shared host ledger, which calls ``mark_started`` at the real
L3 entry and returns the original receipt through ``accept``. The optional
network-gap proposal arrives from L1 as geometry. The episode retains only
physical projections, layout coordinates, and original receipt references.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import math
import time
from types import SimpleNamespace

from .auxiliary import AuxiliaryService, exact_token
from .geometry import distance
from .ledger import PendingWork, IdentityConflict
from .model import content_key, validate_candidate


V0 = {"solver_time_limit_s": 10.0, "solver_max_iter": 200,
      "tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8, "tol_feas": 1e-8,
      "tol_infeas_abs": 1e-8, "tol_infeas_rel": 1e-8,
      "equilibrate_enable": True, "max_threads": 1, "group_solver_calls": 50,
      "episode_time_s": 300.0, "episode_fe": 4, "total_time_s": 21600.0,
      "total_fe": 2000, "reserve_fe": 1, "reserve_time_s": 60.0,
      "k0": 3, "rho": 0.8, "delta_move": 0.001}
# Optional diagnostic/comparison profile.  It is not V0 and is never selected
# unless the caller explicitly passes it.
L2_LITE = {**V0, "group_solver_calls": 6, "episode_time_s": 90.0,
           "episode_fe": 2, "total_time_s": 3600.0, "total_fe": 500}


class RepairError(RuntimeError):
    """An interface/invariant error, never a normal exhausted repair."""


class LocalStop(TimeoutError):
    pass


class RepairPaused(RuntimeError):
    pass


def modification_count(raw, positions, group, limits=None):
    limits = limits or V0
    members = group["members"]
    count = sum(distance(raw["positions"][i], positions[i]) > limits["delta_move"]
                for i in members)
    allowed = min(len(members), max(limits["k0"],
                                    math.ceil(limits["rho"]*len(members))))
    return {"count": count, "allowed": allowed, "passed": count <= allowed, "n": len(members)}


def _layout(record):
    return {"u": deepcopy(record["u"]), "positions": deepcopy(record["positions"])}


def _allowed_record(record):
    # Retain only the physical projection and its original receipt reference.
    return {k: deepcopy(record[k]) for k in ("u", "positions", "projection", "call_id", "run_id")
            if k in record}


def _physical(record):
    return record["projection"]["physical_ok"]


def _status(record):
    return record["projection"]["formal_status"]


def coverage_instruction(decision):
    """Strip host-only user diagnostics before handing the decision to L2."""
    candidate = decision["candidate"]
    return {
        "allow_deep": (decision["potential"] > decision["source_k"]
                       and not decision.get("short_bound", {}).get("all_moves_excluded", False)),
        "candidate": ({k: candidate[k] for k in ("u", "positions", "moved_slots")}
                      if candidate is not None else None),
    }


class RepairEpisode:
    _auxiliary_type = AuxiliaryService

    def __init__(self, scene, navigation, source, raw, *, identity, run_seed,
                 state=None, persist=None, budget=None, receipt_validator=None,
                 projection_validator=None, limits=None, persist_live=False, inner_budget=None,
                 axis_precheck=False, axis_conflict_ranges=False, bridge_first=False,
                 fast_equivalent=False, qualified_return_reason=None, prepare_gap=None,
                 prepare_coverage=None, coverage_mode=None, admit_backup=None):
        begin = time.monotonic()
        self.qualified_return_reason = qualified_return_reason
        self.prepare_gap = prepare_gap
        self.prepare_coverage = prepare_coverage
        self.admit_backup = admit_backup
        if admit_backup is not None and (not callable(admit_backup) or prepare_coverage is None):
            raise ValueError("Backup admission requires a coverage repair policy")
        if coverage_mode is not None and (prepare_coverage is None
                                          or coverage_mode not in ("backup", "joint_hover")):
            raise ValueError("Unknown coverage repair mode")
        self.coverage_mode = coverage_mode
        if prepare_gap is not None and (not callable(prepare_gap) or
                identity.get("return_policy") != "first_legal" or qualified_return_reason is None):
            raise ValueError("The network gap attempt requires first_legal")
        if prepare_coverage is not None and (
                not callable(prepare_coverage) or prepare_gap is not None or bridge_first
                or identity.get("return_policy") != "first_legal" or qualified_return_reason is None):
            raise ValueError("Coverage repair requires first_legal and a single short-repair policy")
        if type(fast_equivalent) is not bool:
            raise ValueError("fast_equivalent must be a boolean")
        self.fast_equivalent = fast_equivalent
        if type(axis_precheck) is not bool:
            raise ValueError("axis_precheck must be a boolean")
        if type(axis_conflict_ranges) is not bool or (axis_conflict_ranges and not axis_precheck):
            raise ValueError("axis_conflict_ranges requires the exact axis precheck")
        self.axis_precheck = axis_precheck
        self.axis_conflict_ranges = axis_conflict_ranges
        if type(bridge_first) is not bool:
            raise ValueError("bridge_first must be a boolean")
        self.scene, self.navigation = scene, navigation
        self.limits = deepcopy(limits if limits is not None else V0)
        self.persist, self.budget = persist, budget
        self.inner_budget = inner_budget
        # Only a synchronous host that owns this episode may borrow its mutable state.
        self.persist_live = persist_live
        self.receipt_validator = receipt_validator
        self.projection_validator = projection_validator
        self._active_clock = None
        if "projection" not in source or "projection" not in raw:
            raise RepairError("Use the trusted RepairBoundary to project original receipts before L2")
        self.evaluation_identity = deepcopy(source["projection"]["evaluation_identity"])
        source, raw = self._project_record(source), self._project_record(raw)
        for record in (source, raw):
            validate_candidate(scene, record["u"], record["positions"], scene.meta(record["call_id"]))
            if not fast_equivalent:
                self._validate_record(record)  # _project_record already validated this owned copy.
            if _status(record) == "implementation_error":
                raise RepairError("L2 cannot accept an erroneous original receipt")
        if not _physical(source):
            raise RepairError("Source must be the original physically qualified current")
        if type(run_seed) is not int:
            raise ValueError("run_seed must be an integer")
        frozen = {"schema": "uav-l2-episode/20261115-v0", "identity": deepcopy(identity),
                  "run_seed": run_seed, "scene_hash": scene.config_hash,
                  "evaluation_identity": deepcopy(self.evaluation_identity),
                  "source": source, "raw": raw, "configuration": deepcopy(self.limits)}
        if axis_precheck:
            frozen["structural_precheck"] = "unfixed-face-axis-interval/v1"
        if axis_conflict_ranges:
            frozen["range_precheck"] = "unfixed-face-monotone-catalogue/v1"
        if bridge_first:
            frozen["bridge_first"] = "one-disconnected-singleton-pair/v1"
        if prepare_gap is not None:
            frozen["gap_first"] = "one-physical-network-proposal/v1"
        if prepare_coverage is not None:
            frozen["coverage_first"] = "one-coverage-proposal-and-conditional-deep-repair/v2"
        if coverage_mode is not None:
            frozen["coverage_mode"] = coverage_mode
        if admit_backup is not None:
            frozen["backup_admission"] = "reserve-next-leader-update/v1"
        if state is not None:
            if exact_token(state.get("frozen")) != exact_token(frozen):
                raise IdentityConflict("Repair checkpoint identity/input changed")
            self.state = deepcopy(state)
        else:
            self.state = {"frozen": frozen, "stage": "BUILD_PLAN", "plan": None,
                "pass_id": -1, "W": None, "group_cursor": 0, "visits": {}, "last_visits": {},
                "restart": None, "restart_mode": None, "failure_group": None,
                "complete_arrangements": [], "successful_groups": {}, "terminal_attempts": {}, "static_points": {},
                "query_cache": {}, "query_log": [], "records": [source, raw], "qualified": [],
                "pending_candidate": None, "received_record": None, "accepted_calls": [],
                "started_calls": [], "formal_fe": 0, "elapsed_seconds": 0.0,
                "candidate_serial": 0, "outcome": None, "stop_reason": None, "restart_search": None,
                "admitted": False,
                "events": [], "counts": {"solves": 0, "diagnostic_solves": 0,
                    "replays": 0, "reuses": 0, "restarts": 0, "point_sorts": 0}}
        if axis_precheck and state is None:
            self.state["counts"]["axis_skips"] = 0
        if axis_conflict_ranges and state is None:
            self.state["counts"].update(axis_range_advances=0, axis_tail_closures=0)
            self.state["axis_covered_ranges"] = {}
        if bridge_first and state is None:
            self.state["bridge"] = {"status": "pending", "choice": None, "solver_calls": 0,
                                    "result": None, "positions": None, "active_pass": False,
                                    "net_before": None, "net_after": None}
        if (prepare_gap is not None or prepare_coverage is not None) and state is None:
            self.state["gap"] = {"status": "pending", "candidate": None}
        self.state["elapsed_seconds"] += time.monotonic()-begin
        self.source, self.raw = self.state["frozen"]["source"], self.state["frozen"]["raw"]
        self.aux = self._auxiliary_type(SimpleNamespace(scene=scene, navigation=navigation,
                                                        identity=self.evaluation_identity))
        if state is None:
            if _physical(raw):
                self.state["outcome"] = {"status": "DIRECT_RAW", "winner": None,
                                         "reason": "raw_already_physically_qualified"}
                self.state["stage"] = "DONE"
            self._save("created")

    def _validate_record(self, record):
        if "projection" in record:
            if self.projection_validator is not None:
                self.projection_validator(record)
            p = record["projection"]
            if (exact_token(p["evaluation_identity"]) != exact_token(self.evaluation_identity)
                    or p["receipt_ref"]["call_id"] != record["call_id"]
                    or p["active_slots"] != [i for i, on in enumerate(record["u"]) if on]
                    or p["sep_feedback_scope"] != "complete_all_permanent_pairs"
                    or p["formal_status"] not in ("feasible_G", "violation")):
                raise IdentityConflict("Physical projection identity/coverage mismatch")
            if "run_id" in record and p["receipt_ref"]["run_id"] != record["run_id"]:
                raise IdentityConflict("Physical projection refers to another run")
            flags = [p[k][str(i)]["value"] for i in p["active_slots"]
                     for k in ("hover_by_slot", "path_by_slot", "net_by_slot")]
            flags += [pair["value"] for pair in p["sep_pairs"]]
            if p["physical_ok"] != all(v == 0 for v in flags):
                raise IdentityConflict("Physical projection contradicts its component flags")
            return
        raise RepairError("A trusted physical projection is required")

    def _project_record(self, record):
        """Admit only the trusted boundary's physical projection and original reference."""
        record = _allowed_record(record)
        self._validate_record(record)
        record.pop("receipt", None)
        return record

    @contextmanager
    def _interval(self):
        if self._active_clock is not None:
            yield
            return
        self._active_clock = time.monotonic()
        try:
            yield
        finally:
            self._tick()
            self._active_clock = None

    def _tick(self):
        if self._active_clock is not None:
            now = time.monotonic()
            self.state["elapsed_seconds"] += now-self._active_clock
            self._active_clock = now

    def charge_time(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("L2 interval duration must be nonnegative finite")
        self.state["elapsed_seconds"] += seconds
        self._save("external_interval_charged")

    def _save(self, event):
        self._tick()
        self.state["last_event"] = event
        if self.persist:
            self.persist(self.state if self.persist_live else deepcopy(self.state), event)
        self._tick()

    def _balances(self, *, inner=False):
        self._tick()
        poll = self.inner_budget if inner and self.inner_budget is not None else self.budget
        values = poll() if poll else {}
        return {"fe": min(self.limits["episode_fe"]-self.state["formal_fe"],
                          values.get("run_fe_remaining", self.limits["episode_fe"]),
                          values.get("l2_fe_remaining", self.limits["total_fe"])),
                "seconds": min(self.limits["episode_time_s"]-self.state["elapsed_seconds"],
                               values.get("l2_seconds_remaining", self.limits["total_time_s"]),
                               values.get("run_seconds_remaining", self.limits["total_time_s"]))}

    def _admitted(self):
        b = self._balances()
        return b["fe"] >= self.limits["reserve_fe"] and b["seconds"] > self.limits["reserve_time_s"]

    def _check_work(self, *, inner=True):
        if self._balances(inner=inner)["seconds"] <= self.limits["reserve_time_s"]:
            raise LocalStop("protected final-evaluation/closing time reached")

    def _remaining_solve_time(self):
        return min(self.limits["solver_time_limit_s"],
                   self._balances()["seconds"]-self.limits["reserve_time_s"])

    def _abnormal(self, reason):
        self.state["outcome"] = {"status": "ABNORMAL", "winner": None, "reason": str(reason)}
        self.state["stage"] = "ABNORMAL_CLOSE"
        self._save("abnormal")
        raise RepairError(str(reason))

    def _query(self, kind, positions=None, members=None, point=None):
        data = {"kind": kind, "u": self.raw["u"], "positions": positions,
                "members": members, "point": point}
        key = exact_token(data)
        old = self.state["query_cache"].get(key)
        if old is not None:
            # All episode consumers only inspect the cached physical report.
            return old["payload"] if self.fast_equivalent else deepcopy(old["payload"])
        self._check_work(inner=False)
        identity = self.evaluation_identity
        if kind == "path":
            result = self.aux.query_endpoint(point, identity, check_budget=self._check_work)
        else:
            layout = self.aux.seal_layout(self.raw["u"], positions, identity)
            if kind == "geometry":
                result = self.aux.check_geometry(layout, members, identity, check_budget=self._check_work)
            elif kind == "communication":
                result = self.aux.check_communication(layout, identity, check_budget=self._check_work)
            else:
                raise RepairError("Unknown auxiliary query kind")
        self.state["query_log"].append(deepcopy(result))
        if result["query_state"] == "complete":
            self.state["query_cache"][key] = deepcopy(result)
            self._save("auxiliary_"+kind+"_complete")
            return deepcopy(result["payload"])
        self._save("auxiliary_"+kind+"_"+result["query_state"])
        if result["query_state"] == "incomplete":
            raise LocalStop("auxiliary query incomplete: "+str(result["reason"]))
        self._abnormal("Auxiliary query error: "+str(result["reason"]))

    def _check_layout(self, visit, positions, *, paths=True):
        members = visit["group"]["members"]
        geo = self._query("geometry", positions, members)
        comm = self._query("communication", positions)
        protected = visit.get("protected")
        if protected is None:
            protected = [i for i, on in enumerate(self.raw["u"]) if on and i not in members
                         and comm["net_ok"][str(i)]]
            visit["protected"] = protected
            visit["entry_communication"] = deepcopy(comm)
            self._save("protected_set_frozen")
        net_ok = all(comm["net_ok"][str(i)] for i in set(members+protected))
        return self._finish_layout_check(visit, positions, paths, geo["group_geometry_ok"], net_ok)

    def _finish_layout_check(self, visit, positions, paths, geometry_ok, net_ok):
        members = visit["group"]["members"]
        failing = []
        if paths and geometry_ok and net_ok:
            for i in sorted(members):
                result = self._query("path", point=positions[i])
                if not result["reachable"]:
                    if any(f["slot"] == i and exact_token(f["point"]) == exact_token(positions[i])
                           for f in visit["fixed"]):
                        self._abnormal("Previously certified fixed point became unreachable")
                    failing.append(i)
        return {"geometry_ok": geometry_ok, "communication_ok": net_ok,
                "failing_paths": failing, "paths_checked": paths and geometry_ok and net_ok,
                "modification": modification_count(self.raw, positions, visit["group"],
                                                     self.limits)}

    def _static_points(self, slot):
        key = str(slot)
        if key not in self.state["static_points"]:
            self._check_work(inner=False)
            # The existing cursor implements exactly raw-first, then distance
            # and node-id. Save only its immutable node indices, not the graph.
            cursor = self.navigation.backup_cursor(self.raw["positions"][slot], slot=slot,
                                                   check_budget=self._check_work)
            self.state["static_points"][key] = {
                "node_ids": cursor.node_ids.tolist(), "include_raw": cursor._include_raw,
                "raw_point": deepcopy(self.raw["positions"][slot]),
                "sequence_ref": {"slot":slot,"raw_point":deepcopy(self.raw["positions"][slot]),
                                 "sort_rule":"raw-first-3d-distance-node-id-v1",
                                 "evaluation_identity":deepcopy(self.evaluation_identity)}}
            self.state["counts"]["point_sorts"] += 1
            self._save("static_backup_saved")
        return self.state["static_points"][key]

    def _next_point(self, visit, slot, prefix):
        static = self._static_points(slot)
        context = exact_token({"slot": slot, "external": visit["entry"], "prefix": prefix})
        rank = visit["point_cursors"].get(context, 0)
        size = len(static["node_ids"])+int(static["include_raw"])
        if rank >= size:
            return None
        self._check_work()
        is_raw = static["include_raw"] and rank == 0
        node = None if is_raw else static["node_ids"][rank-int(static["include_raw"])]
        point = deepcopy(static["raw_point"]) if is_raw else list(self.navigation.node_point(node))
        report = self._query("path", point=point)
        if not report["reachable"]:
            self._abnormal("Static reachable point failed the unified endpoint query")
        # Cursor and chosen point are committed together by _advance_points.
        return {"slot": slot, "point": point, "rank": rank, "node_id": node,
                "cursor_context": context, "path": report}

    def _advance_points(self, visit, append_slot=None):
        fixed = visit["fixed"]
        if append_slot is not None and not any(f["slot"] == append_slot for f in fixed):
            first = len(fixed)
        else:
            first = len(fixed)-1
        for index in range(first, -1, -1):
            slot = append_slot if index == len(fixed) else fixed[index]["slot"]
            prefix = deepcopy(fixed[:index])
            item = self._next_point(visit, slot, prefix)
            if item is None:
                continue
            visit["point_cursors"][item["cursor_context"]] = item["rank"]+1
            visit["fixed"] = prefix+[item]
            visit["attempt"] = None
            visit["stage"] = "PREPARE"
            visit.pop("hint", None)
            visit["last_change"] = {"kind": "fixed", "slot": slot, "point": item["point"]}
            if "restart_changed" in visit:
                visit["restart_changed"] = True
            self._save("fixed_point_advanced")
            return True
        return False

    def _fixed_conflict(self, visit):
        fixed = visit["fixed"]
        group = set(visit["group"]["members"])
        if not fixed:
            return False
        for offset, item in enumerate(fixed):
            points = [a["point"] for a in fixed[:offset]] + [visit["entry"]["positions"][i]
                for i, on in enumerate(self.raw["u"]) if on and i not in group]
            if any(distance(item["point"], p) < self.scene.d_safe-self.scene.tau_dist for p in points):
                return True
        return False

    def _new_visit(self, index):
        group = self.state["plan"]["groups"][index]
        visit = {"group": deepcopy(group), "entry": deepcopy(self.state["W"]),
                 "pass_id": self.state["pass_id"], "stage": "ENTRY", "protected": None,
                 "arrangement": None, "fixed": [], "point_cursors": {}, "attempt": None,
                 "solver_calls": 0, "attempts": {}, "skip": False, "result": None}
        bridge = self.state.get("bridge")
        if self.state["pass_id"] == 0 and bridge and bridge["solver_calls"]:
            members = group["members"]
            if len(members) == 1 and members[0] in (bridge["choice"]["entry"], bridge["choice"]["neighbor"]):
                # The joint launch used one original allowance for each participant.
                visit["solver_calls"] = bridge["solver_calls"]
                visit["prior_bridge_calls"] = bridge["solver_calls"]
        self.state["visits"][str(index)] = visit
        self._save("group_visit_created")
        return visit

    def _random_identity(self):
        eid = self.state["frozen"]["identity"]
        return {"pid": eid.get("pid"), "episode_ordinal": eid.get("episode_ordinal"),
                "raw_content_key": content_key(self.scene, self.raw["u"], self.raw["positions"]),
                "source_content_key": content_key(self.scene, self.source["u"], self.source["positions"])}

    def _ordinary_entry(self):
        return "TRY_BRIDGE" if "bridge" in self.state else "START_PASS"

    def _finish_gap(self, status, event=None):
        gap = self.state["gap"]
        gap["status"] = status
        if gap.get("allow_deep") is False:
            self.state.update(stage="NORMAL_CLOSE", stop_reason="one_short_repair_" + status)
        else:
            self.state["stage"] = self._ordinary_entry()
        self._save(event or "gap_" + status)

    def _try_gap(self):
        gap = self.state["gap"]
        plan = self.state["plan"]

        if not self._admitted():
            self.state.update(stage="NORMAL_CLOSE", stop_reason="resource_not_admitted")
            return
        if gap["status"] == "planning" and self.prepare_coverage is None:
            # A prior invocation began but did not publish a candidate.
            self._finish_gap("interrupted")
            return
        if gap["status"] in ("pending", "planning"):
            if self.prepare_coverage is None and not any(
                    self.raw["projection"]["net_by_slot"][str(i)]["value"] > 0 for i in plan["enabled_slots"]):
                self._finish_gap("ineligible")
                return
            if gap["status"] == "pending":
                gap["status"] = "planning"
                self._save("gap_planning")
            def path_ok(point):
                return self._query("path", point=point)["reachable"]
            if self.prepare_coverage is not None:
                # An interrupted pure preflight can be rebuilt until the geometry
                # and deep-work decision are sealed. No L3 call starts here.
                instruction = self.prepare_coverage(self._check_work, path_ok)
                if type(instruction["allow_deep"]) is not bool:
                    raise RepairError("Invalid deep-repair instruction")
                gap["allow_deep"] = instruction["allow_deep"]
                self.state["admitted"] = True
                candidate = instruction["candidate"]
            else:
                candidate = self.prepare_gap(self._check_work, path_ok)
            if candidate is None:
                self._finish_gap("no_candidate")
                return
            validate_candidate(self.scene, candidate["u"], candidate["positions"])
            positions = candidate["positions"]
            moved = [i for i in range(self.scene.m)
                     if exact_token(positions[i]) != exact_token(self.raw["positions"][i])]
            mutable = set(plan["enabled_slots"]) - set(plan["fixed_slots"])
            if self.coverage_mode == "joint_hover":
                required = [i for i in plan["enabled_slots"]
                            if self.raw["projection"]["hover_by_slot"][str(i)]["value"] > 0]
                move_scope_ok = len(required) > 2 and moved == required
            else:
                move_scope_ok = 1 <= len(moved) <= 2
            if (candidate["u"] != self.raw["u"] or not move_scope_ok
                    or sorted(candidate["moved_slots"]) != moved or not set(moved).issubset(mutable)
                    or not self._candidate_policy(positions)["passed"]):
                self._finish_gap("outside_scope")
                return
            gap["candidate"] = {"positions": deepcopy(positions), "moved": moved}
            gap["status"] = "prepared"
            self._save("gap_prepared")

        positions, moved = gap["candidate"]["positions"], gap["candidate"]["moved"]
        active = plan["enabled_slots"]
        # A stationary slot retains its certified raw path. Geometry and radio
        # depend on other slots, so check the entire active layout for both.
        path_flags = self.raw["projection"]["path_by_slot"]
        if (any(path_flags[str(i)]["value"] > 0 for i in active if i not in moved)
                or not self._query("geometry", positions, active)["group_geometry_ok"]
                or not all(self._query("communication", positions)["net_ok"].values())
                or any(not self._query("path", point=positions[i])["reachable"] for i in moved)):
            self._finish_gap("precheck_failed")
            return
        self.state["admitted"] = True
        self.state["W"] = {"u": deepcopy(self.raw["u"]), "positions": deepcopy(positions)}
        gap["status"] = "awaiting_classification"
        self.state["stage"] = "CHECK_COMPLETE"
        self._save("gap_passed")

    def _try_bridge(self):
        from .l2_bridge import bridge_problem, select_bridge

        bridge = self.state["bridge"]
        communication = self._query("communication", self.raw["positions"])
        if bridge["status"] == "pending":
            bridge["net_before"] = sum(communication["net_ok"].values())
            bridge["choice"] = select_bridge(self.scene, self.raw["positions"], self.state["plan"], communication)
            bridge["status"] = "chosen" if bridge["choice"] else "ineligible"
            self._save("bridge_choice_saved")
        if bridge["status"] == "chosen":
            if bridge["solver_calls"] and bridge["result"] is None:
                # Recovery after a charged launch with no sealed output. The raw has
                # exactly one bridge attempt, so give the balance to ordinary repair.
                bridge["status"] = "interrupted"
            elif bridge["result"] is None:
                problem = bridge_problem(self.scene, self.raw, self.source, bridge["choice"], communication,
                                         self.state["frozen"]["run_seed"], self._random_identity(), self._check_work)
                if problem is None:
                    bridge["status"] = "rejected"
                else:
                    bridge["result"] = self._solve(bridge, problem)
                    self._save("bridge_result_saved")
        if bridge["status"] == "chosen":
            result = bridge["result"]
            if result["status"] == "ABNORMAL":
                self._abnormal("Bridge solver error: " + str(result))
            if result["status"] == "PAUSED":
                bridge["status"] = "interrupted"
                self._save("bridge_solver_paused")
                raise RepairPaused("Paused incomplete bridge solve")
            if result["status"] == "LOCAL_SOLVED":
                choice = bridge["choice"]
                group = {"members": sorted((choice["entry"], choice["neighbor"]))}
                protected = [int(i) for i, ok in communication["net_ok"].items() if ok]
                visit = {"group": group, "protected": protected, "fixed": []}
                checks = self._check_layout(visit, result["positions"])
                bridge["checks"] = checks
                after = self._query("communication", result["positions"])
                bridge["net_after"] = sum(after["net_ok"].values())
                if (checks["geometry_ok"] and checks["communication_ok"] and checks["paths_checked"]
                        and not checks["failing_paths"] and checks["modification"]["passed"]):
                    # As in group_committed, transport only the solved slots. Retain
                    # even the original numeric representation of fixed coordinates.
                    bridge["positions"] = deepcopy(self.raw["positions"])
                    for slot in group["members"]:
                        bridge["positions"][slot] = deepcopy(result["positions"][slot])
                    bridge["status"] = "applied"
            if bridge["status"] == "chosen":
                bridge["status"] = "rejected"
        self.state["stage"] = "START_PASS"
        self._save("bridge_finished")

    def _arrange(self, visit):
        from .l2_arrangements import create_visit, copy_arrangement_progress
        index = self.state["group_cursor"]
        previous = self.state["last_visits"].get(str(index))
        directive = self.state["restart"]
        selected = directive["visit"] if directive and directive["group_index"] == index else previous
        same = selected is not None and exact_token(selected["entry"]) == exact_token(visit["entry"])
        if same and selected.get("arrangement") is not None:
            visit["arrangement"] = (copy_arrangement_progress(selected["arrangement"])
                                    if self.axis_conflict_ranges else deepcopy(selected["arrangement"]))
            visit["fixed"] = deepcopy(selected["fixed"])
            visit["point_cursors"] = deepcopy(selected["point_cursors"])
        else:
            if directive and directive["group_index"] == index:
                raise RepairError("Concrete restart arrangement cannot be applied to its original environment")
            random_identity = self._random_identity()
            def save_arrangement(arrangement):
                visit["arrangement"] = arrangement
                self._save("arrangement_progress")
            visit["arrangement"] = create_visit(
                self.scene, self.raw, self.source, visit["entry"], visit["group"],
                run_seed=self.state["frozen"]["run_seed"], episode_identity=random_identity,
                scene_hash=self.scene.config_hash, communication_report=visit["entry_communication"],
                checkpoint=visit["arrangement"], persist=save_arrangement, budget_check=self._check_work,
                _share_catalogs=True)
        self._save("arrangement_created")

    def _advance_ordinary(self, visit, labels=(), only_preferred=False):
        from .l2_arrangements import advance_arrangement, arrangement_identity, copy_arrangement_progress
        if self.axis_conflict_ranges and not visit["fixed"] and visit.get("axis_tail_exhausted"):
            return False
        initial_advances = len(visit["arrangement"]["advances"])
        def persist_arrangement(arrangement):
            visit["arrangement"] = arrangement
            if (len(arrangement["advances"]) > initial_advances and
                    arrangement_identity(arrangement, visit["fixed"]) not in arrangement["tried"]):
                visit["attempt"] = None
                visit["stage"] = "PREPARE"
                visit.pop("hint", None)
                visit["last_change"] = {"kind":"ordinary", "arrangement":copy_arrangement_progress(arrangement)}
                if "restart_changed" in visit:
                    visit["restart_changed"] = True
            self._save("arrangement_advance_progress")
        changed = advance_arrangement(self.scene, self.raw, visit["entry"], visit["arrangement"],
                                      preferred_labels=labels, fixed_points=visit["fixed"],
                                      only_preferred=only_preferred, budget_check=self._check_work,
                                      persist=persist_arrangement, _share_catalogs=True,
                                      _fast_binding=self.fast_equivalent)
        if changed:
            # The callback committed the first untried change, including its restart state.
            self._save("ordinary_arrangement_advanced")
        return changed

    def _advance_failure(self, visit, labels=(), diagnosed=False):
        if visit["fixed"]:
            if diagnosed and labels and self._advance_ordinary(visit, labels, only_preferred=True):
                return True
            return self._advance_points(visit)
        return self._advance_ordinary(visit, labels)

    def _key(self, visit, arrangement_key=None):
        from .l2_arrangements import arrangement_identity
        if arrangement_key is None:
            arrangement_key = arrangement_identity(visit["arrangement"], visit["fixed"])
        return exact_token({"entry": visit["entry"], "group": visit["group"],
                           "arrangement": arrangement_key})

    def _expand_ranges_at_cap(self, visit):
        # A paid-call cap must not hide a cached success following previously
        # covered failures. Rebuild the scalar path only for this rare revisit.
        from .l2_arrangements import covered_arrangement_keys
        arrangement = visit["arrangement"]
        environment = arrangement["environment_identity"]
        ranges = self.state["axis_covered_ranges"].get(environment)
        if ranges:
            for proof in ranges:
                for key in covered_arrangement_keys(self.scene, self.raw, visit["entry"], arrangement,
                                                     visit["group"], proof, self._check_work):
                    self.state["terminal_attempts"].setdefault(key, "axis_bounds_conflict")
            del self.state["axis_covered_ranges"][environment]
            self._save("axis_covered_terminals_expanded")

    def _solve(self, visit, problem, *, feasibility_only=False, retry_reserve=False,
               reuse_preparation=False):
        from .l2_solver import solve_problem
        def started():
            if visit["solver_calls"] >= self.limits["group_solver_calls"]:
                raise LocalStop("GroupVisit solve count exhausted")
            visit["solver_calls"] += 1
            self.state["counts"]["solves"] += 1
            if feasibility_only:
                self.state["counts"]["diagnostic_solves"] += 1
            self._save("diagnostic_solve_started" if feasibility_only else "local_solve_started")
        limit = self._remaining_solve_time()
        if retry_reserve:
            limit = min(self.limits["solver_time_limit_s"],
                        self._balances()["seconds"]-self.limits["reserve_time_s"]
                        -self.limits["solver_time_limit_s"])
        if limit <= 0:
            raise LocalStop("No effective solve time")
        return solve_problem(self.scene, problem, time_limit=limit, on_start=started,
                             budget_check=self._check_work, feasibility_only=feasibility_only,
                             **({"reuse_preparation": True} if reuse_preparation else {}))

    def _diagnose(self, visit, attempt):
        problem = attempt["problem"]
        if attempt.get("diagnostic") is None:
            # Assemblers order blocks by face, separation, parent, fixed.
            attempt["diagnostic"] = {"cursor": 0, "retained": list(range(len(problem["blocks"]))),
                                      "result": None, "complete": False}
            self._save("diagnosis_prepared")
        diagnostic = attempt["diagnostic"]
        while diagnostic["cursor"] < len(problem["blocks"]):
            i = diagnostic["cursor"]
            if diagnostic["result"] is None:
                if (visit["solver_calls"]+2 > self.limits["group_solver_calls"] or
                        self._balances()["seconds"]-self.limits["reserve_time_s"]
                        <= self.limits["solver_time_limit_s"]):
                    break
                retained = [j for j in diagnostic["retained"] if j != i]
                copy = problem.copy() if self.fast_equivalent else deepcopy(problem)
                copy["blocks"] = [copy["blocks"][j] for j in retained]
                diagnostic["result"] = self._solve(visit, copy, feasibility_only=True, retry_reserve=True)
                self._save("diagnostic_result_saved")
            result = diagnostic["result"]
            if result["status"] == "ABNORMAL":
                self._abnormal("Diagnostic solver error: "+str(result))
            if result["status"] == "PAUSED":
                diagnostic["result"] = None
                self._save("diagnostic_solver_paused")
                raise RepairPaused("Paused incomplete diagnostic solve")
            if result["status"] == "LOCAL_INFEASIBLE" and i in diagnostic["retained"]:
                diagnostic["retained"].remove(i)
            diagnostic["cursor"] += 1
            diagnostic["result"] = None
            self._save("diagnostic_block_committed")
        diagnostic["complete"] = True
        self._save("diagnosis_complete")
        return [problem["blocks"][i]["label"] for i in diagnostic["retained"]]

    def _finish_attempt(self, visit, reason):
        from .l2_arrangements import mark_tried
        attempt = visit["attempt"]
        if attempt:
            attempt["terminal"] = True
            attempt["reason"] = reason
            # A prepared problem is read-only, including during deletion diagnostics.
            immutable = {id(attempt["problem"]): attempt["problem"]} if self.fast_equivalent else None
            visit["attempts"][attempt["key"]] = deepcopy(attempt, immutable)
            self.state["terminal_attempts"][attempt["key"]] = reason
            known = attempt["problem"]["arrangement_identity"] if self.fast_equivalent else None
            mark_tried(visit["arrangement"], visit["fixed"], _identity=known)
        self._save("attempt_terminal")

    def _repair_group(self, visit):
        from .l2_arrangements import arrangement_identity, build_problem
        while True:
            if visit["stage"] == "READY":
                return True
            if visit["stage"] == "EXHAUSTED":
                return False
            self._check_work()
            if visit["stage"] == "ENTRY":
                checks = self._check_layout(visit, visit["entry"]["positions"])
                visit["entry_checks"] = checks
                if (checks["geometry_ok"] and checks["communication_ok"] and
                        checks["paths_checked"] and not checks["failing_paths"] and checks["modification"]["passed"]):
                    visit.update(skip=True, result=deepcopy(visit["entry"]["positions"]), stage="READY")
                    self._save("group_skip_saved")
                    return True
                visit["stage"] = "ARRANGE"
                self._save("entry_checks_saved")
            elif visit["stage"] == "ARRANGE":
                if visit["arrangement"] is None or visit["arrangement"]["phase"] not in ("complete", "unavailable"):
                    self._arrange(visit)
                if visit["arrangement"]["phase"] == "unavailable":
                    visit.update(stage="EXHAUSTED", reason=visit["arrangement"]["unavailable_reason"])
                    self._save("arrangement_unavailable")
                    continue
                checks = visit["entry_checks"]
                if checks["paths_checked"] and checks["failing_paths"] and not visit["fixed"]:
                    visit["path_action"] = min(checks["failing_paths"])
                    visit["stage"] = "PATH_ADVANCE"
                else:
                    visit["stage"] = "PREPARE"
                self._save("group_arranged")
            elif visit["stage"] == "PATH_ADVANCE":
                if not self._advance_points(visit, visit.get("path_action")):
                    visit["reason"] = "path_catalog_exhausted"
                    visit["stage"] = "EXHAUSTED"
                    self._save("path_exhausted")
            elif visit["stage"] == "PREPARE":
                if self._fixed_conflict(visit):
                    if not self._advance_points(visit):
                        visit.update(stage="EXHAUSTED", reason="fixed_point_conflict_exhausted")
                        self._save("fixed_conflict_exhausted")
                    continue
                arrangement_key = (arrangement_identity(visit["arrangement"], visit["fixed"])
                                   if self.fast_equivalent else None)
                key = self._key(visit, arrangement_key)
                if key in self.state["successful_groups"]:
                    visit.update(result=deepcopy(self.state["successful_groups"][key]), stage="READY")
                    self.state["counts"]["replays"] += 1
                    self._save("successful_group_replayed")
                    return True
                if (self.axis_conflict_ranges and not visit["fixed"]
                        and visit["solver_calls"] >= self.limits["group_solver_calls"]
                        and key not in self.state["terminal_attempts"]):
                    self._expand_ranges_at_cap(visit)
                if key in self.state["terminal_attempts"]:
                    if not self._advance_failure(visit):
                        visit.update(stage="EXHAUSTED", reason="arrangements_exhausted")
                        self._save("repeated_arrangement_exhausted")
                    continue
                problem = build_problem(self.scene, self.raw, visit["entry"], visit["arrangement"], visit["fixed"],
                                        _fast_binding=self.fast_equivalent, _identity=arrangement_key)
                visit["attempt"] = {"key": key, "problem": problem, "result": None,
                                    "diagnostic": None, "terminal": False}
                visit["stage"] = "SOLVE"
                self._save("attempt_prepared")
            elif visit["stage"] == "SOLVE":
                attempt = visit["attempt"]
                if attempt["result"] is None:
                    fixed_slots = {b["slot"] for b in attempt["problem"]["blocks"] if b["kind"] == "fixed"}
                    if (visit["solver_calls"] >= self.limits["group_solver_calls"] and
                            not set(visit["group"]["members"]) <= fixed_slots):
                        visit.update(stage="EXHAUSTED", reason="group_solver_limit")
                        self._save("group_solver_limit")
                        continue
                    if self.axis_precheck and not fixed_slots:
                        from .l2_solver import SolverError, axis_conflict_witness, validate_problem
                        problem = attempt["problem"]
                        try:
                            witness = axis_conflict_witness(problem) if self.fast_equivalent else None
                            if not self.fast_equivalent or witness is not None:
                                # With no witness the solver validates the whole problem during assembly.
                                validate_problem(self.scene, problem)
                            if not self.fast_equivalent:
                                witness = axis_conflict_witness(problem)
                        except (SolverError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
                            self._abnormal("Invalid local arrangement before axis check: " + str(exc))
                        if witness is not None:
                            # This read-only structural check never launches a solve.
                            # Use the usual inner work gate; the next real solve
                            # must still pass its own full admission.
                            self._check_work()
                            attempt["axis_conflict"] = witness
                            # The terminal checkpoint must already point to ADVANCE.
                            # Reopening it must not count or screen this attempt twice.
                            visit["stage"] = "ADVANCE"
                            visit.pop("hint", None)
                            self.state["counts"]["axis_skips"] += 1
                            self._finish_attempt(visit, "axis_bounds_conflict")
                            continue
                    attempt["result"] = self._solve(visit, attempt["problem"])
                    self._save("local_result_saved")
                result = attempt["result"]
                status = result["status"]
                if status == "ABNORMAL":
                    self._abnormal("Local solver error: "+str(result))
                if status == "PAUSED":
                    attempt["result"] = None
                    self._save("local_solver_paused")
                    raise RepairPaused("Paused incomplete local solve")
                if status == "LOCAL_SOLVED":
                    visit["stage"] = "POSTCHECK"
                elif status == "LOCAL_INFEASIBLE":
                    visit["stage"] = "DIAGNOSE"
                else:
                    self._finish_attempt(visit, status)
                    visit["stage"] = "ADVANCE"
                self._save("solver_status_classified")
            elif visit["stage"] == "DIAGNOSE":
                visit["hint"] = self._diagnose(visit, visit["attempt"])
                self._finish_attempt(visit, "LOCAL_INFEASIBLE")
                visit["stage"] = "ADVANCE"
                self._save("diagnostic_hint_saved")
            elif visit["stage"] == "POSTCHECK":
                positions = visit["attempt"]["result"]["positions"]
                checks = self._check_layout(visit, positions)
                visit["postchecks"] = checks
                if not checks["geometry_ok"] or not checks["communication_ok"]:
                    self._finish_attempt(visit, "actual_predicate_rejection")
                    visit["stage"] = "ADVANCE"
                elif checks["failing_paths"]:
                    pending = [i for i in checks["failing_paths"] if not any(f["slot"] == i for f in visit["fixed"])]
                    self._finish_attempt(visit, "path_rejection")
                    visit["path_action"] = min(pending) if pending else None
                    visit["stage"] = "PATH_ADVANCE"
                elif not checks["modification"]["passed"]:
                    self._finish_attempt(visit, "modification_policy_rejection")
                    visit["stage"] = "ADVANCE"
                else:
                    visit.update(result=deepcopy(positions), stage="READY")
                    self.state["successful_groups"][visit["attempt"]["key"]] = deepcopy(positions)
                    self._finish_attempt(visit, "GROUP_READY")
                self._save("postchecks_classified")
            elif visit["stage"] == "ADVANCE":
                hint = visit.get("hint", [])
                attempt = visit.get("attempt") or {}
                if (self.axis_conflict_ranges and not visit["fixed"] and not hint
                        and attempt.get("reason") == "axis_bounds_conflict"):
                    from .l2_arrangements import prune_axis_conflict_range
                    proof = prune_axis_conflict_range(visit["arrangement"], attempt["axis_conflict"])
                    if proof is not None:
                        proof["from_attempt_key"] = attempt["key"]
                        visit.setdefault("axis_conflict_ranges", []).append(proof)
                        environment = visit["arrangement"]["environment_identity"]
                        self.state["axis_covered_ranges"].setdefault(environment, []).append(proof)
                        self.state["counts"]["axis_range_advances"] += sum(
                            span["last"] - span["first"] + 1 for span in proof["ranges"])
                        if proof["tail_exhausted"]:
                            visit.update(stage="EXHAUSTED", reason="arrangements_exhausted",
                                         axis_tail_exhausted=True)
                            self.state["counts"]["axis_tail_closures"] += 1
                        visit["attempt"] = None
                        self._save("axis_conflict_range_pruned")
                        continue
                if not self._advance_failure(visit, hint, diagnosed=bool(hint)):
                    visit.update(stage="EXHAUSTED", reason="arrangements_exhausted")
                    self._save("group_exhausted")
            else:
                self._abnormal("Unknown GroupVisit stage: "+visit["stage"])

    def _restart(self):
        if not self._admitted():
            return False
        group_count = len(self.state["plan"]["groups"])
        if self.state["restart_mode"] == "FAILURE":
            failure = self.state["failure_group"]
            order = list(range(failure-1, -1, -1))+[failure]
        else:
            order = list(range(group_count-1, -1, -1))
        if self.state["restart_search"] is None:
            self.state["restart_search"] = {"order":order,"cursor":0,"trial":None}
            self._save("restart_search_started")
        search = self.state["restart_search"]
        while search["cursor"] < len(search["order"]):
            index = search["order"][search["cursor"]]
            original = self.state["visits"].get(str(index))
            if original is None or original["skip"] or original["arrangement"] is None:
                search["cursor"] += 1
                self._save("restart_group_skipped")
                continue
            if search["trial"] is None:
                if self.axis_conflict_ranges:
                    from .l2_arrangements import copy_arrangement_progress
                    # Restart trials only advance these cursors. Results and
                    # catalogue entries from the completed visit stay read-only.
                    search["trial"] = {**original,
                        "arrangement": copy_arrangement_progress(original["arrangement"]),
                        "point_cursors": original["point_cursors"].copy(),
                        "fixed": original["fixed"].copy()}
                else:
                    search["trial"] = deepcopy(original)
                search["trial"]["restart_changed"] = False
                self._save("restart_trial_saved")
            trial = search["trial"]
            if trial["restart_changed"]:
                changed = True
            elif trial["fixed"]:
                changed = self._advance_points(trial)
                if not changed:
                    changed = self._advance_ordinary(trial)
            else:
                changed = self._advance_ordinary(trial)
            if not changed:
                search["cursor"] += 1
                search["trial"] = None
                self._save("restart_trial_exhausted")
                continue
            # The target and every earlier successful visit retain exact old
            # arrangements. Later groups are rebuilt when their environment differs.
            # START_PASS allocates a new visit map before making any changes.
            self.state["last_visits"] = (self.state["visits"] if self.axis_conflict_ranges
                                         else deepcopy(self.state["visits"]))
            self.state["restart"] = {"group_index": index, "visit": trial,
                                     "change": (trial["last_change"] if self.axis_conflict_ranges
                                                else deepcopy(trial["last_change"]))}
            self.state["counts"]["restarts"] += 1
            self.state["restart_search"] = None
            self.state["stage"] = "START_PASS"
            self._save("restart_directive_saved")
            return True
        self.state["restart_search"] = None
        self._save("restart_search_exhausted")
        return False

    def _candidate_policy(self, positions):
        if any(exact_token(positions[i]) != exact_token(self.raw["positions"][i])
               for i in self.state["plan"]["fixed_slots"]):
            self._abnormal("A raw-normal fixed slot was moved")
        if any(exact_token(positions[i]) != exact_token(self.raw["positions"][i])
               for i, on in enumerate(self.raw["u"]) if not on):
            self._abnormal("An inactive raw latent coordinate was changed")
        reports = [modification_count(self.raw, positions, group, self.limits)
                   for group in self.state["plan"]["groups"]]
        return {"passed": all(r["passed"] for r in reports), "groups": reports}

    def _classify(self):
        record = self.state["received_record"]
        if record is None:
            self._abnormal("Missing saved original formal record")
        pending = self.state["pending_candidate"]
        if _status(record) == "implementation_error":
            self._abnormal("Formal L3 returned implementation_error")
        candidate = {**deepcopy(record), "u": deepcopy(pending["u"]),
                     "positions": deepcopy(pending["positions"])}
        policy = self._candidate_policy(candidate["positions"])
        if not any(r["call_id"] == record["call_id"] for r in self.state["records"]):
            self.state["records"].append(deepcopy(record))
        early_winner = None
        gap = self.state.get("gap")
        is_gap = gap is not None and gap["status"] == "awaiting_classification"
        needs_formal_legal = is_gap or self.prepare_coverage is not None
        if policy["passed"] and _physical(record) and (not needs_formal_legal or _status(record) == "feasible_G"):
            from .l1_math import jv_match
            matching = jv_match(self.scene, self.raw, candidate, pure_positions=True)
            key = content_key(self.scene, candidate["u"], candidate["positions"])
            if not any(item["content_key"] == key for item in self.state["qualified"]):
                qualified = {"record": candidate, "content_key": key,
                    "modification": policy, "matching": matching, "cost": matching["cost"]}
                if self.qualified_return_reason is not None and _status(record) == "feasible_G":
                    # Only L1 sees the objective. The callback reads an existing receipt.
                    reason = self.qualified_return_reason(record["call_id"])
                    if reason is not None:
                        self.state["stop_reason"] = reason
                        early_winner = qualified
                self.state["qualified"].append(qualified)
        if record["call_id"] not in self.state["accepted_calls"]:
            self.state["accepted_calls"].append(record["call_id"])
        self.state["pending_candidate"] = self.state["received_record"] = None
        if is_gap:
            gap["call_id"] = record["call_id"]
            gap["status"] = "legal" if early_winner is not None else "rejected"
        if early_winner is not None:
            # Commit classification and the triggering winner in one checkpoint.
            # Recovery cannot select a previous, lower-displacement candidate instead.
            self._close(early_winner)
            return
        if is_gap:
            self._finish_gap("rejected", "gap_formal_rejected")
            return
        self.state["restart_mode"] = "COMPLETE_PASS"
        self.state["stage"] = "SELECT_RESTART"
        self._save("candidate_classified")

    def mark_started(self, call_id):
        if call_id in self.state["started_calls"]:
            return
        pending = self.state["pending_candidate"]
        if pending is None or self.state["stage"] != "AWAIT_FORMAL":
            self._abnormal("Formal L2 start lacks its original pending candidate")
        if pending.get("started_call_id") is not None:
            self._abnormal("A second request attempted to replace an unresolved original")
        if self.state["formal_fe"] >= self.limits["episode_fe"]:
            self._abnormal("Formal L2 start exceeds its frozen quota")
        pending["started_call_id"] = call_id
        self.state["started_calls"].append(call_id)
        self.state["formal_fe"] += 1
        self._save("formal_started")

    def accept(self, record):
        with self._interval():
            record = self._project_record(record)
            pending = self.state["pending_candidate"]
            if pending is None:
                if record["call_id"] in self.state["accepted_calls"]:
                    old = next(r for r in self.state["records"] if r["call_id"] == record["call_id"])
                    if exact_token(old) != exact_token(record):
                        self._abnormal("Conflicting repeat of original L2 receipt")
                    return
                self._abnormal("Receipt without its sealed pending repair candidate")
            if content_key(self.scene, record["u"], record["positions"]) != pending["content_key"]:
                self._abnormal("Receipt content differs from original sealed repair candidate")
            if not self.fast_equivalent:
                self._validate_record(record)
            started = pending.get("started_call_id")
            if started is not None and record["call_id"] != started:
                self._abnormal("Replacement call_id is not the original pending request")
            if started is None:
                # A trusted receipt confirms a real entry after a crash between
                # the ledger's started event and this sub-ledger's snapshot.
                self.mark_started(record["call_id"])
            self.state["received_record"] = record
            self.state["stage"] = "SAVE_CANDIDATE"
            self._save("formal_record_saved")
            self._classify()

    def stop_normal(self, reason):
        with self._interval():
            pending = self.state["pending_candidate"]
            if pending and pending.get("started_call_id") is not None and self.state["received_record"] is None:
                raise PendingWork("Cannot normally close an unresolved formal L2 request")
            if self.state["received_record"] is not None:
                self._classify()
            if self.state["outcome"] is not None:
                return deepcopy(self.state["outcome"])
            self.state["stop_reason"] = reason
            self.state["stage"] = "NORMAL_CLOSE"
            return self._close()

    def _close(self, winner=None):
        pending = self.state["pending_candidate"]
        if pending and pending.get("started_call_id") is not None:
            raise PendingWork("Unresolved L2 formal work prevents normal close")
        if self.state["outcome"] is None:
            best = winner if winner is not None else min(self.state["qualified"], key=lambda q: q["cost"], default=None)
            self.state["outcome"] = {"status": "NORMAL_WINNER" if best else "NORMAL_NO_NEW",
                "winner": deepcopy(best["record"]) if best else None,
                "reason": self.state["stop_reason"] or "arrangements_exhausted",
                "matching": deepcopy(best["matching"]) if best else None}
            self.state["stage"] = "DONE"
            self._save("normal_close_saved")
        return deepcopy(self.state["outcome"])

    def next_candidate(self):
        from .l2_arrangements import build_group_plan
        with self._interval():
            while self.state["outcome"] is None:
                stage = self.state["stage"]
                try:
                    if (self.admit_backup is not None and stage in ("START_PASS", "SELECT_RESTART")
                            and not self.admit_backup()):
                        self.state.update(stage="NORMAL_CLOSE", stop_reason="leader_update_budget_reserved")
                        continue
                    if stage == "BUILD_PLAN":
                        if not self._admitted():
                            self.state.update(stage="NORMAL_CLOSE", stop_reason="resource_not_admitted")
                            continue
                        self.state["plan"] = build_group_plan(self.scene, self.raw, self.source,
                                                             k0=self.limits["k0"], rho=self.limits["rho"])
                        if self.coverage_mode == "backup":
                            self.state["gap"].update(status="short_move_limit", allow_deep=True)
                            self.state["stage"] = self._ordinary_entry()
                        else:
                            self.state["stage"] = "TRY_GAP" if "gap" in self.state else self._ordinary_entry()
                        self._save("raw_plan_frozen")
                    elif stage == "TRY_GAP":
                        self._try_gap()
                    elif stage == "TRY_BRIDGE":
                        self._try_bridge()
                    elif stage == "START_PASS":
                        if not self._admitted():
                            self.state.update(stage="NORMAL_CLOSE", stop_reason="resource_exhausted")
                            continue
                        self.state["admitted"] = True
                        self.state["W"] = _layout(self.raw)
                        bridge = self.state.get("bridge")
                        if bridge and bridge["status"] == "applied" and self.state["pass_id"] == -1:
                            self.state["W"]["positions"] = deepcopy(bridge["positions"])
                            bridge["active_pass"] = True
                        self.state["visits"] = {}
                        self.state["group_cursor"] = 0
                        self.state["pass_id"] += 1
                        self.state["stage"] = "VISIT_GROUP"
                        self._save("pass_started")
                    elif stage == "VISIT_GROUP":
                        index = self.state["group_cursor"]
                        if index == len(self.state["plan"]["groups"]):
                            self.state["stage"] = "CHECK_COMPLETE"
                            self._save("all_groups_complete")
                            continue
                        visit = self.state["visits"].get(str(index)) or self._new_visit(index)
                        if self._repair_group(visit):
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
                        if not self._candidate_policy(current["positions"])["passed"]:
                            self.state.update(stage="SELECT_RESTART", restart_mode="COMPLETE_PASS",
                                              stop_reason="modification_policy_rejection")
                            self._save("complete_policy_rejected")
                            continue
                        key = content_key(self.scene, current["u"], current["positions"])
                        self.state["candidate_serial"] += 1
                        pending = {**deepcopy(current), "velocity": [[0.,0.,0.] for _ in current["u"]],
                            "content_key": key, "episode_candidate_id": self.state["candidate_serial"],
                            "started_call_id": None}
                        self.state["pending_candidate"] = pending
                        old = next((r for r in self.state["records"]
                                    if content_key(self.scene,r["u"],r["positions"]) == key), None)
                        if old is not None:
                            self.state["received_record"] = deepcopy(old)
                            self.state["counts"]["reuses"] += 1
                            self.state["stage"] = "SAVE_CANDIDATE"
                            self._save("original_receipt_referenced")
                        elif self._balances()["fe"] >= 1 and self._balances()["seconds"] > 0:
                            self.state["stage"] = "AWAIT_FORMAL"
                            self._save("formal_candidate_sealed")
                            return deepcopy(pending)
                        else:
                            self.state.update(stage="NORMAL_CLOSE", stop_reason="formal_launch_not_admitted")
                    elif stage == "AWAIT_FORMAL":
                        pending = self.state["pending_candidate"]
                        if self.state["received_record"] is not None:
                            self.state["stage"] = "SAVE_CANDIDATE"
                        elif pending.get("started_call_id") is None:
                            return deepcopy(pending)
                        else:
                            raise PendingWork("Original formal repair has started without a trusted receipt")
                    elif stage == "SAVE_CANDIDATE":
                        self._classify()
                    elif stage == "SELECT_RESTART":
                        bridge = self.state.get("bridge")
                        if bridge and bridge["active_pass"]:
                            # A restart directive computed in a bridged environment cannot
                            # be replayed against raw. Return to the original first pass.
                            bridge["active_pass"] = False
                            self.state.update(stage="START_PASS", restart=None, restart_mode=None,
                                              failure_group=None, stop_reason=None)
                            self._save("bridge_fallback_pass")
                            continue
                        if not self._restart():
                            self.state["stage"] = "NORMAL_CLOSE"
                            self.state["stop_reason"] = self.state["stop_reason"] or "arrangements_or_resources_exhausted"
                            self._save("no_further_restart")
                    elif stage == "NORMAL_CLOSE":
                        self._close()
                    elif stage == "ABNORMAL_CLOSE":
                        raise RepairError(self.state["outcome"]["reason"])
                    else:
                        self._abnormal("Unknown episode stage: "+stage)
                except LocalStop as exc:
                    # Partial entry checks and partial backup reads are never
                    # treated as passes or exhausted static catalogues.
                    self.state.update(stage="NORMAL_CLOSE", stop_reason="resource_stop: "+str(exc))
                    self._save("local_resource_stop")
            return None
