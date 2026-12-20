"""Frozen first-layer host for staged, optional-L2 correctness fixtures.

This entry point runs labelled correctness fixtures. It does not expose tuning
or formal experiments. Formal facts always come from the existing L3 evaluator;
search state and original receipt ownership are saved separately.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import time
import uuid

from .ledger import (RunLedger, PendingWork, IntegrityError, IdentityConflict,
                     canonical_bytes, _publish)
from .resources import ResourceLimits, ResourceMonitor, ResourceError
from .runtime import environment_manifest, fingerprint_sources


METHOD = "factor-scheduled-pso/20261104-v7"
INITIALIZATION = "init-feasible-witness/20261104-v4"
BRANCH_PROPOSAL = "l1-branch-exchange/v2"
JOINT_WINDOW_S = 60.0
JOINT_FORMAL_RESERVE_S = 10.0
JOINT_PARENT_FOLLOWUP = "joint_parent_followup"


@dataclass(frozen=True)
class L1Config:
    population: int = 40
    max_fe: int = 11212
    run_seed: int = 0
    omega: float = 0.7
    c_learn: float = 1.5
    hist_capacity: int = 8
    archive_per_pid: int = 25
    host_policy: str = "factor_scheduled"
    l2_enabled: bool = False
    purpose: str = "l1_correctness"
    checkpoint_initialization: bool = True
    round_end_snapshots_only: bool = False
    l2_axis_precheck: bool = False
    protect_connected_reset: bool = False
    l2_axis_conflict_ranges: bool = False
    cuda_init_verified: bool = False
    branch_exchange: bool = False
    l2_bridge_first: bool = False
    l2_fast_equivalent: bool = False
    l2_return_policy: str = "original"
    l2_gap_first: bool = False
    l2_coverage_first: bool = False
    l2_selective_repair: bool = False
    l2_joint_reconnection: bool = False
    l2_parent_followup: bool = False
    l2_short_connectivity_precheck: bool = False
    l2_reserve_leader_update: bool = False
    l2_uncovered_reconnection: bool = False
    l2_site_refinement: bool = False
    l2_rollback_preflight: bool = False
    l2_method: str = "v1"

    def plan_configuration(self):
        configuration = asdict(self)
        if self.l2_method == "v1":
            del configuration["l2_method"]
        return configuration

    def validate(self):
        if self.l2_method not in ("v1", "v3.1"):
            raise ValueError("Unknown L2 method")
        if self.l2_method == "v3.1":
            if not (self.l2_enabled and self.l2_return_policy == "first_legal"
                    and self.l2_joint_reconnection and self.l2_uncovered_reconnection):
                raise ValueError("L2 v3.1 requires enabled L2, first_legal and both joint classes")
            if any((self.l2_coverage_first, self.l2_selective_repair,
                    self.l2_short_connectivity_precheck, self.l2_reserve_leader_update,
                    self.l2_rollback_preflight, self.l2_site_refinement,
                    self.l2_gap_first, self.l2_bridge_first)):
                raise ValueError("L2 v3.1 cannot use legacy repair gates or site refinement")
        if type(self.population) is not int or self.population < 3:
            raise ValueError("N_pop must be an integer >= 3, before preprocessing")
        if type(self.max_fe) is not int or self.max_fe < 1:
            raise ValueError("B_max must be a positive integer")
        if type(self.run_seed) is not int:
            raise ValueError("run_seed must be an integer")
        if type(self.l2_enabled) is not bool or self.purpose != "l1_correctness":
            raise ValueError("Only explicitly configured correctness runs are implemented")
        if type(self.checkpoint_initialization) is not bool:
            raise ValueError("checkpoint_initialization must be a boolean")
        if type(self.round_end_snapshots_only) is not bool:
            raise ValueError("round_end_snapshots_only must be a boolean")
        if type(self.l2_axis_precheck) is not bool or (self.l2_axis_precheck and not self.l2_enabled):
            raise ValueError("l2_axis_precheck requires enabled L2")
        if type(self.protect_connected_reset) is not bool:
            raise ValueError("protect_connected_reset must be a boolean")
        if type(self.l2_axis_conflict_ranges) is not bool or (self.l2_axis_conflict_ranges and not self.l2_axis_precheck):
            raise ValueError("l2_axis_conflict_ranges requires l2_axis_precheck")
        if type(self.cuda_init_verified) is not bool:
            raise ValueError("cuda_init_verified must be a boolean")
        if type(self.branch_exchange) is not bool:
            raise ValueError("branch_exchange must be a boolean")
        if type(self.l2_bridge_first) is not bool or (self.l2_bridge_first and not self.l2_enabled):
            raise ValueError("l2_bridge_first requires enabled L2")
        if type(self.l2_fast_equivalent) is not bool or (self.l2_fast_equivalent and not self.l2_enabled):
            raise ValueError("l2_fast_equivalent requires enabled L2")
        if self.l2_return_policy not in ("original", "first_legal", "first_source_win"):
            raise ValueError("Unknown L2 return policy")
        if self.l2_return_policy != "original" and not self.l2_enabled:
            raise ValueError("Early return requires enabled L2")
        if type(self.l2_gap_first) is not bool or (self.l2_gap_first and self.l2_return_policy != "first_legal"):
            raise ValueError("l2_gap_first requires the first_legal return policy")
        if type(self.l2_coverage_first) is not bool or (self.l2_coverage_first and (
                self.l2_return_policy != "first_legal" or self.l2_gap_first or self.l2_bridge_first)):
            raise ValueError("l2_coverage_first requires first_legal and a single short-repair policy")
        if type(self.l2_selective_repair) is not bool or (self.l2_selective_repair and not self.l2_coverage_first):
            raise ValueError("l2_selective_repair requires l2_coverage_first")
        if type(self.l2_joint_reconnection) is not bool or (self.l2_joint_reconnection and
                (not self.l2_enabled or self.l2_return_policy != "first_legal")):
            raise ValueError("l2_joint_reconnection requires enabled L2 and first_legal")
        for name, required in (
                ("l2_parent_followup", self.l2_joint_reconnection and self.branch_exchange),
                ("l2_short_connectivity_precheck", self.l2_selective_repair),
                ("l2_rollback_preflight", self.l2_short_connectivity_precheck),
                ("l2_reserve_leader_update", self.l2_selective_repair and self.branch_exchange),
                ("l2_uncovered_reconnection", self.l2_joint_reconnection),
                ("l2_site_refinement", self.l2_uncovered_reconnection)):
            value = getattr(self, name)
            if type(value) is not bool or (value and not required):
                raise ValueError(f"{name} requires the corresponding repair and leader policies")
        if self.host_policy not in ("factor_scheduled", "fixed_single_swarm_mixed_pso"):
            raise ValueError("Unknown registered host")
        if (self.omega, self.c_learn, self.hist_capacity, self.archive_per_pid) != (0.7, 1.5, 8, 25):
            raise ValueError("This implementation stage retains the approved V0 parameters")


def normal_update_decision(scene, source, raw):
    """Prepare a saved normal decision. K is never an acceptance threshold."""
    from .evaluator import physical_ok
    from .l1_math import transport_velocity, fallback_velocity
    if raw["receipt"]["status"] == "implementation_error":
        raise PendingWork("An implementation error is not a normal fallback")
    if physical_ok(raw["receipt"]):
        widths = [b - a for a, b in zip(scene.hover_lower, scene.hover_upper)]
        vmax = [min(0.15 * width, 0.25 * scene.Rc) for width in widths]
        movement = transport_velocity(scene, source, raw, vmax)
        accepted = deepcopy(raw)
        accepted["velocity"] = movement["velocity"]
        outcome = "RAW_ACCEPT"
    else:
        accepted = deepcopy(source)
        accepted["velocity"] = fallback_velocity(source)
        movement = {"kind": "normal_failure_damping", "factor": 0.7}
        outcome = "NORMAL_FALLBACK"
    return {"outcome": outcome, "accepted": accepted, "movement": movement,
            "raw_call_id": raw["call_id"], "source_call_id": source["call_id"],
            "l2_enabled": False}


class L1Runtime:
    """Single writer, staged initialization/search, original-receipt recovery.

    Recoverable phases save the original host state before call reservation.
    An opt-in diagnostic can keep host state in memory until population commit
    or round close. The ledger always saves the original requests and receipts.
    """
    def __init__(self, directory, scene, *, config=None, workspace=None, fault_hook=None,
                 init_eligibility=None):
        self.config = config or L1Config()
        self.config.validate()
        if self.config.cuda_init_verified != (init_eligibility is not None):
            raise ValueError("Verified CUDA initialization requires its explicit backend")
        self.init_eligibility = init_eligibility
        self.directory = Path(directory).resolve()
        self.scene = scene
        self.ledger = self.monitor = self.evaluator = self.initializer = None
        self.repair = None
        self.repair_boundary = None
        # Rebuilt once from the saved formal prefix after a restart.
        self._joint_sites = {}
        self._joint_history_index = 0
        self._fault_hook = fault_hook
        self._closed = False
        self._last_check = float("-inf")
        self._session = uuid.uuid4().hex
        environment = environment_manifest()
        sources = fingerprint_sources(workspace)
        scene.validate()
        self.scene_hash = scene.config_hash
        configuration = self.config.plan_configuration()
        # Keep the original policy's configuration representation for existing runs.
        if not self.config.l2_fast_equivalent:
            del configuration["l2_fast_equivalent"]
        if self.config.l2_return_policy == "original":
            del configuration["l2_return_policy"]
        if not self.config.l2_gap_first:
            del configuration["l2_gap_first"]
        if not self.config.l2_coverage_first:
            del configuration["l2_coverage_first"]
        if not self.config.l2_selective_repair:
            del configuration["l2_selective_repair"]
        if not self.config.l2_joint_reconnection:
            del configuration["l2_joint_reconnection"]
        for name in ("l2_parent_followup", "l2_short_connectivity_precheck", "l2_reserve_leader_update",
                     "l2_uncovered_reconnection", "l2_site_refinement", "l2_rollback_preflight"):
            if not configuration[name]:
                del configuration[name]
        self.frozen_config = {
            "schema": "uav-l1-run/20261115-v1", "method": METHOD,
            "initialization": INITIALIZATION, "B_max": self.config.max_fe,
            "configuration": configuration, "scene": scene.manifest(),
            "environment": environment, "sources": sources,
            "budget_identity": "independent_l1_correctness_fixture",
            "tuning_enabled": False, "formal_experiments_enabled": False,
            "resource_limits": asdict(ResourceLimits()), "full_result_cache_capacity": 0}
        if self.config.l2_method == "v3.1":
            from .l2_v3_episode import DESIGN_VERSION
            self.frozen_config["l2_design_version"] = DESIGN_VERSION
        if self.config.branch_exchange:
            self.frozen_config["proposal_variant"] = BRANCH_PROPOSAL
        if self.config.cuda_init_verified:
            from .cuda_eligibility import CudaEligibility
            if not isinstance(init_eligibility, CudaEligibility):
                raise ValueError("Expected the verified initialization coverage backend")
            self.frozen_config["cuda_init_library_sha256"] = init_eligibility.stats()["library_sha256"]
        if self.config.l2_enabled:
            import json
            self.frozen_config["l2_V0"] = json.loads((Path(__file__).resolve().parents[1] /
                "configs" / "v0.json").read_text(encoding="utf-8"))["l2"]
        try:
            self.ledger = RunLedger(self.directory, self.frozen_config,
                                    receipt_validator=self._validate_receipt,
                                    fault_hook=fault_hook)
            if self.config.round_end_snapshots_only and not self.ledger.is_new_run:
                raise PendingWork("Round-end-only runs cannot be resumed; use a fresh run directory")
            saved = self.ledger.load_latest_snapshot()
            if not self.config.checkpoint_initialization and not saved and not self.ledger.is_new_run:
                raise PendingWork("Initialization checkpoints were disabled; use a fresh run directory")
            self.monitor = ResourceMonitor(self.directory)
            self.state = deepcopy(saved[0]["state"]) if saved else {
                "schema": "uav-l1-state/20261115-v1", "phase": "initialization",
                "initialization": None, "particles": [], "complete_results": [],
                "owners": [], "permutation": None, "groups": [], "archives": [],
                "stage_index": None, "partition_version": 0, "publication_version": 0,
                "outer_round": 0, "round": None, "update": None, "pending_call": None,
                "next_call_id": 0, "C_init": None, "Bs": None, "observations": [],
                "update_log": [], "stage_log": [], "stop_reason": None,
                "l2_totals": {"formal_fe": 0, "elapsed_seconds": 0.0, "started_calls": []},
                "repair_log": [],
                "finalization_pending": False, "final_output_committed": False}
            if self.config.l2_joint_reconnection:
                self.state.setdefault("joint_reconnection_log", [])
            self._publish("run-manifest.json", {
                "run_id": self.ledger.run_id, "frozen_configuration": self.frozen_config,
                "durability": self.ledger.durability_capabilities,
                "resources": self.monitor.capabilities})
            report = self.ledger.recover()
            if self._blocked(report):
                if not report.conflicts:
                    self._reconcile_blocked_started(report)
                self.initial_recovery = report
                return
            outstanding = report.reserved + report.pending_receipts + report.pending_commits
            pending = self.state["pending_call"]
            if outstanding and (not pending or set(outstanding) != {pending["call_id"]}):
                raise IntegrityError("Missing original initialization / UpdateState; cannot reconstruct it")
            self._check(finalization=bool(saved), force=True)
            from .evaluator import Evaluator
            wall, cpu = time.perf_counter(), time.process_time()
            self.evaluator = Evaluator(scene, check_budget=lambda: self._check(finalization=bool(saved)))
            self.evaluator.publish_preprocessing(self.directory / "preprocessing")
            self._publish("evaluation-identity.json", self.evaluator.identity)
            self.ledger.record_cost("preprocessing/" + self._session, {
                "category": "preprocessing_and_publication", "formal_FE": 0,
                "wall_seconds": time.perf_counter()-wall,
                "cpu_seconds": time.process_time()-cpu, "cpu_scope": "current_process_only"})
            self.initial_recovery = self._audit_ledger()
            if self.state["phase"] == "initialization" or (pending and pending["kind"] == "initialization"):
                self._restore_initializer()
            if not saved:
                self._save("created")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _blocked(report):
        return bool(report.unknown or report.uncertain or report.errors or report.conflicts)

    def _reconcile_blocked_started(self, report):
        """Recover confirmed fee attribution without constructing any evaluator.

        The durable ledger event may precede the host snapshot. This only
        reconciles that event; UNKNOWN remains blocked and is never retried.
        """
        pending = self.state["pending_call"]
        if (pending and pending["kind"] in ("joint_reconnection", JOINT_PARENT_FOLLOWUP)
                and pending["call_id"] in report.unknown + report.uncertain + report.errors):
            # The resource monitor records a safely ended fragment even when
            # dispatch or evaluation outcome is uncertain. Attribute its time
            # without guessing whether a formal fee was actually started.
            job = (self._joint_job() if pending["kind"] == "joint_reconnection" else
                   self.state[JOINT_PARENT_FOLLOWUP]["step"])
            before = job["elapsed_seconds"]
            self._charge_l2_fragment(job)
            if job["elapsed_seconds"] != before:
                self._save("blocked_joint_time_reconciled")
        if not pending or pending["call_id"] not in report.unknown + report.errors:
            return
        if pending["started_marked"]:
            if self.config.l2_method == "v3.1":
                from .l1_v3 import reconcile_blocked_error
                reconcile_blocked_error(self, report)
            return
        from .model import canonical_request
        cid = pending["call_id"]
        request = self.ledger.get_request(cid)
        candidate = pending["candidate"]
        if (request.get("purpose") != pending["kind"] or
                canonical_bytes(canonical_request(self.scene,request["u"],request["positions"])) !=
                canonical_bytes(canonical_request(self.scene,candidate["u"],candidate["positions"]))):
            raise IdentityConflict("Confirmed start differs from the saved pending request")
        if pending["kind"] == "raw":
            update = self.state["update"]
            if not update or "proposal" not in update:
                raise IntegrityError("Confirmed raw start lacks its original update")
            self.state["particles"][update["pid"]]["raw_started"] = update["episode_ordinal"]+1
        elif pending["kind"] == "joint_reconnection":
            self._mark_joint_started(cid)
        elif pending["kind"] == JOINT_PARENT_FOLLOWUP:
            self._mark_parent_followup_started(cid)
        elif pending["kind"] == "repair":
            update = self.state["update"]
            repair = update.get("repair_state") if update else None
            original = repair.get("pending_candidate") if repair else None
            if (not original or repair["stage"] != "AWAIT_FORMAL" or
                    original.get("started_call_id") not in (None,cid) or
                    canonical_bytes(canonical_request(self.scene,original["u"],original["positions"])) !=
                    canonical_bytes(canonical_request(self.scene,candidate["u"],candidate["positions"]))):
                raise IntegrityError("Confirmed repair start lacks its original sealed candidate")
            if cid not in repair["started_calls"]:
                original["started_call_id"] = cid
                repair["started_calls"].append(cid)
                repair["formal_fe"] += 1
                if self.config.l2_method == "v3.1":
                    repair["v3"]["transitions"]["started"] = repair["formal_fe"]
            totals = self.state["l2_totals"]
            if cid not in totals["started_calls"]:
                totals["started_calls"].append(cid)
                totals["formal_fe"] += 1
        elif pending["kind"] == "initialization":
            initial = self.state["initialization"]
            if not initial or initial["pending_candidate"] is None:
                raise IntegrityError("Confirmed initialization start lacks its saved candidate")
            if cid not in initial["started_calls"]:
                initial["started_calls"].append(cid)
                initial["C_init"] += 1
                initial["fees_by_role"][initial["role"]] += 1
        else:
            raise IntegrityError("Unknown original purpose for confirmed start")
        pending["started_marked"] = True
        self._save("blocked_started_attribution_reconciled")
        if self.config.l2_method == "v3.1":
            from .l1_v3 import reconcile_blocked_error
            reconcile_blocked_error(self, report)

    def _publish(self, name, payload):
        _publish(self.directory / name, canonical_bytes(payload))

    def _fault(self, event):
        if self._fault_hook:
            self._fault_hook("l1/" + event)

    def _validate_receipt(self, request, receipt):
        if self.evaluator is not None:
            self.evaluator.validate_receipt(request["u"], request["positions"], receipt,
                                            expected_meta=request["meta"])

    def _audit_ledger(self, *, during_evaluation=False):
        audit = self.ledger.reconcile_calls if during_evaluation else self.ledger.recover
        if self.evaluator is not None and (self.state["phase"] == "initialization"
                                            or self.config.round_end_snapshots_only):
            # All receipts in this pass reference the same immutable
            # preprocessing. Validate every receipt, reading that shared
            # data once per pass from disk.
            with self.evaluator.verify_shared_files_per_scan():
                return audit(evaluator=self.evaluator)
        return audit()

    def _check(self, finalization=False, force=False):
        now = time.monotonic()
        if force or now-self._last_check >= 1.0:
            admission = self.monitor.check(finalization=finalization)
            self._last_check = now
            if not admission.allowed:
                raise ResourceError("Resource admission stopped: " + ",".join(admission.reasons))

    def _admitted(self):
        if self.ledger.remaining_fe <= 0:
            return False
        self._check(force=True)
        return True

    def _future_admitted(self):
        """Ordinary work exhaustion must not prevent an already complete round closing."""
        try:
            return self._admitted()
        except ResourceError:
            return False

    def _save(self, event):
        if self.config.round_end_snapshots_only and event != "round_closed":
            self._check(finalization=True)
            self.state["last_event"] = event
            # These notifications report live milestones, not durable saves.
            if event == "population_committed":
                self._fault("population_ready")
            elif event in ("update_applied", "repair_update_applied"):
                self._fault("update_ready")
            return
        if self.state["phase"] == "initialization" and not self.config.checkpoint_initialization:
            self.state["last_event"] = event
            return
        self._check(finalization=True, force=True)
        self.state["last_event"] = event
        self.ledger.save_snapshot(self.state, compress_state=True)
        self._fault(event)

    def _restore_initializer(self):
        from .l1_initialization import Initializer
        def persist(state, event):
            # Recoverable initialization checkpoints each completed auxiliary
            # unit and selection pair (02 sections 12 and 18.4).
            # The initializer owns this live state on the same writer thread.
            # The ledger encodes it synchronously before any further work.
            self.state["initialization"] = state
            self._save("init/" + event)
        self.initializer = Initializer(
            self.scene, self.evaluator.navigation, self.config.population,
            self.config.run_seed, self.scene_hash,
            state=self.state["initialization"], persist=persist,
            check_budget=lambda: self._check(), eligibility=self.init_eligibility)
        self.state["initialization"] = self.initializer.state

    def _register_result(self, record):
        from .l1_math import is_formal
        if not is_formal(record):
            return
        for old in self.state["complete_results"]:
            if old["call_id"] == record["call_id"]:
                if canonical_bytes(old) != canonical_bytes(record):
                    raise IdentityConflict("Different states claim the same original result")
                return
        self.state["complete_results"].append(deepcopy(record))

    def _begin_call(self, kind, candidate):
        if self.state["pending_call"]:
            raise IntegrityError("A previous call must be reconciled first")
        self.state["pending_call"] = {
            "kind": kind, "call_id": self.state["next_call_id"],
            "candidate": deepcopy(candidate), "started_marked": False,
            "applied": False}
        self._save("call_prepared")

    def _mark_started(self, pending):
        if pending["started_marked"]:
            return
        if pending["kind"] == "initialization":
            self.initializer.mark_started(pending["call_id"])
        elif pending["kind"] == "joint_reconnection":
            self._mark_joint_started(pending["call_id"])
        elif pending["kind"] == JOINT_PARENT_FOLLOWUP:
            self._mark_parent_followup_started(pending["call_id"])
        elif pending["kind"] == "repair":
            self._ensure_repair()
            cid = pending["call_id"]
            totals = self.state["l2_totals"]
            if cid not in totals["started_calls"]:
                totals["started_calls"].append(cid)
                totals["formal_fe"] += 1
            self.repair.mark_started(cid)
            self._sync_repair()
        else:
            update = self.state["update"]
            if not update or "source" not in update or "proposal" not in update:
                raise IntegrityError("Raw started without its original UpdateState")
            pid = update["pid"]
            self.state["particles"][pid]["raw_started"] = update["episode_ordinal"] + 1
        pending["started_marked"] = True
        self._save("started_marked")

    def _drive_call(self):
        pending = self.state["pending_call"]
        if not pending:
            return
        cid, candidate = pending["call_id"], pending["candidate"]
        from .model import canonical_request
        request = canonical_request(self.scene, candidate["u"], candidate["positions"])
        request["meta"] = self.scene.meta(cid)
        request["purpose"] = pending["kind"]
        self.ledger.reserve(request, call_id=cid)
        report = self._audit_ledger(during_evaluation=True)
        if self._blocked(report):
            # Even an unresolved raw is an actual start if its fee was charged.
            if cid in report.unknown or cid in report.errors:
                self._mark_started(pending)
            raise PendingWork("Unknown, uncertain or erroneous work cannot be retried")
        if cid in report.reserved:
            if not self._future_admitted():
                return False
            if pending["kind"] == "repair" and not self._repair_launch_admitted():
                return False
            # For a joint call the host already granted its single L2 fee and
            # time slot before _begin_call. Another L2-only refusal here would
            # strand a durable reservation and stop unrelated ordinary search.
            self.ledger.dispatch(cid)
            wall, cpu = time.perf_counter(), time.process_time()
            def started():
                try:
                    self.ledger.started(cid)
                finally:
                    # A fault after the durable started event cannot make its
                    # confirmed raw/L2 attribution disappear from the host.
                    if cid in self._audit_ledger(during_evaluation=True).unknown:
                        self._mark_started(pending)
            try:
                receipt = self.evaluator.evaluate(request["u"], request["positions"], request["meta"],
                                                  on_start=started)
                self.ledger.publish_receipt(cid, receipt)
            finally:
                self.ledger.record_cost(f"formal/{cid}", {
                    "category": "formal_evaluation_and_publication",
                    "wall_seconds": time.perf_counter()-wall,
                    "cpu_seconds": time.process_time()-cpu,
                    "cpu_scope": "current_process_only", "call_id": cid})
        else:
            self._mark_started(pending)
        receipt = self.ledger.get_receipt(cid)
        if receipt["status"] == "implementation_error":
            if self.config.l2_method == "v3.1" and pending["kind"] == "repair":
                from .l1_v3 import abort_repair_error
                abort_repair_error(self, receipt)
            raise PendingWork("L3 implementation error retained; no normal fallback")
        pid = self.state["update"]["pid"] if pending["kind"] in ("raw", "repair") else None
        if pending["kind"] == "joint_reconnection":
            pid = self._joint_job()["pid"]
        elif pending["kind"] == JOINT_PARENT_FOLLOWUP:
            pid = self.state[JOINT_PARENT_FOLLOWUP]["pid"]
        record = {"u": deepcopy(candidate["u"]), "positions": deepcopy(candidate["positions"]),
                  "velocity": deepcopy(candidate["velocity"]), "receipt": receipt, "call_id": cid,
                  "run_id": self.ledger.run_id,
                  "origin": {"kind": pending["kind"], "run_id": self.ledger.run_id,
                             "call_id": cid, "outer_round": self.state["outer_round"],
                             "pid": pid}}
        self._register_result(record)
        # Preserve the certified prefix before auxiliary consistency assertions.
        self._save("receipt_registered")
        try:
            decision = self.ledger.get_decision(cid)
        except PendingWork:
            if pending["kind"] == "initialization":
                decision = {"kind": "l1_initialization", "call_id": cid, "record": record}
            elif pending["kind"] == "repair":
                decision = {"kind": "l2_observation", "call_id": cid, "record": record}
            elif pending["kind"] == "joint_reconnection":
                decision = self._joint_decision(record)
            elif pending["kind"] == JOINT_PARENT_FOLLOWUP:
                decision = self._parent_followup_decision(record)
            else:
                update = self.state["update"]
                if not update or "source" not in update:
                    raise IntegrityError("A raw receipt cannot replace missing original UpdateState")
                from .evaluator import physical_ok
                if self.config.l2_enabled and not physical_ok(record["receipt"]):
                    decision = {"kind": "l1_raw_for_repair", "call_id": cid, "record": record}
                else:
                    decision = {"kind": "l1_update", "call_id": cid,
                                "pid": update["pid"], "outer_round": self.state["outer_round"],
                                "record": record, **normal_update_decision(self.scene, update["source"], record)}
            self.ledger.prepare_commit(cid, decision)
        expected_kinds = {"initialization": ["l1_initialization"], "repair": ["l2_observation"],
                          "joint_reconnection": ["l2_joint_return"],
                          JOINT_PARENT_FOLLOWUP: ["l2_joint_parent_return"],
                          "raw": ["l1_update", "l1_raw_for_repair"]}[pending["kind"]]
        if decision["kind"] not in expected_kinds or decision["call_id"] != cid or decision["record"] != record:
            raise IdentityConflict("Saved decision is not for the original pending L1 call")
        if not pending["applied"]:
            if pending["kind"] == "initialization":
                self.initializer.accept(record)
            elif pending["kind"] == "joint_reconnection":
                self._apply_joint_decision(decision)
            elif pending["kind"] == JOINT_PARENT_FOLLOWUP:
                self._apply_parent_followup_decision(decision)
            elif decision["kind"] == "l1_raw_for_repair":
                self.state["update"]["raw_record"] = deepcopy(record)
                self.state["update"]["repair_state"] = None
                self.state["update"]["repair_seconds_accounted"] = 0.0
            elif pending["kind"] == "repair":
                self._ensure_repair()
                self.repair.accept(self._repair_view(record))
                self._sync_repair()
                self._owner_pending(record)
            else:
                self._apply_update(decision)
            pending["applied"] = True
            event = {"raw": "update_applied", "joint_reconnection": "joint_return_applied",
                     JOINT_PARENT_FOLLOWUP: "joint_parent_return_applied"}
            self._save(event.get(pending["kind"], "init_applied"))
        self.ledger.commit(cid)
        if pending["kind"] == "raw" and decision["kind"] == "l1_update":
            self.state["update"] = None
        self.state["pending_call"] = None
        self.state["next_call_id"] = cid+1
        self._save("call_closed")
        return True

    def _apply_update(self, decision):
        from .l1_math import archive, is_formal
        pid = decision["pid"]
        source = self.state["update"]["source"]
        old = self.state["particles"][pid]
        accepted = deepcopy(decision["accepted"])
        hist = old["Hist"]
        if decision["outcome"] in ("RAW_ACCEPT", "REPAIR_ACCEPT") and is_formal(accepted):
            hist = archive(self.scene, hist+[accepted], self.config.hist_capacity)
        retained = {k: deepcopy(old[k]) for k in ("pid", "initial_rank", "learning_group", "raw_started")}
        accepted.update(retained)
        accepted["Hist"] = hist
        accepted["update_index"] = old["update_index"]+1
        self.state["particles"][pid] = accepted
        round_state = self.state["round"]
        if is_formal(decision["record"]):
            round_state["pending"][str(pid)].append(deepcopy(decision["record"]))
        round_state["completed"].append(pid)
        raw = decision["record"]
        proposal = self.state["update"].get("proposal") or {}
        self.state["update_log"].append({
            "outer_round": self.state["outer_round"], "pid": pid,
            "call_id": raw["call_id"], "source_call_id": source["call_id"],
            "winner_call_id": accepted["call_id"], "outcome": decision["outcome"],
            "source_K": source["receipt"]["values"]["K"],
            "raw_K": raw["receipt"]["values"]["K"],
            "accepted_K": accepted["receipt"]["values"]["K"],
            "raw_status": raw["receipt"]["status"], "formal_FE": self.ledger.confirmed_fe,
            "l2_admitted": decision.get("l2_enabled", False), "movement": decision["movement"],
            # A digest identifies the original trace but cannot reconstruct
            # its random draws, kick/OR choices and sequential anchors.
            "proposal_sha256": hashlib.sha256(canonical_bytes(proposal)).hexdigest(),
            "proposal_phase": proposal.get("phase"),
            "proposal": deepcopy(proposal),
            "proposal_trace_keys": sorted((proposal.get("trace") or {}).keys()),
            "update_index": accepted["update_index"]})
        if pid == round_state.get("joint_leader_pid") and is_formal(accepted):
            accepted_k = accepted["receipt"]["values"]["K"]
            ordinary = decision["outcome"] == "RAW_ACCEPT" and accepted_k >= source["receipt"]["values"]["K"]
            uncovered = (self.config.l2_uncovered_reconnection
                         and not self.state.get("uncovered_reconnection_attempted")
                         and self._is_stalled_incumbent(accepted_k))
            sites_only = (not ordinary and not uncovered and self.config.l2_method == "v3.1"
                          and self._stalled_site_opportunity(accepted))
            if ordinary or uncovered or sites_only:
                job = {"phase": "ready", "pid": pid, "round": self.state["outer_round"],
                       "source_call_id": accepted["call_id"], "source_K": accepted_k,
                       "elapsed_seconds": 0.0, "started_call_id": None}
                if uncovered:
                    job.update(uncovered_eligible=True, trigger_call_id=raw["call_id"])
                elif sites_only:
                    job.update(sites_only, trigger_call_id=raw["call_id"])
                round_state["joint_reconnection"] = job

    def _stalled_site_opportunity(self, source):
        # A can use the current certified catalogue while B waits for stagnation.
        start = time.perf_counter()
        try:
            with self.monitor.l2_fragment():
                if any(job["source_call_id"] == source["call_id"]
                       for job in self.state["joint_reconnection_log"]):
                    return None
                k = source["receipt"]["values"]["K"]
                if self.state.get("uncovered_reconnection_attempted"):
                    if self._is_stalled_incumbent(k):
                        return {"stalled_site_opportunity": True}
                elif (self.config.l2_uncovered_reconnection
                      and source["call_id"] == self.state["update"]["source"]["call_id"]
                      and self._is_stalled_incumbent(k, minimum_rounds=0)):
                    return {"retained_leader_site_opportunity": True}
                return None
        finally:
            self.state["l2_totals"]["elapsed_seconds"] += time.perf_counter() - start

    def _is_stalled_incumbent(self, accepted_k, *, minimum_rounds=2):
        # max keeps the earliest receipt when the incumbent is tied.
        best = max(self.state["complete_results"], key=lambda record: record["receipt"]["values"]["K"])
        return (accepted_k == best["receipt"]["values"]["K"] < self.scene.N and
                self.state["outer_round"] - best["origin"]["outer_round"] >= minimum_rounds)

    def _joint_job(self):
        job = (self.state["round"] or {}).get("joint_reconnection")
        if job is None:
            raise IntegrityError("Joint adjustment has no original leader opportunity")
        return job

    def _joint_source(self):
        job = self._joint_job()
        source = self.state["particles"][job["pid"]]
        if (source["call_id"] != job["source_call_id"] or source["run_id"] != self.ledger.run_id
                or source["receipt"]["envelope"] != self.scene.meta(job["source_call_id"])):
            raise IdentityConflict("Joint adjustment source differs from the accepted raw")
        return source

    def _mark_joint_started(self, cid):
        job = self._joint_job()
        if (job.get("candidate_call_id") != cid or job["started_call_id"] not in (None, cid)
                or job["candidate"] != self.state["pending_call"]["candidate"]):
            raise IntegrityError("Joint adjustment start does not match its sealed candidate")
        if self.config.l2_method == "v3.1" and job["started_call_id"] is None:
            from .l1_v3_joint import mark_started
            mark_started(job)
        job["started_call_id"] = cid
        self._record_l2_start(cid)

    def _record_l2_start(self, cid):
        totals = self.state["l2_totals"]
        if cid not in totals["started_calls"]:
            totals["started_calls"].append(cid)
            totals["formal_fe"] += 1

    def _joint_time(self):
        """Charge only active L2 time, including recovery work, exactly once."""
        self._charge_l2_fragment(self._joint_job())

    def _charge_l2_fragment(self, job):
        current = self.monitor.check_inner().usage.l2_seconds
        elapsed = current - job.setdefault("start_l2_seconds", current)
        self.state["l2_totals"]["elapsed_seconds"] += elapsed - job["elapsed_seconds"]
        job["elapsed_seconds"] = elapsed

    def _joint_budget(self):
        from .l2_episode import V0
        b = self._repair_budget()
        totals = self.state["l2_totals"]
        limits = getattr(self, "l2_limits", None) or V0
        seconds = min(b["run_seconds_remaining"], b["l2_seconds_remaining"],
                      limits["total_time_s"] - totals["elapsed_seconds"],
                      JOINT_WINDOW_S - self._joint_job()["elapsed_seconds"])
        fe = min(b["run_fe_remaining"], b["l2_fe_remaining"], limits["total_fe"] - totals["formal_fe"])
        return seconds, fe

    def _joint_launch_admitted(self):
        self._joint_time()
        seconds, fe = self._joint_budget()
        return seconds > 0 and fe > 0

    def _prepare_joint(self):
        if self.config.l2_method == "v3.1":
            from .l1_v3_joint import prepare_joint
            return prepare_joint(self)
        from .l2_reconnection import add_legal_sites, relay_reconnection, uncovered_reconnection
        from .model import validate_candidate
        job = self._joint_job()
        self._joint_time()
        seconds, fe = self._joint_budget()
        if fe <= 0 or seconds <= JOINT_FORMAL_RESERVE_S:
            job.update(phase="returned", outcome="budget_not_admitted")
            return
        deadline = time.perf_counter() + seconds - JOINT_FORMAL_RESERVE_S
        source = self._joint_source()
        cutoff = source["call_id"]
        history = self.state["complete_results"]
        while self._joint_history_index < len(history):
            record = history[self._joint_history_index]
            if record["call_id"] >= cutoff:
                break
            if time.perf_counter() >= deadline:
                job.update(phase="returned", outcome="history_time_limit")
                return
            add_legal_sites(self.scene, self._joint_sites, record, before_call_id=cutoff,
                            run_id=self.ledger.run_id)
            self._joint_history_index += 1
        job["historical_sites"] = len(self._joint_sites)
        candidate, job["screening"] = relay_reconnection(self.evaluator, source, self._joint_sites, deadline)
        if (candidate is None and job.get("uncovered_eligible") and
                not job["screening"].get("ended_by_time_cap") and time.perf_counter() < deadline):
            self.state["uncovered_reconnection_attempted"] = True
            candidate, job["uncovered_screening"] = uncovered_reconnection(
                self.evaluator, source, self._joint_sites, variant=job["round"], deadline=deadline)
        if (self.config.l2_site_refinement and job.get("uncovered_eligible")
                and not self.state.get("site_refinement_attempted")
                and time.perf_counter() < deadline):
            from .l2_site_refinement import compare_refinement
            self.state["site_refinement_attempted"] = True
            candidate, job["refinement_screening"] = compare_refinement(
                self.evaluator, source, candidate, deadline=deadline)
        if candidate is None:
            job.update(phase="returned", outcome="no_candidate")
            return
        validate_candidate(self.scene, candidate["u"], candidate["positions"])
        job["details"] = {k: v for k, v in candidate.items() if k not in ("u", "positions", "velocity")}
        job["candidate"] = {"u": candidate["u"], "positions": candidate["positions"],
                            "velocity": [[0.0]*3 for _ in range(self.scene.m)]}
        job["candidate_call_id"] = self.state["next_call_id"]
        job["phase"] = "sealed"
        self._save("joint_candidate_sealed")

    def _joint_decision(self, record):
        from .l1_math import is_formal, transport_velocity
        source = self._joint_source()
        reference_k = source["receipt"]["values"]["K"]
        if self.config.l2_method == "v3.1" and self._joint_job()["source_K"] != reference_k:
            raise IdentityConflict("Joint adjustment source differs from its frozen certified K")
        improve = is_formal(record) and record["receipt"]["values"]["K"] > reference_k
        return {"kind": "l2_joint_return", "call_id": record["call_id"], "record": record,
                "source_call_id": source["call_id"], "pid": source["pid"],
                "adopt": improve, "movement": transport_velocity(self.scene, source, record) if improve else None}

    def _apply_joint_decision(self, decision):
        from .l1_math import archive, is_formal
        job, source = self._joint_job(), self._joint_source()
        record = decision["record"]
        if decision["pid"] != source["pid"] or decision["source_call_id"] != source["call_id"]:
            raise IdentityConflict("Joint adjustment return does not match its source")
        if is_formal(record):
            pending = self.state["round"]["pending"][str(source["pid"])]
            pending.append(deepcopy(record))
        if decision["adopt"]:
            if self.config.l2_parent_followup and JOINT_PARENT_FOLLOWUP not in self.state:
                self.state[JOINT_PARENT_FOLLOWUP] = {
                    "pid": source["pid"], "created_round": self.state["outer_round"],
                    "parent_call_id": source["call_id"], "joint_call_id": record["call_id"],
                    "source": deepcopy(source), "steps": [], "step": None, "outcome": None}
            accepted = deepcopy(record)
            accepted["velocity"] = decision["movement"]["velocity"]
            history = archive(self.scene, source["Hist"]+[accepted], self.config.hist_capacity)
            for key in ("pid", "initial_rank", "learning_group", "raw_started", "update_index"):
                accepted[key] = deepcopy(source[key])
            accepted["Hist"] = history
            self.state["particles"][source["pid"]] = accepted
        job.update(phase="returned", outcome="improved" if decision["adopt"] else "source_kept",
                   receipt_status=record["receipt"]["status"], certified_K=record["receipt"]["values"]["K"])
        if self.config.l2_method == "v3.1":
            from .l1_v3_joint import observe_return
            observe_return(self, record["call_id"], record["receipt"])

    def _drive_joint(self):
        job = self._joint_job()
        if job["phase"] == "closed":
            if job["outcome"] == "launch_not_admitted" and self.state["pending_call"] is not None:
                return False
            raise IntegrityError("A completed joint adjustment cannot be launched twice")
        success = True
        if "start_l2_seconds" not in job:
            self._joint_time()
            self._save("joint_opportunity_started")
        with self.monitor.l2_fragment():
            if job["phase"] == "ready":
                self._prepare_joint()
            if job["phase"] == "sealed" and self.state["pending_call"] is None:
                if self._joint_launch_admitted():
                    if self.config.l2_method == "v3.1":
                        from .l1_v3_joint import mark_launch_requested
                        mark_launch_requested(job)
                    self._begin_call("joint_reconnection", job["candidate"])
                else:
                    job.update(phase="returned", outcome="budget_not_admitted")
            if self.state["pending_call"] is not None:
                if self.state["pending_call"]["kind"] != "joint_reconnection":
                    raise IntegrityError("Another call is still open during joint adjustment")
                if self.config.l2_method == "v3.1":
                    from .l1_v3_joint import drive_formal_call
                    success = drive_formal_call(self)
                else:
                    success = self._drive_call()
                if success is False:
                    job.update(phase="returned", outcome="launch_not_admitted")
        self._joint_time()
        job["phase"] = "closed"
        job.pop("candidate", None)
        self.state["joint_reconnection_log"].append(deepcopy(job))
        self._save("joint_opportunity_closed")
        return success

    def _mark_parent_followup_started(self, cid):
        step = self.state[JOINT_PARENT_FOLLOWUP]["step"]
        if step["candidate_call_id"] != cid or step["started_call_id"] not in (None, cid):
            raise IntegrityError("Follow-up start differs from its saved proposal")
        step["started_call_id"] = cid
        self._record_l2_start(cid)

    def _parent_followup_decision(self, record):
        from .l1_math import is_formal, transport_velocity
        source = self.state[JOINT_PARENT_FOLLOWUP]["source"]
        return {"kind": "l2_joint_parent_return", "call_id": record["call_id"], "record": record,
                "source_call_id": source["call_id"],
                "movement": transport_velocity(self.scene, source, record) if is_formal(record) else None}

    def _apply_parent_followup_decision(self, decision):
        from .l1_math import archive
        followup = self.state[JOINT_PARENT_FOLLOWUP]
        source, step, record = followup["source"], followup["step"], decision["record"]
        if decision["source_call_id"] != source["call_id"] or step["source_call_id"] != source["call_id"]:
            raise IdentityConflict("Follow-up return differs from its saved parent")
        step["receipt_status"] = record["receipt"]["status"]
        step["K"] = record["receipt"]["values"]["K"]
        if decision["movement"] is None:
            step["outcome"] = "illegal"
            return
        accepted = deepcopy(record)
        accepted["velocity"] = decision["movement"]["velocity"]
        accepted["Hist"] = archive(self.scene, source["Hist"] + [record], self.config.hist_capacity)
        self.state["round"]["pending"][str(followup["pid"])].append(deepcopy(record))
        followup["source"] = accepted
        step["outcome"] = "legal"

    def _close_parent_followup(self, followup, outcome):
        followup["outcome"] = outcome
        del followup["source"]
        self._save("joint_parent_followup_closed")

    def _drive_parent_followup(self):
        from .l1_branch import propose_branch
        from .l1_math import archive
        from .l2_episode import V0
        from .model import validate_candidate

        followup = self.state.get(JOINT_PARENT_FOLLOWUP)
        round_state = self.state["round"]
        if not followup or followup["outcome"] is not None or round_state is None:
            return True
        number = round_state["number"]
        if number <= followup["created_round"]:
            return True
        pid = followup["pid"]
        if number != followup["created_round"] + len(followup["steps"]) + 1:
            return True  # already finished this round's window
        if round_state.get("branch_pid") != pid:
            self._close_parent_followup(followup, "leader_changed")
            return True
        if pid not in round_state["completed"]:
            return True
        step = followup["step"]
        if step is None:
            limits = getattr(self, "l2_limits", None) or V0
            totals = self.state["l2_totals"]
            balances = self._repair_budget()
            if (balances["run_fe_remaining"] <= 0 or totals["formal_fe"] >= limits["total_fe"] or
                    min(balances["run_seconds_remaining"], limits["total_time_s"] - totals["elapsed_seconds"])
                    <= JOINT_FORMAL_RESERVE_S):
                self._close_parent_followup(followup, "budget_not_admitted")
                return True
            step = {"round": number, "source_call_id": followup["source"]["call_id"],
                    "elapsed_seconds": 0.0, "started_call_id": None}
            followup["step"] = step
            self._charge_l2_fragment(step)
            self._save("joint_parent_step_started")

        success = True
        with self.monitor.l2_fragment():
            pending = self.state["pending_call"]
            if pending is None and "outcome" not in step:
                candidate = propose_branch(self.scene, followup["source"], variant=number)
                if candidate is None:
                    step["outcome"] = "no_candidate"
                elif not self._future_admitted():
                    step["outcome"] = "budget_not_admitted"
                else:
                    raw = {k: candidate[k] for k in ("u", "positions", "velocity")}
                    validate_candidate(self.scene, raw["u"], raw["positions"])
                    step["proposal"] = candidate["branch"]
                    step["candidate_call_id"] = self.state["next_call_id"]
                    self._begin_call(JOINT_PARENT_FOLLOWUP, raw)
            pending = self.state["pending_call"]
            if pending is not None:
                if pending["kind"] != JOINT_PARENT_FOLLOWUP:
                    raise IntegrityError("Another evaluation is open during the parent follow-up")
                success = self._drive_call()
                if success is False:
                    step["outcome"] = "launch_not_admitted"
        self._charge_l2_fragment(step)
        followup["steps"].append(step)
        followup["step"] = None
        if step["outcome"] != "legal":
            self._close_parent_followup(followup, step["outcome"])
        elif len(followup["steps"]) == 2:
            source, current = followup["source"], self.state["particles"][pid]
            current_k = current["receipt"]["values"]["K"]
            followup["compared_main_call_id"] = current["call_id"]
            followup["compared_main_K"] = current_k
            if step["K"] > current_k:
                for key in ("pid", "initial_rank", "learning_group", "raw_started", "update_index"):
                    source[key] = deepcopy(current[key])
                source["Hist"] = archive(self.scene, current["Hist"] + source["Hist"], self.config.hist_capacity)
                self.state["particles"][pid] = source
                self._close_parent_followup(followup, "adopted")
            else:
                self._close_parent_followup(followup, "main_kept")
        else:
            self._save("joint_parent_step_closed")
        return success

    def _repair_view(self, record, role="raw"):
        """Allowed episode inputs: no velocity, Hist, leader or population."""
        return self._get_repair_boundary().project(record,role)

    def _get_repair_boundary(self):
        if self.repair_boundary is None:
            from .l2_boundary import RepairBoundary
            def resolve(cid):
                update = self.state["update"]
                allowed = {update["source"]["call_id"],update["raw_record"]["call_id"]}
                allowed.update(update.get("repair_state",{}).get("started_calls",[]) if update.get("repair_state") else [])
                pending = self.state["pending_call"]
                if pending and pending["kind"] == "repair":
                    allowed.add(pending["call_id"])
                if cid not in allowed:
                    raise IdentityConflict("L2 receipt reference outside this original episode")
                return self.ledger.get_request(cid),self.ledger.get_receipt(cid)
            self.repair_boundary = RepairBoundary(self.evaluator,resolve,
                namespace="l2-projection/"+self.ledger.run_id,expected_run_id=self.ledger.run_id)
        return self.repair_boundary

    def _owner_pending(self, record):
        from .l1_math import is_formal
        if not is_formal(record):
            return
        owner = str(self.state["update"]["pid"])
        target = self.state["round"]["pending"][owner]
        if not any(r["call_id"] == record["call_id"] for r in target):
            target.append(deepcopy(record))

    def _repair_budget(self, *, inner=False):
        admission = self.monitor.check_inner() if inner else self.monitor.check()
        usage = admission.usage
        limits = self.monitor.limits
        totals = self.state["l2_totals"]
        # The episode's live clock also advances inside long auxiliary loops,
        # between snapshots. Admission must see that time immediately.
        unaccounted = (max(0.0,self.repair.state["elapsed_seconds"]-
                           self.state["update"].get("repair_seconds_accounted",0.0))
                       if self.repair is not None else 0.0)
        remaining = {"l2_seconds_remaining": max(0.0,21600.0-totals["elapsed_seconds"]-unaccounted),
                "run_seconds_remaining": (max(0.0,min(limits.ordinary_wall_seconds-usage.wall_seconds,
                                                       limits.ordinary_cpu_seconds-usage.cpu_seconds))
                                          if admission.allowed else 0.0)}
        # Inner callbacks only check time while doing already-admitted work.
        # Every new admission still reads the authoritative evaluation balance.
        if not inner:
            remaining.update(run_fe_remaining=self.ledger.remaining_fe,
                             l2_fe_remaining=2000-totals["formal_fe"])
        return remaining

    def _sync_repair(self, callback_state=None):
        # Only the round-end host can borrow the live episode between events.
        # Its archive takes an independent copy when the repair closes.
        state = self.repair.state if callback_state is None else callback_state
        update = self.state["update"]
        elapsed = state.get("elapsed_seconds", 0.0)
        accounted = update.get("repair_seconds_accounted", 0.0)
        if elapsed < accounted:
            raise IntegrityError("L2 elapsed time moved backwards")
        self.state["l2_totals"]["elapsed_seconds"] += elapsed-accounted
        update["repair_seconds_accounted"] = elapsed
        if callback_state is None and not self.config.round_end_snapshots_only:
            state = deepcopy(state)
        update["repair_state"] = state

    def _repair_return_reason(self, qualified_call_id):
        """The episode asks only after a unique formal, policy-qualified candidate."""
        if self.config.l2_return_policy == "first_legal":
            return "first_qualified_legal"
        if self.config.l2_return_policy == "first_source_win":
            source_k = self.state["update"]["source"]["receipt"]["values"]["K"]
            receipt = self.ledger.get_receipt(qualified_call_id)
            if receipt["values"]["K"] > source_k:
                return "qualified_strict_source_K_improvement"
        return None

    def _prepare_repair_gap(self, check_budget, path_ok):
        """Host-owned selection. Only geometry crosses into the repair episode."""
        from .l1_gap import prepare_gap
        update = self.state["update"]
        raw = update["raw_record"]
        history = [record for record in self.state["complete_results"]
                   if record["call_id"] < raw["call_id"]]
        candidate = prepare_gap(self.scene, raw, update["source"], history,
                                check_budget=check_budget, path_ok=path_ok)
        if candidate is None:
            return None
        return {key: candidate[key] for key in ("u", "positions", "moved_slots")}

    def _prepare_coverage_repair(self, check_budget, path_ok):
        from .l2_coverage import prepare_coverage, rollback_instruction
        from .l2_episode import coverage_instruction
        update = self.state["update"]
        raw = update["raw_record"]
        route = update.get("repair_route", {})
        if "rollback_slots" in route:
            check_budget()
            return rollback_instruction(raw, update["source"], route["rollback_slots"])
        history = [record for record in self.state["complete_results"] if record["call_id"] < raw["call_id"]]
        if route.get("mode") == "joint_hover":
            from .l2_hover_joint import propose_joint_hover
            candidate = propose_joint_hover(self.scene, raw, update["source"], history,
                                            check_budget=check_budget, path_ok=path_ok)
            return {"allow_deep": True, "candidate": candidate}
        decision = prepare_coverage(self.scene, raw, update["source"], history,
                                    check_budget=check_budget, path_ok=path_ok,
                                    **({"potential": route["potential"]} if "potential" in route else {}))
        return coverage_instruction(decision)

    def _repair_identity(self, update):
        identity = {"run_id": self.ledger.run_id, "pid": update["pid"],
                    "outer_round": self.state["outer_round"], "episode_ordinal": update["episode_ordinal"]}
        if self.config.l2_return_policy != "original":
            identity["return_policy"] = self.config.l2_return_policy
        return identity

    def _admit_repair_backup(self):
        """Leave a fee for each scheduled raw update through the next leader."""
        r = self.state["round"]
        leader = r.get("branch_pid")
        if leader is None:
            return True
        population = self.config.population
        next_index = len(r["completed"]) + 1  # this raw was already charged
        leader_index = (leader - r["number"]) % population
        if leader_index >= next_index:
            required = leader_index - next_index + 1
        else:
            next_leader_index = (leader - r["number"] - 1) % population
            required = population - next_index + next_leader_index + 1
        remaining = self.ledger.remaining_fe
        allowed = remaining > required
        self.state["update"]["repair_route"]["leader_reservation"] = {
            "leader_pid": leader, "raw_fees": required, "remaining_fees": remaining, "backup_admitted": allowed}
        return allowed

    def _select_repair_route(self, update):
        from .l2_coverage import (CoverageRepairContext, preflight_short_rollback, route_coverage_repair,
                                  short_repair_cannot_reconnect)
        from .l2_episode import LocalStop, V0

        limits = getattr(self, "l2_limits", None) or V0
        remaining = min(self.ledger.remaining_fe, limits["total_fe"] - self.state["l2_totals"]["formal_fe"])
        if remaining <= 0:
            return {"stop": "resource_not_admitted"}

        round_state = self.state["round"]
        pid = update["pid"]
        gi = next(i for i, group in enumerate(round_state["groups"]) if pid in group)
        archive = round_state["archives"][gi]
        ref = update["proposal"].get("trace", {}).get("references", {}).get("leader_call_id")
        group_best = max(record["receipt"]["values"]["K"] for record in archive)
        reference_k = next((r["receipt"]["values"]["K"] for r in archive
                            if ref is not None and r["call_id"] == ref), -1)
        first = not any(r["frozen"]["identity"]["pid"] == pid for r in self.state["repair_log"])
        incumbent = max(record["receipt"]["values"]["K"] for record in self.state["complete_results"])
        context = CoverageRepairContext(first, group_best, round_state["repair_round_best"],
                                        reference_k, incumbent)
        raw, source = update["raw_record"], update["source"]
        route = route_coverage_repair(self.scene, raw, source, context, remaining)
        if self.config.l2_rollback_preflight and not route.get("stop") and not route.get("mode"):
            if route.get("potential", -1) > source["receipt"]["values"]["K"]:
                return route
            begin = time.perf_counter()
            def check():
                budget = self._repair_budget(inner=True)
                elapsed = time.perf_counter() - begin
                available = min(limits["episode_time_s"] - elapsed,
                                limits["total_time_s"] - self.state["l2_totals"]["elapsed_seconds"] - elapsed,
                                budget["run_seconds_remaining"], budget["l2_seconds_remaining"] - elapsed)
                if available <= limits["reserve_time_s"]:
                    raise LocalStop("rollback preflight reached the closing reserve")
            try:
                with self.monitor.l2_fragment():
                    return preflight_short_rollback(self.scene, raw, source, route, check)
            except LocalStop:
                # Keep the old guarded route/episode's resource decision.
                pass
        if (self.config.l2_short_connectivity_precheck and not route.get("stop") and not route.get("mode")
                and "potential" in route and route["potential"] <= source["receipt"]["values"]["K"]
                and short_repair_cannot_reconnect(self.scene, raw, source)):
            route["stop"] = "short_rollback_connectivity_impossible"
        return route

    def _ensure_repair(self):
        if self.repair is not None:
            return
        # The two receipts share a navigation tree. Their independent validation
        # and projection can reuse its verified files during this entry only.
        with self.evaluator.verify_shared_files_per_scan():
            self._initialize_repair()

    def _initialize_repair(self):
        if self.config.l2_method == "v3.1":
            from .l1_v3 import initialize_repair
            return initialize_repair(self)
        from .l2_episode import RepairEpisode, V0
        from .rs_episode import RSEpisode
        update = self.state["update"]
        if not update or "raw_record" not in update:
            raise IntegrityError("Missing original raw/source for L2 recovery")
        if self.frozen_config["l2_V0"] != V0:
            raise IdentityConflict("Implemented L2 V0 differs from the frozen approved configuration")
        for record in (update["source"],update["raw_record"]):
            from .model import canonical_request
            request = self.ledger.get_request(record["call_id"])
            if canonical_bytes(canonical_request(self.scene,record["u"],record["positions"])) != canonical_bytes(
                    canonical_request(self.scene,request["u"],request["positions"])):
                raise IdentityConflict("Repair input does not match its original permanent-slot request")
            self.evaluator.validate_receipt(record["u"],record["positions"],record["receipt"],
                                            expected_meta=request["meta"])
        def persist(state, event="progress"):
            self._sync_repair(state)
            self._save("repair/"+event)
        from .l2_boundary import model_view
        episode_class = RSEpisode if getattr(self, "repair_kind", "joint") == "rs" else RepairEpisode
        if self.config.l2_axis_precheck and episode_class is not RepairEpisode:
            raise ValueError("The registered axis precheck applies only to the joint repair")
        if self.config.l2_bridge_first and episode_class is not RepairEpisode:
            raise ValueError("The bridge attempt applies only to the joint repair")
        if self.config.l2_gap_first and episode_class is not RepairEpisode:
            raise ValueError("The network gap attempt applies only to the joint repair")
        if self.config.l2_coverage_first and episode_class is not RepairEpisode:
            raise ValueError("Coverage repair applies only to the joint repair")
        mode = update.get("repair_route", {}).get("mode")
        self.repair = episode_class(model_view(self.scene),self.evaluator.navigation,
            self._repair_view(update["source"],"source"),self._repair_view(update["raw_record"]),
            identity=self._repair_identity(update),
            run_seed=self.config.run_seed,state=update.get("repair_state"),persist=persist,
            budget=self._repair_budget, projection_validator=self.repair_boundary.validate,
            limits=getattr(self, "l2_limits", None), persist_live=self.config.round_end_snapshots_only,
            axis_precheck=self.config.l2_axis_precheck,
            **({"axis_conflict_ranges": True} if self.config.l2_axis_conflict_ranges else {}),
            **({"bridge_first": True} if self.config.l2_bridge_first else {}),
            **({"prepare_gap": self._prepare_repair_gap} if self.config.l2_gap_first else {}),
            **({"prepare_coverage": self._prepare_coverage_repair} if self.config.l2_coverage_first else {}),
            **({"coverage_mode": mode} if mode is not None else {}),
            **({"admit_backup": self._admit_repair_backup} if self.config.l2_reserve_leader_update else {}),
            **({"fast_equivalent": True} if self.config.l2_fast_equivalent else {}),
            **({"qualified_return_reason": self._repair_return_reason}
               if self.config.l2_return_policy != "original" else {}),
            inner_budget=((lambda: self._repair_budget(inner=True))
                          if self.config.round_end_snapshots_only and episode_class is RepairEpisode else None))
        self._sync_repair()

    def _repair_launch_admitted(self):
        self._ensure_repair()
        b = self._repair_budget()
        # The attempt's 60s reserve is already protected, not subtracted again
        # at the transition from local work to the formal evaluation.
        return (b["run_fe_remaining"] > 0 and b["l2_fe_remaining"] > 0
                and self.repair.state["formal_fe"] < 4
                and self.repair.state["elapsed_seconds"] < 300.0
                and b["l2_seconds_remaining"] > 0 and b["run_seconds_remaining"] > 0)

    def _repair_formal_call(self):
        before = self.repair.state["elapsed_seconds"]
        start = time.perf_counter()
        try:
            return self._drive_call()
        finally:
            outside = max(0.0, time.perf_counter()-start-(self.repair.state["elapsed_seconds"]-before))
            self.repair.charge_time(outside)
            self._sync_repair()
            self._save("repair_formal_time")

    def _drive_repair(self):
        """Finish one original update; repair FE never increments raw_started."""
        if self.config.l2_method == "v3.1":
            from .l1_v3 import drive_repair
            return drive_repair(self)
        update = self.state["update"]
        before = (update.get("repair_state") or {}).get("elapsed_seconds",0.0)
        start = time.perf_counter()
        if self.config.l2_selective_repair:
            if "repair_route" not in update:
                update["repair_route"] = self._select_repair_route(update)
                if (self.config.l2_reserve_leader_update and update["repair_route"].get("mode") == "backup"
                        and not self._admit_repair_backup()):
                    update["repair_route"]["stop"] = "leader_update_budget_reserved"
            reason = update["repair_route"].get("stop")
            if reason is not None:
                if update.get("repair_state") is None:
                    if self.state["pending_call"] is not None:
                        raise IntegrityError("A skipped repair cannot have pending formal work")
                    skipped = {"stage": "DONE", "frozen": {"identity": self._repair_identity(update),
                        "raw": {"call_id": update["raw_record"]["call_id"]},
                        "source": {"call_id": update["source"]["call_id"]}},
                        "elapsed_seconds": time.perf_counter() - start, "formal_fe": 0,
                        "started_calls": [], "qualified": [], "admitted": False,
                        "counts": {"solves": 0, "diagnostic_solves": 0, "replays": 0,
                                   "reuses": 0, "restarts": 0, "point_sorts": 0},
                        "outcome": {"status": "NORMAL_NO_NEW", "winner": None, "reason": reason}}
                    self._sync_repair(skipped)
                    self._save("repair_route_closed")
                return self._finish_repair(update["repair_state"])
        try:
            with self.monitor.l2_fragment():
                self._ensure_repair()
                preparation = max(0.0,time.perf_counter()-start-
                                  (self.repair.state["elapsed_seconds"]-before))
                self.repair.charge_time(preparation)
                self._sync_repair()
                if self.state["pending_call"]:
                    if self.state["pending_call"]["kind"] != "repair":
                        raise IntegrityError("Wrong pending call inside an L2 episode")
                    if self._repair_formal_call() is False:
                        self.repair.stop_normal("formal_launch_not_admitted")
                while self.repair.state.get("outcome") is None:
                    candidate = self.repair.next_candidate()
                    self._sync_repair()
                    self._save("repair_yield")
                    if candidate is None:
                        break
                    candidate = deepcopy(candidate)
                    candidate["velocity"] = [[0.0]*3 for _ in range(self.scene.m)]
                    self._begin_call("repair",candidate)
                    if self._repair_formal_call() is False:
                        self.repair.stop_normal("formal_launch_not_admitted")
                        break
        finally:
            if self.repair is not None:
                outside = max(0.0,time.perf_counter()-start-(self.repair.state["elapsed_seconds"]-before))
                self.repair.charge_time(outside)
                self._sync_repair()
                self._save("repair_time_closed")
        return self._finish_repair(self.repair.state)

    def _finish_repair(self, episode):
        from .l1_math import transport_velocity, fallback_velocity
        outcome = episode.get("outcome")
        if not outcome or outcome["status"] == "ABNORMAL":
            raise PendingWork("L2 did not complete normally: "+str(outcome))
        update = self.state["update"]
        if "repair_decision" not in update:
            source = update["source"]
            if outcome["status"] == "NORMAL_WINNER":
                accepted = deepcopy(outcome["winner"])
                self.repair_boundary.validate(accepted)
                accepted["receipt"] = self.ledger.get_receipt(accepted["call_id"])
                accepted.pop("projection",None)
                movement = transport_velocity(self.scene,source,accepted)
                accepted["velocity"] = movement["velocity"]
                label = "REPAIR_ACCEPT"
            elif outcome["status"] == "NORMAL_NO_NEW":
                accepted = deepcopy(source)
                accepted["velocity"] = fallback_velocity(source)
                movement = {"kind":"normal_failure_damping","factor":0.7}
                label = "NORMAL_FALLBACK"
            else:
                raise IntegrityError("Unexpected L2 ending")
            update["repair_decision"] = {"kind":"l1_repair_update", "pid":update["pid"],
                "record":update["raw_record"],"accepted":accepted,"outcome":label,
                "movement":movement,"l2_enabled":bool(episode.get("admitted")),"repair_reason":outcome["reason"]}
            self._save("repair_decision_prepared")
        if not update.get("repair_applied"):
            self._apply_update(update["repair_decision"])
            self.state["repair_log"].append(deepcopy(episode))
            update["repair_applied"] = True
            self._save("repair_update_applied")
        # A normal launch refusal may leave a provably RESERVED request. It
        # remains recorded, and stops further new work rather than freeing FE.
        unstarted = self.state["pending_call"] is not None
        if not unstarted:
            self.state["update"] = None
            self.repair = None
        self._save("repair_update_closed")
        return not unstarted

    def _setup_population(self):
        from .l1_math import factor_sizes, phys_key, archive, partition
        from .l1_proposal import derive_rng
        import numpy as np
        selected = self.initializer.select_population()
        self.state["initialization"] = deepcopy(self.initializer.state)
        if not selected:
            return False
        if self.state["permutation"] is None:
            key = [METHOD, INITIALIZATION, self.config.population,
                   [phys_key(self.scene, record) for record in selected]]
            rng = derive_rng(self.scene_hash, self.config.run_seed, None, None,
                             "factor_partition", key, None)
            self.state["partition_rng_initial"] = deepcopy(rng.bit_generator.state)
            self.state["permutation"] = rng.permutation(np.arange(self.config.population, dtype=np.int64)).tolist()
            self.state["partition_rng_final"] = deepcopy(rng.bit_generator.state)
            self._save("permutation_saved")
        stage = 0 if self.config.host_policy == "factor_scheduled" else len(factor_sizes(self.config.population))-1
        groups = partition(self.state["permutation"], factor_sizes(self.config.population)[stage])
        particles = []
        for pid, seed in enumerate(selected):
            particle = deepcopy(seed)
            particle.update(pid=pid, initial_rank=self.state["permutation"].index(pid),
                            raw_started=0, update_index=0, Hist=[deepcopy(seed)],
                            learning_group={"stage_index": stage, "partition_version": 0,
                                            "members": next(g for g in groups if pid in g)})
            particles.append(particle)
        self.state.update(particles=particles, groups=groups, stage_index=stage,
                          owners=[[deepcopy(x)] for x in selected],
                          archives=[archive(self.scene, [selected[p] for p in g],
                                            self.config.archive_per_pid*len(g)) for g in groups],
                          C_init=self.ledger.confirmed_fe, Bs=self.config.max_fe-self.ledger.confirmed_fe,
                          phase="search")
        self.initializer.state["population_committed"] = True
        self.state["initialization"] = self._compact_initialization(self.initializer.state)
        self._observe("initial", stage)
        self._save("population_committed")
        return True

    @staticmethod
    def _compact_initialization(init):
        """Keep the complete audit; the legacy helper name is kept for tools.

        Selection scores/order, source counts and auxiliary/fee histories
        remain required after population commit. Storage may deduplicate
        repeated content without deleting these facts.
        """
        return deepcopy(init)

    def _begin_round(self):
        self.state["round"] = {"number": self.state["outer_round"],
            "stage_index": self.state["stage_index"], "partition_version": self.state["partition_version"],
            "publication_version": self.state["publication_version"],
            "groups": deepcopy(self.state["groups"]), "archives": deepcopy(self.state["archives"]),
            "hist": [deepcopy(p["Hist"]) for p in self.state["particles"]],
            "completed": [], "pending": {str(p): [] for p in range(self.config.population)},
            "publish_prepared": None, "published": False, "partition_prepared": None,
            "partition_committed": False, "observed": False}
        if self.config.l2_selective_repair:
            self.state["round"]["repair_round_best"] = max(
                p["receipt"]["values"]["K"] for p in self.state["particles"])
        if self.config.branch_exchange or self.config.l2_joint_reconnection:
            from .l1_math import is_formal
            # Pick once from the live population at round open. Ties follow
            # the ordinary rotating visitation order; other particles keep PSO.
            start = self.state["outer_round"] % self.config.population
            eligible = (p for p in self.state["particles"] if is_formal(p))
            best = min(eligible, key=lambda p: (-p["receipt"]["values"]["K"],
                       (p["pid"] - start) % self.config.population), default=None)
            leader = best["pid"] if best is not None else None
            if self.config.branch_exchange:
                self.state["round"]["branch_pid"] = leader
            if self.config.l2_joint_reconnection:
                self.state["round"]["joint_leader_pid"] = leader
        self._save("round_started")

    def _branch_proposal(self, update):
        """Return a sealed coordinated raw candidate, or fall back to ordinary PSO."""
        from .l1_branch import propose_branch
        source = update["source"]
        number = self.state["outer_round"]
        binding = {"round": number, "pid": update["pid"], "source_call_id": source["call_id"],
                   "episode_ordinal": update["episode_ordinal"]}
        saved = update["proposal"]
        if saved is not None:
            if saved.get("schema") != BRANCH_PROPOSAL:
                return None  # ordinary proposal already in progress
            if saved["frozen"] != binding or saved["phase"] != "complete":
                raise IntegrityError("Saved branch proposal does not match its original update")
            return saved
        start = time.perf_counter()
        candidate = propose_branch(self.scene, source, variant=number)
        self.ledger.record_cost("branch_proposal/" + uuid.uuid4().hex, {
            "category": "branch_proposal", "round": number, "formal_fe": 0,
            "wall_seconds": time.perf_counter()-start, "generated": candidate is not None})
        if candidate is None:
            return None
        raw = {k: candidate[k] for k in ("u", "positions", "velocity")}
        from .model import validate_candidate
        validate_candidate(self.scene, raw["u"], raw["positions"])
        return {"schema": BRANCH_PROPOSAL, "phase": "complete", "frozen": binding,
                "raw": raw, "trace": {"branch_exchange": candidate["branch"]}}

    def _propose(self):
        from .l1_proposal import generate_proposal
        round_state = self.state["round"]
        if self.state["update"] is None:
            pid = (self.state["outer_round"]+len(round_state["completed"])) % self.config.population
            self.state["update"] = {"pid": pid, "source": deepcopy(self.state["particles"][pid]),
                                    "episode_ordinal": self.state["particles"][pid]["raw_started"],
                                    "proposal": None}
            self._save("update_started")
        update = self.state["update"]
        pid = update["pid"]
        gi = next(i for i, group in enumerate(round_state["groups"]) if pid in group)
        def persist(proposal):
            update["proposal"] = proposal
            self._save("proposal/" + proposal["phase"])
        proposal = None
        if pid == round_state.get("branch_pid"):
            proposal = self._branch_proposal(update)
        if proposal is None:
            proposal = generate_proposal(
                self.scene, update["source"], round_state["hist"][pid], round_state["archives"][gi],
                run_seed=self.config.run_seed, t=self.state["outer_round"], pid=pid,
                episode_ordinal=update["episode_ordinal"], scene_hash=self.scene_hash,
                omega=self.config.omega, c_learn=self.config.c_learn,
                checkpoint=update["proposal"], persist=persist, persist_live=self.config.round_end_snapshots_only,
                protect_connected_reset=self.config.protect_connected_reset)
        update["proposal"] = proposal
        self._save("raw_sealed")
        self._begin_call("raw", proposal["raw"])

    def _close_round(self):
        from .l1_math import archive, factor_sizes, partition, stage_index
        r = self.state["round"]
        if len(r["completed"]) != self.config.population or len(set(r["completed"])) != self.config.population:
            raise IntegrityError("Only a complete normal round may publish")
        if r["publish_prepared"] is None:
            owners = [old+deepcopy(r["pending"][str(pid)]) for pid, old in enumerate(self.state["owners"])]
            archives = []
            for i, group in enumerate(self.state["groups"]):
                new = [rec for pid in group for rec in r["pending"][str(pid)]]
                archives.append(archive(self.scene, self.state["archives"][i]+new,
                                        self.config.archive_per_pid*len(group)))
            r["publish_prepared"] = {"owners": owners, "archives": archives}
            self._save("publish_prepared")
        if not r["published"]:
            self.state.update(deepcopy(r["publish_prepared"]))
            self.state["publication_version"] += 1
            r["published"] = True
            self._save("published")
        admitted = self._future_admitted()
        if admitted and not r["partition_committed"]:
            target = stage_index(self.config.population, self.config.max_fe, self.state["C_init"],
                                 self.ledger.confirmed_fe, self.config.host_policy)
            if target < self.state["stage_index"]:
                raise IntegrityError("Stage moved backwards")
            if target > self.state["stage_index"]:
                if r["partition_prepared"] is None:
                    groups = partition(self.state["permutation"], factor_sizes(self.config.population)[target])
                    r["partition_prepared"] = {"target": target, "groups": groups, "archives": []}
                    self._save("partition_prepared")
                prepared = r["partition_prepared"]
                while len(prepared["archives"]) < len(prepared["groups"]):
                    group = prepared["groups"][len(prepared["archives"])]
                    allowed = [rec for pid in group for rec in self.state["owners"][pid]]
                    prepared["archives"].append(archive(self.scene, allowed, self.config.archive_per_pid*len(group)))
                    self._save("partition_archive_prepared")
                admitted = self._future_admitted()
                if admitted:
                    old = self.state["stage_index"]
                    self.state.update(stage_index=target, groups=deepcopy(prepared["groups"]),
                                      archives=deepcopy(prepared["archives"]))
                    self.state["partition_version"] += 1
                    for p in self.state["particles"]:
                        p["learning_group"] = {"stage_index": target, "partition_version": self.state["partition_version"],
                                               "members": next(g for g in self.state["groups"] if p["pid"] in g)}
                    r["partition_committed"] = True
                    self.state["stage_log"].append({"from": old, "to": target,
                        "after_round": self.state["outer_round"], "FE": self.ledger.confirmed_fe})
                    self._save("partition_committed")
        if not r["observed"]:
            self._observe("round", r["stage_index"], self.state["stage_index"] if admitted else None)
            r["observed"] = True
            self._save("round_observed")
        self.state["outer_round"] += 1
        self.state["round"] = None
        self._save("round_closed")

    def _observe(self, kind, generation_stage, next_stage=None):
        from .l1_diagnostics import population_snapshot
        observation = population_snapshot(self.scene, self.state["particles"])
        observation.update(kind=kind, outer_round=self.state["outer_round"],
                           generation_stage=generation_stage, next_round_stage=next_stage,
                           formal_FE=self.ledger.confirmed_fe)
        self.state["observations"].append(observation)

    def _finish(self, reason):
        from .l1_math import final_front
        if self.state["final_output_committed"]:
            return deepcopy(self.state["final_output"])
        if not self.state["finalization_pending"]:
            self.state.update(finalization_pending=True, stop_reason=reason,
                              final_input_call_ids=[r["call_id"] for r in self.state["complete_results"]])
            self._save("finalization_pending")
        self._check(finalization=True, force=True)
        front = final_front(self.scene, self.state["complete_results"])
        output = {"status": "normal", "reason": self.state["stop_reason"],
                  "K_eval": max((r["receipt"]["values"]["K"] for r in front), default=0),
                  "front": front, "formal_FE": self.ledger.confirmed_fe,
                  "C_init": self.state["C_init"], "completed_rounds": self.state["outer_round"],
                  "partial_round": deepcopy(self.state["round"]),
                  "population_complete": bool(self.state["particles"]),
                  "update_count": len(self.state["update_log"]), "l2_enabled": self.config.l2_enabled,
                  "l2_totals": deepcopy(self.state["l2_totals"]),
                  "repair_episodes": len(self.state["repair_log"]),
                  "formal_experiment": False, "parameter_tuning": False,
                  "observations": self.state["observations"], "stage_log": self.state["stage_log"]}
        if self.config.l2_joint_reconnection:
            output["joint_reconnection_log"] = deepcopy(self.state["joint_reconnection_log"])
        if self.config.l2_parent_followup:
            followup = self.state.get(JOINT_PARENT_FOLLOWUP)
            if followup and followup["outcome"] is None:
                self._close_parent_followup(followup, "search_finished")
            output[JOINT_PARENT_FOLLOWUP] = deepcopy(followup)
        self.state.update(final_output=output, final_output_committed=True, phase="finished")
        self._save("final_output_committed")
        self._publish("l1-result.json", output)
        return deepcopy(output)

    def run(self):
        from .l1_initialization import InitializationError
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            report = self._audit_ledger()
            if self._blocked(report) or self.evaluator is None:
                raise PendingWork("Run has unresolved/erroneous original work; no new evaluation")
            if self.state["phase"] == "abnormal":
                raise PendingWork(self.state["stop_reason"])
            if self.state["final_output_committed"]:
                self._publish("l1-result.json", self.state["final_output"])
                return deepcopy(self.state["final_output"])
            if self.state["finalization_pending"]:
                # A reserved but proven unstarted request remains a fact; it
                # is not launched after normal finalization has already begun.
                return self._finish(self.state["stop_reason"])
            if self.state["pending_call"]:
                if self.state["pending_call"]["kind"] == "repair":
                    completed = self._drive_repair()
                elif self.state["pending_call"]["kind"] == "joint_reconnection":
                    completed = self._drive_joint()
                elif self.state["pending_call"]["kind"] == JOINT_PARENT_FOLLOWUP:
                    completed = self._drive_parent_followup()
                else:
                    completed = self._drive_call()
                if completed is False:
                    return self._finish("budget_or_resource_stop")
            if self.state["phase"] == "initialization":
                while True:
                    candidate = self.initializer.next_candidate(self.ledger.remaining_fe)
                    if candidate is None:
                        break
                    self._begin_call("initialization", candidate)
                    if self._drive_call() is False:
                        return self._finish("budget_or_resource_stop")
                if not self.initializer.state.get("generation_complete"):
                    return self._finish("initialization_resource_stop")
                if not self._setup_population():
                    return self._finish("initialization_not_found")
            while True:
                if self.state["update"] and "raw_record" in self.state["update"]:
                    if not self._drive_repair():
                        return self._finish("repair_launch_not_admitted")
                job = (self.state["round"] or {}).get("joint_reconnection")
                if job and job["phase"] != "closed" and not self._drive_joint():
                    return self._finish("joint_launch_not_admitted")
                if self.config.l2_parent_followup and not self._drive_parent_followup():
                    return self._finish("joint_parent_launch_not_admitted")
                if self.state["round"] is not None and len(self.state["round"]["completed"]) == self.config.population:
                    self._close_round()
                if not self._admitted():
                    return self._finish("FE_exhausted")
                if self.state["round"] is None:
                    self._begin_round()
                self._propose()
                if self._drive_call() is False:
                    return self._finish("budget_or_resource_stop")
        except InitializationError as exc:
            self.state.update(phase="abnormal", stop_reason="INVARIANT_MISMATCH: " + str(exc))
            self._save("initialization_invariant_mismatch")
            raise
        except ResourceError:
            # Pending trusted work must finish before a normal stop. If total
            # saving limits prevent that, leave its checkpoint unfinished.
            if self.state["pending_call"] or (self.state["round"] and
                    len(self.state["round"]["completed"]) == self.config.population):
                raise
            return self._finish("resource_stop")
        finally:
            self.ledger.record_cost("l1_host/"+uuid.uuid4().hex, {
                "category": "l1_inclusive_host_interval", "formal_FE_added_in_interval": None,
                "wall_seconds": time.perf_counter()-wall, "cpu_seconds": time.process_time()-cpu,
                "cpu_scope": "current_process_only", "overlaps_formal_intervals": True})

    def close(self):
        if self._closed:
            return
        try:
            if self.monitor is not None:
                self.monitor.close()
        finally:
            if self.ledger is not None:
                self.ledger.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
