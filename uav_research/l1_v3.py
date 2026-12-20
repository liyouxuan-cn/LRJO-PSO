"""Trusted host operations for the L2 v3.2 repair entrance."""

from copy import deepcopy
import time

from .auxiliary import exact_token
from .ledger import IdentityConflict, IntegrityError, PendingWork


LATE_ADMISSION_REFUSAL = "formal_launch_not_admitted_after_reservation"


def _verified_input_views(run, source, raw):
    originals = {}
    for record in (source, raw):
        if record.get("run_id") != run.ledger.run_id:
            raise IdentityConflict("Repair input belongs to another run")
        cid = record["call_id"]
        request = run.ledger.request_for_original_receipt(cid, record["receipt"])
        originals[cid] = request, record["receipt"]
    # The single writer projects just these two authenticated originals. Keep
    # the run's evaluator identity, sealed layouts and auxiliary query history.
    boundary = run._get_repair_boundary()
    resolve = boundary.resolver
    try:
        boundary.resolver = originals.__getitem__
        return boundary.project(source, "source"), boundary.project(raw, "raw")
    finally:
        boundary.resolver = resolve


def initialize_repair(run):
    from .l1_gap import _service_rows
    from .l2_boundary import model_view
    from .l2_coverage import prepare_coverage_candidates
    from .l2_episode import V0
    from .l2_hover_joint import propose_joint_hover
    from .l2_v3 import AuxLedger, AuxScorer
    from .l2_v3_episode import RepairEpisodeV3
    from .network import communication

    update = run.state["update"]
    if not update or "raw_record" not in update:
        raise IntegrityError("Missing original raw/source for v3 repair recovery")
    if getattr(run, "repair_kind", "joint") != "joint":
        raise ValueError("The v3.1 method requires the joint repair episode")
    limits = run.frozen_config["l2_V0"]
    if limits != V0:
        raise IdentityConflict("Implemented L2 V0 differs from the frozen approved configuration")
    scene, evaluator = run.scene, run.evaluator
    source, raw = update["source"], update["raw_record"]
    source_view, raw_view = _verified_input_views(run, source, raw)
    prepared = {exact_token(source_view), exact_token(raw_view)}

    def validate_prepared(view):
        if exact_token(view) not in prepared:
            raise IdentityConflict("Repair constructor received a different physical projection")

    tables = run.state.setdefault("v3_repair_aux", {})
    ledger = AuxLedger(tables.setdefault(str(raw["call_id"]), {}))
    ledger.state["sessions"][-1]["host_session"] = run._session
    # Closed updates archive the repair episode but drop the host-side table.
    graphs = update.setdefault("v3_tie_service_graphs", {})
    scorer = AuxScorer(evaluator, raw_view["projection"]["evaluation_identity"],
                       ledger=ledger, scope="repair.score", reference_k=source["receipt"]["values"]["K"],
                       service_graphs=graphs)
    run.state.setdefault("v3_score_checks", [])
    potential = None
    raw_service = None

    def class_upper(kind, plan, hover):
        nonlocal potential, raw_service
        active = plan["enabled_slots"]
        scope = "repair." + kind + ".upper"
        with ledger.measure(scope):
            if raw_service is None:
                raw_service = _service_rows(scene, raw["receipt"])
            rows, order = raw_service
            if kind == "short":
                potential = scorer.flow(rows, order, scope=scope)
                upper = potential + 2 * scene.Q
            else:
                fixed = (set(active) - set(hover)) if kind == "hover" else set(plan["fixed_slots"])
                indices = [i for i, slot in enumerate(order) if slot in fixed]
                retained = tuple(tuple(row[i] for i in indices) for row in rows)
                flow = scorer.flow(retained, sorted(fixed), scope=scope)
                upper = flow + (len(active) - len(fixed)) * scene.Q
            return min(len(active) * scene.Q, scene.N, upper)

    def prepare_short(check_budget, path_ok, bound, stats):
        return prepare_coverage_candidates(scene, raw, source, check_budget=check_budget,
                                           path_ok=path_ok, short_bound=bound, stats=stats,
                                           ledger=ledger, potential=potential)

    def prepare_hover(check_budget, path_ok):
        scope = "repair.hover.generator"

        def eligibility(_scene, positions, slots, _threshold):
            return scorer.eligibility(positions, slots, scope=scope)

        def communicate(model, positions, order):
            ledger.count(scope, "communication_calls")
            return communication(model, positions, order)

        def flow(rows, depths, _capacity):
            return scorer.flow(rows, depths, scope=scope)

        with ledger.measure(scope):
            # Receipts encode direct-to-root BFS parents as None. The legacy
            # generator's default instead expects the network ROOT sentinel.
            return propose_joint_hover(scene, raw, source, history=(), check_budget=check_budget,
                                       path_ok=path_ok, eligibility_query=eligibility,
                                       communication_query=communicate, flow_query=flow,
                                       root_parent=None)

    def score(candidate, precheck, key):
        return scorer.inventory_score(candidate["u"], candidate["positions"], precheck, key=key)

    def persist(state, event="progress"):
        run._sync_repair(state)
        run._save("repair/" + event)

    run.repair = RepairEpisodeV3(
        model_view(scene), evaluator.navigation, source_view, raw_view,
        reference_k=source["receipt"]["values"]["K"], class_upper=class_upper,
        prepare_short=prepare_short, prepare_hover=prepare_hover, score=score, ledger=ledger,
        identity=run._repair_identity(update), run_seed=run.config.run_seed,
        state=update.get("repair_state"), persist=persist, budget=run._repair_budget,
        projection_validator=validate_prepared, limits=limits,
        persist_live=run.config.round_end_snapshots_only, axis_precheck=run.config.l2_axis_precheck,
        axis_conflict_ranges=run.config.l2_axis_conflict_ranges,
        fast_equivalent=run.config.l2_fast_equivalent,
        qualified_return_reason=run._repair_return_reason,
        inner_budget=(lambda: run._repair_budget(inner=True)) if run.config.round_end_snapshots_only else None,
    )
    # Later formal returns and retained records use the normal live episode
    # resolver. A new construction (including recovery) re-reads both originals.
    run.repair.projection_validator = run._get_repair_boundary().validate
    run._sync_repair()


def report_score_check(run, *, call_id, entrance, pid, candidate, receipt):
    """Report one original return, including non-comparable violation/error returns."""
    checks = run.state.setdefault("v3_score_checks", [])
    status = receipt["status"]
    comparable = status == "feasible_G"
    certified = None if status == "implementation_error" else receipt["values"]["K"]
    if comparable:
        mismatch = certified != candidate["K_hat"]
        reason = "K_mismatch" if mismatch else "K_match"
    elif status == "violation":
        mismatch, reason = True, "violation_population_not_comparable"
    else:
        mismatch, reason = None, "implementation_error_certified_K_missing"
    row = {
        "run_id": run.ledger.run_id, "call_id": call_id, "entrance": entrance, "pid": pid,
        "outer_round": run.state["outer_round"], "content_key": candidate["content_key"],
        "R": candidate["R"], "K_hat": candidate["K_hat"], "precheck": deepcopy(candidate["precheck"]),
        "status": status, "certified_K": certified, "comparable": comparable,
        "reason": reason, "mismatch": mismatch,
    }
    if "tie_facts" in candidate:
        facts = candidate["tie_facts"]
        row["cost_tie"] = {
            "graph_id": facts["graph_id"], "selected_cost": facts["deployment_cost"],
            "original_rank_winner": candidate.get("original_rank_winner", candidate["content_key"]),
            "original_rank_winner_cost": candidate.get("original_rank_winner_cost", facts["deployment_cost"]),
        }
    for previous in checks:
        if previous["call_id"] == call_id:
            if previous != row:
                raise IdentityConflict("Original v3 score check differs after recovery")
            return False
    checks.append(row)
    return True


def reconcile_repair_checks(run):
    """Read original receipts only, including returns already closed by the ledger."""
    submitted = run.repair.v3["submitted"]
    update = run.state["update"]
    recorded = {row["call_id"] for row in run.state["v3_score_checks"]}
    updated = False
    for cid in run.repair.state["started_calls"]:
        if cid in recorded:
            continue
        try:
            receipt = run.ledger.get_receipt(cid)
        except PendingWork:
            continue
        updated |= report_score_check(run, call_id=cid, entrance="repair", pid=update["pid"],
                                      candidate=submitted[str(cid)], receipt=receipt)
    if updated:
        run._save("v3_repair_score_checked")


def abort_repair_error(run, receipt):
    pending = run.state["pending_call"]
    report_score_check(run, call_id=pending["call_id"], entrance="repair",
                       pid=run.state["update"]["pid"], candidate=pending["candidate"],
                       receipt=receipt)
    run.repair._abnormal("Formal L3 returned implementation_error")


def reconcile_blocked_error(run, report):
    """Retain the error even on recovery paths that cannot construct an evaluator."""
    pending = run.state["pending_call"]
    if pending is None or pending["call_id"] not in report.errors:
        return
    kind, cid = pending["kind"], pending["call_id"]
    if kind not in ("repair", "joint_reconnection"):
        return
    repair = run.state["update"]["repair_state"] if kind == "repair" else None
    pid = run.state["update"]["pid"] if repair is not None else run._joint_job()["pid"]
    added = report_score_check(run, call_id=cid, entrance=kind, pid=pid,
                               candidate=pending["candidate"], receipt=run.ledger.get_receipt(cid))
    if repair is not None and repair["stage"] != "ABNORMAL_CLOSE":
        repair.update(stage="ABNORMAL_CLOSE", outcome={
            "status": "ABNORMAL", "winner": None, "reason": "Formal L3 returned implementation_error"})
        added = True
    if added:
        run._save("v3_blocked_error_checked")


def drive_repair(run):
    """Drive v3 T1–T4 through the shared single formal request lifecycle."""
    update = run.state["update"]
    before = (update.get("repair_state") or {}).get("elapsed_seconds", 0.0)
    start = time.perf_counter()
    try:
        with run.monitor.l2_fragment():
            run._ensure_repair()
            preparation = max(0.0, time.perf_counter() - start -
                              (run.repair.state["elapsed_seconds"] - before))
            run.repair.charge_time(preparation)
            run._sync_repair()
            reconcile_repair_checks(run)
            if run.state["pending_call"]:
                if run.state["pending_call"]["kind"] != "repair":
                    raise IntegrityError("Wrong pending call inside a v3 repair episode")
                outcome = run.repair.state["outcome"]
                # A normal late refusal retains its original RESERVED fact.
                # Recovery may finish the host update, but must never start it.
                if outcome is None or outcome["reason"] != LATE_ADMISSION_REFUSAL:
                    if run._repair_formal_call() is False:
                        run.repair.stop_normal(LATE_ADMISSION_REFUSAL)
                    reconcile_repair_checks(run)
            while run.repair.state["outcome"] is None:
                if run.repair.state["stage"] == "V3_AFTER_VIOLATION":
                    launch = run._future_admitted() and run._repair_launch_admitted()
                    run.repair.continue_after_violation(launch_admitted=launch)
                    continue
                candidate = run.repair.next_candidate()
                run._sync_repair()
                run._save("repair_yield")
                if candidate is None:
                    if run.repair.state["stage"] == "V3_AFTER_VIOLATION":
                        continue
                    break
                if not (run._future_admitted() and run._repair_launch_admitted()):
                    run.repair.stop_normal("formal_launch_not_admitted_before_reservation")
                    break
                run.repair.mark_launch_requested(run.state["next_call_id"])
                run._sync_repair()
                run._begin_call("repair", candidate)
                if run._repair_formal_call() is False:
                    run.repair.stop_normal(LATE_ADMISSION_REFUSAL)
                reconcile_repair_checks(run)
    finally:
        if run.repair is not None:
            outside = max(0.0, time.perf_counter() - start -
                          (run.repair.state["elapsed_seconds"] - before))
            run.repair.charge_time(outside)
            run._sync_repair()
            run._save("repair_time_closed")
    return run._finish_repair(run.repair.state)
