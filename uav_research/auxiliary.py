"""Shared L3 auxiliary services (04 sections 13.5--13.9).

These methods never enter ``evaluate`` and never increment a formal FE.  They
return complete/incomplete/error envelopes and account actual local work.  The
caller retains these records in the run ledger and controls its own budget.
The receipt resolver is a trusted read-only boundary: it must resolve the given
run/call reference to the immutable original request and its original receipt.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from typing import Any, Callable
import uuid

from .geometry import distance, point_box_distance
from .model import InputError, canonical_request, point, position_order, valid_string, validate_candidate
from .network import ROOT, NumericalFailure, communication


class IdentityConflict(ValueError):
    """A sealed reference was used for different exact input or rule identity."""


class AuxiliaryBudgetStop(TimeoutError):
    """Caller-requested auxiliary stop, never an unreachable conclusion."""


def _tag(value):
    """Typed exact encoding, including binary64 sign of zero and mapping keys."""
    if value is None:
        return ["null"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        return ["int", str(value)]
    if type(value) is float:
        return ["binary64", value.hex()]
    if type(value) is str:
        return ["string", value]
    if type(value) in (tuple, list):
        return ["sequence", [_tag(v) for v in value]]
    if type(value) is dict:
        entries = [[_tag(k), _tag(v)] for k, v in value.items()]
        entries.sort(key=lambda item: json.dumps(item[0], separators=(",", ":")))
        return ["mapping", entries]
    if isinstance(value, LayoutRef):
        return _tag(value.to_dict())
    raise InputError(f"unsupported reference value type: {type(value).__name__}")


def exact_token(value) -> str:
    """Public identity helper; no rounding or Python float/tuple equality."""
    return json.dumps(_tag(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _error_hint(value):
    try:
        # ASCII escaping keeps even malformed Unicode input safe to persist.
        return {"typed_input_json": json.dumps(_tag(value), ensure_ascii=True,
                                               allow_nan=False, separators=(",", ":"))}
    except (InputError, TypeError, ValueError):
        return {"invalid_input_type": type(value).__name__}


def _json_check(value):
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _safe_text(value) -> str:
    return str(value).encode("utf-8", errors="backslashreplace").decode("utf-8")


@dataclass(frozen=True)
class LayoutRef:
    layout_ref: str
    u: tuple[int, ...]
    positions: tuple[tuple[float, float, float], ...]
    active_slots: tuple[int, ...]
    evaluation_identity: dict
    request_ref: Any = None
    receipt_ref: Any = None

    def to_dict(self) -> dict:
        return asdict(self)


class _Work:
    def __init__(self, check_budget):
        self.callback = check_budget
        self.counts: dict[str, int] = {}

    def add(self, name: str, amount: int = 1):
        self.counts[name] = self.counts.get(name, 0) + amount

    def check(self):
        self.add("budget_checkpoints")
        if self.callback is not None:
            self.callback()


class AuxiliaryService:
    def __init__(self, evaluator, *, receipt_resolver: Callable | None = None,
                 account_sink: Callable | None = None, namespace: str | None = None):
        self.evaluator = evaluator
        self.scene = evaluator.scene
        self.navigation = evaluator.navigation
        self.identity = deepcopy(evaluator.identity)
        self._bound_identity = deepcopy(self.identity)
        self._identity_token = exact_token(self.identity)
        self._navigation_token = exact_token(self.navigation.evaluation_identity)
        self.receipt_resolver = receipt_resolver
        self.account_sink = account_sink
        # This identifier is not a search seed and never enters an RNG stream.
        self.namespace = namespace or f"aux-{uuid.uuid4().hex}"
        if not valid_string(self.namespace):
            raise InputError("invalid auxiliary namespace")
        self._layout_serial = 0
        self._query_serial = 0
        self._layouts: dict[str, LayoutRef] = {}
        self._layout_tokens: dict[str, str] = {}
        self._query_bindings: dict[str, str] = {}
        self._query_totals: dict[str, dict] = {}
        self._history: list[dict] = []
        self._sequences: dict[str, tuple[dict, Any]] = {}

    def _check_identity(self, supplied):
        if exact_token(self.identity) != self._identity_token:
            raise IdentityConflict("auxiliary service identity was altered after binding")
        if exact_token(supplied) != self._identity_token:
            raise IdentityConflict("query identity does not exactly equal the frozen full evaluator identity")
        if exact_token(self.evaluator.identity) != self._identity_token:
            raise IdentityConflict("evaluator identity changed after auxiliary service binding")
        if exact_token(self.navigation.evaluation_identity) != self._navigation_token:
            raise IdentityConflict("navigation preprocessing identity changed after binding")

    def seal_layout(self, u, positions, evaluation_identity, *, layout_ref=None,
                    request_ref=None, receipt_ref=None) -> LayoutRef:
        """Seal a recoverable complete request layout; inactive slots use p0.

        This is a host-side registration operation, not an auxiliary verdict.
        The caller persists the returned object with its normal state records.
        """
        self._check_identity(evaluation_identity)
        try:
            _json_check(request_ref)
            _json_check(receipt_ref)
        except (ValueError, TypeError, UnicodeError) as exc:
            raise InputError("layout provenance references must be finite JSON data") from exc
        request = canonical_request(self.scene, u, positions)
        active = tuple(i for i, enabled in enumerate(request["u"]) if enabled)
        if layout_ref is None:
            self._layout_serial += 1
            layout_ref = f"{self.namespace}/layout/{self._layout_serial}"
        if not valid_string(layout_ref):
            raise InputError("invalid layout reference")
        result = LayoutRef(
            layout_ref, tuple(request["u"]), tuple(tuple(p) for p in request["positions"]),
            active, deepcopy(self.identity), deepcopy(request_ref), deepcopy(receipt_ref),
        )
        token = exact_token(result)
        if layout_ref in self._layout_tokens and self._layout_tokens[layout_ref] != token:
            raise IdentityConflict("layout reference already binds different exact content")
        self._layouts[layout_ref] = deepcopy(result)
        self._layout_tokens[layout_ref] = token
        return deepcopy(result)

    def get_layout(self, reference: str) -> LayoutRef:
        if reference not in self._layouts:
            raise InputError("unknown layout reference")
        return deepcopy(self._layouts[reference])

    def _layout(self, value) -> LayoutRef:
        if isinstance(value, str):
            value = self.get_layout(value)
        if not isinstance(value, LayoutRef):
            raise InputError("expected a sealed LayoutRef or its registered handle")
        if value.layout_ref not in self._layout_tokens:
            raise InputError("unregistered layout reference")
        if exact_token(value) != self._layout_tokens[value.layout_ref]:
            raise IdentityConflict("sealed layout was altered, including exact coordinate bits")
        self._check_identity(value.evaluation_identity)
        validate_candidate(self.scene, value.u, value.positions)
        return self.get_layout(value.layout_ref)

    @property
    def history(self) -> tuple[dict, ...]:
        """Copies of all attempts, including incomplete/error work, for saving."""
        return tuple(deepcopy(self._history))

    def _run(self, kind, supplied_identity, input_hint, prepare, operation,
             *, query_ref=None, check_budget=None):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        work = _Work(check_budget)
        invalid_query_ref = query_ref is not None and not valid_string(query_ref)
        supplied_query_ref = query_ref
        if query_ref is None:
            self._query_serial += 1
            query_ref = f"{self.namespace}/query/{self._query_serial}"
        elif invalid_query_ref:
            self._query_serial += 1
            query_ref = f"{self.namespace}/invalid-query/{self._query_serial}"
        payload, reason, state = None, None, "error"
        input_ref = _error_hint(input_hint)
        old = self._query_totals.get(query_ref, {}) if isinstance(query_ref, str) else {}
        try:
            if invalid_query_ref:
                raise InputError("invalid local auxiliary query reference")
            self._check_identity(supplied_identity)
            prepared, prepared_ref, binding = prepare()
            _json_check(prepared_ref)
            input_ref = prepared_ref
            token = exact_token({"kind": kind, "identity": self.identity, "input": binding})
            existing = self._query_bindings.get(query_ref)
            if existing is not None and existing != token:
                raise IdentityConflict("query reference already binds different exact input")
            self._query_bindings[query_ref] = token
            work.check()
            payload = operation(prepared, work)
            self._check_identity(supplied_identity)
            try:
                _json_check(payload)
            except (ValueError, TypeError, UnicodeError) as exc:
                raise ArithmeticError("auxiliary result is not finite serializable JSON") from exc
            state = "complete"
        except TimeoutError as exc:
            state, reason, payload = "incomplete", {"code": "budget_stop", "detail": str(exc)}, None
        except IdentityConflict as exc:
            reason, payload = {"code": "identity_conflict", "detail": str(exc)}, None
        except (InputError, ValueError, TypeError, KeyError) as exc:
            reason, payload = {"code": "invalid_input", "detail": str(exc)}, None
        except (ArithmeticError, NumericalFailure) as exc:
            reason, payload = {"code": "numeric_failure", "detail": str(exc)}, None
        except Exception as exc:
            # A budget controller may use its declared BudgetExhausted class.
            if type(exc).__name__ in ("BudgetExhausted", "ResourceStop"):
                state, reason, payload = "incomplete", {"code": "budget_stop", "detail": str(exc)}, None
            else:
                reason, payload = {"code": "internal_error", "detail": f"{type(exc).__name__}: {exc}"}, None
        elapsed_wall = time.perf_counter() - wall_start
        elapsed_cpu = time.process_time() - cpu_start
        checks = dict(old.get("checks", {}))
        for name, count in work.counts.items():
            checks[name] = checks.get(name, 0) + count
        account = {
            "formal_fe": 0, "attempt": old.get("attempt", 0) + 1,
            "attempt_wall_s": elapsed_wall, "attempt_cpu_s": elapsed_cpu,
            "wall_s": old.get("wall_s", 0.0) + elapsed_wall,
            "cpu_s": old.get("cpu_s", 0.0) + elapsed_cpu,
            "attempt_checks": dict(work.counts), "checks": checks,
        }
        if reason is not None:
            reason = {"code": _safe_text(reason["code"]), "detail": _safe_text(reason["detail"])}
        output_identity = deepcopy(supplied_identity)
        try:
            _json_check(output_identity)
        except (ValueError, TypeError, UnicodeError):
            output_identity = deepcopy(self._bound_identity)
            if reason is None:
                state, payload = "error", None
                reason = {"code": "invalid_input", "detail": "unserializable supplied identity"}
            reason["supplied_identity_hint"] = _error_hint(supplied_identity)
        if invalid_query_ref:
            reason["supplied_query_ref_hint"] = _error_hint(supplied_query_ref)
        envelope = {
            "query_ref": query_ref, "query_kind": kind,
            "evaluation_identity": output_identity, "input_ref": input_ref,
            "query_state": state, "payload": payload, "reason": reason, "work_account": account,
        }
        if isinstance(query_ref, str):
            self._query_totals[query_ref] = deepcopy(account)
        self._history.append(deepcopy(envelope))
        if self.account_sink is not None:
            # Failure to save accounting is a host failure, not a normal result.
            self.account_sink(query_ref, deepcopy(account))
        return envelope

    def check_geometry(self, layout, group_slots, evaluation_identity, **query_options):
        return self._group_geometry_query(layout, group_slots, evaluation_identity,
                                          None, **query_options)

    def _group_geometry_query(self, layout, group_slots, evaluation_identity,
                              distance_functions, **query_options):
        def prepare():
            record = self._layout(layout)
            if type(group_slots) not in (list, tuple):
                raise InputError("group slots must be an explicit list or tuple")
            if any(type(i) is not int or i not in record.active_slots for i in group_slots):
                raise InputError("group contains a boolean, inactive, or nonexistent slot")
            if len(set(group_slots)) != len(group_slots):
                raise InputError("group slots contain duplicates")
            group = tuple(sorted(group_slots))
            reference = {"layout_ref": record.layout_ref, "group_slots": list(group)}
            return (record, group), reference, {"layout": record.to_dict(), "group": group}

        def operation(prepared, work):
            record, group = prepared
            hover, separation = {}, {}
            checked_pairs = []
            lower, upper = self.scene.hover_lower, self.scene.hover_upper
            tolerance = self.scene.tau_geom
            box_distance, pair_distance = ((point_box_distance, distance) if distance_functions is None
                                           else distance_functions(work))
            for slot in group:
                p = record.positions[slot]
                low_fail, high_fail = [], []
                for axis in range(3):
                    work.check()
                    low_bound, high_bound = lower[axis] - tolerance, upper[axis] + tolerance
                    if not math.isfinite(low_bound) or not math.isfinite(high_bound):
                        raise ArithmeticError("non-finite expanded hover box")
                    low_fail.append(p[axis] < low_bound)
                    work.add("hover_faces_completed")
                    work.check()
                    high_fail.append(p[axis] > high_bound)
                    work.add("hover_faces_completed")
                obstacle_ids = []
                for obstacle_id, box in enumerate(self.scene.obstacles):
                    work.check()
                    if box_distance(p, box) <= tolerance:
                        obstacle_ids.append(obstacle_id)
                    work.add("point_box_checks_completed")
                hover[str(slot)] = {
                    "hover_ok": not any(low_fail + high_fail) and not obstacle_ids,
                    "lower_failed": low_fail, "upper_failed": high_fail,
                    "obstacle_ids": obstacle_ids,
                }
            threshold = self.scene.d_safe - self.scene.tau_dist
            if not math.isfinite(threshold):
                raise ArithmeticError("non-finite separation threshold")
            group_set = set(group)
            for offset, i in enumerate(record.active_slots):
                for j in record.active_slots[offset + 1:]:
                    if i not in group_set and j not in group_set:
                        continue
                    work.check()
                    value = pair_distance(record.positions[i], record.positions[j])
                    separation[f"{i},{j}"] = {
                        "pair": [i, j], "distance": value, "threshold": threshold,
                        "separation_ok": value >= threshold,
                    }
                    checked_pairs.append([i, j])
                    work.add("separation_pairs_completed")
            return {
                "layout_ref": record.layout_ref, "group_slots": list(group),
                "checked_hover_slots": list(group), "checked_sep_pairs": checked_pairs,
                "hover_by_slot": hover, "sep_by_pair": separation,
                "group_geometry_ok": all(v["hover_ok"] for v in hover.values())
                and all(v["separation_ok"] for v in separation.values()),
            }

        return self._run("geometry", evaluation_identity, {"layout_ref": getattr(layout, "layout_ref", layout)},
                         prepare, operation, **query_options)

    def check_communication(self, layout, evaluation_identity, **query_options):
        def prepare():
            record = self._layout(layout)
            return record, {"layout_ref": record.layout_ref}, record.to_dict()

        def operation(record, work):
            work.check()
            order = position_order(self.scene, record.u, record.positions)
            work.add("communication_calls_started")
            result = communication(self.scene, record.positions, order)
            work.add("communication_calls_completed")
            work.add("communication_distance_pairs_completed", len(order) * (len(order) + 1) // 2)
            work.check()
            active = record.active_slots
            return {
                "layout_ref": record.layout_ref, "active_slots": list(active),
                "root_key": ROOT, "root_position": list(self.scene.root),
                "adjacency": {str(i): list(result.adjacency[i]) for i in (ROOT, *active)},
                "depth": {str(i): result.depth[i] for i in active},
                "reachable": {str(i): result.reachable[i] for i in active},
                "net_ok": {str(i): result.depth[i] is not None and result.depth[i] <= self.scene.H for i in active},
                "parent": {str(i): result.parent[i] for i in active},
                "children": {str(i): list(result.children[i]) for i in active},
                "disconnected": list(result.disconnected), "over_hop": list(result.over_hop),
            }

        return self._run("communication", evaluation_identity, {"layout_ref": getattr(layout, "layout_ref", layout)},
                         prepare, operation, **query_options)

    def query_endpoint(self, coordinates, evaluation_identity, **query_options):
        def prepare():
            p = point(coordinates)
            return p, {"point": list(p)}, {"point": p}

        def operation(p, work):
            work.add("endpoint_queries_started")
            result = self.navigation.query(p, check_budget=work.check)
            work.add("endpoint_queries_completed")
            work.add("endpoint_grid_candidates_completed", len(result["grid_candidates"]))
            work.add("endpoint_source_checks_completed", int(result["direct_source"] is not None))
            result["evaluation_identity"] = deepcopy(self.identity)
            return result

        return self._run("endpoint", evaluation_identity, {"point_input": coordinates},
                         prepare, operation, **query_options)

    def prepare_backup(self, raw_layout, slot, evaluation_identity, **query_options):
        def prepare():
            record = self._layout(raw_layout)
            if type(slot) is not int or slot not in record.active_slots:
                raise InputError("backup slot must be an active permanent slot")
            reference = {"raw_layout_ref": record.layout_ref, "slot": slot, "point": list(record.positions[slot])}
            return record, reference, {"layout": record.to_dict(), "slot": slot}

        def operation(record, work):
            binding = {
                "raw_layout_ref": record.layout_ref, "slot": slot,
                "raw_point": list(record.positions[slot]), "evaluation_identity": deepcopy(self.identity),
                "sort_rule": "raw-first-3d-distance-node-id-v1",
            }
            sequence_id = hashlib.sha256(exact_token(binding).encode("utf-8")).hexdigest()
            reference = {"sequence_id": sequence_id, **binding}
            existing = self._sequences.get(sequence_id)
            if existing is None:
                work.add("backup_catalogs_started")
                cursor = self.navigation.backup_cursor(record.positions[slot], record.layout_ref, slot,
                                                       check_budget=work.check)
                work.add("backup_catalogs_completed")
                work.add("backup_catalog_items_prepared", len(cursor))
                self._sequences[sequence_id] = (deepcopy(reference), cursor)
            else:
                if exact_token(existing[0]) != exact_token(reference):
                    raise IdentityConflict("backup sequence identifier collision")
                cursor = existing[1]
                work.add("backup_catalog_references")
            return {"sequence_ref": reference, "next_rank": 0, "items": [],
                    "next_cursor": 0, "end_of_catalog": len(cursor) == 0}

        return self._run("backup_prepare", evaluation_identity,
                         {"raw_layout_ref": getattr(raw_layout, "layout_ref", raw_layout), "slot": slot},
                         prepare, operation, **query_options)

    def read_backup(self, sequence_ref, next_rank, max_items, evaluation_identity, **query_options):
        def prepare():
            if type(sequence_ref) is not dict or type(sequence_ref.get("sequence_id")) is not str:
                raise InputError("invalid backup sequence reference")
            sequence_id = sequence_ref["sequence_id"]
            if sequence_id not in self._sequences:
                raise InputError("backup sequence is not prepared in this service")
            original, cursor = self._sequences[sequence_id]
            if exact_token(sequence_ref) != exact_token(original):
                raise IdentityConflict("backup reference changed, including original coordinate bits")
            if type(next_rank) is not int or not 0 <= next_rank <= len(cursor):
                raise InputError("invalid backup cursor rank")
            if type(max_items) is not int or max_items < 0:
                raise InputError("backup page size must be explicitly nonnegative")
            reference = {"sequence_ref": deepcopy(original), "next_rank": next_rank, "max_items": max_items}
            return (original, cursor), reference, reference

        def operation(prepared, work):
            original, cursor = prepared
            cursor.restore(next_rank)
            work.add("backup_pages_started")
            page = cursor.read(max_items, check_budget=work.check)
            page["sequence_ref"] = deepcopy(original)
            for item in page["items"]:
                item["sequence_ref"] = deepcopy(original)
                item["path_report"]["evaluation_identity"] = deepcopy(self.identity)
            work.add("backup_pages_completed")
            work.add("backup_items_read", len(page["items"]))
            return page

        return self._run("backup_read", evaluation_identity,
                         {"sequence_ref": deepcopy(sequence_ref), "next_rank": next_rank, "max_items": max_items},
                         prepare, operation, **query_options)

    def repair_projection(self, layout, receipt_ref, raw_or_source, evaluation_identity, **query_options):
        def prepare():
            record = self._layout(layout)
            if raw_or_source not in ("raw", "source"):
                raise InputError("projection role must be raw or source")
            if (type(receipt_ref) is not dict or not valid_string(receipt_ref.get("run_id"))
                    or type(receipt_ref.get("call_id")) is not int or receipt_ref["call_id"] < 0):
                raise InputError("receipt reference must identify original run_id and call_id")
            if record.receipt_ref is not None and exact_token(record.receipt_ref) != exact_token(receipt_ref):
                raise IdentityConflict("projection uses a different receipt than the sealed layout")
            reference = {"layout_ref": record.layout_ref, "receipt_ref": deepcopy(receipt_ref), "raw_or_source": raw_or_source}
            return record, reference, {"layout": record.to_dict(), **reference}

        def operation(record, work):
            if self.receipt_resolver is None:
                raise InputError("projection requires a trusted original-request/receipt resolver")
            work.add("receipt_reads_started")
            original_request, receipt = self.receipt_resolver(deepcopy(receipt_ref))
            work.add("receipt_reads_completed")
            work.check()
            if type(original_request) is not dict or type(receipt) is not dict:
                raise InputError("receipt resolver returned malformed records")
            if receipt.get("status") not in ("feasible_G", "violation"):
                raise InputError("error or unresolved requests cannot supply a repair projection")
            original_u, original_positions = validate_candidate(
                self.scene, original_request["u"], original_request["positions"], original_request["meta"])
            original = canonical_request(self.scene, original_u, original_positions)
            expected = {"u": list(record.u), "positions": [list(p) for p in record.positions]}
            if exact_token(original) != exact_token(expected):
                raise IdentityConflict("original receipt request has different exact layout coordinates or activation")
            if original_request["meta"]["call_id"] != receipt_ref["call_id"]:
                raise IdentityConflict("receipt reference does not identify the original call")
            if exact_token(receipt.get("envelope")) != exact_token(original_request["meta"]):
                raise IdentityConflict("receipt envelope differs from the original request")
            self.evaluator.validate_receipt(record.u, record.positions, receipt, expected_meta=original_request["meta"])
            # The consumer validator's numerical equality is not an exact input
            # identity check; enforce the original endpoint bits as well.
            for i in record.active_slots:
                cert = receipt["uav_diag"][i]["path_cert"]
                if cert is not None and exact_token(cert["final_segment"][1]) != exact_token(list(record.positions[i])):
                    raise IdentityConflict("path certificate endpoint differs at binary64 identity")
            work.add("normal_receipts_validated")
            work.check()
            m = self.scene.m
            pairs = m * (m - 1) // 2
            values = receipt["violation_feedback"]["values"]
            bfs = receipt["certificates"]["bfs_tree"]
            hover, paths, network = {}, {}, {}
            for i in record.active_slots:
                hover_value = values[i]
                path_value = values[m + pairs + i]
                net_value = values[2 * m + pairs + i]
                hover_indices = [offset for offset, zeta in enumerate(receipt["zeta"])
                                 if zeta["class"] == "hover_out_of_S" and zeta["subject_id"] == i]
                hover[str(i)] = {
                    "value": hover_value, "hover_ok": hover_value == 0,
                    "diagnostic_ref": {"receipt_ref": deepcopy(receipt_ref), "zeta_indices": hover_indices},
                }
                cert = receipt["uav_diag"][i]["path_cert"]
                paths[str(i)] = {
                    "value": path_value,
                    "path_state": "hover_invalid" if hover_value > 0 else ("reachable" if path_value == 0 else "unreachable"),
                    "path_cert_ref": None if cert is None else {
                        "receipt_ref": deepcopy(receipt_ref), "field": "uav_diag.path_cert", "slot": i,
                    },
                }
                network[str(i)] = {
                    "value": net_value, "net_ok": net_value == 0,
                    "bfs_entry_ref": {"receipt_ref": deepcopy(receipt_ref), "field": "certificates.bfs_tree", "slot": i},
                }
            sep = []
            offset = m
            for i in range(m):
                for j in range(i + 1, m):
                    if values[offset] > 0:
                        sep.append({"pair": [i, j], "value": values[offset]})
                    offset += 1
            return {
                "layout_ref": record.layout_ref, "receipt_ref": deepcopy(receipt_ref),
                "evaluation_identity": deepcopy(self.identity), "formal_status": receipt["status"],
                "active_slots": list(record.active_slots), "physical_ok": all(v == 0 for v in values[:-1]),
                "hover_by_slot": hover, "path_by_slot": paths, "net_by_slot": network,
                "sep_pairs": sep, "sep_feedback_scope": "complete_all_permanent_pairs",
                "bfs": deepcopy(bfs),
                "geometry_ref": {"service": self.namespace, "capability": "frozen_geometry", "config_hash": self.identity["config_hash"]},
                "navigation_query_ref": {"service": self.namespace, "capability": "query_endpoint",
                    "navigation_id": self.identity["navigation_id"], "preprocessing_id": self.identity["preprocessing_id"],
                    "endpoint_rule_id": self.identity["endpoint_rule_id"]},
                "raw_or_source": raw_or_source,
            }

        return self._run("repair_projection", evaluation_identity,
                         {"layout_ref": getattr(layout, "layout_ref", layout), "receipt_ref": deepcopy(receipt_ref), "raw_or_source": raw_or_source},
                         prepare, operation, **query_options)
