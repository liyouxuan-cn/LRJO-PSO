"""Formal L3 evaluation and strict receipt consumption (04 sections 9--11).

Navigation preprocessing is shared within this immutable evaluator. Full result
cache capacity is zero. Auxiliary calls never increment formal evaluation fees.
"""
from __future__ import annotations

import math
import itertools
import hashlib
import os
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import time

from .model import (Scene, InputError, FEEDBACK_SCHEMA, META_KEYS, ENDPOINT_RULE,
                    canonical_json, digest, validate_candidate, position_order,
                    physical_precheck, valid_string)
from .geometry import distance, point_box_distance, hover_legal, segment_cost, segment_legal
from .navigation import Navigation
from .network import communication, snr_matrix, associate, bottleneck_feedback

RESULT_KEYS = {"envelope", "status", "values", "defined_mask", "violation_feedback",
               "zeta", "uav_diag", "user_diag", "errors", "certificates"}


def kahan(values):
    total = correction = 0.0
    for value in values:
        y = value-correction
        nxt = total+y
        correction = (nxt-total)-y
        total = nxt
        if not math.isfinite(total) or not math.isfinite(correction):
            raise ArithmeticError("non-finite compensated sum")
    return total


def physical_ok(receipt):
    return (receipt.get("status") in ("feasible_G", "violation")
            and receipt.get("violation_feedback") is not None
            and all(x == 0 for x in receipt["violation_feedback"]["values"][:-1]))


def _safe_envelope(scene, meta):
    result = scene.meta(0)
    if isinstance(meta, dict):
        for key in META_KEYS-{"call_id"}:
            if valid_string(meta.get(key)):
                result[key] = meta[key]
        if type(meta.get("call_id")) is int and meta["call_id"] >= 0:
            result["call_id"] = meta["call_id"]
    return result


def error_receipt(scene, meta, code, detail):
    return {"envelope": _safe_envelope(scene, meta), "status": "implementation_error",
            "values": {k: None for k in ("K", "E", "h_bar")},
            "defined_mask": {k: False for k in ("K", "E", "h_bar")},
            "violation_feedback": None, "zeta": [], "uav_diag": [], "user_diag": [],
            "errors": [{"code": code, "detail": str(detail)}], "certificates": {}}


class Evaluator:
    def __init__(self, scene: Scene, *, check_budget=None):
        scene.validate()
        self.scene = scene
        self.counters = {"logical_calls": 0, "cache_hits": 0, "physical_evaluations": 0,
                         "violation_feedback_builds": 0, "bottleneck_dp_relaxations": 0}
        self.timings = {}
        start = time.perf_counter()
        self.precheck = physical_precheck(scene)
        self.instance_state = self.precheck["state"]
        self.navigation = Navigation(scene, scene.manifest(), check_budget=check_budget)
        nav = self.navigation
        # Hashes bind actual arrays as well as their construction rules.
        def array_hash(array):
            import hashlib
            return hashlib.sha256(array.tobytes(order="C")).hexdigest()
        self.navigation_id = digest({"manifest": scene.manifest(),
                                     "axes": [a.tolist() for a in nav.axes],
                                     "points": array_hash(nav.points),
                                     "indices": array_hash(nav.graph.indices),
                                     "indptr": array_hash(nav.graph.indptr),
                                     "weights": array_hash(nav.graph.data)})
        self.preprocessing_id = digest({"navigation_id": self.navigation_id,
                                        "distances": array_hash(nav.distances),
                                        "predecessors": array_hash(nav.predecessors)})
        self.identity = {**{k: v for k, v in scene.meta(0).items() if k != "call_id"},
                         "feedback_schema_id": FEEDBACK_SCHEMA,
                         "navigation_id": self.navigation_id,
                         "preprocessing_id": self.preprocessing_id,
                         "endpoint_rule_id": ENDPOINT_RULE}
        self.timings["preprocessing_wall_s"] = time.perf_counter()-start
        self._shared_tree = None
        self._shared_directory = None
        self._shared_scan = None

    @contextmanager
    def verify_shared_files_per_scan(self):
        """Share verified file reads only inside one single-writer audit."""
        previous = self._shared_scan
        self._shared_scan = {}
        try:
            yield
        finally:
            self._shared_scan = previous

    def validate_receipt(self, u, positions, receipt, *, expected_meta=None):
        return validate_receipt(self.scene, u, positions, receipt,
                                expected_meta=expected_meta, navigation=self.navigation,
                                expected_identity=self.identity,
                                shared_directory=self._shared_directory, _shared_scan=self._shared_scan)

    def shared_recovery_hashes(self):
        """Observe the ten fixed files a shared-tree receipt can reference."""
        if self._shared_scan is None or self._shared_directory is None:
            return None
        hashes = []
        for name in ("dist", "parent", "points", "node_ids", "graph_data", "graph_indices",
                     "graph_indptr", "axis_0", "axis_1", "axis_2"):
            path = self._shared_directory / (name + ".npy")
            if not path.is_file():
                return None
            hashes.append(_shared_file_digest(path, self._shared_scan))
        return tuple(hashes)

    def recovery_validation_key(self, shared_hashes):
        """Bind semantic proofs to the current validator inputs, including live arrays."""
        if shared_hashes is None:
            return None
        nav = self.navigation
        arrays = (*nav.axes, nav.distances, nav.predecessors, nav.points, nav.node_ids)
        contents = tuple((a.shape, a.dtype.str, hashlib.sha256(
            a if a.flags.c_contiguous else a.tobytes(order="C")).digest()) for a in arrays)
        return (self, self.scene.config_hash, digest(self.identity), self._shared_directory,
                contents, shared_hashes)

    def tree_certificate(self):
        if self._shared_tree is not None:
            return deepcopy(self._shared_tree)
        return {"omega_g_version": self.navigation_id,
                "dist": [None if math.isinf(float(d)) else float(d)
                         for d in self.navigation.distances],
                "parent": [int(p) for p in self.navigation.predecessors]}

    def publish_preprocessing(self, directory):
        """Retain original arrays once and use verifiable references in receipts."""
        import hashlib
        import os
        import numpy as np
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files = {}
        arrays = {"dist": self.navigation.distances, "parent": self.navigation.predecessors,
                  "points": self.navigation.points, "node_ids": self.navigation.node_ids,
                  "graph_data": self.navigation.graph.data, "graph_indices": self.navigation.graph.indices,
                  "graph_indptr": self.navigation.graph.indptr}
        arrays.update({f"axis_{i}": a for i, a in enumerate(self.navigation.axes)})
        for name, array in arrays.items():
            destination = directory / f"{name}.npy"
            temporary = directory / f".{name}.tmp"
            with temporary.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            raw = temporary.read_bytes()
            if destination.exists() and destination.read_bytes() != raw:
                temporary.unlink()
                raise InputError("preprocessing file identity conflict")
            os.replace(temporary, destination)
            files[name] = {"path": destination.name, "sha256": hashlib.sha256(raw).hexdigest(),
                           "dtype": str(array.dtype), "shape": list(array.shape)}
        descriptor = {"schema": "uav-shared-navigation/20261115-v1",
                      "cache_key": self.preprocessing_id, "omega_g_version": self.navigation_id,
                      "n_nodes": len(self.navigation.points), "files": files}
        manifest = {"evaluation_identity": self.identity, "descriptor": descriptor,
                    "frozen_configuration": self.scene.manifest()}
        (directory / "manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
        self._shared_tree = descriptor
        self._shared_directory = directory
        return descriptor

    def evaluate(self, u, positions, meta, *, on_start=None):
        if on_start is not None:
            on_start()
        self.counters["logical_calls"] += 1
        start = time.perf_counter()
        try:
            u, positions = validate_candidate(self.scene, u, positions)
            if type(meta) is not dict:
                raise InputError("metadata is required")
            u, positions = validate_candidate(self.scene, u, positions, meta)
        except (InputError, TypeError, ValueError, OverflowError) as exc:
            return error_receipt(self.scene, meta, "invalid_input", exc)
        self.counters["physical_evaluations"] += 1
        try:
            result = self._evaluate(u, positions, meta)
            self.validate_receipt(u, positions, result, expected_meta=meta)
            return result
        except (ArithmeticError, OverflowError) as exc:
            return error_receipt(self.scene, meta, "numeric_failure", exc)
        except Exception as exc:
            name = type(exc).__name__
            code = "solver_failure" if name in ("FlowFailure", "SolverFailure") else (
                "numeric_failure" if name == "NumericalFailure" else "internal_assert")
            return error_receipt(self.scene, meta, code, f"{name}: {exc}")
        finally:
            self.timings["last_evaluation_wall_s"] = time.perf_counter()-start

    def _evaluate(self, u, positions, meta):
        scene = self.scene
        order = position_order(scene, u, positions)
        hover = {i: hover_legal(scene, positions[i]) for i in order}
        violations = {k: [] for k in ("hover_out_of_S", "separation_violation", "path_unreachable",
                                     "disconnected", "hop_limit_exceeded")}
        def add(kind, slot, details):
            violations[kind].append({"class": kind, "subject_id": slot, "details": details})
        for i in order:
            if not hover[i]:
                p = positions[i]
                outside = any(x < lo-scene.tau_geom or x > hi+scene.tau_geom
                              for x, lo, hi in zip(p, scene.hover_lower, scene.hover_upper))
                reason = "outside hover box" if outside else "touches obstacle " + str(next(
                    b for b, box in enumerate(scene.obstacles) if point_box_distance(p, box) <= scene.tau_geom))
                add("hover_out_of_S", i, reason)
        # Communication provides one shared distance fact for separation and net.
        comm = communication(scene, positions, order)
        rank = {slot: idx for idx, slot in enumerate(comm.node_order)}
        pair_dist = {}
        for ai, i in enumerate(order):
            for j in order[ai+1:]:
                d = comm.distances[rank[i]][rank[j]]
                pair_dist[tuple(sorted((i, j)))] = d
                if d < scene.d_safe-scene.tau_dist:
                    add("separation_violation", i, f"other slot {j}")
        paths = {}
        for i in order:
            if hover[i]:
                paths[i] = self.navigation.query(positions[i])
                if not paths[i]["reachable"]:
                    add("path_unreachable", i, "no path in frozen navigation representation")
            else:
                paths[i] = None
        for i in order:
            if i in comm.disconnected:
                add("disconnected", i, "no path to communication root")
        for i in order:
            if i in comm.over_hop:
                add("hop_limit_exceeded", i, f"depth {comm.depth[i]} > H={scene.H}")
        signals = snr_matrix(scene, positions, order)
        columns = {i: col for col, i in enumerate(order)}
        valid = tuple(i for i in order if comm.depth[i] is not None and comm.depth[i] <= scene.H)
        eligibility = tuple(tuple(row[columns[i]] >= scene.gamma_min-scene.tau_snr for i in valid)
                            for row in signals)
        flow = associate(eligibility, tuple(comm.depth[i] for i in valid), scene.Q, slots=valid)
        energy = None
        if all(paths[i] is not None and paths[i]["reachable"] for i in order):
            energy = kahan(scene.start_cost + paths[i]["E_vis"] for i in order)
        zeta = [item for group in violations.values() for item in group]
        status = "feasible_G" if not zeta and flow.K >= 1 else "violation"
        uav_diag = [None] * scene.m
        for i in order:
            path = paths[i]
            uav_diag[i] = {"E_vis": None if path is None else path["E_vis"],
                           "path_cert": None if path is None else path["path_cert"],
                           "depth": comm.depth[i], "parent": comm.parent[i],
                           "reachable": comm.depth[i] is not None}
        user_diag = [{"served": flow.assignment[j] is not None, "uav": flow.assignment[j],
                      "SNR_list": list(signals[j])} for j in range(scene.N)]
        feedback = self._feedback(u, positions, hover, paths, pair_dist, comm, signals, columns, valid, flow.K)
        assert (all(x == 0 for x in feedback)) == (status == "feasible_G")
        values = {"K": flow.K, "E": energy, "h_bar": flow.mean_hops}
        result = {"envelope": dict(meta), "status": status, "values": values,
                  "defined_mask": {k: v is not None for k, v in values.items()},
                  "violation_feedback": {"schema_id": FEEDBACK_SCHEMA, "values": feedback},
                  "zeta": zeta, "uav_diag": uav_diag, "user_diag": user_diag, "errors": [],
                  "certificates": {"dijkstra_tree": self.tree_certificate(),
                      "bfs_tree": {"depth": {str(i): comm.depth[i] for i in order},
                                   "parent": {str(i): comm.parent[i] for i in order},
                                   "children": {str(i): list(comm.children[i]) for i in order},
                                   "disconnected": list(comm.disconnected), "over_hop": list(comm.over_hop)},
                      "flow": {"K": flow.K, "enabled_order": list(order), "valid_slots": list(valid),
                               "y": [list(p) for p in flow.y],
                               "served_users": {str(i): list(flow.served_users.get(i, ())) for i in valid},
                               "loads": {str(i): flow.loads.get(i, 0) for i in valid}}}}
        return result

    def _feedback(self, u, positions, hover, paths, pair_dist, comm, signals, columns, valid, K):
        scene = self.scene
        m = scene.m
        hover_values = [0.0]*m
        path_values = [0.0]*m
        for i in range(m):
            if not u[i]:
                continue
            if not hover[i]:
                p = positions[i]
                offsets = [max(lo-scene.tau_geom-x, 0.0, x-(hi+scene.tau_geom))
                           for x, lo, hi in zip(p, scene.hover_lower, scene.hover_upper)]
                depth = math.sqrt((offsets[0]**2+offsets[1]**2)+offsets[2]**2)
                for box in scene.obstacles:
                    q = [abs(x-(lo+hi)/2)-(hi-lo)/2 for x, lo, hi in zip(p, box.lower, box.upper)]
                    outside = [max(x, 0.0) for x in q]
                    signed = math.sqrt((outside[0]**2+outside[1]**2)+outside[2]**2) + min(max(q), 0.0)
                    depth = max(depth, max(scene.tau_geom-signed, 0.0))
                hover_values[i] = 1.0+depth
            path_values[i] = 0.0 if paths[i] is not None and paths[i]["reachable"] else 1.0
        sep = [max(0.0, (scene.d_safe-scene.tau_dist)-pair_dist[(i, j)])/scene.d_safe
               if u[i] and u[j] else 0.0 for i in range(m) for j in range(i+1, m)]
        bottleneck = bottleneck_feedback(scene, positions, comm.node_order[1:],
                                         communication_report=comm)
        net = [bottleneck.values[i] if u[i] else 0.0 for i in range(m)]
        if K:
            zero = 0.0
        elif not valid:
            zero = 1.0
        else:
            best = max(row[columns[i]] for row in signals for i in valid)
            gap = max(0.0, (scene.gamma_min-scene.tau_snr)-best)
            assert gap > 0
            zero = gap/(1.0+gap)
        values = hover_values+sep+path_values+net+[zero]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ArithmeticError("invalid violation feedback")
        self.counters["violation_feedback_builds"] += 1
        self.counters["bottleneck_dp_relaxations"] += getattr(bottleneck, "relaxations", 0)
        return values


def _shared_file_digest(path, scan):
    def signature(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    expected = signature(path.stat())
    verified = scan.get(path) if scan is not None else None
    with path.open("rb") as stream:
        opened = signature(os.fstat(stream.fileno()))
        # Windows can expose birth time for stat() and status-change time
        # for fstat(). Compare each ctime against the same kind of observation.
        if opened[:4] != expected[:4]:
            raise InputError("shared navigation changed before read")
        if verified is not None and verified[:2] == (expected, opened):
            return verified[2]
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if signature(os.fstat(stream.fileno())) != opened or signature(path.stat()) != expected:
            raise InputError("shared navigation changed during verification")
    if scan is not None:
        scan[path] = expected, opened, actual
    return actual


def validate_receipt(scene, u, positions, receipt, *, expected_meta=None,
                     navigation=None, expected_identity=None, shared_directory=None,
                     _shared_scan=None):
    """Reject malformed or inconsistent receipts; not a second optimality proof."""
    def require(test, detail):
        if not test:
            raise InputError(f"invalid receipt: {detail}")
    require(type(receipt) is dict and set(receipt) == RESULT_KEYS, "top-level keys")
    canonical_json(receipt)  # No NaN, infinities or opaque objects.
    require(set(receipt["envelope"]) == META_KEYS, "envelope fields")
    require(all(valid_string(receipt["envelope"][k]) for k in META_KEYS-{"call_id"}), "envelope strings")
    require(type(receipt["envelope"]["call_id"]) is int and receipt["envelope"]["call_id"] >= 0, "envelope call ID")
    if expected_meta is not None:
        require(receipt["envelope"] == _safe_envelope(scene, expected_meta), "request envelope binding")
    require(set(receipt["values"]) == {"K", "E", "h_bar"}, "value fields")
    require(set(receipt["defined_mask"]) == {"K", "E", "h_bar"}, "mask fields")
    require(receipt["status"] in ("feasible_G", "violation", "implementation_error"), "status")
    values = receipt["values"]
    mask = receipt["defined_mask"]
    require(all(v is None or (type(v) in (int,float) and math.isfinite(v)) for v in values.values()), "finite numeric targets")
    require(all(type(mask[k]) is bool and mask[k] == (v is not None) for k, v in values.items()), "definition mask")
    if receipt["status"] == "implementation_error":
        require(all(v is None for v in values.values()), "error targets")
        require(receipt["violation_feedback"] is None and bool(receipt["errors"]), "error payload")
        require(not receipt["uav_diag"] and not receipt["user_diag"] and not receipt["certificates"] and not receipt["zeta"], "partial error payload")
        for err in receipt["errors"]:
            require(type(err) is dict and set(err) == {"code", "detail"}, "error fields")
            require(err["code"] in {"invalid_input", "numeric_failure", "solver_failure", "internal_assert", "timeout"}
                    and type(err["detail"]) is str, "error values")
        return
    require(navigation is not None, "bound navigation required to authenticate path certificates")
    u, positions = validate_candidate(scene, u, positions, receipt["envelope"])
    if expected_meta is not None:
        require(receipt["envelope"] == expected_meta, "request envelope binding")
    order = position_order(scene, u, positions)
    k = len(order)
    require(type(values["K"]) is int and 0 <= values["K"] <= min(scene.N, scene.Q*k), "K range")
    require(not receipt["errors"], "normal result errors")
    for violation in receipt["zeta"]:
        require(type(violation) is dict and set(violation) == {"class", "subject_id", "details"}, "violation fields")
        require(violation["class"] in {"hover_out_of_S", "separation_violation", "path_unreachable", "disconnected", "hop_limit_exceeded"}, "violation class")
        require(type(violation["subject_id"]) is int and violation["subject_id"] in order
                and type(violation["details"]) is str, "violation subject/detail")
    require(len(receipt["uav_diag"]) == scene.m and len(receipt["user_diag"]) == scene.N, "diagnostic lengths")
    require(set(receipt["certificates"]) == {"dijkstra_tree", "bfs_tree", "flow"}, "certificate keys")
    tree = receipt["certificates"]["dijkstra_tree"]
    require(type(tree) is dict, "Dijkstra certificate type")
    if set(tree) == {"omega_g_version", "dist", "parent"}:
        require(len(tree["dist"]) == len(navigation.points) and len(tree["parent"]) == len(navigation.points), "tree lengths")
        require(tree["dist"] == [None if math.isinf(float(d)) else float(d) for d in navigation.distances], "frozen distances")
        require(all(d is None or (type(d) in (int,float) and math.isfinite(d)) for d in tree["dist"]), "tree distance types")
        require(tree["parent"] == [int(p) for p in navigation.predecessors], "frozen predecessors")
        require(all(type(p) is int for p in tree["parent"]), "tree parent types")
    else:
        require(set(tree) == {"schema", "cache_key", "omega_g_version", "n_nodes", "files"}, "shared tree fields")
        require(tree["schema"] == "uav-shared-navigation/20261115-v1" and tree["n_nodes"] == len(navigation.points), "shared tree metadata")
        require(shared_directory is not None and expected_identity is not None, "shared data location and identity")
        require(tree["cache_key"] == expected_identity["preprocessing_id"], "shared preprocessing identity")
        required_files = {"dist", "parent", "points", "node_ids", "graph_data", "graph_indices", "graph_indptr", "axis_0", "axis_1", "axis_2"}
        require(set(tree["files"]) == required_files, "shared tree files")
        for name, description in tree["files"].items():
            require(set(description) == {"path", "sha256", "dtype", "shape"}, "shared file fields")
            require(description["path"] == name+".npy", "shared relative filename")
            file = Path(shared_directory)/description["path"]
            require(file.is_file() and _shared_file_digest(file, _shared_scan) == description["sha256"], "shared data hash")
    if expected_identity is not None:
        require(tree["omega_g_version"] == expected_identity["navigation_id"], "navigation identity")
    feedback = receipt["violation_feedback"]
    require(type(feedback) is dict and set(feedback) == {"schema_id", "values"}, "feedback keys")
    f = feedback["values"]
    require(type(f) is list, "feedback list")
    C = scene.m*(scene.m-1)//2
    require(feedback["schema_id"] == FEEDBACK_SCHEMA and len(f) == 3*scene.m+C+1, "feedback schema/length")
    require(all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in f), "feedback range")
    require(all(x == 0 or x >= 1 for x in f[:scene.m]), "hover feedback")
    require(all(x in (0, 1) for x in f[scene.m+C:2*scene.m+C]), "path feedback")
    require(0 <= f[-1] <= 1 and (f[-1] == 0) == (values["K"] > 0), "zero-service feedback")
    require((all(x == 0 for x in f)) == (receipt["status"] == "feasible_G"), "feedback/state equivalence")
    for i in range(scene.m):
        if not u[i]:
            require(receipt["uav_diag"][i] is None and f[i] == f[scene.m+C+i] == f[2*scene.m+C+i] == 0, "inactive slot")
        else:
            actual_hover = hover_legal(scene, positions[i])
            require((f[i] == 0) == actual_hover, "hover feedback agrees with physical predicate")
    off = scene.m
    for i in range(scene.m):
        for j in range(i+1, scene.m):
            if not u[i] or not u[j]:
                require(f[off] == 0, "inactive pair")
            else:
                actual_sep = max(0.0, (scene.d_safe-scene.tau_dist)-distance(positions[i],positions[j]))/scene.d_safe
                require(f[off] == actual_sep, "separation feedback agrees with physical distance")
            off += 1
    bfs = receipt["certificates"]["bfs_tree"]
    flow = receipt["certificates"]["flow"]
    require(set(bfs) == {"depth", "parent", "children", "disconnected", "over_hop"}, "BFS keys")
    require(set(flow) == {"K", "enabled_order", "valid_slots", "y", "served_users", "loads"}, "flow keys")
    for name in ("depth", "parent", "children"):
        require(set(bfs[name]) == {str(i) for i in order}, "BFS slot mapping")
    actual_comm = communication(scene, positions, order)
    require(bfs["depth"] == {str(i):actual_comm.depth[i] for i in order}, "complete BFS depths")
    require(bfs["parent"] == {str(i):actual_comm.parent[i] for i in order}, "canonical BFS parents")
    require(flow["K"] == values["K"] and flow["enabled_order"] == list(order), "flow columns/K")
    require(type(flow["K"]) is int and all(type(i) is int for i in flow["enabled_order"]), "flow index types")
    valid = [i for i in order if bfs["depth"][str(i)] is not None and bfs["depth"][str(i)] <= scene.H]
    require(flow["valid_slots"] == valid, "valid slots")
    require(all(type(i) is int for i in flow["valid_slots"]), "valid slot types")
    if values["K"] == 0 and not valid:
        require(f[-1] == 1, "empty valid-set zero-service value")
    associated = {}
    loads = {i: 0 for i in order}
    served = {i: [] for i in order}
    J = 0
    require(flow["y"] == sorted(flow["y"]), "association ordering")
    for user, slot in flow["y"]:
        require(type(user) is int and type(slot) is int and 0 <= user < scene.N and slot in valid, "association domain")
        require(user not in associated, "duplicate served user")
        associated[user] = slot
        loads[slot] += 1
        served[slot].append(user)
        J += 1+bfs["depth"][str(slot)]
    require(len(associated) == values["K"] and all(x <= scene.Q for x in loads.values()), "association cardinality/capacity")
    require(values["h_bar"] == (J/values["K"] if values["K"] else None), "hop objective")
    require(set(flow["loads"]) <= {str(i) for i in order} and set(flow["served_users"]) <= {str(i) for i in order}, "flow map domain")
    require(all(type(v) is int and v >= 0 for v in flow["loads"].values()), "load integer types")
    require(all(type(j) is int for users in flow["served_users"].values() for j in users), "served user types")
    for i in order:
        require(flow["loads"].get(str(i), 0) == loads[i] and flow["served_users"].get(str(i), []) == served[i], "load/service consistency")
        d = receipt["uav_diag"][i]
        require(set(d) == {"E_vis", "path_cert", "depth", "parent", "reachable"}, "UAV fields")
        require(type(d["reachable"]) is bool, "reachable boolean")
        depth = bfs["depth"][str(i)]
        parent = bfs["parent"][str(i)]
        require(parent is None or type(parent) is int, "parent integer type")
        require(all(type(child) is int for child in bfs["children"][str(i)]), "child integer type")
        require((f[2*scene.m+C+i] == 0) == (depth is not None and depth <= scene.H), "net feedback agrees with BFS")
        require(d["depth"] == depth and d["parent"] == parent and d["reachable"] == (depth is not None), "BFS/UAV consistency")
        require((depth is None or (type(depth) is int and depth >= 1)), "depth value")
        if depth is None:
            require(parent is None and not bfs["children"][str(i)], "unreachable parent/children")
        else:
            require(parent is None if depth == 1 else parent in order and bfs["depth"][str(parent)] == depth-1, "parent depth")
            parent_point = scene.root if parent is None else positions[parent]
            require(distance(parent_point, positions[i]) <= scene.Rc+scene.tau_dist, "parent edge")
        expected_children = sorted(j for j in order if bfs["parent"][str(j)] == i)
        require(bfs["children"][str(i)] == expected_children, "children")
        pc = d["path_cert"]
        require((d["E_vis"] is None) == (pc is None), "path definition")
        require((f[scene.m+C+i] == 0) == (pc is not None), "path feedback agrees with certificate")
        require(hover_legal(scene,positions[i]) or pc is None, "invalid hover cannot have path certificate")
        if pc is not None:
            require(set(pc) == {"polyline", "prefix", "final_segment", "total", "conn_node", "direct_root"}, "path certificate keys")
            require(type(pc["direct_root"]) is bool and type(pc["conn_node"]) is int, "path flag/index types")
            require(all(type(v) in (int,float) and math.isfinite(v) for v in pc["prefix"]), "prefix numeric types")
            require(pc["polyline"][0] == 0 and pc["prefix"][0] == 0 and len(pc["polyline"]) == len(pc["prefix"]), "path prefix")
            require(pc["final_segment"] == [pc["conn_node"], list(positions[i])], "path endpoint")
            require(all(type(x) in (int,float) for x in pc["final_segment"][1])
                    and [float(x).hex() for x in pc["final_segment"][1]] == [x.hex() for x in positions[i]],
                    "exact binary64 path endpoint")
            require(pc["polyline"][-1] == pc["conn_node"] and pc["direct_root"] == (pc["conn_node"] == 0), "path connection")
            require(pc["total"] == d["E_vis"] and math.isfinite(d["E_vis"]), "path total")
            nodes = pc["polyline"]
            require(type(nodes) is list and all(type(n) is int and 0 <= n < len(navigation.points) for n in nodes), "path node domain")
            require(len(set(nodes)) == len(nodes), "simple path prefix")
            require(pc["prefix"] == [float(navigation.distances[n]) for n in nodes], "path frozen labels")
            require(all(int(navigation.predecessors[nodes[j]]) == nodes[j-1] for j in range(1,len(nodes))), "path frozen parent chain")
            connector = navigation.node_point(pc["conn_node"])
            require(segment_legal(scene,connector,positions[i]) and hover_legal(scene,positions[i]), "path final segment geometry")
            require(pc["total"] == pc["prefix"][-1]+segment_cost(scene,connector,positions[i]), "path cost decomposition")
            if pc["conn_node"] != 0:
                center = []
                for axis, x in zip(navigation.axes, positions[i]):
                    # 04 chooses the lower actual-axis index for equal distance.
                    center.append(min(range(len(axis)), key=lambda n: (abs(float(axis[n])-x),n)))
                indices = [idx for idx in itertools.product(*(range(max(0,c-1),min(len(a),c+2)) for c,a in zip(center,navigation.axes)))
                           if int(navigation.node_ids[idx]) == pc["conn_node"]]
                require(bool(indices), "connection lies in actual 27-index neighborhood")
    require(bfs["disconnected"] == sorted(i for i in order if bfs["depth"][str(i)] is None), "disconnected list")
    require(bfs["over_hop"] == sorted(i for i in order if bfs["depth"][str(i)] is not None and bfs["depth"][str(i)] > scene.H), "over-hop list")
    expected_violations = [("hover_out_of_S",i) for i in order if not hover_legal(scene,positions[i])]
    expected_violations += [("separation_violation",i) for n,i in enumerate(order) for j in order[n+1:]
                            if distance(positions[i],positions[j]) < scene.d_safe-scene.tau_dist]
    expected_violations += [("path_unreachable",i) for i in order
                            if hover_legal(scene,positions[i]) and receipt["uav_diag"][i]["path_cert"] is None]
    expected_violations += [("disconnected",i) for i in order if bfs["depth"][str(i)] is None]
    expected_violations += [("hop_limit_exceeded",i) for i in order
                            if bfs["depth"][str(i)] is not None and bfs["depth"][str(i)] > scene.H]
    require([(v["class"],v["subject_id"]) for v in receipt["zeta"]] == expected_violations, "violation signature coverage/order")
    for j, diag in enumerate(receipt["user_diag"]):
        require(set(diag) == {"served", "uav", "SNR_list"} and type(diag["served"]) is bool, "user fields")
        require(diag["uav"] is None or type(diag["uav"]) is int, "user UAV slot type")
        require(len(diag["SNR_list"]) == k and all(type(x) in (int, float) and math.isfinite(x) for x in diag["SNR_list"]), "SNR columns")
        require(diag["served"] == (j in associated) and diag["uav"] == associated.get(j), "user/flow consistency")
        if j in associated:
            require(diag["SNR_list"][order.index(associated[j])] >= scene.gamma_min-scene.tau_snr, "association eligibility")
    all_paths = all(receipt["uav_diag"][i]["path_cert"] is not None for i in order)
    require((values["E"] is not None) == all_paths, "energy definition")
    if all_paths:
        require(values["E"] == kahan(scene.start_cost+receipt["uav_diag"][i]["E_vis"] for i in order), "energy sum")
    if receipt["status"] == "feasible_G":
        require(values["K"] >= 1 and all(mask.values()) and not receipt["zeta"], "formal eligibility")
        require(all(hover_legal(scene, positions[i]) for i in order), "formal hover eligibility")
        require(all(distance(positions[i],positions[j]) >= scene.d_safe-scene.tau_dist
                    for n,i in enumerate(order) for j in order[n+1:]), "formal separation eligibility")
    canonical_json(receipt)
