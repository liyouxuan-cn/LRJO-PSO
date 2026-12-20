"""Finite witness initialization, specification 02 sections 4 and 12.

The initializer never evaluates a deployment itself.  ``next_candidate`` seals
one request, the host stores the real L3 receipt, and ``accept`` verifies and
registers it.  All persistent state consists of ordinary JSON containers.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import heapq
import math

import numpy as np
from scipy.spatial import cKDTree

from .geometry import distance, hover_legal
from .model import canonical_json, position_order
from .network import (communication, snr, snr_eligibility, _build_network,
                      _dinic)


INITIALIZATION_VERSION = "init-feasible-witness/20261104-v4"


class InitializationError(RuntimeError):
    """An invariant failed; the caller must retain its original L3 receipt."""


def quotas(N_pop):
    if type(N_pop) is not int or N_pop < 3:
        raise ValueError("N_pop must be a frozen integer at least three")
    T, R = (N_pop + 3) // 4, (N_pop + 7) // 8
    return {"N_pop": N_pop, "R": R, "T": T,
            "ell": [min(4, N_pop - 4 * t) for t in range(T)],
            "extensions": [min(2, T - 2 * q) for q in range(R)],
            "formal_bound": N_pop + R + T, "menu_bound": 1 + R + T}


def _zero(x):
    return 0.0 if float(x) == 0.0 else float(x)


def _points_key(state):
    """Exact active multiset; negative zero is normalized only in this view."""
    return tuple(sorted(tuple(_zero(v) for v in p)
                        for enabled, p in zip(state["u"], state["positions"]) if enabled))


def _physical_id(state):
    return canonical_json([[v.hex() for v in p] for p in _points_key(state)])


def _float_hex(value):
    if isinstance(value, float):
        return _zero(value).hex()
    if isinstance(value, (tuple, list)):
        return [_float_hex(x) for x in value]
    if isinstance(value, dict):
        return {key: _float_hex(item) for key, item in value.items()}
    return value


def _rng(scene_hash, run_seed, purpose, content_key, attempt):
    identity = [scene_hash, run_seed, None, None, purpose, content_key, attempt]
    seed = int.from_bytes(hashlib.sha256(canonical_json(identity).encode("utf-8")).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(seed)), identity


def reference_height(scene):
    """Deterministic binary64 root for the frozen LoS environment, without a tolerance knob."""
    if (scene.los_a, scene.los_b, scene.eta_los, scene.eta_nlos) != (9.61, 0.16, 1.0, 20.0):
        raise ValueError("The frozen reference-height proof does not cover this LoS environment")
    c_snr = (10.0 * math.log10(1000.0 * scene.access_power / scene.Q)
             - (scene.noise_density + 10.0 * math.log10(scene.access_bandwidth / scene.Q)
                + scene.noise_figure))
    chi = 19.0 * math.log(10.0) / 20.0 * .16 * 180.0 / math.pi

    def probability(theta):
        return 1.0 / (1.0 + 9.61 * math.exp(-.16 * (180.0 * theta / math.pi - 9.61)))

    def bound(theta):
        return (scene.light_speed / (4.0 * math.pi * scene.frequency)
                * 10.0 ** ((c_snr - scene.gamma_min + scene.tau_snr - 20.0
                            + 19.0 * probability(theta)) / 20.0))

    def f(theta):
        p = probability(theta)
        return chi * p * (1.0 - p) * math.cos(theta) - math.sin(theta)

    lower, upper = 0.0, math.pi / 2.0
    count, theta = 0, None
    while True:
        middle = lower + (upper - lower) / 2.0
        if not lower < middle < upper:
            radii = [(bound(x) * math.cos(x), x) for x in (lower, upper)]
            theta = min(radii, key=lambda pair: (-pair[0], pair[1]))[1]
            break
        value = f(middle)
        count += 1
        if value == 0.0:
            theta = middle
            break
        if value > 0:
            lower = middle
        else:
            upper = middle
    positive_radius = scene.z_min < bound(math.pi / 2.0)
    height = (min(scene.z_max, max(scene.z_min, bound(theta) * math.sin(theta)))
              if positive_radius else scene.z_min)
    if not math.isfinite(height):
        raise ArithmeticError("non-finite reference height")
    return {"formula": "frozen-los-height-bisection/20261104-v1", "height": height,
            "theta": theta, "positive_radius_possible": positive_radius,
            "iterations": count, "C_snr": c_snr,
            "inputs": {name: getattr(scene, name) for name in (
                "z_min", "z_max", "access_power", "access_bandwidth", "Q", "frequency",
                "light_speed", "noise_density", "noise_figure", "gamma_min", "tau_snr",
                "los_a", "los_b", "eta_los", "eta_nlos")},
            "numeric_backend": "Python binary64 math; NumPy " + np.__version__}


def user_cells(scene):
    groups = {}
    for uid, user in enumerate(scene.users):
        cell = (math.floor((user[0] - scene.bounds[0]) / 1000.0),
                math.floor((user[1] - scene.bounds[2]) / 1000.0))
        groups.setdefault(cell, []).append(uid)
    result = []
    for cell, users in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        # The specified stable, user-ID ordered compensated sum.
        means = []
        for axis in (0, 1):
            total = correction = 0.0
            for uid in users:
                y = scene.users[uid][axis] - correction
                temporary = total + y
                correction = (temporary - total) - y
                total = temporary
            means.append(total / len(users))
        result.append({"cell": list(cell), "users": users, "mean": means})
    return result


def auxiliary_maximum(scene, state, *, eligibility=snr_eligibility):
    """Only BFS and maximum cardinality flow; no auxiliary min-cost solve."""
    order = position_order(scene, state["u"], state["positions"])
    comm = communication(scene, state["positions"], order)
    valid = comm.valid_slots
    eligible = eligibility(scene, state["positions"], valid, scene.gamma_min - scene.tau_snr)
    # A user without an eligible slot has no source-to-sink path. Remove
    # those isolated rows only from this cardinality-only auxiliary network.
    # The real L3 graph and all returned slot IDs remain intact.
    active_users = tuple(row for row in eligible if any(row))
    graph, _ = _build_network(active_users, tuple(comm.depth[i] for i in valid), scene.Q)
    K = _dinic(graph, len(active_users))
    return {"K": K, "depth": {str(k): v for k, v in comm.depth.items()},
            "valid_slots": list(valid), "disconnected": list(comm.disconnected),
            "over_hop": list(comm.over_hop)}


class Initializer:
    def __init__(self, scene, navigation, N_pop, run_seed, scene_hash=None, *,
                 state=None, persist=None, check_budget=None, eligibility=None):
        self.scene, self.navigation = scene, navigation
        self.eligibility = snr_eligibility if eligibility is None else eligibility
        self.persist, self.check_budget = persist, check_budget
        self._nearest_tree = None
        self._nearest_nodes = np.empty(0, dtype=np.int64)
        # Development-only fast path; the registered initialization leaves both
        # unset and therefore keeps the specification's full menu and order.
        self.cell_order = None
        self.early_stop = False
        q = quotas(N_pop)
        if type(run_seed) is not int:
            raise ValueError("run_seed must be an integer")
        identity = {"version": INITIALIZATION_VERSION, "quotas": q,
                    "run_seed": run_seed, "scene_hash": scene_hash or scene.config_hash}
        if state is not None:
            if state.get("identity") != identity:
                raise ValueError("initializer identity mismatch")
            self.state = deepcopy(state)
        else:
            self.state = {"identity": identity, "height": reference_height(scene),
                "cells": user_cells(scene), "board": None, "nearest_cache": {},
                "pool": [], "roots": [], "siblings": [], "terminals": [],
                "role": "root", "q": 0, "b": 0, "obtained": 0, "menu": None,
                "pending_candidate": None, "generation_complete": False,
                "pool_sealed": False, "selection_complete": False,
                "population_committed": False, "selection": None, "population": [],
                "stop_reason": None, "accepted_calls": [], "started_calls": [],
                "C_init": 0, "fees_by_role": {"root": 0, "extension": 0, "terminal": 0},
                "counters": {"menus": 0, "preferred_candidates": 0, "backup_candidates": 0,
                    "maxflow_calls": 0, "path_queries": 0, "nearest_queries": 0,
                    "nearest_cache_hits": 0, "backup_tuples": 0, "pair_checks": 0,
                    "geometry_checks": 0, "draws": 0, "duplicate_exclusions": 0,
                    "reuses": 0, "selection_pairs": 0}, "events": []}
            self._save("created")

    def _check(self):
        if self.check_budget is not None:
            result = self.check_budget()
            if result is False:
                raise RuntimeError("initialization resource admission refused")

    def _save(self, event):
        if self.persist is not None:
            self.persist(self.state, event)

    def _error(self, detail):
        self.state["stop_reason"] = "INVARIANT_MISMATCH"
        self.state["error"] = detail
        self._save("invariant_mismatch")
        raise InitializationError(detail)

    def _nearest(self, target, count=8):
        key = canonical_json([[_zero(x).hex() for x in target], count])
        cache = self.state["nearest_cache"]
        if key in cache:
            self.state["counters"]["nearest_cache_hits"] += 1
            return [self.navigation.node_point(i) for i in cache[key]], cache[key]
        if self._nearest_tree is None:
            reachable = np.flatnonzero(np.isfinite(
                np.asarray(self.navigation.distances, dtype=np.float64)[1:])) + 1
            self._nearest_nodes = reachable
            self._nearest_tree = (cKDTree(np.asarray(self.navigation.points[reachable],
                                                      dtype=np.float64))
                                  if len(reachable) else False)
        count = min(int(count), len(self._nearest_nodes))
        if count <= 0 or self._nearest_tree is False:
            nodes = []
        else:
            tree = self._nearest_tree
            distances, indices = tree.query(target, k=count)
            distances = np.atleast_1d(distances)
            indices = np.atleast_1d(indices)
            radius = float(distances.max())
            # Include every node tied at the kth distance, then re-evaluate the
            # exact predicate and sort by (distance, permanent node id).
            ball = tree.query_ball_point(
                target, r=radius + max(1e-12 * max(1.0, abs(radius)), 1e-12))
            candidates = sorted(
                (distance(target, self.navigation.points[int(self._nearest_nodes[i])]),
                 int(self._nearest_nodes[i])) for i in ball)
            nodes = [node for _, node in candidates[:count]]
        cache[key] = nodes
        self.state["counters"]["nearest_queries"] += 1
        self._save("nearest_complete")
        return [self.navigation.node_point(i) for i in nodes], nodes

    def _make_board(self):
        if self.state["board"] is not None:
            return
        work = self.state.setdefault("board_work", {"cursor": 0, "nodes": [], "root_done": False})
        seen = set(work["nodes"])

        def append_new(nodes):
            for node in nodes:
                if node not in seen:
                    seen.add(node)
                    work["nodes"].append(node)

        while work["cursor"] < 2 * self.scene.N:
            self._check()
            uid, level = divmod(work["cursor"], 2)
            z = self.scene.z_min if level == 0 else self.scene.z_min + (self.scene.z_max - self.scene.z_min) / 2.0
            _, nodes = self._nearest((*self.scene.users[uid][:2], z), 1)
            append_new(nodes)
            work["cursor"] += 1
            self._save("board_user_complete")
        if not work["root_done"]:
            _, nodes = self._nearest(self.scene.root, 8)
            append_new(nodes)
            work["root_done"] = True
            self._save("board_root_complete")
        if work["nodes"]:
            points = [self.navigation.node_point(node) for node in work["nodes"]]
        else:
            points = [tuple(lo + (hi - lo) / 2.0 for lo, hi in zip(self.scene.hover_lower, self.scene.hover_upper))]
        self.state["board"] = [list(points[i % len(points)]) for i in range(self.scene.m)]
        self._save("board_complete")

    def _parent(self):
        role = self.state["role"]
        if role == "root":
            return {"u": [0] * self.scene.m, "positions": deepcopy(self.state["board"]),
                    "velocity": [[0.0] * 3 for _ in range(self.scene.m)], "call_id": None,
                    "K": 0, "depth": {"-1": 0}, "unserved": list(range(self.scene.N))}
        indices = self.state["roots"] if role == "extension" else self.state["siblings"]
        index = (indices[self.state["q"] % len(indices)] if role == "extension"
                 else indices[self.state["b"]])
        record = self.state["pool"][index]
        served = {user for user, _ in record["receipt"]["certificates"]["flow"]["y"]}
        parent = deepcopy(record)
        parent["K"] = record["receipt"]["values"]["K"]
        parent["depth"] = {"-1": 0, **record["receipt"]["certificates"]["bfs_tree"]["depth"]}
        parent["unserved"] = [uid for uid in range(self.scene.N) if uid not in served]
        return parent

    def _new_menu(self):
        self._make_board()
        parent = self._parent()
        heights = {_zero(self.state["height"]["height"])}
        heights.update(_zero(x) for x in self.navigation.axes[2])
        heights = sorted(heights, key=lambda z: (abs(z - self.state["height"]["height"]), z))
        self.state["menu"] = {"parent": parent, "stage": "preferred", "phase_changed": False,
            "preferred_cursor": 0, "preferred_done": False, "preferred_items": [],
            "backup_cursor": 0, "backup_done": False, "backup_items": [],
            "consumed": [], "exclusions": [], "draw_cursor": {"preferred": 0, "witness_backup": 0},
            "draws": [], "heights": heights, "backup_work": None, "preferred_work": None}
        self.state["counters"]["menus"] += 1
        if self.state["counters"]["menus"] > self.state["identity"]["quotas"]["menu_bound"]:
            self._error("parent-menu bound exceeded")
        self._save("menu_created")

    def _active_points(self, parent):
        return [tuple(p) for u, p in zip(parent["u"], parent["positions"]) if u]

    def _anchors(self, parent):
        return [(-1, tuple(self.scene.root), 0)] + [
            (slot, tuple(parent["positions"][slot]), parent["depth"][str(slot)])
            for slot, enabled in enumerate(parent["u"]) if enabled]

    def _separated(self, point, others):
        for other in others:
            self.state["counters"]["pair_checks"] += 1
            if distance(point, other) < self.scene.d_safe:
                return False
        return True

    def _layout(self, parent, new_points):
        u, positions = list(parent["u"]), deepcopy(parent["positions"])
        free = [i for i, enabled in enumerate(u) if not enabled]
        if len(new_points) > len(free):
            self._error("constructed more than m points")
        for slot, point in zip(free, new_points):
            u[slot], positions[slot] = 1, list(point)
        return {"u": u, "positions": positions,
                "velocity": [[0.0] * 3 for _ in range(self.scene.m)]}

    def _aux_item(self, parent, points, witness, *, backup=False):
        layout = self._layout(parent, points)
        aux = auxiliary_maximum(self.scene, layout, eligibility=self.eligibility)
        self.state["counters"]["maxflow_calls"] += 1
        self.state["counters"]["backup_candidates" if backup else "preferred_candidates"] += 1
        if aux["K"] < parent["K"] or (backup and aux["K"] < parent["K"] + 1):
            self._error("auxiliary flow contradicts retained parent association")
        if aux["disconnected"] or aux["over_hop"]:
            self._error("constructed communication witness failed full BFS")
        if aux["K"] == parent["K"]:
            return None
        return {**layout, "K_aux": aux["K"], "delta": aux["K"] - parent["K"],
                "n_added": len(points), "auxiliary": aux, "witness": witness,
                "physical_id": _physical_id(layout)}

    def _preferred(self, parent, cell, b, work):
        scene, limit = self.scene, self.scene.Rc - 1.0
        existing = self._active_points(parent)
        if limit <= 0.0 or len(existing) + b > scene.m:
            return None
        work.setdefault("services", [])
        while len(work["services"]) < b:
            self._check()
            s = len(work["services"])
            target = (cell["mean"][0] + (s - (b - 1) / 2.0) * 1.05 * scene.d_safe,
                      cell["mean"][1], self.state["height"]["height"])
            near, _ = self._nearest(target)
            chosen = next((p for p in near if hover_legal(scene, p)
                           and self._separated(p, existing + work["services"])), None)
            if chosen is None:
                return None
            work["services"].append(list(chosen))
            self._save("preferred_service_complete")
        services = work["services"]
        if any(distance(services[0], p) > limit for p in services[1:]):
            return None
        if "classes" not in work:
            preferred, supplemental = [], []
            for aid, anchor, depth in self._anchors(parent):
                ell = distance(anchor, services[0])
                n_pref = max(1, math.ceil(ell / (.9 * scene.Rc)))
                qmax = min(scene.H - depth - int(b > 1), scene.m - len(existing) - b + 1)
                qmin = max(1, math.ceil(ell / limit))
                info = {"id": aid, "point": list(anchor), "depth": depth, "distance": ell,
                        "n_pref": n_pref, "q_min": qmin, "q_max": qmax}
                if qmax < 1:
                    continue
                if n_pref <= qmax:
                    preferred.append({**info, "n": n_pref})
                elif qmin <= qmax:
                    supplemental.append({**info, "n": qmax})
            key = lambda x: (x["n"] - 1 + b, x["distance"], x["depth"], x["id"])
            preferred.sort(key=key)
            supplemental.sort(key=key)
            work.update(classes=[preferred[:3], supplemental[:max(0, 3 - len(preferred[:3]))]],
                        class_index=0, anchor_index=0, successes=[], relay_work=None)
            self._save("preferred_anchors_complete")
        while work["class_index"] < 2:
            candidates = work["classes"][work["class_index"]]
            while work["anchor_index"] < len(candidates):
                self._check()
                anchor = candidates[work["anchor_index"]]
                n = anchor["n"]
                if work["relay_work"] is None:
                    work["relay_work"] = {"relays": [], "failed": False}
                    self._save("preferred_relay_started")
                relay = work["relay_work"]
                while len(relay["relays"]) < n - 1 and not relay["failed"]:
                    r = len(relay["relays"]) + 1
                    target = [anchor["point"][a] + (services[0][a] - anchor["point"][a]) * (r / n) for a in range(3)]
                    near, _ = self._nearest(target)
                    previous = relay["relays"][-1] if relay["relays"] else anchor["point"]
                    chosen = next((p for p in near if hover_legal(scene, p)
                        and self._separated(p, existing + services + relay["relays"])
                        and distance(previous, p) <= limit
                        and distance(p, services[0]) <= (n - r) * limit), None)
                    if chosen is None:
                        relay["failed"] = True
                    else:
                        relay["relays"].append(list(chosen))
                    self._save("preferred_relay_complete")
                previous = relay["relays"][-1] if relay["relays"] else anchor["point"]
                if not relay["failed"] and distance(previous, services[0]) <= limit:
                    chain = [anchor["point"], *relay["relays"], services[0]]
                    length = sum(distance(a, b_) for a, b_ in zip(chain, chain[1:]))
                    length += sum(distance(services[0], p) for p in services[1:])
                    work["successes"].append({"anchor": anchor, "points": deepcopy(relay["relays"]) + deepcopy(services),
                        "edge_length": length, "deepest": anchor["depth"] + n + int(b > 1)})
                work["anchor_index"] += 1
                work["relay_work"] = None
                self._save("preferred_anchor_complete")
            if work["successes"]:
                chosen = min(work["successes"], key=lambda x: (len(x["points"]), x["edge_length"],
                    x["deepest"], x["anchor"]["id"], tuple(tuple(p) for p in x["points"])))
                witness = {"stage": "preferred", "cell": cell["cell"], "b": b,
                           "anchor_id": chosen["anchor"]["id"], "details": deepcopy(work)}
                return self._aux_item(parent, chosen["points"], witness)
            work["class_index"] += 1
            work["anchor_index"] = 0
            self._save("preferred_class_complete")
        return None

    def _insert(self, menu, item, stage):
        if item is None:
            return
        candidates = menu["preferred_items"] + menu["backup_items"]
        for old in candidates:
            if old["physical_id"] == item["physical_id"]:
                if (old["delta"], old["n_added"]) != (item["delta"], item["n_added"]):
                    self._error("same parent physical candidate has inconsistent gain or additions")
                menu.setdefault("duplicate_sources", []).append(item["witness"])
                return
        menu[stage + "_items"].append(item)

    def _build_preferred(self, menu):
        cells = list(self.state["cells"][:64])
        if getattr(self, "cell_order", None) == "near_root":
            anchors = [tuple(self.scene.root)] + self._active_points(menu["parent"])
            def _key(cell):
                mean = (cell["mean"][0], cell["mean"][1], 0.0)
                nearest = min(distance(mean, anchor) for anchor in anchors)
                hops = math.ceil(nearest / (0.9 * self.scene.Rc))
                return (hops, -len(cell["users"]), tuple(cell["cell"]))
            cells.sort(key=_key)
        while menu["preferred_cursor"] < len(cells) * 3:
            self._check()
            cell_i, b_minus_one = divmod(menu["preferred_cursor"], 3)
            if menu["preferred_work"] is None:
                menu["preferred_work"] = {}
                self._save("preferred_candidate_started")
            item = self._preferred(menu["parent"], cells[cell_i], b_minus_one + 1, menu["preferred_work"])
            self._insert(menu, item, "preferred")
            menu["preferred_cursor"] += 1
            menu["preferred_work"] = None
            self._save("preferred_candidate_complete")
            if (getattr(self, "early_stop", False)
                    and len(menu["preferred_items"]) >= self._target()):
                break
        menu["preferred_items"].sort(key=_points_key)
        menu["preferred_done"] = True
        self._save("preferred_menu_complete")

    def _backup_tuples(self, parent, cell, heights, *, start=0):
        k = sum(parent["u"])
        anchors = sorted(self._anchors(parent), key=lambda x: (x[2], x[0]))
        unserved = set(parent["unserved"])
        users = [uid for uid in cell["users"] if uid in unserved]
        if not users:
            return
        for n in range(1, min(self.scene.H, self.scene.m - k) + 1):
            allowed = [(aid, anchor, depth) for aid, anchor, depth in anchors
                       if n <= self.scene.H - depth]
            for z in heights:
                for aid, anchor, depth in allowed:
                    # A block is one anchor/height and its users in the
                    # original order. Resume directly at the durable cursor.
                    if start >= len(users):
                        start -= len(users)
                        continue
                    for index in range(start, len(users)):
                        yield {"n": n, "z": z, "anchor_id": aid, "anchor": list(anchor),
                               "depth": depth, "user_id": users[index]}
                    start = 0

    def _backup_witness(self, parent, descriptor, work):
        scene = self.scene
        limit = scene.Rc - 1.0
        radius = limit - scene.tau_dist
        n, z = descriptor["n"], descriptor["z"]
        anchor = descriptor["anchor"]
        if radius <= 0.0:
            return None
        if "points" not in work:
            ball, vertical = n * radius, z - anchor[2]
            if abs(vertical) > ball:
                return None
            rho = math.sqrt(max(0.0, ball * ball - vertical * vertical))
            user = scene.users[descriptor["user_id"]]
            wx, wy = user[0] - anchor[0], user[1] - anchor[1]
            r = math.sqrt(wx * wx + wy * wy)
            if r == 0.0:
                endpoint = [user[0], user[1], z]
            else:
                alpha = min(1.0, rho / r)
                endpoint = [anchor[0] + alpha * wx, anchor[1] + alpha * wy, z]
            if snr(scene, endpoint, user) < scene.gamma_min - scene.tau_snr:
                return None
            points = [[anchor[a] + (endpoint[a] - anchor[a]) * (j / n) for a in range(3)]
                      for j in range(1, n + 1)]
            points[-1] = endpoint
            work.update(points=points, geometry_cursor=0, path_cursor=0, paths=[])
            self._save("backup_points_complete")
        points = work["points"]
        existing = self._active_points(parent)
        while work["geometry_cursor"] < n:
            self._check()
            j = work["geometry_cursor"]
            point = points[j]
            self.state["counters"]["geometry_checks"] += 1
            if (not all(math.isfinite(v) for v in point) or not hover_legal(scene, point)
                    or not self._separated(point, existing + points[:j])
                    or distance(anchor if j == 0 else points[j - 1], point) > limit):
                return None
            work["geometry_cursor"] += 1
            self._save("backup_geometry_complete")
        if any(not query["reachable"] for query in work["paths"]):
            return None
        while work["path_cursor"] < n:
            self._check()
            query = self.navigation.query(points[work["path_cursor"]])
            self.state["counters"]["path_queries"] += 1
            work["paths"].append(query)
            work["path_cursor"] += 1
            self._save("backup_path_complete")
            if not query["reachable"]:
                return None
        if any(not query["reachable"] for query in work["paths"]):
            return None
        return points

    def _build_backup(self, menu):
        cells, parent = self.state["cells"], menu["parent"]
        unserved = set(parent["unserved"])
        while menu["backup_cursor"] < len(cells):
            self._check()
            cell = cells[menu["backup_cursor"]]
            if not any(uid in unserved for uid in cell["users"]):
                menu["backup_cursor"] += 1
                self._save("backup_empty_cell")
                continue
            if menu["backup_work"] is None:
                menu["backup_work"] = {"tuple_cursor": 0, "work": None, "found": False}
                self._save("backup_cell_started")
            progress = menu["backup_work"]
            start = progress["tuple_cursor"]
            for index, descriptor in enumerate(
                    self._backup_tuples(parent, cell, menu["heights"], start=start), start):
                if progress["found"]:
                    break
                self._check()
                if progress["work"] is None:
                    progress["work"] = {"descriptor": descriptor}
                    self.state["counters"]["backup_tuples"] += 1
                    self._save("backup_tuple_started")
                points = self._backup_witness(parent, descriptor, progress["work"])
                if points is not None:
                    witness = {"stage": "witness_backup", "cell": cell["cell"],
                               **descriptor, "path_queries": deepcopy(progress["work"]["paths"])}
                    item = self._aux_item(parent, points, witness, backup=True)
                    self._insert(menu, item, "backup")
                    progress["found"] = True
                progress["tuple_cursor"] = index + 1
                progress["work"] = None
                self._save("backup_tuple_complete")
                if progress["found"]:
                    break
            menu["backup_cursor"] += 1
            menu["backup_work"] = None
            self._save("backup_cell_complete")
        menu["backup_items"].sort(key=_points_key)
        menu["backup_done"] = True
        self._save("backup_menu_complete")

    def _target(self):
        q = self.state["identity"]["quotas"]
        role = self.state["role"]
        if role == "root":
            return q["R"]
        if role == "extension":
            return q["extensions"][self.state["q"]]
        return q["ell"][2 * self.state["q"] + self.state["b"]]

    def _finish_task(self, reason):
        st = self.state
        st["events"].append({"event": "task_complete", "role": st["role"], "q": st["q"],
                             "b": st["b"], "obtained": st["obtained"], "reason": reason,
                             "menu": deepcopy(st["menu"])})
        if st["role"] == "root":
            if not st["roots"]:
                st["generation_complete"] = True
            else:
                st.update(role="extension", q=0, siblings=[])
        elif st["role"] == "extension":
            if st["siblings"]:
                st.update(role="terminal", b=0)
            else:
                st["q"] += 1
                if st["q"] == st["identity"]["quotas"]["R"]:
                    st["generation_complete"] = True
                else:
                    st.update(role="extension", siblings=[])
        else:
            st["b"] += 1
            if st["b"] == len(st["siblings"]):
                st["q"] += 1
                if st["q"] == st["identity"]["quotas"]["R"]:
                    st["generation_complete"] = True
                else:
                    st.update(role="extension", siblings=[])
        st.update(obtained=0, menu=None)
        self._save("generation_task_complete")

    def _excluded(self):
        st = self.state
        if st["role"] == "root":
            indices = st["roots"]
        elif st["role"] == "extension":
            indices = st["siblings"]
        else:
            return set(st["terminals"])
        return {_physical_id(st["pool"][i]) for i in indices}

    def _available(self, menu):
        items = menu["preferred_items"] if menu["stage"] == "preferred" else menu["backup_items"]
        excluded, result = self._excluded(), []
        consumed = set(menu["consumed"])
        exclusions = {tuple(marker) for marker in menu["exclusions"]}
        for item in items:
            key = item["physical_id"]
            if key in consumed:
                continue
            if key in excluded:
                marker = (menu["stage"], key)
                if marker not in exclusions:
                    exclusions.add(marker)
                    menu["exclusions"].append(list(marker))
                    self.state["counters"]["duplicate_exclusions"] += 1
                    self._save("menu_duplicate_excluded")
                continue
            result.append(item)
        return result

    def _draw(self, menu, items):
        st, quota = self.state, self.state["identity"]["quotas"]
        role = st["role"]
        tree_layer = {"root": 1, "extension": 2, "terminal": 3}[role]
        branch = None if role == "root" else (st["q"] if role == "extension" else 2 * st["q"] + st["b"])
        member = st["obtained"] if role == "terminal" else None
        directory = [[_float_hex(_points_key(item)), item["delta"], item["n_added"]] for item in items]
        content = [INITIALIZATION_VERSION, quota["N_pop"], quota["R"], quota["T"], quota["ell"],
                   branch, tree_layer, member, st["obtained"], directory]
        purpose = "init_menu" if menu["stage"] == "preferred" else "init_witness_menu"
        attempt = menu["draw_cursor"][menu["stage"]]
        generator, identity = _rng(st["identity"]["scene_hash"], st["identity"]["run_seed"], purpose, content, attempt)
        initial_state = deepcopy(generator.bit_generator.state)
        word = int(generator.bit_generator.random_raw())
        weights = [Fraction(item["delta"], item["n_added"]) for item in items]
        theta = Fraction(word, 2 ** 64) * sum(weights, Fraction())
        cumulative = Fraction()
        selected = None
        for index, weight in enumerate(weights):
            cumulative += weight
            if cumulative > theta:
                selected = index
                break
        if selected is None:
            self._error("positive exact rational CDF did not select an item")
        item = deepcopy(items[selected])
        draw = {"identity": identity, "initial_state": initial_state,
                "final_state": deepcopy(generator.bit_generator.state), "word": word,
                "selected_index": selected, "physical_id": item["physical_id"]}
        menu["draws"].append(draw)
        menu["draw_cursor"][menu["stage"]] += 1
        menu["consumed"].append(item["physical_id"])
        st["counters"]["draws"] += 1
        item["origin"] = {"initialization": {"role": role, "q": st["q"], "b": st["b"],
                            "member": st["obtained"], "parent_call_id": menu["parent"]["call_id"],
                            "stage": menu["stage"], "draw": deepcopy(draw)}}
        st["pending_candidate"] = item
        self._save("candidate_sealed")
        return item

    def next_candidate(self, remaining_fe):
        """Return a sealed new formal request, or None after complete/truncated generation."""
        st = self.state
        if st["stop_reason"] in ("INVARIANT_MISMATCH", "ERROR"):
            raise InitializationError(str(st["error"]))
        if st["pending_candidate"] is not None:
            prior = next((record for record in st["pool"]
                          if _physical_id(record) == st["pending_candidate"]["physical_id"]), None)
            if prior is None:
                return deepcopy(st["pending_candidate"])
            # A saved draw may have interrupted immediately before whole-record
            # reuse.  Finish that decision even at zero new-call budget.
            self.accept(prior, reused=True)
        while not st["generation_complete"]:
            # Committed quotas and known exhaustion close before testing new admission.
            if st["obtained"] == self._target():
                self._finish_task("quota")
                continue
            menu = st["menu"]
            if menu is not None and menu["backup_done"] and not self._available(menu):
                self._finish_task("exhausted")
                continue
            if remaining_fe <= 0:
                st["stop_reason"] = "FE_EXHAUSTED_INITIALIZATION"
                self._save("initialization_truncated")
                return None
            self._check()
            st["stop_reason"] = None
            if menu is None:
                self._new_menu()
                menu = st["menu"]
            if not menu["preferred_done"]:
                self._build_preferred(menu)
            items = self._available(menu)
            if not items and menu["stage"] == "preferred":
                menu["stage"], menu["phase_changed"] = "witness_backup", True
                self._save("backup_admitted")
                self._build_backup(menu)
                items = self._available(menu)
            elif menu["stage"] == "witness_backup" and not menu["backup_done"]:
                self._build_backup(menu)
                items = self._available(menu)
            if not items:
                self._finish_task("exhausted")
                continue
            item = self._draw(menu, items)
            prior = next((r for r in st["pool"] if _physical_id(r) == item["physical_id"]), None)
            if prior is None:
                return deepcopy(item)
            self.accept(prior, reused=True)
        if not st["pool_sealed"]:
            from .l1_math import phys_key
            st["sealed_pool"] = sorted(range(len(st["pool"])),
                                       key=lambda i: (phys_key(self.scene, st["pool"][i]),
                                                      st["pool"][i]["call_id"]))
            st["pool_sealed"] = True
            st["stop_reason"] = "NO_FEASIBLE_START" if not st["pool"] else None
            self._save("pool_sealed")
        return None

    def mark_started(self, call_id):
        st = self.state
        if call_id in st["started_calls"]:
            return
        if st["pending_candidate"] is None:
            self._error("formal initialization start has no sealed candidate")
        st["started_calls"].append(call_id)
        st["C_init"] += 1
        st["fees_by_role"][st["role"]] += 1
        if st["C_init"] > st["identity"]["quotas"]["formal_bound"]:
            self._error("initialization formal-start bound exceeded")
        self._save("formal_request_started")

    def accept(self, record, *, reused=False):
        """Accept only an already stored and validated original L3 record."""
        st = self.state
        pending = st["pending_candidate"]
        if pending is None:
            if record["call_id"] in st["accepted_calls"]:
                old = next(r for r in st["pool"] if r["call_id"] == record["call_id"])
                if canonical_json(old["receipt"]) != canonical_json(record["receipt"]):
                    self._error("conflicting repeat of initialization receipt")
                return
            self._error("received initialization receipt without sealed candidate")
        receipt = record["receipt"]
        if not reused:
            self.mark_started(record["call_id"])
        if _physical_id(record) != pending["physical_id"]:
            self._error("receipt record does not match sealed physical candidate")
        if receipt["status"] == "implementation_error":
            st["stop_reason"] = "ERROR"
            st["error"] = {"call_id": record["call_id"], "receipt": deepcopy(receipt)}
            self._save("initialization_error_receipt")
            raise InitializationError("L3 implementation error; original receipt retained")
        if receipt["status"] != "feasible_G" or receipt["values"]["K"] != pending["K_aux"]:
            self._error("L3 status/K contradicts initialization witness: " + canonical_json({
                "status": receipt["status"], "K_formal": receipt.get("values", {}).get("K"),
                "K_aux": pending["K_aux"], "call_id": record["call_id"]}))
        index = next((i for i, old in enumerate(st["pool"]) if _physical_id(old) == pending["physical_id"]), None)
        if index is None:
            saved = deepcopy(record)
            saved["origin"] = deepcopy(pending["origin"])
            saved["origin"]["construction_sources"] = [deepcopy(pending["origin"]["initialization"])]
            saved["origin"]["witness"] = deepcopy(pending["witness"])
            saved["velocity"] = deepcopy(pending["velocity"])
            index = len(st["pool"])
            st["pool"].append(saved)
            st["accepted_calls"].append(record["call_id"])
        else:
            old = st["pool"][index]
            if old["receipt"]["values"]["K"] != pending["K_aux"]:
                self._error("reused physical record has inconsistent K")
            old["origin"]["construction_sources"].append(deepcopy(pending["origin"]["initialization"]))
            st["counters"]["reuses"] += 1
        if st["role"] == "root":
            st["roots"].append(index)
        elif st["role"] == "extension":
            st["siblings"].append(index)
        else:
            st["terminals"].append(pending["physical_id"])
        st["obtained"] += 1
        st["pending_candidate"] = None
        self._save("candidate_registered")

    def select_population(self):
        """Select from the sealed pool, saving every completed g/d pair."""
        from .l1_math import geometry_g, nondominated, record_key
        st = self.state
        if not st["generation_complete"] or not st["pool_sealed"]:
            raise InitializationError("cannot select or clone an unfinished initialization prefix")
        if st["selection_complete"]:
            return deepcopy(st["population"])
        if not st["pool"]:
            st["selection_complete"] = True
            self._save("empty_population_complete")
            return []
        pool, P = st["pool"], st["identity"]["quotas"]["N_pop"]
        if st["selection"] is None:
            top = max(r["receipt"]["values"]["K"] for r in pool)
            front = nondominated(self.scene, [r for r in pool if r["receipt"]["values"]["K"] == top])
            if not front:
                self._error("highest-K initialization nondominated set is empty")
            anchor = min(front, key=lambda r: record_key(self.scene, r))
            index = next(i for i, r in enumerate(pool) if r["call_id"] == anchor["call_id"])
            st["selection"] = {"quality_anchor": index, "selected": [index],
                "min_scores": [None] * len(pool), "pair_cursor": 0, "steps": [],
                "rho": [], "step_recorded": False, "source_counts": {}, "copy_cursor": 0}
            self._save("selection_anchor_complete")
        choice = st["selection"]
        desired = min(P, len(pool))
        # The input pool is sealed. Each validated tie-break key is the same
        # for every greedy step in this invocation.
        rank_keys = {}

        def tie_key(index):
            if index not in rank_keys:
                rank_keys[index] = record_key(self.scene, pool[index])
            return rank_keys[index]

        while True:
            selected, current = choice["selected"], choice["selected"][-1]
            while choice["pair_cursor"] < len(st["sealed_pool"]):
                self._check()
                other = st["sealed_pool"][choice["pair_cursor"]]
                if other in selected:
                    choice["min_scores"][other] = 0.0
                else:
                    score = geometry_g(self.scene, pool[other], pool[current])
                    if score is None or not math.isfinite(score):
                        self._error("non-finite/undefined initialization geometry difference")
                    old = choice["min_scores"][other]
                    choice["min_scores"][other] = score if old is None else min(old, score)
                    st["counters"]["selection_pairs"] += 1
                choice["pair_cursor"] += 1
                self._save("selection_pair_complete")
            if not choice["step_recorded"]:
                choice["rho"].append(max(choice["min_scores"]))
                choice["steps"].append({"selected": current, "rho": choice["rho"][-1]})
                choice["step_recorded"] = True
                self._save("selection_step_complete")
            if len(selected) == desired:
                break
            candidates = [i for i in st["sealed_pool"] if i not in selected]
            following = min(candidates, key=lambda i: (-choice["min_scores"][i],
                -pool[i]["receipt"]["values"]["K"], tie_key(i)))
            choice["steps"][-1]["next_selection_score"] = choice["min_scores"][following]
            selected.append(following)
            choice["pair_cursor"], choice["step_recorded"] = 0, False
            self._save("selection_chosen")
        while choice["copy_cursor"] < P:
            self._check()
            pid = choice["copy_cursor"]
            source = choice["selected"][pid if pid < desired else (pid - desired) % desired]
            record = deepcopy(pool[source])
            record["pid"] = pid
            record["origin"]["holder"] = {"pid": pid, "seed_call_id": record["call_id"],
                                             "copy": pid >= desired}
            st["population"].append(record)
            key = str(record["call_id"])
            choice["source_counts"][key] = choice["source_counts"].get(key, 0) + 1
            choice["copy_cursor"] += 1
            self._save("population_holder_complete")
        st["selection_complete"] = True
        self._save("selection_complete")
        return deepcopy(st["population"])
