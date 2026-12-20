"""Shared legal warm start. Every arm generates, submits and pays for its own bank."""
from __future__ import annotations

from copy import deepcopy
import random

from uav_research.l1_math import dominates, geometry_g, is_formal, phys_key, record_key
from uav_research.model import digest
from uav_research.network import euclidean, snr_eligibility


VERSION = "uav-common-legal-bank/v1"
POOL_SIZE = 60
LAYOUT_TRIES = 64
SLOT_TRIES = 64


class CommonPoolError(RuntimeError):
    """A block cannot establish its preregistered 60-FE common start."""


def _rank(scene, bank, check):
    """Highest-K nondominated anchor, then greedy max-min geometry for all prefixes."""
    keys = [record_key(scene, record) for record in bank]
    ks = [record["receipt"]["values"]["K"] for record in bank]
    top = max(ks)
    layer = [i for i, k in enumerate(ks) if k == top]
    front = [i for i in layer if not any(dominates(bank[j], bank[i]) for j in layer)]
    first = min(front, key=keys.__getitem__)
    chosen = [first]
    remaining = set(range(len(bank))) - {first}
    nearest = [float("inf")] * len(bank)
    while remaining:
        check()
        for i in remaining:
            nearest[i] = min(nearest[i], geometry_g(scene, bank[chosen[-1]], bank[i]))
        take = min(remaining, key=lambda i: (-nearest[i], -ks[i], keys[i]))
        chosen.append(take)
        remaining.remove(take)
    return chosen


class CommonPoolInitializer:
    """Drop-in initialization state machine for L1 and the external objective wrapper.

    Geometry draws use a hash-derived, per-seat stream independent of search RNG,
    population size, run ID and method. A slot has at most 64 point proposals.
    A stalled slot, an unserved layout or a duplicate restarts the whole layout,
    at most 64 layout attempts per seat. No receipt steers the next draw.
    """

    def __init__(self, scene, navigation, N_pop, run_seed, scene_hash=None, *,
                 state=None, persist=None, check_budget=None, eligibility=None):
        if type(N_pop) is not int or not 1 <= N_pop <= POOL_SIZE or type(run_seed) is not int:
            raise ValueError("Invalid common-start population size or seed")
        if scene_hash is not None and scene_hash != scene.config_hash:
            raise CommonPoolError("Common-start scene identity mismatch")
        self.scene, self.navigation = scene, navigation
        self.persist = persist
        self.check_budget = check_budget
        self.eligibility = snr_eligibility if eligibility is None else eligibility
        identity = {"version": VERSION, "scene_hash": scene.config_hash, "seed": run_seed,
                    "population": N_pop, "size": POOL_SIZE, "slot_tries": SLOT_TRIES,
                    "layout_tries": LAYOUT_TRIES}
        if state is not None:
            if state.get("identity") != identity:
                raise CommonPoolError("Common-start configuration differs from checkpoint")
            self.state = deepcopy(state)
        else:
            self.state = {"identity": identity, "pending_candidate": None, "pool": [],
                          "started_calls": [], "accepted_calls": [], "C_init": 0,
                          "role": "common", "fees_by_role": {"common": 0},
                          "generation_complete": False, "pool_sealed": False,
                          "population_committed": False, "selection_complete": False,
                          "order": [], "population": [], "stop_reason": None, "run_id": None,
                          "counters": {"layout_attempts": 0, "point_proposals": 0,
                                       "navigation_queries": 0, "eligibility_matrices": 0,
                                       "duplicate_layouts": 0, "unserved_layouts": 0}}
            self._save("common_created")

    def _save(self, event):
        if self.persist is not None:
            self.persist(self.state, event)

    def _check(self):
        if self.check_budget is not None and self.check_budget() is False:
            raise CommonPoolError("Common-start resource check refused")

    def _fail(self, message):
        self.state["stop_reason"] = message
        self._save("common_failed")
        raise CommonPoolError(message)

    def _draw_layout(self, rng):
        scene, counts = self.scene, self.state["counters"]
        positions = []
        # Conservative depths along construction edges suffice; a shorter BFS path is fine.
        anchors = [(scene.root, 0)]
        for _ in range(scene.m):
            for _ in range(SLOT_TRIES):
                self._check()
                counts["point_proposals"] += 1
                parent, depth = rng.choice(anchors)
                low = [max(lower, x - scene.Rc) for lower, x in zip(scene.hover_lower, parent)]
                high = [min(upper, x + scene.Rc) for upper, x in zip(scene.hover_upper, parent)]
                if any(lo > hi for lo, hi in zip(low, high)):
                    continue
                point = tuple(rng.uniform(lo, hi) for lo, hi in zip(low, high))
                if (euclidean(point, parent) > scene.Rc
                        or any(euclidean(point, old) < scene.d_safe for old in positions)):
                    continue
                counts["navigation_queries"] += 1
                path = self.navigation.query(point)
                if not (path["hover_ok"] and path["reachable"]):
                    continue
                positions.append(point)
                if depth + 1 < scene.H:
                    anchors.append((point, depth + 1))
                break
            else:
                return None
        counts["eligibility_matrices"] += 1
        matrix = self.eligibility(scene, positions, tuple(range(scene.m)), scene.gamma_min - scene.tau_snr)
        if len(matrix) != scene.N or any(len(row) != scene.m for row in matrix):
            self._fail("Common-start eligibility dimensions differ from scene")
        # One eligible user-slot edge suffices for K >= 1 since all slots are rooted and Q >= 1.
        if not any(any(row) for row in matrix):
            counts["unserved_layouts"] += 1
            return None
        return [list(p) for p in positions]

    def next_candidate(self, remaining_fe):
        st = self.state
        if st["stop_reason"]:
            raise CommonPoolError(st["stop_reason"])
        if st["pending_candidate"] is not None:
            return deepcopy(st["pending_candidate"])
        seat = len(st["pool"])
        if seat == POOL_SIZE:
            if not st["pool_sealed"]:
                st["order"] = _rank(self.scene, st["pool"], self._check)
                st["generation_complete"] = st["pool_sealed"] = True
                self._save("common_sealed")
            return None
        if remaining_fe < POOL_SIZE - seat:
            self._fail("Incomplete admission for the common 60-FE bank")
        identity = st["identity"]
        stream = [VERSION, identity["scene_hash"], identity["seed"], seat]
        rng = random.Random(int(digest(stream), 16))
        seen = {phys_key(self.scene, x) for x in st["pool"]}
        for _ in range(LAYOUT_TRIES):
            st["counters"]["layout_attempts"] += 1
            points = self._draw_layout(rng)
            if points is None:
                continue
            entry = {"u": [1] * self.scene.m, "positions": points,
                     "velocity": [[0.0] * 3 for _ in points],
                     "origin": {"initialization": {"role": "common", "seat": seat}}}
            if phys_key(self.scene, entry) in seen:
                st["counters"]["duplicate_layouts"] += 1
                continue
            st["pending_candidate"] = entry
            self._save("common_candidate_sealed")
            return deepcopy(entry)
        self._fail(f"Common seat {seat} exhausted its finite construction budget")

    def mark_started(self, call_id):
        st = self.state
        if type(call_id) is not int:
            self._fail("Invalid common-start call ID")
        if call_id in st["started_calls"]:
            return
        if st["pending_candidate"] is None or call_id != len(st["pool"]) or call_id != st["C_init"]:
            self._fail("Common-start fee has no matching sealed original")
        st["started_calls"].append(call_id)
        st["C_init"] += 1
        st["fees_by_role"]["common"] += 1
        self._save("common_started")

    def accept(self, record):
        st = self.state
        cid, receipt = record["call_id"], record["receipt"]
        if st["stop_reason"]:
            raise CommonPoolError(st["stop_reason"])
        if type(cid) is not int or not record.get("run_id"):
            self._fail("Invalid common-start original identity")
        if st["run_id"] not in (None, record["run_id"]):
            self._fail("Foreign run in common initial bank")
        if cid in st["accepted_calls"]:
            if any(st["pool"][cid][k] != record[k] for k in ("u", "positions", "receipt")):
                self._fail("Conflicting repeat of common original")
            return
        pending = st["pending_candidate"]
        if pending is None or cid != len(st["pool"]):
            self._fail("Common-start original lacks its sealed candidate")
        # Only a caller returning an original started-and-committed ledger receipt may enter here.
        self.mark_started(cid)
        if (any(record[k] != pending[k] for k in ("u", "positions"))
                or receipt["envelope"] != self.scene.meta(cid) or not is_formal(record)):
            self._fail(f"Common-start legal witness failed for original call {cid}")
        saved = deepcopy(record)
        saved["origin"] = {**record.get("origin", {}), **deepcopy(pending["origin"])}
        saved["velocity"] = deepcopy(pending["velocity"])
        st["run_id"] = record["run_id"]
        st["pool"].append(saved)
        st["accepted_calls"].append(cid)
        st["pending_candidate"] = None
        self._save("common_original_accepted")

    def ordered_records(self):
        if not self.state["pool_sealed"]:
            raise CommonPoolError("Unsealed common bank")
        return [deepcopy(self.state["pool"][i]) for i in self.state["order"]]

    def select_population(self):
        st = self.state
        if not st["selection_complete"]:
            seeds = self.ordered_records()[:st["identity"]["population"]]
            for pid, record in enumerate(seeds):
                record["pid"] = pid
                record["origin"]["holder"] = {"pid": pid, "seed_call_id": record["call_id"], "copy": False}
            st["population"] = seeds
            st["selection_complete"] = True
            self._save("common_population_selected")
        return deepcopy(st["population"])

    def evidence(self):
        st = self.state
        if not st["pool_sealed"] or st["started_calls"] != list(range(POOL_SIZE)):
            raise CommonPoolError("Missing common-start fees or ranking")
        # Semantic identity can match across independent arm ledgers. Original receipts stay local.
        bank = [{"u": r["u"], "positions": r["positions"], "values": r["receipt"]["values"]}
                for r in st["pool"]]
        bank_hash = digest(bank)
        ids = [st["pool"][i]["call_id"] for i in st["order"]]
        return {"schema": VERSION, "initial_FE": st["C_init"], "K": max(r["values"]["K"] for r in bank),
                "bank_sha256": bank_hash, "order_sha256": digest([bank_hash, ids]),
                "order_call_ids": ids, "counters": dict(st["counters"])}


def run_common_pool(scene, navigation, seed, evaluate, check, eligibility, *, run_id):
    """Build all 60 originals using an external arm's ledger-backed objective."""
    init = CommonPoolInitializer(scene, navigation, POOL_SIZE, seed,
                                 check_budget=check, eligibility=eligibility)
    while True:
        cid = init.state["C_init"]
        item = init.next_candidate(POOL_SIZE - cid)
        if item is None:
            break
        receipt = evaluate(item["u"], item["positions"], "initialization")
        init.accept({**item, "call_id": cid, "receipt": receipt, "run_id": run_id})
    return init.ordered_records(), init.evidence()
