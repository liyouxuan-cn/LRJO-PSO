"""N2 runtime using the frozen L1 common initialization and ledger.

This is intentionally a separate runtime: it does not alter the L1 joint arm or
V0.  It consumes the same initialization directory, then replaces the L1 search
loop with the K-first NSGA-II adaptation.
"""
from __future__ import annotations

from copy import deepcopy
import random

from .l1 import L1Runtime
from .model import canonical_request
from .nsga2 import (Individual, breed, outcome_from_evaluation, select)


class N2Runtime(L1Runtime):
    def run_n2(self):
        if self.state["phase"] != "initialization":
            raise RuntimeError("N2 runtime requires a fresh initialization state")
        while True:
            candidate = self.initializer.next_candidate(self.ledger.remaining_fe)
            self.state["initialization"] = deepcopy(self.initializer.state)
            if candidate is None:
                break
            self._begin_call("initialization", candidate)
            if self._drive_call() is False:
                return self._n2_summary("budget_or_resource_stop")
        if not self.initializer.state.get("generation_complete"):
            return self._n2_summary("initialization_resource_stop")
        if not self._setup_population():
            return self._n2_summary("initialization_not_found")
        return self._n2_search()

    def _evaluate_n2(self, individual):
        cid = self.state["next_call_id"]
        request = canonical_request(self.scene, list(individual.u),
                                    [list(p) for p in individual.positions])
        request["meta"] = self.scene.meta(cid)
        request["purpose"] = "n2"
        self.ledger.reserve(request, call_id=cid)
        self.ledger.dispatch(cid)

        def started():
            self.ledger.started(cid)

        receipt = self.evaluator.evaluate(
            request["u"], request["positions"], request["meta"], on_start=started)
        self.ledger.publish_receipt(cid, receipt)
        record = {"u": list(individual.u),
                  "positions": [list(p) for p in individual.positions],
                  "velocity": [[0., 0., 0.] for _ in individual.positions],
                  "receipt": receipt, "call_id": cid,
                  "run_id": self.ledger.run_id,
                  "origin": {"kind": "n2", "run_id": self.ledger.run_id,
                             "call_id": cid, "outer_round": 0,
                             "pid": individual.birth_id}}
        self._register_result(record)
        self.ledger.prepare_commit(cid, {"kind": "n2_evaluation",
                                         "call_id": cid, "record": record})
        self.ledger.commit(cid)
        self.state["next_call_id"] = cid + 1
        self._save("n2_receipt_registered")
        return record

    def _n2_summary(self, reason):
        best = None
        for record in self.state.get("complete_results", []):
            receipt = record["receipt"]
            if receipt.get("status") == "feasible_G":
                K = (receipt.get("values") or {}).get("K")
                if type(K) is int and (best is None or K > best):
                    best = K
        return {"status": reason, "formal_FE": self.ledger.confirmed_fe,
                "C_init": self.ledger.confirmed_fe if not self.state.get("particles") else
                self.state.get("C_init"),
                "best_K": best or 0,
                "population": len(self.state.get("particles", []))}

    def _n2_search(self):
        bounds = [tuple((self.scene.hover_lower[a], self.scene.hover_upper[a])
                        for a in range(3)) for _ in range(self.scene.m)]
        rng = random.Random(self.config.run_seed)
        feedback_length = 3 * self.scene.m + self.scene.m * (self.scene.m - 1) // 2 + 1
        population = []
        for particle in self.state["particles"]:
            ind = Individual(tuple(particle["u"]),
                             tuple(tuple(float(v) for v in p) for p in particle["positions"]),
                             particle["pid"])
            receipt = particle["receipt"]
            feedback = (receipt.get("violation_feedback") or {}).get("values")
            population.append((ind, outcome_from_evaluation(
                receipt, feedback, ind.birth_id, feedback_length)))
        next_id = max(ind.birth_id for ind, _ in population) + 1
        while self.ledger.remaining_fe > 0:
            parent_outcomes = [outcome for _, outcome in population]
            by_id = {ind.birth_id: ind for ind, _ in population}
            a, b = rng.sample(sorted(by_id), 2) if len(by_id) >= 2 else (next(iter(by_id)), next(iter(by_id)))
            child_a, child_b = breed(by_id[a], by_id[b], bounds, rng, next_id)
            next_id += 2
            children = []
            for child in (child_a, child_b):
                if self.ledger.remaining_fe <= 0:
                    break
                record = self._evaluate_n2(child)
                feedback = (record["receipt"].get("violation_feedback") or {}).get("values")
                outcome = outcome_from_evaluation(record["receipt"], feedback,
                                                  child.birth_id, feedback_length)
                children.append((child, outcome))
                population.append((child, outcome))
            selected = select(parent_outcomes, [outcome for _, outcome in children],
                              len(parent_outcomes))
            keep = {outcome.birth_id for outcome in selected}
            population = [(ind, outcome) for ind, outcome in population
                          if ind.birth_id in keep]
        return self._n2_summary("n2_complete")
