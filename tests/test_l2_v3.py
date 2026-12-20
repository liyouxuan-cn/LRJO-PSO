"""L2 v3.1 selector, precheck, and scoring fixtures."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uav_research.runtime import configure_single_thread
configure_single_thread()

from uav_research.evaluator import Evaluator
from uav_research.l2_episode import LocalStop, V0
from uav_research.l2_v3 import AuxLedger, AuxScorer, PendingSet, common_precheck
from uav_research.ledger import IdentityConflict, RunLedger
from uav_research.model import Box, Scene, content_key


def small_scene():
    return Scene(bounds=(0, 400, 0, 80), z_max=50, delta=40, m=2,
                 Rc=100, H=1, d_safe=8, Q=1, users=((25, 20, 0), (70, 20, 0)))


def layout(left, right, *, enabled=(1, 1)):
    return {"u": list(enabled), "positions": [[left, 20, 16], [right, 20, 16]]}


class SelectorChecks(unittest.TestCase):
    def setUp(self):
        self.scene = small_scene()
        self.reference = layout(30, 70)
        self.pending = self.inventory(178)

    def inventory(self, R, state=None):
        return PendingSet(self.scene, self.reference, R, V0["delta_move"], state=state)

    def test_cost_tolerance_is_relative_to_the_same_service_graph_and_same_K(self):
        # Move one meter more for the smallest E, but preserve the old key
        # among true near-ties. A cheaper layout in another graph cannot win.
        rows = [(31, 181, "a", 100.), (32, 181, "a", 90.+2e-8),
                (33, 181, "a", 90.), (34, 181, "b", 1.), (35, 180, "a", 0.5)]
        for x, k, graph, energy in rows:
            self.pending.offer(layout(x, 70), k, tie_facts={"graph_id": graph, "deployment_cost": energy})
        restored = self.inventory(178, json.loads(json.dumps(self.pending.state)))
        self.assertEqual(restored.best()["positions"][0][0], 32)
        self.assertEqual(restored.best()["original_rank_winner"], restored.best_key)
        self.assertEqual(restored.best()["original_rank_winner_cost"], 100.)
        restored.discard(restored.best()["content_key"])
        self.assertEqual(restored.best()["positions"][0][0], 33)
        legacy = deepcopy(self.pending.state)
        del legacy["equal_service_cost_ties"]
        self.assertEqual(self.inventory(178, legacy).best()["positions"][0][0], 31)

    def test_service_graph_identity_survives_column_reordering_and_scorer_recovery(self):
        ev = Evaluator(self.scene)
        graphs = {}
        score = AuxScorer(ev, ev.identity, service_graphs=graphs)
        edges = ((True, False), (True, True))
        original = score._service_graph_and_cost((0, 1), edges, (21., 32.), (1, 2))
        cold = AuxScorer(ev, ev.identity, service_graphs=json.loads(json.dumps(graphs)))
        permuted = cold._service_graph_and_cost((1, 0), ((False, True), (True, True)),
                                                (31., 22.), (2, 1))
        self.assertEqual(original, permuted)
        for rows, depths in ((edges, (2, 1)), (((False, True), (True, True)), (1, 2))):
            self.assertNotEqual(original["graph_id"],
                                cold._service_graph_and_cost((0, 1), rows, (21., 32.), depths)["graph_id"])
        cold._service_graphs[original["graph_id"]] = "changed"
        with self.assertRaises(IdentityConflict):
            cold._service_graph_and_cost((0, 1), edges, (21., 32.), (1, 2))

    def test_u2_scores_all_completed_candidates_before_selection(self):
        self.pending.offer(layout(31, 70), 179)
        self.pending.offer(layout(30, 72), 181)
        self.assertEqual(self.pending.best()["K_hat"], 181)

    def test_u3_cutoff_leaves_only_completed_scores_selectable(self):
        self.pending.offer(layout(31, 70), 179)
        self.assertEqual(self.pending.best()["K_hat"], 179)
        self.assertEqual(len(self.pending.state["accepted"]), 1)

    def test_u4_rejects_scores_below_and_equal_to_reference(self):
        for candidate, value in ((layout(31, 70), 160), (layout(31, 71), 178)):
            self.assertEqual(self.pending.offer(candidate, value), "rejected")
        self.assertIsNone(self.pending.best())
        self.assertEqual(sorted(row["K_hat"] for row in self.pending.state["rejected"].values()),
                         [160, 178])

    def test_u5_equal_scores_rank_by_moves_distance_then_key(self):
        pairs = (
            # The candidate that moved one slot wins despite larger total displacement.
            (layout(31, 71), layout(34, 70), False),
            (layout(34, 70), layout(33, 70), False),
            (layout(29, 70), layout(31, 70), True),
        )
        for first, second, same_motion in pairs:
            with self.subTest(first=first, second=second):
                pending = self.inventory(178)
                pending.offer(first, 181)
                pending.offer(second, 181)
                key = content_key(self.scene, second["u"], second["positions"])
                if same_motion:
                    key = min(key, content_key(self.scene, first["u"], first["positions"]))
                self.assertEqual(pending.best()["content_key"], key)

    def test_move_count_threshold_and_total_displacement_use_different_predicates(self):
        candidate = layout(30 + V0["delta_move"] / 2, 70)
        self.pending.offer(candidate, 181)
        rank = self.pending.best()["rank"]
        self.assertEqual(rank[1], 0)
        self.assertAlmostEqual(rank[2], V0["delta_move"] / 2)

    def test_u6_selection_has_no_reservation_or_started_event(self):
        self.pending.offer(layout(31, 70), 179)
        self.pending.offer(layout(30, 72), 181)
        with tempfile.TemporaryDirectory() as directory, RunLedger(directory, {"B_max": 0}) as ledger:
            self.assertEqual(ledger.remaining_fe, 0)
            chosen = self.pending.best()
            self.assertEqual(chosen["K_hat"], 181)
            self.assertEqual(ledger.confirmed_fe, 0)
            self.assertEqual(list((Path(directory) / "requests").iterdir()), [])

    def test_u7_equal_upper_bound_can_win_at_the_secondary_key(self):
        pending = self.inventory(10)
        pending.offer(layout(31, 71), 12)
        self.assertFalse(pending.can_expand(11))
        self.assertTrue(pending.can_expand(12))
        pending.offer(layout(32, 70), 12)
        self.assertEqual(pending.best()["rank"][1], 1)
        self.assertFalse(self.inventory(10).can_expand(10))

    def test_inventory_preserves_rejections_and_deduplication_after_restore(self):
        rejected, current, other = layout(31, 70), layout(32, 70), layout(33, 70)
        self.assertEqual(self.pending.offer(rejected, 170), "rejected")
        self.assertEqual(self.pending.offer(current, 181), "accepted")
        self.assertEqual(self.pending.offer(other, 180), "accepted")
        self.assertEqual(self.pending.offer(current, 182), "duplicate")
        resumed = self.inventory(178, json.loads(json.dumps(self.pending.state)))
        self.assertEqual(resumed.best()["K_hat"], 181)
        resumed.discard(resumed.best()["content_key"])
        self.assertEqual(resumed.best()["K_hat"], 180)
        self.assertEqual(resumed.offer(current, 181), "duplicate")
        self.assertEqual(resumed.offer(rejected, 182), "duplicate")


class PrecheckAndScoreChecks(unittest.TestCase):
    def setUp(self):
        self.scene = small_scene()
        self.evaluator = Evaluator(self.scene)

    def precheck(self, candidate, **kwargs):
        kwargs.setdefault("query_path", self.evaluator.navigation.query)
        return common_precheck(self.scene, candidate["u"], candidate["positions"], **kwargs)

    def test_precheck_matches_zeta_and_score_matches_certified_count(self):
        blocked_scene = replace(self.scene, obstacles=(Box((95, 0, 0), (105, 80, 50), "nfz"),))
        blocked = Evaluator(blocked_scene)
        cases = ((self.evaluator, layout(30, 70), "passed", None),
                 (self.evaluator, layout(-1, 0), "failed", "hover_out_of_S"),
                 (self.evaluator, layout(30, 31), "failed", "separation_violation"),
                 (blocked, layout(30, 110), "failed", "path_unreachable"),
                 (self.evaluator, layout(30, 250), "failed", "disconnected"),
                 (self.evaluator, layout(80, 165), "failed", "hop_limit_exceeded"),
                 (self.evaluator, layout(30, 70, enabled=(0, 0)), "passed", None))
        for call_id, (evaluator, candidate, status, reason) in enumerate(cases):
            with self.subTest(status=status, reason=reason, candidate=candidate):
                scene = evaluator.scene
                u, positions = candidate["u"], candidate["positions"]
                precheck = common_precheck(scene, u, positions, query_path=evaluator.navigation.query)
                self.assertEqual(precheck["status"], status)
                self.assertEqual(precheck["reason"], reason)
                receipt = evaluator.evaluate(u, positions, scene.meta(call_id))
                self.assertNotEqual(receipt["status"], "implementation_error", receipt["errors"])
                self.assertEqual(precheck["status"] == "passed", not receipt["zeta"])
                if status == "passed":
                    scorer = AuxScorer(evaluator, evaluator.identity)
                    self.assertEqual(scorer.score(u, positions, precheck), receipt["values"]["K"])

    def test_u8_exhausts_failing_candidates_without_scoring_or_starting(self):
        pending = PendingSet(self.scene, layout(30, 70), 0, V0["delta_move"])
        ledger = AuxLedger()
        scorer = AuxScorer(self.evaluator, self.evaluator.identity, ledger=ledger)
        candidates = (layout(-1, 0), layout(30, 31), layout(30, 250))
        for candidate in candidates:
            u, positions = candidate["u"], candidate["positions"]
            key = content_key(self.scene, u, positions)
            precheck = self.precheck(candidate, ledger=ledger, key=key)
            if precheck["status"] == "passed":
                pending.offer(candidate, scorer.score(u, positions, precheck), key=key)
        totals = ledger.snapshot()["totals_by_scope"]
        self.assertEqual(totals["precheck"]["failed"], len(candidates))
        self.assertEqual(totals["precheck"]["distinct_candidates"], len(candidates))
        self.assertEqual([totals[f"precheck.{step}"]["calls"]
                          for step in ("hover", "separation", "path", "network")], [3, 2, 1, 1])
        self.assertNotIn("score", totals)
        self.assertIsNone(pending.best())
        self.assertEqual(self.evaluator.counters["physical_evaluations"], 0)

    def test_incomplete_path_stops_without_scoring_or_rejecting(self):
        def stop(_):
            raise LocalStop("protected time")

        candidate = layout(30, 70)
        ledger = AuxLedger()
        precheck = self.precheck(candidate, query_path=stop, ledger=ledger)
        self.assertEqual(precheck, {"status": "incomplete", "step": "path", "slots": [0],
                                    "valid_slots": [], "reason": "protected time"})
        self.assertEqual(ledger.snapshot()["totals_by_scope"]["precheck.path"]["path_queries"], 1)
        scorer = AuxScorer(self.evaluator, self.evaluator.identity, ledger=ledger)
        with self.assertRaises(ValueError):
            scorer.score(candidate["u"], candidate["positions"], precheck)
        self.assertNotIn("score", ledger.snapshot()["totals_by_scope"])

    def test_path_cache_hits_separate_from_total_queries(self):
        candidate = layout(30, 70)
        ledger = AuxLedger()

        def query(point):
            return self.evaluator.navigation.query(point), point[0] == 30

        self.assertEqual(self.precheck(candidate, query_path=query, ledger=ledger)["status"], "passed")
        path = ledger.snapshot()["totals_by_scope"]["precheck.path"]
        self.assertEqual(path["path_queries"], 2)
        self.assertEqual(path["cache_hits"], 1)

    def test_entry_cache_counts_work_and_rechecks_both_identities(self):
        candidate = layout(30, 70)
        trace = AuxLedger()
        projected_identity = deepcopy(self.evaluator.identity)
        precheck = self.precheck(candidate)
        args = (candidate["u"], candidate["positions"], precheck)
        scorer = AuxScorer(self.evaluator, projected_identity, ledger=trace)
        self.assertEqual(scorer.score(*args), scorer.score(*args))
        stats = trace.snapshot()["totals_by_scope"]["score"]
        self.assertEqual((stats["distinct_candidates"], stats["scoring_submissions"],
                          stats["eligibility_calls"], stats["flow_calls"], stats["cache_hits"]),
                         (1, 2, 1, 1, 1))
        self.assertEqual(self.evaluator.counters["physical_evaluations"], 0)

        with patch.dict(projected_identity, {"navigation_id": "different"}):
            with self.assertRaises(IdentityConflict):
                scorer.score(*args)
        with patch.dict(self.evaluator.identity, {"navigation_id": "different"}):
            with self.assertRaises(IdentityConflict):
                scorer.score(*args)
        resumed_trace = AuxLedger(json.loads(json.dumps(trace.state)))
        AuxScorer(self.evaluator, projected_identity, ledger=resumed_trace).score(*args)
        report = resumed_trace.snapshot()
        self.assertEqual([row["session"] for row in report["sessions"]], [1, 2])
        stats = report["totals_by_scope"]["score"]
        self.assertEqual((stats["distinct_candidates"], stats["eligibility_calls"],
                          stats["flow_calls"], stats["cache_hits"]), (1, 2, 2, 1))

    def test_nested_auxiliary_timing_is_counted_once(self):
        ledger = AuxLedger()
        with patch("uav_research.l2_v3.time.process_time", side_effect=(0, 1, 3, 5)), patch(
                "uav_research.l2_v3.time.perf_counter", side_effect=(0, 2, 4, 8)):
            with ledger.measure("parent"):
                with ledger.measure("child"):
                    pass
        stats = ledger.snapshot()["totals_by_scope"]
        self.assertEqual(stats["parent"]["included_scopes"], ["child"])
        self.assertEqual((stats["parent"]["cpu_s"], stats["child"]["cpu_s"]), (3, 2))
        self.assertEqual((stats["parent"]["wall_s"], stats["child"]["wall_s"]), (6, 2))
