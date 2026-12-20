"""Pre-release checks using seeded, synthetic formal receipts."""
from __future__ import annotations

from itertools import count
import unittest
from unittest.mock import patch

from uav_research.runtime import configure_single_thread
configure_single_thread()

from baselines import multiobjective as adapters
from uav_research.model import Scene
from uav_research.network import communication
from uav_research.nsga2 import Outcome


class FixedRandom:
    def __init__(self, values=(), *, mandatory=0):
        self.values = iter(values)
        self.mandatory = mandatory

    def random(self):
        return next(self.values)

    def randrange(self, size):
        return self.mandatory

    def sample(self, values, size):
        return values[:size]

    def uniform(self, lo, hi):
        return (lo + hi) / 2


class ExternalAdapterChecks(unittest.TestCase):
    def setUp(self):
        self.scene = Scene(bounds=(0.0, 10.0, 0.0, 10.0), z_max=20.0, m=2,
                           users=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                  (2.0, 0.0, 0.0)), Rc=30.0)

    @staticmethod
    def legal(k, e=2.0, h=1.0):
        return {"status": "feasible_G", "values": {"K": k, "E": e, "h_bar": h}}

    def run_mock(self, method, evaluate):
        calls = []

        def evaluate_once(u, positions, purpose):
            self.assertLess(len(calls), 500)
            self.assertEqual(len(u), self.scene.m)
            self.assertTrue(all(x in (0, 1) and type(x) is int for x in u))
            for p in positions:
                self.assertTrue(all(lo <= x <= hi for x, lo, hi in
                                    zip(p, self.scene.hover_lower, self.scene.hover_upper)))
            calls.append((u, positions, purpose))
            return evaluate(u, positions, purpose, len(calls))

        result = adapters.run(method, self.scene, 12345, evaluate_once,
                              lambda: 500 - len(calls), lambda: None)
        self.assertEqual(len(calls), 500)
        return result, calls

    def test_reuses_legal_and_violation_receipts_exactly_to_budget(self):
        def alternating(u, _p, _reason, fe):
            if fe % 2:
                return self.legal(1 + fe % 3, e=10.0 + fe, h=1.0 + fe / 500)
            return {"status": "violation", "values": {"K": 2}, "violation_feedback": {
                "values": [float(1 + (fe % 7)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }}

        for method in ("nsga2", "gde3", "coello-mopso"):
            with self.subTest(method=method):
                result, calls = self.run_mock(method, alternating)
                reasons = [c[2] for c in calls]
                self.assertEqual(reasons[:60], ["initialization"] * 60)
                self.assertEqual(reasons[60:], ["search"] * 440)
                self.assertEqual(result["completed_rounds"], 7)
                self.assertEqual(result["batch_evaluations"], [60] * 7 + [20])

    def test_nsga_crossover_gate_and_per_gene_mutation(self):
        bounds = ((0.0, 1.0),) + ((0.0, 10.0),) * 3
        a, b = (1, 2.0, 3.0, 4.0), (0, 6.0, 7.0, 8.0)
        # Cross fails. Mutation changes only the first child's bit.
        values = [0.95, 0.0] + [0.8] * 7
        self.assertEqual(adapters._nsga_children(a, b, bounds, FixedRandom(values)),
                         ((0, 2.0, 3.0, 4.0), b))
        # Cross succeeds. Only the bit swap is selected at the coordinate gates.
        values = [0.0, 0.0] + [0.8] * 11
        self.assertEqual(adapters._nsga_children(a, b, bounds, FixedRandom(values)),
                         ((0, 2.0, 3.0, 4.0), (1, 6.0, 7.0, 8.0)))

    def test_gde_native_trial_and_constraint_competition(self):
        def bad(i, genes, values):
            return adapters.Candidate(genes, Outcome("violation", None, None, None, sum(values), i),
                                      values)

        population = [bad(0, (0.7, 0.1), (2.0, 1.0)), bad(1, (0.9, 0.0), (1.0, 2.0)),
                      bad(2, (1.0, 0.0), (1.0, 1.0)), bad(3, (0.0, 0.0), (2.0, 1.0))]
        donor = adapters._de_trial(0, population, ((0.0, 1.0),) * 2,
                                   FixedRandom([0.99, 0.99], mandatory=0))
        # The forced dimension reflects 0.9 + .5*(1-0) = 1.4 to .6.
        self.assertAlmostEqual(donor[0], 0.6)
        self.assertEqual(donor[1], 0.1)
        self.assertEqual(adapters._gde_compete(*population[:2]), [population[0]])
        self.assertEqual(adapters._gde_compete(population[0], population[2]), [population[2]])
        self.assertEqual(adapters._gde_compete(population[0], population[3]), [population[3]])

        a = adapters.Candidate((), Outcome("feasible_G", 2, 2.0, 4.0, 0.0, 0))
        b = adapters.Candidate((), Outcome("feasible_G", 2, 4.0, 2.0, 0.0, 1))
        self.assertEqual(adapters._gde_compete(a, b), [a, b])

    def test_gde_crowding_is_recalculated_after_each_removal(self):
        front = [adapters.Candidate((), Outcome("feasible_G", 2, float(i),
                                                5.0 - i, 0.0, i)) for i in range(5)]
        # Initially interior spacings tie. Once #3 leaves, #2 has more room
        # than #1. NSGA-II's simultaneous truncation instead keeps #1.
        kept_gde = adapters._survivors(front, 3, gde=True)
        kept_nsga = adapters._survivors(front, 3)
        self.assertEqual([p.outcome.birth_id for p in kept_gde], [0, 2, 4])
        self.assertEqual([p.outcome.birth_id for p in kept_nsga], [0, 4, 1])

    def test_coello_archive_and_linear_stage_boundary(self):
        bounds = ((0.0, 10.0),) * 2
        particle = adapters.Candidate((9.5, 4.0), Outcome("feasible_G", 2, 5.0, 1.0, 0.0, 0))
        # At the last partial batch the inertia is .4, mutation gate is zero.
        moved, speed = adapters._coello_update(particle, (2.0, 0.0), particle, particle,
                                               bounds, 1.0, FixedRandom([0.0] * 5))
        self.assertEqual(moved, (10.0, 4.0))
        self.assertEqual(speed, (-0.8, 0.0))
        # The mutated coordinate lies in the clipped Fig. 5 interval.
        radius = 10 * (1 - 0.2) ** 10
        point = (0.1, 8.0)
        self.assertEqual(adapters._coello_mutate(point, bounds, 0.2, FixedRandom([0.0])),
                         ((0.1 + radius) / 2, 8.0))
        # Equal objective axes produce an ordinary grid cell and zero crowding.
        self.assertEqual(adapters._grid([particle, particle]), {(0, 0): [0, 1]})
        self.assertEqual(adapters._crowding([particle, particle], [0, 1]), {0: 0.0, 1: 0.0})

    def test_hwwo_closed_loop_initialization_break_refraction_and_prefilter(self):
        def mock_receipt(u, positions, purpose, fe):
            self.assertEqual(u, (1, 1))
            genes = tuple(v for point in positions for v in point)
            self.assertTrue(adapters._root_connected(genes, self.scene))
            # First harmony jumps from 1 to 3. Later equalities lower heights
            # until the refraction branch is reached.
            return self.legal(3 if fe == 41 else 1)

        source = adapters._harmony
        trial_no = count()
        with patch.object(adapters, "_harmony") as harmony:
            def first_disconnected(*args):
                if next(trial_no) == 0:
                    return (-999.0,) * 6
                return source(*args)
            harmony.side_effect = first_disconnected
            result, calls = self.run_mock("hwwo-hsa", mock_receipt)
        reasons = [c[2] for c in calls]
        self.assertEqual(reasons[:40], ["initialization"] * 40)
        self.assertEqual(reasons[40:42], ["search:hwwo-harmony", "search:hwwo-break"])
        self.assertIn("search:hwwo-refraction", reasons)
        self.assertEqual(result["prescreen_rejections"], {"search:hwwo-harmony": 1})
        self.assertEqual(sum(result["batch_evaluations"]), 460)

    def test_hwwo_prescreen_can_end_before_a_formal_start(self):
        scans = count()

        def stop():
            if next(scans) == 20:
                raise TimeoutError("test no-progress guard")

        with patch.object(adapters, "_root_connected", return_value=False):
            with self.assertRaises(TimeoutError) as raised:
                adapters.run("hwwo-hsa", self.scene, 12345,
                             lambda *args: self.fail("disconnected proposal was sent"),
                             lambda: 500, stop)
        telemetry = raised.exception.adapter_metadata
        self.assertGreater(telemetry["prescreen_rejections"]["initialization"], 0)
        self.assertGreaterEqual(telemetry["prescreen_wall_s"]["initialization"], 0.0)

    def test_prescreen_checks_root_reachability_and_leaves_hop_cap_to_l3(self):
        scene = Scene(bounds=(0.0, 10.0, 0.0, 10.0), m=2, Rc=3.0, H=1)
        positions = ((2.0, 0.0, 7.0), (4.0, 0.0, 7.0))
        flat = tuple(x for p in positions for x in p)
        self.assertTrue(adapters._root_connected(flat, scene))
        self.assertEqual(communication(scene, positions, (0, 1)).over_hop, (1,))
        self.assertFalse(adapters._root_connected((2.0, 0.0, 7.0, 6.0, 0.0, 7.0), scene))


if __name__ == "__main__":
    unittest.main()
