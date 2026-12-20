"""Independent small mathematical checks; synthetic labels are not L3 results."""
from copy import deepcopy
import itertools
import math
import random
from types import SimpleNamespace
import unittest

from uav_research.runtime import configure_single_thread
configure_single_thread()

from uav_research.model import Scene, InputError, canonical_json
from uav_research.l1_math import (align_reference, archive, certified_hop_total,
    crowding_distances, dominates, factor_sizes, fallback_velocity, final_front,
    geometry_g, jv_match, matching_cost, nondominated, objectives_close, partition,
    phys_key, record_key, row_key, squared_distance, stage_index,
    transport_velocity, truncate_crowding, velocity_limits)


def scene(m=6, **kwargs):
    return Scene(bounds=(0, 100, 0, 100), z_max=8, m=m, **kwargs)


def state(points, m=6, velocity=None):
    p = [list(x) for x in points] + [[17.0, 23.0, 7.0] for _ in range(m-len(points))]
    return {"u": [1]*len(points)+[0]*(m-len(points)), "positions": p,
            "velocity": velocity if velocity is not None else [[0.0]*3 for _ in range(m)]}


def record(s, call_id, *, k=2, e=10.0, j=4, x=None):
    """Comparator fixture with a consistent integer hop certificate only.

    These labels deliberately do not claim a real geometric L3 evaluation.
    End-to-end authentication is tested by the L1 runtime integration suite.
    """
    if x is None:
        x = float(call_id)
    depths = [j//k-1]*k
    for i in range(j % k):
        depths[i] += 1
    r = state([[x, 0.0, 7.0] for _ in range(k)], s.m)
    r.update(call_id=call_id, origin={"kind": "mathematical-unit-fixture"}, run_id="fixture")
    r["receipt"] = {"envelope": s.meta(call_id), "status": "feasible_G",
        "values": {"K": k, "E": e, "h_bar": j/k},
        "defined_mask": {"K": True, "E": True, "h_bar": True},
        "certificates": {"bfs_tree": {"depth": {str(i): d for i, d in enumerate(depths)}},
                         "flow": {"y": [[i, i] for i in range(k)]}}}
    return r


def brute_matching_cost(matrix):
    n, m = len(matrix), len(matrix[0]) if matrix else 0
    if not n or not m:
        return 0.0
    if n <= m:
        return min(sum(matrix[i][j] for i, j in enumerate(cols))
                   for cols in itertools.permutations(range(m), n))
    return min(sum(matrix[i][j] for j, i in enumerate(rows))
               for rows in itertools.permutations(range(n), m))


class CanonicalAndGeometryChecks(unittest.TestCase):
    def test_half_even_exact_tiebreak_and_negative_zero(self):
        s = SimpleNamespace(tau_key=1.0, m=3)
        a = state([[0.5, 1.5, 2.5]], 3)
        self.assertEqual(row_key(s, a, 0)[1][:3], (0, 2, 2))
        a["positions"][0] = [-0.0, 0.0, 0.0]
        b = deepcopy(a)
        b["positions"][0][0] = 0.0
        self.assertEqual(row_key(s, a, 0), row_key(s, b, 0))
        self.assertEqual(math.copysign(1.0, a["positions"][0][0]), -1.0)
        a["positions"][0][0], b["positions"][0][0] = 0.1, 0.2
        self.assertEqual(row_key(s, a, 0)[1], row_key(s, b, 0)[1])
        self.assertLess(row_key(s, a, 0), row_key(s, b, 0))

    def test_physical_identity_ignores_slots_velocity_and_latent(self):
        s = scene()
        a = state([[10, 0, 7], [20, 0, 7]])
        b = deepcopy(a)
        b["positions"][0], b["positions"][1] = b["positions"][1], b["positions"][0]
        b["positions"][5] = [200, 300, -10]
        b["velocity"][0] = [1, 2, 3]
        self.assertEqual(phys_key(s, a), phys_key(s, b))
        b["positions"][0][0] += s.tau_key/10
        self.assertNotEqual(phys_key(s, a), phys_key(s, b))

    def test_reference_ignores_its_velocity(self):
        s = scene()
        a = state([[10, 0, 7]])
        b = deepcopy(a)
        b["velocity"][0] = [9, 8, 7]
        self.assertEqual(row_key(s, a, 0, reference=True), row_key(s, b, 0, reference=True))
        self.assertNotEqual(row_key(s, a, 0), row_key(s, b, 0))

    def test_g_hand_formula_and_empty(self):
        s = scene()
        a, b = state([[0, 0, 7], [100, 0, 7]]), state([[25, 0, 7]])
        expected = ((625+5625)/2 + 625)/2/(s.D_S*s.D_S)
        self.assertAlmostEqual(geometry_g(s, a, b), expected, places=15)
        self.assertEqual(geometry_g(s, a, b), geometry_g(s, b, a))
        self.assertIsNone(geometry_g(s, a, state([])))
        self.assertEqual(geometry_g(s, a, a), 0.0)

    def test_g_permutation_invariance(self):
        s = scene()
        a = state([[3, 4, 7], [10, 20, 7], [80, 90, 7]])
        b = state([[70, 20, 7], [10, 10, 7]])
        c = deepcopy(a)
        c["positions"][:3] = reversed(c["positions"][:3])
        self.assertEqual(geometry_g(s, a, b), geometry_g(s, c, b))

    def test_g_hoisted_geometry_matches_ordered_scalar_reference(self):
        from uav_research.evaluator import kahan
        s = scene(m=30)
        rng = random.Random(711)
        for size_a, size_b in ((1, 29), (6, 7), (30, 30)):
            a, b = (state([(rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(7, 8))
                           for _ in range(n)], 30) for n in (size_a, size_b))
            left, right = (sorted(st["positions"][:n]) for st, n in ((a, size_a), (b, size_b)))
            mins_a = [min(squared_distance(s, p, q) for q in right) for p in left]
            mins_b = [min(squared_distance(s, p, q) for p in left) for q in right]
            expected = (kahan(mins_a)/size_a + kahan(mins_b)/size_b)*0.5
            self.assertEqual(geometry_g(s, a, b).hex(), expected.hex())


class MatchingChecks(unittest.TestCase):
    def test_small_rectangles_against_all_permutations(self):
        s = scene()
        rng = random.Random(11)
        for n, m in [(1, 1), (2, 3), (3, 2), (3, 3), (3, 4), (4, 3)]:
            for _ in range(5):
                a = state([[rng.randrange(100), rng.randrange(100), 7] for _ in range(n)])
                b = state([[rng.randrange(100), rng.randrange(100), 7] for _ in range(m)])
                result = jv_match(s, a, b)
                matrix = [[squared_distance(s, a["positions"][i], b["positions"][j])
                           for j in result["column_order"]] for i in result["row_order"]]
                self.assertAlmostEqual(result["cost"], brute_matching_cost(matrix), places=14)
                self.assertEqual(len(result["pairs"]), min(n, m))
                self.assertEqual(result, jv_match(s, a, b))
                canonical_json(result)

    def test_empty_and_tied_backend_mapping_is_repeatable(self):
        s = scene()
        a, b = state([[50, 0, 7], [50, 0, 7]]), state([[0, 0, 7], [100, 0, 7]])
        first = jv_match(s, a, b)
        for _ in range(5):
            self.assertEqual(jv_match(s, a, b), first)
        empty = jv_match(s, state([]), b)
        self.assertEqual(empty["pairs"], [])
        self.assertEqual(empty["cost"], 0.0)
        self.assertEqual(math.copysign(1, empty["cost"]), 1.0)

    def test_matching_cost_is_ordered_ordinary_not_compensated_sum(self):
        matrix = [[1.0, 0.0, 0.0], [0.0, 1e-16, 0.0], [0.0, 0.0, 1e-16]]
        pairs = [(2, 2), (1, 1), (0, 0)]
        self.assertEqual(matching_cost(matrix, pairs), 1.0)
        self.assertNotEqual(matching_cost(matrix, pairs), math.fsum([1.0, 1e-16, 1e-16]))

    def test_supplement_only_fills_source_closed_slots(self):
        s = scene()
        a, b = state([[10, 0, 7]]), state([[10, 0, 7], [20, 0, 7], [30, 0, 7]])
        result = align_reference(s, a, b)
        self.assertEqual(len(result["main"]["pairs"]), 1)
        self.assertEqual(len(result["supplement"]["pairs"]), 2)
        self.assertTrue(all(a["u"][i] == 0 for i, _ in result["supplement"]["pairs"]))
        self.assertEqual(sum(result["aligned_u"]), 3)
        self.assertEqual(sum(x is None for x in result["aligned_positions"]), 3)

    def test_pure_slot_swap_transport_is_zero(self):
        s = scene()
        a, b = state([[10, 0, 7], [80, 0, 7]]), state([[80, 0, 7], [10, 0, 7]])
        a["velocity"][0] = [10, 3, 1]
        result = transport_velocity(s, a, b)
        self.assertEqual(result["velocity"], [[0.0]*3 for _ in range(s.m)])
        self.assertEqual(result["matching"]["pairs"], [[0, 1], [1, 0]])

    def test_common_point_not_forcibly_anchored(self):
        s = scene()
        result = transport_velocity(s, state([[0, 0, 7], [100, 0, 7]]),
                                    state([[100, 0, 7], [200, 0, 7]]), [500]*3)
        self.assertEqual(result["velocity"][:2], [[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]])

    def test_new_permanent_slot_can_carry_matched_momentum(self):
        s = scene()
        a, b = state([[10, 0, 7], [20, 0, 7]]), state([[10, 0, 7]])
        b["u"][5], b["positions"][5] = 1, [35, 0, 7]
        out = transport_velocity(s, a, b, [50]*3)
        self.assertEqual(out["velocity"][5], [15.0, 0.0, 0.0])
        self.assertEqual(out["velocity"][1], [0.0]*3)

    def test_unmatched_new_point_zero_and_clipping(self):
        s = scene()
        out = transport_velocity(s, state([[0, 0, 7]]), state([[50, 0, 7], [100, 0, 7]]), [5]*3)
        self.assertEqual(out["velocity"][0], [5, 0.0, 0.0])
        self.assertEqual(out["velocity"][1], [0.0]*3)
        self.assertEqual(out["clipped"], [[0, 0]])
        self.assertEqual(out["unmatched_accepted"], [1])

    def test_failure_damping_is_fixed_and_latent_positions_untouched(self):
        s = state([[10, 0, 7]])
        s["velocity"] = [[10.0, -10.0, 1.0]]*6
        before = deepcopy(s)
        self.assertEqual(fallback_velocity(s), [[7.0, -7.0, 0.7]] + [[0.0]*3]*5)
        self.assertEqual(s, before)
        self.assertEqual(velocity_limits(scene()), [15.0, 15.0, 0.15*(8-7)])


class FactorChecks(unittest.TestCase):
    def test_factors(self):
        self.assertEqual(factor_sizes(3), [3])
        self.assertEqual(factor_sizes(40), [4, 5, 8, 10, 20, 40])
        self.assertEqual(factor_sizes(41), [41])
        self.assertEqual(factor_sizes(60), [3, 4, 5, 6, 10, 12, 15, 20, 30, 60])
        for value in (2, True, 3.0, -3):
            with self.assertRaises(InputError):
                factor_sizes(value)

    def test_exact_integer_boundaries_and_skipping(self):
        self.assertEqual(stage_index(40, 11212, 40, 1901), 0)
        self.assertEqual(stage_index(40, 11212, 40, 1902), 1)
        self.assertEqual(stage_index(40, 11212, 40, 11212), 5)
        self.assertEqual(stage_index(40, 11212, 40, 10000), 5)
        self.assertEqual(stage_index(40, 11212, 40, 40, "fixed_single_swarm_mixed_pso"), 5)
        self.assertIsNone(stage_index(40, 40, 40, 40))
        with self.assertRaises(InputError):
            stage_index(40, 40, 41, 41)

    def test_partition_permutation_and_capacities(self):
        perm = list(reversed(range(40)))
        for size in factor_sizes(40):
            groups = partition(perm, size)
            self.assertEqual([i for group in groups for i in group], perm)
            self.assertTrue(all(len(g) == size for g in groups))
            self.assertEqual(sum(25*len(g) for g in groups), 1000)
        with self.assertRaises(InputError):
            partition([0, 0, 2], 3)


class ArchiveChecks(unittest.TestCase):
    def test_real_l3_receipt_is_supported_without_changing_its_fields(self):
        from uav_research.evaluator import Evaluator
        s = scene(m=1)
        evaluator = Evaluator(s)
        r = state([[0, 0, 7]], m=1)
        receipt = evaluator.evaluate(r["u"], r["positions"], s.meta(0))
        evaluator.validate_receipt(r["u"], r["positions"], receipt, expected_meta=s.meta(0))
        self.assertEqual(receipt["status"], "feasible_G")
        r.update(receipt=receipt, call_id=0, origin={"kind": "unit-real-L3"})
        result = archive(s, [r], 8)
        self.assertEqual(result[0]["receipt"], receipt)
        self.assertEqual(certified_hop_total(r), 2)
        self.assertEqual(final_front(s, [r]), result)

    def test_highest_k_then_same_k_pareto(self):
        s = scene()
        records = [record(s, 0, k=1, e=1, j=2), record(s, 1, e=10, j=6),
                   record(s, 2, e=20, j=4), record(s, 3, e=30, j=8)]
        self.assertEqual([r["call_id"] for r in nondominated(s, records)], [1, 2])
        self.assertTrue(dominates(records[1], records[0]))
        self.assertFalse(dominates(records[1], records[2]))

    def test_k0_never_enters_archive(self):
        s = scene()
        r = record(s, 0)
        r["receipt"].update(status="violation")
        r["receipt"]["values"].update(K=0, h_bar=None)
        r["receipt"]["defined_mask"]["h_bar"] = False
        for fn in (lambda: archive(s, [r], 8), lambda: final_front(s, [r]), lambda: record_key(s, r)):
            with self.assertRaises(InputError):
                fn()

    def test_online_retains_equal_objectives_with_distinct_geometry(self):
        s = scene()
        records = [record(s, i) for i in range(3)]
        online = archive(s, records, 8)
        final = final_front(s, records)
        self.assertEqual(len(online), 3)
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["source_call_ids"], [0, 1, 2])
        self.assertEqual(final[0]["receipt"], records[0]["receipt"])
        self.assertEqual(final[0]["positions"], records[0]["positions"])
        self.assertNotIn("source_call_ids", records[0])
        canonical_json(final)

    def test_exact_physical_merge_keeps_first_original_state(self):
        s = scene()
        a, b = record(s, 1, x=3), record(s, 2, x=3)
        b["positions"][5] = [999, 999, -10]
        merged = archive(s, [b, a], 8)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["positions"], a["positions"])
        self.assertEqual(merged[0]["source_call_ids"], [1, 2])

    def test_approximation_is_not_transitive(self):
        s = scene()
        a, b, c = [record(s, i, e=10+0.8e-8*i) for i in range(3)]
        self.assertTrue(objectives_close(a, b))
        self.assertTrue(objectives_close(b, c))
        self.assertFalse(objectives_close(a, c))
        # The entire input layer is screened first, including c's dominator a.
        self.assertEqual([r["call_id"] for r in nondominated(s, [c, b, a])], [0, 1])
        self.assertEqual(final_front(s, [c, b, a])[0]["source_call_ids"], [0, 1])

    def test_fast_dominance_equals_complete_pairwise_reference(self):
        s = scene()
        rng = random.Random(61)
        for _ in range(40):
            records = [record(s, i, e=rng.choice([1.0, 2.0, 10.0])+rng.randrange(4)*0.8e-9,
                              j=rng.randrange(4, 16)) for i in range(30)]
            reference = [r for r in records if not any(dominates(a, r) for a in records)]
            reference.sort(key=lambda r: record_key(s, r))
            self.assertEqual(nondominated(s, records), reference)

    def test_crowding_heap_equals_full_recompute(self):
        s = scene()
        rng = random.Random(8)
        for n in (5, 9, 31):
            for kind in range(3):
                records = [record(s, i, e=(1.0 if kind == 0 else rng.randrange(6)+1.0),
                                  j=(4 if kind < 2 else rng.randrange(4, 16))) for i in range(n)]
                for capacity in (1, 4, 8):
                    reference = sorted(records, key=lambda r: record_key(s, r))
                    while len(reference) > capacity:
                        scores = crowding_distances(s, reference)
                        loser = min(range(len(reference)), key=lambda i: (scores[i], -i))
                        del reference[loser]
                    self.assertEqual(truncate_crowding(s, records, capacity), reference)

    def test_equal_objectives_zero_crowding_and_reverse_key_deletion(self):
        s = scene()
        records = [record(s, i) for i in range(10)]
        self.assertEqual(crowding_distances(s, records), [0.0]*10)
        self.assertEqual([r["call_id"] for r in archive(s, records, 8)], list(range(8)))
        self.assertEqual(crowding_distances(s, records[:2]), [math.inf]*2)

    def test_reject_wrong_identity_scope_and_hop_certificate(self):
        s = scene()
        r = record(s, 0)
        with self.assertRaises(InputError):
            archive(s, [r], 8, allowed_call_ids={1})
        bad = deepcopy(r)
        bad["receipt"]["envelope"]["config_hash"] = "wrong"
        with self.assertRaises(InputError):
            archive(s, [bad], 8)
        bad = deepcopy(r)
        bad["receipt"]["values"]["h_bar"] = 2.1
        with self.assertRaises(InputError):
            certified_hop_total(bad)
        bad = deepcopy(r)
        bad["run_id"] = "other"
        with self.assertRaises(InputError):
            archive(s, [r, bad], 8)

    def test_conflicting_physical_labels_rejected_before_dominance(self):
        s = scene()
        a, b = record(s, 0, x=5, e=10), record(s, 1, x=5, e=20)
        # b would otherwise disappear as dominated before the conflict check.
        with self.assertRaisesRegex(InputError, "conflicting formal objectives"):
            archive(s, [a, b], 8)
        with self.assertRaisesRegex(InputError, "conflicting formal objectives"):
            final_front(s, [a, b])


if __name__ == "__main__":
    unittest.main()
