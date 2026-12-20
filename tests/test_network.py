"""Independent tiny references for 04's network/access/association modules."""

from itertools import product
import json
import math
from types import SimpleNamespace
import unittest

from uav_research.network import (
    ROOT, FlowFailure, NumericalFailure, _ResidualNetwork, _shortest_paths,
    associate, bottleneck_feedback, communication, snr, snr_matrix,
)


def scene(**changes):
    values = dict(
        m=3, root=(0.0, 0.0, 0.0), Rc=1.0, H=2, tau_dist=0.0,
        Q=32, access_power=2.0, access_bandwidth=20e6, frequency=2.14e9,
        light_speed=3e8, los_a=9.61, los_b=0.16, eta_los=1.0,
        eta_nlos=20.0, noise_density=-174.0, noise_figure=9.0,
        users=((0.0, 0.0, 0.0),),
    )
    values.update(changes)
    return SimpleNamespace(**values)


def exhaustive_association(matrix, depths, capacity):
    """Enumerate assignments directly; no graph, flow or augmenting paths."""
    best = (0, 0)
    for assignment in product(range(-1, len(depths)), repeat=len(matrix)):
        load = [0] * len(depths)
        K = J = 0
        for user, uav in enumerate(assignment):
            if uav < 0:
                continue
            if not matrix[user][uav]:
                break
            load[uav] += 1
            if load[uav] > capacity:
                break
            K += 1
            J += 1 + depths[uav]
        else:
            best = max(best, (K, -J))
    return best[0], -best[1]


def enumerate_simple_labels(n, directed_edges):
    """Enumerate every simple path independently of the production label rule."""
    best = [None] * n
    stack = [(0, (0,), 0)]
    while stack:
        node, path, cost = stack.pop()
        key = (cost, path)
        if best[node] is None or key < best[node]:
            best[node] = key
        for u, v, weight in directed_edges:
            if u == node and v not in path:
                stack.append((v, (*path, v), cost + weight))
    return best


class CommunicationTests(unittest.TestCase):
    def test_complete_bfs_distinguishes_overhop_and_disconnected(self):
        s = scene(m=7, root=(0.0, 0.0, 6.0), Rc=2000.0, H=5)
        p = tuple((1900.0 * (i + 1), 0.0, 7.0) for i in range(6)) + ((20000.0, 0.0, 7.0),)
        report = communication(s, p, tuple(range(7)))
        self.assertEqual(tuple(report.depth[i] for i in range(6)), (1, 2, 3, 4, 5, 6))
        self.assertEqual(report.over_hop, (5,))
        self.assertEqual(report.disconnected, (6,))
        self.assertTrue(report.reachable[5])
        self.assertFalse(report.reachable[6])
        self.assertIsNone(report.parent[0])
        self.assertIsNone(report.parent[6])
        self.assertEqual(report.valid_slots, (0, 1, 2, 3, 4))

    def test_parent_is_canonical_and_children_are_permanent_slot_sorted(self):
        s = scene(Rc=1.5)
        p = ((1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (2.0, 0.0, 0.0))
        report = communication(s, p, (1, 0, 2))
        self.assertEqual(report.adjacency[2], (1, 0))
        self.assertEqual(report.parent[2], 1)
        self.assertEqual(report.children[ROOT], (0, 1))
        self.assertEqual(report.children[1], (2,))
        json.dumps(report.to_dict(), allow_nan=False)

    def test_inactive_slots_excluded_and_all_off_is_defined(self):
        s = scene()
        p = ((1.0, 0.0, -1.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        report = communication(s, p, ())
        self.assertEqual(report.node_order, (ROOT,))
        self.assertEqual(report.depth, {ROOT: 0})
        self.assertEqual(report.valid_slots, ())

    def test_distance_boundary_and_negative_altitude_are_not_geometry_filters(self):
        s = scene(m=1, Rc=1.0, tau_dist=0.25)
        report = communication(s, ((0.0, 0.0, -1.25),), (0,))
        self.assertEqual(report.depth[0], 1)
        beyond = communication(s, ((0.0, 0.0, -1.2501),), (0,))
        self.assertIsNone(beyond.depth[0])


class WirelessTests(unittest.TestCase):
    def test_primary_vertical_and_power_variant(self):
        s = scene()
        value = snr(s, (0.0, 0.0, 7.0), (0.0, 0.0, 0.0))
        # Analytic r=0 reduction: theta=90 and path distance=7, evaluated
        # independently as power/noise difference 125 minus the dB loss.
        los = 1.0 / (1.0 + 9.61 * math.exp(-0.16 * (90.0 - 9.61)))
        expected = 125.0 - 20.0 * math.log10(4.0 * math.pi * 2.14e9 * 7.0 / 3e8) - los - 20.0 * (1.0 - los)
        self.assertAlmostEqual(value, expected, places=12)
        doubled = snr(scene(access_power=4.0), (0.0, 0.0, 7.0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(doubled - value, 10.0 * math.log10(2.0), places=12)

    def test_q_cancellation_and_signed_height(self):
        upper = snr(scene(), (100.0, 0.0, 200.0), (0.0, 0.0, 0.0))
        changed_q = snr(scene(Q=1), (100.0, 0.0, 200.0), (0.0, 0.0, 0.0))
        lower = snr(scene(), (100.0, 0.0, -200.0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(upper, changed_q, places=12)
        self.assertGreater(upper, lower)

    def test_zero_slant_and_nonfinite_are_errors(self):
        with self.assertRaises(NumericalFailure):
            snr(scene(), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        with self.assertRaises(NumericalFailure):
            snr(scene(), (1e308, 0.0, 7.0), (0.0, 0.0, 0.0))
        with self.assertRaises(NumericalFailure):
            snr(scene(los_a=1e308, los_b=1e-308), (0.0, 0.0, 7.0), (0.0, 0.0, 0.0))

    def test_matrix_uses_enabled_order_and_keeps_disconnected_columns(self):
        s = scene(m=2, users=((0.0, 0.0, 0.0), (100.0, 0.0, 0.0)))
        p = ((0.0, 0.0, 7.0), (18000.0, 0.0, 7.0))
        matrix = snr_matrix(s, p, (1, 0))
        self.assertEqual(len(matrix), 2)
        self.assertEqual(matrix[0][0], snr(s, p[1], s.users[0]))
        self.assertEqual(matrix[0][1], snr(s, p[0], s.users[0]))


class AssociationTests(unittest.TestCase):
    def test_all_three_user_two_uav_qualification_patterns_against_enumeration(self):
        for bits in product((False, True), repeat=6):
            matrix = tuple(tuple(bits[2 * j:2 * j + 2]) for j in range(3))
            for depths in product((1, 2), repeat=2):
                for capacity in (1, 2):
                    with self.subTest(matrix=matrix, depths=depths, capacity=capacity):
                        result = associate(matrix, depths, capacity)
                        self.assertEqual((result.K, result.J), exhaustive_association(matrix, depths, capacity))
                        self.assertEqual(result.K, sum(v is not None for v in result.assignment))
                        self.assertTrue(all(load <= capacity for load in result.loads.values()))

    def test_three_uav_reassociation_cases_against_enumeration(self):
        matrices = (
            ((True, True, False), (True, False, False), (False, True, True), (False, False, True)),
            ((True, True, True),) * 4,
            ((False, False, False), (False, True, True), (True, False, True), (True, True, False)),
        )
        for matrix in matrices:
            for depths in ((1, 2, 3), (3, 1, 2), (2, 2, 2)):
                for capacity in (1, 2):
                    result = associate(matrix, depths, capacity)
                    self.assertEqual((result.K, result.J), exhaustive_association(matrix, depths, capacity))

    def test_global_cardinality_precedes_hops(self):
        # User 1 must use the cheap UAV; user 0 can be moved to the expensive one.
        result = associate(((True, True), (True, False)), (1, 10), 1, slots=(7, 3))
        self.assertEqual((result.K, result.J), (2, 13))
        self.assertEqual(result.assignment, (3, 7))
        self.assertEqual(result.y, ((0, 3), (1, 7)))

    def test_canonical_zero_reduced_cost_reversal(self):
        result = associate(((True, True), (True, True)), (1, 1), 1)
        # Hand-enumerated canonical paths. On round two, node 4 beats node 5;
        # its reverse arc reassigns user 0. A final-assignment tie rule differs.
        self.assertEqual(result.augmentation_paths, ((0, 2, 4, 1), (0, 3, 4, 2, 5, 1)))
        self.assertEqual(result.assignment, (1, 0))
        self.assertEqual((result.K, result.J), (2, 4))
        json.dumps(result.to_dict(), allow_nan=False)

    def test_zero_users_or_zero_valid_uavs(self):
        result = associate(((), ()), (), 32)
        self.assertEqual((result.K, result.J, result.mean_hops), (0, 0, None))
        self.assertEqual(result.assignment, (None, None))
        self.assertEqual(result.augmentation_paths, ())
        self.assertEqual(associate((), (1, 2), 32).K, 0)

    def test_integer_costs_and_capacities_are_not_float_rounded(self):
        large = 10**40
        result = associate(((True,), (True,)), (large,), large)
        self.assertEqual(result.K, 2)
        self.assertEqual(result.J, 2 * (large + 1))

    def test_complete_canonical_labels_match_simple_path_enumeration(self):
        cases = (
            (6, ((0, 2, 0), (0, 3, 0), (2, 4, 0), (4, 3, 0), (3, 4, 0), (4, 1, 1), (3, 1, 1), (1, 5, 2))),
            (5, ((0, 1, 1), (0, 2, 0), (2, 3, 2), (1, 3, 1), (3, 4, 0))),
            (6, ((0, 4, 0), (0, 2, 0), (2, 3, 0), (3, 4, 0), (4, 3, 0), (3, 1, 0), (1, 5, 1))),
        )
        for n, edges in cases:
            graph = _ResidualNetwork(n)
            for u, v, cost in edges:
                graph.add(u, v, 1, cost)
            distances, paths, _ = _shortest_paths(graph, [0] * n)
            expected = enumerate_simple_labels(n, edges)
            actual = [None if distances[i] is None else (distances[i], paths[i]) for i in range(n)]
            self.assertEqual(actual, expected)

    def test_reduced_cost_check_ignores_only_unreachable_tails(self):
        graph = _ResidualNetwork(4)
        graph.add(0, 2, 1, 0)
        graph.add(3, 2, 1, -1)
        distances, _, _ = _shortest_paths(graph, [0] * 4)
        self.assertIsNone(distances[3])
        graph.add(0, 3, 1, 0)
        with self.assertRaises(FlowFailure):
            _shortest_paths(graph, [0] * 4)


class BottleneckTests(unittest.TestCase):
    def test_previous_layer_is_not_updated_in_place(self):
        p = ((1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0))
        one = bottleneck_feedback(scene(H=1), p, (0, 1, 2))
        two = bottleneck_feedback(scene(H=2), p, (0, 1, 2))
        self.assertEqual(one.labels, {0: 1.0, 1: 2.0, 2: 3.0})
        self.assertEqual(two.labels, {0: 1.0, 1: 1.0, 2: 2.0})
        self.assertEqual(one.values[2], 2.0)
        self.assertEqual(one.relaxations, 12)
        self.assertEqual(two.relaxations, 24)

    def test_minimax_labels_match_all_short_simple_paths(self):
        p = ((1.0, 0.0, 0.0), (3.0, 0.0, 0.0), (7.0, 0.0, 0.0))
        points = ((0.0, 0.0, 0.0), *p)
        for H in (1, 2, 3):
            s = scene(H=H, Rc=2.0)
            report = communication(s, p, (0, 1, 2))
            result = bottleneck_feedback(s, p, (0, 1, 2), communication_report=report)
            expected = [math.inf] * len(points)
            stack = [(0, (0,), 0.0)]
            while stack:
                current, path, worst = stack.pop()
                expected[current] = min(expected[current], worst)
                if len(path) - 1 == H:
                    continue
                for nxt in range(1, len(points)):
                    if nxt not in path:
                        distance = abs(points[current][0] - points[nxt][0])
                        stack.append((nxt, (*path, nxt), max(worst, distance)))
            self.assertEqual(result.labels, {i: expected[i + 1] for i in range(3)})
            for i in range(3):
                within = report.depth[i] is not None and report.depth[i] <= H
                self.assertEqual(result.values[i] == 0.0, within)

    def test_exact_threshold_and_different_layout_reuse(self):
        s = scene(m=1, H=1, tau_dist=0.25)
        p = ((1.25, 0.0, 0.0),)
        report = communication(s, p, (0,))
        result = bottleneck_feedback(s, p, (0,), communication_report=report)
        self.assertEqual(result.values, {0: 0.0})
        with self.assertRaises(ValueError):
            bottleneck_feedback(s, ((1.5, 0.0, 0.0),), (0,), communication_report=report)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_all_off_has_no_active_feedback(self):
        s = scene()
        result = bottleneck_feedback(s, ((0.0, 0.0, 7.0),) * 3, ())
        self.assertEqual((result.labels, result.values), ({}, {}))
        self.assertEqual(result.relaxations, 0)


if __name__ == "__main__":
    unittest.main()
