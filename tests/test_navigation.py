"""Tiny full graphs and independent analytic/enumerated navigation checks."""

import math
from types import SimpleNamespace
import unittest

from uav_research.runtime import configure_single_thread
configure_single_thread()

import numpy as np
from scipy.sparse import csr_matrix

from uav_research.navigation import Navigation, dijkstra_canonical, make_axis, nearest_axis_index


def box(lower, upper):
    return SimpleNamespace(lower=lower, upper=upper, kind="nfz")


def scene(**changes):
    values = dict(
        bounds=(0.0, 1.0, 0.0, 1.0), z_min=1.0, z_max=2.0,
        launch=(0.0, 0.0, 0.0), root=(0.0, 0.0, 0.5), obstacles=(),
        delta=1.0, tau_geom=1e-9, alpha_h=1.0, alpha_up=2.0,
        alpha_down=1.0, Rc=2000.0,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def all_simple_path_costs(adjacency, target):
    """Independent exponential reference, intentionally restricted to four nodes."""
    answers = []

    def visit(node, path, total):
        if node == target:
            answers.append((total, tuple(path)))
            return
        for next_node, cost in adjacency.get(node, ()):
            if next_node not in path:
                visit(next_node, path + [next_node], total + cost)

    visit(0, [0], 0.0)
    return answers


class NavigationTests(unittest.TestCase):
    def test_actual_axis_short_final_cell_and_tie(self):
        axis = make_axis(7, 1000, 100)
        np.testing.assert_array_equal(axis, [7, 107, 207, 307, 407, 507, 607, 707, 807, 907, 1000])
        self.assertEqual(nearest_axis_index(axis, 955), 10)
        self.assertEqual(nearest_axis_index(axis, 953.5), 9)
        aligned = make_axis(0.0, 0.3, 0.1)
        self.assertEqual(len(aligned), 4)
        self.assertEqual(aligned[-1], 0.3)
        np.testing.assert_array_equal(make_axis(2, 2, 100), [2])

    def test_full_tiny_graph_has_all_neighbours_and_all_source_edges(self):
        nav = Navigation(scene(), evaluation_identity="tiny-v1")
        self.assertEqual(nav.points.shape, (9, 3))
        self.assertEqual(nav.graph.nnz, 8 * 7 + 8)
        self.assertEqual(nav.graph[0].nnz, 8)
        self.assertEqual(nav.graph[:, 0].nnz, 0)
        expected_points = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (1.0, 2.0)]
        for node, point in enumerate(expected_points, 1):
            self.assertEqual(nav.node_point(node), point)
            self.assertEqual(nav.distances[node], math.sqrt(point[0] ** 2 + point[1] ** 2) + 2 * point[2])
        self.assertFalse(nav.points.flags.writeable)
        self.assertFalse(nav.distances.flags.writeable)

    def test_source_edges_have_no_backhaul_radius_cutoff(self):
        nav = Navigation(scene(bounds=(0.0, 5000.0, 0.0, 1.0), delta=5000.0))
        node = int(nav.node_ids[1, 0, 0])
        self.assertGreater(nav.node_point(node)[0], nav.scene.Rc)
        self.assertEqual(nav.graph[0, node], 5002.0)

    def test_dijkstra_matches_independent_simple_path_enumeration_and_parent_tie(self):
        adjacency = {0: [(1, 2.0), (2, 1.0), (3, 5.0)], 1: [(3, 1.0)], 2: [(1, 1.0), (3, 2.0)]}
        rows, columns, values = [], [], []
        for source, edges in adjacency.items():
            for target, cost in edges:
                rows.append(source)
                columns.append(target)
                values.append(cost)
        graph = csr_matrix((values, (rows, columns)), shape=(4, 4))
        labels, predecessor = dijkstra_canonical(graph)
        for node in range(4):
            paths = all_simple_path_costs(adjacency, node)
            self.assertEqual(labels[node], min(cost for cost, _ in paths))
        self.assertEqual(list(predecessor), [-1, 0, 0, 1])

    def test_dijkstra_rejects_lost_positive_increment(self):
        graph = csr_matrix(([1e20, 1.0], ([0, 1], [1, 2])), shape=(3, 3))
        with self.assertRaises(ArithmeticError):
            dijkstra_canonical(graph)

    def test_direct_endpoint_certificate_and_grid_node_still_query_all(self):
        nav = Navigation(scene(), evaluation_identity="tiny-v1")
        result = nav.query((0, 0, 2), "tiny-v1")
        self.assertEqual(result["verdict"], "reachable")
        self.assertEqual(result["cost"], 4.0)
        self.assertEqual(len(result["grid_candidates"]), 8)
        self.assertEqual(result["connector"], 0)
        self.assertEqual(result["path_cert"], {
            "polyline": [0], "prefix": [0.0], "final_segment": [0, [0.0, 0.0, 2.0]],
            "total": 4.0, "conn_node": 0, "direct_root": True,
        })
        self.assertEqual(result["cost"], nav.distances[int(nav.node_ids[0, 0, 1])])
        with self.assertRaises(ValueError):
            nav.query((0, 0, 2), "wrong-identity")

    def test_boundary_neighbourhood_is_not_filled_from_farther_nodes(self):
        nav = Navigation(scene(bounds=(0, 3, 0, 3), z_max=4))
        result = nav.query((0, 0, 1))
        self.assertEqual(result["center_index"], [0, 0, 0])
        self.assertEqual(len(result["grid_candidates"]), 8)
        self.assertEqual([r["index"] for r in result["grid_candidates"]],
                         [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])

    def test_illegal_center_is_located_before_filtering(self):
        nav = Navigation(scene(bounds=(0, 2, 0, 2), obstacles=(box((0.9, 0.9, 0), (1.1, 1.1, 1.1)),)))
        result = nav.query((1.2, 1.0, 1.0))
        self.assertTrue(result["hover_ok"])
        self.assertEqual(result["center_index"], [1, 1, 0])
        center = next(r for r in result["grid_candidates"] if r["index"] == [1, 1, 0])
        self.assertFalse(center["legal"])
        self.assertIsNone(center["node_id"])
        self.assertIsNone(center["graph_reachable"])
        self.assertIsNone(center["segment_clear"])

    def test_empty_legal_grid_still_checks_source(self):
        columns = tuple(box((x0, y0, 0), (x1, y1, 2))
                        for x0, x1 in ((0, 0.1), (0.9, 1))
                        for y0, y1 in ((0, 0.1), (0.9, 1)))
        nav = Navigation(scene(launch=(0.5, 0.5, 0), obstacles=columns))
        self.assertEqual(len(nav.points), 1)
        result = nav.query((0.5, 0.5, 1.5))
        self.assertTrue(result["reachable"])
        self.assertTrue(result["direct_source"]["segment_clear"])
        self.assertEqual(result["cost"], 3.0)
        self.assertTrue(all(not r["legal"] for r in result["grid_candidates"]))

    def test_completed_unreachable_and_hover_invalid_are_distinct(self):
        columns = tuple(box((x0, y0, 0), (x1, y1, 2))
                        for x0, x1 in ((0, 0.1), (0.9, 1))
                        for y0, y1 in ((0, 0.1), (0.9, 1)))
        wall = box((0.45, 0.3, 0), (0.55, 0.7, 2))
        nav = Navigation(scene(launch=(0.25, 0.5, 0), obstacles=columns + (wall,)))
        unreachable = nav.query((0.75, 0.5, 1.5))
        self.assertEqual(unreachable["verdict"], "unreachable")
        self.assertIs(unreachable["reachable"], False)
        self.assertIsNone(unreachable["E_vis"])
        self.assertIsNone(unreachable["path_cert"])
        self.assertFalse(unreachable["direct_source"]["segment_clear"])
        invalid = nav.query((0.5, 0.5, 1.5))
        self.assertEqual(invalid["verdict"], "hover_invalid")
        self.assertIsNone(invalid["reachable"])
        self.assertIsNone(invalid["direct_source"])
        self.assertEqual(invalid["grid_candidates"], [])

    def test_reachable_prefix_does_not_legalize_blocked_last_segment(self):
        nav = Navigation(scene(bounds=(0, 4, 0, 4), obstacles=(box((2.4, 1.5, 0), (2.6, 2.5, 2)),)))
        result = nav.query((3, 2, 1))
        candidate = next(r for r in result["grid_candidates"] if r["index"] == [2, 2, 0])
        self.assertTrue(candidate["legal"])
        self.assertTrue(candidate["graph_reachable"])
        self.assertFalse(candidate["segment_clear"])
        self.assertIsNone(candidate["total_cost"])
        admissible = [(r["total_cost"], r["node_id"]) for r in result["grid_candidates"] if r["total_cost"] is not None]
        self.assertTrue(admissible)
        self.assertEqual((result["cost"], result["connector"]), min(admissible))
        certificate = result["path_cert"]
        self.assertEqual(certificate["polyline"][0], 0)
        self.assertEqual(certificate["polyline"][-1], certificate["conn_node"])
        self.assertEqual(certificate["prefix"], [float(nav.distances[n]) for n in certificate["polyline"]])

    def test_accepted_tolerance_endpoint_is_not_clipped(self):
        world = scene(tau_geom=0.125)
        nav = Navigation(world)
        point = (-0.125, 0.5, 1.0)
        result = nav.query(point)
        self.assertTrue(result["reachable"])
        self.assertEqual(result["path_cert"]["final_segment"][1], list(point))

    def test_cancellation_does_not_return_partial_minimum(self):
        nav = Navigation(scene())
        calls = 0

        def stop():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise TimeoutError("test budget exhausted")

        with self.assertRaises(TimeoutError):
            nav.query((0.5, 0.5, 1.5), check_budget=stop)

    def test_static_backup_cursor_raw_first_deduplicates_and_preserves_pages(self):
        nav = Navigation(scene(), evaluation_identity="tiny-v1")
        cursor = nav.backup_cursor((0, 0, 1), "raw-1", 4, "tiny-v1")
        self.assertEqual(len(cursor), 8)
        empty_page = cursor.read(0)
        self.assertFalse(empty_page["end_of_catalog"])
        first = cursor.read(1)
        self.assertEqual(first["items"][0]["source"], "raw")
        self.assertEqual(first["next_cursor"], 1)
        saved = cursor.next_rank
        second = cursor.read(2)
        cursor.restore(saved)
        self.assertEqual(cursor.read(2), second)
        remaining = cursor.read(100)
        self.assertTrue(remaining["end_of_catalog"])
        all_items = first["items"] + second["items"] + remaining["items"]
        self.assertEqual(len({tuple(item["point"]) for item in all_items}), 8)
        expected = sorted(
            (math.sqrt(x * x + y * y + (z - 1) * (z - 1)), node)
            for node, (x, y, z) in enumerate(nav.points)
            if node > 0 and (x, y, z) != (0, 0, 1)
        )
        self.assertEqual([item["node_id"] for item in all_items[1:]], [node for _, node in expected])
        self.assertTrue(all(item["path_report"]["reachable"] for item in all_items))

    def test_cancelled_backup_page_does_not_consume_unreturned_points(self):
        nav = Navigation(scene())
        cursor = nav.backup_cursor((0, 0, 1))
        calls = 0

        def stop():
            nonlocal calls
            calls += 1
            if calls == 4:
                raise TimeoutError("test page budget exhausted")

        with self.assertRaises(TimeoutError):
            cursor.read(2, check_budget=stop)
        self.assertEqual(cursor.next_rank, 0)
        self.assertEqual(cursor.read(1)["items"][0]["source"], "raw")


if __name__ == "__main__":
    unittest.main()
