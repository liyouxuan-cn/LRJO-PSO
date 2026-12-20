"""Analytic component checks; these are not generated research scenarios."""

import math
from types import SimpleNamespace
import unittest

from uav_research.geometry import (
    distance, finite_point, hover_legal, point_box_distance,
    segment_box_distance, segment_cost, segment_legal,
)


def box(lower=(0.0, 0.0, 0.0), upper=(1.0, 1.0, 1.0)):
    return SimpleNamespace(lower=lower, upper=upper, kind="entity")


def scene(**changes):
    values = dict(
        bounds=(0.0, 10.0, 0.0, 10.0), z_min=1.0, z_max=10.0,
        launch=(0.0, 0.0, 0.0), obstacles=(), tau_geom=0.125,
        alpha_h=1.0, alpha_up=1.2, alpha_down=0.8,
    )
    values.update(changes)
    return SimpleNamespace(**values)


class GeometryTests(unittest.TestCase):
    def test_distance_analytic_and_nonfinite_arithmetic(self):
        self.assertEqual(distance((0, 0, 0), (3, 4, 12)), 13.0)
        with self.assertRaises(ArithmeticError):
            distance((1e308, 0, 0), (-1e308, 0, 0))
        with self.assertRaises(ArithmeticError):
            distance((0, 0, 0), (1e200, 0, 0))

    def test_invalid_point_is_not_physical_violation(self):
        for point in ((1, 2), (True, 0, 0), (math.nan, 0, 0), (math.inf, 0, 0)):
            with self.subTest(point=point), self.assertRaises(ValueError):
                finite_point(point)

    def test_closed_point_box_distance(self):
        cube = box()
        for point in ((0.5, 0.5, 0.5), (0, 0.5, 0.5), (1, 1, 1)):
            self.assertEqual(point_box_distance(point, cube), 0.0)
        self.assertEqual(point_box_distance((4, 5, 1), cube), 5.0)

    def test_segment_crosses_or_touches_even_with_outside_endpoints(self):
        cube = box()
        self.assertEqual(segment_box_distance((-1, 0.5, 0.5), (2, 0.5, 0.5), cube), 0.0)
        self.assertEqual(segment_box_distance((-1, 1, 0.5), (2, 1, 0.5), cube), 0.0)
        self.assertEqual(segment_box_distance((-1, 2, 0.5), (0, 1, 0.5), cube), 0.0)

    def test_segment_stationary_minimum_has_independent_projection_answer(self):
        # x+y=3 is closest to corner (1,1) at (1.5,1.5), distance 1/sqrt(2).
        result = segment_box_distance((0, 3, 0.5), (3, 0, 0.5), box())
        self.assertEqual(result, math.sqrt(0.5))
        # Entire x traversal above the upper y face, constant minimum distance 1.
        self.assertEqual(segment_box_distance((-1, 2, 0.5), (2, 2, 0.5), box()), 1.0)

    def test_zero_length_segment_and_parallel_axis(self):
        self.assertEqual(segment_box_distance((2, 2, 2), (2, 2, 2), box()), math.sqrt(3))
        self.assertEqual(segment_box_distance((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), box()), 0.0)
        self.assertEqual(segment_box_distance((3, 0, 0.5), (3, 1, 0.5), box()), 2.0)

    def test_hover_tolerance_directions(self):
        world = scene(obstacles=(box((3, 3, 1), (4, 4, 2)),))
        self.assertTrue(hover_legal(world, (-0.125, 2, 1)))
        self.assertFalse(hover_legal(world, (-0.25, 2, 1)))
        self.assertFalse(hover_legal(world, (4.125, 3.5, 1.5)))
        self.assertTrue(hover_legal(world, (4.25, 3.5, 1.5)))

    def test_obstacle_union_is_not_its_bounding_box(self):
        world = scene(obstacles=(box((1, 1, 0), (2, 2, 5)), box((4, 1, 0), (5, 2, 5))))
        self.assertTrue(hover_legal(world, (3, 1.5, 2)))
        self.assertTrue(segment_legal(world, (3, 0, 0), (3, 3, 2)))

    def test_segment_clearance_and_extended_flight_box(self):
        world = scene(obstacles=(box((3, 3, 0), (4, 4, 5)),))
        self.assertFalse(segment_legal(world, (0, 3.5, 2), (8, 3.5, 2)))
        self.assertFalse(segment_legal(world, (0, 4.125, 2), (8, 4.125, 2)))
        self.assertTrue(segment_legal(world, (0, 4.25, 2), (8, 4.25, 2)))
        self.assertTrue(segment_legal(scene(), (0, 0, 0), (-0.125, 2, 1)))
        self.assertFalse(segment_legal(scene(), (0, 0, 0), (-0.25, 2, 1)))

    def test_directed_cost_analytic(self):
        world = scene()
        self.assertEqual(segment_cost(world, (0, 0, 1), (3, 4, 3)), 7.4)
        self.assertEqual(segment_cost(world, (3, 4, 3), (0, 0, 1)), 6.6)
        self.assertEqual(segment_cost(world, (1, 2, 3), (1, 2, 3)), 0.0)
        self.assertEqual(segment_cost(world, (0, 0, 0), (0, 0, 7)), 1.2 * 7)


if __name__ == "__main__":
    unittest.main()
