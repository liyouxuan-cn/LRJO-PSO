"""Fixed-input checks for PSO adapters, with original L3 receipt shapes."""

from collections import deque
from types import SimpleNamespace
import unittest

from uav_research.runtime import configure_single_thread
configure_single_thread()

import numpy as np

from baselines import pso_variants as adapters


def fixture_scene():
    return SimpleNamespace(m=1, users=range(20), root=(0.0, 0.0, 0.0),
                           hover_lower=(-4.0, -3.0, 5.0), hover_upper=(4.0, 3.0, 9.0))


def receipt_for_call(i):
    if i % 11 == 0:
        return {"status": "violation", "violation_feedback": {"values": [1, 0, 0, 0]}}
    return {"status": "feasible_G", "values": {"K": 1 + i % 19, "E": 4, "h_bar": 2}}


class ExternalPsoChecks(unittest.TestCase):
    def short_run(self, method, limit, receipt=receipt_for_call):
        calls = []
        scene = fixture_scene()

        def submit(enabled, positions, purpose):
            self.assertLess(len(calls), limit)
            self.assertEqual(len(positions), scene.m)
            self.assertTrue(all(type(bit) is int and bit in (0, 1) for bit in enabled))
            for bit, xyz in zip(enabled, positions, strict=True):
                if bit:
                    self.assertTrue(all(lo <= value <= hi for lo, value, hi in
                                        zip(scene.hover_lower, xyz, scene.hover_upper, strict=True)))
                else:
                    self.assertEqual(tuple(xyz), scene.root)
            calls.append((enabled, positions, purpose))
            return receipt(len(calls))

        metadata = adapters.run(method, scene, 77, submit, lambda: limit - len(calls), lambda: None)
        return calls, metadata

    def test_first_iw_pso_move_uses_previous_generation_best(self):
        def initial_leader(i):
            return {"status": "feasible_G", "values": {"K": 19 if i == 3 else 2, "E": 4, "h_bar": 2}}

        calls, _ = self.short_run("iw-pso", 42, initial_leader)
        rng = np.random.Generator(np.random.PCG64(77))
        lower = np.array([0, -4, -3, 5])
        upper = np.array([1, 4, 3, 9])
        x = lower + (upper - lower) * rng.random((40, 4))
        for i in range(2):
            _, social = rng.random(2)
            expected = np.clip(x[i] + 1.7 * social * (x[2] - x[i]), lower, upper)
            enabled = int(expected[0] >= 0.5)
            self.assertEqual(calls[40 + i][0], [enabled])
            np.testing.assert_allclose(calls[40 + i][1][0], expected[1:] if enabled else [0, 0, 0])

    def test_liu_shared_tournament_uses_global_indices_and_original_tie(self):
        positions = np.arange(10).reshape(5, 2)
        scores = [(0, 9), (0, 2), (0, 6), (0, 2), (1, 1)]
        guides = adapters._sampled_guide(positions, scores, 3, 1)
        np.testing.assert_array_equal(guides, positions[[3, 1, 3, 3, 3]])
        calls, metadata = self.short_run("liu-mpso", 500)
        replacements = [i for i, row in enumerate(calls, start=1) if row[2] == "liumpso_tail_replacement"]
        self.assertEqual(replacements, [101, 152, 203, 254, 305, 356, 407, 458])
        self.assertEqual(metadata["final_partial_count"], 42)

    def test_liu_first_move_matches_adaptive_formula(self):
        def fixed_leader(i):
            return {"status": "feasible_G", "values": {"K": 20 if i == 3 else 2, "E": 4, "h_bar": 2}}

        calls, _ = self.short_run("liu-mpso", 51, fixed_leader)
        rng = np.random.Generator(np.random.PCG64(77))
        lower = np.array([0, -4, -3, 5])
        upper = np.array([1, 4, 3, 9])
        span = upper - lower
        positions = lower + span * rng.random((50, 4))
        logistic_seed = rng.random()
        velocity = rng.uniform(-span / 2, span / 2, positions.shape)
        inertia = 0.4 * (4 * logistic_seed * (1 - logistic_seed)) + 0.5
        sample = rng.choice(50, 2, replace=False)
        attraction = positions[2] - positions[0] if 2 in sample else 0
        cognitive = rng.random(positions.shape)[0]
        social = rng.random(positions.shape)[0]
        step = np.clip(inertia * velocity[0] + 2 * cognitive * attraction
                       + 2 * social * (positions.mean(axis=0) - positions[0]), -span / 2, span / 2)
        expected = np.clip(inertia * positions[0] + (1 - inertia) * step + positions[2], lower, upper)
        self.assertEqual(calls[50][0], [1])
        np.testing.assert_allclose(calls[50][1][0], expected[1:])

    def test_afmpso_uses_oldest_winner_once_before_evicting_it(self):
        memory = deque([((0, 1), np.array([10.0]))] +
                       [((0, 5), np.array([float(i)])) for i in range(24)], maxlen=25)
        chosen = adapters._forgetting_guide(memory, np.array([99.0]), (0, 3))
        np.testing.assert_array_equal(chosen, [10.0])
        self.assertEqual(len(memory), 25)
        self.assertEqual(memory[0][0], (0, 5))
        chosen_next = adapters._forgetting_guide(memory, np.array([98.0]), (0, 4))
        np.testing.assert_array_equal(chosen_next, [99.0])

    def test_afmpso_first_move_uses_whole_population_centroid_and_native_bounds(self):
        def fixed_leader(i):
            return {"status": "feasible_G", "values": {"K": 20 if i == 3 else 2, "E": 4, "h_bar": 2}}

        calls, _ = self.short_run("afmpso", 44, fixed_leader)
        rng = np.random.Generator(np.random.PCG64(77))
        lower = np.array([0, -4, -3, 5])
        upper = np.array([1, 4, 3, 9])
        span = upper - lower
        positions = lower + span * rng.random((40, 4))
        velocity = rng.uniform(-1, 1, positions.shape) * span / 200
        active_moves = 0
        for i in range(4):
            _, social, elite = rng.random(3)
            raw = (positions[i] + 2 * velocity[i] + 2 * social * (positions[2] - positions[i])
                   + elite * (positions.mean(axis=0) - positions[i]))
            low_draw, high_draw = rng.random(2)
            expected = np.where(raw < lower, lower + low_draw * span, raw)
            expected = np.where(raw > upper, lower + high_draw * span, expected)
            enabled = int(expected[0] >= 0.5)
            self.assertEqual(calls[40 + i][0], [enabled])
            np.testing.assert_allclose(calls[40 + i][1][0], expected[1:] if enabled else [0, 0, 0])
            active_moves += enabled
        self.assertGreater(active_moves, 0)

    def test_sao_reference_factors_and_both_second_phase_moves(self):
        self.assertAlmostEqual(adapters._cubic_step(0.5), 0.97125)
        contraction, inertia, speed, melting = adapters._sao_factors(0)
        self.assertAlmostEqual(contraction, 2 / (2 + np.log10(4)))
        self.assertAlmostEqual(inertia, 0.6)
        self.assertAlmostEqual(speed, 1.0)
        self.assertAlmostEqual(melting, 0.35)
        calls, metadata = self.short_run("sao-mpso", 500)
        self.assertEqual(metadata["melting_batches_completed"], 1)
        self.assertEqual([row[2] for row in calls[465:]], ["sao_melt"] * 30 + ["search"] * 5)
        self.assertGreater(metadata["native_moves_completed"]["sao-melt-snow"], 0)
        self.assertGreater(metadata["native_moves_completed"]["sao-melt-velocity"], 0)
        self.assertEqual(metadata["final_partial_count"], 5)

    def test_exact_500_for_every_adapter_without_l3(self):
        expected = {"iw-pso": (40, 11, 20), "liu-mpso": (50, 8, 42),
                    "afmpso": (40, 11, 20), "sao-mpso": (30, 15, 5)}
        for method, (initial, completed, tail) in expected.items():
            with self.subTest(method=method):
                calls, metadata = self.short_run(method, 500)
                self.assertEqual(len(calls), 500)
                self.assertEqual(sum(row[2] == "initialization" for row in calls), initial)
                self.assertEqual(metadata["completed_rounds"], completed)
                self.assertEqual(metadata["final_partial_count"], tail)

    def test_propagates_public_stop_before_further_submission(self):
        class PublicStop(Exception):
            pass

        for method in adapters.CONFIGURATIONS:
            with self.subTest(method=method), self.assertRaises(PublicStop):
                def stop():
                    raise PublicStop()

                adapters.run(method, fixture_scene(), 77, lambda *_: self.fail("submitted after stop"),
                             lambda: 500, stop)

    def test_optional_progress_fn_for_wall_clock_mode(self):
        scene = fixture_scene()
        for method in ("iw-pso", "liu-mpso", "sao-mpso", "afmpso"):
            with self.subTest(method=method):
                calls = []

                def submit(enabled, positions, purpose):
                    calls.append((enabled, positions, purpose))
                    return receipt_for_call(len(calls))

                adapters.run(method, scene, 77, submit, lambda: 70 - len(calls), lambda: None,
                             progress_fn=lambda: min(1.0, len(calls) / 70.0))
                self.assertEqual(len(calls), 70)
