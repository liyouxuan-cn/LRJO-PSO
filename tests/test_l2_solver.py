"""Native Clarabel small analytical checks, not formal repair experiments."""
from copy import deepcopy
import json
import math
from unittest.mock import patch
import unittest

from uav_research.runtime import configure_single_thread
configure_single_thread()
from uav_research.evaluator import Evaluator, physical_ok
from uav_research.model import Scene, Box
from uav_research.l2_solver import (assemble_problem, diagnose_problem,
    infeasibility_evidence, map_status, postcheck_problem, problem_identity,
    solve_problem, SolverError, SolverPause)


def micro(m=1, **extra):
    args = dict(bounds=(-100.,100.,-100.,100.), z_max=100., m=m)
    args.update(extra)
    return Scene(**args)


def problem(scene, positions, group=None, blocks=None, u=None, protected=None):
    return {"group": group if group is not None else list(range(scene.m)),
            "raw_positions": deepcopy(positions), "current_positions": deepcopy(positions),
            "u": [1]*scene.m if u is None else u, "protected": protected or [],
            "bounds": [[lo-scene.tau_geom,hi+scene.tau_geom]
                       for lo,hi in zip(scene.hover_lower,scene.hover_upper)],
            "blocks": blocks or []}


def edge(scene, child, parent=-1):
    return {"kind":"communication", "label":["parent",child,parent],
            "child":child,"parent":parent,"radius":scene.Rc+scene.tau_dist}


def separation(scene, i, j, direction):
    return {"kind":"separation","label":["sep",i,j],"i":i,"j":j,
            "direction":direction,"minimum":scene.d_safe-scene.tau_dist}


def face(scene, slot, box_id, axis, side):
    box=scene.obstacles[box_id]
    value=math.nextafter(box.lower[axis]-scene.tau_geom,-math.inf) if side<0 else (
        math.nextafter(box.upper[axis]+scene.tau_geom,math.inf))
    return {"kind":"face","label":["face",slot,box_id],"slot":slot,
            "axis":axis,"side":side,"threshold":value}


def fixed(slot, point):
    return {"kind":"fixed","label":["fixed",slot,"test-point"],"slot":slot,"point":point}


class LocalSolverChecks(unittest.TestCase):
    def test_native_joint_two_point_minimum_displacement(self):
        scene=micro(m=2)
        p=problem(scene,[[0.,0.,20.],[0.,0.,20.]],blocks=[
            separation(scene,0,1,[1.,0.,0.]),edge(scene,0),edge(scene,1)])
        result=solve_problem(scene,p)
        self.assertEqual(result["status"],"LOCAL_SOLVED",result)
        expected=(scene.d_safe-scene.tau_dist)/2
        self.assertAlmostEqual(result["positions"][0][0],expected,places=5)
        self.assertAlmostEqual(result["positions"][1][0],-expected,places=5)
        self.assertAlmostEqual(result["squared_displacement"],2*expected**2,places=4)
        self.assertEqual(result["solver_calls"],1)
        receipt=Evaluator(scene).evaluate(p['u'],result['positions'],scene.meta(0))
        self.assertTrue(physical_ok(receipt))
        self.assertFalse(result["postcheck"]["paths_checked"])

    def test_true_soc_projection_not_axiswise_box(self):
        scene=micro(Rc=40.)
        raw=[60.,60.,6.]
        p=problem(scene,[raw],blocks=[edge(scene,0)])
        result=solve_problem(scene,p)
        self.assertEqual(result['status'],'LOCAL_SOLVED',result)
        # z is constrained to >=7-tau; x=y by symmetry and boundary radius.
        height=scene.z_min-scene.tau_geom-scene.root[2]
        expected=math.sqrt(((scene.Rc+scene.tau_dist)**2-height**2)/2)
        self.assertAlmostEqual(result['positions'][0][0],expected,places=4)
        self.assertAlmostEqual(result['positions'][0][1],expected,places=4)
        self.assertLess(result['positions'][0][0],scene.Rc)

    def test_domain_projection_and_external_latent_unchanged(self):
        scene=micro(m=2)
        p=problem(scene,[[-110.,0.,20.],[-0.,12.,34.]],group=[0],u=[1,0],blocks=[edge(scene,0)])
        result=solve_problem(scene,p)
        self.assertEqual(result['status'],'LOCAL_SOLVED',result)
        self.assertAlmostEqual(result['positions'][0][0],-100.-scene.tau_geom,places=5)
        self.assertEqual([float(x).hex() for x in result['positions'][1]],
                         [float(x).hex() for x in p['current_positions'][1]])

    def test_all_fixed_bypasses_solver_and_restores_exact_point(self):
        scene=micro()
        point=[-0.,0.,7.]
        p=problem(scene,[[10.,10.,20.]],blocks=[edge(scene,0),fixed(0,point)])
        starts=[]
        with patch('clarabel.DefaultSolver',side_effect=AssertionError('must not solve')):
            result=solve_problem(scene,p,on_start=lambda:starts.append(1))
        self.assertEqual(result['status'],'LOCAL_SOLVED',result)
        self.assertEqual(result['solver_calls'],0)
        self.assertEqual(starts,[])
        self.assertEqual([v.hex() for v in result['positions'][0]],[v.hex() for v in point])

    def test_fixed_point_keeps_every_other_constraint(self):
        scene=micro(m=2)
        p=problem(scene,[[0.,0.,20.],[0.,0.,20.]],blocks=[
            separation(scene,0,1,[1.,0.,0.]),edge(scene,0),edge(scene,1),
            fixed(0,[0.,0.,20.]),fixed(1,[0.,0.,20.])])
        result=solve_problem(scene,p)
        self.assertEqual(result['status'],'LOCAL_REJECTED')
        self.assertEqual(result['solver_calls'],0)
        self.assertTrue(any(x['kind']=='actual_separation' for x in result['postcheck']['failures']))

    def test_selected_obstacle_face_is_outside_closed_exclusion_band(self):
        scene=micro(root=(-50,-50,6),launch=(-50,-50,0),users=((-50,-50,0),),
                    obstacles=(Box((-2,-2,0),(2,2,40)),))
        p=problem(scene,[[0.,0.,20.]],blocks=[face(scene,0,0,0,1),edge(scene,0)])
        result=solve_problem(scene,p)
        self.assertEqual(result['status'],'LOCAL_SOLVED',result)
        self.assertGreater(result['positions'][0][0],2+scene.tau_geom)
        self.assertAlmostEqual(result['positions'][0][0],2+scene.tau_geom,places=5)

    def test_true_infeasibility_has_original_matrix_certificate(self):
        scene=micro(bounds=(0,10,0,10),z_max=8,m=2,Rc=40.)
        p=problem(scene,[[4.,4.,7.5],[4.,4.,7.5]],blocks=[
            separation(scene,0,1,[1.,0.,0.]),edge(scene,0),edge(scene,1)])
        result=solve_problem(scene,p)
        self.assertEqual(result['raw_status'],'PrimalInfeasible',result)
        self.assertEqual(result['status'],'LOCAL_INFEASIBLE',result)
        proof=result['infeasibility_evidence']
        self.assertTrue(proof['trusted'])
        self.assertLess(proof['b_dot_ray'],0)
        self.assertIsNone(result['positions'])
        self.assertEqual(proof['assembly_identity'],problem_identity(p))
        json.dumps(result,allow_nan=False)

    def test_native_infeasible_without_sufficient_ray_evidence_is_no_result(self):
        scene=micro(bounds=(0,10,0,10),z_max=8,m=2)
        p=problem(scene,[[4.,4.,7.5],[4.,4.,7.5]],blocks=[
            separation(scene,0,1,[1.,0.,0.]),edge(scene,0),edge(scene,1)])
        result=solve_problem(scene,p)
        self.assertEqual(result['raw_status'],'PrimalInfeasible')
        self.assertEqual(result['status'],'LOCAL_NO_RESULT')
        self.assertFalse(result['infeasibility_evidence']['trusted'])
        self.assertIsNone(result['positions'])

    def test_missing_and_invalid_infeasibility_evidence(self):
        scene=micro()
        a=assemble_problem(scene,problem(scene,[[0.,0.,20.]],blocks=[edge(scene,0)]))
        self.assertFalse(infeasibility_evidence(a,None)['trusted'])
        self.assertFalse(infeasibility_evidence(a,[0.]*len(a['b']))['trusted'])
        with self.assertRaises(SolverError):
            infeasibility_evidence(a,[float('nan')]*len(a['b']))

    def test_reused_preparation_keeps_matrices_results_and_paid_starts(self):
        scene = micro(m=2)
        raw = [[0., 0., 20.], [-0., 0., 20.]]
        blocks = [separation(scene, 0, 1, [1., 0., 0.]), edge(scene, 0), edge(scene, 1)]
        p = problem(scene, raw, blocks=blocks)
        all_fixed = problem(scene, raw, blocks=blocks + [fixed(0, raw[0]), fixed(1, raw[1])])
        tight = micro(bounds=(0, 10, 0, 10), z_max=8, m=2, Rc=40.)
        infeasible = problem(tight, [[4., 4., 7.5]] * 2, blocks=[
            separation(tight, 0, 1, [1., 0., 0.]), edge(tight, 0), edge(tight, 1)])
        for model, case, diagnostic in ((scene, p, False), (scene, p, True),
                                        (scene, all_fixed, False), (tight, infeasible, False)):
            with self.subTest(fixed=case is all_fixed, infeasible=case is infeasible, diagnostic=diagnostic):
                actual = assemble_problem(model, case, feasibility_only=diagnostic, _reuse_preparation=True)
                expected = assemble_problem(model, case, feasibility_only=diagnostic)
                for name in ("P", "A"):
                    for array in ("indptr", "indices", "data"):
                        self.assertEqual(getattr(actual[name], array).tobytes(), getattr(expected[name], array).tobytes())
                for name in ("q", "b"):
                    self.assertEqual(actual[name].tobytes(), expected[name].tobytes())
                actual_starts, expected_starts = [], []
                optimized = solve_problem(model, case, feasibility_only=diagnostic, reuse_preparation=True,
                                          on_start=lambda: actual_starts.append(1))
                baseline = solve_problem(model, case, feasibility_only=diagnostic,
                                         on_start=lambda: expected_starts.append(1))
                for key in ("wall_seconds", "cpu_seconds", "solver_seconds"):
                    optimized.pop(key, None)
                    baseline.pop(key, None)
                self.assertEqual(optimized, baseline)
                self.assertEqual(actual_starts, expected_starts)
        modified = assemble_problem(scene, p, _reuse_preparation=True)
        modified["P"].data[0] = 0.0
        self.assertEqual(assemble_problem(scene, p, _reuse_preparation=True)["P"].data[0], 2.0)

    def test_reused_preparation_preserves_missing_pairs_and_callback_revalidation(self):
        scene = micro(m=3)
        p = problem(scene, [[0., 0., 20.], [40., 0., 20.], [80., 0., 20.]], group=[0],
                    blocks=[separation(scene, 0, 1, [-1., 0., 0.]), edge(scene, 0)])
        self.assertEqual(solve_problem(scene, p, reuse_preparation=True)["status"], "ABNORMAL")
        p["blocks"].append(separation(scene, 0, 2, [-1., 0., 0.]))
        # JSON identity is unchanged when this list becomes a tuple. Field checks
        # still reject the invalid group container on return from a native solve.
        before = problem_identity(p)
        result = solve_problem(scene, p, reuse_preparation=True,
                               on_start=lambda: p.update(group=tuple(p["group"])))
        self.assertEqual(problem_identity(p), before)
        self.assertEqual((result["status"], result["solver_calls"]), ("ABNORMAL", 1))
        self.assertIn("Group must contain", result["reason"])

    def test_approved_status_mapping(self):
        for native in ['AlmostSolved','AlmostPrimalInfeasible','AlmostDualInfeasible','MaxTime',
                       'MaxIterations','InsufficientProgress']:
            self.assertEqual(map_status(native),'LOCAL_NO_RESULT')
        self.assertEqual(map_status('PrimalInfeasible'),'LOCAL_NO_RESULT')
        self.assertEqual(map_status('PrimalInfeasible',infeasibility_trusted=True),'LOCAL_INFEASIBLE')
        self.assertEqual(map_status('Solved',complete_finite=False),'ABNORMAL')
        for native in ['NumericalError','DualInfeasible','Unsolved','invented','CallbackTerminated']:
            self.assertEqual(map_status(native),'ABNORMAL')
        self.assertEqual(map_status('CallbackTerminated',callback_reason='budget'),'LOCAL_NO_RESULT')
        self.assertEqual(map_status('CallbackTerminated',callback_reason='user_pause'),'PAUSED')

    def test_exact_settings_and_actual_backend_saved(self):
        scene=micro()
        result=solve_problem(scene,problem(scene,[[0.,0.,20.]],blocks=[edge(scene,0)]),time_limit=3.)
        settings=result['settings']
        self.assertEqual(settings['time_limit'],3.)
        self.assertEqual(settings['max_iter'],200)
        self.assertEqual(settings['max_threads'],1)
        for name in ['tol_feas','tol_gap_abs','tol_gap_rel','tol_infeas_abs','tol_infeas_rel']:
            self.assertEqual(settings[name],1e-8)
        self.assertTrue(settings['equilibrate_enable'])
        self.assertEqual(result['backend']['threads'],1)
        self.assertTrue(result['backend']['name'])

    def test_budget_callback_discards_residual_positions(self):
        scene=micro()
        p=problem(scene,[[-110.,0.,20.]],blocks=[edge(scene,0)])
        checks=[]
        def check():
            checks.append(1)
            return len(checks)<2
        result=solve_problem(scene,p,budget_check=check)
        self.assertEqual(result['raw_status'],'CallbackTerminated',result)
        self.assertEqual(result['status'],'LOCAL_NO_RESULT')
        self.assertEqual(result['solver_calls'],1)
        self.assertIsNone(result['positions'])

    def test_episode_timeout_exception_is_a_normal_callback_stop(self):
        scene=micro()
        p=problem(scene,[[-110.,0.,20.]],blocks=[edge(scene,0)])
        calls=[]
        class LocalStop(TimeoutError): pass
        def check():
            calls.append(1)
            if len(calls)>1: raise LocalStop('protected reserve reached')
        result=solve_problem(scene,p,budget_check=check)
        self.assertEqual(result['status'],'LOCAL_NO_RESULT',result)
        self.assertEqual(result['raw_status'],'CallbackTerminated')
        self.assertEqual(result['solver_calls'],1)
        self.assertIsNone(result['positions'])

    def test_user_pause_remains_distinct_from_normal_budget(self):
        scene=micro()
        p=problem(scene,[[-110.,0.,20.]],blocks=[edge(scene,0)])
        calls=[]
        def check():
            calls.append(1)
            if len(calls)>1: raise SolverPause('user pause')
        result=solve_problem(scene,p,budget_check=check)
        self.assertEqual(result['status'],'PAUSED',result)
        self.assertEqual(result['solver_calls'],1)
        self.assertIsNone(result['positions'])

    def test_zero_time_does_not_start_solver(self):
        scene=micro()
        result=solve_problem(scene,problem(scene,[[0.,0.,20.]]),time_limit=0)
        self.assertEqual(result['status'],'LOCAL_NO_RESULT')
        self.assertEqual(result['solver_calls'],0)

    def test_missing_related_constraint_and_changed_domain_abnormal(self):
        scene=micro(m=2)
        p=problem(scene,[[0.,0.,20.],[0.,0.,20.]],blocks=[edge(scene,0),edge(scene,1)])
        self.assertEqual(solve_problem(scene,p)['status'],'ABNORMAL')
        p['blocks'].append(separation(scene,0,1,[1.,0.,0.]))
        p['bounds'][0][0]-=1e-6
        self.assertEqual(solve_problem(scene,p)['status'],'ABNORMAL')

    def test_full_graph_rechecks_protected_external_uav(self):
        scene=micro(m=2,Rc=40.)
        p=problem(scene,[[20.,0.,7.],[55.,0.,7.]],group=[0],protected=[1],blocks=[
            separation(scene,0,1,[-1.,0.,0.]),edge(scene,0)])
        # The selected root edge remains valid at x=-20, but external 1 loses
        # its route. The complete-graph postcheck must notice that loss.
        checks=postcheck_problem(scene,p,[[-20.,0.,7.],[55.,0.,7.]])
        self.assertFalse(checks['passed'])
        self.assertIn({'kind':'actual_communication','slot':1,'depth':None},checks['failures'])

    def test_finite_deletion_preserves_real_constraints_and_leaves_retry(self):
        # Two independent contradictory selected obstacle-face arrangements.
        scene=micro(Rc=40.,obstacles=(Box((-100,10,0),(10,100,90)),
                               Box((-10,10,0),(100,100,90))))
        p=problem(scene,[[0.,20.,20.]],blocks=[face(scene,0,0,0,1),face(scene,0,1,0,-1),edge(scene,0)])
        original=deepcopy(p)
        outcome=solve_problem(scene,p)
        self.assertEqual(outcome['status'],'LOCAL_INFEASIBLE',outcome)
        starts=[]
        hint=diagnose_problem(scene,p,outcome,remaining_calls=4,on_start=lambda:starts.append(1))
        self.assertEqual(p,original)
        self.assertLessEqual(hint['solver_calls'],3)
        self.assertEqual(hint['solver_calls'],len(starts))
        self.assertEqual(len(hint['attempts']),3)
        self.assertEqual(hint['remaining_labels'],[['face',0,0],['face',0,1]])
        for attempt in hint['attempts']:
            self.assertTrue(attempt['outcome']['diagnostic_only'])
            self.assertIsNone(attempt['outcome']['positions'])


if __name__=='__main__':
    unittest.main()
