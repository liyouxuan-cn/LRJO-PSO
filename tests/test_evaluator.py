import copy
import dataclasses
import math
from pathlib import Path
import tempfile
import unittest

from uav_research.runtime import configure_single_thread
configure_single_thread()

from uav_research.model import Scene, Box, InputError, canonical_json
from uav_research.evaluator import Evaluator, RESULT_KEYS, physical_ok, validate_receipt


def micro(**kwargs):
    values=dict(bounds=(0,100,0,100),z_max=8,m=1)
    values.update(kwargs)
    return Scene(**values)


class EvaluationChecks(unittest.TestCase):
    def evaluate(self, s, u, p):
        return Evaluator(s).evaluate(u,p,s.meta(0))

    def test_direct_hand_calculation(self):
        s=micro()
        r=self.evaluate(s,[1],[(0,0,7)])
        self.assertEqual(r['status'],'feasible_G')
        self.assertEqual(r['values'],{'K':1,'E':9.4,'h_bar':2.})
        self.assertEqual(set(r),RESULT_KEYS)
        self.assertTrue(physical_ok(r))
        self.assertEqual(r['violation_feedback']['values'],[0.,0.,0.,0.])

    def test_far_user_k0_keeps_physical_eligibility(self):
        # Thin rectangular fixture keeps the specified 18 km user displacement;
        # it does not replace the main square-map input.
        s=micro(bounds=(0,18000,0,10),users=((18000,0,0),))
        r=self.evaluate(s,[1],[(0,0,7)])
        self.assertEqual(r['status'],'violation')
        self.assertEqual(r['values'],{'K':0,'E':9.4,'h_bar':None})
        self.assertTrue(physical_ok(r))
        self.assertGreater(r['violation_feedback']['values'][-1],0)
        self.assertEqual(r['zeta'],[])

    def test_all_off(self):
        s=micro(m=2)
        r=self.evaluate(s,[0,0],[(0,0,6),(500,500,-1)])
        self.assertEqual(r['status'],'violation')
        self.assertEqual(r['values'],{'K':0,'E':0.,'h_bar':None})
        self.assertEqual(r['uav_diag'],[None,None])
        self.assertEqual(r['violation_feedback']['values'],[0.]*7+[1.])
        self.assertTrue(physical_ok(r))

    def test_reversed_canonical_order_and_unused_capacity(self):
        s=micro(m=2)
        r=self.evaluate(s,[1,1],[(80,0,7),(0,0,7)])
        self.assertEqual(r['status'],'feasible_G',r['errors'])
        self.assertEqual(r['certificates']['flow']['enabled_order'],[1,0])
        self.assertEqual(r['values']['K'],1)
        self.assertEqual(sum(r['certificates']['flow']['loads'].values()),1)

    def test_separation_violation_still_computes_service(self):
        s=micro(m=2)
        r=self.evaluate(s,[1,1],[(0,0,7),(10,0,7)])
        self.assertEqual(r['status'],'violation')
        self.assertEqual(r['values']['K'],1)
        self.assertIsNotNone(r['values']['E'])
        self.assertEqual([x['class'] for x in r['zeta']],['separation_violation'])
        self.assertFalse(physical_ok(r))

    def test_hover_invalid_skips_path_but_not_diagnostic_network(self):
        s=micro()
        r=self.evaluate(s,[1],[(0,0,6)])
        self.assertEqual(r['status'],'violation')
        self.assertEqual(r['values']['K'],1)
        self.assertIsNone(r['values']['E'])
        self.assertEqual([x['class'] for x in r['zeta']],['hover_out_of_S'])
        self.assertGreaterEqual(r['violation_feedback']['values'][0],1)
        self.assertEqual(r['violation_feedback']['values'][1],1)

    def test_disconnected_unused_relay_is_still_invalid(self):
        s=micro(m=2,bounds=(0,3000,0,10))
        r=self.evaluate(s,[1,1],[(0,0,7),(3000,0,7)])
        self.assertEqual(r['status'],'violation')
        self.assertEqual(r['values']['K'],1)
        self.assertEqual(r['certificates']['bfs_tree']['disconnected'],[1])

    def test_overhop_not_disconnected(self):
        s=micro(m=3,bounds=(0,300,0,10),Rc=110,H=2)
        r=self.evaluate(s,[1,1,1],[(300,0,7),(200,0,7),(100,0,7)])
        self.assertEqual(r['status'],'violation',r['errors'])
        self.assertEqual(r['certificates']['bfs_tree']['over_hop'],[0])
        self.assertEqual(r['certificates']['bfs_tree']['disconnected'],[])

    def test_invalid_input_has_no_partial_result(self):
        s=micro(); e=Evaluator(s)
        for u,p in [([True],[(0,0,7)]),([1],[(math.nan,0,7)]),([0],[(0,math.inf,0)])]:
            r=e.evaluate(u,p,s.meta(0))
            self.assertEqual(r['status'],'implementation_error')
            self.assertEqual(r['errors'][0]['code'],'invalid_input')
            self.assertIsNone(r['violation_feedback'])
            self.assertEqual(set(r),RESULT_KEYS)
            canonical_json(r)
        self.assertEqual(e.counters['logical_calls'],3)
        self.assertEqual(e.counters['physical_evaluations'],0)

    def test_bad_metadata_safe_error_envelope(self):
        s=micro(); e=Evaluator(s)
        for meta in (None,{'scene_id':math.nan,'call_id':True},{**s.meta(1),'alien':1}):
            r=e.evaluate([1],[(0,0,7)],meta)
            self.assertEqual(r['errors'][0]['code'],'invalid_input')
            canonical_json(r)

    def test_numeric_overflow_is_not_violation(self):
        s=micro()
        r=self.evaluate(s,[1],[(1e308,0,7)])
        self.assertEqual(r['status'],'implementation_error')
        self.assertEqual(r['errors'][0]['code'],'numeric_failure')

    def test_new_identical_call_still_costs_fe(self):
        s=micro(); e=Evaluator(s)
        a=e.evaluate([1],[(0,0,7)],s.meta(0))
        b=e.evaluate([1],[(0,0,7)],s.meta(1))
        self.assertEqual(a['values'],b['values'])
        self.assertEqual(e.counters['logical_calls'],2)
        self.assertEqual(e.counters['physical_evaluations'],2)
        self.assertEqual(e.counters['cache_hits'],0)

    def test_receipt_tampering_rejected(self):
        s=micro(); u=[1]; p=[(0,0,7)]; e=Evaluator(s); r=e.evaluate(u,p,s.meta(0))
        variants=[]
        b=copy.deepcopy(r); b['unknown']=1; variants.append(b)
        b=copy.deepcopy(r); b['values']['K']=2; variants.append(b)
        b=copy.deepcopy(r); b['violation_feedback']['values'][0]=.001; variants.append(b)
        b=copy.deepcopy(r); b['certificates']['flow']['y']=[]; variants.append(b)
        b=copy.deepcopy(r); b['uav_diag'][0]['path_cert']['final_segment'][1][0]=1.; variants.append(b)
        b=copy.deepcopy(r); b['user_diag'][0]['SNR_list']=[]; variants.append(b)
        b=copy.deepcopy(r); b['user_diag'][0]['uav']=False; variants.append(b)
        b=copy.deepcopy(r); b['certificates']['flow']['loads']['0']=True; variants.append(b)
        b=copy.deepcopy(r); b['uav_diag'][0]['path_cert']['direct_root']=1; variants.append(b)
        b=copy.deepcopy(r); b['uav_diag'][0]['path_cert']['final_segment'][1][0]=-0.; variants.append(b)
        for changed in variants:
            with self.assertRaises(InputError):
                e.validate_receipt(u,p,changed,expected_meta=s.meta(0))

    def test_shared_preprocessing_retains_arrays(self):
        s=micro(); e=Evaluator(s)
        with tempfile.TemporaryDirectory() as tmp:
            cert=e.publish_preprocessing(tmp)
            self.assertTrue((Path(tmp)/'dist.npy').exists())
            r=e.evaluate([1],[(0,0,7)],s.meta(0))
            self.assertEqual(r['status'],'feasible_G')
            self.assertEqual(r['certificates']['dijkstra_tree'],cert)
            r['certificates']['dijkstra_tree']['files']['dist']['sha256']='tampered'
            self.assertNotEqual(e.tree_certificate()['files']['dist']['sha256'],'tampered')


if __name__ == '__main__': unittest.main()
