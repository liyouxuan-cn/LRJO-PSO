import dataclasses
import math
import unittest

from uav_research.model import (Box, Scene, InputError, canonical_request, content_key,
                                physical_precheck, strict_json_loads, validate_candidate)


class ModelChecks(unittest.TestCase):
    def test_main_values_and_scale(self):
        s = Scene()
        self.assertEqual((s.m, s.Q, s.H, s.Rc, s.delta), (30, 32, 10, 2000, 100))
        self.assertAlmostEqual(s.D_S, 25475.204591916, places=8)

    def test_malformed_scene_values_rejected(self):
        cases = [dict(m=True), dict(Q=0), dict(H=0), dict(bounds=(0,0,0,1)),
                 dict(z_min=0), dict(root=(0,0,7)), dict(launch=(1,0,0)),
                 dict(users=()), dict(users=((1,0,1),)), dict(delta=0),
                 dict(Rc=float('inf')), dict(eta_los=21), dict(gamma_min=True)]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(InputError):
                Scene(**kwargs)

    def test_user_inside_nfz_allowed_entity_rejected(self):
        s = Scene(users=((15,15,0),), obstacles=(Box((10,10,0),(20,20,1000),'nfz'),))
        self.assertEqual(s.N, 1)
        with self.assertRaises(InputError):
            dataclasses.replace(s, obstacles=(Box((10,10,0),(20,20,10),'entity'),))

    def test_root_on_closed_box_rejected(self):
        with self.assertRaises(InputError):
            Scene(obstacles=(Box((0,0,0),(1,1,10)),))

    def test_coincident_users_not_merged(self):
        self.assertEqual(Scene(users=((0,0,0),)*3).N, 3)

    def test_closed_slots_validated_before_placeholder(self):
        s = Scene(m=1)
        with self.assertRaises(InputError):
            canonical_request(s,[0],[(math.nan,0,0)])
        self.assertEqual(canonical_request(s,[0],[(20,50,-2)])['positions'],[[0.,0.,6.]])

    def test_binary_identity_signed_zero_and_slots(self):
        s = Scene(m=2)
        a = [(0.,0.,7.),(50.,0.,7.)]
        self.assertNotEqual(content_key(s,[1,1],a), content_key(s,[1,1],list(reversed(a))))
        self.assertNotEqual(content_key(s,[1,0],a), content_key(s,[1,0],[(-0.,0.,7.),a[1]]))
        self.assertEqual(content_key(s,[1,0],a), content_key(s,[1,0],[a[0],(99.,99.,99.)]))

    def test_config_changes_identity(self):
        s = Scene()
        self.assertNotEqual(s.config_hash, dataclasses.replace(s, gamma_min=23).config_hash)
        self.assertNotEqual(s.config_hash, dataclasses.replace(s, H=5).config_hash)

    def test_strict_json(self):
        for text in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.assertRaises(InputError):
                strict_json_loads(text)

    def test_metadata_and_candidate_types(self):
        s=Scene(m=1)
        for u,p in [([True],[(0,0,7)]),([1.0],[(0,0,7)]),([1],[(False,0,7)]),([0],[(math.inf,0,0)])]:
            with self.assertRaises(InputError):
                validate_candidate(s,u,p,s.meta(0))
        bad=s.meta(0); bad['extra']=1
        with self.assertRaises(InputError):
            validate_candidate(s,[1],[(0,0,7)],bad)

    def test_p1_continuous_first_hop(self):
        self.assertEqual(physical_precheck(Scene(Rc=.5))['reasons'],['P1'])

    def test_first_hop_equality_uses_continuous_point(self):
        s=Scene(bounds=(0,10,0,10),z_max=8,Rc=1,
                users=((5,5,0),),obstacles=(Box((0,0,0),(1,1,7)),),
                root=(2,0,6),launch=(2,0,0))
        # Its nearest legal hover point directly above x=2 is not obstructed.
        self.assertEqual(physical_precheck(s)['state'],'valid')
        # Equality at a closed hover boundary is attained; no coarse grid
        # approximation may turn this continuous witness into infeasibility.
        s=Scene(bounds=(0,10,0,10),z_max=8,Rc=1,root=(0,0,6),
                users=((5,5,0),),obstacles=())
        self.assertEqual(physical_precheck(s)['state'],'valid')

    def test_scene_copies_mutable_inputs(self):
        users=[[0,0,0]]
        s=Scene(users=users)
        users[0][0]=10
        self.assertEqual(s.users[0][0],0)


if __name__ == '__main__': unittest.main()
