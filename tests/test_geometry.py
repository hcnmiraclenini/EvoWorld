import unittest
import numpy as np
from evoworld_lean.geometry import components, split_error, project_and_mix
from evoworld_lean.feedback import Feedback

class Geometry(unittest.TestCase):
    def test_orthogonal(self):
        gen = np.random.default_rng(2601)
        for h in [48,96,192,336,720]:
            x = gen.normal(size=(3,7,h))
            m, r = components(x.reshape(3,7,-1,12))
            self.assertLess(abs((m*r).sum()),1e-10)
            np.testing.assert_allclose(r.sum(-1),0,atol=1e-13)
            np.testing.assert_allclose((m+r).reshape(x.shape),x,atol=1e-14)
            mse, _, level, wave = split_error(x)
            self.assertAlmostEqual(mse,level+wave,places=13)
    def test_independent_readout(self):
        gen=np.random.default_rng(36)
        frame=gen.normal(size=(4,5,720)).astype('f')
        spans=[(0,96),(96,192),(192,336),(336,720)]
        gate=Feedback(spans,5)
        for i in range(65):
            w=gate.step(frame, gen.normal(size=(5,12)).astype('f'))
        self.assertTrue((w[...,0]>=.2).all())
        np.testing.assert_allclose(w.sum(-1),1.,atol=1e-12)
        actual=project_and_mix(frame,w,spans)
        ref=frame[0].T.astype('d')
        J=np.ones((12,12))/12
        for j,(l,h) in enumerate(spans):
            for b in range(l,h,12):
                for source in range(1,4):
                    z=frame[source,:,b:b+12].T.astype('d')-frame[0,:,b:b+12].T
                    ref[b:b+12]+=J@z*w[:,j,0,source]+(np.eye(12)-J)@z*w[:,j,1,source]
        np.testing.assert_allclose(actual,ref,atol=2e-14,rtol=0)

