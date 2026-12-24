import unittest
import numpy as np
from evoworld_lean.feedback import Feedback, SOURCES, coefficients, observe
from evoworld_lean.engine.selector import providers
class Pruning(unittest.TestCase):
    def test_removed(self):
        self.assertEqual(SOURCES,("Dual","R","P","K"))
        for power in (0,1):
            names=providers(dict(ids=[0],power=[power],policy={"0":[(0,0,1)]}))
            self.assertTrue({"Safe","AnnualSafe"}.isdisjoint(names))
            self.assertIn("M",names)
            self.assertEqual(len(names),7+power)
    def test_feedback_exact_maturity(self):
        rng=np.random.default_rng(198)
        a=Feedback([(0,48)],3)
        self.assertFalse(hasattr(a,'near') or hasattr(a,'recent'))
        f=rng.normal(size=(4,3,48)).astype('f')
        x=rng.normal(size=(3,12)).astype('f')
        w=a.step(f, x)
        self.assertTrue((w[...,0]==1).all())
        retained=f[:,:,:12].copy()
        f[:]=0
        w=a.step(f,x)
        ref=observe(retained,x)[:,None]
        np.testing.assert_array_equal(a.total,ref)
        np.testing.assert_allclose(w,coefficients(ref,np.array([1.])))
        self.assertTrue(np.allclose(w.sum(-1),1.))
        self.assertEqual(a.count[0],1)
    def test_level_and_shape(self):
        from evoworld_lean.feedback import blend
        r=np.random.default_rng(121)
        f=r.normal(size=(4,3,48)).astype('f')
        w=np.zeros((3,1,2,4))
        w[:,0,0,1]=1
        w[:,0,1,3]=1
        y=blend(f,w,[(0,48)]).T.reshape(3,4,12)
        x=f.astype('d').reshape(4,3,4,12)
        np.testing.assert_allclose(y.mean(-1),x[1].mean(-1),atol=1e-12)
        np.testing.assert_allclose(y-y.mean(-1,keepdims=True),x[3]-x[3].mean(-1,keepdims=True),atol=1e-12)
