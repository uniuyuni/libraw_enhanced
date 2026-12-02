import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from cfa_y_constraints import solve

class Constraints(unittest.TestCase):
    def check_case(self, a, target, z0, expected=None):
        # Y coefficient vector is specified directly via the first transform row.
        transform = np.zeros((3, 3)); transform[0] = np.array([0, *a]) / .2126
        rgb = np.array([[[0., *z0]]]); m = np.array([[1.]])
        # choose candidate with the desired target by shifting its measured component coefficient (zero here)
        # target is a dot z0 in this setup
        self.assertAlmostEqual(np.dot(a,z0),target)
        out, ok, _ = solve(rgb,m,np.zeros((1,1),int),np.ones(3),np.ones((1,1),bool),transform)
        if expected is None: self.assertFalse(ok[0,0]); return
        self.assertTrue(ok[0,0]); np.testing.assert_allclose(out[0,0,1:],expected,atol=1e-12)
    def test_signed_and_degenerate(self):
        self.check_case([1,-1], -2, [-1,1], [0,2])
        self.check_case([1,1], -1, [-2,1], None)
        self.check_case([0,0], 0, [-2,3], [0,3])
        self.check_case([0,1], 2, [-2,2], [0,2])
    def test_actual_coefficients_against_scalar_oracle(self):
        from scipy.optimize import minimize_scalar
        coef=np.array([.169138364426,1.042240174249,-.211378565079])
        transform=np.zeros((3,3)); transform[0]=coef/.2126
        for c, candidate, measured in [(1,[1.7,1.3,1.1],.7),(0,[.8,2.,.4],1.1),(2,[.9,1.2,1.3],.5)]:
            rgb=np.array([[candidate]],dtype=float); cfa=np.array([[c]]); mask=np.ones((1,1),bool)
            out,ok,_=solve(rgb,np.array([[measured]]),cfa,np.ones(3),mask,transform)
            self.assertTrue(ok[0,0]); idx=[i for i in range(3) if i!=c]; a=coef[idx]
            b=np.dot(candidate,coef)-coef[c]*measured; z0=rgb[0,0,idx]
            # Parameterize the mixed-sign ray or positive-coefficient segment independently.
            lo=0.; hi=50.
            if a[1]>0: hi=min(hi,b/a[0])
            else: lo=max(lo,b/a[0])
            def cost(t): return (t-z0[0])**2+((b-a[0]*t)/a[1]-z0[1])**2
            opt=minimize_scalar(cost,bounds=(lo,hi),method='bounded',options={'xatol':1e-13})
            oracle=min(cost(lo),cost(hi),opt.fun)
            self.assertAlmostEqual(np.sum((out[0,0,idx]-z0)**2),oracle,places=10)
            self.assertAlmostEqual(out[0,0]@coef,np.dot(candidate,coef),places=12)
        original=np.array([[[1.,2.,3.]]]); result,ok,_=solve(original,np.array([[2.]]),np.array([[1]]),np.ones(3),np.ones((1,1),bool),transform)
        np.testing.assert_allclose(result,original,atol=1e-15); self.assertTrue(ok[0,0])
        rgb=np.array([[[1.,-2.,-2.]]]); positive=np.eye(3)
        out,ok,_=solve(rgb,np.array([[5.]]),np.array([[0]]),np.ones(3),np.ones((1,1),bool),positive)
        self.assertFalse(ok[0,0]); np.testing.assert_array_equal(out,rgb)
        with self.assertRaises(ValueError): solve(original,np.ones((2,2)),np.array([[1]]),np.ones(3),np.ones((1,1),bool),transform)

    def test_explicit_target(self):
        rgb=np.array([[[1.,2.,3.]]]); m=np.array([[2.]]); cfa=np.array([[1]]); valid=np.ones((1,1),bool); coeff=np.array([.2126,.7152,.0722])
        default=solve(rgb,m,cfa,np.ones(3),valid,np.eye(3)); explicit=solve(rgb,m,cfa,np.ones(3),valid,np.eye(3),rgb@coeff)
        for a,b in zip(default,explicit): np.testing.assert_array_equal(a,b)
        target=np.array([[2.3]]); out,ok,_=solve(rgb,m,cfa,np.ones(3),valid,np.eye(3),target)
        self.assertTrue(ok[0,0]); self.assertAlmostEqual((out@coeff)[0,0],2.3); self.assertEqual(out[0,0,1],2.)
        out,ok,_=solve(rgb,m,cfa,np.ones(3),valid,np.eye(3),np.array([[0.]]))
        self.assertFalse(ok[0,0]); np.testing.assert_array_equal(out,rgb)
        for bad in (np.array([1.]),np.array([[np.nan]])):
            with self.assertRaises(ValueError): solve(rgb,m,cfa,np.ones(3),valid,np.eye(3),bad)

    def test_constraints_invalid_negative_hdr_and_optimality(self):
        rng=np.random.default_rng(2); rgb=rng.uniform(-1,8,(8,9,3)); mosaic=rng.uniform(0,6,(8,9)); mosaic[0,0]=-1
        cfa=rng.integers(0,3,(8,9)); valid=rng.random((8,9))>.2; valid[0,0]=True
        original=rgb.copy(); transform=np.eye(3); out,ok,excluded=solve(rgb,mosaic,cfa,np.ones(3),valid,transform)
        np.testing.assert_array_equal(rgb,original); np.testing.assert_array_equal(out[~valid | excluded],rgb[~valid | excluded])
        self.assertTrue(excluded[0,0]); self.assertGreater(out.max(),1)
        coef=np.array([.2126,.7152,.0722]); np.testing.assert_allclose((out@coef)[ok],(rgb@coef)[ok],atol=1e-12)
        np.testing.assert_allclose(np.take_along_axis(out,cfa[...,None],-1)[...,0][ok],mosaic[ok]); self.assertTrue((out[ok]>=0).all())
        for y,x in zip(*np.nonzero(ok)):
            c=cfa[y,x]; inds=[i for i in range(3) if i!=c]; a=coef[inds]; b=rgb[y,x]@coef-coef[c]*mosaic[y,x]
            t=np.linspace(0,b/a[0],10001); z=np.stack((t,(b-a[0]*t)/a[1]),axis=1)
            self.assertLessEqual(np.sum((out[y,x,inds]-rgb[y,x,inds])**2), np.min(np.sum((z-rgb[y,x,inds])**2,axis=1))+1e-8)

if __name__ == '__main__': unittest.main()
