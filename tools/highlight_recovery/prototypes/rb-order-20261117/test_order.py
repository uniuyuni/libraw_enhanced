import unittest,numpy as np
from order import solve
class T(unittest.TestCase):
 def test_majorant_and_fallback(self):
  ref=np.repeat(np.array([1.,2.,3.])[None,:,None],3,axis=2);img=np.repeat(np.array([1.,.5,.6])[None,:,None],3,axis=2); coeff=np.array([.2,.7,.1]); mask=np.ones((1,3),bool)
  out,m=solve(ref,img,mask,coeff);np.testing.assert_allclose(out,1);self.assertEqual(m['accepted'],2)
  mask[0,2]=False;out,m=solve(ref,img,mask,coeff);np.testing.assert_array_equal(out,img);self.assertEqual(m['failed_components'],1)
 def test_noop_negative_hdr_outside(self):
  ref=np.ones((1,2,3)); img=np.array([[[.4,.4,.4],[-1,2,4.]]]);out,m=solve(ref,img,np.array([[True,False]]),np.array([.2,.7,.1]));np.testing.assert_array_equal(out,img);self.assertEqual(m['accepted'],0)
if __name__=='__main__':unittest.main()
