import unittest
import numpy as np
from bound import bound
class Test(unittest.TestCase):
 def test_contract(self):
  s=np.array([[[.4,.8,.1],[-.2,2.,4.],[.3,.4,.5]]],dtype='float32'); r=s.copy();r[0,0]=[.8,.6,.1]; b=s.copy();b[0,0,1]=.7;active=np.array([[1,0,0]],bool)
  out,e=bound(s,r,b,active);self.assertGreaterEqual(out[0,0,1],.7);self.assertTrue(np.array_equal(out[~active],r[~active]));self.assertEqual(e['limited'],1)
  Y=np.array([.25,.5,.25]);self.assertAlmostEqual(float((out[0,0]-s[0,0])@Y),0,places=7)
 def test_noop(self):
  s=np.ones((2,2,3),np.float32); o,e=bound(s,s,s,np.ones((2,2),bool));self.assertTrue(np.array_equal(o,s));self.assertEqual(e['limited'],0)
 def test_bad_source(self):
  s=np.zeros((1,1,3));b=s.copy();b[0,0,1]=1
  with self.assertRaises(ValueError):bound(s,s,b,np.ones((1,1),bool))
if __name__=='__main__':unittest.main()
