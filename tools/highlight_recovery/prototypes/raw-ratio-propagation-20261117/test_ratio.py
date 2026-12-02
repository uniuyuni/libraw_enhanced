import unittest,numpy as np
from ratio import harmonic,propagate
class T(unittest.TestCase):
 def test_equal_green_ambiguity(self):
  guide=np.ones((1,7));anchor=np.array([[1,0,0,0,0,0,1]],bool);v=np.array([[0.,0,0,0,0,0,np.log(4.)]]);out,meta=harmonic(anchor,v,guide)
  self.assertAlmostEqual(out[0,3],np.log(2.),places=12);self.assertNotEqual(out[0,3],v[0,0]);self.assertNotEqual(out[0,3],v[0,-1]);self.assertEqual(meta['gradient_scale'],0)
 def test_noanchor(self):
  x,m=harmonic(np.zeros((3,3),bool),np.zeros((3,3)),np.ones((3,3)));self.assertTrue(np.isnan(x).all());self.assertEqual(m['supported_count'],0)
if __name__=='__main__':unittest.main()
