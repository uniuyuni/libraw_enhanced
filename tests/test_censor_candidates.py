import unittest
import numpy as np
from libraw_enhanced import combine_censor_candidates

class CensorCandidates(unittest.TestCase):
 def candidate(self,name,mask,known,state='empirical'):
  return {'name':name,'mask':mask,'known':known,'state':state,'source':'fixture'}
 def test_unknown_is_not_negative(self):
  k=np.array([[True,True,False]],bool);m=np.array([[False,True,False]],bool);u=np.zeros_like(k)
  r=combine_censor_candidates([self.candidate('a',m,k),self.candidate('b',None,u,'unknown')],k.shape)
  np.testing.assert_array_equal(r['candidate_union'],[[False,True,False]]);np.testing.assert_array_equal(r['censor_known'],[[False,True,False]])
 def test_partial_known_and_competing_evidence(self):
  k=np.ones((1,3),bool);a=np.array([[True,False,False]]);b=np.array([[False,False,True]]);r=combine_censor_candidates([self.candidate('a',a,k),self.candidate('b',b,k)],k.shape)
  np.testing.assert_array_equal(r['candidate_union'],[[True,False,True]]);np.testing.assert_array_equal(r['censor_known'],k);np.testing.assert_array_equal(r['disagreement'],[[True,False,True]])
  self.assertEqual(r['sources'][0],{'name':'a','source':'fixture','state':'empirical'})
 def test_invalid_inputs(self):
  k=np.ones((2,2),bool)
  for bad in ([],[self.candidate('a',None,k)],[self.candidate('a',np.ones((2,2)),k)],[self.candidate('a',k,np.ones((1,2),bool))],[dict(name='a',mask=k,known=k,state='bad',source='x')],[self.candidate('a',k,k,'unknown')],[self.candidate('a',k,k),self.candidate('a',k,k)]):
   with self.assertRaises(ValueError):combine_censor_candidates(bad,(2,2))
  with self.assertRaises(ValueError):combine_censor_candidates([self.candidate('a',k,k)],(True,2))
 def test_does_not_mutate_inputs(self):
  k=np.array([[True,False]]);m=np.array([[False,True]]);before_k=k.copy();before_m=m.copy();r=combine_censor_candidates([self.candidate('a',m,k)],k.shape);r['candidate_union'][:]=True
  np.testing.assert_array_equal(k,before_k);np.testing.assert_array_equal(m,before_m)
if __name__=='__main__':unittest.main()
