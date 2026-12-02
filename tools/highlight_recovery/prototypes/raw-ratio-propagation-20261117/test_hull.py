import unittest
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from hull import enclosed

class HullSupportTest(unittest.TestCase):
    def test_against_independent_convex_hulls(self):
        rng=np.random.default_rng(321)
        for probability in (.02,.1,.3,.8):
            valid=rng.random((18,19))<probability
            got=enclosed(valid,3)
            for y in range(18):
                for x in range(19):
                    yy,xx=np.nonzero(valid[max(0,y-3):y+4,max(0,x-3):x+4])
                    points=np.c_[xx+max(0,x-3)-x,yy+max(0,y-3)-y]
                    if valid[y,x]: expected=True
                    elif len(points)==0: expected=False
                    else:
                        try: expected=bool((ConvexHull(points).equations[:,-1]<=1e-12).all())
                        except QhullError:
                            expected=any(abs(a[0]*b[1]-a[1]*b[0])<1e-12 and a@b<0 for a in points for b in points)
                    self.assertEqual(bool(got[y,x]),expected)

if __name__=='__main__': unittest.main()
