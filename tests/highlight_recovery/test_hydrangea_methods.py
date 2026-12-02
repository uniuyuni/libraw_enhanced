"""Outcome checks for independent colour-treatment experiments."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from evaluate_hydrangea_methods import guided_colour, local_affine_colour, match_intensity
from evaluate_guided_highlight_review import refine


class HydrangeaMethodsTest(unittest.TestCase):
    def test_full_frame_and_tiled_refinement_match_and_preserve_zero_weight(self):
        random=np.random.default_rng(23)
        source=random.uniform(.1,2.,(97,145,3)).astype(np.float32)
        weight=random.uniform(0,1,(97,145)).astype(np.float32)
        weight[:,:12]=0
        matrix=np.eye(3,dtype=np.float32)
        tiled=refine(source,weight,matrix,tile_size=32)
        full=refine(source,weight,matrix,tile_size=256)
        np.testing.assert_allclose(tiled,full,atol=1e-5,rtol=1e-5)
        np.testing.assert_array_equal(tiled[:,:12],source[:,:12])
        np.testing.assert_allclose(tiled@np.array([.2126,.7152,.0722]),source@np.array([.2126,.7152,.0722]),atol=1e-6)

    def test_guided_colour_keeps_a_constant_hue_across_an_intensity_edge(self):
        strength=np.ones((65,65),np.float32)
        strength[:,32:]=3
        source=strength[...,None]*np.array([1.5,.3,.8],np.float32)
        colour=guided_colour(source,8)
        normalized=colour/colour.sum(-1,keepdims=True)
        np.testing.assert_allclose(normalized,np.broadcast_to(np.array([1.5,.3,.8])/2.6,source.shape),atol=1e-5)

    def test_local_affine_fit_uses_surviving_colours_for_a_known_colour_relation(self):
        yy,xx=np.indices((97,97),dtype=np.float32)
        g=.2+xx*.003;b=.15+yy*.002
        truth=np.stack((1.1*g+.7*b+.05,g,b),-1)
        source=truth.copy();mask=np.zeros(g.shape,bool)
        cfa=np.tile(np.array([[0,1],[1,2]],np.uint8),(49,49))[:97,:97]
        mask[35:62,35:62]=True;mask &= cfa==0
        source[...,0][mask]=.4
        proposal,confidence=local_affine_colour(source,mask,cfa,np.ones(g.shape,np.float32))
        self.assertLess(float(np.quantile(abs(proposal[...,0][mask]-truth[...,0][mask]),.95)),.025)
        self.assertTrue((confidence[...,1:]==0).all())

    def test_intensity_matching_keeps_hdr_values(self):
        target=np.full((8,8),2.,np.float32)
        colour=np.full((8,8,3),(.3,.5,1.5),np.float32)
        out=match_intensity(colour,np.eye(3,dtype=np.float32),target,np.repeat(target[...,None],3,-1))
        np.testing.assert_allclose(out@np.array([.2126,.7152,.0722]),target,atol=1e-6)
        self.assertGreater(float(out.max()),1.)


if __name__=='__main__':
    unittest.main()
