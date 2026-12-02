"""Whole-image agreement and hard-boundary invariants of full-frame export."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_chroma_field import continuous_colour
from highlight_chroma_frame import refine_frame


class ChromaFrameTest(unittest.TestCase):
    def test_tiles_agree_with_whole_solve_preserving_hdr_and_both_boundaries(self):
        yy,xx=np.indices((193,277));rng=np.random.default_rng(31)
        source=(np.array([1.4,.5,.9])+rng.uniform(-.07,.07,(193,277,3))).astype(np.float32)
        source*=1+xx[...,None]/190
        weight=np.full((193,277),.85,np.float32)
        weight[:12]=weight[-12:]=0;weight[:,:12]=weight[:,-12:]=0
        weight[70:115,105:150]=1;source[70:115,105:150]=1.5
        for weakening in (0.,.85):
            conf=np.zeros_like(source);conf[...,0]=.2
            whole,_=continuous_colour(source,weight,None,conf,np.eye(3),fixed_mask=weight==1,
                observation_strength=0,prior_weakening=weakening)
            tiled,info=refine_frame(source,weight,np.eye(3),tile_size=96,halo=128,
                prior_weakening=weakening,confidence_at=lambda sl:conf[sl])
            np.testing.assert_allclose(tiled,whole,atol=2e-5,rtol=2e-5)
            np.testing.assert_array_equal(tiled[weight==1],source[weight==1])
            np.testing.assert_array_equal(tiled[weight==0],source[weight==0])
            self.assertGreater(float(tiled.max()),1.)
            self.assertLess(info['max_y_error'],1e-6)

    def test_no_clipping_returns_the_input_exactly(self):
        source=np.full((33,41,3),[2.,.4,1.6],np.float32)
        result,info=refine_frame(source,np.zeros((33,41)),np.eye(3))
        np.testing.assert_array_equal(result,source)
        self.assertEqual(info['tiles'],0)


if __name__=='__main__':unittest.main()
