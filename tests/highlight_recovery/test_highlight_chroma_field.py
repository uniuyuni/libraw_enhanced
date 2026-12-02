"""End-result checks for the independent continuous-colour prototype."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_chroma_field import continuous_colour, single_clip_confidence
from evaluate_highlight_masked_rgb import headroom_weight


class ContinuousColourTest(unittest.TestCase):
    def test_constant_hue_hdr_and_unaffected_pixels_are_preserved(self):
        yy,xx=np.indices((45,49))
        image=(1+xx[...,None]/12)*np.array([1.6,.5,1.1],np.float32)
        weight=np.zeros((45,49));weight[8:-8,8:-8]=1
        result,info=continuous_colour(image,weight,image,np.zeros_like(image),np.eye(3),radius=12)
        np.testing.assert_allclose(result,image,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(result[weight==0],image.astype(np.float32)[weight==0])
        self.assertGreater(float(result.max()),1.)
        self.assertTrue(info['converged'])

    def test_joint_field_removes_an_island_without_a_boundary_jump(self):
        image=np.full((65,97,3),(1.5,.5,1.),np.float32)
        image[20:45,35:62]=(1.,1.,1.)
        weight=np.zeros((65,97));weight[8:-8,8:-8]=1
        conf=np.zeros_like(image);conf[20:45,35:62,0]=1
        guide=np.full_like(image,(1.5,.5,1.))
        result,info=continuous_colour(image,weight,guide,conf,np.eye(3),radius=16)
        before=np.log(image[...,1]/image[...,2]);after=np.log(result[...,1]/result[...,2])
        self.assertLess(abs(after[32,48]-np.log(.5)),abs(before[32,48]-np.log(.5))*.6)
        self.assertLess(float(abs(np.diff(after[32])).max()),.08)
        np.testing.assert_allclose(result@np.array([.2126,.7152,.0722]),image@np.array([.2126,.7152,.0722]),atol=3e-7)
        self.assertLess(info['relative_residual'],1.1e-6)

    def test_pair_observation_requires_both_surviving_channels(self):
        for pattern in (np.array([[0,1],[1,2]]),
                        np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],
                                  [1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]])):
            cfa=np.tile(pattern,(24,24))[:48,:48]
            clip=(cfa==0)|(cfa==2)
            guide=np.ones((48,48,3),np.float32)
            confidence=single_clip_confidence(cfa,clip,np.ones_like(guide),guide,np.ones((48,48)))
            np.testing.assert_array_equal(confidence,0)

    def test_intensity_edge_limits_colour_leakage(self):
        image=np.full((49,81,3),(1.5,.5,1.),np.float32)
        image[:,40:]=np.array([.01,.04,.01])
        weight=np.ones((49,81));weight[:,0]=weight[:,-1]=0
        result,_=continuous_colour(image,weight,image,np.zeros_like(image),np.eye(3),radius=24)
        np.testing.assert_allclose(result[:,36]/result[:,36].sum(-1,keepdims=True),
                                   image[:,36]/image[:,36].sum(-1,keepdims=True),atol=.003)

    def test_missing_pair_support_does_not_supply_a_colour_observation(self):
        cfa=np.tile(np.array([[0,1],[1,2]]),(24,24))
        guide=np.ones((48,48,3),np.float32)
        support=np.ones_like(guide);support[...,2]=0
        confidence=single_clip_confidence(cfa,cfa==0,support,guide,np.ones((48,48)))
        np.testing.assert_array_equal(confidence,0)

    def test_signed_or_nonpositive_luminance_pixels_are_left_untouched(self):
        image=np.full((33,33,3),(.5,.8,.3),np.float32)
        image[16,16]=[-.2,.4,.1];image[16,17]=[-1.,-1.,-1.]
        result,info=continuous_colour(image,np.ones((33,33)),np.ones_like(image),
                                      np.zeros_like(image),np.eye(3),radius=12)
        np.testing.assert_array_equal(result[16,16:18],image[16,16:18])
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(info['converged'])

    def test_retaining_corrected_core_does_not_import_surrounding_magenta(self):
        image=np.full((65,97,3),(1.5,.5,1.),np.float32)
        image[24:41,40:57]=(.9,.9,.9)
        fixed=np.zeros((65,97),bool);fixed[24:41,40:57]=True
        weight=np.zeros((65,97));weight[8:-8,8:-8]=1
        result,info=continuous_colour(image,weight,image,np.zeros_like(image),np.eye(3),
                                      radius=24,observation_strength=0,fixed_mask=fixed)
        np.testing.assert_array_equal(result[fixed],image[fixed])
        np.testing.assert_array_equal(result[weight==0],image[weight==0])
        self.assertLess(float(np.log(result[32,38,0]/result[32,38,1])),np.log(3.))
        self.assertEqual(info['changed_fixed'],0)

        np.testing.assert_allclose(result@np.array([.2126,.7152,.0722]),image@np.array([.2126,.7152,.0722]),atol=3e-7)
        locked,info=continuous_colour(image,weight,image,np.zeros_like(image),np.eye(3),
                                      fixed_mask=np.ones_like(fixed))
        np.testing.assert_array_equal(locked,image)
        self.assertEqual(info['changed_fixed'],0)

    def test_unweakened_prior_reduces_colour_bleeding_into_a_known_pink_surface(self):
        source=np.full((49,65,3),(1.5,.5,1.),np.float32)
        fixed=np.zeros((49,65),bool);fixed[17:32,26:39]=True
        source[fixed]=.9
        weight=np.full((49,65),.6);weight[:4]=weight[-4:]=0;weight[:,:4]=weight[:,-4:]=0
        conf=np.zeros_like(source);conf[...,0]=.9
        old,_=continuous_colour(source,weight,None,conf,np.eye(3),radius=12,observation_strength=0,fixed_mask=fixed)
        trial,_=continuous_colour(source,weight,None,None,np.eye(3),radius=12,observation_strength=0,fixed_mask=fixed,prior_weakening=0)
        change=lambda a: np.linalg.norm((np.log(a)-np.log(source))[~fixed])
        self.assertLess(change(trial),change(old))
        np.testing.assert_array_equal(trial[fixed],source[fixed])
        np.testing.assert_allclose(trial@np.array([.2126,.7152,.0722]),source@np.array([.2126,.7152,.0722]),atol=3e-7)

    def test_cfa_phase_does_not_invent_colour_on_a_constant_hue_diagonal_highlight(self):
        patterns=(np.array([[0,1],[1,2]]),
                  np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],
                            [1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]]))
        yy,xx=np.indices((31,47));light=.2+(xx+.7*yy)/60
        source=(light[...,None]*np.array([1.5,.5,1.])).astype(np.float32)
        truth=source/source.sum(-1,keepdims=True)
        for pattern in patterns:
            p=len(pattern)
            for dy in range(p):
                for dx in range(p):
                    cfa=pattern[(yy+dy)%p,(xx+dx)%p]
                    raw=np.take_along_axis(source,cfa[...,None],-1)[...,0]
                    cap=np.array([1.,2.,2.]);clipped=raw>=cap[cfa];raw=np.minimum(raw,cap[cfa])
                    weight=headroom_weight(raw,cfa,clipped,cap);fixed=weight==1
                    conf=single_clip_confidence(cfa,clipped,np.ones_like(source),source,weight)
                    for radius,weakening in ((24,0.),(12,.85)):
                        trial,_=continuous_colour(source,weight,None,conf,np.eye(3),radius=radius,
                            observation_strength=0,fixed_mask=fixed,prior_weakening=weakening)
                        np.testing.assert_allclose(trial/trial.sum(-1,keepdims=True),truth,atol=1e-6)
                        np.testing.assert_array_equal(trial[fixed],source[fixed])


if __name__=='__main__':unittest.main()
