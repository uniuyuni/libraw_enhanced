"""Behavioral checks for isolated highlight recovery alternatives."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
import highlight_combo_native as combo
import highlight_trial_native as legacy

def image():
    rng=np.random.default_rng(42)
    return rng.uniform(.2,1.3,(45,47,3)).astype(np.float32)

def test_legacy_equivalence_and_finite():
    rgb=image()
    reference=legacy.recover(rgb,.48,white_average=False)
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        result=combo.recover(rgb,.48,clamp_mix=a,snapshot_loca=b)
        assert np.isfinite(result).all()
        if not (a or b): np.testing.assert_allclose(result,reference,atol=1e-6,rtol=0)

def test_snapshot_rotation_equivalence():
    rgb=image()
    for a in (False,True):
        result=combo.recover(rgb,.48,clamp_mix=a,snapshot_loca=True)
        rotated=combo.recover(rgb[::-1,::-1],.48,clamp_mix=a,snapshot_loca=True)[::-1,::-1]
        np.testing.assert_allclose(result,rotated,atol=1e-4,rtol=0)

def test_clamp_prevents_negative_mix_sign_flip():
    # With threshold below 0.5 the legacy sl can exceed one. Clamping
    # must keep the R/B correction between its input and the midpoint.
    rgb=np.tile(np.array([.82,.72,.98],np.float32),(8,8,1))
    out=combo.recover(rgb,.3,clamp_mix=True)
    midpoint=(rgb[...,0]+rgb[...,2])*.5
    assert np.all((out[...,0]>=rgb[...,0]-1e-6) & (out[...,0]<=midpoint+1e-6))
    assert np.all((out[...,2]<=rgb[...,2]+1e-6) & (out[...,2]>=midpoint-1e-6))

def test_snapshot_preserves_green_then_trim_order():
    rgb=np.full((7,7,3),[.7,.65,.75],dtype=np.float32)
    rgb[3,3]=[1.1,.65,1.0]
    threshold=.48
    point=legacy.recover(rgb,threshold,white_average=False,green_compensation=False)
    p=point[3,3].copy(); neighbours=point[1:6,1:6]
    local=point[2:5,2:5].max(axis=2)
    vals=[]; weights=[]
    for dy in range(-2,3):
        for dx in range(-2,3):
            v=neighbours[dy+2,dx+2]; rb=(float(v[0])+float(v[2]))*.5
            ratio=float(v[1])/rb
            if max(v)>=threshold*.75 and rb>1e-6 and .70<=ratio<=1.35:
                vals.append(ratio); weights.append(1/(1+abs(dx)+abs(dy)))
    ratio=np.average(vals,weights=weights) if vals else 1.
    rb=(float(p[0])+float(p[2]))*.5
    l=float(max(p)); max_val=float(rgb.max())
    sat=np.clip((l-threshold)/max(1e-6,max(1.,max_val)-threshold),0,1)
    edge=np.clip((float(local.max())-float(local.min()))/.08,0,1)
    alpha=np.clip(.30+.55*sat*edge,0,.90)
    boost=alpha*min(rb*np.clip(ratio,.95,1.08)-float(p[1]),(rb-float(p[1]))*.90)
    expected_g=float(p[1])+boost
    residual=max(0,rb-expected_g)
    trim=min(residual*alpha*.45,rb*.12)
    expected=np.array([float(p[0])-trim,expected_g,float(p[2])-trim])
    actual=combo.recover(rgb,threshold,snapshot_loca=True)[3,3]
    assert boost>0 and trim>0
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)

def test_no_active_gate_is_identity():
    rgb=np.full((8,9,3),.1,np.float32)
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        np.testing.assert_array_equal(combo.recover(rgb,.5,clamp_mix=a,snapshot_loca=b),rgb)

class HighlightComboNativeTests(unittest.TestCase):
    def test_legacy_equivalence_and_finite(self):
        test_legacy_equivalence_and_finite()

    def test_snapshot_rotation_equivalence(self):
        test_snapshot_rotation_equivalence()

    def test_clamp_prevents_negative_mix_sign_flip(self):
        test_clamp_prevents_negative_mix_sign_flip()

    def test_snapshot_preserves_green_then_trim_order(self):
        test_snapshot_preserves_green_then_trim_order()

    def test_no_active_gate_is_identity(self):
        test_no_active_gate_is_identity()

    def test_all_flags_are_finite_on_high_dynamic_range(self):
        rgb=image() * np.float32(4)
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            self.assertTrue(np.isfinite(combo.recover(rgb,.48,clamp_mix=a,snapshot_loca=b)).all())

if __name__ == '__main__':
    unittest.main()
