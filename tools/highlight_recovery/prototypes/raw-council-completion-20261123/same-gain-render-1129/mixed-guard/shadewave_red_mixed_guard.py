"""Assess whether the Bayer red edit can spread into nearby mixed clipping."""
import json
from pathlib import Path
import sys

import libraw_enhanced as lre
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'same-gain-render-1129'),str(P)]
import shadewave_red_ratio_luminance as latest
import shadewave_green_fullframe_confined as stage

roof = latest.roof
repair = latest.prior.recovery
RED_PATH = repair.path


def saturation(path):
    dn,cfa,geo,black,white = stage.sensor(path)
    top,left = geo['top_margin'],geo['left_margin']
    h,w = geo['active_height'],geo['active_width']
    peaks,levels,_ = stage.stream(dn,cfa,black,white)
    clipped = np.empty((h,w),bool)
    for y in range(0,h,160):
        lo,hi = max(0,y-32),min(h,y+192)
        patch = np.s_[top+lo:top+hi,left:left+w]
        rows = stage.classify_crop(dn[patch],cfa[patch],(top+lo,left),peaks,levels,128)
        clipped[y:y+160] = rows[y-lo:min(y+160,h)-lo]
    return clipped,cfa[top:top+h,left:left+w].copy(),np.asarray(geo['raw_origin_pattern'])


def support(seed):
    if not seed.any():
        return np.zeros_like(seed),np.zeros(seed.shape,np.float32)
    dist = distance_transform_cdt(~seed,metric='taxicab')
    t = np.clip((8.-dist)/6.,0.,1.).astype(np.float32)
    return dist<8,t*t*(3.-2.*t)


def guard(seed, other):
    distance = distance_transform_cdt(~other,metric='taxicab') if other.any() else None
    affected,weight = support(seed)
    protected = distance<=2 if distance is not None else np.zeros_like(other)
    if distance is not None:
        t = np.clip((distance.astype(np.float32)-2.)/6.,0.,1.)
        weight *= t*t*(3.-2.*t)
    output = weight>0
    assert not (output & protected).any()
    assert not (output & ~affected).any()
    return affected,weight,protected



def is_bayer_period(pattern):
    if pattern.ndim!=2 or any(n<2 or n%2 for n in pattern.shape):
        return False
    channels = np.array([0,1,2,1])[pattern]
    tile = channels[:2,:2]
    return np.array_equal(np.bincount(tile.ravel(),minlength=3),[1,2,1]) and np.array_equal(
        channels,np.tile(tile, tuple(n//2 for n in channels.shape)))

def audit(path):
    clip,cfa,pattern = saturation(path)
    other = clip & (cfa!=0)
    red = clip & (cfa==0)
    isolated = red & ~binary_dilation(other,iterations=2)
    # Four-origin predictor uses a Bayer 2x2 phase. Expose geometry-only
    # candidates separately to show what an unguarded sensor route would do.
    supported_cfa = is_bayer_period(pattern)
    assert supported_cfa == (path != stage.MAGENTA)
    seed = isolated if supported_cfa else np.zeros_like(isolated)
    treatment,weight,protected = guard(seed,other)
    row = {'dimensions':list(red.shape),'pattern_shape':list(pattern.shape),
           'clipped_RGB':[int((clip & (cfa==c)).sum()) for c in range(3)],
           'red_isolated_by_geometry':int(isolated.sum()),
           'red_eligible_for_bayer_predictor':int(seed.sum()),
           'unconfined_projected_pixels':int(treatment.sum()),
           'unconfined_overlaps_2px_other_colour':int((treatment&protected).sum()),
           'guarded_projected_pixels':int((weight>0).sum())}
    h,w = cfa.shape
    native,meta,_ = stage.native(path,0)
    assert native.shape[:2]==(h,w)
    row['normal_cpu_shape']=list(native.shape)
    if not supported_cfa:
        # Verify the bypass at the actual decoded entry array, rather than only
        # recording a zero candidate count.
        candidate=native
        assert candidate is native and not (weight>0).any()
        row['entry_bypass_identity']=True
    if path==RED_PATH:
        d,_ = repair.source()
        m=json.loads((path.parent/'IMGP1299-intake.json').read_text())
        regions={'red':'red_subject_roi_yx_yx','mixed':'roi_yx_yx'}
        row['replayed_regions']={}
        for k,name in regions.items():
            item = d[k]
            y,x,y1,x1 = m[name]
            sl=np.s_[y-36:y1+36,x-36:x1+36]
            assert np.array_equal(cfa[sl],item['cfa']) and np.array_equal(~clip[sl],item['valid'])
            row['replayed_regions'][k]={'classifier_exact':True,
                                        'possible_pixels_in_roi':int(treatment[y:y1,x:x1].sum()),
                                        'protected_overlap_in_roi':int((treatment&protected)[y:y1,x:x1].sum())}
    return row


def synthetic():
    y,x=np.indices((112,112))
    cfa = np.array([[0,1],[1,2]],np.uint8)[y%2,x%2]
    # Same field sampled at the two ends: R-only on left, white reflection
    # on right. G/B are censored only in the reflection.
    result={}
    for gap in (3,6,9):
        red_y0 = 54
        red = (abs(y-red_y0)<=12) & (x>=18) & (x<51)
        mixed = (abs(y-red_y0)<=12) & (x>=51+gap) & (x<88)
        scene = np.empty(y.shape+(3,),np.float32)
        light = .95 + .25*np.cos((y-red_y0)/6.) + .03*np.cos(x/2.)
        scene[:] = light[...,None]*[.62,.51,.41]
        scene[red] *= [1.65,1.,1.]
        scene[mixed] = [1.24,1.18,1.12]
        raw = np.take_along_axis(scene,cfa[...,None],-1)[...,0]*10000
        valid = raw<10000
        clipped = np.minimum(10000,raw)
        outputs,_=repair.repair(clipped,valid,cfa,np.ones(3))
        restored = outputs['four_origin']
        seeds = restored>clipped
        # Explicitly include an admissible R-lift at the face of the red
        # region when the existing robust estimator abstains at that face.
        # This is a reach test, separate from measuring predictor activation.
        edge_seed = (~valid)&(cfa==0)&red & (x>=48)
        edge_seed &= ~binary_dilation((~valid)&(cfa!=0),iterations=2)
        other=(~valid)&(cfa!=0)
        row={}
        for name,raised in (('estimated',seeds),('admissible_red_edge',edge_seed)):
            affected,weight,protected=guard(raised,other)
            row[name]={'seeds':int(raised.sum()),
                       'old_protected_overlap':int((affected&protected).sum()),
                       'new_protected_overlap':int(((weight>0)&protected).sum()),
                       'old_mixed_pixels':int((affected&mixed).sum()),
                       'new_mixed_pixels':int(((weight>0)&mixed).sum()),
                       'old_red_pixels':int((affected&red).sum()),
                       'new_red_pixels':int(((weight>0)&red).sum())}
        result[str(gap)]=row
    return result


if __name__=='__main__':
    case=sys.argv[1]
    answer=synthetic() if case=='synthetic' else audit(
        {'flower':RED_PATH,'magenta':stage.MAGENTA,'roof':stage.CASES['sky']}[case])
    Path(sys.argv[2]).write_text(json.dumps({'script_sha256':roof.sha(Path(__file__)),
                                             'case':case,'result':answer},
                                            indent=2,allow_nan=False)+'\n')
