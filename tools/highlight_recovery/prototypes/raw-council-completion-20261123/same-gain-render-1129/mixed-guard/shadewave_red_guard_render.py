"""Run the mixed-clipping taper on the entire IMGP1299 CPU frame."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_cdt

from shadewave_red_mixed_guard import saturation, is_bayer_period, RED_PATH, latest

roof, red = latest.roof, latest.red


def run(output):
    clipped,cfa,pattern = saturation(RED_PATH)
    assert is_bayer_period(pattern)
    other = clipped & (cfa!=0)
    distance = distance_transform_cdt(~other,metric='taxicab')
    protected = distance<=2
    t = np.clip((distance.astype(np.float32)-2.)/6.,0.,1.)
    limit = t*t*(3.-2.*t)
    del clipped,cfa,other,distance,t
    pieces = latest.witnesses('red')
    orig_adjust, orig_smooth = roof.adjust, roof.smooth_limit
    calls=[]
    summary={}

    def adjust(a, before, after, weight, coeff):
        calls.append(1)
        if len(calls)!=1:
            return orig_adjust(a,before,after,weight,coeff)
        summary['initial_support'] = {'pixels_before': int((weight>0).sum()),
                                      'protected_overlap_before': int(((weight>0)&protected).sum()),
                                      'attenuated':int(((weight>0)&(limit<1)).sum())}
        return latest.apply(a,before,after,weight*limit,coeff,pieces)

    def final(base,cand,weight):
        orig_smooth(base,cand,weight*limit)
        differences=0
        for y in range(0,len(base),96):
            sl=np.s_[y:y+96]
            k=protected[sl]
            differences += int((base[sl][k].view(np.uint32)!=cand[sl][k].view(np.uint32)).sum())
        assert differences==0
        summary['protected_final_changed_components']=differences

    roof.adjust,roof.smooth_limit=adjust,final
    try:
        red.run(output)
    finally:
        roof.adjust,roof.smooth_limit=orig_adjust,orig_smooth
    assert len(calls)==2
    result=json.loads(output.read_text())
    result['guarded_luminance_script_sha256']=roof.sha(Path(latest.__file__))
    result['guarded_render_script_sha256']=roof.sha(Path(__file__))
    result['mixed_guard']=summary
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
