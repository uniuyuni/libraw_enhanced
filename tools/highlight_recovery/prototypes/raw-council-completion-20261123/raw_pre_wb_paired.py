"""Paired white balances with a shared, independently decoded pre-WB reference."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from appearance_core_majority import RAW, native, propagate, masked_recovery, retain_green, score
from appearance_local_curvature import scene
from raw_pre_wb_residual import derive_gain,recover


def evaluate(*, recovery=recover):
    results = {}
    for kind in ('warm','reflection'):
        for sensor in ('bayer','xtrans'):
            for phase in (0,1):
                d, _, truth, mask, line = scene(sensor,phase,kind)
                path = RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858']
                margin = ((12+phase,12),(12+phase,12))
                neutral = d['before']
                original_gain, old_support = derive_gain(d,neutral,use_all_channels=True)
                comparisons = {}
                for gains in ((1.,1.,1.),(1.8,1.,1.65)):
                    preview = neutral
                    wb = np.array(gains,dtype=np.float32)
                    if gains[0] != 1.:
                        preview = native.demosaic(
                            np.pad(d['mosaic'],margin,mode='reflect'),path,
                            np.r_[wb,wb[1]],1.)[12+phase:-12,12+phase:-12]
                    check, support = derive_gain({**d,'wb':wb},neutral.astype(float)*wb,use_all_channels=True)
                    assert np.array_equal(old_support,support)
                    assert np.max(abs(check-original_gain)) < 1e-14
                    for white in (True,False):
                        step = native.recover(preview,.5,white_average=white)
                        base,_ = retain_green(preview,step,
                                               masked_recovery(preview,step,d['weight']),d['weight'])
                        current,_,_ = propagate(d['mosaic'],d['cfa'],d['valid'],wb,preview,
                                               base,d['weight'],d['core'],y_coeff=d['y_coeff'])
                        candidate = {**d,'wb':wb,'base':base,'before':preview,'before_pre_wb':neutral}
                        outputs, diagnostics = recovery(candidate,current)
                        key = f"{'unit' if gains[0]==1. else 'nonunit'}_{'on' if white else 'off'}"
                        comparisons[key] = dict(
                            scores={k:score(a,truth*wb,mask,line,d['y_coeff']) for k,a in outputs.items()},
                            diagnostics=diagnostics)
                results[f'{kind}_{sensor}_{phase}'] = comparisons
    return results


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=evaluate()),
        indent=2,allow_nan=False)+'\n')

