"""Check recovery with identical data and alternative upstream white averaging."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from appearance_core_majority import RAW, native, propagate, masked_recovery, retain_green, score
from appearance_local_curvature import scene
from appearance_detail_combined import combine


def evaluate(*, wb_control=False):
    results = {}
    for kind in ('warm','reflection'):
        for sensor in ('bayer','xtrans'):
            for phase in (0,1):
                d, old, truth, mask, line = scene(sensor,phase,kind)
                coef = d['y_coeff']
                controls = {}
                if wb_control:
                    # Keep sensor clipping identical; change only the known WB
                    # mapping and scale truth into the same camera-RGB space.
                    wb = np.array([1.8,1.,1.65],dtype=np.float32)
                    truth = truth*wb
                    path = RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858']
                    margin = ((12+phase,12),(12+phase,12))
                    before = native.demosaic(np.pad(d['mosaic'],margin,mode='reflect'),path,
                                             np.r_[wb,wb[1]],1.)[12+phase:-12,12+phase:-12]
                    d = {**d, 'wb':wb, 'before':before}
                    all_stages = []
                else:
                    all_stages = [('prior_reference', d, old)]
                for white in (False, True):
                    before = d['before']
                    stage = native.recover(before,.5,white_average=white)
                    masked = masked_recovery(before,stage,d['weight'])
                    base, _ = retain_green(before,stage,masked,d['weight'])
                    current, _, _ = propagate(d['mosaic'],d['cfa'],d['valid'],d['wb'],
                                               before,base,d['weight'],d['core'],y_coeff=coef)
                    all_stages.append(('native_on' if white else 'native_off',
                                       {**d, 'base':base}, current))
                for name, fields, fusion in all_stages:
                    images, stats = combine(fields,fusion)
                    controls[name] = dict(
                        scores={k:score(a,truth,mask,line,coef) for k,a in images.items()},
                        supported_raw_color=stats['supported_raw_color'],
                        initially_rendered=stats['initial_appearance'])
                controls['actual_white_effect'] = dict(
                    changed_base_pixels=int(np.any(all_stages[-2][1]['base'] !=
                                                   all_stages[-1][1]['base'],axis=-1).sum()),
                    changed_fusion_pixels=int(np.any(all_stages[-2][2] !=
                                                     all_stages[-1][2],axis=-1).sum()))
                results[f'{kind}_{sensor}_{phase}'] = controls
    return results


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=evaluate(), wb_control=evaluate(wb_control=True)),
        indent=2,allow_nan=False)+'\n')

