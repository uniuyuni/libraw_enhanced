"""Check rotation equivariance of isolated ROI recovery, with a control."""
import json
from pathlib import Path

import numpy as np

import highlight_trial_native as native
from evaluate_highlight_masked_rgb import headroom_weight

ROOT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-validity-audit')


def main():
    rows=[]
    for name,ids in [('_DSF4124',[0,3]),('IMGP1858',[2])]:
        threshold=json.loads((ROOT/name/'summary.json').read_text())['threshold']
        for i in ids:
            with np.load(ROOT/name/f'roi{i}.npz') as p: image=p['before']
            outputs={}
            for green in (False,True):
                a=native.recover(image,threshold,white_average=False,green_compensation=green)
                b=native.recover(image[::-1,::-1],threshold,white_average=False,green_compensation=green)[::-1,::-1]
                delta=np.max(abs(a-b),axis=-1)
                outputs[green]=dict(max_difference=float(delta.max()),pixels_over_001=int((delta>.001).sum()))
            if outputs[False]['pixels_over_001']:
                raise ValueError('Rotation control changed materially; cannot isolate LoCA order')
            rows.append(dict(image=name,roi=i,**outputs[True],control_max=outputs[False]['max_difference'],
                             control_over_001=outputs[False]['pixels_over_001']))
    # A separate structural control: the no-clipping early return changes the
    # strength at an unchanged, distant bright patch once any clipped site exists.
    y,x=np.indices((40,40));cfa=np.array([[0,1],[1,2]])[y%2,x%2]
    raw=np.full((40,40),.9,np.float32);clipped=np.zeros(raw.shape,bool)
    a=headroom_weight(raw,cfa,clipped,np.ones(3))
    clipped[0,0]=True
    b=headroom_weight(raw,cfa,clipped,np.ones(3))
    result=dict(caveat='Isolated ROI calls recompute ratios inside each crop, not full-frame production values. Flipped ratio-only control bounds reduction-order effects. The synthetic mask test is not a camera RAW or evidence of visual harm.',
                results=rows,synthetic_global_mask_dependency=dict(
                    unchanged_distant_raw=float(raw[30,30]),before_weight=float(a[30,30]),
                    after_weight=float(b[30,30])))
    (ROOT/'loca-order-diagnostic.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
