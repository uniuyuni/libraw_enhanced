"""Replay full-frame four-origin tests with only the camera-R delta injected."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/same-gain-render-1129')
sys.path.insert(0,str(ROOT))
import shadewave_four_origin_luma as roof
import shadewave_four_origin_red_luma as red


def add_red_delta(pred, before, after, weight, _coeff):
    changed = 0
    skipped = 0
    maximum = 0.
    for start in range(0,len(pred),96):
        sl = np.s_[start:start+96]
        box = pred[sl]
        active = (weight[sl]>0) & ~np.signbit(box).any(-1)
        active &= ~np.signbit(before[sl]).any(-1) & ~np.signbit(after[sl]).any(-1)
        difference = weight[sl]*(after[sl,:,0]-before[sl,:,0])
        target = box[...,0]+difference
        use = active & (target>=0) & np.isfinite(target) & (target!=box[...,0])
        old_gb = box[...,1:].copy()
        box[...,0][use] = target[use]
        assert np.array_equal(box[...,1:].view(np.uint32),old_gb.view(np.uint32))
        changed += int(use.sum())
        skipped += int((active & ((target<0) | ~np.isfinite(target))).sum())
        if use.any():
            maximum = max(maximum,float(abs(difference[use]).max()))
    return pred,{'changed_red_pixels':changed,'changed_green_blue_components':0,
                 'invalid_or_negative_red_skipped':skipped,'max_absolute_red_delta':maximum}


def run(case, output):
    original_adjust = roof.adjust
    calls = []

    def adjust(*args):
        calls.append(1)
        if len(calls)==1:
            return add_red_delta(*args)
        return original_adjust(*args)

    roof.adjust = adjust
    try:
        if case=='red':
            red.run(output)
        else:
            assert case=='roof97'
            roof.run(case,output)
    finally:
        roof.adjust = original_adjust
    assert len(calls)==2
    data = json.loads(output.read_text())
    data['camera_replay_transfer']='red channel delta only'
    data['delta_script_sha256']=roof.sha(Path(__file__))
    # The inherited optional final colour lock is another ablation; the
    # R-only score is the ordinary smoothly confined ProPhoto output.
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
