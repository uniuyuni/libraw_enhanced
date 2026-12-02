"""Validate whether absence of magenta RAW updates comes from the crop border."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(P/'sun-outer-arc-1129'))
import shadewave_outer_raw_gain_consensus as gain


def main(output):
    work = gain.split.replay.WORKTREE
    d,path = gain.split.replay.read_case('magenta')
    box = json.loads((P/'review-20261123/review-refinement.json').read_text())['magenta']['crop']
    y,x,h,w = box
    report = {}
    with np.load(work/'tests/results/highlight_recovery_v3/cache/magenta.npz') as cache:
        cfa_full = cache['cfa']
        dn_full = cache['mosaic'].astype(np.float32)-cache['black_levels'][cfa_full]
        valid_full = ~cache['clipped']
    for margin in (24,72,144):
        outer = np.s_[y-margin:y+h+margin,x-margin:x+w+margin]
        assert min(y,x)>=margin
        local = np.s_[margin:margin+h,margin:margin+w]
        df = {**d, 'cfa':cfa_full[outer], 'valid':valid_full[outer]}
        dn = dn_full[outer]
        valid = df['valid']
        decode = gain.split.replay.decoder(df,path)
        pred,use,*_ = gain.split.separate(df,dn,valid,decode,df['maximum'])
        donor = gain.own(pred['outer'],df['cfa'])
        observed = dn.astype(float)/df['maximum']*df['wb'][df['cfa']]
        correction,_ = gain.colour_gains(donor,observed,valid,df['cfa'])['same']
        offer = (donor*correction*df['maximum']/df['wb'][df['cfa']]).astype(np.float32)
        use_raw = use & ~valid
        updated = use_raw & (offer>dn)
        report[str(margin)] = {
            'roi_raw_clipped': int((~valid[local]).sum()),
            'roi_rgb_eligible':int(use[local].sum()),
            'roi_raw_eligible':int(use_raw[local].sum()),
            'roi_raw_raised':int(updated[local].sum()),
            'crop_raw_raised':int(updated.sum()),
        }
    Path(output).write_text(json.dumps({
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'margins':report,
    },indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
