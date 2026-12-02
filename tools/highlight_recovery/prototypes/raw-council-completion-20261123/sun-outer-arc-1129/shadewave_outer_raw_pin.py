"""Reproject the outer-ring proposal onto missing CFA only, then decode."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'sun-outer-arc-1129'), str(P)]
import shadewave_sun_anchor_split as split
from appearance_local_curvature import scene
from appearance_second_sun import RAW


def own(rgb, cfa):
    return np.take_along_axis(rgb, cfa[..., None], -1)[..., 0]


def estimate_gain(donor, observed, valid):
    use = valid & (donor>0.) & (observed>0.) & np.isfinite(donor)
    log_ratio = np.zeros(valid.shape)
    log_ratio[use] = np.log(observed[use]/donor[use])
    kernel = dict(sigma=1.5, radius=3, mode='constant')
    numerator = gaussian_filter(log_ratio, **kernel)
    denominator = gaussian_filter(use.astype(float), **kernel)
    log_gain = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                         where=denominator>0.)
    return np.exp(log_gain)


def reproject(d, dn, valid, decode, pred, use, donor_key, gain):
    cfa = d['cfa']
    measured = dn.astype(float)/d['maximum']*d['wb'][cfa]
    donor_obs = own(pred[donor_key], cfa)
    correction = estimate_gain(donor_obs, measured, valid) if gain else 1.
    offer = donor_obs*correction*d['maximum']/d['wb'][cfa]
    edit = use & ~valid & (offer>dn) & np.isfinite(offer)
    filled = dn.copy()
    filled[edit] = offer[edit]
    assert np.array_equal(filled[valid].view(np.uint32), dn[valid].view(np.uint32))
    assert np.array_equal(filled[~edit].view(np.uint32), dn[~edit].view(np.uint32))
    assert (filled>=dn).all() and np.isfinite(filled).all()
    restored = decode(filled).astype(float)
    before = pred['clip'].astype(float)
    apply = use & binary_dilation(edit, iterations=3)
    apply &= ~np.signbit(before).any(-1)
    out = before.copy()
    out[apply] = restored[apply]
    assert np.array_equal(out[~apply].view(np.uint64), before[~apply].view(np.uint64))
    assert np.isfinite(out).all()
    return out, {'raw_raised_sites': int((filled>dn).sum()),
                 'rgb_applied': int(apply.sum()),
                 'measured_site_changes': 0, 'peak_raw_over_nominal': float(filled.max()/d['maximum'])}


def compare(d, dn, valid, decode, white, reference, area, line=None):
    pred,use,*_ = split.separate(d,dn,valid,decode,white)
    cfa = d['cfa']
    cuts = np.stack([distance_transform_edt(~(valid & (cfa==k))) for k in range(3)])
    one = (cuts<=3.).sum(0)==1
    observed = dn.astype(float)/d['maximum']*d['wb'][cfa]
    keep = use & valid
    staged = pred['outer'].copy()
    yy,xx = np.nonzero(keep)
    staged[yy,xx,cfa[keep]] = observed[keep]
    assert np.array_equal(own(staged,cfa)[keep], observed[keep])
    pred['rgb_cfa_pin'] = staged
    meta = {}
    for donor in ('harmonic','outer'):
        for gain in (False, True):
            key = f'raw_{donor}'+('_gain' if gain else '')
            pred[key], meta[key] = reproject(d,dn,valid,decode,pred,use,donor,gain)
    score = {}
    boundary = split.replay.distance(valid,cfa)<=2.
    for key,img in pred.items():
        if key in ('inner', 'masked_native', 'outer_colour', 'outer_luminance'):
            continue
        row = split.replay.seam_metrics(img,reference,d['y_coeff'],area,boundary)
        sample = own(img,cfa)
        row.update(meta.get(key,{}))
        row['one_colour_rgb_mae'] = float(abs(img-reference)[area & one].mean()) if (area & one).any() else None
        own_area = one & use & valid & area
        row['one_colour_valid_own_mae'] = float(abs(sample-observed)[own_area].mean()) if own_area.any() else None
        if line is not None:
            row['line_y_mae'] = float(abs((img-reference) @ d['y_coeff'])[line].mean())
        score[key] = row
    return score


def real_case(name):
    d,path = split.replay.read_case(name)
    decode = split.replay.decoder(d,path)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    valid = d['valid']
    known = d['roi'] & ~binary_dilation(~valid,iterations=4)
    white = int(np.floor(np.quantile(dn[known],.97)))
    held = valid & (dn>white)
    clipped = dn.copy()
    clipped[held] = white
    area = known & binary_dilation(held & known,iterations=2)
    result = {}
    if name == 'sun':
        result['approved'] = compare(d,dn,valid,decode,d['maximum'],d['target'],d['target_area'])
    result['holdout97'] = compare(d,clipped,valid & ~held,decode,white,decode(dn),area)
    return result


def synthetic(sensor,phase,kind):
    d,_,truth,area,line = scene(sensor,phase,kind)
    path = RAW['_DSF4124' if sensor=='xtrans' else 'IMGP1858']
    d['maximum'] = 16383.
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    return compare(d,dn,d['valid'],split.replay.decoder(d,path),d['maximum'],truth,area,line)


def main():
    target = split.replay.WORKTREE/'tests/results/local-highlight-fill-v2/linear.npz'
    assert hashlib.sha256(target.read_bytes()).hexdigest() == 'f0eb010bd462001f9b6d669ed4c94aa74782b66a89c452f26d211b40df98387a'
    data = {**real_case('sun'), 'magenta97':real_case('magenta')['holdout97']}
    for s in ('bayer','xtrans'):
        for p in (0,1):
            data[f'{s}_{p}'] = synthetic(s,p,'reflection')
        data[f'warm_{s}'] = synthetic(s,0,'warm')
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases': data,
    },indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
