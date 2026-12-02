"""Measure reachability of a fixed missing-colour distance gate."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import binary_dilation, distance_transform_edt
from PIL import Image, ImageDraw

root = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from review_local_holdout_1128 import read_case, decoder, candidates
from raw_first_real import encode, orient


def evaluate(name, outdir):
    d, path = read_case(name)
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    decode = decoder(d,path)
    outputs, use = candidates(d,dn,d['valid'],decode,d['maximum'])
    cfa, valid, roi = d['cfa'],d['valid'],d['roi']
    baseline = outputs['fusion']
    harmonic = outputs['harmonic']
    change = use & np.any(harmonic != baseline,axis=-1)
    radii = (2,4,8,16)
    channel_distances = np.stack([distance_transform_edt(~(valid & (cfa==k))) for k in range(3)])
    distance = channel_distances.max(axis=0)
    all_missing = channel_distances.min(axis=0)
    active = roi & binary_dilation(~valid,iterations=2)
    own_raw = ((dn/d['maximum'])*d['wb'][cfa]).astype(np.float64)
    use_reference = d.get('target_area',active)
    m = orient(roi, int(d['flip']))
    yy,xx = np.where(m)
    box = (xx.min(),yy.min(),xx.max()+1,yy.max()+1)
    pictures = {}

    def assess(key, rgb, mask):
        assert np.array_equal(rgb[~mask], baseline[~mask])
        assert np.isfinite(rgb).all()
        rgb_raw = np.take_along_axis(rgb,cfa[...,None],-1)[...,0]
        err = abs(rgb_raw-own_raw)
        scores = {
            'edited_roi': int((roi & mask).sum()),
            'edited_target_area': int((use_reference & mask).sum()),
            'valid_cfa_mae': [float(err[active&valid&(cfa==k)].mean()) if (active&valid&(cfa==k)).any() else None for k in range(3)],
        }
        if 'target' in d:
            scores['sun3_rgb_mae'] = float(abs(rgb[use_reference]-d['target'][use_reference]).mean())
        pictures[key] = rgb
        return scores

    runs = {
        'fusion': assess('fusion',baseline,np.zeros_like(change)),
        'harmonic': assess('harmonic',harmonic,change),
    }
    for radius in radii:
        for field, dist in [('any_color_missing',distance),('all_colors_missing',all_missing)]:
            gate = change & (dist>radius)
            rgb = baseline.astype(float).copy()
            rgb[gate] = harmonic[gate]
            key = f'{field}_{radius}'
            runs[key] = assess(key,rgb,gate)
    if name in ('sun','magenta'):
        picks = {'before':outputs['clip']}
        if 'target' in d:
            picks['approved 3'] = d['target']
        for k in ('fusion','harmonic','any_color_missing_4','all_colors_missing_4'):
            picks[k] = pictures[k]
        panel = Image.new('RGB',(240*len(picks),265),(22,22,22))
        label = ImageDraw.Draw(panel)
        for i,(key,im) in enumerate(picks.items()):
            view = encode(im,d,-6 if name=='sun' else -4).crop(box)
            view = view.resize((240,240),Image.Resampling.NEAREST)
            panel.paste(view,(i*240,25))
            label.text((i*240+5,6),key,fill='white')
        panel.save(outdir/f'review-support-gate-{name}.png')
    return runs


def heldout_sun():
    d,path = read_case('sun')
    dn = np.rint(d['mosaic']*d['maximum']).astype(np.float32)
    known = d['roi'] & ~binary_dilation(~d['valid'],iterations=4)
    white = int(np.floor(np.quantile(dn[known],.97)))
    hidden = d['valid'] & (dn>white)
    clipped = dn.copy()
    clipped[hidden] = white
    valid = d['valid'] & ~hidden
    area = known & binary_dilation(hidden & known,iterations=2)
    decode = decoder(d,path)
    truth = decode(dn).astype(np.float64)
    outputs,use = candidates(d,clipped,valid,decode,white)
    nearest = np.stack([distance_transform_edt(~(valid & (d['cfa']==k))) for k in range(3)])
    Y = d['y_coeff']
    yt = truth@Y
    ht = yt-gaussian_filter(yt,1.5)
    fusion = outputs['fusion'].astype(np.float64)
    harmonic = outputs['harmonic']
    masks = {'fusion':np.zeros_like(use), 'harmonic':use,
             'any_missing_2':use&(nearest.max(axis=0)>2),
             'all_missing_2':use&(nearest.min(axis=0)>2)}
    zones = {'support_boundary': area&(nearest.max(axis=0)<=2),
             'partial':area&(nearest.max(axis=0)>2)&(nearest.min(axis=0)<=2),
             'no_local_support':area&(nearest.min(axis=0)>2)}
    result = {}
    for key,mask in masks.items():
        img = np.where(mask[...,None],harmonic,fusion)
        y = img@Y
        h = y-gaussian_filter(y,1.5)
        step = y-yt
        seam = []
        for axis in (0,1):
            inside = np.take(zones['support_boundary'],range(area.shape[axis]-1),axis=axis)
            outside = np.take(zones['support_boundary'],range(1,area.shape[axis]),axis=axis)
            both = np.take(area,range(area.shape[axis]-1),axis=axis)&np.take(area,range(1,area.shape[axis]),axis=axis)
            seam.extend(abs(np.diff(step,axis=axis))[both&(inside!=outside)].tolist())
        result[key] = {'support_crossing_step':{'pairs':len(seam),'abs_y_step_error':float(np.mean(seam))}}
        for label,m in zones.items():
            if not m.any():
                result[key][label] = {'count':0}
                continue
            result[key][label] = {
                'count':int(m.sum()), 'edited':int((mask&m).sum()),
                'rgb_MAE':float(abs(img[m]-truth[m]).mean()),
                'q_MAE':float(abs(img[m]/y[m,None]-truth[m]/yt[m,None]).mean()),
                'hf_luma_MAE':float(abs(h[m]-ht[m]).mean()),
            }
    return result


if __name__ == '__main__':
    out = Path(sys.argv[1])
    values = {name:evaluate(name,out) for name in ('sun','magenta','sky')}
    (out/'review-support-gate.json').write_text(json.dumps({
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases':values,
        'sun_holdout_97':heldout_sun(),
    },indent=2,allow_nan=False)+'\n')
