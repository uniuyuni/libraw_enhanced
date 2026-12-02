"""Synthetic exposure bracket holdout; no original RGB enters reconstruction."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

O = Path(__file__).resolve().parent
R = Path('/Users/uniuyuni/PythonProjects/ShadeWave')
P = O.parent / 'raw-ratio-propagation-20261117'
sys.path[:0] = [str(P), str(R/'scripts')]
import highlight_trial_native as native
from evaluate_highlight_recovery import sensor_metadata
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_loca_ratio_control import load
from evaluate_sun_no_rb import apply
from highlight_gate_trials import retain_green
from local_highlight_fill import derive_preserve_mask
from ratio_fusion import propagate as fuse
from ratio_hull import propagate as hull

RAW = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/highlight recovery/_DSF3426.RAF')
D = R/'tests/results/no-rb-synthetic'
LIB = D/'bridge/no-rb.dylib'
WB = np.ones(4, np.float32)
Y = np.array([.2126,.7152,.0722])
GAIN = 1.15
MAXIMUM = 15361.
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def outputs(mosaic, cfa):
    valid = mosaic < 1
    before = native.demosaic(mosaic, RAW, WB, MAXIMUM)
    stage = apply(lib, before, .5, 3)
    w = headroom_weight(mosaic,cfa,~valid,WB[:3])
    source,_ = retain_green(before,stage,masked_recovery(before,stage,w),w)
    core = derive_preserve_mask(valid,cfa)
    args = (mosaic,cfa,valid,WB[:3],before,source,w,core)
    return dict(before=before, base=source, hull=hull(*args)[0], fusion=fuse(*args,y_coeff=Y)[0])


lib = load(LIB)
meta = sensor_metadata(RAW)
pattern = np.asarray(meta['raw_pattern']); yy,xx = np.indices((192,192))
actual_cfa = pattern[(yy+meta['top_margin'])%6,(xx+meta['left_margin'])%6]
results = {}
for name in ('warm_to_neutral','true_magenta','colour_boundary'):
    path = D/(name+'.npz')
    with np.load(path) as archive:
        m = archive['mosaic']; cfa = archive['cfa']
    assert np.array_equal(cfa,actual_cfa)
    # Retire newly clipped sites before demosaic, statistics, masks, and fits.
    over = np.minimum(m.astype(float)*GAIN, 1).astype(np.float32)
    held = (m < 1) & (over == 1)
    predictions = outputs(over,cfa)
    with np.load(path) as archive:
        target = archive['truth'] * GAIN
    true_y = target@Y
    region = binary_dilation(m==1, iterations=8)&(target.min(-1)<1)&(true_y>0)
    inner = region & (m==1)
    assert held.any() and inner.any() and not np.any(held&inner)
    expected = m.astype(float)*GAIN
    metrics = {}
    for label, rgb in predictions.items():
        site = np.take_along_axis(rgb,cfa[...,None],axis=-1)[...,0]; lum = rgb@Y
        assert np.isfinite(rgb).all() and np.all(lum[region]>0)
        residual = np.abs(site-expected)
        metrics[label] = dict(held_CFA_MAE=float(residual[held].mean()),
            held_CFA_by_color=[float(residual[held&(cfa==k)].mean()) if np.any(held&(cfa==k)) else None for k in range(3)],
            inner_q_MAE=float(np.abs(rgb[inner]/lum[inner,None]-target[inner]/true_y[inner,None]).mean()),
            inner_RGB_MAE=float(np.abs(rgb[inner]-target[inner]).mean()))
    def rank(key): return sorted(metrics, key=lambda label: metrics[label][key])
    results[name] = dict(held=int(held.sum()), inner=int(inner.sum()), metrics=metrics,
                         rankings={key:rank(key) for key in ('held_CFA_MAE','inner_q_MAE','inner_RGB_MAE')}, input_sha256=sha(path))
report = dict(gain=GAIN, maximum=MAXIMUM, results=results, code_sha256=sha(Path(__file__)), bridge_sha256=sha(LIB),
  limitations='Fixed synthetic exposure increase creates real censoring at white, not missing-at-random data. Assesses whether prediction of newly clipped sites ranks color or RGB quality in the disjoint original saturation domain. X-Trans only; the RAF supplies the native header, no camera pixels.')
(O/'bracket-holdout.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for n,v in results.items(): print(n,v['held'],v['inner'],v['rankings'])
