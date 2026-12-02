"""Test a paired clipping intervention on the frozen Sun and magenta ROIs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter
from scipy.optimize import least_squares
from scipy.special import expit

prototype = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(prototype))
import raw_first_real as real
from evaluate_highlight_recovery import camera_to_srgb


def load_sun():
    with (real.C/'sun'/'inputs.npz').open('rb') as f, np.load(f) as data:
        d = dict(data)
    with np.load(real.C/'sun'/'result.npz') as data:
        d['current'] = data['ratio']
    path = real.R/'tests/results/local-highlight-fill-v2/linear.npz'
    with np.load(path) as ref:
        assert all(np.array_equal(ref[key], d[key]) for key in ('mosaic', 'cfa', 'valid'))
        d['target'], d['target_area'] = ref['colour-y'], ref['affected']
    return d, real.demosaicer(d, 'sun')[0], -6


def load_magenta():
    info = json.loads((prototype/'review-20261123/review-refinement.json').read_text())
    y, x, h, w = info['magenta']['crop']
    margin = 24
    outer = np.s_[y-margin:y+h+margin, x-margin:x+w+margin]
    roi = np.zeros((h+2*margin, w+2*margin), bool)
    roi[margin:-margin, margin:-margin] = True
    archive = real.R/'tests/results/highlight_recovery_v3/cache/magenta.npz'
    with np.load(archive) as z:
        cfa = z['cfa'][outer]
        d = {
            'roi': roi, 'cfa': cfa, 'valid': ~z['clipped'][outer],
            'mosaic': (z['mosaic'][outer].astype(np.float32)-z['black_levels'][cfa])/float(z['maximum']),
            'wb': z['wb'], 'before': z['rgb'][outer], 'current': z['current'][outer],
            'transform': camera_to_srgb(z['matrix']), 'maximum': float(z['maximum']),
        }
    assert np.count_nonzero(roi & ~d['valid']) == 5542
    d['y_coeff'] = np.array([.2126, .7152, .0722]) @ d['transform']
    info = json.loads((real.R/'tests/results/local-fill-gallery-v1/results.json').read_text())['cases']['magenta']
    d.update(exposure=info['exposure'], flip=info['flip'])
    source = Path('/Users/uniuyuni/PythonProjects/ShadeWave_proto/photos/X-T5/2026/2026-06-06 Shimomaruko/_DSF4164.RAF')
    pattern = np.array([int(v) for v in real.subprocess.check_output(
        [str(real.EXE), str(source)],text=True).split()]).reshape(6,6)
    yy, xx = np.indices(cfa.shape)
    dy, dx = next(
        (i,j) for i in range(6) for j in range(6)
        if np.array_equal(cfa, pattern[(yy+i)%6,(xx+j)%6])
    )
    top, left = margin+dy, margin+dx
    wr, wg, wb = d['wb']
    wb4 = np.array([wr,wg,wb,wg], np.float32)

    def decode(raw):
        padded = np.pad(raw, ((top,margin),(left,margin)), mode='reflect')
        full = real.native.demosaic(padded, source, wb4, d['maximum'])
        return full[top:top+raw.shape[0], left:left+raw.shape[1]].copy()

    return d, decode, -4


def model(p, coords, profile):
    x, y, c = coords
    cx, cy = p[:2]
    bg, height, rx, ry = p[2:14].reshape(4,3)
    r2 = ((x-cx)/rx[c])**2 + ((y-cy)/ry[c])**2
    shape = np.exp(-.5*r2) if profile == 'gaussian' else expit((1-r2)/p[14])
    return bg[c] + height[c] * shape


def fit(d, profile):
    raw, valid, cfa, roi = (d[k] for k in ('mosaic','valid','cfa','roi'))
    lost = ~valid
    sy, sx = np.where(lost & roi)
    cy, cx = np.median(sy), np.median(sx)
    scale = max((np.ptp(sx)+np.ptp(sy))/4, 6)
    yy, xx = np.indices(raw.shape)
    x, y = (xx-cx)/scale, (yy-cy)/scale
    region = roi & (x*x + y*y < 2.5**2)
    # Spatial folds use whole blocks so neighbouring pixels cannot leak into the test.
    training = region & ((yy//8+xx//8)%3 != 0)
    evaluation = region & ~training & valid
    coords = x[training], y[training], cfa[training]
    obs, good = raw[training], valid[training]
    p0 = np.r_[0.,0., [.10]*3, [1.25]*3, [.83]*6]
    lo = np.r_[[-.65]*2, [0.]*3, [0.]*3, [.12]*6]
    hi = np.r_[[.65]*2, [1.0]*3, [15.]*3, [4.]*6]
    if profile == 'soft-disc':
        p0, lo, hi = np.r_[p0,.30], np.r_[lo,.015], np.r_[hi,1.20]

    def errors(p):
        residual = model(p,coords,profile)-obs
        return np.where(good,residual,np.minimum(residual,0.))

    out = least_squares(errors, p0, bounds=(lo,hi), loss='soft_l1',
                        f_scale=.035, max_nfev=120)
    field = model(out.x,(x,y,cfa),profile)
    report = {
        'fit_converged': bool(out.success), 'validation_sites': int(evaluation.sum()),
        'heldout_raw_mae': float(abs(field[evaluation]-raw[evaluation]).mean()),
        'bounds_active': int(np.count_nonzero(out.active_mask)),
        'predicted_raw_peak': float(field[roi].max()),
        'clipped_bound_shortfall_mae': float(np.maximum(raw[lost&roi]-field[lost&roi],0).mean()),
    }
    return field, report


def fixed_y(base, source, area, coeff, green_floor=None, taper=None):
    output = base.astype(float).copy()
    old_y = base.astype(float) @ coeff
    new_y = source @ coeff
    eligible = area & (old_y > 0) & (new_y > 0)
    eligible &= (base >= 0).all(-1) & (source >= 0).all(-1)
    candidate = source[eligible] * (old_y[eligible]/new_y[eligible])[:,None]
    if taper is not None:
        candidate = base[eligible] + taper[eligible,None]*(candidate-base[eligible])
    short = np.zeros(eligible.sum(), bool)
    if green_floor is not None:
        short = candidate[:,1] < green_floor[eligible] - 1e-9
    output[eligible] = np.where(short[:,None],base[eligible],candidate)
    assert np.array_equal(output[~area], base[~area])
    np.testing.assert_allclose(output @ coeff, old_y, atol=2e-12, rtol=1e-12)
    return output, int(short.sum())


def evaluate(name, loader):
    d, decode, ev = loader()
    raw, valid, roi, cfa = (d[k] for k in ('mosaic','valid','roi','cfa'))
    before, baseline, coeff = d['before'], d['current'], d['y_coeff']
    lost = ~valid
    band = binary_dilation(lost,iterations=6)
    edit = roi & band
    centre = roi & binary_erosion(band,iterations=6)
    ring = edit & ~centre
    exterior = roi & ~band
    untouched_chroma = (before >= 0).all(-1) & ((before@coeff)>.1)
    visible_magenta = untouched_chroma & (before[...,0] > 1.15*before[...,1])
    visible_magenta &= before[...,2] > 1.15*before[...,1]
    weights = np.clip(distance_transform_edt(band)/6,0,1)
    control = decode(raw)
    rgb = {'before': before, 'fusion': baseline}
    if 'target' in d:
        rgb['approved 3'] = d['target']
    report = {'pixels': [int(m.sum()) for m in (centre,ring,exterior)],
              'crop_redecode_mae': float(abs(control[roi]-before[roi]).mean()), 'models': {}}
    for profile in ('gaussian','soft-disc'):
        model_raw, meta = fit(d,profile)
        # Same measured input in both arms. Only censored samples can be raised.
        filled = raw.copy()
        replace = lost & roi
        filled[replace] = np.maximum(raw[replace],model_raw[replace])
        assert np.array_equal(filled[~replace],raw[~replace]) and (filled>=raw).all()
        delta = decode(filled).astype(float)-control
        new = before.astype(float)+weights[...,None]*delta
        out, _ = fixed_y(baseline,new,edit,coeff)
        rgb[profile] = out
        # Fade the resulting colour as well as the decoder residual. Otherwise
        # baseline chroma is replaced abruptly even where the residual is tiny.
        tapered, _ = fixed_y(baseline,new,edit,coeff,taper=np.clip((weights-1/6)*1.2,0,1))
        rgb[profile+' / taper'] = tapered
        if name == 'sun':
            guarded, rejected = fixed_y(baseline,new,edit,coeff,before[...,1])
            rgb[profile+' / G floor'] = guarded
            meta['floor_rejected'] = rejected
        meta['clipped_sites_raised'] = int((filled>raw).sum())
        report['models'][profile] = meta

    metrics = {}
    cy, cx = np.indices(raw.shape)
    k = cfa
    source = raw*d['wb'][k]
    q_mask = edit & visible_magenta
    q_before = np.log(np.maximum(before[..., [0,2]],1e-6)/np.maximum(before[...,1:2],1e-6))
    for key, image in rgb.items():
        row = {}
        if 'target' in d:
            m = d['target_area']
            ref = d['target']
            row['sun_3_rgb_mae'] = float(abs(image[m]-ref[m]).mean())
            row['sun_3_luma_mae'] = float(abs(((image-ref)@coeff)[m]).mean())
        row['valid_cfa_mae_center_ring_exterior'] = []
        diff = abs(image[cy,cx,k]-source)
        for zone in (centre,ring,exterior):
            row['valid_cfa_mae_center_ring_exterior'].append([
                float(diff[zone&valid&(k==j)].mean()) if (zone&valid&(k==j)).any() else None
                for j in range(3)])
        q = np.log(np.maximum(image[..., [0,2]],1e-6)/np.maximum(image[...,1:2],1e-6))
        row['visible_magenta_log_colour_delta'] = np.median((q-q_before)[q_mask],axis=0).tolist() if q_mask.any() else None
        iy = image@coeff
        yy = baseline@coeff
        row['highpass_luma_delta_from_fusion'] = float(
            abs((iy-gaussian_filter(iy,1.5))-(yy-gaussian_filter(yy,1.5)))[edit].mean())
        metrics[key] = row
    report['metrics'] = metrics
    m = real.orient(roi, int(d['flip']))
    y,x = np.where(m)
    box = (x.min(), y.min(), x.max()+1, y.max()+1)
    views = [(key,real.encode(img,d,ev).crop(box).resize((280,280),Image.Resampling.NEAREST))
             for key,img in rgb.items()]
    panel = Image.new('RGB',(280*len(views),306),(22,22,22))
    pen = ImageDraw.Draw(panel)
    for i,(key,img) in enumerate(views):
        panel.paste(img,(280*i,26))
        pen.text((280*i+6,7),key,fill='white')
    return report,panel


if __name__ == '__main__':
    out = Path(sys.argv[1])
    results = {}
    for name, loader in [('sun',load_sun),('magenta',load_magenta)]:
        results[name], panel = evaluate(name,loader)
        panel.save(out/f'review-forward-real-{name}.png')
    (out/'review-forward-real.json').write_text(json.dumps({
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases':results,
    },indent=2,allow_nan=False)+'\n')
