"""Fixed-target hydrangea diagnostics using existing cached inputs only."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.optimize import least_squares

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(ROOT))
import review_common_blend as common
import review_factor_reachability as factor
from raw_first_real import encode, orient


def new_candidates(before, base, harmonic, coeff):
    old, guards = factor.build(base, harmonic, coeff, before)
    active = np.any(harmonic != base, axis=-1)
    y0 = base @ coeff
    y1 = harmonic @ coeff
    valid = active & (base > 0).all(-1) & (harmonic > 0).all(-1) & (y0 > 0) & (y1 > 0)
    ratio = np.zeros_like(y0, dtype=np.float64)
    ratio[valid] = np.log(y1[valid] / y0[valid])
    weight = gaussian_filter(valid.astype(float), 3.)
    smooth = np.divide(gaussian_filter(ratio, 3.), weight, out=np.zeros_like(weight), where=weight > 1e-8)
    colour = old['colour_only']
    result = colour.copy()
    gain = np.exp(smooth[valid])
    result[valid] = colour[valid] * gain[:, None]
    # The product remains in the same camera colour direction.  Reapply the
    # existing G floor uniformly, because a negative gain can lower G.
    g = result[..., 1]
    floor = valid & (g < before[..., 1]) & (g > 0)
    result[floor] *= (before[..., 1][floor] / g[floor])[:, None]
    assert np.array_equal(result[~valid], colour[~valid])
    assert np.isfinite(result).all()
    neutral = np.ones(3) / np.sum(coeff)
    muted = result.copy()
    luminance = result[valid] @ coeff
    muted[valid] = .9 * result[valid] + .1 * luminance[:, None] * neutral
    g = muted[...,1]
    muted_floor = valid & (g < before[...,1])
    muted[muted_floor] *= (before[...,1][muted_floor] / g[muted_floor])[:,None]
    assert np.array_equal(muted[~valid], colour[~valid]) and np.isfinite(muted).all()
    floor_shortfall = max(0., *(float(np.max(before[...,1][valid].astype(np.float64) - image[...,1][valid], initial=0.))
                               for image in (result, muted)))
    assert floor_shortfall < 1e-12, floor_shortfall
    return {'fusion':base, 'harmonic':harmonic, 'colour_only':colour,
            'colour_smoothed_y':result, 'muted_10_percent':muted}, {
        'old_floor_counts':guards, 'smooth_y_floor_count':int(floor.sum()),
        'muted_floor_count':int(muted_floor.sum()),
        'max_g_floor_shortfall':floor_shortfall,
        'smooth_eligible':int(valid.sum()), 'outside_colour_only_bit_equal':True}


def photo(case_name, coord, reference_name, dest):
    d, before, base, harmonic, valid, active = common.crop_data(case_name, coord)
    target, covered, alignment = common.align(Image.open(common.ROOT/reference_name), encode(before, d, -3))
    options, guard = new_candidates(before, base, harmonic, d['y_coeff'])
    images = {k:orient(v @ d['transform'].T, int(d['flip'])) for k,v in options.items()}
    y_ref = target @ common.Y
    y_base = images['fusion'] @ common.Y
    halo = orient(binary_dilation(~valid | active, iterations=6), int(d['flip']))
    anchors = covered & ~halo & (y_ref > .02) & (y_ref < .85) & (y_base > 0) & (images['fusion'] >= 0).all(-1)
    assert anchors.sum() >= 50
    gain = float(np.median(y_ref[anchors] / y_base[anchors]))
    # One robust regression, fitted only to unaffected exterior and reused for
    # every image.  It describes display rendering, not camera response.
    x = np.log(y_base[anchors]); y = np.log(y_ref[anchors])
    fit = least_squares(lambda p: p[0] + p[1] * x - y, [np.log(gain), 1.], loss='soft_l1', f_scale=.1)
    assert fit.success and np.isfinite(fit.x).all() and fit.x[1] > 0.
    region = covered & orient(binary_dilation(~valid, iterations=4), int(d['flip'])) & (y_ref > .01) & (y_ref < .95)
    mask = region.copy()
    for v in images.values():
        mask &= (v >= 0).all(-1) & ((v @ common.Y) > 0)
    assert mask.any()
    target_hf = y_ref - gaussian_filter(y_ref, 1.5)
    measured = {}
    for name, img in images.items():
        yi = img @ common.Y
        row = {'colour_direction':float(abs(img[mask]/yi[mask,None] - target[mask]/y_ref[mask,None]).mean()),
               'mean_colour_spread_per_Y':float((np.ptp(img[mask],axis=-1)/yi[mask]).mean())}
        for label, yy in [('gain', gain * yi), ('robust_power', np.exp(fit.x[0]) * np.maximum(yi, 1e-12) ** fit.x[1])]:
            hf = yy-gaussian_filter(yy, 1.5)
            row[label] = {'luma_mae':float(abs(yy[region]-y_ref[region]).mean()),
                          'detail_mae':float(abs(hf[region]-target_hf[region]).mean())}
        measured[name] = row
    panels = [('target', factor.srgb_encode(target))]
    panels += [(name, factor.srgb_encode(img*gain)) for name,img in images.items()]
    width = 260
    canvas = Image.new('RGB',(width*3,(width+24)*2),(24,24,24))
    pen = ImageDraw.Draw(canvas)
    for i,(name, arr) in enumerate(panels):
        x0=(i%3)*width; y0=(i//3)*(width+24)
        pen.text((x0+5,y0+5),name,fill='white')
        canvas.paste(Image.fromarray(arr).resize((width,width),Image.Resampling.LANCZOS),(x0,y0+24))
    canvas.save(dest/f'{case_name}-panel.png')
    return {'alignment':alignment, 'external_reference_note':'fixed display reference, not RAW ground truth; tone fit uses exterior anchors only',
            'target_mean_colour_spread_per_Y':float((np.ptp(target[mask],axis=-1)/y_ref[mask]).mean()),
            'score_pixels':int(region.sum()),'colour_pixels':int(mask.sum()),'anchor_pixels':int(anchors.sum()),
            'calibration':{'gain':gain, 'robust_log_intercept':float(fit.x[0]),'robust_log_slope':float(fit.x[1])},
            'guards':guard,'metrics':measured}


if __name__=='__main__':
    dest=Path(sys.argv[1])
    assert dest.is_dir()
    cases={
        'petals':photo('flower_petals',(3168,6528,300),'0-1.png',dest),
        'leaf':photo('flower_leaf',(4300,1850,600),'1-0.png',dest),
    }
    (dest/'flower-targets.json').write_text(json.dumps({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':cases},indent=2,allow_nan=False)+'\n')
