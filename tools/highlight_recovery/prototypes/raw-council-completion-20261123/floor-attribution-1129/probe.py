"""CPU-only RAW prediction/floor attribution for fixed magenta and red crops.

The magenta equations reproduce the fitted-detail hard RAW predictor. Red uses
its existing local and four-origin predictors. Holdout truth is used only for
scoring; native clipped samples have no known ground truth.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(ROOT))
from review_local_holdout_1128 import read_case
from shadewave_red_first import source, local_red, symmetric_red


def magenta_predictions(dn, maximum, valid, cfa):
    """Instrument missing_with_blue(fitted_detail=True, raw_taper=False)."""
    raw = dn / maximum
    blue = valid & (cfa == 2) & (raw > 0)
    count = gaussian_filter(blue.astype(float), 1.2)
    values = gaussian_filter(np.where(blue, raw, 0.).astype(float), 1.2)
    b = np.divide(values, count, out=np.zeros_like(values), where=count > 1e-8)
    supporting = (count > .07) & (b > .02)
    log_b = np.log(np.maximum(b, .02))
    blue_detail = log_b - gaussian_filter(log_b, 1.5)
    slow = log_b - blue_detail
    pred = np.full(dn.shape, np.nan)
    for k in (0, 1):
        same = valid & (cfa == k) & (raw > 0) & supporting
        ratio = np.zeros(raw.shape)
        ratio[same] = np.log(raw[same]) - slow[same]
        support = gaussian_filter(same.astype(float), 3.)
        field = gaussian_filter(ratio, 3.)
        q = np.divide(field, support, out=np.zeros_like(field), where=support > .02)
        use = (~valid) & (cfa == k) & supporting & (support > .04) & (dn >= 0)
        slope = 0.
        if same.any():
            fill = gaussian_filter(np.where(same, np.log(np.maximum(raw, 1e-8)), 0.), 1.2)
            local_count = gaussian_filter(same.astype(float), 1.2)
            own_log = np.divide(fill, local_count, out=slow.copy(), where=local_count > .08)
            own_detail = own_log - gaussian_filter(own_log, 1.5)
            fit = same & (local_count > .12) & (support > .04)
            energy = float(np.sum(blue_detail[fit] ** 2))
            if energy > 1e-8:
                slope = float(np.clip(np.sum(own_detail[fit] * blue_detail[fit]) / energy, 0., 1.))
        pred[use] = maximum * np.exp(slow[use] + q[use] + slope * blue_detail[use])
    return pred


def stats(mask, dn, pred, truth, held):
    n = int(mask.sum())
    scored = mask & held
    result = {'count': n, 'held_count': int(scored.sum())}
    if scored.any():
        result['floor_mae_dn'] = float(np.abs(dn[scored] - truth[scored]).mean())
        output = dn.copy()
        supported = np.isfinite(pred)
        output[supported] = np.maximum(dn[supported], pred[supported])
        result['constrained_mae_dn'] = float(np.abs(output[scored] - truth[scored]).mean())
        if np.isfinite(pred[scored]).all():
            result['prediction_mae_dn'] = float(np.abs(pred[scored] - truth[scored]).mean())
    return result


def summarize(dn, valid, cfa, roi, pred, truth, held, target_colours):
    result = {}
    for k in target_colours:
        missing = roi & ~valid & (cfa == k)
        valid_colour = valid & (cfa == k)
        distance = (distance_transform_edt(~valid_colour) if valid_colour.any()
                    else np.full(dn.shape, np.inf))
        bins = {'all': np.ones(dn.shape, bool), 'le_2': distance <= 2,
                'gt_2_le_4': (distance > 2) & (distance <= 4),
                'gt_4_le_8': (distance > 4) & (distance <= 8), 'gt_8': distance > 8}
        categories = {'no_prediction': ~np.isfinite(pred),
                      'supported_at_or_below_floor': np.isfinite(pred) & (pred <= dn),
                      'supported_raised': np.isfinite(pred) & (pred > dn)}
        result[str(k)] = {name: {label: stats(missing & in_bin & category, dn, pred, truth, held)
                                for label, category in categories.items()}
                          for name, in_bin in bins.items()}
    return result


def magenta():
    d, _ = read_case('magenta')
    maximum, cfa, roi = (d[k] for k in ('maximum', 'cfa', 'roi'))
    orig = np.rint(d['mosaic'] * maximum).astype(np.float32)
    valid0 = d['valid']
    known = roi & ~binary_dilation(~valid0, iterations=4)
    out = {}
    for level in ('native', .9, .97):
        dn, valid = orig.copy(), valid0.copy()
        held = np.zeros(roi.shape, bool)
        floor = None
        if level != 'native':
            floor = int(np.floor(np.quantile(orig[known], level)))
            artificial = valid0 & (orig > floor)
            dn[artificial] = floor
            valid[artificial] = False
            held = artificial & known
        pred = magenta_predictions(dn, maximum, valid, cfa)
        out[str(level)] = {'holdout_floor_dn': floor,
                           'cfa': summarize(dn, valid, cfa, roi, pred, orig, held, (0, 1, 2))}
    return out


def red():
    cases, config = source()
    item = cases['red']
    orig, valid0, roi, cfa = (item[k] for k in ('dn', 'valid', 'roi', 'cfa'))
    area0 = roi & ~binary_dilation(~valid0, iterations=4)
    domain = area0 & valid0 & (cfa == 0) & (orig > 0)
    out = {}
    for level in ('native', .9, .97):
        dn, valid = orig.copy(), valid0.copy()
        held = np.zeros(roi.shape, bool)
        floor = None
        if level != 'native':
            floor = float(np.floor(np.quantile(orig[domain], level)))
            artificial = valid0 & (cfa == 0) & (orig > floor)
            dn[artificial] = floor
            valid[artificial] = False
            held = domain & artificial
        isolated = (~valid) & (cfa == 0) & ~binary_dilation((~valid) & (cfa != 0), iterations=2)
        eligible = isolated & (dn >= 0)
        algorithms = {}
        for name, values in [('local', local_red(dn, valid, cfa)),
                             ('four_origin', symmetric_red(dn, valid, cfa, config['wb']))]:
            pred = np.where(eligible & np.isfinite(values), values, np.nan)
            algorithms[name] = summarize(dn, valid, cfa, roi, pred, orig, held, (0,))
        out[str(level)] = {'holdout_floor_dn': floor, 'algorithms': algorithms}
    return out


if __name__ == '__main__':
    output = Path(sys.argv[1])
    result = {'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'distance': 'Euclidean pixels to nearest valid photosite of the same CFA colour; calculated across padded crop',
              'scope': 'ROI missing samples; held errors only on fixed originally valid scoring domain',
              'no_prediction': 'includes ineligible sites and sites lacking finite predictor support',
              'native_reference': 'no ground-truth error for naturally missing samples',
              'magenta': magenta(), 'IMGP1299_red': red()}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
