"""CPU-only stage attribution; usage: pixi run python SCRIPT OUTPUT.json.

Native reference is the unmodified decode, not unknown unclipped truth. Artificial
holdouts replay the original fixed ROI, masks, quantiles, and four-origin repair.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(ROOT), str(ROOT / 'red-independent-1129')]
import shadewave_red_first as red
import shadewave_red_independent_1129 as independent
from review_local_holdout_1128 import decoder, recover


def avg(v):
    return float(np.mean(v)) if v.size else None


def run(item, cfg, path, levels):
    dn, valid, cfa, roi = (item[k] for k in ('dn', 'valid', 'cfa', 'roi'))
    decode = decoder({**cfg, 'cfa': cfa}, path)
    truth = decode(dn)
    allowed = roi & ~binary_dilation(~valid, iterations=4)
    domain = allowed & valid & (cfa == 0) & (dn > 0)
    results = {}
    for level in levels:
        observed = dn.copy()
        good = valid.copy()
        held = np.zeros_like(valid)
        limit = None
        if level != 'native':
            limit = float(np.floor(np.quantile(dn[domain], level)))
            artificial = valid & (cfa == 0) & (dn > limit)
            observed[artificial] = limit
            good[artificial] = False
            held = domain & artificial
        assert np.array_equal(observed[good], dn[good])
        base = decode(observed)
        repaired, isolated = red.repair(observed, good, cfa, cfg['wb'])
        raw = repaired['four_origin']
        raised = raw > observed
        assert np.array_equal(raw[good].view(np.uint32), observed[good].view(np.uint32))
        assert np.array_equal(raw[cfa != 0].view(np.uint32), observed[cfa != 0].view(np.uint32))
        assert np.all(raw >= observed) and np.isfinite(raw).all()
        raw_rgb = decode(raw)
        reentry = {(a, g): recover(raw_rgb, cfg['threshold'], white_average=a,
                                    green_compensation=g)
                   for a in (False, True) for g in (False, True)}
        legacy = recover(base, cfg['threshold'])
        full = reentry[True, True]
        outputs = {'base': base, 'base_legacy': legacy, 'raw_direct': raw_rgb}
        outputs.update({f'raw_legacy_white_{int(a)}_green_{int(g)}': out
                        for (a, g), out in reentry.items()})
        only_r = raw_rgb.copy(); only_r[..., 0] = full[..., 0]
        only_gb = raw_rgb.copy(); only_gb[..., 1:] = full[..., 1:]
        outputs.update(legacy_only_r=only_r, legacy_only_gb=only_gb)
        # Fixed spatial taper around actually raised isolated R; no colour gate.
        dist = (distance_transform_cdt(~raised, metric='taxicab') if raised.any()
                else np.full(roi.shape, 8))
        t = np.clip((8. - dist) / 6., 0., 1.)
        weight = (t*t*(3.-2.*t)).astype(np.float32)
        weight[np.signbit(raw_rgb).any(-1) | np.signbit(full).any(-1)] = 0
        selected = weight > 0
        tapered = full.copy()
        tapered[selected] += weight[selected, None] * (raw_rgb[selected] - full[selected])
        assert np.array_equal(tapered[~selected].view(np.uint32), full[~selected].view(np.uint32))
        outputs['reentry_taper_to_raw'] = tapered
        score = (roi & binary_dilation(~good, iterations=2) if level == 'native'
                 else allowed & binary_dilation(held, iterations=2))
        Y = cfg['Y']; reference_y = truth @ Y
        reference_detail = reference_y - gaussian_filter(reference_y, 1.5)
        own = observed * cfg['wb'][cfa] / cfg['maximum']
        metrics = {}
        for name, img in outputs.items():
            y = img @ Y
            q = score & (y > 0) & (reference_y > 0) & (img >= 0).all(-1) & (truth >= 0).all(-1)
            sample = np.take_along_axis(img, cfa[..., None], axis=-1)[..., 0]
            display = img @ cfg['transform'].T
            metrics[name] = {
                'rgb_mae_to_unmodified_decode': avg(abs(img[score] - truth[score])),
                'colour_direction_mae': avg(abs(img[q] / y[q, None] - truth[q] / reference_y[q, None])),
                'detail_y_mae': avg(abs((y - gaussian_filter(y, 1.5) - reference_detail)[score])),
                'yellow_proxy_count': int((score & (display[..., 0] > .10) &
                    (display[..., 1] > display[..., 0]*.6) &
                    (display[..., 1] > display[..., 2]*1.20)).sum()),
                'measured_gb_residual': [avg(abs(sample[score & good & (cfa == k)] - own[score & good & (cfa == k)])) for k in (1, 2)],
                'delta_from_raw_per_channel_mae': [avg(abs(img[..., k][score] - raw_rgb[..., k][score])) for k in range(3)],
                'delta_from_raw_per_channel_signed': [avg(img[..., k][score] - raw_rgb[..., k][score]) for k in range(3)],
            }
        results[str(level)] = {
            'threshold_dn': limit, 'held_red': int(held.sum()), 'score_pixels': int(score.sum()),
            'isolated_roi': int((roi & isolated).sum()), 'raised_roi': int((roi & raised).sum()),
            'clipped_held_error_dn': avg(abs(observed[held] - dn[held])),
            'restored_held_error_dn': avg(abs(raw[held] - dn[held])),
            'taper_score_pixels': int((selected & score).sum()),
            'metrics': metrics,
        }
    return results


def main():
    cases, config = red.source()
    roof, roof_config = independent.roof()
    report = {
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_reference_note': 'Native unmodified decode is not unclipped truth; native metrics are relative deltas.',
        'red': run(cases['red'], config, red.path, ('native', .9, .97)),
        'roof': run(roof, roof_config, independent.header, (.9, .97)),
    }
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
