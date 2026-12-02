"""Compare fixed demosaic, ratio and affine RAW luminance on pilot scenes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import evaluate_raw_luminance_pilot as pilot
from highlight_affine_luminance import estimate_affine, reconstruct_affine
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance
import highlight_trial_native as native

OUT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/synthetic')
SEED = 20261114


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return dict(min=None, median=None, max=None)
    return dict(min=float(values.min()), median=float(np.median(values)), max=float(values.max()))


def run(output):
    rng = np.random.default_rng(SEED)
    rows, diagnostics = [], []
    for name in ('IMGP1858', '_DSF4124'):
        cam = pilot.camera(name)
        cfa, coeff = cam['cfa'], cam['coeff']
        yy, xx = np.indices(cfa.shape)
        interior = np.zeros(cfa.shape, bool)
        interior[12:-12, 12:-12] = True
        for scene, rgb in pilot.scenes().items():
            truth = rgb @ coeff
            if np.any(truth <= 0):
                raise ValueError('Expected positive profile luminance')
            oracle = rgb / truth[..., None]
            for noise in (False, True):
                signal = rgb[yy, xx, cfa]
                variance = 1e-5 * np.maximum(signal, 0) + 1e-6 if noise else np.ones_like(signal)
                obs = signal + rng.normal(size=signal.shape) * np.sqrt(variance) if noise else signal.copy()
                valid = obs < 1.
                obs = np.minimum(obs, 1.)
                q, qanchors, qdistance, reference_rgb, qinfo = estimate_colour(obs, cfa, valid, coeff)
                a, b, aanchors, adistance, ainfo = estimate_affine(reference_rgb, qanchors, coeff)
                fields = {'ratio': q, 'oracle_q': oracle}
                results, supports, detail = {}, {}, {}
                for label, field in fields.items():
                    if np.isfinite(field).all():
                        results[label], supports[label], detail[label] = reconstruct_luminance(
                            obs, cfa, valid, field, coeff, radius=3, noise_variance=variance if noise else None)
                    else:
                        results[label] = np.full_like(signal, np.nan)
                        supports[label] = np.zeros_like(valid)
                        detail[label] = None
                if ainfo['available']:
                    results['affine'], supports['affine'], detail['affine'] = reconstruct_affine(
                        obs, cfa, valid, a, b, coeff, radius=3, noise_variance=variance if noise else None)
                else:
                    results['affine'] = np.full_like(signal, np.nan)
                    supports['affine'] = np.zeros_like(valid)
                    detail['affine'] = None
                baseline = native.demosaic(obs.astype(np.float32), cam['path'], cam['wb'], cam['maximum'])
                results['fixed_demosaic'] = baseline @ (pilot.YCOEF @ cam['transform'])
                counts = (rgb >= 1.).sum(-1)
                common = supports['ratio'] & supports['affine'] & np.isfinite(results['ratio']) & np.isfinite(results['affine'])
                for label, y in results.items():
                    for count in range(4):
                        mask = interior & (counts == count)
                        if mask.any():
                            common_mask = mask & common
                            rows.append(dict(camera=name, scene=scene, noise=noise, method=label,
                                             clipped_colours=count, pixels=int(mask.sum()),
                                             **pilot.scalar_metrics(y, truth, mask),
                                             common_pixels=int(common_mask.sum()),
                                             common_rmse=pilot.scalar_metrics(y, truth, common_mask)['rmse']))
                no_data = cv2.boxFilter(valid.astype(float), -1, (7, 7), normalize=False,
                                        borderType=cv2.BORDER_CONSTANT) == 0
                rec = dict(camera=name, scene=scene, noise=noise,
                           no_measurement_pixels=int(no_data.sum()),
                           q_anchors=int(qanchors.sum()), affine_anchors=int(aanchors.sum()),
                           q_anchor_distance=stats(qdistance), affine_anchor_distance=stats(adistance),
                           q_info=qinfo, affine_info=ainfo, methods={})
                for label in ('ratio', 'affine', 'oracle_q'):
                    supported, y, d = supports[label], results[label], detail[label]
                    rec['methods'][label] = dict(unsupported=int((~supported).sum()),
                        finite_in_no_measurement=int(np.isfinite(y[no_data]).sum()),
                        negative_supported=int((supported & (y < 0)).sum()),
                        nonfinite_supported=int((supported & ~np.isfinite(y)).sum()),
                        intercept_variance_factor=stats(d['intercept_variance_factor'][supported]) if d else stats([]))
                    if np.isfinite(y[no_data]).any():
                        raise RuntimeError(f'{label} silently filled an unmeasured region')
                diagnostics.append(rec)
                if not noise:
                    arrays = dict(truth=truth, clipped_colours=counts, q_anchors=qanchors,
                                  affine_anchors=aanchors, q_anchor_distance=qdistance,
                                  affine_anchor_distance=adistance, no_measurements=no_data, valid=valid,
                                  **results)
                    for label in supports:
                        arrays[label+'_support'] = supports[label]
                        if detail[label] is not None:
                            arrays.update({label+'_'+k: v for k, v in detail[label].items()})
                    np.savez_compressed(output / f'{name}__{scene}.npz', **arrays)
                print(name, scene, 'noise', noise, flush=True)
    with (output / 'synthetic-metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False))
    return rows, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows, diagnostics = run(args.output)
    files = [Path(__file__), Path(pilot.__file__), Path(__file__).with_name('highlight_affine_luminance.py'),
             Path(__file__).with_name('highlight_luminance_colour.py'), Path(__file__).with_name('highlight_raw_luminance.py')]
    manifest = dict(version='0.1.0', seed=SEED, conditions=len(diagnostics), metric_rows=len(rows),
                    raw_clip=1., fit_radius=3, noise_variance='1e-5*max(signal,0)+1e-6',
                    no_noise_weights='unit weights', reference_radius=5, affine_radius=12,
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    variance_note='Conditional on fixed colour model; excludes q and A/B uncertainty',
                    oracle_note='Ground truth ratio; not a universal accuracy bound',
                    baseline_note='Unmodified native demosaic, X-Trans uses validated alternate camera header if required')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
