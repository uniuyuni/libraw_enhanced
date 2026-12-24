"""Small outcome-based RAW luminance experiment; production demosaic is fixed."""
from __future__ import annotations

import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_highlight_recovery import camera_to_srgb, sensor_metadata
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance
import highlight_trial_native as native

ROOT = _paths.SHADEWAVE
CACHE = ROOT / 'tests/results/highlight_recovery_v3/cache'
OUT = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-pilot')
INPUT_MANIFEST = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/inputs/raw-testset.json')
YCOEF = np.array([.2126, .7152, .0722])


def camera(name):
    record = json.loads((CACHE / f'{name}.json').read_text())
    pack = 'sky' if name == 'IMGP1858' else 'flower_petals'
    with np.load(CACHE / f'{pack}.npz') as z:
        wb = z['wb'].astype(float)
        transform = camera_to_srgb(z['matrix'])
        maximum = float(z['maximum'])
    path = Path(record['source'])
    if INPUT_MANIFEST.is_file():
        entries = json.loads(INPUT_MANIFEST.read_text())['existing_test_raws']
        matches = [r for r in entries if r['name'] == name]
        if len(matches) != 1:
            raise ValueError(f'Expected one local RAW for {name}')
        path = Path(matches[0]['path'])
    if not path.is_file():
        old_root = Path('/Users/uniuyuni/Pictures/Photos')
        path = Path('/Volumes/T7 Shield/PHOTOS 02') / path.relative_to(old_root)
    if not path.is_file():
        # Synthetic demosaic needs a camera header, not the missing scene pixels.
        # Validate an available same-camera CFA header instead of changing the
        # algorithm or silently claiming that the original photo was decoded.
        alternate = Path('/Users/uniuyuni/Pictures/Photos/X-T5/2026/2026-06-28 Suzura Select/_DSF4890.RAF')
        if name != '_DSF4124' or not alternate.is_file():
            raise FileNotFoundError(path)
        check = sensor_metadata(alternate)
        archived = record['sensor_metadata']
        if check['raw_pattern'] != archived['raw_pattern'] or check['period'] != archived['period']:
            raise ValueError('Alternate synthetic camera header has a different CFA')
        path = alternate
    meta = record['sensor_metadata']
    pattern = np.array(meta['raw_pattern'])
    period = len(pattern)
    yy, xx = np.indices((192, 192))
    cfa = pattern[(yy+meta['top_margin']) % period, (xx+meta['left_margin']) % period]
    return dict(name=name, path=str(path), cfa=cfa, wb=np.r_[wb, 1.].astype(np.float32),
                transform=transform, coeff=(YCOEF @ transform)*wb, maximum=maximum)


def scenes(size=192):
    yy, xx = np.indices((size, size), dtype=float)
    t = yy/(size-1)
    light = .08 + 1.8*t
    constant = light[..., None] * np.array([.38, 1.15, 1.12])
    sky = light[..., None] * np.stack([.38+0*t, 1.15-.18*t, 1.12+.22*t], -1)
    magenta = (.1+1.3*t)[..., None] * np.array([1.05, .24, 1.02])
    colour = np.where((xx < size/2)[..., None], [.65, 1.12, .45], [1.05, .26, .98])
    edge = (.12+1.35*t)[..., None]*colour
    edge[:, size//3:size//3+2] *= .3
    # A fully clipped patch tests unsupported estimates independently of the rim.
    edge[-40:-12, 12:40] = 2.
    return dict(constant_ramp=constant, changing_sky=sky, real_magenta=magenta,
                colour_edge_and_line=edge)


def scalar_metrics(estimate, truth, mask):
    support = mask & np.isfinite(estimate)
    error = estimate[support]-truth[support]
    return dict(coverage=float(support.sum()/max(mask.sum(), 1)),
                rmse=float(np.sqrt(np.mean(error**2))) if error.size else None,
                mae=float(np.mean(abs(error))) if error.size else None)


def run_synthetics(output):
    rows, plots, contracts = [], {}, []
    rng = np.random.default_rng(20261114)
    for camera_name in ('IMGP1858', '_DSF4124'):
        cam = camera(camera_name)
        cfa, coeff = cam['cfa'], cam['coeff']
        yy, xx = np.indices(cfa.shape)
        interior = np.zeros(cfa.shape, bool)
        interior[12:-12, 12:-12] = True
        for scene_name, truth_rgb in scenes().items():
            truth_y = truth_rgb @ coeff
            if np.min(truth_y) <= 0:
                raise ValueError('Synthetic camera RGB has nonpositive profile Y')
            oracle = truth_rgb/truth_y[..., None]
            for noise in (False, True):
                signal = truth_rgb[yy, xx, cfa]
                variance = (1e-5*np.maximum(signal, 0)+1e-6) if noise else np.ones_like(signal)
                observed = signal + rng.normal(size=signal.shape)*np.sqrt(variance) if noise else signal.copy()
                valid = observed < 1.
                observed = np.minimum(observed, 1.)
                q, anchors, distance, _, info = estimate_colour(observed, cfa, valid, coeff)
                methods = {}
                for label, field in [('oracle_q', oracle), ('estimated_q', q)]:
                    if np.isfinite(field).all():
                        y, supported, detail = reconstruct_luminance(
                            observed, cfa, valid, field, coeff, radius=3,
                            noise_variance=variance if noise else None)
                    else:
                        y = np.full_like(signal, np.nan)
                    methods[label] = y
                baseline = native.demosaic(observed.astype(np.float32), cam['path'],
                                            cam['wb'], cam['maximum'])
                methods['fixed_demosaic'] = baseline @ (YCOEF @ cam['transform'])
                # A diagnostic only: uncalibrated sensor mean, with one scalar
                # calibrated on the wholly-unclipped top band of this scene.
                mean = cv2.boxFilter(observed, -1, (12, 12), normalize=True)
                training = interior & (yy < 40)
                mean *= np.sum(mean[training]*truth_y[training])/np.sum(mean[training]**2)
                methods['raw_mean_diagnostic'] = mean
                clipped_colours = (truth_rgb >= 1).sum(-1)
                for label, y in methods.items():
                    for count in range(4):
                        mask = interior & (clipped_colours == count)
                        if mask.any():
                            rows.append(dict(camera=camera_name, scene=scene_name, noise=noise,
                                             method=label, clipped_colours=count,
                                             **scalar_metrics(y, truth_y, mask)))
                if not noise:
                    key = camera_name+'__'+scene_name
                    plots[key] = dict(truth=truth_y, **methods, anchors=anchors,
                                      colour_distance=distance, clipped_colours=clipped_colours)
                    no_data = cv2.boxFilter(valid.astype(float), -1, (7, 7), normalize=False,
                                            borderType=cv2.BORDER_CONSTANT) == 0
                    contracts.append(dict(camera=camera_name, scene=scene_name,
                        q_anchors=int(anchors.sum()), colour_normalization_error=info['normalization_error'],
                        wholly_unsupported_pixels=int(no_data.sum()),
                        unsupported_estimates=int(np.isfinite(methods['oracle_q'][no_data]).sum())))
                print(camera_name, scene_name, 'noise', noise, flush=True)
    with (output/'synthetic-metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for key, values in plots.items():
        np.savez_compressed(output/f'{key}.npz', **values)
    (output/'contracts.json').write_text(json.dumps(contracts, indent=2))
    if any(r['unsupported_estimates'] for r in contracts):
        raise RuntimeError('Unsupported regions were silently filled')
    plot_synthetics(plots, output)
    return rows


def plot_synthetics(plots, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for camera_name in ('IMGP1858', '_DSF4124'):
        fig, axes = plt.subplots(4, 2, figsize=(11, 12))
        for row, scene in enumerate(scenes()):
            values = plots[camera_name+'__'+scene]
            for label, style in [('truth', 'k-'), ('oracle_q', '--'),
                                 ('estimated_q', '-'), ('fixed_demosaic', ':'),
                                 ('raw_mean_diagnostic', '-.')]:
                # Use one side of the colour edge, not an average of two objects.
                x = slice(140, 156)
                axes[row, 0].plot(np.nanmedian(values[label][:, x], axis=1), style, label=label)
            axes[row, 0].set(title=scene, xlabel='Native image row', ylabel='Profile-linear Y')
            difference = values['estimated_q']-values['truth']
            scale = max(float(np.nanquantile(abs(difference), .98)), .005)
            image = axes[row, 1].imshow(difference, vmin=-scale, vmax=scale, cmap='coolwarm')
            axes[row, 1].set(title='Estimated-q Y error; unsupported pixels blank')
            fig.colorbar(image, ax=axes[row, 1], shrink=.75)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(camera_name+' CFA: independent luminance branch, not an adopted recovery')
        fig.tight_layout()
        fig.savefig(output/f'{camera_name}-synthetic.png', dpi=130)
        plt.close(fig)


def run_real(output):
    import libraw_enhanced as lre
    name = 'IMGP1858'
    cam = camera(name)
    with lre.imread(cam['path']) as raw:
        s = raw.sizes
        full = np.asarray(raw.raw_image).reshape(s.raw_height, s.raw_width).copy()
    box = (400, 5480, 1600, 160)
    y, x, h, w = box
    sensor = full[32+y:32+y+h, 60+x:60+x+w].astype(float)
    mosaic = (sensor-64)/16319.
    yy, xx = np.indices(mosaic.shape)
    cfa = np.array([[0, 1], [1, 2]])[(yy+y)%2, (xx+x)%2]
    valid = sensor < 16377
    q, anchors, distance, _, detail = estimate_colour(mosaic, cfa, valid, cam['coeff'])
    ymap, supported, info = reconstruct_luminance(mosaic, cfa, valid, q, cam['coeff'], radius=3)
    source = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/IMGP1858')
    trial = np.load(source/'green-linear.npy', mmap_mode='r')[y:y+h, x:x+w]
    trial_y = trial @ (YCOEF @ cam['transform'])
    np.savez_compressed(output/'IMGP1858-real-strip.npz', raw=mosaic, cfa=cfa,
                        valid=valid, q=q, anchors=anchors, distance=distance,
                        luminance=ymap, trial_y=trial_y, box=box)
    record = dict(box=box, colour=detail,
                  luminance=dict(minimum_eigen_ratio=float(info['eigen_ratio'][supported].min())
                                 if supported.any() else None),
                  supported_fraction=float(supported.mean()),
                  maximum_colour_anchor_distance=float(distance.max()),
                  note='Real sky has no ground truth; deep clipped colour is assumed. No colour image replaced.')
    (output/'real-strip.json').write_text(json.dumps(record, indent=2))
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, value in [('Trial 3', trial_y), ('RAW forward-model Y', ymap)]:
        ax.plot(np.arange(h)+y, np.nanmedian(value, axis=1), label=label)
    ax.set(xlabel='Native image row', ylabel='Profile-linear Y',
           title='Same sky strip: measured support plus assumed colour extension')
    ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'IMGP1858-real-strip.png', dpi=150); plt.close(fig)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--real', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = run_synthetics(args.output)
    record = dict(version='0.1.0', synthetic_metric_rows=len(rows),
                  source='Analytical camera RGB, exact CFA locations, fixed production demosaic',
                  oracle='Known colour supplied only in oracle_q; not a general accuracy bound',
                  limitations=['Local-plane edges may blur', 'Harmonic colour extension has no object boundary protection',
                               'No calibrated noise model or sensor knee correction', 'No production changes',
                               'Original _DSF4124 RAW is offline; synthetic X-Trans uses the validated _DSF4890 camera header'])
    if args.real:
        record['real'] = run_real(args.output)
    (args.output/'manifest.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
