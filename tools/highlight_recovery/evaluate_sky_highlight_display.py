"""Export isolated display-only highlight comparisons from the trial-3 linear image."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_highlight_recovery import display
from export_highlight_recovery_gallery import orient

SOURCE = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe/IMGP1858')
OUTPUT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/IMGP1858-highlight-display')
WEIGHTS = np.array([.2126, .7152, .0722], dtype=np.float32)
CASES = {'baseline': (0., 1.), 'weak': (.5, 1.), 'strong': (2., 1.), 'exposure-minus-1': (0., .5)}


def shoulder(rgb, strength, threshold=.18):
    """Compress positive luminance above threshold with a continuous first derivative."""
    y = rgb @ WEIGHTS
    d = np.maximum(y - threshold, 0)
    target = threshold + d / (1 + strength * d)
    scale = np.ones_like(y)
    np.divide(target, y, out=scale, where=y > threshold)
    return rgb * scale[..., None]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_path = SOURCE / 'green-linear.npy'
    source_hash = digest(source_path)
    info = json.loads((SOURCE / 'result.json').read_text())
    source = np.load(source_path, mmap_mode='r')
    transform = np.asarray(info['transform'])
    exposure = info['exposure']
    identity = np.eye(3)
    h, w = source.shape[:2]
    profiles = {'raw_y': np.arange(h)}
    records = {}
    for name, (strength, gain) in CASES.items():
        print(name, flush=True)
        result = np.empty((h, w, 3), np.uint8)
        sample_before, sample_after = [], []
        for row in range(0, h, 128):
            block = source[row:row+128]
            linear = (block @ transform.T) * (exposure * gain)
            adjusted = shoulder(linear, strength) if strength else linear
            # Preserve the original operation sequence exactly for the baseline.
            result[row:row+128] = (display(block, transform, exposure) if name == 'baseline'
                                    else display(adjusted, identity, 1.))
            y0 = linear @ WEIGHTS
            y1 = adjusted @ WEIGHTS
            sample_before.append(y0[::16, ::16].ravel())
            sample_after.append(y1[::16, ::16].ravel())
            profiles.setdefault(name + '_linear_y', []).extend(y1[:, 5580].tolist())
            profiles.setdefault(name + '_display_rgb', []).extend(result[row:row+128, 5580].tolist())
        before, after = np.concatenate(sample_before), np.concatenate(sample_after)
        bright = before > .18
        dark = ~bright
        image = Image.fromarray(orient(result, info['flip']))
        image.save(OUTPUT / f'{name}.png', compress_level=1)
        image.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        image.save(OUTPUT / f'{name}-preview.jpg', quality=94)
        records[name] = {'strength': strength, 'exposure_multiplier': gain,
                         'sampled_pixels': len(before),
                         'dark_max_abs_y_change': float(np.max(np.abs(after[dark] - before[dark]))) if dark.any() else None,
                         'highlights_mean_y_reduction': float(np.mean(before[bright] - after[bright])) if bright.any() else None,
                         'highlights_max_y_reduction': float(np.max(before[bright] - after[bright])) if bright.any() else None}
        if name == 'baseline':
            reference = np.asarray(Image.open(SOURCE / 'green-ev0.png').convert('RGB'))
            delta = np.abs(np.asarray(orient(result, info['flip']), dtype=np.int16) - reference.astype(np.int16))
            records[name]['reference_max_code_difference'] = int(delta.max())
            assert delta.max() <= 1, 'baseline differs from existing diagnostic image'
        del result, image
    with (OUTPUT / 'sky-profile-x5580.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['raw_y'] + [v for name in CASES for v in (name+'_linear_y', name+'_R', name+'_G', name+'_B')])
        for y in range(h):
            writer.writerow([y] + [v for name in CASES for v in [profiles[name+'_linear_y'][y], *profiles[name+'_display_rgb'][y]]])
    after_hash = digest(source_path)
    assert source_hash == after_hash, 'source modified'
    record = {'source': str(source_path), 'source_sha256_before': source_hash, 'source_sha256_after': after_hash,
              'threshold_linear_y': .18, 'exposure': exposure, 'profile_raw_x': 5580, 'variants': records,
              'notes': 'Display-only experiment; linear input remains unchanged. Profile coordinates are unoriented RAW coordinates.'}
    (OUTPUT / 'variants.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
