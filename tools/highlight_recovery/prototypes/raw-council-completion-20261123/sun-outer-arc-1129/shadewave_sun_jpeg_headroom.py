"""Check whether the same-shot camera JPEG contains the solar boundary."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = Path('/Users/uniuyuni/PythonProjects/ShadeWave')
sys.path.insert(0, str(ROOT/'scripts'))
from evaluate_highlight_recovery import sensor_metadata

DATA = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw')
TARGET = ROOT/'tests/results/local-highlight-fill-v2/linear.npz'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((DATA/'inputs/raw-testset.json').read_text())
    files = {kind: next(row for row in manifest['added_samples'][kind]
                        if row['name'] == '_DSF3426') for kind in ('raw', 'jpeg')}
    jpeg = Path(files['jpeg']['path'])
    raw = Path(files['raw']['path'])
    assert sha(jpeg) == files['jpeg']['sha256']
    assert sha(raw) == files['raw']['sha256']
    meta = sensor_metadata(raw)
    with np.load(DATA/'outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz') as z:
        y, x, h, _ = map(int, z['box'])
    with np.load(TARGET) as z:
        areas = {key: z[key].copy() for key in ('core', 'affected')}
        clipped = ~z['valid']
    areas['outer_12px'] = binary_dilation(clipped, iterations=12) & ~clipped
    h2, w = clipped.shape
    assert h == h2
    # The JPEG uses the unrotated raster. Offset by the RAF's EXIF crop
    # (x=21, y=12) and check alignment sensitivity without fitting a tone curve.
    y += meta['top_margin'] - 12
    x += 634 + meta['left_margin'] - 21
    out = {}
    with Image.open(jpeg) as image:
        assert image.size == (7728, 5152)
        for dy, dx in ((0, 0), (-3, -3), (-3, 3), (3, -3), (3, 3)):
            top, left = y+dy, x+dx
            crop = np.asarray(image.crop((left, top, left+w, top+h)))
            out[f'{dy},{dx}'] = {}
            for name, mask in areas.items():
                rgb = crop[mask]
                out[f'{dy},{dx}'][name] = {
                    'pixels': len(rgb),
                    'all_255': int((rgb == 255).all(-1).sum()),
                    'all_ge_254': int((rgb >= 254).all(-1).sum()),
                    'any_255': int((rgb == 255).any(-1).sum()),
                    'rgb_min': rgb.min(0).tolist(),
                }
    Path(sys.argv[1]).write_text(json.dumps({
        'script_sha256': sha(Path(__file__)), 'jpeg_sha256': sha(jpeg),
        'target_sha256': sha(TARGET), 'nominal_box_yxhw': [y, x, h, w],
        'alignment': 'metadata crop, ±3 px corner checks; no fitted registration',
        'counts': out,
    }, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
