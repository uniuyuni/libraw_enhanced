"""Audit support and additive-model prediction on a second saved solar RAW."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from appearance_operator_holdout import main_island
from appearance_additive_holdout import evaluate
from raw_first_real import R, RAW
from evaluate_highlight_recovery import camera_to_srgb, old_helpers, sensor_metadata


def saved_input():
    source = R / 'tests/results/highlight_recovery_v4/source/DSF5366'
    path = RAW['_DSF5366']
    metadata = sensor_metadata(path)
    raw = np.load(source/'raw.npy', mmap_mode='r')
    black = np.load(source/'black_levels.npy')
    maximum = float(np.load(source/'maximum.npy'))
    wb = np.load(source/'wb.npy').astype(np.float32)[:3]
    matrix = np.load(source/'matrix.npy')
    y0, x0, size = 2124-700, 4963-700, 1440+1400  # 700px context around fixed box.
    my, mx = metadata['top_margin'], metadata['left_margin']
    y, x = np.indices((size,size))
    pattern = np.asarray(metadata['raw_pattern'])
    cfa = pattern[(y+y0+my)%6,(x+x0+mx)%6].astype(np.uint8)
    raw_crop = np.asarray(raw[y0+my:y0+my+size,x0+mx:x0+mx+size])
    plateau = old_helpers()[1]
    clipped, _, _ = plateau.clip_map(raw_crop, cfa, metadata['black'], metadata['white'])
    primary = main_island(clipped)
    if (primary[0].any() or primary[-1].any() or
            primary[:,0].any() or primary[:,-1].any()):
        raise ValueError('saved box does not enclose the primary component')
    # Shrink only background and retain 40 pixels on every side.
    yy, xx = np.nonzero(primary)
    top, left = max(0, yy.min()-40), max(0, xx.min()-40)
    box = np.s_[top:yy.max()+41,left:xx.max()+41]
    cfa = cfa[box]
    mosaic = ((raw_crop[box].astype(np.float32)-black[cfa])/maximum).astype(np.float32)
    valid = ~clipped[box]
    h, w = cfa.shape
    source_report = dict(box=[int(y0+top),int(x0+left),h,w],
                         component_area=int(primary.sum()),
                         original_1440_box_touched=True)
    return dict(mosaic=mosaic,cfa=cfa,valid=valid,wb=wb,
                y_coeff=np.array([.2126,.7152,.0722]) @ camera_to_srgb(matrix)), source_report


if __name__ == '__main__':
    d, source = saved_input()
    report = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source=source, additive=evaluate(d),
                  note='Outer RAW cross-validation only; no approved rendering reference for this image.')
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
