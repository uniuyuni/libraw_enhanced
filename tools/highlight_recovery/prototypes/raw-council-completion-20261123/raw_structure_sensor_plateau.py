"""Compare bounded re-identification of clipping plateaus to cached validity."""
from pathlib import Path
import hashlib
import json
import sys

import libraw_enhanced as lre
import numpy as np

from appearance_core_majority import C, RAW, read
from evaluate_highlight_recovery import old_helpers
from raw_structure_sensor_bridge import CASES,locator


def evaluate(name,offset):
    d = read(C/name/'inputs.npz')
    t,l,h,w = locator(name,offset,d['valid'].shape)[0]
    path = str(RAW[CASES[name]])
    native = lre.read_sensor_metadata(path)
    geo = native['geometry']
    height,width = geo['raw_height'],geo['raw_width']
    plateau = old_helpers()[1]
    tile = plateau.TILE
    boxes = [(t,l,h,w)]
    top = max(0,(t//tile-1)*tile)
    left = max(0,(l//tile-1)*tile)
    bottom = min(height,((t+h+tile-1)//tile+1)*tile)
    right = min(width,((l+w+tile-1)//tile+1)*tile)
    boxes.append((top,left,bottom-top,right-left))
    old = ~d['valid']
    results = {}
    for name,box in zip(('tight','tile_context'),boxes):
        raw = lre.read_sensor_observation(path,region=box)
        maps = lre.build_sensor_maps(raw['raw_dn'],raw['metadata'],raw['raw_origin'])
        cfa = np.array([0,1,2,1],np.uint8)[maps['cfa']]
        black = float(np.nanmin(maps['black_level']))
        white = float(np.nanmax(maps['white_level']))
        clipped, _, peaks = plateau.clip_map(raw['raw_dn'],cfa,black,white)
        y,x = t-box[0],l-box[1]
        area = clipped[y:y+h,x:x+w]
        assert np.array_equal(cfa[y:y+h,x:x+w],d['cfa'])
        disagreement = area!=old
        results[name] = dict(context_raw_box=box, peaks={str(k):list(map(int,v)) for k,v in peaks.items()},
                             missed=int((old&~area).sum()),
                             new=int((~old&area).sum()),
                             green_disagreement=int((disagreement&(d['cfa']==1)).sum()))
    return results


if __name__ == '__main__':
    source=json.loads((C/'results.json').read_text())['cases']
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases={k:evaluate(k,np.asarray(source[k]['crop_yx_yx'][:2])) for k in CASES}),
        indent=2,allow_nan=False)+'\n')

