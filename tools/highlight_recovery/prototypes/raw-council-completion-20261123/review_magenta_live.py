"""Verify the archived magenta mask against the recovered original RAW file."""
from pathlib import Path
import hashlib
import json
import sys

import libraw_enhanced as lre
import numpy as np

from appearance_core_majority import O,R,read
from raw_plateau_stream import stream
from raw_plateau_crop import classify_crop


def main():
    source=Path('/Users/uniuyuni/PythonProjects/ShadeWave_proto/photos/X-T5/2026/2026-06-06 Shimomaruko/_DSF4164.RAF')
    old=read(R/'tests/results/highlight_recovery_v3/cache/magenta.npz')
    region=json.loads((O/'review-20261123/review-refinement.json').read_text())['magenta']['crop']
    y,x,h,w=region
    sy,sx=np.asarray(old['origin'])+np.asarray(old['alignment'])+[y,x]
    meta=lre.read_sensor_metadata(str(source))
    geom=meta['geometry']
    raw=lre.read_sensor_observation(str(source),region=(0,0,geom['raw_height'],geom['raw_width']))
    assert raw['metadata']['geometry']==geom
    mosaic=raw['raw_dn']
    pattern=np.array([0,1,2,1],np.uint8)[np.asarray(geom['raw_origin_pattern'])]
    yi=np.arange(mosaic.shape[0])%pattern.shape[0]
    xi=np.arange(mosaic.shape[1])%pattern.shape[1]
    cfa=pattern[yi[:,None],xi[None,:]]
    crop=np.s_[sy:sy+h,sx:sx+w]
    saved=np.s_[y:y+h,x:x+w]
    assert np.array_equal(mosaic[crop],old['mosaic'][saved])
    assert np.array_equal(cfa[crop],old['cfa'][saved])
    black=float(old['black'])
    white=float(old['sensor_white'])
    peaks,limits,_=stream(mosaic,cfa,black,white)
    actual=classify_crop(mosaic[crop],cfa[crop],(int(sy),int(sx)),peaks,limits,128)
    archived=old['clipped'][saved]
    assert np.array_equal(actual,archived)
    with source.open('rb') as file:
        sha=hashlib.file_digest(file,'sha256').hexdigest()
    print('matching pixels',actual.size,'clipped',int(actual.sum()),flush=True)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        source_name=source.name,source_sha256=sha,cfa_and_dn_match=True,
        cached_plateau_match=True,counts=np.bincount(cfa[crop][actual],minlength=3).tolist(),
        targets='Independently reproduced empirical saturation mask, not physical truth'),
        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

