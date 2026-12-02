"""Check live bounded RAW input against the frozen structure-recovery inputs."""
from pathlib import Path
import hashlib
import json
import sys

import libraw_enhanced as lre
import numpy as np

from appearance_core_majority import C, R, RAW, read
from raw_first_real import D
from evaluate_highlight_recovery import old_helpers
from cores.sensor_evidence import normalize_raw_dn
from raw_pre_wb_green_hull import recover


CASES = {'sun':'_DSF3426','sky':'IMGP1858','flower_petals':'_DSF4124'}


def locator(name,offset,shape):
    if name == 'sun':
        cache = D/'outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz'
        with np.load(cache) as z:
            y,x = z['box'][:2]
            maximum = float(z['maximum'])
        metadata = lre.read_sensor_metadata(str(RAW[CASES[name]]))
        geometry = metadata['geometry']
        return (int(y)+geometry['top_margin'],int(x)+geometry['left_margin']+634,*shape),maximum
    cache = R/'tests/results/highlight_recovery_v3/cache'/(name+'.npz')
    with np.load(cache) as z:
        y,x = z['origin'] + z['alignment'] + offset
        return (int(y),int(x),*shape),float(z['maximum'])


def evaluate(name,offset):
    d = read(C/name/'inputs.npz')
    current = read(C/name/'result.npz')['ratio']
    region, maximum = locator(name,offset,d['mosaic'].shape)
    data = lre.read_sensor_observation(str(RAW[CASES[name]]),region=region)
    maps = lre.build_sensor_maps(data['raw_dn'],data['metadata'],data['raw_origin'])
    cfa = np.array([0,1,2,1],dtype=np.uint8)[maps['cfa']]
    sensor_raw = normalize_raw_dn(maps['raw_dn'],maps['black_level'],maximum)
    keep = maps['measured'] & ~maps['optically_masked'] & maps['optical_mask_known']
    reported_valid = keep & ~maps['reported_saturation_candidate']
    plateau = old_helpers()[1]
    clipped, _, _ = plateau.clip_map(maps['raw_dn'],cfa,
                                     float(np.nanmin(maps['black_level'])),
                                     float(np.nanmax(maps['white_level'])))
    derived_valid = keep & ~clipped
    raw_difference = abs(sensor_raw-d['mosaic'])
    assert np.array_equal(cfa,d['cfa'])
    assert raw_difference.max() < 1e-6
    results = dict(
        raw_origin=region[:2],shape=d['mosaic'].shape,
        difference_raw_max=float(raw_difference.max()),
        cfa_mismatch=int((cfa!=d['cfa']).sum()),
        measured=int(maps['measured'].sum()),
        strict_valid_sites=int(maps['observation_valid'].sum()),
        old_valid_sites=int(d['valid'].sum()),
        reported_relative_valid_sites=int(reported_valid.sum()),
        old_invalid_reported_valid=int((~d['valid']&reported_valid).sum()),
        old_valid_reported_invalid=int((d['valid']&~reported_valid).sum()),
        green_valid_mismatch=int(((d['valid']!=reported_valid)&(cfa==1)).sum()),
        plateau_valid_disagreement=int((derived_valid!=d['valid']).sum()),
        raw_equal_when_cast=bool(np.array_equal(sensor_raw.astype(d['mosaic'].dtype),d['mosaic'])),
    )
    for method,raw,valid in [('replay',d['mosaic'],d['valid']),
                             ('live_legacy_mask',sensor_raw,d['valid']),
                             ('live_metadata_mask',sensor_raw,reported_valid),
                             ('live_plateau_mask',sensor_raw.astype(d['mosaic'].dtype),derived_valid)]:
        prior = None if method == 'replay' else original
        images,meta = recover({**d,'mosaic':raw,'valid':valid},current)
        out = images['green_plane_hull']
        if method=='replay':
            original=out
        results[method] = dict(
            sites=meta['metadata']['green_plane_hull']['supported'],
            differs_from_saved_recovery=int(np.any(out!=prior,axis=-1).sum()) if prior is not None else 0,
            max_difference=float(abs(out-prior).max()) if prior is not None else 0.)
    return results


if __name__ == '__main__':
    source=json.loads((C/'results.json').read_text())['cases']
    cases={k:evaluate(k,np.asarray(source[k]['crop_yx_yx'][:2])) for k in CASES}
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        libraw_enhanced_version=lre.__version__,cases=cases),indent=2,allow_nan=False)+'\n')

