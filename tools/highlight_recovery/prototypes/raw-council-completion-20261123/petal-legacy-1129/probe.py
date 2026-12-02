"""Replay archived 80% highlight trial and audit against cached CFA observations."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

WORKSPACE = Path('/Users/uniuyuni/PythonProjects/ShadeWave')
ARCHIVE = Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs')
PROTOTYPE = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0, str(WORKSPACE/'scripts'))
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from export_highlight_recovery_gallery import linear_display, orient


def compare(a, b):
    delta = np.abs(a.astype(np.float64)-b.astype(np.float64))
    return {'bit_equal': bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
            'max_abs': float(delta.max()), 'mean_abs': float(delta.mean()),
            'differing_components': int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))}


def leaf_reference(old, near):
    with Image.open(ARCHIVE/'hydrangea-clipped-color/1-0.png') as image:
        rgb = np.asarray(image.convert('RGB'))
    report = json.loads((PROTOTYPE/'flower-targets-1129/flower-targets.json').read_text())
    transform = np.asarray(report['cases']['leaf']['alignment']['transform'])
    size = (rgb.shape[1], rgb.shape[0])
    pixels = cv2.warpAffine(rgb,transform,size,flags=cv2.INTER_LINEAR)/255.
    coverage = cv2.warpAffine(np.ones(rgb.shape[:2],np.uint8),transform,size,flags=cv2.INTER_NEAREST)>0
    target = np.where(pixels<=.04045,pixels/12.92,((pixels+.055)/1.055)**2.4)
    before, legacy, trial = (orient(old[key] @ old['transform'].T,int(old['flip']))
                             for key in ('before','baseline','trial'))
    coeff = np.array([.2126,.7152,.0722])
    y_target, y_before = target@coeff, before@coeff
    band = orient(near,int(old['flip']))
    exterior = coverage & ~orient((old['weight']>0),int(old['flip'])) & ~band
    anchors = exterior & (y_target>.02) & (y_target<.85) & (y_before>0)
    assert anchors.sum()>50
    gain = float(np.median(y_target[anchors]/y_before[anchors]))
    region = coverage & band & (y_target>.01) & (y_target<.95)
    valid_colour = region.copy()
    for image in (before,legacy,trial):
        valid_colour &= (image>=0).all(-1)&((image@coeff)>0)
    assert region.any() and valid_colour.any()
    t = valid_colour
    out = {}
    for name,image in (('before',before),('legacy',legacy),('trial',trial)):
        y = image@coeff
        diff = gain*y-y_target
        out[name] = {'colour_direction_mae':float(np.abs(image[t]/y[t,None]-target[t]/y_target[t,None]).mean()),
                     'luma_mae':float(np.abs(diff[region]).mean()),
                     'detail_mae':float(np.abs((diff-gaussian_filter(diff,1.5))[region]).mean())}
    return {'reference':'Lightroom 1-0.png, rendering reference only','gain_from_exterior':gain,'anchors':int(anchors.sum()),
            'score_pixels':int(region.sum()),'colour_sites':int(t.sum()),'metrics':out}


def run(index, name, coordinate, destination):
    side = coordinate[2]
    saved_path = ARCHIVE/'highlight-headroom-rgb-01/linear/_DSF4124'/f'crop{index}.npz'
    cache_path = WORKSPACE/'tests/results/highlight_recovery_v3/cache'/f'{name}.npz'
    with np.load(saved_path) as z:
        old = {key:z[key].copy() for key in z.files}
    replay = masked_recovery(old['before'], old['baseline'], old['weight'])
    np.testing.assert_array_equal(replay.view(np.uint32), old['trial'].view(np.uint32))
    with np.load(cache_path) as z:
        y, x = np.asarray(coordinate[:2])-z['origin']
        margin = 4
        sl = np.s_[y-margin:y+side+margin, x-margin:x+side+margin]
        cfa = z['cfa'][sl].copy()
        clipped = z['clipped'][sl].copy()
        raw = (z['mosaic'][sl].astype(np.float32)-z['black_levels'][cfa])/float(z['maximum'])
        ceiling = (float(z['sensor_white'])-z['black_levels'])/float(z['maximum'])
        wb = z['wb'].copy()
        cache_before = z['rgb'][y:y+side,x:x+side].copy()
    sl = np.s_[margin:-margin,margin:-margin]
    fresh_weight = headroom_weight(raw, cfa, clipped, ceiling)[sl]
    cf, missing, mosaic = cfa[sl], clipped[sl], raw[sl]
    site = np.take_along_axis(old['before'], cf[...,None], -1)[...,0]
    observed = mosaic*wb[cf]
    valid = ~missing
    near = binary_dilation(missing, iterations=4)
    residuals = {}
    for label, image in [('before',old['before']),('baseline',old['baseline']),('trial',old['trial'])]:
        values = np.take_along_axis(image,cf[...,None],-1)[...,0]
        entry = {}
        for k in range(3):
            use = valid & (cf == k)
            error = np.abs(values[use]-observed[use])
            changed = np.abs(values[use]-site[use])
            entry[str(k)] = {'count': int(use.sum()), 'mae':float(error.mean()) if use.any() else None,
                             'p95':float(np.quantile(error,.95)) if use.any() else None,
                             'changed_over_0_001':int((changed>.001).sum())}
        residuals[label]=entry
    render = orient(linear_display(old['trial'],old['transform'],float(old['exposure'])/16),int(old['flip']))
    Image.fromarray(render).save(destination/f'{name}-archived.png')
    with Image.open(ARCHIVE/'hydrangea-clipped-color'/f'{index}-1.png') as im:
        target = np.asarray(im.convert('RGB'))
    display_match = {'shape_equal':bool(target.shape==render.shape)}
    if target.shape==render.shape:
        delta=np.abs(target.astype(np.int16)-render.astype(np.int16))
        display_match.update(bit_equal=bool(not delta.any()), different_pixels=int(np.any(delta,axis=-1).sum()),
                             max_8bit=int(delta.max()), mean_8bit=float(delta.mean()))
    result = {'archive':str(saved_path), 'cache':str(cache_path), 'coordinate':coordinate,
            'stored_weight_replay_exact':True, 'baseline_alignment':compare(old['before'],cache_before),
            'stored_vs_current_clipped':int(np.count_nonzero(old['clipped'] != missing)),
            'fresh_weight_max_difference':float(np.abs(fresh_weight-old['weight']).max()),
            'fresh_weight_changed_pixels':int(np.count_nonzero(fresh_weight != old['weight'])),
            'valid_sites':int(valid.sum()), 'valid_changed_over_0_001':int((valid & (np.abs(np.take_along_axis(old['trial'],cf[...,None],-1)[...,0]-site)>.001)).sum()),
            'valid_outside_four_px_changed_over_0_001':int((valid & ~near & (np.abs(np.take_along_axis(old['trial'],cf[...,None],-1)[...,0]-site)>.001)).sum()),
            'mode0_valid_site_vs_sensor_mae':float(np.abs(site[valid]-observed[valid]).mean()),
            'residuals_by_colour':residuals, 'display_vs_0_1_or_1_1':display_match}
    if index==1:
        result['leaf_vs_lightroom']=leaf_reference(old,near)
    return result


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    assert dest.is_dir()
    results = {'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'cases':{'petals':run(0,'flower_petals',(3168,6528,300),dest),
                        'leaf':run(1,'flower_leaf',(4300,1850,600),dest)}}
    (dest/'petal-legacy-audit.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
