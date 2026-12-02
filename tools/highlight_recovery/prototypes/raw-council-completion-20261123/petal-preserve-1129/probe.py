"""Fixed archived 80% trial with a distance-based correction taper.

The full input is cached, the target petal image is its 8-bit display,
and the leaf target is a registered Lightroom rendering reference.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_cdt, gaussian_filter

ROOT = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
SOURCE = ROOT / 'petal-legacy-1129/probe.py'
spec = importlib.util.spec_from_file_location('archived_trial', SOURCE)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def stats(values):
    return {'count': int(values.size),
            'mean': float(values.mean()) if values.size else None,
            'p95': float(np.quantile(values, .95)) if values.size else None}


def leaf_score(data, images, near):
    with Image.open(old.ARCHIVE / 'hydrangea-clipped-color/1-0.png') as image:
        encoded = np.asarray(image.convert('RGB'))
    alignment = json.loads((ROOT/'flower-targets-1129/flower-targets.json').read_text())['cases']['leaf']['alignment']['transform']
    shape = (encoded.shape[1], encoded.shape[0])
    warped = cv2.warpAffine(encoded, np.asarray(alignment), shape, flags=cv2.INTER_LINEAR)/255.
    covered = cv2.warpAffine(np.ones(encoded.shape[:2], np.uint8), np.asarray(alignment), shape, flags=cv2.INTER_NEAREST)>0
    target = np.where(warped <= .04045, warped/12.92, ((warped+.055)/1.055)**2.4)
    converted = {key: old.orient(value@data['transform'].T, int(data['flip'])) for key,value in images.items()}
    yy = np.array([.2126,.7152,.0722])
    yt, y0 = target@yy, converted['before']@yy
    band = old.orient(near, int(data['flip']))
    exterior = covered & ~old.orient(data['weight']>0, int(data['flip'])) & ~band
    anchors = exterior & (yt>.02) & (yt<.85) & (y0>0)
    assert anchors.sum() > 50
    gain = float(np.median(yt[anchors]/y0[anchors]))
    region = covered & band & (yt>.01) & (yt<.95)
    colour = region.copy()
    for image in converted.values():
        colour &= (image>=0).all(-1) & ((image@yy)>0)
    results = {}
    for label, image in converted.items():
        y = image@yy
        difference = gain*y - yt
        results[label] = {
            'colour_direction_mae': float(np.abs(image[colour]/y[colour,None]-target[colour]/yt[colour,None]).mean()),
            'luma_mae': float(np.abs(difference[region]).mean()),
            'detail_mae': float(np.abs((difference-gaussian_filter(difference,1.5))[region]).mean()),
        }
    return {'reference':'Lightroom 1-0.png, display reference', 'gain_from_frozen_exterior':gain,
            'anchor_count':int(anchors.sum()), 'region_count':int(region.sum()),
            'common_colour_count':int(colour.sum()), 'metrics':results}


def run(index, name, coordinate, destination):
    side = coordinate[2]
    archive = old.ARCHIVE/'highlight-headroom-rgb-01/linear/_DSF4124'/f'crop{index}.npz'
    cache = old.WORKSPACE/'tests/results/highlight_recovery_v3/cache'/f'{name}.npz'
    with np.load(archive) as z:
        data = {k:z[k].copy() for k in z.files}
    replay = old.masked_recovery(data['before'], data['baseline'], data['weight'])
    assert np.array_equal(replay.view(np.uint32), data['trial'].view(np.uint32))
    with np.load(cache) as z:
        y, x = np.asarray(coordinate[:2])-z['origin']
        margin = 6
        padded = np.s_[y-margin:y+side+margin,x-margin:x+side+margin]
        cfa_pad, missing_pad = z['cfa'][padded].copy(), z['clipped'][padded].copy()
        mosaic_pad = (z['mosaic'][padded].astype(np.float32)-z['black_levels'][cfa_pad])/float(z['maximum'])
        wb = z['wb'].copy()
    center = np.s_[margin:-margin,margin:-margin]
    cf, missing, mosaic = cfa_pad[center], missing_pad[center], mosaic_pad[center]
    assert np.array_equal(missing, data['clipped'])
    distance = distance_transform_cdt(~missing_pad,metric='taxicab')[center] if missing_pad.any() else np.full(missing.shape,999)
    taper = np.clip((5.-distance)/3.,0.,1.).astype(np.float32)
    taper = taper*taper*(3.-2.*taper)
    before, target = data['before'], data['trial']
    eligible = ~np.signbit(before).any(-1) & ~np.signbit(target).any(-1)
    eligible &= np.isfinite(before).all(-1) & np.isfinite(target).all(-1)
    taper[~eligible] = 1.
    candidate = before.copy()
    full = taper == 1.
    middle = (taper>0.) & ~full
    candidate[full] = target[full]
    candidate[middle] = before[middle] + taper[middle,None]*(target[middle]-before[middle])
    assert np.array_equal(candidate[taper==0].view(np.uint32), before[taper==0].view(np.uint32))
    assert np.array_equal(candidate[full].view(np.uint32), target[full].view(np.uint32))
    images = {'before':before,'legacy':data['baseline'],'trial':target,'candidate':candidate}
    observed = mosaic*wb[cf]
    valid = ~missing
    site0 = np.take_along_axis(before, cf[...,None], -1)[...,0]
    residuals = {}
    for label, image in images.items():
        own = np.take_along_axis(image, cf[...,None], -1)[...,0]
        change = np.abs(own-site0)
        report = {}
        for channel in range(3):
            selected = valid & (cf==channel)
            report[str(channel)] = {
                'residual':stats(np.abs(own[selected]-observed[selected])),
                'changed_over_0_001': int((selected & (change>.001)).sum()),
                'far_changed_over_0_001': int((selected & (distance>4) & (change>.001)).sum()),
            }
        residuals[label] = report
    old_render = old.orient(old.linear_display(target,data['transform'],float(data['exposure'])/16),int(data['flip']))
    new_render = old.orient(old.linear_display(candidate,data['transform'],float(data['exposure'])/16),int(data['flip']))
    with Image.open(old.ARCHIVE/'hydrangea-clipped-color'/f'{index}-1.png') as source:
        reference = np.asarray(source.convert('RGB'))
    assert np.array_equal(reference,old_render)
    mask_near = old.orient(distance<=4,int(data['flip']))
    difference = np.abs(new_render.astype(np.int16)-reference.astype(np.int16))
    display = {}
    for label, mask in [('all',np.ones(mask_near.shape,bool)),('near',mask_near),('far',~mask_near)]:
        selected = difference[mask]
        display[label] = {'pixels':int(mask.sum()), 'all_channels_equal':int((selected==0).all(-1).sum()),
                          'mean_abs_8bit':float(selected.mean()) if selected.size else None,
                          'p95_abs_8bit':float(np.quantile(selected,.95)) if selected.size else None}
    edge_diff = (candidate-target).astype(np.float64)
    support = distance<5
    edge_jumps = []
    for axis in (0,1):
        a,b = [slice(None)]*2,[slice(None)]*2
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        a,b=tuple(a),tuple(b)
        edge = support[a]!=support[b]
        edge_jumps.extend(np.mean(np.abs(edge_diff[b][edge]-edge_diff[a][edge]),axis=-1))
    panel=Image.new('RGB',(600,320),(24,24,24))
    pen=ImageDraw.Draw(panel)
    for col,(label,array) in enumerate([('original 80% trial',old_render),('tapered candidate',new_render)]):
        pen.text((col*300+4,4),label,fill='white')
        panel.paste(Image.fromarray(array).resize((300,300),Image.Resampling.LANCZOS),(col*300,20))
    panel.save(destination/f'{name}-comparison.png')
    output = {'archive':str(archive), 'cache':str(cache), 'coordinate':coordinate,
              'stored_replay_exact':True, 'stored_target_png_exact':True,
              'excluded_negative_or_nonfinite':int((~eligible).sum()),
              'outside_geometric_support_diff_from_before':int(((distance>=5)&np.any(
                  candidate.view(np.uint32)!=before.view(np.uint32),axis=-1)).sum()),
              'zero_weight_pixels':int((taper==0).sum()),'full_weight_pixels':int(full.sum()),
              'mid_weight_pixels':int(middle.sum()),'cfa_residuals':residuals,
              'display_difference_from_trial':display,'boundary_fixed_pairs':stats(np.asarray(edge_jumps)),
              'candidate_nonfinite':int((~np.isfinite(candidate)).sum()),
              'baseline_hdr_components':int((target>1).sum()),'candidate_hdr_components':int((candidate>1).sum()),
              'negative_trial_changed':int((np.signbit(target)&(candidate.view(np.uint32)!=target.view(np.uint32))).sum())}
    if index==1:
        output['leaf_lightroom'] = leaf_score(data,images,distance<=4)
    return output


if __name__=='__main__':
    output=Path(sys.argv[1])
    if not output.is_dir():
        raise ValueError('output directory must already exist')
    result={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'description':'fixed 2–5px taxicab taper of 80% trial correction; no additional RAW decode',
            'cases':{'petals':run(0,'flower_petals',(3168,6528,300),output),
                     'leaf':run(1,'flower_leaf',(4300,1850,600),output)}}
    (output/'petal-preserve.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
