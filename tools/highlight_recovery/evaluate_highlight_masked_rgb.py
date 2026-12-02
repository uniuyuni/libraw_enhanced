#!/usr/bin/env python3
"""Compare current WB-space recovery limited to the vicinity of RAW clipping."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_highlight_simple import CASES, index, write_views
from export_highlight_recovery_gallery import inventory, regions_for

FULL_RADIUS = 2.0
OUTER_RADIUS = 8.0
HEADROOM_START = 0.80


def recovery_weight(clipped):
    """One shared RGB weight, measured in native pixels from clipped CFA sites."""
    if not clipped.any():
        return np.zeros(clipped.shape, np.float32)
    distance = cv2.distanceTransform((~clipped).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    weight = np.clip((OUTER_RADIUS-distance)/(OUTER_RADIUS-FULL_RADIUS), 0, 1)
    return weight*weight*(3-2*weight)


def headroom_weight(mosaic, cfa, clipped, ceiling, *, start=HEADROOM_START):
    """Use local proximity to sensor clipping as a shared RGB weight."""
    if not clipped.any():
        return np.zeros(clipped.shape, np.float32)
    relative = mosaic / ceiling[cfa]
    relative[clipped] = 1.
    local_peak = cv2.dilate(relative, np.ones((5,5), np.uint8))
    weight = np.clip((local_peak-start)/(1-start), 0, 1)
    return weight*weight*(3-2*weight)


def masked_recovery(before, current, weight):
    """Keep exact endpoints and blend the current correction in linear RGB."""
    out = before.copy()
    for y in range(0, len(out), 256):
        rows = slice(y,y+256)
        w = weight[rows][..., None]
        source, target = before[rows], current[rows]
        out[rows] = np.where(w == 1, target, source+w*(target-source))
    return out


def evaluate(entry, output, weighting):
    print(f'{entry["name"]}: decoding', flush=True)
    name, data, metadata, cfa, clipped, mosaic, wb, before, current = prepare(entry)
    directory = output/name
    directory.mkdir(parents=True, exist_ok=True)
    if weighting == 'headroom':
        ceiling = (metadata['white'] - data['black_levels']) / data['maximum']
        weight = headroom_weight(mosaic, cfa, clipped, ceiling)
    else:
        weight = recovery_weight(clipped)
    del mosaic, wb
    result = masked_recovery(before,current,weight)
    if not np.isfinite(result).all():
        raise RuntimeError('Nonfinite RGB output')

    h,w = clipped.shape
    label, crops = CASES.get(name, (entry['camera'], []))
    if name == '_DSF5366':
        crops = [('太陽と周辺',2124,4963,1440), ('太陽中心',2754,5593,180)]
    elif not crops:
        crops = [(r['label'], r['y'], r['x'], r['size']) for r in regions_for(entry,clipped)[:2]]
    crops = [(title, int(np.clip(y,0,h-size)), int(np.clip(x,0,w-size)), size)
             for title,y,x,size in crops]
    transform = camera_to_srgb(data['mat'])
    exposure = float(np.clip(.7/max(float(np.percentile(before[::8,::8]@transform[1],95)),1e-6),.05,8.))
    for stage, rgb in (('baseline',current), ('trial',result)):
        write_views(directory,stage,rgb,transform,exposure,metadata['flip'],crops)

    raw_clean_changed = {key:0 for key in ('current','masked')}
    outside_current = 0
    current_affected = 0
    for y in range(0,h,256):
        rows = slice(y,y+256)
        src, baseline, trial = before[rows], current[rows], result[rows]
        zero, full = weight[rows]==0, weight[rows]==1
        if not np.array_equal(trial[zero],src[zero]) or not np.array_equal(trial[full],baseline[full]):
            raise RuntimeError('A mask endpoint changed')
        original = np.any(baseline != src,axis=-1)
        current_affected += int(original.sum())
        outside_current += int((original & zero).sum())
        channel = cfa[rows][..., None]
        measured = ~clipped[rows]
        for key,rgb in (('current',baseline),('masked',trial)):
            change = np.take_along_axis(abs(rgb-src),channel,axis=-1)[...,0]
            raw_clean_changed[key] += int((measured & (change>.001)).sum())
    regions = []
    cache = output/'linear'/name
    cache.mkdir(parents=True, exist_ok=True)
    for i,(title,y,x,size) in enumerate(crops):
        roi = np.s_[y:y+size,x:x+size]
        np.savez_compressed(cache/f'crop{i}.npz', before=before[roi], baseline=current[roi],
                            trial=result[roi], weight=weight[roi], clipped=clipped[roi],
                            transform=transform, exposure=exposure, flip=metadata['flip'])
        regions.append(dict(label=title, mean_absolute_difference=float(abs(result[roi]-current[roi]).mean())))
    record = dict(name=name,label=label,crops=crops,exposure=exposure,flip=metadata['flip'],weighting=weighting,
                  clipped_sites=int(clipped.sum()), current_affected_pixels=current_affected,
                  current_changed_outside_mask=outside_current,
                  changed_unclipped_site_components_over_001=raw_clean_changed, regions=regions)
    print(name,record['changed_unclipped_site_components_over_001'],flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--names',nargs='+',default=list(CASES))
    parser.add_argument('--weighting',choices=('distance','headroom'),default='distance')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    entries = {e['name']:e for e in inventory()}
    records = [evaluate(entries[name],args.output,args.weighting) for name in args.names]
    caption = 'RAW飽和までの余裕で補正量を調整' if args.weighting == 'headroom' else 'RAW飽和マスクで範囲を制限'
    index(args.output,records,title=caption,stages={'baseline':'現行・白の均しなし','trial':caption})
