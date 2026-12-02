"""Limit radial colour overshoot using neighbouring inner and outer anchors."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label

from appearance_core_majority import implement_local_fill
from appearance_local_curvature import evaluate
from raw_pre_wb_green_hull import recover as green
import raw_pre_wb_paired as paired


def log_chroma(rgb):
    return np.log(rgb[:,[0,2]]) - np.log(rgb[:,1,None])


def clip_between(prior, first, second):
    low,high = np.minimum(first,second),np.maximum(first,second)
    return np.clip(prior,low,high)


def recover(d,current):
    images, metadata = green(d,current)
    rendered = images['majority']
    fine = images['green_plane_hull']
    active = np.any(rendered!=current,axis=-1) & (current>0).all(-1)
    projection = fine.astype(float).copy()
    if not active.any():
        images['anchor_chroma'] = projection
        metadata['colour_updates']=0
        return images, metadata
    base,before,valid,cfa,coeff,core = (d[k] for k in ('base','before','valid','cfa','y_coeff','core'))
    _,_,info,_ = implement_local_fill(base,before,valid,cfa,coeff,preserve_mask=core)
    components, _ = label(info['expanded_invalid'],structure=np.ones((3,3),bool))
    updates = 0
    for index, ext in enumerate(find_objects(components),1):
        # Match the extent of the component with a one-pixel collar. Any anchor
        # at the physical crop boundary still belongs to the recorded frame.
        h,w = valid.shape
        ys,xs = ext
        box = np.s_[max(0,ys.start-1):min(h,ys.stop+1),max(0,xs.start-1):min(w,xs.stop+1)]
        owns = components[box]==index
        use = active[box]&owns
        if not use.any():
            continue
        ring = binary_dilation(owns & ~core[box]) & ~(owns & ~core[box])
        good = (base[box]>0).all(-1)
        inner = ring&core[box]&owns&good
        outer = ring&(components[box]==0)&good
        if not inner.any() or not outer.any():
            continue
        points = []
        for anchor in (inner,outer):
            pos = distance_transform_edt(~anchor,return_distances=False,return_indices=True)
            points.append(log_chroma(base[box][pos[0][use],pos[1][use]].astype(float)))
        scene = log_chroma(fine[box][use])
        candidate = log_chroma(rendered[box][use])
        boundary = clip_between(scene,*points)
        confined = clip_between(boundary,scene,candidate)
        changed = np.any(abs(confined-scene)>1e-10,axis=-1)
        if not changed.any():
            continue
        patch = fine[box][use]
        values = np.column_stack((np.exp(confined[:,0]),np.ones(len(confined)),np.exp(confined[:,1])))
        q = values/(values@coeff)[:,None]
        y = patch@coeff
        floor = before[box][...,1][use]
        y_min = floor/q[:,1]
        next_rgb = q*np.maximum(y,y_min)[:,None]
        next_rgb[:,1] = np.maximum(next_rgb[:,1],floor)
        patch[changed]=next_rgb[changed]
        projection[box][use]=patch
        updates+=int(changed.sum())
    assert np.isfinite(projection).all() and np.array_equal(projection[~active],current[~active])
    images['anchor_chroma'] = projection
    metadata['colour_updates']=updates
    return images, metadata


if __name__ == '__main__':
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=evaluate(recovery=recover),wb=paired.evaluate(recovery=recover)),
        indent=2,allow_nan=False)+'\n')

