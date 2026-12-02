"""Compare local detail protection parallel to the protected centre boundary."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

import appearance_local_curvature as trial


def tangential_guard(d, current, prior):
    # Derive directions from the core, independent of RGB and the approved target.
    core = d['core']
    shape = core.shape
    if not core.any() or np.array_equal(current, prior):
        return np.zeros(shape), np.zeros(shape)
    distance = gaussian_filter(distance_transform_edt(~core), 2.)
    ny,nx = np.gradient(distance)
    normal_length = np.hypot(ny,nx)
    good_normal = normal_length > 1e-6
    ny = np.divide(ny,normal_length,out=np.zeros_like(ny),where=good_normal)
    nx = np.divide(nx,normal_length,out=np.zeros_like(nx),where=good_normal)
    dots = np.stack([abs((dy*ny+dx*nx)/np.hypot(dy,dx))
                     for dy,dx in ((0,1),(1,0),(1,1),(1,-1))])
    tangent = np.argmin(dots,axis=0)
    return trial.witnessed_reduction(d,current,prior,tangent=tangent)


if __name__ == '__main__':
    cases = trial.evaluate(witness=tangential_guard)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases), indent=2, allow_nan=False)+'\n')

