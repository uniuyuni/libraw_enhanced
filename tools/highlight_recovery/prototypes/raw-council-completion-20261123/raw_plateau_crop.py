"""Evaluate one crop from global plateau peaks and RAW-origin tile thresholds."""
import numpy as np


def classify_crop(raw, cfa, origin, peaks, levels, tile):
    top,left=origin
    h,w=raw.shape
    if cfa.shape!=raw.shape or top<0 or left<0 or h==0 or w==0:
        raise ValueError('crop requires a matching CFA raster and nonnegative RAW origin')
    ty=(np.arange(h)+top)[:,None]//tile
    tx=(np.arange(w)+left)[None,:]//tile
    if ty[-1,0]>=levels.shape[1] or tx[0,-1]>=levels.shape[2]:
        raise ValueError('crop lies outside the indexed tile grid')
    output=np.zeros(raw.shape,dtype=bool)
    for k in range(3):
        if len(peaks[k]):
            estimate=levels[k,ty,tx]
            output |= (cfa==k)&((raw>=estimate)|np.isin(raw,peaks[k]))
    return output

