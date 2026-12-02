"""Compare native-origin full-frame clipping with independent tile-region estimates."""
from pathlib import Path
import hashlib
import json
import sys
from time import perf_counter

import libraw_enhanced as lre
import numpy as np

from appearance_core_majority import RAW
from evaluate_highlight_recovery import old_helpers
from raw_plateau_stream import stream
from raw_plateau_crop import classify_crop


def load_sensor(name):
    path=str(RAW[name])
    metadata=lre.read_sensor_metadata(path)
    geo=metadata['geometry']
    ny,nx=geo['raw_height'],geo['raw_width']
    obs=lre.read_sensor_observation(path,region=(0,0,ny,nx))
    assert metadata['geometry']==obs['metadata']['geometry']
    dn=obs['raw_dn']
    mapping=np.array([0,1,2,1],np.uint8)
    pattern=mapping[np.asarray(geo['raw_origin_pattern'])]
    rows=np.arange(ny)%pattern.shape[0]
    columns=np.arange(nx)%pattern.shape[1]
    cfa=pattern[rows[:,None],columns[None,:]]
    sensor=metadata['sensor']
    black=float(sensor['black_base']+min(sensor['black_cblack_full'][:4]))
    white=float(sensor['maximum'])
    return dn,cfa,geo,black,white


def measure(name):
    started=perf_counter()
    dn,cfa,geo,black,white=load_sensor(name)
    height,width=dn.shape
    legacy=old_helpers()[1]
    full,levels,peaks=legacy.clip_map(dn,cfa,black,white)
    stream_started=perf_counter()
    peaks_stream,levels_stream,blocks=stream(dn,cfa,black,white)
    assert peaks == peaks_stream and np.array_equal(levels,levels_stream)
    stream_diff=sum(int((full[y:y+len(block)] != block).sum()) for y,block in blocks())
    assert stream_diff==0
    stream_stats=dict(mismatches=stream_diff,seconds=perf_counter()-stream_started,
                      compact_metadata_bytes=levels.nbytes)
    active=np.s_[geo['top_margin']:geo['top_margin']+geo['active_height'],
                 geo['left_margin']:geo['left_margin']+geo['active_width']]
    ny,nx=geo['active_height'],geo['active_width']
    reported=(dn[active]>=white)
    missing=np.bincount(cfa[active][full[active]&~reported],minlength=3)
    extra=np.bincount(cfa[active][~np.asarray(full[active])&reported],minlength=3)
    # Partition active RAW via fixed contiguous 512px blocks aligned to raw origin.
    global_crop_mismatch = 0
    off_grid_sites = 0
    for top,left in [(0,0),(337,613),(height-239,width-301)]:
        box=np.s_[top:min(top+239,height),left:min(left+301,width)]
        predicted=classify_crop(dn[box],cfa[box],(top,left),peaks_stream,levels_stream,legacy.TILE)
        global_crop_mismatch+=int((predicted!=full[box]).sum())
        off_grid_sites+=predicted.size
    totals = {}
    for collar in (0,legacy.TILE):
        hist={k:np.zeros(3,dtype=np.int64) for k in ('missed','new')}
        differing=0
        examples=[]
        for t in range(0,height,512):
            for l in range(0,width,512):
                b,r=min(t+512,height),min(l+512,width)
                a0,a1=max(t,geo['top_margin']),min(b,geo['top_margin']+ny)
                a2,a3=max(l,geo['left_margin']),min(r,geo['left_margin']+nx)
                if a1<=a0 or a3<=a2:
                    continue
                Y,X=max(0,t-collar),max(0,l-collar)
                context=np.s_[Y:min(b+collar,height),X:min(r+collar,width)]
                local,_,p=legacy.clip_map(dn[context],cfa[context],black,white)
                band=np.s_[a0:a1,a2:a3]
                approx=local[a0-Y:a1-Y,a2-X:a3-X]
                ref=full[band]
                if collar==0:
                    shared=classify_crop(dn[band],cfa[band],(a0,a2),peaks_stream,levels_stream,legacy.TILE)
                    global_crop_mismatch+=int((shared!=ref).sum())
                mismatch=(approx!=ref)
                if not mismatch.any():
                    continue
                differing+=1
                miss=ref&~approx
                new=~ref&approx
                hist['missed']+=np.bincount(cfa[band][miss],minlength=3)
                hist['new']+=np.bincount(cfa[band][new],minlength=3)
                if len(examples)<4:
                    examples.append(dict(origin=[a0,a2],missed=int(miss.sum()),new=int(new.sum()),local_peaks={int(k):v for k,v in p.items()}))
        totals[str(collar)]=dict(differing_tiles=differing,
            counts={k:v.tolist() for k,v in hist.items()},examples=examples)
    assert global_crop_mismatch==0
    return dict(shape=[ny,nx],raw_shape=dn.shape,
                global_crop_mismatch=global_crop_mismatch,off_grid_sites=off_grid_sites,
                metadata_white=white,metadata_black=black,
                full_plateau_roi_sites=int(full[active].sum()),
                full_peaks={int(k):v for k,v in peaks.items()},
                native_white_missed_rgb=missing.tolist(),native_white_new_rgb=extra.tolist(),
                tile_independent=totals,stream=stream_stats,seconds=perf_counter()-started)


if __name__=='__main__':
    cases={}
    for name in ('IMGP1858','_DSF5366','_DSF6748'):
        cases[name]=measure(name)
        print(name,cases[name],flush=True)
    Path(sys.argv[1]).write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=cases),indent=2,allow_nan=False,default=int)+'\n')

