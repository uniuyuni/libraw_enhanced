"""Native-resolution, lossless comparison of accepted fixed cores and trial A."""
import argparse,gc,hashlib,json,time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_highlight_recovery import camera_to_srgb,display
from export_highlight_recovery_gallery import inventory,linear_display,orient
from highlight_recovery_simple import demosaic_guide
from highlight_chroma_field import single_clip_confidence
from highlight_chroma_frame import refine_frame,FRAME_VERSION

OLD=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-core-review')
BEST=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-guided24-selected')
VIEWS=('ev0','evm2','evm4','common')


def common_linear(reference,trial,transform):
    a=reference@transform.T;b=trial@transform.T
    neutral=np.maximum(a@np.array([.2126,.7152,.0722]),0)[...,None]
    low=np.minimum(a.min(-1),b.min(-1))
    factor=np.minimum(1,neutral[...,0]/np.maximum(neutral[...,0]-low,1e-8))
    return neutral+(a-neutral)*factor[...,None],neutral+(b-neutral)*factor[...,None]


def export_views(directory,arrays,transform,exposure,flip):
    h,w=arrays['reference'].shape[:2];maximum=1e-6
    for y in range(0,h,128):
        a,b=common_linear(arrays['reference'][y:y+128],arrays['a'][y:y+128],transform)
        maximum=max(maximum,float(a.max()),float(b.max()))
    gain=.95/maximum
    for stage,rgb in arrays.items():
        for view in VIEWS:
            print(directory.name,stage,view,'lossless export',flush=True)
            encoded=np.empty((h,w,3),np.uint8)
            for y in range(0,h,128):
                sl=np.s_[y:y+128]
                if view=='common':
                    a,b=common_linear(arrays['reference'][sl],arrays['a'][sl],transform)
                    linear=np.clip((a if stage=='reference' else b)*gain,0,1)
                    gamma=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
                    encoded[sl]=np.round(gamma*255).astype(np.uint8)
                elif view=='ev0':encoded[sl]=display(rgb[sl],transform,exposure)
                else:encoded[sl]=linear_display(rgb[sl],transform,exposure*(.25 if view=='evm2' else .0625))
            picture=Image.fromarray(orient(encoded,flip))
            picture.save(directory/f'{stage}-{view}.png',compress_level=1)
            picture.thumbnail((1500,1500),Image.Resampling.LANCZOS)
            picture.save(directory/f'{stage}-{view}-preview.jpg',quality=94)
            del picture,encoded
    return gain


def fingerprint(entry):
    digest=hashlib.sha256()
    for name in ('export_highlight_a_fullframe.py','highlight_chroma_frame.py','highlight_chroma_field.py',
                 'analyze_highlight_hydrangea.py','highlight_trial_native.py','evaluate_highlight_masked_rgb.py'):
        digest.update((Path(__file__).parent/name).read_bytes())
    stat=Path(entry['path']).stat();digest.update(str((stat.st_size,stat.st_mtime_ns)).encode())
    return digest.hexdigest()


def evaluate(entry,output,index):
    directory=output/entry['name'];directory.mkdir(parents=True,exist_ok=True)
    marker=directory/'result.json';key=fingerprint(entry)
    if marker.exists():
        record=json.loads(marker.read_text())
        if record.get('fingerprint')==key and all((directory/f'{s}-{v}.png').exists() for s in ('reference','a') for v in VIEWS):return record
    start=time.perf_counter();print(entry['name'],'native decoding',flush=True)
    _,data,meta,cfa,clipped,raw,wb,before,current=prepare(entry)
    weight=headroom_weight(raw,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    source=masked_recovery(before,current,weight);del before,current
    transform=camera_to_srgb(data['mat']);gc.collect()
    common_seconds=time.perf_counter()-start
    arrays={};timing={};diagnostics={}
    stages=('a','reference') if index%2 else ('reference','a')
    for stage in stages:
        stage_start=time.perf_counter();print(entry['name'],stage,'full-frame colour field',flush=True)
        destination=np.lib.format.open_memmap(directory/f'{stage}-linear.npy',mode='w+',dtype=np.float32,shape=source.shape)
        def confidence_at(sl):
            guide,support=demosaic_guide(raw[sl],cfa[sl],~clipped[sl]);guide*=wb[:3]
            return single_clip_confidence(cfa[sl],clipped[sl],support,guide,weight[sl])
        def progress(y,h):
            if y%2048==0 or y==h:print(entry['name'],stage,f'{y}/{h}',flush=True)
        _,info=refine_frame(source,weight,transform,prior_weakening=.85 if stage=='reference' else 0,
            confidence_at=confidence_at if stage=='reference' else None,out=destination,progress=progress)
        destination.flush();arrays[stage]=destination;timing[stage]=time.perf_counter()-stage_start;diagnostics[stage]=info
    del raw,cfa,clipped;gc.collect()
    comparisons=[]
    old=json.loads((OLD/entry['name']/'result.json').read_text())
    for i,region in enumerate(old['crops']):
        y,x,size=region['raw_box'];sl=np.s_[y:y+size,x:x+size]
        with np.load(OLD/entry['name']/f'{i}-linear.npz') as saved:
            a=arrays['reference'][sl];b=saved['fixed']
            error=float(abs(a-b).max())
            comparisons.append(dict(label=region['label'],max_abs_reference_roi_difference=error))
            if error>.002:raise ValueError(f'Full-frame/crop disagreement: {entry["name"]} {error}')
    del source;gc.collect()
    previous=json.loads((BEST/entry['name']/'result.json').read_text())
    export_start=time.perf_counter()
    gain=export_views(directory,arrays,transform,previous['exposure'],meta['flip'])
    h,w=weight.shape
    oriented_width,oriented_height=(h,w) if meta['flip'] in (5,6) else (w,h)
    presets=[]
    for region in old['crops']:
        y,x,size=region['raw_box'];cy,cx=y+size/2,x+size/2
        if meta['flip']==5:px,py=cy,w-1-cx
        elif meta['flip']==6:px,py=h-1-cy,cx
        elif meta['flip']==3:px,py=w-1-cx,h-1-cy
        else:px,py=cx,cy
        presets.append(dict(label=region['label'].replace('Claudeの',''),x=px,y=py))
    record=dict(name=entry['name'],directory=entry['name'],version=FRAME_VERSION,fingerprint=key,
        width=oriented_width,height=oriented_height,presets=presets,common_display_gain=gain,
        common_decode_and_recovery_seconds=common_seconds,filter_seconds=timing,
        speedup_filter_stage=timing['reference']/max(timing['a'],1e-9),diagnostics=diagnostics,
        roi_comparisons=comparisons,export_seconds=time.perf_counter()-export_start,total_seconds=time.perf_counter()-start)
    marker.write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print(entry['name'],'finished',record['filter_seconds'],flush=True)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--names',nargs='+');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2);records=[]
    for i,entry in enumerate(sorted(inventory(),key=lambda e:e['name']!='_DSF4124')):
        if args.names and entry['name'] not in args.names:continue
        records.append(evaluate(entry,args.output,i))
        (args.output/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
