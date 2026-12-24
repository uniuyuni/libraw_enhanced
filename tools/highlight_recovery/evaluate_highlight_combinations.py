#!/usr/bin/env python3
"""Evaluate A/B native replay packs with a RAW-observed scalar C field."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import hashlib
import json
from pathlib import Path
import time
import copy
import shutil
import cv2
import numpy as np
from PIL import Image
from evaluate_highlight_recovery import display
from export_highlight_recovery_gallery import linear_display, orient
from highlight_chroma_field import continuous_colour
from highlight_scalar_field import LOG_CAP, raw_observations, solve_scalar

ROOT = _paths.SHADEWAVE
DEFAULT_PACKS = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-combo-packs')
DEFAULT_OUTPUT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-combinations')
LABELS = {'reference':'③基準','abc000':'000変更なし再計算','abc100':'100反転防止',
          'abc010':'010順序依存解消','abc001':'001明るさ場','abc110':'110反転防止・順序依存解消',
          'abc101':'101反転防止・明るさ場','abc011':'011順序依存解消・明るさ場',
          'abc111':'111反転防止・順序依存解消・明るさ場'}
PARAMETERS = dict(radius=24, prior=.1, confidence_window='7x7 box, colour-density normalized',
                  headroom='smoothstep(0.9 * clip_upper, clip_upper)', dark=.002,
                  disagreement_ev=.25, target_cap_ev=.5, edge_log_y_sigma=2,
                  edge_scale=.12, clip_upper='full-frame minimum detected clip ratio per CFA colour')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def metrics(rgb, candidate, p, inside, exposure, transform):
    cfa=p['cfa'][inside].astype(int); clipped=p['clipped'][inside].astype(bool)
    raw=p['mosaic'][inside]; measured=raw*p['wb'][cfa]
    own=np.take_along_axis(rgb,cfa[...,None],axis=-1)[...,0]
    ref=np.take_along_axis(candidate,cfa[...,None],axis=-1)[...,0]
    valid=(~clipped)&(raw>0)&(own>1e-6)&np.isfinite(measured)
    # The clipped measurement is a lower bound; sensor white may be higher
    # than a measured plateau, so do not substitute the nominal ceiling.
    bound=measured
    loggain=np.log(np.maximum(rgb,1e-30)/np.maximum(candidate,1e-30))
    lin=(rgb@transform.T)*exposure
    per_colour=[]
    for c in range(3):
        m=valid&(cfa==c); r=own[m]-measured[m]
        per_colour.append(dict(n=int(m.sum()),mean_abs=float(np.mean(abs(r))) if r.size else None,
                               p95_abs=float(np.quantile(abs(r),.95)) if r.size else None,
                               fraction_abs_gt_001_relative_gt_1pct=float(np.mean((abs(r)>.001)&(abs(r)>abs(measured[m])*.01))) if r.size else None))
    cm=clipped&(cfa>=0)
    return dict(finite=bool(np.isfinite(rgb).all()), measured_residual_rgb=per_colour,
                clipped_count=int(cm.sum()), clipped_below_raw_lower_bound_count=int(np.count_nonzero(cm&(own<bound))),
                clipped_below_raw_lower_bound_mean_deficit=float(np.mean(np.maximum(bound[cm]-own[cm],0))) if cm.any() else None,
                loggain_min=float(loggain.min()),loggain_max=float(loggain.max()),
                loggain_p05_p50_p95=[float(v) for v in np.quantile(loggain[...,1],[.05,.5,.95])],
                colour_loggain_spread_max=float(np.max(np.ptp(loggain,axis=-1))),
                gain_bound_ok=bool(np.max(abs(loggain))<=LOG_CAP+1e-5),
                display_clip_component_fraction=dict(ev0_encoded_boundary=float(np.mean((display(rgb,transform,exposure)==0)|(display(rgb,transform,exposure)==255))),
                    evm2=float(np.mean((lin*.25<0)|(lin*.25>1))),
                    evm4=float(np.mean((lin*.0625<0)|(lin*.0625>1)))) )


def render(rgb, prefix, transform, exposure, flip):
    for suffix, fn, gain in [('ev0',display,1),('evm2',linear_display,.25),('evm4',linear_display,.0625)]:
        image=Image.fromarray(orient(fn(rgb,transform,exposure*gain),flip))
        image.save(str(prefix)+'-'+suffix+'.png')
        image.thumbnail((360,360));image.save(str(prefix)+'-'+suffix+'-preview.jpg',quality=90)


def run_roi(folder, out):
    start=time.perf_counter(); paths={ab:folder/f'ab{ab}.npz' for ab in ('00','10','01','11')}
    if not all(p.exists() for p in paths.values()): raise RuntimeError(f'Incomplete pack {folder}')
    sha={k:digest(v) for k,v in paths.items()}
    fingerprint=hashlib.sha256((''.join(sha.values())+''.join(digest(ROOT/'scripts'/f) for f in
                  ('evaluate_highlight_combinations.py','highlight_scalar_field.py','highlight_chroma_field.py'))).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True); marker=out/'result.json'
    if marker.exists():
        prior=json.loads(marker.read_text())
        required=[out/f'{key}-{view}.png' for key in LABELS for view in ('ev0','evm2','evm4')]
        if prior.get('fingerprint')==fingerprint and all(p.exists() for p in required) and (out/'linear.npz').exists():return prior
    rec=dict(version='0.1.0',name=folder.parent.name,roi=folder.name,labels=LABELS,parameters=PARAMETERS,
             source_pack_sha256=sha,fingerprint=fingerprint,combinations={})
    arrays={};common=None;source_cache={}
    for ab,path in paths.items():
        t0=time.perf_counter()
        with np.load(path,allow_pickle=False) as z:
            if common is None:
                p={k:z[k] for k in z.files if k not in ('before','abflag','threshold')}
                common={k:v for k,v in p.items() if k!='source'}
            else:
                p={**common,'source':z['source']}
                if not np.array_equal(z['inner_box'],common['inner_box']):
                    raise ValueError('A/B contexts differ')
        source_key=hashlib.sha256(p['source'].tobytes()).hexdigest()
        if source_key in source_cache:
            previous=source_cache[source_key]
            for c in ('0','1'):
                key='abc'+ab+c;oldkey='abc'+previous+c
                arrays[key]=arrays[oldkey].copy()
                rec['combinations'][key]=copy.deepcopy(rec['combinations'][oldkey])
                rec['combinations'][key]['equivalent_context_source']=previous
                for view in ('ev0','evm2','evm4'):
                    for ending in ('.png','-preview.jpg'):
                        shutil.copyfile(out/(oldkey+'-'+view+ending),out/(key+'-'+view+ending))
            continue
        source_cache[source_key]=ab
        y,x,h,w=map(int,p['inner_box']); inside=np.s_[y:y+h,x:x+w]
        transform=p['transform']; exposure=float(p['exposure']); flip=int(p['flip'])
        if ab=='00':
            rec.update(label=str(p['label']),raw_box=p['raw_box'].tolist(),inner_box=p['inner_box'].tolist(),
                       source_metadata=json.loads(str(p['metadata'])),clip_upper=p['clip_upper'].tolist(),
                       exposure=exposure,flip=flip)
            reference=p['baseline_final'][inside].copy(); arrays['reference']=reference
            render(reference,out/'reference',transform,exposure,flip)
        candidate, colour_info=continuous_colour(p['source'],p['weight'],None,None,transform,
                            radius=24,prior_weakening=0,observation_strength=0,fixed_mask=p['weight']==1)
        if ab=='00':
            err=float(np.max(np.abs(candidate[inside]-reference)));rec['baseline_replay_max_error']=err
            if err>.002: raise RuntimeError(f'Baseline replay mismatch {folder}: {err}')
            candidate=p['baseline_final'].copy()
        target,confidence,agreement=raw_observations(candidate,p['mosaic'],p['cfa'],p['clipped'],p['wb'],p['ceiling'],p['clip_upper'])
        corrected,u,info=solve_scalar(candidate,p['weight'],transform,target,confidence)
        for c,rgb in [('0',candidate[inside]),('1',corrected[inside])]:
            key='abc'+ab+c; arrays[key]=rgb.copy()
            render(rgb,out/key,transform,exposure,flip)
            rec['combinations'][key]=metrics(rgb,candidate[inside],p,inside,exposure,transform)
            delta=rgb.astype(np.float64)-reference
            ydelta=delta @ (np.array([.2126,.7152,.0722]) @ transform)
            valid=(rgb.min(axis=-1)>1e-6)&(reference.min(axis=-1)>1e-6)
            ratios=np.log(rgb[valid].astype(np.float64))-np.log(reference[valid].astype(np.float64))
            chroma=np.ptp(ratios,axis=-1)
            rec['combinations'][key]['change_vs_reference']=dict(rgb_max_abs=float(abs(delta).max()),rgb_mean_abs=float(abs(delta).mean()),
                linear_y_mean=float(ydelta.mean()),linear_y_max_abs=float(abs(ydelta).max()),linear_y_mean_abs=float(abs(ydelta).mean()),
                chroma_logratio_max_abs=float(chroma.max()) if chroma.size else None,
                chroma_logratio_mean_abs=float(chroma.mean()) if chroma.size else None)
            rec['combinations'][key].update(colour_solver=colour_info,scalar_solver=info if c=='1' else None,
                confidence_mean=float(confidence[inside].mean()),agreement_mean=float(agreement[inside].mean()),
                elapsed_seconds=float(time.perf_counter()-t0))
        # Repeat both colour and scalar solves in the same native context truncated to halo 192.
        yy=max(0,y-192);xx=max(0,x-192);yb=min(p['weight'].shape[0],y+h+192);xb=min(p['weight'].shape[1],x+w+192)
        sub=np.s_[yy:yb,xx:xb]; local=np.s_[y-yy:y-yy+h,x-xx:x-xx+w]
        short,_=continuous_colour(p['source'][sub],p['weight'][sub],None,None,transform,radius=24,
                  prior_weakening=0,observation_strength=0,fixed_mask=p['weight'][sub]==1)
        colour_error=float(np.max(abs(short[local]-candidate[inside])))
        if ab == '00': short=p['baseline_final'][sub].copy()
        st,sc,_=raw_observations(short,p['mosaic'][sub],p['cfa'][sub],p['clipped'][sub],p['wb'],p['ceiling'],p['clip_upper'])
        shortout,su,_=solve_scalar(short,p['weight'][sub],transform,st,sc)
        rec['combinations']['abc'+ab+'1']['halo_192_vs_384'] = dict(
            max_abs_rgb=float(np.max(abs(shortout[local]-corrected[inside]))),
            max_abs_loggain=float(np.max(abs(su[local]-u[inside]))),
            colour_max_abs_rgb=colour_error, context_converged=bool(np.max(abs(su[local]-u[inside])) <= .001))
    np.savez_compressed(out/'linear.npz',**arrays)
    rec['elapsed_seconds']=time.perf_counter()-start
    marker.write_text(json.dumps(rec,ensure_ascii=False,indent=2))
    print(f'{folder}: {rec["elapsed_seconds"]:.1f}s, baseline={rec["baseline_replay_max_error"]:.8g}',flush=True)
    return rec


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--packs',type=Path,default=DEFAULT_PACKS)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);ap.add_argument('--roi',nargs='+',required=True,
                      help='Paths relative to pack root, e.g. _DSF4124/roi0')
    args=ap.parse_args();cv2.setNumThreads(1)
    for r in args.roi: run_roi(args.packs/r,args.output/r)
    records=[json.loads(p.read_text()) for p in sorted(args.output.glob('*/roi*/result.json'))]
    (args.output/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
