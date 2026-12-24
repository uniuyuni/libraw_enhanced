#!/usr/bin/env python3
"""Audit CFA measurement deltas throughout selected highlight recovery stages."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import cv2
from analyze_highlight_hydrangea import prepare
from export_highlight_recovery_gallery import inventory
from evaluate_highlight_masked_rgb import masked_recovery
from highlight_gate_trials import retain_green
import highlight_trial_native as native

BASE = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')
OUT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-validity-audit')
AUDIT_VERSION = 4
STAGES = ('before', 'ratioonly', 'current', 'weighted', 'source', 'final')
PAIRS = (('loca', 'current', 'ratioonly'), ('mask', 'weighted', 'current'),
         ('retain_green', 'source', 'weighted'), ('field', 'final', 'source'))

class Stats:
    def __init__(self):
        self.n = self.abs_count = self.rel_count = self.both = 0
        self.sample = []
    def add(self, d, s, sample):
        self.n += len(d)
        a = np.abs(d) > .001
        r = (s > 1e-4) & (np.abs(d) > .01 * np.abs(s))
        self.abs_count += int(a.sum()); self.rel_count += int(r.sum()); self.both += int((a & r).sum())
        self.sample.append(d[sample & a])
    def result(self):
        s = np.concatenate(self.sample) if self.sample else np.array([])
        return dict(sites=self.n, abs_gt_0_001=self.abs_count, relative_gt_1pct=self.rel_count,
                    both=self.both, sampled_changed_sites=len(s),
                    signed_median=float(np.median(s)) if len(s) else None,
                    abs_median=float(np.median(abs(s))) if len(s) else None,
                    abs_p95=float(np.quantile(abs(s), .95)) if len(s) else None)

def write_json(path, data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)); tmp.replace(path)

def run(record, entry, output):
    record=dict(record)
    record['roi_comparisons']=list(record['roi_comparisons'])
    if record['name']=='IMGP1858':
        record['roi_comparisons'].append(dict(label='空の移行帯',raw_box=[700,5250,1200,650]))
    name=record['name']; dest=output/name; dest.mkdir(parents=True,exist_ok=True)
    marker=dest/'summary.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved.get('audit_version') == AUDIT_VERSION and saved.get('source_fingerprint')==record['fingerprint'] and all((dest/f'roi{i}.npz').exists() for i in range(len(record['roi_comparisons']))):
            print(name, 'cached',flush=True); return saved
    print(name, 'decoding',flush=True)
    _, data, meta, cfa, clipped, mosaic, wb, before, current = prepare(entry)
    ratio=native.recover(before,data['thr'],white_average=False,green_compensation=False)
    source=np.load(BASE/name/'source-linear.npy',mmap_mode='r')
    final=np.load(BASE/name/'green-linear.npy',mmap_mode='r')
    weight=np.load(BASE/name/'weight.npy',mmap_mode='r')
    ceiling=(meta['white']-data['black_levels'])/data['maximum']
    transform=np.asarray(record['transform']); coeff=np.array([.2126,.7152,.0722])@transform
    stats={f'{kind}/{group}/{channel}':Stats() for kind in STAGES+tuple(p[0] for p in PAIRS) for group in ('below_black','far','near','high','above_ceiling','clipped') for channel in 'RGB'}
    checks=dict(source_replay_max_abs=0., field_fixed_changed=0, field_outside_changed=0, field_y_max_abs=0., before_own_valid_max_abs=0., before_own_positive_valid_max_abs=0., all_finite=True, cfa_counts=[0,0,0,0])
    h,w=cfa.shape
    for y in range(0,h,128):
        sl=np.s_[y:y+128]; own=cfa[sl]; raw=mosaic[sl]; clip=clipped[sl]; wt=weight[sl]
        measured=raw*wb[own]; rel=raw/ceiling[own]
        for k in range(4): checks['cfa_counts'][k]+=int(np.count_nonzero(own==k))
        before_own=np.take_along_axis(before[sl],own[...,None],axis=2)[...,0]
        if np.any(~clip): checks['before_own_valid_max_abs']=max(checks['before_own_valid_max_abs'],float(np.max(np.abs(before_own[~clip]-measured[~clip]))))
        positive=(~clip)&(measured>=0)
        if np.any(positive): checks['before_own_positive_valid_max_abs']=max(checks['before_own_positive_valid_max_abs'],float(np.max(np.abs(before_own[positive]-measured[positive]))))
        weighted=masked_recovery(before[sl],current[sl],wt)
        replay,_=retain_green(before[sl],current[sl],weighted,wt)
        checks['source_replay_max_abs']=max(checks['source_replay_max_abs'],float(np.max(np.abs(replay-source[sl]))))
        dfield=final[sl]-source[sl]
        checks['field_fixed_changed']+=int(np.count_nonzero(dfield[wt==1]))
        checks['field_outside_changed']+=int(np.count_nonzero(dfield[wt==0]))
        checks['field_y_max_abs']=max(checks['field_y_max_abs'],float(np.max(np.abs(dfield@coeff))))
        arrays=dict(before=before[sl],ratioonly=ratio[sl],current=current[sl],weighted=weighted,source=source[sl],final=final[sl])
        checks['all_finite'] = checks['all_finite'] and all(bool(np.isfinite(v).all()) for v in arrays.values())
        ownvals={k:np.take_along_axis(v,own[...,None],axis=2)[...,0] for k,v in arrays.items()}
        diffs={k:v-measured for k,v in ownvals.items()}
        diffs.update({key:ownvals[a]-ownvals[b] for key,a,b in PAIRS})
        groups={'below_black':(~clip)&(rel<0),'far':(~clip)&(rel>=0)&(rel<.8),'near':(~clip)&(rel>=.8)&(rel<.98),'high':(~clip)&(rel>=.98)&(rel<1),'above_ceiling':(~clip)&(rel>=1),'clipped':clip}
        # Coordinate hash avoids sampling only a particular CFA phase; exact counts use all pixels.
        yy=np.arange(y,min(y+128,h),dtype=np.uint64)[:,None]; xx=np.arange(w,dtype=np.uint64)[None,:]
        hashed=(xx*np.uint64(0x9e3779b1)) ^ (yy*np.uint64(0x85ebca77)); hashed ^= hashed >> np.uint64(16)
        sample=(hashed % np.uint64(64))==0
        for group,gm in groups.items():
            for i,ch in enumerate('RGB'):
                indices=np.flatnonzero(gm & (own==i))
                signal=measured.ravel()[indices]; sampled=sample.ravel()[indices]
                for key,diff in diffs.items(): stats[f'{key}/{group}/{ch}'].add(diff.ravel()[indices],signal,sampled)
    for i,roi in enumerate(record['roi_comparisons']):
        y,x,rh,rw=roi['raw_box']; sl=np.s_[y:y+rh,x:x+rw]
        weighted=masked_recovery(before[sl],current[sl],weight[sl])
        np.savez_compressed(dest/f'roi{i}.npz',before=before[sl],ratioonly=ratio[sl],current=current[sl],weighted=weighted,source=source[sl],final=final[sl],cfa=cfa[sl],clipped=clipped[sl],mosaic=mosaic[sl],wb=wb,ceiling=ceiling,weight=weight[sl],transform=transform,exposure=record['exposure'],flip=record['flip'],raw_box=roi['raw_box'],label=roi['label'])
    summary=dict(audit_version=AUDIT_VERSION,name=name,source_path=entry['path'],source_fingerprint=record['fingerprint'],threshold=float(data['thr']),
        methodology='Own CFA sample versus mosaic*WB. Relative comparisons require measured>1e-4. Ceiling strata use black-subtracted mosaic/ceiling. Counts exact; medians and p95 use deterministic 1/64 coordinate-hash sample among sites with abs(delta)>0.001. Clipped sites are reported separately, not valid measurements.',
        checks=checks,stats={k:v.result() for k,v in stats.items()},rois=record['roi_comparisons'])
    write_json(marker,summary)
    print(name,'done; replay max',checks['source_replay_max_abs'],'field Y max',checks['field_y_max_abs'],flush=True)
    del data,cfa,clipped,mosaic,before,current,ratio,source,final,weight,stats; gc.collect()
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--names',nargs='+'); ap.add_argument('--output',type=Path,default=OUT); args=ap.parse_args()
    cv2.setNumThreads(1); args.output.mkdir(parents=True,exist_ok=True)
    records=json.loads((BASE/'results.json').read_text()); entries={e['name']:e for e in inventory()}
    records.sort(key=lambda r: (0 if r['name']=='IMGP1858' else 1 if r['name']=='_DSF4124' else 2,r['name']))
    for r in records:
        if args.names and r['name'] not in args.names: continue
        entry=entries[r['name']]
        if Path(entry['path']).resolve()!=Path(r['source_path']).resolve(): raise ValueError('Inventory path mismatch: '+r['name'])
        run(r,entry,args.output)
        completed=[json.loads((args.output/x['name']/'summary.json').read_text()) for x in records if (args.output/x['name']/'summary.json').exists()]
        write_json(args.output/'results.json',completed)
if __name__=='__main__': main()
