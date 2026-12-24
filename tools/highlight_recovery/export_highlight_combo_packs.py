"""Export padded ROI inputs for combined highlight trials; no full frames are written."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import masked_recovery
from export_highlight_recovery_gallery import inventory
from highlight_gate_trials import retain_green
import highlight_combo_native as native

VERSION = '0.1.0'
ROOT = Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
GREEN = ROOT/'highlight-green-fullframe'
AUDIT = ROOT/'highlight-validity-audit'
OUTPUT = ROOT/'highlight-combo-packs'
HALO = 384

def write_json(path, value):
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)); temp.replace(path)

def fingerprint(entry):
    digest = hashlib.sha256(VERSION.encode())
    for path in [Path(__file__), Path(native.__file__), native.CORE/'libraw_wrapper.cpp',
                 Path(__file__).parent/'highlight_trial_native.py', Path(__file__).parent/'analyze_highlight_hydrangea.py',
                 Path(__file__).parent/'evaluate_highlight_recovery.py',
                 native.CORE/'accelerator.h', native.CORE/'cpu_accelerator.h', native.CORE/'camera_matrices.h',
                 Path(__file__).parent/'highlight_gate_trials.py',
                 Path(__file__).parent/'evaluate_highlight_masked_rgb.py', AUDIT/entry['name']/'summary.json',
                 GREEN/entry['name']/'source.json']:
        digest.update(path.read_bytes())
    for path in [Path(entry['path']), GREEN/entry['name']/'source-linear.npy', GREEN/entry['name']/'green-linear.npy', GREEN/entry['name']/'weight.npy']:
        s=path.stat(); digest.update(str((path,s.st_size,s.st_mtime_ns)).encode())
    return digest.hexdigest()

def evaluate(entry, output):
    name=entry['name']; directory=output/name; directory.mkdir(parents=True,exist_ok=True)
    key=fingerprint(entry); rois=json.loads((AUDIT/name/'summary.json').read_text())['rois']
    marker=directory/'manifest.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old.get('fingerprint')==key and all((directory/f'roi{i}'/f'ab{a}{b}.npz').exists() for i in range(len(rois)) for a in (0,1) for b in (0,1)):
            print(name,'already complete',flush=True); return old
    print(name,'preparing full frame',flush=True)
    _, data, meta, cfa, clipped, mosaic, wb, before, current = prepare(entry)
    info=json.loads((GREEN/name/'source.json').read_text())
    stored=np.load(GREEN/name/'source-linear.npy', mmap_mode='r')
    baseline=np.load(GREEN/name/'green-linear.npy', mmap_mode='r')
    weight=np.load(GREEN/name/'weight.npy', mmap_mode='r')
    ceiling=(meta['white']-data['black_levels'])/data['maximum']
    clip_upper = np.ones(len(ceiling), dtype=np.float32)
    for channel in range(len(ceiling)):
        values = mosaic[clipped & (cfa == channel)]
        if values.size:
            clip_upper[channel] = float(values.min() / ceiling[channel])
    h,w=before.shape[:2]; records=[]
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        print(name, f'AB{a}{b}',flush=True)
        trial=current if (a,b)==(0,0) else native.recover(before,data['thr'],clamp_mix=bool(a),snapshot_loca=bool(b))
        for i,roi in enumerate(rois):
            y,x,rh,rw=roi['raw_box']; y0=max(0,y-HALO); x0=max(0,x-HALO); y1=min(h,y+rh+HALO); x1=min(w,x+rw+HALO)
            sl=np.s_[y0:y1,x0:x1]; old=masked_recovery(before[sl],trial[sl],weight[sl]); source,_=retain_green(before[sl],trial[sl],old,weight[sl])
            if (a,b)==(0,0):
                error=float(np.max(np.abs(source-stored[sl])))
                if error>2e-5: raise RuntimeError(f'{name} ROI {i} source mismatch {error}')
            if not np.isfinite(source).all(): raise RuntimeError('Nonfinite source')
            rd=directory/f'roi{i}'; rd.mkdir(exist_ok=True)
            path=rd/f'ab{a}{b}.npz'; temp=rd/f'ab{a}{b}.tmp.npz'
            np.savez_compressed(temp,source=source,baseline_final=baseline[sl],before=before[sl],cfa=cfa[sl],clipped=clipped[sl],mosaic=mosaic[sl],wb=wb,ceiling=ceiling,clip_upper=clip_upper,weight=weight[sl],transform=info['transform'],exposure=info['exposure'],flip=info['flip'],inner_box=[y-y0,x-x0,rh,rw],raw_box=roi['raw_box'],label=roi['label'],abflag=[a,b],threshold=data['thr'],metadata=json.dumps(meta,ensure_ascii=False))
            temp.replace(path)
            records.append(dict(roi=i,ab=[a,b],path=str(path.relative_to(directory)),context_box=[y0,x0,y1-y0,x1-x0]))
        if trial is not current: del trial
    result=dict(name=name,version=VERSION,fingerprint=key,halo=HALO,source_path=entry['path'],packs=records)
    write_json(marker,result); return result

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path,default=OUTPUT); parser.add_argument('--names',nargs='+'); args=parser.parse_args()
    cv2.setNumThreads(1); args.output.mkdir(parents=True,exist_ok=True)
    entries=inventory(); selected=[e for e in entries if not args.names or e['name'] in args.names]
    if args.names and set(args.names)-{e['name'] for e in selected}: raise ValueError('Unknown names')
    records=[]
    for entry in selected:
        if not Path(entry['path']).is_file():
            original=Path(entry['path'])
            photo_root=Path('/Users/uniuyuni/Pictures/Photos')
            relocated=Path('/Volumes/T7 Shield/PHOTOS 02')/original.relative_to(photo_root)
            if not relocated.is_file(): raise FileNotFoundError(original)
            entry={**entry,'path':str(relocated)}
            print(entry['name'],'using relocated RAW',relocated,flush=True)
        records.append(evaluate(entry,args.output)); write_json(args.output/'results.json',records)
if __name__=='__main__': main()
