"""Describe combination effects without turning residuals into a beauty score."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
OUT=ROOT/'highlight-combinations'


def main():
    records=[json.loads(p.read_text()) for p in sorted(OUT.glob('*/roi*/result.json'))]
    rows=[]; max_replay=0.;max_context=0.;baseline_codes=0
    from PIL import Image
    for r in records:
        directory=OUT/r['name']/r['roi']
        max_replay=max(max_replay,r['baseline_replay_max_error'])
        with np.load(ROOT/'highlight-combo-packs'/r['name']/r['roi']/'ab00.npz') as p:
            y,x,h,w=map(int,p['inner_box']);sl=np.s_[y:y+h,x:x+w]
            cfa=p['cfa'][sl];clipped=p['clipped'][sl].astype(bool)
            measured=p['mosaic'][sl]*p['wb'][cfa]
        with np.load(directory/'linear.npz') as arrays:
            for key,m in r['combinations'].items():
                image=arrays[key];own=np.take_along_axis(image,cfa[...,None],axis=-1)[...,0]
                deficit=measured[clipped]-own[clipped]
                residual=m['measured_residual_rgb'];n=sum(c['n'] for c in residual)
                mae=sum(c['n']*(c['mean_abs'] or 0) for c in residual)/n if n else None
                context=m.get('halo_192_vs_384',{}).get('max_abs_loggain',0.)
                max_context=max(max_context,context)
                rows.append(dict(image=r['name'],roi=r['roi'],label=r['label'],combination=key,
                    measured_mae=mae,valid_sites=n,clipped_sites=int(clipped.sum()),
                    clipped_deficit_gt_001=int(np.sum(deficit>.001)),
                    clipped_mean_positive_deficit=float(np.maximum(deficit,0).mean()) if deficit.size else 0.,
                    y_mean_absolute_change=m['change_vs_reference']['linear_y_mean_abs'],
                    chroma_mean_change=m['change_vs_reference']['chroma_logratio_mean_abs'],
                    max_scalar_halo_log_difference=context,finite=m['finite'],gain_bound_ok=m['gain_bound_ok']))
        for view in ('ev0','evm2','evm4'):
            with Image.open(directory/f'reference-{view}.png') as a,Image.open(directory/f'abc000-{view}.png') as b:
                delta=int(np.max(abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16))))
                baseline_codes=max(baseline_codes,delta)
                if delta:raise ValueError('Reference was changed')
    if rows:
        with (OUT/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary=dict(images=len({r['name'] for r in records}),rois=len(records),combinations_per_roi=8,
                 baseline_max_code_difference=baseline_codes,colour_context_replay_max=max_replay,
                 scalar_halo_log_difference_max=max_context,
                 finite=all(r['finite'] for r in rows),gain_bounds=all(r['gain_bound_ok'] for r in rows),
                 warning='Residual reduction is not a naturalness score. Clipped deficits use actual measured RAW and a .001 threshold. Full-frame global native processing; final comparisons are context-padded ROIs, not full-frame candidate exports.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
