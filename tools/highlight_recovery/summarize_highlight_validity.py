"""Aggregate measured-component changes; do not score perceptual quality."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs')
AUDIT=ROOT/'highlight-validity-audit'


def main():
    reports=[json.loads(p.read_text()) for p in sorted(AUDIT.glob('*/summary.json'))]
    rows=[]
    for r in reports:
        stats=r['stats']
        def count(stage,groups,field):
            return sum(stats[f'{stage}/{g}/{c}'][field] for g in groups for c in 'RGB')
        groups=('far','near','high')
        total=count('final',groups,'sites')
        changed=count('final',groups,'both')
        rows.append(dict(name=r['name'],audit_version=r.get('audit_version'),valid_sites=total,
                         final_changed_both=changed,final_changed_fraction=changed/total if total else None,
                         final_far_changed=count('final',('far',),'both'),
                         loca_before_mask_changed=count('loca',groups,'both'),
                         retain_green_changed=count('retain_green',groups,'both'),
                         colour_field_changed=count('field',groups,'both'),
                         source_replay_max=r['checks']['source_replay_max_abs'],
                         before_positive_max=r['checks'].get('before_own_positive_valid_max_abs'),
                         field_y_error=r['checks']['field_y_max_abs'],
                         field_fixed_changed=r['checks']['field_fixed_changed'],
                         field_outside_changed=r['checks']['field_outside_changed'],
                         threshold=r['threshold'],
                         theoretical_max_sl=(1-r['threshold'])/r['threshold']))
    if rows:
        with (AUDIT/'summary-table.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    # The exact global ratios were independently accumulated in the earlier
    # IMGP1858 fidelity audit. Validate the analytic interpretation against the
    # native ratio-only outputs, including pixels that actually overshoot.
    fidelity=ROOT/'sky-measurement-fidelity/metrics.json'
    mechanism=[]
    if fidelity.exists():
        meta=json.loads(fidelity.read_text())['metadata']
        thr=meta['threshold'];grf,gbf=meta['ratio_grf_gbf']
        for path in sorted((AUDIT/'IMGP1858').glob('roi*.npz')):
            with np.load(path) as p:
                before=p['before'];r,g,b=np.moveaxis(before,-1,0)
                selected=(r>=thr)&(b>=thr)
                mid=(r/grf+b/gbf)*.5
                sl=(np.minimum(np.minimum(r,b),1)-thr)/thr
                out=before.copy()
                out[...,0]=np.where(selected,r*(1-sl)+mid*grf*sl,r)
                out[...,2]=np.where(selected,b*(1-sl)+mid*gbf*sl,b)
                out[...,1]=np.where(selected,(out[...,0]/grf+out[...,2]/gbf)*.5,g)
                error=float(np.max(np.abs(out-p['ratioonly'])))
                if error>1e-5: raise ValueError('Analytic interpretation disagrees with native stage')
                mechanism.append(dict(roi=path.stem,label=str(p['label']),native_replay_max_error=error,
                                      gate_pixels=int(selected.sum()),sl_over_one_pixels=int(np.sum(selected&(sl>1))),
                                      maximum_sl=float(sl[selected].max()) if selected.any() else None))
    (AUDIT/'overview.json').write_text(json.dumps(dict(
        definition='Changed means own CFA component changes by both >0.001 WB-camera units and >1% of positive signal. Far/near/high exclude below-black and detected plateau-clipped sites. Counts overlap across stages and are not quality scores.',
        rows=rows,legacy_mechanism=mechanism),indent=2))
    print(json.dumps(dict(images=len(rows),rows=rows,legacy_mechanism=mechanism),indent=2))


if __name__=='__main__':main()
