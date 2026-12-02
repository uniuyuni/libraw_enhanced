"""Measure cached candidate CFA/Y projections without modifying source results."""
import hashlib, json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from cfa_y_constraints import solve, VERSION
from diagnose_no_rb_cfa_restore import restore, sha, stats, PAGE
from evaluate_luminance_detail import encode
from evaluate_sun_core_connection import mono

ROOT=Path('tests/results'); OUT=ROOT/'cfa-y-feasibility-v2'
PROBE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine/real-inputs-center/_DSF3426.npz')
Y=np.array([.2126,.7152,.0722])

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    cases=[('sun',ROOT/'sun-no-rb-comparison/linear.npz',('old_colour','new_colour','old-affine','new-affine')),('petals',ROOT/'no-rb-real-control/petals/linear.npz',('old','new'))]
    cases += [(p.stem,p,('old','new')) for p in sorted((ROOT/'no-rb-synthetic').glob('*.npz'))]
    paths=[PROBE]+[c[1] for c in cases]; hashes={str(p):sha(p) for p in paths}
    report={'version':VERSION,'inputs_sha256':hashes,'code_sha256':{str(p):sha(p) for p in (Path(__file__),Path('scripts/cfa_y_constraints.py'))},'cases':{}}
    for label,path,names in cases:
        with np.load(path) as f: data={k:f[k].copy() for k in f.files}
        if label=='sun':
            with np.load(PROBE) as f:
                for k in ('mosaic','cfa','valid','transform'):
                    if not np.array_equal(data[k],f[k]): raise ValueError('probe mismatch '+k)
                data['wb']=f['wb'].copy(); data['exposure']=f['exposure'].copy(); data['flip']=f['flip'].copy()
            region=distance_transform_edt(~data['core'])<=16
        else:
            data.setdefault('wb',np.ones(3)); data.setdefault('transform',np.eye(3)); data['exposure']=1.; data['flip']=0
            region=np.ones(data['valid'].shape,bool)
        coef=Y@data['transform']; mask=region & data['valid']; cfa=data['cfa']; measurement=data['mosaic']*data['wb'][cfa]
        d=OUT/label; d.mkdir(); results={}; arrays={'region':region, 'target_mask':mask}; report['cases'][label]={'coefficients':coef.tolist(),'candidates':results}
        for name in names:
            rgb=data[name].astype(np.float64); one=restore(rgb,data['mosaic'],cfa,data['wb'],data['valid']); joint,feasible,excluded=solve(rgb,data['mosaic'],cfa,data['wb'],data['valid'],data['transform'])
            active=mask & feasible; arrays[name+'_candidate']=rgb; arrays[name+'_restore']=one; arrays[name+'_joint']=joint; arrays[name+'_target_y']=rgb@coef; arrays[name+'_feasible']=feasible; arrays[name+'_excluded_negative']=excluded
            rec={'full_domain_valid':int(data['valid'].sum()),'full_domain_feasible':int(feasible.sum()),'full_domain_excluded_negative':int(excluded.sum()),'full_domain_infeasible':int((data['valid'] & ~feasible & ~excluded).sum()),'valid':int(mask.sum()),'feasible':int(active.sum()),'feasible_fraction':float(active.sum()/mask.sum()) if mask.any() else None,'negative_excluded':int((mask&excluded).sum()),'infeasible':int((mask&~feasible&~excluded).sum()),'boundary_by_cfa':{str(c):int((active & (cfa==c) & (np.sum(joint==0,axis=-1)>0)).sum()) for c in range(3)},'variants':{}}
            for variant,arr in [('candidate',rgb),('restore',one),('joint',joint)]:
                own=np.take_along_axis(arr,cfa[...,None],-1)[...,0]; delta=arr-rgb; ydelta=delta@coef
                norm=np.linalg.norm(rgb@data['transform'].T,axis=-1)*np.linalg.norm(arr@data['transform'].T,axis=-1); angle=np.zeros(norm.shape); good=norm>1e-12
                angle[good]=np.degrees(np.arccos(np.clip(np.sum((rgb@data['transform'].T)*(arr@data['transform'].T),axis=-1)[good]/norm[good],-1,1)))
                v={'measurement_residual':stats((own-measurement)[mask]),'measurement_residual_feasible':stats((own-measurement)[active]),'Y_change':stats(ydelta[mask]),'Y_change_feasible':stats(ydelta[active]),'rgb_delta':stats(delta[active]),'angle_degrees':stats(angle[active&good]),'max_rgb':float(arr[region].max()),'min_rgb':float(arr[region].min()),'unmeasured_max':float(np.max(np.where(np.arange(3)==cfa[...,None],-np.inf,arr)[active])) if active.any() else None}
                if 'truth' in data:
                    for truth in ('truth','truth_demosaiced'):
                        err=arr-data[truth]; v[truth+'_mae']=float(np.mean(np.abs(err[active]))) if active.any() else None
                        v[truth+'_phase_mae_6x6']=[[float(np.mean(np.abs(err[i::6,j::6][active[i::6,j::6]]))) if active[i::6,j::6].any() else None for j in range(6)] for i in range(6)]
                rec['variants'][variant]=v
                if label in ('sun','petals'):
                    for ev in (0,-6,-8):
                        for kind in ('color','gray'):
                            im=encode(arr,data,ev) if kind=='color' else mono(arr@coef,data,ev)
                            if label=='sun': im=im.crop((0,2400,192,3000))
                            im.save(d/f'{name}-{variant}-{kind}-{ev}.png')
            results[name]=rec
        np.savez_compressed(d/'diagnostic.npz', **arrays)
    if hashes!={str(p):sha(p) for p in paths}: raise RuntimeError('input hash changed')
    (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    page=PAGE.replace('実測成分を戻す対照','CFAとYの同時拘束診断').replace('実測CFAの1成分だけを戻す対照','CFAとYの同時拘束診断').replace('左は候補、右は有効な実測成分だけを戻した画像。','左は候補、右は実測CFAと候補Yを同時に固定した画像。').replace('実測1成分を戻す','CFAとYを固定').replace("(i?'restored':'candidate')","(i?'joint':'candidate')")
    (OUT/'index.html').write_text(page)
if __name__=='__main__': main()
