"""Frozen-calibration CPU comparison of joint highlight boundary reconstruction."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
ROOT = _paths.SHADEWAVE
sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from evaluate_highlight_masked_rgb import headroom_weight
from highlight_luminance_colour import estimate_colour
from highlight_affine_luminance import estimate_affine, reconstruct_affine
from evaluate_sun_no_rb import perimeter
from highlight_joint_boundary_v2 import Calibration, solve
from highlight_joint_calibration_units import calibration_for_wb

OUT = ROOT / 'tests/results/joint-boundary-warmstart'
MAXITER = 300
SUN = ROOT / 'tests/results/sun-no-rb-comparison/linear.npz'
PETALS = ROOT / 'tests/results/no-rb-real-control/petals/linear.npz'
SYNTH = ROOT / 'tests/results/no-rb-synthetic'
BASE = Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine')
SUNY = BASE / 'real-center/_DSF3426/linear.npz'
PROBE = BASE / 'real-inputs-center/_DSF3426.npz'
CAL = ROOT / 'tests/results/joint-boundary-synthetic-calibration-v2/calibration.json'
MANIFEST = CAL.parent / 'manifest.json'
Y = np.array([.2126, .7152, .0722])


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def metrics(img, base, mosaic, cfa, valid, wb, coeff, core, active, tm, truth=None):
    yy=img@coeff; by=base@coeff; own=np.take_along_axis(img,cfa[...,None],axis=-1)[...,0]
    signed=own-mosaic*wb[cfa];residual=np.abs(signed); near=binary_dilation(~valid,iterations=8)&~core
    out={'finite':bool(np.isfinite(img).all()), 'minimum':float(img.min()), 'maximum':float(img.max()),
         'core_exact':bool(np.array_equal(img[core],base[core])),
         'outside_exact':bool(np.array_equal(img[~active],base[~active])), 'raw_residual':{}}
    for k in range(3):
        mask=valid&(cfa==k);r=residual[mask];out['raw_residual'][str(k)]={'count':int(r.size),'mean_abs':float(r.mean()) if r.size else None,'p95_abs':float(np.quantile(r,.95)) if r.size else None,'bias':float(signed[mask].mean()) if r.size else None,'scale_wb_units':float(tm[k]),'mean_abs_in_scale_units':float(r.mean()/tm[k]) if r.size else None,
            'phase_bias':{f'{i},{j}':float(signed[mask & (np.indices(mask.shape)[0]%6==i) & (np.indices(mask.shape)[1]%6==j)].mean()) if np.any(mask & (np.indices(mask.shape)[0]%6==i) & (np.indices(mask.shape)[1]%6==j)) else None for i in range(6) for j in range(6)},
            'phase_mean_abs':{f'{i},{j}':float(residual[mask & (np.indices(mask.shape)[0]%6==i) & (np.indices(mask.shape)[1]%6==j)].mean()) if np.any(mask & (np.indices(mask.shape)[0]%6==i) & (np.indices(mask.shape)[1]%6==j)) else None for i in range(6) for j in range(6)}}
    mask=near & np.isfinite(yy);out['boundary_y_min']=float(yy[mask].min()) if mask.any() else None
    high=yy-gaussian_filter(yy,1.0); hb=by-gaussian_filter(by,1.0)
    out['boundary_high_frequency_rms']=float(np.sqrt(np.mean(high[mask]**2))) if mask.any() else None
    out['base_high_frequency_rms']=float(np.sqrt(np.mean(hb[mask]**2))) if mask.any() else None
    low=gaussian_filter(yy,1.0);base_low=gaussian_filter(by,1.0)
    relmask=mask & (low>1e-8) & (base_low>1e-8)
    relative=np.divide(high,low,out=np.zeros_like(high),where=low>1e-8)
    base_relative=np.divide(hb,base_low,out=np.zeros_like(hb),where=base_low>1e-8)
    out['relative_high_frequency_rms']=float(np.sqrt(np.mean(relative[relmask]**2))) if relmask.any() else None
    out['base_relative_high_frequency_rms']=float(np.sqrt(np.mean(base_relative[relmask]**2))) if relmask.any() else None
    out['high_frequency_ratio_to_base'] = out['boundary_high_frequency_rms']/out['base_high_frequency_rms'] if out['base_high_frequency_rms'] else None
    direction=mask & (yy>1e-8) & (by>1e-8)
    out['colour_direction_change_vs_base']=float(np.mean(np.abs(img[direction]/yy[direction,None]-base[direction]/by[direction,None]))) if direction.any() else None
    if truth is not None:
        ty=truth@coeff;truth_low=gaussian_filter(ty,1.0)
        truth_relative=np.divide(ty-truth_low,truth_low,out=np.zeros_like(ty),where=truth_low>1e-8)
        reltruth=relmask & (truth_low>1e-8)
        out['truth_relative_high_frequency_error_rms']=float(np.sqrt(np.mean((relative[reltruth]-truth_relative[reltruth])**2))) if reltruth.any() else None
        good=mask&(yy>1e-8)&(ty>1e-8)
        out['truth_y_mae']=float(np.mean(abs(yy[good]-ty[good]))) if good.any() else None
        out['truth_colour_direction_mae']=float(np.mean(abs(img[good]/yy[good,None]-truth[good]/ty[good,None]))) if good.any() else None
    return out


def render(img, transform, exposure, ev, grey):
    rgb=np.asarray(img)@transform.T
    if grey:
        y=rgb@Y;rgb=np.repeat(y[...,None],3,axis=-1)
    rgb=np.maximum(rgb*exposure*2.**ev,0)
    if ev==0: rgb=rgb/(1+rgb)
    rgb=np.clip(rgb,0,1);rgb=np.where(rgb<=.0031308,12.92*rgb,1.055*np.power(rgb,1/2.4)-.055)
    return Image.fromarray(np.uint8(np.clip(rgb*255+.5,0,255)))


def process(name, d, cal, calibration_wb, reuse, *, mode="free", fade=False):
    base=np.asarray(d['old'],dtype=np.float64); mosaic=d['mosaic'];cfa=d['cfa'];valid=d['valid'];wb=d['wb']; transform=d['transform'];coeff=Y@transform
    if 'frozen_q' in d:
        q,anchors,distance = d['frozen_q'],d['frozen_anchors'],d['frozen_distance']
        rgb=None;info={'available':True}
    else:
        q,anchors,distance,rgb,info=estimate_colour(mosaic,cfa,valid,coeff*wb)
    if info['available']:
        qwb=q*wb; prior_support=np.isfinite(qwb).all(axis=-1)
        if 'target_y' in d:
            target=d['target_y']; prior_support &= d['target_support'] & np.isfinite(target)
        else:
            a,b,aa,_,ainfo=estimate_affine(rgb,anchors,coeff*wb)
            if ainfo['available']:
                target,prior_support,_=reconstruct_affine(mosaic,cfa,valid,a,b,coeff*wb)
            else:
                target=np.full(valid.shape,np.nan);prior_support=np.zeros(valid.shape,bool)
    else:
        qwb=np.full_like(base,np.nan);target=np.full(valid.shape,np.nan);prior_support=np.zeros(valid.shape,bool)
    core=d['core'];weight=d['weight'];active=(weight>0) if mode=='free' else (weight>0)&~core
    # Keep a nine-pixel context halo outside the optimization region.
    active[:9,:]=False;active[-9:,:]=False;active[:,:9]=False;active[:,-9:]=False
    distance_core=distance_transform_edt(~core) if core.any() else np.full(core.shape,64.)
    t=np.clip(distance_core/64,0,1);W=weight*(t*t*(3-2*t)) if fade else weight.copy();safe=anchors.copy()
    case_cal=calibration_for_wb(cal,calibration_wb,wb)
    if reuse:
        with np.load(OUT/name/'arrays.npz') as saved:
            out=saved['joint'].copy()
            candidate=saved['unconverged_candidate'].copy() if 'unconverged_candidate' in saved else None
        diag=json.loads((OUT/'results.json').read_text())['case_results'][name]['solver']
    else:
        import time
        start=time.perf_counter();attempts=[]
        for limit in ((30,120,300) if MAXITER == 300 else (MAXITER,)):
            out,diag=solve(base,coeff,mosaic,cfa,valid,wb,qwb,target,active,core,W,safe,case_cal,prior_support=prior_support,maxiter=limit,core_mode=mode,raw_origin=tuple(d['raw_origin']))
            candidate=diag.pop('unconverged_candidate',None)
            attempts.append({'limit':limit,'status':diag['status'],'iterations':diag.get('iterations'),'elapsed_seconds':time.perf_counter()-start})
            if diag['status']!='unconverged_unchanged':break
        diag['attempts']=attempts
    if candidate is not None and (not np.isfinite(candidate).all() or (mode=='fixed' and not np.array_equal(candidate[core],base[core])) or not np.array_equal(candidate[~active],base[~active])):
        raise RuntimeError('unconverged candidate invariants failed')
    if name=='no_op' and not np.array_equal(out,base):
        raise RuntimeError('no-op output changed')
    if (mode=='fixed' and not np.array_equal(out[core],base[core])) or not np.array_equal(out[~active],base[~active]) or not np.isfinite(out).all():raise RuntimeError('invariants failed')
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    extra={} if candidate is None else {'unconverged_candidate':candidate}
    np.savez_compressed(folder/'arrays.npz',**extra,old=base,joint=out,mosaic=mosaic,cfa=cfa,valid=valid,core=core,active=active,weight=weight,gain_weight=W,q=qwb,target_y=target,prior_support=prior_support,anchors=anchors,anchor_distance=distance)
    images={'old':base,'joint':out}
    if 'old_affine' in d:images['old-affine']=d['old_affine']
    previous=ROOT/'tests/results/joint-boundary-v2'/name/'arrays.npz'
    if previous.exists():
        with np.load(previous) as z:images['previous-joint']=z['joint'].copy()
    elif 'previous_joint' in d:images['previous-joint']=d['previous_joint']
    if candidate is not None:images['unconverged']=candidate
    else:
        for ev in (0,-4,-6,-8):
            for grey in (False,True):
                stale=folder/f'unconverged-{ev}-{int(grey)}.png'
                if stale.exists():
                    Image.new('RGB',(192,64),'#222').save(stale)
    for label,img in ([] if reuse else images.items()):
        for ev in (0,-4,-6,-8):
            for grey in (False,True):render(img,transform,d['exposure'],ev,grey).save(folder/f'{label}-{ev}-{int(grey)}.png')
    boundary = perimeter(images,core,transform) if name.startswith('sun') else None
    if boundary is not None:
        summary={}
        for label, sectors in boundary.items():
            valleys=0; comparisons=0; chroma=[]
            for bins in sectors:
                for i in range(2,len(bins)-1):
                    a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
                    if None not in (a,b,c):
                        comparisons+=1;valleys+=int(b<a and b<c)
                for row in bins[1:]:
                    v=row['srgb_median']
                    if v is not None:
                        v=np.asarray(v);chroma.append(float((v.max()-v.min())/max(np.max(np.abs(v)),1e-12)))
            depths=[]
            for bins in sectors:
                for i in range(2,len(bins)-1):
                    a,b,c=(bins[j]['y_median'] for j in (i-1,i,i+1))
                    if None not in (a,b,c) and min(a,b,c)>0 and b<a and b<c:depths.append(float(np.log2(min(a,c)/b)))
            summary[label]={'local_y_valley_count':valleys,'tested_interior_bins':comparisons,
                            'valley_depth_max_ev':max(depths) if depths else None,
                            'valley_depth_median_ev':float(np.median(depths)) if depths else None,
                            'valley_depth_sum_ev':sum(depths),
                            'mean_relative_rgb_spread':float(np.mean(chroma)) if chroma else None}
        (folder/'perimeter.json').write_text(json.dumps({'sectors':boundary,'summary':summary},indent=2,allow_nan=False)+'\n')
    core_stats={}
    if core.any():
        base_y=base@coeff
        for label,img in images.items():
            img_y=img@coeff;mask=core&(img_y>1e-8)&(base_y>1e-8)
            core_stats[label]={'mean_y':float(img_y[core].mean()),'mean_y_change':float((img_y[core]-base_y[core]).mean()),
                'colour_direction_change':float(np.mean(np.abs(img[mask]/img_y[mask,None]-base[mask]/base_y[mask,None]))) if mask.any() else None}
    return {'core_stats':core_stats, 'perimeter_file':'perimeter.json' if boundary is not None else None, 'perimeter_summary':summary if boundary is not None else None, 'solver':diag,'metrics':{label:metrics(img,base,mosaic,cfa,valid,wb,coeff,core,active,case_cal.observation_scale,d.get('truth')) for label,img in images.items()},
            'colour_anchor_count':int(anchors.sum()),'prior_support_count':int(prior_support.sum()),'active_count':int(active.sum()),'core_count':int(core.sum()),
            'failure_policy':'failed_unchanged is fallback; unconverged image is diagnostic, not success', 'unconverged_candidate_available':candidate is not None,'observation_scale_case':case_cal.observation_scale.tolist(), 'scale_conversion':'fixed calibration WB-adjusted scale multiplied by case WB / calibration WB; log scales remain synthetic proxy', 'target':'fixed affine Y; not ground truth', 'core_mode':mode, 'fade':fade, 'raw_origin':list(d['raw_origin']), 'safe_anchor':'existing q anchors', 'gain_fade':'64px smoothstep' if fade else 'none; raw headroom weight'}


def main(reuse=False, pilot=False):
    paths=[SUN,PETALS,SUNY,PROBE,CAL,MANIFEST,Path(__file__),ROOT/'scripts/highlight_joint_boundary_v2.py',ROOT/'scripts/highlight_joint_calibration_units.py',ROOT/'tests/results/joint-boundary-v2/sun/arrays.npz']+[ROOT/'tests/results/joint-boundary-v2'/n/'arrays.npz' for n in ('petals','true_magenta','warm_to_neutral','colour_boundary','no_op')]+[SYNTH/f'{n}.npz' for n in ('true_magenta','warm_to_neutral','colour_boundary','no_op')]
    hashes={str(p):sha(p) for p in paths};c=json.loads(CAL.read_text());cal=Calibration(**{k:c[k] for k in ('observation_scale','prior_scale','edge_scale','gain_scale','source')})
    calibration_wb=np.asarray(json.loads(MANIFEST.read_text())['wb'],dtype=float)
    results={}
    with np.load(SUN) as z,np.load(SUNY) as y,np.load(PROBE) as p:
        full_coeff = Y@z['transform'] * p['wb']
        full_q, full_anchors, full_distance, _, full_info = estimate_colour(z['mosaic'],z['cfa'],z['valid'],full_coeff)
        if not full_info['available'] or not np.array_equal(full_anchors,y['q_anchors']) or not np.array_equal(full_distance,y['q_distance']):
            raise ValueError('full-frame frozen q anchor/distance mismatch')
        sl=np.s_[:,634:1146];d={k:z[k][sl].copy() for k in ('mosaic','cfa','valid','weight','core','before')};d.update(old=z['old_colour'][sl].copy(),old_affine=z['old-affine'][sl].copy(),wb=p['wb'].copy(),transform=z['transform'].copy(),exposure=float(z['exposure']),target_y=y['affine'][sl].copy(),target_support=y['affine_support'][sl].copy(),frozen_q=full_q[sl].copy(),frozen_anchors=full_anchors[sl].copy(),frozen_distance=full_distance[sl].copy(), raw_origin=(2596,1834))
        with np.load(ROOT/'tests/results/joint-boundary-v2/sun/arrays.npz') as old: d['previous_joint']=old['joint'].copy()
        for k in ('mosaic','cfa','valid'):
            if not np.array_equal(z[k][sl],p[k][sl]) or not np.array_equal(z[k][sl],y[k][sl]):raise ValueError(f'sun data mismatch {k}')
        results['sun']=process('sun',d,cal,calibration_wb,reuse)
        if not pilot:
            results['sun_fixed_no_fade']=process('sun_fixed_no_fade',d,cal,calibration_wb,reuse,mode='fixed')
            results['sun_free_fade']=process('sun_free_fade',d,cal,calibration_wb,reuse,mode='free',fade=True)
    if not pilot:
      with np.load(PETALS) as z:
        d={k:z[k].copy() for k in z.files};d['weight']=headroom_weight(d['mosaic'],d['cfa'],~d['valid'],np.ones(3));d['core']=np.zeros(d['valid'].shape,bool);d['exposure']=1.;d['raw_origin']=(3174,6528);results['petals']=process('petals',d,cal,calibration_wb,reuse)
    for name in (('warm_to_neutral',) if pilot else ('true_magenta','warm_to_neutral','colour_boundary','no_op')):
        with np.load(SYNTH/f'{name}.npz') as z:
            d={k:z[k].copy() for k in z.files};d.update(wb=np.ones(3),transform=np.eye(3),exposure=1.,raw_origin=(6,0));d['weight']=headroom_weight(d['mosaic'],d['cfa'],~d['valid'],np.ones(3));d['core']=(d['truth'].min(axis=-1)>=1);results[name]=process(name,d,cal,calibration_wb,reuse)
    if hashes!={str(p):sha(p) for p in paths}:raise RuntimeError('inputs changed')
    (OUT/'results.json').write_text(json.dumps({'source_sha256':hashes,'source_unchanged':True,'calibration':c,'cli':{'maxiter':MAXITER,'output_dir':str(OUT),'pilot':pilot},'case_results':results,'note':'CPU diagnostics only; held-out synthetic cases and real scenes are not calibration; fallback is not success.'},indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (OUT/'index.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><title>境界比較</title>
<style>body{background:#222;color:#eee;font-family:sans-serif;margin:16px}select{margin:3px;padding:4px}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px}.pane{overflow:auto;max-height:72vh;background:#111}.pane img{display:block;image-rendering:pixelated}.caption{font-weight:bold;margin:8px 0}</style>
<h1>ハイライト境界比較</h1><p>旧候補と共同推定。未収束時は旧候補のまま返すため改善を示しません。合成以外の真値は未知です。</p>
<select id="case"><option value="sun">太陽：中心自由・フェードなし</option><option value="sun_fixed_no_fade">太陽：中心固定・フェードなし</option><option value="sun_free_fade">太陽：中心自由・フェードあり</option><option value="petals">花びら</option><option value="true_magenta">真のマゼンタ</option><option value="warm_to_neutral">暖色から中性色</option><option value="colour_boundary">色の境界</option><option value="no_op">変更なし</option></select>
<select id="left"><option value="old">既存③</option><option value="old-affine">既存③＋Y64（太陽のみ）</option><option value="previous-joint">旧共同推定</option></select><select id="right"><option value="joint">正式出力</option><option value="unconverged">未収束候補（存在する場合のみ）</option></select>
<select id="ev"><option>0</option><option>-4</option><option selected>-6</option><option>-8</option></select><select id="zoom"><option value="fit" selected>全体表示</option><option value="1">100%</option><option value="4">400%</option></select><select id="g"><option value="0">カラー</option><option value="1">グレー</option></select>
<p>未収束の有限候補は診断用であり、成功とは扱いません。</p><div class="grid"><section><div id="cap-a" class="caption"></div><div class="pane"><img id="a"></div></section><section><div id="cap-b" class="caption"></div><div class="pane"><img id="b"></div></section></div>
<script>
const panes=[...document.querySelectorAll('.pane')];let syncing=false;
function size(img){let z=document.getElementById('zoom').value;if(z==='fit'){img.style.width='auto';img.style.maxWidth='100%'}else{img.style.maxWidth='none';img.style.width=(img.naturalWidth*Number(z))+'px'}}
function update(){for(const [id,sel] of [['a','left'],['b','right']]){let img=document.getElementById(id),s=document.getElementById(sel);document.getElementById('cap-'+id).textContent=s.options[s.selectedIndex].text;img.onload=()=>size(img);img.src=`${document.getElementById('case').value}/${s.value}-${document.getElementById('ev').value}-${document.getElementById('g').value}.png`;size(img)}}
panes.forEach((p,i)=>p.addEventListener('scroll',()=>{if(syncing)return;syncing=true;let q=panes[1-i];q.scrollLeft=p.scrollLeft;q.scrollTop=p.scrollTop;requestAnimationFrame(()=>syncing=false)}));document.querySelectorAll('select').forEach(x=>x.onchange=update);update();</script></html>''')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true',help='reuse saved solver outputs for metric-only reporting')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--maxiter',type=int,default=300)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    if args.maxiter <= 0:parser.error('--maxiter must be positive')
    MAXITER=args.maxiter;OUT=args.output_dir
    main(args.reuse,args.pilot)
