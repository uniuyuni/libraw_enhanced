"""Isolated no-R/B-blend comparison; CPU-only diagnostic prototype v0.1.0."""
import argparse
import ctypes
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from evaluate_sun_neutralisation_ablation import bridge as ablation_bridge, ROOT, CORE
from evaluate_sun_colour_gain import prepare_cpu, sha, compare
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_luminance_detail import encode
from evaluate_sun_core_connection import mono
from highlight_chroma_frame import refine_frame
from highlight_gate_trials import retain_green

VERSION='0.1.0'
YCOEF=np.array([.2126,.7152,.0722])


def bridge(directory):
    """Independent bridge: existing G then unchanged LoCA, skipping R/B blend."""
    ablation_bridge(directory)
    cpp=directory/'ablation.cpp'; text=cpp.read_text()
    needle='if (phase >= 2) {'
    if text.count(needle)!=1:raise RuntimeError('Unexpected phase injection')
    cpp.write_text(text.replace(needle,'if (phase == 2 || phase == 3) {'))
    lib=directory/'no-rb.dylib'; prefix=ROOT/'.pixi/libraw-install'
    subprocess.run(['/usr/bin/clang++','-O2','-std=c++17','-dynamiclib',f'-I{CORE}',f'-I{prefix}/include',str(cpp),f'-L{prefix}/lib','-lraw',f'-Wl,-rpath,{prefix}/lib','-framework','Accelerate','-o',str(lib)],check=True)
    dll=ctypes.CDLL(str(lib)); array=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    dll.ablation.argtypes=[array,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_int];dll.ablation.restype=ctypes.c_int
    return dll


def apply(dll,rgb,threshold,phase=4):
    if phase not in (1,2,3,4):raise ValueError('unknown stage')
    x=np.array(rgb,dtype=np.float32,order='C',copy=True)
    if x.ndim!=3 or x.shape[-1]!=3 or not np.isfinite(x).all() or not np.isfinite(threshold) or threshold<=0:raise ValueError('invalid input')
    if dll.ablation(x,*x.shape[:2],threshold,phase) or not np.isfinite(x).all():raise ValueError('native failure')
    return x


def cfa_residual(rgb, mosaic, cfa, wb, valid):
    measured=mosaic*wb[cfa]; own=np.take_along_axis(rgb,cfa[...,None],-1)[...,0]; err=np.abs(own-measured)[valid]
    return {'n':int(err.size),'mean_abs':float(err.mean()),'median_abs':float(np.median(err)),'p95_abs':float(np.quantile(err,.95)),
            'max_abs':float(err.max()),'count_above_1e-5':int((err>1e-5).sum())}


def perimeter(images,core,transform):
    """Perimeter bins by distance and angle, with exact linear Y and colour."""
    from scipy.ndimage import center_of_mass
    dist=distance_transform_edt(~core); cy,cx=center_of_mass(core); yy,xx=np.indices(core.shape)
    angle=(np.arctan2(yy-cy,xx-cx)+np.pi)/(2*np.pi)
    coeff=YCOEF@transform; out={}
    for name,rgb in images.items():
        y=rgb@coeff; srgb=rgb@transform.T
        rows=[]
        for sector in range(16):
            angular=(angle>=sector/16)&(angle<(sector+1)/16)
            bins=[]
            for lo,hi in ((0,1),(1,2),(2,3),(3,4),(4,5),(5,8),(8,16),(16,32),(32,64),(64,96)):
                m=angular & ((core if lo==0 else (dist>=lo)&(dist<hi)))
                bins.append({'distance':[lo,hi], 'count':int(m.sum()),'y_median':float(np.median(y[m])) if m.any() else None,
                    'srgb_median':np.median(srgb[m],axis=0).tolist() if m.any() else None})
            rows.append(bins)
        out[name]=rows
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    entry=next(e for e in json.loads(a.manifest.read_text())['added_samples']['raw'] if e['name']=='_DSF3426')
    paths=[a.manifest,Path(entry['path']),a.input,a.targets,a.prior/'source-linear.npy',a.prior/'colour-linear.npy',a.prior/'comparison-linear.npz',a.prior/'results.json',Path(__file__),ROOT/'scripts/evaluate_sun_neutralisation_ablation.py',ROOT/'scripts/evaluate_sun_colour_gain.py',CORE/'libraw_wrapper.cpp',CORE/'cpu_accelerator.cpp',CORE/'camera_matrices.cpp']
    hashes={str(x):sha(x) for x in paths}
    if hashes[entry['path']]!=entry['sha256']:raise ValueError('RAW hash mismatch')
    dll=bridge(a.output/'bridge');cv2.setNumThreads(2)
    print('CPU full-frame decode',flush=True)
    data,meta,cfa,clipped,mosaic,wb,before,current=prepare_cpu(entry)
    with np.load(a.input) as z:probe={k:z[k].copy() for k in z.files}
    with np.load(a.targets) as z:targets={k:z[k].copy() for k in z.files}
    y,x,h,w=map(int,probe['box']);sl=np.s_[y:y+h,x:x+w]
    if not np.array_equal(cfa[sl],probe['cfa']) or not np.array_equal(~clipped[sl],probe['valid']) or not np.allclose(mosaic[sl],probe['mosaic'],atol=1e-7,rtol=0) or not np.allclose(wb[:3],probe['wb'],atol=1e-7,rtol=0):raise ValueError('RAW mismatch')
    transform=camera_to_srgb(data['mat'])
    if not np.array_equal(transform,probe['transform']):raise ValueError('transform mismatch')
    print('no R/B + existing LoCA',flush=True)
    candidate=apply(dll,before,float(data['thr']))
    weight=headroom_weight(mosaic,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    source=np.lib.format.open_memmap(a.output/'source-linear.npy',mode='w+',dtype=np.float32,shape=before.shape)
    old_source=np.load(a.prior/'source-linear.npy',mmap_mode='r');old_rgb=np.load(a.prior/'colour-linear.npy',mmap_mode='r')
    exact=True
    for row in range(0,len(weight),128):
        block=np.s_[row:row+128]
        old=masked_recovery(before[block],current[block],weight[block]); old,_=retain_green(before[block],current[block],old,weight[block]);exact &= np.array_equal(old,old_source[block])
        base=masked_recovery(before[block],candidate[block],weight[block]);source[block],_=retain_green(before[block],candidate[block],base,weight[block])
    source.flush()
    if not exact:raise ValueError('Old source mismatch')
    final=np.lib.format.open_memmap(a.output/'colour-linear.npy',mode='w+',dtype=np.float32,shape=before.shape)
    print('full-frame 24px colour field',flush=True)
    _,field=refine_frame(source,weight,transform,prior_weakening=0,out=final,progress=lambda y,h:print(f'field {y}/{h}',flush=True) if y%2048==0 or y==h else None);final.flush()
    old=old_rgb[sl].copy();new=final[sl].copy()
    oldimgs,oldarr,oldinfo=compare(old,transform,targets,probe);newimgs,newarr,newinfo=compare(new,transform,targets,probe)
    with np.load(a.prior/'comparison-linear.npz') as z:
        for method in ('ratio','affine'):
            if not np.array_equal(oldarr[method+'_y'],z[method+'_y']):raise ValueError('Existing gain replay mismatch')
    images={'old-'+k:v for k,v in oldimgs.items() if not k.endswith('-smooth')};images.update({'new-'+k:v for k,v in newimgs.items() if not k.endswith('-smooth')})
    arrays={'old_colour':old,'new_colour':new,'before':before[sl].copy(),'mosaic':probe['mosaic'],'cfa':probe['cfa'],'valid':probe['valid'],'weight':weight[sl], 'core':newarr['affine_core'],'transform':transform,'exposure':probe['exposure']}
    arrays.update({k:v for k,v in images.items() if not k.endswith('colour')});np.savez_compressed(a.output/'linear.npz',**arrays)
    resid={name:cfa_residual(rgb,probe['mosaic'],probe['cfa'],probe['wb'],probe['valid']) for name,rgb in {'unrecovered':before[sl],**images}.items()}
    (a.output/'perimeter.json').write_text(json.dumps(perimeter(images,newarr['affine_core'],transform),indent=2))
    for name,img in images.items():
        d=a.output/name;d.mkdir();yy=img@(YCOEF@transform)
        for ev in (0,-4,-6,-8):
            encode(img,probe,ev).crop((0,2400,192,3000)).save(d/f'color-{ev}.png')
            mono(yy,probe,ev).crop((0,2400,192,3000)).save(d/f'gray-{ev}.png')
    after={str(x):sha(x) for x in paths}
    if after!=hashes:raise RuntimeError('Input changed')
    report={'version':VERSION,'cpu_only':True,'threshold':float(data['thr']),'field':field,'old_source_replay_exact':exact,
            'old_y_replay_exact':True,'old_gain':oldinfo,'new_gain':newinfo,'cfa_residual':resid,
            'input_sha256_before':hashes,'input_sha256_after':after,'bridge_cpp_sha256':sha(a.output/'bridge/ablation.cpp'),
            'bridge_dylib_sha256':sha(a.output/'bridge/no-rb.dylib'), 'note':'One valid CFA site measures one channel. All-saturated colour remains unknown.'}
    (a.output/'results.json').write_text(json.dumps(report,indent=2));(a.output/'index.html').write_text(PAGE)
    print(json.dumps({'old_source_replay':exact,'field':field,'cfa_residual':resid},indent=2),flush=True)

PAGE='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>太陽境界・R/B混合なし</title><style>body{background:#222;color:#eee;font:15px system-ui;margin:18px}select{padding:6px;margin:4px}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.viewport{height:72vh;overflow:auto;background:#111}img{display:block;margin:auto}</style><h1>太陽境界：既存③とR/B混合なし</h1><p>左は既存③、右はR/B混合を外した診断候補。色・輝度とも飽和中心の真値は不明です。通常はトーン圧縮あり、露出を下げた表示は圧縮なし。</p><select id="mode"><option value="colour">色のみ</option><option value="ratio">色＋色比Y・64px抑制</option><option value="affine">色＋一次式Y・64px抑制</option></select><select id="kind"><option value="color">カラー</option><option value="gray">輝度のみ</option></select><select id="ev"><option value="0">通常</option><option value="-4">−4EV</option><option value="-6" selected>−6EV</option><option value="-8">−8EV</option></select><select id="zoom"><option value="fit">全体</option><option value="1">100%</option><option value="4">400%</option><option value="8">800%</option></select><div class="panels"><div><h2>既存③</h2><div class="viewport"><img></div></div><div><h2>R/B混合なし</h2><div class="viewport"><img></div></div></div><script>const M=document.querySelector('#mode'),K=document.querySelector('#kind'),E=document.querySelector('#ev'),Z=document.querySelector('#zoom'),views=[...document.querySelectorAll('.viewport')],imgs=[...document.querySelectorAll('img')];let sync=false;function size(){imgs.forEach((im,i)=>{if(!im.naturalWidth)return;let k=Z.value==='fit'?Math.min(views[i].clientWidth/im.naturalWidth,views[i].clientHeight/im.naturalHeight):Number(Z.value);im.style.width=im.naturalWidth*k+'px';im.style.height=im.naturalHeight*k+'px';im.style.imageRendering=k>=1?'pixelated':'auto'})}function update(){imgs.forEach((im,i)=>{im.onload=size;im.src=(i?'new-':'old-')+M.value+'/'+K.value+'-'+E.value+'.png'})}[M,K,E].forEach(c=>c.onchange=update);Z.onchange=()=>{size();for(const v of views){v.scrollLeft=(v.scrollWidth-v.clientWidth)/2;v.scrollTop=(v.scrollHeight-v.clientHeight)/2}};views.forEach(v=>v.addEventListener('scroll',()=>{if(sync)return;sync=true;views.filter(o=>o!==v).forEach(o=>{o.scrollTop=v.scrollTop;o.scrollLeft=v.scrollLeft});requestAnimationFrame(()=>sync=false)}));window.onresize=size;update()</script></html>'''
if __name__=='__main__':main()
