"""CPU diagnostic: isolate existing legacy colour-recovery stages, v0.1.0.

This is an ablation, not a proposed reconstruction: the G-only stage can expose
false magenta and the fully saturated core does not provide true colour values.
"""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import argparse
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_sun_colour_gain import prepare_cpu, sha
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_highlight_recovery import camera_to_srgb
from evaluate_luminance_detail import encode
from evaluate_sun_core_connection import mono
from highlight_gate_trials import retain_green
from export_highlight_recovery_gallery import orient

VERSION = '0.1.0'
ROOT = _paths.SHADEWAVE
CORE = ROOT/'external/libraw_enhanced/core'


def bridge(directory):
    """Build a separate CPU bridge from the unchanged production function.

    1: G estimate only; 2: R/B blend, no LoCA; 3: R/B blend + LoCA.
    All modes disable the legacy white averaging, exactly as trial ③ does.
    """
    source = (CORE/'libraw_wrapper.cpp').read_text()
    start = source.index('  bool recover_highlights(ImageBufferFloat &rgb_buffer,')
    end = source.index('\n  // box_filter_normalized', start)
    code = source[start:end]
    signature = 'const float *wb_rgb = nullptr)'
    blend = '''      pixel[0] = pixel[0] * (1.f - sl) + (pixel[1] * grf) * sl;
      pixel[2] = pixel[2] * (1.f - sl) + (pixel[1] * gbf) * sl;
      pixel[1] = (pixel[0] / grf + pixel[2] / gbf) * 0.5f;'''
    average = 'corrections.reserve(white.size());'
    loca = '    size_t loca_compensated = 0;'
    for part in (signature, blend, average, loca):
        if code.count(part) != 1:
            raise RuntimeError('Production function changed; cannot safely instrument')
    code = code.replace(signature, 'const float *wb_rgb = nullptr, int phase = 3)')
    code = code.replace(blend, '      if (phase >= 2) {\n'+blend+'\n      }')
    code = code.replace(average, average+' white.clear();')
    code = code.replace(loca, '    if (phase < 3) return true;\n'+loca)
    cpp = '''#include "cpu_accelerator.h"
#include "camera_matrices.h"
#include "metal/constants.h"
#include <libraw/libraw.h>
#include <iostream>
#include <deque>
#include <limits>
#include <algorithm>
using namespace libraw_enhanced;
''' + code + '''
extern "C" int ablation(float *rgb, int h, int w, float threshold, int phase) {
  ImageBufferFloat b{reinterpret_cast<float(*)[3]>(rgb),size_t(w),size_t(h),3};
  recover_highlights(b, threshold, nullptr, nullptr, phase);
  return 0;
}
'''
    directory.mkdir(parents=True, exist_ok=True)
    source_path, library = directory/'ablation.cpp', directory/'ablation.dylib'
    source_path.write_text(cpp)
    prefix = ROOT/'.pixi/libraw-install'
    subprocess.run(['/usr/bin/clang++', '-O2', '-std=c++17', '-dynamiclib', f'-I{CORE}',
                    f'-I{prefix}/include', str(source_path), f'-L{prefix}/lib', '-lraw',
                    f'-Wl,-rpath,{prefix}/lib', '-framework', 'Accelerate', '-o', str(library)], check=True)
    dll = ctypes.CDLL(str(library))
    array = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    dll.ablation.argtypes = [array, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    dll.ablation.restype = ctypes.c_int
    return dll


def apply(dll, image, threshold, phase):
    if phase not in (1, 2, 3): raise ValueError('phase must be 1, 2 or 3')
    out = np.array(image, dtype=np.float32, order='C', copy=True)
    if out.ndim != 3 or out.shape[2] != 3 or not np.isfinite(out).all() or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('expected finite RGB and positive finite threshold')
    if dll.ablation(out, *out.shape[:2], threshold, phase): raise RuntimeError('bridge failed')
    if not np.isfinite(out).all(): raise ValueError('nonfinite output')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    entry = next(e for e in json.loads(args.manifest.read_text())['added_samples']['raw'] if e['name']=='_DSF3426')
    paths = [args.manifest, Path(entry['path']), args.input, args.prior/'source-linear.npy',
             args.prior/'colour-linear.npy', args.prior/'comparison-linear.npz', args.prior/'results.json',
             Path(__file__), ROOT/'scripts/evaluate_sun_colour_gain.py', CORE/'libraw_wrapper.cpp',
             CORE/'cpu_accelerator.cpp', CORE/'camera_matrices.cpp', ROOT/'scripts/highlight_trial_native.py']
    before_hashes = {str(p): sha(p) for p in paths}
    if before_hashes[entry['path']] != entry['sha256']: raise ValueError('RAW hash mismatch')
    dll = bridge(args.output/'bridge'); cv2.setNumThreads(2)
    print('CPU full-frame decode',flush=True)
    data, meta, cfa, clipped, mosaic, wb, before, current = prepare_cpu(entry)
    with np.load(args.input) as z: probe = {k:z[k].copy() for k in z.files}
    y,x,h,w = map(int,probe['box']); sl=np.s_[y:y+h,x:x+w]
    if (not np.array_equal(cfa[sl],probe['cfa']) or not np.array_equal(~clipped[sl],probe['valid'])
        or not np.allclose(mosaic[sl],probe['mosaic'],rtol=0,atol=1e-7)
        or not np.allclose(wb[:3],probe['wb'],rtol=0,atol=1e-7)):
        raise ValueError('Frozen RAW geometry/values differ')
    transform = camera_to_srgb(data['mat'])
    if not np.array_equal(transform, probe['transform']): raise ValueError('Transform mismatch')
    weight = headroom_weight(mosaic,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    saved_source=np.load(args.prior/'source-linear.npy',mmap_mode='r')
    saved_colour=np.load(args.prior/'colour-linear.npy',mmap_mode='r')
    images={'before':before[sl].copy()}
    replay={}; threshold=float(data['thr'])
    for phase,label in ((1,'g-only'),(2,'neutral-no-loca'),(3,'legacy')):
        print('full-frame phase',label,flush=True)
        stage=apply(dll,before,threshold,phase)
        if phase==3:
            replay['legacy_exact'] = bool(np.array_equal(stage,current))
            if not replay['legacy_exact']: raise ValueError('Legacy bridge replay differs')
            reconstructed=np.empty_like(stage)
            for row in range(0,len(weight),128):
                block=np.s_[row:row+128]
                old=masked_recovery(before[block],stage[block],weight[block])
                reconstructed[block],_=retain_green(before[block],stage[block],old,weight[block])
            replay['trial3_source_exact']=bool(np.array_equal(reconstructed,saved_source))
            if not replay['trial3_source_exact']:raise ValueError('Trial-3 source replay differs')
            images['source']=reconstructed[sl].copy()
            del reconstructed
        images[label]=stage[sl].copy(); del stage
    images['trial3']=saved_colour[sl].copy()
    with np.load(args.prior/'comparison-linear.npz') as z: core=z['affine_core'].copy()
    coeff=np.array([.2126,.7152,.0722])@transform
    arrays={'valid':probe['valid'],'cfa':probe['cfa'],'core':core,'weight':weight[sl],
            'transform':transform,'exposure':probe['exposure'],'box':probe['box']}
    arrays.update(images)
    np.savez_compressed(args.output/'linear.npz',**arrays)
    stats={}
    for label,img in images.items():
        folder=args.output/label;folder.mkdir()
        yy=img@coeff
        for ev in (0,-4,-6,-8):
            encode(img,probe,ev).crop((0,2400,192,3000)).save(folder/f'color-{ev}.png')
            mono(yy,probe,ev).crop((0,2400,192,3000)).save(folder/f'gray-{ev}.png')
        vals=orient(yy,5); rgb=orient(img@transform.T,5); valid=orient(probe['valid'],5); co=orient(core,5)
        stats[label]={'core_y_median':float(np.median(yy[core])), 'valid_sites_y_median':float(np.median(yy[probe['valid']])),
            'profile_x100_y2648_2663':[{'oriented_y':int(i),'Y':float(vals[i,100]),
                'linear_srgb':rgb[i,100].tolist(),'raw_site_valid':bool(valid[i,100]),'core':bool(co[i,100])}
                for i in range(2648,2664)]}
    after_hashes={str(p):sha(p) for p in paths}
    if before_hashes!=after_hashes:raise RuntimeError('Originals changed during run')
    result={'version':VERSION,'execution':'CPU PV1 disabled GPU; CPU bridge; no changes to production functions',
            'threshold':threshold,'box':probe['box'].tolist(),'viewer_oriented_crop':[0,2400,192,3000],
            'phases':{'before':'native demosaic, no recovery','g-only':'existing G estimate; no R/B blend or LoCA',
            'neutral-no-loca':'G and R/B blend; no LoCA','legacy':'G and R/B blend and LoCA; no white averaging',
            'source':'legacy + RAW headroom mask + retain green, before 24px field',
            'trial3':'saved source + 24px field'},'replay':replay,'stats':stats,
            'input_sha256_before':before_hashes,'input_sha256_after':after_hashes,
            'bridge_cpp_sha256':sha(args.output/'bridge/ablation.cpp'),'bridge_dylib_sha256':sha(args.output/'bridge/ablation.dylib'),
            'note':'RAW validity refers to one CFA photosite, not three RGB observations; saturated core colour is unknown.'}
    (args.output/'results.json').write_text(json.dumps(result,indent=2))
    (args.output/'index.html').write_text(PAGE)
    print(json.dumps({'replay':replay,'stage_count':len(images),'inputs_unchanged':True},indent=2),flush=True)


PAGE='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>太陽の灰色縁・段階比較</title><style>body{background:#222;color:#eee;font:15px system-ui;margin:18px}select{padding:6px;margin:4px}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.viewport{height:72vh;overflow:auto;background:#111}img{display:block;margin:auto}</style><h1>灰色の縁：同じ入力の段階比較</h1><p>Gのみは原因を分ける診断で、偽マゼンタを含む可能性があります。飽和中心の真の色や細部は不明です。通常はトーン圧縮あり、露出を下げた表示は圧縮なし。</p><select id="left"></select><select id="right"></select><select id="kind"><option value="color">カラー</option><option value="gray">輝度のみ</option></select><select id="ev"><option value="0">通常</option><option value="-4">−4EV</option><option value="-6" selected>−6EV</option><option value="-8">−8EV</option></select><select id="zoom"><option value="fit">全体</option><option value="1">100%</option><option value="4">400%</option><option value="8">800%</option></select><div class="panels"><div class="viewport"><img id="a"></div><div class="viewport"><img id="b"></div></div><script>const labels={'before':'補正前','g-only':'Gのみ','neutral-no-loca':'G＋R/B混合（LoCAなし）','legacy':'既存補正（LoCAあり）','source':'③・色場の前','trial3':'③・色場の後'},L=document.querySelector('#left'),R=document.querySelector('#right'),K=document.querySelector('#kind'),E=document.querySelector('#ev'),Z=document.querySelector('#zoom');for(const s of [L,R])for(const [v,t] of Object.entries(labels))s.add(new Option(t,v));L.value='g-only';R.value='trial3';const views=[...document.querySelectorAll('.viewport')],imgs=[...document.querySelectorAll('img')];let sync=false;function size(){imgs.forEach((im,i)=>{if(!im.naturalWidth)return;let k=Z.value==='fit'?Math.min(views[i].clientWidth/im.naturalWidth,views[i].clientHeight/im.naturalHeight):Number(Z.value);im.style.width=im.naturalWidth*k+'px';im.style.height=im.naturalHeight*k+'px';im.style.imageRendering=k>=1?'pixelated':'auto'})}function update(){imgs.forEach((im,i)=>{im.onload=size;im.src=(i?R.value:L.value)+'/'+K.value+'-'+E.value+'.png'})}[L,R,K,E].forEach(c=>c.onchange=update);Z.onchange=()=>{size();for(const v of views){v.scrollLeft=(v.scrollWidth-v.clientWidth)/2;v.scrollTop=(v.scrollHeight-v.clientHeight)/2}};views.forEach(v=>v.addEventListener('scroll',()=>{if(sync)return;sync=true;views.filter(o=>o!==v).forEach(o=>{o.scrollTop=v.scrollTop;o.scrollLeft=v.scrollLeft});requestAnimationFrame(()=>sync=false)}));window.onresize=size;update()</script></html>'''
if __name__=='__main__':main()
