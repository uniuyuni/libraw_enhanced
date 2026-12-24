"""Compare a joint chromaticity solve against the full-frame 24px baseline."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from analyze_highlight_hydrangea import prepare
from analyze_highlight_gradients import lightroom_export,aligned_crop,save_view,Y_WEIGHTS
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_guided_highlight_review import refine
from evaluate_highlight_recovery import camera_to_srgb,display_linear
from highlight_recovery_simple import demosaic_guide
from highlight_chroma_field import continuous_colour,single_clip_confidence,TRIAL_VERSION

PREVIOUS=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs')
BEST=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-guided24-selected')
VARIANTS={'continuity24':('主候補：連続場24px・色比制約なし',24,0.),
          'field12':('連続場12px・残存色比0.35',12,.35),
          'field24':('連続場24px・残存色比0.35',24,.35)}


def cache_regions(output):
    locations=json.loads((PREVIOUS/'hydrangea-multisite/measurements.json').read_text())
    caches=[output/f'input{i+1}.npz' for i in range(len(locations))]
    if all(path.exists() for path in caches):
        ready=True
        for path in caches:
            with np.load(path) as saved:ready &= 'accepted' in saved.files
        if ready:return locations
    print('Decoding and preparing identical 24px baseline',flush=True)
    name,data,meta,cfa,clipped,raw,wb,before,current=prepare()
    transform=camera_to_srgb(data['mat'])
    weight=headroom_weight(raw,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    sampled=masked_recovery(before[::8,::8],current[::8,::8],weight[::8,::8])
    scale=float(np.quantile(sampled.sum(-1),.95))
    ref,matrix,gamma,_=lightroom_export(Path.home()/'ResearchData/libraw_enhanced/highlight-recovery/desktop-exports'/f'{name}.png')
    registrations=json.loads((PREVIOUS/'highlight-gradient-analysis/registration.json').read_text())
    affine=np.array(next(r for r in registrations if r['name']==name)['alignment']['matrix'])
    exposure=json.loads((BEST/name/'result.json').read_text())['exposure']
    for i,loc in enumerate(locations):
        y,x,size=loc['raw_box'];halo=128
        top,left=max(0,y-halo),max(0,x-halo)
        bottom,right=min(raw.shape[0],y+size+halo),min(raw.shape[1],x+size+halo)
        outer=np.s_[top:bottom,left:right]
        accepted=masked_recovery(before[outer],current[outer],weight[outer])
        baseline=refine(accepted,weight[outer],transform,guide_scale=scale)
        guide,support=demosaic_guide(raw[outer],cfa[outer],~clipped[outer])
        guide*=wb[:3]
        conf=single_clip_confidence(cfa[outer],clipped[outer],support,guide,weight[outer])
        lr=aligned_crop(ref,matrix,gamma,affine,(y,x,size,size))
        np.savez_compressed(output/f'input{i+1}.npz',accepted=accepted,baseline=baseline,weight=weight[outer],guide=guide,
                            confidence=conf,transform=transform,lightroom=lr,exposure=exposure,
                            box=np.array([y-top,x-left,size]),flip=meta['flip'])
        print('Cached',i+1,loc['label'],flush=True)
    return locations


def run(output):
    locations=cache_regions(output)
    reports=[]
    for i,loc in enumerate(locations):
        print('Solving',i+1,loc['label'],flush=True)
        with np.load(output/f'input{i+1}.npz') as saved:
            baseline=saved['baseline'];accepted=saved['accepted'];weight=saved['weight'];guide=saved['guide'];conf=saved['confidence']
            transform=saved['transform'];y,x,size=saved['box'];flip=int(saved['flip']);exposure=float(saved['exposure'])
            inside=np.s_[y:y+size,x:x+size]
            images={'lr':saved['lightroom'],'baseline':baseline[inside]@transform.T}
            luminance=images['baseline']@Y_WEIGHTS
            metrics={};cameras={}
            for key,(_,radius,strength) in VARIANTS.items():
                # Replace the 24px guided filter with one joint solve. Do not
                # stack two colour smoothers on the reference candidate.
                camera,info=continuous_colour(accepted,weight,guide,conf,transform,radius=radius,observation_strength=strength)
                cameras[key]=camera[inside]
                images[key]=camera[inside]@transform.T
                log_before=np.log(np.maximum(baseline[inside],1e-6));log_after=np.log(np.maximum(camera[inside],1e-6))
                pair_mask=conf[inside][...,0]>.5
                desired=np.log(np.maximum(guide[inside][...,1],1e-6)/np.maximum(guide[inside][...,2],1e-6))
                error=lambda z:float(np.median(abs(z[...,1][pair_mask]-z[...,2][pair_mask]-desired[pair_mask]))/np.log(2)) if pair_mask.any() else None
                info.update(pair_error_before_ev=error(log_before),pair_error_after_ev=error(log_after),
                            mean_log_colour_change=float(np.mean(abs((log_after-log_after.mean(-1,keepdims=True))-(log_before-log_before.mean(-1,keepdims=True))))))
                metrics[key]=info
                print(key,info,flush=True)
            np.savez_compressed(output/f'result{i+1}.npz',baseline=baseline[inside],lightroom=images['lr'],transform=transform,**cameras)
            # Common per-pixel Y and common gamut mapping isolate colour changes.
            neutral=np.maximum(luminance,0)[...,None];valid=luminance>1e-6
            matched={key:np.where(valid[...,None],rgb*(neutral/np.maximum((rgb@Y_WEIGHTS)[...,None],1e-8)),neutral) for key,rgb in images.items()}
            lowest=np.minimum.reduce([rgb.min(-1) for rgb in matched.values()])
            factor=np.where(lowest>=0,1,neutral[...,0]/np.maximum(neutral[...,0]-lowest,1e-8))
            mapped={key:neutral+(rgb-neutral)*factor[...,None] for key,rgb in matched.items()}
            gain=.95/max(float(rgb.max()) for rgb in mapped.values())
            for key,rgb in mapped.items():
                save_view(output/f'{i+1}-{key}-common.png',rgb*gain,flip)
                for suffix,ev in [('evm2',-2),('evm4',-4)]:
                    save_view(output/f'{i+1}-{key}-{suffix}.png',rgb*exposure*2**ev,flip)
            # EV0 uses exactly the existing common luminance shoulder.
            for key,rgb in matched.items():
                save_view(output/f'{i+1}-{key}-ev0.png',display_linear(rgb,np.eye(3),exposure),flip)
            reports.append(dict(region=i+1,label=loc['label'],version=TRIAL_VERSION,methods=metrics,
                                common_display_gain=gain,halo=128))
    (output/'measurements.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    diagnostics={}
    for i in (1,3):
        with np.load(output/f'result{i}.npz') as saved:
            details={}
            for key in ('baseline',*VARIANTS):
                rgb=np.rot90(saved[key])
                balance=np.log2(np.maximum(rgb[...,1],1e-6)/np.sqrt(np.maximum(rgb[...,0]*rgb[...,2],1e-12)))
                if i==1:
                    profile=np.median(balance[248:268,170:264],axis=0)
                    details[key]={'maximum_12px_change_ev':float(abs(profile[12:]-profile[:-12]).max())}
                else:
                    probes=[float(np.median(balance[y-8:y+8,x-8:x+8])) for x,y in ((176,249),(119,220),(412,326))]
                    details[key]={'centre_near_far_balance_ev':probes,'centre_near_difference_ev':abs(probes[0]-probes[1])}
            diagnostics[str(i)]=details
    (output/'colour-diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    make_gallery(output,locations)


def make_gallery(output,locations):
    labels={k:v[0] for k,v in VARIANTS.items()}
    html=['<!doctype html><meta charset="utf-8"><title>紫陽花・連続した色の場</title>',
          '<style>body{background:#181818;color:#eee;font:16px system-ui;max-width:1500px;margin:auto;padding:16px}header{position:sticky;top:0;background:#181818;padding:14px}.row{display:flex;gap:12px}figure{width:33%;margin:0}img{width:100%}select{font:inherit}</style>',
          '<header>新案 <select id="method" onchange="update()">']
    for key,label in labels.items():
        html.append(f'<option value="{key}"'+(' selected' if key=='continuity24' else '')+f'>{label}</option>')
    html+=['</select> 表示 <select id="ev" onchange="update()"><option value="common">共通露出・SDRクリップなし</option><option value="ev0">0 EV・トーン圧縮あり</option><option value="evm2">−2 EV・トーン圧縮なし</option><option value="evm4">−4 EV・トーン圧縮なし</option></select></header>',
           '<p>左Lightroom、中央は現在最良の24px版、右は新案。新案は24px平滑化を一つの連続場の計算に置き換えたものです。色を調べるため全列の線形輝度を24px版に一致。−2/−4 EVでもSDR表示上のクリップは起こりえます。クリックで原寸。新案は範囲を区切った試作で、アプリ未導入です。</p>']
    for i,loc in enumerate(locations):
        html.append(f'<h3>{i+1} {loc["label"]}</h3><div class="row">')
        for key,label in [('lr','Lightroom'),('baseline','現在最良の24px版'),('new','選択した新案')]:
            method='continuity24' if key=='new' else key
            src=f'{i+1}-{method}-common.png'
            html.append(f'<figure><figcaption>{label}</figcaption><a href="{src}"><img loading="lazy" data-region="{i+1}" data-key="{key}" src="{src}"></a></figure>')
        html.append('</div>')
    html.append('<script>function update(){for(const i of document.querySelectorAll("img[data-region]")){let k=i.dataset.key==="new"?document.getElementById("method").value:i.dataset.key;i.src=i.dataset.region+"-"+k+"-"+document.getElementById("ev").value+".png";i.parentElement.href=i.src;}}</script>')
    (output/'index.html').write_text('\n'.join(html))
    font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',17)
    sheet=Image.new('RGB',(3*370,3*405),(24,24,24));draw=ImageDraw.Draw(sheet)
    for row,region in enumerate((3,1,2)):
        for col,(key,label) in enumerate((('lr','Lightroom'),('baseline','基準の24px平滑化'),('continuity24','連続場24px・主候補'))):
            left,top=col*370+5,row*405+5
            draw.text((left,top),f'{region} {label}',font=font,fill='white')
            with Image.open(output/f'{region}-{key}-common.png') as image:
                sheet.paste(image.resize((360,360),Image.Resampling.LANCZOS),(left,top+30))
    sheet.save(output/'comparison.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2);run(args.output)
