"""Diagnostic review: retain the existing correction at RAW clipping sites.

Compare identical-input field solves with and without fixed clipping cores.
The fixed core is not a white classifier: its existing colour is retained.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_guided_highlight_review import refine
from evaluate_highlight_recovery import camera_to_srgb,display
from export_highlight_recovery_gallery import inventory,orient,linear_display
from highlight_recovery_simple import demosaic_guide
from highlight_chroma_field import continuous_colour,single_clip_confidence,TRIAL_VERSION

BEST=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-guided24-selected')
LABELS={'baseline':'基準：24px平滑化','free':'前回：中心も色を動かす','fixed':'診断：飽和近傍の補正を保持'}


def process(entry,record,output):
    directory=output/entry['name'];directory.mkdir(parents=True,exist_ok=True)
    marker=directory/'result.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved.get('version')==TRIAL_VERSION:return saved
    print(entry['name'],'decoding',flush=True)
    _,data,meta,cfa,clipped,raw,wb,before,current=prepare(entry)
    transform=camera_to_srgb(data['mat'])
    weight=headroom_weight(raw,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    sampled=masked_recovery(before[::8,::8],current[::8,::8],weight[::8,::8])
    scale=float(np.quantile(sampled.sum(-1),.95))
    crops=list(record['crops'])
    if entry['name']=='_DSF4124':crops.insert(0,['上の花房・斑',2951,6341,520])
    results=[]
    for i,(label,y,x,size) in enumerate(crops):
        print(entry['name'],label,'solving',flush=True)
        halo=128;top,left=max(0,y-halo),max(0,x-halo)
        bottom,right=min(raw.shape[0],y+size+halo),min(raw.shape[1],x+size+halo)
        outer=np.s_[top:bottom,left:right];inside=np.s_[y-top:y-top+size,x-left:x-left+size]
        accepted=masked_recovery(before[outer],current[outer],weight[outer])
        base=refine(accepted,weight[outer],transform,guide_scale=scale)
        guide,support=demosaic_guide(raw[outer],cfa[outer],~clipped[outer]);guide*=wb[:3]
        confidence=single_clip_confidence(cfa[outer],clipped[outer],support,guide,weight[outer])
        fixed=weight[outer]>=1.
        cameras={'baseline':base[inside]};metrics={}
        for key,keep in [('free',None),('fixed',fixed)]:
            trial,info=continuous_colour(accepted,weight[outer],guide,confidence,transform,
                                        radius=24,observation_strength=0,fixed_mask=keep)
            cameras[key]=trial[inside];metrics[key]=info
            if key=='fixed':np.testing.assert_array_equal(trial[fixed],accepted[fixed])
            np.testing.assert_array_equal(trial[weight[outer]==0],accepted[weight[outer]==0])
        for key,rgb in cameras.items():
            for suffix,gain in [('ev0',1),('evm2',.25),('evm4',.0625)]:
                view=display(rgb,transform,record['exposure']) if suffix=='ev0' else linear_display(rgb,transform,record['exposure']*gain)
                Image.fromarray(orient(view,meta['flip'])).save(directory/f'{i}-{key}-{suffix}.png')
        # Additional common exposure view has no positive/negative channel
        # truncation. All variants share the same gamut-contraction factor.
        rgb={k:a@transform.T for k,a in cameras.items()}
        coeff=np.array([.2126,.7152,.0722]);neutral=np.maximum(rgb['baseline']@coeff,0)[...,None]
        lowest=np.minimum.reduce([a.min(-1) for a in rgb.values()])
        factor=np.minimum(1,neutral[...,0]/np.maximum(neutral[...,0]-lowest,1e-8))
        mapped={k:neutral+(a-neutral)*factor[...,None] for k,a in rgb.items()}
        gain=.95/max(max(float(a.max()) for a in mapped.values()),1e-6)
        for key,a in mapped.items():
            linear=np.clip(a*gain,0,1)
            encoded=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
            Image.fromarray(orient(np.round(encoded*255).astype(np.uint8),meta['flip'])).save(directory/f'{i}-{key}-common.png')
        # The overlay marks retained correction, not inferred true white.
        overlay=display(cameras['baseline'],transform,record['exposure']).astype(np.float32)
        mask=fixed[inside];overlay[mask]=.55*overlay[mask]+.45*np.array([40,220,255])
        Image.fromarray(orient(overlay.astype(np.uint8),meta['flip'])).save(directory/f'{i}-mask.png')
        counts=[]
        for c in range(3):
            own=cfa[y:y+size,x:x+size]==c
            counts.append(float(clipped[y:y+size,x:x+size][own].mean()))
        old_crop=i-1 if entry['name']=='_DSF4124' else i
        replay_error=None
        if old_crop>=0:
            with np.load(BEST/entry['name']/f'crop{old_crop}-linear.npz') as saved:
                replay_error=float(abs(cameras['baseline']-saved['trial']).max())
                np.testing.assert_allclose(cameras['baseline'],saved['trial'],atol=3e-6,rtol=3e-6)
        results.append(dict(label=label,raw_box=[y,x,size],fixed_fraction=float(mask.mean()),
                            raw_clipped_fractions_rgb=counts,metrics=metrics,baseline_replay_max_error=replay_error))
        np.savez_compressed(directory/f'{i}-linear.npz',**cameras,accepted=accepted[inside],
                            fixed_mask=mask,transform=transform,weight=weight[outer][inside])
    with Image.open(BEST/entry['name']/'trial_full_ev0.jpg') as original:
        context=original.copy()
    draw=ImageDraw.Draw(context);font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',26)
    h,w=raw.shape
    def point(y,x):
        if meta['flip']==5:return y/h*context.width,(w-x)/w*context.height
        if meta['flip']==6:return (h-y)/h*context.width,x/w*context.height
        if meta['flip']==3:return (w-x)/w*context.width,(h-y)/h*context.height
        return x/w*context.width,y/h*context.height
    for i,(_,y,x,size) in enumerate(crops):
        a,b=point(y,x),point(y+size,x+size)
        box=(min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1]))
        draw.rectangle(box,outline=(40,220,255),width=4)
        draw.text((box[0]+4,box[1]+4),str(i+1),font=font,fill=(255,255,0),stroke_width=2,stroke_fill='black')
    context.thumbnail((1100,1100));context.save(directory/'context.jpg',quality=93)
    result=dict(name=entry['name'],version=TRIAL_VERSION,crops=results)
    if entry['name']=='_DSF4124':
        y,x,size=2951,6341,520
        own=np.rot90(cfa[y:y+size,x:x+size])[241:257,168:184]
        clip=np.rot90(clipped[y:y+size,x:x+size])[241:257,168:184]
        result['upper_flower_centre_clipped_fractions_rgb']=[float(clip[own==c].mean()) for c in range(3)]
    marker.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(entry['name'],'finished',flush=True)
    return result


def add_hydrangea_lightroom(output,record):
    """Keep Lightroom as a colour reference under identical display conditions."""
    from analyze_highlight_gradients import lightroom_export,aligned_crop,save_view,Y_WEIGHTS
    directory=output/record['name']
    if all((directory/f'{i}-lr-common.png').exists() for i in range(len(record['crops']))):return
    ref,matrix,gamma,_=lightroom_export(Path.home()/'ResearchData/libraw_enhanced/highlight-recovery/desktop-exports/_DSF4124.png')
    root=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs')
    registration=json.loads((root/'highlight-gradient-analysis/registration.json').read_text())
    affine=np.array(next(r for r in registration if r['name']=='_DSF4124')['alignment']['matrix'])
    previous=json.loads((BEST/'_DSF4124/result.json').read_text())
    for i,crop in enumerate(record['crops']):
        with np.load(directory/f'{i}-linear.npz') as saved:
            rgb={k:saved[k]@saved['transform'].T for k in LABELS}
        y,x,size=crop['raw_box']
        lr=aligned_crop(ref,matrix,gamma,affine,(y,x,size,size))
        target=rgb['baseline']@Y_WEIGHTS
        neutral=np.maximum(target,0)[...,None]
        rgb['lr']=np.where((target>1e-6)[...,None],lr*neutral/np.maximum((lr@Y_WEIGHTS)[...,None],1e-8),neutral)
        lowest=np.minimum.reduce([a.min(-1) for a in rgb.values()])
        factor=np.minimum(1,neutral[...,0]/np.maximum(neutral[...,0]-lowest,1e-8))
        views={k:neutral+(a-neutral)*factor[...,None] for k,a in rgb.items()}
        gain=.95/max(max(float(a.max()) for a in views.values()),1e-6)
        for key,a in views.items():save_view(directory/f'{i}-{key}-common.png',a*gain,previous['flip'])
        # Existing camera-based EV views remain the baseline; LR has matched Y
        # and the same display operation. Common mode maps every column jointly.
        for suffix,ev in [('ev0',0),('evm2',-2),('evm4',-4)]:
            from evaluate_highlight_recovery import display_linear
            a=display_linear(rgb['lr'],np.eye(3),previous['exposure']) if ev==0 else rgb['lr']*previous['exposure']*2**ev
            save_view(directory/f'{i}-lr-{suffix}.png',a,previous['flip'])


def gallery(output,records):
    data=json.dumps(records,ensure_ascii=False)
    page='''<!doctype html><meta charset="utf-8"><title>中心の保持・選択11枚</title>
<style>body{background:#181818;color:#eee;font:16px system-ui;margin:auto;max-width:1600px;padding:16px}header{position:sticky;top:0;background:#181818;padding:12px}select{font:inherit;max-width:40%}.row{display:flex;gap:10px}figure{flex:1;width:0;margin:0}img{width:100%}#context{max-height:400px;width:auto;max-width:70%}#mask{max-width:500px;width:45%}</style>
<header><select id="photo" onchange="choose()"></select> <select id="crop" onchange="update()"></select>
<select id="ev" onchange="update()"><option value="common">共通露出・クリップなし</option><option value="ev0">0 EV・圧縮あり</option><option value="evm2">−2 EV・圧縮なし</option><option value="evm4">−4 EV・圧縮なし</option></select></header>
<p>中央と右は同じ80%試作を入力。右だけRAW飽和近傍（復元weight=1）の既存補正を固定し、その外側をつなぎます。全色飽和や「真の白」を判定したマスクではありません。色・明暗は同じ表示条件。クリックで原寸。</p>
<div class="row"><figure id="lrfigure"><figcaption>Lightroom（明るさを一致）</figcaption><a><img id="lr"></a></figure><figure><figcaption>基準：24px平滑化</figcaption><a><img id="baseline"></a></figure><figure><figcaption>前回：中心も色を動かす</figcaption><a><img id="free"></a></figure><figure><figcaption>診断：飽和近傍の補正を保持</figcaption><a><img id="fixed"></a></figure></div>
<p id="stats"></p><details><summary>固定範囲を見る（水色）</summary><img id="mask"></details>
<p>位置確認用の全体画像（基準24px版）</p><img id="context">
<p>−2/−4 EVでもSDR表示のチャンネルクリップは起こりえます。Lightroomを含む紫陽花の比較は <a href="../hydrangea-continuous-field/index.html">前の比較</a> にあります。本ページは中心保持の診断で、アプリ未導入です。</p>
<script>const records=__DATA__;let p=document.getElementById('photo'),c=document.getElementById('crop');for(let i=0;i<records.length;i++){let o=new Option(records[i].name,i);p.add(o);if(records[i].name==='_DSF4124')p.value=i;}
function choose(){c.innerHTML='';records[p.value].crops.forEach((r,i)=>c.add(new Option((i+1)+' '+r.label,i)));update();}
function update(){let r=records[p.value],q=r.crops[c.value],prefix=r.name+'/'+c.value+'-',ev=document.getElementById('ev').value;document.getElementById('lrfigure').style.display=r.has_lightroom?'':'none';for(let k of ['baseline','free','fixed',...(r.has_lightroom?['lr']:[])]){let i=document.getElementById(k);i.src=prefix+k+'-'+ev+'.png';i.parentElement.href=i.src;}document.getElementById('context').src=r.name+'/context.jpg';document.getElementById('mask').src=prefix+'mask.png';document.getElementById('stats').textContent='固定領域 '+(100*q.fixed_fraction).toFixed(1)+'% ／ RAW自色サンプルの飽和率 R/G/B: '+q.raw_clipped_fractions_rgb.map(v=>(100*v).toFixed(1)+'%').join(' / ');}
choose();</script>'''
    (output/'index.html').write_text(page.replace('__DATA__',data))
    (output/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--names',nargs='*');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    previous={r['name']:r for r in json.loads((BEST/'results.json').read_text())}
    records=[]
    for entry in sorted(inventory(),key=lambda e:e['name']!='_DSF4124'):
        if args.names and entry['name'] not in args.names:continue
        result=process(entry,previous[entry['name']],args.output)
        if entry['name']=='_DSF4124':
            add_hydrangea_lightroom(args.output,result);result['has_lightroom']=True
            (args.output/entry['name']/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        records.append(result);gallery(args.output,records)
