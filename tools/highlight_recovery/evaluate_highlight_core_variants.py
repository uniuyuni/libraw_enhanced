"""Astra review experiments: one change at a time, fixed highlight cores."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from analyze_highlight_hydrangea import prepare
from analyze_highlight_gradients import lightroom_export,aligned_crop,save_view,Y_WEIGHTS
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_highlight_recovery import camera_to_srgb,display
from export_highlight_recovery_gallery import inventory,linear_display,orient
from highlight_recovery_simple import demosaic_guide
from highlight_chroma_field import continuous_colour,single_clip_confidence,TRIAL_VERSION

OLD=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-core-review')
BEST=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-guided24-selected')
VARIANTS={'reference':('採用基準：中心保持24px',24.,.85),
          'prior0':('試作A：拘束を弱めない24px',24.,0.),
          'radius12':('試作B：中心保持12px',12.,.85)}
DEFAULT_NAMES=['_DSF4124','_DSF5630','IMGP1858','X-T5 Room']


def cache_inputs(entry,old,output):
    directory=output/entry['name'];directory.mkdir(parents=True,exist_ok=True)
    paths=[directory/f'input{i}.npz' for i in range(len(old['crops']))]
    if all(p.exists() for p in paths):return
    print(entry['name'],'preparing RAW inputs',flush=True)
    _,data,meta,cfa,clipped,raw,wb,before,current=prepare(entry)
    weight=headroom_weight(raw,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    transform=camera_to_srgb(data['mat'])
    for i,region in enumerate(old['crops']):
        y,x,size=region['raw_box'];halo=128
        top,left=max(0,y-halo),max(0,x-halo)
        bottom,right=min(raw.shape[0],y+size+halo),min(raw.shape[1],x+size+halo)
        outer=np.s_[top:bottom,left:right]
        accepted=masked_recovery(before[outer],current[outer],weight[outer])
        guide,support=demosaic_guide(raw[outer],cfa[outer],~clipped[outer]);guide*=wb[:3]
        confidence=single_clip_confidence(cfa[outer],clipped[outer],support,guide,weight[outer])
        np.savez_compressed(paths[i],accepted=accepted,weight=weight[outer],confidence=confidence,
                            transform=transform,box=np.array([y-top,x-left,size]),flip=meta['flip'])
    shutil.copy2(OLD/entry['name']/'context.jpg',directory/'context.jpg')


def render(directory,index,cameras,transform,exposure,flip,lr=None):
    for key,camera in cameras.items():
        for suffix,gain in [('ev0',1.),('evm2',.25),('evm4',.0625)]:
            view=display(camera,transform,exposure) if suffix=='ev0' else linear_display(camera,transform,exposure*gain)
            Image.fromarray(orient(view,flip)).save(directory/f'{index}-{key}-{suffix}.png')
    rgb={key:a@transform.T for key,a in cameras.items()}
    if lr is not None:
        target=rgb['reference']@Y_WEIGHTS
        neutral=np.maximum(target,0)[...,None]
        rgb['lr']=np.where((target>1e-6)[...,None],lr*neutral/np.maximum((lr@Y_WEIGHTS)[...,None],1e-8),neutral)
        from evaluate_highlight_recovery import display_linear
        for suffix,ev in [('ev0',0),('evm2',-2),('evm4',-4)]:
            a=display_linear(rgb['lr'],np.eye(3),exposure) if ev==0 else rgb['lr']*exposure*2**ev
            save_view(directory/f'{index}-lr-{suffix}.png',a,flip)
    neutral=np.maximum(rgb['reference']@Y_WEIGHTS,0)[...,None]
    lowest=np.minimum.reduce([a.min(-1) for a in rgb.values()])
    factor=np.minimum(1,neutral[...,0]/np.maximum(neutral[...,0]-lowest,1e-8))
    mapped={k:neutral+(a-neutral)*factor[...,None] for k,a in rgb.items()}
    gain=.95/max(max(float(a.max()) for a in mapped.values()),1e-6)
    for key,a in mapped.items():save_view(directory/f'{index}-{key}-common.png',a*gain,flip)
    return gain


def evaluate(entry,old,output):
    directory=output/entry['name'];cache_inputs(entry,old,output)
    previous=json.loads((BEST/entry['name']/'result.json').read_text())
    lr_data=None
    if entry['name']=='_DSF4124':
        lr_data=lightroom_export(Path.home()/'ResearchData/libraw_enhanced/highlight-recovery/desktop-exports/_DSF4124.png')
        root=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs')
        registration=json.loads((root/'highlight-gradient-analysis/registration.json').read_text())
        affine=np.array(next(r for r in registration if r['name']==entry['name'])['alignment']['matrix'])
    reports=[]
    for i,region in enumerate(old['crops']):
        print(entry['name'],region['label'],'solving',flush=True)
        with np.load(directory/f'input{i}.npz') as inp:
            source=inp['accepted'];weight=inp['weight'];fixed=weight==1
            transform=inp['transform'];y,x,size=inp['box'];inside=np.s_[y:y+size,x:x+size]
            cameras={};metrics={}
            for key,(_,radius,weakening) in VARIANTS.items():
                confidence=None if weakening==0 else inp['confidence']
                result,info=continuous_colour(source,weight,None,confidence,transform,radius=radius,
                    observation_strength=0,fixed_mask=fixed,prior_weakening=weakening)
                np.testing.assert_array_equal(result[fixed],source[fixed])
                np.testing.assert_array_equal(result[weight==0],source[weight==0])
                assert info['relative_residual']<=1.01e-6 and info['max_y_error']<2e-6
                cameras[key]=result[inside];metrics[key]=info
            with np.load(OLD/entry['name']/f'{i}-linear.npz') as saved:
                replay=float(abs(cameras['reference']-saved['fixed']).max())
                np.testing.assert_array_equal(cameras['reference'],saved['fixed'])
            active=(weight[inside]>0)&~fixed[inside]
            for key in ('prior0','radius12'):
                delta=np.log(np.maximum(cameras[key],1e-6))-np.log(np.maximum(cameras['reference'],1e-6))
                delta-=delta.mean(-1,keepdims=True)
                distance=np.linalg.norm(delta,axis=-1)/np.log(2)
                metrics[key]['log_colour_distance_ev_p50_p95_max']=np.quantile(distance[active],[.5,.95,1.]).tolist() if active.any() else [0.,0.,0.]
                metrics[key]['fraction_changed_over_0_01ev_in_transition']=float((distance[active]>.01).mean()) if active.any() else 0.
            lr=None
            if lr_data is not None:
                yy,xx,ss=region['raw_box'];ref,matrix,gamma,_=lr_data
                lr=aligned_crop(ref,matrix,gamma,affine,(yy,xx,ss,ss))
            gain=render(directory,i,cameras,transform,previous['exposure'],int(inp['flip']),lr)
            np.savez_compressed(directory/f'{i}-linear.npz',**cameras,accepted=source[inside],weight=weight[inside],
                                fixed_mask=fixed[inside],transform=transform)
            # Count actual 8-bit display changes rather than relying on colour
            # distance as a proxy for visible improvement.
            with Image.open(directory/f'{i}-reference-common.png') as im:reference=np.asarray(im).astype(np.int16)
            for key in ('prior0','radius12'):
                with Image.open(directory/f'{i}-{key}-common.png') as im:delta=abs(np.asarray(im).astype(np.int16)-reference)
                metrics[key]['display_p99_max_code_difference']=[float(np.quantile(delta,.99)),int(delta.max())]
            reports.append(dict(label=region['label'],raw_box=region['raw_box'],reference_replay_error=replay,
                                transition_fraction=float(active.mean()),metrics=metrics,display_gain=gain))
            print({k:metrics[k].get('log_colour_distance_ev_p50_p95_max') for k in ('prior0','radius12')},flush=True)
    result=dict(name=entry['name'],version=TRIAL_VERSION,has_lightroom=lr_data is not None,crops=reports)
    (directory/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def gallery(output,records):
    page='''<!doctype html><meta charset="utf-8"><title>Astra提案・中心保持の比較</title>
<style>body{background:#181818;color:#eee;font:16px system-ui;max-width:1500px;margin:auto;padding:16px}header{position:sticky;top:0;background:#181818;padding:12px}select{font:inherit;max-width:45%}.row{display:flex;gap:12px}figure{flex:1;width:0;margin:0}img{width:100%}#context{width:auto;max-width:75%;max-height:400px}#lr{max-width:520px}button{font:inherit}</style>
<header><select id="photo" onchange="choose()"></select> <select id="crop" onchange="update()"></select>
<select id="ev" onchange="update()"><option value="common">共通露出・クリップなし</option><option value="ev0">0 EV・圧縮あり</option><option value="evm2">−2 EV・圧縮なし</option><option value="evm4">−4 EV・圧縮なし</option></select></header>
<p>全列で飽和近傍の既存補正を保持。左は前回の右端と同一の基準、中央は拘束の弱化だけを省いたA、右は尺度だけを半分にしたB。同じ入力・固定範囲・明るさです。クリックで原寸。</p>
<div class="row"><figure><figcaption>基準：中心保持24px</figcaption><a><img id="reference"></a></figure><figure><figcaption>A：拘束を弱めない24px</figcaption><a><img id="prior0"></a></figure><figure><figcaption>B：中心保持12px</figcaption><a><img id="radius12"></a></figure></div>
<p id="stats"></p><details id="lrpanel"><summary>Lightroomの参照（明るさを一致）</summary><a><img id="lr"></a></details>
<p>位置確認用の全体画像（従来24px版。今回の新案の全画面出力ではありません）</p><img id="context">
<p><a href="room-400-common.png">Roomの400%比較</a> · <a href="room-400-evm4.png">Roomの400%比較・−4 EV</a></p>
<p>暗い表示でもSDRのチャンネルクリップは起こりえます。色差や滑らかさの数値だけでは優劣を決めません。アプリ未導入の試作です。</p>
<script>const records=__DATA__;const p=document.getElementById('photo'),c=document.getElementById('crop');records.forEach((r,i)=>p.add(new Option(r.name,i)));
function choose(){c.innerHTML='';records[p.value].crops.forEach((r,i)=>c.add(new Option((i+1)+' '+r.label.replace('Claudeの',''),i)));update();}
function update(){const r=records[p.value],q=r.crops[c.value],prefix=r.name+'/'+c.value+'-',ev=document.getElementById('ev').value;for(const k of ['reference','prior0','radius12',...(r.has_lightroom?['lr']:[])]){const im=document.getElementById(k);im.src=prefix+k+'-'+ev+'.png';im.parentElement.href=im.src;}document.getElementById('lrpanel').style.display=r.has_lightroom?'':'none';document.getElementById('context').src=r.name+'/context.jpg';document.getElementById('stats').textContent='変更できる接続帯：切り抜きの '+(q.transition_fraction*100).toFixed(2)+'%（中心と補正外は全案で同一）';}
choose();</script>'''
    (output/'index.html').write_text(page.replace('__DATA__',json.dumps(records,ensure_ascii=False)))
    (output/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))


def detail_views(output):
    if not (output/'X-T5 Room/0-reference-common.png').exists():return
    font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',20)
    for suffix in ('common','evm4'):
        canvas=Image.new('RGB',(3*652,680),(24,24,24));draw=ImageDraw.Draw(canvas)
        for i,(key,(label,_,_)) in enumerate(VARIANTS.items()):
            with Image.open(output/'X-T5 Room'/f'0-{key}-{suffix}.png') as image:
                tile=image.crop((170,100,330,260)).resize((640,640),Image.Resampling.NEAREST)
            draw.text((i*652+5,5),label,font=font,fill='white');canvas.paste(tile,(i*652+5,35))
        canvas.save(output/f'room-400-{suffix}.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--names',nargs='+',default=DEFAULT_NAMES);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    previous={r['name']:r for r in json.loads((OLD/'results.json').read_text())}
    records=[]
    for entry in sorted(inventory(),key=lambda e:e['name']!='_DSF4124'):
        if entry['name'] not in args.names:continue
        records.append(evaluate(entry,previous[entry['name']],args.output));gallery(args.output,records)
    detail_views(args.output)
