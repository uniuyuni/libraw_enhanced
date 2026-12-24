"""Selected 11-image regression review of trial 3, at native ROI resolution."""
import json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_highlight_recovery import camera_to_srgb,display
from export_highlight_recovery_gallery import inventory,orient,linear_display
from highlight_chroma_field import continuous_colour
from highlight_gate_trials import retain_green
from evaluate_highlight_gate_trials import REGIONS

ROOT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs')
OUT=ROOT/'highlight-green-regression'
VERSION='0.1.0'


def cache(entry,regions):
    directory=OUT/entry['name'];directory.mkdir(parents=True,exist_ok=True)
    if entry['name']=='_DSF4124':return
    if all((directory/f'input{i}.npz').exists() for i in range(len(regions))):return
    print(entry['name'],'preparing native inputs',flush=True)
    _,data,meta,cfa,clip,raw,_,p,c=prepare(entry)
    weight=headroom_weight(raw,cfa,clip,(meta['white']-data['black_levels'])/data['maximum'])
    T=camera_to_srgb(data['mat'])
    for i,(_,y,x,h,w) in enumerate(regions):
        top,left=max(0,y-128),max(0,x-128);bottom,right=min(len(raw),y+h+128),min(raw.shape[1],x+w+128)
        sl=np.s_[top:bottom,left:right]
        np.savez_compressed(directory/f'input{i}.npz',before=p[sl],current=c[sl],weight=weight[sl],transform=T,
                            box=[y-top,x-left,h,w],flip=meta['flip'])


def evaluate(entry,regions):
    directory=OUT/entry['name'];cache(entry,regions)
    marker=directory/'result.json'
    if marker.exists():return json.loads(marker.read_text())
    exposure=json.loads((ROOT/'highlight-guided24-selected'/entry['name']/'result.json').read_text())['exposure']
    records=[]
    for i,(label,_,_,_,_) in enumerate(regions):
        print(entry['name'],label,'comparing',flush=True)
        path=ROOT/'highlight-gate-three'/f'input{i}.npz' if entry['name']=='_DSF4124' else directory/f'input{i}.npz'
        with np.load(path) as inp:
            p,c,weight=inp['before'],inp['current'],inp['weight'];T=inp['transform'];y,x,h,w=inp['box'];sl=np.s_[y:y+h,x:x+w]
            old=masked_recovery(p,c,weight);new,_=retain_green(p,c,old,weight)
            outputs={};metrics={};coeff=np.array([.2126,.7152,.0722])@T
            for key,source in [('reference',old),('a',new)]:
                result,info=continuous_colour(source,weight,None,None,T,prior_weakening=0,
                    observation_strength=0,fixed_mask=weight==1)
                np.testing.assert_array_equal(result[weight==0],old[weight==0])
                np.testing.assert_array_equal(result[weight==1],source[weight==1])
                if info['max_y_error']>2e-6:raise ValueError('Y error')
                outputs[key]=result[sl];metrics[key]=info
            delta=outputs['a']-outputs['reference']
            magnitude=np.max(abs(delta),axis=-1)
            change=dict(fraction_changed_over_1e_5=float((magnitude>1e-5).mean()),
                max_rgb_difference=float(magnitude.max()),max_y_difference_vs_old=float(abs(delta@coeff).max()),
                negative_samples_old=int((outputs['reference']<0).sum()),negative_samples_new=int((outputs['a']<0).sum()))
            colors={k:a@T.T for k,a in outputs.items()}
            neutral={k:np.maximum(a@np.array([.2126,.7152,.0722]),0)[...,None] for k,a in colors.items()}
            factor=np.minimum.reduce([np.minimum(1,neutral[k][...,0]/np.maximum(neutral[k][...,0]-a.min(-1),1e-8)) for k,a in colors.items()])
            mapped={k:neutral[k]+(a-neutral[k])*factor[...,None] for k,a in colors.items()}
            gain=.95/max(max(float(a.max()) for a in mapped.values()),1e-6)
            for key,a in outputs.items():
                for view,g in [('common',1),('ev0',1),('evm2',.25),('evm4',.0625)]:
                    if view=='common':
                        lin=np.clip(mapped[key]*gain,0,1);view_rgb=np.round(np.where(lin<=.0031308,12.92*lin,1.055*lin**(1/2.4)-.055)*255).astype(np.uint8)
                    else:view_rgb=display(a,T,exposure) if view=='ev0' else linear_display(a,T,exposure*g)
                    image=Image.fromarray(orient(view_rgb,int(inp['flip'])));image.save(directory/f'{i}-{key}-{view}.png')
                    image.thumbnail((1000,1000));image.save(directory/f'{i}-{key}-{view}-preview.jpg',quality=94)
            np.savez_compressed(directory/f'{i}-linear.npz',**outputs,transform=T)
            width,height=(h,w) if int(inp['flip']) in (5,6) else (w,h)
            records.append(dict(name=entry['name']+' / '+label,directory=entry['name'],prefix=str(i)+'-',
                width=int(width),height=int(height),presets=[dict(label=label,x=width/2,y=height/2)],
                metrics=metrics,change=change))
            print(change,flush=True)
    marker.write_text(json.dumps(records,ensure_ascii=False,indent=2));return records


def gallery(records):
    text=Path(__file__).with_name('highlight_a_viewer.html').read_text()
    text=text.replace('A案・11枚の全画面比較','③G保持・11枚の影響確認')
    text=text.replace('左は前回評価された中心保持24px、右はA案です。','左は基準A、右は③Gを下げない案です。全画面ではなく、元解像度の確認箇所で比較しています。')
    text=text.replace('基準：中心保持24px','基準A').replace('A案：中心保持・拘束の弱化なし','③Gを下げない')
    text=text.replace("current.directory+'/'+stage+'-'","current.directory+'/'+current.prefix+stage+'-'")
    start=text.index(' const t=current.filter_seconds;');end=text.index('\n load();',start)
    text=text[:start]+" el('timing').textContent='この場所でRGB差が1e-5を超える画素：'+(current.change.fraction_changed_over_1e_5*100).toFixed(2)+'%。変化の大きさだけで優劣は決めません。';"+text[end:]
    text=text.replace('処理時間と比較の条件','比較条件と範囲')
    start=text.index('<p>時間は全画面');end=text.index('</p>',start)+4;text=text[:start]+text[end:]
    text=text.replace('中心と補正範囲外は保持しています。','補正範囲外を保持し、新しい前段入力の明るさを後段で保持しています。')
    text=text.replace('全画面を原寸で開く','この切り抜きを原寸で開く')
    text=text.replace('<div id="position">','<p><a href="room-400-common.png">Roomの400%比較</a> · <a href="room-400-evm4.png">Roomの400%・−4 EV</a></p><div id="position">')
    (OUT/'index.html').write_text(text.replace('__CATALOG__',json.dumps(records,ensure_ascii=False)))
    (OUT/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);records=[]
    old={r['name']:r for r in json.loads((ROOT/'highlight-core-review/results.json').read_text())}
    for entry in sorted(inventory(),key=lambda e:e['name']!='_DSF4124'):
        regions=REGIONS if entry['name']=='_DSF4124' else [(r['label'],*r['raw_box'],r['raw_box'][2]) for r in old[entry['name']]['crops']]
        records.extend(evaluate(entry,regions));gallery(records)
