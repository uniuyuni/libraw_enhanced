"""Lightroom/trial-3 full-image comparison; missing Lightroom stays absent."""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from analyze_highlight_gradients import lightroom_export,aligned_crop,Y_WEIGHTS
from evaluate_highlight_recovery import display_linear
from export_highlight_recovery_gallery import orient

REGISTRATION=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs/highlight-gradient-analysis/registration.json')


def gamut(linear):
    y=np.maximum(linear@Y_WEIGHTS,0)[...,None]
    low=linear.min(-1,keepdims=True)
    scale=np.minimum(1,y/np.maximum(y-low,1e-8))
    a=y+(linear-y)*scale
    scale=np.clip((1-y)/np.maximum(a.max(-1,keepdims=True)-y,1e-8),0,1)
    return np.clip(y+(a-y)*scale,0,1)


def encode(linear):
    a=gamut(linear)
    return np.round(np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)*255).astype(np.uint8)


def lightroom(output,r):
    source=Path.home()/'ResearchData/libraw_enhanced/highlight-recovery/desktop-exports'/f'{r["name"]}.png'
    registration=json.loads(REGISTRATION.read_text())
    found=next((a for a in registration if a['name']==r['name']),None)
    if not source.exists() or found is None:return False
    directory=output/r['directory'];marker=directory/'lightroom.json'
    key=hashlib.sha256(Path(__file__).read_bytes()+str(source.stat().st_mtime_ns).encode()+r['fingerprint'].encode()).hexdigest()
    if marker.exists() and json.loads(marker.read_text()).get('fingerprint')==key:return True
    print(r['name'],'aligning Lightroom export',flush=True)
    ref,T,gamma,settings=lightroom_export(source)
    affine=np.array(found['alignment']['matrix']);h,w=r['raw_height'],r['raw_width']
    green=np.load(directory/'green-linear.npy',mmap_mode='r');camera=np.asarray(r['transform'])
    xx=np.arange(w)[None,:]
    for view,gain in [('ev0',1.),('evm2',.25),('evm4',.0625)]:
        normal=np.empty((h,w,4),np.uint8);matched=np.empty_like(normal)
        for y in range(0,h,128):
            hh=min(128,h-y);yy=np.arange(y,y+hh)[:,None]
            lr=aligned_crop(ref,T,gamma,affine,(y,0,hh,w))
            sx=affine[0,0]*xx+affine[0,1]*yy+affine[0,2]
            sy=affine[1,0]*xx+affine[1,1]*yy+affine[1,2]
            alpha=((sx>=0)&(sx<ref.shape[1]-1)&(sy>=0)&(sy<ref.shape[0]-1)).astype(np.uint8)*255
            normal[y:y+hh,:,:3]=encode(lr*gain);normal[y:y+hh,:,3]=alpha
            g=green[y:y+hh]
            displayed=display_linear(g,camera,r['exposure']) if view=='ev0' else np.clip((g@camera.T)*r['exposure']*gain,0,1)
            target=np.maximum(displayed@Y_WEIGHTS,0)
            colour=lr*(target/np.maximum(lr@Y_WEIGHTS,1e-8))[...,None]
            matched[y:y+hh,:,:3]=encode(colour);matched[y:y+hh,:,3]=alpha
        for mode,pixels in [('standard',normal),('colour',matched)]:
            image=Image.fromarray(orient(pixels,r['flip']))
            image.save(directory/f'lightroom-{mode}-{view}.png',compress_level=1)
        del normal,matched
    marker.write_text(json.dumps(dict(fingerprint=key,source=str(source),settings=settings,
        mode='standard retains export luminance; colour matches trial-3 display Y; transparent outside export'),ensure_ascii=False,indent=2))
    return True


def viewer(output,records):
    template=Path(__file__).with_name('highlight_a_viewer.html').read_text()
    template=template.replace('A案・11枚の全画面比較','Lightroomと③・全画面11枚')
    template=template.replace('<option value="common">共通露出・クリップなし</option>','')
    template=template.replace('<option value="fit">全体</option>','<option value="fit" selected>全体</option>').replace('<option value="4" selected>400%</option>','<option value="4">400%</option>')
    template=template.replace('<label>表示 <select','<label id="modeLabel">比較 <select id="mode"><option value="standard">書き出し表示</option><option value="colour">色だけ比較・明るさ一致</option></select></label><label>表示 <select')
    template=template.replace('左は前回評価された中心保持24px、右はA案です。','Lightroomの書き出しがある2枚は左がLightroom、右が③です。残り9枚は③だけを表示します。')
    template=template.replace('<div id="position">','<p id="availability"></p><div id="position">')
    template=template.replace('<section class="panel"><h2>基準：中心保持24px</h2>','<section id="referencePanel" class="panel"><h2>Lightroom</h2>')
    template=template.replace('A案：中心保持・拘束の弱化なし','③Gを下げない').replace('基準の拡大画像','Lightroomの拡大画像').replace('A案の拡大画像','③の拡大画像')
    template=template.replace('中心と補正範囲外は保持しています。','Lightroomの書き出し範囲外は市松模様です。')
    start=template.index('<details>');end=template.index('</details>',start)+10
    template=template[:start]+'''<details><summary>比較条件</summary><p id="timing"></p><p>「書き出し表示」はLightroomの輝度を変更しません。③は試作用の色変換・トーン表示です。−2/−4 EVはLightroomでは書き出し後の暗化、③では線形データの露出変更であり、同じRAW設定で再現像した比較ではありません。「色だけ比較」はLightroomの画素ごとの輝度を③に合わせるため、明暗やディテールの比較には使えません。</p></details>'''+template[end:]
    a=template.index("function file(stage,suffix='')");b=template.index('\nasync function load',a)
    template=template[:a]+"function file(stage,suffix=''){return encodeURI(current.directory+'/'+(stage==='reference'?'lightroom-'+el('mode').value:'green')+'-'+exposure.value+suffix);}"+template[b:]
    template=template.replace("el('referenceLink').href=paths[0];","el('referenceLink').href=current.has_lightroom?paths[0]:'';")
    template=template.replace('Promise.all(paths.map(loadImage))','Promise.all(paths.map((p,i)=>i===0&&!r.has_lightroom?Promise.resolve(null):loadImage(p)))')
    template=template.replace("if(images[0].naturalWidth!==r.width||images[0].naturalHeight!==r.height||images[1].naturalWidth!==r.width||images[1].naturalHeight!==r.height)","if((r.has_lightroom&&(images[0].naturalWidth!==r.width||images[0].naturalHeight!==r.height))||images[1].naturalWidth!==r.width||images[1].naturalHeight!==r.height)")
    a=template.index(' const t=current.filter_seconds;');b=template.index('\n load();',a)
    template=template[:a]+" el('referencePanel').style.display=current.has_lightroom?'':'none';el('referencePanel').parentElement.style.gridTemplateColumns=current.has_lightroom?'repeat(2,minmax(0,1fr))':'1fr';el('modeLabel').style.display=current.has_lightroom?'':'none';el('availability').textContent=current.has_lightroom?'Lightroomと③を同じ位置で表示します。':'Lightroom書き出しなし：③のみを表示します。';el('timing').textContent='全画面を元解像度で処理・保存しています。アプリ未組み込みの試作です。';"+template[b:]
    template=template.replace("const views=[el('reference'),el('trial')],boxes=views.map", "const views=current.has_lightroom?[el('reference'),el('trial')]:[el('trial')],boxes=views.map")
    template=template.replace("ctx.drawImage(frames[i],sx,sy,sw,sh,", "if(current.has_lightroom&&i===0){for(let yy=0;yy<ch;yy+=12)for(let xx=0;xx<cw;xx+=12){ctx.fillStyle=((xx/12+yy/12)%2)?'#343941':'#22262c';ctx.fillRect(xx,yy,12,12);}}ctx.drawImage(frames[current.has_lightroom?i:1],sx,sy,sw,sh,")
    template=template.replace("exposure.addEventListener('change',load);","exposure.addEventListener('change',load);el('mode').addEventListener('change',load);")
    (output/'index.html').write_text(template.replace('__CATALOG__',json.dumps(records,ensure_ascii=False).replace('<','\\u003c')))


def build(output):
    records=json.loads((output/'results.json').read_text())
    for record in records:record['has_lightroom']=lightroom(output,record)
    viewer(output,records)
    (output/'viewer-catalog.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    print('Viewer:',len(records),'images;',sum(r['has_lightroom'] for r in records),'Lightroom references')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args();cv2.setNumThreads(2);build(a.output)
