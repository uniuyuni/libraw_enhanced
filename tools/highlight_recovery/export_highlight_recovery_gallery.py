#!/usr/bin/env python3
"""Full-frame review of every RAW used in the previous highlight trials.

Reconstruct at native resolution, then export 2560px whole-image views and
native-pixel crops. No processing is performed on a resized preview. Resume
from completed, fingerprinted records; write a local, network-free HTML viewer.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import gc
import hashlib
import html
import io
import json
import pathlib
import re
import time
import inspect

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from evaluate_highlight_recovery import ROOT, load_native, old_helpers, sensor_metadata, camera_to_srgb, display
import highlight_recovery_reference as R

STAGES = ("none", "current", "new")
VIEWS = (("ev0",1.),("evm2",.25),("evm4",.0625),("evm6",.015625))
REVIEW_NAMES = ('_DSF5366','_DSF6101','_DSF6694','_DSF6701','_DSF4161',
                '_DSF4124','_DSF6748','_DSF5630','IMGP1858','X-T5 Sankeien','X-T5 Room')
KNOWN_REGIONS = {
    "_DSF4124": [("葉の反射",4300,1850,600),("花びら",3000,6300,600),("花びら下",3900,0,600),
                 ("花の斑点",3318,6528,150),("花のハイライト",3168,6528,300)],
    "IMGP1858": [("明るい空",2450,5100,600),("枝と空",1750,450,600),("空の勾配",1600,4150,600),
                 ("空と木",2400,4608,300),("白い建物",1824,3744,300)],
    "X-T5 Room": [("日なたの壁",3500,4500,500),("壁・別位置",3500,4000,500),
                  ("カーテン",2200,3700,500),("暖色ランプ",0,4500,500),("装飾",2650,5650,500),
                  ("窓・右上",750,6150,600),("室内・下",3350,3800,600),("窓・右下",1650,6150,600)],
}


def inventory(all_images=False):
    import _decode_baseline_helper as H
    rows=json.loads((ROOT/"tests/results/highlight_impact/impact.json").read_text())
    paths=[]
    for filename in ("decode_testset.json","chroma_safety_set.json"):
        paths.extend(item["path"] for item in H.load_manifest(ROOT/"tests/fixtures/local"/filename))
    result=[]
    for row in rows:
        matches=list(dict.fromkeys(path for path in paths if pathlib.Path(path).stem==row["image"]))
        if len(matches)!=1:raise ValueError(f"Ambiguous RAW for {row['image']}: {matches}")
        path=pathlib.Path(matches[0]);path=path if path.is_absolute() else H.photo_root()/path
        result.append(dict(name=row["image"],path=str(path),camera=row.get("camera",""),old_tiles=row.get("tiles",[])))
    result.append(dict(name="X-T5 Room",path=str(Path.home() / "ProjectData/test_photos 2/X-T5 Room.RAF"),camera="X-T5",old_tiles=[]))
    if all_images:return result
    result.append(dict(name='_DSF4161',path=str(H.photo_root()/'X-T5/2026/2026-06-06 Shimomaruko/_DSF4161.RAF'),camera='X-T5',old_tiles=[]))
    by_name={entry['name']:entry for entry in result}
    return [by_name[name] for name in REVIEW_NAMES]


def export_fingerprint():
    # Include the actual decoder and renderer functions, not evaluation CLI
    # output paths. A CLI-only change cannot alter these exported pixels.
    parts=[pathlib.Path(R.__file__).read_bytes(),pathlib.Path(__file__).read_bytes()]
    parts.extend(inspect.getsource(f).encode() for f in (load_native,sensor_metadata,camera_to_srgb,display))
    parts.extend((ROOT/p).read_bytes() for p in ('scripts/highlight_sensor_metadata.cpp','cores/decode_profile.py'))
    import libraw_enhanced as lre
    parts.append(str(lre.__version__).encode())
    parts.extend(p.read_bytes() for p in sorted(pathlib.Path(lre.__file__).parent.rglob('*.so')))
    return hashlib.sha256(b''.join(parts)).hexdigest()


def linear_display(rgb,transform,exposure):
    """SDR diagnostic without shoulder or desaturation; lower EV reveals HDR."""
    lin=np.clip((rgb@transform.T)*exposure,0,1)
    encoded=np.where(lin<=.0031308,12.92*lin,1.055*lin**(1/2.4)-.055)
    return np.round(encoded*255).astype(np.uint8)


def orient(image,flip):
    if flip==3:return cv2.rotate(image,cv2.ROTATE_180)
    if flip==5:return cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flip==6:return cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE)
    return image


def regions_for(entry,clipped):
    h,w=clipped.shape
    candidates=list(KNOWN_REGIONS.get(entry["name"],[]))
    candidates += [(f"Claudeの確認位置 {i+1}",int(y),int(x),500) for i,(y,x,*_) in enumerate(entry["old_tiles"][:3])]
    # Include clipped-area boundaries even when the old global gate missed them.
    small=cv2.resize(clipped.astype(np.float32),(max(1,w//64),max(1,h//64)),interpolation=cv2.INTER_AREA)
    score=small*(1-small)
    for i in range(3):
        y,x=np.unravel_index(score.argmax(),score.shape)
        if score[y,x]<=0:break
        candidates.append((f"飽和境界 {i+1}",int(y*64)-180,int(x*64)-180,500))
        score[max(0,y-5):y+6,max(0,x-5):x+6]=0
    if not candidates:candidates=[("中央・未飽和の確認",h//2-250,w//2-250,500)]
    regions=[]
    for label,y,x,size in candidates:
        size=min(size,h,w);y=int(np.clip(y,0,h-size));x=int(np.clip(x,0,w-size))
        if any(abs(y-r['y'])<80 and abs(x-r['x'])<80 and size==r['size'] for r in regions):continue
        regions.append(dict(label=label,y=y,x=x,size=size))
    return regions


def save_views(rgb,stage,entry_dir,transform,exposure,flip,regions):
    h,w=rgb.shape[:2];scale=min(1.,2560/max(h,w))
    preview=cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    # Preserve native linear data so display experiments never require another
    # reconstruction, and pixel-level comparisons don't depend on 8-bit PNGs.
    cache=ROOT/'tests/results/highlight_recovery_v4/native'/entry_dir.name
    cache.mkdir(parents=True,exist_ok=True)
    if stage=='new':np.save(cache/'full_new.npy',rgb)
    for i,region in enumerate(regions):
        y,x,s=region['y'],region['x'],region['size']
        np.save(cache/f'crop{i}_{stage}.npy',rgb[y:y+s,x:x+s])
    for ev,gain in VIEWS:
        view=orient(display(preview,transform,exposure*gain),flip)
        cv2.imwrite(str(entry_dir/f"full_{stage}_{ev}.jpg"),cv2.cvtColor(view,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94])
        if ev=="ev0" and stage=="new":
            thumb=cv2.resize(view,(round(view.shape[1]*240/max(view.shape[:2])),round(view.shape[0]*240/max(view.shape[:2]))),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(entry_dir/"thumb.jpg"),cv2.cvtColor(thumb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,86])
        for i,region in enumerate(regions):
            y,x,s=region["y"],region["x"],region["size"]
            crop=orient(display(rgb[y:y+s,x:x+s],transform,exposure*gain),flip)
            cv2.imwrite(str(entry_dir/f"crop{i}_{stage}_{ev}.png"),cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))
        linear=orient(linear_display(preview,transform,exposure*gain),flip)
        cv2.imwrite(str(entry_dir/f'linear_full_{stage}_{ev}.jpg'),cv2.cvtColor(linear,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94])
        for i,region in enumerate(regions):
            y,x,s=region['y'],region['x'],region['size']
            crop=orient(linear_display(rgb[y:y+s,x:x+s],transform,exposure*gain),flip)
            cv2.imwrite(str(entry_dir/f'linear_crop{i}_{stage}_{ev}.png'),cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))


def lightroom_reference(name,entry_dir):
    source=pathlib.Path.home()/"ResearchData/libraw_enhanced/highlight-recovery/desktop-exports"/f"{name}.png"
    if name not in ("_DSF4124","IMGP1858") or not source.is_file():return False
    with Image.open(source) as original:
        profile=original.info.get("icc_profile")
        image=ImageOps.exif_transpose(original).convert("RGB")
        if profile:
            image=ImageCms.profileToProfile(image,ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile("sRGB"),outputMode="RGB")
        image.thumbnail((2560,2560))
        image.save(entry_dir/"lightroom_reference.jpg",quality=94,icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    return True


def process(entry,output,fingerprint):
    directory=output/entry["id"];directory.mkdir(parents=True,exist_ok=True)
    marker=directory/"result.json"
    source_stat=pathlib.Path(entry['path']).stat()
    source_stat=dict(size=source_stat.st_size,mtime_ns=source_stat.st_mtime_ns)
    if marker.is_file():
        record=json.loads(marker.read_text())
        if record.get("fingerprint")==fingerprint and record.get('source_stat')==source_stat and (directory/"full_new_ev0.jpg").is_file():return record
    t0=time.perf_counter()
    d=load_native(entry["path"])
    metadata=sensor_metadata(d["path"])
    rgb=d.pop("v0");current=d.pop("v3");raw=d.pop("raw")
    h,w=rgb.shape[:2];oy,ox=metadata["top_margin"],metadata["left_margin"]
    if (h,w)!=(metadata["height"],metadata["width"]):raise RuntimeError("Unsupported geometry")
    pat=np.asarray(metadata["raw_pattern"],np.uint8);p=len(pat)
    cfa=np.tile(pat,((raw.shape[0]+p-1)//p,(raw.shape[1]+p-1)//p))[:raw.shape[0],:raw.shape[1]]
    _,PM,_,_=old_helpers()
    clipped,_,peaks=PM.clip_map(raw,cfa,d["black"],metadata["white"])
    clipped=np.ascontiguousarray(clipped[oy:oy+h,ox:ox+w]);cfa=np.ascontiguousarray(cfa[oy:oy+h,ox:ox+w])
    regions=regions_for(entry,clipped)
    influence=R.cfa_influence(clipped,cfa)
    affected_pixels=int((influence.max(-1)>0).sum())
    del raw,cfa,clipped
    transform=camera_to_srgb(d["mat"])
    luminance=rgb[::8,::8]@transform[1,:]
    exposure=float(np.clip(.7/max(float(np.percentile(luminance,95)),1e-6),.05,8.))
    flip=metadata.get("flip",0)
    scale=min(1.,2560/max(h,w))
    preview_mask=cv2.resize(influence,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    mask=orient(np.round(preview_mask*255).astype(np.uint8),flip)
    del preview_mask
    cv2.imwrite(str(directory/'full_mask.png'),cv2.cvtColor(mask,cv2.COLOR_RGB2BGR))
    cache=ROOT/'tests/results/highlight_recovery_v4/native'/entry['id']
    cache.mkdir(parents=True,exist_ok=True)
    for i,region in enumerate(regions):
        y,x,s=region['y'],region['x'],region['size'];k=influence[y:y+s,x:x+s]
        np.save(cache/f'crop{i}_influence.npy',k)
        mask=orient(np.round(k*255).astype(np.uint8),flip)
        cv2.imwrite(str(directory/f'crop{i}_mask.png'),cv2.cvtColor(mask,cv2.COLOR_RGB2BGR))
    del mask
    save_views(rgb,"none",directory,transform,exposure,flip,regions)
    save_views(current,"current",directory,transform,exposure,flip,regions)
    del current,luminance;gc.collect()
    print(f"{entry['name']}: decoded {w}x{h}; reconstructing full frame ({affected_pixels:,} affected pixels)",flush=True)
    cap=np.asarray(d["wb"][:3],np.float32)*(metadata["white"]-d["black_levels"])/d["maximum"]
    diagnostics={};r0=time.perf_counter()
    recovered=R.reconstruct(rgb,influence,ceiling=cap,diagnostics=diagnostics)
    recovery_seconds=time.perf_counter()-r0
    changed_unaffected=lowered=nonfinite=0
    for y in range(0,h,256):
        src,out,k=rgb[y:y+256],recovered[y:y+256],influence[y:y+256]
        changed_unaffected+=int(np.count_nonzero((k==0)&(out!=src)))
        lowered+=int(np.count_nonzero(out<src));nonfinite+=int(np.count_nonzero(~np.isfinite(out)))
    if changed_unaffected or lowered or nonfinite:raise RuntimeError("Recovery invariants failed")
    save_views(recovered,"new",directory,transform,exposure,flip,regions)
    reference=lightroom_reference(entry["name"],directory)
    record={**entry,"fingerprint":fingerprint,"source_stat":source_stat,"reference_version":R.REFERENCE_VERSION,"native_shape":[h,w],"exposure":exposure,"regions":regions,
            "affected_pixels":affected_pixels,"changed_unaffected":changed_unaffected,"lowered":lowered,"nonfinite":nonfinite,
            "recovery_seconds":recovery_seconds,"total_seconds":time.perf_counter()-t0,"solver":diagnostics,
            "sensor_metadata":metadata,"lightroom_reference":reference,
            "peaks":{str(c):[int(v) for v in vs] for c,vs in peaks.items()}}
    marker.write_text(json.dumps(record,ensure_ascii=False,indent=2))
    return record


def write_index(output,entries,records):
    data=[{**e,**records.get(e["id"],{}),"ready":e["id"] in records} for e in entries]
    (output/"catalog.json").write_text(json.dumps(data,ensure_ascii=False,indent=2))
    body=HTML.replace("__DATA__",json.dumps(data,ensure_ascii=False).replace("</","<\\/"))
    (output/"index.html").write_text(body)
    completed=[r for r in data if r["ready"]]
    md=["# ハイライト復元 全画像比較",f"選択した確認セット。完了 {len(completed)}/{len(entries)} 枚。",
        "全体は元解像度で復元してから長辺2560pxへ縮小。拡大は元RAWの等倍切り抜きです。",
        "現行と新試作には同じ露出・色変換・表示の肩を適用。アプリの完成画像ではなく復元段の診断表示です。",
        "[全画像を切り替えて比較するビューア](index.html)","","| 画像 | 全体・現行 | 全体・新試作 | −2EV・新試作 |","|---|---|---|---|"]
    for r in completed:
        slug=r["id"]
        md.append(f"| {r['name']} | [現行]({slug}/full_current_ev0.jpg) | [新試作]({slug}/full_new_ev0.jpg) | [−2EV]({slug}/full_new_evm2.jpg) |")
    (output/"comparison.md").write_text("\n\n".join(md[:6])+"\n\n"+"\n".join(md[6:])+"\n")


HTML='''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ハイライト復元・全画像比較</title>
<style>*{box-sizing:border-box}body{margin:0;background:#15171b;color:#eef0f4;font:14px system-ui,sans-serif}header{padding:18px 24px;border-bottom:1px solid #333}h1{font-size:20px;margin:0 0 8px}p{color:#bbc2cd;line-height:1.65;margin:6px 0}main{display:grid;grid-template-columns:245px 1fr;min-height:90vh}aside{border-right:1px solid #333;padding:12px;max-height:calc(100vh - 120px);overflow:auto;position:sticky;top:0}.item{display:flex;align-items:center;gap:9px;padding:8px;cursor:pointer;border-radius:7px}.item:hover,.item.active{background:#343b48}.item img{width:74px;height:53px;object-fit:contain}.item small{color:#aab3c0}.item.pending{opacity:.4;cursor:default}section{padding:18px;min-width:0}button,select,input{font:inherit}button,select{padding:8px 12px;background:#2b3039;color:white;border:1px solid #505866;border-radius:5px}button{cursor:pointer}.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}.columns{display:grid;grid-template-columns:1fr 1fr;gap:12px}.panel{min-width:0;background:#08090b;border-radius:6px;overflow:hidden}.label{padding:10px;background:#252a33}.panel img{display:block;width:100%;max-height:74vh;object-fit:contain;cursor:zoom-in}.note{font-size:12px;color:#aeb7c5}.overlay{position:relative;max-height:74vh;overflow:hidden;background:#08090b}.overlay img{display:block;width:100%;max-height:74vh;object-fit:contain}.overlay .upper{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}input[type=range]{width:100%;margin:14px 0}.hidden{display:none!important}details{margin:20px 0}details img{max-width:100%;max-height:70vh}a{color:#a9d3ff}.pending-note{padding:40px}#title{font-size:19px}@media(max-width:800px){main{grid-template-columns:1fr}aside{position:static;max-height:190px;border-bottom:1px solid #444}.columns{grid-template-columns:1fr}.panel img,.overlay img{max-height:65vh}}</style>
<header><h1>ハイライト復元・全画像比較</h1><p id="progress"></p><p class="note">指定の11枚を確認する試作です。全体は長辺2560px、切り抜きは元画素。400%・800%は画素をそのまま拡大し、細部を生成しません。圧縮なしでは表示上限を超えた部分が白くなるため−2EV／−4EVも確認してください。現行は方式3単体。新試作は製品未組込。</p></header>
<main><aside id="list"></aside><section><div id="title"></div><div class="controls"><button id="prev">← 前</button><button id="next">次 →</button><select id="ev"><option value="ev0">共通の通常表示</option><option value="evm2">両方 −2EV</option><option value="evm4">両方 −4EV</option><option value="evm6">両方 −6EV</option></select><select id="region"></select><select id="render"><option value="">圧縮表示</option><option value="linear_">圧縮なし</option></select><select id="zoom"><option value="fit">画面に合わせる</option><option value="1">100%</option><option value="4">400%</option><option value="8">800%</option></select><select id="left"><option value="current">左：現行の復元</option><option value="none">左：復元なし</option></select><button id="toggle">重ねて比較</button></div>
<div id="pair" class="columns"><div class="panel"><div id="leftlabel" class="label"></div><img id="before"></div><div class="panel"><div class="label">新試作</div><img id="after"></div></div>
<div id="overlaybox" class="hidden"><div class="overlay"><img id="back"><div class="upper" id="upper"><img id="front"></div></div><input id="wipe" type="range" min="0" max="100" value="50"><div class="note">左側が現行（または復元なし）、右側が新試作</div></div><p id="info" class="note"></p><details><summary>RAW飽和の影響（補間範囲の近似）</summary><p class="note">赤・緑・青は各チャネルへの影響。明るいほど飽和サンプルの割合が高く、白は全チャネル、黒は影響なしです。5×5の近似です。</p><a id="masklink" target="_blank"><img id="maskimg" alt="RAW飽和の影響"></a></details><details id="lr" class="hidden"><summary>Lightroomの参考書き出し（露出・トーンは他の列と別）</summary><p class="note">既存の書き出しをsRGB表示に変換。レンズ補正・位置・トーンが違うため重ね合わせの評価には使っていません。</p><img id="lrimg"></details></section></main>
<script>const data=__DATA__;let selected=Math.max(0,data.findIndex(d=>d.ready));const $=id=>document.getElementById(id);let overlay=false;
$('progress').textContent=`確認セット：${data.filter(d=>d.ready).length} / ${data.length} 枚`;
data.forEach((d,i)=>{const e=document.createElement('div');e.className='item'+(d.ready?'':' pending');const im=document.createElement('img');if(d.ready)im.src=d.id+'/thumb.jpg';e.appendChild(im);const text=document.createElement('span');text.textContent=d.name;const br=document.createElement('br');text.appendChild(br);const sm=document.createElement('small');sm.textContent=d.camera+(d.ready?'':'・準備中');text.appendChild(sm);e.appendChild(text);if(d.ready)e.onclick=()=>{selected=i;show(true)};$('list').appendChild(e)});
function path(stage){const d=data[selected],reg=$('region').value,ev=$('ev').value;return d.id+'/'+$('render').value+(reg==='full'?'full':('crop'+reg))+'_'+stage+'_'+ev+(reg==='full'?'.jpg':'.png')}
function show(reset=false){const d=data[selected];if(!d.ready)return;$('title').textContent=d.name+' / '+d.camera;if(reset){$('region').replaceChildren(new Option('全体画像','full'));d.regions.forEach((r,i)=>$('region').add(new Option(r.label,String(i))))}const a=path($('left').value),b=path('new');$('before').src=a;$('after').src=b;$('front').src=a;$('back').src=b;$('leftlabel').textContent=$('left').value==='none'?'復元なし':'現行の復元';$('info').textContent=`元画像 ${d.native_shape[1]} × ${d.native_shape[0]} px ／ 飽和の影響 ${d.affected_pixels.toLocaleString()} 画素 ／ 復元 ${d.recovery_seconds.toFixed(1)} 秒 ／ 影響度0の成分の変更 ${d.changed_unaffected} ／ 暗化 ${d.lowered}`;const mr=$('region').value,mp=d.id+'/'+(mr==='full'?'full':('crop'+mr))+'_mask.png';$('maskimg').src=mp;$('masklink').href=mp;$('lr').classList.toggle('hidden',!d.lightroom_reference);if(d.lightroom_reference)$('lrimg').src=d.id+'/lightroom_reference.jpg';[...$('list').children].forEach((e,i)=>e.classList.toggle('active',i===selected))}
function move(dir){let i=selected;for(let n=0;n<data.length;n++){i=(i+dir+data.length)%data.length;if(data[i].ready){selected=i;show(true);return}}}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);['ev','region','left','render'].forEach(id=>$(id).onchange=()=>show());$('toggle').onclick=()=>{overlay=!overlay;$('pair').classList.toggle('hidden',overlay);$('overlaybox').classList.toggle('hidden',!overlay);$('toggle').textContent=overlay?'左右に並べる':'重ねて比較'};$('wipe').oninput=()=>{$('upper').style.clipPath=`inset(0 ${100-$('wipe').value}% 0 0)`};['before','after'].forEach(id=>$(id).onclick=()=>window.open($(id).src,'_blank'));document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft')move(-1);if(e.key==='ArrowRight')move(1)};show(true);</script>
<style>
#pair.nativezoom .panel{overflow:auto;max-height:75vh}
#pair.nativezoom{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
#pair.nativezoom img{max-height:none;max-width:none;object-fit:fill;image-rendering:pixelated}
#pair.nativezoom .label{position:sticky;top:0;z-index:1}
</style>
<script>
const showFit=show;
function applyZoom(){const native=$('region').value!=='full';$('zoom').disabled=!native;
 const z=native?$('zoom').value:'fit';$('pair').classList.toggle('nativezoom',z!=='fit');
 for(const id of ['before','after']){const im=$(id);im.style.width=z==='fit'?'100%':(data[selected].regions[Number($('region').value)].size*Number(z))+'px'}
 if(z!=='fit'&&overlay){$('toggle').click()}$('toggle').disabled=z!=='fit';
}
show=function(reset=false){showFit(reset);applyZoom()};$('zoom').onchange=applyZoom;
let syncing=false;const panels=[...document.querySelectorAll('#pair .panel')];
for(const panel of panels)panel.onscroll=()=>{if(syncing)return;syncing=true;const other=panels.find(p=>p!==panel);other.scrollTop=panel.scrollTop;other.scrollLeft=panel.scrollLeft;requestAnimationFrame(()=>syncing=false)};
applyZoom();
</script>
</html>'''


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--output",type=pathlib.Path,required=True);ap.add_argument("--only",nargs="+");ap.add_argument("--index-only",action="store_true");ap.add_argument('--all',action='store_true')
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    entries=inventory(args.all)
    for i,entry in enumerate(entries):entry['id']=f"{i+1:02d}_"+re.sub(r"[^A-Za-z0-9_-]","_",entry['name'])
    fingerprint=export_fingerprint()
    records={}
    for entry in entries:
        marker=args.output/entry['id']/"result.json"
        if marker.is_file():
            record=json.loads(marker.read_text())
            if record.get('fingerprint')==fingerprint:records[entry['id']]=record
    write_index(args.output,entries,records)
    if args.index_only:return
    for entry in entries:
        if args.only and entry['name'] not in args.only:continue
        print(f"[{len(records)}/{len(entries)}] {entry['name']}",flush=True)
        record=process(entry,args.output,fingerprint);records[entry['id']]=record
        write_index(args.output,entries,records)
        print(f"DONE {entry['name']}: {record['total_seconds']:.1f}s total, {record['recovery_seconds']:.1f}s recovery",flush=True)
        gc.collect()


if __name__=="__main__":main()
