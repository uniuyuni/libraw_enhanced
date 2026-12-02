"""Refresh the full sky, widest curtain clip, and labels from the review."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label, maximum_filter, find_objects, uniform_filter

import render_review_grid as r
from raw_plateau_fullframe_control import load_sensor
from raw_plateau_stream import stream
from raw_first_real import demosaicer


def normalized_dn(name):
    raw,cfa,geo,black,white=load_sensor(name)
    t,l,h,w=(geo[k] for k in ('top_margin','left_margin','active_height','active_width'))
    area=np.s_[t:t+h,l:l+w]
    return raw,cfa,area,black,white,geo


def wide_sky():
    path=r.TEST/'highlight_recovery_v3/cache/sky.npz'
    with np.load(path) as z:
        levels=z['black_levels']; maximum=float(z['maximum']); wb=z['wb']
        origin=z['origin']; wanted_cfa=z['cfa'][:80,:80]
    raw,cfa,area,_,_,geo=normalized_dn('IMGP1858')
    m=(raw[area].astype(np.float32)-levels[cfa[area]])/maximum
    y,x=map(int,origin)
    assert np.array_equal(cfa[area][y:y+80,x:x+80],wanted_cfa)
    before=r.native.demosaic(m,r.RAW['IMGP1858'],np.r_[wb,wb[1]].astype(np.float32),maximum)
    del m,raw,cfa
    base=np.load(r.D/'IMGP1858/green-linear.npy',mmap_mode='r')
    assert before.shape==base.shape
    d=json.loads((r.D/'IMGP1858/source.json').read_text());d['transform']=np.asarray(d['transform'])
    preview_width=1800
    preview_height=int(round(before.shape[0]*preview_width/before.shape[1]))
    a,b=r.images(d,[cv2.resize(v,(preview_width,preview_height),interpolation=cv2.INTER_AREA)
                     for v in (before,base)],-2)
    r.add('sky-wide','広い空 IMGP1858・全景',[a,None,b],
          ['復元前のRAW現像・全景','目標画像なし','G保持の比較候補・全景'],
          f'写真全体 {before.shape[1]}×{before.shape[0]}。左右とも同じ露出 −2 EV、長辺1800pxで表示。')


def curtain():
    path=r.TEST/'highlight_recovery_v3/cache/room.npz'
    with np.load(path) as z:
        levels=z['black_levels']; maximum=float(z['maximum']); wb=z['wb']
        origin=z['origin']; wanted_cfa=z['cfa'][:80,:80]
    raw,cfa,area,black,white,geo=normalized_dn('X-T5 Room')
    peaks,threshold,chunks=stream(raw,cfa,black,white)
    bits=np.empty(raw.shape,bool)
    for y,block in chunks(): bits[y:y+len(block)]=block
    mask=bits[area]
    active_cfa=cfa[area]
    y,x=map(int,origin)
    assert np.array_equal(active_cfa[y:y+80,x:x+80],wanted_cfa)
    height,width=mask.shape
    data=json.loads((r.D/'X-T5 Room/source.json').read_text())
    assert data['flip']==0
    # Fabric polygons identified on the stored whole-frame 1500x1002 preview.
    # Window glass and objects in front of the curtains are excluded as far as
    # the preview makes them distinguishable.
    polygons=[
        [(104,188),(194,190),(178,367),(149,587),(151,667),(102,666),(101,432)],
        [(288,188),(390,188),(375,656),(336,661),(329,526),(299,403)],
        [(735,187),(817,188),(798,313),(782,433),(769,511),(770,678),(731,681),(743,516)],
        [(1172,136),(1241,105),(1231,228),(1210,357),(1206,482),(1211,586),(1209,694),(1177,705),(1175,537)],
        [(1240,106),(1297,72),(1313,235),(1313,471),(1311,613),(1324,704),(1299,713),(1282,582),(1281,429),(1270,290),(1255,200)]]
    fabric=np.zeros(mask.shape,np.uint8)
    for points in polygons:
        xy=np.rint(np.array(points)*[width/1500.,height/1002.]).astype(np.int32)
        cv2.fillPoly(fabric,[xy],1)
    # Crop to the fabric domain before labeling to limit temporary memory.
    a,b,c,d=r.cropbox(fabric>0)
    local=np.s_[b:d,a:c]
    actual=mask[local]&(fabric[local]>0)
    expanded=maximum_filter(actual,size=7)
    groups,count=label(expanded)
    counts=np.bincount(groups[actual],minlength=count+1)
    counts[0]=0
    largest=int(np.argmax(counts)); ys,xs=find_objects(groups)[largest-1]
    y0,y1=b+ys.start,b+ys.stop; x0,x1=a+xs.start,a+xs.stop
    # Keep a visible margin and preserve the selected footprint's aspect.
    crop=np.s_[max(0,y0-52):min(height,y1+52),max(0,x0-52):min(width,x1+52)]
    outer=np.s_[max(0,y0-116):min(height,y1+116),max(0,x0-116):min(width,x1+116)]
    chan=active_cfa[outer]
    m=(raw[area][outer].astype(np.float32)-levels[chan])/maximum
    valid=~mask[outer].copy()
    del raw,cfa,active_cfa,mask,bits,chunks,peaks
    spec=dict(wb=wb,cfa=chan)
    run,_,_=demosaicer(spec,'room')
    before=run(m)
    weight=r.headroom_weight(m,chan,~valid,np.ones(3))
    core=r.derive_preserve_mask(valid,chan)
    stage=r.native.recover(before,.5,white_average=True)
    base,_=r.retain_green(before,stage,r.masked_recovery(before,stage,weight),weight)
    data['transform']=np.asarray(data['transform'])
    coef=np.array([.2126,.7152,.0722])@data['transform']
    proposal,_,_=r.propagate(m,chan,valid,wb,before,base,weight,core,y_coeff=coef)
    crop_local=np.s_[crop[0].start-outer[0].start:crop[0].stop-outer[0].start,
                     crop[1].start-outer[1].start:crop[1].stop-outer[1].start]
    before_tile,proposal_tile=before[crop_local],proposal[crop_local]
    low,high=r.images(data,[before_tile,proposal_tile],-4)
    r.add('room','Room・カーテンで最大の飽和箇所',[low,None,high],
          ['復元前のRAW現像','目標画像なし','現融合・同じ範囲で再計算'],
          f'全景のカーテン布地として囲った領域内。RAW飽和 {int(counts[largest]):,}点の連結群を選択。左右−4 EV。織り目と折り目、紫の広がりを確認。フリンジ補正は追加していない。')
    full=Image.open(r.D/'X-T5 Room/green-evm2-preview.jpg').convert('RGB')
    from PIL import ImageDraw
    fb=ImageDraw.Draw(full)
    fb.rectangle(tuple(map(round,[crop[1].start*1500/width,crop[0].start*1002/height,
                              crop[1].stop*1500/width,crop[0].stop*1002/height])),outline='#ffc654',width=3)
    full.save(r.OUT/'room-location.png')
    r.rows[-1]['extras']=[('全景で位置を確認','room-location.png')]
    visible_mask=~valid[crop_local]
    extent=min(240,len(visible_mask))
    ys=int(np.argmax(np.convolve(visible_mask.sum(1),np.ones(extent),mode='valid')))
    sample=np.s_[ys:ys+extent,:]
    p,q=r.images(data,[before_tile[sample],proposal_tile[sample]],-4)
    r.add('room-detail','Room・最大飽和箇所の拡大',[p,None,q],
          ['復元前のRAW現像','目標画像なし','現融合・拡大'],
          '上の切り出しの中から、240行あたりのRAW飽和点が最多の位置。左右−4 EV。')
    return dict(clip_count=int(counts[largest]),active_box=[y0,x0,y1,x1],
                canvas_size=list(full.size),candidate='current fusion replayed on selected native crop')


def magenta(row):
    k='magenta'
    cfg=r.read(r.TEST/'highlight_recovery_v3/cache'/f'{k}.npz')
    masks=r.read(r.TEST/'local-fill-gallery-v1'/k/'result.npz')
    z=masks['affected']
    y,x=np.unravel_index(uniform_filter(z.astype('float32'),160).argmax(),z.shape)
    y=int(np.clip(y-100,0,z.shape[0]-200));x=int(np.clip(x-100,0,z.shape[1]-200))
    box=np.s_[y:y+200,x:x+200]
    marks=cfg['clipped'][box]
    label_map=cfg['cfa'][box]
    counts=np.bincount(label_map[marks],minlength=3)
    mask=np.zeros((200,200,3),np.uint8)
    mask[marks]=np.array([[244,88,88],[104,222,126],[92,148,248]],np.uint8)[label_map[marks]]
    Image.fromarray(mask).save(r.OUT/'magenta-raw-mask.png')
    row['note']=(f'RAW飽和判定 {int(counts.sum()):,}/40,000点（R {counts[0]:,}、G {counts[1]:,}、B {counts[2]:,}）。'
                 '左は復元前の見え方。細部と強い色を残す比較基準で、飽和した色の正解画像は未確認。'
                 '右は色を薄めて細部を弱めた旧試作。')
    row['labels'][2]='旧局所補完（真色保持は未達）'
    row['extras']=[('保存RAWの飽和位置（赤・緑・青）','magenta-raw-mask.png')]
    return dict(clip_rgb=counts.tolist(),sites=40000,crop=[y,x,200,200])


def main():
    old=json.loads((r.OUT/'rows.json').read_text())
    wide_sky()
    room=curtain()
    generated={row['id']:row for row in r.rows}
    r.rows[:]=[generated.get(row['id'],row) for row in old if row['id']!='room-detail']
    pos=next(i for i,row in enumerate(r.rows) if row['id']=='room')
    r.rows.insert(pos+1,generated['room-detail'])
    rows={row['id']:row for row in r.rows}
    rows['sky']['labels'][2]='暫定最良・現融合'
    rows['sky']['note']='ユーザー確認で暫定最良。左右は同じ位置・−2 EV。'
    rows['fireworks']['labels'][2]='暫定最良・局所補完'
    rows['fireworks']['note']='ユーザー確認で暫定最良。同じ範囲・−4 EV。向きは保存時のセンサー座標。'
    counts=magenta(rows['magenta'])
    for key in ('petals','petals-detail'):
        rows[key]['note']+=' 太陽で良かった補完を花びらに一律適用した場合の劣化は既存対照で確認。'
    r.gallery()
    (r.OUT/'review-refinement.json').write_text(json.dumps(dict(room=room,magenta=counts),ensure_ascii=False,indent=2)+'\n')
    print(room,counts,flush=True)


if __name__=='__main__':
    main()

