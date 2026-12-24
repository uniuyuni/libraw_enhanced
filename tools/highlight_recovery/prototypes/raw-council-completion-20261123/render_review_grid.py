"""Render the archived highlight evaluation cases without generating reference pixels."""
from pathlib import Path
import html
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter, binary_dilation

from appearance_core_majority import C, O, R, RAW, read, native, render
from raw_first_real import encode, orient, demosaicer
from evaluate_highlight_recovery import camera_to_srgb
from appearance_core_majority import propagate, derive_preserve_mask, headroom_weight, masked_recovery, retain_green
from dia_real_lowwhite import scores
from dia_bayer_blocks import reconstruct
P=O.parent/'raw-ratio-propagation-20261117'
H=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs/hydrangea-clipped-color')
D=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/highlight-green-fullframe')
TEST=R/'tests/results'
OUT=Path(sys.argv[1]); OUT.mkdir(parents=True,exist_ok=True)
FONT=next(p for p in Path('/System/Library/Fonts').glob('*W3.ttc') if '角' in p.name)
font=ImageFont.truetype(str(FONT),18)
title_font=ImageFont.truetype(str(FONT),27)
large=ImageFont.truetype(str(FONT),22)
rows=[]
width=320


def cropbox(mask):
    y,x=np.nonzero(mask)
    return (int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))


def images(d, arrays, ev=-4, box=None):
    if box is None and 'roi' in d:
        box=cropbox(orient(d['roi'],int(d['flip'])))
    return [encode(x,d,ev).crop(box) if box else encode(x,d,ev) for x in arrays]


def add(key,title,pictures,labels,note):
    assert len(pictures)==len(labels)==3
    paths=[]
    for i,p in enumerate(pictures):
        if p is None:
            paths.append(None)
            continue
        p=p.convert('RGB')
        path=OUT/f'{key}-{i}.png'
        p.save(path)
        paths.append(path.name)
    rows.append(dict(id=key,title=title,paths=paths,labels=labels,note=note))


def archived(name):
    return read(C/name/'inputs.npz'),read(C/name/'result.npz')['ratio']


def real():
    d,current=archived('sun')
    t=read(TEST/'local-highlight-fill-v2/linear.npz')
    assert np.array_equal(d['before'],read(TEST/'original-sun-comparison/linear.npz')['before'])
    candidate,_=render(d,current)
    m=t['affected']
    error=float(np.mean(abs(candidate[m]-t['colour-y'][m])))
    assert abs(error-.00831167523552)<1e-10
    add('sun','太陽 _DSF3426',images(d,[d['before'],t['colour-y'],candidate],-6),
        ['復元前のRAW現像','承認済み③（中心保持）','③型補完＋G下限'],
        '同じ位置・−6 EV。③への線形RGB MAE 0.00831。他の写真では色を壊すため、この方式は未採用。')
    d,current=archived('flower_petals')
    colour=read(C.parent/'flower_petals-native-prior.npz')['native_prior']
    detail=read(C.parent/'flower_petals-texture-display-support.npz')['texture_support']
    for key,arr,label in [('petals','色','色の候補・外周の色支点'),('petals-detail','模様','模様の候補・構造重みの延長')]:
        current_candidate=colour if arr=='色' else detail
        a,b=images(d,[d['before'],current_candidate],-4)
        add(key,'紫陽花の花びら _DSF4124／'+arr,[a,Image.open(H/'0-1.png'),b],
            ['復元前のRAW現像','前の試作（別位置）',label],
            '中央は合意した別位置の見本。左右は同じ位置・−4 EV。ピンクの最終の濃さは未確定。' if arr=='色'
            else '中央は別位置の見本。左右は同じ位置・−4 EV。色の候補と模様の候補を併用した最善画像は未確定。')
    d,current=archived('flower_leaf')
    old=Image.open(H/'1-0.png')
    offset=json.loads((C/'results.json').read_text())['cases']['flower_leaf']['crop_yx_yx'][:2]
    with np.load(TEST/'highlight_recovery_v3/cache/flower_leaf.npz') as z:
        main_y,main_x=z['origin']+offset
    fy,fx=np.nonzero(d['roi']); y,x=fy.min()+main_y-4300,fx.min()+main_x-1850
    m=np.zeros((600,600),bool)
    m[y:y+140,x:x+140]=True
    assert m.sum()==140**2 and d['flip']==5
    target=old.crop(cropbox(orient(m,5)))
    a,b=images(d,[d['before'],current],-4)
    add('leaf','紫陽花の葉の反射 _DSF4124',[a,target,b],
        ['復元前のRAW現像','Lightroom（下段左）','構造の候補・現融合'],
        '同じ葉の反射の重なる範囲。左右は−4 EV。中央は元のLightroom表示で、色・明るさを同条件で測るための画像ではない。')
    for key,title,note in [('sky','屋根と空 IMGP1858','屋根の輪郭と細線を残し、色にじみを増やさない。'),('room','Roomのカーテン','織り目・折り目を最大限保持。紫の広がりは不合格。復元とフリンジは別段で判断する。')]:
        d,current=archived(key)
        before,trial=images(d,[d['before'],current],-2)
        add(key,title,[before,None,trial],['復元前のRAW現像','目標画像なし','構造の候補・現融合'],
            note+' 左右は同じ位置・−2 EV。総合の最良画像は未確定。')
    with np.load(TEST/'highlight_recovery_v3/cache/sky.npz') as z:
        y,x=map(int,z['origin'])
        before=z['rgb'][:800,:1200]
    green=np.load(D/'IMGP1858/green-linear.npy',mmap_mode='r')[y:y+800,x:x+1200]
    d=json.loads((D/'IMGP1858/source.json').read_text()); d['transform']=np.asarray(d['transform'])
    a,b=images(d,[before,green],-2)
    add('sky-wide','広い空 IMGP1858',[a,None,b],['復元前のRAW現像','目標画像なし','保存済みG保持の比較候補'],
        '屋根の拡大とは別の広域。左右は同じ位置・−2 EV。色と明暗の滑らかな階調を評価する。')
    legacy=TEST/'local-fill-gallery-v1'
    metadata=json.loads((legacy/'results.json').read_text())['cases']
    for k,title in [('magenta','実写の強いマゼンタ _DSF4164'),('fireworks','花火・点光源 _DSF5719')]:
        d=read(TEST/'highlight_recovery_v3/cache'/f'{k}.npz')
        z=read(legacy/k/'result.npz')
        assert d['rgb'].shape==z['filled'].shape
        affected=z['affected']
        y,x=np.unravel_index(uniform_filter(affected.astype('float32'),160).argmax(),affected.shape)
        y=int(np.clip(y-100,0,affected.shape[0]-200)); x=int(np.clip(x-100,0,affected.shape[1]-200))
        sl=np.s_[y:y+200,x:x+200]
        params=dict(transform=camera_to_srgb(d['matrix']),flip=int(metadata[k]['flip']),exposure=float(metadata[k]['exposure']))
        a,b=images(params,[d['rgb'][sl],z['filled'][sl]],-4)
        add(k,title,[a,None,b],['復元前のRAW現像','目標画像なし','旧局所補完（参考のみ）'],
            '向き未確認の保存キャッシュを使用。同じ範囲・−4 EV。見本および最良候補は未確定。')


def synth():
    cases=[('true_magenta','合成・真のマゼンタ',read(O.parent/'raw-council-20261123/true_magenta.npz')['hull_direct'],'色の候補・凸包内色比'),
           ('warm_to_neutral','合成・暖色から無彩色',read(P/'arrays.npz')['warm_to_neutral_ratio'],'色の候補・初期RAW色比'),
           ('colour_boundary','合成・異色の境界',read(P/'arrays.npz')['colour_boundary_ratio'],'色の候補・初期RAW色比'),
           ('no_op','補正不要の対照',read(P/'arrays.npz')['no_op_ratio'],'処理後（全要素一致）')]
    d=dict(transform=np.eye(3),flip=0,exposure=1.4)
    for k,title,r,label in cases:
        truth=read(TEST/'no-rb-synthetic'/f'{k}.npz')
        add(k,title,images(d,[truth['before'],truth['truth'],r],-1),['クリップ後の現像','クリップ前の合成正解',label],
            'カメラRGBを共通の露出・擬似RGB表示で表示。' if k!='no_op' else '入力保持の判定用。負値とHDRの保持は線形配列の検査で評価。')
    for sensor in ('bayer','xtrans'):
        p=O/'holdout-padded'
        name=f'magenta_warm_line_{sensor}_p0'
        d0=read(p/(name+'-inputs.npz'))
        orig=read(p/(name+'-current.npz'))['current']
        z=read(p/(name+'-truth.npz'))
        edit=(d0['weight']>0)&~d0['core']; miss=edit&~d0['valid']
        m=d0['mosaic'].copy(); c=d0['cfa']
        own=np.take_along_axis(orig,c[...,None],axis=-1)[...,0]
        m[miss]=np.maximum(m[miss],own[miss]/d0['wb'][c[miss]])
        raw=RAW['IMGP1858' if sensor=='bayer' else '_DSF4124']
        decoded=native.demosaic(m,raw,np.ones(4,np.float32),1.)
        out=orig.copy()
        use=edit&(decoded>=0).all(-1)&np.isfinite(decoded).all(-1)
        out[use]=decoded[use]
        out[...,1][edit]=np.maximum(out[...,1][edit],d0['before'][...,1][edit])
        add('line-'+sensor,'合成・異色境界と斜め細線 '+sensor,images({**d,'roi':d0['roi']},[d0['before'],z['truth'],out],-1),
            ['クリップ後の現像','クリップ前の合成正解','色の候補・CFA前段復元'],
            '位相0の固定入力。前段直接方式を同じCPUで再描画。細線Yだけの最良と色誤差の最良は一致しない。')


def dia():
    stored=json.loads((O/'dia-real-lowwhite.json').read_text())['cases']
    for name in ('sky','flower_leaf'):
        d,_=archived(name)
        if name=='flower_leaf':
            z=read(TEST/'highlight_recovery_v3/cache/flower_leaf.npz')
            c=z['cfa']
            d={**d,'cfa':c,'mosaic':(z['mosaic'].astype(np.float32)-z['black_levels'][c])/float(z['maximum'])}
        entry=stored[name]; y,x,h,w=entry['roi'];sl=np.s_[y:y+h,x:x+w]
        m,c=d['mosaic'][sl],d['cfa'][sl]
        t=np.float32(entry['threshold']); exp=np.float32(1./t)
        raw=np.minimum(m,t).astype(np.float32)*exp
        invalid=m>=t
        run,_,_=demosaicer({**d,'cfa':c},name)
        before=run(raw)
        target=run(m*exp)/exp
        if name=='sky':
            candidate,_=reconstruct(dict(mosaic=raw,cfa=c,valid=~invalid,wb=d['wb']),0)
            label='Bayer 2×2・原点0'
        else:
            w=headroom_weight(raw,c,invalid,np.ones(3),start=.9)
            core=derive_preserve_mask(~invalid,c)
            tone=native.recover(before,.5,white_average=True)
            base,_=retain_green(before,tone,masked_recovery(before,tone,w),w)
            rgb,_,_=propagate(raw,c,~invalid,d['wb'],before,base,w,core,y_coeff=d['y_coeff'])
            own=np.take_along_axis(rgb,c[...,None],axis=-1)[...,0]/d['wb'][c]
            candidate=raw.copy();use=invalid&~core&(w>0)
            candidate[use]=np.maximum(raw[use],own[use]);label='CFA前段復元・人工白T'
        restored=run(candidate)/exp
        if name!='sky':
            near=binary_dilation(invalid,iterations=2)
            restored[~near]=(before/exp)[~near]
        yy,xx=np.indices(m.shape)
        area=binary_dilation(m>t,iterations=2)&(yy>=12)&(xx>=12)&(yy<84)&(xx<84)
        checked=scores(restored,target,area,d['transform'])
        ref=entry['cases']['exact']
        expected=(ref['Bayer_blocks']['0']['scores'] if name=='sky' else ref['scores']['raw_first'])
        assert abs(checked['rgb_MAE']-expected['rgb_MAE'])<1e-9
        d={k:d[k] for k in ('transform','exposure','flip')}
        add('dia-'+name,'実写の人工飽和対照 '+('Bayerの屋根' if name=='sky' else 'X-Transの葉'),
            images(d,[before/exp,target,restored],-2),['人工的に飽和・復元前','人工飽和前の同じRAW',label],
            '遷移帯のΔE00 p95はクリップのみ→候補で '+f"{ref['scores']['clipped']['deltaE00_p95']:.3f}→{checked['deltaE00_p95']:.3f}。")


def fringe():
    p=O.parent/'highlight-loca-forward-20261117'
    d=dict(transform=np.eye(3),flip=0,exposure=1.)
    for name,title,last in [('neutral_chromatic','フリンジ対照・無彩色に色別ぼけ','legacy_final'),
                            ('magenta_common','誤補正対照・真のマゼンタ','both_final')]:
        frames=read(p/(name+'.npz'))
        keys=('before','ideal',last)
        add('fringe-'+name,title,
            images(d,[frames[k][72:120,72:120] for k in keys],-2),
            ['補正前（光学モデル）','色別ぼけのない描写参照',
             '現行の光学的補正を含む出力' if name=='neutral_chromatic' else '下限などを変えた候補'],
            'フリンジ用の別試験。無彩色例の固定評価帯では飽和CFAは0。' if name=='neutral_chromatic'
            else '実色を残せるかの別試験。表示の参照へは復元前の方が近く、右の候補は見送り。')


def fit(old):
    result=old.copy()
    scale=min(width/result.width,285/result.height)
    return result.resize((round(result.width*scale),round(result.height*scale)),Image.Resampling.NEAREST)


def strip(entries,path):
    pane=340; height=350
    canvas=Image.new('RGB',(3*pane,height*len(entries)),(23,25,29))
    draw=ImageDraw.Draw(canvas)
    for j,row in enumerate(entries):
        top=j*height
        draw.text((10,top+7),row['title'],font=title_font,fill='white')
        for i,(file,label) in enumerate(zip(row['paths'],row['labels'])):
            x=i*pane
            draw.text((x+10,top+43),label,font=font,fill=(230,232,239))
            if file:
                img=fit(Image.open(OUT/file))
                canvas.paste(img,(x+(pane-img.width)//2,top+66))
            else:
                draw.rounded_rectangle((x+10,top+66,x+330,top+332),radius=9,fill=(40,43,49))
                draw.text((x+98,top+186),'画像は未確定',font=large,fill=(190,198,210))
    canvas.save(path)


def gallery():
    markup=[]
    for row in rows:
        cells=[]
        for image,label in zip(row['paths'],row['labels']):
            e=html.escape(label)
            visual=(f'<a href="{image}"><img alt="{e}" src="{image}"></a>' if image else
                    '<div class="missing">画像は未確定</div>')
            cells.append(f'<figure>{visual}<figcaption>{e}</figcaption></figure>')
        extras=' · '.join(f'<a href="{html.escape(str(path))}">{html.escape(label)}</a>'
                         for label,path in row.get('extras',[]))
        if extras:
            extras='<p>'+extras+'</p>'
        markup.append(f"<section id='{row['id']}'><h2>{html.escape(row['title'])}</h2><div class='grid'>{''.join(cells)}</div><p>{html.escape(row['note'])}</p>{extras}</section>")
    css='''body{margin:auto;padding:1rem;max-width:1040px;background:#17191d;color:#f1f2f5;font:16px system-ui}section{border-bottom:1px solid #464b54;padding-bottom:12px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img,.missing{width:100%;height:275px;object-fit:contain;background:#101114;image-rendering:pixelated}.missing{display:grid;place-content:center;color:#aeb8c6}figcaption,p{color:#d9dce4}a{color:#9bc8ff}'''
    intro='左は飽和したRAWの復元前（補正不要の対照を除く）。中央は合意した目標または既知の正解。右は該当指標で有力な未採用候補。目標画像や最良候補が未確定のケースには、その旨を記載。画像を開くと元サイズで表示。'
    nav=' · '.join(f"<a href='#{r['id']}'>{html.escape(r['title'])}</a>" for r in rows)
    (OUT/'index.html').write_text('<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAWハイライト復元 比較</title><style>'+css+'</style><h1>RAWハイライト復元の比較</h1><p>'+intro+'</p><nav>'+nav+'</nav>'+''.join(markup)+'</html>')
    (OUT/'rows.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    strip(rows[:4],OUT/'sun-and-hydrangea.png')
    other={'sky','room','room-detail','sky-wide','magenta','fireworks','photolab-roof','photolab-sky','photolab-magenta'}
    strip([r for r in rows if r['id'] in other],OUT/'other-photographs.png')
    strip([r for r in rows[4:] if r['id'] not in other],OUT/'known-reference.png')


if __name__ == '__main__':
    real()
    synth()
    dia()
    fringe()
    gallery()
    print(len(rows),'rows')

