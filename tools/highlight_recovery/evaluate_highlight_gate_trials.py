"""Five hydrangea regions, three independent gate alternatives, native pixels."""
import json,gc
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import headroom_weight,masked_recovery
from evaluate_highlight_recovery import camera_to_srgb,display
from export_highlight_recovery_gallery import orient,linear_display
from highlight_chroma_field import continuous_colour
from highlight_gate_trials import upper_band,lower_band,retain_green,VERSION

ROOT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs')
OUT=ROOT/'highlight-gate-three'
REGIONS=[('問題の葉',4250,0,250,300),('上の花房・斑',2951,6341,520,520),
         ('花びら',3168,6528,300,300),('葉の反射',4300,1850,600,600),('中央のピンク',2042,4423,520,520)]
LABELS={'reference':'基準A','upper':'①上側連続化','lower':'②下側補間','green':'③Gを下げない'}


def inputs():
    OUT.mkdir(parents=True,exist_ok=True)
    if all((OUT/f'input{i}.npz').exists() for i in range(len(REGIONS))):return
    print('Preparing unchanged full-image native recovery',flush=True)
    _,data,meta,cfa,clip,raw,wb,p,c=prepare()
    weight=headroom_weight(raw,cfa,clip,(meta['white']-data['black_levels'])/data['maximum'])
    transform=camera_to_srgb(data['mat'])
    for i,(_,y,x,h,w) in enumerate(REGIONS):
        top,left=max(0,y-128),max(0,x-128);bottom,right=min(len(raw),y+h+128),min(raw.shape[1],x+w+128)
        sl=np.s_[top:bottom,left:right]
        np.savez_compressed(OUT/f'input{i}.npz',before=p[sl],current=c[sl],weight=weight[sl],transform=transform,
            threshold=data['thr'],flip=meta['flip'],box=[y-top,x-left,h,w],origin=[top,left])


def run():
    inputs();records=[];reports=[]
    exposure=json.loads((ROOT/'highlight-guided24-selected/_DSF4124/result.json').read_text())['exposure']
    font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',17)
    for i,(label,y,x,h,w) in enumerate(REGIONS):
        print(label,'solving',flush=True);directory=OUT/str(i);directory.mkdir(exist_ok=True)
        with np.load(OUT/f'input{i}.npz') as inp:
            p,c,weight=inp['before'],inp['current'],inp['weight'];T=inp['transform'];threshold=float(inp['threshold'])
            yy,xx,hh,ww=inp['box'];inside=np.s_[yy:yy+hh,xx:xx+ww]
            old=masked_recovery(p,c,weight)
            upper,upinfo=upper_band(p,old,weight,threshold)
            lower,lowinfo=lower_band(p,old,weight,threshold)
            green,ginfo=retain_green(p,c,old,weight)
            m=np.minimum(p[...,0],p[...,2]);zero=weight==0
            np.testing.assert_array_equal(upper[(m<threshold)|zero],old[(m<threshold)|zero])
            np.testing.assert_array_equal(upper[m>=threshold*2**.2],old[m>=threshold*2**.2])
            np.testing.assert_array_equal(lower[(m>=threshold)|zero],old[(m>=threshold)|zero])
            cameras={};metrics={}
            for key,source in [('reference',old),('upper',upper),('lower',lower),('green',green)]:
                result,info=continuous_colour(source,weight,None,None,T,prior_weakening=0,
                    observation_strength=0,fixed_mask=weight==1)
                np.testing.assert_array_equal(result[weight==1],source[weight==1])
                np.testing.assert_array_equal(result[zero],old[zero])
                if info['max_y_error']>2e-6:raise ValueError('New-input Y was not preserved')
                cameras[key]=result[inside];metrics[key]=info
            if i==0:
                a=(4372-y,41-x);b=(4373-y,41-x)
                for key,rgb in cameras.items():
                    z=np.log2(np.maximum(rgb,1e-6));z-=z.mean(-1,keepdims=True)
                    metrics[key]['representative_step_ev']=float(np.linalg.norm(z[a]-z[b]))
                    metrics[key]['representative_g']=[float(rgb[a][1]),float(rgb[b][1])]
            rgb={k:a@T.T for k,a in cameras.items()}
            neutrals={k:np.maximum(a@np.array([.2126,.7152,.0722]),0)[...,None] for k,a in rgb.items()}
            factors=[np.minimum(1,neutrals[k][...,0]/np.maximum(neutrals[k][...,0]-a.min(-1),1e-8)) for k,a in rgb.items()]
            factor=np.minimum.reduce(factors)
            mapped={k:neutrals[k]+(a-neutrals[k])*factor[...,None] for k,a in rgb.items()}
            gain=.95/max(float(a.max()) for a in mapped.values())
            for key,a in cameras.items():
                for view,g in [('ev0',1),('evm2',.25),('evm4',.0625)]:
                    encoded=display(a,T,exposure) if view=='ev0' else linear_display(a,T,exposure*g)
                    Image.fromarray(orient(encoded,int(inp['flip']))).save(directory/f'{key}-{view}.png')
                linear=np.clip(mapped[key]*gain,0,1)
                encoded=np.round(np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)*255).astype(np.uint8)
                image=Image.fromarray(orient(encoded,int(inp['flip'])));image.save(directory/f'{key}-common.png')
                for view in ('common','ev0','evm2','evm4'):
                    with Image.open(directory/f'{key}-{view}.png') as preview:
                        preview.thumbnail((1000,1000));preview.save(directory/f'{key}-{view}-preview.jpg',quality=94)
            np.savez_compressed(directory/'linear.npz',**cameras,transform=T)
            image_width,image_height=(hh,ww) if int(inp['flip']) in (5,6) else (ww,hh)
            preset=dict(label=label,x=123 if i==0 else image_width/2,y=236 if i==0 else image_height/2)
            records.append(dict(name=label,directory=str(i),width=int(image_width),height=int(image_height),presets=[preset]))
            report=dict(label=label,metrics=metrics,direct={'upper':upinfo,'lower':lowinfo,'green':ginfo})
            reports.append(report);print(report,flush=True)
    # Adapt the already-tested synchronized pan/400% viewer to three choices.
    template=Path(__file__).with_name('highlight_a_viewer.html').read_text()
    template=template.replace('A案・11枚の全画面比較','ハイライト・3案の局所比較')
    template=template.replace('<label>表示 <select','<label>試作 <select id="method"><option value="upper">①上側連続化</option><option value="lower">②下側補間</option><option value="green">③Gを下げない</option></select></label><label>表示 <select')
    template=template.replace('左は前回評価された中心保持24px、右はA案です。','左は基準A、右は選択した新案です。まず問題の葉と、良かった花・葉を局所比較します。')
    template=template.replace('基準：中心保持24px','基準A：中心保持24px').replace('A案：中心保持・拘束の弱化なし','選択した新案')
    template=template.replace("function file(stage,suffix=''){return encodeURI(current.directory+'/'+stage+'-'+exposure.value+suffix);}","function file(stage,suffix=''){return encodeURI(current.directory+'/'+(stage==='a'?el('method').value:stage)+'-'+exposure.value+suffix);}")
    template=template.replace("exposure.addEventListener('change',load);","exposure.addEventListener('change',load);el('method').addEventListener('change',load);")
    start=template.index(' const t=current.filter_seconds;');end=template.index('\n load();',start)
    template=template[:start]+" el('timing').textContent='全画面ではなく、余白を含めて推定した局所比較です。新しい入力の明るさを保持します。';"+template[end:]
    template=template.replace('中心と補正範囲外は保持しています。','補正範囲外を保持し、中心には各案の新しい補正結果を固定しています。')
    template=template.replace('処理時間と比較の条件','比較条件と範囲')
    start=template.index('<p>時間は全画面');end=template.index('</p>',start)+4
    template=template[:start]+template[end:]
    (OUT/'index.html').write_text(template.replace('__CATALOG__',json.dumps(records,ensure_ascii=False)))
    (OUT/'results.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    sheet=Image.new('RGB',(4*310,3*345),(24,24,24));draw=ImageDraw.Draw(sheet)
    for row,i in enumerate((0,1,3)):
        for col,(key,title) in enumerate(LABELS.items()):
            draw.text((col*310+5,row*345+5),title,font=font,fill='white')
            with Image.open(OUT/str(i)/f'{key}-common.png') as im:
                im.thumbnail((300,300));sheet.paste(im,(col*310+5,row*345+33))
    sheet.save(OUT/'comparison.png')


if __name__=='__main__':cv2.setNumThreads(2);run()
