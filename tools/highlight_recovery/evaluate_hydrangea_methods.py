"""Independent colour-treatment experiments with the accepted intensity fixed."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_highlight_gradients import prepare, lightroom_export, aligned_crop, save_view, Y_WEIGHTS
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_highlight_recovery import camera_to_srgb


def guided_colour(rgb, radius, *, guide_scale=None):
    """Smooth log-chromaticity using the accepted intensity as the edge guide."""
    intensity = np.maximum(rgb.sum(-1), 1e-6)
    if guide_scale is None:
        guide_scale=float(np.quantile(intensity,.95))
    guide = np.sqrt(intensity / max(guide_scale, 1e-6))
    colour = np.log(np.maximum(rgb, 1e-6))
    colour -= colour.mean(-1, keepdims=True)
    box = lambda a: cv2.boxFilter(a, -1, (2*radius+1, 2*radius+1), borderType=cv2.BORDER_REFLECT)
    mean = box(guide)
    variance = np.maximum(box(guide*guide)-mean*mean, 0)
    mean_colour = box(colour)
    covariance = box(colour*guide[...,None])-mean[...,None]*mean_colour
    slope = covariance/(variance[...,None]+.002)
    intercept = mean_colour-slope*mean[...,None]
    filtered = box(slope)*guide[...,None]+box(intercept)
    return np.exp(np.clip(filtered, -20, 20))


def local_affine_colour(before, clipped, cfa, weight):
    """Fit each missing colour from two surviving colours in safe neighbours."""
    safe = cv2.erode((~clipped).astype(np.uint8), np.ones((7,7),np.uint8)).astype(np.float32)
    safe *= (before.min(-1) > .002)
    blur = lambda a: cv2.GaussianBlur(a, (0,0), 16., borderType=cv2.BORDER_REFLECT)
    mass = blur(safe)
    average = lambda a: blur(a*safe)/np.maximum(mass,1e-8)
    densities = []
    for c in range(3):
        sites = (cfa==c).astype(np.float32)
        densities.append(blur(sites*clipped)/np.maximum(blur(sites),1e-8))
    proposal = before.copy()
    confidence = np.zeros_like(before)
    for c in range(3):
        a,b = [k for k in range(3) if k!=c]
        x,y,z = before[...,a],before[...,b],before[...,c]
        mx,my,mz = average(x),average(y),average(z)
        xx = np.maximum(average(x*x)-mx*mx,0)
        yy = np.maximum(average(y*y)-my*my,0)
        xy = average(x*y)-mx*my
        xz,yz = average(x*z)-mx*mz, average(y*z)-my*mz
        ridge = 1e-4*(xx+yy)+1e-6
        determinant = np.maximum((xx+ridge)*(yy+ridge)-xy*xy,1e-12)
        ax = ((yy+ridge)*xz-xy*yz)/determinant
        ay = ((xx+ridge)*yz-xy*xz)/determinant
        estimate = ax*(x-mx)+ay*(y-my)+mz
        strength = densities[c]*(1-densities[a])*(1-densities[b])*weight
        strength *= np.clip(mass/.1,0,1)
        proposal[...,c] = np.maximum(estimate,1e-6)
        confidence[...,c] = strength
    return proposal,confidence


def candidates(before, accepted, weight, clipped, cfa):
    yield 'accepted','採用方向の80%試作',accepted
    for amount in (.75,.5):
        yield f'strength{amount}',f'色補正 {amount:.0%}',before+amount*(accepted-before)
    densities=[]
    for c in range(3):
        sites=(cfa==c).astype(np.float32)
        den=cv2.GaussianBlur(sites,(0,0),3.)
        num=cv2.GaussianBlur(sites*clipped,(0,0),3.)
        densities.append(num/np.maximum(den,1e-8))
    r,g,b=densities
    single=r*(1-g)*(1-b)+g*(1-r)*(1-b)+b*(1-r)*(1-g)
    for reduction in (.25,.5):
        strength=1-reduction*single
        yield f'single{reduction}',f'一色飽和で色補正を{reduction:.0%}緩和',masked_recovery(before,accepted,strength)
    for radius in (8,24):
        smoothed = guided_colour(accepted,radius)
        original_colour = accepted/np.maximum(accepted.sum(-1,keepdims=True),1e-8)
        smoothed /= np.maximum(smoothed.sum(-1,keepdims=True),1e-8)
        yield f'guided{radius}',f'輪郭に沿う色の平滑化 {radius}px',masked_recovery(original_colour,smoothed,weight)
    fit,confidence = local_affine_colour(before,clipped,cfa,weight)
    yield 'affine','未飽和近傍の色関係から推定',before+confidence*(fit-before)


def match_intensity(camera_rgb, transform, target, reference):
    rgb = camera_rgb@transform.T
    luminance = rgb@Y_WEIGHTS
    usable = (target>1e-6)&(luminance>1e-6)
    result = reference.copy()
    result[usable] = rgb[usable]*(target[usable]/luminance[usable])[...,None]
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite output')
    np.testing.assert_allclose(result@Y_WEIGHTS,target,atol=2e-6,rtol=2e-6)
    return result


def run(output):
    root=Path('/Users/uniuyuni/Documents/Codex/2026-11-11/raw/outputs')
    name,data,meta,cfa,clipped,raw,_,before,current=prepare()
    transform=camera_to_srgb(data['mat'])
    weight=headroom_weight(raw,cfa,clipped,(meta['white']-data['black_levels'])/data['maximum'])
    del raw
    ref,matrix,gamma,_=lightroom_export(Path.home()/'ResearchData/libraw_enhanced/highlight-recovery/desktop-exports'/f'{name}.png')
    registration=json.loads((root/'highlight-gradient-analysis/registration.json').read_text())
    affine=np.array(next(r for r in registration if r['name']==name)['alignment']['matrix'])
    locations=json.loads((root/'hydrangea-multisite/measurements.json').read_text())
    reports=[]
    for i,location in enumerate(locations):
        y,x,size=location['raw_box'];halo=80
        y0,x0=max(0,y-halo),max(0,x-halo)
        y1,x1=min(before.shape[0],y+size+halo),min(before.shape[1],x+size+halo)
        outer=np.s_[y0:y1,x0:x1];inside=np.s_[y-y0:y-y0+size,x-x0:x-x0+size]
        src,base,w=before[outer],current[outer],weight[outer]
        accepted=masked_recovery(src,base,w)
        reference=accepted@transform.T;target=reference@Y_WEIGHTS
        lr=aligned_crop(ref,matrix,gamma,affine,(y,x,size,size))
        target_crop=target[inside]
        all_images={'lr':lr};labels={'lr':'Lightroom'};metrics={}
        for key,label,camera in candidates(src,accepted,w,clipped[outer],cfa[outer]):
            rgb=match_intensity(camera,transform,target,reference)[inside]
            all_images[key]=rgb;labels[key]=label
            rotated=np.rot90(rgb)
            colour=np.log2(np.maximum(rotated[...,1],1e-6)/np.sqrt(np.maximum(rotated[...,0]*rotated[...,2],1e-12)))
            if i==0:
                profile=np.median(colour[248:268,170:264],axis=0)
                jump=float(abs(profile[12:]-profile[:-12]).max())
            else:jump=None
            lr_colour=np.log2(np.maximum(lr[...,1],1e-6)/np.sqrt(np.maximum(lr[...,0]*lr[...,2],1e-12)))
            this_colour=np.rot90(colour,k=-1)
            metrics[key]={'max_12px_colour_change_ev':jump,
                          'median_colour_difference_vs_lr':float(np.median(abs(this_colour-lr_colour))),
                          'maximum_luma_error':float(abs(rgb@Y_WEIGHTS-target_crop).max())}
        neutral=np.maximum(target_crop,0)[...,None]
        valid=target_crop>1e-6
        matched={}
        for key,rgb in all_images.items():
            luminance=rgb@Y_WEIGHTS
            matched[key]=np.where(valid[...,None],rgb*(neutral/np.maximum(luminance[...,None],1e-8)),neutral)
        lowest=np.minimum.reduce([rgb.min(-1) for rgb in matched.values()])
        factor=np.where(lowest>=0,1,neutral[...,0]/np.maximum(neutral[...,0]-lowest,1e-8))
        views={key:neutral+(rgb-neutral)*factor[...,None] for key,rgb in matched.items()}
        gain=.95/max(float(rgb.max()) for rgb in views.values())
        for key,rgb in views.items():
            save_view(output/f'{i+1}-{key}.png',rgb*gain,meta['flip'])
        reports.append({'region':i+1,'label':location['label'],'methods':metrics})
        print(reports[-1],flush=True)
    font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',17)
    # Two galleries keep labels and native-pixel links readable.
    for group,keys in [('strength',('lr','accepted','strength0.75','strength0.5')),
                       ('structure',('lr','accepted','guided8','guided24','affine')),
                       ('single',('lr','accepted','single0.25','single0.5'))]:
        canvas=Image.new('RGB',(len(keys)*276,6*302),(24,24,24));draw=ImageDraw.Draw(canvas)
        for i,region in enumerate(reports):
            for j,key in enumerate(keys):
                x,y=j*276+5,i*302+5
                draw.text((x,y),f'{i+1} {labels[key]}',font=font,fill='white')
                with Image.open(output/f'{i+1}-{key}.png') as image:
                    canvas.paste(image.resize((265,265),Image.Resampling.LANCZOS),(x,y+27))
        canvas.save(output/f'{group}.png')
    (output/'measurements.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    body=['<!doctype html><meta charset="utf-8"><title>紫陽花の方式比較</title>',
          '<style>body{background:#181818;color:#eee;font:16px system-ui;max-width:1300px;margin:auto;padding:16px}.row{display:flex;gap:12px}figure{width:33%;margin:0}img{width:100%}header{position:sticky;top:0;background:#181818;padding:12px}</style>',
          '<header>新案を選択 <select id="method" onchange="change()">']
    for key,label in labels.items():
        if key not in ('lr','accepted'):
            selected=' selected' if key=='guided24' else ''
            body.append(f'<option value="{key}"{selected}>{label}</option>')
    body.append('</select></header><p>各地点で明るさをそろえ、左右共通の色域調整を適用。クリックで元画素を表示。</p>')
    for i,region in enumerate(reports):
        body.append(f'<h3>{i+1} {region["label"]}</h3><div class="row">')
        for key,label in [('lr','Lightroom'),('accepted','前の80%試作'),('guided24','選択した新案')]:
            extra=f' data-region="{i+1}"' if key=='guided24' else ''
            body.append(f'<figure><figcaption>{label}</figcaption><a href="{i+1}-{key}.png"><img loading="lazy" src="{i+1}-{key}.png"{extra}></a></figure>')
        body.append('</div>')
    body.append('<script>function change(){for(const i of document.querySelectorAll("img[data-region]")){i.src=i.dataset.region+"-"+document.getElementById("method").value+".png";i.parentElement.href=i.src;}}</script>')
    (output/'index.html').write_text('\n'.join(body))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    run(args.output)
