"""Try red-only missing-sample repair, with fixed held-out RAW data."""
from pathlib import Path
import hashlib,json,sys

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter, gaussian_filter, distance_transform_cdt, label, maximum_filter
from PIL import Image,ImageDraw

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root))
from shadewave_green_fullframe_confined import sensor, native, stream, classify_crop
from review_local_holdout_1128 import decoder, recover
from dia_bayer_symmetric import predict
from raw_first_real import encode

path=root/'inputs/IMGP1299/IMGP1299.PEF'


def source():
    intake=json.loads((path.parent/'IMGP1299-intake.json').read_text())
    dn,cfa,geo,black,white=sensor(path)
    peaks,levels,_=stream(dn,cfa,black,white)
    member={}
    # Bayer black levels are determined by the actual CPU decode.
    img,info,_=native(path,0)
    del img
    maximum=float(info['normalization_maximum'])
    wb=np.asarray(info['white_balance'][:3],np.float32)
    bl=np.asarray(info['black_levels'][:3],np.float32)
    for name,key in [('red','red_subject_roi_yx_yx'),('mixed','roi_yx_yx')]:
        y,x,y1,x1=intake[key]
        pad=36
        by,bx=y-pad+geo['top_margin'],x-pad+geo['left_margin']
        sl=np.s_[by:by+y1-y+2*pad,bx:bx+x1-x+2*pad]
        c=cfa[sl].copy()
        values=dn[sl].copy()
        lost=classify_crop(values,c,(by,bx),peaks,levels,128)
        roi=np.zeros_like(lost)
        roi[pad:-pad,pad:-pad]=True
        member[name]={'dn':values.astype(np.float32)-bl[c],
                     'cfa':c,'valid':~lost,'roi':roi}
    transform=np.asarray(intake['display_transform'])
    return member,dict(maximum=maximum,wb=wb,Y=np.array([.2126,.7152,.0722])@transform,
        threshold=float(info['saturation_threshold']), transform=transform,
        exposure=intake['display_exposure'],flip=intake['display_flip'])


def mean_on(mask,field,size):
    weight=uniform_filter(mask.astype(np.float64),size)
    sums=uniform_filter(np.where(mask,field,0.).astype(np.float64),size)
    return np.divide(sums,weight,out=np.zeros_like(sums),where=weight>1e-12),weight*size**2


def local_red(dn,valid,cfa):
    red=valid&(cfa==0)&(dn>0)
    wb_samples=[]
    for colour in (1,2):
        good=valid&(cfa==colour)&(dn>0)
        light,weight=mean_on(good,dn,5)
        usable=(weight>=3)&(light>0)
        anchors=red&usable
        log_ratio=np.zeros_like(light)
        log_ratio[anchors]=np.log(dn[anchors]/light[anchors])
        ratio,count=mean_on(anchors,log_ratio,11)
        support=usable&(count>=6)
        wb_samples.append(np.where(support,light*np.exp(ratio),np.nan))
    green,blue=wb_samples
    return np.where(np.isfinite(green)&np.isfinite(blue),
                    .5*(green+blue),np.where(np.isfinite(green),green,blue))


def symmetric_red(dn,valid,cfa,wb):
    data=dict(mosaic=dn,valid=valid,cfa=cfa,wb=wb)
    all_origins=np.stack([predict(data,(y,x))[0] for y in (0,1) for x in (0,1)])
    coverage=np.isfinite(all_origins).sum(0)
    return np.divide(np.nansum(all_origins,axis=0),coverage,
                     out=np.full(coverage.shape,np.nan),where=coverage>0)


def repair(dn,valid,cfa,wb):
    probable=(~valid)&(cfa==0)
    # Preserve sites where any other channel is also missing nearby.
    isolated=probable&~binary_dilation((~valid)&(cfa!=0),iterations=2)
    out={}
    for name,values in [('local',local_red(dn,valid,cfa)),
                        ('four_origin',symmetric_red(dn,valid,cfa,wb))]:
        raw=dn.copy()
        update=isolated&np.isfinite(values)&(dn>=0)
        raw[update]=np.maximum(raw[update],values[update])
        assert np.array_equal(raw[~isolated].view(np.uint32),dn[~isolated].view(np.uint32))
        assert np.array_equal(raw[cfa!=0].view(np.uint32),dn[cfa!=0].view(np.uint32))
        assert np.isfinite(raw).all()
        out[name]=raw
    return out,isolated


def run(name,item,config,outdir):
    orig,valid,roi,cfa=(item[k] for k in ('dn','valid','roi','cfa'))
    wb,Y=config['wb'],config['Y']
    decode=decoder({**config,'cfa':cfa},path)
    truth=decode(orig)
    area0=roi&~binary_dilation(~valid,iterations=4)
    domain=area0&valid&(cfa==0)&(orig>0)
    report={}
    for level in ('native',.9,.97) if name=='red' else ('native',):
        dn=orig.copy()
        good=valid.copy()
        score_raw=np.zeros_like(roi)
        if level!='native':
            limit=np.floor(np.quantile(orig[domain],level))
            artificial=valid&(cfa==0)&(orig>limit)
            good[artificial]=False
            dn[artificial]=limit
            score_raw=domain&artificial
        rgb0=decode(dn)
        native_rgb=recover(rgb0,config['threshold'])
        image_sets={'unrecovered':rgb0,'native':native_rgb,
                    'native_green_off':recover(rgb0,config['threshold'],green_compensation=False)}
        repaired,isolated=repair(dn,good,cfa,wb)
        # Render with a diagnostic two-pixel taper. Only the incomplete red
        # neighbourhood switches from legacy recovery to RAW-first processing.
        distance=distance_transform_cdt(~isolated,metric='taxicab') if isolated.any() else np.full(roi.shape,8)
        weight=np.clip((3.-distance)/3.,0.,1.).astype(np.float32)
        weight=weight*weight*(3.-2.*weight)
        apply=(weight>0)&~np.signbit(rgb0).any(-1)&~np.signbit(native_rgb).any(-1)
        camera_display=rgb0@config['transform'].T
        local_redness=camera_display[...,0]/np.maximum(np.maximum(camera_display[...,1],camera_display[...,2]),.05)
        # Fix ownership for a coherent red region around the measured seeds,
        # instead of cutting the recipe separately at each CFA site.
        chroma=np.clip((local_redness-1.20)/.60,0.,1.)
        chroma=chroma*chroma*(3.-2.*chroma)
        groups,count=label(maximum_filter(~good,size=5))
        other=np.bincount(groups[(~good)&(cfa!=0)],minlength=count+1)
        all_clipped=np.bincount(groups[~good],minlength=count+1)
        pure_seeds=isolated&(other[groups]==0)
        mostly_red_seeds=isolated&(20*other[groups]<=all_clipped[groups])
        coherent_weights={}
        for key,seeds in [('coherent',isolated),('pure_components',pure_seeds),
                          ('red_dominant_components',mostly_red_seeds)]:
            dist=(distance_transform_cdt(~seeds,metric='taxicab') if seeds.any()
                  else np.full(roi.shape,8))

            spatial=np.clip((8.-dist)/6.,0.,1.)
            mask=(spatial*spatial*(3.-2.*spatial)*chroma).astype(np.float32)
            mask[np.signbit(rgb0).any(-1)|np.signbit(native_rgb).any(-1)]=0.
            coherent_weights[key]=mask
        raw_stats={}
        for alg,raw in repaired.items():
            img=decode(raw)
            controlled=rgb0.copy()
            controlled[apply]=rgb0[apply]+weight[apply,None]*(img[apply]-rgb0[apply])
            assert np.array_equal(controlled[~apply].view(np.uint32),rgb0[~apply].view(np.uint32))
            with_legacy=native_rgb.copy()
            with_legacy[apply]=native_rgb[apply]+weight[apply,None]*(img[apply]-native_rgb[apply])
            assert np.array_equal(with_legacy[~apply].view(np.uint32),native_rgb[~apply].view(np.uint32))
            image_sets[alg+'_raw']=controlled
            image_sets[alg+'_bypass']=with_legacy
            for key,mask in coherent_weights.items():
                selected=mask>0
                bridged=native_rgb.copy()
                bridged[selected]=native_rgb[selected]+mask[selected,None]*(img[selected]-native_rgb[selected])
                assert np.array_equal(bridged[~selected].view(np.uint32),native_rgb[~selected].view(np.uint32))
                image_sets[alg+'_'+key]=bridged
            if level=='native':
                image_sets[alg+'_reenter_native']=recover(img,config['threshold'])
            raw_stats[alg]={'raised_roi':int((roi&(raw>dn)).sum()),
                               'highest_dn':float(raw[roi].max()),
                               'held_error_dn':float(abs(raw[score_raw]-orig[score_raw]).mean()) if score_raw.any() else None}
        score=roi&binary_dilation(~good,iterations=2) if level=='native' else area0&binary_dilation(score_raw,iterations=2)
        arr={}
        l0=truth@Y
        reference_detail=l0-gaussian_filter(l0,1.5)
        style=config['transform']
        own=dn*wb[cfa]/config['maximum']
        for key,f in image_sets.items():
            pp=f@Y
            pp_detail=pp-gaussian_filter(pp,1.5)
            sample=np.take_along_axis(f,cfa[...,None],-1)[...,0]
            q=score&(pp>0)&(l0>0)&(f>=0).all(-1)&(truth>=0).all(-1)
            display=f@style.T
            arr[key]=dict(
                green_blue_valid_residual=[float(abs(sample[score&good&(cfa==k)]-own[score&good&(cfa==k)]).mean()) for k in (1,2)],
                rgb_mae_to_unmodified_decode=float(abs(f[score]-truth[score]).mean()),
                colour_direction_mae=float(abs(f[q]/pp[q,None]-truth[q]/l0[q,None]).mean()),
                detail_y_error=float(abs(pp_detail[score]-reference_detail[score]).mean()),
                yellow_tinted=int((score&(display[...,0]>.10)&(display[...,1]>display[...,0]*.6)&
                    (display[...,1]>display[...,2]*1.20)).sum()))
        report[str(level)]={'metrics':arr,'raw':raw_stats,'coherent_roi':{k:int((roi&(m>0)).sum()) for k,m in coherent_weights.items()},'pure_seeds_roi':int((roi&pure_seeds).sum()),'red_dominant_seeds_roi':int((roi&mostly_red_seeds).sum()),'score_pixels':int(score.sum()),
                           'isolated_roi':int((roi&isolated).sum()),
                           'held_red':int(score_raw.sum()),
                           'clipped_held_error_dn':float(abs(dn[score_raw]-orig[score_raw]).mean()) if score_raw.any() else None}
        if level=='native':
            yy,xx=np.where(roi)
            sl=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
            labels=['unrecovered','native','native_green_off','local_raw','four_origin_raw',
                    'local_reenter_native','four_origin_bypass','four_origin_coherent','four_origin_red_dominant_components']
            canvas=Image.new('RGB',(210*len(labels),235),(25,25,25))
            pen=ImageDraw.Draw(canvas)
            for i,key in enumerate(labels):
                tile=encode(image_sets[key][sl],config,-4).resize((210,210),Image.Resampling.NEAREST)
                canvas.paste(tile,(210*i,25));pen.text((210*i+5,5),key,fill='white')
            canvas.save(outdir/f'IMGP1299-raw-first-{name}.png')
    return report


if __name__=='__main__':
    dest=Path(sys.argv[1])
    cases,config=source()
    result={key:run(key,data,config,dest) for key,data in cases.items()}
    (dest/'IMGP1299-raw-first.json').write_text(json.dumps(dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=result),indent=2,allow_nan=False)+'\n')
