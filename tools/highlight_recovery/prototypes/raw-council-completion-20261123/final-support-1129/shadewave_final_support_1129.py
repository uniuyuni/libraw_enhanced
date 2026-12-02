"""Compare two placements of the same saturation support taper on the full CPU pipeline."""
from pathlib import Path
import hashlib,json,sys,time

import libraw_enhanced as lre
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt, gaussian_filter
from PIL import Image,ImageDraw

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(root/'green-render-1129'))
from shadewave_green_render_regression import stage, stage_gen, render_metrics, dp


def finish(raw,image,mask):
    out=None
    for name,out in stage_gen(raw,image,mask):
        print('stage',name,flush=True)
    return out


def restore_negative_sites(baseline,candidate):
    count=0
    for y in range(0,len(baseline),128):
        t=np.s_[y:y+128]
        protected = (np.signbit(baseline[t])|~np.isfinite(baseline[t])|~np.isfinite(candidate[t])).any(-1)
        count+=int((protected & np.any(candidate[t].view(np.uint32)!=baseline[t].view(np.uint32),axis=-1)).sum())
        candidate[t][protected]=baseline[t][protected]
    return count


def rgb_audit(base,alt,clip,matrix):
    stats={'changed':0,'outside_bit_changes':0,'max_outside_abs':0.,'outside_over_1e_4':0,
           'profile_outside_bit_changes':0,'reference_max':0.,'candidate_max':0.,
           'profile_negative_reference':0,'profile_negative_candidate':0,'profile_negative_changed':0,
           'reference_negative':0,'negative_changed':0,'signed_zero_changed':0,'new_nonfinite':0}
    for y in range(0,len(base),128):
        sl=np.s_[y:y+128]
        lo,hi=max(0,y-8),min(len(base),y+136)
        near=binary_dilation(clip[lo:hi],iterations=8)[y-lo:min(y+128,len(base))-lo]
        a,b=base[sl],alt[sl]
        pixel=(a.view(np.uint32)!=b.view(np.uint32)).any(-1)
        diff=abs(a-b).max(-1)
        stats['changed']+=int(pixel.sum())
        stats['outside_bit_changes']+=int((pixel&~near).sum())
        stats['outside_over_1e_4']+=int(((diff>1e-4)&~near).sum())
        stats['max_outside_abs']=max(stats['max_outside_abs'],float(diff[~near].max(initial=0.)))
        stats['reference_max']=max(stats['reference_max'],float(a.max()))
        stats['candidate_max']=max(stats['candidate_max'],float(b.max()))
        stats['reference_negative']+=int((a<0).sum())
        exact=(a.view(np.uint32)!=b.view(np.uint32))
        stats['negative_changed']+=int(((a<0)&exact).sum())
        stats['signed_zero_changed']+=int(((a==0)&np.signbit(a)&exact).sum())
        stats['new_nonfinite']+=int((np.isfinite(a)&~np.isfinite(b)).sum())
        rgb0=dp.apply_profile_stage(a,matrix)
        rgb1=dp.apply_profile_stage(b,matrix)
        pdiff=rgb0.view(np.uint32)!=rgb1.view(np.uint32)
        stats['profile_outside_bit_changes']+=int((pdiff.any(-1)&~near).sum())
        stats['profile_negative_reference']+=int((rgb0<0).sum())
        stats['profile_negative_candidate']+=int((rgb1<0).sum())
        stats['profile_negative_changed']+=int(((rgb0<0)&pdiff).sum())
    return stats


def boundary_metrics(ref,current,clip,data):
    coeff=np.array([.2126,.7152,.0722])@data['transform']
    l0=ref@coeff
    delta=(current-ref)@coeff
    d=distance_transform_cdt(~clip,metric='taxicab')
    q0=ref/np.maximum(l0[...,None],.03)
    q1=current/np.maximum((l0+delta)[...,None],.03)
    colour=q1-q0
    results={}
    for name,rim in [('inner_2_4',(d>=2)&(d<=4)),('outer_6_8',(d>=6)&(d<=8))]:
        y_steps=[];q_steps=[]
        for axis,first,second in ((0,np.s_[:-1,:],np.s_[1:,:]),(1,np.s_[:,:-1],np.s_[:,1:])):
            mask=(rim[first]|rim[second])&(d[first]!=d[second])
            y_steps.extend(abs(np.diff(delta,axis=axis))[mask])
            q_steps.extend(abs(np.diff(colour,axis=axis)[mask]).mean(-1))
        if y_steps:
            results[name]=dict(pairs=len(y_steps),y_step_p95=float(np.quantile(y_steps,.95)),
                               colour_step_p95=float(np.quantile(q_steps,.95)))
    near=d<=8
    results['detail_change_from_standard']=float(abs((delta-gaussian_filter(delta,1.5))[near]).mean())
    return results


def main(name,output):
    started=time.monotonic()
    path=stage.CASES[name]
    box=stage.rectangle(name)
    source,info,matrix=stage.native(path,0)
    caps,clip,_=stage.setup_masks(path,info)
    threshold=float(info['saturation_threshold'])
    base=source.copy()
    stage.exact_stage(base,threshold,np.ones_like(caps))
    stage.exact_stage(source,threshold,caps)
    del caps
    opts=dp.postprocess_kwargs(dp.get_profile(dp.PV2),lre)
    opts.update(lateral_ca_correction=False,use_gpu_acceleration=False)
    data=stage.display_data(name,matrix)
    roi_clip=clip[box].copy()
    metrics,panels={},{}
    with lre.imread(str(path)) as raw:
        mode3=raw.postprocess(**opts)
        hm=raw.highlight_mask
        assert np.array_equal(mode3[box],base[box])
        del mode3
        standard=finish(raw,base,hm)
        region=binary_dilation(roi_clip,iterations=2)
        panels['standard'],metrics['standard']=render_metrics(standard[box],data,region,-4)
        if name=='sun':
            assert np.array_equal(base,source)
        for mode in ('final_only','early_and_final'):
            if mode=='early_and_final':
                stage.confine(base,source,clip)
            rendered=finish(raw,source,hm)
            before=rendered[box].copy()
            if mode=='early_and_final':
                panels['unconfined_final'],metrics['unconfined_final']=render_metrics(before,data,region,-4)
                metrics['unconfined_final']['whole_frame']=rgb_audit(standard,rendered,clip,matrix)
            stage.confine(standard,rendered,clip)
            protected=restore_negative_sites(standard,rendered)
            pic,row=render_metrics(rendered[box],data,region,-4)
            panels[mode]=pic
            row['boundary']=boundary_metrics(standard[box],rendered[box],roi_clip,data)
            row['whole_frame']=rgb_audit(standard,rendered,clip,matrix)
            row['protected_signed_or_nonfinite_pixels']=protected
            assert row['whole_frame']['outside_bit_changes']==0
            assert row['whole_frame']['profile_outside_bit_changes']==0
            assert row['whole_frame']['negative_changed']==0
            assert row['whole_frame']['signed_zero_changed']==0
            metrics[mode]=row
            del rendered,before
    names=('standard','unconfined_final','final_only','early_and_final')
    canvas=Image.new('RGB',(320*len(names),345),(24,24,24))
    pen=ImageDraw.Draw(canvas)
    for i,key in enumerate(names):
        image=panels[key]
        image.thumbnail((320,320))
        pen.text((320*i+6,6),key,fill='white')
        canvas.paste(image,(320*i+(320-image.width)//2,24))
    canvas.save(output/f'final-support-{name}.png')
    return dict(elapsed_seconds=time.monotonic()-started,metrics=metrics)


def numeric_fixture():
    b=np.full((21,21,3),2.,np.float32)
    a=b.copy();a[...,1]=4.
    mask=np.zeros(b.shape[:2],bool);mask[10,10]=True
    b[10,11,0]=-.01;b[10,12,0]=-0.
    stage.confine(b,a,mask)
    assert restore_negative_sites(b,a)==2
    assert np.array_equal(b[10,11:13].view(np.uint32),a[10,11:13].view(np.uint32))
    assert a[10,10,1]==4.
    assert np.array_equal(a[0].view(np.uint32),b[0].view(np.uint32))
    return True


if __name__=='__main__':
    out=Path(sys.argv[1])
    fixture=numeric_fixture()
    for name in sys.argv[2:]:
        result=main(name,out)
        (out/f'final-support-{name}.json').write_text(json.dumps(dict(
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            numeric_fixture=fixture,**result),indent=2,allow_nan=False)+'\n')
