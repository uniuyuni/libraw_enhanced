"""Replay remaining-blue RAW recovery through the existing X-Trans CPU path."""
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import libraw_enhanced as lre
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt, gaussian_filter
from PIL import Image, ImageDraw

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'sun-outer-arc-1129'), str(P)]
import shadewave_outer_raw_gain_consensus as gain

spec = importlib.util.spec_from_file_location('previous_stages', P/'red-delta-followup-1129/probe.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
dp, stage, render = previous.dp, previous.stage, previous.render
demosaic, recover = previous.demosaic, previous.recover
sha, stats, metrics, seam = previous.sha, previous.stats, previous.metrics, previous.seam


sys.path.insert(0,str(P/'magenta-boundary-1129'))
from shadewave_magenta_boundary_1129 import missing_with_blue

def sparse_dn(path, cfa, meta):
    bits = int(meta.get('raw_bits_per_sample', 0))
    denom = float((1 << bits)-1 if bits > 0 else meta['maximum'])
    opts = dp.postprocess_kwargs(dp.get_profile(dp.PV1), lre)
    opts.update(output_color=lre.ColorSpace.Raw, highlight_mode=0, defringe=False,
                defringe_green=False, axial_ca_correction=False, lateral_ca_correction=False,
                use_gpu_acceleration=False, preprocess=True, no_auto_scale=True,
                use_camera_wb=False, output_bps=32)
    with lre.imread(str(path)) as raw:
        sparse = raw.postprocess(**opts)
    selected = np.take_along_axis(sparse, cfa[...,None], axis=-1)[...,0]
    assert np.count_nonzero(sparse)==np.count_nonzero(selected)
    dn = np.rint(selected*np.float32(denom)).astype(np.float32)
    assert np.array_equal(selected.view(np.uint32),(dn/np.float32(denom)).view(np.uint32))
    return dn


def rectangle():
    d,path = gain.split.replay.read_case('magenta')
    margin = 72
    info = json.loads((P/'review-20261123/review-refinement.json').read_text())
    y,x,h,w = info['magenta']['crop']
    patch = np.s_[y-margin:y+h+margin,x-margin:x+w+margin]
    top,left = (section.start-margin for section in stage.rectangle('magenta'))
    with np.load(gain.split.replay.WORKTREE/'tests/results/highlight_recovery_v3/cache/magenta.npz') as z:
        d['cfa'] = z['cfa'][patch]
        d['valid'] = ~z['clipped'][patch]
        d['mosaic'] = (z['mosaic'][patch].astype(np.float32)-z['black_levels'][d['cfa']])/d['maximum']
    d['roi'] = np.zeros(d['valid'].shape,bool)
    d['roi'][margin:margin+h,margin:margin+w] = True
    return path,d,np.s_[top:top+h+2*margin,left:left+w+2*margin]


def add_local_delta(base, before, after, raised):
    distance = distance_transform_cdt(~raised,metric='taxicab')
    nearby = distance<3
    t = np.clip((3.-distance)/2.,0.,1.).astype(np.float32)
    taper = t*t*(3.-2.*t)
    delta = (after-before)*taper[...,None]
    active = nearby & np.any(delta!=0.,axis=-1) & ~np.signbit(before).any(-1)
    active &= ~np.signbit(after).any(-1) & ~np.signbit(base).any(-1)
    inner = np.clip(distance_transform_cdt(active,metric='taxicab')/2.,0.,1.)
    multiply = inner*inner*(3.-2.*inner)
    delta = np.where(active[...,None],delta,0.)
    low_pass = gaussian_filter(delta,(.9,.9,0.))
    result = base.copy()
    result[active] = np.maximum(0.,base[active]+multiply[active,None]*low_pass[active])
    assert np.array_equal(result[~active].view(np.uint32),base[~active].view(np.uint32))
    return result,int(active.sum())


def comparison_png(path, ref, base, candidate, region, display):
    yy,xx = np.nonzero(region)
    sl = np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    sources = [v[sl]@display.T for v in (ref,base,candidate)]
    levels = 1./max(float(np.quantile(sources[0].max(-1),.998)),1.)
    h,w = sources[0].shape[:2]
    out = Image.new('RGB',(w*3,h+21),(24,24,24))
    draw = ImageDraw.Draw(out)
    for i,(label,rgb) in enumerate(zip(('Reference','Existing','Blue support'),sources)):
        c = np.clip(rgb*levels,0.,1.)
        encoded = np.where(c<=.0031308,c*12.92,1.055*c**(1/2.4)-.055)
        out.paste(Image.fromarray(np.rint(encoded*255).astype(np.uint8)),(w*i,21))
        draw.text((w*i+5,4),label,fill=(240,240,240))
    out.save(path)


def profile_disk(work, stem, array, matrix):
    out = np.lib.format.open_memmap(work/(stem+'.npy'), mode='w+', dtype=np.float32,
                                   shape=array.shape)
    for y in range(0,len(array),96):
        sl = np.s_[y:y+96]
        out[sl] = dp.apply_profile_stage(array[sl],matrix)
    return out


def smooth_limit(base, candidate, weight):
    for y in range(0,len(base),96):
        sl = np.s_[y:y+96]
        a,b,z = base[sl],candidate[sl],weight[sl,...,None]
        valid = (z>0)&~np.signbit(a)&np.isfinite(a)&np.isfinite(b)
        result = a+z*(b-a)
        b[:] = np.where(valid,result,a)


def run(case, output):
    assert case in ('natural','holdout97')
    path,d,roi = rectangle()
    source_hash = sha(path)
    original,info,matrix = stage.native(path,0)
    h,w = original.shape[:2]
    metadata = lre.read_sensor_metadata(str(path))
    _,cfa,geo,_,_ = stage.sensor(path)
    y,x = geo['top_margin'],geo['left_margin']
    cfa = cfa[y:y+h,x:x+w].copy()
    assert np.array_equal(cfa[roi],d['cfa'])
    processed_dn = sparse_dn(path,cfa,metadata['sensor'])
    del cfa
    normalizer = float(info['normalization_maximum'])
    assert normalizer == d['maximum']
    wb = np.asarray(info['white_balance'],np.float32)
    assert np.array_equal(wb[:3],d['wb'])
    reproduced = demosaic(processed_dn,path,wb,normalizer)
    assert stats(original,reproduced,np.ones((h,w),bool))['changed_components']==0
    del reproduced

    valid = d['valid'].copy()
    recorded = np.rint(d['mosaic']*normalizer).astype(np.float32)
    raw_local = processed_dn[roi].copy()
    assert np.array_equal(raw_local[~valid],recorded[~valid])
    selection = d['roi']
    holdout = case!='natural'
    if holdout:
        allowed = selection & ~binary_dilation(~valid,iterations=4)
        ceiling = np.floor(np.quantile(recorded[allowed],.97))
        withheld = valid & (recorded>ceiling)
        selection = allowed & binary_dilation(withheld & allowed,iterations=2)
        assert np.array_equal(raw_local[withheld],recorded[withheld])
        raw_local[withheld] = ceiling
        valid[withheld] = False
        processed_dn[roi] = raw_local
    captured = []
    template = np.zeros(raw_local.shape+(3,),np.float32)
    def capture(dn):
        captured.append(dn.copy())
        return template
    _, blue_meta, _ = missing_with_blue(template,raw_local,normalizer,valid,d['cfa'],
                                       capture,fitted_detail=True,raw_taper=True,rgb_taper=True)
    assert len(captured)==1
    offer = captured[0]
    changed = offer>raw_local
    assert not (changed & ((d['cfa']==2) | valid)).any()

    print(case,'DN parity checked; raised',int(changed.sum()),flush=True)
    clipped_raw = demosaic(processed_dn,path,wb,normalizer) if holdout else original
    processed_dn[roi][changed] = offer[changed]
    assert np.array_equal(processed_dn[roi][~changed],raw_local[~changed])
    restored = demosaic(processed_dn,path,wb,normalizer) if changed.any() else clipped_raw
    del processed_dn
    full_mask = np.zeros((h,w),bool)
    full_mask[roi] = changed
    dist = distance_transform_cdt(~full_mask,metric='taxicab') if changed.any() else np.full((h,w),8)
    support = dist<8
    t = np.clip((8.-dist)/6.,0.,1.).astype(np.float32)
    weight = t*t*(3.-2.*t)
    del dist,t
    report = {
        'case':case,'source_sha256':source_hash,'script_sha256':sha(Path(__file__)),
        'predictor_sha256':sha(Path(sys.modules[missing_with_blue.__module__].__file__)),'blue_fit':blue_meta,
        'native_no_edit_mosaic_parity':True,'crop_shape':list(changed.shape),
        'score_pixels':int(selection.sum()),'raised_raw':int(changed.sum()),
        'raised_by_cfa':[int((changed & (d['cfa']==k)).sum()) for k in range(3)],
        'support_pixels':int(support.sum()),'lateral_ca':'disabled',
        'stages':{},
    }
    transform = np.asarray(d['transform'])
    report['demosaic_before_vs_restored'] = metrics(
        clipped_raw[roi],restored[roi],selection,transform)
    if holdout:
        report['demosaic_vs_original'] = {key:metrics(original[roi],image[roi],selection,transform)
                                            for key,image in [('base',clipped_raw),('candidate',restored)]}
    opts = dp.postprocess_kwargs(dp.get_profile(dp.PV2),lre)
    opts.update(lateral_ca_correction=False,use_gpu_acceleration=False)
    with lre.imread(str(path)) as raw, TemporaryDirectory(prefix='same-gain-') as scratch:
        work=Path(scratch)
        actual=raw.postprocess(**opts)
        mask=raw.highlight_mask.copy()
        baseline=recover(clipped_raw,float(info['saturation_threshold'])) if holdout else actual
        candidate=baseline.copy()
        candidate[roi],report['camera_delta_applied_pixels']=add_local_delta(
            baseline[roi],clipped_raw[roi],restored[roi],changed)
        del clipped_raw, restored, original
        for tag,image in render.stage_gen(raw,baseline,mask):
            render.write_temp(work/('baseline-'+tag+'.npy'),image)
        del baseline
        if holdout:
            for tag,image in render.stage_gen(raw,actual,mask):
                render.write_temp(work/('truth-'+tag+'.npy'),image)
        del actual
        print(case,'rendering candidate stages',flush=True)
        for tag,image in render.stage_gen(raw,candidate,mask):
            base=np.load(work/('baseline-'+tag+'.npy'),mmap_mode='r')
            truth=np.load(work/('truth-'+tag+'.npy'),mmap_mode='r') if holdout else base
            row=stats(base,image,support)
            row['region']={k:metrics(truth[roi],v[roi],selection,transform)
                           for k,v in [('base',base),('candidate',image)]}
            if tag=='defringe':
                base_pp=profile_disk(work,'base-pp',base,matrix)
                candidate_pp=profile_disk(work,'cand-pp',image,matrix)
                row['unconfined_prophoto']=stats(base_pp,candidate_pp,support)
                smooth_limit(base_pp,candidate_pp,weight)
                final=stats(base_pp,candidate_pp,support)
                assert final['outside_support']==0 and final['negative_changed']==0
                assert final['negative_zero_changed']==0 and final['new_nonfinite']==0
                final['seam']=seam(base_pp,candidate_pp,support)
                target=dp.apply_profile_stage(truth[roi],matrix)
                display=previous.camera_to_srgb(np.c_[np.eye(3),np.zeros(3)])
                final['region']={k:metrics(target,v[roi],selection,display)
                                 for k,v in [('base',base_pp),('candidate',candidate_pp)]}
                row['confined_prophoto']=final
                comparison_png(output.with_suffix('.png'),target,base_pp[roi],
                               candidate_pp[roi],d['roi'],display)
            report['stages'][tag]=row
    assert source_hash == sha(path)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
