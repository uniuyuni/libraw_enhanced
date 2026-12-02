"""Carry RAW luminance changes through the full CPU path on a fixed colour."""
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import libraw_enhanced as lre
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_cdt

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path[:0] = [str(P/'sun-outer-arc-1129'), str(P)]
import shadewave_outer_raw_gain_consensus as gain

spec = importlib.util.spec_from_file_location('previous_stages', P/'red-delta-followup-1129/probe.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
dp, stage, render = previous.dp, previous.stage, previous.render
demosaic, recover = previous.demosaic, previous.recover
sha, stats, metrics, seam = previous.sha, previous.stats, previous.metrics, previous.seam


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


def rectangle(case):
    if case.startswith('roof'):
        item,d = previous.independent.roof()
        d = {**d, **item, 'mosaic':item['dn']/d['maximum']}
        y,x = 1824-36,3744-36
        return previous.independent.header,d,np.s_[y:y+372,x:x+372]
    d,path = gain.split.replay.read_case('magenta')
    region = stage.rectangle('magenta')
    y,x = (s.start-24 for s in region)
    h,w = d['valid'].shape
    return path,d,np.s_[y:y+h,x:x+w]


def adjust(pred, before, after, weight, coeff):
    maximum_q_error = 0.
    rejected = 0
    edited = 0
    coeff = np.asarray(coeff, np.float32)
    for y in range(0, len(pred), 96):
        sl = np.s_[y:y+96]
        box = pred[sl]
        valid = (weight[sl] > 0) & ~np.signbit(box).any(-1)
        valid &= ~np.signbit(before[sl]).any(-1) & ~np.signbit(after[sl]).any(-1)
        initial = box @ coeff
        desired = initial + weight[sl] * ((after[sl]-before[sl]) @ coeff)
        ok = valid & (initial > 0) & (desired > 0) & np.isfinite(desired)
        rejected += int((valid & ~ok).sum())
        before_q = box[ok] / initial[ok, None]
        box[ok] *= (desired[ok]/initial[ok])[:, None]
        if ok.any():
            q = box[ok] / (box[ok] @ coeff)[:, None]
            maximum_q_error = max(maximum_q_error, float(abs(q-before_q).max()))
        edited += int(ok.sum())
    return pred, {'max_normalized_colour_change':maximum_q_error,
                  'positive_luminance_sites':edited,'nonpositive_or_invalid_rejected':rejected}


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
    path,d,roi = rectangle(case)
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
    holdout = case.startswith('roof')
    if holdout:
        q = .90 if case=='roof90' else .97
        allowed = selection & ~binary_dilation(~valid,iterations=4)
        known = allowed & valid & (d['cfa']==0) & (recorded>0)
        ceiling = np.floor(np.quantile(recorded[known],q))
        withheld = valid & (d['cfa']==0) & (recorded>ceiling)
        selection = allowed & binary_dilation(withheld & known,iterations=2)
        assert np.array_equal(raw_local[withheld],recorded[withheld])
        raw_local[withheld]=ceiling
        valid[withheld]=False
        processed_dn[roi]=raw_local
    decode = gain.split.replay.decoder(d,path)
    proposals,use,*_ = gain.split.separate(d,raw_local,valid,decode,normalizer)
    donor = gain.own(proposals['outer'],d['cfa'])
    observed = raw_local.astype(float)/normalizer*wb[:3][d['cfa']]
    corrections,_ = gain.colour_gains(donor,observed,valid,d['cfa'])['same']
    offer = (donor*corrections*normalizer/wb[:3][d['cfa']]).astype(np.float32)
    changed = use & ~valid & np.isfinite(offer) & (offer>raw_local)
    del proposals,donor,observed,corrections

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
        'predictor_sha256':sha(Path(gain.__file__)),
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
        candidate,report['luminance_transfer']=adjust(baseline.copy(),clipped_raw,restored,
                                                        weight,d['y_coeff'])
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
                # Same processed Y, then restore the final baseline's colour.
                candidate_pp,report['post_profile_colour_lock']=adjust(
                    base_pp.copy(), base_pp, candidate_pp, np.ones_like(weight)*support,
                    previous.LUMA_PROPHOTO)
                locked=stats(base_pp,candidate_pp,support)
                assert locked['outside_support']==locked['negative_changed']==locked['negative_zero_changed']==0
                assert locked['new_nonfinite']==0
                locked['seam']=seam(base_pp,candidate_pp,support)
                locked['region']={k:metrics(target,v[roi],selection,display)
                                  for k,v in [('base',base_pp),('candidate',candidate_pp)]}
                row['locked_prophoto']=locked
            report['stages'][tag]=row
    assert source_hash == sha(path)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
