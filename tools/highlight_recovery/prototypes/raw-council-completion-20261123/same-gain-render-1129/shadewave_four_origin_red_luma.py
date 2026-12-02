"""Compare luminance-only four-origin restoration on natural red clipping."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import distance_transform_cdt

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123')
sys.path.insert(0,str(P/'same-gain-render-1129'))
import shadewave_four_origin_luma as replay

ref = replay.previous


def regions():
    items, setup = ref.red.source()
    manifest = json.loads((ref.red.path.parent/'IMGP1299-intake.json').read_text())
    boxes = {'red': 'red_subject_roi_yx_yx', 'mixed': 'roi_yx_yx'}
    parts = {}
    for name,item in items.items():
        y,x = manifest[boxes[name]][:2]
        y,x = y-36,x-36
        h,w = item['dn'].shape
        parts[name] = (np.s_[y:y+h,x:x+w],item)
    return parts,setup


def local_score(base, candidate, mask, transform):
    row = ref.metrics(base,candidate,mask,transform)
    a,b = base@transform.T,candidate@transform.T
    same_brightness_cut = mask & (a[...,0]>.10)
    colour = lambda c: int((same_brightness_cut & (c[...,1]>c[...,0]*.6) &
                           (c[...,1]>c[...,2]*1.2)).sum())
    row['yellow_at_fixed_baseline_lightness'] = [colour(a),colour(b)]
    return row


def run(output):
    parts,setup = regions()
    path = ref.red.path
    original,info,matrix = replay.stage.native(path,0)
    wbalance = np.asarray(info['white_balance'],np.float32)
    normalizer = float(info['normalization_maximum'])
    assert normalizer==setup['maximum'] and np.array_equal(wbalance[:3],setup['wb'])
    prior = json.loads((P/'red-delta-followup-1129/1299.json').read_text())
    src = replay.sha(path)
    assert src==prior['source_sha256_before']
    _,cfa,geo,_,_ = replay.stage.sensor(path)
    y,x = geo['top_margin'],geo['left_margin']
    h,w = original.shape[:2]
    cfa = cfa[y:y+h,x:x+w].copy()
    meta = replay.lre.read_sensor_metadata(str(path))
    dn = replay.sparse_dn(path,cfa,meta['sensor'])
    initial = replay.demosaic(dn,path,wbalance,normalizer)
    assert ref.stats(original,initial,np.ones((h,w),bool))['changed_components']==0
    del initial
    raised = np.zeros((h,w),bool)
    diagnostics = {}
    for name,(sl,item) in parts.items():
        assert np.array_equal(cfa[sl],item['cfa'])
        repaired,_ = ref.red.repair(item['dn'],item['valid'],item['cfa'],wbalance[:3])
        donor = repaired['four_origin']
        local = donor>item['dn']
        assert (item['cfa'][local]==0).all() and not (local & item['valid']).any()
        assert np.array_equal(dn[sl][local],item['dn'][local])
        assert not (raised[sl]&local).any()
        dn[sl][local]=donor[local]
        raised[sl] |= local
        diagnostics[name] = {'raised':int(local.sum()),
                             'raised_in_roi':int((local & item['roi']).sum())}
        assert diagnostics[name]['raised']==prior['regions'][name]['raised_cfa']
    del cfa
    repaired_rgb = replay.demosaic(dn,path,wbalance,normalizer)
    del dn
    distance = distance_transform_cdt(~raised,metric='taxicab')
    support = distance<8
    z = np.clip((8.-distance)/6.,0.,1.).astype(np.float32)
    taper = z*z*(3.-2.*z)
    del distance,z,raised
    assert int(support.sum())==prior['support']['pixels']
    opts = replay.dp.postprocess_kwargs(replay.dp.get_profile(replay.dp.PV2),replay.lre)
    opts.update(lateral_ca_correction=False,use_gpu_acceleration=False)
    report = {'script_sha256':replay.sha(Path(__file__)),
              'replay_sha256':replay.sha(Path(replay.__file__)),
              'source_sha256':src,'no_edit_native_parity':True,
              'support_pixels':int(support.sum()),'regions':diagnostics,
              'stages':{}}
    with replay.lre.imread(str(path)) as raw, TemporaryDirectory(prefix='red-luma-') as temp:
        work = Path(temp)
        baseline = raw.postprocess(**opts)
        mask = raw.highlight_mask.copy()
        candidate,report['camera_colour_lock'] = replay.adjust(
            baseline.copy(),original,repaired_rgb,taper,setup['Y'])
        del original,repaired_rgb
        for tag,im in replay.render.stage_gen(raw,baseline,mask):
            replay.render.write_temp(work/('base-'+tag+'.npy'),im)
        del baseline
        for tag,im in replay.render.stage_gen(raw,candidate,mask):
            base = np.load(work/('base-'+tag+'.npy'),mmap_mode='r')
            entry = ref.stats(base,im,support)
            entry['regions'] = {n:local_score(base[sl],im[sl],it['roi'],setup['transform'])
                                for n,(sl,it) in parts.items()}
            if tag=='defringe':
                a = replay.profile_disk(work,'base-pp',base,matrix)
                b = replay.profile_disk(work,'proposal-pp',im,matrix)
                entry['profile_before_confinement'] = ref.stats(a,b,support)
                replay.smooth_limit(a,b,taper)
                display = ref.camera_to_srgb(np.c_[np.eye(3),np.zeros(3)])
                entry['profile_smoothed'] = ref.stats(a,b,support)
                entry['profile_smoothed']['regions'] = {
                    n:local_score(a[sl],b[sl],it['roi'],display)
                    for n,(sl,it) in parts.items()}
                locked,report['profile_colour_lock'] = replay.adjust(
                    a.copy(),a,b,support.astype(np.float32),ref.LUMA_PROPHOTO)
                final = ref.stats(a,locked,support)
                assert final['outside_support']==final['negative_changed']==0
                assert final['negative_zero_changed']==final['new_nonfinite']==0
                final['seam'] = ref.seam(a,locked,support)
                final['regions'] = {n:local_score(a[sl],locked[sl],it['roi'],display)
                                    for n,(sl,it) in parts.items()}
                entry['profile_locked'] = final
            report['stages'][tag] = entry
    assert src==replay.sha(path)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
