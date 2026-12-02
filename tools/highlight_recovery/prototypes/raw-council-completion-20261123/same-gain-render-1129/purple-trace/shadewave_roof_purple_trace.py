"""Track the same newly purple roof pixels through the CPU pipeline."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, find_objects, label

P = Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/same-gain-render-1129')
sys.path.insert(0,str(P))
import shadewave_red_ratio_ablation as ablation

roof = ablation.roof
tags = ('recovery','tone_microcontrast','axial','defringe','final')


def purple_margin(rgb):
    return np.minimum(rgb[...,0], rgb[...,2])-rgb[...,1]-.10*np.maximum(rgb.max(-1),.05)


def trace(case, output):
    _,d,box = roof.rectangle(case)
    dn = d['dn']
    valid = d['valid']
    allowed = d['roi'] & ~binary_dilation(~valid,iterations=4)
    known = allowed & valid & (d['cfa']==0) & (dn>0)
    ceiling = np.floor(np.quantile(dn[known], .90 if case=='roof90' else .97))
    hidden = valid & (d['cfa']==0) & (dn>ceiling)
    score = allowed & binary_dilation(hidden & known,iterations=2)
    original_gen, original_limit = roof.render.stage_gen, roof.smooth_limit
    original_disk = roof.profile_disk
    frames,matrix_used = {},[]

    def collect_stages(*args):
        group = {}
        key = ('base','truth','candidate')[len(frames)]
        frames[key] = group
        for tag,img in original_gen(*args):
            group[tag] = img[box].copy()
            yield tag,img

    def collect_final(base,candidate,weight):
        original_limit(base,candidate,weight)
        frames['base']['final'] = base[box].copy()
        frames['candidate']['final'] = candidate[box].copy()

    def collect_matrix(work,stem,array,matrix):
        matrix_used.append(matrix.copy())
        return original_disk(work,stem,array,matrix)

    roof.render.stage_gen = collect_stages
    roof.smooth_limit = collect_final
    roof.profile_disk = collect_matrix
    try:
        ablation.run(case,'bounded',output/(case+'-replay.json'))
    finally:
        roof.render.stage_gen = original_gen
        roof.smooth_limit = original_limit
        roof.profile_disk = original_disk
    assert len(matrix_used)==2 and np.array_equal(*matrix_used)
    matrix = matrix_used[0]
    frames['truth']['final'] = roof.dp.apply_profile_stage(frames['truth']['defringe'],matrix)
    display = roof.previous.camera_to_srgb(np.c_[np.eye(3),np.zeros(3)])
    shown = {key:{tag:(img if tag=='final' else roof.dp.apply_profile_stage(img,matrix))@display.T
                  for tag,img in stack.items()} for key,stack in frames.items()}
    margins = {key:{tag:purple_margin(img) for tag,img in group.items()}
               for key,group in shown.items()}
    final_suspect = score & (margins['candidate']['final']>0)
    final_suspect &= (margins['base']['final']<=0) & (margins['truth']['final']<=0)
    assert final_suspect.any()
    stages = {}
    for tag in tags:
        a,b,t = [margins[k][tag] for k in ('base','candidate','truth')]
        excess = b-a
        stages[tag] = {
            'purple_pixels':{k:int((score & (margins[k][tag]>0)).sum()) for k in shown},
            'new_false_purple':int((score & (b>0) & (a<=0) & (t<=0)).sum()),
            'final_suspect_already_new_false':int((final_suspect & (b>0) & (a<=0) & (t<=0)).sum()),
            'suspect_delta_margin_median':float(np.median(excess[final_suspect])),
            'suspect_margin_median':float(np.median(b[final_suspect])),
        }
    saved = json.loads((output/(case+'-replay.json')).read_text())
    recorded_previous = saved['stages']['defringe']['confined_prophoto']['region']
    assert stages['final']['purple_pixels']['candidate']==recorded_previous['candidate']['purple_candidate']
    assert stages['final']['purple_pixels']['base']==recorded_previous['base']['purple_candidate']
    dist = distance_transform_edt(~hidden)
    labels,n = label(final_suspect,structure=np.ones((3,3),bool))
    clusters = sorted(np.bincount(labels[final_suspect])[1:].tolist(),reverse=True)
    iy,ix = np.where(final_suspect)
    visualisation(case,output,shown,final_suspect,d['roi'])
    return {'scored':int(score.sum()),'stages':stages,
            'suspect_n':int(final_suspect.sum()),'suspect_clusters':n,
            'cluster_sizes':clusters,
            'suspect_box_yx_yx':[int(iy.min()),int(ix.min()),int(iy.max()+1),int(ix.max()+1)],
            'distance_to_artificial_cfa_p10_p50_p90':np.quantile(dist[final_suspect],[.1,.5,.9]).tolist(),
            'final_margin_p10_p50_p90':np.quantile(margins['candidate']['final'][final_suspect],[.1,.5,.9]).tolist()}


def visualisation(case,output,shown,suspect,roi):
    crop = find_objects(roi.astype(np.uint8))[0]
    images = [shown[k]['final'][crop] for k in ('truth','base','candidate')]
    ref = images[0]
    light = 1./max(float(np.quantile(ref.max(-1),.995)),1e-6)
    panels = []
    for rgb in images:
        x = np.clip(rgb*light,0.,1.)
        rgb8 = np.rint(255*np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)).astype(np.uint8)
        panels.append(rgb8)
    # Separate locator panel rather than altering any comparison image.
    marker = panels[2].copy()
    points = suspect[crop]
    halo = binary_dilation(points,iterations=2)
    marker = np.rint(marker*.65).astype(np.uint8)
    marker[halo & ~points] = [25,25,25]
    marker[points] = [255,220,20]
    panels.append(marker)
    h,w = panels[0].shape[:2]
    out = Image.new('RGB',(4*w, h+23),(22,22,22))
    draw = ImageDraw.Draw(out)
    for i,(name,rgb8) in enumerate(zip(('Holdout reference','Existing','Two-ratio limit','New purple vs both'),panels)):
        out.paste(Image.fromarray(rgb8),(i*w,23))
        draw.text((i*w+6,5),name,fill=(245,245,245))
    out.save(output/(case+'-purple-map.png'))


if __name__=='__main__':
    case = sys.argv[1]
    out = Path(sys.argv[2])
    report = trace(case,out)
    (out/(case+'-trace.json')).write_text(json.dumps({
        'script_sha256':roof.sha(Path(__file__)),
        'replay_sha256':roof.sha(Path(roof.__file__)),
        **report,
    },indent=2,allow_nan=False)+'\n')
