#!/usr/bin/env python3
"""Align Lightroom exports and trace RAW, recovery and display gradients."""
import argparse
import io
import json
from pathlib import Path
import re
import struct

import cv2
import numpy as np
from PIL import Image, ImageCms

from analyze_highlight_hydrangea import prepare
from evaluate_highlight_masked_rgb import headroom_weight, masked_recovery
from evaluate_highlight_recovery import camera_to_srgb, display_linear
from export_highlight_recovery_gallery import inventory, orient

Y_WEIGHTS = np.array([.2126, .7152, .0722], np.float32)


def lightroom_export(path):
    with Image.open(path) as im:
        icc = im.info['icc_profile']
        xmp = im.info.get('XML:com.adobe.xmp', '')
    profile = ImageCms.ImageCmsProfile(io.BytesIO(icc)).profile
    matrix = np.array([profile.red_colorant[0], profile.green_colorant[0],
                       profile.blue_colorant[0]]).T
    gamma = {}
    for i in range(struct.unpack_from('>I',icc,128)[0]):
        tag, offset, _ = struct.unpack_from('>4sII',icc,132+12*i)
        if tag in (b'rTRC',b'gTRC',b'bTRC'):
            if icc[offset:offset+4] != b'curv' or struct.unpack_from('>I',icc,offset+8)[0] != 1:
                raise ValueError('Expected an ICC profile with simple gamma curves')
            gamma[tag] = struct.unpack_from('>H',icc,offset+12)[0] / 256
    if len(gamma) != 3:
        raise ValueError('Incomplete ICC tone curves')
    # Reuse the same D65 adaptation and sRGB transform as the RAW comparison.
    xyz_to_pp = np.array([[1.3459663,-.2556075,-.0511118],
                          [-.5445989,1.5081673,.0205351], [0,0,1.2118128]])
    transform = camera_to_srgb(xyz_to_pp @ matrix)
    settings = {key: re.findall(rf'crs:{key}="([^"]*)"',xmp)[:1]
                for key in ('Exposure2012','Highlights2012','Whites2012','ToneCurveName2012','CameraProfile')}
    encoded = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if encoded.dtype != np.uint16 or encoded.shape[2] != 3:
        raise ValueError('Expected a 16-bit RGB export')
    return encoded, transform, np.array([gamma[k] for k in (b'rTRC',b'gTRC',b'bTRC')],np.float32), settings


def alignment(raw_preview, raw_shape, lr):
    h,w = lr.shape[:2]
    scale = 1920/max(h,w)
    lr_preview = cv2.resize(lr,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(2.,(8,8))
    a = clahe.apply(cv2.cvtColor(raw_preview,cv2.COLOR_BGR2GRAY))
    b = clahe.apply((cv2.cvtColor(lr_preview,cv2.COLOR_BGR2GRAY)/257).astype(np.uint8))
    sift = cv2.SIFT_create(5000)
    ka, da = sift.detectAndCompute(a,None)
    kb, db = sift.detectAndCompute(b,None)
    matches = [m for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance < .75*n.distance]
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    # cv2 resize uses pixel-centre coordinates.
    pa = (pa+.5)*np.array(raw_shape[::-1])/np.array(a.shape[::-1])-.5
    pb = (pb+.5)*np.array((w,h))/np.array(b.shape[::-1])-.5
    affine, inliers = cv2.estimateAffine2D(pa,pb,ransacReprojThreshold=6.)
    if affine is None or inliers.sum() < 30:
        raise RuntimeError('Insufficient alignment features')
    residual = np.linalg.norm(pa@affine[:,:2].T+affine[:,2]-pb,axis=-1)
    metrics = dict(matrix=affine.tolist(),inliers=int(inliers.sum()),
                   residual_px_p50=float(np.median(residual[inliers.ravel()==1])))
    return affine, metrics


def aligned_crop(encoded, transform, gamma, affine, box):
    y,x,h,w = box
    warp = affine.copy()
    warp[:,2] += warp[:,:2] @ [x,y]
    crop = cv2.warpAffine(encoded,warp,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return ((crop[...,::-1].astype(np.float32)/65535)**gamma) @ transform.T


def save_view(path, linear, flip):
    linear = np.clip(linear,0,1)
    encoded = np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    Image.fromarray(orient(np.round(encoded*255).astype(np.uint8),flip)).save(path)


def evaluate(entry, source, output):
    name, data, meta, cfa, clipped, mosaic, _, before, current = prepare(entry)
    sky = name=='IMGP1858'
    box = (450,5460,1350,260) if sky else (3168,6528,300,300)
    y,x,h,w = box
    roi = np.s_[y:y+h,x:x+w]
    ceiling = (meta['white']-data['black_levels'])/data['maximum']
    weight = headroom_weight(mosaic,cfa,clipped,ceiling)[roi].copy()
    before, current = before[roi].copy(), current[roi].copy()
    trial = masked_recovery(before,current,weight)
    transform = camera_to_srgb(data['mat'])
    record = next(r for r in json.loads((source/'results.json').read_text()) if r['name']==name)
    if not sky:
        with np.load(source/'linear'/name/'crop0.npz') as saved:
            if not np.array_equal(trial,saved['trial']):
                raise RuntimeError('Trial does not match the previous gallery')
    exposure = record['exposure']
    preview = cv2.imread(str(source/name/'baseline_full_ev0.jpg'))
    preview = orient(preview,{5:6,6:5}.get(meta['flip'],meta['flip']))
    lr_encoded, lr_transform, gamma, settings = lightroom_export(Path.home()/'ResearchData/libraw_enhanced/highlight-recovery/desktop-exports'/f'{name}.png')
    affine, registration = alignment(preview,clipped.shape,lr_encoded)
    lr = aligned_crop(lr_encoded,lr_transform,gamma,affine,box)
    del lr_encoded

    unclipped_display = (trial@transform.T)*(exposure/4 if sky else exposure/16)
    images = dict(lightroom=lr, comparison=display_linear(trial,transform,exposure),
                  no_shoulder=unclipped_display)
    for key,rgb in images.items():
        save_view(output/f'{name}_{key}.png',rgb,meta['flip'])
    np.savez_compressed(output/f'{name}_stages.npz',before=before,current=current,trial=trial,
                        comparison=images['comparison'],no_shoulder=unclipped_display,lightroom=lr,
                        weight=weight,clipped=clipped[roi],transform=transform,exposure=exposure,
                        threshold=data['thr'],box=box)
    return dict(name=name,box=box,alignment=registration,lightroom_settings=settings,
                no_shoulder_out_of_gamut=int(((unclipped_display<0)|(unclipped_display>1)).any(-1).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    entries = [e for e in inventory() if e['name'] in ('IMGP1858','_DSF4124')]
    records = [evaluate(e,args.source,args.output) for e in entries]
    (args.output/'registration.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
