"""Add the supplied PhotoLab TIFFs to the saved RAW review, aligned by image content."""
from pathlib import Path
import hashlib
import io
import json

import cv2
import numpy as np
from PIL import Image,ImageCms

import render_review_grid as r
from evaluate_highlight_recovery import camera_to_srgb
from raw_first_real import orient


SOURCE=Path('/Users/uniuyuni/PythonProjects/ShadeWave_proto/photos')
FILES={
    'magenta':SOURCE/'X-T5/2026/2026-06-06 Shimomaruko/_DSF4164.TIF',
    'sky':SOURCE/'K-70/2026/2026-11-06 Gumyouji/IMGP1858.TIF',
    'sky-alt':SOURCE/'K-70/2026/2026-11-06 Gumyouji/IMGP1858-1.TIF',
}


def render(image,icc,limit=None):
    im=image.copy().convert('RGB')
    if limit is not None:
        im.thumbnail((limit,limit),Image.Resampling.LANCZOS)
    if icc:
        im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                     ImageCms.createProfile('sRGB'),outputMode='RGB')
    return im


def match(a,b):
    sift=cv2.SIFT_create()
    ka,da=sift.detectAndCompute(np.asarray(a.convert('L')),None)
    kb,db=sift.detectAndCompute(np.asarray(b.convert('L')),None)
    pairs=[m for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.77*n.distance]
    A=np.float32([ka[p.queryIdx].pt for p in pairs])
    B=np.float32([kb[p.trainIdx].pt for p in pairs])
    transform,inliers=cv2.estimateAffinePartial2D(A,B,method=cv2.RANSAC,ransacReprojThreshold=2.)
    assert transform is not None and int(inliers.sum())>=20
    support=inliers[:,0].astype(bool)
    pred=A[support]@transform[:,:2].T+transform[:,2]
    return transform,int(support.sum()),float(np.linalg.norm(pred-B[support],axis=-1).mean())


def extract(key, image, reference, bounds, reference_full_size, metadata):
    profile=image.info.get('icc_profile')
    preview=render(image,profile,1800)
    affine,inliers,residual=match(reference,preview)
    affine[:,0]*=reference.width/reference_full_size[0]
    affine[:,1]*=reference.height/reference_full_size[1]
    x,y,right,bottom=bounds
    corners=np.array([[x,y],[right,y],[x,bottom],[right,bottom]],float)
    positions=(corners@affine[:,:2].T+affine[:,2]) * np.divide(image.size,preview.size)
    output_box=tuple(int(v) for v in np.r_[np.floor(positions.min(0)),np.ceil(positions.max(0))])
    assert 0<=output_box[0]<output_box[2]<=image.width
    assert 0<=output_box[1]<output_box[3]<=image.height
    assert residual<1.5
    crop=render(image.crop(output_box),profile)
    preview.save(r.OUT/f'photolab-{key}-full.png')
    crop.save(r.OUT/f'photolab-{key}-crop.png')
    path=FILES[key]
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    metadata[key]=dict(source=str(path),source_sha256=sha,source_size=list(image.size),
                       encoded_size=list(preview.size),source_crop=output_box,
                       inliers=inliers,mean_preview_pixel_error=residual,
                       source_profile='Adobe RGB (1998)' if profile else 'Exif sRGB')


def main():
    rows=json.loads((r.OUT/'rows.json').read_text())
    by_id={row['id']:row for row in rows}
    # Idempotent: refresh the three PhotoLab rows from the given TIFFs.
    rows=[row for row in rows if not row['id'].startswith('photolab-')]
    sky=Image.open(r.OUT/'sky-wide-0.png').convert('RGB')
    sky_inputs=r.read(r.C/'sky/inputs.npz')
    cached=r.read(r.TEST/'highlight_recovery_v3/cache/sky.npz')
    offset=json.loads((r.C/'results.json').read_text())['cases']['sky']['crop_yx_yx'][:2]
    top,left=np.asarray(cached['origin'])+offset
    assert int(sky_inputs['flip'])==0
    a,b,c,d=r.cropbox(sky_inputs['roi'])
    roof_box=(left+a,top+b,left+c,top+d)
    z=r.read(r.TEST/'highlight_recovery_v3/cache/magenta.npz')
    dimensions=(z['rgb'].shape[1],z['rgb'].shape[0])
    settings=json.loads((r.TEST/'local-fill-gallery-v1/results.json').read_text())['cases']['magenta']
    rgb=r.encode(z['rgb'],dict(flip=0,exposure=settings['exposure'],
                              transform=camera_to_srgb(z['matrix'])),-2)
    reference=rgb.resize((round(rgb.width*1800/7752),round(rgb.height*1800/7752)),Image.Resampling.LANCZOS)
    y,x,h,w=json.loads((r.OUT/'review-refinement.json').read_text())['magenta']['crop']
    result={}
    with Image.open(FILES['magenta']) as f:
        extract('magenta',f,reference,(x,y,x+w,y+h),dimensions,result)
    for key in ('sky','sky-alt'):
        with Image.open(FILES[key]) as f:
            extract(key,f,sky,roof_box,(6020,4016),result)
    by_id['sky']['labels'][2]='暫定最良・現融合'
    by_id['sky']['note']='屋根はユーザー評価で現融合が良いため暫定最良を維持。PhotoLabは屋根の目標に採択しない。左右は同じ位置・−2 EV。'
    by_id['sky']['extras']=[('PhotoLabの同位置と比較','#photolab-roof')]
    by_id['sky-wide']['note']+=' PhotoLabは別の比較行で全景を確認。空と屋根の評価を分ける。'
    by_id['sky-wide']['extras']=[('PhotoLab 2出力との全景比較','#photolab-sky')]
    by_id['magenta']['extras']=[e for e in by_id['magenta']['extras'] if e[1]!='#photolab-magenta']
    by_id['magenta']['extras'].append(('PhotoLab 16bit出力の同位置を見る','#photolab-magenta'))

    extra=[
        dict(id='photolab-roof',title='屋根・PhotoLabとの比較',
             paths=['sky-2.png','photolab-sky-crop.png','photolab-sky-alt-crop.png'],
             labels=['暫定最良・現融合','PhotoLab・IMGP1858.TIF','PhotoLab・IMGP1858-1.TIF'],
             note='特徴点で同じ屋根の位置を照合。現融合とPhotoLabは別の現像設定。屋根ではPhotoLabを目標に採択しない。'),
        dict(id='photolab-sky',title='広い空・PhotoLabとの全景比較',
             paths=['sky-wide-2.png','photolab-sky-full.png','photolab-sky-alt-full.png'],
             labels=['G保持の比較候補','PhotoLab・IMGP1858.TIF','PhotoLab・IMGP1858-1.TIF'],
             note='3枚とも全景。各画像を開くと長辺1800pxで見られる。空の描写は屋根と分けて評価する。'),
        dict(id='photolab-magenta',title='強いマゼンタ・PhotoLabの同位置',
             paths=['magenta-0.png','photolab-magenta-crop.png','magenta-2.png'],
             labels=['復元前のRAW現像','PhotoLab・_DSF4164.TIF','旧局所補完（不採択）'],
             note='PhotoLabの16bit出力から、前回の200×200クロップと同じ位置を照合して表示。中央はAdobe RGBからsRGBへ変換。左右とは別の現像設定。',
             extras=[('PhotoLab全景','photolab-magenta-full.png'),('Lightroomの比較へ','#magenta')]),
    ]
    order={'sky':'photolab-roof','sky-wide':'photolab-sky','magenta':'photolab-magenta'}
    extras={row['id']:row for row in extra}
    r.rows[:]=[]
    for row in rows:
        r.rows.append(row)
        if row['id'] in order:
            r.rows.append(extras[order[row['id']]])
    r.gallery()
    r.strip(extra,r.OUT/'photolab-comparison.png')
    (r.OUT/'photolab-sources.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main()

