"""Add the catalog-linked Lightroom RAW preview to the image review."""
from pathlib import Path
import io
import json
import shutil
import sqlite3

import cv2
import numpy as np
from PIL import Image,ImageCms,ImageDraw

import render_review_grid as r
from evaluate_highlight_recovery import camera_to_srgb


LR=Path('/Users/uniuyuni/Pictures/Lightroom')


def connect(path):
    return sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)


def find_preview():
    with connect(LR/'Lightroom Catalog.lrcat') as db:
        row=db.execute("""SELECT i.id_local, i.fileWidth, i.fileHeight
            FROM Adobe_images AS i JOIN AgLibraryFile AS f ON f.id_local=i.rootFile
            WHERE f.baseName='_DSF4164' AND upper(f.extension)='RAF'
              AND i.masterImage IS NULL""").fetchall()
    assert len(row)==1,row
    image_id, width,height=row[0]
    directory=LR/'Lightroom Catalog Previews.lrdata'
    with connect(directory/'previews.db') as db:
        uuid,digest=db.execute("""SELECT uuid,digest FROM ImageCacheEntry
            WHERE imageId=?""",(image_id,)).fetchone()
    prefix=directory/uuid[0]/uuid[:4]/(uuid+'-'+digest)
    file=prefix.with_name(prefix.name+'_1024')
    return file,(int(width),int(height))


def render_preview():
    path,full=find_preview()
    shutil.copyfile(path,r.OUT/'magenta-lightroom-full.jpg')
    image=Image.open(path)
    icc=image.info.get('icc_profile')
    if icc:
        image=ImageCms.profileToProfile(image,
            ImageCms.ImageCmsProfile(io.BytesIO(icc)),ImageCms.createProfile('sRGB'),outputMode='RGB')
    else:
        image=image.convert('RGB')
    box=json.loads((r.OUT/'review-refinement.json').read_text())['magenta']['crop']
    y,x,h,w=box
    cache=r.read(r.TEST/'highlight_recovery_v3/cache/magenta.npz')
    records=json.loads((r.TEST/'local-fill-gallery-v1/results.json').read_text())['cases']['magenta']
    display=r.encode(cache['rgb'],dict(transform=camera_to_srgb(cache['matrix']),
                     exposure=records['exposure'],flip=0),-2)
    scale=image.width/full[0]
    thumb=display.resize((round(display.width*scale),round(display.height*scale)),Image.Resampling.LANCZOS)
    sift=cv2.SIFT_create()
    ka,da=sift.detectAndCompute(np.asarray(thumb.convert('L')),None)
    kb,db=sift.detectAndCompute(np.asarray(image.convert('L')),None)
    matches=[a for a,b in cv2.BFMatcher().knnMatch(da,db,k=2) if a.distance<.79*b.distance]
    A=np.float32([ka[m.queryIdx].pt for m in matches]); B=np.float32([kb[m.trainIdx].pt for m in matches])
    affine,inliers=cv2.estimateAffinePartial2D(A,B,method=cv2.RANSAC,ransacReprojThreshold=2.)
    assert affine is not None and int(inliers.sum())>=12,(len(matches),inliers)
    affine[:,0]*=thumb.width/display.width
    affine[:,1]*=thumb.height/display.height
    corners=np.array([[x,y],[x+w,y],[x,y+h],[x+w,y+h]],float)
    points=corners@affine[:,:2].T+affine[:,2]
    bounds=tuple(int(v) for v in np.r_[np.floor(points.min(0)),np.ceil(points.max(0))])
    assert bounds[0]>=0 and bounds[1]>=0 and bounds[2]<=image.width and bounds[3]<=image.height
    image.crop(bounds).save(r.OUT/'magenta-1.png')
    mapped=image.copy()
    ImageDraw.Draw(mapped).rectangle(bounds,outline='#ffe155',width=2)
    mapped.save(r.OUT/'magenta-lightroom-location.png')
    (r.OUT/'magenta-lightroom-source.json').write_text(json.dumps(dict(
        catalog_entry='_DSF4164.RAF',source_preview=str(path),
        jpeg_size=list(image.size),approximate_crop_pixels=bounds,
        alignment_inliers=int(inliers.sum())),ensure_ascii=False,indent=2)+'\n')
    print(bounds,int(inliers.sum()),flush=True)


def main():
    render_preview()
    rows=json.loads((r.OUT/'rows.json').read_text())
    row_by_id={row['id']:row for row in rows}
    magenta=row_by_id['magenta']
    magenta['paths'][1]='magenta-1.png'
    magenta['labels'][1]='Lightroom・RAFのプレビュー'
    magenta['note']='Lightroomカタログで同じRAFに対応するプレビュー。元の全景は長辺1024pxで、中央は位置を特徴点で照合した拡大。表示設定と解像度は左右と異なる。'+magenta['note']
    magenta['extras'] += [('Lightroom全景','magenta-lightroom-full.jpg'),('全景で比較位置を確認','magenta-lightroom-location.png')]
    for key in ('room','room-detail'):
        row=row_by_id[key];row['labels'][1]='暫定基準・ユーザーの旧方式'
        row['note']+=' 採用前の暫定基準はユーザーの旧方式。右の現融合は比較候補。旧方式の同位置画像は未照合。'
    sky=row_by_id['sky-wide']
    sky['labels'][1]='判定保留';sky['note']+=' 広い空は判定保留。'
    r.rows[:]=rows
    r.gallery()


if __name__=='__main__':
    main()

