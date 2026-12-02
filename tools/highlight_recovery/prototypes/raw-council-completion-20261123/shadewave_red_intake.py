"""Inventory the copied IMGP1299 sensor samples and choose a fixed red crop."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import cv2
from scipy.ndimage import maximum_filter,label,find_objects,binary_dilation
from PIL import Image,ImageOps
from shadewave_green_fullframe_confined import sensor, native, stream, classify_crop, camera_to_srgb, encode

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/inputs/IMGP1299')
raw,jpg=root/'IMGP1299.PEF',root/'IMGP1299.JPG'
out=Path(sys.argv[1])
dn,cfa,geo,black,white=sensor(raw)
peaks,levels,_=stream(dn,cfa,black,white)
y,x,h,w=[geo[k] for k in ('top_margin','left_margin','active_height','active_width')]
a=np.s_[y:y+h,x:x+w]; dn,cfa=dn[a].copy(),cfa[a].copy()
clip=classify_crop(dn,cfa,(y,x),peaks,levels,128)
red=clip&(cfa==0)
assert red.any()
groups,num=label(maximum_filter(red,size=5))
counts=np.bincount(groups[red],minlength=num+1);counts[0]=0
top=int(np.argmax(counts))
ys,xs=find_objects(groups)[top-1]
roi=np.s_[max(0,ys.start-40):min(h,ys.stop+40),max(0,xs.start-40):min(w,xs.stop+40)]
block=clip[roi];color=cfa[roi]
neighbour=binary_dilation(block,iterations=2)
data=dict(
    source_manifest=str(root/'sources.json'),
    active_shape=[h,w], sensor_white=white,
    white_plateaus={str(k):[int(q) for q in v] for k,v in peaks.items()},
    active_saturation_RGB=np.bincount(cfa[clip],minlength=3).tolist(),
    red_component_count=int(counts[top]),
    roi_yx_yx=[roi[0].start,roi[1].start,roi[0].stop,roi[1].stop],
    roi_clipped_RGB=np.bincount(color[block],minlength=3).tolist(),
    roi_valid_samples_near_clipping_RGB=np.bincount(color[neighbour&~block],minlength=3).tolist(),
)
del dn,groups
with Image.open(jpg) as im:
    view=ImageOps.exif_transpose(im).convert('RGB')
    data['jpeg_size']=list(view.size)
    view.thumbnail((1100,1100))
    view.save(out/'IMGP1299-jpg-reference.jpg',quality=94)
with Image.open(jpg) as im:
    orientation=im.getexif().get(274,1)
data['jpeg_exif_orientation']=orientation
before,info,matrix=native(raw,0)
data['actual_cpu_threshold']=float(info['saturation_threshold'])
data['white_balance']=list(info['white_balance'])
transform=camera_to_srgb(matrix)
brightness=before[::16,::16]@transform[1]
exposure=float(np.clip(.7/np.percentile(brightness,95),.05,8.))
flip={1:0,3:3,6:6,8:5}.get(orientation,0)
settings=dict(transform=transform,exposure=exposure,flip=flip)
data.update(display_transform=transform.tolist(),display_exposure=exposure,display_flip=flip)
# Separate the user's red subject from mixed-channel specular saturation.
# Use only normal mode-0 data and R-saturated RAW sites to choose this box.
rgb=before[red]@transform.T
pick=(rgb[:,0]>1.5*np.maximum(rgb[:,1],rgb[:,2]))&(rgb[:,0]>.1)
flower=np.zeros(red.shape,bool)
flower[red]=pick
kernel=cv2.boxFilter(flower.astype(np.uint8),cv2.CV_32F,(128,128),normalize=False,
                     borderType=cv2.BORDER_CONSTANT)
if flower.any():
    cy,cx=np.unravel_index(kernel.argmax(),kernel.shape)
    roi1=np.s_[max(0,cy-64):min(h,cy+64),max(0,cx-64):min(w,cx+64)]
    b,c=clip[roi1],cfa[roi1]
    near=binary_dilation(b,iterations=2)
    data.update(red_dominant_saturated_sites=int(flower.sum()),
                red_subject_roi_yx_yx=[int(roi1[0].start),int(roi1[1].start),int(roi1[0].stop),int(roi1[1].stop)],
                red_subject_roi_clipped_RGB=np.bincount(c[b],minlength=3).tolist(),
                red_subject_near_valid_RGB=np.bincount(c[near&~b],minlength=3).tolist())
    encode(before[roi1],settings,-4).save(out/'IMGP1299-red-subject-before-ev-4.png')
del cfa,clip,red,flower,kernel

encode(before[roi],settings,-4).save(out/'IMGP1299-before-ev-4.png')
del before
af,_,_=native(raw,3)
encode(af[roi],settings,-4).save(out/'IMGP1299-recovery-ev-4.png')
if 'red_subject_roi_yx_yx' in data:
    encode(af[roi1],settings,-4).save(out/'IMGP1299-red-subject-recovery-ev-4.png')
data['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out/'IMGP1299-intake.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
