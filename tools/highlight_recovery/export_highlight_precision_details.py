#!/usr/bin/env python3
"""Export tagged 16-bit SDR details from retained native float32 recovery.

Room and IMGP1858 have an independently retained decoder colour matrix in the
input fixture cache. Use the same matrix, exposure and orientation as the main
review. This is an export only: it never changes or reruns reconstruction.
"""
import argparse
import binascii
import json
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np
from PIL import Image, ImageCms

from evaluate_highlight_recovery import ROOT, camera_to_srgb
from export_highlight_recovery_gallery import orient, VIEWS


def tagged_png(path,rgb,profile):
    if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,3]):
        raise OSError(f'PNG export failed: {path}')
    data=path.read_bytes()
    assert data[:8]==b'\x89PNG\r\n\x1a\n' and data[12:16]==b'IHDR'
    end=8+12+struct.unpack('>I',data[8:12])[0]
    payload=b'sRGB\x00\x00'+zlib.compress(profile)
    chunk=b'iCCP'+payload
    encoded=struct.pack('>I',len(payload))+chunk+struct.pack('>I',binascii.crc32(chunk)&0xffffffff)
    path.write_bytes(data[:end]+encoded+data[end:])
    decoded=cv2.cvtColor(cv2.imread(str(path),cv2.IMREAD_UNCHANGED),cv2.COLOR_BGR2RGB)
    if decoded.dtype!=np.uint16 or not np.array_equal(decoded,rgb):
        raise RuntimeError(f'16-bit round trip failed: {path}')
    with Image.open(path) as image:
        if image.info.get('icc_profile')!=profile:
            raise RuntimeError(f'Colour profile missing: {path}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    catalog=json.loads((args.output/'catalog.json').read_text())
    fixtures={'X-T5 Room':'room','IMGP1858':'sky'}
    profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    records={};count=0;max_reference_difference=0
    for row in catalog:
        if not row['ready'] or row['name'] not in fixtures:continue
        with np.load(ROOT/f'tests/results/highlight_recovery_v3/cache/{fixtures[row["name"]]}.npz') as fixture:
            transform=camera_to_srgb(fixture['matrix'])
        directory=args.output/row['id']
        native=ROOT/'tests/results/highlight_recovery_v4/native'/row['id']
        for i,region in enumerate(row['regions']):
            for stage in ('none','current','new'):
                src=np.load(native/f'crop{i}_{stage}.npy')
                if src.dtype!=np.float32 or src.shape!=(region['size'],region['size'],3):
                    raise RuntimeError(f'Native detail mismatch: {row["name"]}, {i}, {stage}')
                for ev,gain in VIEWS:
                    linear=np.clip((src@transform.T)*row['exposure']*gain,0,1)
                    encoded=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
                    image=orient(np.round(encoded*65535).astype(np.uint16),row['sensor_metadata'].get('flip',0))
                    reference=cv2.imread(str(directory/f'linear_crop{i}_{stage}_{ev}.png'))
                    reference=cv2.cvtColor(reference,cv2.COLOR_BGR2RGB)
                    equivalent=np.round(image.astype(np.float32)/257).astype(np.uint8)
                    difference=int(np.abs(reference.astype(np.int32)-equivalent.astype(np.int32)).max())
                    if difference>1:raise RuntimeError(f'Colour transform mismatch: {row["name"]}, {i}, {stage}, {ev}')
                    max_reference_difference=max(max_reference_difference,difference)
                    path=directory/f'linear16_crop{i}_{stage}_{ev}.png'
                    tagged_png(path,image,profile);count+=1
        records[row['id']]=dict(name=row['name'],regions=len(row['regions']),bit_depth=16,
                                color_space='sRGB',reference_fingerprint=row['fingerprint'])
    result=dict(images=records,checked_files=count,roundtrip_exact=True,embedded_icc=True,
                max_reference_8bit_difference=max_reference_difference,
                note='SDR sRGB encoding without shoulder or desaturation; values outside 0..1 are clipped. Native HDR float32 data are retained separately.')
    (args.output/'precision.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(f'Exported and verified {count} 16-bit PNG details for {len(records)} images')


if __name__=='__main__':main()
