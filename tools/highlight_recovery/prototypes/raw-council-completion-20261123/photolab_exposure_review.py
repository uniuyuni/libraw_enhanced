"""Attach confirmed PhotoLab exposure values and matching diagnostic renders."""
from pathlib import Path
import json

import cv2
import numpy as np

import render_review_grid as r


def main():
    rows=json.loads((r.OUT/'rows.json').read_text())
    by_id={row['id']:row for row in rows}
    archived=r.read(r.C/'sky'/'result.npz')['ratio']
    d=r.read(r.C/'sky'/'inputs.npz')
    for ev in (0,-4):
        r.images(d,[archived],ev)[0].save(r.OUT/f'roof-fusion-ev{ev}.png')
    settings=json.loads((r.D/'IMGP1858/source.json').read_text())
    settings['transform']=np.asarray(settings['transform'])
    wide=np.load(r.D/'IMGP1858/green-linear.npy',mmap_mode='r')
    thumb=cv2.resize(wide,(1800,round(wide.shape[0]*1800/wide.shape[1])),interpolation=cv2.INTER_AREA)
    for ev in (0,-4):
        r.images(settings,[thumb],ev)[0].save(r.OUT/f'sky-green-ev{ev}.png')
    for row_id,source,short in (('photolab-roof','roof-fusion','屋根'),('photolab-sky','sky-green','全景')):
        row=by_id[row_id]
        row['paths'][0]=source+'-ev-4.png'
        row['labels']=['ShadeWave −4 EV','PhotoLab 補正なし','PhotoLab −4 EV']
        row['note']=('IMGP1858.TIFは露出補正なし、IMGP1858-1.TIFは−4 EV。'
                     +('屋根のPhotoLabは採択せず、現融合を暫定最良に維持。' if short=='屋根' else '空と屋根は別々に評価する。')
                     +' ShadeWaveの同名目露出の比較はこちら。')
        row['extras']=[(f'ShadeWave {short}・補正なし相当',source+'-ev0.png')]
    m=by_id['photolab-magenta']
    m['labels'][1]='PhotoLab −4 EV'
    m['labels'][2]='旧局所補完・未採用'
    m['note']='中央はPhotoLabで−4 EVの16bit書き出し。左右もShadeWaveの−4 EV表示。アプリごとの基準露出やトーンは異なる。'
    r.rows[:]=rows
    r.gallery()
    r.strip([by_id[k] for k in ('photolab-roof','photolab-sky','photolab-magenta')],r.OUT/'photolab-comparison.png')
    p=r.OUT/'photolab-sources.json'
    provenance=json.loads(p.read_text())
    for key,ev in [('sky',0),('sky-alt',-4),('magenta',-4)]:
        provenance[key]['exposure_compensation_ev']=ev
        provenance[key]['exposure_source']='user confirmed'
    p.write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()

