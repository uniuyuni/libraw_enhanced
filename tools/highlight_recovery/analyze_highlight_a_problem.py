"""Analyse the user-selected _DSF4124 viewport without changing recovery."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from export_highlight_recovery_gallery import orient

OUTPUT=Path('/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-a-problem-analysis')


def run():
    record=json.loads((OUTPUT.parent/'highlight-a-fullframe/_DSF4124/result.json').read_text())
    gain=record['common_display_gain'];box=np.s_[193:274,0:133]
    with np.load(OUTPUT/'stages.npz') as s:
        before=s['before'][box];current=s['current'][box];w=s['weight'][box]
        threshold=float(s['threshold']);gate=(before[...,0]>=threshold)&(before[...,2]>=threshold)
        colour=lambda a:np.log2(np.maximum(a,1e-6))-np.log2(np.maximum(a,1e-6)).mean(-1,keepdims=True)
        za,zb=colour(before),colour(current);best=None
        for axis in (0,1):
            front=[slice(None),slice(None)];back=front.copy()
            front[axis]=slice(None,-1);back[axis]=slice(1,None);front=tuple(front);back=tuple(back)
            edge=np.linalg.norm(np.diff(zb,axis=axis),axis=-1)
            sourceedge=np.linalg.norm(np.diff(za,axis=axis),axis=-1)
            eligible=(np.diff(gate.astype(int),axis=axis)!=0)&(w[front]==1)&(w[back]==1)
            scores=np.where(eligible,edge-sourceedge,-1)
            y,x=map(int,np.unravel_index(scores.argmax(),scores.shape))
            if best is None or scores[y,x]>best['score']:
                q=(y+int(axis==0),x+int(axis==1))
                best=dict(score=float(scores[y,x]),axis=axis,raw_points=[[4333+y,x],[4333+q[0],q[1]]],
                    before_rgb=[before[y,x].tolist(),before[q].tolist()],current_rgb=[current[y,x].tolist(),current[q].tolist()],
                    before_colour_step_ev=float(sourceedge[y,x]),current_colour_step_ev=float(edge[y,x]),
                    weight=[float(w[y,x]),float(w[q])],gate=[bool(gate[y,x]),bool(gate[q])])
        T=s['transform'];arrays={k:s[k][box] for k in ('before','current','accepted','old24','reference','trial')}
        font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',17)
        sheet=Image.new('RGB',(6*270,490),(24,24,24));draw=ImageDraw.Draw(sheet)
        labels=['復元前・デモザイク後','既存補正・均しなし','80%試作の入力','以前の24px平滑化','中心保持・基準','A案・現在の表示']
        for i,(key,camera) in enumerate(arrays.items()):
            linear=camera@T.T;neutral=np.maximum(linear@np.array([.2126,.7152,.0722]),0)[...,None]
            factor=np.minimum(1,neutral[...,0]/np.maximum(neutral[...,0]-linear.min(-1),1e-8))
            linear=np.clip((neutral+(linear-neutral)*factor[...,None])*gain,0,1)
            encoded=np.round(np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)*255).astype(np.uint8)
            view=Image.fromarray(orient(encoded,5));view.save(OUTPUT/f'view-{key}.png')
            draw.text((i*270+5,5),labels[i],font=font,fill='white')
            sheet.paste(view.resize((243,399),Image.Resampling.NEAREST),(i*270+5,35))
        sheet.save(OUTPUT/'pipeline-comparison.png')
        diagnostics=dict(representative_gate_edge=best,threshold=threshold,core_fraction=float((w==1).mean()),
            transition_fraction=float(((w>0)&(w<1)).mean()),outside_fraction=float((w==0).mean()),
            raw_clipped_fractions_rgb=[float(s['clipped'][box][s['cfa'][box]==c].mean()) for c in range(3)],
            max_camera_rgb_difference_a_vs_reference=float(abs(arrays['trial']-arrays['reference']).max()),
            max_camera_rgb_difference_current_vs_accepted=float(abs(arrays['current']-arrays['accepted']).max()))
        (OUTPUT/'measurements.json').write_text(json.dumps(diagnostics,indent=2));print(json.dumps(diagnostics,indent=2))


if __name__=='__main__':run()
