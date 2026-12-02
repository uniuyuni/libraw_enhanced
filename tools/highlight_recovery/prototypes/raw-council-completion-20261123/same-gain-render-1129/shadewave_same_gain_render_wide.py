"""Run the same full-frame diagnostic with the verified magenta context."""
import json
import sys
from pathlib import Path

import numpy as np
import shadewave_same_gain_render as replay


def rectangle(case):
    d,path = replay.gain.split.replay.read_case(case)
    margin = 72
    info = json.loads((replay.P/'review-20261123/review-refinement.json').read_text())
    y,x,h,w = info[case]['crop']
    patch = np.s_[y-margin:y+h+margin,x-margin:x+w+margin]
    region = replay.stage.rectangle(case)
    top,left = (section.start-margin for section in region)
    with np.load(replay.gain.split.replay.WORKTREE/'tests/results/highlight_recovery_v3/cache/magenta.npz') as z:
        d['cfa'] = z['cfa'][patch]
        d['valid'] = ~z['clipped'][patch]
        d['mosaic'] = (z['mosaic'][patch].astype(np.float32)-z['black_levels'][d['cfa']])/d['maximum']
    d['roi'] = np.zeros(d['valid'].shape,bool)
    d['roi'][margin:margin+h,margin:margin+w] = True
    return path,d,np.s_[top:top+h+2*margin,left:left+w+2*margin]


if __name__=='__main__':
    output = Path(sys.argv[1])
    replay.rectangle = rectangle
    replay.run('magenta',output)
    report = json.loads(output.read_text())
    report['context_wrapper_sha256'] = replay.sha(Path(__file__))
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
