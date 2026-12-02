from pathlib import Path
import hashlib,json,sys
import numpy as np
import shadewave_green_fullframe_confined as replay

root=Path('/Users/uniuyuni/Prototype/raw-council-completion-20261123/inputs/IMGP1299')
out=Path(sys.argv[1])
intake=json.loads((out/'IMGP1299-intake.json').read_text())
y,x,y1,x1=intake.get('red_subject_roi_yx_yx',intake['roi_yx_yx'])
replay.CASES['IMGP1299']=root/'IMGP1299.PEF'
replay.rectangle=lambda name:np.s_[y:y1,x:x1]
replay.display_data=lambda name,matrix:dict(transform=np.asarray(intake['display_transform']),
                                          flip=intake['display_flip'],exposure=intake['display_exposure'])
d=replay.run('IMGP1299',out)
(out/'IMGP1299-green-regression.json').write_text(json.dumps({
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'full_frame_replay_sha256':hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest(),
    'roi_yx_yx':[y,x,y1,x1],
    'data':d,
},indent=2,allow_nan=False)+'\n')
