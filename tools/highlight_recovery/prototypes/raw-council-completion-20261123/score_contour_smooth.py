from pathlib import Path
import hashlib,json
import numpy as np
from contour_smooth import support
O=Path(__file__).resolve().parent; result={}
for folder in ('structure-fixtures','contour-holdout'):
    F=O/folder
    record=json.loads((F/'manifest.json').read_text())
    manifest=record['scenes'] if 'scenes' in record else record['cases']
    report={}
    for p in sorted(F.glob('*-input.npz')):
        name=p.name.removesuffix('-input.npz'); expected=manifest[name]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected['input_sha256']
        with np.load(p) as f:g,e,details=support(**dict(f))
        t=F/(name+'-truth.npz');assert hashlib.sha256(t.read_bytes()).hexdigest()==expected['truth_sha256']
        with np.load(t) as f:
            geometry={k:int(((g>0)&f[k]).sum()) for k in ('line_mask','object_boundary') if k in f.files}
        report[name]=dict(scored=int(np.isfinite(e).sum()), selected=int((g>0).sum()), mean_positive=float(g[g>0].mean()) if (g>0).any() else 0., channel_scores=details, geometry=geometry)
        print(folder,name,report[name]['scored'],report[name]['selected'],geometry,flush=True)
    assert len(report)==16,len(report);result[folder]=report
(O/'contour-smooth-holdout-results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
