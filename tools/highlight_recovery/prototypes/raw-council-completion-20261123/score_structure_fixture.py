from pathlib import Path
import hashlib,json
import numpy as np
import structure_select,structure_sector,structure_shared,structure_radial
O=Path(__file__).resolve().parent; F=O/'structure-fixtures'; results={}
for p in sorted(F.glob('*-input.npz')):
    with np.load(p) as z:d=dict(z)
    name=p.name.removesuffix('-input.npz'); results[name]={}
    for module in (structure_select,structure_sector,structure_shared,structure_radial):
        a,r=module.support(**d)
        results[name][module.__name__]=dict(selected=int((a>0).sum()),full=int((a==1).sum()),components=r,input_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    print(name,[i['selected'] for i in results[name].values()])
assert len(results)==16
(O/'structure-fixture-results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
