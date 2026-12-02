import hashlib,json,sys
from pathlib import Path
import numpy as np
from shared_loss import construct,score
O=Path(__file__).resolve().parent; H=Path(sys.argv[1]); F=Path(sys.argv[2]); report={}
for inp in sorted(H.glob('*-inputs.npz')):
    name=inp.name.removesuffix('-inputs.npz')
    with np.load(inp) as f: d=dict(f)
    with np.load(F/(name+'.npz')) as f: z=dict(f)
    images,m=construct(d,z['hull_direct'],z['evidence_linear'],z['common'])
    with np.load(H/(name+'-truth.npz')) as f: truth=f['truth']; fixed=f['score']
    assert np.array_equal(fixed,z['score']); vals=score(images,fixed,d['y_coeff'],truth)
    spatial = {}
    if name.startswith('magenta_warm_line'):
        yy,xx=np.indices(fixed.shape)
        y0,x0=np.min(np.argwhere(d['roi']),axis=0); yy=yy-y0; xx=xx-x0
        zones={'magenta_interior':xx<57, 'warm_interior':xx>=63,
               'color_edge':(xx>=57)&(xx<63), 'fine_line':abs(yy-(.32*xx+38))<=2}
        for key, zone in zones.items():
            active=fixed&zone
            if active.any():
                spatial[key]=dict(pixels=int(active.sum()), scores=score(images,active,d['y_coeff'],truth))
        line_edges = fixed[1:] & fixed[:-1] & (zones['fine_line'][1:] | zones['fine_line'][:-1])
        for variant,im in images.items():
            delta=np.diff((im-truth)@d['y_coeff'],axis=0)
            vals[variant]['line_vertical_Y_step_error_p95']=float(np.quantile(abs(delta[line_edges]),.95))
    report[name]={'protected':int((fixed&m).sum()),'scores':vals,'spatial':spatial,'input_sha256':hashlib.sha256(inp.read_bytes()).hexdigest()}
    print(name,int((fixed&m).sum()),{k:round(v['q_MAE'],6) for k,v in vals.items()})
(O/'shared-loss-padded.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
