import hashlib,json,sys
from pathlib import Path
import numpy as np
from shared_loss import construct,score
from local_highlight_fill import implement_local_fill
import contour_support, contour_smooth
O=Path(__file__).resolve().parent; H=Path(sys.argv[1]); F=Path(sys.argv[2]); report={}
for inp in sorted(H.glob('*-inputs.npz')):
    name=inp.name.removesuffix('-inputs.npz')
    with np.load(inp) as f: d=dict(f)
    with np.load(F/(name+'.npz')) as f: z=dict(f)
    images,m=construct(d,z['hull_direct'],z['evidence_linear'],z['common'])
    b,before,v,c,k,w,core=(d[n] for n in ('base','before','valid','cfa','y_coeff','weight','core'))
    _,fill,info,_=implement_local_fill(b,before,v,c,k,preserve_mask=core)
    gate_counts={}
    for label,module in [('contour',contour_support),('smooth_contour',contour_smooth)]:
        gate,pooled,_=module.support(d['mosaic'],v,c)
        use=info['affected']&(w>0)&~core&(b>=0).all(-1)&(fill[...,1]>0)&(gate>0)
        scaled=fill[use]*np.maximum(1.,before[...,1][use]/fill[...,1][use])[:,None]
        prior=b[use].astype(float)+w[use,None]*(scaled-b[use])
        out=images['fusion'].copy();out[use]+=gate[use,None]*(prior-out[use])
        keep=(w==0)|core
        assert np.array_equal(out[keep],b[keep]) and np.isfinite(out).all()
        assert (out[...,1][use]>=before[...,1][use].astype(float)-1e-10).all()
        images[label]=out;gate_counts[label]={'active':int(use.sum()),'score_active':int((use&z['score']).sum())}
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
    report[name]={'protected':int((fixed&m).sum()),'contour_changes':gate_counts,'scores':vals,'spatial':spatial,'input_sha256':hashlib.sha256(inp.read_bytes()).hexdigest()}
    print(name,int((fixed&m).sum()),{k:round(v['q_MAE'],6) for k,v in vals.items()})
(O/'contour-padded.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
