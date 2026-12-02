"""Single-objective experimental highlight boundary solver, CPU float64 only."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

VERSION = '0.1.0'


@dataclass(frozen=True)
class Calibration:
    observation_scale: np.ndarray  # WB-adjusted RAW units, three CFA colours
    prior_scale: float  # empirical joint log-colour/log-gain scale
    edge_scale: float  # log-colour difference
    gain_scale: float  # dimensionless log gain
    source: str


def _gaussian(a):
    return gaussian_filter(a, sigma=3., truncate=3., mode='constant', cval=0.)


class JointProblem:
    """Fixed latent domain and objective; evaluate returns E, analytic gradient."""
    def __init__(self, base_rgb, y_coeff, mosaic, cfa, valid, wb, q, target_y,
                 active, core, gain_weight, safe_anchor, calibration, *, prior_support=None):
        self.base=np.asarray(base_rgb,dtype=np.float64); self.l=np.asarray(y_coeff,dtype=np.float64)
        self.m=np.asarray(mosaic,dtype=np.float64); self.cfa=np.asarray(cfa); self.valid=np.asarray(valid)
        self.wb=np.asarray(wb,dtype=np.float64); self.q=np.asarray(q,dtype=np.float64)
        self.ty=np.asarray(target_y,dtype=np.float64); self.active=np.asarray(active);self.core=np.asarray(core)
        self.W=np.asarray(gain_weight,dtype=np.float64);self.safe=np.asarray(safe_anchor)
        if self.base.ndim!=3 or self.base.shape[-1]!=3: raise ValueError('base RGB must be HxWx3')
        shape=self.base.shape[:2]; self.shape=shape
        if (self.l.shape!=(3,) or self.wb.shape!=(3,) or self.q.shape!=self.base.shape or
                any(a.shape!=shape for a in (self.m,self.cfa,self.valid,self.ty,self.active,self.core,self.W,self.safe)) or
                any(a.dtype.kind!='b' for a in (self.valid,self.active,self.core,self.safe)) or
                self.cfa.dtype.kind not in 'iu' or np.any((self.cfa<0)|(self.cfa>2)) or
                not np.isfinite(self.l).all() or not np.isfinite(self.wb).all() or np.any(self.wb<=0) or
                not np.isfinite(self.W).all() or np.any((self.W<0)|(self.W>1)) or np.any(~np.isfinite(self.m[self.valid]))):
            raise ValueError('invalid input shape, CFA, mask, WB or geometry')
        self.cal=calibration;self.P=np.eye(3)/float(calibration.prior_scale)**2 if np.isfinite(calibration.prior_scale) and calibration.prior_scale>0 else np.full((3,3),np.nan);self.ts=np.asarray(calibration.observation_scale,dtype=np.float64)
        if (self.P.shape!=(3,3) or not np.isfinite(self.P).all() or not np.allclose(self.P,self.P.T,rtol=1e-12,atol=1e-12) or
                np.min(np.linalg.eigvalsh(self.P))<=0 or self.ts.shape!=(3,) or np.any(~np.isfinite(self.ts)) or np.any(self.ts<=0) or
                not np.isfinite(calibration.edge_scale) or calibration.edge_scale<=0 or not np.isfinite(calibration.gain_scale) or calibration.gain_scale<=0 or not calibration.source):
            raise ValueError('calibration must supply positive scales and SPD precision')
        self.y0=self.base@self.l
        baseok=np.isfinite(self.base).all(-1)&(self.base>0).all(-1)&np.isfinite(self.y0)&(self.y0>0)
        self.baseok=baseok
        self.invalid_active_count=int((self.active & ~self.core & ~baseok).sum())
        self.free=self.active & ~self.core & baseok
        self.W=np.where(self.free,self.W,0.); self.n=int(self.free.sum())
        self.z0=np.zeros(shape+(2,),dtype=np.float64)
        self.z0[baseok]=np.log(self.base[baseok][:,[0,2]]/self.base[baseok,1,None])
        requested=np.ones(shape,bool) if prior_support is None else np.asarray(prior_support)
        if requested.shape!=shape or requested.dtype.kind!='b':raise ValueError('prior_support must be boolean HxW')
        qok=np.isfinite(self.q).all(-1)&(self.q>0).all(-1)&np.isfinite(self.ty)&(self.ty>0)
        self.prior=self.free & requested & qok
        self.zq=np.zeros(shape+(2,)); self.gt=np.zeros(shape)
        self.zq[self.prior]=np.log(self.q[self.prior][:,[0,2]]/self.q[self.prior,1,None])
        self.gt[self.prior]=np.log(self.ty[self.prior]/self.y0[self.prior])
        self.obs=self.free & self.valid;self.measured=np.where(self.valid,self.m,0.)*self.wb[self.cfa]
        self.edges=[]
        for a,b in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
            mask=baseok[a]&baseok[b]&(self.free[a]|self.free[b]); safe=self.safe[a]&self.safe[b]
            reference=np.where(safe[...,None],self.z0[a]-self.z0[b],0.)
            self.edges.append((a,b,mask,reference))
        self.edge_count=sum(int(e[2].sum()) for e in self.edges)

    def initial(self):
        return np.concatenate((self.z0[self.free].ravel(),np.zeros(self.n)))

    def evaluate(self, variables):
        if not self.n:return 0.,np.zeros(0)
        variables=np.asarray(variables,dtype=np.float64)
        if variables.shape!=(3*self.n,) or not np.isfinite(variables).all():return np.inf,np.zeros(3*self.n)
        z=self.z0.copy();z[self.free]=variables[:2*self.n].reshape(-1,2)
        h=np.zeros(self.shape);h[self.free]=variables[2*self.n:]
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            u=np.stack((np.exp(z[...,0]),np.ones(self.shape),np.exp(z[...,1])),axis=-1);den=u@self.l
            g=self.W*_gaussian(h); safe_den=np.where(self.free,den,1.);safe_y=np.where(self.free,self.y0,0.);scale=safe_y*np.exp(g)/safe_den;x=u*scale[...,None]
        if (np.any(~np.isfinite(x[self.free])) or np.any(den[self.free]<=0) or np.any(~np.isfinite(g[self.free]))):return np.inf,np.zeros(3*self.n)
        gz=np.zeros(self.shape+(2,));gg=np.zeros(self.shape);gh=np.zeros(self.shape);energy=0.; parts={}
        if self.obs.any():
            xobs=np.take_along_axis(x,self.cfa[...,None],axis=-1)[...,0];t=self.ts[self.cfa];r=(xobs-self.measured)/t;v=r[self.obs];norm=np.hypot(1.,v)
            parts['observation']=float(np.mean(norm-1.));energy+=parts['observation'];dx=np.zeros(self.shape);dx[self.obs]=v/norm/t[self.obs]/len(v)
            colour_fraction=u*self.l/safe_den[...,None]
            for j,ch in enumerate((0,2)):
                gz[...,j]+=dx*xobs*((self.cfa==ch)-colour_fraction[...,ch])
            gg+=dx*xobs
        if self.prior.any():
            v=np.zeros(self.shape+(3,));v[...,:2]=z-self.zq;v[...,2]=g-self.gt
            vv=v[self.prior]; pv=vv@self.P;parts['prior']=float(np.mean(np.sum(vv*pv,axis=-1)));energy+=parts['prior']
            grad=np.zeros_like(v);grad[self.prior]=2*pv/len(vv);gz+=grad[...,:2];gg+=grad[...,2]
        parts['edges']=0.
        if self.edge_count:
            for a,b,mask,reference in self.edges:
                delta=z[a]-z[b]-reference;factor=2./(self.edge_count*self.cal.edge_scale**2)
                term=float(np.sum(delta[mask]**2)/(self.edge_count*self.cal.edge_scale**2));parts['edges']+=term;energy+=term
                diff=np.where(mask[...,None],delta*factor,0.);gz[a]+=diff;gz[b]-=diff
        parts['gain']=float(np.sum(h[self.free]**2)/(self.n*self.cal.gain_scale**2));energy+=parts['gain']
        self.last_components=parts
        gh[self.free]=2*h[self.free]/(self.n*self.cal.gain_scale**2)
        gh+=_gaussian(self.W*gg)
        gradient=np.concatenate((gz[self.free].ravel(),gh[self.free]))
        return energy,gradient

    def image(self, variables):
        z=self.z0.copy();z[self.free]=variables[:2*self.n].reshape(-1,2);h=np.zeros(self.shape);h[self.free]=variables[2*self.n:]
        u=np.stack((np.exp(z[...,0]),np.ones(self.shape),np.exp(z[...,1])),axis=-1);g=self.W*_gaussian(h);den=u@self.l
        result=self.base.copy();safe_den=np.where(self.free,den,1.);safe_y=np.where(self.free,self.y0,0.);result[self.free]=(u*(safe_y*np.exp(g)/safe_den)[...,None])[self.free]
        return result


def solve(base_rgb, y_coeff, mosaic, cfa, valid, wb, q, target_y, active, core,
          gain_weight, safe_anchor, calibration, *, prior_support=None, maxiter=30):
    problem=JointProblem(base_rgb,y_coeff,mosaic,cfa,valid,wb,q,target_y,active,core,gain_weight,safe_anchor,calibration,prior_support=prior_support)
    if not problem.n:return problem.base.copy(),{'status':'no_op','free_sites':0,'source':calibration.source}
    start=problem.initial(); initial,_=problem.evaluate(start); initial_components=problem.last_components.copy()
    history={'previous':start.copy(),'objective':initial,'relative_change':None,'max_update':None}
    def callback(current):
        value,_=problem.evaluate(current)
        history['relative_change']=abs(history['objective']-value)/max(abs(history['objective']),1e-12)
        history['max_update']=float(np.max(np.abs(current-history['previous'])))
        history['previous']=current.copy();history['objective']=value
        if history['relative_change']<=1e-6 and history['max_update']<=1e-4: raise StopIteration
    def scaled_objective(v):
        value,gradient=problem.evaluate(v)
        return value*problem.n,gradient*problem.n
    result=minimize(scaled_objective,start,jac=True,method='L-BFGS-B',callback=callback,
                    options={'maxiter':maxiter,'ftol':1e-14,'gtol':1e-4,'maxls':30,'maxcor':5})
    objective,gradient=problem.evaluate(result.x)
    criteria=(history['relative_change'] is not None and history['relative_change']<=1e-6 and history['max_update']<=1e-4)
    stationary=bool(result.success and np.max(np.abs(gradient))*problem.n<=1e-4)
    ok=bool((criteria or stationary) and np.isfinite(objective) and objective<=initial)
    finite_candidate=bool(np.isfinite(objective) and objective<=initial)
    image=problem.image(result.x) if ok else problem.base.copy()
    diagnostic={'status':'converged' if ok else 'unconverged_unchanged','message':str(result.message),'free_sites':problem.n,'observation_sites':int(problem.obs.sum()),'prior_sites':int(problem.prior.sum()),'edge_count':problem.edge_count,'iterations':int(result.nit),'initial_objective':float(initial),'objective':float(objective) if np.isfinite(objective) else None,'gradient_max':float(np.max(np.abs(gradient))) if gradient.size else 0.,'optimizer_scaled_gradient_max':float(np.max(np.abs(gradient))*problem.n) if gradient.size else 0.,'invalid_active_count':problem.invalid_active_count,'initial_components':initial_components,'final_components':problem.last_components.copy(),'scales':{'observation':problem.ts.tolist(),'prior':calibration.prior_scale,'edge':calibration.edge_scale,'gain':calibration.gain_scale},'relative_objective_change':history['relative_change'],'max_log_update':history['max_update'],'source':calibration.source,'calibration_interpretation':'empirical composite weights; not calibrated posterior'}
    if not ok and finite_candidate:diagnostic['unconverged_candidate']=problem.image(result.x)
    return image,diagnostic
