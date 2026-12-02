"""Single-objective experimental highlight boundary solver, CPU float64 only."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

VERSION = '0.5.0'


@dataclass(frozen=True)
class Calibration:
    observation_scale: np.ndarray  # WB-adjusted RAW units, three CFA colours
    prior_scale: float  # empirical joint log-colour/log-gain scale
    edge_scale: float  # log-colour difference
    gain_scale: float  # dimensionless log gain
    source: str


def _gaussian(a):
    return gaussian_filter(a, sigma=3., truncate=3., mode='constant', cval=0.)


class BilinearGrid:
    """3px sensor-anchored bilinear interpolation and exact scatter adjoint."""
    def __init__(self, shape, raw_origin):
        if (not isinstance(raw_origin, (tuple, list)) or len(raw_origin) != 2 or
                any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0 for v in raw_origin)):
            raise ValueError('raw_origin must be the nonnegative sensor (top,left)')
        self.origin = tuple(map(int, raw_origin))
        self.axes = []
        for length, start in zip(shape, self.origin):
            coord = (np.arange(length, dtype=np.float64)+start)/3.
            first = start//3
            lower = np.floor(coord).astype(np.int64)-first
            fraction = coord-np.floor(coord)
            self.axes.append((lower, fraction))
        self.shape = tuple(int(a[0][-1])+2 for a in self.axes)
        self.size = int(np.prod(self.shape))

    def forward(self, coefficients):
        c = np.asarray(coefficients, dtype=np.float64).reshape(self.shape)
        iy, fy = self.axes[0]; ix, fx = self.axes[1]
        return ((1-fy[:,None])*(1-fx[None,:])*c[iy[:,None],ix[None,:]] +
                fy[:,None]*(1-fx[None,:])*c[iy[:,None]+1,ix[None,:]] +
                (1-fy[:,None])*fx[None,:]*c[iy[:,None],ix[None,:]+1] +
                fy[:,None]*fx[None,:]*c[iy[:,None]+1,ix[None,:]+1])

    def adjoint(self, image):
        values=np.asarray(image,dtype=np.float64)
        expected=(len(self.axes[0][0]),len(self.axes[1][0]))
        if values.shape!=expected:raise ValueError('image does not match grid')
        iy,fy=self.axes[0];ix,fx=self.axes[1];out=np.zeros(self.shape,dtype=np.float64)
        for dy,wy in ((0,1-fy),(1,fy)):
            for dx,wx in ((0,1-fx),(1,fx)):
                np.add.at(out,(iy[:,None]+dy,ix[None,:]+dx),values*wy[:,None]*wx[None,:])
        return out.ravel()


class OrthonormalGainBasis:
    """Separable numerical-range basis of Gaussian after 3px bilinear grid."""
    def __init__(self, grid):
        self.axes=[]
        for axis, (lower, fraction) in enumerate(grid.axes):
            n=len(lower);B=np.zeros((n,grid.shape[axis]),dtype=np.float64)
            row=np.arange(n);B[row,lower]+=1-fraction;B[row,lower+1]+=fraction
            S=gaussian_filter1d(B,sigma=3.,truncate=3.,axis=0,mode='constant',cval=0.)
            U,s,_=np.linalg.svd(S,full_matrices=False)
            tolerance=max(S.shape)*np.finfo(np.float64).eps*s[0]
            rank=int(np.count_nonzero(s>tolerance))
            if not rank:raise ValueError('gain basis has zero numerical rank')
            self.axes.append({'U':U[:,:rank], 'singular_values':s, 'tolerance':float(tolerance), 'rank':rank})
        self.shape=(self.axes[0]['rank'],self.axes[1]['rank'])
        self.size=self.shape[0]*self.shape[1]
    def forward(self,coefficients):
        c=np.asarray(coefficients,dtype=np.float64).reshape(self.shape)
        return self.axes[0]['U']@c@self.axes[1]['U'].T
    def adjoint(self,image):
        a=np.asarray(image,dtype=np.float64)
        expected=(self.axes[0]['U'].shape[0],self.axes[1]['U'].shape[0])
        if a.shape!=expected:raise ValueError('image does not match gain basis')
        return (self.axes[0]['U'].T@a@self.axes[1]['U']).ravel()


class JointProblem:
    """Fixed latent domain and objective; evaluate returns E, analytic gradient."""
    def __init__(self, base_rgb, y_coeff, mosaic, cfa, valid, wb, q, target_y,
                 active, core, gain_weight, safe_anchor, calibration, *, prior_support=None, core_mode='fixed', raw_origin=None):
        self.base=np.asarray(base_rgb,dtype=np.float64); self.l=np.asarray(y_coeff,dtype=np.float64)
        self.m=np.asarray(mosaic,dtype=np.float64); self.cfa=np.asarray(cfa); self.valid=np.asarray(valid)
        self.wb=np.asarray(wb,dtype=np.float64); self.q=np.asarray(q,dtype=np.float64)
        self.ty=np.asarray(target_y,dtype=np.float64); self.active=np.asarray(active);self.core=np.asarray(core)
        self.W=np.asarray(gain_weight,dtype=np.float64);self.safe=np.asarray(safe_anchor)
        if self.base.ndim!=3 or self.base.shape[-1]!=3: raise ValueError('base RGB must be HxWx3')
        shape=self.base.shape[:2]; self.shape=shape; self.grid=BilinearGrid(shape,raw_origin); self.basis=OrthonormalGainBasis(self.grid)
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
        if core_mode not in ('fixed','free'):raise ValueError('core_mode must be fixed or free')
        if core_mode=='free' and prior_support is None:raise ValueError('core free mode requires explicit prior_support')
        self.core_mode=core_mode
        self.baseok=baseok
        requested=self.active & (~self.core if core_mode=='fixed' else np.ones(shape,bool))
        self.invalid_active_count=int((requested & ~baseok).sum())
        self.free=requested & baseok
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
        return np.concatenate((self.z0[self.free].ravel(),np.zeros(self.basis.size)))

    def evaluate(self, variables):
        if not self.n:return 0.,np.zeros(0)
        variables=np.asarray(variables,dtype=np.float64)
        if variables.shape!=(2*self.n+self.basis.size,) or not np.isfinite(variables).all():return np.inf,np.zeros(2*self.n+self.basis.size)
        z=self.z0.copy();z[self.free]=variables[:2*self.n].reshape(-1,2)
        h=self.basis.forward(variables[2*self.n:])
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            u=np.stack((np.exp(z[...,0]),np.ones(self.shape),np.exp(z[...,1])),axis=-1);den=u@self.l
            g=self.W*h; safe_den=np.where(self.free,den,1.);safe_y=np.where(self.free,self.y0,0.);scale=safe_y*np.exp(g)/safe_den;x=u*scale[...,None]
        if (np.any(~np.isfinite(x[self.free])) or np.any(den[self.free]<=0) or np.any(~np.isfinite(g[self.free]))):return np.inf,np.zeros(2*self.n+self.basis.size)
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
        parts['gain']=float(np.sum(g[self.free]**2)/(self.n*self.cal.gain_scale**2));energy+=parts['gain']
        self.last_components=parts
        gg[self.free]+=2*g[self.free]/(self.n*self.cal.gain_scale**2)
        gh+=self.W*gg
        gradient=np.concatenate((gz[self.free].ravel(),self.basis.adjoint(gh)))
        return energy,gradient

    def image(self, variables):
        z=self.z0.copy();z[self.free]=variables[:2*self.n].reshape(-1,2);h=self.basis.forward(variables[2*self.n:])
        u=np.stack((np.exp(z[...,0]),np.ones(self.shape),np.exp(z[...,1])),axis=-1);g=self.W*h;den=u@self.l
        result=self.base.copy();safe_den=np.where(self.free,den,1.);safe_y=np.where(self.free,self.y0,0.);result[self.free]=(u*(safe_y*np.exp(g)/safe_den)[...,None])[self.free]
        return result


def colour_quadratic_solution(problem):
    """Minimize prior/edge colour quadratic, retaining unanchored components."""
    n=problem.n
    if not n:return problem.z0.copy(),{'anchored_components':0,'unanchored_components':0,'relative_residual':None}
    index=np.full(problem.shape,-1,dtype=np.int64);index[problem.free]=np.arange(n)
    diagonal=np.zeros(n);rhs=np.zeros((n,2));anchored=np.zeros(n,bool)
    if problem.prior.any():
        ids=index[problem.prior];weight=1./(int(problem.prior.sum())*problem.cal.prior_scale**2)
        diagonal[ids]+=weight;rhs[ids]+=weight*problem.zq[problem.prior];anchored[ids]=True
    rows=[];cols=[];vals=[]
    if problem.edge_count:
        weight=1./(problem.edge_count*problem.cal.edge_scale**2)
        for a,b,mask,reference in problem.edges:
            ia=index[a][mask];ib=index[b][mask];ref=reference[mask]
            both=(ia>=0)&(ib>=0);only_a=(ia>=0)&(ib<0);only_b=(ia<0)&(ib>=0)
            x=ia[both];y=ib[both];d=ref[both]
            np.add.at(diagonal,x,weight);np.add.at(diagonal,y,weight)
            np.add.at(rhs,x,weight*d);np.add.at(rhs,y,-weight*d)
            rows.extend((x,y));cols.extend((y,x));vals.extend((np.full(len(x),-weight),np.full(len(y),-weight)))
            x=ia[only_a];np.add.at(diagonal,x,weight);np.add.at(rhs,x,weight*(problem.z0[b][mask][only_a]+ref[only_a]));anchored[x]=True
            y=ib[only_b];np.add.at(diagonal,y,weight);np.add.at(rhs,y,weight*(problem.z0[a][mask][only_b]-ref[only_b]));anchored[y]=True
    rows.append(np.arange(n));cols.append(np.arange(n));vals.append(diagonal)
    matrix=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    count,labels=connected_components(matrix,directed=False);has_anchor=np.zeros(count,bool);has_anchor[labels[anchored]]=True
    use=has_anchor[labels];solution=problem.z0[problem.free].copy();residual=None
    if use.any():
        sub=matrix[use][:,use];target=rhs[use]
        try:
            value=np.asarray(spsolve(sub,target)).reshape(-1,2)
            if not np.isfinite(value).all():raise ValueError('non-finite sparse solution')
            solution[use]=value
            residual=float(np.linalg.norm(sub@value-target)/max(np.linalg.norm(target),1e-30))
        except (ValueError,RuntimeError):
            return problem.z0.copy(),{'anchored_components':int(has_anchor.sum()),'unanchored_components':int((~has_anchor).sum()),'relative_residual':None,'status':'failed'}
    z=problem.z0.copy();z[problem.free]=solution
    return z,{'anchored_components':int(has_anchor.sum()),'unanchored_components':int((~has_anchor).sum()),'relative_residual':residual,'status':'solved'}


def choose_warm_start(problem, base, colour):
    """Accept only a finite full-objective decrease along the colour step."""
    initial,_=problem.evaluate(base);candidate=base.copy();candidate[:2*problem.n]=colour[problem.free].ravel()
    delta=candidate-base; trial_value,_=problem.evaluate(candidate)
    for i in range(9):
        step=2.**(-i); trial=base+step*delta; value,_=problem.evaluate(trial)
        if np.isfinite(value) and value<initial:
            return trial,{'accepted':True,'step':step,'base_objective':float(initial),'quadratic_candidate_objective':float(trial_value) if np.isfinite(trial_value) else None,'warm_objective':float(value)}
    return base.copy(),{'accepted':False,'step':0.,'base_objective':float(initial),'quadratic_candidate_objective':float(trial_value) if np.isfinite(trial_value) else None,'warm_objective':float(initial)}


def solve(base_rgb, y_coeff, mosaic, cfa, valid, wb, q, target_y, active, core,
          gain_weight, safe_anchor, calibration, *, prior_support=None, core_mode='fixed', raw_origin=None, maxiter=30):
    problem=JointProblem(base_rgb,y_coeff,mosaic,cfa,valid,wb,q,target_y,active,core,gain_weight,safe_anchor,calibration,prior_support=prior_support,core_mode=core_mode,raw_origin=raw_origin)
    if not problem.n:return problem.base.copy(),{'status':'no_op','free_sites':0,'source':calibration.source}
    baseline=problem.initial();base_initial,_=problem.evaluate(baseline);initial_components=problem.last_components.copy()
    colour,linear_info=colour_quadratic_solution(problem)
    start,warm_info=choose_warm_start(problem,baseline,colour)
    initial,_=problem.evaluate(start)
    warm_info['linear']=linear_info
    history={'previous':start.copy(),'objective':initial,'relative_change':None,'max_update':None,'max_actual_g_update':None,'max_coefficient_update':None}
    def callback(current):
        value,_=problem.evaluate(current)
        history['relative_change']=abs(history['objective']-value)/max(abs(history['objective']),1e-12)
        delta=current-history['previous']
        change=delta[2*problem.n:]
        history['max_coefficient_update']=float(np.max(np.abs(change)))
        history['max_actual_g_update']=float(np.max(np.abs(problem.W*problem.basis.forward(change))))
        z_update=float(np.max(np.abs(delta[:2*problem.n])))
        history['max_update']=max(z_update,history['max_actual_g_update'])
        history['previous']=current.copy();history['objective']=value
        if history['relative_change']<=1e-6 and history['max_update']<=1e-4: raise StopIteration
    def scaled_objective(v):
        value,gradient=problem.evaluate(v)
        return value*problem.n,gradient*problem.n
    result=minimize(scaled_objective,start,jac=True,method='L-BFGS-B',callback=callback,
                    options={'maxiter':maxiter,'ftol':1e-14,'gtol':1e-4,'maxls':30,'maxcor':20})
    objective,gradient=problem.evaluate(result.x)
    criteria=(history['relative_change'] is not None and history['relative_change']<=1e-6 and history['max_update']<=1e-4)
    stationary=bool(result.success and np.max(np.abs(gradient))*problem.n<=1e-4)
    ok=bool((criteria or stationary) and np.isfinite(objective) and objective<=base_initial)
    finite_candidate=bool(np.isfinite(objective) and objective<=base_initial)
    image=problem.image(result.x) if ok else problem.base.copy()
    diagnostic={'status':'converged' if ok else 'unconverged_unchanged','message':str(result.message),'free_sites':problem.n,'observation_sites':int(problem.obs.sum()),'prior_sites':int(problem.prior.sum()),'edge_count':problem.edge_count,'core_mode':core_mode,'free_core_sites':int((problem.free & problem.core).sum()),'iterations':int(result.nit),'initial_objective':float(base_initial),'warm_start_objective':float(initial),'warm_start':warm_info,'objective':float(objective) if np.isfinite(objective) else None,'gradient_max':float(np.max(np.abs(gradient))) if gradient.size else 0.,'optimizer_scaled_gradient_max':float(np.max(np.abs(gradient))*problem.n) if gradient.size else 0.,'invalid_active_count':problem.invalid_active_count,'initial_components':initial_components,'final_components':problem.last_components.copy(),'scales':{'observation':problem.ts.tolist(),'prior':calibration.prior_scale,'edge':calibration.edge_scale,'gain':calibration.gain_scale},'relative_objective_change':history['relative_change'],'max_log_update':history['max_update'],'max_actual_g_update':history['max_actual_g_update'],'grid_spacing_sensor_pixels':3,'raw_origin':list(problem.grid.origin),'coarse_nodes':problem.grid.size,'gain_basis_shape':list(problem.basis.shape),'gain_basis_tolerances':[a['tolerance'] for a in problem.basis.axes],'gain_basis_excluded_ranks':[problem.grid.shape[i]-a['rank'] for i,a in enumerate(problem.basis.axes)],'max_coefficient_update':history['max_coefficient_update'],'source':calibration.source,'calibration_interpretation':'empirical composite weights; not calibrated posterior'}
    if not ok and finite_candidate:diagnostic['unconverged_candidate']=problem.image(result.x)
    return image,diagnostic
