"""CPU evidence carrier; unknown uncertainty stays unknown (prototype 0.1.2)."""
from dataclasses import dataclass,field
from typing import Optional,Literal
import numpy as np
from scipy.ndimage import correlate1d

VERSION='0.1.2'
CalibrationState=Literal['unknown','relative','empirical','sensor_calibrated']
STATES=('unknown','relative','empirical','sensor_calibrated')
@dataclass
class ObservationEvidence:
 mosaic: np.ndarray
 cfa: np.ndarray
 valid: np.ndarray
 clipped: np.ndarray
 relative_weight: np.ndarray
 variance: Optional[np.ndarray]=None
 variance_state: CalibrationState='unknown'
 recovery_extent: Optional[np.ndarray]=None
 near_clip_state: Optional[np.ndarray]=None
 slot_count: int=3
 def __post_init__(self):
  shape=self.mosaic.shape
  if self.mosaic.ndim!=2 or any(np.shape(x)!=shape for x in (self.cfa,self.valid,self.clipped,self.relative_weight)) or self.valid.dtype.kind!='b' or self.clipped.dtype.kind!='b' or self.cfa.dtype.kind not in 'iu' or self.slot_count not in (3,4) or np.any((self.cfa<0)|(self.cfa>=self.slot_count)) or np.any(self.valid & self.clipped):raise ValueError('invalid native observation arrays')
  if np.any(~np.isfinite(self.mosaic[self.valid])):raise ValueError('valid measurements must be finite')
  if self.variance_state not in STATES or (self.variance_state=='unknown' and self.variance is not None):raise ValueError('invalid variance state')
  if not np.isfinite(self.relative_weight).all() or np.any(self.relative_weight<0):raise ValueError('relative weights must be finite and nonnegative')
  if self.variance is not None and (np.shape(self.variance)!=shape or np.any(~np.isfinite(self.variance[self.valid])) or np.any(self.variance[self.valid]<=0)):raise ValueError('variance must be positive on valid sites')
  for a in (self.recovery_extent,self.near_clip_state):
   if a is not None and np.shape(a)!=shape:raise ValueError('observation fields must match')

@dataclass
class EstimateEvidence:
 support: np.ndarray
 anchors: Optional[np.ndarray]=None
 anchor_distance: Optional[np.ndarray]=None
 conditional_variance: Optional[np.ndarray]=None
 variance_factor: Optional[np.ndarray]=None
 model_discrepancy: Optional[np.ndarray]=None
 calibration_state: CalibrationState='unknown'
 def __post_init__(self):
  if self.support.ndim!=2 or self.support.dtype.kind!='b' or self.calibration_state not in STATES:raise ValueError('invalid estimate evidence')
  if self.calibration_state=='unknown' and self.conditional_variance is not None:raise ValueError('unknown cannot claim actual variance')
  if any(a is not None and np.shape(a)!=self.support.shape for a in (self.anchors,self.anchor_distance,self.conditional_variance,self.variance_factor,self.model_discrepancy)):raise ValueError('estimate fields must match')
  if self.variance_factor is not None and (np.any(~np.isfinite(self.variance_factor[self.support])) or np.any(self.variance_factor[self.support]<0)):raise ValueError('variance factor must be finite and nonnegative on support')
  if self.conditional_variance is not None and (np.any(~np.isfinite(self.conditional_variance[self.support])) or np.any(self.conditional_variance[self.support]<=0)):raise ValueError('conditional variance must be positive and finite on support')

@dataclass
class HighlightEvidence:
 observation: ObservationEvidence
 colour: EstimateEvidence
 ratio_y: EstimateEvidence
 affine_y: EstimateEvidence
 provenance: dict=field(default_factory=dict)
 scales: dict=field(default_factory=dict)
 def __post_init__(self):
  if any(e.support.shape!=self.observation.mosaic.shape for e in (self.colour,self.ratio_y,self.affine_y)):raise ValueError('evidence coordinates must match')

def measured_wb(observation,wb):
 wb=np.asarray(wb,dtype=np.float64)
 if wb.shape!=(observation.slot_count,) or not np.isfinite(wb).all():raise ValueError('WB must match the declared CFA slot count')
 gain=wb[observation.cfa]; measured=observation.mosaic*gain
 variance=None if observation.variance is None else observation.variance*gain**2
 return measured,variance

def luminance_adapter(observation,*,use_relative=False,uncalibrated_var_as_relative=False):
 """Return pre-WB RAW Y inputs for the existing three-slot consumer only."""
 if observation.slot_count!=3:raise ValueError("existing luminance consumer supports only three CFA slots")
 valid=observation.valid & ~observation.clipped
 w=observation.relative_weight if use_relative else None
 if w is not None:valid=valid & (w>0)
 variance=observation.variance
 if variance is not None and observation.variance_state!='sensor_calibrated' and not uncalibrated_var_as_relative:raise ValueError('uncalibrated variance needs explicit relative opt-in')
 if variance is None and w is None:return valid,None
 if variance is None:
  variance=np.ones(valid.shape,dtype=np.float64)
 else:variance=np.asarray(variance,dtype=np.float64)
 if w is not None:
  out=np.ones(valid.shape,dtype=np.float64);np.divide(variance,w,out=out,where=valid);variance=out
 return valid,variance

def low_frequency(observation,sigma=3,*,truncate=3.):
 """Per-colour weighted mass/n_eff; variance assumes independent input noise."""
 if sigma<=0 or truncate<=0:raise ValueError('sigma and truncate must be positive')
 radius=int(truncate*sigma+.5); x=np.arange(-radius,radius+1,dtype=float); k=np.exp(-.5*(x/sigma)**2);k/=k.sum();k2=k*k
 def filt(a,kernel):return correlate1d(correlate1d(a,kernel,axis=0,mode='constant',cval=0),kernel,axis=1,mode='constant',cval=0)
 out=[]
 for c in range(observation.slot_count):
  active=observation.valid & ~observation.clipped & (observation.cfa==c); w=np.where(active,observation.relative_weight,0.).astype(float)
  mass=filt(w,k);den=filt(w*w,k2);n=np.zeros_like(mass);np.divide(mass*mass,den,out=n,where=den>0)
  var=None
  if observation.variance is not None:
   numerator=filt(w*w*np.where(active,observation.variance,0),k2);var=np.full_like(mass,np.nan);np.divide(numerator,mass*mass,out=var,where=mass>0)
  out.append({'mass':mass,'n_eff':n,'support':mass>0,'conditional_variance':var,'variance_state':observation.variance_state,'assumptions':('fixed_weights','independent_input_noise')})
 return out
