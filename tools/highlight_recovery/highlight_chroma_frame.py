"""Bounded-memory full-resolution wrapper around the ROI colour experiment."""
import numpy as np
from highlight_chroma_field import continuous_colour

FRAME_VERSION='0.1.0'


def refine_frame(source,weight,transform,*,prior_weakening=0.,confidence_at=None,
                 tile_size=512,halo=192,out=None,progress=None):
    if prior_weakening and confidence_at is None:
        raise ValueError('Reference refinement needs RAW confidence')
    if out is None:out=source.copy()
    else:out[:]=source
    h,w=weight.shape;coeff=np.array([.2126,.7152,.0722])@transform
    tiles=0;active_pixels=0;residual=0.
    for y in range(0,h,tile_size):
        for x in range(0,w,tile_size):
            bottom,right=min(h,y+tile_size),min(w,x+tile_size)
            target=np.s_[y:bottom,x:right];rgb=source[target];strength=weight[target]
            active=(strength>0)&(strength<1)&(rgb.min(-1)>1e-6)&(rgb@coeff>1e-6)
            if not active.any():continue
            top,left=max(0,y-halo),max(0,x-halo)
            end_y,end_x=min(h,bottom+halo),min(w,right+halo)
            outer=np.s_[top:end_y,left:end_x]
            local=np.s_[y-top:bottom-top,x-left:right-left]
            confidence=confidence_at(outer) if prior_weakening else None
            result,info=continuous_colour(source[outer],weight[outer],None,confidence,transform,
                observation_strength=0.,prior_weakening=prior_weakening,fixed_mask=weight[outer]==1)
            out[target]=result[local]
            tiles+=1;active_pixels+=int(active.sum());residual=max(residual,info['relative_residual'])
        if progress:progress(min(y+tile_size,h),h)
    error=0.;fixed_changes=0;outside_changes=0
    for y in range(0,h,128):
        sl=np.s_[y:y+128];a=source[sl];b=out[sl];strength=weight[sl]
        if not np.isfinite(b).all():raise ValueError('Nonfinite full-frame colour field')
        error=max(error,float(abs((b-a)@coeff).max()))
        fixed_changes+=int(np.count_nonzero(b[strength==1]!=a[strength==1]))
        outside_changes+=int(np.count_nonzero(b[strength==0]!=a[strength==0]))
    if fixed_changes or outside_changes or error>2e-5:raise ValueError('Full-frame invariants failed')
    return out,dict(tiles=tiles,active_pixels=active_pixels,max_relative_residual=residual,
        max_y_error=error,changed_fixed=fixed_changes,changed_outside=outside_changes,
        tile_size=tile_size,halo=halo,prior_weakening=prior_weakening)
