"""Exact local convex-hull support, separate from statistical confidence."""
import math
import numpy as np

def enclosed(valid, radius=3):
    valid=np.asarray(valid,dtype=bool)
    if valid.ndim!=2 or radius<1: raise ValueError('invalid support geometry')
    h,w=valid.shape
    groups={}
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dy==0 and dx==0: continue
            g=math.gcd(abs(dx),abs(dy)); groups.setdefault((dy//g,dx//g),[]).append((dy,dx))
    first=np.full((h,w),np.inf); last=np.full((h,w),-np.inf); gap=np.zeros((h,w))
    for direction,offsets in sorted(groups.items(),key=lambda item:math.atan2(item[0][0],item[0][1])):
        angle=math.atan2(direction[0],direction[1]); present=np.zeros((h,w),bool)
        for dy,dx in offsets:
            y0=max(0,-dy);y1=min(h,h-dy);x0=max(0,-dx);x1=min(w,w-dx)
            present[y0:y1,x0:x1] |= valid[y0+dy:y1+dy,x0+dx:x1+dx]
        seen=np.isfinite(last); gap=np.maximum(gap,np.where(present&seen,angle-last,0.))
        first=np.where(present&~seen,angle,first);last=np.where(present,angle,last)
    seen=np.isfinite(last)
    wrap=np.full((h,w),np.inf);np.subtract(first,last,out=wrap,where=seen);wrap[seen]+=2*np.pi
    gap=np.maximum(gap,wrap)
    return valid | (seen & (gap<=np.pi+64*np.finfo(float).eps))
