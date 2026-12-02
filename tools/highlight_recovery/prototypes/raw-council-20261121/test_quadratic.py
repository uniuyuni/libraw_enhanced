import numpy as np
from predictive_fit_quadratic import fit
h=w=21;yy,xx=np.indices((h,w));cfa=(yy%2)*2+(xx%2);sample=(xx+yy)%2==0
surfaces={'quadratic':2+.01*xx+.02*yy+.001*xx*xx+.0004*xx*yy+.0008*yy*yy,'ridge':2+.02*xx+.35*np.exp(-((xx-10)/.8)**2)}
checks=[]
for name,im in surfaces.items():
 _,sup,score,info=fit(im,sample)
 for cy,cx in ((8,8),(10,10),(12,12)):
  assert sup[cy,cx];points=[];vals=[]
  for dy in range(-3,4):
   for dx in range(-3,4):
    if sample[cy+dy,cx+dx]:
     x=dx/3;y=dy/3;points.append([1,x,y,x*x,x*y,y*y]);vals.append(im[cy+dy,cx+dx])
  X=np.array(points);v=np.array(vals);p=0.
  for i in range(len(v)):
   take=np.arange(len(v))!=i;beta,_,rank,_=np.linalg.lstsq(X[take],v[take],rcond=None);assert rank==6;p+=(v[i]-X[i]@beta)**2
  assert np.isclose(info['press'][cy,cx],p,rtol=1e-8,atol=1e-21),(name,cy,cx,info['press'][cy,cx],p);checks.append((name,cy,cx,p))
flat=np.ones((h,w))*2;_,sup,score,info=fit(flat,sample);cy=cx=10;scale=max(info['count'][cy,cx]*flat[cy,cx]**2,np.finfo(float).tiny);flatflag=(abs(info['sst'][cy,cx])<=64*np.finfo(float).eps*scale) and (info['press'][cy,cx]<=64*np.finfo(float).eps*scale);assert sup[cy,cx] and flatflag and score[cy,cx]==0
sparse=np.zeros((11,11),bool);cy=cx=5
for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,0)]:sparse[cy+dy,cx+dx]=True
_,sup,_,info=fit(np.ones((11,11)),sparse);assert info['geometric_supported'][cy,cx] and not sup[cy,cx] and np.isinf(info['press'][cy,cx])
print('PASS literal LOO',checks,'flat is flagged rather than interpreted as texture; singular LOO falls back')
