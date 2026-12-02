import sys,json,hashlib
from pathlib import Path
import numpy as np
R=Path('/Users/uniuyuni/PythonProjects/ShadeWave');sys.path.insert(0,str(R/'scripts'));from evaluate_highlight_recovery import old_helpers
legacy=old_helpers()[1]

def stream(raw,cfa,black,white,rows=97):
 H,W=raw.shape;tile=legacy.TILE;th=(H+tile-1)//tile;tw=(W+tile-1)//tile;top=int(white);span=max(int(legacy.TOP_RANGE*(white-black)),1);counts=np.zeros((3,span+1),dtype=np.int64)
 for y in range(0,H,rows):
  x=raw[y:y+rows].astype(np.int64);c=cfa[y:y+rows]
  for k in range(3):
   diff=np.clip(top-x[c==k],0,span+5);counts[k]+=np.bincount(diff,minlength=span+6)[:span+1]
 peaks={}
 for k in range(3):
  cnt=counts[k];flag=np.zeros(span+1,bool)
  for _ in range(8):
   added=False
   for i in range(span+1):
    if flag[i] or cnt[i]<legacy.MIN_PEAK:continue
    lo=max(0,i-legacy.WIN);hi=min(span+1,i+legacy.WIN+1);sel=~flag[lo:hi];sel[i-lo]=False;base=cnt[lo:hi][sel].mean() if sel.any() else 0.
    if cnt[i]>legacy.PEAK_RATIO*max(base,1.):flag[i]=True;added=True
   if not added:break
  peaks[k]=[top-i for i in np.nonzero(flag)[0]]
 # Only peak counts per tile, counted in bounded strips aligned to tiles.
 levels=np.full((3,th,tw),np.inf)
 for k in range(3):
  for p in sorted(peaks[k],reverse=True):
   for ty in range(th):
    y=ty*tile;x=raw[y:y+tile];c=cfa[y:y+tile];ys,xs=np.nonzero((c==k)&(x==p));n=np.bincount(xs//tile,minlength=tw);levels[k,ty]=np.where(n>=legacy.MIN_TILE,p,levels[k,ty])
 for k in range(3):
  a=levels[k].copy();pad=np.pad(a,1,constant_values=np.inf);levels[k]=np.minimum.reduce([pad[dy:dy+th,dx:dx+tw] for dy in range(3) for dx in range(3)])
 def chunks():
  for y in range(0,H,rows):
   rr=raw[y:y+rows];cc=cfa[y:y+rows];ty=np.arange(y,y+rr.shape[0])[:,None]//tile;tx=np.arange(W)[None,:]//tile;out=np.zeros(rr.shape,bool)
   for k in range(3):
    if peaks[k]:out|=(cc==k)&((rr>=levels[k,ty,tx])|np.isin(rr,peaks[k]))
   yield y,out
 return peaks,levels,chunks

def check(raw,cfa,black,white,rows):
 ref,lv,peaks=legacy.clip_map(raw,cfa,black,white);p,l,chunks=stream(raw,cfa,black,white,rows);diff=0
 for y,out in chunks():diff+=int(np.count_nonzero(out!=ref[y:y+len(out)]))
 assert peaks==p and np.array_equal(lv,l) and diff==0
 return {'peak_equal':True,'tile_level_exact':True,'clipped_map_exact':True,'peak_counts':[len(p[k]) for k in range(3)],'clipped':int(ref.sum()),'chunk_rows':rows}
if __name__ == '__main__':
 rng=np.random.default_rng(20261123);cases={}
 for shape in ((61,77),(259,391),(512,277)):
  h,w=shape;yy,xx=np.indices(shape);cfa=np.array([[0,1],[1,2]],np.uint8)[yy%2,xx%2];raw=rng.integers(20,1025,shape,dtype=np.uint16);raw[(xx-120)**2+(yy-125)**2<55**2]=1022;raw[(yy%17==0)&(xx%3==0)]=1025
  for rows in (37,128,173):cases[f'{h}x{w}_chunk{rows}']=check(raw,cfa,64,1023,rows)
 Path(sys.argv[1]).write_text(json.dumps({'method':'Two passes: row-stripe exact per-colour near-white histogram, then 128px tile peak counts and 3x3 tile minima; clipped output generated row-stripe. Input arrays are assumed supplied; this prototype does not claim chunked decoder I/O.','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':cases},indent=2)+'\n')
