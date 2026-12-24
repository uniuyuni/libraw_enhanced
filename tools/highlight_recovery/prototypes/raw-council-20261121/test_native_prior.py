import sys,json,hashlib
from pathlib import Path
import numpy as np
O=Path(__file__).parent;sys.path[:0]=[str(O),str(Path.home() / 'PythonProjects/ShadeWave/scripts')]
from local_fill_native_anchor import implement_local_fill_native
from local_highlight_fill import implement_local_fill
h=32;y,x=np.mgrid[:h,:h];cfa=np.array([[0,1],[1,2]])[y%2,x%2];valid=np.ones((h,h),bool);valid[16,16]=False
base=np.full((h,h,3),.5,np.float32);before=base.copy();base[13:20,13:20,1]=.8;before[12,16,0]=-.1;original_before=before.copy();coeff=np.array([.2126,.7152,.0722])
a,b,m,info=implement_local_fill_native(base,before,valid,cfa,coeff)
assert info['components'][0]['status']=='filled' and info['components'][0]['kept_base_outer_anchor_sites']==1
assert np.isfinite(a).all() and np.array_equal(a[12,16],base[12,16]) and np.array_equal(before,original_before)
clean=base.copy();clean[13:20,13:20,1]=.5
old=implement_local_fill(base,clean,valid,cfa,coeff);new=implement_local_fill_native(base,clean,valid,cfa,coeff)
for j in (0,1):assert np.array_equal(old[j],new[j])
result={'status':'passed','single_nonpositive_before_anchor_keeps_base_anchor':True,'component_remains_filled':True,'inputs_preserved':True,'unchanged_anchor_control_exact':True,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(O/'test-native-prior.json').write_text(json.dumps(result,indent=2));print(result)
