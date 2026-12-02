"""Audit unchanged cached synthetic predictions and frozen provenance."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
OUT=(_paths.SHADEWAVE / 'tests/results/shared-cfa-extrapolation');OLD=(_paths.SHADEWAVE / 'tests/results/shared-cfa-gate')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 manifest=json.loads((OUT/'manifest.json').read_text()); result=json.loads((OUT/'results.json').read_text()); intervals=json.loads((OUT/'intervals.json').read_text())
 assert sha(OUT/'manifest.json')==result['manifest_sha256']==intervals['manifest_sha256']
 assert sha(OUT/'intervals.json')==result['intervals_sha256']
 for p,h in manifest['input_and_code_sha256'].items(): assert sha(Path(p))==h
 files={}
 with np.load(OUT/'synthetic-diagnostic.npz') as out:
  for ident in manifest['synthetic_evaluation_ids']:
   p=OLD/'patches'/f'{ident}.npz'; files[str(p)]=sha(p)
   with np.load(p) as old: np.testing.assert_array_equal(out[ident+'_prediction'],old['prediction'])
 record={'script_sha256':sha(Path(__file__)),'frozen_evaluation_npz_sha256':files,'prediction_arrays_match':True,'manifest_sha256':sha(OUT/'manifest.json'),'intervals_sha256':sha(OUT/'intervals.json'),'results_sha256':sha(OUT/'results.json')}
 (OUT/'audit.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
