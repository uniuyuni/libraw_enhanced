"""Diagnostic: select saved no-RB only if full-frame seed count is zero."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import json,sys,shutil
from pathlib import Path
ROOT=_paths.SHADEWAVE;sys.path[:0] = [str(_paths.TOOLS_DIR), *_paths.shadewave_sys_paths()]
from evaluate_local_fill_gallery import sha
O=ROOT/'tests/results/rb-blend-support-v1'; F=ROOT/'tests/results/rb-factorial-v1';M={'sun':'_DSF3426','petals':'_DSF4124','leaves':'_DSF4124','warm_to_neutral':'warm_to_neutral','true_magenta':'true_magenta','colour_boundary':'colour_boundary','no_op':'no_op'}
def main():
 audit=O/'results.json';fact=F/'results.json';a=json.loads(audit.read_text());f=json.loads(fact.read_text());paths=[audit,fact];result={}
 for case,key in M.items():
  fallback=a['cases'][key]['global']['fallback'];variant='N' if fallback else 'B';dst=O/case/'fallback-routing';dst.mkdir(exist_ok=True)
  for series in ('pure','held'):
   for ev in (0,-4,-6):
    for label,srcvariant in [('base','B'),('routed',variant)]:
     p=F/case/f'{series}-{srcvariant}-{ev}.png';paths.append(p);shutil.copyfile(p,dst/f'{series}-{label}-{ev}.png')
  fc=f['cases'][case];result[case]={'fallback':fallback,'selected':variant,'seed_count':a['cases'][key]['global']['count_integer'],'pure_metrics':fc['metrics']['pure'][variant],'held_metrics':fc['metrics']['held'][variant],'baseline_metrics':fc['metrics']['pure']['B'],'sun_valleys':{s:fc['sun_valleys'][s+'_'+variant] for s in ('pure','held')} if case=='sun' else None,'note':'select N iff seed count zero; no-RB is saved final G-preserving baseline, held returns B core and B/N-identical support; no inference for unexamined images'}
 hashes={str(p):sha(p) for p in paths};assert all(sha(Path(p))==h for p,h in hashes.items());(O/'fallback-routing.json').write_text(json.dumps({'source_sha256':hashes,'script_sha256':sha(Path(__file__)),'cases':result},indent=2,allow_nan=False));print('fallback routing saved')
if __name__=='__main__':main()
