"""Export existing sun evidence and exercise the unchanged RAW-Y consumer."""
import _paths  # 移管: ShadeWave とデータの場所 (tools/highlight_recovery/_paths.py)
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from highlight_evidence import ObservationEvidence,EstimateEvidence,HighlightEvidence,luminance_adapter,low_frequency,VERSION
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance

BASE=Path('/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/raw-luminance-affine')
PROBE=BASE/'real-inputs-center/_DSF3426.npz'; YDATA=BASE/'real-center/_DSF3426/linear.npz'; CANDIDATE=(_paths.SHADEWAVE / 'tests/results/sun-no-rb-comparison/linear.npz');OUT=(_paths.SHADEWAVE / 'tests/results/highlight-evidence-v2')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=False);paths=(PROBE,YDATA,CANDIDATE,Path(__file__),Path('scripts/highlight_evidence.py'));hashes={str(p):sha(p) for p in paths}
 with np.load(PROBE) as f: d={k:f[k].copy() for k in f.files}
 with np.load(YDATA) as f: prior={k:f[k].copy() for k in f.files}
 with np.load(CANDIDATE) as f: old={k:f[k].copy() for k in ('mosaic','cfa','valid','weight','core','old_colour')}
 for key in ('mosaic','cfa','valid'):
  assert np.array_equal(d[key],prior[key]) and np.array_equal(d[key],old[key])
 valid=d['valid'];cfa=d['cfa'];m=d['mosaic'];obs=ObservationEvidence(m,cfa,valid,~valid,valid.astype(np.float32),recovery_extent=old['weight'])
 colour=EstimateEvidence(np.isfinite(prior['q_distance']),anchors=prior['q_anchors'],anchor_distance=prior['q_distance'])
 ratio=EstimateEvidence(prior['ratio_support'],variance_factor=prior['ratio_variance_factor']);affine=EstimateEvidence(prior['affine_support'],anchors=prior['affine_anchors'],anchor_distance=prior['affine_distance'],variance_factor=prior['affine_variance_factor'])
 bundle=HighlightEvidence(obs,colour,ratio,affine,provenance={'coordinate':'native crop','mosaic_units':'black-subtracted pre-WB normalized RAW','variance_units':'pre-WB RAW squared','wb':d['wb'].tolist(),'transform':d['transform'].tolist(),'source_sha256':hashes,'box':d['box'].tolist(),'flip':int(d['flip']),'maximum':float(d['maximum']),'black_levels':d['black_levels'].tolist(),'source':str(d['source']),'data_roles':{'observation':'one measured CFA component','colour_anchors':'locally estimated RGB, not three measurements','colour_field_and_y':'model inferred','core_rgb':'held display prior','probability':'unknown'}})
 q,anchors,distance,_,info=estimate_colour(m,cfa,valid,d['coeff']); assert info['available'] and np.array_equal(anchors,prior['q_anchors']) and np.array_equal(distance,prior['q_distance'])
 direct,ds,dd=reconstruct_luminance(m,cfa,valid,q,d['coeff']);av,variance=luminance_adapter(bundle.observation);adapt,ass,ad=reconstruct_luminance(m,cfa,av,q,d['coeff'],noise_variance=variance)
 assert variance is None and np.array_equal(direct,adapt,equal_nan=True) and np.array_equal(ds,ass) and np.array_equal(dd['intercept_variance_factor'],ad['intercept_variance_factor'],equal_nan=True)
 support=ds & prior['ratio_support'];diff=np.abs(direct[support]-prior['ratio'][support]);maxdiff=float(diff.max()) if diff.size else None
 # Single consumer is diagnostic only; selected saved RGB remains source data, untouched.
 scale=low_frequency(bundle.observation);bundle.scales={'low3':{'sigma':3,'kernel_size':19,'variance_state':'unknown','assumptions':['fixed_weights','independent_input_noise']}};arrays={'mosaic':m,'cfa':cfa,'valid':valid,'clipped':~valid,'below_black':m<=0,'relative_weight_unit_proxy':obs.relative_weight,'recovery_extent':obs.recovery_extent,'colour_support':colour.support,'colour_anchors':colour.anchors,'colour_anchor_distance':colour.anchor_distance,'ratio_support':ratio.support,'ratio_unit_noise_variance_factor':ratio.variance_factor,'affine_support':affine.support,'affine_anchors':affine.anchors,'affine_anchor_distance':affine.anchor_distance,'affine_unit_noise_variance_factor':affine.variance_factor,'ratio_y_adapter':adapt,'core':old['core']}
 for c in range(3):
  for k in ('mass','n_eff','support'):arrays[f'low3_{c}_{k}']=scale[c][k]
 np.savez_compressed(OUT/'evidence.npz',**arrays)
 record={'version':VERSION,'source_sha256':hashes,'provenance':bundle.provenance,'scales':bundle.scales,'unknowns':{'observation_noise_variance':None,'colour_conditional_variance':None,'ratio_actual_conditional_variance':None,'affine_actual_conditional_variance':None,'near_clip_state':None,'colour_model_discrepancy':None},'calibration_states':{'observation':'unknown','colour':'unknown','ratio':'unknown','affine':'unknown'},'semantics':{'relative_weight':'unit proxy on valid observed CFA; not measured confidence','recovery_extent':'existing application geometry; grows towards saturation, not observation precision','factor':'unit-noise conditional factor; q/A/B/model errors omitted, not actual variance','low3':'sigma=3, truncate=3 pixels; effective sample size assumes fixed weights; optional propagated variance assumes independent input noise','clip':'invalid mask from supplied probe, not sensor response correction'},'reproduction':{'adapter_vs_direct_exact':True,'saved_ratio_common_support_count':int(support.sum()),'saved_ratio_max_abs_difference':maxdiff,'saved_support_exact':bool(np.array_equal(ds,prior['ratio_support'])),'saved_anchor_exact':True,'source_rgb_file_hash_unchanged':True},'counts':{'total':int(valid.size),'valid':int(valid.sum()),'clipped':int((~valid).sum()),'below_black':int((m<=0).sum()),'colour_anchor':int(colour.anchors.sum()),'colour_supported':int(colour.support.sum()),'ratio_support':int(ratio.support.sum()),'affine_support':int(affine.support.sum()),'core':int(old['core'].sum())}}
 if hashes!={str(p):sha(p) for p in paths}:raise RuntimeError('source changed')
 (OUT/'metadata.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False))
 make_viewer(arrays,int(d['flip']))

def display_crop(img,flip):
 if flip==5: img=np.rot90(img,1)
 elif flip==3: img=np.rot90(img,2)
 elif flip==6: img=np.rot90(img,3)
 return img[2400:3000,0:192]

def make_viewer(a,flip):
 # Native 192×3600 crop; maps are diagnostics, not calibrated confidence.
 maps={'observation':(np.where(a['valid'],255,0)).astype(np.uint8),'anchors':(a['colour_anchors']*255).astype(np.uint8),'ratio':(a['ratio_support']*255).astype(np.uint8),'affine':(a['affine_support']*255).astype(np.uint8),'distance':np.uint8(np.clip(a['colour_anchor_distance']/64,0,1)*255)}
 for name,img in maps.items():Image.fromarray(display_crop(img,flip)).save(OUT/f'{name}.png')
 (OUT/'index.html').write_text('''<!doctype html><html lang="ja"><meta charset="utf-8"><title>ハイライト証拠の内訳</title><style>body{background:#222;color:#eee;font:15px system-ui}img{width:384px;image-rendering:pixelated}.grid{display:flex;gap:10px;flex-wrap:wrap}</style><h1>観測と推定支持の診断</h1><p>太陽の固定CFA切り出し。白＝有効／支持あり。距離だけは白ほどアンカーから遠い（64px以上は白）。センサーノイズ分散、qの不確かさ、実際のY分散はいずれも未知です。単位重みは計算上の代理で信頼度ではありません。適用範囲は観測精度ではありません。</p><div class="grid"><div>観測有効<br><img src="observation.png"></div><div>色アンカー<br><img src="anchors.png"></div><div>ratio Y支持<br><img src="ratio.png"></div><div>affine Y支持<br><img src="affine.png"></div><div>色アンカー距離<br><img src="distance.png"></div></div></html>''')
if __name__=='__main__':main()
