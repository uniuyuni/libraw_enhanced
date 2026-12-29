"""設計 3.2・10：highlight_mode の分岐（V10L のゲート）。実 RAW を使うので slow（test-full 側）。CPU のみ。
- 変更前（B1）のビルドの出力 sha256（baseline_gr_dng_b1.json、GR IIIx Plant.DNG、PV1 の引数で GPU だけ切ったもの）と比べる：
  ゲート off の mode 0,1,3 と、ゲート on の mode 0,1 はバイト一致。
- ゲートは既定で on。off は環境変数 LIBRAW_ENHANCED_V10L=0。
- ゲート on（環境変数なし）で mode 3（4 以上も同じ）は V10L を通る（飽和のある Bayer RAW。IMGP1299、無ければ skip）／
  対象外（Bayer の half_size）では復元だけ従来の recover_highlights に退避する（ログの [v10l] 行）。"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from _paths import raw

lre = pytest.importorskip('libraw_enhanced')
ROOT = Path(__file__).resolve().parents[2]
GR = ROOT / 'tests' / 'fixtures' / 'temp' / 'GR IIIx Plant.DNG'
SAT_RAW = Path(os.environ.get('V10L_TEST_RAW', str(raw('IMGP1299'))))
BASE = json.loads((Path(__file__).parent / 'baseline_gr_dng_b1.json').read_text())

# baseline の引数（cores.decode_profile の PV1）。ShadeWave 本体に依存しないよう、記録した値をここに固定してある。
KW = dict(demosaic_algorithm=lre.DemosaicAlgorithm.AMaZE, output_bps=32, use_camera_wb=True, gamma=(1.0, 1.0), half_size=False,
          defringe=True, defringe_green=True, lateral_ca_correction=True, axial_ca_correction=True,
          use_gpu_acceleration=False, output_color=lre.ColorSpace(4), preprocess=False)

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not GR.exists(), reason=f'fixture missing: {GR}')]


def _decode(path, mode, gate, capfd, **kw):
    if gate: os.environ.pop('LIBRAW_ENHANCED_V10L', None)
    else: os.environ['LIBRAW_ENHANCED_V10L'] = '0'
    try:
        with lre.imread(str(path)) as d:
            a = np.ascontiguousarray(d.postprocess(**{**KW, **kw, 'highlight_mode': mode}))
    finally:
        os.environ.pop('LIBRAW_ENHANCED_V10L', None)
    out = capfd.readouterr().out
    return a, [l for l in out.splitlines() if '[v10l]' in l]


def _sha(a): return hashlib.sha256(a.tobytes()).hexdigest()


def test_baseline_kw_matches_recorded():
    assert BASE['kw']['demosaic_algorithm'] == '10' and BASE['kw']['output_color'] == '4' and BASE['kw']['gamma'] == '(1.0, 1.0)'


@pytest.mark.parametrize('mode', [0, 1, 3])
def test_gate_off_is_bit_identical_to_b1(mode, capfd):
    a, log = _decode(GR, mode, False, capfd)
    assert log == []
    assert _sha(a) == BASE['modes'][str(mode)]['sha']


@pytest.mark.parametrize('mode', [0, 1])
def test_gate_on_modes_0_1_bit_identical_to_b1(mode, capfd):
    a, log = _decode(GR, mode, True, capfd)
    assert log == []  # mode 0・1 は V10L の判定すら通らない
    assert _sha(a) == BASE['modes'][str(mode)]['sha']


def test_gate_on_ineligible_falls_back_to_recover_highlights(capfd):
    a, log = _decode(GR, 3, True, capfd, half_size=True)
    assert any('falling back to recover_highlights' in l and 'half_size' in l for l in log), log


@pytest.mark.skipif(not SAT_RAW.exists(), reason=f'saturated Bayer RAW missing: {SAT_RAW}')
def test_gate_on_mode3_goes_through_v10l_and_off_does_not(capfd):
    on, log = _decode(SAT_RAW, 3, True, capfd)
    assert log[0].startswith('[v10l] plateau: rule=') and len(log) == 3, log
    assert log[1] == '[v10l] V10L highlight recovery enabled', log
    assert log[2].startswith('[v10l] demosaic2: ') and log[2].endswith(' tiles changed'), log
    off, log0 = _decode(SAT_RAW, 3, False, capfd)
    assert log0 == []
    assert _sha(on) != _sha(off) and np.isfinite(on).all()
    above, _ = _decode(SAT_RAW, 5, True, capfd)  # 4 以上は 3 と同じ
    assert _sha(above) == _sha(on)


@pytest.mark.skipif(not SAT_RAW.exists(), reason=f'saturated Bayer RAW missing: {SAT_RAW}')
def test_pipeline_pd_wiring_matches_ref(capfd, monkeypatch):
    """PD 配線：既定（PD）と LIBRAW_ENHANCED_V10L_PD=0 で出力が違う。デバッグ出口の V1 は自色 sat で V1≥m・有限、
    C++ のデモザイク出力 V6s を渡した ref.v10l_stage1(pd=True) の V1 と一致（相対 1e-5 超が 0.01% 以下）。"""
    from v10l import ref
    from test_cpp_stage_b1 import bad_frac
    core = lre._core
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEBUG', '1')
    # 厳密な Python 参照（ref.psync）と比べるので、post の psync も厳密にする（既定は 1/4 の近似）
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_PSYNC_FAST', '0')
    pd, _ = _decode(SAT_RAW, 3, True, capfd)
    d = core.v10l_last_debug()
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_PD', '0')
    old, _ = _decode(SAT_RAW, 3, True, capfd)
    assert not np.array_equal(pd, old)
    assert d is not None and not d['no_sat']
    V1, sat, m, label = d['V1'], d['sat'].astype(bool), d['m'], d['label']
    assert np.isfinite(V1).all()
    own = np.arange(3)[None, None, :] == label[..., None]
    sel = own & sat[..., None]
    assert sel.any() and (V1[sel] >= np.broadcast_to(m[..., None], V1.shape)[sel]).all()
    V1ref, _ = ref.v10l_stage1(m, label, d['s'], d['bn'], lambda x, st: d['V6s'], pd=True)
    assert bad_frac(V1, V1ref) <= 1e-4
