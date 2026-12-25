"""X-Trans の 2 回目のデモザイクの近似（LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST）の切り替え：0＝厳密、1＝近似 1、
2 と未設定＝緩み低減版（既定）。Metal 版（=1 で FAST_METAL=1）は CPU 版と一致する。実 RAW を何度もデコードするので slow。"""
import os
from pathlib import Path

import numpy as np
import pytest

from test_pipeline_gate import KW, lre

XTRANS_RAW = Path(os.environ.get('V10L_TEST_XTRANS_RAW', str(Path.home() / 'Prototype/highlight-daily-20261202/inputs/raw_restore/_DSF6748.RAF')))
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not XTRANS_RAW.exists(), reason=f'saturated X-Trans RAW missing: {XTRANS_RAW}')]


def test_demosaic2_fast_switch(capfd, monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L', '1')
    out, log = {}, {}
    for mode in (None, '0', '1', '2'):
        if mode is None: monkeypatch.delenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', raising=False)
        else: monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', mode)
        with lre.imread(str(XTRANS_RAW)) as d:
            out[mode] = np.ascontiguousarray(d.postprocess(**{**KW, 'highlight_mode': 3}))
        log[mode] = capfd.readouterr().out
    assert '1-pass approximation' not in log['0']
    assert '1-pass approximation (CPU)' in log['1']
    assert '1-pass approximation with own-colour detail (CPU)' in log[None]
    np.testing.assert_array_equal(out[None], out['2'])
    assert np.isfinite(out[None]).all() and not np.array_equal(out[None], out['0'])


def test_demosaic2_fast_metal_matches_cpu(capfd, monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L', '1')
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', '1')
    out, log = {}, {}
    for metal in ('1', '0'):
        monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST_METAL', metal)
        with lre.imread(str(XTRANS_RAW)) as d:
            out[metal] = np.ascontiguousarray(d.postprocess(**{**KW, 'highlight_mode': 3, 'use_gpu_acceleration': True}))
        log[metal] = capfd.readouterr().out
    assert '1-pass approximation (CPU)' in log['0']
    if '1-pass approximation (Metal)' not in log['1']: pytest.skip('Metal unavailable')
    np.testing.assert_array_equal(out['1'], out['0'])


def test_demosaic2_fast2_adds_detail_on_cpu(capfd, monkeypatch):
    """=2 は =1 に自色の細部を足した CPU 版（FAST_METAL=1 でも CPU）。"""
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L', '1')
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST_METAL', '1')
    out, log = {}, {}
    for mode in ('1', '2'):
        monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', mode)
        with lre.imread(str(XTRANS_RAW)) as d:
            out[mode] = np.ascontiguousarray(d.postprocess(**{**KW, 'highlight_mode': 3, 'use_gpu_acceleration': True}))
        log[mode] = capfd.readouterr().out
    assert '1-pass approximation with own-colour detail (CPU)' in log['2']
    assert 'own-colour detail' not in log['1']
    assert np.isfinite(out['2']).all() and not np.array_equal(out['2'], out['1'])
