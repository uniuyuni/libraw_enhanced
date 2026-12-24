"""LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST=1（X-Trans の 2 回目のデモザイクの近似）は、指定した時だけ使う。
Metal 版（FAST_METAL=1）は既定の CPU 版と一致する。実 RAW を何度もデコードするので slow。"""
import os
from pathlib import Path

import numpy as np
import pytest

from test_pipeline_gate import KW, lre

XTRANS_RAW = Path(os.environ.get('V10L_TEST_XTRANS_RAW', str(Path.home() / 'Prototype/highlight-daily-20261202/inputs/raw_restore/_DSF6748.RAF')))
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not XTRANS_RAW.exists(), reason=f'saturated X-Trans RAW missing: {XTRANS_RAW}')]


def test_demosaic2_fast_only_when_requested(capfd, monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L', '1')
    out = {}
    for fast in (False, True):
        if fast: monkeypatch.setenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', '1')
        else: monkeypatch.delenv('LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST', raising=False)
        with lre.imread(str(XTRANS_RAW)) as d:
            out[fast] = np.ascontiguousarray(d.postprocess(**{**KW, 'highlight_mode': 3}))
        assert ('1-pass approximation' in capfd.readouterr().out) == fast
    assert np.isfinite(out[True]).all() and not np.array_equal(out[True], out[False])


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
