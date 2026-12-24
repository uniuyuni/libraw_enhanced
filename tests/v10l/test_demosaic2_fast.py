"""LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST=1（X-Trans の 2 回目のデモザイクの近似）は、指定した時だけ使う。
実 RAW を 2 回デコードするので slow。CPU のみ。"""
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
