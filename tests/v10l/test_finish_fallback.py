"""V10L の本処理（finish）が失敗したときは、復元だけ従来の recover_highlights に退避する（ログの [v10l] 行）。
退避後の出力は、ゲートを開けない従来経路の出力とビット一致でなければならない（LCA の推定も従来と同じ順）。
失敗は環境変数 LIBRAW_ENHANCED_V10L_FINISH_FAIL=1 で強制する。実 RAW を 2 回デコードするので slow。CPU のみ。"""
import os
from pathlib import Path

import numpy as np
import pytest

from test_pipeline_gate import KW, SAT_RAW, lre  # 引数と飽和のある Bayer RAW（無ければ skip）は pipeline_gate と同じ

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not SAT_RAW.exists(), reason=f'saturated Bayer RAW missing: {SAT_RAW}')]


def _decode(gate, fail, capfd, monkeypatch):
    monkeypatch.setenv('LIBRAW_ENHANCED_V10L', '1' if gate else '0')
    if fail: monkeypatch.setenv('LIBRAW_ENHANCED_V10L_FINISH_FAIL', '1')
    else: monkeypatch.delenv('LIBRAW_ENHANCED_V10L_FINISH_FAIL', raising=False)
    with lre.imread(str(SAT_RAW)) as d:
        a = np.ascontiguousarray(d.postprocess(**{**KW, 'highlight_mode': 3}))
    return a, [l for l in capfd.readouterr().out.splitlines() if '[v10l]' in l]


def test_finish_failure_falls_back_to_the_old_recovery_bit_identically(capfd, monkeypatch):
    old, log0 = _decode(False, False, capfd, monkeypatch)
    assert log0 == []
    fb, log = _decode(True, True, capfd, monkeypatch)  # 例外にならない
    assert any('falling back to recover_highlights' in l and 'finish failed' in l for l in log), log
    assert np.isfinite(fb).all()
    assert np.array_equal(fb.view(np.uint32), old.view(np.uint32))
