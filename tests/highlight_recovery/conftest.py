"""ハイライト復元研究コード（tools/highlight_recovery）のテスト設定。

- tools/highlight_recovery を import 先に足す（研究コードは同階層のモジュールを素の名前で import する）。
- このディレクトリのテストすべてに marker ``highlight_research`` を付ける。
- ShadeWave 本体（cores）が要るテストはモジュール先頭で、ShadeWave のデータが要るテストは
  ``ShadeWaveRequired`` を捕まえて skip する（SHADEWAVE_ROOT 未設定時）。
"""
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

REPO_ROOT = TOOLS_DIR.parents[1]


def _prefer_real_package():
    """リポジトリ直下の __init__.py（同梱用の薄い再輸出）を実体のパッケージに差し替える。

    rootdir に __init__.py があるため pytest は親の external/ を import 先に足し、
    ``libraw_enhanced`` がその薄い層に解決される。すると ``libraw_enhanced.high_level_api``
    などのサブモジュールが見えない。既に読み込まれた実体を同じ名前で引けるよう別名を張る
    （拡張モジュールを二重に読み込まない）。
    """
    shim = sys.modules.get('libraw_enhanced')
    if shim is None or Path(getattr(shim, '__file__', '') or '').resolve() != REPO_ROOT / '__init__.py':
        return
    prefix = 'libraw_enhanced.libraw_enhanced'
    for name, module in list(sys.modules.items()):
        if name == prefix or name.startswith(prefix + '.'):
            sys.modules['libraw_enhanced' + name[len(prefix):]] = module


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    # pytest は rootdir の Package の setup で薄い層を読み直すので、実行の直前に差し替える。
    _prefer_real_package()


def pytest_configure(config):
    # pytest.ini の見出しが [tool:pytest] のため ini の markers が読まれない。ここでも登録する。
    config.addinivalue_line('markers', 'highlight_research: ハイライト復元の研究コード（tools/highlight_recovery）のテスト')


def pytest_collection_modifyitems(config, items):
    here = Path(__file__).resolve().parent
    for item in items:
        if here in Path(str(item.fspath)).resolve().parents:
            item.add_marker(pytest.mark.highlight_research)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """SHADEWAVE_ROOT が無いために止まったテスト（ShadeWave の tests/results を読むもの）は skip 扱いにする。"""
    outcome = yield
    report = outcome.get_result()
    from _paths import ShadeWaveRequired
    if call.excinfo is not None and call.excinfo.errisinstance(ShadeWaveRequired):
        report.outcome = 'skipped'
        report.longrepr = (str(item.path), item.location[1] or 0,
                           'Skipped: SHADEWAVE_ROOT が未設定（ShadeWave のデータが要る）')
