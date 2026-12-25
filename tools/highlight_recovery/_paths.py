"""ハイライト復元研究ツールの場所の解決（2026-12-02 ShadeWave から移管）。

- ``SHADEWAVE_ROOT``: ShadeWave 本体（cores・effects など）と ShadeWave の
  ``tests/results`` を使うツールだけが参照する。未設定なら ``require_shadewave``
  が明示的なエラーで止める。
- ``LRE_HIGHLIGHT_DATA``: repo 外のデータルート。既定は
  ``~/ResearchData/libraw_enhanced/highlight-recovery/``。
- 入力 RAW は ``RAW_ROOT``（``inputs_raw/``）に集めてあり、``raw(名前)`` で ``raw-index.json`` を引く。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
DATA_ROOT = Path(os.environ.get(
    'LRE_HIGHLIGHT_DATA',
    str(Path.home() / 'ResearchData' / 'libraw_enhanced' / 'highlight-recovery'))).expanduser()
RAW_ROOT = DATA_ROOT / 'inputs_raw'
# テストが読む ShadeWave tests/results の写し
SHADEWAVE_BASELINES = DATA_ROOT / 'baselines' / 'shadewave_results'


def raw_index() -> dict:
    """``raw-index.json``：名前 → path（RAW_ROOT からの相対）・sha256・camera・role・source。無ければ空。"""
    index = RAW_ROOT / 'raw-index.json'
    return json.loads(index.read_text()) if index.exists() else {}


def raw(name: str) -> Path:
    """名前の RAW のパス。索引が無い環境では存在しないパスを返す（テストは skip する）。"""
    index = raw_index()
    return RAW_ROOT / (index[name]['path'] if index else name)


class ShadeWaveRequired(RuntimeError):
    """SHADEWAVE_ROOT が必要なツールを、それなしで使った時のエラー。"""


def shadewave_root(required: bool = False) -> Path | None:
    value = os.environ.get('SHADEWAVE_ROOT')
    if not value:
        if required:
            raise ShadeWaveRequired(
                'このツールは ShadeWave 本体または ShadeWave の tests/results を使う。'
                '環境変数 SHADEWAVE_ROOT に ShadeWave のルートを設定して実行すること。')
        return None
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise ShadeWaveRequired(f'SHADEWAVE_ROOT が存在しない: {root}')
    return root


def require_shadewave() -> Path:
    """ShadeWave のルートを返し、import できるよう sys.path に足す。"""
    root = shadewave_root(required=True)
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root


def shadewave_sys_paths() -> list[str]:
    """SHADEWAVE_ROOT がある時だけ、ShadeWave のルートと tests/ を import 先に返す。"""
    root = shadewave_root()
    return [] if root is None else [str(root), str(root / 'tests')]


class _LazyPath(os.PathLike):
    """``SHADEWAVE / 'tests/results'`` のように使われた時点で SHADEWAVE_ROOT を要求する。

    研究ツールの多くは import 時に ``ROOT`` や ``ROOT / ...`` を定義するだけで、
    ShadeWave のデータに触るのは実行時。import だけで失敗しないよう、解決を遅らせる。
    ``/`` と ``.parent`` は遅延のまま返し、それ以外の属性で初めて解決する。
    """

    def __init__(self, parts: tuple = ()):
        self._parts = parts

    def _resolve(self) -> Path:
        path = shadewave_root(required=True)
        for kind, value in self._parts:
            path = path / value if kind == 'join' else path.parent
        return path

    def __truediv__(self, other):
        return _LazyPath(self._parts + (('join', other),))

    @property
    def parent(self):
        return _LazyPath(self._parts + (('parent', None),))

    def __fspath__(self):
        return str(self._resolve())

    def __getattr__(self, name):
        return getattr(self._resolve(), name)

    def __str__(self):
        return str(self._resolve())

    def __repr__(self):
        return '<SHADEWAVE_ROOT 基準の遅延パス>'


SHADEWAVE = _LazyPath()
# SHADEWAVE_ROOT がある時は ShadeWave 本体（cores など）と tests/ を import できるようにする。
for _p in shadewave_sys_paths():
    if _p not in sys.path:
        sys.path.append(_p)
