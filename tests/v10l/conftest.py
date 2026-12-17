"""V10L の固定参照（tools/highlight_recovery/v10l）のテスト設定。cv2 が要るので highlight 環境（pixi run -e highlight）で動かす。"""
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

pytest.importorskip('cv2')
