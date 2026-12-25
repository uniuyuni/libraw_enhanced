"""Metal シェーダーはカレントではなく拡張モジュールの場所から見つける。
別プロセスで cwd を一時フォルダにして GPU 段を通し、CPU に落ちず repo 直下で動かした時と同じ結果になることを確かめる。"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal is macOS only")

SCRIPT = """
import sys, numpy as np
from libraw_enhanced import _core
w = _core.LibRawWrapper()
w.set_gpu_acceleration(True)
img = np.random.default_rng(0).random((64, 80, 3), np.float32)
np.save(sys.argv[1], w.ca_axial_cleanup(img, radius=6, epsilon=1e-4, strength=0.3, reference_level=1.0))
"""


def test_gpu_shaders_load_from_any_cwd(tmp_path):
    core = pytest.importorskip("libraw_enhanced._core")
    env = dict(os.environ, PYTHONPATH=str(Path(core.__file__).resolve().parents[1]))
    results = []
    for name, cwd in (("repo", Path(__file__).resolve().parents[1]), ("tmp", tmp_path)):
        out = tmp_path / f"{name}.npy"
        p = subprocess.run([sys.executable, "-c", SCRIPT, str(out)], cwd=cwd, env=env,
                           capture_output=True, text=True, check=True)
        log = p.stdout + p.stderr
        assert "[SHADER]" not in log and "falling back" not in log, log
        results.append(np.load(out))
    assert np.array_equal(*results)
