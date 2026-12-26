import numpy as np
import pytest

lre = pytest.importorskip("libraw_enhanced._core") and pytest.importorskip("libraw_enhanced")


def test_gpu_detail_tonemap_edgefix_matches_cpu(monkeypatch):
    img = np.full((256, 256, 3), 2.0, np.float32)
    cpu = lre.detail_preserving_tonemap(img, use_gpu_acceleration=False)
    monkeypatch.setenv("LIBRAW_ENHANCED_DT_EDGEFIX", "1")
    gpu = lre.detail_preserving_tonemap(img, use_gpu_acceleration=True)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-4)
