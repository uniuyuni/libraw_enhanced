import numpy as np
import pytest

lre = pytest.importorskip("libraw_enhanced._core") and pytest.importorskip("libraw_enhanced")


def test_gpu_detail_tonemap_matches_cpu_up_to_the_border():
    # uniform image: any difference in the interior, sides or corners is a box-filter border error
    img = np.full((256, 256, 3), 2.0, np.float32)
    cpu = lre.detail_preserving_tonemap(img, use_gpu_acceleration=False)
    gpu = lre.detail_preserving_tonemap(img, use_gpu_acceleration=True)
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-4)
