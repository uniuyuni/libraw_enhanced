"""defringe(color_matrix=...) uses the same formula (same operation order) as defringe
followed by the NumPy matrix product."""
import numpy as np
import pytest

import libraw_enhanced as lre


@pytest.mark.parametrize("gpu", [True, False])
def test_color_matrix_matches_numpy(gpu):
    w = lre._core.LibRawWrapper()
    w.set_gpu_acceleration(gpu)
    img = np.random.default_rng(1).random((64, 96, 3), np.float32) * 1.5
    img[:, 48:] *= 0.1
    m = np.array([[0.7, 0.2, 0.1, 0.0], [0.05, 1.1, -0.15, 0.01], [-0.02, -0.3, 1.32, 0.0]], np.float32)
    plain = w.defringe(img)
    for matrix in (m, m[:, :3]):
        want = np.matmul(plain, matrix[:, :3].T)
        if matrix.shape[1] == 4:
            want += matrix[:, 3]
        np.testing.assert_array_max_ulp(w.defringe(img, color_matrix=matrix), want, maxulp=1)
    with pytest.raises(lre._core.LibRawInvalidArgument):
        w.defringe(img, color_matrix=np.eye(4, dtype=np.float32))
