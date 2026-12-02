import numpy as np
import unittest

from highlight_raw_luminance import local_plane, reconstruct_luminance


BAYER = np.array([[0, 1], [1, 2]])
XTRANS = np.array([[1, 2, 1, 1, 0, 1], [0, 1, 0, 2, 1, 2],
                   [1, 2, 1, 1, 0, 1], [1, 0, 1, 1, 2, 1],
                   [2, 1, 2, 0, 1, 0], [1, 0, 1, 1, 2, 1]])


def check_reconstructs_hdr_plane_from_unclipped_cfa(pattern, kept):
    h, w = 24, 26
    yy, xx = np.indices((h, w))
    cfa = np.tile(pattern, (h // pattern.shape[0] + 1, w // pattern.shape[1] + 1))[:h, :w]
    truth = 1.5 + 0.01 * xx + 0.02 * yy
    # The coefficients already include WB; one negative component is intentional.
    coeff = np.array([0.8, 0.4, -0.2])
    colors = np.stack((1.0 + xx * 0.003, 1.2 + yy * 0.002,
                       0.5 + xx * 0.001), axis=-1)
    q = colors / (colors @ coeff)[..., None]
    mosaic = truth * np.take_along_axis(q, cfa[..., None], axis=-1)[..., 0]
    valid = np.isin(cfa, kept)
    before = [a.copy() for a in (mosaic, cfa, valid, q, coeff)]
    output, support, diag = reconstruct_luminance(mosaic, cfa, valid, q, coeff, radius=5)
    assert support.all()
    np.testing.assert_allclose(output, truth, atol=1e-11)
    assert output.min() > 1.0
    assert np.all(diag['sample_count'] >= 3)
    for after, original in zip((mosaic, cfa, valid, q, coeff), before):
        np.testing.assert_array_equal(after, original)


def check_no_support_and_rank_deficient_stripe_are_nan():
    m = np.ones((11, 11))
    w = np.zeros_like(m)
    y, support, _ = local_plane(m, w, radius=3)
    assert not support.any() and np.isnan(y).all()
    w[5, :] = 1
    y, support, _ = local_plane(m, w, radius=3)
    assert not support.any() and np.isnan(y).all()
    cfa = np.zeros_like(m, dtype=int)
    y, support, _ = reconstruct_luminance(m, cfa, w.astype(bool) & False,
                                          np.ones((*m.shape, 3)), [1, 0, 0])
    assert not support.any() and np.isnan(y).all()


def check_low_modulation_does_not_amplify_noisy_sample():
    q = np.ones((9, 9))
    q[4, 4] = 0.001
    m = 2 * q
    m[4, 4] += 1  # Equivalent to a 1000-unit error after division by q.
    y, support, _ = local_plane(m, np.ones_like(m), modulation=q, radius=3)
    assert support[4, 4]
    assert abs(y[4, 4] - 2) < 0.001


def check_invalid_inputs_and_masked_nan():
    m = np.ones((5, 5))
    w = np.ones_like(m)
    with unittest.TestCase().assertRaises(ValueError):
        local_plane(m, -w)
    with unittest.TestCase().assertRaises(ValueError):
        local_plane(m, w, modulation=np.zeros_like(m))
    m[0, 0] = np.nan
    w[0, 0] = 0
    y, support, _ = local_plane(m, w, radius=2)
    np.testing.assert_allclose(y[support], 1)
    cfa = np.zeros_like(m, dtype=int)
    q = np.ones((*m.shape, 3))
    valid = w.astype(bool)
    with unittest.TestCase().assertRaises(ValueError):
        reconstruct_luminance(m, cfa, valid, q, [0.5, 0, 0])
    with unittest.TestCase().assertRaises(ValueError):
        reconstruct_luminance(m, cfa, valid, q, [1, 0, 0], noise_variance=0)
    cfa[0, 0] = 3
    with unittest.TestCase().assertRaises(ValueError):
        reconstruct_luminance(m, cfa, valid, q, [1, 0, 0])


def check_signed_affine_model():
    yy, xx = np.indices((19, 21))
    truth = 1.7 + .013 * xx + .021 * yy
    # A changes sign and crosses zero; B is the separately supplied offset.
    a = (xx - 10) / 10.0
    b = .4 + .01 * yy
    raw = a * truth + b
    y, support, _ = local_plane(raw - b, np.ones_like(a), modulation=a,
                                 radius=4, allow_signed_modulation=True)
    assert support.all()
    np.testing.assert_allclose(y, truth, atol=1e-11)
    y, support, _ = local_plane(raw - b, np.ones_like(a), modulation=np.zeros_like(a),
                                 radius=4, allow_signed_modulation=True)
    assert not support.any() and np.isnan(y).all()
    with unittest.TestCase().assertRaises(ValueError):
        local_plane(raw - b, np.ones_like(a), modulation=a)
    a[0, 0] = np.nan
    with unittest.TestCase().assertRaises(ValueError):
        local_plane(raw - b, np.ones_like(a), modulation=a, allow_signed_modulation=True)


def check_variance_factor_detects_small_modulation():
    shape = (9, 9)
    weights = np.ones(shape)
    q = np.ones(shape)
    _, support, normal = local_plane(q, weights, modulation=q, radius=3)
    _, small_support, small = local_plane(q * 1e-6, weights, modulation=q * 1e-6, radius=3)
    assert support.all() and small_support.all()
    np.testing.assert_allclose(small['eigen_ratio'], normal['eigen_ratio'], rtol=1e-12)
    np.testing.assert_allclose(small['intercept_variance_factor'],
                               normal['intercept_variance_factor'] * 1e12, rtol=1e-12)
    _, support, zero = local_plane(q, weights, modulation=np.zeros(shape), radius=3,
                                   allow_signed_modulation=True)
    assert not support.any()
    assert np.all(zero['informative_sample_count'] == 0)
    assert np.isnan(zero['intercept_variance_factor']).all()
    assert np.all(zero['sample_count'] > 0)


class RawLuminanceTest(unittest.TestCase):
    def test_hdr_planes(self):
        for pattern in (BAYER, XTRANS):
            for kept in ((0,), (0, 1), (0, 1, 2)):
                with self.subTest(pattern=pattern.shape, kept=kept):
                    check_reconstructs_hdr_plane_from_unclipped_cfa(pattern, kept)

    def test_missing_support(self):
        check_no_support_and_rank_deficient_stripe_are_nan()

    def test_low_modulation(self):
        check_low_modulation_does_not_amplify_noisy_sample()

    def test_signed_affine_model(self):
        check_signed_affine_model()

    def test_variance_factor(self):
        check_variance_factor_detects_small_modulation()

    def test_validation(self):
        check_invalid_inputs_and_masked_nan()


if __name__ == '__main__':
    unittest.main()
