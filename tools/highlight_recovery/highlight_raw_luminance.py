"""Experimental RAW-only highlight luminance reconstruction, version 0.1.2.

This module does not demosaic or estimate color.  The caller supplies a fixed
camera-RGB/Y field and a validity mask that excludes clipped RAW samples.
"""

import cv2
import numpy as np

__version__ = "0.1.2"


def local_plane(observation, sample_weight, *, modulation=None, radius=5,
                min_eigen_ratio=1e-6, allow_signed_modulation=False):
    """Fit m_i = q_i * (Y0 + gx*dx + gy*dy) in each window.

    Coordinates are normalized by radius. Weights are inverse observation
    variances (or relative confidences). Returns the intercept, a support mask,
    and diagnostic maps: sample_count, informative_sample_count (positive weight
    and nonzero modulation), eigen_ratio, and intercept_variance_factor. The
    latter is the [0, 0] entry of the inverse normal matrix: with inverse noise
    variance weights it is the conditional intercept variance for a fixed model;
    with unit weights it is the squared amplification of unit RAW noise. It
    excludes uncertainty in modulation and any separately supplied offset.
    Signed or zero q is permitted only when allow_signed_modulation is True.
    Unsupported or insufficiently conditioned fits have a NaN intercept and
    variance factor; no fallback is used.
    """
    m = np.asarray(observation, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64)
    if m.ndim != 2 or m.size == 0 or w.shape != m.shape:
        raise ValueError("observation and sample_weight must be nonempty matching 2D arrays")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("sample weights must be finite and nonnegative")
    if not isinstance(radius, (int, np.integer)) or isinstance(radius, (bool, np.bool_)) or radius < 1:
        raise ValueError("radius must be a positive integer")
    if not np.isfinite(min_eigen_ratio) or not 0 < min_eigen_ratio <= 1:
        raise ValueError("min_eigen_ratio must be in (0, 1]")
    q = np.ones_like(m) if modulation is None else np.asarray(modulation, dtype=np.float64)
    if q.shape != m.shape:
        raise ValueError("modulation must match observation")
    active = w > 0
    if (np.any(~np.isfinite(m[active])) or np.any(~np.isfinite(q[active]))
            or (not allow_signed_modulation and np.any(q[active] <= 0))):
        raise ValueError("active observations and modulation must be finite; modulation must be positive unless signed modulation is enabled")
    # Zero masked samples before arithmetic: NaN * 0 is still NaN.
    mq = np.where(active, m, 0.0)
    qq = np.where(active, q, 0.0)
    a = w * qq * qq
    b = w * qq * mq
    t = np.arange(-radius, radius + 1, dtype=np.float64) / radius
    x, y = np.meshgrid(t, t)

    def total(data, kernel):
        return cv2.filter2D(data, cv2.CV_64F, kernel, borderType=cv2.BORDER_CONSTANT)

    one = np.ones_like(x)
    matrix = np.empty((*m.shape, 3, 3), dtype=np.float64)
    for i, j, kernel in ((0, 0, one), (0, 1, x), (0, 2, y),
                         (1, 1, x*x), (1, 2, x*y), (2, 2, y*y)):
        matrix[..., i, j] = total(a, kernel)
        matrix[..., j, i] = matrix[..., i, j]
    rhs = np.stack([total(b, k) for k in (one, x, y)], axis=-1)
    count = np.rint(total(active.astype(np.float64), one)).astype(np.int64)
    informative_count = np.rint(total((active & (qq != 0)).astype(np.float64), one)).astype(np.int64)
    eigenvalues = np.linalg.eigvalsh(matrix)
    ratio = np.zeros_like(m)
    np.divide(eigenvalues[..., 0], eigenvalues[..., 2], out=ratio,
              where=eigenvalues[..., 2] > 0)
    support = (count >= 3) & (ratio >= min_eigen_ratio)
    result = np.full(m.shape, np.nan)
    variance_factor = np.full(m.shape, np.nan)
    if np.any(support):
        # Solve for the fitted coefficients and inverse normal matrix's first
        # column together, avoiding a separate matrix inversion.
        right_hand_sides = np.zeros((int(support.sum()), 3, 2))
        right_hand_sides[..., 0] = rhs[support]
        right_hand_sides[:, 0, 1] = 1.0
        solved = np.linalg.solve(matrix[support], right_hand_sides)
        result[support] = solved[:, 0, 0]
        variance_factor[support] = solved[:, 0, 1]
    return result, support, {"sample_count": count,
                             "informative_sample_count": informative_count,
                             "eigen_ratio": ratio,
                             "intercept_variance_factor": variance_factor}


def reconstruct_luminance(mosaic, cfa, valid, q, y_coeff, *, radius=3,
                          noise_variance=None):
    """Reconstruct luminance from black-subtracted, pre-WB RAW samples.

    q is HxWx3 camera RGB divided by Y; y_coeff includes white balance and
    must satisfy dot(q, y_coeff) == 1 at valid sites. The caller must reject
    saturated samples via valid. Negative noisy RAW values are allowed. A
    missing noise_variance assumes unit variance, not a calibrated noise model.
    Returns (Y, support, diagnostics) with HDR values left unclipped.
    """
    m = np.asarray(mosaic, dtype=np.float64)
    c = np.asarray(cfa)
    v = np.asarray(valid)
    colors = np.asarray(q, dtype=np.float64)
    coeff = np.asarray(y_coeff, dtype=np.float64)
    if m.ndim != 2 or m.size == 0 or c.shape != m.shape or v.shape != m.shape or colors.shape != (*m.shape, 3):
        raise ValueError("mosaic, cfa, valid and q shapes must match")
    if v.dtype.kind != 'b':
        raise ValueError("valid must be a boolean mask")
    if c.dtype.kind not in 'iu' or np.any((c < 0) | (c > 2)):
        raise ValueError("cfa must contain integer channel indices 0, 1, 2")
    if coeff.shape != (3,) or not np.all(np.isfinite(coeff)):
        raise ValueError("y_coeff must contain three finite coefficients")
    if np.any(~np.isfinite(colors[v])) or not np.allclose(colors[v] @ coeff, 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("q must be finite and normalized by y_coeff at valid sites")
    observed_q = np.take_along_axis(colors, c[..., None], axis=-1)[..., 0]
    if noise_variance is None:
        weights = v.astype(np.float64)
    else:
        variance = np.asarray(noise_variance, dtype=np.float64)
        try:
            variance = np.broadcast_to(variance, m.shape)
        except ValueError as exc:
            raise ValueError("noise_variance must broadcast to mosaic shape") from exc
        if np.any(~np.isfinite(variance[v])) or np.any(variance[v] <= 0):
            raise ValueError("noise variance must be positive and finite at valid sites")
        weights = np.zeros_like(m)
        np.divide(1.0, variance, out=weights, where=v)
    return local_plane(m, weights, modulation=observed_q, radius=radius)
