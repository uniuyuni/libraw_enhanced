"""Independent affine colour model for RAW luminance experiments, not production.

Camera RGB = A * profile-linear Y + B. A/B are learned once from unclipped
data and frozen. This is an image-content model, not a sensor calibration.
"""
from __future__ import annotations

import cv2
import numpy as np

from highlight_luminance_colour import extend_fields
from highlight_raw_luminance import local_plane

VERSION = '0.1.0'


def estimate_affine(rgb, reference_mask, coefficients, *, radius=12,
                    minimum_variance=1e-7, minimum_count=12):
    """Common unregularized regressions, followed by one common extension.

    The reference RGB comes from local CFA planes, not corrected RGB. Low Y
    variance produces no anchor. No ratio fallback or per-component clamp.
    """
    rgb = np.asarray(rgb, np.float64)
    reference = np.asarray(reference_mask, bool)
    coeff = np.asarray(coefficients, np.float64)
    if rgb.shape != reference.shape+(3,) or coeff.shape != (3,) or not np.isfinite(coeff).all():
        raise ValueError('Expected camera RGB, a common reference mask and finite Y coefficients')
    if not isinstance(radius, int) or radius < 1 or minimum_variance <= 0 or minimum_count < 3:
        raise ValueError('Invalid regression support settings')
    if not np.isfinite(rgb[reference]).all():
        raise ValueError('Reference values must be finite')
    y = np.where(reference, rgb @ coeff, 0.)
    safe_rgb = np.where(reference[..., None], rgb, 0.)
    def box(value):
        return cv2.boxFilter(value, -1, (2*radius+1, 2*radius+1), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    count = box(reference.astype(float))
    denominator = np.maximum(count, 1)
    mean_y = box(y)/denominator
    mean_rgb = box(safe_rgb)/denominator[..., None]
    variance = box(y*y)/denominator-mean_y*mean_y
    covariance = box(safe_rgb*y[..., None])/denominator[..., None]-mean_rgb*mean_y[..., None]
    anchors = reference & (count >= minimum_count) & (variance >= minimum_variance)
    fields = np.full(reference.shape+(6,), np.nan)
    fields[anchors, :3] = covariance[anchors]/variance[anchors, None]
    fields[anchors, 3:] = mean_rgb[anchors]-fields[anchors, :3]*mean_y[anchors, None]
    result, distance, info = extend_fields(fields, anchors)
    a, b = result[..., :3], result[..., 3:]
    if info['available']:
        a_error = float(np.max(abs(a @ coeff-1)))
        b_error = float(np.max(abs(b @ coeff)))
        if max(a_error, b_error) > 1e-5:
            raise RuntimeError('Affine colour model lost the common Y constraints')
    else:
        a_error = b_error = None
    return a, b, anchors, distance, {**info, 'slope_normalization_error': a_error,
        'offset_normalization_error': b_error, 'fit_radius': radius,
        'minimum_y_variance': minimum_variance}


def reconstruct_affine(mosaic, cfa, valid, slopes, offsets, coefficients, *, radius=3,
                       noise_variance=None):
    """Fit m-B = A*Y locally; zero/negative slopes are legitimate measurements.

    Conditioning and variance diagnostics assume A/B are exact. They do not
    include model extrapolation or parameter-estimation errors.
    """
    m = np.asarray(mosaic, np.float64)
    cfa = np.asarray(cfa)
    valid = np.asarray(valid)
    a, b = np.asarray(slopes, np.float64), np.asarray(offsets, np.float64)
    coeff = np.asarray(coefficients, np.float64)
    if (m.ndim != 2 or cfa.shape != m.shape or valid.shape != m.shape
            or a.shape != m.shape+(3,) or b.shape != a.shape or coeff.shape != (3,)):
        raise ValueError('Inconsistent RAW, CFA, validity, affine field or coefficient shape')
    if cfa.dtype.kind not in 'iu' or np.any((cfa < 0) | (cfa > 2)) or valid.dtype.kind != 'b':
        raise ValueError('CFA must be 0..2 integers and validity must be boolean')
    if (not np.isfinite(coeff).all() or not np.isfinite(a[valid]).all()
            or not np.isfinite(b[valid]).all()
            or not np.allclose(a[valid] @ coeff, 1, rtol=1e-5, atol=1e-6)
            or not np.allclose(b[valid] @ coeff, 0, rtol=0, atol=1e-6)):
        raise ValueError('Affine fields must be finite and normalized at measurements')
    own_a = np.take_along_axis(a, cfa[..., None], -1)[..., 0]
    own_b = np.take_along_axis(b, cfa[..., None], -1)[..., 0]
    weights = valid.astype(float)
    if noise_variance is not None:
        variance = np.broadcast_to(np.asarray(noise_variance, np.float64), m.shape)
        if not np.isfinite(variance[valid]).all() or np.any(variance[valid] <= 0):
            raise ValueError('Observation variance must be finite and positive')
        weights[:] = 0
        np.divide(1, variance, out=weights, where=valid)
    return local_plane(m-own_b, weights, modulation=own_a, radius=radius,
                       allow_signed_modulation=True)
