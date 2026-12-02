"""Experimental low-frequency luminance gain application, version 0.1.0."""
import cv2
import numpy as np

VERSION = '0.1.0'


def apply_low_frequency_gain(reference_y, target_y, mask, *, sigma=3.0):
    """Apply a smoothed log(target/reference) gain to positive supported pixels.

    A normalized Gaussian convolution uses only common finite, positive pixels;
    the area beyond the image is missing (constant-zero numerator and weight).
    The odd kernel spans ceil(3*sigma) pixels on each side. Pixels outside the
    supplied support retain the reference exactly. This is an application
    diagnostic, not a method for filling missing data or recovering information
    lost to saturation. Smoothing across edges can create halos. No gain cap or
    image-specific parameter is applied.
    """
    ref = np.asarray(reference_y, dtype=np.float64)
    target = np.asarray(target_y, dtype=np.float64)
    m = np.asarray(mask)
    if ref.ndim != 2 or ref.size == 0 or target.shape != ref.shape or m.shape != ref.shape:
        raise ValueError('reference, target and mask must be nonempty matching 2D arrays')
    if m.dtype.kind != 'b':
        raise ValueError('mask must be boolean')
    if (not isinstance(sigma, (int, float, np.integer, np.floating))
            or isinstance(sigma, (bool, np.bool_)) or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError('sigma must be positive and finite')
    sigma = float(sigma)
    radius = int(np.ceil(3 * sigma))
    size = 2 * radius + 1
    use = m & np.isfinite(ref) & np.isfinite(target) & (ref > 0) & (target > 0)
    result = ref.copy()
    diagnostic = {'sigma': sigma, 'kernel_size': size, 'available': bool(use.any()),
                  'used_count': int(use.sum()), 'border': 'missing'}
    if not use.any():
        return result, use, diagnostic
    log_gain = np.zeros_like(ref)
    log_gain[use] = np.log(target[use]) - np.log(ref[use])
    weight = cv2.GaussianBlur(use.astype(np.float64), (size, size), sigma,
                              borderType=cv2.BORDER_CONSTANT)
    numerator = cv2.GaussianBlur(log_gain, (size, size), sigma,
                                 borderType=cv2.BORDER_CONSTANT)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        result[use] = ref[use] * np.exp(numerator[use] / weight[use])
    if not np.isfinite(result[use]).all():
        raise ValueError('nonfinite result while applying luminance gain')
    return result, use, diagnostic
