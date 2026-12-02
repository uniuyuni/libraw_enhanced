"""Descriptive luminance detail and crop-context metrics, version 0.1.0."""
import cv2
import numpy as np

VERSION = '0.1.0'


def _inputs(first, second, mask):
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    m = np.asarray(mask)
    if a.ndim != 2 or a.size == 0 or b.shape != a.shape or m.shape != a.shape:
        raise ValueError('Inputs must be nonempty matching 2D arrays')
    if m.dtype.kind != 'b':
        raise ValueError('mask must be boolean')
    eligible = m & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    return a, b, eligible


def _difference_stats(delta):
    if not delta.size:
        return {'count': 0, 'median_abs': None, 'p95_abs': None, 'max_abs': None}
    magnitude = np.abs(delta)
    return {'count': int(delta.size), 'median_abs': float(np.median(magnitude)),
            'p95_abs': float(np.percentile(magnitude, 95)), 'max_abs': float(magnitude.max())}


def detail_metrics(reference_y, candidate_y, mask):
    """Describe positive finite common pixels and locally supported log detail.

    Gain is log2(candidate/reference), summarized over all eligible pixels.
    Detail is log(Y) minus a 7x7 Gaussian blur (sigma=1), evaluated only where
    the full 7x7 neighbourhood is eligible. The ratio is candidate/reference
    high-pass RMS, and correlation compares their high-pass fields. A zero
    reference RMS or zero correlation denominator returns None. High-pass
    energy contains both noise and image detail; no direction is a quality
    verdict. No missing sample is used in any reported high-pass value.
    """
    ref, candidate, eligible = _inputs(reference_y, candidate_y, mask)
    gain = np.log2(candidate[eligible]) - np.log2(ref[eligible])
    result = {'eligible_count': int(eligible.sum()), 'log2_gain': _difference_stats(gain)}
    # Constant border excludes frame edges too; the entire blur footprint must
    # be valid in both images. Safe placeholders never enter reported values.
    full = cv2.erode(eligible.astype(np.uint8), np.ones((7, 7), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    result['detail_count'] = int(full.sum())
    result['highpass_rms_ratio'] = result['highpass_correlation'] = None
    if full.any():
        def highpass(image):
            log_image = np.zeros_like(image)
            np.log(image, out=log_image, where=eligible)
            return (log_image - cv2.GaussianBlur(log_image, (7, 7), 1,
                                                 borderType=cv2.BORDER_CONSTANT))[full]
        r, c = highpass(ref), highpass(candidate)
        rr = float(np.sqrt(np.mean(r*r)))
        cr = float(np.sqrt(np.mean(c*c)))
        if rr > 0:
            result['highpass_rms_ratio'] = cr / rr
        r_centered, c_centered = r-r.mean(), c-c.mean()
        denom = np.linalg.norm(r_centered) * np.linalg.norm(c_centered)
        if denom > 0:
            result['highpass_correlation'] = float(np.dot(r_centered, c_centered) / denom)
    return result


def context_metrics(y_outer, y_crop, mask):
    """Absolute log2 outer/crop differences for positive finite common pixels.

    Count and median, 95th percentile and maximum absolute EV differences are
    returned; the three statistics are None if there are no eligible pixels.
    This describes context sensitivity, not whether either result is correct.
    """
    outer, crop, eligible = _inputs(y_outer, y_crop, mask)
    return _difference_stats(np.log2(outer[eligible]) - np.log2(crop[eligible]))
