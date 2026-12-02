"""CFA highlight trial: one colour field, surviving-signal intensity matching.

Independent of the app pipeline. Inputs/outputs are black-subtracted, linear,
pre-WB float CFA samples. Only explicitly clipped samples may change.
"""
from __future__ import annotations

import cv2
import numpy as np

TRIAL_VERSION = "0.1.0"
KERNEL = cv2.getGaussianKernel(7, 1.2).astype(np.float32)


def _blur(a):
    return cv2.sepFilter2D(a, -1, KERNEL, KERNEL, borderType=cv2.BORDER_REFLECT)


def _resize(a, shape):
    return cv2.resize(a, shape[::-1], interpolation=cv2.INTER_LINEAR)


def demosaic_guide(raw, cfa, valid):
    """Finite-support, same-colour interpolation; report actual support mass."""
    rgb = np.zeros(raw.shape + (3,), np.float32)
    support = np.zeros_like(rgb)
    for c in range(3):
        sites = (cfa == c).astype(np.float32)
        mask = sites * valid
        mass = _blur(mask)
        np.divide(_blur(raw * mask), mass, out=rgb[..., c], where=mass > 1e-8)
        np.divide(mass, _blur(sites), out=support[..., c], where=mass > 1e-8)
        measured = (cfa == c) & valid
        rgb[..., c][measured] = raw[measured]
        support[..., c][measured] = 1
    return rgb, np.clip(support, 0, 1)


def _colour_field(rgb, seed):
    total = rgb.sum(-1)
    observed = np.zeros_like(rgb)
    np.divide(rgb, total[..., None], out=observed, where=total[..., None] > 0)
    nums, dens = [observed * seed[..., None]], [seed.astype(np.float32)]
    while max(dens[-1].shape) > 1:
        h, w = dens[-1].shape
        size = ((w + 1) // 2, (h + 1) // 2)
        nums.append(cv2.pyrDown(nums[-1], dstsize=size))
        dens.append(cv2.pyrDown(dens[-1], dstsize=size))
    colour = None
    for num, den in zip(reversed(nums), reversed(dens)):
        smooth_num, smooth_den = _blur(num), _blur(den)
        if colour is None:
            colour = np.zeros_like(num)
        else:
            colour = _resize(colour, den.shape)
        # Use a finer-scale local estimate wherever its support is meaningful.
        # Soft support avoids a discontinuity at a fixed search radius.
        local = np.zeros_like(num)
        np.divide(smooth_num, smooth_den[..., None], out=local,
                  where=smooth_den[..., None] > 1e-12)
        weight = np.clip(smooth_den / .05, 0, 1)[..., None]
        colour = colour * (1 - weight) + local * weight
        colour /= np.maximum(colour.sum(-1, keepdims=True), 1e-20)
    return colour


def _extend_intensity(value, missing, lower):
    """Bounded discrete harmonic extension; diagnostics expose nonconvergence."""
    if not missing.any():
        return value, dict(missing=0, iterations=0, relative_residual=0., converged=True)
    if missing.all():
        raise ValueError("Intensity has no surviving boundary observations")
    h, w = value.shape
    y, x = np.nonzero(missing)
    sites = y*w + x
    neighbours = (sites-(x>0), sites+(x<w-1),
                  sites-w*(y>0), sites+w*(y<h-1))
    out = value.copy()
    work = out.ravel()
    bound = lower.ravel()[sites]
    work[sites] = bound
    scale = max(1., float(work.max()))
    residual = float('inf')
    for iteration in range(2048):
        left, right, up, down = neighbours
        mean = .25*(work[left]+work[right]+work[up]+work[down])
        update = np.maximum(mean, bound)
        residual = float(np.max(np.abs(update-work[sites])) / scale)
        work[sites] = update
        if residual < 1e-6:
            break
    return out, dict(missing=int(sites.size), iterations=iteration+1,
                     relative_residual=residual, converged=residual < 1e-6)


def reconstruct(raw, cfa, clipped, *, ceiling=1., diagnostics=None):
    raw = np.asarray(raw, np.float32)
    cfa, clipped = np.asarray(cfa), np.asarray(clipped, bool)
    if raw.ndim != 2 or cfa.shape != raw.shape or clipped.shape != raw.shape:
        raise ValueError("Expected matching 2D CFA arrays")
    if not np.isfinite(raw).all() or not np.isin(cfa, (0, 1, 2)).all():
        raise ValueError("Invalid RAW samples or CFA colours")
    cap = np.broadcast_to(np.asarray(ceiling, np.float32), (3,))
    if not np.isfinite(cap).all() or np.any(cap <= 0):
        raise ValueError("Expected positive finite per-channel ceilings")
    info = diagnostics if diagnostics is not None else {}
    info.update(version=TRIAL_VERSION, clipped=int(clipped.sum()))
    if not clipped.any():
        info.update(changed_unclipped=0, changed_clipped=0)
        return raw.copy()
    guide, support = demosaic_guide(raw, cfa, ~clipped)
    # Reject any colour observation whose finite footprint touches clipping.
    safe = cv2.erode((~clipped).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    seed = safe & (guide.min(-1) > .002) & ((guide / cap).max(-1) < .98)
    if not seed.any():
        raise ValueError("No safe colour observations; reconstruction is undetermined")
    colour = _colour_field(np.maximum(guide, 0), seed)
    denominator = (support * colour**2).sum(-1)
    intensity = np.zeros(raw.shape, np.float32)
    np.divide((support*colour*guide).sum(-1), denominator, out=intensity,
              where=denominator > 1e-8)
    own_colour = np.take_along_axis(colour, cfa[..., None], axis=-1)[..., 0]
    if np.any((own_colour <= 1e-10) & clipped):
        raise ValueError("Inferred colour is incompatible with clipped measurements")
    lower = np.zeros_like(raw)
    np.divide(raw, own_colour, out=lower, where=clipped)
    missing = clipped & (denominator <= 1e-8)
    intensity, extension = _extend_intensity(intensity, missing, lower)
    result = raw.copy()
    result[clipped] = np.maximum(raw[clipped],
                                 (intensity * own_colour)[clipped])
    info.update(seed_pixels=int(seed.sum()), intensity_extension=extension,
                changed_unclipped=int(np.count_nonzero(result[~clipped] != raw[~clipped])),
                changed_clipped=int(np.count_nonzero(result[clipped] != raw[clipped])),
                lower_bound_limited=int(np.count_nonzero(clipped & (intensity < lower))),
                maximum=float(result.max()), finite=bool(np.isfinite(result).all()))
    return result
