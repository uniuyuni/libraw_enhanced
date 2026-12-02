"""Diagnostic gain treatments for locally fully saturated CFA cores, v0.1.0.

These methods do not recover true solar luminance or change a colour model.
A CFA measurement is a single photosite, not an RGB measurement at that site.
"""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label

from highlight_luminance_colour import extend_fields

VERSION = '0.1.0'
_CONNECTIVITY = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def _masks(use, raw_valid, cfa):
    use, raw_valid, cfa = np.asarray(use), np.asarray(raw_valid), np.asarray(cfa)
    if (use.ndim != 2 or use.size == 0 or raw_valid.shape != use.shape
            or cfa.shape != use.shape or use.dtype.kind != 'b' or raw_valid.dtype.kind != 'b'):
        raise ValueError('use and raw_valid must be matching nonempty 2D boolean masks')
    if cfa.dtype.kind not in 'iu' or np.any((cfa < 0) | (cfa > 2)):
        raise ValueError('cfa must contain integer indices 0, 1 and 2')
    return use, raw_valid, cfa


def find_saturated_cores(use, raw_valid, cfa):
    """Find enclosed unsupported components with locally saturated CFA evidence.

    Every component site must be RAW-invalid, all three CFA channels must occur,
    and at least one site must have a 7x7 fully RAW-invalid neighbourhood.
    This identifies a candidate, not a measured RGB value or proven sunlight.
    Reference validity is checked separately by the application function.
    """
    use, raw_valid, cfa = _masks(use, raw_valid, cfa)
    labels, n = label(~use, structure=_CONNECTIVITY)
    seed = binary_erosion(~raw_valid, structure=np.ones((7, 7), bool), border_value=0)
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    core = np.zeros_like(use)
    components = 0
    for i in range(1, n+1):
        region = labels == i
        if (i in edge or np.any(raw_valid[region]) or not np.all(np.isin([0, 1, 2], cfa[region]))
                or not np.any(seed & region)):
            continue
        core |= region
        components += 1
    return core, {'components': components, 'pixels': int(core.sum()),
                  'unsupported_components': int(n)}


def repair_saturated_core_gain(reference_y, current_y, use, raw_valid, cfa, *,
                               mode='continue', fade_width=64):
    """Apply an explicit diagnostic treatment to enclosed saturated candidates.

    Continue harmonically extends the applied log gain into the core. Fade
    smoothly brings gain to zero toward the core and leaves the core at the
    reference. Both assume no correction outside use and preserve untouched
    pixels exactly. Neither treatment establishes the true saturated luminance;
    they may change local contrast or produce halos. Reference-nonpositive or
    nonfinite core components are excluded in their entirety. The returned
    repair mask marks the core; in fade mode modified pixels also extend
    outward within fade_width.
    """
    use, raw_valid, cfa = _masks(use, raw_valid, cfa)
    ref, current = np.asarray(reference_y, dtype=np.float64), np.asarray(current_y, dtype=np.float64)
    if ref.shape != use.shape or current.shape != use.shape:
        raise ValueError('luminance arrays must match the masks')
    if mode not in ('continue', 'fade'):
        raise ValueError('mode must be continue or fade')
    if (not isinstance(fade_width, (int, float, np.integer, np.floating))
            or isinstance(fade_width, (bool, np.bool_)) or not np.isfinite(fade_width) or fade_width <= 0):
        raise ValueError('fade_width must be positive and finite')
    if (not np.isfinite(ref[use]).all() or not np.isfinite(current[use]).all()
            or np.any(ref[use] <= 0) or np.any(current[use] <= 0)):
        raise ValueError('supported luminances must be positive and finite')
    if not np.array_equal(ref[~use], current[~use], equal_nan=True):
        raise ValueError('current luminance must equal reference outside use')
    core, info = find_saturated_cores(use, raw_valid, cfa)
    components, n = label(core, structure=_CONNECTIVITY)
    excluded = 0
    for i in range(1, n+1):
        part = components == i
        if not np.isfinite(ref[part]).all() or np.any(ref[part] <= 0):
            core[part] = False
            excluded += 1
    info = {**info, 'components': n-excluded, 'pixels': int(core.sum()),
            'excluded_invalid_reference_components': excluded, 'mode': mode}
    out = current.copy()
    if not core.any():
        return out, core, info
    gain = np.zeros_like(ref)
    gain[use] = np.log(current[use]) - np.log(ref[use])
    if mode == 'continue':
        repair = core
        extended, _, _ = extend_fields(gain[..., None], ~core)
        gain[core] = extended[..., 0][core]
    else:
        distance = distance_transform_edt(~core)
        repair = use & (distance < fade_width)
        t = distance[repair] / fade_width
        gain[repair] *= t*t*(3-2*t)
    with np.errstate(over='ignore', invalid='ignore'):
        out[repair] = ref[repair] * np.exp(gain[repair])
    if not np.isfinite(out[repair]).all():
        raise ValueError('nonfinite repaired luminance')
    info['changed_domain_pixels'] = int(repair.sum())
    return out, core, info
