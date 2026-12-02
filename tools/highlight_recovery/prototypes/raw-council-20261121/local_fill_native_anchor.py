"""Minimal, experimental local colour and luminance harmonic fill (CPU only)."""
import numpy as np
import cv2
from scipy.ndimage import maximum_filter, label, binary_dilation, find_objects
from highlight_luminance_colour import extend_fields

VERSION = '0.1.2'


def implement_local_fill_native(base_rgb,
                         before_rgb,
                         raw_valid,
                         cfa,
                         y_coeff,
                         *,
                         radius=3,
                         preserve_mask=None):
    """Fill only changed saturation-neighbourhood components from trusted edges.

    Colour-only output keeps the base luminance; the second output fills log Y.
    Protected centres stay unchanged and serve as display-held inner anchors.
    Saturation neighbourhood and change history are relative support, not a
    calibrated confidence. A single CFA measurement is never treated as RGB.
    """
    base = np.asarray(base_rgb)
    before = np.asarray(before_rgb)
    valid = np.asarray(raw_valid)
    cfa = np.asarray(cfa)
    coeff = np.asarray(y_coeff, dtype=np.float64)
    if (base.ndim != 3 or base.shape[-1] != 3 or base.dtype.kind != 'f'
            or before.shape != base.shape or before.dtype.kind != 'f'
            or valid.shape != base.shape[:2] or valid.dtype.kind != 'b'
            or cfa.shape != valid.shape or cfa.dtype.kind not in 'iu'
            or np.any((cfa < 0) | (cfa > 3)) or coeff.shape != (3, )
            or not np.isfinite(coeff).all()
            or not isinstance(radius, (int, np.integer))
            or isinstance(radius, (bool, np.bool_)) or radius < 1):
        raise ValueError(
            'expected matching floating RGB, boolean RAW validity, CFA and Y coefficients'
        )
    shape = valid.shape
    preserve = np.zeros(
        shape,
        dtype=bool) if preserve_mask is None else np.asarray(preserve_mask)
    if preserve.shape != shape or preserve.dtype.kind != 'b':
        raise ValueError(
            'preserve_mask must be boolean and match RAW dimensions')
    safe_native = cv2.erode(valid.astype(np.uint8), np.ones((7,7),np.uint8), borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    expanded = maximum_filter((~valid).astype(np.uint8),
                              size=2 * radius + 1,
                              mode='constant',
                              cval=0).astype(bool)
    changed = np.any(base != before, axis=-1)
    components, n = label(expanded, structure=np.ones((3, 3), np.uint8))
    regions = find_objects(components)
    affected = np.zeros(shape, bool)
    excluded = np.zeros(shape, bool)
    held_boundary = np.zeros(shape, bool)
    outer_boundary = np.zeros(shape, bool)
    colour = np.array(base, dtype=np.float64, copy=True)
    both = colour.copy()
    records = []
    for component, box in enumerate(regions, start=1):
        if box is None: continue
        yslice, xslice = box
        mask = components[box] == component
        count = int(mask.sum())
        editable = mask & ~preserve[box]
        if not editable.any():
            records.append({
                'component': component,
                'sites': count,
                'status': 'all_preserved'
            })
            continue
        if not np.any(changed[box] & mask):
            records.append({
                'component': component,
                'sites': count,
                'status': 'no_change'
            })
            continue
        if yslice.start == 0 or xslice.start == 0 or yslice.stop == shape[
                0] or xslice.stop == shape[1]:
            excluded[box] |= editable
            records.append({
                'component': component,
                'sites': count,
                'status': 'touches_image_edge'
            })
            continue
        ext = (slice(yslice.start - 1,
                     yslice.stop + 1), slice(xslice.start - 1,
                                             xslice.stop + 1))
        local = (components[ext] == component) & ~preserve[ext]
        ring = binary_dilation(
            local, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                                      bool)) & ~local
        if not ring.any():
            excluded[ext] |= local
            records.append({
                'component': component,
                'sites': count,
                'status': 'no_trusted_anchor'
            })
            continue
        rgb = np.asarray(base[ext], dtype=np.float64).copy()
        native_rgb = np.asarray(before[ext], dtype=np.float64)
        native_ok = np.isfinite(native_rgb).all(axis=-1) & (native_rgb > 0).all(axis=-1) & ((native_rgb @ coeff) > 0)
        native_ring = ring & ~preserve[ext] & safe_native[ext] & native_ok
        rgb[native_ring] = before[ext][native_ring]
        y = rgb @ coeff
        needed = local | ring
        if (not np.isfinite(rgb[needed]).all() or np.any(rgb[needed] <= 0)
                or not np.isfinite(y[needed]).all() or np.any(y[needed] <= 0)
                or not np.isfinite(before[ext][local]).all()):
            excluded[ext] |= local
            records.append({
                'component': component,
                'sites': count,
                'status': 'invalid_rgb_or_y'
            })
            continue
        fields = np.zeros(rgb.shape, dtype=np.float64)
        fields[ring, 0] = np.log(rgb[ring, 0]) - np.log(rgb[ring, 1])
        fields[ring, 1] = np.log(rgb[ring, 2]) - np.log(rgb[ring, 1])
        fields[ring, 2] = np.log(y[ring])
        try:
            filled, _, info = extend_fields(fields, ~local)
        except (ValueError, RuntimeError):
            excluded[ext] |= local
            records.append({
                'component': component,
                'sites': count,
                'status': 'extension_failed'
            })
            continue
        z = filled[local]
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            u = np.stack((np.exp(z[:, 0]), np.ones(len(z)), np.exp(z[:, 1])),
                         axis=-1)
            denominator = u @ coeff
            chroma = u / denominator[:, None]
            output_colour = chroma * y[local, None]
            output_both = chroma * np.exp(z[:, 2, None])
        if (not info['available'] or not np.isfinite(u).all()
                or not np.isfinite(denominator).all()
                or np.any(denominator <= 0)
                or not np.isfinite(output_colour).all()
                or not np.isfinite(output_both).all()
                or np.any(output_colour <= 0) or np.any(output_both <= 0)):
            excluded[ext] |= local
            records.append({
                'component': component,
                'sites': count,
                'status': 'invalid_extension'
            })
            continue
        colour[ext][local] = output_colour
        both[ext][local] = output_both
        affected[ext] |= local
        held_boundary[ext] |= ring & preserve[ext]
        outer_boundary[ext] |= ring & ~preserve[ext]
        records.append({
            'component':
            component,
            'sites':
            count,
            'status':
            'filled',
            'anchor_sites':
            int(ring.sum()),
            'display_held_anchor_sites':
            int((ring & preserve[ext]).sum()),
            'outer_anchor_sites':
            int((ring & ~preserve[ext]).sum()),
            'native_anchor_sites':int(native_ring.sum()),
            'kept_base_outer_anchor_sites':int((ring & ~preserve[ext] & ~native_ring).sum()),
            'native_anchor_RGB_difference_max':float(abs(before[ext][native_ring]-base[ext][native_ring]).max()) if native_ring.any() else 0.,
            'relative_residual':
            info['relative_residual']
        })
    return colour, both, {
        'expanded_invalid': expanded,
        'changed': changed,
        'affected': affected,
        'excluded': excluded,
        'preserved': preserve.copy(),
        'display_held_boundary': held_boundary,
        'outer_boundary': outer_boundary
    }, {
        'version':
        VERSION,
        'radius':
        int(radius),
        'components':
        records,
        'semantics':
        'relative RAW saturation-neighbourhood and processing change; protected inner boundary is display-held, not measured RGB'
    }

