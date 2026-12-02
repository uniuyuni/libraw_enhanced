"""Independent-site CFA/Y feasibility diagnostic; camera RGB stays float64."""
import numpy as np

VERSION = '0.1.1'


def solve(rgb, mosaic, cfa, wb, valid, transform, target_y=None):
    rgb = np.asarray(rgb, dtype=np.float64)
    mosaic, cfa, wb, valid, transform = map(np.asarray, (mosaic, cfa, wb, valid, transform))
    if (rgb.ndim != 3 or rgb.shape[-1] != 3 or mosaic.shape != rgb.shape[:2]
            or cfa.shape != mosaic.shape or valid.shape != mosaic.shape or valid.dtype.kind != 'b'
            or cfa.dtype.kind not in 'iu' or np.any((cfa < 0) | (cfa > 2))
            or wb.shape != (3,) or transform.shape != (3, 3)
            or not all(np.isfinite(v).all() for v in (rgb, mosaic, wb, transform))):
        raise ValueError('invalid RGB, CFA, measurement, WB, validity or transform')
    if target_y is None:
        target_y = rgb @ (np.array([.2126, .7152, .0722]) @ transform)
    else:
        target_y = np.asarray(target_y, dtype=np.float64)
        if target_y.shape != mosaic.shape or not np.isfinite(target_y).all():
            raise ValueError("target_y must be finite and match mosaic shape")
    out = rgb.copy()
    measured = mosaic * wb[cfa]
    excluded = valid & (measured < 0)
    feasible = np.zeros(valid.shape, bool)
    coeff = np.array([.2126, .7152, .0722]) @ transform
    for channel in range(3):
        mask = valid & ~excluded & (cfa == channel)
        yy, xx = np.nonzero(mask)
        if not len(yy):
            continue
        other = [i for i in range(3) if i != channel]
        a = coeff[other]; z0 = rgb[yy, xx][:, other]; m = measured[yy, xx]
        b = target_y[yy, xx] - coeff[channel] * m
        best = np.full_like(z0, np.nan); dist = np.full(len(yy), np.inf)
        def offer(z, possible):
            nonlocal best, dist
            d = np.sum((z - z0)**2, axis=1)
            take = possible & np.all(z >= 0, axis=1) & (d < dist)
            best[take], dist[take] = z[take], d[take]
        norm = a @ a
        if norm > 0:
            z = z0 + ((b - z0 @ a) / norm)[:, None] * a
            offer(z, np.ones(len(yy), bool))
        else:
            offer(np.maximum(z0, 0), b == 0)
        for j in range(2):
            k = 1-j
            if a[k] != 0:
                z = np.zeros_like(z0); z[:, k] = b / a[k]
                offer(z, np.ones(len(yy), bool))
            elif a[j] == 0:
                z = np.zeros_like(z0); z[:, k] = np.maximum(z0[:, k], 0)
                offer(z, b == 0)
        good = np.isfinite(dist); y, x = yy[good], xx[good]
        out[y, x, channel] = m[good]
        out[y, x, other[0]] = best[good, 0]; out[y, x, other[1]] = best[good, 1]
        feasible[y, x] = True
    return out, feasible, excluded
