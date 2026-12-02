"""Experimental, frozen colour field for the independent RAW luminance branch.

No camera response correction, spectral calibration, or production demosaic change.
The field in a clipped region is an assumption, not a measured colour.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from highlight_raw_luminance import local_plane

VERSION = '0.2.2'


def extend_fields(anchors, anchor_mask):
    """Harmonic extension with common anchors/operator for every component.

    Frame edges have no outward neighbour. Interior anchors are Dirichlet data.
    There is no texture/edge steering in this first experimental implementation.
    """
    anchors = np.asarray(anchors, np.float64)
    known = np.asarray(anchor_mask, bool)
    if anchors.ndim != 3 or anchors.shape[:2] != known.shape or anchors.shape[-1] < 1:
        raise ValueError('Expected component fields and a common anchor mask')
    if known.any() and not np.isfinite(anchors[known]).all():
        raise ValueError('Anchor fields must be finite')
    if not known.any():
        return np.full_like(anchors, np.nan), np.full(known.shape, np.inf), {
            'anchors': 0, 'unknown': known.size, 'relative_residual': None,
            'normalization_error': None, 'available': False}
    out = anchors.copy()
    unknown = ~known
    n = int(unknown.sum())
    residual = 0.
    if n:
        index = np.full(known.shape, -1, np.int64)
        index[unknown] = np.arange(n)
        degree = np.zeros(n)
        rhs = np.zeros((n, anchors.shape[-1]))
        rows, cols = [], []
        for left, right in ((np.s_[:, :-1], np.s_[:, 1:]),
                            (np.s_[:-1, :], np.s_[1:, :])):
            for a, b in ((left, right), (right, left)):
                ia, ib = index[a], index[b]
                use = ia >= 0
                np.add.at(degree, ia[use], 1.)
                boundary = use & (ib < 0)
                np.add.at(rhs, ia[boundary], anchors[b][boundary])
                interior = use & (ib >= 0)
                rows.append(ia[interior])
                cols.append(ib[interior])
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        matrix = coo_matrix((np.r_[-np.ones(len(rows)), degree],
                             (np.r_[rows, np.arange(n)], np.r_[cols, np.arange(n)])),
                            shape=(n, n)).tocsc()
        solution = np.asarray(spsolve(matrix, rhs)).reshape(n, anchors.shape[-1])
        residual = float(np.linalg.norm(matrix @ solution - rhs)
                         / max(np.linalg.norm(rhs), 1e-12))
        if not np.isfinite(solution).all() or residual > 1e-7:
            raise RuntimeError(f'Colour extension failed: residual={residual}')
        out[unknown] = solution
    return out, distance_transform_edt(unknown), {
        'anchors': int(known.sum()), 'unknown': n, 'relative_residual': residual,
        'available': True}


def extend_colour(anchors, anchor_mask, coefficients):
    """Extend positive cameraRGB/Y while retaining the common Y normalization."""
    anchors = np.asarray(anchors, np.float64)
    known = np.asarray(anchor_mask, bool)
    coefficients = np.asarray(coefficients, np.float64)
    if anchors.shape != known.shape + (3,) or coefficients.shape != (3,):
        raise ValueError('Expected a colour field, common anchor mask and three Y coefficients')
    if not np.isfinite(coefficients).all():
        raise ValueError('Y coefficients must be finite')
    if known.any() and (not np.isfinite(anchors[known]).all()
                        or np.any(anchors[known] <= 0)
                        or np.max(abs(anchors[known] @ coefficients - 1)) > 1e-5):
        raise ValueError('Anchors must be positive cameraRGB/Y with coefficients @ q = 1')
    out, distance, info = extend_fields(anchors, known)
    error = float(np.max(abs(out @ coefficients - 1))) if known.any() else None
    if known.any() and (np.min(out) <= 0 or error > 1e-5):
        raise RuntimeError('Common colour extension lost positive normalized colour')
    return out, distance, {**info, 'normalization_error': error}


def estimate_colour(mosaic, cfa, valid, coefficients, *, radius=5, minimum_y=1e-4, noise_variance=None):
    """Make q once from unclipped CFA planes, then freeze and extend it.

    Anchors require a complete radius-neighbourhood of valid RAW samples.
    This intentionally trades anchor density for avoiding clipped-channel fits.
    Optional observation variance weights each measured site; q uncertainty is
    not propagated. Boundary mixing remains a limitation of the model.
    """
    mosaic = np.asarray(mosaic, np.float64)
    cfa = np.asarray(cfa)
    valid = np.asarray(valid, bool)
    coefficients = np.asarray(coefficients, np.float64)
    if mosaic.shape != cfa.shape or valid.shape != mosaic.shape:
        raise ValueError('RAW, CFA and validity must have the same shape')
    if noise_variance is None:
        weights = valid.astype(float)
    else:
        try:
            variance = np.broadcast_to(np.asarray(noise_variance, dtype=np.float64), mosaic.shape)
        except ValueError as exc:
            raise ValueError('noise variance must broadcast to mosaic shape') from exc
        if np.any(~np.isfinite(variance[valid])) or np.any(variance[valid] <= 0):
            raise ValueError('noise variance must be finite and positive on valid sites')
        weights = np.zeros(mosaic.shape, dtype=np.float64)
        np.divide(1., variance, out=weights, where=valid)
    rgb = np.full(mosaic.shape + (3,), np.nan)
    support = np.ones(mosaic.shape, bool)
    for channel in range(3):
        plane, supported, _ = local_plane(mosaic, np.where(cfa == channel, weights, 0.),
                                          radius=radius)
        rgb[..., channel] = plane
        support &= supported
    y = rgb @ coefficients
    complete = cv2.erode(valid.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    anchor_mask = (complete & support & np.isfinite(rgb).all(-1)
                   & (rgb.min(-1) > 0) & (y > minimum_y))
    anchors = np.full_like(rgb, np.nan)
    anchors[anchor_mask] = rgb[anchor_mask] / y[anchor_mask, None]
    q, distance, info = extend_colour(anchors, anchor_mask, coefficients)
    return q, anchor_mask, distance, rgb, info
