"""Experimental RAW-observed scalar highlight correction; camera RGB is linear.

The same scalar is applied to all camera channels. This is an ROI experiment,
not an implementation in the application pipeline.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, LinearOperator

LOG_CAP = .5 * np.log(2.)


def solve_scalar(candidate, weight, transform, observation, confidence, *, radius=24., tolerance=1e-6):
    """Minimize a positive edge-aware quadratic with zero Dirichlet at weight 0."""
    candidate = np.asarray(candidate, np.float32)
    weight = np.asarray(weight, np.float64)
    observation = np.asarray(observation, np.float64)
    confidence = np.asarray(confidence, np.float64)
    coeff = np.array([.2126, .7152, .0722]) @ transform
    y = candidate @ coeff
    valid = (candidate.min(axis=-1) > 1e-6) & (y > 1e-6) & np.isfinite(candidate).all(axis=-1)
    active = valid & (weight > 0)
    n = int(active.sum())
    u = np.zeros(weight.shape, np.float64)
    if n == 0 or not np.any(confidence[active] > 0):
        return candidate.copy(), u, dict(active=n, iterations=0, relative_residual=0.)
    intensity = cv2.GaussianBlur(np.log(np.maximum(y, 1e-6)), (0, 0), 2.)
    edges = [radius**2 * np.exp(-np.square(np.diff(intensity, axis=1) / .12)),
             radius**2 * np.exp(-np.square(np.diff(intensity, axis=0) / .12))]
    edges[0] *= valid[:, :-1] & valid[:, 1:]
    edges[1] *= valid[:-1, :] & valid[1:, :]
    index = np.full(weight.shape, -1, np.int32)
    index[active] = np.arange(n)
    degree = np.zeros(weight.shape, np.float64)
    rows, cols, values = [], [], []
    for a, b, edge in [(np.s_[:, :-1], np.s_[:, 1:], edges[0]),
                       (np.s_[:-1, :], np.s_[1:, :], edges[1])]:
        degree[a] += edge
        degree[b] += edge
        ia, ib = index[a], index[b]
        both = (ia >= 0) & (ib >= 0)
        rows.extend((ia[both], ib[both]))
        cols.extend((ib[both], ia[both]))
        values.extend((-edge[both], -edge[both]))
    mass = np.maximum(confidence[active], 0.)
    diagonal = degree[active] + .1 / np.maximum(weight[active], .01)**2 + mass
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    matrix += diags(diagonal)
    rhs = mass * np.clip(observation[active], -LOG_CAP, LOG_CAP)
    preconditioner = LinearOperator(matrix.shape, matvec=lambda v: v / diagonal, dtype=np.float64)
    iterations = [0]
    def count(_):
        iterations[0] += 1
    solution, status = cg(matrix, rhs, M=preconditioner, rtol=tolerance, atol=1e-10,
                          maxiter=4000, callback=count)
    residual = float(np.linalg.norm(matrix @ solution - rhs) / max(np.linalg.norm(rhs), 1e-12))
    if status != 0 or not np.isfinite(solution).all():
        raise RuntimeError(f'Scalar field failed to converge: {status}, residual={residual}')
    u[active] = solution
    out = candidate * np.exp(u[..., None])
    if not np.isfinite(out).all() or np.max(np.abs(u)) > LOG_CAP + 1e-5:
        raise RuntimeError('Scalar output is nonfinite or violates the gain bound')
    return out.astype(np.float32), u, dict(active=n, iterations=iterations[0], relative_residual=residual)


def raw_observations(candidate, mosaic, cfa, clipped, wb, ceiling, clip_upper):
    """Combine only measured CFA components, normalizing local colour density."""
    cfa = np.asarray(cfa, np.intp)
    raw = np.asarray(mosaic, np.float64)
    own = np.take_along_axis(candidate, cfa[..., None], axis=-1)[..., 0]
    ratio = raw / np.asarray(ceiling)[cfa]
    upper = np.minimum(np.asarray(clip_upper, np.float64), 1.)[cfa]
    lower = .9 * upper
    s = np.clip((ratio - lower) / np.maximum(upper - lower, 1e-8), 0, 1)
    head = 1 - s*s*(3 - 2*s)
    valid = (~clipped & np.isfinite(raw) & np.isfinite(own) & (raw > 0) & (own > 1e-6)
             & np.isfinite(ratio) & (upper > 0))
    q = np.zeros_like(raw)
    q[valid] = head[valid] * ratio[valid] / (ratio[valid] + .002)
    t = np.zeros_like(raw)
    t[valid] = np.log(raw[valid] * np.asarray(wb)[cfa[valid]] / own[valid])
    blur = lambda a: cv2.boxFilter(a, -1, (7, 7), normalize=True, borderType=cv2.BORDER_REFLECT)
    density, means = [], []
    for c in range(3):
        sites = (cfa == c).astype(np.float64)
        weighted = blur(sites * q)
        density.append(weighted / np.maximum(blur(sites), 1e-12))
        means.append(blur(sites * q * t) / np.maximum(weighted, 1e-12))
    density = np.stack(density, axis=-1)
    means = np.stack(means, axis=-1)
    total = density.sum(axis=-1)
    mean = (density * means).sum(axis=-1) / np.maximum(total, 1e-12)
    variance = (density * (means - mean[..., None])**2).sum(axis=-1) / np.maximum(total, 1e-12)
    agreement = 1 / (1 + variance / (.25 * np.log(2.))**2)
    mass = density * agreement[..., None]
    bounded = LOG_CAP * np.tanh(means / LOG_CAP)
    confidence = mass.sum(axis=-1)
    target = (mass * bounded).sum(axis=-1) / np.maximum(confidence, 1e-12)
    return target, confidence, agreement
