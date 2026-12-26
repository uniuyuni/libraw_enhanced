"""出力向け「局所ハイライト肩」の参照実装 (設計: docs/highlight-recovery/output_tonemap_design.md §2)。

入力: 線形の出力 RGB (float32, HxWx3, >1 あり)。出力: 同じ形で max <= 1。画素ごとのスカラーゲインのみ。
箱フィルタは個数正規化。半径は「全解像の max(W,H) から求め、縮小面の画素で数える」。
設計に無い決め: 非有限値は NaN/-inf -> 0、+inf -> NONFINITE_MAX に置き換える。
"""
import numpy as np

EPS = 0.5 ** 2          # ガイデッドフィルタの eps (log2 段^2)
DOWN = 4
NONFINITE_MAX = 1e6


def shoulder(x, kappa, w):
    """x<=kappa は x、kappa<x<w は 1-(1-kappa)*((w-x)/(w-kappa))^m、x>=w は 1。kappa>=1 は min(x,1)。"""
    x = np.asarray(x, np.float32)
    kappa = np.minimum(np.asarray(kappa, np.float32), np.float32(1.0))
    w = np.float32(w)
    one = np.float32(1.0)
    d = np.maximum(one - kappa, np.float32(1e-6))
    m = (w - kappa) / d
    t = np.clip((w - x) / (w - kappa), 0.0, 1.0)
    y = one - d * t ** m
    y = np.where(kappa >= one - np.float32(1e-6), np.minimum(x, one), y)
    y = np.where(x >= w, one, y)
    return np.where(x <= kappa, x, y).astype(np.float32)


def curve(x, k, w, ceil=1.0):
    """全体カーブ。ceil<1 は肩の上限を ceil にして、明部の正の細部に 1-ceil の余白を残す (白は ceil になる)。"""
    if ceil == 1.0:
        return shoulder(x, k, w)
    x, c = np.asarray(x, np.float32), np.float32(ceil)
    y = c * shoulder(x / c, np.float32(k) / c, np.float32(w) / c)
    return np.where(x <= np.float32(k), x, y)   # 割って掛ける丸めで恒等が崩れないように


def _box1(a, r, axis):
    n = a.shape[axis]
    c = np.cumsum(a, axis=axis, dtype=np.float64)
    pad = list(a.shape)
    pad[axis] = 1
    c = np.concatenate([np.zeros(pad), c], axis=axis)
    i = np.arange(n)
    lo, hi = np.maximum(i - r, 0), np.minimum(i + r + 1, n)
    shape = [1, 1]
    shape[axis] = n
    return (np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)) / (hi - lo).reshape(shape)


def tent(a, r):
    """箱 2 回 (各回とも窓の実画素数で割る)。"""
    for _ in range(2):
        a = _box1(_box1(a, r, 0), r, 1)
    return a


def _down(a, f):
    ys, xs = np.arange(0, a.shape[0], f), np.arange(0, a.shape[1], f)
    s = np.add.reduceat(np.add.reduceat(a.astype(np.float64), ys, axis=0), xs, axis=1)
    cy = np.diff(np.append(ys, a.shape[0]))
    cx = np.diff(np.append(xs, a.shape[1]))
    return s / (cy[:, None] * cx[None, :])


def _up(s, h, w, f):
    """画素中心をそろえた双線形拡大。"""
    def axis_weights(n, ns):
        t = np.clip((np.arange(n) + 0.5) / f - 0.5, 0, ns - 1)
        i0 = np.minimum(t.astype(np.int64), max(ns - 2, 0))
        return i0, np.minimum(i0 + 1, ns - 1), (t - i0).astype(np.float32)
    s = s.astype(np.float32)
    y0, y1, fy = axis_weights(h, s.shape[0])
    x0, x1, fx = axis_weights(w, s.shape[1])
    rows = s[y0] + (s[y1] - s[y0]) * fy[:, None]
    return rows[:, x0] + (rows[:, x1] - rows[:, x0]) * fx[None, :]


def guided_base(L, r, eps=EPS):
    """縮小面の自己ガイドのガイデッドフィルタの係数を全解像へ戻し、a*L+b を返す。"""
    s = _down(L, DOWN)
    mean = tent(s, r)
    var = np.maximum(tent(s * s, r) - mean * mean, 0.0)
    a = var / (var + eps)
    b = (1.0 - a) * mean
    h, w = L.shape
    return _up(tent(a, r), h, w, DOWN) * L + _up(tent(b, r), h, w, DOWN)


def radius(h, w):
    return max(2, int(round(max(h, w) / 1000)))


def apply(rgb, k=0.35, white_ev=2.0, alpha=0.7, return_gain=False,
          beta=1.0, tau=0.25, ceil=1.0, eps=EPS):
    """beta>1: 細部 D (段) を D*(1+(beta-1)*D^2/(D^2+tau^2)) に強める (tau 段未満はノイズ扱いで強めない)。"""
    rgb = np.nan_to_num(np.asarray(rgb, np.float32), nan=0.0, posinf=NONFINITE_MAX, neginf=0.0)
    h, w = rgb.shape[:2]
    k32, W = np.float32(k), np.float32(2.0 ** white_ev)
    N = np.maximum(rgb.max(axis=-1), 0.0)
    L = np.log2(np.maximum(N, k32 / 8))
    Blog = guided_base(L, radius(h, w), eps).astype(np.float32)
    D = np.float32(alpha) * (L - Blog)
    if beta != 1.0:
        D2 = D * D
        D *= 1 + np.float32(beta - 1) * D2 / (D2 + np.float32(tau * tau))
        del D2
    Blog = L - D
    Bh = np.maximum(np.exp2(Blog), k32)
    kappa = curve(Bh, k32, W, ceil)
    N1 = N * (kappa / Bh)
    Np = shoulder(N1, kappa, W)
    gain = np.where(N > 0, Np / np.where(N > 0, N, 1), 1.0).astype(np.float32)
    out = np.minimum(rgb * gain[..., None], np.float32(1.0))
    return (out, gain) if return_gain else out
