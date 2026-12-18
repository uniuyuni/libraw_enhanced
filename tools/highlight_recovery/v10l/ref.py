"""V10L（デモザイク前の段 1 から V1 まで）の固定した Python 参照。設計書 5 節・付録 A。

試作 hl_site.py の V10L 経路（run_v10.py --fill smoothL --post p7yown --nc 3）が通る分岐だけを、
分岐を固定した純粋関数として写したもの。式・定数・演算の順は試作のまま（変えない）。グローバル状態を持たない。
  stage1_v4(v6=True, v7=True, v9='L', near_clip=3) ＋ site_sat ＋ near_clip_sat(k=3) ＋ smooth_fill(edge=True)
  ＋ post_p(v7=True) ＋ post_luma、下位：_sepE / _pyramid / _fill3 / share / own_place。
試作の dense()／_sep()（set_sig0(2.0, 6)）と AMODE は、診断の統計（diag）にしか使われず V1 に影響しないので写していない。
入力：m（WB 後の線形モザイク f32）、cfa（0/1/2）、s（チャンネルごとの飽和水準 f64、無ければ NaN）、bn（飽和を直す前のデモザイク f32 [H,W,3]）。
デモザイクは demosaic(x_filled, sat) -> [H,W,3] f32 として外から渡す（x_filled＝WB 後、飽和サイトだけ埋めた値のモザイク）。
  sat を渡すのは、実測サイトをビット一致で元の配列から取るため（試作の demos_filled と同じ）。
"""
import numpy as np
import cv2

EPS = 1e-6
BIN, TOP_EPS, BASE, HILL_MULT, HILL_MIN = 0.002, 2e-5, (0.90, 0.96), 2.0, 16
SIG0, SIG_CHI, FLOOR = 2.0, 0.15, 1e-3
N_LEVELS, SIG_REF, FADE_N, A0 = 9, 64.0, 1, 0.05
SIG_E, RAD_E, Q_E, D_REL, P_BRIGHT = 1.0, 3, 4.0, 3.0, 3.0
NC_STEP, NC_RANGE, NC_FIT0, NC_Z, NC_K = 0.0005, 0.03, 0.015, 3.0, 3.0
_GE = cv2.getGaussianKernel(2 * RAD_E + 1, SIG_E).astype(np.float32)
_W3 = np.array([0.2126, 0.7152, 0.0722])


# ---------------------------------------------------------------- 飽和サイト
def site_sat(m, cfa, s):
    """5.2。戻り値 (sat0[bool], tau[3] f64、飽和なしのチャンネルは NaN)。"""
    H, W = cfa.shape; top = 1.0 - TOP_EPS; nb = int(round((top - BASE[0]) / BIN)); sat = np.zeros((H, W), bool); tau = np.full(3, np.nan)
    for k in range(3):
        if not np.isfinite(s[k]): continue
        mk = cfa == k; t = m[mk].astype(np.float64) / s[k]
        if not (t >= top).any(): continue
        j = np.floor((top - t) / BIN).astype(np.int64)
        h = np.bincount(j[(j >= 0) & (j < nb)], minlength=nb); h0 = float(np.median(h[int(round((top - BASE[1]) / BIN)):]))
        n = 0
        while n < nb and h[n] > max(HILL_MULT * h0, HILL_MIN): n += 1
        tau[k] = top - n * BIN; sat |= mk & (m >= np.float32(tau[k] * s[k]))
    return sat, tau


def near_clip_sat(m, cfa, s, sat, tau, k=NC_K):
    """5.3。戻り値 (sat2, info)。"""
    n9 = cv2.boxFilter(sat.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) > 0.5
    sat2 = sat.copy(); info = []; ed = np.arange(0, NC_RANGE + 1e-9, NC_STEP); xc = 0.5 * (ed[1:] + ed[:-1]); w = xc >= NC_FIT0
    for c in range(3):
        if not np.isfinite(tau[c]): info.append(None); continue
        mk = (cfa == c) & ~sat & n9; t = m / np.float32(s[c]); d = np.float32(tau[c]) - t
        h, _ = np.histogram(d[mk & (d > 0) & (d < NC_RANGE)], ed)
        base = np.maximum(np.polyval(np.polyfit(xc[w], h[w], 1), xc), 0); e = h - base; sig = e > NC_Z * np.sqrt(np.maximum(base, 1))
        last, miss = -1, 0
        for i in range(len(h)):
            if sig[i]: last, miss = i, 0
            else:
                miss += 1
                if miss >= 3 or (last < 0 and i >= 2): break
        if last < 0: info.append(dict(lam=0.0, band=float(tau[c]), n=0)); continue
        ep = np.maximum(e[:last + 1], 0); lam = float((xc[:last + 1] * ep).sum() / ep.sum()); band = float(tau[c]) - k * lam
        q = mk & (t >= np.float32(band)); sat2 |= q; info.append(dict(lam=lam, band=band, n=int(q.sum())))
    return sat2, info


# ---------------------------------------------------------------- 下位
def _sepE(a):
    return cv2.sepFilter2D(a, cv2.CV_32F, _GE, _GE, borderType=cv2.BORDER_CONSTANT)


def _blur(p):
    return cv2.GaussianBlur(p, (0, 0), SIG0, borderType=cv2.BORDER_REFLECT)


def own_place(m, cfa, sat, s):
    """5.4 の M_k（実測のべき平均の対数）。V10L が使うのは M だけ。"""
    vq = np.maximum(m, 0).astype(np.float32) ** np.float32(Q_E); M = []
    for k in range(3):
        al = cfa == k; me = al & ~sat; Sm = _sepE(vq * me); Nm = _sepE(me.astype(np.float32))
        M.append((np.log(np.maximum(Sm / np.maximum(Nm, 1e-8), np.float32(EPS ** Q_E))) / Q_E).astype(np.float32)); del al, me, Sm, Nm
    return M


def share(m, cfa, sat, s):
    """5.4 の φ_k（全画面、[3]）。"""
    v = np.maximum(m, 0).astype(np.float32); P = []
    for k in range(3):
        al = cfa == k; Sm = _sepE(v * (al & ~sat))
        Ss = _sepE((al & sat).astype(np.float32)) * np.float32(s[k]) if np.isfinite(s[k]) else np.zeros_like(Sm)
        P.append(np.where(Sm + Ss > 1e-30, Sm / np.maximum(Sm + Ss, 1e-30), 1).astype(np.float32)); del al, Sm, Ss
    return P


def _pyramid(a, chans, idx):
    """5.6 のピラミッド（fade なし）。戻り値：idx での（確信度つきの値のリスト, C, 実効の距離）。"""
    P = [a] + [a * c for c in chans]; S = []
    for l in range(N_LEVELS):
        P = [_blur(p) for p in P]; S.append(P)
        if l + 1 < N_LEVELS: P = [cv2.resize(p, ((p.shape[1] + 1) // 2, (p.shape[0] + 1) // 2), interpolation=cv2.INTER_AREA) for p in P]
    Q = None
    for l in range(N_LEVELS - 1, -1, -1):
        Al = S[l][0]; sig = SIG0 * 2 ** l; c = 1.0 * np.clip(Al / A0, 0, 1); den = np.maximum(Al, 1e-12)
        new = [p / den for p in S[l][1:]] + [np.ones_like(Al), np.full_like(Al, sig)]; S[l] = None
        Q = [c * n for n in new] if Q is None else [c * n + (1 - c) * cv2.resize(q, (Al.shape[1], Al.shape[0]), interpolation=cv2.INTER_LINEAR) for n, q in zip(new, Q)]
    out = [q.ravel()[idx].astype(np.float64) for q in Q]
    return out[:-2], out[-2], out[-1] / np.maximum(out[-2], 1e-12)


def _fill3(Ls, c, Lo, Ph, lb):
    """5.9。Lo, Ph, lb は [n,3]。ln x＝Ψ·Λ_m＋(1−Ψ)·Λ_b＋ℓ_c。"""
    n = len(c); ar = np.arange(n); e = np.where(c == 0, 1, 0); d = np.where(c == 2, 1, 2)
    a = Lo - lb; a[ar, c] = Ls - lb[ar, c]; Lb = a.max(1)
    pe, pd = Ph[ar, e], Ph[ar, d]; Lm = (pe * a[ar, e] + pd * a[ar, d]) / np.maximum(pe + pd, 1e-12); psi = 1 - (1 - pe) * (1 - pd)
    return psi * Lm + (1 - psi) * Lb + lb[ar, c]


# ---------------------------------------------------------------- 段 1（V10L 固定）
def stage1_v10l(m, cfa, s, lo):
    """段 1（デモザイク前）。stage1_v4(v6=True, v7=True, v9='L', near_clip=3) の分岐固定。
    戻り値 (x', ctx, dbg)。飽和サイトが無ければ (m, None, dbg)。lo＝bn（飽和を直す前のデモザイク）。"""
    m = np.asarray(m, np.float32); s = np.asarray(s, np.float64)
    sat0, tau = site_sat(m, cfa, s); dbg = dict(sat0=sat0, tau=tau)
    sat = sat0
    if sat.any(): sat, ncinfo = near_clip_sat(m, cfa, s, sat, tau, NC_K); dbg['near_clip'] = ncinfo
    dbg['sat'] = sat
    if not sat.any(): return m, None, dbg
    H, W = cfa.shape; L = np.log(np.maximum(m, EPS))
    idx = np.flatnonzero(sat.ravel()); c = cfa.ravel()[idx].astype(np.int64); n = len(idx); ar = np.arange(n); Ls = L.ravel()[idx].astype(np.float64)
    Lo = np.log(np.maximum(lo.reshape(-1, 3)[idx], EPS)).astype(np.float64); Lo[ar, c] = Ls
    e = np.where(c == 0, 1, 0); d = np.where(c == 2, 1, 2)
    Mf = own_place(m, cfa, sat, s); Pf = share(m, cfa, sat, s)
    anyp = (Pf[0] < 1) | (Pf[1] < 1) | (Pf[2] < 1); anyp.ravel()[idx] = True
    idx2 = np.flatnonzero(anyp.ravel()); del anyp; pos = np.searchsorted(idx2, idx); n2 = len(idx2)
    Ph = np.stack([x.ravel()[idx] for x in Pf], 1).astype(np.float64); del Pf
    A = float(np.nanmax(s)); far = cv2.distanceTransform((~sat).astype(np.uint8), cv2.DIST_L2, 5) >= D_REL; lnfl = np.float32(np.log(FLOOR * A))
    t5 = np.full((H, W), np.inf, np.float32)
    for k in range(3):
        if np.isfinite(s[k]): t5 = np.minimum(t5, np.exp(Mf[k]) / np.float32(s[k]))
    t5 *= np.float32(np.nanmax(s) / np.nanmin(s))
    t4 = np.zeros((H, W), np.float32)
    for k in range(3):
        if np.isfinite(s[k]): t4 = np.maximum(t4, np.exp(Mf[k]) / np.float32(s[k]))
    tm = np.minimum(t4, t5)
    a = np.where(far & (Mf[0] > lnfl) & (Mf[1] > lnfl) & (Mf[2] > lnfl), np.clip(tm, 0, 1) ** np.float32(P_BRIGHT), 0).astype(np.float32); del tm, far
    u = Mf[0] - Mf[1]; v = Mf[2] - Mf[1]
    B = [_blur(x) for x in (a, a * u, a * v, a * (u * u + v * v))]; den = np.maximum(B[0], 1e-12); var = np.maximum(B[3] / den - (B[1] / den) ** 2 - (B[2] / den) ** 2, 1e-12); del B, den
    q = a > 0; hh, ee = np.histogram(np.log(var[q]), 600, weights=a[q].astype(np.float64)); v0 = float(np.exp(ee[np.searchsorted(np.cumsum(hh), 0.5 * hh.sum()) + 1])); a *= np.minimum(1, v0 / var); del var, q
    (Qu, Qv), C2, _ = _pyramid(a, [u, v], idx2); del a, u, v, Mf
    Cs = np.maximum(C2, 1e-12); lbb2 = np.stack([Qu / Cs, np.zeros(n2), Qv / Cs], 1); cf = np.minimum(1, C2[pos]); lbb = lbb2[pos]
    dl = (Lo[ar, e] - Lo[ar, d]) - (lbb[ar, e] - lbb[ar, d]); chk = np.exp(-dl * dl / (2 * SIG_CHI ** 2)); w = Ph[ar, e] * Ph[ar, d] * cf
    wf = np.zeros(H * W, np.float32); cf_ = np.zeros(H * W, np.float32); wf[idx] = w; cf_[idx] = chk
    (K,), CK2, _ = _pyramid(wf.reshape(H, W), [cf_.reshape(H, W)], idx2); del wf, cf_
    kap2 = K + (1 - CK2) * 0.0
    t = Lo.copy(); t[ar, c] = 0.5 * (Lo[ar, e] + Lo[ar, d])
    wm = np.zeros(H * W, np.float32); a1 = wm.copy(); a2 = wm.copy(); wM = Ph[ar, e] * Ph[ar, d]
    wM = wM * np.minimum(1, np.exp(t[ar, c] - Ls)) ** P_BRIGHT
    wm[idx] = wM; a1[idx] = t[:, 0] - t[:, 1]; a2[idx] = t[:, 2] - t[:, 1]
    (QuM, QvM), CM2, _ = _pyramid(wm.reshape(H, W), [a1.reshape(H, W), a2.reshape(H, W)], idx2); del wm, a1, a2
    lM2 = np.stack([QuM, np.zeros(n2), QvM], 1) / np.maximum(CM2, 1e-12)[:, None]
    wF2 = kap2 * np.minimum(1, C2 / A0); l2 = wF2[:, None] * lbb2 + (1 - wF2)[:, None] * lM2
    lb = l2[pos]
    pr = _fill3(Ls, c, Lo, Ph, lb); lnx = np.maximum(Ls, pr)
    out = m.copy(); mv = m.ravel()[idx]; out.ravel()[idx] = np.where(pr > Ls, np.maximum(np.exp(lnx).astype(np.float32), mv), mv)
    ctx = dict(idx2=idx2, l2=l2.astype(np.float32), idx=idx, dq=(Ph[ar, e] * Ph[ar, d] * np.maximum(Ls - pr, 0)).astype(np.float32))
    xs = smooth_fill_edge(out, m, cfa, sat, ctx)
    dbg.update(idx=idx, idx2=idx2, phi=Ph, l=ctx['l2'], delta=ctx['dq'], x=out, xp=xs)
    return xs, ctx, dbg


def smooth_fill_edge(x, m, cfa, sat, ctx):
    """5.11 N1L（smooth_fill(edge=True)）。"""
    H, W = cfa.shape; valid = np.zeros(H * W, np.float32); valid[ctx['idx2']] = 1; valid = valid.reshape(H, W)
    l = np.zeros((H * W, 3), np.float32); l[ctx['idx2']] = ctx['l2']; lo = np.take_along_axis(l, cfa.reshape(-1, 1).astype(np.int64), 1).reshape(H, W)
    lam = np.exp(np.log(np.maximum(x, EPS)) - lo); den = _sepE(valid)
    xs = _sepE(lam * valid) / np.maximum(den, 1e-8) * np.exp(lo); o = x.copy(); q = sat & (den > 1e-6); o[q] = np.maximum(m[q], xs[q])
    d = cv2.distanceTransform(sat.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); w = np.clip(1 - d / np.float32(RAD_E), 0, 1).astype(np.float32); o[q] = np.maximum(m[q], w[q] * o[q] + (1 - w[q]) * x[q])
    return o


# ---------------------------------------------------------------- 後処理
def post_p(rgb, m, cfa, sat, s, ctx):
    """5.13（v7=True）。"""
    idx2, l = ctx['idx2'], ctx['l2'].astype(np.float64)
    Pf = share(m, cfa, sat, s); pi = np.stack([p.ravel()[idx2] for p in Pf], 1).astype(np.float64); del Pf
    cc = cfa.ravel()[idx2].astype(np.int64); st = sat.ravel()[idx2]; nat = np.arange(3)[None, :] == cc[:, None]
    pi = np.where(nat, (~st)[:, None].astype(np.float64), pi)
    r = rgb.reshape(-1, 3)[idx2].astype(np.float64); ln = np.log(np.maximum(r, EPS)); a = ln - l
    psi = (1 - np.prod(1 - pi, 1))[:, None]; lam = (pi * a).sum(1, keepdims=True) / np.maximum(pi.sum(1, keepdims=True), 1e-12)
    H, W = cfa.shape; dq = np.zeros(H * W, np.float32); dq[ctx['idx']] = ctx['dq']; dq = dq.reshape(H, W); db = np.zeros((len(idx2), 3))
    for k in range(3):
        mk = (sat & (cfa == k)).astype(np.float32); den = _sepE(mk)
        db[:, k] = np.where(den > 1e-8, _sepE(dq * mk) / np.maximum(den, 1e-8), 0).ravel()[idx2]
    o = np.exp(pi * ln + (1 - pi) * (psi * (lam + l + db) + (1 - psi) * ln))
    o = np.where(nat & st[:, None], np.maximum(o, m.ravel()[idx2][:, None]), o)
    o = np.where(pi >= 1, rgb.reshape(-1, 3)[idx2], o).astype(np.float32)
    out = rgb.copy(); out.reshape(-1, 3)[idx2] = o
    return out


def post_luma(base, post, cfa, sat, m=None, own_floor=True):
    """5.14 P7Yown ＋ 5.15 の 5 の直し。own_floor=False は従来（保存済み V10L とビット一致）。
    own_floor=True：自色が sat の画素で V1_c<m になったら V1_c＝m とし、残り 2 色の倍率を
    t＝max((Y(V6s)−W_c·m)/Σ_{他}W_k P_k, 0)（分母は 1e-9 で下限）で解き直す。m は f32 のモザイク。"""
    b = base.astype(np.float64); p = post.astype(np.float64); Yb = b @ _W3; Yp = np.maximum(p @ _W3, 1e-9); ch = (post != base).any(-1)
    nat = (np.arange(3)[None, None, :] == cfa[..., None]) & ~sat[..., None]; fix = (np.where(nat, p, 0) * _W3).sum(-1); rest = np.maximum((np.where(nat, 0, p) * _W3).sum(-1), 1e-9)
    t = np.maximum((Yb - fix) / rest, 0.0); o = np.where(nat, p, p * t[..., None])
    o32 = np.where(ch[..., None], o, base).astype(np.float32)
    if own_floor:
        own = np.arange(3)[None, None, :] == cfa[..., None]
        oc = np.take_along_axis(o32, cfa[..., None].astype(np.int64), 2)[..., 0]
        bind = ch & sat & (oc < m)
        if bind.any():
            restc = np.maximum((np.where(own, 0, p) * _W3).sum(-1), 1e-9)
            Wc = _W3[cfa]; mm = m.astype(np.float64)
            t2 = np.maximum((Yb - Wc * mm) / restc, 0.0)
            o2 = np.where(own, mm[..., None], p * t2[..., None]).astype(np.float32)
            o32 = np.where(bind[..., None], o2, o32)
    return o32


# ---------------------------------------------------------------- 入口
def v10l_stage1(m, cfa, s, bn, demosaic_filled, own_floor=True):
    """V10L の V1。戻り値 (V1 f32 [H,W,3], debug dict)。
    debug：sat0, tau, near_clip, sat, idx, idx2, phi（idx の [n,3]）, l（f32）, delta（f32）, x（N1L の前）, xp（x'、N1L 後）, V6s, P。
    sat0 が空のときは V1＝bn（ビット一致）。"""
    xp, ctx, dbg = stage1_v10l(m, cfa, s, bn)
    if ctx is None:
        dbg['no_saturated_sites'] = True
        return np.asarray(bn, np.float32), dbg
    sat = dbg['sat']
    V6s = demosaic_filled(xp, sat)
    P = post_p(V6s, np.asarray(m, np.float32), cfa, sat, np.asarray(s, np.float64), ctx)
    V1 = post_luma(V6s, P, cfa, sat, np.asarray(m, np.float32), own_floor)
    dbg.update(V6s=V6s, P=P)
    return V1, dbg
