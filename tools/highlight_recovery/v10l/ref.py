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


# ---------------------------------------------------------------- 5.13d PD の部品
def phase_period(cfa):
    """CFA の周期 P：Bayer（2×2 の繰り返し）は 2、それ以外（X-Trans）は 6。"""
    return 2 if np.array_equal(cfa[:6, :6], np.tile(cfa[:2, :2], (3, 3))) else 6


def _nblur(a, w):
    return _blur((a * w).astype(np.float32)) / np.maximum(_blur(w), 1e-8)


def psync(h, w0, cfa, P, bycol=False):
    """5.13d：高域 h の「位相に同期した成分」。同じ位相 (y mod P, x mod P) の画素だけで、重み w＝w0／max(blur(h²),1e-12)（逆分散）・ガウス σ＝SIG_REF/P（位相の部分格子上）の
    重み付き平均を作り、全位相の平均（bycol=True は同じ色の位相だけの平均）を引く。標本が少ない所は clip(w0 の密度/A0,0,1) を掛ける。窓が部分格子 H//P*P×W//P*P の外（端の余り）は 0。"""
    H, W = cfa.shape
    if H < P or W < P: return np.zeros((H, W), np.float32)
    w = (w0 / np.maximum(_blur(h * h), 1e-12)).astype(np.float32)
    Hc, Wc = H // P * P, W // P * P; out = np.zeros((H, W), np.float32); sg = SIG_REF / P; subs = []; tn = td = 0
    for py in range(P):
        for px in range(P):
            ws = np.ascontiguousarray(w[py:Hc:P, px:Wc:P]); hs = np.ascontiguousarray(h[py:Hc:P, px:Wc:P], np.float32)
            num = cv2.GaussianBlur(hs * ws, (0, 0), sg); den = cv2.GaussianBlur(ws, (0, 0), sg)
            d0 = cv2.GaussianBlur(np.ascontiguousarray(w0[py:Hc:P, px:Wc:P], np.float32), (0, 0), sg); subs.append((py, px, num, den, d0)); tn = tn + num; td = td + den
    mean = {None: tn / np.maximum(td, 1e-20)}
    if bycol:   # モザイク上の量：引く平均は同じ色の位相だけで取る（色どうしの水準の差は残す）
        for c_ in range(3):
            g_ = [(num, den) for py, px, num, den, d0 in subs if cfa[py, px] == c_]; mean[c_] = sum(x_[0] for x_ in g_) / np.maximum(sum(x_[1] for x_ in g_), 1e-20)
    for py, px, num, den, d0 in subs:
        out[py:Hc:P, px:Wc:P] = np.clip(d0 / A0, 0, 1) * np.where(den > 1e-20, num / np.maximum(den, 1e-20) - mean[int(cfa[py, px]) if bycol else None], 0)
    return out


def lift_measured(m, cfa, sat, s, bn, ctx, x):
    """5.13d 案 G：同色の飽和サイトに囲まれた実測を持ち上げる（上げるだけ）。pr＝_fill3 を実測サイトでも評価、w_c＝clip(den/dk/LATTICE_CONF,0,1)
    （den＝同色の sat サイト密度、dk＝同色のサイト密度、_sepE）、x＝m·exp(w_c·max(pr−ln m,0))。戻り (x の複製に書いたもの, moved[H,W bool])。"""
    H, W = cfa.shape; idx2 = ctx['idx2']; c = cfa.ravel()[idx2].astype(np.int64); n = len(idx2); ar = np.arange(n)
    Ls = np.log(np.maximum(m.ravel()[idx2], EPS)).astype(np.float64); Lo = np.log(np.maximum(bn.reshape(-1, 3)[idx2], EPS)).astype(np.float64); Lo[ar, c] = Ls
    Pf = share(m, cfa, sat, s); Ph = np.stack([p.ravel()[idx2] for p in Pf], 1).astype(np.float64); del Pf
    pr = _fill3(Ls, c, Lo, Ph, ctx['l2'].astype(np.float64)); q = ~sat.ravel()[idx2]
    wf = np.zeros((H, W), np.float32)
    for k in range(3):
        mk = cfa == k; wf[mk] = np.clip(_sepE((sat & mk).astype(np.float32)) / np.maximum(_sepE(mk.astype(np.float32)), 1e-8) / LATTICE_CONF, 0, 1)[mk]
    w = wf.ravel()[idx2].astype(np.float64); up = np.exp(w[q] * np.maximum(pr[q] - Ls[q], 0))
    xg = x.copy(); xg.ravel()[idx2[q]] = (m.ravel()[idx2[q]] * up).astype(np.float32)
    moved = np.zeros(H * W, bool); moved[idx2[q][up > 1.0]] = True
    return xg, moved.reshape(H, W)


def carrier(m, cfa, sat, s):
    """5.13d 担い手の数 c＝clip(φ_R+φ_G+φ_B−1, 0, 1)（f32 [H,W]）。"""
    Pf = share(m, cfa, sat, s); return np.clip(Pf[0] + Pf[1] + Pf[2] - 1, 0, 1).astype(np.float32)


def fill_sync(xb, m, cfa, sat, ctx):
    """5.13d 埋め（c=1 の側）：飽和サイトの λ＝ln x−ℓ_c の同期成分 psync(λ の高域, sat サイト, bycol) を引く（x≥m を保つ）。実測サイトは xb のまま。"""
    H, W = cfa.shape; invf = np.zeros(H * W, np.float32); invf[ctx['idx2']] = 1; invf = invf.reshape(H, W)
    l2f = np.zeros((H * W, 3), np.float32); l2f[ctx['idx2']] = ctx['l2']; lown = np.take_along_axis(l2f, cfa.reshape(-1, 1).astype(np.int64), 1).reshape(H, W)
    lam = (np.log(np.maximum(xb, EPS)) - lown) * invf; Sx = psync((lam - _nblur(lam, invf)) * invf, sat.astype(np.float32), cfa, phase_period(cfa), bycol=True)
    o = xb.copy(); o[sat] = np.maximum(m[sat], xb[sat] * np.exp(-Sx[sat])); return o


def pd_fill(m, cfa, sat, s, bn, ctx, x):
    """5.13d 埋めの全体：案 G の持ち上げ（実測サイト）→ N1L（smooth_fill_edge）と fill_sync を担い手 c で混ぜる。戻り (x_pd, moved)。
    x_pd＝x_N1L＋c(x_同期除去−x_N1L)（sat のサイト）、実測サイトは持ち上げ後の値。"""
    xg, moved = lift_measured(m, cfa, sat, s, bn, ctx, x)
    xj = smooth_fill_edge(xg, m, cfa, sat, ctx); xs = fill_sync(xg, m, cfa, sat, ctx); c = carrier(m, cfa, sat, s)
    xd = (xj + c * (xs - xj)).astype(np.float32); xd[~sat] = xg[~sat]; return xd, moved


def pd_post(V6, m, cfa, sat, s, ctx, beta=0.3):
    """5.13d 後段。V6＝補間値の下限（案 H）済みのデモザイク。模型は同期除去つき（sync=True）の P0＝post_p、VA＝post_a。
    V＝P0＋β_loc(VA−P0)、β_loc＝1−(1−β)c（f32、FMA なし）。案 H の post の後の下限と自色 sat の max(V,m) は呼び出し側（v10l_stage1）。"""
    _, VA = post_a(V6, m, cfa, sat, s, ctx, sync=True); P0 = post_p(V6, m, cfa, sat, s, ctx, lattice_fix=True, sync=True)
    bl = (1 - (1 - np.float32(beta)) * carrier(m, cfa, sat, s))[..., None].astype(np.float32); return (P0 + bl * (VA - P0)).astype(np.float32)


# ---------------------------------------------------------------- 後処理
LATTICE_CONF = 0.25   # 同：自色 sat サイト密度／チャンネルのサイト密度 がこれ以上で全強度


def _post_model(rgb, m, cfa, sat, s, ctx, sync=False):
    """5.13 のモデル出力 o（idx2 の画素、f64 [n2,3]、下限なし）と pi・nat・st（自色の欄は実測なら 1、sat なら 0）。
    sync=True（5.13d PD）：λ の材料 a_k から、色ごとの位相の同期成分 psync(a_k の高域, π_k) を引く（出力の実測成分 ln_k は触らない）。"""
    idx2, l = ctx['idx2'], ctx['l2'].astype(np.float64)
    Pf = share(m, cfa, sat, s); pi = np.stack([p.ravel()[idx2] for p in Pf], 1).astype(np.float64); del Pf
    cc = cfa.ravel()[idx2].astype(np.int64); st = sat.ravel()[idx2]; nat = np.arange(3)[None, :] == cc[:, None]
    pi = np.where(nat, (~st)[:, None].astype(np.float64), pi)
    r = rgb.reshape(-1, 3)[idx2].astype(np.float64); ln = np.log(np.maximum(r, EPS)); a = ln - l
    H, W = cfa.shape
    if sync:
        invf = np.zeros(H * W, np.float32); invf[idx2] = 1; invf = invf.reshape(H, W); P = phase_period(cfa); ac = a.copy()
        for k in range(3):
            Af = np.zeros(H * W, np.float32); Af[idx2] = a[:, k]; Af = Af.reshape(H, W); wk = np.zeros(H * W, np.float32); wk[idx2] = pi[:, k]; wk = wk.reshape(H, W)
            ac[:, k] -= psync((Af - _nblur(Af, invf)) * invf, wk, cfa, P).ravel()[idx2]
        a = ac
    psi = (1 - np.prod(1 - pi, 1))[:, None]; lam = (pi * a).sum(1, keepdims=True) / np.maximum(pi.sum(1, keepdims=True), 1e-12)
    dq = np.zeros(H * W, np.float32); dq[ctx['idx']] = ctx['dq']; dq = dq.reshape(H, W); db = np.zeros((len(idx2), 3))
    for k in range(3):
        mk = (sat & (cfa == k)).astype(np.float32); den = _sepE(mk)
        db[:, k] = np.where(den > 1e-8, _sepE(dq * mk) / np.maximum(den, 1e-8), 0).ravel()[idx2]
    o = np.exp(pi * ln + (1 - pi) * (psi * (lam + l + db) + (1 - psi) * ln))
    return o, pi, nat, st


def _short(o, mm, ownsat):
    """自色 sat のサイトで下限 max(m,o) が戻す対数倍率 r_k=ln max(m,o_k)−ln o_k（他は 0）。"""
    return np.where(ownsat, np.maximum(np.log(np.maximum(np.maximum(mm, o), EPS)) - np.log(np.maximum(o, EPS)), 0), 0.0)


def _spread(rs, nat, st, cfa, idx2):
    """自色 sat のサイトごとの値 rs [n2,3] を正規化ガウシアン（_sepE：σ=1、核 7、0 埋め）で広げ、密度係数 c=clip(den/dk/LATTICE_CONF,0,1) をかけた R_k [n2,3]。"""
    H, W = cfa.shape; Rall = np.zeros((len(idx2), 3))
    for k in range(3):
        sel = nat[:, k] & st; mkk = np.zeros(H * W, np.float32); nm = np.zeros(H * W, np.float32); mkk[idx2[sel]] = 1; nm[idx2[sel]] = rs[sel, k]
        den = _sepE(mkk.reshape(H, W)); num = _sepE(nm.reshape(H, W)); dk = _sepE((cfa == k).astype(np.float32))
        Rk = np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0); c = np.clip(den / np.maximum(dk, 1e-8) / LATTICE_CONF, 0, 1)
        Rall[:, k] = (c * Rk).ravel()[idx2]
    return Rall


def post_p(rgb, m, cfa, sat, s, ctx, lattice_fix=True, return_q=False, sync=False):
    """5.13（v7=True）。lattice_fix=True は 5.13b「格子の直し」（GL の G 側）：モデル出力 o のうち、自色が k で sat のサイトで
    下限 max(m,o_k) が戻した対数倍率 r_k=ln max(m,o_k)−ln o_k を、そのサイトの正規化ガウシアン（_sepE：σ=1、核 7、0 埋め）で R_k に広げ、
    密度係数 c=clip(den/dk/LATTICE_CONF,0,1) をかけて pi_k<1 の画素の k 成分に exp((1−pi_k)·c·R_k) を掛ける。lattice_fix=False は従来（保存済み V10L とビット一致）。
    return_q=True は (out, q) を返す。q＝1−pi（[H,W,3] f64、idx2 の外は 0）で、post_luma の L1（5.14）に渡す。"""
    idx2 = ctx['idx2']; H, W = cfa.shape
    o, pi, nat, st = _post_model(rgb, m, cfa, sat, s, ctx, sync)
    if lattice_fix:
        mm = m.ravel()[idx2].astype(np.float64)
        o = o * np.exp(np.where(pi < 1, _spread(_short(o, mm[:, None], nat & st[:, None]), nat, st, cfa, idx2) * (1 - pi), 0.0))
    o = np.where(nat & st[:, None], np.maximum(o, m.ravel()[idx2][:, None]), o)
    o = np.where(pi >= 1, rgb.reshape(-1, 3)[idx2], o).astype(np.float32)
    out = rgb.copy(); out.reshape(-1, 3)[idx2] = o
    if not return_q: return out
    q = np.zeros((H * W, 3)); q[idx2] = 1 - np.clip(pi, 0, 1)
    return out, q.reshape(H, W, 3)


def post_a(base, m, cfa, sat, s, ctx, sync=False):
    """5.13c 案A。戻り (P, V1)：P＝モデル（下限なし）、V1＝明るさ合わせ（L1）まで済んだ出力。post_p＋post_luma（GL）の代わり。
    モデル o → L1（own_floor なし）→ 不足 r0（自色 sat のサイトの ln max(m,V)−ln V）。r0 を o に足して L1 を再度 → 不足 r1。
    L＝r0²/(r0−r1)（r1≥r0 なら rM、r0=0 なら 0、上限 rM＝o の不足）を o に足して L1 を 3 回目。最後に残った不足を R_k に広げ
    π_k<1 の成分に exp((1−π_k)R_k) を掛け、自色 sat のサイトは max(V,m)。「足す」は o·exp((1−π_k)·spread(·))（π_k≥1 は base）。"""
    idx2 = ctx['idx2']; H, W = cfa.shape
    o, pi, nat, st = _post_model(base, m, cfa, sat, s, ctx, sync)
    r6 = base.reshape(-1, 3)[idx2].astype(np.float64); o = np.where(pi >= 1, r6, o)
    mm = m.ravel()[idx2].astype(np.float64)[:, None]; ownsat = nat & st[:, None]; wX = np.where(pi < 1, 1 - pi, 0.0)
    q = np.zeros((H * W, 3)); q[idx2] = 1 - np.clip(pi, 0, 1); q = q.reshape(H, W, 3)
    def put(v): out = base.copy(); out.reshape(-1, 3)[idx2] = v.astype(np.float32); return out
    def l1(v): return post_luma(base, put(v), cfa, sat, m, False, q).reshape(-1, 3)[idx2].astype(np.float64)
    def pre(L): return np.where(pi >= 1, r6, o * np.exp(wX * _spread(L, nat, st, cfa, idx2)))
    rM = _short(o, mm, ownsat); r0 = _short(l1(o), mm, ownsat); r1 = _short(l1(pre(r0)), mm, ownsat)
    L = np.where(r0 > 0, np.minimum(np.where(r0 > r1, r0 * r0 / np.maximum(r0 - r1, 1e-12), rM), rM), 0.0)
    v = l1(pre(L)); o2 = v * np.exp(wX * _spread(_short(v, mm, ownsat), nat, st, cfa, idx2))
    o2 = np.where(ownsat, np.maximum(o2, mm), o2); o2 = np.where(pi >= 1, v, o2)
    return put(o), put(o2)


def post_luma(base, post, cfa, sat, m=None, own_floor=True, q=None):
    """5.14 P7Yown ＋ 5.15 の 5 の直し。q=None は従来の P7Yown（own_floor=False は保存済み V10L とビット一致）。
    q（[H,W,3]、post_p(return_q=True) の q＝1−π）を渡すと L1：u＝max((Y(V6s)−Y(P))/max(Σ W_k P_k q_k,1e-9), −1)、V1_k＝P_k(1＋q_k·u)。
    own_floor=True：自色が sat の画素で V1_c<m になったら V1_c＝m とし、残り 2 色を従来は倍率
    t＝max((Y(V6s)−W_c·m)/Σ_{他}W_k P_k, 0)、L1 は u2＝max((Y(V6s)−W_c·m−Σ_{他}W_k P_k)/max(Σ_{他}W_k P_k q_k,1e-9), −1)、V1_k＝P_k(1＋q_k·u2) で解き直す。m は f32 のモザイク。"""
    if q is not None: return _post_luma_l1(base, post, cfa, sat, m, own_floor, q)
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


def _post_luma_l1(base, post, cfa, sat, m, own_floor, q):
    """5.14 L1（f4_variants.py の post_luma_L1 と同じ式）。"""
    b = base.astype(np.float64); p = post.astype(np.float64); Yb = b @ _W3; Yp = p @ _W3; ch = (post != base).any(-1)
    D = np.maximum((p * q * _W3).sum(-1), 1e-9); u = np.maximum((Yb - Yp) / D, -1.0); o = p * (1 + q * u[..., None])
    o32 = np.where(ch[..., None], o, base).astype(np.float32)
    if own_floor:
        own = np.arange(3)[None, None, :] == cfa[..., None]
        oc = np.take_along_axis(o32, cfa[..., None].astype(np.int64), 2)[..., 0]
        bind = ch & sat & (oc < m)
        if bind.any():
            Wc = _W3[cfa]; mm = m.astype(np.float64); qo = np.where(own, 0, q); D2 = np.maximum((p * qo * _W3).sum(-1), 1e-9)
            u2 = np.maximum((Yb - Wc * mm - (np.where(own, 0, p) * _W3).sum(-1)) / D2, -1.0)
            o2 = np.where(own, mm[..., None], p * (1 + qo * u2[..., None])).astype(np.float32)
            o32 = np.where(bind[..., None], o2, o32)
    return o32


# ---------------------------------------------------------------- 入口
LUMA_MATCH = 0.3   # 明るさ合わせの強さ β（12/19 ユーザー決定）。V1 = P0 + β(V1_A − P0)。1 で案A、0 で P0（明るさ合わせ前）


def v10l_stage1(m, cfa, s, bn, demosaic_filled, own_floor=True, lattice_fix=True, case_a=True, luma_match=LUMA_MATCH, pd=True):
    """V10L の V1。戻り値 (V1 f32 [H,W,3], debug dict)。
    debug：sat0, tau, near_clip, sat, idx, idx2, phi（idx の [n,3]）, l（f32）, delta（f32）, x（N1L の前）, xp（x'、N1L 後）, V6s, P（PD は moved, xpd も）。
    sat0 が空のときは V1＝bn（ビット一致）。
    pd=True（既定、5.13d PD）：案 G の持ち上げ・位相の偏りの除去・担い手 c による N1L／β の切り替え・案 H の下限。demosaic_filled(x, sat) には x と
      「x を使うサイト」＝sat｜moved（持ち上げた実測サイトを含む）を渡す。lattice_fix・case_a・own_floor は見ない。luma_match は pd_post の β（C++ と同じ）。
    pd=False：従来。lattice_fix=True・case_a=True は案A（5.13c）、case_a=False で GL（5.13b・5.14 L1）、保存済み V10L とのビット一致は lattice_fix=False のとき。
    案A の V1 は V1 = P0 + β(V1_A − P0)（β＝luma_match、P0＝post_p の lattice_fix=True）。β=1 は V1_A そのもの、β=0 は P0。"""
    xp, ctx, dbg = stage1_v10l(m, cfa, s, bn)
    if ctx is None:
        dbg['no_saturated_sites'] = True
        return np.asarray(bn, np.float32), dbg
    sat = dbg['sat']; m32, s64 = np.asarray(m, np.float32), np.asarray(s, np.float64)
    if pd:
        bn = np.asarray(bn, np.float32); xd, moved = pd_fill(m32, cfa, sat, s64, bn, ctx, dbg['x'])
        V6 = demosaic_filled(xd, sat | moved); own = np.arange(3)[None, None, :] == cfa[..., None]
        F = (~own) & (V6 < bn); V6 = np.where(F, bn, V6).astype(np.float32)   # 案 H：補間値は埋める前（bn）を下回らない
        V1 = pd_post(V6, m32, cfa, sat, s64, ctx, beta=luma_match); V1 = np.where(F, np.maximum(V1, bn), V1).astype(np.float32)
        V1 = np.where(own & sat[..., None], np.maximum(V1, m32[..., None]), V1).astype(np.float32)
        dbg.update(V6s=V6, P=None, moved=moved, xpd=xd)
        return V1, dbg
    V6s = demosaic_filled(xp, sat)
    if lattice_fix and case_a:   # 案A
        P, V1 = post_a(V6s, m32, cfa, sat, s64, ctx)
        if luma_match != 1.0:
            P0 = post_p(V6s, m32, cfa, sat, s64, ctx, lattice_fix=True)
            V1 = (P0 + np.float32(luma_match) * (V1 - P0)).astype(np.float32)
    elif lattice_fix:   # GL：post_p は G×(1−π)、post_luma は L1
        P, q = post_p(V6s, m32, cfa, sat, s64, ctx, True, return_q=True)
        V1 = post_luma(V6s, P, cfa, sat, m32, own_floor, q)
    else:
        P = post_p(V6s, m32, cfa, sat, s64, ctx, False)
        V1 = post_luma(V6s, P, cfa, sat, m32, own_floor)
    dbg.update(V6s=V6s, P=P)
    return V1, dbg
