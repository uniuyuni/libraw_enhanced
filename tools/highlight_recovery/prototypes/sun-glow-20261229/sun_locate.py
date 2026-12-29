"""sun glow 段階 1：太陽の位置の自動推定 locate_sun（設計 6.2〜6.4 節、付録 B、17.1 節）。
等倍の before を 1/4 に縮小（q4）した上で、画面全体の「直線の投票」を光条（ray）と勾配（grad）で 1 回ずつ行う。
座標はセンサー座標（回転前）。移植元：rho/sun/ray/ray_probe.py・ray_global.py・ray_prep.py（同じ計算）。"""
import math
from dataclasses import dataclass, field
import numpy as np, cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
import sun_exif as X

VERSION = 's1-2'
# ---- 事前に決めた定数（設計 付録 B）。測定の結果を見て変えない ----
B = 4                        # 解析の縮小（等倍の 1/4、面積平均）
AB = 2                       # 投票の升目（q4 の 2 画素＝等倍 8 px）
K = 12                       # 向きの区間数
MINCORE = 3000               # 候補の芯の下限（等倍 px）
MAXCOMP = 8                  # 候補の個数
REG_MUL, REG_MIN = 2.0, 80.0 # 標本の範囲：成分から max(2·等価半径, 80 q4 px)
SIG_MUL = (1.0, 2.0)         # 光条の σ＝max(2, m·r_sun/4) q4 px
SIG_G = 12.0                 # 勾配の σ（q4 px）
ANISO = 2.0                  # 線らしさ −λmin > 2·|λmax|
SAT_MARGIN = 3               # 飽和から除く距離（q4 px）
NMAX, CAP_PCT = 60000, 95    # 標本の上限、重みの頭打ち（95% 点）
TMIN, L_FRAC = 8, 0.35       # 線の長さ 8〜0.35×対角線（q4 px）、刻みは AB
BLUR = 2.0                   # 向きごとのぼかし（升）
FAR_FRAC = 0.08              # 「離れた所」＝升目の対角線の 8% より遠く
SEARCH_MUL = 2.0             # 山を探す範囲：候補の芯から 2·r_sun
# ---- 合否（設計 6.3 節の表。幅の行は 17.1 節で合否から外した）----
PEAK_BG_MIN = 3.0            # 山 ÷ 背景 ≥
SECOND_MAX = 0.7             # 2 番目 ÷ 山 ≤
NDIR_MIN = 3                 # 3 方向以上
EDGE_MIN = 1.0               # 芯の縁からの距離 ≥ 1·r_sun
GRAD_WIDTH_MAX = 4.0         # 勾配だけ u ≤ 4·r_sun（設計 17.2、s1-2）。光条はあいまいな山を受け入れる（17.1）
THR = dict(in_core=True, peak_bg=PEAK_BG_MIN, second=SECOND_MAX, n_dir=NDIR_MIN, edge=EDGE_MIN, grad_width=GRAD_WIDTH_MAX)
# ---- まとめ方（設計 6.4 節・17.1 節）----
AGREE_MUL = 3.0              # 一致の距離 3·r_sun
AMBIG_MUL = 4.0              # u > 4·r_sun ならあいまい
RHALF_MUL = 1.25             # R_half＝1.25·r_sun ＋ max(0, u − 4·r_sun)


@dataclass
class SunLocation:
    passed: bool
    p: tuple = None          # (y, x) 等倍センサー px
    r_sun: float = None
    cue: str = None          # 'ray' / 'grad' / 'both'
    reason: str = ''
    ambiguous: bool = False
    u_px: float = None
    r_half_px: float = None
    k: float = None
    stats: dict = field(default_factory=dict)
    version: str = VERSION


# ------------------------------------------------------------------ 投票（ray_probe.py と同じ計算）
def nconv(a, m, s):
    return gaussian_filter(np.where(m, a, 0).astype(np.float32), s) / np.maximum(gaussian_filter(m.astype(np.float32), s), 1e-4)


def ridge(l, free, sig):
    Ls = nconv(l, free, sig); gy, gx = np.gradient(Ls); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
    tr = gxx + gyy; df = np.sqrt(((gxx - gyy) / 2) ** 2 + gxy ** 2); lmin = tr / 2 - df; lmax = tr / 2 + df
    th = 0.5 * np.arctan2(2 * gxy, gxx - gyy)
    st = np.where((lmin < 0) & (-lmin > ANISO * np.abs(lmax)), -lmin * sig * sig, 0)
    return st, th


def vote(py, px, th, wt, ah, aw, L):
    acc = np.zeros((K, ah, aw), np.float32); ob = (np.floor((th % np.pi) / np.pi * K).astype(np.int64)) % K
    ts = np.concatenate([np.arange(-L, -TMIN + 1, AB), np.arange(TMIN, L + 1, AB)]).astype(np.float32)
    dy, dx = np.sin(th), np.cos(th)
    for i in range(0, len(py), 4000):
        s = slice(i, i + 4000)
        yy = ((py[s, None] + dy[s, None] * ts) / AB).astype(np.int64); xx = ((px[s, None] + dx[s, None] * ts) / AB).astype(np.int64)
        ok = (yy >= 0) & (yy < ah) & (xx >= 0) & (xx < aw)
        idx = (ob[s, None] * ah + yy) * aw + xx
        acc += np.bincount(idx[ok], weights=np.broadcast_to(wt[s, None], idx.shape)[ok], minlength=K * ah * aw).reshape(K, ah, aw).astype(np.float32)
    return np.stack([gaussian_filter(a, BLUR) for a in acc])


def peak_stats(acc, valid):
    sc = np.sqrt(acc).sum(0) ** 2 / K; sc = np.where(valid, sc, 0)
    iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape); pk = float(sc[iy, ix])
    bg = float(np.median(sc[valid & (sc > 0)])) if (valid & (sc > 0)).any() else 0.0
    yy, xx = np.mgrid[0:sc.shape[0], 0:sc.shape[1]]; far = np.hypot(yy - iy, xx - ix) > FAR_FRAC * np.hypot(*sc.shape)
    p2 = float(sc[far].max()) if far.any() else 0.0
    a = acc[:, iy, ix]; ndir = int((a > 0.25 * a.max()).sum()) if a.max() > 0 else 0
    return sc, (iy, ix), dict(peak=pk, peak_over_bg=pk / max(bg, 1e-9), second_over_peak=p2 / max(pk, 1e-9), n_dir=ndir)


# ------------------------------------------------------------------ 1/4 縮小（ray_prep.py と同じ）
def reduce_q4(before, clip, T):
    H, W = before.shape[:2]; h, w = H // B, W // B
    om = lambda y0, y1: clip[0][y0:y1] | clip[1][y0:y1] | clip[2][y0:y1]
    co = lambda y0, y1: clip[0][y0:y1] & clip[1][y0:y1] & clip[2][y0:y1]
    omf = np.empty((h, w), np.float32); cof = np.empty((h, w), np.float32); sm = np.empty((h, w, 3), np.float32)
    for y in range(0, h, 128):
        y1 = min(y + 128, h); r = slice(y * B, y1 * B)
        for dst, f in ((omf, om), (cof, co)):
            dst[y:y1] = np.asarray(f(y * B, y1 * B)[:, :w * B], np.float32).reshape(y1 - y, B, w, B).mean((1, 3))
        sm[y:y1] = cv2.resize(np.ascontiguousarray(np.asarray(before[r, :w * B], np.float32)), (w, y1 - y), interpolation=cv2.INTER_AREA)
    Y = np.maximum(sm @ np.asarray(T, np.float64)[1].astype(np.float32), 1e-6)
    return Y, omf, cof, sm


# ------------------------------------------------------------------ 合否・まとめ（純関数。段階 1 の安定性解析からも使う）
def handling(u, r_sun):
    """17.1 節：あいまい判定と広げ方。(ambiguous, r_half, k)。"""
    r_half = RHALF_MUL * r_sun + max(0.0, u - AMBIG_MUL * r_sun)
    return u > AMBIG_MUL * r_sun, r_half, r_half / (RHALF_MUL * r_sun)


def fail_reasons(s, r_sun, thr=THR, cue=None):
    if s is None:
        return ['no_sample']
    f = []
    if thr['in_core'] and not s['p_in_core']: f.append('not_in_core')
    if s['peak_over_bg'] < thr['peak_bg']: f.append('weak_peak')
    if s['second_over_peak'] > thr['second']: f.append('second_peak')
    if s['n_dir'] < thr['n_dir']: f.append('few_dirs')
    if s['edge_dist_px'] < thr['edge'] * r_sun: f.append('no_room')
    if cue == 'grad' and s['halfmax_r_px'] > thr['grad_width'] * r_sun: f.append('wide_peak')
    return f


def combine(stats, r_sun, thr=THR, old_width=False):
    """光条・勾配の結果を 1 つにまとめる（6.4 節＋17.1 節）。old_width=True は 6.3 節の旧条件（u ≤ 4·r_sun を合否に入れ、山の頂点を使う）。"""
    bad = lambda reason: dict(passed=False, p=None, cue=None, reason=reason, ambiguous=False, u_px=None, r_half_px=None, k=None)
    ok, why = {}, []
    for c in ('ray', 'grad'):
        s = stats.get(c); f = fail_reasons(s, r_sun, thr, c)
        if old_width and s and s['halfmax_r_px'] > AMBIG_MUL * r_sun and 'wide_peak' not in f: f.append('wide_peak')
        (why.append(f'{c}:' + '+'.join(f)) if f else ok.__setitem__(c, s))
    if not ok:
        return bad(';'.join(why))
    pos = lambda s: np.array(s['p'] if old_width else s['center'], float)
    amb = lambda s: (not old_width) and handling(s['halfmax_r_px'], r_sun)[0]
    if len(ok) == 1:
        (cue, s), = ok.items(); p, u = pos(s), s['halfmax_r_px']
    else:
        a, b = ok['ray'], ok['grad']; cue = 'both'
        ambs = [s for s in (a, b) if amb(s)]
        if np.hypot(*(pos(a) - pos(b))) > max([AGREE_MUL * r_sun] + [s['halfmax_r_px'] for s in ambs]):
            return bad('disagree')
        if len(ambs) == 1:
            s = b if ambs[0] is a else a; p, u = pos(s), s['halfmax_r_px']
        else:
            p, u = (pos(a) + pos(b)) / 2, max(a['halfmax_r_px'], b['halfmax_r_px'])
    amb_f, r_half, k = (False, RHALF_MUL * r_sun, 1.0) if old_width else handling(u, r_sun)
    return dict(passed=True, p=(float(p[0]), float(p[1])), cue=cue, reason='ok', ambiguous=bool(amb_f), u_px=float(u), r_half_px=float(r_half), k=float(k))


# ------------------------------------------------------------------ locate_sun
def locate_sun(before, clip, T, exif, debug=None):
    """before：等倍 HxWx3 float（mmap 可）、clip：3 枚の bool HxW、T：3x3（Y は T[1]）、exif：SunExif。debug に dict を渡すと q4 の中間物を入れる。"""
    H, W = before.shape[:2]; r_sun = X.r_sun_px(exif, H, W)
    if r_sun is None:
        return SunLocation(False, reason='no_exif')
    Y, omf, cof, sm = reduce_q4(before, clip, T); h, w = Y.shape; rs = r_sun / B
    free = omf == 0
    lab, n = label(omf > 0); cc = np.bincount(lab[cof > 0.5], minlength=n + 1) * B * B
    ks = [int(k) for k in np.argsort(-cc) if k != 0 and cc[k] >= MINCORE][:MAXCOMP]
    if debug is not None:
        debug.update(sm=sm, omf=omf, cof=cof, lab=lab, ks=ks, h=h, w=w)
    if not ks:
        return SunLocation(False, r_sun=r_sun, reason='no_candidate', stats=dict(n_candidates=0, candidates=[]))
    # 2 種類の手がかり
    l = np.log(Y); st = np.zeros_like(Y); th = np.zeros_like(Y)
    for s in [max(2.0, m * rs) for m in SIG_MUL]:
        a, t = ridge(l, free, s); m = a > st; st[m] = a[m]; th[m] = t[m]
    dsat = distance_transform_edt(free); st[dsat <= SAT_MARGIN] = 0
    Lg = nconv(Y, free, SIG_G); gy, gx = np.gradient(Lg); gth = np.arctan2(gy, gx)
    gw = np.where(gaussian_filter(free.astype(np.float32), SIG_G) > 0.5, np.hypot(gy, gx) / np.maximum(Lg, 1e-6), 0)
    # 標本の範囲、芯の和
    reg = np.zeros((h, w), bool); corec = np.zeros((h, w), bool); cands = []
    for rank, k in enumerate(ks):
        comp = lab == k; cm = comp & (cof > 0.5); req = float(np.sqrt(cm.sum() / np.pi))
        reg |= distance_transform_edt(~comp) <= max(REG_MUL * req, REG_MIN); corec |= cm
        cands.append(dict(rank=rank, label=k, n_core_px=int(cc[k]), req_px=req * B))
    edge_q4 = distance_transform_edt(corec)
    ah, aw = h // AB + 1, w // AB + 1; L = int(L_FRAC * np.hypot(h, w))
    ayy, axx = np.mgrid[0:ah, 0:aw]; fy = np.clip(ayy * AB, 0, h - 1); fx = np.clip(axx * AB, 0, w - 1)
    near = (distance_transform_edt(~corec) <= SEARCH_MUL * rs)[fy, fx]
    stats = dict(n_candidates=len(ks), candidates=cands)
    for cue, strength, ang in (('ray', st, th), ('grad', gw, gth)):
        m = free & reg & (dsat > SAT_MARGIN) & (strength > 0)
        py, px = np.nonzero(m)
        if len(py) == 0:
            stats[cue] = None; continue
        wt = strength[m]; wt = np.minimum(wt, np.percentile(wt, CAP_PCT))
        if len(py) > NMAX:
            sel = np.argsort(-wt)[:NMAX] if cue == 'ray' else np.random.default_rng(0).choice(len(py), NMAX, replace=False)
            py, px, wt = py[sel], px[sel], wt[sel]
        acc = vote(py.astype(np.float32), px.astype(np.float32), ang[py, px], wt, ah, aw, L)
        sc, (iy, ix), s = peak_stats(acc, near)
        if s['peak'] <= 0:
            stats[cue] = None; continue
        hl, _ = label((sc >= 0.5 * sc[iy, ix]) & near); reg_hm = hl == hl[iy, ix]
        u = float(np.sqrt(reg_hm.sum() / np.pi) * AB * B)
        pq = (min(iy * AB, h - 1), min(ix * AB, w - 1)); comp = int(lab[pq])
        # 17.1：あいまいなら半値の範囲の点数の重心（芯の中かつ範囲の中のときだけ）
        amb, r_half, kk = handling(u, r_sun); center, cen, used = [pq[0] * B, pq[1] * B], None, False
        if amb:
            wgt = np.where(reg_hm, sc, 0); cy, cx = (wgt * ayy).sum() / wgt.sum(), (wgt * axx).sum() / wgt.sum()
            ty, tx = int(round(cy)), int(round(cx)); cen = [cy * AB * B, cx * AB * B]
            if 0 <= ty < ah and 0 <= tx < aw and reg_hm[ty, tx] and corec[min(ty * AB, h - 1), min(tx * AB, w - 1)]:
                center, used = cen, True
        s.update(p=[int(pq[0] * B), int(pq[1] * B)], center=[float(center[0]), float(center[1])], centroid_p=cen, centroid_used=used,
                 halfmax_r_px=u, halfmax_over_rsun=u / r_sun, ambiguous=bool(amb), r_half_px=float(r_half), k=float(kk),
                 p_in_core=bool(corec[pq]), edge_dist_px=float(edge_q4[pq] * B), n_smp=int(len(py)),
                 comp=comp, comp_rank=(ks.index(comp) if comp in ks else -1))
        s['fail_reasons'] = fail_reasons(s, r_sun, cue=cue); s['pass'] = not s['fail_reasons']
        stats[cue] = s
    r = combine(stats, r_sun)
    return SunLocation(r['passed'], r['p'], r_sun, r['cue'], r['reason'], r['ambiguous'], r['u_px'], r['r_half_px'], r['k'], stats)
