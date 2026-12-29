"""hl_adopted_v2.py の複製（芯の G の倍率 gain だけを CORE_MODE で替える試作。None なら v2 とビット一致）。
  A1：gain=8^smoothstep(τ)（頭打ちを外す）／A2：gain=exp(min(s_c·D·(1−exp(−d/D)), ln8))、D＝小片の内接半径×0.5／A3：A2 で D＝帯の幅（成分内で芯までの距離の中央値）×2。
  s_c＝e* の ln G の、芯の外 1〜6 px の帯（成分の内外まとめて）での芯向きの傾きの中央値（負なら 0）。色の重み t4（=smoothstep(min(1,τ/0.15))）・ゲート・e*・グレアはそのまま。
（以下は元の説明）
採用の規則 v2：hl_adopted.py ＋ レビュー指摘 R1（グレアの色を成分ごとの光源色から）・R6（Lh の標本からノイズ床未満を外す）。フラグなし。
  R1：W4k の tint を成分ごとに 0.5·(1,1,1)＋0.5·(exp(u_c),1,exp(v_c))。(u_c,v_c)＝W4g の局所色の、芯の縁（芯の外 1〜3 px で成分内）での中央値。
  R6：Lh（局所の明るさ）の標本からもノイズ床未満の画素を外す。
  出力を変えない掃除：死んでいた smp 空のフォールバック、gate_only で使わない Xm、sm ラムダ（smoothstep に統一）。
元の説明：採用の規則 1 本：13e（day11_rule）＋ W4g V3（day24_F／day24_W4g）＋ W4k グレア（day23_W4k、PSF A、α=0.5、自動包絡）。
式・定数・精度（float64 の所）は元のコードのまま。採用で通らない分岐（W4h/i/j、F、close_r、13f、V2、DBG ほか）は写していない。
入出力の読み込みは hl_io.py。段の説明と定数の表は README.md。

  adopt(before, M, Mon, clip)  ->  dict(e13, w4g, out, timing)
  stage1_13e(before, M, Mon, clip)         -> e13（float32、H×W×3）
  stage2_w4g(e13, before, clip, info)      -> w4g（float32）。info（list）に成分ごとの (sl, reg, u, v) を足す
  stage3_w4k(w4g, e13, clip, info)         -> out（float32）

入力：before＝デモザイク後の線形 RGB（WB 済み、G は 1.0 付近で頭打ち）、M＝方式3（均しなし）、Mon＝方式3（均しあり）、
      clip＝3 枚の bool（R/G/B の飽和サイトから半径 1.5〜2.0 px 以内、day3_clip.clipped_maps）。
"""
import time
import numpy as np
import cv2
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.ndimage import (binary_dilation, binary_erosion, distance_transform_edt, find_objects, gaussian_filter, label,
                           uniform_filter, maximum as ndi_maximum)
from scipy.spatial import cKDTree

# ======================================================================================================================
# 定数（意味、出どころ）
# ======================================================================================================================
EPS = 1e-6                     # log 比・除算の下限（W4g、day21 の案 d 以来）
# ---- 13e（day11_rule。13d＝day8、13c＝day7、13b＝day6、13＝day5、12＝day4、最初の規則＝day3 の積み重ね） ----
PAD3 = 3                       # 成分ごとの外接矩形の余白 px（day3）
CHUNK = 512                    # 最後の合成を行う行数（day3）
G_SOFT = 0.97                  # ソフトクリップ：G>=0.97 は Ωs に入れる（day4）
P_LO, P_WIDTH = 0.85, 0.10     # 余裕による保護 p = 1−smoothstep((G−0.85)/0.10)（day4）
G_SIGMA, G0, G1 = 3.0, 0.003, 0.006   # g=|∇ln gaussian(L,3)|、w_T=1−smoothstep((g−G0)/G1)（day6 で再調整）
WT_SIGMA = 2.0                 # w_T にかけるガウシアン（day6）
K_SW = (0.9, 0.1)              # k_sw=max(smoothstep((ratio−0.9)/0.1), g_rb)（day4。ratio=min(R,B)/G）
K_F = (1.0, 0.1)               # k_f=max(smoothstep((ratio−1.0)/0.1), g_rb)（day2e の fill、day3）
G_RB_SIGMA = 1.0               # g_rb=clip(gaussian(cr|cb,1)·2,0,1)（day4）
HAS_THR = 0.05                 # 内側の証拠 has_sw/has_f の閾値（day4）
EV_SIGMA = 1.5                 # 内側の lrb を測るガウシアン（day4）
L_IN_SIGMA = 1.0               # 内側の明るさ l_in を測るガウシアン（day4）
T2 = (0.25, 0.25)              # 明るさの整合 t2=smoothstep((L/l_in−0.25)/0.25)（day4）
V_LRB = (0.2, 0.2)             # lrb の整合 v=1−smoothstep((|Δlrb|−0.2)/0.2)（day4）
COLOUR_STAT = (0.05, 0.07)     # colour=smoothstep((stat−0.05)/0.07)、stat=外輪の中央値 mg（day4）
EDGE_EV = (0.2, 0.2)           # ev=smoothstep((be−0.2)/0.2)、be=成分の縁（内側 2 px）で R,B が飽和でない割合（day4）
RING_ITER = 2                  # 成分の外輪・縁の幅 px（day4）
NEAR0, NEAR_W = 8.0, 8.0       # near=1−smoothstep((dist−8)/8)（day6）
S_SIGMA = 1.0                  # 切り替え s にかけるガウシアン（day3）
TC_DIST, TC_GMIN = 8.0, 0.80   # Tc（信頼できる境界画素）：Ωs までの距離<=8、G>=0.80（day6）
RHO_CLIP, RHO_SIGMA = (0.5, 2.0), 4.0   # ρ=clip(before/M, 0.5, 2.0)、sigma 4 の正規化ガウシアン（day6）
LRB_LO, LRB_HI, BIN_W, BIN_SIGMA = -2.0, 2.0, 0.25, 2.0   # ρ を色 lrb=ln(R/B) の bin（幅 0.25）ごとに延ばす（day7）
SRC_THR = 0.25                 # bin の源の重み閾値（day7）
RHO_PAD = 16                   # ρ を埋める窓の余白 px（day7）
D0_FRAC = 0.05                 # d0=画像の対角線の 5%、conf=1−smoothstep(dist/(2·d0))（day8）
S0, S1, SAT_SIGMA = 0.25, 0.20, 2.0   # u=smoothstep((sat−0.25)/0.20)、sat は before を sigma 2 でならして（day11＝13e）
EXT = 2                        # M' を使う Ωs の外の輪の幅 px（day6）
R5_DC = (3.0, 12.0)            # r5 の深さ幅 dc=max(3, min(0.5·dmax, 12))（day2e）
R5_SIGMAS = (1.5, 2.0)         # r5 の輪のならし 1.5、外挿後 2.0（day2e）
R5_D = 0.5                     # w_o=1−smoothstep((d−0.5)/dc)（day2e）
R5_E_MIN = 1e-4                # E_o の下限（day2e）
MON_G = 0.95                   # 光源の均し：Mon の G>=0.95 の画素だけ隣 8 画素の平均 2 回（day2l、day3）
AVG_PASSES = 2
# ---- W4g V3（day22 案 F の W4、day23 W4g、day24 FIX1＋既知 0） ----
MIN_CORE = 200                 # 成分の芯（3 色飽和）の画素数の下限（day22）
PAD_W4 = 64                    # 成分の窓の余白 px（day22）
CORE_MODE = None                # None／'A1'／'A2'／'A3'
SIZE_GATE = (0.0025, 0.0045)   # G：芯の内接半径/画像の対角線 の s_size の立ち上がり（0 → 1）
BAND = 6                       # 縁の傾きと段の測定の帯（px）
LS_GAIN = 8.0                  # 芯の明るさ倍率（t=1 で G_F の 8 倍）（day22 W4）
W4_P = 0.15                    # τ=min(1, φ/(P·maxφ))（day22 W4）
C_KNEE = 1.08                  # knee の係数（day22）
BETA_GATE = (1.25, 0.2)        # s_gate=smoothstep((β−1.25)/0.2)（day22）
K_LIM = (0.2, 1.0)             # k=clip(2·C_KNEE/β−1, 0.2, 1)（day22）
BRIGHT = 0.4                   # 局所色に使う既知画素の最低の明るさ（成分の G 飽和の中央値に対する比）（day22）
NOISE_REL = 1e-3               # FIX1：ノイズ床＝NOISE_REL×Xsat。R,G,B のどれかが床以下の画素は色の標本から外す（day24）
KNOWN_MIN = 1                  # 明るい既知がこの数未満（＝0）の成分はゲートを閉じる（day24 V3）。1 以上 200 未満は全標本へフォールバック
KNOWN_FALLBACK = 200           # 明るい既知がこの数未満なら全標本（FIX1 適用後）へフォールバック（day22。V3 でも残す）
HARM_B = 8                     # coarse_harmonic のブロック（day21）
MAX_PX_POISSON = 600000        # Poisson の芯の最大画素（day22）
HALF = 0.5                     # 芯の境界 S：~芯 かつ G>0.5·Gref の画素（day22）
D_COL = (0.20, 0.30)           # 局所色との乖離（log）の重み（day22）
DARK = (0.5, 0.25)             # 局所の明るさに対する比の重み（day22）
FEATHER = 3.0                  # 成分の縁の羽根 px（day22）
GATE_FALL = (64.0, 32.0)       # e* の重み w=clip((64−d)/32,0,1)（day23 W4g）
# ---- W4k グレア（day23 W4k：PSF A、α=0.5、包絡は 1e-3·clv から自動） ----
ALPHA = 0.5
SIG = ((0.6, 20.0), (0.4, 80.0))   # PSF A：0.6·Gauss(σ=20)＋0.4·Gauss(σ=80)
GLOW_PAD = 950                 # E>0 の外接矩形の余白 px（自動包絡の最大）
GLOW_THR = 1e-3                # 包絡の自動決定：α·g が GLOW_THR×clv 未満になる距離。clv＝芯の 13e の G の中央値
GLOW_RAMP = 100.0              # 包絡の減衰幅 px
GLOW_DS = 4                    # σ>40 のとき 1/4 に縮小して計算（面積和を保つ）
GLOW_SCALE = False             # 追補 18：True なら成分ごとに PSF の幅を σ·max(1, r_in/GLOW_R0) にする（既定 off ＝ 従来とビット一致）
GLOW_R0 = 86.0                 # 基準の芯の内接半径 px（_DSF3204 は 85.2。これ以下の芯は従来の幅のまま）
TINT_MIX = 0.5                 # グレアの色：白と光源色（成分ごとの exp(u_c),1,exp(v_c)）の混合率。0.5·(1,1,1)＋0.5·光源色


# ======================================================================================================================
# 共通
# ======================================================================================================================
class Timer(dict):
    """with T('名前'): ... で秒を積算する。"""
    def __call__(self, name):
        t = self

        class _C:
            def __enter__(s): s.t0 = time.perf_counter()
            def __exit__(s, *a): t[name] = t.get(name, 0.0) + time.perf_counter() - s.t0
        return _C()


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def nconv2(mask, arr2d, sigma):
    """マスク内だけの正規化ガウシアン（1 チャンネル）。"""
    w = gaussian_filter(mask.astype(float), sigma)
    return gaussian_filter(np.where(mask, arr2d, 0.), sigma) / np.maximum(w, 1e-9)


def _box(sl, shape):
    return tuple(slice(max(0, s.start - PAD3), min(n, s.stop + PAD3)) for s, n in zip(sl, shape))


KERNEL_OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


def extra_average_sparse(out, ys, xs, passes):
    """隣 8 画素の平均を (ys, xs) の画素にだけ passes 回。out を直接書き換える。端は最近傍で延長。"""
    if len(ys) == 0:
        return out
    H, W = out.shape[:2]
    for _ in range(passes):
        acc = np.zeros((len(ys), out.shape[-1]), np.float64)
        for dy, dx in KERNEL_OFFSETS:
            acc += out[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)].astype(np.float64)
        out[ys, xs] = acc * 0.125
    return out


# ======================================================================================================================
# 段 1：13e
# ======================================================================================================================
def headroom_protect(g):
    return 1 - smoothstep((g - P_LO) / P_WIDTH)


def sat_u(b):
    """u=smoothstep((sat−S0)/S1)、sat=1−min/max（before を sigma 2 でならした各チャンネル）。float32。"""
    mn = mx = None
    for c in range(3):
        ch = gaussian_filter(np.asarray(b[..., c], np.float32), SAT_SIGMA)
        mn = ch if mn is None else np.minimum(mn, ch)
        mx = ch.copy() if mx is None else np.maximum(mx, ch)
    sat = 1 - mn / np.maximum(mx, 1e-6)
    del mn, mx
    return smoothstep((sat - S0) / S1).astype(np.float32)


def smooth_g32(b):
    """g=|∇ ln(gaussian(L, 3))|（float32、中心差分、1 px あたり）。"""
    L = np.maximum(b.max(-1), 1e-6).astype(np.float32)
    lg = np.log(np.maximum(gaussian_filter(L, G_SIGMA), 1e-6))
    del L
    gy, gx = np.gradient(lg)
    del lg
    return np.hypot(gy, gx).astype(np.float32)


def _bin_weights(l):
    """lrb -> (k0, frac)：隣り合う 2 つの bin（k0, k0+1）へ重み (1−frac, frac)。範囲外は端の bin。"""
    nb = int(round((LRB_HI - LRB_LO) / BIN_W))
    pos = np.clip((l - LRB_LO) / BIN_W, 0, nb - 1e-9)
    k0 = np.floor(pos).astype(np.int64)
    return k0, pos - k0, nb + 1


def _rho_by_colour(b, M, lrb, omS, Tc, my_, mx_, umap):
    """ρ（before/M）を色 lrb の bin ごとに、同じ色の源（Tc）から延ばす。戻り値 fac (n,3)＝M' の係数（Ωs と外 EXT px の輪の画素）。"""
    H, W = omS.shape
    d0 = D0_FRAC * float(np.hypot(H, W))
    lrb_s = gaussian_filter(lrb.astype(np.float32), BIN_SIGMA)
    ty, tx = np.nonzero(Tc)
    rho_t = np.clip(b[ty, tx] / np.maximum(np.asarray(M[ty, tx], np.float64), 1e-6), *RHO_CLIP)
    u_t = umap[ty, tx].astype(np.float64)
    ks, fs, nb = _bin_weights(lrb_s[ty, tx].astype(np.float64))
    kt, ft, _ = _bin_weights(lrb_s[my_, mx_].astype(np.float64))
    region = omS | Tc
    region[my_, mx_] = True
    sw = np.zeros(len(my_))
    sr = np.zeros((len(my_), 3))
    su = np.zeros(len(my_))
    for k in range(nb):
        a_s = np.where(ks == k, 1 - fs, 0.0) + np.where(ks + 1 == k, fs, 0.0)
        src = a_s > SRC_THR
        if not src.any():
            continue
        a_t = np.where(kt == k, 1 - ft, 0.0) + np.where(kt + 1 == k, ft, 0.0)
        tm = np.nonzero(a_t > 0)[0]
        if len(tm) == 0:
            continue
        tree = cKDTree(np.stack([ty[src], tx[src]], 1))
        dist, _ = tree.query(np.stack([my_[tm], mx_[tm]], 1))
        conf = 1 - smoothstep(dist / (2 * d0))
        live = conf > 0
        if not live.any():
            continue
        tl = tm[live]
        y0, y1 = max(0, my_[tl].min() - RHO_PAD), min(H, my_[tl].max() + RHO_PAD + 1)
        x0, x1 = max(0, mx_[tl].min() - RHO_PAD), min(W, mx_[tl].max() + RHO_PAD + 1)
        U = region[y0:y1, x0:x1]
        uy, ux = np.nonzero(U)
        _, ui = tree.query(np.stack([uy + y0, ux + x0], 1))
        rho_src = rho_t[src][ui]
        u_src = u_t[src][ui]
        w4 = gaussian_filter(U.astype(np.float32), RHO_SIGMA)
        wy, wx = my_[tl] - y0, mx_[tl] - x0
        rk = np.empty((len(tl), 3))
        for c in range(3):
            a = np.zeros(U.shape, np.float32)
            a[uy, ux] = rho_src[:, c]
            num = gaussian_filter(a, RHO_SIGMA)
            rk[:, c] = num[wy, wx] / np.maximum(w4[wy, wx], 1e-9)
        a = np.zeros(U.shape, np.float32)
        a[uy, ux] = u_src
        uk = gaussian_filter(a, RHO_SIGMA)[wy, wx] / np.maximum(w4[wy, wx], 1e-9)
        wgt = a_t[tl] * conf[live]
        su[tl] += wgt * uk
        sw[tl] += wgt
        sr[tl] += wgt[:, None] * rk
    c = sw
    rho = sr / np.maximum(sw, 1e-6)[:, None]
    rho[sw <= 0] = 1.0
    u = np.clip(su / np.maximum(sw, 1e-6), 0, 1)
    return 1 + (c * u)[:, None] * (rho - 1)                 # 13e：u を掛ける


def _r5_inside(b, L, Lm, k_f, lrb, omega, cr, cb, anyclip, pos):
    """5 回目の規則（day2e fill、k0=1.0）の Ω の中の値。戻り値 oy, ox, r5_o。"""
    oy, ox = np.nonzero(omega)
    r5_o = b[oy, ox].copy()
    if len(oy) == 0:
        return oy, ox, r5_o
    _, (iy, ix) = distance_transform_edt(~omega, return_indices=True)
    ring = binary_dilation(omega, iterations=RING_ITER) & ~omega & ~anyclip & pos
    ry, rx = np.nonzero(ring)
    cself_o = b[oy, ox] / Lm[oy, ox][:, None]
    edt_om = distance_transform_edt(omega)
    if len(ry):
        both = omega & ~cr & ~cb
        lrb_in_f = nconv2(both, lrb, EV_SIGMA)
        has_f = gaussian_filter(both.astype(float), EV_SIGMA) > HAS_THR
        l_in = nconv2(omega, L, L_IN_SIGMA)
        qy, qx = iy[ry, rx], ix[ry, rx]
        t2 = smoothstep((L[ry, rx] / np.maximum(l_in[qy, qx], 1e-12) - T2[0]) / T2[1])
        v_f = np.where(has_f[qy, qx], 1 - smoothstep((np.abs(lrb[ry, rx] - lrb_in_f[qy, qx]) - V_LRB[0]) / V_LRB[1]), 1.0) * t2
        del both, lrb_in_f, has_f, l_in, qy, qx, t2
        cself_r = b[ry, rx] / Lm[ry, rx][:, None]
        src_r = v_f[:, None] * cself_r + (1 - v_f[:, None])
        _, (jy, jx) = distance_transform_edt(~ring, return_indices=True)
        jy_o, jx_o = jy[oy, ox], jx[oy, ox]
        del jy, jx
        emask = omega | ring
        w2 = gaussian_filter(emask.astype(float), R5_SIGMAS[1])
        w15 = gaussian_filter(ring.astype(float), R5_SIGMAS[0])
        E_o = np.empty((len(oy), 3))
        for c in range(3):
            a = np.zeros(omega.shape)
            a[ry, rx] = src_r[:, c]
            g = gaussian_filter(np.where(ring, a, 0.), R5_SIGMAS[0]) / np.maximum(w15, 1e-9)
            arr = np.zeros(omega.shape)
            arr[ry, rx] = g[ry, rx]
            arr[oy, ox] = g[jy_o, jx_o]
            e = gaussian_filter(np.where(emask, arr, 0.), R5_SIGMAS[1]) / np.maximum(w2, 1e-9)
            E_o[:, c] = e[oy, ox]
        del a, g, arr, e, w2, w15, emask, jy_o, jx_o, src_r, cself_r, v_f
        E_o = E_o / np.maximum(E_o.max(-1, keepdims=True), 1e-9)
    else:
        E_o = np.ones((len(oy), 3))
    del iy, ix, ring
    comps_o, n_o = label(omega)
    dmax_arr = np.zeros(n_o + 1)
    dmax_arr[1:] = ndi_maximum(edt_om, labels=comps_o, index=np.arange(1, n_o + 1))
    d_o = gaussian_filter(edt_om, R5_SIGMAS[0])[oy, ox]
    dc_arr = np.maximum(R5_DC[0], np.minimum(.5 * dmax_arr, R5_DC[1]))
    w_o = (1 - smoothstep((d_o - R5_D) / dc_arr[comps_o[oy, ox]]))[:, None]
    kf = k_f[oy, ox][:, None]
    q = (1 - kf) * cself_o + kf * np.maximum(E_o, R5_E_MIN) ** w_o
    return oy, ox, L[oy, ox][:, None] * q


def stage1_13e(before, M, Mon, clip, T=None):
    """13e。before, M, Mon は (H,W,3)、clip は (cr, cg, cb) の bool。float32 の (H,W,3) を返す。"""
    T = Timer() if T is None else T
    cr, cg, cb = clip
    omega = cg
    anyclip = cr | cg | cb
    H, W = omega.shape
    with T('13e.maps'):
        b = np.asarray(before, np.float64)
        pos = (b > 0).all(-1)
        L = b.max(-1)
        minrb = np.minimum(b[..., 0], b[..., 2])
        g1c = b[..., 1]
        Lm = np.maximum(L, 1e-12)
        lrb = np.log(np.maximum(b[..., 0], 1e-6) / np.maximum(b[..., 2], 1e-6))
        omS = omega | (g1c >= G_SOFT)
        bothS = omS & ~cr & ~cb
        g_rb = np.clip(gaussian_filter((cr | cb).astype(float), G_RB_SIGMA) * 2, 0, 1)
        ratio = minrb / np.maximum(g1c, 1e-12)
        k_sw = np.maximum(smoothstep((ratio - K_SW[0]) / K_SW[1]), g_rb)
        k_f = np.maximum(smoothstep((ratio - K_F[0]) / K_F[1]), g_rb)
        del ratio, g_rb
        mg = (minrb - g1c) / Lm
        del minrb
        has_S = bool(omS.any())
        compsS, n = label(omS)
        objs = find_objects(compsS)
    with T('13e.u_wT'):
        umap = sat_u(b)
        gmap = smooth_g32(b)
        wT = (1 - smoothstep((gmap - G0) / G1)).astype(np.float32)
        del gmap
        wT = gaussian_filter(wT, WT_SIGMA)
    # ---- Ωs の最近傍（EDT）、リング、整合の重み v、Tc ----
    Tc = np.zeros(omS.shape, bool)
    with T('13e.Tc'):
        if has_S:
            distS, (iyS, ixS) = distance_transform_edt(~omS, return_indices=True)
            ringS = binary_dilation(omS, iterations=RING_ITER) & ~omS & ~anyclip & pos
            ev_px = bothS & (k_sw > 0.5)
            lrb_in_sw = nconv2(ev_px, lrb, EV_SIGMA)
            has_sw = gaussian_filter(ev_px.astype(float), EV_SIGMA) > HAS_THR
            l_in = nconv2(omS, L, L_IN_SIGMA)
            del ev_px
        else:
            distS = iyS = ixS = None
            ringS = np.zeros_like(omS)
        okmap = np.zeros(omS.shape, bool)
        ry, rx = np.nonzero(ringS)
        if has_S and len(ry):
            qy, qx = iyS[ry, rx], ixS[ry, rx]
            t2 = smoothstep((L[ry, rx] / np.maximum(l_in[qy, qx], 1e-12) - T2[0]) / T2[1])
            v_sw = np.where(has_sw[qy, qx], 1 - smoothstep((np.abs(lrb[ry, rx] - lrb_in_sw[qy, qx]) - V_LRB[0]) / V_LRB[1]), 0.0) * t2
            okmap[ry, rx] = v_sw > 0.5
            del qy, qx, t2, v_sw
        del ringS, ry, rx
        if has_S:
            cand = (distS <= TC_DIST) & ~omS & ~anyclip & pos & (g1c >= TC_GMIN) & (wT > 0.5)
            cy, cx = np.nonzero(cand)
            del cand
            if len(cy):
                qy, qx = iyS[cy, cx], ixS[cy, cx]
                t2 = smoothstep((L[cy, cx] / np.maximum(l_in[qy, qx], 1e-12) - T2[0]) / T2[1])
                Tc[cy, cx] = t2 > 0.5                          # lrb の整合 v は外し、明るさの整合 t2 だけ残す
                del qy, qx, t2
            del cy, cx, lrb_in_sw, has_sw, l_in
    # ---- Ωs の連結成分ごと（外接矩形の上だけ）：s_comp、light ----
    s_comp_arr = np.zeros(n + 1)
    light_arr = np.zeros(n + 1)
    with T('13e.components'):
        for i, sl in enumerate(objs, 1):
            box = _box(sl, omS.shape)
            m = compsS[box] == i
            ring_m = binary_dilation(m, iterations=RING_ITER) & ~omS[box] & ~anyclip[box] & pos[box]
            ok = ring_m & okmap[box]
            stat = float(np.median(mg[box][ok])) if ok.any() else -1.0
            colour = float(smoothstep((stat - COLOUR_STAT[0]) / COLOUR_STAT[1]))
            edge = m & ~binary_erosion(m, iterations=RING_ITER)
            be = float(bothS[box][edge].mean())
            ev = float(smoothstep((be - EDGE_EV[0]) / EDGE_EV[1]))
            light_arr[i] = 1 - ev
            s_comp_arr[i] = colour * ev
    del okmap, bothS, mg, objs
    # ---- 切り替え s ----
    with T('13e.switch_s'):
        p = headroom_protect(g1c)
        mo = ~omS & ~anyclip
        p[mo] = np.maximum(p[mo], wT[mo] * umap[mo])        # p'=max(p, w_T×u_self)
        del mo
        sy, sx = np.nonzero(omS)
        lab_s = compsS[sy, sx]
        k_o = k_sw[sy, sx]
        s_in_s = k_o * s_comp_arr[lab_s] + (1 - k_o) * p[sy, sx]
        s_all = p.copy()
        if has_S:
            lim = NEAR0 + NEAR_W
            ny, nx = np.nonzero((distS < lim) & ~omS)       # distS >= 16 では near が厳密に 0
            near = 1 - smoothstep((distS[ny, nx] - NEAR0) / NEAR_W)
            s_all[ny, nx] = np.maximum(p[ny, nx], near * s_comp_arr[compsS[iyS[ny, nx], ixS[ny, nx]]])
            del ny, nx, near
        s_all[sy, sx] = s_in_s
        del p, s_in_s
        s_all = gaussian_filter(s_all, S_SIGMA)
        keep = (s_comp_arr[lab_s] >= 1.0) & (k_o > 0.5)
        s_all[sy[keep], sx[keep]] = 1.0
        del k_o, keep, lab_s
    # ---- M' の係数 fac（Ωs と、その外 EXT px の輪の画素だけ） ----
    my_, mx_ = sy, sx
    fac = None
    with T('13e.rho_M'):
        if has_S:
            my_, mx_ = np.nonzero(distS <= EXT)
            if Tc.any():
                fac = _rho_by_colour(b, M, lrb, omS, Tc, my_, mx_, umap)
    if has_S:
        del distS, iyS, ixS
    # ---- 5 回目の規則（Ω の中だけ結果が要る） ----
    with T('13e.r5'):
        oy, ox, r5_o = _r5_inside(b, L, Lm, k_f, lrb, omega, cr, cb, anyclip, pos)
    del k_f, k_sw, L, Lm, lrb, anyclip, pos
    # ---- 合成 out = s*C + (1-s)*M'（C = Ω の中は r5、外は復元なし） ----
    with T('13e.compose'):
        out = np.empty((H, W, 3), np.float32)
        for y0 in range(0, H, CHUNK):
            y1 = min(H, y0 + CHUNK)
            Cc = b[y0:y1].copy()
            a0, a1 = np.searchsorted(oy, [y0, y1])
            Cc[oy[a0:a1] - y0, ox[a0:a1]] = r5_o[a0:a1]
            Mc = np.array(M[y0:y1], np.float64)
            if fac is not None:
                f0, f1 = np.searchsorted(my_, [y0, y1])
                Mc[my_[f0:f1] - y0, mx_[f0:f1]] *= fac[f0:f1]
                yy_, xx_ = my_[f0:f1] - y0, mx_[f0:f1]                 # G の下限は M' にだけ掛ける
                Mc[yy_, xx_, 1] = np.maximum(Mc[yy_, xx_, 1], b[y0:y1][yy_, xx_, 1])
            sc = s_all[y0:y1][..., None]
            out[y0:y1] = sc * Cc + (1 - sc) * Mc
    # ---- 光源の均し ----
    with T('13e.light_avg'):
        zy, zx = np.nonzero(omega & (cr | cb))
        zl = light_arr[compsS[zy, zx]] > 0.5
        lz = np.zeros(omega.shape, bool)
        lz[zy[zl], zx[zl]] = True
        Zd = binary_dilation(lz, iterations=1)
        zy2, zx2 = np.nonzero(Zd)
        mon_z = np.asarray(Mon[zy2, zx2], np.float64)
        out[zy2, zx2] = mon_z
        sel = mon_z[:, 1] >= MON_G
        extra_average_sparse(out, zy2[sel], zx2[sel], AVG_PASSES)
    return out


# ======================================================================================================================
# 段 2：W4g V3
# ======================================================================================================================
def coarse_harmonic(F, known, b=HARM_B):
    """known の画素の平均を b×b ブロックにまとめ、粗い格子で Laplace を解き、双一次で戻す（known が無い連結部は全体の中央値）。"""
    H, W = F.shape
    Hp, Wp = -(-H // b) * b, -(-W // b) * b
    Fp = np.zeros((Hp, Wp)); Kp = np.zeros((Hp, Wp))
    Fp[:H, :W] = np.where(known, F, 0); Kp[:H, :W] = known
    cnt = Kp.reshape(Hp // b, b, Wp // b, b).sum((1, 3))
    sm = Fp.reshape(Hp // b, b, Wp // b, b).sum((1, 3))
    kc = cnt > 0
    Fc = np.where(kc, sm / np.maximum(cnt, 1), 0.)
    unk = ~kc
    lab, n = label(unk)                                       # 4 連結
    if n:
        touch = np.zeros(n + 1, bool)
        near = binary_dilation(kc)                             # 既知に隣接する未知
        touch[np.unique(lab[near & unk])] = True
        orphan = unk & ~touch[lab]
        if orphan.any():
            Fc[orphan] = np.median(Fc[kc]) if kc.any() else 0.
            kc = kc | orphan; unk = ~kc
    Fs = _harmonic(Fc, kc, unk) if unk.any() else Fc
    def w1(n_fine, n_c):                                       # 双一次（ブロック中心が (b-1)/2）
        x = (np.arange(n_fine) - (b - 1) / 2) / b
        x = np.clip(x, 0, n_c - 1)
        i0 = np.minimum(np.floor(x).astype(int), n_c - 2) if n_c > 1 else np.zeros(n_fine, int)
        t = x - i0 if n_c > 1 else np.zeros(n_fine)
        return i0, np.minimum(i0 + 1, n_c - 1), t
    iy0, iy1, ty = w1(H, Fs.shape[0]); ix0, ix1, tx = w1(W, Fs.shape[1])
    ty = ty[:, None]; tx = tx[None, :]
    top = Fs[iy0][:, ix0] * (1 - tx) + Fs[iy0][:, ix1] * tx
    bot = Fs[iy1][:, ix0] * (1 - tx) + Fs[iy1][:, ix1] * tx
    return top * (1 - ty) + bot * ty


def _harmonic(F, known, mask_fill):
    """mask_fill 内を Laplace 方程式で埋める。known の値が Dirichlet、外周は Neumann。"""
    idx = -np.ones(F.shape, np.int64)
    ys, xs = np.nonzero(mask_fill)
    idx[ys, xs] = np.arange(len(ys))
    n = len(ys)
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    deg = np.zeros(n)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < F.shape[0]) & (xx >= 0) & (xx < F.shape[1])
        deg += ok
        j = np.where(ok, idx[np.clip(yy, 0, F.shape[0] - 1), np.clip(xx, 0, F.shape[1] - 1)], -1)
        inner = ok & (j >= 0)
        rows.append(np.nonzero(inner)[0]); cols.append(j[inner]); vals.append(-np.ones(inner.sum()))
        bd = ok & (j < 0)
        assert known[yy[bd], xx[bd]].all(), 'unknown neighbour outside fill region'
        b[bd] += F[yy[bd], xx[bd]]
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr() + sp.diags(deg)
    out = F.copy()
    out[ys, xs] = spl.spsolve(A.tocsc(), b)
    return out


def poisson_depth(cow, S):
    """芯 cow 上で −∇²φ=1、S で φ=0、それ以外の境界はノイマン。S の無い連結部は 0。τ=φ/maxφ（連結部ごと）。大きすぎれば None。"""
    t = np.zeros(cow.shape)
    if cow.sum() > MAX_PX_POISSON:
        return None
    lab, n = label(cow)
    for i in range(1, n + 1):
        piece = lab == i
        if not (S & piece).any():
            continue
        unk = piece & ~S
        if not unk.any():
            continue
        idx = -np.ones(cow.shape, np.int64)
        ys, xs = np.nonzero(unk)
        idx[ys, xs] = np.arange(len(ys))
        deg = np.zeros(len(ys)); rows, cols = [], []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < cow.shape[0]) & (xx >= 0) & (xx < cow.shape[1])
            inc = np.zeros(len(ys), bool); inc[ok] = piece[yy[ok], xx[ok]]
            deg += inc
            j = np.where(inc, idx[np.clip(yy, 0, cow.shape[0] - 1), np.clip(xx, 0, cow.shape[1] - 1)], -1)
            q = j >= 0
            rows.append(np.nonzero(q)[0]); cols.append(j[q])
        A = sp.coo_matrix((-np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys),) * 2).tocsr() + sp.diags(deg)
        phi = spl.spsolve(A.tocsc(), np.ones(len(ys)))
        t[ys, xs] = phi / phi.max()
    return t


def knee(t, k):
    t = np.clip(t, 0, 1)
    if k >= 1:
        return t
    s = np.clip((t - k) / (1 - k), 0, 1)
    return np.where(t < k, t, k + (1 - k) * (s - 0.5 * s * s))


def _w4_head(e, b, cw, comp, sg_fixed=None, gate_only=False):
    """成分 1 つの前半：Xsat、局所色（FIX1）、β、k、s_gate、明るい既知（V3）。閉じるなら None。
    gate_only なら s_gate だけを返す（1 回目の呼び出し＝ゲート決定）。そうでなければ後半に要る量の dict（2 回目）。"""
    cr, cg, cb = cw
    omw = cr | cg | cb
    cow = cr & cg & cb & comp
    ncl = [int((c & comp).sum()) for c in cw]
    m = int(np.argmin(ncl))
    Xsat = float(np.median(b[..., m][cow]))
    R, G, B = (np.maximum(e[..., i], EPS) for i in range(3))
    u0, v0 = np.log(R / G), np.log(B / G)
    fl = NOISE_REL * Xsat
    okS = (e[..., 0] > fl) & (e[..., 1] > fl) & (e[..., 2] > fl)      # FIX1：ノイズ床以下のチャンネルを持つ画素は色の標本にしない
    smp = ~omw & okS
    uh = coarse_harmonic(u0, smp); vh = coarse_harmonic(v0, smp)
    cm = np.exp([uh, np.zeros_like(uh), vh][m])
    beta = float(np.median((Xsat / cm)[cow] / G[cow]))
    k = float(np.clip(2 * C_KNEE / beta - 1, K_LIM[0], K_LIM[1]))
    sg = float(smoothstep((beta - BETA_GATE[0]) / BETA_GATE[1])) if sg_fixed is None else float(sg_fixed)
    if sg <= 0:
        return None
    Gref = float(np.median(G[cg & comp]))
    known = ~omw & (G >= BRIGHT * Gref) & okS
    if known.sum() < KNOWN_FALLBACK:
        if known.sum() < KNOWN_MIN:                             # V3：標本が 1 つも無い成分は触らない（13e のまま）
            return None
        known = smp
    if gate_only:
        return sg
    if known is not smp:
        uh = coarse_harmonic(u0, known); vh = coarse_harmonic(v0, known)
        cm = np.exp([uh, np.zeros_like(uh), vh][m])
    return dict(cr=cr, cg=cg, cb=cb, omw=omw, cow=cow, Xsat=Xsat, m=m, G=G, uh=uh, vh=vh, cm=cm, k=k, sg=sg, Gref=Gref, okS=okS)


def edge_slope(e, cow, comp):
    """e* の ln G の、芯の外 1〜BAND px の帯での、芯へ向かう向きの傾き（/px）。成分の内・外・全体で (median, p25, p75, n) を返す。"""
    L = gaussian_filter(np.log(np.maximum(e[..., 1], EPS)), 1.0)
    do = distance_transform_edt(~cow)
    gy, gx = np.gradient(do); ly, lx = np.gradient(L)
    nrm = np.maximum(np.hypot(gy, gx), 1e-9)
    s = -(ly * gy + lx * gx) / nrm
    band = (do >= 1) & (do <= BAND)
    out = {}
    for k, m in (('in', band & comp), ('out', band & ~comp), ('all', band)):
        v = s[m]
        out[k] = (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)), int(m.sum())) if len(v) else (np.nan, np.nan, np.nan, 0)
    return out, do


def _core_gain(mode, cow, S, tau, t4, e, comp, ls_gain):
    """芯の G の倍率。現行は ls_gain^t4（ls_gain 既定 8）。gm は測定用（芯の小片の情報）。"""
    gm = dict(mode=mode)
    if mode in (None, 'G'):
        return ls_gain ** t4, gm
    if mode in ('A1', 'A1c'):
        return ls_gain ** smoothstep(tau), gm
    # A2・A3：S の付いた小片（現行で τ が解かれる小片）だけ持ち上げる。S 無しの小片と大きすぎる芯（tau=0）は倍率 1
    sl, do = edge_slope(e, cow, comp)
    sc = max(sl['all'][0], 0.0) if np.isfinite(sl['all'][0]) else 0.0
    gm['s_c'] = sc
    edt = distance_transform_edt(cow)
    lab, n = label(cow)
    lnG = np.zeros(cow.shape)
    bw = float(np.median(do[comp & ~cow])) if (comp & ~cow).any() else 1.0
    gm['bw'] = bw
    for i in range(1, n + 1):
        p = lab == i
        if not ((S & p).any() and (p & ~S).any()) or not tau.any():
            continue
        D = 0.5 * float(edt[p].max()) if mode == 'A2' else 2.0 * bw
        D = max(D, 1e-3)
        lnG[p] = np.minimum(sc * D * (1 - np.exp(-edt[p] / D)), np.log(ls_gain))
        gm.setdefault('D', []).append(D)
    return np.exp(lnG), gm


def _measure(cow, comp, e, Gout, gain, gm, ls_gain):
    """成分ごとの測定：芯の画素数・内接半径・縁の傾き・帯の幅・倍率・縁の段（W4g の G）。"""
    sl, do = edge_slope(e, cow, comp)
    edt = distance_transform_edt(cow)
    lab, n = label(cow)
    act = cow & (gain > 1 + 1e-9)
    gv = gain[cow]
    lnG = np.log(np.maximum(Gout, EPS))
    def prof(m, d):
        return [float(np.median(lnG[m & (np.round(d) == k)])) if (m & (np.round(d) == k)).any() else np.nan for k in range(1, BAND + 1)]
    pin = prof(cow, edt); pout = prof(~cow, do)
    s_in = (pin[-1] - pin[0]) / (BAND - 1); s_out = (pout[0] - pout[-1]) / (BAND - 1)
    bwv = do[comp & ~cow]
    return dict(n_core=int(cow.sum()), inscribed=float(edt.max()), n_pieces=int(n), slope=sl,
                bw_med=float(np.median(bwv)) if len(bwv) else np.nan, bw_max=float(bwv.max()) if len(bwv) else np.nan,
                gain_max=float(gv.max()), gain_p50=float(np.median(gv)), flat_frac=float((gv >= 0.95 * ls_gain).mean()),
                s_in=float(s_in), s_out=float(s_out), step_ratio=float(s_in / s_out) if abs(s_out) > 1e-6 else np.nan,
                jump=float(pin[0] - pout[0]), gm={k: v for k, v in gm.items()})


def _w4_body(e, b, comp, h, ls_gain):
    """成分 1 つの後半：W4 の芯（G の 8^t 倍、色は (1-t)(uh,vh)）、羽根、局所色との乖離で戻す重み。窓の W4 出力を返す。"""
    cr, cg, cb, omw, cow = h['cr'], h['cg'], h['cb'], h['omw'], h['cow']
    G, uh, vh, cm, k, sg, Gref = h['G'], h['uh'], h['vh'], h['cm'], h['k'], h['sg'], h['Gref']
    Gp = h['Xsat'] / cm
    Xm = np.minimum(b[..., h['m']], h['Xsat'])
    cgp = cg & comp
    Gn = np.where(cgp, Gp * knee(Xm / h['Xsat'], k), G)
    rgb = np.stack([Gn * np.exp(uh), Gn, Gn * np.exp(vh)], -1)
    low = np.stack([e[..., 0] * cr, e[..., 1] * cg, e[..., 2] * cb], -1)
    low = low * (~cg)[..., None]       # 下限は G が飽和していない画素だけ（芯・帯は 13e より下がってよい）
    rgb = np.maximum(rgb, low)
    S = cow & binary_dilation(~cow & (G > HALF * Gref))
    tau = poisson_depth(cow, S)
    if tau is None:
        tau = np.zeros(G.shape)
    t4 = smoothstep(np.minimum(1., tau / W4_P))
    gain, gm = _core_gain(CORE_MODE, cow, S, tau, t4, e, comp, ls_gain)
    if CORE_MODE == 'A1c':                      # 色抜きの重みも倍率と同じ smoothstep(τ) に揃える
        t4 = smoothstep(tau)
    G4 = rgb[..., 1] * gain
    rgbW4 = np.stack([G4 * np.exp((1 - t4) * uh), G4, G4 * np.exp((1 - t4) * vh)], -1)
    rgbW4 = np.where(cow[..., None], np.maximum(rgbW4, low), rgb)
    a = np.clip(distance_transform_edt(comp) / FEATHER, 0, 1)[..., None]
    newW4 = a * rgbW4 + (1 - a) * e
    # 絶縁子・小さな暗い物：測れている色が局所色と食い違う、または局所の明るさよりずっと暗い所は 13e のまま（柔らかい重み）
    du = np.where(~cr & ~cg, np.abs(np.log(np.maximum(b[..., 0], EPS) / np.maximum(b[..., 1], EPS)) - uh), 0.)
    dv = np.where(~cb & ~cg, np.abs(np.log(np.maximum(b[..., 2], EPS) / np.maximum(b[..., 1], EPS)) - vh), 0.)
    wc = smoothstep((np.maximum(du, dv) - D_COL[0]) / (D_COL[1] - D_COL[0]))
    Lh = coarse_harmonic(np.log(G), ~omw & h['okS'])    # R6：ノイズ床未満の画素は標本にしない
    ratio = np.exp(np.log(G) - Lh)
    wd = smoothstep((DARK[0] - ratio) / (DARK[0] - DARK[1]))
    wk = np.maximum(wc, wd) * comp
    wk = np.maximum(wk, uniform_filter(wk, 3))          # 1 px ぼかして最大（縁の取りこぼしを防ぐ）
    wk = np.clip(wk, 0, 1)[..., None]
    res = e + sg * (1 - wk) * (newW4 - e)
    h['meas'] = _measure(cow, comp, e, res[..., 1], gain, gm, ls_gain)
    return res


def stage2_w4g(e13, before, clip, info, T=None, ls_gain=None):
    """W4g V3。成分（芯 >= MIN_CORE）ごとに、ゲート（13e 入力）→ e* の土台 → W4。成分内は W4、成分の外の近傍は e*、他は 13e。float32。
    ls_gain：芯の倍率（t=1 で）。None なら LS_GAIN（8）。sun_glow の sun_strength_ev は 2**ev で渡す。"""
    T = Timer() if T is None else T
    ls_gain = LS_GAIN if ls_gain is None else ls_gain
    H, W = clip[0].shape
    om = clip[0] | clip[1] | clip[2]; core = clip[0] & clip[1] & clip[2]
    lab, n = label(om)
    ccnt = np.bincount(lab[core], minlength=n + 1)
    objs = find_objects(lab)
    G = np.array(e13, np.float32)
    T['w4g.n_components'] = 0; T['w4g.n_gated'] = 0
    for kk in np.nonzero(ccnt >= MIN_CORE)[0]:
        if kk == 0:
            continue
        T['w4g.n_components'] += 1
        ys, xs = objs[kk - 1]
        sl = np.s_[max(ys.start - PAD_W4, 0):min(ys.stop + PAD_W4, H), max(xs.start - PAD_W4, 0):min(xs.stop + PAD_W4, W)]
        comp = lab[sl] == kk
        e = np.asarray(e13[sl], np.float64); b = np.asarray(before[sl], np.float64)
        cw = [c[sl] for c in clip]
        with T('w4g.gate'):
            sg = _w4_head(e, b, cw, comp, None, gate_only=True)          # ゲートは 13e から決める
        if sg is None:
            continue
        r_in = float(distance_transform_edt(cw[0] & cw[1] & cw[2] & comp).max())       # 芯（3 色飽和、全小片）の内接半径 px
        s_size = float(smoothstep((r_in / float(np.hypot(H, W)) - SIZE_GATE[0]) / (SIZE_GATE[1] - SIZE_GATE[0])))
        if CORE_MODE == 'G':                                                           # 小さな芯は閉じる（13e のまま、W4g もグレアも無し）
            sg *= s_size
            if sg <= 0:
                continue
        omw = cw[0] | cw[1] | cw[2]
        with T('w4g.estar'):
            d_this = distance_transform_edt(~comp); d_any = distance_transform_edt(~omw)
            mine = d_this <= d_any + 1e-6                                # 最寄りの飽和画素がこの成分のもの
            w = np.clip((GATE_FALL[0] - d_this) / GATE_FALL[1], 0, 1) * (~omw) * mine * sg
            estar = e + w[..., None] * (b - e)
        with T('w4g.head'):
            h = _w4_head(estar, b, cw, comp, sg)                         # 測定値へ戻した土台 e* の上で、同じゲート値 sg で
        if h is None:
            continue
        with T('w4g.body'):
            out = _w4_body(estar, b, comp, h, ls_gain)
        cowh = h['cow']                                                   # R1：成分ごとの局所色と領域
        band = binary_dilation(cowh, iterations=3) & ~cowh & comp         # 芯の外 1〜3 px で成分内
        if not band.any():
            band = cowh
        info.append(dict(sl=sl, reg=comp | (w > 0), u=float(np.median(h['uh'][band])), v=float(np.median(h['vh'][band])), r_in=r_in, glow_r=r_in, branch='warm', s_size=s_size, sg=sg))
        info[-1]['meas'] = h['meas']
        G[sl] = np.where(comp[..., None], out, np.where((w > 0)[..., None], estar, G[sl])).astype(np.float32)
        T['w4g.n_gated'] += 1
    return G


# ======================================================================================================================
# 段 3：W4k グレア
# ======================================================================================================================
def _psf(e, k=1.0):
    """PSF A（σ20/σ80 の和）。e は HxW または HxWxC（float32）。k は幅の倍率（1.0 なら従来どおり）。"""
    g = np.zeros_like(e)
    for w, s in SIG:
        s = s * k
        if s <= 40:
            g += w * cv2.GaussianBlur(e, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
        else:
            f = GLOW_DS; h, ww = e.shape[:2]
            while s / f > 40: f *= 2                                   # 広げた幅でも縮小後の σ を 40 以下に保つ（k=1 では σ80/4=20 なので回らない）
            sm = cv2.resize(e, (ww // f, h // f), interpolation=cv2.INTER_AREA) * (f * f)       # 面積和を保つ
            sm = cv2.GaussianBlur(sm, (0, 0), s / f, borderType=cv2.BORDER_CONSTANT)
            g += w * cv2.resize(sm, (ww, h), interpolation=cv2.INTER_LINEAR) / (f * f)
    return g


def glow_field(E, E3):
    """E（2D float32、包絡用）と E3（HxWx3、色つきの E）→ ((y0,y1,x0,x1), (g, d, g3))。E>0 の外接矩形＋GLOW_PAD の余白で計算（余白は 0 境界）。E が空なら (None, None)。
    g＝E の畳み込み（包絡用）、g3＝E3 の 3 チャンネルを 1 回で畳み込んだもの。"""
    ys, xs = np.nonzero(E > 1e-6)
    if len(ys) == 0:
        return None, None
    H, W = E.shape; pad = int(GLOW_PAD)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, H); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, W)
    e = np.ascontiguousarray(E[y0:y1, x0:x1], np.float32)
    g = _psf(e)
    d = distance_transform_edt(~(e > 1e-4))
    g3 = _psf(np.ascontiguousarray(E3[y0:y1, x0:x1], np.float32))
    return (y0, y1, x0, x1), (g, d, g3)


def auto_env(g, d, alpha, thr, safe=False):
    """α·g が thr 未満になる最小の距離 R_FULL（以遠の最大が thr 未満）から GLOW_RAMP px かけて smoothstep で 0。
    safe=True（GLOW_SCALE 用）：箱の中でしきい値を下回らないなら、箱の端まで包絡を掛けない（従来は argmax が 0 を返し包絡が潰れる）。"""
    ds = np.floor(d).astype(np.int64).ravel(); mx = np.zeros(int(ds.max()) + 2, np.float64); np.maximum.at(mx, ds, (alpha * g).ravel())
    tail = np.maximum.accumulate(mx[::-1])[::-1]                       # tail[k] = max over d>=k
    rf = (float(np.argmax(tail < thr)) if (tail < thr).any() else float(len(tail))) if safe else float(np.argmax(tail < thr)); rz = rf + GLOW_RAMP
    t = np.clip((rz - d) / GLOW_RAMP, 0, 1); return (t * t * (3 - 2 * t)).astype(np.float32)


def stage3_w4k(w4g, e13, clip, info, T=None):
    """W4k＝W4g＋グレア。E=max(G_W4g−G_13e, 0)、Glow=E⊛PSF A、出力＝W4g＋env·α·Glow（色は成分ごとの光源色との混合）。float32。
    info は stage2_w4g が返す成分ごとの (sl, reg, u, v)。E は成分の領域（成分＋e* の帯）ごとに色を掛けて 3 チャンネルを 1 回で畳み込む。"""
    T = Timer() if T is None else T
    if GLOW_SCALE:
        with T('w4k.glow'):
            return _stage3_scaled(w4g, e13, clip, info)
    core = clip[0] & clip[1] & clip[2]
    with T('w4k.glow'):
        clv = float(np.median(np.asarray(e13[..., 1])[core])) if core.any() else 1.0
        E = np.maximum(np.asarray(w4g[..., 1], np.float32) - np.asarray(e13[..., 1], np.float32), 0)
        out = np.array(w4g, np.float32)
        white = np.ones(3, np.float32)
        tmap = np.broadcast_to(white, E.shape + (3,)).copy()      # 成分の外で E>0 になる画素（無いはず）は白
        for c in info:
            tc = (1 - TINT_MIX) * white + TINT_MIX * np.array([np.exp(c['u']), 1.0, np.exp(c['v'])], np.float32)
            tmap[c['sl']][c['reg']] = tc                           # 領域が重なる所は後の成分が勝つ
        box, fld = glow_field(E, E[..., None] * tmap)
        if box is None:
            return out
        env = auto_env(fld[0], fld[1], ALPHA, GLOW_THR * clv)
        y0, y1, x0, x1 = box
        out[y0:y1, x0:x1] += (ALPHA * env)[..., None] * fld[2]
    return out


def _stage3_scaled(w4g, e13, clip, info):
    """追補 18：成分ごとに E を分け、PSF の幅を σ·k（k＝max(1, r_in/GLOW_R0)）にして畳み込む。成分の外に残った E は白・k=1。"""
    core = clip[0] & clip[1] & clip[2]
    H, W = core.shape
    clv = float(np.median(np.asarray(e13[..., 1])[core])) if core.any() else 1.0
    E = np.maximum(np.asarray(w4g[..., 1], np.float32) - np.asarray(e13[..., 1], np.float32), 0)
    out = np.array(w4g, np.float32)
    owner = -np.ones(E.shape, np.int32)
    for i, c in enumerate(info): owner[c['sl']][c['reg']] = i                       # 重なる所は後の成分（従来の tmap と同じ）
    white = np.ones(3, np.float32)
    for i, c in [(i, c) for i, c in enumerate(info)] + [(-1, None)]:
        Ec = np.where(owner == i, E, np.float32(0))
        ys, xs = np.nonzero(Ec > 1e-6)
        if len(ys) == 0: continue
        k = max(1.0, c['glow_r'] / GLOW_R0) if c is not None else 1.0
        tc = white if c is None else ((1 - TINT_MIX) * white + TINT_MIX * np.array([np.exp(c['u']), 1.0, np.exp(c['v'])], np.float32))
        pad = int(GLOW_PAD * k)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, H); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, W)
        e = np.ascontiguousarray(Ec[y0:y1, x0:x1], np.float32)
        g = _psf(e, k); d = distance_transform_edt(~(e > 1e-4))
        g3 = _psf(np.ascontiguousarray(e[..., None] * tc.astype(np.float32)), k)
        env = auto_env(g, d, ALPHA, GLOW_THR * clv, safe=True)
        out[y0:y1, x0:x1] += (ALPHA * env)[..., None] * g3
    return out


def adopt(before, M, Mon, clip, e13=None, T=None):
    """採用の全段。e13 を渡せば段 1 を省く（キャッシュ用）。"""
    T = Timer() if T is None else T
    clip = tuple(np.asarray(c, bool) for c in clip)
    if e13 is None:
        t = time.perf_counter(); e13 = stage1_13e(before, M, Mon, clip, T); T['t_13e'] = time.perf_counter() - t
    info = []
    t = time.perf_counter(); w4g = stage2_w4g(e13, before, clip, info, T); T['t_w4g'] = time.perf_counter() - t
    t = time.perf_counter(); out = stage3_w4k(w4g, e13, clip, info, T); T['t_w4k'] = time.perf_counter() - t
    return dict(e13=e13, w4g=w4g, out=out, timing=dict(T))
