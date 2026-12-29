"""sun glow オプションの入口（設計 4.2・5 節）。段 1 のあとの 1 か所で分ける。
  off：段 1 の出力をそのまま返す（段 2・3 は呼ばない）。w4g＝out＝e13。
  on ：暖色の枝＝現行の段 2＋GLOW_SCALE の段 3（倍率は (2**ev)**t4）。
       白の枝（段階 2b）＝暖色の枝が何も開かないとき、locate_sun の位置 p を含む白い芯 1 つを、暖色の枝と同じ段 2 の本体（W4g）で持ち上げる。
       採る条件（すべて）：locate_sun が通る・あいまいでない・手がかりが 'grad' か 'both'（光条だけは不可）・p が芯（3 色飽和）の中・
       芯が画像の縁に触れない・芯が POISSON_MAX 画素以下・既知の標本がある・大きさのゲートを通る。どれか欠ければ何もしない（理由を LAST_WHITE['reason'] に残す）。
       持ち上げるのは p を含む芯の小片 1 つだけ（縁の数 px の小片は段 1 のまま）。
       持ち上げの倍率は (2**ev)**t4、t4=smoothstep(min(1, τ/WHITE_W4_P))（τ＝芯の中の Poisson の深さ。縁から中心へ 0→1）。WHITE_W4_P を大きくすると縁の立ち上がりが緩やかになる。
       段 3 は暖色と同じ（glow_r＝芯の内接半径）。
  段階 2（輪郭 P×縁からの距離の持ち上げ、white_lift）の版は hl_sunopt_s2.py、段階 0（白の枝なし）は hl_sunopt_s0.py。
  プロトタイプ用：adopt(white=dict(w4_p,enabled))、loc_T（locate_sun に渡す表示行列）、LAST_WHITE（直近の呼び出しの診断）。"""
import sys, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation, label, find_objects
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hl_core as C
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sun_locate as S

WHITE_W4_P = 0.5         # user chose B (12/11); t4 = smoothstep(min(1, tau / W4_P)) for the white core (hl_core.W4_P is 0.15; larger = softer ramp)
POISSON_MAX = 1000000    # Poisson cap for the white core (as rho/sun/hl_sun.py DISC)
LAST_WHITE = None        # dict(loc, diag, info, located, locate_cpu, reason)。adopt の呼び出しごとにリセット


@contextmanager
def _adopted_settings():
    """採用の設定（CORE_MODE='G'、GLOW_SCALE あり）を、呼び出しの間だけ当てる。"""
    old = C.CORE_MODE, C.GLOW_SCALE
    C.CORE_MODE, C.GLOW_SCALE = 'G', True
    try:
        yield
    finally:
        C.CORE_MODE, C.GLOW_SCALE = old


def _touches_frame(m):
    return bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())


def white_core_lift(e13, before, clip, loc, ls_gain, w4_p=WHITE_W4_P):
    """白の枝（段階 2b）。p を含む芯 1 つを stage2_w4g の成分の本体で持ち上げる。戻り値 (w4g, info_entry, diag)。何も変わらないときは (None, None, diag(reason=...))。"""
    t0, c0 = time.perf_counter(), time.process_time()
    H, W = clip[0].shape
    diag = {}

    def none(reason):
        diag.update(reason=reason, sec=time.perf_counter() - t0, cpu=time.process_time() - c0)
        return None, None, diag
    om = clip[0] | clip[1] | clip[2]; core = clip[0] & clip[1] & clip[2]
    lab, n = label(om)
    p = (int(round(loc.p[0])), int(round(loc.p[1])))
    if not (0 <= p[0] < H and 0 <= p[1] < W) or not core[p]:
        return none('p_not_in_core')
    kk = int(lab[p]); objs = find_objects(lab); ys, xs = objs[kk - 1]
    sl = np.s_[max(ys.start - C.PAD_W4, 0):min(ys.stop + C.PAD_W4, H), max(xs.start - C.PAD_W4, 0):min(xs.stop + C.PAD_W4, W)]
    comp = lab[sl] == kk
    cw = [c[sl] for c in clip]
    cow0 = cw[0] & cw[1] & cw[2] & comp
    cow_full = core & (lab == kk)
    diag.update(n_core=int(cow0.sum()), comp_touches_frame=_touches_frame(lab == kk), core_touches_frame=_touches_frame(cow_full), n_comp=int((lab == kk).sum()), win=[sl[0].start, sl[0].stop, sl[1].start, sl[1].stop])
    if diag['core_touches_frame']:
        return none('core_touches_frame')
    if diag['n_core'] > POISSON_MAX:
        return none('core_too_large')
    e = np.asarray(e13[sl], np.float64); b = np.asarray(before[sl], np.float64)
    # 持ち上げるのは p を含む芯の小片だけ。τ は小片ごとに正規化されるので、縁に散らばる数 px の小片も 8 倍になり、等倍で白い点に見える（追補 22）。
    plab, _ = label(cow0); main = plab == plab[p[0] - sl[0].start, p[1] - sl[1].start]
    diag.update(n_main=int(main.sum()), n_pieces=int(plab.max()))
    pd0 = C.poisson_depth

    def pd_main(cow, S):
        t = pd0(cow, S)
        return None if t is None else np.where(main, t, 0.0)
    old = C.MAX_PX_POISSON, C.W4_P, pd0
    C.MAX_PX_POISSON, C.W4_P, C.poisson_depth = POISSON_MAX, w4_p, pd_main
    try:
        sg = C._w4_head(e, b, cw, comp, 1.0, gate_only=True)
        if sg is None:
            return none('no_known')
        r_in = float(distance_transform_edt(cow0).max())
        s_size = float(C.smoothstep((r_in / float(np.hypot(H, W)) - C.SIZE_GATE[0]) / (C.SIZE_GATE[1] - C.SIZE_GATE[0])))
        diag.update(r_in=r_in, s_size=s_size)
        sg *= s_size
        if sg <= 0:
            return none('small_core')
        omw = cw[0] | cw[1] | cw[2]
        d_this = distance_transform_edt(~comp); d_any = distance_transform_edt(~omw)
        mine = d_this <= d_any + 1e-6
        w = np.clip((C.GATE_FALL[0] - d_this) / C.GATE_FALL[1], 0, 1) * (~omw) * mine * sg
        estar = e + w[..., None] * (b - e)
        h = C._w4_head(estar, b, cw, comp, sg)
        if h is None:
            return none('no_known2')
        out = C._w4_body(estar, b, comp, h, ls_gain)
    finally:
        C.MAX_PX_POISSON, C.W4_P, C.poisson_depth = old
    cowh = h['cow']
    band = binary_dilation(cowh, iterations=3) & ~cowh & comp
    if not band.any():
        band = cowh
    u = float(np.median(h['uh'][band])); v = float(np.median(h['vh'][band]))
    ent = dict(sl=sl, reg=comp | (w > 0), u=u, v=v, r_in=r_in, glow_r=r_in, branch='white', s_size=s_size, sg=sg, meas=h['meas'], w4_p=w4_p)
    w4g = np.array(e13, np.float32)
    w4g[sl] = np.where(comp[..., None], out, np.where((w > 0)[..., None], estar, w4g[sl])).astype(np.float32)
    m = h['meas']
    E_sum = float(np.maximum(w4g[sl][..., 1].astype(np.float64) - np.asarray(e13[sl][..., 1], np.float64), 0).sum())
    diag.update(reason='acted', sg=float(sg), u=u, v=v, gain_p50=m['gain_p50'], gain_max=m['gain_max'], flat_frac=m['flat_frac'], E_sum=E_sum,
                sec=time.perf_counter() - t0, cpu=time.process_time() - c0)
    return w4g, ent, diag


def adopt(before, M, Mon, clip, e13=None, T=None, sun_glow=False, sun_strength_ev=3.0, exif=None, sun_loc=None, loc_T=None, white=None):
    """e13 は段 1 の出力（渡せば段 1 を省く）。戻り値は hl_core.adopt と同じ形 dict(e13, w4g, out, timing)。
    loc_T：locate_sun の表示行列（3x3、Y は行 1）。exif と loc_T が無く sun_loc も無ければ白の枝は何もしない。"""
    global LAST_WHITE
    LAST_WHITE = None
    if not 0 <= sun_strength_ev <= 4:
        raise ValueError(f'sun_strength_ev must be in [0, 4]: {sun_strength_ev}')
    wc = dict(w4_p=WHITE_W4_P, enabled=True); wc.update(white or {})
    T = C.Timer() if T is None else T
    clip = tuple(np.asarray(c, bool) for c in clip)
    if e13 is None:
        t = time.perf_counter(); e13 = C.stage1_13e(before, M, Mon, clip, T); T['t_13e'] = time.perf_counter() - t
    if not sun_glow:
        return dict(e13=e13, w4g=e13, out=e13, timing=dict(T))
    info = []; lw = dict(loc=None, diag=None, info=None, located=False, locate_cpu=0.0, reason='')
    with _adopted_settings():
        t = time.perf_counter(); w4g = C.stage2_w4g(e13, before, clip, info, T, ls_gain=2.0 ** sun_strength_ev); T['t_w4g'] = time.perf_counter() - t
        # 白の枝（段階 2b）：暖色の枝が何も開かなかったときだけ、locate_sun の位置を含む白い芯を持ち上げる。
        if info:
            lw['reason'] = 'warm_opened'
        elif not wc['enabled']:
            lw['reason'] = 'disabled'
        else:
            loc = sun_loc
            if loc is None and exif is not None and loc_T is not None:
                c0 = time.process_time(); loc = S.locate_sun(before, clip, loc_T, exif); lw['locate_cpu'] = time.process_time() - c0; lw['located'] = True
            lw['loc'] = loc
            if loc is None:
                lw['reason'] = 'no_exif'
            elif not loc.passed:
                lw['reason'] = f'loc_{loc.reason}'
            elif loc.ambiguous:
                lw['reason'] = 'loc_ambiguous'
            elif loc.cue not in ('grad', 'both'):
                lw['reason'] = 'loc_ray_only'
            else:
                w, ent, diag = white_core_lift(e13, before, clip, loc, 2.0 ** sun_strength_ev, wc['w4_p'])
                lw['diag'] = diag
                if ent is None:
                    lw['reason'] = diag['reason']
                else:
                    w4g = w; info.append(ent); lw['reason'] = 'acted'
        t = time.perf_counter()
        out = C.stage3_w4k(w4g, e13, clip, info, T)
        T['t_w4k'] = time.perf_counter() - t
    lw['info'] = info
    loc = lw['loc']; d = lw['diag'] or {}
    T['white.acted'] = lw['reason'] == 'acted'; T['white.reason'] = lw['reason']; T['white.located'] = lw['located']; T['white.locate_cpu'] = lw['locate_cpu']
    T['white.passed'] = bool(loc.passed) if loc is not None else False; T['white.cue'] = (loc.cue or '') if loc is not None else ''
    for kk in ('sec', 'cpu', 'E_sum', 'n_core'):
        if kk in d: T['white.' + kk] = float(d[kk])
    LAST_WHITE = lw
    return dict(e13=e13, w4g=w4g, out=out, timing=dict(T))
