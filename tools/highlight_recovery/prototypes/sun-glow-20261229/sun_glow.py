"""sun glow の段 2・3 を 1 つの関数にまとめたもの。

12/15 の試作 run_v8.py --core soft と同じ計算。hl_core の関数を呼び出しの間だけ差し替える。
  S7：門と段 3 の基準の G に、復元で持ち上がった値ではなく復元前の台の高さを使う。
  S8：暖色の芯の見た目は柔らかい立ち上がり（WHITE_W4_P）、グレアの量は元の立ち上がり（W4_P）から決める。
"""
import numpy as np

import hl_core as C
import hl_sunopt as SOPT


def _plateau_g(b):
    return np.maximum(b[..., 1], 0.5 * (b[..., 0] + b[..., 2]))


def apply(before, v1, clip, to_srgb, exif, strength_ev=3.0):
    """before：1 回目のデモザイク、v1：復元後（どちらもカメラ RGB・WB 後）、clip：色ごとの飽和の画素マップ 3 枚。
    戻り：(出力, 光らせた成分の一覧, 白い太陽の判定の理由)。光らせなければ出力は v1 と同じ値。"""
    head0, body0, glare0 = C._w4_head, C._w4_body, C.stage3_w4k
    glare_src = []   # 暖色の成分ごとの (芯, グレアの量を決める G)
    opened = []

    def head(e, b, cw, comp, sg_fixed=None, gate_only=False):
        e = np.array(e, np.float64)
        e[..., 1] = np.where(cw[1] & comp, np.minimum(e[..., 1], _plateau_g(b)), e[..., 1])
        return head0(e, b, cw, comp, sg_fixed, gate_only)

    def body(e, b, comp, h, ls_gain):
        plate = body0(e, b, comp, h, ls_gain)
        if not SOPT.WHITE_W4_P > C.W4_P:     # 白い太陽の経路はすでに柔らかい
            return plate
        old, C.W4_P = C.W4_P, SOPT.WHITE_W4_P
        try:
            soft = body0(e, b, comp, h, ls_gain)
        finally:
            C.W4_P = old
        glare_src.append((h['cow'], plate[..., 1].astype(np.float32)))
        return soft

    def glare(w4g, e13, clip_, info, T=None):
        opened.extend(info)
        ref = np.array(e13, np.float32)
        for c in info:
            sl = c['sl']
            r = ref[sl]
            q = c['reg'] & clip_[1][sl]
            r[..., 1] = np.where(q, np.minimum(r[..., 1], _plateau_g(np.asarray(before[sl], np.float32))), r[..., 1])
        warm = [c for c in info if c['branch'] == 'warm']
        assert len(warm) == len(glare_src), (len(warm), len(glare_src))
        if not warm:
            return glare0(w4g, ref, clip_, info, T)
        src = np.array(w4g, np.float32)
        for c, (core, g) in zip(warm, glare_src):
            src[c['sl']][..., 1][core] = g[core]
        lit = glare0(src, ref, clip_, info, T)
        out = lit.copy()
        for c, (core, _) in zip(warm, glare_src):
            sl = c['sl']
            out[sl][core] = (np.asarray(w4g[sl], np.float32)[core] + (lit[sl] - src[sl])[core]).astype(np.float32)
        return out

    C._w4_head, C._w4_body, C.stage3_w4k = head, body, glare
    try:
        r = SOPT.adopt(before, None, None, clip, e13=v1, sun_glow=True, sun_strength_ev=strength_ev, exif=exif, loc_T=to_srgb)
    finally:
        C._w4_head, C._w4_body, C.stage3_w4k = head0, body0, glare0
    return r['out'], opened, SOPT.LAST_WHITE['reason']
