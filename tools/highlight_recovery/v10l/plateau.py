"""張り付きの判定（plateau）を可視範囲だけで行う版（設計 5.1、12/18 Q5 の決定）。

試作 plateau_map.py（全 raw＝余白込み）との違いは入力だけ：
  - 山の候補は可視範囲の全画素のヒストグラムから（余白は数えない）。
  - 区画（TILE 四方）は可視範囲の左上起点。端の半端な区画も同じ規則（ちょうど山の値の画素が MIN_TILE 以上ある山のうち最低値）を、
    区画の中の画素だけで当てる（広げない・結合しない）。
  - 3×3 区画の最小は、画像の外の区画を +inf として取る。
定数・手順はそれ以外 plateau_map.py と同じ。
"""
import numpy as np

TOP_RANGE = 0.02      # 公称の上限 white から、黒からの幅の 2% 以内を探す
MIN_PEAK = 20
PEAK_RATIO = 6.0
WIN = 16
TILE = 128
MIN_TILE = 4


def find_peaks(v, black, white):
    """1 色の画素の値（整数）から、公称の上限 white の近くの山の値を返す（高い順）。"""
    if v.size == 0:
        return []
    top = int(white)
    span = max(int(TOP_RANGE * (white - black)), 1)
    k = np.clip(top - v, 0, span + 5)
    cnt = np.bincount(k, minlength=span + 6)[:span + 1]
    is_peak = np.zeros(span + 1, bool)
    for _ in range(8):
        added = False
        for i in range(span + 1):
            if is_peak[i] or cnt[i] < MIN_PEAK:
                continue
            lo, hi = max(0, i - WIN), min(span + 1, i + WIN + 1)
            sel = ~is_peak[lo:hi]; sel[i - lo] = False
            base = cnt[lo:hi][sel].mean() if sel.any() else 0.0
            if cnt[i] > PEAK_RATIO * max(base, 1.0):
                is_peak[i] = True; added = True
        if not added:
            break
    return [top - i for i in np.nonzero(is_peak)[0]]


def clip_map_visible(raw_vis, cfa_vis, black, white, ncolor=3):
    """可視範囲の整数 raw と CFA（0/1/2）から (clipped[bool, 可視範囲], level[ncolor, th, tw], 山の候補 {色: [値]})。"""
    raw = np.asarray(raw_vis).astype(np.int64)
    H, W = raw.shape
    th, tw = -(-H // TILE), -(-W // TILE)
    clipped = np.zeros(raw.shape, bool)
    level = np.full((ncolor, th, tw), np.inf)
    cands = {}
    ty = (np.arange(H) // TILE)[:, None]; tx = (np.arange(W) // TILE)[None, :]
    tid = ty * tw + tx
    for c in range(ncolor):
        m = cfa_vis == c
        peaks = find_peaks(raw[m], black, white)
        cands[c] = peaks
        if not peaks:
            continue
        exact = m & np.isin(raw, peaks)
        lv = np.full(th * tw, np.inf)
        for p in sorted(peaks, reverse=True):            # 低い値で上書き → 区画の一番低い山
            n = np.bincount(tid[m & (raw == p)], minlength=th * tw)
            lv = np.where(n >= MIN_TILE, p, lv)
        lv = lv.reshape(th, tw)
        pad = np.pad(lv, 1, constant_values=np.inf)      # 画像の外の区画は「なし」
        lv3 = np.min(np.stack([pad[dy:dy + th, dx:dx + tw] for dy in range(3) for dx in range(3)]), 0)
        level[c] = lv3
        full = lv3[ty, tx]
        clipped |= m & ((raw >= full) | exact)
    return clipped, level, cands


def sat_levels(m, cfa, clipped):
    """s_k＝clipped サイトの m（WB 後 f32）の中央値（f32 配列に np.median）。clipped が無いチャンネルは NaN。（sitelib.satlev と同じ）"""
    return np.array([float(np.median(m[(cfa == k) & clipped])) if ((cfa == k) & clipped).any() else np.nan for k in range(3)])
