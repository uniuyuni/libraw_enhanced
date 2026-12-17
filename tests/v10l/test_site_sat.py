"""設計 5.2・5.3：site_sat と near-clip の基本性質（小さな合成データ）。"""
import numpy as np

from v10l.ref import near_clip_sat, site_sat


def _g_only(m):
    """全サイトが G（cfa=1）の画像。s＝[なし, 1.0, なし]。t＝m（s_G＝1）。"""
    return np.asarray(m, np.float32), np.ones(m.shape, np.uint8), np.array([np.nan, 1.0, np.nan])


def test_site_sat_hill_sets_tau_and_threshold():
    rng = np.random.default_rng(1); top = 1 - 2e-5
    bg = rng.uniform(0.2, 0.96, 30050)                                   # 背景：1 区間あたり約 79 個（h0≈79 → しきい値 158）
    hill = np.concatenate([top - 0.002 * (j + rng.uniform(0.01, 0.99, 300)) for j in range(3)])   # 区間 0〜2 に 300 個ずつ
    m, cfa, s = _g_only(np.concatenate([bg, hill, np.full(50, 1.0)]).reshape(200, 155))
    sat, tau = site_sat(m, cfa, s)
    assert np.isclose(tau[1], top - 3 * 0.002) and np.isnan(tau[0]) and np.isnan(tau[2])
    assert np.array_equal(sat, m >= np.float32(tau[1] * s[1]))           # 比較は m ≥ f32(τ·s)
    assert sat.sum() >= 950                                              # 丘 900 ＋ 頂 50（背景の取りこぼし分は上端付近に無い）


def test_site_sat_no_top_sites_means_no_saturation():
    m, cfa, s = _g_only(np.random.default_rng(2).uniform(0.2, 0.99, (50, 50)))   # t≥top が 1 つも無い
    sat, tau = site_sat(m, cfa, s)
    assert not sat.any() and np.isnan(tau).all()


def test_site_sat_channel_without_s_is_ignored():
    m = np.full((20, 20), 1.0, np.float32); cfa = np.zeros((20, 20), np.uint8)   # R だけ。s_R なし
    sat, tau = site_sat(m, cfa, np.array([np.nan, 1.0, 1.0]))
    assert not sat.any()


def test_near_clip_band_from_exponential_foot():
    """飽和の塊のすぐ外側の 1 周（n9）の未飽和サイトに、τ の下へ指数の裾（λ＝0.004）を作る。帯＝τ−3λ。遠くの同じ値のサイトは対象外。"""
    rng = np.random.default_rng(3); tau0 = 0.994; lam_true = 0.004
    m = np.full((120, 120), 0.5, np.float32); sat = np.zeros((120, 120), bool); sat[30:90, 30:90] = True; m[sat] = 1.0
    ring = np.zeros_like(sat); ring[29:91, 29:91] = True; ring &= ~sat
    # 1 周の各サイトに d＝τ−t を指数分布（λ＝0.004）から 1 個ずつ（約 244 個）
    ys, xs = np.nonzero(ring); d = rng.exponential(lam_true, len(ys)); d = np.clip(d, 1e-4, 0.0299)
    m[ys, xs] = (tau0 - d).astype(np.float32)
    far = (np.arange(120)[:, None] > 100) & (np.arange(120)[None, :] > 100); m[far] = np.float32(tau0 - 0.001)     # n9 の外
    cfa = np.ones((120, 120), np.uint8); s = np.array([np.nan, 1.0, np.nan]); tau = np.array([np.nan, tau0, np.nan])
    sat2, info = near_clip_sat(m, cfa, s, sat, tau)
    assert info[0] is None and info[2] is None
    lam = info[1]['lam']; assert 0.5 * lam_true < lam < 1.6 * lam_true
    assert np.isclose(info[1]['band'], tau0 - 3 * lam)
    assert (sat2 | sat).sum() == sat2.sum() and not (sat & ~sat2).any()   # 広がるだけ
    added = sat2 & ~sat
    assert added.sum() == info[1]['n'] > 0
    assert not (added & far).any() and not (added & ~ring).any()          # 追加は 3×3 に飽和サイトのある所だけ
    assert np.array_equal(added[ring], (m[ring] / np.float32(1.0)) >= np.float32(info[1]['band']))   # 帯以上だけ


def test_near_clip_no_excess_means_no_band():
    m = np.full((60, 60), 0.5, np.float32); sat = np.zeros((60, 60), bool); sat[20:40, 20:40] = True; m[sat] = 1.0   # 外周は 0.5（τ の遠く）
    sat2, info = near_clip_sat(m, np.ones((60, 60), np.uint8), np.array([np.nan, 1.0, np.nan]), sat, np.array([np.nan, 0.994, np.nan]))
    assert np.array_equal(sat2, sat) and info[1]['n'] == 0
