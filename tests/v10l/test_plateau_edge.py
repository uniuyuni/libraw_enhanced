"""設計 5.1・14 節：可視範囲だけの plateau。いちばん外の画素（縁の 1 列/1 行）を飽和させても、s_k と内側の clipped が変わらないこと。"""
import numpy as np
import pytest

from v10l.plateau import clip_map_visible, sat_levels

BLACK, WHITE = 100, 4000
WB = np.array([2.0, 1.0, 1.6], np.float32)


def _bayer(h, w):
    cfa = np.empty((h, w), np.uint8)
    cfa[0::2, 0::2] = 0; cfa[0::2, 1::2] = 1; cfa[1::2, 0::2] = 1; cfa[1::2, 1::2] = 2
    return cfa


def _scene(h, w, seed=0):
    """暗い背景（飽和なし）。"""
    return np.random.default_rng(seed).integers(300, 2500, (h, w)).astype(np.int64)


def _run(raw, cfa):
    """(clipped, s_k)。m＝(raw−black)/(white−black)·wb。"""
    clipped, _, _ = clip_map_visible(raw, cfa, BLACK, WHITE)
    m = ((raw - BLACK) / (WHITE - BLACK)).astype(np.float32) * WB[cfa]
    return clipped, sat_levels(m, cfa, clipped)


def _edge(shape):
    e = np.zeros(shape, bool); e[0, :] = e[-1, :] = True; e[:, 0] = e[:, -1] = True
    return e


def _assert_inner_same(raw, cfa, edge_mask, inner):
    """edge_mask の画素を飽和値にした版と、しない版で、s_k と内側（inner）の clipped が同じ。"""
    c0, s0 = _run(raw, cfa)
    raw2 = raw.copy(); raw2[edge_mask] = WHITE
    c1, s1 = _run(raw2, cfa)
    assert np.array_equal(s0, s1, equal_nan=True)
    assert np.array_equal(c0[inner], c1[inner])


def test_outermost_ring_with_interior_blob():
    h = w = 300; cfa = _bayer(h, w); raw = _scene(h, w); raw[100:180, 100:180] = WHITE
    inner = np.zeros((h, w), bool); inner[1:-1, 1:-1] = True
    _assert_inner_same(raw, cfa, _edge((h, w)), inner)


def test_blob_touching_edge_outermost_column():
    h, w = 300, 300; cfa = _bayer(h, w); raw = _scene(h, w); raw[100:200, 1:60] = WHITE      # 塊は列 1 から。列 0 を飽和させる／させない
    mask = np.zeros((h, w), bool); mask[100:200, 0] = True
    inner = np.ones((h, w), bool); inner[:, 0] = False
    _assert_inner_same(raw, cfa, mask, inner)


def test_peak_only_in_partial_edge_tile():
    h, w = 300, 266                                           # 列方向の最後の区画は幅 10（半端）
    cfa = _bayer(h, w); raw = _scene(h, w); raw[20:120, 257:266] = WHITE   # 山は半端な区画の中だけ。最後の列 265 を飽和させる／させない
    mask = np.zeros((h, w), bool); mask[20:120, 265] = True
    inner = np.ones((h, w), bool); inner[:, 265] = False
    c0, s0 = _run(raw, cfa)
    assert c0[20:120, 257:265].sum() > 0                       # 前提：半端な区画で山が検出されている
    _assert_inner_same(raw, cfa, mask, inner)


def test_ring_only_inner_clipped_unchanged():
    """縁の環だけが飽和している写真：内側の clipped は環の有無で変わらない（s_k は下の xfail の事実）。"""
    h = w = 300; cfa = _bayer(h, w); raw = _scene(h, w); e = _edge((h, w)); inner = ~e
    c0, _ = _run(raw, cfa); raw2 = raw.copy(); raw2[e] = WHITE; c1, _ = _run(raw2, cfa)
    assert np.array_equal(c0[inner], c1[inner])


@pytest.mark.xfail(strict=True, reason='規則上の事実：縁の環だけが飽和している写真では、環が山を作るので s_k が「なし」から値に変わる')
def test_ring_only_saturation_keeps_s_k():
    h = w = 300; cfa = _bayer(h, w); raw = _scene(h, w)
    _, s0 = _run(raw, cfa); raw2 = raw.copy(); raw2[_edge((h, w))] = WHITE; _, s1 = _run(raw2, cfa)
    assert np.array_equal(s0, s1, equal_nan=True)
