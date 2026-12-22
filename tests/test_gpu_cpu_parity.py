"""Metal 版の defringe / ca_axial_cleanup が CPU 版と（端を含め）一致することを小さい合成画像で確かめる。
Metal が無い環境では GPU 指定が CPU に落ちるだけなので、darwin 以外は skip する。"""
import sys
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Metal is macOS only")


def _wrapper():
    core = pytest.importorskip("libraw_enhanced._core")
    return core.LibRawWrapper()


def _scene(h=75, w=101, seed=3):
    """端を含めて縁・紫フリンジ・緑ハロ・ノイズを持つ線形 RGB (H,W,3)、値は 0..~1。"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 0.12, np.float32)
    img[:, : w // 3] = 0.9                                   # 明るい領域（縁が左端から離れた所にある）
    img[10:40, 5:25] = 0.95                                   # 左端に接する明部
    img[:, w // 3: w // 3 + 3] = (0.55, 0.10, 0.55)           # 紫フリンジ
    img[50:70, 60:62] = (0.15, 0.6, 0.15)                     # 緑の線
    img[45:75, 70:101] = (0.2, 0.7, 0.25)                     # 右下端に接する緑の領域
    img[:, :, 0] = np.roll(img[:, :, 0], 1, axis=1)           # R をずらして軸上色収差風の段差を作る
    img[:, :, 2] = np.roll(img[:, :, 2], -1, axis=0)
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    return np.ascontiguousarray(np.clip(img, 0, 1.2), np.float32)


def _run(fn, img, **kw):
    w = _wrapper()
    out = []
    for gpu in (False, True):
        w.set_gpu_acceleration(gpu)
        out.append(np.asarray(getattr(w, fn)(img.copy(), **kw), np.float32))
    return out


def test_ca_axial_cleanup_matches_cpu_including_edges():
    img = _scene()
    cpu, gpu = _run("ca_axial_cleanup", img, radius=6, epsilon=1e-4, strength=0.3, reference_level=1.0)
    assert np.abs(cpu - img).max() > 1e-3              # 補正が実際に効いている入力
    e = np.abs(gpu - cpu)
    assert e.max() < 1e-3
    assert max(e[:, :7].max(), e[:, -7:].max(), e[:7].max(), e[-7:].max()) < 1e-3   # 窓が端で切り詰められる帯


def test_defringe_matches_cpu_including_edges():
    img = _scene()
    # strength<=1.25 で R/B 単独掃除 (solo) は無効。solo は CPU の decode 内（入出力が同じバッファ）では
    # 主処理後の値を読む仕様で、別バッファで呼ぶ numpy API の CPU とは結果が違うため、ここでは比べない。
    kw = dict(radius=10.0, strength=1.0, defringe_green=True, edge_threshold=0.1,
              chroma_threshold=0.15, green_strength=0.3, reference_level=1.0)
    cpu, gpu = _run("defringe", img, **kw)
    assert np.abs(cpu - img).max() > 1e-2              # 補正が実際に効いている入力
    e = np.abs(gpu - cpu).max(-1)
    assert e.max() < 2e-2
    assert (e > 1e-3).mean() < 1e-3
