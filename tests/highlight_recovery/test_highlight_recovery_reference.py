"""Outcome tests for the experimental recovery, independent of Lightroom.

Ground truth is an unclipped linear signal. The input is genuinely clipped at
per-channel sensor ceilings. Check colour, texture, seams, and untouched data.
"""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools" / "highlight_recovery"))
import _paths  # 移管: ShadeWave の場所
ROOT = _paths.SHADEWAVE
import highlight_recovery_reference as R


def signal(color, shape=(65, 257)):
    yy, xx = np.indices(shape, dtype=np.float32)
    light = 0.25 + 2.5 * xx / max(shape[1] - 1, 1)
    texture = 1.0 + 0.025 * np.sin(xx * 1.7) * np.cos(yy * 1.1)
    return (np.asarray(color, np.float32) * (light * texture)[..., None]).astype(np.float32)


def clip(truth, cap):
    cap = np.asarray(cap, np.float32)
    return np.minimum(truth, cap), (truth >= cap).astype(np.float32)


class RecoveryOutcomeTest(unittest.TestCase):
    def test_broad_green_clipping_uses_the_surviving_red_and_blue(self):
        yy,xx=np.indices((97,513),dtype=np.float32)
        base=(1.+.45*np.cos(yy/12))[...,None]*np.array([.7,.4,.2],np.float32)
        glare=1.8*np.sin(np.pi*xx/512)**2
        truth=base+glare[...,None]
        src,k=clip(truth,(3.5,1.,3.5))
        got=R.reconstruct(src,k,ceiling=(3.5,1.,3.5))
        selected=k[...,1]>0
        self.assertLess(float(np.quantile(np.abs(got[selected]/truth[selected]-1),.95)),.035)
        np.testing.assert_array_equal(got[...,0],src[...,0])
        np.testing.assert_array_equal(got[...,2],src[...,2])

    def test_white_glare_restores_live_channel_texture_at_the_right_amplitude(self):
        import cv2
        yy,xx=np.indices((65,513),dtype=np.float32)
        base=(1.+.2*np.cos(yy/8))[...,None]*np.array([.7,.4,.2],np.float32)
        glare=1.8*np.sin(np.pi*xx/512)**2*(1.+.015*np.sin(xx*1.7)*np.cos(yy))
        truth=base+glare[...,None]
        src,k=clip(truth,(1.5,1.,3.5))
        got=R.reconstruct(src,k,ceiling=(1.5,1.,3.5))
        def detail(a):
            d=np.diff(a[:,200:300,0],axis=1)
            return d-cv2.GaussianBlur(d,(0,0),2)
        expected,actual=detail(truth),detail(got)
        self.assertGreater(float(np.corrcoef(expected.ravel(),actual.ravel())[0,1]),.995)
        self.assertLess(abs(float(actual.std()/expected.std())-1.),.1)

    def test_broad_specular_gradient_with_two_clipped_channels(self):
        yy,xx=np.indices((65,513),dtype=np.float32)
        spec=1.8*np.sin(np.pi*xx/512)**2
        truth=np.array([.7,.4,.2],np.float32)+spec[...,None]
        src,k=clip(truth,(1.5,1.,3.5))
        got=R.reconstruct(src,k,ceiling=(1.5,1.,3.5))
        selected=k.sum(-1)==2
        self.assertLess(float(np.quantile(np.abs(got[selected]/truth[selected]-1),.95)),.035)

    def test_broad_warm_light_does_not_get_forced_to_white(self):
        yy,xx=np.indices((65,513),dtype=np.float32)
        light=1.8*np.sin(np.pi*xx/512)**2
        truth=np.array([.7,.15,.5],np.float32)+light[...,None]*np.array([1.,.75,.45],np.float32)
        src,k=clip(truth,(1.2,1.,3.))
        got=R.reconstruct(src,k,ceiling=(1.2,1.,3.))
        selected=k.sum(-1)==2
        self.assertLess(float(np.quantile(np.abs(got[selected]/truth[selected]-1),.95)),.035)

    def test_partial_damage_in_all_channels_keeps_measured_contrast(self):
        yy,xx=np.indices((33,97),dtype=np.float32)
        value=.3+.5*xx/96+.01*np.sin(xx*1.5)*np.cos(yy)
        src=np.repeat(value[...,None],3,axis=-1)
        influence=np.full_like(src,.25)
        influence[:,:8]=0
        got=R.reconstruct(src,influence)
        np.testing.assert_allclose(got,src,atol=2e-5)

    def test_partial_cfa_footprint_does_not_seed_false_highlight_colour(self):
        truth = signal((1.6, .35, 1.3), (49, 193))
        src, full = clip(truth, (1, 1, 1))
        # Only some interpolation samples are clipped, but the resulting
        # channel is already biased. The live green carries the real texture.
        influence = full / 3
        got = R.reconstruct(src, influence)
        selected = full.sum(-1) == 2
        self.assertLess(float(np.quantile(np.abs(got[selected]/truth[selected]-1), .95)), .04)
        np.testing.assert_array_equal(got[...,1],src[...,1])

    def test_unclipped_magenta_blue_and_hdr_are_bitwise_unchanged(self):
        rng = np.random.default_rng(7)
        src = rng.uniform(-0.05, 4, (23, 31, 3)).astype(np.float32)
        got = R.reconstruct(src, np.zeros_like(src))
        self.assertTrue(np.array_equal(got, src))
        self.assertFalse(np.shares_memory(src, got))

    def test_one_distant_saturation_does_not_recolour_valid_magenta(self):
        src = signal((1.6, 0.35, 1.3), (25, 65))
        k = np.zeros_like(src)
        k[2, 2, 1] = 1
        got = R.reconstruct(src, k)
        np.testing.assert_array_equal(got[k == 0], src[k == 0])

    def test_saturated_magenta_stays_magenta_with_one_channel_texture(self):
        truth = signal((1.6, 0.35, 1.3))
        src, k = clip(truth, (1.0, 1.0, 1.0))
        got = R.reconstruct(src, k)
        # R and B clip over most of the frame; G still contains real texture.
        sel = (k.sum(-1) == 2)
        rel = np.abs(got[sel] / truth[sel] - 1)
        self.assertLess(np.quantile(rel, 0.95), 0.035)
        self.assertGreater(float(np.median(got[sel, 0] / got[sel, 1])), 4.3)
        np.testing.assert_array_equal(got[..., 1], src[..., 1])

    def test_sky_gradient_has_no_step_when_second_channel_clips(self):
        truth = signal((0.40, 1.0, 1.6))
        cap = (1.55, 1.0, 1.75)
        src, k = clip(truth, cap)
        got = R.reconstruct(src, k, ceiling=cap)
        self.assertLess(float(np.quantile(np.abs(got / truth - 1), 0.95)), 0.035)
        # Recovery error must not gain a jump at the 1ch -> 2ch transition.
        error = np.log(np.maximum(got, 1e-6) / truth)
        self.assertLess(float(np.abs(np.diff(error, axis=1)).max()), 0.025)

    def test_half_frame_skin_texture_comes_from_live_channel(self):
        truth = signal((1.25, 0.83, 0.55))
        src, k = clip(truth, (1.05, 1.0, 1.8))
        got = R.reconstruct(src, k, ceiling=(1.05, 1.0, 1.8))
        sel = k.sum(-1) == 2
        self.assertGreater(int(sel.sum()), truth.shape[0] * truth.shape[1] // 2)
        self.assertLess(float(np.quantile(np.abs(got[sel] / truth[sel] - 1), 0.95)), 0.035)
        src_detail = np.diff(np.log(truth[..., 0]), axis=1)
        out_detail = np.diff(np.log(got[..., 0]), axis=1)
        self.assertGreater(float(np.corrcoef(src_detail.ravel(), out_detail.ravel())[0, 1]), 0.995)

    def test_restoring_one_object_does_not_borrow_adjacent_object_colour(self):
        truth = signal((1.6, 0.35, 1.3), (96, 193))
        truth[48:] = signal((0.35, 1.0, 0.45), (48, 193))
        src, k = clip(truth, (1, 1, 1))
        got = R.reconstruct(src, k)
        # Exclude the material boundary; both objects have their own valid seeds.
        for region in (np.s_[8:36, 110:180], np.s_[60:88, 110:180]):
            self.assertLess(float(np.quantile(np.abs(got[region] / truth[region] - 1), 0.9)), 0.08)

    def test_colour_gradient_is_extended_across_a_large_clipped_region(self):
        yy, xx = np.indices((49, 257), dtype=np.float32)
        t = xx / 256
        light = .3 + 2.2*np.sin(np.pi*t)**2
        color = np.stack((1.4*np.exp(.3*t), .8*np.exp(-.2*t), np.full_like(t,.25)), -1)
        truth = light[...,None]*color
        src, k = clip(truth, (1,1,1))
        got = R.reconstruct(src, k)
        self.assertLess(float(np.quantile(np.abs(got/truth-1),.99)), .025)

    def test_changing_specular_component_does_not_keep_diffuse_colour_fixed(self):
        yy, xx = np.indices((49, 257), dtype=np.float32)
        spec = 1.3*np.sin(np.pi*xx/256)**2
        truth = np.array([.7,.15,.5],np.float32) + spec[...,None]
        src, k = clip(truth, (1,1,1))
        got = R.reconstruct(src, k)
        # In the 1ch rim the live G/B measurements identify the changing
        # mixture. The all-clipped centre has no such ground-truth guarantee.
        one = k.sum(-1) == 1
        self.assertLess(float(np.quantile(np.abs(got[one]/truth[one]-1),.95)), .025)
        np.testing.assert_array_equal(got[k==0],src[k==0])

    def test_diagnostic_transform_maps_camera_neutral_to_neutral(self):
        from evaluate_highlight_recovery import camera_to_srgb, display
        matrix = np.array([[1.3459663,-.2556075,-.0511118,0],
                           [-.5445989,1.5081673,.0205351,0],[0,0,1.2118128,0]],np.float32)
        transform = camera_to_srgb(matrix)
        rgb = np.full((3,7,3),2.,np.float32)
        got = rgb @ transform.T
        self.assertLess(float(np.ptp(got[0,0])),.001)
        view = display(rgb,transform,1.)
        self.assertLessEqual(int(np.ptp(view[0,0])),1)
        self.assertLess(int(view.max()),255)

    def test_no_darkening_hdr_no_mutation_and_determinism(self):
        truth = signal((1.3, 0.8, 0.5), (33, 65))
        src, k = clip(truth, (1, 1, 1))
        original = src.copy()
        got = R.reconstruct(src, k)
        self.assertTrue(np.all(got >= src))
        self.assertGreater(float(got.max()), 1.5)
        self.assertTrue(np.isfinite(got).all())
        np.testing.assert_array_equal(src, original)
        np.testing.assert_array_equal(got, R.reconstruct(src, k))

    def test_all_channel_clipping_does_not_invent_chroma_or_texture(self):
        src = np.ones((17, 23, 3), np.float32)
        got = R.reconstruct(src, np.ones_like(src))
        np.testing.assert_allclose(got, src, atol=1e-6)

    def test_tiny_images_and_invalid_inputs(self):
        for shape in ((1, 1, 3), (1, 9, 3), (9, 1, 3)):
            src = np.ones(shape, np.float32)
            self.assertTrue(np.isfinite(R.reconstruct(src, np.ones_like(src))).all())
        with self.assertRaises(ValueError):
            R.reconstruct(np.ones((2, 3, 3)), np.ones((2, 2, 3)))
        with self.assertRaises(ValueError):
            R.reconstruct(np.ones((2, 3, 3)), np.ones((2, 3, 3)), ceiling=(1, 0, 1))


class MosaicInfluenceTest(unittest.TestCase):
    def test_bayer_and_xtrans_do_not_mark_other_channels_or_far_pixels(self):
        patterns = (np.array([[0, 1], [1, 2]]),
                    np.array([[1, 1, 0, 1, 1, 2], [1, 1, 2, 1, 1, 0], [2, 0, 1, 0, 2, 1],
                              [1, 1, 2, 1, 1, 0], [1, 1, 0, 1, 1, 2], [0, 2, 1, 2, 0, 1]]))
        for pat in patterns:
            yy, xx = np.indices((31, 37))
            cfa = pat[yy % len(pat), xx % len(pat)]
            clipped = np.zeros(cfa.shape, bool)
            clipped[15, 18] = True
            got = R.cfa_influence(clipped, cfa)
            self.assertTrue(np.all(got[:12] == 0))
            for c in range(3):
                if c != cfa[15, 18]:
                    self.assertTrue(np.all(got[..., c] == 0))
            self.assertGreater(float(got[15, 18, cfa[15, 18]]), 0)


if __name__ == "__main__":
    unittest.main()
