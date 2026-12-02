"""Outcome checks on clipped CFA measurements, before any display mapping."""
import pathlib
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
import highlight_recovery_simple as S

PATTERNS = (
    np.array([[0, 1], [1, 2]], np.uint8),
    np.array([[1,1,0,1,1,2],[1,1,2,1,1,0],[2,0,1,0,2,1],
              [1,1,2,1,1,0],[1,1,0,1,1,2],[0,2,1,2,0,1]], np.uint8),
)


def scene(colour, cap, textured=False):
    shape = (97, 257)
    yy, xx = np.indices(shape, dtype=np.float32)
    light = .25 + 1.65*np.sin(np.pi*xx/256)**2
    if textured:
        light *= 1 + .035*np.cos(yy*.18)
    rgb = light[..., None]*np.array(colour, np.float32)
    for pattern in PATTERNS:
        p = len(pattern)
        cfa = np.tile(pattern, (98//p+1, 258//p+1))[:97, :257]
        truth = np.take_along_axis(rgb, cfa[..., None], -1)[..., 0]
        ceilings = np.asarray(cap, np.float32)[cfa]
        yield rgb, cfa, truth, np.minimum(truth, ceilings), truth >= ceilings


class SimpleRecoveryTest(unittest.TestCase):
    def test_no_clipping_preserves_real_magenta_exactly(self):
        for _, cfa, truth, raw, clipped in scene((1., .16, .85), (3.,3.,3.)):
            np.testing.assert_array_equal(S.reconstruct(raw,cfa,clipped), truth)

    def test_two_clipped_colours_recover_from_surviving_blue(self):
        for _, cfa, truth, raw, clipped in scene((1., .65, .35), (.8,.7,1.)):
            got = S.reconstruct(raw,cfa,clipped,ceiling=(.8,.7,1.))
            np.testing.assert_array_equal(got[~clipped], raw[~clipped])
            self.assertTrue((got[clipped] >= raw[clipped]).all())
            self.assertLess(float(np.quantile(abs(got[clipped]/truth[clipped]-1),.95)), .025)
            self.assertGreater(float(got.max()), 1.)

    def test_clipped_magenta_is_not_forced_to_neutral(self):
        for _, cfa, truth, raw, clipped in scene((1., .16, .85), (.8,1.,.7)):
            got = S.reconstruct(raw,cfa,clipped,ceiling=(.8,1.,.7))
            self.assertLess(float(np.quantile(abs(got[clipped]/truth[clipped]-1),.95)), .035)
            np.testing.assert_array_equal(got[cfa==1], raw[cfa==1])

    def test_surviving_texture_keeps_phase_and_amplitude(self):
        for _, cfa, truth, raw, clipped in scene((1., .65, .35), (.8,.7,1.),True):
            got = S.reconstruct(raw,cfa,clipped,ceiling=(.8,.7,1.))
            # Red samples in the central saturated area; subtract the smooth
            # illumination, measuring detail separately from mean brightness.
            select = clipped & (cfa==0)
            select[:,:90] = False; select[:,167:] = False
            detail_truth = truth-cv2.GaussianBlur(truth,(0,0),9)
            detail_got = got-cv2.GaussianBlur(got,(0,0),9)
            a,b = detail_truth[select], detail_got[select]
            self.assertGreater(float(np.corrcoef(a,b)[0,1]), .98)
            self.assertTrue(.8 < float(b.std()/a.std()) < 1.2)

    def test_all_clipped_without_colour_context_is_explicitly_undetermined(self):
        cfa = np.tile(PATTERNS[0], (8,8))
        with self.assertRaisesRegex(ValueError, 'No safe colour'):
            S.reconstruct(np.ones((16,16),np.float32), cfa, np.ones((16,16),bool))


if __name__ == '__main__':
    unittest.main()
