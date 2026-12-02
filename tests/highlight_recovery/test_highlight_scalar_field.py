"""Outcome tests for the experimental RAW-supported brightness field."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from highlight_scalar_field import LOG_CAP, raw_observations, solve_scalar


def solve(obs, confidence, weight=None, rgb=None):
    shape = obs.shape
    rgb = np.ones((*shape, 3), np.float32) if rgb is None else rgb
    weight = np.ones(shape) if weight is None else weight
    return solve_scalar(rgb, weight, np.eye(3), obs, confidence)



class ScalarFieldOutcomes(unittest.TestCase):
    def test_unsupported_and_zero_weight_are_unchanged(self):
        obs = np.full((16, 16), .2)
        out, u, _ = solve(obs, np.zeros_like(obs))
        assert np.array_equal(out, np.ones_like(out)) and np.count_nonzero(u) == 0
        weight = np.ones_like(obs); weight[:, :4] = 0
        out, u, _ = solve(obs, np.ones_like(obs), weight)
        assert np.count_nonzero(u[:, :4]) == 0 and np.all(u[:, 4:] > 0)


    def test_constant_observation_has_shrunken_gain_and_preserves_colour(self):
        rgb = np.broadcast_to([.4, .6, .9], (18, 18, 3)).astype(np.float32).copy()
        target = np.full((18, 18), .2)
        out, u, _ = solve(target, np.ones_like(target), rgb=rgb)
        np.testing.assert_allclose(u, .2 / 1.1, atol=1e-7)
        np.testing.assert_allclose(out / rgb, np.exp(u)[..., None] * np.ones(3), atol=1e-7)


    def test_sign_monotonic_and_extreme_gain_is_bounded(self):
        shape = (12, 12)
        outputs = [solve(np.full(shape, v), np.ones(shape))[1] for v in (-1e10, -.1, 0, .1, 1e10)]
        assert all(np.all(a < b) for a, b in zip(outputs, outputs[1:]))
        assert all(np.isfinite(x).all() and abs(x).max() <= LOG_CAP for x in outputs)


    def test_cfa_sampling_does_not_make_checkerboard_for_constant_colour(self):
        patterns = [np.array([[0, 1], [1, 2]]), np.array([[1,2,1,1,0,1],[0,1,0,2,1,2],[1,2,1,1,0,1],[1,0,1,1,2,1],[2,1,2,0,1,0],[1,0,1,1,2,1]])]
        for pattern in patterns:
            cfa = np.tile(pattern, (12, 12))
            rgb = np.broadcast_to([.2, .3, .4], (*cfa.shape, 3)).copy()
            raw = np.take_along_axis(rgb, cfa[..., None], -1)[..., 0] * 1.1
            target, conf, _ = raw_observations(rgb, raw, cfa, np.zeros(cfa.shape, bool), np.ones(3), np.ones(3), np.ones(3))
            out, u, _ = solve(target, conf, rgb=rgb)
            assert np.ptp(u) < 1e-7 and np.isfinite(out).all()


    def test_disappearing_two_colours_remains_smooth(self):
        pattern=np.array([[0,1],[1,2]])
        cfa=np.tile(pattern,(32,32)); h,w=cfa.shape
        rgb=np.full((h,w,3),.5)
        # R stays safe; G/B approach the clip threshold smoothly across the frame.
        vals=np.broadcast_to(np.linspace(.75,1.02,w),(h,w))
        raw=np.where(cfa==0,.55,vals)
        target,conf,_=raw_observations(rgb,raw,cfa,raw>=1,np.ones(3),np.ones(3),np.ones(3))
        _,u,_=solve(target,conf,rgb=rgb)
        line=u[h//2]
        assert np.max(np.abs(np.diff(line,2))) < .002
        assert np.all(np.isfinite(line))


    def test_disagreement_attenuates_instead_of_selecting_colour(self):
        cfa=np.tile(np.array([[0,1],[1,2]]),(12,12))
        rgb=np.full((*cfa.shape,3),.4)
        coherent=np.full(cfa.shape,.44)
        conflict=np.where(cfa==0,.25,np.where(cfa==2,.6,.44))
        _,a,h=raw_observations(rgb,coherent,cfa,np.zeros(cfa.shape,bool),np.ones(3),np.ones(3),np.ones(3))
        _,b,k=raw_observations(rgb,conflict,cfa,np.zeros(cfa.shape,bool),np.ones(3),np.ones(3),np.ones(3))
        assert k.mean()<h.mean()*.3 and b.mean()<a.mean()*.4


if __name__ == "__main__":
    unittest.main()
