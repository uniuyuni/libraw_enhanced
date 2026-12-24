import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'highlight_recovery'))
from export_sensor_confidence_maps import combine_candidates  # noqa: E402


class CandidateFlowTest(unittest.TestCase):
    def test_unknown_is_not_negative_and_unclassified_true_is_ignored(self):
        candidate = np.array([[False, True, True]])
        empirical = np.array([[False, False, False]])
        known = np.array([[True, True, False]])
        result = combine_candidates(candidate, empirical, known, known)
        np.testing.assert_array_equal(result['candidate_union'], [[False, True, False]])
        np.testing.assert_array_equal(result['disagreement'], [[False, True, False]])
        # A positive candidate is known; missing calibration leaves other sites unknown.
        np.testing.assert_array_equal(result['censor_known'], [[False, True, False]])


if __name__ == '__main__':
    unittest.main()
